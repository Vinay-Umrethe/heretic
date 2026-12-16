# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Sign-Damped Dual-RTN solver for native fixed-scale MXFP4 and FP8 weights.

Round-to-nearest (RTN) requantization after low-rank weight surgery or LoRA
adapter merging snaps small per-coordinate updates back onto their original
4-bit E2M1 grid levels, erasing most of the directional edit on high-dimensional
models. Sign-Damped Dual-RTN solves the fixed-scale constrained projection:

    min_{W_q in Grid(S)}  0.5 * ||W_q - W_tgt||_F^2   s.t.   B (W_q - W_tgt) = 0

via coordinate-decoupled Lagrangian dual ascent while keeping native block
scales ``S`` untouched, so merged checkpoints remain drop-in compatible with
vLLM, SGLang, llama.cpp, and Transformers without runtime overhead.

Reference:
    Nikshep Saravanan (nokeep labs), "Four-Bit Surgery: Unbinding a 550B Frontier MoE" (2026)
    https://doi.org/10.57967/hf/12482
    https://github.com/nokeepai/dual-rtn
"""

from __future__ import annotations

import json
import math
import os
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

FP4_GROUP_SIZE = 32
FP4_E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
E8M0_NAN_CODE = 255

_FP4_NIBBLE_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
_E2M1_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_FP8_E4M3_DTYPE = getattr(torch, "float8_e4m3fn", None)
_FP8_E8M0_DTYPE = getattr(torch, "float8_e8m0fnu", None)
_FP4_X2_DTYPE = getattr(torch, "float4_e2m1fn_x2", None)


@dataclass(frozen=True)
class DualRtnResult:
    """Numerical accuracy metrics for one fixed-scale Dual-RTN weight update."""

    undone: float
    orth_noise: float
    residual_norm: float
    delta_norm: float


@dataclass(frozen=True)
class QuantizedMergeEntry:
    """Per-tensor merge record emitted by :func:`merge_adapter_into_quantized_checkpoint`."""

    key: str
    shard: str
    quant_format: str
    undone: float
    orth_noise: float


@dataclass(frozen=True)
class QuantizedMergeReport:
    """Summary of an offline shard-streaming quantized adapter merge."""

    entries: list[QuantizedMergeEntry]
    modified_shards: list[str]
    symlinked_shards: list[str]
    skipped_zero_adapters: list[str]


def _fp4_lut(device: torch.device) -> Tensor:
    return torch.tensor(_FP4_NIBBLE_LUT, dtype=torch.float32, device=device)


def _quantize_e2m1_nibbles(vals: Tensor) -> Tensor:
    """Round float32 values in [-6, 6] to OCP E2M1 uint8 codes (ties-to-even)."""
    sign_bit = (vals < 0).to(torch.uint8) << 3
    mag = vals.abs().clamp(max=FP4_E2M1_MAX)

    code = torch.zeros_like(mag, dtype=torch.uint8)
    code = code + (mag > _E2M1_THRESHOLDS[0]).to(torch.uint8)
    code = code + (mag >= _E2M1_THRESHOLDS[1]).to(torch.uint8)
    code = code + (mag > _E2M1_THRESHOLDS[2]).to(torch.uint8)
    code = code + (mag >= _E2M1_THRESHOLDS[3]).to(torch.uint8)
    code = code + (mag > _E2M1_THRESHOLDS[4]).to(torch.uint8)
    code = code + (mag >= _E2M1_THRESHOLDS[5]).to(torch.uint8)
    code = code + (mag > _E2M1_THRESHOLDS[6]).to(torch.uint8)

    return torch.where(code == 0, code, sign_bit | code)


def _decode_e8m0_scales(scale: Tensor) -> Tensor:
    """Decode E8M0 scales (uint8 exponent codes or float8_e8m0fnu/float) to float32."""
    if scale.dtype == torch.uint8:
        if bool((scale == E8M0_NAN_CODE).any().item()):
            raise ValueError("E8M0 scale tensor contains reserved NaN code 255")
        exp_int = scale.to(torch.int32)
        bits = torch.where(
            exp_int == 0,
            torch.tensor(0x00400000, dtype=torch.int32, device=scale.device),
            exp_int << 23,
        )
        return bits.view(torch.float32)

    out = scale.to(torch.float32)
    if not torch.isfinite(out).all().item():
        raise ValueError("Scale tensor contains non-finite values")
    if bool((out < 0.0).any().item()):
        raise ValueError("Scale tensor must be non-negative")
    return out


def _orthonormalize_rows(
    basis: Tensor, expected_dim: int, device: torch.device
) -> Tensor:
    """Validate and row-orthonormalize a 1D ``(H,)`` or 2D ``(k, H)`` basis."""
    if basis.ndim == 1:
        b2 = basis.unsqueeze(0)
    elif basis.ndim == 2:
        b2 = basis
    else:
        raise ValueError(f"basis must be 1D or 2D, got shape {tuple(basis.shape)}")
    if b2.shape[0] == 0:
        raise ValueError("basis must contain at least one direction")
    if b2.shape[1] != expected_dim:
        raise ValueError(
            f"basis dimension {b2.shape[1]} does not match expected {expected_dim}"
        )
    if not torch.isfinite(b2).all().item():
        raise ValueError("basis contains non-finite values")
    _, s_vals, vh = torch.linalg.svd(
        b2.to(device=device, dtype=torch.float64), full_matrices=False
    )
    if s_vals.numel() == 0 or float(s_vals[0].item()) <= 1e-12:
        raise ValueError("basis has zero numerical rank")
    k_eff = int((s_vals > (1e-7 * float(s_vals[0].item()))).sum().item())
    return vh[:k_eff].to(device=device, dtype=torch.float32).contiguous()


def _extract_lowrank_colspace(
    lora_b: Tensor, lora_a: Tensor, device: torch.device
) -> Tensor | None:
    """Return an orthonormal row basis ``B`` for ``col(lora_b @ lora_a)``, or None if zero.

    Uses QR on ``lora_a.T`` followed by thin SVD of the small ``(d_out, r)`` factor,
    handling rank-deficient or zero-padded LoRA adapters in ``O((M + N) r^2)`` time.
    """
    if lora_b.ndim != 2 or lora_a.ndim != 2:
        raise ValueError(
            f"lora_b and lora_a must be 2D, got {tuple(lora_b.shape)} and {tuple(lora_a.shape)}"
        )
    if lora_b.shape[1] != lora_a.shape[0]:
        raise ValueError(
            f"LoRA inner rank mismatch: lora_b={tuple(lora_b.shape)}, lora_a={tuple(lora_a.shape)}"
        )
    b64 = lora_b.to(device=device, dtype=torch.float64)
    a64 = lora_a.to(device=device, dtype=torch.float64)
    if not torch.isfinite(b64).all().item() or not torch.isfinite(a64).all().item():
        raise ValueError("LoRA adapter contains non-finite values")
    if float(b64.abs().max().item()) == 0.0 or float(a64.abs().max().item()) == 0.0:
        return None
    _, r_a = torch.linalg.qr(a64.T, mode="reduced")
    u_mat, s_vals, _ = torch.linalg.svd(b64 @ r_a.T, full_matrices=False)
    if s_vals.numel() == 0 or float(s_vals[0].item()) <= 1e-12:
        return None
    k_eff = int((s_vals > (1e-7 * float(s_vals[0].item()))).sum().item())
    return u_mat[:, :k_eff].T.to(device=device, dtype=torch.float32).contiguous()


def _strength_column(
    strength: float | Sequence[float] | Tensor, k: int, device: torch.device
) -> Tensor:
    if isinstance(strength, (int, float)):
        return torch.full((k, 1), float(strength), dtype=torch.float32, device=device)
    t = torch.as_tensor(strength, dtype=torch.float32, device=device).reshape(-1)
    if t.numel() == 1:
        return t.expand(k).unsqueeze(1)
    if t.numel() != k:
        raise ValueError(f"strength length {t.numel()} does not match basis rank {k}")
    return t.unsqueeze(1)


def _prepare_project_basis_and_strength(
    basis: Tensor,
    strength: float | Sequence[float] | Tensor,
    expected_dim: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Validate projection basis & strength, preserving input order for per-direction strengths."""
    if basis.ndim == 1:
        b_in = basis.unsqueeze(0)
    elif basis.ndim == 2:
        b_in = basis
    else:
        raise ValueError(f"basis must be 1D or 2D, got shape {tuple(basis.shape)}")
    if b_in.shape[0] == 0:
        raise ValueError("basis must contain at least one direction")
    if b_in.shape[1] != expected_dim:
        raise ValueError(
            f"basis dimension {b_in.shape[1]} does not match expected {expected_dim}"
        )
    if not torch.isfinite(b_in).all().item():
        raise ValueError("basis contains non-finite values")

    is_scalar = isinstance(strength, (int, float)) or (
        isinstance(strength, Tensor) and strength.numel() == 1
    )
    if not is_scalar and not isinstance(strength, Tensor):
        strength_t = torch.as_tensor(
            strength, dtype=torch.float32, device=device
        ).reshape(-1)
        is_scalar = strength_t.numel() == 1
    else:
        strength_t = None

    if is_scalar:
        basis_ortho = _orthonormalize_rows(b_in, expected_dim, device)
        s_col = _strength_column(strength, basis_ortho.shape[0], device)
        return basis_ortho, s_col

    # Per-direction strengths pair index-for-index with input basis rows;
    # keep input order (do not permute/rotate via SVD).
    b_f = b_in.to(device=device, dtype=torch.float32)
    norms = torch.linalg.vector_norm(b_f, dim=1, keepdim=True)
    if bool((norms <= 1e-12).any().item()):
        raise ValueError("basis contains a zero-norm direction")
    b_unit = b_f / norms
    if b_unit.shape[0] > 1:
        gram = b_unit @ b_unit.T
        eye = torch.eye(b_unit.shape[0], dtype=torch.float32, device=device)
        if not torch.allclose(gram, eye, atol=1e-3, rtol=1e-3):
            raise ValueError(
                "Per-direction strengths require mutually orthogonal basis directions"
            )
    s_col = _strength_column(
        strength_t if strength_t is not None else strength, b_unit.shape[0], device
    )
    return b_unit.contiguous(), s_col


def _dual_rtn_solve_columns(
    w_tgt: Tensor,
    basis_ortho: Tensor,
    quant_fn: Callable[[Tensor], tuple[Tensor, Tensor]],
    *,
    iters: int,
    init_step: float = 1.5,
    grow: float = 1.15,
    max_step: float = 4.0,
    damp: float = 0.55,
) -> tuple[Tensor, Tensor]:
    """Column-decoupled Sign-Damped Dual-RTN solver for ``B (W_q - W_tgt) = 0``."""
    if iters < 1:
        raise ValueError(f"iters must be >= 1, got {iters}")
    dev = w_tgt.device
    k = basis_ortho.shape[0]
    n_cols = w_tgt.shape[1]

    mu = torch.zeros((k, n_cols), dtype=torch.float32, device=dev)
    alpha = torch.full((k, n_cols), init_step, dtype=torch.float32, device=dev)
    r_prev = torch.zeros((k, n_cols), dtype=torch.float32, device=dev)
    best_err = torch.full((n_cols,), float("inf"), dtype=torch.float32, device=dev)
    best_mu = torch.zeros_like(mu)

    for it in range(iters):
        wq, _ = quant_fn(w_tgt - basis_ortho.T @ mu)
        res = basis_ortho @ (wq - w_tgt)
        err = torch.linalg.vector_norm(res, dim=0)
        improved = err < best_err
        best_err = torch.where(improved, err, best_err)
        best_mu = torch.where(improved.unsqueeze(0), mu, best_mu)
        if float(best_err.max().item()) == 0.0:
            break
        if it > 0:
            flipped = (res * r_prev) < 0
            alpha = torch.where(
                flipped, alpha * damp, (alpha * grow).clamp(max=max_step)
            )
        mu = mu + alpha * res
        r_prev = res

    return quant_fn(w_tgt - basis_ortho.T @ best_mu)


def _compute_metrics(
    w0: Tensor, w_tgt: Tensor, wq: Tensor, basis_ortho: Tensor, delta_ref: Tensor
) -> DualRtnResult:
    residual_norm = float(torch.linalg.matrix_norm(basis_ortho @ (wq - w_tgt)).item())
    delta_norm = float(torch.linalg.matrix_norm(delta_ref).item())
    undone = residual_norm / max(delta_norm, 1e-12)
    diff = wq - w0
    orth = diff - basis_ortho.T @ (basis_ortho @ diff)
    orth_noise = float(
        torch.linalg.matrix_norm(orth).item()
        / max(float(torch.linalg.matrix_norm(w0).item()), 1e-12)
    )
    return DualRtnResult(
        undone=undone,
        orth_noise=orth_noise,
        residual_norm=residual_norm,
        delta_norm=delta_norm,
    )


@torch.no_grad()
def dequantize_mxfp4(
    weight_packed: Tensor,
    scale_e8m0: Tensor,
    *,
    group_size: int = FP4_GROUP_SIZE,
) -> tuple[Tensor, Tensor]:
    """Dequantize a 2D packed MXFP4 weight ``(M, N/2)`` and E8M0 scale ``(M, N/32)``.

    Supports packed tensors stored as ``torch.uint8`` or ``torch.float4_e2m1fn_x2``
    and scales stored as ``torch.uint8`` E8M0 codes, ``torch.float8_e8m0fnu``, or
    floating-point tensors. Returns ``(w_float32, expanded_scale_float32)``.
    """
    if group_size != FP4_GROUP_SIZE:
        raise ValueError(
            f"MXFP4 requires group_size={FP4_GROUP_SIZE}, got {group_size}"
        )
    if weight_packed.ndim != 2:
        raise ValueError(
            f"weight_packed must be 2D, got shape {tuple(weight_packed.shape)}"
        )
    u8 = weight_packed.view(torch.uint8)
    m_rows, half_n = u8.shape
    n_cols = half_n * 2
    if n_cols % group_size != 0:
        raise ValueError(
            f"Unpacked MXFP4 width {n_cols} is not divisible by {group_size}"
        )
    expected_scale = (m_rows, n_cols // group_size)
    if tuple(scale_e8m0.shape) != expected_scale:
        raise ValueError(
            f"MXFP4 scale shape {tuple(scale_e8m0.shape)} != expected {expected_scale}"
        )

    lut = _fp4_lut(u8.device)
    low = (u8 & 0x0F).long()
    high = ((u8 >> 4) & 0x0F).long()
    wq = torch.empty((m_rows, n_cols), dtype=torch.float32, device=u8.device)
    wq[:, 0::2] = lut[low]
    wq[:, 1::2] = lut[high]

    scale_f32 = _decode_e8m0_scales(scale_e8m0.to(u8.device))
    scale_exp = scale_f32.repeat_interleave(group_size, dim=1)
    return wq * scale_exp, scale_exp


@torch.no_grad()
def dequantize_fp8_blockwise(
    weight_fp8: Tensor,
    scale: Tensor,
    *,
    block_size: tuple[int, int] | None = None,
) -> tuple[Tensor, Tensor]:
    """Dequantize a 2D block-wise FP8 weight ``(M, N)`` and block scale ``(sm, sn)``.

    Supports float32/bfloat16 ``weight_scale_inv``, ``float8_e8m0fnu``, and raw
    ``uint8`` E8M0 exponent scale tensors. Returns ``(w_float32, expanded_scale_float32)``.
    """
    if weight_fp8.ndim != 2 or scale.ndim != 2:
        raise ValueError(
            f"weight_fp8 and scale must be 2D, got {tuple(weight_fp8.shape)} and {tuple(scale.shape)}"
        )
    m_rows, n_cols = weight_fp8.shape
    sm, sn = scale.shape
    if block_size is not None:
        bm, bn = int(block_size[0]), int(block_size[1])
        if bm <= 0 or bn <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        expected = (math.ceil(m_rows / bm), math.ceil(n_cols / bn))
        if (sm, sn) != expected:
            raise ValueError(
                f"FP8 scale shape {(sm, sn)} does not match block_size={block_size} "
                f"for weight shape {(m_rows, n_cols)} (expected {expected})"
            )
    else:
        if m_rows % sm != 0 or n_cols % sn != 0:
            raise ValueError(
                f"Cannot infer FP8 block_size from weight {(m_rows, n_cols)} and scale {(sm, sn)}; "
                "pass block_size explicitly"
            )
        bm, bn = m_rows // sm, n_cols // sn

    scale_f32 = _decode_e8m0_scales(scale.to(weight_fp8.device))
    scale_exp = scale_f32.repeat_interleave(bm, dim=0).repeat_interleave(bn, dim=1)[
        :m_rows, :n_cols
    ]
    return weight_fp8.to(torch.float32) * scale_exp, scale_exp


def _pack_e2m1_nibbles(nibbles: Tensor, target_dtype: torch.dtype) -> Tensor:
    packed = (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).contiguous()
    return packed.view(target_dtype)


@torch.no_grad()
def dual_rtn_delta_mxfp4_(
    weight_packed: Tensor,
    scale_e8m0: Tensor,
    lora_b: Tensor,
    lora_a: Tensor,
    *,
    scaling: float = 1.0,
    iters: int = 32,
    group_size: int = FP4_GROUP_SIZE,
) -> DualRtnResult:
    """Fold ``scaling * (lora_b @ lora_a)`` into a fixed-scale MXFP4 weight in-place."""
    if not math.isfinite(scaling):
        raise ValueError(f"scaling must be finite, got {scaling}")
    dev = weight_packed.device
    orig_dtype = weight_packed.dtype
    w0, scale_exp = dequantize_mxfp4(weight_packed, scale_e8m0, group_size=group_size)
    if (lora_b.shape[0], lora_a.shape[1]) != tuple(w0.shape):
        raise ValueError(
            f"LoRA product shape {(lora_b.shape[0], lora_a.shape[1])} != weight shape {tuple(w0.shape)}"
        )

    if scaling == 0.0:
        return DualRtnResult(0.0, 0.0, 0.0, 0.0)
    basis = _extract_lowrank_colspace(lora_b, lora_a, dev)
    if basis is None:
        return DualRtnResult(0.0, 0.0, 0.0, 0.0)

    dw = float(scaling) * (
        lora_b.to(device=dev, dtype=torch.float32)
        @ lora_a.to(device=dev, dtype=torch.float32)
    )
    w_tgt = w0 + dw
    lut = _fp4_lut(dev)
    nonzero_scale = scale_exp > 0.0
    safe_scale = torch.where(nonzero_scale, scale_exp, torch.ones_like(scale_exp))

    def _quant_fp4(x: Tensor) -> tuple[Tensor, Tensor]:
        scaled = torch.where(
            nonzero_scale,
            (x / safe_scale).clamp(-FP4_E2M1_MAX, FP4_E2M1_MAX),
            torch.zeros_like(x),
        )
        nib = _quantize_e2m1_nibbles(scaled)
        return lut[nib.long()] * scale_exp, nib

    wq, best_nib = _dual_rtn_solve_columns(w_tgt, basis, _quant_fp4, iters=iters)
    weight_packed.copy_(_pack_e2m1_nibbles(best_nib, orig_dtype))
    return _compute_metrics(w0, w_tgt, wq, basis, basis @ dw)


@torch.no_grad()
def dual_rtn_delta_fp8_(
    weight_fp8: Tensor,
    scale: Tensor,
    lora_b: Tensor,
    lora_a: Tensor,
    *,
    scaling: float = 1.0,
    iters: int = 24,
    block_size: tuple[int, int] | None = None,
) -> DualRtnResult:
    """Fold ``scaling * (lora_b @ lora_a)`` into a fixed-scale FP8 weight in-place."""
    if _FP8_E4M3_DTYPE is None:
        raise RuntimeError("torch.float8_e4m3fn is not available in this PyTorch build")
    if not math.isfinite(scaling):
        raise ValueError(f"scaling must be finite, got {scaling}")
    dev = weight_fp8.device
    w0, scale_exp = dequantize_fp8_blockwise(
        weight_fp8,
        scale,
        block_size=block_size,
    )
    if (lora_b.shape[0], lora_a.shape[1]) != tuple(w0.shape):
        raise ValueError(
            f"LoRA product shape {(lora_b.shape[0], lora_a.shape[1])} != weight shape {tuple(w0.shape)}"
        )

    if scaling == 0.0:
        return DualRtnResult(0.0, 0.0, 0.0, 0.0)
    basis = _extract_lowrank_colspace(lora_b, lora_a, dev)
    if basis is None:
        return DualRtnResult(0.0, 0.0, 0.0, 0.0)

    dw = float(scaling) * (
        lora_b.to(device=dev, dtype=torch.float32)
        @ lora_a.to(device=dev, dtype=torch.float32)
    )
    w_tgt = w0 + dw
    nonzero_scale = scale_exp > 0.0
    safe_scale = torch.where(nonzero_scale, scale_exp, torch.ones_like(scale_exp))

    def _quant_fp8(x: Tensor) -> tuple[Tensor, Tensor]:
        scaled = torch.where(
            nonzero_scale,
            (x / safe_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX),
            torch.zeros_like(x),
        )
        q = scaled.to(_FP8_E4M3_DTYPE)
        return q.to(torch.float32) * scale_exp, q

    wq, best_q = _dual_rtn_solve_columns(w_tgt, basis, _quant_fp8, iters=iters)
    weight_fp8.copy_(best_q)
    return _compute_metrics(w0, w_tgt, wq, basis, basis @ dw)


@torch.no_grad()
def dual_rtn_project_mxfp4_(
    weight_packed: Tensor,
    scale_e8m0: Tensor,
    basis: Tensor,
    strength: float | Sequence[float] | Tensor = 1.0,
    *,
    iters: int = 32,
    norm_preserve: bool = False,
    group_size: int = FP4_GROUP_SIZE,
) -> DualRtnResult:
    """Project out ``basis`` (output side) from a fixed-scale MXFP4 weight in-place."""
    dev = weight_packed.device
    orig_dtype = weight_packed.dtype
    w0, scale_exp = dequantize_mxfp4(weight_packed, scale_e8m0, group_size=group_size)
    basis_ortho, s_col = _prepare_project_basis_and_strength(
        basis, strength, w0.shape[0], dev
    )

    scaled_proj = s_col * (basis_ortho @ w0)
    w_tgt = w0 - basis_ortho.T @ scaled_proj
    if norm_preserve:
        orig_norms = torch.linalg.vector_norm(w0, dim=1, keepdim=True)
        new_norms = torch.linalg.vector_norm(w_tgt, dim=1, keepdim=True).clamp_min(
            1e-12
        )
        w_tgt = w_tgt * (orig_norms / new_norms)

    lut = _fp4_lut(dev)
    nonzero_scale = scale_exp > 0.0
    safe_scale = torch.where(nonzero_scale, scale_exp, torch.ones_like(scale_exp))

    def _quant_fp4(x: Tensor) -> tuple[Tensor, Tensor]:
        scaled = torch.where(
            nonzero_scale,
            (x / safe_scale).clamp(-FP4_E2M1_MAX, FP4_E2M1_MAX),
            torch.zeros_like(x),
        )
        nib = _quantize_e2m1_nibbles(scaled)
        return lut[nib.long()] * scale_exp, nib

    wq, best_nib = _dual_rtn_solve_columns(w_tgt, basis_ortho, _quant_fp4, iters=iters)
    weight_packed.copy_(_pack_e2m1_nibbles(best_nib, orig_dtype))
    return _compute_metrics(w0, w_tgt, wq, basis_ortho, scaled_proj)


@torch.no_grad()
def dual_rtn_project_fp8_(
    weight_fp8: Tensor,
    scale: Tensor,
    basis: Tensor,
    strength: float | Sequence[float] | Tensor = 1.0,
    *,
    iters: int = 24,
    norm_preserve: bool = False,
    block_size: tuple[int, int] | None = None,
) -> DualRtnResult:
    """Project out ``basis`` (output side) from a fixed-scale FP8 weight in-place."""
    if _FP8_E4M3_DTYPE is None:
        raise RuntimeError("torch.float8_e4m3fn is not available in this PyTorch build")
    dev = weight_fp8.device
    w0, scale_exp = dequantize_fp8_blockwise(
        weight_fp8,
        scale,
        block_size=block_size,
    )
    basis_ortho, s_col = _prepare_project_basis_and_strength(
        basis, strength, w0.shape[0], dev
    )

    scaled_proj = s_col * (basis_ortho @ w0)
    w_tgt = w0 - basis_ortho.T @ scaled_proj
    if norm_preserve:
        orig_norms = torch.linalg.vector_norm(w0, dim=1, keepdim=True)
        new_norms = torch.linalg.vector_norm(w_tgt, dim=1, keepdim=True).clamp_min(
            1e-12
        )
        w_tgt = w_tgt * (orig_norms / new_norms)

    nonzero_scale = scale_exp > 0.0
    safe_scale = torch.where(nonzero_scale, scale_exp, torch.ones_like(scale_exp))

    def _quant_fp8(x: Tensor) -> tuple[Tensor, Tensor]:
        scaled = torch.where(
            nonzero_scale,
            (x / safe_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX),
            torch.zeros_like(x),
        )
        q = scaled.to(_FP8_E4M3_DTYPE)
        return q.to(torch.float32) * scale_exp, q

    wq, best_q = _dual_rtn_solve_columns(w_tgt, basis_ortho, _quant_fp8, iters=iters)
    weight_fp8.copy_(best_q)
    return _compute_metrics(w0, w_tgt, wq, basis_ortho, scaled_proj)


def _open_safetensors(path: Path) -> Any:
    # safetensors' compiled stub omits __enter__/__exit__ on some releases.
    return cast(Any, safe_open(path, framework="pt", device="cpu"))


def _safe_child_path(root: Path, rel_name: str) -> Path:
    resolved = (root / rel_name).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path escapes root directory: {rel_name}") from exc
    if resolved == root:
        raise ValueError(f"Invalid shard path: {rel_name}")
    return resolved


def _read_config_fp8_block_size(model_dir: Path) -> tuple[int, int] | None:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return None
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    for candidate in (
        cfg.get("quantization_config"),
        (cfg.get("text_config") or {}).get("quantization_config")
        if isinstance(cfg.get("text_config"), dict)
        else None,
    ):
        if isinstance(candidate, dict):
            bs = candidate.get("weight_block_size")
            if isinstance(bs, list) and len(bs) == 2:
                return (int(bs[0]), int(bs[1]))
    return None


def _load_peft_lora_pairs(
    adapter_dir: Path,
) -> dict[str, tuple[Tensor, Tensor, float]]:
    """Load PEFT LoRA ``(lora_B, lora_A, scaling)`` keyed by base module prefix."""
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    default_r = float(cfg["r"])
    default_alpha = float(cfg.get("lora_alpha", default_r))
    use_rslora = bool(cfg.get("use_rslora", False))
    rank_pattern: dict[str, float] = cfg.get("rank_pattern") or {}
    alpha_pattern: dict[str, float] = cfg.get("alpha_pattern") or {}

    index_path = adapter_dir / "adapter_model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        adapter_files = [
            _safe_child_path(adapter_dir, name)
            for name in dict.fromkeys(weight_map.values())
        ]
    else:
        single = adapter_dir / "adapter_model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(
                f"No adapter_model.safetensors(.index.json) found in {adapter_dir}"
            )
        adapter_files = [single]

    raw_a: dict[str, Tensor] = {}
    raw_b: dict[str, Tensor] = {}
    for st_path in adapter_files:
        with _open_safetensors(st_path) as handle:
            keys = handle.keys()
            for key in keys:
                norm = key.removeprefix("base_model.model.")
                for suffix, bucket in (
                    (".lora_A.default.weight", raw_a),
                    (".lora_A.weight", raw_a),
                    (".lora_B.default.weight", raw_b),
                    (".lora_B.weight", raw_b),
                ):
                    if norm.endswith(suffix):
                        prefix = norm[: -len(suffix)]
                        bucket[prefix] = handle.get_tensor(key)
                        break

    if set(raw_a) != set(raw_b):
        missing_b = sorted(set(raw_a) - set(raw_b))
        missing_a = sorted(set(raw_b) - set(raw_a))
        raise ValueError(
            f"Unpaired LoRA weights in {adapter_dir}: missing_B={missing_b}, missing_A={missing_a}"
        )

    pairs: dict[str, tuple[Tensor, Tensor, float]] = {}
    for prefix in sorted(raw_a):
        r = default_r
        alpha = default_alpha
        for pat, val in rank_pattern.items():
            if prefix.endswith(pat):
                r = float(val)
                break
        for pat, val in alpha_pattern.items():
            if prefix.endswith(pat):
                alpha = float(val)
                break
        scaling = alpha / math.sqrt(r) if use_rslora else alpha / r
        pairs[prefix] = (raw_b[prefix], raw_a[prefix], scaling)
    return pairs


def _find_scale_key(prefix: str, shard_keys: set[str]) -> str | None:
    for suffix in (
        ".weight_scale_inv",
        ".weight_scale",
        ".weight_scale_e8m0",
        "_scale_inv",
        "_scale",
    ):
        cand = prefix + suffix
        if cand in shard_keys:
            return cand
    return None


def _is_mxfp4_weight(tensor: Tensor, key: str) -> bool:
    if _FP4_X2_DTYPE is not None and tensor.dtype == _FP4_X2_DTYPE:
        return True
    return tensor.dtype == torch.uint8 and key.endswith((".weight_packed", ".weight"))


@torch.no_grad()
def merge_adapter_into_quantized_checkpoint(
    model_dir: str | Path,
    adapter_dir: str | Path,
    out_dir: str | Path,
    *,
    fp4_iters: int = 32,
    fp8_iters: int = 24,
    device: str | torch.device = "cpu",
    symlink_untouched: bool = True,
    strict: bool = True,
) -> QuantizedMergeReport:
    """Stream a native quantized safetensors checkpoint and fold in a Heretic PEFT LoRA adapter.

    - MXFP4 (``uint8`` / ``float4_e2m1fn_x2`` + E8M0 scale) tensors are updated via
      :func:`dual_rtn_delta_mxfp4_` with native E8M0 scales kept bit-identical.
    - Block-wise FP8 (``float8_e4m3fn`` + block scale) tensors are updated via
      :func:`dual_rtn_delta_fp8_` with native block scales kept bit-identical.
    - Dense float tensors (BF16/FP16/FP32) receive exact additive LoRA merging.
    - Untouched shards (e.g. unedited MoE experts, Engram tables, vision encoders)
      are symlinked (or copied when ``symlink_untouched=False``) without loading.
    """
    model_root = Path(model_dir).resolve()
    adapter_root = Path(adapter_dir).resolve()
    out_root = Path(out_dir).resolve()
    if (
        out_root == model_root
        or model_root in out_root.parents
        or out_root in model_root.parents
    ):
        raise ValueError("out_dir and model_dir must be separate directories")

    lora_pairs = _load_peft_lora_pairs(adapter_root)
    active_pairs: dict[str, tuple[Tensor, Tensor, float]] = {}
    skipped_zero: list[str] = []
    for prefix, (lb, la, scaling) in lora_pairs.items():
        if (
            scaling == 0.0
            or float(lb.abs().max().item()) == 0.0
            or float(la.abs().max().item()) == 0.0
        ):
            skipped_zero.append(prefix)
        else:
            active_pairs[prefix] = (lb, la, scaling)

    index_path = model_root / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))[
            "weight_map"
        ]
        shards = list(dict.fromkeys(weight_map.values()))
    else:
        single = model_root / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(
                f"No model.safetensors or model.safetensors.index.json in {model_root}"
            )
        shards = [single.name]
        with _open_safetensors(single) as handle:
            shard_keys = handle.keys()
            weight_map = {k: single.name for k in shard_keys}

    # Map each active LoRA module prefix onto its base checkpoint weight key & shard.
    shard_targets: dict[str, dict[str, str]] = {s: {} for s in shards}
    matched_prefixes: set[str] = set()
    for prefix in active_pairs:
        for cand_key in (prefix + ".weight", prefix + ".weight_packed"):
            shard_name = weight_map.get(cand_key)
            if shard_name is not None:
                shard_targets[shard_name][cand_key] = prefix
                matched_prefixes.add(prefix)
                break

    unmatched = sorted(set(active_pairs) - matched_prefixes)
    if strict and unmatched:
        raise ValueError(
            f"Active LoRA modules not found in base checkpoint: {unmatched[:5]}"
            + (f" (+{len(unmatched) - 5} more)" if len(unmatched) > 5 else "")
        )

    fp8_block_size = _read_config_fp8_block_size(model_root)
    dev = torch.device(device)
    out_root.mkdir(parents=True, exist_ok=False)

    # Copy non-shard files (config.json, tokenizer, index.json, etc.).
    shard_set = set(shards)
    for src_file in model_root.rglob("*"):
        if not src_file.is_file():
            continue
        rel = src_file.relative_to(model_root)
        if any(part in (".cache", ".git") for part in rel.parts):
            continue
        if rel.as_posix() in shard_set:
            continue
        dst_file = out_root / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)

    entries: list[QuantizedMergeEntry] = []
    modified_shards: list[str] = []
    symlinked_shards: list[str] = []

    for shard_name in shards:
        src_shard = _safe_child_path(model_root, shard_name)
        dst_shard = _safe_child_path(out_root, shard_name)
        dst_shard.parent.mkdir(parents=True, exist_ok=True)
        targets = shard_targets[shard_name]

        if not targets:
            if symlink_untouched:
                os.symlink(src_shard, dst_shard)
            else:
                shutil.copy2(src_shard, dst_shard)
            symlinked_shards.append(shard_name)
            continue

        tensors: dict[str, Tensor] = {}
        with _open_safetensors(src_shard) as handle:
            metadata = handle.metadata()
            keys = list(handle.keys())
            key_set = set(keys)
            for key in keys:
                tensors[key] = handle.get_tensor(key)

        for weight_key, prefix in targets.items():
            lb, la, scaling = active_pairs[prefix]
            tensor = tensors[weight_key]
            scale_key = _find_scale_key(prefix, key_set)

            if _is_mxfp4_weight(tensor, weight_key):
                if scale_key is None:
                    raise ValueError(
                        f"MXFP4 weight {weight_key} in {shard_name} has no in-shard E8M0 scale"
                    )
                w_dev = tensor.to(dev)
                res = dual_rtn_delta_mxfp4_(
                    w_dev,
                    tensors[scale_key].to(dev),
                    lb,
                    la,
                    scaling=scaling,
                    iters=fp4_iters,
                )
                tensors[weight_key] = w_dev.cpu().contiguous()
                entries.append(
                    QuantizedMergeEntry(
                        key=weight_key,
                        shard=shard_name,
                        quant_format="mxfp4",
                        undone=res.undone,
                        orth_noise=res.orth_noise,
                    )
                )
            elif _FP8_E4M3_DTYPE is not None and tensor.dtype == _FP8_E4M3_DTYPE:
                if scale_key is None:
                    raise ValueError(
                        f"FP8 weight {weight_key} in {shard_name} has no in-shard block scale"
                    )
                w_dev = tensor.to(dev)
                res = dual_rtn_delta_fp8_(
                    w_dev,
                    tensors[scale_key].to(dev),
                    lb,
                    la,
                    scaling=scaling,
                    iters=fp8_iters,
                    block_size=fp8_block_size,
                )
                tensors[weight_key] = w_dev.cpu().contiguous()
                entries.append(
                    QuantizedMergeEntry(
                        key=weight_key,
                        shard=shard_name,
                        quant_format="fp8_blockwise",
                        undone=res.undone,
                        orth_noise=res.orth_noise,
                    )
                )
            elif tensor.dtype in (torch.bfloat16, torch.float16, torch.float32):
                w_merged = tensor.to(dev, dtype=torch.float32) + float(scaling) * (
                    lb.to(dev, dtype=torch.float32) @ la.to(dev, dtype=torch.float32)
                )
                tensors[weight_key] = w_merged.to(tensor.dtype).cpu().contiguous()
                entries.append(
                    QuantizedMergeEntry(
                        key=weight_key,
                        shard=shard_name,
                        quant_format=str(tensor.dtype).replace("torch.", ""),
                        undone=0.0,
                        orth_noise=0.0,
                    )
                )
            else:
                raise ValueError(
                    f"Unsupported weight dtype {tensor.dtype} for {weight_key}"
                )

        tmp_shard = dst_shard.with_name(dst_shard.name + ".tmp")
        save_file(tensors, tmp_shard, metadata=metadata)
        os.replace(tmp_shard, dst_shard)
        modified_shards.append(shard_name)

    return QuantizedMergeReport(
        entries=entries,
        modified_shards=modified_shards,
        symlinked_shards=symlinked_shards,
        skipped_zero_adapters=skipped_zero,
    )
