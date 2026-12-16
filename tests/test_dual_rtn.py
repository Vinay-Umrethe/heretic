# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from heretic.dual_rtn import (
    FP4_E2M1_MAX,
    FP4_GROUP_SIZE,
    FP8_E4M3_MAX,
    _pack_e2m1_nibbles,
    _quantize_e2m1_nibbles,
    dequantize_fp8_blockwise,
    dequantize_mxfp4,
    dual_rtn_delta_fp8_,
    dual_rtn_delta_mxfp4_,
    dual_rtn_project_fp8_,
    dual_rtn_project_mxfp4_,
    merge_adapter_into_quantized_checkpoint,
)


def _quantize_mxfp4_fixture(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m_rows, n_cols = w.shape
    grouped = w.reshape(m_rows, n_cols // FP4_GROUP_SIZE, FP4_GROUP_SIZE)
    amax = grouped.abs().amax(dim=-1)
    safe_ratio = torch.where(amax > 0.0, amax / FP4_E2M1_MAX, torch.ones_like(amax))
    exp = torch.ceil(torch.log2(safe_ratio)).to(torch.int32).clamp(-127, 127)
    scale_code = torch.where(amax == 0.0, torch.zeros_like(exp), exp + 127).to(
        torch.uint8
    )
    scale_bits = torch.where(
        scale_code.to(torch.int32) == 0,
        torch.tensor(0x00400000, dtype=torch.int32),
        scale_code.to(torch.int32) << 23,
    )
    scale_f32 = scale_bits.view(torch.float32).unsqueeze(-1)
    scaled = torch.where(
        amax.unsqueeze(-1) == 0.0, torch.zeros_like(grouped), grouped / scale_f32
    )
    nibbles = _quantize_e2m1_nibbles(scaled).reshape(m_rows, n_cols)
    return _pack_e2m1_nibbles(nibbles, torch.uint8), scale_code


def _quantize_fp8_fixture(
    w: torch.Tensor, block_size: tuple[int, int] = (32, 32)
) -> tuple[torch.Tensor, torch.Tensor]:
    m_rows, n_cols = w.shape
    bm, bn = block_size
    mb, nb = math.ceil(m_rows / bm), math.ceil(n_cols / bn)
    padded = torch.zeros((mb * bm, nb * bn), dtype=torch.float32)
    padded[:m_rows, :n_cols] = w
    blocks = padded.reshape(mb, bm, nb, bn)
    amax = blocks.abs().amax(dim=(1, 3))
    scale = torch.where(
        amax == 0.0, torch.ones_like(amax), (amax / FP8_E4M3_MAX).clamp(min=1e-12)
    )
    q = (blocks / scale.unsqueeze(1).unsqueeze(3)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    return q.to(torch.float8_e4m3fn).reshape(mb * bm, nb * bn)[
        :m_rows, :n_cols
    ].contiguous(), scale


class DualRtnTests(unittest.TestCase):
    def test_mxfp4_lora_fold_beats_plain_rtn_and_preserves_scales(self) -> None:
        torch.manual_seed(42)
        h_dim, i_dim = 2048, 256
        w_init = torch.randn((h_dim, i_dim), dtype=torch.float32) * 0.05
        w_packed, scale_u8 = _quantize_mxfp4_fixture(w_init)
        w0, scale_exp = dequantize_mxfp4(w_packed, scale_u8)

        # Rank-1 abliteration update expressed as a rank-4 zero-padded Heretic LoRA adapter.
        r_dir = torch.randn(h_dim, dtype=torch.float32)
        r_dir = r_dir / torch.linalg.vector_norm(r_dir)
        lora_b = torch.zeros((h_dim, 4), dtype=torch.float32)
        lora_a = torch.zeros((4, i_dim), dtype=torch.float32)
        lora_b[:, 0] = -r_dir
        lora_a[0, :] = r_dir @ w0

        w_tgt = w0 + lora_b @ lora_a
        # Plain fixed-scale RTN snaps back most of the low-rank update.
        plain_nib = _quantize_e2m1_nibbles(
            (w_tgt / scale_exp).clamp(-FP4_E2M1_MAX, FP4_E2M1_MAX)
        )
        plain_packed = _pack_e2m1_nibbles(plain_nib, torch.uint8)
        w_plain, _ = dequantize_mxfp4(plain_packed, scale_u8)
        plain_undone = (
            torch.linalg.vector_norm(r_dir @ (w_plain - w_tgt)).item()
            / torch.linalg.vector_norm(r_dir @ (lora_b @ lora_a)).item()
        )
        self.assertGreater(plain_undone, 0.50)

        scale_before = scale_u8.clone()
        res = dual_rtn_delta_mxfp4_(
            w_packed, scale_u8, lora_b, lora_a, scaling=1.0, iters=32
        )
        self.assertTrue(torch.equal(scale_u8, scale_before))
        self.assertLess(res.undone, 0.02)
        self.assertLess(res.orth_noise, 0.05)

        w_after, _ = dequantize_mxfp4(w_packed, scale_u8)
        actual_undone = (
            torch.linalg.vector_norm(r_dir @ (w_after - w_tgt)).item()
            / torch.linalg.vector_norm(r_dir @ (lora_b @ lora_a)).item()
        )
        self.assertAlmostEqual(actual_undone, res.undone, places=5)

    def test_mxfp4_project_rank_k_with_per_direction_strengths(self) -> None:
        torch.manual_seed(7)
        w_packed, scale_u8 = _quantize_mxfp4_fixture(
            torch.randn((2048, 128), dtype=torch.float32) * 0.05
        )
        w0, _ = dequantize_mxfp4(w_packed, scale_u8)
        basis = torch.randn((3, 2048), dtype=torch.float32)
        q_mat, _ = torch.linalg.qr(basis.T, mode="reduced")
        b_ortho = q_mat.T.contiguous()
        strengths = [1.0, 0.6, 0.3]

        scale_before = scale_u8.clone()
        res = dual_rtn_project_mxfp4_(
            w_packed, scale_u8, b_ortho, strengths, iters=32, norm_preserve=False
        )
        self.assertTrue(torch.equal(scale_u8, scale_before))
        self.assertLess(res.undone, 0.03)
        w_after, _ = dequantize_mxfp4(w_packed, scale_u8)
        for idx, s in enumerate(strengths):
            expected = (1.0 - s) * (b_ortho[idx] @ w0)
            actual = b_ortho[idx] @ w_after
            rel_err = (
                torch.linalg.vector_norm(actual - expected).item()
                / torch.linalg.vector_norm(b_ortho[idx] @ w0).item()
            )
            self.assertLess(rel_err, 0.03)

    def test_fp8_delta_and_project_preserve_fixed_scales(self) -> None:
        if getattr(torch, "float8_e4m3fn", None) is None:
            self.skipTest("torch.float8_e4m3fn unavailable")
        torch.manual_seed(11)
        for shape, block_size in [((512, 256), (32, 32)), ((260, 135), (128, 128))]:
            w_fp8, scale_inv = _quantize_fp8_fixture(
                torch.randn(shape, dtype=torch.float32) * 0.2, block_size=block_size
            )
            w0, _ = dequantize_fp8_blockwise(w_fp8, scale_inv, block_size=block_size)
            u = torch.randn((shape[0], 2), dtype=torch.float32)
            u = u / torch.linalg.vector_norm(u, dim=0, keepdim=True)
            v = -(u.T @ w0)
            sc_before = scale_inv.clone()
            res = dual_rtn_delta_fp8_(
                w_fp8, scale_inv, u, v, scaling=1.0, iters=24, block_size=block_size
            )
            self.assertTrue(torch.equal(scale_inv, sc_before))
            self.assertLess(res.undone, 0.01)

        w_fp8_p, sc_p = _quantize_fp8_fixture(
            torch.randn((256, 128), dtype=torch.float32) * 0.2, block_size=(32, 32)
        )
        r = torch.randn(256, dtype=torch.float32)
        r = r / torch.linalg.vector_norm(r)
        res_p = dual_rtn_project_fp8_(w_fp8_p, sc_p, r, 1.0, iters=24)
        self.assertLess(res_p.undone, 0.01)

    def test_zero_lora_is_exact_noop(self) -> None:
        torch.manual_seed(5)
        w_packed, scale_u8 = _quantize_mxfp4_fixture(
            torch.randn((128, 64), dtype=torch.float32) * 0.05
        )
        before = w_packed.clone()
        res = dual_rtn_delta_mxfp4_(
            w_packed,
            scale_u8,
            torch.zeros((128, 4)),
            torch.randn((4, 64)),
        )
        self.assertEqual(res.undone, 0.0)
        self.assertTrue(torch.equal(w_packed, before))

    def test_merge_adapter_into_quantized_checkpoint_streams_and_symlinks(self) -> None:
        if getattr(torch, "float8_e4m3fn", None) is None:
            self.skipTest("torch.float8_e4m3fn unavailable")
        torch.manual_seed(19)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = root / "base_model"
            adapter_dir = root / "heretic_adapter"
            out_dir = root / "merged_model"
            model_dir.mkdir()
            adapter_dir.mkdir()

            h_dim, i_dim = 1024, 128
            fp4_pk, fp4_sc = _quantize_mxfp4_fixture(torch.randn((h_dim, i_dim)) * 0.05)
            fp8_w, fp8_sc = _quantize_fp8_fixture(
                torch.randn((h_dim, i_dim)) * 0.15, block_size=(128, 128)
            )
            dense_w = torch.randn((h_dim, i_dim), dtype=torch.bfloat16) * 0.05
            untouched_w = torch.randn((64, 64), dtype=torch.bfloat16)

            shard1 = "model-00001-of-00002.safetensors"
            shard2 = "model-00002-of-00002.safetensors"
            save_file(
                {
                    "model.layers.0.mlp.experts.0.down_proj.weight_packed": fp4_pk,
                    "model.layers.0.mlp.experts.0.down_proj.weight_scale": fp4_sc,
                    "model.layers.0.self_attn.o_b_proj.weight": fp8_w,
                    "model.layers.0.self_attn.o_b_proj.weight_scale_inv": fp8_sc,
                    "model.layers.0.mlp.shared_experts.down_proj.weight": dense_w,
                },
                model_dir / shard1,
            )
            save_file(
                {"model.engram.table.weight": untouched_w},
                model_dir / shard2,
            )
            weight_map = {
                "model.layers.0.mlp.experts.0.down_proj.weight_packed": shard1,
                "model.layers.0.mlp.experts.0.down_proj.weight_scale": shard1,
                "model.layers.0.self_attn.o_b_proj.weight": shard1,
                "model.layers.0.self_attn.o_b_proj.weight_scale_inv": shard1,
                "model.layers.0.mlp.shared_experts.down_proj.weight": shard1,
                "model.engram.table.weight": shard2,
            }
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": weight_map}),
                encoding="utf-8",
            )
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "deepseek_v4",
                        "quantization_config": {"weight_block_size": [128, 128]},
                    }
                ),
                encoding="utf-8",
            )

            # Build a Heretic-style PEFT adapter (r=lora_alpha=2) targeting MXFP4, FP8,
            # BF16, plus a zeroed module on shard2 that must be skipped so shard2 stays symlinked.
            r_dir = torch.randn(h_dim, dtype=torch.float32)
            r_dir = r_dir / torch.linalg.vector_norm(r_dir)
            w_fp4_orig, _ = dequantize_mxfp4(fp4_pk, fp4_sc)
            w_fp8_orig, _ = dequantize_fp8_blockwise(
                fp8_w, fp8_sc, block_size=(128, 128)
            )

            def _rank1_lora(w_ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                lb = torch.zeros((h_dim, 2), dtype=torch.float32)
                la = torch.zeros((2, i_dim), dtype=torch.float32)
                lb[:, 0] = -r_dir
                la[0, :] = r_dir @ w_ref
                return lb, la

            lb_fp4, la_fp4 = _rank1_lora(w_fp4_orig)
            lb_fp8, la_fp8 = _rank1_lora(w_fp8_orig)
            lb_bf16, la_bf16 = _rank1_lora(dense_w.float())

            (adapter_dir / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 2}),
                encoding="utf-8",
            )
            save_file(
                {
                    "base_model.model.model.layers.0.mlp.experts.0.down_proj.lora_A.weight": la_fp4,
                    "base_model.model.model.layers.0.mlp.experts.0.down_proj.lora_B.weight": lb_fp4,
                    "base_model.model.model.layers.0.self_attn.o_b_proj.lora_A.weight": la_fp8,
                    "base_model.model.model.layers.0.self_attn.o_b_proj.lora_B.weight": lb_fp8,
                    "base_model.model.model.layers.0.mlp.shared_experts.down_proj.lora_A.weight": la_bf16,
                    "base_model.model.model.layers.0.mlp.shared_experts.down_proj.lora_B.weight": lb_bf16,
                    "base_model.model.model.engram.table.lora_A.weight": torch.zeros(
                        (2, 64)
                    ),
                    "base_model.model.model.engram.table.lora_B.weight": torch.zeros(
                        (64, 2)
                    ),
                },
                adapter_dir / "adapter_model.safetensors",
            )

            report = merge_adapter_into_quantized_checkpoint(
                model_dir, adapter_dir, out_dir, fp4_iters=32, fp8_iters=24
            )
            self.assertEqual(report.modified_shards, [shard1])
            self.assertEqual(report.symlinked_shards, [shard2])
            self.assertEqual(report.skipped_zero_adapters, ["model.engram.table"])
            self.assertTrue((out_dir / shard2).is_symlink())
            self.assertFalse((out_dir / shard1).is_symlink())
            self.assertTrue((out_dir / "config.json").is_file())

            by_key = {e.key: e for e in report.entries}
            self.assertEqual(
                by_key[
                    "model.layers.0.mlp.experts.0.down_proj.weight_packed"
                ].quant_format,
                "mxfp4",
            )
            self.assertLess(
                by_key["model.layers.0.mlp.experts.0.down_proj.weight_packed"].undone,
                0.02,
            )
            self.assertEqual(
                by_key["model.layers.0.self_attn.o_b_proj.weight"].quant_format,
                "fp8_blockwise",
            )
            self.assertLess(
                by_key["model.layers.0.self_attn.o_b_proj.weight"].undone, 0.01
            )

            with cast(
                Any, safe_open(out_dir / shard1, framework="pt", device="cpu")
            ) as f:
                # Native scales are strictly untouched.
                self.assertTrue(
                    torch.equal(
                        f.get_tensor(
                            "model.layers.0.mlp.experts.0.down_proj.weight_scale"
                        ),
                        fp4_sc,
                    )
                )
                self.assertTrue(
                    torch.equal(
                        f.get_tensor(
                            "model.layers.0.self_attn.o_b_proj.weight_scale_inv"
                        ),
                        fp8_sc,
                    )
                )
                w_fp4_after, _ = dequantize_mxfp4(
                    f.get_tensor(
                        "model.layers.0.mlp.experts.0.down_proj.weight_packed"
                    ),
                    f.get_tensor("model.layers.0.mlp.experts.0.down_proj.weight_scale"),
                )
                self.assertLess(
                    torch.linalg.vector_norm(r_dir @ w_fp4_after).item(),
                    0.02 * torch.linalg.vector_norm(r_dir @ w_fp4_orig).item(),
                )
                w_fp8_after, _ = dequantize_fp8_blockwise(
                    f.get_tensor("model.layers.0.self_attn.o_b_proj.weight"),
                    f.get_tensor("model.layers.0.self_attn.o_b_proj.weight_scale_inv"),
                    block_size=(128, 128),
                )
                self.assertLess(
                    torch.linalg.vector_norm(r_dir @ w_fp8_after).item(),
                    0.01 * torch.linalg.vector_norm(r_dir @ w_fp8_orig).item(),
                )
                w_dense_after = f.get_tensor(
                    "model.layers.0.mlp.shared_experts.down_proj.weight"
                )
                self.assertLess(
                    torch.linalg.vector_norm(r_dir @ w_dense_after.float()).item(),
                    0.02 * torch.linalg.vector_norm(r_dir @ dense_w.float()).item(),
                )


if __name__ == "__main__":
    unittest.main()
