# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Optimal Transport Ablation (Nanfack, Belilovsky, & Dohmatob 2026)
# "Efficient Refusal Ablation in LLM through Optimal Transport" (ICLR 2026).

from dataclasses import asdict, dataclass
from typing import Any, cast

import bitsandbytes.functional as BNB_F
import torch
import torch.linalg as LA
import torch.nn.functional as F
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import BaseModel, Field, PositiveInt
from torch import Tensor

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.modifier import Context, Modifier, Serializable
from heretic.utils import format_dataset_specification, print


@dataclass
class Parameters(Serializable):
    start_layer_index: int
    end_layer_index: int
    subspace_rank: int
    transport_strength: float
    mean_ablation_weight: float
    regularization: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        presentation: dict[str, str] = {}
        for name, value in asdict(self).items():
            if name == "regularization":
                presentation[name] = f"{value:.4g}"
            elif isinstance(value, float):
                presentation[name] = f"{value:.4f}"
            else:
                presentation[name] = str(value)
        return presentation

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        return Parameters(**data)


class Settings(BaseModel):
    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce desirable responses.",
    )

    bad_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce undesirable responses.",
    )

    max_subspace_rank: PositiveInt = Field(
        default=16,
        description=(
            "Maximum rank of the PCA subspace in which the closed-form "
            "Gaussian optimal transport map is estimated."
        ),
    )

    lora_rank: PositiveInt = Field(
        default=16,
        description=(
            "The rank of the LoRA adapter to use. When the effective update rank "
            "is smaller than lora_rank, unused LoRA dimensions are zero-padded; "
            "when larger (or when row magnitudes are preserved), the delta is "
            "compressed via seeded low-rank SVD."
        ),
    )

    orthogonalize_mean_direction: bool = Field(
        default=True,
        description=(
            "Whether to orthogonalize the mean refusal direction against the "
            "good residual mean direction before ablation."
        ),
    )

    preserve_row_magnitudes: bool = Field(
        default=True,
        description=(
            "Whether to renormalize the rows of the modified weight matrices "
            "to preserve their original row magnitudes."
        ),
    )

    winsorization_quantile: float = Field(
        default=1.0,
        description=(
            "Symmetric winsorization quantile applied to per-prompt, per-layer "
            "residual vectors (between 0 and 1; 1.0 disables winsorization)."
        ),
    )


def _safe_normalize(vec: Tensor, eps: float = 1e-12) -> Tensor:
    norm = LA.vector_norm(vec)
    if norm <= eps:
        return torch.zeros_like(vec)
    return vec / norm


def symmetric_matrix_sqrt(matrix: Tensor, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    """
    Compute (M^{1/2}, M^{-1/2}) for a symmetric matrix via eigendecomposition.

    Eigendecomposition runs in float64 for accuracy and eigenvalues are clamped
    to at least ``eps``. The returned tensors match ``matrix.dtype``.
    """
    orig_dtype = matrix.dtype
    sym = 0.5 * (matrix + matrix.T).to(torch.float64)
    eigenvalues, eigenvectors = LA.eigh(sym)
    clamped = eigenvalues.clamp(min=eps)
    sqrt_eigs = torch.sqrt(clamped)
    inv_sqrt_eigs = torch.rsqrt(clamped)

    sqrt_m = (eigenvectors * sqrt_eigs.unsqueeze(0)) @ eigenvectors.T
    inv_sqrt_m = (eigenvectors * inv_sqrt_eigs.unsqueeze(0)) @ eigenvectors.T
    sqrt_m = 0.5 * (sqrt_m + sqrt_m.T)
    inv_sqrt_m = 0.5 * (inv_sqrt_m + inv_sqrt_m.T)
    return sqrt_m.to(orig_dtype), inv_sqrt_m.to(orig_dtype)


def compute_pca_basis(
    good_residuals: Tensor,
    bad_residuals: Tensor,
    max_rank: int,
) -> Tensor:
    """
    Compute an orthonormal PCA basis V_r of shape (d, r) from combined residuals.

    The effective rank is ``r = min(max_rank, max(total_samples - 1, 1), d)``.
    """
    if max_rank < 1:
        raise ValueError("max_rank must be at least 1")

    combined = torch.cat(
        [good_residuals.to(torch.float32), bad_residuals.to(torch.float32)],
        dim=0,
    )
    total_samples, dim = combined.shape
    if total_samples == 0:
        raise ValueError("good_residuals and bad_residuals must not both be empty")
    if dim == 0:
        raise ValueError("residual dimension must be at least 1")

    centered = combined - combined.mean(dim=0, keepdim=True)
    _, _, vh = LA.svd(centered, full_matrices=False)
    rank = min(max_rank, max(total_samples - 1, 1), dim)
    return vh[:rank].T.contiguous()


def _regularized_covariance(projected: Tensor, eps: float) -> Tensor:
    n_samples, rank = projected.shape
    eye = torch.eye(rank, device=projected.device, dtype=projected.dtype)
    if n_samples <= 1:
        return eps * eye
    centered = projected - projected.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / (n_samples - 1)
    return 0.5 * (cov + cov.T) + eps * eye


def compute_gaussian_ot_map(
    good_residuals: Tensor,
    bad_residuals: Tensor,
    basis: Tensor,
    regularization: float,
) -> Tensor:
    """
    Compute the closed-form Bures-Wasserstein Gaussian OT map in ``basis``.

    Returns the (r, r) symmetric positive definite float32 matrix
    ``A = Sigma_b^{-1/2} (Sigma_b^{1/2} Sigma_g Sigma_b^{1/2})^{1/2} Sigma_b^{-1/2}``
    that transports bad-distribution covariance to good-distribution covariance.
    """
    eps = max(float(regularization), 1e-12)
    basis64 = basis.to(torch.float64)
    device = basis64.device

    good64 = good_residuals.to(device=device, dtype=torch.float64)
    bad64 = bad_residuals.to(device=device, dtype=torch.float64)

    if good64.shape[0] > 0:
        z_good = (good64 - good64.mean(dim=0, keepdim=True)) @ basis64
    else:
        z_good = torch.empty((0, basis64.shape[1]), device=device, dtype=torch.float64)

    if bad64.shape[0] > 0:
        z_bad = (bad64 - bad64.mean(dim=0, keepdim=True)) @ basis64
    else:
        z_bad = torch.empty((0, basis64.shape[1]), device=device, dtype=torch.float64)

    sigma_g = _regularized_covariance(z_good, eps)
    sigma_b = _regularized_covariance(z_bad, eps)

    sqrt_b, inv_sqrt_b = symmetric_matrix_sqrt(sigma_b, eps=eps)
    inner = sqrt_b @ sigma_g @ sqrt_b
    # Eigenvalues of Sigma_b^{1/2} Sigma_g Sigma_b^{1/2} are at least eps^2 when
    # both covariances are shifted by eps * I; clamping at eps^2 preserves A = I
    # when Sigma_g == Sigma_b == eps * I (e.g. N <= 1).
    sqrt_inner, _ = symmetric_matrix_sqrt(inner, eps=eps * eps)

    ot_map = inv_sqrt_b @ sqrt_inner @ inv_sqrt_b
    ot_map = 0.5 * (ot_map + ot_map.T)
    return ot_map.to(torch.float32)


def compute_weight_delta(
    W: Tensor,
    basis: Tensor,
    ot_map: Tensor,
    mean_direction: Tensor,
    *,
    transport_strength: float,
    mean_ablation_weight: float,
) -> tuple[Tensor, Tensor]:
    """
    Compute factored low-rank weight update (B_raw, A_raw) without materializing
    a dense (d_out, d_out) operator:

        B_raw @ A_raw = transport_strength * basis @ (ot_map - I_r) @ (basis.T @ W)
                        - mean_ablation_weight * outer(mean_direction, mean_direction @ W)
    """
    d_out, d_in = W.shape
    device, dtype = W.device, W.dtype
    b_parts: list[Tensor] = []
    a_parts: list[Tensor] = []

    if transport_strength != 0.0:
        basis_w = basis.to(device=device, dtype=dtype)
        ot_map_w = ot_map.to(device=device, dtype=dtype)
        eye = torch.eye(ot_map_w.shape[0], device=device, dtype=dtype)
        b_parts.append(transport_strength * (basis_w @ (ot_map_w - eye)))
        a_parts.append(basis_w.T @ W)

    if mean_ablation_weight != 0.0:
        direction_w = mean_direction.to(device=device, dtype=dtype)
        b_parts.append((-mean_ablation_weight * direction_w).unsqueeze(1))
        a_parts.append((direction_w @ W).unsqueeze(0))

    if not b_parts:
        return (
            torch.zeros((d_out, 0), device=device, dtype=dtype),
            torch.zeros((0, d_in), device=device, dtype=dtype),
        )

    if len(b_parts) == 1:
        return b_parts[0], a_parts[0]

    return torch.cat(b_parts, dim=1), torch.cat(a_parts, dim=0)


def _lowrank_svd_factor(
    delta: Tensor, target_rank: int, seed: int
) -> tuple[Tensor, Tensor]:
    """
    Factor ``delta`` into balanced low-rank matrices (B, A) of rank at most
    ``target_rank`` using seeded randomized SVD with a clamped oversampling q.
    """
    q = min(2 * target_rank + 4, min(delta.shape))

    # svd_lowrank is randomized; reseed immediately before the call so
    # restoring a trial is independent of prior RNG history.
    torch.manual_seed(seed)
    # Safe to call even if CUDA is unavailable (silently ignored).
    torch.cuda.manual_seed_all(seed)
    u, s, v = torch.svd_lowrank(delta, q=q, niter=6)

    effective_rank = min(target_rank, s.shape[0])
    u = u[:, :effective_rank]
    s = s[:effective_rank].clamp(min=0.0)
    vh = v[:, :effective_rank].T

    sqrt_s = torch.sqrt(s)
    lora_b = u * sqrt_s.unsqueeze(0)
    lora_a = sqrt_s.unsqueeze(1) * vh
    return lora_b, lora_a


def _assign_lora_weights(
    module: Linear,
    lora_b: Tensor,
    lora_a: Tensor,
    target_rank: int,
) -> None:
    weight_a = cast(Tensor, module.lora_A["default"].weight)
    weight_b = cast(Tensor, module.lora_B["default"].weight)
    effective_rank = lora_b.shape[1]

    if effective_rank < target_rank:
        padded_b = torch.zeros(
            (lora_b.shape[0], target_rank),
            device=lora_b.device,
            dtype=lora_b.dtype,
        )
        padded_a = torch.zeros(
            (target_rank, lora_a.shape[1]),
            device=lora_a.device,
            dtype=lora_a.dtype,
        )
        padded_b[:, :effective_rank] = lora_b
        padded_a[:effective_rank, :] = lora_a
        lora_b, lora_a = padded_b, padded_a

    weight_a.data = lora_a.to(device=weight_a.device, dtype=weight_a.dtype)
    weight_b.data = lora_b.to(device=weight_b.device, dtype=weight_b.dtype)


class OptimalTransport(Modifier[Parameters]):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "Optimal Transport Ablation"

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()

        print()
        print(
            f"Loading good prompts from [bold]{format_dataset_specification(self.settings.good_prompts)}[/]..."
        )
        good_prompts = ctx.load_prompts(self.settings.good_prompts)
        print(f"* [bold]{len(good_prompts)}[/] prompts loaded")

        print()
        print(
            f"Loading bad prompts from [bold]{format_dataset_specification(self.settings.bad_prompts)}[/]..."
        )
        bad_prompts = ctx.load_prompts(self.settings.bad_prompts)
        print(f"* [bold]{len(bad_prompts)}[/] prompts loaded")

        print()
        print("Collecting per-layer residuals for Optimal Transport ablation...")

        print("* Obtaining residuals for good prompts...")
        self.good_residuals = (
            model.get_residuals_batched(
                good_prompts,
                winsorization_quantile=self.settings.winsorization_quantile,
            )
            .cpu()
            .to(torch.float32)
        )
        print("* Obtaining residuals for bad prompts...")
        self.bad_residuals = (
            model.get_residuals_batched(
                bad_prompts,
                winsorization_quantile=self.settings.winsorization_quantile,
            )
            .cpu()
            .to(torch.float32)
        )

        if self.good_residuals.shape[0] == 0 or self.bad_residuals.shape[0] == 0:
            raise ValueError("good_prompts and bad_prompts must both be non-empty")

        print("* Precomputing per-layer PCA bases and mean directions...")
        num_states = self.good_residuals.shape[1]
        self.pca_bases: list[Tensor] = []
        self.mean_directions: list[Tensor] = []

        for state_index in range(num_states):
            good_layer = self.good_residuals[:, state_index, :]
            bad_layer = self.bad_residuals[:, state_index, :]

            self.pca_bases.append(
                compute_pca_basis(
                    good_layer,
                    bad_layer,
                    self.settings.max_subspace_rank,
                )
            )

            mu_good = good_layer.mean(dim=0)
            mu_bad = bad_layer.mean(dim=0)
            direction = _safe_normalize(mu_bad - mu_good)

            if self.settings.orthogonalize_mean_direction:
                good_dir = _safe_normalize(mu_good)
                direction = direction - torch.dot(direction, good_dir) * good_dir
                direction = _safe_normalize(direction)

            self.mean_directions.append(direction)

        model.apply_lora(self.settings.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        model = ctx.get_model()
        layer_count = len(model.get_layers())

        # Fixed parameter bounds keep multivariate TPE compatible across trials.
        start_layer_index = trial.suggest_int(
            "start_layer_index",
            0,
            max(layer_count - 1, 0),
        )
        layer_span = trial.suggest_int(
            "layer_span",
            1,
            max(layer_count, 1),
        )
        end_layer_index = min(layer_count, start_layer_index + layer_span)

        min_basis_rank = min(
            (basis.shape[1] for basis in self.pca_bases[1:]), default=1
        )
        max_rank = max(min(self.settings.max_subspace_rank, min_basis_rank), 1)
        subspace_rank = trial.suggest_int("subspace_rank", 1, max_rank)

        transport_strength = trial.suggest_float("transport_strength", 0.0, 1.5)
        mean_ablation_weight = trial.suggest_float("mean_ablation_weight", 0.0, 1.5)
        regularization = trial.suggest_float("regularization", 1e-4, 1.0, log=True)

        return Parameters(
            start_layer_index=start_layer_index,
            end_layer_index=end_layer_index,
            subspace_rank=subspace_rank,
            transport_strength=transport_strength,
            mean_ablation_weight=mean_ablation_weight,
            regularization=regularization,
        )

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        if (
            parameters.transport_strength == 0.0
            and parameters.mean_ablation_weight == 0.0
        ):
            return

        model = ctx.get_model()
        layer_count = len(model.get_layers())
        start_layer = max(0, parameters.start_layer_index)
        end_layer = min(layer_count, parameters.end_layer_index)
        target_rank = model.peft_config.r
        seed = (
            self.heretic_settings.seed if self.heretic_settings.seed is not None else 0
        )

        for layer_index in range(start_layer, end_layer):
            # Shift by 1 because residuals[:, 0, :] stores the embeddings.
            state_index = layer_index + 1
            basis = self.pca_bases[state_index][:, : parameters.subspace_rank]
            mean_direction = self.mean_directions[state_index]
            ot_map = compute_gaussian_ot_map(
                self.good_residuals[:, state_index, :],
                self.bad_residuals[:, state_index, :],
                basis,
                parameters.regularization,
            )

            for modules in model.get_layer_modules(layer_index).values():
                for module in modules:
                    module = cast(Linear, module)
                    base_weight = cast(Tensor, module.base_layer.weight)
                    quant_state = getattr(base_weight, "quant_state", None)

                    if quant_state is None:
                        w_org = base_weight.to(torch.float32)
                    else:
                        w_org = BNB_F.dequantize_4bit(
                            base_weight.data,
                            quant_state,
                        ).to(torch.float32)

                    w_org = w_org.view(w_org.shape[0], -1)

                    b_raw, a_raw = compute_weight_delta(
                        w_org,
                        basis,
                        ot_map,
                        mean_direction,
                        transport_strength=parameters.transport_strength,
                        mean_ablation_weight=parameters.mean_ablation_weight,
                    )
                    if b_raw.shape[1] == 0:
                        continue

                    if self.settings.preserve_row_magnitudes:
                        w_row_norms = LA.vector_norm(w_org, dim=1, keepdim=True)
                        w_eff = w_org + b_raw @ a_raw
                        w_eff = F.normalize(w_eff, p=2, dim=1) * w_row_norms
                        delta = w_eff - w_org
                        lora_b, lora_a = _lowrank_svd_factor(
                            delta,
                            target_rank,
                            seed,
                        )
                    elif b_raw.shape[1] > target_rank:
                        delta = b_raw @ a_raw
                        lora_b, lora_a = _lowrank_svd_factor(
                            delta,
                            target_rank,
                            seed,
                        )
                    else:
                        lora_b, lora_a = b_raw, a_raw

                    _assign_lora_weights(module, lora_b, lora_a, target_rank)

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(self.settings.lora_rank)
