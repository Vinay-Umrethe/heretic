# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Subspace LEACE Ablation modifier.
# Combines multi-dimensional refusal concept cones with closed-form covariance-aware
# linear concept erasure (LEACE), without materializing dense (d, d) matrices:
# - Wollschläger et al. (ICML 2025, arXiv:2502.17420),
#   "The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence"
# - Belrose et al. (NeurIPS 2023, arXiv:2306.03819),
#   "LEACE: Perfect Linear Concept Erasure in Closed Form"

import math
from dataclasses import asdict, dataclass
from typing import Any, cast

import bitsandbytes.functional as BNB_F
import torch
import torch.linalg as LA
import torch.nn.functional as F
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import (
    BaseModel,
    Field,
    PositiveInt,
)
from torch import Tensor

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.modifier import Context, Modifier, Serializable
from heretic.modifiers.abliteration import RowNormalization, WeightDistribution
from heretic.utils import format_dataset_specification, print


@dataclass
class Parameters(Serializable):
    subspace_rank: int
    covariance_shrinkage: float
    weight_distributions: dict[str, WeightDistribution]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        parameters: dict[str, str] = {
            "subspace_rank": f"{self.subspace_rank}",
            "covariance_shrinkage": f"{self.covariance_shrinkage:.2f}",
        }

        for component, weight_distribution in self.weight_distributions.items():
            for name, value in asdict(weight_distribution).items():
                parameters[f"{component}.{name}"] = f"{value:.2f}"

        return parameters

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        return Parameters(
            subspace_rank=data["subspace_rank"],
            covariance_shrinkage=data["covariance_shrinkage"],
            weight_distributions={
                component: WeightDistribution(**weight_distribution)
                for component, weight_distribution in data[
                    "weight_distributions"
                ].items()
            },
        )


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
        default=8,
        description=(
            "Maximum rank of the concept subspace extracted per layer. "
            "Optuna searches subspace_rank from 1 up to min(max_subspace_rank, min_basis_rank)."
        ),
    )

    orthogonalize_to_good_mean: bool = Field(
        default=True,
        description=(
            "Whether to orthogonalize the extracted concept subspace against the "
            "mean residual vector of good prompts."
        ),
    )

    row_normalization: RowNormalization = Field(
        default=RowNormalization.FULL,
        description=(
            "How to apply row normalization of the weights. Options: "
            '"none" (no normalization), '
            '"pre" (compute LoRA adapter relative to row-normalized weights), '
            '"full" (like "pre", but renormalizes to preserve original row magnitudes).'
        ),
    )

    full_normalization_lora_rank: PositiveInt = Field(
        default=8,
        description=(
            'Minimum LoRA adapter rank when "full" row normalization is used. '
            "The effective LoRA rank is max(max_subspace_rank, full_normalization_lora_rank)."
        ),
    )

    winsorization_quantile: float = Field(
        default=1.0,
        description=(
            "The symmetric winsorization to apply to the per-prompt, per-layer residual vectors, "
            "expressed as the quantile to clamp to (between 0 and 1). Disabled by default."
        ),
    )


def _orthonormalize_with_positive_diag(matrix: Tensor) -> Tensor:
    q, r_mat = LA.qr(matrix, mode="reduced")
    signs = torch.where(torch.diag(r_mat) < 0, -1.0, 1.0)
    return q * signs.unsqueeze(0)


def extract_concept_subspace(
    good_residuals: Tensor,
    bad_residuals: Tensor,
    max_rank: int,
    *,
    orthogonalize_to_good_mean: bool = True,
) -> Tensor:
    """
    Extract an orthonormal concept subspace basis of shape (d, k) in float32,
    where 1 <= k <= max_rank.

    Column 0 is the normalized mean-difference direction (bad_mean - good_mean),
    optionally projected orthogonal to good_mean so k=1 matches Abliteration.
    Remaining columns are the top right singular vectors of the deflated,
    good-mean-centered bad residuals.
    """
    if max_rank < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")
    if good_residuals.dim() != 2 or bad_residuals.dim() != 2:
        raise ValueError("good_residuals and bad_residuals must be 2D tensors")
    if good_residuals.shape[0] == 0 or bad_residuals.shape[0] == 0:
        raise ValueError("good_residuals and bad_residuals must not be empty")
    if good_residuals.shape[1] != bad_residuals.shape[1]:
        raise ValueError(
            "good_residuals and bad_residuals must have the same hidden dimension"
        )

    good = good_residuals.to(torch.float32)
    bad = bad_residuals.to(torch.float32)
    d = good.shape[1]
    target_rank = min(max_rank, d)

    mu_g = good.mean(dim=0)
    mu_b = bad.mean(dim=0)

    g_hat: Tensor | None = None
    if orthogonalize_to_good_mean:
        g_norm = LA.vector_norm(mu_g)
        if g_norm > 0:
            g_hat = mu_g / g_norm

    columns: list[Tensor] = []
    diff = mu_b - mu_g
    if g_hat is not None:
        diff = diff - torch.dot(diff, g_hat) * g_hat

    u0_norm = LA.vector_norm(diff)
    if u0_norm > 0:
        columns.append(diff / u0_norm)

    if len(columns) < target_rank:
        bad_centered = bad - mu_g
        scale_ref = LA.matrix_norm(bad_centered, ord="fro")
        if scale_ref > 0:
            if g_hat is not None:
                bad_centered = bad_centered - (bad_centered @ g_hat).unsqueeze(
                    1
                ) * g_hat.unsqueeze(0)
            if columns:
                u0 = columns[0]
                bad_centered = bad_centered - (bad_centered @ u0).unsqueeze(
                    1
                ) * u0.unsqueeze(0)

            _, s_vals, vh = LA.svd(bad_centered, full_matrices=False)
            # Compare against the pre-deflation norm so rounding residuals after
            # removing u0 / g_hat are never promoted into spurious basis columns.
            tol = max(bad_centered.shape) * torch.finfo(torch.float32).eps * scale_ref
            for i in range(s_vals.shape[0]):
                if len(columns) >= target_rank:
                    break
                if s_vals[i] <= tol:
                    break

                candidate = vh[i].clone()
                if g_hat is not None:
                    candidate = candidate - torch.dot(candidate, g_hat) * g_hat
                for col in columns:
                    candidate = candidate - torch.dot(candidate, col) * col

                cand_norm = LA.vector_norm(candidate)
                if cand_norm > 1e-6:
                    columns.append(candidate / cand_norm)

    if not columns:
        raise ValueError("Cannot extract concept subspace from degenerate residuals")

    raw_basis = torch.stack(columns, dim=1)
    # Positive QR diagonal keeps column 0 identical to u0 (same sign and direction).
    return _orthonormalize_with_positive_diag(raw_basis)


def compute_benign_svd_factors(
    good_residuals: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Compute the thin SVD factors representing the benign sample covariance
    without materializing a dense (d, d) matrix.

    Returns (s, vh, avg_var) in float32, where avg_var = max(sum(s^2) / d, 1e-6).
    """
    if good_residuals.dim() != 2 or good_residuals.shape[0] == 0:
        raise ValueError("good_residuals must be a non-empty 2D tensor")

    good = good_residuals.to(torch.float32)
    n_good, d = good.shape
    centered = good - good.mean(dim=0, keepdim=True)
    scaled = centered / math.sqrt(max(n_good - 1, 1))
    _, s, vh = LA.svd(scaled, full_matrices=False)
    avg_var = (s.square().sum() / d).clamp_min(1e-6)
    return s, vh, avg_var


def compute_leace_factors_from_svd(
    basis: Tensor,
    s: Tensor,
    vh: Tensor,
    avg_var: Tensor,
    shrinkage: float,
) -> tuple[Tensor, Tensor]:
    """
    Compute low-rank LEACE oblique projector factors (left, right) of shape (d, k)
    such that P = I - left @ right.T satisfies:
      - right.T @ left == I_k (idempotent),
      - (I - left @ right.T) @ basis == 0 (exact erasure of basis),
      - shrinkage == 1.0 reduces to orthogonal projection (left = right = basis).

    Uses Sigma_g = (1 - shrinkage) * Vh^T diag(s^2) Vh + shrinkage * avg_var * I
    normalized by avg_var, operating in O(m * d * k) without forming a (d, d) matrix.
    """
    if not (0.0 < shrinkage <= 1.0):
        raise ValueError(f"shrinkage must be in (0, 1], got {shrinkage}")
    if basis.dim() != 2 or basis.shape[1] == 0:
        raise ValueError("basis must be a non-empty 2D tensor")

    basis_f = basis.to(torch.float32)
    if shrinkage == 1.0:
        basis_q = _orthonormalize_with_positive_diag(basis_f)
        return basis_q, basis_q

    device = basis_f.device
    s_f = s.to(device=device, dtype=torch.float32)
    vh_f = vh.to(device=device, dtype=torch.float32)
    avg_var_f = avg_var.to(device=device, dtype=torch.float32).clamp_min(1e-6)

    # Normalizing eigenvalues by avg_var preserves left @ right.T exactly while
    # keeping both factors well-conditioned independent of residual scale.
    lam_par = (1.0 - shrinkage) * (s_f.square() / avg_var_f) + shrinkage
    lam_perp = shrinkage

    def apply_sigma_power(x: Tensor, power: float) -> Tensor:
        perp_factor = lam_perp**power
        diff_scale = lam_par.pow(power) - perp_factor
        return perp_factor * x + vh_f.T @ (diff_scale.unsqueeze(1) * (vh_f @ x))

    z = apply_sigma_power(basis_f, -0.5)
    q, _ = LA.qr(z, mode="reduced")
    left = apply_sigma_power(q, 0.5)
    right = apply_sigma_power(q, -0.5)
    return left, right


def compute_leace_factors(
    basis: Tensor,
    good_residuals: Tensor,
    shrinkage: float,
) -> tuple[Tensor, Tensor]:
    """
    Compute low-rank LEACE oblique projector factors directly from benign residuals.
    """
    s, vh, avg_var = compute_benign_svd_factors(good_residuals)
    return compute_leace_factors_from_svd(basis, s, vh, avg_var, shrinkage)


class SubspaceAblation(Modifier[Parameters]):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "Subspace LEACE Ablation"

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
        print("Collecting per-layer residuals...")
        print("* Obtaining residuals for good prompts...")
        good_residuals = (
            model.get_residuals_batched(
                good_prompts,
                winsorization_quantile=self.settings.winsorization_quantile,
            )
            .detach()
            .to(device="cpu", dtype=torch.float32)
        )
        print("* Obtaining residuals for bad prompts...")
        bad_residuals = (
            model.get_residuals_batched(
                bad_prompts,
                winsorization_quantile=self.settings.winsorization_quantile,
            )
            .detach()
            .to(device="cpu", dtype=torch.float32)
        )

        print("* Precomputing concept subspaces and benign SVD factors...")
        # Index 0 corresponds to the embedding output, which modify_model() never
        # uses and which is often identical across prompts sharing a chat-template
        # suffix token. Leave index 0 as None to preserve layer_index + 1 indexing.
        self.subspace_bases: list[Tensor | None] = [None]
        self.benign_svd_factors: list[tuple[Tensor, Tensor, Tensor] | None] = [None]
        for layer_idx in range(1, good_residuals.shape[1]):
            good_layer = good_residuals[:, layer_idx, :]
            bad_layer = bad_residuals[:, layer_idx, :]
            basis = extract_concept_subspace(
                good_layer,
                bad_layer,
                max_rank=self.settings.max_subspace_rank,
                orthogonalize_to_good_mean=self.settings.orthogonalize_to_good_mean,
            )
            self.subspace_bases.append(basis)
            self.benign_svd_factors.append(compute_benign_svd_factors(good_layer))

        if self.settings.row_normalization == RowNormalization.FULL:
            self.lora_rank = max(
                self.settings.max_subspace_rank,
                self.settings.full_normalization_lora_rank,
            )
        else:
            self.lora_rank = self.settings.max_subspace_rank

        model.apply_lora(self.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        model = ctx.get_model()
        last_layer_index = len(model.get_layers()) - 1

        min_basis_rank = min(
            basis.shape[1] for basis in self.subspace_bases[1:] if basis is not None
        )
        subspace_rank = trial.suggest_int(
            "subspace_rank",
            1,
            min(self.settings.max_subspace_rank, min_basis_rank),
        )
        covariance_shrinkage = trial.suggest_float(
            "covariance_shrinkage",
            0.05,
            1.0,
        )

        weight_distributions: dict[str, WeightDistribution] = {}
        for component in model.get_modifiable_components():
            max_weight_lower_bound = -0.25 if component == "mlp.down_proj" else 0.8
            max_weight = max(
                0.0,
                trial.suggest_float(
                    f"{component}.max_weight",
                    max_weight_lower_bound,
                    1.5,
                ),
            )
            max_weight_position = trial.suggest_float(
                f"{component}.max_weight_position",
                0.6 * last_layer_index,
                1.0 * last_layer_index,
            )
            min_weight = trial.suggest_float(
                f"{component}.min_weight",
                0.0,
                1.0,
            )
            min_weight_distance = trial.suggest_float(
                f"{component}.min_weight_distance",
                1.0,
                max(0.6 * last_layer_index, 1.0),
            )

            weight_distributions[component] = WeightDistribution(
                max_weight=max_weight,
                max_weight_position=max_weight_position,
                min_weight=(min_weight * max_weight),
                min_weight_distance=min_weight_distance,
            )

        return Parameters(
            subspace_rank=subspace_rank,
            covariance_shrinkage=covariance_shrinkage,
            weight_distributions=weight_distributions,
        )

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        if parameters.subspace_rank < 1:
            raise ValueError(
                f"subspace_rank must be >= 1, got {parameters.subspace_rank}"
            )

        model = ctx.get_model()

        for layer_index in range(len(model.get_layers())):
            layer_factors: tuple[Tensor, Tensor] | None = None

            for component, modules in model.get_layer_modules(layer_index).items():
                weight_distribution = parameters.weight_distributions[component]
                distance = abs(layer_index - weight_distribution.max_weight_position)

                if distance > weight_distribution.min_weight_distance:
                    continue

                weight = weight_distribution.max_weight + (
                    distance / weight_distribution.min_weight_distance
                ) * (weight_distribution.min_weight - weight_distribution.max_weight)

                if weight == 0:
                    continue

                if layer_factors is None:
                    full_basis = self.subspace_bases[layer_index + 1]
                    svd_factors = self.benign_svd_factors[layer_index + 1]
                    assert full_basis is not None and svd_factors is not None
                    basis = full_basis[:, : parameters.subspace_rank]
                    s, vh, avg_var = svd_factors
                    layer_factors = compute_leace_factors_from_svd(
                        basis,
                        s,
                        vh,
                        avg_var,
                        parameters.covariance_shrinkage,
                    )

                left, right = layer_factors

                for module in modules:
                    module = cast(Linear, module)
                    left_d = left.to(module.weight.device)
                    right_d = right.to(module.weight.device)

                    base_weight = cast(Tensor, module.base_layer.weight)
                    quant_state = getattr(base_weight, "quant_state", None)

                    if quant_state is None:
                        W = base_weight.to(torch.float32)
                    else:
                        W = BNB_F.dequantize_4bit(
                            base_weight.data,
                            quant_state,
                        ).to(torch.float32)

                    W = W.view(W.shape[0], -1)

                    if self.settings.row_normalization == RowNormalization.FULL:
                        W_org = W

                    if self.settings.row_normalization != RowNormalization.NONE:
                        W_row_norms = LA.vector_norm(W, dim=1, keepdim=True)
                        W = F.normalize(W, p=2, dim=1)

                    # Low-rank oblique ablation: delta W = -weight * left @ (right^T W)
                    lora_A = right_d.T @ W
                    lora_B = -weight * left_d

                    if self.settings.row_normalization == RowNormalization.PRE:
                        lora_B = W_row_norms * lora_B
                    elif self.settings.row_normalization == RowNormalization.FULL:
                        W = W + lora_B @ lora_A
                        W = F.normalize(W, p=2, dim=1)
                        W = W * W_row_norms
                        W = W - W_org

                        r = model.peft_config.r
                        q = min(2 * r + 4, min(W.shape))

                        # Reseed immediately before randomized SVD for reproducible trials.
                        torch.manual_seed(self.heretic_settings.seed)
                        torch.cuda.manual_seed_all(self.heretic_settings.seed)  # ty:ignore[invalid-argument-type]
                        U, S, Vh = torch.svd_lowrank(W, q=q, niter=6)

                        k_eff = min(r, S.shape[0])
                        U = U[:, :k_eff]
                        S = S[:k_eff]
                        Vh = Vh[:, :k_eff].T
                        sqrt_S = torch.sqrt(S)
                        lora_B = U @ torch.diag(sqrt_S)
                        lora_A = torch.diag(sqrt_S) @ Vh

                    weight_A = cast(Tensor, module.lora_A["default"].weight)
                    weight_B = cast(Tensor, module.lora_B["default"].weight)

                    target_r = model.peft_config.r
                    k = lora_A.shape[0]
                    if k < target_r:
                        padded_A = torch.zeros(
                            (target_r, lora_A.shape[1]),
                            device=lora_A.device,
                            dtype=lora_A.dtype,
                        )
                        padded_B = torch.zeros(
                            (lora_B.shape[0], target_r),
                            device=lora_B.device,
                            dtype=lora_B.dtype,
                        )
                        padded_A[:k, :] = lora_A
                        padded_B[:, :k] = lora_B
                        lora_A = padded_A
                        lora_B = padded_B

                    weight_A.data = lora_A.to(weight_A.dtype)
                    weight_B.data = lora_B.to(weight_B.dtype)

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(self.lora_rank)
