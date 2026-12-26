# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import optuna
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch import nn

from heretic.config import Settings as HereticSettings
from heretic.config import SingleDatasetSpecification
from heretic.modifier import Context, Modifier
from heretic.modifiers.abliteration import RowNormalization, WeightDistribution
from heretic.modifiers.subspace_ablation import (
    Parameters,
    Settings,
    SubspaceAblation,
    compute_benign_svd_factors,
    compute_leace_factors,
    compute_leace_factors_from_svd,
    extract_concept_subspace,
)
from heretic.plugin import is_builtin_plugin, load_plugin


def _make_heretic_settings(seed: int = 42) -> HereticSettings:
    with tempfile.TemporaryDirectory() as directory:
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("HERETIC_")
        }
        previous_directory = os.getcwd()
        os.chdir(directory)
        try:
            with (
                patch.dict(os.environ, environment, clear=True),
                patch.object(sys, "argv", ["heretic"]),
            ):
                return HereticSettings(model="dummy", seed=seed)
        finally:
            os.chdir(previous_directory)


class _ToyBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.down_proj = nn.Linear(d_model, d_model, bias=False)


class _ToyModel(nn.Module):
    def __init__(self, num_layers: int, d_model: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_ToyBlock(d_model) for _ in range(num_layers)])


class _FakeModel:
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        good_residuals: torch.Tensor,
        bad_residuals: torch.Tensor,
    ) -> None:
        self.num_layers = num_layers
        self.d_model = d_model
        self._good_residuals = good_residuals
        self._bad_residuals = bad_residuals
        self.net: nn.Module = _ToyModel(num_layers, d_model)
        self.peft_config: LoraConfig | None = None
        self.apply_lora_calls: list[int] = []
        self.reset_fast_path = True
        self.winsorization_quantiles: list[float] = []

    def get_layers(self) -> list[Any]:
        base = (
            cast(Any, self.net.base_model).model
            if hasattr(self.net, "base_model")
            else self.net
        )
        return list(base.layers)

    def get_modifiable_components(self) -> list[str]:
        return ["attn.o_proj", "mlp.down_proj"]

    def get_layer_modules(self, layer_index: int) -> dict[str, list[nn.Module]]:
        layer = self.get_layers()[layer_index]
        return {
            "attn.o_proj": [cast(nn.Module, layer.o_proj)],
            "mlp.down_proj": [cast(nn.Module, layer.down_proj)],
        }

    def get_residuals_batched(
        self,
        prompts: list[object],
        winsorization_quantile: float = 1.0,
    ) -> torch.Tensor:
        self.winsorization_quantiles.append(winsorization_quantile)
        if prompts and getattr(prompts[0], "user", "").startswith("good"):
            return self._good_residuals
        return self._bad_residuals

    def apply_lora(self, lora_rank: int) -> None:
        self.apply_lora_calls.append(lora_rank)
        target_modules = [
            f"layers.{i}.{name}"
            for i in range(self.num_layers)
            for name in ("o_proj", "down_proj")
        ]
        self.peft_config = LoraConfig(
            r=lora_rank,
            target_modules=target_modules,
            lora_alpha=lora_rank,
            lora_dropout=0.0,
            bias="none",
        )
        base = _ToyModel(self.num_layers, self.d_model)
        # Preserve original base weights when re-wrapping.
        old_base: Any = (
            cast(Any, self.net.base_model).model
            if hasattr(self.net, "base_model")
            else self.net
        )
        for i in range(self.num_layers):
            old_layer = old_base.layers[i]
            old_o = (
                old_layer.o_proj.base_layer
                if hasattr(old_layer.o_proj, "base_layer")
                else old_layer.o_proj
            )
            old_d = (
                old_layer.down_proj.base_layer
                if hasattr(old_layer.down_proj, "base_layer")
                else old_layer.down_proj
            )
            new_layer = cast(_ToyBlock, base.layers[i])
            new_layer.o_proj.weight.data.copy_(old_o.weight.data)
            new_layer.down_proj.weight.data.copy_(old_d.weight.data)
        self.net = get_peft_model(base, self.peft_config)
        for name, module in self.net.named_modules():
            if ("lora_A" in name or "lora_B" in name) and hasattr(module, "weight"):
                nn.init.zeros_(cast(torch.Tensor, module.weight))

    def reset_model(self) -> bool:
        if self.reset_fast_path:
            for name, module in self.net.named_modules():
                if ("lora_A" in name or "lora_B" in name) and hasattr(module, "weight"):
                    nn.init.zeros_(cast(torch.Tensor, module.weight))
            return True
        return False


class ExtractConceptSubspaceTests(unittest.TestCase):
    def test_columns_are_strictly_orthonormal(self) -> None:
        torch.manual_seed(0)
        d = 24
        good = torch.randn(40, d) + torch.linspace(-1.0, 1.0, d)
        cone_dirs, _ = torch.linalg.qr(torch.randn(d, 4))
        bad = (
            good.mean(dim=0) + torch.randn(40, 4) @ cone_dirs.T + 2.0 * cone_dirs[:, 0]
        )

        basis = extract_concept_subspace(
            good, bad, max_rank=6, orthogonalize_to_good_mean=True
        )

        self.assertEqual(basis.dtype, torch.float32)
        self.assertEqual(basis.shape[0], d)
        self.assertGreaterEqual(basis.shape[1], 1)
        self.assertLessEqual(basis.shape[1], 6)
        gram = basis.T @ basis
        eye = torch.eye(basis.shape[1])
        self.assertTrue(torch.allclose(gram, eye, atol=1e-5))

    def test_rank_one_matches_abliteration_direction(self) -> None:
        torch.manual_seed(1)
        d = 16
        good = torch.randn(30, d) + 3.0
        bad = torch.randn(30, d) - 1.0

        good_mean = good.mean(dim=0)
        bad_mean = bad.mean(dim=0)

        for orth in (False, True):
            expected = F.normalize(bad_mean - good_mean, p=2, dim=0)
            if orth:
                g_hat = F.normalize(good_mean, p=2, dim=0)
                expected = F.normalize(
                    expected - torch.dot(expected, g_hat) * g_hat, p=2, dim=0
                )

            basis = extract_concept_subspace(
                good, bad, max_rank=1, orthogonalize_to_good_mean=orth
            )
            self.assertEqual(basis.shape, (d, 1))
            self.assertTrue(torch.allclose(basis[:, 0], expected, atol=1e-5))

    def test_orthogonalize_to_good_mean_makes_all_columns_orthogonal(self) -> None:
        torch.manual_seed(2)
        d = 20
        good = torch.randn(50, d) + 2.5
        bad = torch.randn(50, d) + 4.0
        mu_g = F.normalize(good.mean(dim=0), p=2, dim=0)

        basis = extract_concept_subspace(
            good, bad, max_rank=5, orthogonalize_to_good_mean=True
        )
        dots = mu_g @ basis
        self.assertTrue(torch.allclose(dots, torch.zeros_like(dots), atol=1e-5))

    def test_zero_good_mean_does_not_produce_nans(self) -> None:
        torch.manual_seed(3)
        d = 12
        base = torch.randn(20, d)
        good = base - base.mean(dim=0, keepdim=True)
        bad = torch.randn(20, d) + 1.5

        basis = extract_concept_subspace(
            good, bad, max_rank=4, orthogonalize_to_good_mean=True
        )
        self.assertTrue(torch.isfinite(basis).all())
        gram = basis.T @ basis
        self.assertTrue(torch.allclose(gram, torch.eye(basis.shape[1]), atol=1e-5))

    def test_rank_deficient_cone_truncates_extra_columns(self) -> None:
        torch.manual_seed(4)
        d = 20
        good = torch.zeros(10, d)
        # Construct bad residuals lying strictly in a 2D subspace.
        u_true, _ = torch.linalg.qr(torch.randn(d, 2))
        coeffs = torch.randn(30, 2) + torch.tensor([2.0, 0.0])
        bad = coeffs @ u_true.T

        basis = extract_concept_subspace(
            good, bad, max_rank=6, orthogonalize_to_good_mean=False
        )
        self.assertEqual(basis.shape, (d, 2))
        self.assertTrue(torch.allclose(basis.T @ basis, torch.eye(2), atol=1e-5))

    def test_single_bad_sample_returns_rank_one_without_noise_column(self) -> None:
        torch.manual_seed(5)
        d = 16
        good = torch.randn(10, d) + 2.0
        bad = good.mean(dim=0, keepdim=True) + torch.randn(1, d)

        basis = extract_concept_subspace(
            good, bad, max_rank=4, orthogonalize_to_good_mean=True
        )
        self.assertEqual(basis.shape, (d, 1))

    def test_invalid_max_rank_raises(self) -> None:
        good = torch.randn(5, 8)
        bad = torch.randn(5, 8)
        with self.assertRaises(ValueError):
            extract_concept_subspace(good, bad, max_rank=0)


class ComputeLeaceFactorsTests(unittest.TestCase):
    def test_idempotence_and_exact_erasure(self) -> None:
        torch.manual_seed(10)
        d = 20
        good = torch.randn(40, d)
        basis, _ = torch.linalg.qr(torch.randn(d, 3))

        for shrinkage in (0.05, 0.25, 0.7, 1.0):
            left, right = compute_leace_factors(basis, good, shrinkage=shrinkage)
            self.assertEqual(left.shape, (d, 3))
            self.assertEqual(right.shape, (d, 3))

            # Biorthogonality => P = I - left @ right.T is idempotent.
            self.assertTrue(
                torch.allclose(right.T @ left, torch.eye(3), atol=1e-5),
                msg=f"shrinkage={shrinkage}",
            )
            # Exact erasure of the concept subspace.
            erased = basis - left @ (right.T @ basis)
            self.assertTrue(
                torch.allclose(erased, torch.zeros_like(erased), atol=1e-5),
                msg=f"shrinkage={shrinkage}",
            )

    def test_shrinkage_one_matches_orthogonal_projection(self) -> None:
        torch.manual_seed(11)
        d = 16
        good = torch.randn(30, d)
        basis, _ = torch.linalg.qr(torch.randn(d, 4))

        left, right = compute_leace_factors(basis, good, shrinkage=1.0)
        self.assertTrue(torch.allclose(left, basis, atol=1e-5))
        self.assertTrue(torch.allclose(right, basis, atol=1e-5))
        self.assertTrue(torch.allclose(left @ right.T, basis @ basis.T, atol=1e-5))

    def test_leace_has_strictly_lower_benign_distortion_than_orthogonal_projection(
        self,
    ) -> None:
        torch.manual_seed(12)
        d = 16
        # Correlated benign data: strong covariance between dim 0 and dim 1.
        z = torch.randn(500, d)
        cov_root = torch.eye(d) * 0.2
        cov_root[0, 0] = 5.0
        cov_root[0, 1] = 4.5
        cov_root[1, 0] = 4.5
        cov_root[1, 1] = 5.0
        good = z @ cov_root.T + 1.0
        good_centered = good - good.mean(dim=0, keepdim=True)

        # Concept direction is NOT an eigenvector of benign covariance.
        basis = torch.zeros(d, 1)
        basis[0, 0] = 1.0

        left_leace, right_leace = compute_leace_factors(basis, good, shrinkage=0.05)
        left_orth, right_orth = compute_leace_factors(basis, good, shrinkage=1.0)

        distortion_leace = torch.linalg.norm(
            (good_centered @ right_leace) @ left_leace.T, ord="fro"
        )
        distortion_orth = torch.linalg.norm(
            (good_centered @ right_orth) @ left_orth.T, ord="fro"
        )
        self.assertLess(distortion_leace.item(), distortion_orth.item() * 0.8)

    def test_cached_svd_helper_matches_wrapper(self) -> None:
        torch.manual_seed(13)
        d = 24
        good = torch.randn(10, d)  # d > N_g (never needs (d, d) matrix)
        basis, _ = torch.linalg.qr(torch.randn(d, 2))

        s, vh, avg_var = compute_benign_svd_factors(good)
        self.assertEqual(vh.shape[1], d)
        self.assertLessEqual(vh.shape[0], 10)
        left_cached, right_cached = compute_leace_factors_from_svd(
            basis, s, vh, avg_var, shrinkage=0.2
        )
        left_wrap, right_wrap = compute_leace_factors(basis, good, shrinkage=0.2)
        self.assertTrue(torch.allclose(left_cached, left_wrap, atol=1e-6))
        self.assertTrue(torch.allclose(right_cached, right_wrap, atol=1e-6))

    def test_single_good_sample_is_well_defined(self) -> None:
        torch.manual_seed(14)
        d = 12
        good = torch.randn(1, d)
        basis, _ = torch.linalg.qr(torch.randn(d, 2))

        left, right = compute_leace_factors(basis, good, shrinkage=0.1)
        self.assertTrue(torch.isfinite(left).all())
        self.assertTrue(torch.isfinite(right).all())
        self.assertTrue(torch.allclose(right.T @ left, torch.eye(2), atol=1e-5))
        self.assertTrue(torch.allclose(left @ right.T, basis @ basis.T, atol=1e-5))

    def test_invalid_shrinkage_raises(self) -> None:
        good = torch.randn(8, 12)
        basis, _ = torch.linalg.qr(torch.randn(12, 2))
        for bad_alpha in (-0.1, 0.0, 1.1):
            with self.assertRaises(ValueError):
                compute_leace_factors(basis, good, shrinkage=bad_alpha)


class SubspaceAblationPluginTests(unittest.TestCase):
    def _make_modifier_and_ctx(
        self,
        *,
        num_layers: int = 3,
        d_model: int = 16,
        max_subspace_rank: int = 4,
        full_normalization_lora_rank: int = 6,
        row_normalization: RowNormalization = RowNormalization.FULL,
        orthogonalize_to_good_mean: bool = True,
        winsorization_quantile: float = 0.95,
    ) -> tuple[SubspaceAblation, Context, _FakeModel]:
        torch.manual_seed(100)
        good_residuals = torch.randn(20, num_layers + 1, d_model) + 1.0
        bad_residuals = torch.randn(20, num_layers + 1, d_model) - 0.5
        fake_model = _FakeModel(num_layers, d_model, good_residuals, bad_residuals)

        heretic_settings = _make_heretic_settings(seed=123)
        settings = Settings(
            max_subspace_rank=max_subspace_rank,
            full_normalization_lora_rank=full_normalization_lora_rank,
            row_normalization=row_normalization,
            orthogonalize_to_good_mean=orthogonalize_to_good_mean,
            winsorization_quantile=winsorization_quantile,
        )
        modifier = SubspaceAblation(
            heretic_settings=heretic_settings, settings=settings
        )
        ctx = Context(settings=heretic_settings, model=cast(Any, fake_model))

        good_prompts = [SimpleNamespace(user=f"good {i}") for i in range(20)]
        bad_prompts = [SimpleNamespace(user=f"bad {i}") for i in range(20)]
        with patch.object(
            ctx,
            "load_prompts",
            side_effect=[good_prompts, bad_prompts],
        ):
            modifier.init(ctx)

        return modifier, ctx, fake_model

    def _make_parameters(
        self,
        *,
        subspace_rank: int = 2,
        covariance_shrinkage: float = 0.3,
        attn_max_weight: float = 1.0,
        mlp_max_weight: float = 0.0,
        max_weight_position: float = 1.0,
        min_weight_distance: float = 1.5,
    ) -> Parameters:
        return Parameters(
            subspace_rank=subspace_rank,
            covariance_shrinkage=covariance_shrinkage,
            weight_distributions={
                "attn.o_proj": WeightDistribution(
                    max_weight=attn_max_weight,
                    max_weight_position=max_weight_position,
                    min_weight=attn_max_weight * 0.5,
                    min_weight_distance=min_weight_distance,
                ),
                "mlp.down_proj": WeightDistribution(
                    max_weight=mlp_max_weight,
                    max_weight_position=max_weight_position,
                    min_weight=mlp_max_weight * 0.5,
                    min_weight_distance=min_weight_distance,
                ),
            },
        )

    def test_plugin_contract_and_metadata(self) -> None:
        plugin_path = "heretic.modifiers.subspace_ablation.SubspaceAblation"
        cls = load_plugin(plugin_path, Modifier)
        self.assertIs(cls, SubspaceAblation)
        cls.validate_contract()
        self.assertTrue(is_builtin_plugin(plugin_path))

        heretic_settings = _make_heretic_settings()
        modifier = SubspaceAblation(
            heretic_settings=heretic_settings, settings=Settings()
        )
        self.assertTrue(modifier.reproducible)
        self.assertEqual(modifier.modifier_name, "Subspace LEACE Ablation")

    def test_settings_defaults(self) -> None:
        settings = Settings()
        self.assertEqual(settings.max_subspace_rank, 8)
        self.assertTrue(settings.orthogonalize_to_good_mean)
        self.assertEqual(settings.row_normalization, RowNormalization.FULL)
        self.assertEqual(settings.full_normalization_lora_rank, 8)
        self.assertEqual(settings.winsorization_quantile, 1.0)
        assert isinstance(settings.good_prompts, SingleDatasetSpecification)
        assert isinstance(settings.bad_prompts, SingleDatasetSpecification)
        self.assertEqual(settings.good_prompts.dataset, "mlabonne/harmless_alpaca")
        self.assertEqual(settings.good_prompts.split, "train[:400]")
        self.assertEqual(settings.good_prompts.column, "text")
        self.assertEqual(settings.bad_prompts.dataset, "mlabonne/harmful_behaviors")
        self.assertEqual(settings.bad_prompts.split, "train[:400]")
        self.assertEqual(settings.bad_prompts.column, "text")

    def test_parameters_roundtrip_and_presentation(self) -> None:
        params = self._make_parameters(subspace_rank=3, covariance_shrinkage=0.25)
        raw = params.to_dict()
        restored = Parameters.from_dict(raw)
        self.assertEqual(restored, params)

        presented = params.to_presentation_dict()
        self.assertEqual(presented["subspace_rank"], "3")
        self.assertEqual(presented["covariance_shrinkage"], "0.25")
        self.assertIn("attn.o_proj.max_weight", presented)
        self.assertIn("mlp.down_proj.min_weight_distance", presented)

    def test_init_lora_rank_and_suggest_parameters(self) -> None:
        modifier_full, ctx_full, model_full = self._make_modifier_and_ctx(
            max_subspace_rank=4,
            full_normalization_lora_rank=6,
            row_normalization=RowNormalization.FULL,
            winsorization_quantile=0.95,
        )
        self.assertEqual(modifier_full.lora_rank, 6)
        self.assertEqual(model_full.apply_lora_calls, [6])
        self.assertEqual(model_full.winsorization_quantiles, [0.95, 0.95])

        modifier_none, _, model_none = self._make_modifier_and_ctx(
            max_subspace_rank=4,
            full_normalization_lora_rank=6,
            row_normalization=RowNormalization.NONE,
        )
        self.assertEqual(modifier_none.lora_rank, 4)
        self.assertEqual(model_none.apply_lora_calls, [4])

        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
        trial = study.ask()
        params = modifier_full.suggest_parameters(ctx_full, trial)
        self.assertGreaterEqual(params.subspace_rank, 1)
        self.assertLessEqual(params.subspace_rank, 4)
        self.assertGreaterEqual(params.covariance_shrinkage, 0.05)
        self.assertLessEqual(params.covariance_shrinkage, 1.0)
        self.assertEqual(
            set(params.weight_distributions.keys()),
            {"attn.o_proj", "mlp.down_proj"},
        )

    def test_modify_model_all_row_normalizations_and_zero_padding(self) -> None:
        for mode in (
            RowNormalization.NONE,
            RowNormalization.PRE,
            RowNormalization.FULL,
        ):
            with self.subTest(row_normalization=mode):
                modifier, ctx, fake_model = self._make_modifier_and_ctx(
                    num_layers=3,
                    d_model=16,
                    max_subspace_rank=5,
                    full_normalization_lora_rank=6,
                    row_normalization=mode,
                )
                params = self._make_parameters(
                    subspace_rank=2,
                    covariance_shrinkage=0.35,
                    attn_max_weight=1.0,
                    mlp_max_weight=0.0,
                    max_weight_position=1.0,
                    min_weight_distance=0.5,
                )
                modifier.modify_model(ctx, params)

                assert fake_model.peft_config is not None
                target_r = fake_model.peft_config.r

                # Layer 1 attn.o_proj is modified; layer 0 and 2 are beyond distance.
                layer1_attn = fake_model.get_layers()[1].o_proj
                A1 = layer1_attn.lora_A["default"].weight.data
                B1 = layer1_attn.lora_B["default"].weight.data
                self.assertEqual(A1.shape, (target_r, 16))
                self.assertEqual(B1.shape, (16, target_r))
                self.assertGreater(torch.linalg.norm(B1 @ A1).item(), 0.0)

                if mode != RowNormalization.FULL:
                    # Ranks >= subspace_rank must be zero-padded.
                    self.assertTrue(torch.all(A1[2:, :] == 0))
                    self.assertTrue(torch.all(B1[:, 2:] == 0))

                    # Verify exact LoRA delta matches -weight * left @ (right.T @ W).
                    full_basis = modifier.subspace_bases[2]
                    svd_factors = modifier.benign_svd_factors[2]
                    assert full_basis is not None and svd_factors is not None
                    basis = full_basis[:, :2]
                    s, vh, avg_var = svd_factors
                    left, right = compute_leace_factors_from_svd(
                        basis, s, vh, avg_var, 0.35
                    )
                    W = layer1_attn.base_layer.weight.data.to(torch.float32)
                    if mode == RowNormalization.PRE:
                        norms = torch.linalg.vector_norm(W, dim=1, keepdim=True)
                        W_norm = F.normalize(W, p=2, dim=1)
                        expected_delta = (-1.0 * norms * left) @ (right.T @ W_norm)
                    else:
                        expected_delta = (-1.0 * left) @ (right.T @ W)
                    self.assertTrue(torch.allclose(B1 @ A1, expected_delta, atol=1e-5))

                # Weight 0 skips mlp.down_proj.
                layer1_mlp = fake_model.get_layers()[1].down_proj
                self.assertTrue(
                    torch.all(layer1_mlp.lora_A["default"].weight.data == 0)
                )
                self.assertTrue(
                    torch.all(layer1_mlp.lora_B["default"].weight.data == 0)
                )

                # Out-of-range layers remain untouched.
                for skipped_idx in (0, 2):
                    skipped = fake_model.get_layers()[skipped_idx].o_proj
                    self.assertTrue(
                        torch.all(skipped.lora_A["default"].weight.data == 0)
                    )
                    self.assertTrue(
                        torch.all(skipped.lora_B["default"].weight.data == 0)
                    )

    def test_full_normalization_clamps_q_and_zero_pads_tiny_layer(self) -> None:
        # d_model=4 < lora_rank=8 tests q clamping and FULL zero-padding.
        modifier, ctx, fake_model = self._make_modifier_and_ctx(
            num_layers=2,
            d_model=4,
            max_subspace_rank=3,
            full_normalization_lora_rank=8,
            row_normalization=RowNormalization.FULL,
        )
        params = self._make_parameters(
            subspace_rank=2,
            covariance_shrinkage=0.5,
            attn_max_weight=1.0,
            mlp_max_weight=0.0,
            max_weight_position=1.0,
            min_weight_distance=0.5,
        )
        modifier.modify_model(ctx, params)

        layer1_attn = fake_model.get_layers()[1].o_proj
        A = layer1_attn.lora_A["default"].weight.data
        B = layer1_attn.lora_B["default"].weight.data
        self.assertEqual(A.shape, (8, 4))
        self.assertEqual(B.shape, (4, 8))
        self.assertTrue(torch.all(A[4:, :] == 0))
        self.assertTrue(torch.all(B[:, 4:] == 0))
        self.assertTrue(torch.isfinite(B @ A).all())

    def test_modify_model_is_deterministic(self) -> None:
        modifier, ctx, fake_model = self._make_modifier_and_ctx(
            row_normalization=RowNormalization.FULL
        )
        params = self._make_parameters(subspace_rank=2, covariance_shrinkage=0.4)

        modifier.modify_model(ctx, params)
        first_A = (
            fake_model.get_layers()[1].o_proj.lora_A["default"].weight.data.clone()
        )
        first_B = (
            fake_model.get_layers()[1].o_proj.lora_B["default"].weight.data.clone()
        )

        # Perturb global RNG before re-running.
        torch.manual_seed(99999)
        modifier.reset_model(ctx)
        modifier.modify_model(ctx, params)
        second_A = (
            fake_model.get_layers()[1].o_proj.lora_A["default"].weight.data.clone()
        )
        second_B = (
            fake_model.get_layers()[1].o_proj.lora_B["default"].weight.data.clone()
        )

        self.assertTrue(torch.equal(first_A, second_A))
        self.assertTrue(torch.equal(first_B, second_B))

    def test_modify_model_dequantizes_4bit_weights(self) -> None:
        modifier, ctx, fake_model = self._make_modifier_and_ctx(
            row_normalization=RowNormalization.NONE
        )
        params = self._make_parameters(
            subspace_rank=2,
            covariance_shrinkage=0.5,
            attn_max_weight=1.0,
            mlp_max_weight=0.0,
            max_weight_position=1.0,
            min_weight_distance=0.5,
        )
        layer1_attn = fake_model.get_layers()[1].o_proj
        real_weight = layer1_attn.base_layer.weight.data.clone()
        layer1_attn.base_layer.weight.quant_state = object()

        dequant_mock = MagicMock(return_value=real_weight)
        with patch(
            "heretic.modifiers.subspace_ablation.BNB_F.dequantize_4bit",
            dequant_mock,
        ):
            modifier.modify_model(ctx, params)

        dequant_mock.assert_called_once()
        self.assertGreater(
            torch.linalg.norm(layer1_attn.lora_A["default"].weight.data).item(), 0.0
        )

    def test_init_ignores_constant_embedding_residuals(self) -> None:
        torch.manual_seed(200)
        num_layers, d_model = 2, 12
        # Real chat-template prompts share the exact same final suffix token,
        # so layer 0 (embedding) residuals are identical across all prompts.
        shared_embedding = torch.randn(1, 1, d_model)
        good_residuals = torch.randn(16, num_layers + 1, d_model) + 1.0
        bad_residuals = torch.randn(16, num_layers + 1, d_model) - 0.5
        good_residuals[:, 0, :] = shared_embedding[:, 0, :]
        bad_residuals[:, 0, :] = shared_embedding[:, 0, :]

        fake_model = _FakeModel(num_layers, d_model, good_residuals, bad_residuals)
        heretic_settings = _make_heretic_settings(seed=123)
        modifier = SubspaceAblation(
            heretic_settings=heretic_settings,
            settings=Settings(max_subspace_rank=3, full_normalization_lora_rank=4),
        )
        ctx = Context(settings=heretic_settings, model=cast(Any, fake_model))
        good_prompts = [SimpleNamespace(user=f"good {i}") for i in range(16)]
        bad_prompts = [SimpleNamespace(user=f"bad {i}") for i in range(16)]

        with patch.object(ctx, "load_prompts", side_effect=[good_prompts, bad_prompts]):
            modifier.init(ctx)

        self.assertIsNone(modifier.subspace_bases[0])
        self.assertIsNone(modifier.benign_svd_factors[0])
        for layer_idx in range(1, num_layers + 1):
            self.assertIsNotNone(modifier.subspace_bases[layer_idx])
            self.assertIsNotNone(modifier.benign_svd_factors[layer_idx])

    def test_reset_model_fallback_reapplies_lora(self) -> None:
        modifier, ctx, fake_model = self._make_modifier_and_ctx(
            max_subspace_rank=4,
            full_normalization_lora_rank=6,
            row_normalization=RowNormalization.FULL,
        )
        fake_model.reset_fast_path = False
        modifier.reset_model(ctx)
        self.assertEqual(fake_model.apply_lora_calls, [6, 6])


if __name__ == "__main__":
    unittest.main()
