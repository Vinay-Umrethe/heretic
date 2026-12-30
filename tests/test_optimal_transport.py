# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import optuna
import torch
import torch.linalg as LA
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import Tensor, nn

from heretic.config import Settings as HereticSettings
from heretic.modifier import Modifier
from heretic.plugin import Context, is_builtin_plugin, load_plugin

PLUGIN_PATH = "heretic.modifiers.optimal_transport.OptimalTransport"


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


def _make_lora_linear(
    d_in: int,
    d_out: int,
    r: int,
    *,
    dtype: torch.dtype = torch.float32,
) -> LoraLinear:
    base = nn.Linear(d_in, d_out, bias=False, dtype=dtype)
    config = LoraConfig(r=r, lora_alpha=r)
    module = LoraLinear(base, adapter_name="default", config=config, r=r, lora_alpha=r)
    nn.init.zeros_(cast(Tensor, module.lora_A["default"].weight))
    nn.init.zeros_(cast(Tensor, module.lora_B["default"].weight))
    return module


class _FakeModel:
    def __init__(
        self,
        *,
        num_layers: int,
        d_in: int,
        d_out: int,
        good_residuals: Tensor,
        bad_residuals: Tensor,
        fast_reset: bool = True,
    ) -> None:
        self.num_layers = num_layers
        self.d_in = d_in
        self.d_out = d_out
        self.good_residuals = good_residuals
        self.bad_residuals = bad_residuals
        self.fast_reset = fast_reset
        self.peft_config = SimpleNamespace(r=0)
        self.apply_lora_calls: list[int] = []
        self.reset_model_calls = 0
        self.residual_calls: list[tuple[list[object], float]] = []
        self.layer_modules: list[dict[str, list[LoraLinear]]] = []
        self.layers = nn.ModuleList([nn.Identity() for _ in range(num_layers)])
        self._build_modules(r=1)

    def _build_modules(self, r: int) -> None:
        gen = torch.Generator().manual_seed(123)
        self.layer_modules = []
        for _ in range(self.num_layers):
            proj = _make_lora_linear(self.d_in, self.d_out, r=r)
            cast(Tensor, proj.base_layer.weight).data.copy_(
                torch.randn(self.d_out, self.d_in, generator=gen) * 0.5
            )
            self.layer_modules.append({"attn.o_proj": [proj]})

    def get_layers(self) -> nn.ModuleList:
        return self.layers

    def get_layer_modules(self, layer_index: int) -> dict[str, list[LoraLinear]]:
        return self.layer_modules[layer_index]

    def get_residuals_batched(
        self,
        prompts: list[object],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        self.residual_calls.append((prompts, winsorization_quantile))
        if len(self.residual_calls) % 2 == 1:
            return self.good_residuals.clone()
        return self.bad_residuals.clone()

    def apply_lora(self, r: int) -> None:
        self.apply_lora_calls.append(r)
        self.peft_config = SimpleNamespace(r=r)
        self._build_modules(r=r)

    def reset_model(self) -> bool:
        self.reset_model_calls += 1
        if not self.fast_reset:
            return False
        for layer_map in self.layer_modules:
            for modules in layer_map.values():
                for module in modules:
                    nn.init.zeros_(cast(Tensor, module.lora_A["default"].weight))
                    nn.init.zeros_(cast(Tensor, module.lora_B["default"].weight))
        return True


class _FakeContext(Context):
    def __init__(self, settings: HereticSettings, model: _FakeModel) -> None:
        self._settings = settings
        self._model = model  # type: ignore[assignment]
        self._responses_cache = {}
        self.loaded_specs: list[object] = []

    def get_model(self):  # type: ignore[override]
        return self._model

    def load_prompts(self, specification):  # type: ignore[override]
        self.loaded_specs.append(specification)
        return [f"prompt-{len(self.loaded_specs)}"]


def _empirical_cov(x: Tensor, eps: float) -> Tensor:
    centered = x - x.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / (x.shape[0] - 1)
    return 0.5 * (cov + cov.T) + eps * torch.eye(cov.shape[0], dtype=cov.dtype)


class OptimalTransportMathTests(unittest.TestCase):
    def test_symmetric_matrix_sqrt_roundtrip_and_clamping(self) -> None:
        from heretic.modifiers.optimal_transport import symmetric_matrix_sqrt

        torch.manual_seed(0)
        raw = torch.randn(5, 5, dtype=torch.float32)
        spd = raw @ raw.T + 0.1 * torch.eye(5)

        sqrt_m, inv_sqrt_m = symmetric_matrix_sqrt(spd, eps=1e-6)

        self.assertTrue(torch.allclose(sqrt_m, sqrt_m.T, atol=1e-5))
        self.assertTrue(torch.allclose(inv_sqrt_m, inv_sqrt_m.T, atol=1e-5))
        self.assertTrue(torch.allclose(sqrt_m @ sqrt_m, spd, atol=1e-4, rtol=1e-4))
        self.assertTrue(
            torch.allclose(
                sqrt_m @ inv_sqrt_m,
                torch.eye(5),
                atol=1e-4,
                rtol=1e-4,
            )
        )

        # Negative / zero eigenvalue is clamped to eps.
        indefinite = torch.diag(torch.tensor([-2.0, 0.0, 4.0]))
        sqrt_ind, inv_sqrt_ind = symmetric_matrix_sqrt(indefinite, eps=1e-4)
        self.assertTrue(torch.isfinite(sqrt_ind).all())
        self.assertTrue(torch.isfinite(inv_sqrt_ind).all())
        self.assertGreater(LA.eigvalsh(sqrt_ind).min().item(), 0.0)

    def test_pca_basis_orthonormal_and_rank_caps(self) -> None:
        from heretic.modifiers.optimal_transport import compute_pca_basis

        torch.manual_seed(1)
        good = torch.randn(20, 12)
        bad = torch.randn(15, 12) + 2.0

        basis = compute_pca_basis(good, bad, max_rank=6)
        self.assertEqual(basis.shape, (12, 6))
        self.assertTrue(torch.allclose(basis.T @ basis, torch.eye(6), atol=1e-5))

        # Capped by d.
        small_d_good = torch.randn(10, 4)
        small_d_bad = torch.randn(10, 4)
        basis_d = compute_pca_basis(small_d_good, small_d_bad, max_rank=8)
        self.assertEqual(basis_d.shape, (4, 4))
        self.assertTrue(torch.allclose(basis_d.T @ basis_d, torch.eye(4), atol=1e-5))

        # Capped by max(total_samples - 1, 1).
        few_good = torch.randn(2, 10)
        few_bad = torch.randn(2, 10)
        basis_n = compute_pca_basis(few_good, few_bad, max_rank=8)
        self.assertEqual(basis_n.shape, (10, 3))
        self.assertTrue(torch.allclose(basis_n.T @ basis_n, torch.eye(3), atol=1e-5))

        # Single total sample: rank 1, orthonormal, finite.
        one_good = torch.randn(1, 7)
        zero_bad = torch.zeros(0, 7)
        basis_one = compute_pca_basis(one_good, zero_bad, max_rank=5)
        self.assertEqual(basis_one.shape, (7, 1))
        self.assertTrue(torch.isfinite(basis_one).all())
        self.assertTrue(
            torch.allclose(basis_one.T @ basis_one, torch.eye(1), atol=1e-5)
        )

    def test_gaussian_ot_map_transports_covariance_and_is_spd(self) -> None:
        from heretic.modifiers.optimal_transport import (
            compute_gaussian_ot_map,
            compute_pca_basis,
        )

        torch.manual_seed(2)
        d, r = 10, 4
        reg = 1e-2
        cov_factor_g = torch.randn(d, d) * 0.4
        cov_factor_b = torch.randn(d, d) * 0.7
        good = torch.randn(80, d) @ cov_factor_g.T + 1.5
        bad = torch.randn(70, d) @ cov_factor_b.T - 0.5

        basis = compute_pca_basis(good, bad, max_rank=r)
        ot_map = compute_gaussian_ot_map(good, bad, basis, regularization=reg)

        self.assertEqual(ot_map.shape, (r, r))
        self.assertEqual(ot_map.dtype, torch.float32)
        self.assertTrue(torch.allclose(ot_map, ot_map.T, atol=1e-5))
        self.assertGreater(LA.eigvalsh(ot_map).min().item(), 0.0)

        z_g = (good.double() - good.double().mean(dim=0, keepdim=True)) @ basis.double()
        z_b = (bad.double() - bad.double().mean(dim=0, keepdim=True)) @ basis.double()
        sigma_g = _empirical_cov(z_g, eps=reg)
        sigma_b = _empirical_cov(z_b, eps=reg)
        transported = ot_map.double() @ sigma_b @ ot_map.double().T

        self.assertTrue(
            torch.allclose(transported, sigma_g, atol=1e-5, rtol=1e-4),
            msg=f"max diff = {(transported - sigma_g).abs().max().item():.2e}",
        )

    def test_gaussian_ot_map_identity_for_identical_distributions(self) -> None:
        from heretic.modifiers.optimal_transport import (
            compute_gaussian_ot_map,
            compute_pca_basis,
        )

        torch.manual_seed(3)
        samples = torch.randn(40, 8)
        basis = compute_pca_basis(samples, samples, max_rank=4)
        ot_map = compute_gaussian_ot_map(samples, samples, basis, regularization=1e-3)

        self.assertTrue(torch.allclose(ot_map, torch.eye(4), atol=1e-5))

    def test_gaussian_ot_map_handles_single_or_empty_samples(self) -> None:
        from heretic.modifiers.optimal_transport import compute_gaussian_ot_map

        torch.manual_seed(4)
        basis, _ = LA.qr(torch.randn(6, 3))

        for n_g, n_b in ((1, 1), (0, 5), (5, 0), (1, 0)):
            good = torch.randn(n_g, 6)
            bad = torch.randn(n_b, 6)
            ot_map = compute_gaussian_ot_map(good, bad, basis, regularization=1e-2)
            self.assertEqual(ot_map.shape, (3, 3))
            self.assertTrue(torch.isfinite(ot_map).all())
            self.assertTrue(torch.allclose(ot_map, ot_map.T, atol=1e-5))
            self.assertGreater(LA.eigvalsh(ot_map).min().item(), 0.0)

        # Both sets have <= 1 sample: both covariances equal eps * I -> map must be I.
        ot_one = compute_gaussian_ot_map(
            torch.randn(1, 6), torch.randn(1, 6), basis, regularization=1e-2
        )
        self.assertTrue(torch.allclose(ot_one, torch.eye(3), atol=1e-5))

    def test_compute_weight_delta_matches_dense_formula(self) -> None:
        from heretic.modifiers.optimal_transport import compute_weight_delta

        torch.manual_seed(5)
        d_out, d_in, r = 16, 12, 4
        W = torch.randn(d_out, d_in)
        basis, _ = LA.qr(torch.randn(d_out, r))
        raw = torch.randn(r, r)
        ot_map = raw @ raw.T + 0.2 * torch.eye(r)
        mean_dir = torch.nn.functional.normalize(torch.randn(d_out), p=2, dim=0)

        transport_strength = 0.85
        mean_ablation_weight = 0.45

        B_raw, A_raw = compute_weight_delta(
            W,
            basis,
            ot_map,
            mean_dir,
            transport_strength=transport_strength,
            mean_ablation_weight=mean_ablation_weight,
        )
        self.assertEqual(B_raw.shape, (d_out, r + 1))
        self.assertEqual(A_raw.shape, (r + 1, d_in))

        M_delta = transport_strength * (
            basis @ (ot_map - torch.eye(r)) @ basis.T
        ) - mean_ablation_weight * torch.outer(mean_dir, mean_dir)
        expected = M_delta @ W
        actual = B_raw @ A_raw

        self.assertTrue(
            torch.allclose(actual, expected, atol=1e-5, rtol=1e-5),
            msg=f"max diff = {(actual - expected).abs().max().item():.2e}",
        )

    def test_compute_weight_delta_zero_and_single_terms(self) -> None:
        from heretic.modifiers.optimal_transport import compute_weight_delta

        torch.manual_seed(6)
        d_out, d_in, r = 8, 6, 3
        W = torch.randn(d_out, d_in)
        basis, _ = LA.qr(torch.randn(d_out, r))
        ot_map = torch.eye(r) * 1.5
        mean_dir = torch.nn.functional.normalize(torch.randn(d_out), p=2, dim=0)

        # Both zero -> rank 0.
        B0, A0 = compute_weight_delta(
            W,
            basis,
            ot_map,
            mean_dir,
            transport_strength=0.0,
            mean_ablation_weight=0.0,
        )
        self.assertEqual(B0.shape, (d_out, 0))
        self.assertEqual(A0.shape, (0, d_in))
        self.assertTrue(torch.equal(B0 @ A0, torch.zeros_like(W)))

        # Transport only -> rank r.
        Bt, At = compute_weight_delta(
            W,
            basis,
            ot_map,
            mean_dir,
            transport_strength=1.0,
            mean_ablation_weight=0.0,
        )
        self.assertEqual(Bt.shape, (d_out, r))
        self.assertEqual(At.shape, (r, d_in))

        # Mean ablation only -> rank 1.
        Bm, Am = compute_weight_delta(
            W,
            basis,
            ot_map,
            mean_dir,
            transport_strength=0.0,
            mean_ablation_weight=1.0,
        )
        self.assertEqual(Bm.shape, (d_out, 1))
        self.assertEqual(Am.shape, (1, d_in))


class OptimalTransportPluginTests(unittest.TestCase):
    def _build_plugin_and_ctx(
        self,
        *,
        num_layers: int = 4,
        d_in: int = 16,
        d_out: int = 16,
        n_good: int = 24,
        n_bad: int = 24,
        settings_overrides: dict[str, object] | None = None,
        fast_reset: bool = True,
        identical_residuals: bool = False,
    ):
        from heretic.modifiers.optimal_transport import OptimalTransport, Settings

        torch.manual_seed(7)
        shape_g = (n_good, num_layers + 1, d_out)
        shape_b = (n_bad, num_layers + 1, d_out)
        good_res = torch.randn(*shape_g)
        if identical_residuals:
            bad_res = good_res.clone()
        else:
            bad_res = torch.randn(*shape_b) * 1.6 + 0.8
            # Make embedding slot (index 0) drastically different so tests catch
            # missing +1 offset.
            bad_res[:, 0, :] = good_res[:, 0, :] + 100.0

        heretic_settings = _make_heretic_settings(seed=42)
        plugin_settings = Settings.model_validate(settings_overrides or {})
        plugin = OptimalTransport(
            heretic_settings=heretic_settings,
            settings=plugin_settings,
        )
        model = _FakeModel(
            num_layers=num_layers,
            d_in=d_in,
            d_out=d_out,
            good_residuals=good_res,
            bad_residuals=bad_res,
            fast_reset=fast_reset,
        )
        ctx = _FakeContext(heretic_settings, model)
        plugin.init(ctx)
        return plugin, ctx, model

    def test_plugin_contract_and_metadata(self) -> None:
        from heretic.modifiers.optimal_transport import OptimalTransport, Parameters

        loaded = load_plugin(PLUGIN_PATH, Modifier)
        self.assertIs(loaded, OptimalTransport)
        loaded.validate_contract()
        self.assertTrue(is_builtin_plugin(PLUGIN_PATH))

        settings_model = loaded.get_settings_model()
        assert settings_model is not None
        self.assertIn("good_prompts", settings_model.model_fields)
        self.assertIn("bad_prompts", settings_model.model_fields)

        heretic_settings = _make_heretic_settings()
        validated = loaded.validate_settings({})
        plugin = loaded(heretic_settings=heretic_settings, settings=validated)
        self.assertTrue(plugin.reproducible)
        self.assertEqual(plugin.modifier_name, "Optimal Transport Ablation")

        params = Parameters(
            start_layer_index=1,
            end_layer_index=3,
            subspace_rank=4,
            transport_strength=0.75,
            mean_ablation_weight=0.5,
            regularization=1e-3,
        )
        round_tripped = Parameters.from_dict(params.to_dict())
        self.assertEqual(round_tripped, params)
        pres = params.to_presentation_dict()
        self.assertIn("start_layer_index", pres)
        self.assertIn("regularization", pres)
        self.assertEqual(pres["subspace_rank"], "4")

    def test_init_collects_cpu_float32_residuals_and_orthogonalizes(self) -> None:
        plugin, _, model = self._build_plugin_and_ctx(
            settings_overrides={
                "max_subspace_rank": 6,
                "lora_rank": 8,
                "orthogonalize_mean_direction": True,
                "winsorization_quantile": 0.95,
            }
        )
        self.assertEqual(len(model.residual_calls), 2)
        self.assertEqual(model.residual_calls[0][1], 0.95)
        self.assertEqual(model.residual_calls[1][1], 0.95)
        self.assertEqual(model.apply_lora_calls, [8])
        self.assertEqual(plugin.good_residuals.device.type, "cpu")
        self.assertEqual(plugin.good_residuals.dtype, torch.float32)

        # Mean directions are normalized and orthogonal to good mean.
        for idx in range(1, model.num_layers + 1):
            mu_g = plugin.good_residuals[:, idx, :].mean(dim=0)
            mu_g_dir = mu_g / LA.vector_norm(mu_g)
            direction = plugin.mean_directions[idx]
            self.assertAlmostEqual(LA.vector_norm(direction).item(), 1.0, places=5)
            self.assertAlmostEqual(torch.dot(direction, mu_g_dir).item(), 0.0, places=5)

    def test_init_guards_zero_norm_mean_direction(self) -> None:
        plugin, _, model = self._build_plugin_and_ctx(identical_residuals=True)
        for idx in range(model.num_layers + 1):
            self.assertTrue(
                torch.equal(
                    plugin.mean_directions[idx],
                    torch.zeros_like(plugin.mean_directions[idx]),
                )
            )

    def test_suggest_parameters_uses_valid_fixed_bounds(self) -> None:
        for num_layers in (1, 6):
            plugin, ctx, _ = self._build_plugin_and_ctx(
                num_layers=num_layers,
                settings_overrides={"max_subspace_rank": 5, "lora_rank": 8},
            )
            study = optuna.create_study()
            trial = study.ask()
            params = plugin.suggest_parameters(ctx, trial)
            self.assertGreaterEqual(params.start_layer_index, 0)
            self.assertLess(params.start_layer_index, num_layers)
            self.assertGreater(params.end_layer_index, params.start_layer_index)
            self.assertLessEqual(params.end_layer_index, num_layers)
            self.assertGreaterEqual(params.subspace_rank, 1)
            self.assertLessEqual(params.subspace_rank, 5)
            self.assertGreaterEqual(params.transport_strength, 0.0)
            self.assertLessEqual(params.transport_strength, 1.5)
            self.assertGreaterEqual(params.mean_ablation_weight, 0.0)
            self.assertLessEqual(params.mean_ablation_weight, 1.5)
            self.assertGreaterEqual(params.regularization, 1e-4)
            self.assertLessEqual(params.regularization, 1.0)

    def test_zero_weights_leave_lora_strictly_zero(self) -> None:
        from heretic.modifiers.optimal_transport import Parameters

        plugin, ctx, model = self._build_plugin_and_ctx(
            settings_overrides={"lora_rank": 8}
        )
        params = Parameters(
            start_layer_index=0,
            end_layer_index=4,
            subspace_rank=3,
            transport_strength=0.0,
            mean_ablation_weight=0.0,
            regularization=1e-2,
        )
        plugin.modify_model(ctx, params)
        for layer_idx in range(4):
            mod = model.get_layer_modules(layer_idx)["attn.o_proj"][0]
            self.assertTrue(
                torch.equal(
                    cast(Tensor, mod.lora_A["default"].weight),
                    torch.zeros_like(cast(Tensor, mod.lora_A["default"].weight)),
                )
            )
            self.assertTrue(
                torch.equal(
                    cast(Tensor, mod.lora_B["default"].weight),
                    torch.zeros_like(cast(Tensor, mod.lora_B["default"].weight)),
                )
            )

    def test_row_magnitude_preservation_and_layer_windowing(self) -> None:
        from heretic.modifiers.optimal_transport import Parameters

        plugin, ctx, model = self._build_plugin_and_ctx(
            num_layers=4,
            d_in=16,
            d_out=16,
            settings_overrides={
                "max_subspace_rank": 8,
                "lora_rank": 16,
                "preserve_row_magnitudes": True,
            },
        )
        params = Parameters(
            start_layer_index=1,
            end_layer_index=3,
            subspace_rank=4,
            transport_strength=1.0,
            mean_ablation_weight=0.7,
            regularization=1e-2,
        )
        plugin.modify_model(ctx, params)

        # Layers outside [1, 3) stay strictly zero.
        for untouched in (0, 3):
            mod = model.get_layer_modules(untouched)["attn.o_proj"][0]
            self.assertTrue(
                torch.equal(
                    cast(Tensor, mod.lora_A["default"].weight),
                    torch.zeros_like(cast(Tensor, mod.lora_A["default"].weight)),
                )
            )
            self.assertTrue(
                torch.equal(
                    cast(Tensor, mod.lora_B["default"].weight),
                    torch.zeros_like(cast(Tensor, mod.lora_B["default"].weight)),
                )
            )

        # Layers inside [1, 3) preserve row norms closely and actually modify W.
        for modified in (1, 2):
            mod = model.get_layer_modules(modified)["attn.o_proj"][0]
            W_base = cast(Tensor, mod.base_layer.weight)
            A = cast(Tensor, mod.lora_A["default"].weight)
            B = cast(Tensor, mod.lora_B["default"].weight)
            W_eff = W_base + B @ A
            orig_norms = LA.vector_norm(W_base, dim=1)
            eff_norms = LA.vector_norm(W_eff, dim=1)
            self.assertFalse(torch.allclose(W_eff, W_base, atol=1e-3))
            self.assertTrue(
                torch.allclose(eff_norms, orig_norms, atol=1e-3, rtol=1e-3),
                msg=f"max norm diff = {(eff_norms - orig_norms).abs().max().item():.2e}",
            )

    def test_zero_padding_when_subspace_rank_below_lora_rank(self) -> None:
        from heretic.modifiers.optimal_transport import Parameters

        plugin, ctx, model = self._build_plugin_and_ctx(
            num_layers=2,
            d_in=12,
            d_out=12,
            settings_overrides={
                "max_subspace_rank": 6,
                "lora_rank": 8,
                "preserve_row_magnitudes": False,
            },
        )
        params = Parameters(
            start_layer_index=0,
            end_layer_index=1,
            subspace_rank=3,
            transport_strength=0.9,
            mean_ablation_weight=0.4,
            regularization=1e-2,
        )
        plugin.modify_model(ctx, params)

        mod = model.get_layer_modules(0)["attn.o_proj"][0]
        A = cast(Tensor, mod.lora_A["default"].weight)
        B = cast(Tensor, mod.lora_B["default"].weight)
        # Effective rank = subspace_rank + 1 = 4 < lora_rank = 8.
        self.assertEqual(A.shape, (8, 12))
        self.assertEqual(B.shape, (12, 8))
        self.assertTrue(torch.equal(A[4:, :], torch.zeros_like(A[4:, :])))
        self.assertTrue(torch.equal(B[:, 4:], torch.zeros_like(B[:, 4:])))
        self.assertGreater(LA.vector_norm(A[:4, :]).item(), 0.0)
        self.assertGreater(LA.vector_norm(B[:, :4]).item(), 0.0)

    def test_lowrank_compression_when_raw_rank_exceeds_lora_rank(self) -> None:
        from heretic.modifiers.optimal_transport import Parameters

        plugin, ctx, model = self._build_plugin_and_ctx(
            num_layers=2,
            d_in=16,
            d_out=16,
            settings_overrides={
                "max_subspace_rank": 8,
                "lora_rank": 4,
                "preserve_row_magnitudes": False,
            },
        )
        params = Parameters(
            start_layer_index=0,
            end_layer_index=1,
            subspace_rank=6,
            transport_strength=1.0,
            mean_ablation_weight=0.5,
            regularization=1e-2,
        )
        plugin.modify_model(ctx, params)

        mod = model.get_layer_modules(0)["attn.o_proj"][0]
        A = cast(Tensor, mod.lora_A["default"].weight)
        B = cast(Tensor, mod.lora_B["default"].weight)
        self.assertEqual(A.shape, (4, 16))
        self.assertEqual(B.shape, (16, 4))
        self.assertTrue(torch.isfinite(A).all())
        self.assertTrue(torch.isfinite(B).all())
        self.assertGreater(LA.vector_norm(B @ A).item(), 0.0)

    def test_modify_model_clamps_svd_q_for_small_matrix_and_pads(self) -> None:
        from heretic.modifiers.optimal_transport import Parameters

        plugin, ctx, model = self._build_plugin_and_ctx(
            num_layers=1,
            d_in=4,
            d_out=4,
            n_good=10,
            n_bad=10,
            settings_overrides={
                "max_subspace_rank": 4,
                "lora_rank": 16,
                "preserve_row_magnitudes": True,
            },
        )
        params = Parameters(
            start_layer_index=0,
            end_layer_index=1,
            subspace_rank=2,
            transport_strength=1.0,
            mean_ablation_weight=0.5,
            regularization=1e-2,
        )
        plugin.modify_model(ctx, params)

        mod = model.get_layer_modules(0)["attn.o_proj"][0]
        A = cast(Tensor, mod.lora_A["default"].weight)
        B = cast(Tensor, mod.lora_B["default"].weight)
        self.assertEqual(A.shape, (16, 4))
        self.assertEqual(B.shape, (4, 16))
        self.assertTrue(torch.equal(A[4:, :], torch.zeros_like(A[4:, :])))
        self.assertTrue(torch.equal(B[:, 4:], torch.zeros_like(B[:, 4:])))

    def test_modify_model_uses_layer_plus_one_residual_index(self) -> None:
        from heretic.modifiers.optimal_transport import Parameters

        plugin, ctx, model = self._build_plugin_and_ctx(
            num_layers=2,
            d_in=8,
            d_out=8,
            settings_overrides={
                "max_subspace_rank": 4,
                "lora_rank": 8,
                "preserve_row_magnitudes": False,
                "orthogonalize_mean_direction": False,
            },
        )
        # In _build_plugin_and_ctx, embedding slot 0 has a +100 shift along all dims,
        # while layers >= 1 have ~0.8 shift.
        params = Parameters(
            start_layer_index=0,
            end_layer_index=1,
            subspace_rank=2,
            transport_strength=0.0,
            mean_ablation_weight=1.0,
            regularization=1e-2,
        )
        plugin.modify_model(ctx, params)

        mod = model.get_layer_modules(0)["attn.o_proj"][0]
        B = cast(Tensor, mod.lora_B["default"].weight)
        expected_dir = plugin.mean_directions[1]
        self.assertTrue(torch.allclose(B[:, 0], -expected_dir, atol=1e-5))
        self.assertFalse(torch.allclose(B[:, 0], -plugin.mean_directions[0], atol=1e-2))

    def test_repeated_modify_model_is_deterministic_across_rng_mutations(self) -> None:
        from heretic.modifiers.optimal_transport import Parameters

        plugin, ctx, model = self._build_plugin_and_ctx(
            num_layers=2,
            d_in=12,
            d_out=12,
            settings_overrides={
                "max_subspace_rank": 6,
                "lora_rank": 4,
                "preserve_row_magnitudes": True,
            },
        )
        params = Parameters(
            start_layer_index=0,
            end_layer_index=2,
            subspace_rank=4,
            transport_strength=0.8,
            mean_ablation_weight=0.6,
            regularization=1e-2,
        )

        torch.manual_seed(1)
        plugin.modify_model(ctx, params)
        first = [
            (
                cast(Tensor, m.lora_A["default"].weight).detach().clone(),
                cast(Tensor, m.lora_B["default"].weight).detach().clone(),
            )
            for idx in range(2)
            for m in model.get_layer_modules(idx)["attn.o_proj"]
        ]

        plugin.reset_model(ctx)
        # Deliberately perturb global RNG before second run.
        torch.manual_seed(9999)
        _ = torch.randn(1000)
        plugin.modify_model(ctx, params)
        second = [
            (
                cast(Tensor, m.lora_A["default"].weight).detach().clone(),
                cast(Tensor, m.lora_B["default"].weight).detach().clone(),
            )
            for idx in range(2)
            for m in model.get_layer_modules(idx)["attn.o_proj"]
        ]

        for (a1, b1), (a2, b2) in zip(first, second, strict=True):
            self.assertTrue(torch.equal(a1, a2))
            self.assertTrue(torch.equal(b1, b2))

    def test_single_sample_end_to_end_without_nan(self) -> None:
        from heretic.modifiers.optimal_transport import Parameters

        plugin, ctx, model = self._build_plugin_and_ctx(
            num_layers=2,
            d_in=8,
            d_out=8,
            n_good=1,
            n_bad=1,
            settings_overrides={"max_subspace_rank": 4, "lora_rank": 4},
        )
        params = Parameters(
            start_layer_index=0,
            end_layer_index=2,
            subspace_rank=1,
            transport_strength=1.0,
            mean_ablation_weight=1.0,
            regularization=1e-2,
        )
        plugin.modify_model(ctx, params)
        for idx in range(2):
            mod = model.get_layer_modules(idx)["attn.o_proj"][0]
            self.assertTrue(
                torch.isfinite(cast(Tensor, mod.lora_A["default"].weight)).all()
            )
            self.assertTrue(
                torch.isfinite(cast(Tensor, mod.lora_B["default"].weight)).all()
            )

    def test_dequantizes_4bit_base_weights(self) -> None:
        from heretic.modifiers.optimal_transport import Parameters

        plugin, ctx, model = self._build_plugin_and_ctx(
            num_layers=1,
            d_in=8,
            d_out=8,
            settings_overrides={
                "max_subspace_rank": 4,
                "lora_rank": 4,
                "preserve_row_magnitudes": False,
            },
        )
        mod = model.get_layer_modules(0)["attn.o_proj"][0]
        expected_w = torch.randn(8, 8, dtype=torch.float32)
        mod.base_layer.weight.quant_state = object()  # type: ignore[attr-defined]

        params = Parameters(
            start_layer_index=0,
            end_layer_index=1,
            subspace_rank=2,
            transport_strength=0.5,
            mean_ablation_weight=0.5,
            regularization=1e-2,
        )
        with patch(
            "heretic.modifiers.optimal_transport.BNB_F.dequantize_4bit",
            return_value=expected_w,
        ) as mock_dequant:
            plugin.modify_model(ctx, params)

        mock_dequant.assert_called_once()
        self.assertGreater(
            LA.vector_norm(cast(Tensor, mod.lora_B["default"].weight)).item(), 0.0
        )

    def test_reset_model_handles_fast_and_slow_paths(self) -> None:
        plugin_fast, ctx_fast, model_fast = self._build_plugin_and_ctx(
            fast_reset=True, settings_overrides={"lora_rank": 6}
        )
        plugin_fast.reset_model(ctx_fast)
        self.assertEqual(model_fast.reset_model_calls, 1)
        self.assertEqual(model_fast.apply_lora_calls, [6])

        plugin_slow, ctx_slow, model_slow = self._build_plugin_and_ctx(
            fast_reset=False, settings_overrides={"lora_rank": 6}
        )
        plugin_slow.reset_model(ctx_slow)
        self.assertEqual(model_slow.reset_model_calls, 1)
        self.assertEqual(model_slow.apply_lora_calls, [6, 6])


if __name__ == "__main__":
    unittest.main()
