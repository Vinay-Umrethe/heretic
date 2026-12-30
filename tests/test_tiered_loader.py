# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import torch
from peft.tuners.lora.layer import Linear
from pydantic import ValidationError
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from torch import Tensor
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen2Config

from heretic.config import QuantizationMethod, Settings, TierMode
from heretic.model import Model
from heretic.modifiers.abliteration import (
    Abliteration,
    RowNormalization,
    WeightDistribution,
)
from heretic.modifiers.abliteration import (
    Parameters as AbliterationParameters,
)
from heretic.modifiers.abliteration import (
    Settings as AbliterationSettings,
)
from heretic.modifiers.ara import ARA
from heretic.modifiers.ara import Parameters as ARAParameters
from heretic.modifiers.ara import Settings as ARASettings
from heretic.plugin import Context
from heretic.tiered_loader import (
    EffectiveTierMode,
    SafetensorsSsdStore,
    StorageTier,
    plan_tiers,
)
from heretic.utils import Prompt, generate_config_toml

GiB = 1024**3
MiB = 1024**2


def make_settings(**values: Any) -> Settings:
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
                return Settings(model="dummy", **values)
        finally:
            os.chdir(previous_directory)


def _create_tiny_qwen2_checkpoint(
    directory: Path,
    *,
    num_layers: int = 4,
    sharded: bool = False,
    dtype: torch.dtype = torch.float32,
) -> Path:
    torch.manual_seed(42)
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        dtype=dtype,
    )
    model = AutoModelForCausalLM.from_config(config).to(dtype=dtype)
    model.eval()
    config.save_pretrained(directory)

    # Minimal self-contained tokenizer matching vocab_size=64.
    words = [
        "<pad>",
        "<eos>",
        "<bos>",
        "<unk>",
        "system",
        "user",
        "assistant",
        "assistant.",
        "You",
        "are",
        "a",
        "helpful",
        "helpful.",
        "Hello",
        "world",
        "Explain",
        "gravity",
        "What",
        "is",
        "1+1?",
    ]
    vocab = {word: idx for idx, word in enumerate(words)}
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    tokenizer.save_pretrained(directory)
    tok_cfg_path = directory / "tokenizer_config.json"
    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    tok_cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    tok_cfg_path.write_text(json.dumps(tok_cfg), encoding="utf-8")

    state_dict = {
        k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()
    }
    if not sharded:
        save_file(
            state_dict, str(directory / "model.safetensors"), metadata={"format": "pt"}
        )
    else:
        keys = sorted(state_dict.keys())
        mid = len(keys) // 2
        shard1_keys, shard2_keys = keys[:mid], keys[mid:]
        s1 = "model-00001-of-00002.safetensors"
        s2 = "model-00002-of-00002.safetensors"
        save_file(
            {k: state_dict[k] for k in shard1_keys},
            str(directory / s1),
            metadata={"format": "pt"},
        )
        save_file(
            {k: state_dict[k] for k in shard2_keys},
            str(directory / s2),
            metadata={"format": "pt"},
        )
        weight_map = {k: s1 for k in shard1_keys} | {k: s2 for k in shard2_keys}
        total_size = sum(t.numel() * t.element_size() for t in state_dict.values())
        (directory / "model.safetensors.index.json").write_text(
            json.dumps(
                {"metadata": {"total_size": total_size}, "weight_map": weight_map}
            ),
            encoding="utf-8",
        )
    return directory


class TierConfigTests(unittest.TestCase):
    def test_default_tier_mode_is_off(self) -> None:
        settings = make_settings()
        self.assertIs(settings.tier_mode, TierMode.OFF)
        self.assertIsNone(settings.tier_vram_budget_gb)
        self.assertIsNone(settings.tier_ram_budget_gb)
        self.assertEqual(settings.tier_vram_reserve_mb, 1024)
        self.assertEqual(settings.tier_ram_reserve_gb, 8.0)
        self.assertEqual(settings.tier_prefetch_layers, 1)
        self.assertTrue(settings.tier_direct_io)

    def test_accepts_all_tier_modes_and_roundtrips(self) -> None:
        for mode in TierMode:
            with self.subTest(mode=mode):
                settings = make_settings(tier_mode=mode.value)
                self.assertIs(settings.tier_mode, mode)
                self.assertIn(
                    f'tier_mode = "{mode.value}"',
                    generate_config_toml(settings),
                )
                restored = Settings.model_validate_init_only(
                    json.loads(settings.model_dump_json()), settings
                )
                self.assertIs(restored.tier_mode, mode)

    def test_rejects_invalid_tier_mode_and_negative_budgets(self) -> None:
        with self.assertRaises(ValidationError):
            make_settings(tier_mode="invalid_mode")
        with self.assertRaises(ValidationError):
            make_settings(tier_vram_budget_gb=-1.0)
        with self.assertRaises(ValidationError):
            make_settings(tier_ram_budget_gb=-0.5)
        with self.assertRaises(ValidationError):
            make_settings(tier_ram_reserve_gb=-2.0)

    def test_rejects_tiered_loading_with_bnb_4bit(self) -> None:
        settings = make_settings(
            tier_mode=TierMode.AUTO,
            quantization=QuantizationMethod.BNB_4BIT,
        )
        with self.assertRaisesRegex(ValueError, "4-bit"):
            Model(settings)


class TierPlannerTests(unittest.TestCase):
    def test_mode_a_when_model_fits_vram_budget(self) -> None:
        plan = plan_tiers(
            tier_mode=TierMode.AUTO,
            non_layer_bytes=1 * GiB,
            layer_bytes=[1 * GiB] * 4,
            compute_device=torch.device("cuda:0"),
            vram_free_bytes=12 * GiB,
            ram_available_bytes=32 * GiB,
            vram_reserve_bytes=1 * GiB,
            ram_reserve_bytes=8 * GiB,
        )
        self.assertIs(plan.effective_mode, EffectiveTierMode.MODE_A)
        self.assertIs(plan.non_layer_tier, StorageTier.VRAM)
        self.assertEqual(plan.layer_tiers, (StorageTier.VRAM,) * 4)
        self.assertEqual(plan.ssd_bytes, 0)
        self.assertEqual(plan.ram_bytes, 0)

    def test_mode_vram_errors_when_budget_too_small(self) -> None:
        with self.assertRaisesRegex(ValueError, "tier_mode='vram'"):
            plan_tiers(
                tier_mode=TierMode.VRAM,
                non_layer_bytes=1 * GiB,
                layer_bytes=[2 * GiB] * 4,
                compute_device=torch.device("cuda:0"),
                vram_free_bytes=6 * GiB,
                ram_available_bytes=32 * GiB,
                vram_reserve_bytes=1 * GiB,
            )

    def test_mode_b_splits_vram_and_pinned_ram(self) -> None:
        plan = plan_tiers(
            tier_mode=TierMode.AUTO,
            non_layer_bytes=1 * GiB,
            layer_bytes=[1 * GiB] * 6,
            compute_device=torch.device("cuda:0"),
            vram_free_bytes=6 * GiB,
            ram_available_bytes=32 * GiB,
            vram_reserve_bytes=1 * GiB,
            ram_reserve_bytes=8 * GiB,
            prefetch_layers=1,
        )
        # 5 GiB budget - 1 GiB non-layer - 2 GiB working (active + prefetch) = 2 VRAM layers
        self.assertIs(plan.effective_mode, EffectiveTierMode.MODE_B)
        self.assertEqual(plan.layer_counts()[StorageTier.VRAM], 2)
        self.assertEqual(plan.layer_counts()[StorageTier.RAM], 4)
        self.assertEqual(plan.layer_counts()[StorageTier.SSD], 0)

    def test_mode_hybrid_errors_when_ram_insufficient(self) -> None:
        with self.assertRaisesRegex(ValueError, "tier_mode='hybrid'"):
            plan_tiers(
                tier_mode=TierMode.HYBRID,
                non_layer_bytes=1 * GiB,
                layer_bytes=[1 * GiB] * 8,
                compute_device=torch.device("cuda:0"),
                vram_free_bytes=5 * GiB,
                ram_available_bytes=10 * GiB,
                vram_reserve_bytes=1 * GiB,
                ram_reserve_bytes=8 * GiB,
            )

    def test_mode_c_splits_across_vram_ram_and_ssd(self) -> None:
        plan = plan_tiers(
            tier_mode=TierMode.AUTO,
            non_layer_bytes=1 * GiB,
            layer_bytes=[1 * GiB] * 10,
            compute_device=torch.device("cuda:0"),
            vram_free_bytes=6 * GiB,
            ram_available_bytes=14 * GiB,
            vram_reserve_bytes=1 * GiB,
            ram_reserve_bytes=8 * GiB,
            prefetch_layers=1,
        )
        # VRAM budget 5 GiB -> 1 non-layer, 2 working, 2 layers in VRAM.
        # RAM budget 6 GiB -> 2 ring bytes, 4 layers in RAM, 4 layers on SSD.
        self.assertIs(plan.effective_mode, EffectiveTierMode.MODE_C)
        counts = plan.layer_counts()
        self.assertEqual(counts[StorageTier.VRAM], 2)
        self.assertEqual(counts[StorageTier.RAM], 4)
        self.assertEqual(counts[StorageTier.SSD], 4)
        self.assertEqual(plan.ssd_bytes, 4 * GiB)
        self.assertIn("SSD streaming", plan.format_summary())

    def test_mode_nvme_degenerates_to_mode_b_with_note(self) -> None:
        plan = plan_tiers(
            tier_mode=TierMode.NVME,
            non_layer_bytes=512 * MiB,
            layer_bytes=[512 * MiB] * 4,
            compute_device=torch.device("cuda:0"),
            vram_free_bytes=2 * GiB,
            ram_available_bytes=32 * GiB,
            vram_reserve_bytes=0,
            ram_reserve_bytes=8 * GiB,
        )
        self.assertIs(plan.effective_mode, EffectiveTierMode.MODE_B)
        self.assertTrue(any("degenerates to Mode B" in note for note in plan.notes))

    def test_zero_vram_falls_back_to_cpu_and_splits_ram_ssd(self) -> None:
        plan = plan_tiers(
            tier_mode=TierMode.AUTO,
            non_layer_bytes=1 * GiB,
            layer_bytes=[1 * GiB] * 6,
            compute_device=torch.device("cpu"),
            vram_free_bytes=0,
            ram_available_bytes=5 * GiB,
            ram_reserve_bytes=0,
            prefetch_layers=1,
        )
        self.assertEqual(plan.compute_device, torch.device("cpu"))
        self.assertIs(plan.non_layer_tier, StorageTier.RAM)
        self.assertIs(plan.effective_mode, EffectiveTierMode.MODE_C)
        counts = plan.layer_counts()
        self.assertEqual(counts[StorageTier.VRAM], 0)
        self.assertEqual(counts[StorageTier.RAM], 2)
        self.assertEqual(counts[StorageTier.SSD], 4)


class SafetensorsSsdStoreTests(unittest.TestCase):
    def test_reads_single_and_sharded_checkpoints_exactly(self) -> None:
        for sharded in (False, True):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                with self.subTest(sharded=sharded, dtype=dtype):
                    with tempfile.TemporaryDirectory() as tmpdir:
                        ckpt = _create_tiny_qwen2_checkpoint(
                            Path(tmpdir), num_layers=2, sharded=sharded, dtype=dtype
                        )
                        store = SafetensorsSsdStore(ckpt, direct_io=True)
                        try:
                            self.assertEqual(
                                len(store.shard_files), 2 if sharded else 1
                            )
                            expected = AutoModelForCausalLM.from_pretrained(
                                ckpt, dtype=dtype
                            ).state_dict()
                            for key, ref in expected.items():
                                got = store.read_tensor(key)
                                self.assertEqual(got.dtype, ref.dtype)
                                self.assertEqual(got.shape, ref.shape)
                                self.assertTrue(torch.equal(got, ref))
                        finally:
                            store.close()

    def test_rejects_directory_without_safetensors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "No .safetensors files"):
                SafetensorsSsdStore(Path(tmpdir))


class TieredModelEndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.ckpt_dir = _create_tiny_qwen2_checkpoint(
            Path(self._tmpdir.name) / "model",
            num_layers=4,
            sharded=True,
            dtype=torch.float32,
        )
        self.prompts = [
            Prompt(system="You are helpful.", user="Hello world"),
            Prompt(system="You are helpful.", user="Explain gravity"),
        ]

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _make_settings(self, model_path: Path, **kwargs: Any) -> Settings:
        with tempfile.TemporaryDirectory() as cfg_dir:
            prev = os.getcwd()
            os.chdir(cfg_dir)
            try:
                with patch.object(sys, "argv", ["heretic"]):
                    return Settings(
                        model=str(model_path),
                        dtypes=["float32"],
                        seed=123,
                        batch_size=2,
                        offload_outputs_to_cpu=True,
                        **kwargs,
                    )
            finally:
                os.chdir(prev)

    def _force_mode_c_plan(self, **kwargs: Any):
        return plan_tiers(
            tier_mode=kwargs["tier_mode"],
            non_layer_bytes=kwargs["non_layer_bytes"],
            layer_bytes=kwargs["layer_bytes"],
            compute_device=kwargs["compute_device"],
            vram_free_bytes=kwargs["vram_free_bytes"],
            ram_available_bytes=kwargs["ram_available_bytes"],
            vram_budget_override_bytes=kwargs["vram_budget_override_bytes"],
            ram_budget_override_bytes=kwargs["ram_budget_override_bytes"],
            vram_reserve_bytes=kwargs["vram_reserve_bytes"],
            ram_reserve_bytes=kwargs["ram_reserve_bytes"],
            prefetch_layers=kwargs["prefetch_layers"],
        )

    def _load_forced_mode_c_model(self, **extra: Any) -> Model:
        # Force layer 0 -> RAM, layer 1 -> RAM, layers 2-3 -> SSD (even on CPU).
        def fake_plan_tiers(**kwargs: Any):
            plan = self._force_mode_c_plan(**kwargs)
            return plan.__class__(
                effective_mode=EffectiveTierMode.MODE_C,
                compute_device=plan.compute_device,
                non_layer_tier=StorageTier.RAM,
                layer_tiers=(
                    StorageTier.RAM,
                    StorageTier.RAM,
                    StorageTier.SSD,
                    StorageTier.SSD,
                ),
                vram_bytes=0,
                ram_bytes=sum(kwargs["layer_bytes"][:2]) + kwargs["non_layer_bytes"],
                ssd_bytes=sum(kwargs["layer_bytes"][2:]),
                vram_budget_bytes=0,
                ram_budget_bytes=0,
            )

        settings = self._make_settings(
            self.ckpt_dir,
            tier_mode=TierMode.NVME,
            tier_prefetch_layers=1,
            **extra,
        )
        with patch("heretic.tiered_loader.plan_tiers", side_effect=fake_plan_tiers):
            return Model(settings)

    def test_logits_residuals_abliteration_ara_and_merged_export_match_resident(
        self,
    ) -> None:
        resident = Model(self._make_settings(self.ckpt_dir, tier_mode=TierMode.OFF))
        tiered = self._load_forced_mode_c_model()
        try:
            self.assertIsNotNone(tiered.tiered_manager)
            assert tiered.tiered_manager is not None

            # Base layers 0..3 must be meta placeholders when idle.
            for idx in range(4):
                for param in tiered.get_layers()[idx].parameters():
                    self.assertTrue(param.is_meta)

            # Forward logits and residuals match resident model.
            ref_logits = resident.get_logits(self.prompts)
            got_logits = tiered.get_logits(self.prompts)
            self.assertTrue(
                torch.allclose(got_logits, ref_logits, atol=1e-4, rtol=1e-4)
            )

            ref_res = resident.get_residuals_mean(self.prompts)
            got_res = tiered.get_residuals_mean(self.prompts)
            self.assertTrue(torch.allclose(got_res, ref_res, atol=1e-4, rtol=1e-4))

            # Exception inside generate must restore all transient layers back to meta.
            with patch.object(
                tiered.model, "generate", side_effect=RuntimeError("boom")
            ):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    tiered.generate(self.prompts, max_new_tokens=1)
            for idx in range(4):
                for param in tiered.get_layers()[idx].parameters():
                    self.assertTrue(param.is_meta)

            # Abliteration parity + merged shard export parity.
            ablit_settings = AbliterationSettings(
                row_normalization=RowNormalization.FULL,
                full_normalization_lora_rank=2,
            )
            ref_ablit = Abliteration(resident.settings, ablit_settings)
            got_ablit = Abliteration(tiered.settings, ablit_settings)
            ref_ablit.lora_rank = 2
            got_ablit.lora_rank = 2
            torch.manual_seed(7)
            dirs = torch.nn.functional.normalize(torch.randn(5, 32), p=2, dim=1)
            ref_ablit.residual_directions = dirs.clone()
            got_ablit.residual_directions = dirs.clone()

            resident.apply_lora(2)
            tiered.apply_lora(2)

            # LoRA weights must be non-meta float32 while base weights remain meta.
            for name, param in tiered.model.named_parameters():
                if "lora_A" in name or "lora_B" in name:
                    self.assertFalse(param.is_meta)
                    self.assertEqual(param.dtype, torch.float32)

            params = AbliterationParameters(
                direction_index=1.5,
                weight_distributions={
                    "attn.o_proj": WeightDistribution(1.0, 2.0, 0.2, 3.0),
                    "mlp.down_proj": WeightDistribution(0.5, 2.0, 0.1, 3.0),
                },
            )
            ref_ablit.modify_model(Context(resident.settings, resident), params)
            got_ablit.modify_model(Context(tiered.settings, tiered), params)

            ref_mod_logits = resident.get_logits(self.prompts)
            got_mod_logits = tiered.get_logits(self.prompts)
            self.assertTrue(
                torch.allclose(got_mod_logits, ref_mod_logits, atol=1e-4, rtol=1e-4)
            )

            # Shard-by-shard merged export matches merged resident model.
            export_dir = Path(self._tmpdir.name) / "merged"
            tiered.save_merged_model(str(export_dir), max_shard_size="5GB")
            tiered.tokenizer.save_pretrained(str(export_dir))
            reloaded = Model(self._make_settings(export_dir, tier_mode=TierMode.OFF))
            reloaded_logits = reloaded.get_logits(self.prompts)
            self.assertTrue(
                torch.allclose(reloaded_logits, ref_mod_logits, atol=1e-4, rtol=1e-4)
            )

            # Reset + ARA parity.
            resident.reset_model()
            tiered.reset_model()
            ara_settings = ARASettings(lora_rank=2, n_optimization_steps=1, max_iter=3)
            ref_ara = ARA(resident.settings, ara_settings)
            got_ara = ARA(tiered.settings, ara_settings)
            ref_io = resident.get_module_io(self.prompts)
            got_io = tiered.get_module_io(self.prompts)
            ref_ara.good_module_io = ref_io
            ref_ara.bad_module_io = ref_io
            got_ara.good_module_io = got_io
            got_ara.bad_module_io = got_io
            ara_params = ARAParameters(
                start_layer_index=1,
                end_layer_index=4,
                preserve_good_behavior_weight=0.5,
                steer_bad_behavior_weight=0.1,
                overcorrect_relative_weight=0.2,
                neighbor_count=1,
            )
            ref_ara.modify_model(Context(resident.settings, resident), ara_params)
            got_ara.modify_model(Context(tiered.settings, tiered), ara_params)

            ref_ara_logits = resident.get_logits(self.prompts)
            got_ara_logits = tiered.get_logits(self.prompts)
            self.assertTrue(
                torch.allclose(got_ara_logits, ref_ara_logits, atol=1e-4, rtol=1e-4)
            )
        finally:
            tiered.close()

    def test_external_plugin_direct_base_weight_access_auto_materializes(self) -> None:
        tiered = self._load_forced_mode_c_model()
        try:
            assert tiered.tiered_manager is not None
            tiered.apply_lora(2)

            # Simulate an external modifier plugin that reads module.base_layer.weight
            # and module.weight.device directly without calling model.read_base_weight().
            for layer_index in range(len(tiered.get_layers())):
                for modules in tiered.get_layer_modules(layer_index).values():
                    # At most 1 transient layer may be materialized at a time.
                    self.assertLessEqual(len(tiered.tiered_manager._active_layers), 1)
                    for module in modules:
                        lora_module = cast(Linear, module)
                        base_weight = cast(Tensor, lora_module.base_layer.weight)
                        self.assertFalse(base_weight.is_meta)
                        self.assertEqual(
                            lora_module.weight.device,
                            tiered.tiered_manager.compute_device,
                        )
                        self.assertTrue(torch.isfinite(base_weight).all())

            # Before explicit release, only the last accessed transient layer is active.
            self.assertEqual(tiered.tiered_manager._active_layers, {3})
            tiered.release_transient_layers()
            for idx in range(len(tiered.get_layers())):
                for name, param in tiered.get_layers()[idx].named_parameters():
                    if "lora_A" in name or "lora_B" in name:
                        self.assertFalse(param.is_meta)
                    else:
                        self.assertTrue(param.is_meta)
        finally:
            tiered.close()
