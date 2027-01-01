# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import torch
from peft import PeftModel
from transformers import (
    AutoModelForImageTextToText,
    LlamaConfig,
    LlamaForCausalLM,
)

from heretic.config import ExportStrategy, InitOnlySettings, QuantizationMethod
from heretic.main import obtain_export_strategy
from heretic.model import Model, _uses_remote_code


def make_dynamic_object(
    *,
    model_module: str = "transformers.models.llama.modeling_llama",
    config_module: str = "transformers.models.llama.configuration_llama",
    name_or_path: str = "org/test-model",
) -> Any:
    config_cls = type(
        "FakeConfig",
        (),
        {"__module__": config_module, "name_or_path": name_or_path},
    )
    model_cls = type(
        "FakeModel",
        (),
        {
            "__module__": model_module,
            "dtype": torch.bfloat16,
            "config": config_cls(),
        },
    )
    return model_cls()


class RemoteCodeTrustTests(unittest.TestCase):
    def test_uses_remote_code_detects_dynamic_modules_only(self) -> None:
        builtin = make_dynamic_object()
        custom_model = make_dynamic_object(
            model_module="transformers_modules.org.repo.abc123.modeling_custom"
        )
        custom_config = make_dynamic_object(
            config_module="transformers_modules.org.repo.abc123.configuration_custom"
        )
        self.assertFalse(_uses_remote_code(builtin))
        self.assertFalse(_uses_remote_code(SimpleNamespace(dtype=torch.float16)))
        self.assertTrue(_uses_remote_code(custom_model))
        self.assertTrue(_uses_remote_code(custom_config))

    def test_builtin_model_is_not_marked_trusted_and_reloads_with_false(self) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        loaded = make_dynamic_object()
        reloaded = make_dynamic_object()
        model_class = Mock()
        model_class.from_pretrained.side_effect = [loaded, reloaded]

        with (
            patch("heretic.model.resolve_revision", return_value="a" * 40),
            patch(
                "heretic.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ),
            patch(
                "heretic.model.chat_template_supports_system_role", return_value=True
            ),
            patch("heretic.model.get_model_class", return_value=model_class),
            patch("heretic.model.check_model_resident"),
            patch("heretic.model.empty_cache"),
            patch("heretic.model.print"),
            patch.object(Model, "generate"),
            patch.object(Model, "get_layers", return_value=[]),
        ):
            settings = InitOnlySettings(
                model="org/test-model", model_commit="a" * 40, dtypes=["bfloat16"]
            )
            model = Model(settings)
            self.assertEqual(model.trusted_models, set())
            self.assertIsNone(
                model_class.from_pretrained.call_args_list[0].kwargs[
                    "trust_remote_code"
                ]
            )

            model.needs_reload = True
            model.reset_model()

        self.assertIs(
            model_class.from_pretrained.call_args_list[1].kwargs["trust_remote_code"],
            False,
        )

    def test_dynamic_model_is_marked_trusted_for_reload(self) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        loaded = make_dynamic_object(
            model_module="transformers_modules.org.repo.abc123.modeling_custom"
        )
        reloaded = make_dynamic_object(
            model_module="transformers_modules.org.repo.abc123.modeling_custom"
        )
        model_class = Mock()
        model_class.from_pretrained.side_effect = [loaded, reloaded]

        with (
            patch("heretic.model.resolve_revision", return_value="a" * 40),
            patch(
                "heretic.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ),
            patch(
                "heretic.model.chat_template_supports_system_role", return_value=True
            ),
            patch("heretic.model.get_model_class", return_value=model_class),
            patch("heretic.model.check_model_resident"),
            patch("heretic.model.empty_cache"),
            patch("heretic.model.print"),
            patch.object(Model, "generate"),
            patch.object(Model, "get_layers", return_value=[]),
        ):
            settings = InitOnlySettings(
                model="org/test-model", model_commit="a" * 40, dtypes=["bfloat16"]
            )
            model = Model(settings)
            self.assertEqual(model.trusted_models, {"org/test-model"})
            model.needs_reload = True
            model.reset_model()

        self.assertIs(
            model_class.from_pretrained.call_args_list[1].kwargs["trust_remote_code"],
            True,
        )

    def test_trust_remote_code_false_enforced_everywhere(self) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        processor = SimpleNamespace()
        loaded = make_dynamic_object()
        reloaded = make_dynamic_object()
        cpu_base = make_dynamic_object()

        with (
            patch("heretic.model.resolve_revision", return_value="a" * 40),
            patch(
                "heretic.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ) as tok_from_pretrained,
            patch(
                "heretic.model.AutoProcessor.from_pretrained", return_value=processor
            ) as proc_from_pretrained,
            patch(
                "heretic.model.chat_template_supports_system_role", return_value=True
            ),
            patch(
                "heretic.model.get_model_class",
                return_value=AutoModelForImageTextToText,
            ),
            patch.object(
                AutoModelForImageTextToText,
                "from_pretrained",
                side_effect=[loaded, reloaded, cpu_base],
            ) as model_from_pretrained,
            patch("heretic.model.check_model_resident"),
            patch("heretic.model.empty_cache"),
            patch("heretic.model.print"),
            patch.object(Model, "generate"),
            patch.object(Model, "get_layers", return_value=[]),
        ):
            settings = InitOnlySettings(
                model="org/test-model",
                model_commit="a" * 40,
                dtypes=["bfloat16"],
                trust_remote_code=False,
                quantization=QuantizationMethod.BNB_4BIT,
            )
            model = Model(settings)
            self.assertEqual(model.trusted_models, set())
            self.assertIs(
                tok_from_pretrained.call_args.kwargs["trust_remote_code"], False
            )
            self.assertIs(
                proc_from_pretrained.call_args.kwargs["trust_remote_code"], False
            )
            self.assertIs(
                model_from_pretrained.call_args_list[0].kwargs["trust_remote_code"],
                False,
            )

            model.needs_reload = True
            model.reset_model()
            self.assertIs(
                model_from_pretrained.call_args_list[1].kwargs["trust_remote_code"],
                False,
            )

            fake_peft = Mock(spec=PeftModel)
            fake_peft.dtype = torch.bfloat16
            fake_peft.named_parameters.return_value = []
            model.model = fake_peft
            model.peft_config = Mock()
            merged_peft = Mock()
            merged_peft.named_parameters.return_value = []
            merged_peft.merge_and_unload.return_value = cpu_base
            with patch("heretic.model.get_peft_model", return_value=merged_peft):
                model.get_merged_model()
            self.assertIs(
                model_from_pretrained.call_args_list[2].kwargs["trust_remote_code"],
                False,
            )

    def test_evaluation_model_switch_uses_initial_trust_then_reload_policy(
        self,
    ) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        base_loaded = make_dynamic_object(name_or_path="org/base")
        eval_loaded = make_dynamic_object(name_or_path="org/other")
        eval_reloaded = make_dynamic_object(name_or_path="org/other")
        base_cls = Mock()
        base_cls.from_pretrained.return_value = base_loaded
        other_cls = Mock()
        other_cls.from_pretrained.side_effect = [eval_loaded, eval_reloaded]

        with (
            patch("heretic.model.resolve_revision", return_value="a" * 40),
            patch(
                "heretic.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ),
            patch(
                "heretic.model.chat_template_supports_system_role", return_value=True
            ),
            patch(
                "heretic.model.get_model_class",
                side_effect=[base_cls, other_cls, other_cls],
            ),
            patch("heretic.model.check_model_resident"),
            patch("heretic.model.empty_cache"),
            patch("heretic.model.print"),
            patch.object(Model, "generate"),
            patch.object(Model, "get_layers", return_value=[]),
        ):
            settings = InitOnlySettings(
                model="org/base", model_commit="a" * 40, dtypes=["bfloat16"]
            )
            model = Model(settings)
            settings.model = "org/other"
            model.reset_model()
            self.assertIsNone(
                other_cls.from_pretrained.call_args_list[0].kwargs["trust_remote_code"]
            )
            model.needs_reload = True
            model.reset_model()
            self.assertIs(
                other_cls.from_pretrained.call_args_list[1].kwargs["trust_remote_code"],
                False,
            )

    def test_obtain_export_strategy_meta_load_uses_false_when_untrusted(self) -> None:
        fake_meta = Mock()
        fake_meta.get_memory_footprint.return_value = 1024**3
        model_class = Mock()
        model_class.from_pretrained.return_value = fake_meta
        model = cast(
            Model,
            SimpleNamespace(
                base_model_class=model_class,
                trusted_models=set(),
                revision_kwargs={"revision": "b" * 40},
            ),
        )
        with (
            patch("heretic.main.ask_if_unset", return_value=ExportStrategy.MERGE),
            patch("heretic.main.questionary.select"),
            patch("heretic.main.print"),
        ):
            settings = InitOnlySettings(
                model="org/test-model",
                model_commit="b" * 40,
                quantization=QuantizationMethod.BNB_4BIT,
            )
            result = obtain_export_strategy(settings, model)

        self.assertIs(result, ExportStrategy.MERGE)
        self.assertIs(
            model_class.from_pretrained.call_args.kwargs["trust_remote_code"], False
        )

    def test_real_builtin_model_with_auto_map_does_not_execute_on_reload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            sentinel = model_dir / "ran.txt"
            config = LlamaConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
            )
            tiny = LlamaForCausalLM(config)
            tiny.save_pretrained(model_dir)

            # Plant repository-side custom code alongside a built-in architecture.
            (model_dir / "modeling_custom.py").write_text(
                f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('ran')\n",
                encoding="utf-8",
            )
            custom_gen = model_dir / "custom_generate"
            custom_gen.mkdir()
            (custom_gen / "generate.py").write_text(
                f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('gen')\n",
                encoding="utf-8",
            )
            config_path = model_dir / "config.json"
            raw_config = json.loads(config_path.read_text(encoding="utf-8"))
            raw_config["auto_map"] = {
                "AutoModelForCausalLM": "modeling_custom.CustomModel"
            }
            config_path.write_text(json.dumps(raw_config), encoding="utf-8")

            tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
            with (
                patch(
                    "heretic.model.AutoTokenizer.from_pretrained",
                    return_value=tokenizer,
                ),
                patch(
                    "heretic.model.chat_template_supports_system_role",
                    return_value=True,
                ),
                patch("heretic.model.print"),
                patch.object(Model, "generate"),
            ):
                settings = InitOnlySettings(
                    model=str(model_dir),
                    dtypes=["float32"],
                    device_map="cpu",
                )
                model = Model(settings)
                self.assertEqual(model.trusted_models, set())
                self.assertFalse(sentinel.exists())

                model.needs_reload = True
                model.reset_model()
                self.assertFalse(sentinel.exists())


if __name__ == "__main__":
    unittest.main()
