# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from huggingface_hub import constants
from huggingface_hub.errors import RemoteEntryNotFoundError
from optuna.trial import create_trial
from transformers import LlamaConfig, LlamaForCausalLM

from heretic.config import InitOnlySettings, Settings
from heretic.model import Model
from heretic.utils import create_reproduce_folder, load_base_model_card

MODEL = "org/base"
TEXT_COMMIT = "a" * 40
VISION_COMMIT = "b" * 40


class ModelRevisionTests(unittest.TestCase):
    def setUp(self) -> None:
        # Exercise real revision resolution and config loading with two cached
        # versions of one repository. No weights or Hub access are needed.
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(constants, "HF_HUB_OFFLINE", True))
        self.enterContext(patch.object(constants, "HF_HUB_CACHE", str(self.directory)))
        repository = self.directory / "models--org--base"
        self.main = repository / "refs" / "main"
        self.snapshots = repository / "snapshots"
        self.main.parent.mkdir(parents=True)
        self.main.write_text(VISION_COMMIT)
        for commit, config in [
            (TEXT_COMMIT, {}),
            (VISION_COMMIT, {"vision_config": {}}),
        ]:
            snapshot = self.snapshots / commit
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text(json.dumps(config))
            (snapshot / "README.md").write_text(f"---\nlanguage: en\n---\n{commit}")

        self.tokenizer = self.enterContext(
            patch("heretic.model.AutoTokenizer.from_pretrained")
        )
        self.processor = self.enterContext(
            patch("heretic.model.AutoProcessor.from_pretrained")
        )
        self.text = self.enterContext(
            patch("heretic.model.AutoModelForCausalLM.from_pretrained")
        )
        self.vision = self.enterContext(
            patch("heretic.model.AutoModelForImageTextToText.from_pretrained")
        )
        self.enterContext(patch.object(Model, "generate"))
        self.enterContext(patch("heretic.model.print"))

    def test_explicit_commit_controls_architecture(self) -> None:
        Model(InitOnlySettings(model=MODEL, model_commit=TEXT_COMMIT))

        self.processor.assert_not_called()
        self.vision.assert_not_called()
        self.assertEqual(self.text.call_args.kwargs["revision"], TEXT_COMMIT)

    def test_adapter_records_the_resolved_base_revision(self) -> None:
        self.main.write_text(TEXT_COMMIT)
        self.text.return_value = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=16,
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=1,
            )
        )
        model = Model(InitOnlySettings(model=MODEL))
        model.apply_lora(2)
        model.model.save_pretrained(str(self.directory))

        config = (self.directory / "adapter_config.json").read_text(encoding="utf-8")
        self.assertEqual(json.loads(config)["revision"], TEXT_COMMIT)

    def test_default_revision_survives_reload_and_checkpoint_resume(self) -> None:
        settings = InitOnlySettings(model=MODEL)
        model = Model(settings)
        self.assertTrue(model.revision_pinned)
        self.tokenizer.assert_called_once_with(MODEL, revision=VISION_COMMIT)
        self.processor.assert_called_once_with(MODEL, revision=VISION_COMMIT)
        self.assertEqual(self.vision.call_args.kwargs["revision"], VISION_COMMIT)

        checkpoint = settings.model_dump_json()
        self.main.write_text(TEXT_COMMIT)
        model.needs_reload = True
        model.reset_model()
        Model(Settings.model_validate_init_only(json.loads(checkpoint), settings))

        self.text.assert_not_called()
        self.assertEqual(self.vision.call_count, 3)
        for call in self.vision.call_args_list:
            self.assertEqual(call.kwargs["revision"], VISION_COMMIT)

    def test_unresolved_ref_is_preserved_but_not_marked_as_pinned(self) -> None:
        settings = InitOnlySettings(model=MODEL, model_commit="release")
        # Simulate a loader that can still load the requested version even
        # though the Hub and cache could not supply a commit for it.
        with patch(
            "heretic.model.PretrainedConfig.get_config_dict", return_value=({}, {})
        ):
            model = Model(settings)

        self.assertFalse(model.revision_pinned)
        self.assertEqual(self.text.call_args.kwargs["revision"], "release")

    def test_local_directory_needs_no_hub_revision(self) -> None:
        (self.directory / "config.json").write_text("{}")
        with patch("heretic.model.resolve_revision") as resolve:
            model = Model(InitOnlySettings(model=str(self.directory)))

        resolve.assert_not_called()
        self.assertFalse(model.revision_pinned)
        self.tokenizer.assert_called_once_with(str(self.directory))
        self.assertNotIn("revision", self.text.call_args.kwargs)

    def test_evaluation_model_does_not_inherit_the_base_commit(self) -> None:
        settings = InitOnlySettings(model=MODEL, model_commit=VISION_COMMIT)
        model = Model(settings)
        settings.model = "org/other"
        with patch(
            "heretic.model.PretrainedConfig.get_config_dict", return_value=({}, {})
        ) as config:
            model.reset_model()

        self.assertIsNone(config.call_args.kwargs.get("revision"))
        self.assertIsNone(self.text.call_args.kwargs.get("revision"))

    def test_model_card_comes_from_the_pinned_commit(self) -> None:
        settings = InitOnlySettings(model=MODEL, model_commit=TEXT_COMMIT)
        card = load_base_model_card(settings)
        assert card is not None
        self.assertEqual(card.text.strip(), TEXT_COMMIT)

    def test_commit_without_a_readme_returns_no_card(self) -> None:
        settings = InitOnlySettings(model=MODEL, model_commit=TEXT_COMMIT)
        with patch(
            "heretic.utils.huggingface_hub.hf_hub_download",
            side_effect=RemoteEntryNotFoundError("missing", response=Mock()),
        ):
            self.assertIsNone(load_base_model_card(settings))

    def test_missing_cached_readme_returns_no_card_offline(self) -> None:
        settings = InitOnlySettings(model=MODEL, model_commit=TEXT_COMMIT)
        (self.snapshots / TEXT_COMMIT / "README.md").unlink()

        self.assertIsNone(load_base_model_card(settings))

    def test_export_preserves_original_commit_when_main_has_moved(self) -> None:
        settings = InitOnlySettings(model=MODEL, model_commit=TEXT_COMMIT)
        checkpoint = self.directory / "checkpoint.jsonl"
        checkpoint.write_text(settings.model_dump_json())
        trial = create_trial(
            value=1.0, user_attrs={"index": 1, "parameters": {}, "scores": []}
        )
        with (
            patch("heretic.utils.huggingface_hub.model_info") as info,
            patch("heretic.utils.get_requirements_dict", return_value={}),
        ):
            info.return_value.sha = VISION_COMMIT
            create_reproduce_folder(
                self.directory,
                settings,
                [],
                checkpoint,
                trial,
                uploaded_model_hashes={"model.safetensors": "0" * 64},
                include_system_information=False,
            )

        folder = self.directory / "reproduce"
        manifest = json.loads((folder / "reproduce.json").read_text(encoding="utf-8"))
        config = tomllib.loads((folder / "config.toml").read_text(encoding="utf-8"))
        self.assertEqual(manifest["settings"]["model_commit"], TEXT_COMMIT)
        self.assertEqual(config["model_commit"], TEXT_COMMIT)
        self.assertIn(
            f"/commit/{TEXT_COMMIT}", (folder / "README.md").read_text(encoding="utf-8")
        )
        self.assertEqual(settings.model_commit, TEXT_COMMIT)
        info.assert_not_called()
