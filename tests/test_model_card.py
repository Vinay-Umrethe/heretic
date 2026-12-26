# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

import httpx
from huggingface_hub import ModelCard, ModelCardData, constants
from huggingface_hub.errors import (
    EntryNotFoundError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    OfflineModeIsEnabled,
)
from optuna.trial import FrozenTrial, create_trial

from heretic.config import DatasetSpecification, Settings, SingleDatasetSpecification
from heretic.utils import build_model_card, get_readme_intro

if TYPE_CHECKING:
    from optuna import Trial

    from heretic.modifier import Modifier


class DummyModifier:
    modifier_name = "TestModifier"

    def render_trial_parameters(self, trial: Trial | FrozenTrial) -> dict[str, str]:
        return {"scale": "1.25"}


def make_settings(**values: Any) -> Settings:
    # Ensure no config.toml or HERETIC_* environment variables leak into tests.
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
                return Settings(**values)
        finally:
            os.chdir(previous_directory)


def make_trial() -> FrozenTrial:
    return create_trial(
        values=[],
        user_attrs={
            "parameters": {"scale": 1.25},
            "scores": [
                {
                    "name": "Refusals",
                    "score": {"value": 0.1, "md_display": "10%"},
                    "baseline": {"value": 0.9, "md_display": "90%"},
                }
            ],
        },
    )


class BuildModelCardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.modifier = cast("Modifier[Any]", DummyModifier())
        self.trial = make_trial()

    def test_hf_base_model_preserves_body_and_deduplicates_tags(self) -> None:
        settings = make_settings(
            model="org/base-model",
            upload_tags=["uncensored", "custom-tag", "heretic"],
        )
        existing_card = ModelCard(
            "---\n"
            "language: en\n"
            "tags:\n"
            "- existing\n"
            "- heretic\n"
            "- uncensored\n"
            "---\n"
            "# Original Model\n\nExisting description.\n"
        )
        expected_intro = get_readme_intro(
            settings,
            self.modifier,
            self.trial,
            contains_reproducibility_information=False,
        )

        with patch("heretic.utils.ModelCard.load", return_value=existing_card) as load:
            card = build_model_card(
                settings,
                self.modifier,
                self.trial,
                contains_reproducibility_information=False,
                create_if_missing=False,
            )

        load.assert_called_once_with("org/base-model")
        assert card is not None
        data = cast(ModelCardData, card.data)
        self.assertEqual(data.base_model, "org/base-model")
        self.assertEqual(data.language, "en")
        self.assertEqual(
            data.tags,
            ["existing", "heretic", "uncensored", "custom-tag"],
        )
        self.assertTrue(card.text.startswith(expected_intro))
        self.assertTrue(
            card.text.endswith("# Original Model\n\nExisting description.\n")
        )
        assert data.tags is not None
        self.assertNotIn("reproducible", data.tags)

    def test_hf_base_model_load_errors_create_fresh_card_when_enabled(self) -> None:
        settings = make_settings(
            model="org/missing-card-model",
            upload_tags=["custom-tag"],
        )
        response = httpx.Response(
            404, request=httpx.Request("GET", "https://huggingface.co")
        )
        errors: list[Exception] = [
            EntryNotFoundError("README.md not found"),
            LocalEntryNotFoundError("not in local cache"),
            OfflineModeIsEnabled("offline mode"),
            HfHubHTTPError("404 Client Error", response=response),
            httpx.ConnectError("network unreachable"),
            OSError("connection reset"),
        ]

        for error in errors:
            with self.subTest(error=type(error).__name__):
                with patch("heretic.utils.ModelCard.load", side_effect=error):
                    card = build_model_card(
                        settings,
                        self.modifier,
                        self.trial,
                        contains_reproducibility_information=False,
                        create_if_missing=True,
                    )

                assert card is not None
                output_path = (
                    self.root / f"save-{type(error).__name__}" / constants.REPOCARD_NAME
                )
                card.save(output_path)

                reloaded = ModelCard.load(output_path)
                self.assertEqual(reloaded.data.base_model, "org/missing-card-model")
                self.assertEqual(reloaded.data.tags, ["heretic", "custom-tag"])
                self.assertIn("org/missing-card-model", reloaded.text)
                self.assertIn("TestModifier", reloaded.text)
                self.assertIn("Refusals", reloaded.text)

    def test_hf_base_model_load_errors_reraise_when_create_if_missing_false(
        self,
    ) -> None:
        settings = make_settings(model="org/missing-card-model")
        with (
            patch(
                "heretic.utils.ModelCard.load",
                side_effect=EntryNotFoundError("README.md not found"),
            ),
            self.assertRaises(EntryNotFoundError),
        ):
            build_model_card(
                settings,
                self.modifier,
                self.trial,
                create_if_missing=False,
            )

    def test_local_base_model_with_readme_hides_path_and_omits_base_model(self) -> None:
        local_model = self.root / "private-local-model"
        local_model.mkdir()
        (local_model / constants.REPOCARD_NAME).write_text(
            "---\ntags:\n- local-tag\n---\nLocal model body.\n",
            encoding="utf-8",
        )
        settings = make_settings(
            model=str(local_model),
            upload_tags=["custom-tag"],
        )

        card = build_model_card(
            settings,
            self.modifier,
            self.trial,
            contains_reproducibility_information=False,
            create_if_missing=False,
        )

        assert card is not None
        data = cast(ModelCardData, card.data)
        self.assertIsNone(data.base_model)
        self.assertEqual(data.tags, ["local-tag", "heretic", "custom-tag"])
        self.assertIn("a model", card.text)
        self.assertNotIn(str(local_model), card.text)
        self.assertNotIn("private-local-model", card.text)
        self.assertTrue(card.text.endswith("Local model body.\n"))

    def test_local_base_model_without_readme_respects_create_if_missing(self) -> None:
        local_model = self.root / "empty-local-model"
        local_model.mkdir()
        settings = make_settings(
            model=str(local_model),
            upload_tags=["custom-tag"],
        )

        self.assertIsNone(
            build_model_card(
                settings,
                self.modifier,
                self.trial,
                create_if_missing=False,
            )
        )

        card = build_model_card(
            settings,
            self.modifier,
            self.trial,
            create_if_missing=True,
        )
        assert card is not None
        output_path = self.root / "exported-local" / constants.REPOCARD_NAME
        card.save(output_path)

        reloaded = ModelCard.load(output_path)
        self.assertIsNone(reloaded.data.base_model)
        self.assertEqual(reloaded.data.tags, ["heretic", "custom-tag"])
        self.assertIn("a model", reloaded.text)
        self.assertNotIn(str(local_model), str(reloaded))
        self.assertNotIn("empty-local-model", str(reloaded))

    def test_reproducibility_mode_adds_tag_datasets_and_tip(self) -> None:
        settings = make_settings(
            model="org/repro-model",
            upload_tags=["custom-tag"],
        )
        dataset_specifications: list[DatasetSpecification] = [
            SingleDatasetSpecification(
                dataset="org/dataset-a",
                split="train",
                column="text",
                commit="a" * 40,
            ),
            [
                SingleDatasetSpecification(
                    dataset="org/dataset-b",
                    split="train",
                    column="text",
                    commit="b" * 40,
                ),
                SingleDatasetSpecification(
                    dataset="org/dataset-a",
                    split="validation",
                    column="text",
                    commit="a" * 40,
                ),
                SingleDatasetSpecification(
                    dataset="org/dataset-c",
                    split="train",
                    column="text",
                    commit="c" * 40,
                ),
            ],
        ]

        with patch("heretic.utils.ModelCard.load", return_value=ModelCard("")):
            card = build_model_card(
                settings,
                self.modifier,
                self.trial,
                contains_reproducibility_information=True,
                dataset_specifications=dataset_specifications,
                create_if_missing=False,
            )

        assert card is not None
        output_path = self.root / "repro" / constants.REPOCARD_NAME
        card.save(output_path)

        reloaded = ModelCard.load(output_path)
        self.assertEqual(
            reloaded.data.tags,
            ["heretic", "custom-tag", "reproducible"],
        )
        self.assertEqual(
            reloaded.data.datasets,
            ["org/dataset-a", "org/dataset-b", "org/dataset-c"],
        )
        self.assertEqual(reloaded.data.base_model, "org/repro-model")
        self.assertIn("This model is reproducible!", reloaded.text)

    def test_save_overwrites_existing_peft_readme(self) -> None:
        save_directory = self.root / "adapter-output"
        save_directory.mkdir()
        readme_path = save_directory / constants.REPOCARD_NAME
        readme_path.write_text(
            "---\nlibrary_name: peft\nbase_model: org/base-model\n---\n"
            "# Model Card for Model ID\n\nDefault PEFT boilerplate.\n",
            encoding="utf-8",
        )
        settings = make_settings(
            model="org/base-model",
            upload_tags=["uncensored"],
        )

        with patch(
            "heretic.utils.ModelCard.load",
            return_value=ModelCard("---\ntags:\n- base\n---\nBase body.\n"),
        ):
            card = build_model_card(
                settings,
                self.modifier,
                self.trial,
                contains_reproducibility_information=False,
                create_if_missing=True,
            )

        assert card is not None
        card.save(readme_path)

        reloaded = ModelCard.load(readme_path)
        self.assertEqual(reloaded.data.base_model, "org/base-model")
        self.assertEqual(reloaded.data.tags, ["base", "heretic", "uncensored"])
        self.assertNotIn("Default PEFT boilerplate.", reloaded.text)
        self.assertTrue(reloaded.text.endswith("Base body.\n"))


if __name__ == "__main__":
    unittest.main()
