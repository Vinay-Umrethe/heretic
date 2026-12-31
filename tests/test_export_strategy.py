# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

from pydantic import ValidationError
from transformers import AutoModelForCausalLM

from heretic.config import ExportStrategy, Settings
from heretic.main import obtain_export_strategy
from heretic.model import Model
from heretic.utils import generate_config_toml

STRATEGIES = (ExportStrategy.BOTH, ExportStrategy.MERGE, ExportStrategy.ADAPTER)


def make_settings(**values: Any) -> Settings:
    # Ensure no config.toml or HERETIC_* environment variables
    # from the surrounding environment leak into the test.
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


# obtain_export_strategy() needs a real Model object for exactly one
# situation. When the base model is loaded with bnb_4bit quantization
# and no export strategy was configured, then before asking the user
# to choose, it estimates the RAM requirement by building an empty
# skeleton of the base model. For that, it needs the base model
# class, the trusted model IDs and the revision keyword arguments
# from the loaded model. In every other situation,
# it simply returns the strategy and it never reads the model at all.
#
# Tests use default quantization or an already configured strategy,
# so the model must never be read. If a future change starts reading
# the model on those paths, the tests will fail.
UNUSED_MODEL = cast(Model, None)

# QUANTIZED_MODEL is used only by the test covering the bnb_4bit
# situation described above. This object carries the values that
# obtain_export_strategy function reads before trying to build the
# empty skeleton. In that test, the build is patched to raise an exception.
#
# The function catches that exception and prints general RAM guidance
# instead of a precise estimate. The test checks the revision used
# for the estimate, the quantization warning and the chosen strategy.
QUANTIZED_MODEL = cast(
    Model,
    SimpleNamespace(
        base_model_class=AutoModelForCausalLM,
        trusted_models=set(),
        revision_kwargs={"revision": "a" * 40},
    ),
)


class ExportStrategySettingsTests(unittest.TestCase):
    def test_accepts_every_strategy(self) -> None:
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                settings = make_settings(export_strategy=strategy.value)

                self.assertIs(settings.export_strategy, strategy)

    def test_rejects_unknown_strategy(self) -> None:
        with self.assertRaises(ValidationError):
            make_settings(export_strategy="dummy_strategy")

    def test_every_strategy_is_written_to_config_toml(self) -> None:
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                settings = make_settings(export_strategy=strategy)

                self.assertIn(
                    f'export_strategy = "{strategy.value}"',
                    generate_config_toml(settings),
                )

    def test_every_strategy_survives_reproduction_loading(self) -> None:
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                settings = make_settings(export_strategy=strategy)

                # This is how settings are stored in reproduce.json and read
                # back when reproducing a model.
                restored = Settings.model_validate_init_only(
                    json.loads(settings.model_dump_json()), settings
                )

                self.assertIs(restored.export_strategy, strategy)


class ObtainExportStrategyTests(unittest.TestCase):
    def test_configured_strategy_is_used_without_asking(self) -> None:
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                with patch("heretic.main.questionary.select") as select:
                    result = obtain_export_strategy(
                        make_settings(export_strategy=strategy), model=UNUSED_MODEL
                    )

                self.assertIs(result, strategy)
                select.return_value.ask.assert_not_called()

    def test_unset_strategy_uses_the_answered_choice(self) -> None:
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                with (
                    patch(
                        "heretic.main.ask_if_unset",
                        side_effect=lambda value, question, unsafe=False: (
                            question.ask()
                        ),
                    ),
                    patch("heretic.main.questionary.select") as select,
                ):
                    select.return_value.ask.return_value = strategy
                    result = obtain_export_strategy(make_settings(), model=UNUSED_MODEL)

                self.assertIs(result, strategy)
                select.return_value.ask.assert_called_once_with()

    def test_configured_strategy_skips_quantization_warning(self) -> None:
        # A configured strategy means that the RAM warning is skipped.
        # obtain_export_strategy then returns the configured strategy
        # without asking and without reading the model.
        with patch("heretic.main.print") as output:
            result = obtain_export_strategy(
                make_settings(quantization="bnb_4bit", export_strategy="both"),
                model=UNUSED_MODEL,
            )

        self.assertIs(result, ExportStrategy.BOTH)
        output.assert_not_called()

    def test_unset_strategy_in_quantized_mode_warns_and_asks(self) -> None:
        with (
            patch.object(
                QUANTIZED_MODEL.base_model_class,
                "from_pretrained",
                side_effect=RuntimeError,
            ) as load,
            patch("heretic.main.print") as output,
            patch(
                "heretic.main.ask_if_unset",
                side_effect=lambda value, question, unsafe=False: question.ask(),
            ),
            patch("heretic.main.questionary.select") as select,
        ):
            select.return_value.ask.return_value = ExportStrategy.BOTH
            result = obtain_export_strategy(
                make_settings(quantization="bnb_4bit"), model=QUANTIZED_MODEL
            )

        load.assert_called_once()
        self.assertEqual(
            load.call_args.kwargs["revision"],
            QUANTIZED_MODEL.revision_kwargs["revision"],
        )
        self.assertIs(result, ExportStrategy.BOTH)
        printed = " ".join(str(call.args) for call in output.call_args_list)
        self.assertIn(
            "The model was loaded with quantization. Merging requires reloading the base model.",
            printed,
        )


if __name__ == "__main__":
    unittest.main()
