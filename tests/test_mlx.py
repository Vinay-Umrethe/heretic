# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

from pydantic import ValidationError
from rich.markup import escape

from heretic import main as heretic_main
from heretic.config import Settings
from heretic.mlx import (
    MLX_VALID_DTYPES,
    MLX_VALID_Q_MODES,
    MlxConversionError,
    MlxNotInstalledError,
    convert_to_mlx,
    validate_mlx_conversion_ready,
)
from heretic.utils import generate_config_toml


def _fake_mlx_modules(convert: Mock) -> dict[str, types.ModuleType | None]:
    mlx_mod = types.ModuleType("mlx")
    mlx_core_mod = types.ModuleType("mlx.core")
    mlx_lm_mod: Any = types.ModuleType("mlx_lm")
    mlx_lm_mod.convert = convert
    return {
        "mlx": mlx_mod,
        "mlx.core": mlx_core_mod,
        "mlx_lm": mlx_lm_mod,
    }


class MlxConversionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output_dir = self.root / "mlx-out"

    def test_missing_mlx_raises_not_installed_with_platform_hints(self) -> None:
        cases = [
            ("darwin", "pip install mlx-lm"),
            ("linux", 'pip install "mlx[cpu]" mlx-lm'),
            ("linux", 'pip install "mlx[cuda12]" mlx-lm'),
            ("win32", "pip install mlx-lm"),
        ]
        for platform, expected_hint in cases:
            with self.subTest(platform=platform, expected_hint=expected_hint):
                with (
                    patch.dict(
                        sys.modules,
                        {"mlx": None, "mlx.core": None, "mlx_lm": None},
                    ),
                    patch.object(sys, "platform", platform),
                ):
                    with self.assertRaises(MlxNotInstalledError) as ctx:
                        validate_mlx_conversion_ready(self.output_dir)

                message = str(ctx.exception)
                self.assertIn("mlx", message)
                self.assertIn("mlx-lm", message)
                self.assertIn(expected_hint, message)

    def test_missing_mlx_lm_only_raises_not_installed(self) -> None:
        fake_convert = Mock()
        modules = _fake_mlx_modules(fake_convert)
        modules["mlx_lm"] = None
        with patch.dict(sys.modules, modules):
            with self.assertRaises(MlxNotInstalledError):
                convert_to_mlx("org/model", self.output_dir)

    def test_existing_output_path_fails_before_calling_convert(self) -> None:
        self.output_dir.mkdir()
        fake_convert = Mock()
        with patch.dict(sys.modules, _fake_mlx_modules(fake_convert)):
            with self.assertRaisesRegex(MlxConversionError, "already exists"):
                convert_to_mlx("org/model", self.output_dir)

        fake_convert.assert_not_called()

    def test_blank_paths_and_invalid_options_raise(self) -> None:
        fake_convert = Mock()
        with patch.dict(sys.modules, _fake_mlx_modules(fake_convert)):
            with self.assertRaisesRegex(
                MlxConversionError, "Source model must not be empty"
            ):
                convert_to_mlx("   ", self.output_dir)

            with self.assertRaisesRegex(
                MlxConversionError, "Output path must not be empty"
            ):
                validate_mlx_conversion_ready("  ")

            with self.assertRaisesRegex(MlxConversionError, "dtype"):
                validate_mlx_conversion_ready(self.output_dir, dtype="int8")

            with self.assertRaisesRegex(MlxConversionError, "quantization mode"):
                validate_mlx_conversion_ready(self.output_dir, q_mode="int4")

        fake_convert.assert_not_called()

    def test_valid_constants_match_contract(self) -> None:
        self.assertEqual(MLX_VALID_DTYPES, ("float16", "bfloat16", "float32"))
        self.assertEqual(MLX_VALID_Q_MODES, ("affine", "mxfp4", "nvfp4", "mxfp8"))

    def test_convert_to_mlx_forwards_all_arguments_and_returns_path(self) -> None:
        fake_convert = Mock()
        with patch.dict(sys.modules, _fake_mlx_modules(fake_convert)):
            result = convert_to_mlx(
                "org/model",
                str(self.output_dir),
                quantize=True,
                q_bits=4,
                q_group_size=64,
                q_mode="affine",
                dtype="bfloat16",
                revision="deadbeef",
                trust_remote_code=True,
            )

        self.assertEqual(result, self.output_dir)
        self.assertIsInstance(result, Path)
        fake_convert.assert_called_once_with(
            hf_path="org/model",
            mlx_path=str(self.output_dir),
            quantize=True,
            q_group_size=64,
            q_bits=4,
            q_mode="affine",
            dtype="bfloat16",
            revision="deadbeef",
            trust_remote_code=True,
        )

    def test_convert_to_mlx_wraps_value_error(self) -> None:
        fake_convert = Mock(side_effect=ValueError("bad quantization config"))
        with patch.dict(sys.modules, _fake_mlx_modules(fake_convert)):
            with self.assertRaisesRegex(
                MlxConversionError, "bad quantization config"
            ) as ctx:
                convert_to_mlx("org/model", self.output_dir)

        self.assertIsInstance(ctx.exception.__cause__, ValueError)


def _make_settings(**values: Any) -> Settings:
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


class MlxSettingsTests(unittest.TestCase):
    def test_accepts_mlx_fields_and_model_action(self) -> None:
        settings = _make_settings(
            convert_mlx="./out",
            mlx_quantize=True,
            mlx_q_bits=4,
            mlx_q_group_size=64,
            mlx_q_mode="mxfp4",
            mlx_dtype="float16",
            model_action="mlx",
        )

        self.assertEqual(settings.convert_mlx, "./out")
        self.assertTrue(settings.mlx_quantize)
        self.assertEqual(settings.mlx_q_bits, 4)
        self.assertEqual(settings.mlx_q_group_size, 64)
        self.assertEqual(settings.mlx_q_mode, "mxfp4")
        self.assertEqual(settings.mlx_dtype, "float16")
        self.assertEqual(settings.model_action, "mlx")

    def test_rejects_invalid_mlx_settings(self) -> None:
        with self.assertRaises(ValidationError):
            _make_settings(mlx_dtype="int8")

        with self.assertRaises(ValidationError):
            _make_settings(mlx_q_bits=0)

        with self.assertRaises(ValidationError):
            _make_settings(mlx_q_group_size=0)

        with self.assertRaises(ValidationError):
            _make_settings(mlx_q_mode="int4")

    def test_excluded_mlx_fields_are_omitted_from_config_toml(self) -> None:
        settings = _make_settings(
            convert_mlx="./out",
            mlx_quantize=True,
            mlx_q_bits=4,
            mlx_q_group_size=64,
            mlx_q_mode="affine",
            mlx_dtype="bfloat16",
            model_action="mlx",
        )

        toml_output = generate_config_toml(settings)
        for field_name in (
            "convert_mlx",
            "mlx_quantize",
            "mlx_q_bits",
            "mlx_q_group_size",
            "mlx_q_mode",
            "mlx_dtype",
        ):
            self.assertNotIn(field_name, toml_output)

        self.assertIn('model_action = "mlx"', toml_output)


class MlxCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output_dir = self.root / "mlx-out"

    def _run_cli(
        self,
        argv: list[str],
        *,
        config_toml: str = "",
        convert_side_effect: Any = None,
    ) -> tuple[Mock, Mock, SystemExit | None]:
        config_path = self.root / "config.toml"
        config_path.write_text(config_toml)

        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("HERETIC_")
        }
        environment["HERETIC_CONFIG_FILE"] = str(config_path)

        convert_mock = Mock(
            return_value=self.output_dir,
            side_effect=convert_side_effect,
        )
        print_mock = Mock()
        exit_error: SystemExit | None = None

        with (
            patch.dict(os.environ, environment, clear=True),
            patch.object(sys, "argv", argv),
            patch.object(heretic_main, "convert_to_mlx", convert_mock),
            patch.object(heretic_main, "print", print_mock),
        ):
            try:
                heretic_main.run()
            except SystemExit as error:
                exit_error = error

        return convert_mock, print_mock, exit_error

    def test_convert_mlx_with_positional_model(self) -> None:
        convert_mock, print_mock, exit_error = self._run_cli(
            [
                "heretic",
                "--convert-mlx",
                str(self.output_dir),
                "org/model",
            ]
        )

        self.assertIsNone(exit_error)
        convert_mock.assert_called_once_with(
            "org/model",
            str(self.output_dir),
            quantize=False,
            q_bits=None,
            q_group_size=None,
            q_mode="affine",
            dtype=None,
            revision=None,
            trust_remote_code=False,
        )
        printed = "\n".join(
            str(call.args[0]) for call in print_mock.call_args_list if call.args
        )
        self.assertIn(
            f"MLX model saved to [bold]{escape(str(self.output_dir))}[/].", printed
        )

    def test_convert_mlx_with_explicit_model_flag(self) -> None:
        convert_mock, _, exit_error = self._run_cli(
            [
                "heretic",
                "--model",
                "org/explicit",
                "--convert-mlx",
                str(self.output_dir),
                "--mlx-quantize",
                "--mlx-q-bits",
                "4",
                "--mlx-q-group-size",
                "64",
                "--mlx-q-mode",
                "affine",
                "--mlx-dtype",
                "float16",
                "--model-commit",
                "abc123",
            ]
        )

        self.assertIsNone(exit_error)
        convert_mock.assert_called_once_with(
            "org/explicit",
            str(self.output_dir),
            quantize=True,
            q_bits=4,
            q_group_size=64,
            q_mode="affine",
            dtype="float16",
            revision="abc123",
            trust_remote_code=False,
        )

    def test_convert_mlx_uses_model_from_config_toml(self) -> None:
        convert_mock, _, exit_error = self._run_cli(
            ["heretic", "--convert-mlx", str(self.output_dir)],
            config_toml='model = "org/from-config"\n',
        )

        self.assertIsNone(exit_error)
        convert_mock.assert_called_once_with(
            "org/from-config",
            str(self.output_dir),
            quantize=False,
            q_bits=None,
            q_group_size=None,
            q_mode="affine",
            dtype=None,
            revision=None,
            trust_remote_code=False,
        )

    def test_convert_mlx_with_blank_model_exits_2(self) -> None:
        convert_mock, print_mock, exit_error = self._run_cli(
            ["heretic", "--model", "   ", "--convert-mlx", str(self.output_dir)],
        )

        assert exit_error is not None
        self.assertEqual(exit_error.code, 2)
        convert_mock.assert_not_called()
        printed = "\n".join(
            str(call.args[0]) for call in print_mock.call_args_list if call.args
        )
        self.assertIn("A model must be specified for --convert-mlx.", printed)

    def test_convert_mlx_error_is_escaped_and_exits_1(self) -> None:
        raw_error = "bad [red]path[/red]!"
        _, print_mock, exit_error = self._run_cli(
            ["heretic", "--model", "org/model", "--convert-mlx", str(self.output_dir)],
            convert_side_effect=MlxConversionError(raw_error),
        )

        assert exit_error is not None
        self.assertEqual(exit_error.code, 1)
        printed = "\n".join(
            str(call.args[0]) for call in print_mock.call_args_list if call.args
        )
        self.assertIn(f"[red]Error: {escape(raw_error)}[/]", printed)


if __name__ == "__main__":
    unittest.main()
