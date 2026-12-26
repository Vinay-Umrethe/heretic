# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rich.console import Console

from heretic.config import Settings
from heretic.model import (
    Model,
    UnsupportedModelFormatError,
    _is_gguf_only_file_list,
    validate_supported_model_format,
)


class GgufFileListTests(unittest.TestCase):
    def test_detects_gguf_only_lists(self) -> None:
        self.assertTrue(_is_gguf_only_file_list(["README.md", "gemma-4-q4_0.gguf"]))
        self.assertTrue(_is_gguf_only_file_list(["subdir/MODEL.GGUF"]))

    def test_allows_lists_with_supported_transformers_weights(self) -> None:
        supported_files = [
            "model.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
            "model.pt",
            "model.pth",
            "tf_model.h5",
            "flax_model.msgpack",
        ]
        for filename in supported_files:
            with self.subTest(filename=filename):
                self.assertFalse(
                    _is_gguf_only_file_list(["model.gguf", "README.md", filename])
                )

    def test_allows_empty_or_metadata_only_lists(self) -> None:
        self.assertFalse(_is_gguf_only_file_list([]))
        self.assertFalse(_is_gguf_only_file_list(["README.md", "tokenizer.json"]))


class ValidateSupportedModelFormatTests(unittest.TestCase):
    def test_rejects_direct_gguf_paths_without_calling_hub(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            existing_gguf = Path(directory, "model.gguf")
            existing_gguf.write_bytes(b"GGUF")
            cases = [
                "/nonexistent/model.gguf",
                "/nonexistent/MODEL.GGUF",
                f"  {existing_gguf}  ",
                str(existing_gguf),
            ]
            with patch("heretic.model.is_hf_path") as mock_is_hf_path:
                for model in cases:
                    with self.subTest(model=model):
                        with self.assertRaises(UnsupportedModelFormatError) as ctx:
                            validate_supported_model_format(model)
                        self.assertIsInstance(ctx.exception, ValueError)
                        message = str(ctx.exception)
                        self.assertIn("GGUF", message)
                        self.assertIn("Safetensors", message)
                mock_is_hf_path.assert_not_called()

    def test_rejects_local_directory_with_only_gguf_weights(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "README.md").write_text("info", encoding="utf-8")
            Path(directory, "tokenizer.json").write_text("{}", encoding="utf-8")
            nested = Path(directory, "Q4_K_M")
            nested.mkdir()
            Path(nested, "gemma-q4_k_m.gguf").write_bytes(b"GGUF")

            with patch("heretic.model.is_hf_path") as mock_is_hf_path:
                with self.assertRaises(UnsupportedModelFormatError) as ctx:
                    validate_supported_model_format(directory)
                mock_is_hf_path.assert_not_called()

            message = str(ctx.exception)
            self.assertIn("GGUF", message)
            self.assertIn("Safetensors", message)

    def test_allows_local_directory_with_safetensors_weights(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "model.safetensors").write_bytes(b"")
            validate_supported_model_format(directory)

            Path(directory, "model.gguf").write_bytes(b"GGUF")
            validate_supported_model_format(directory)

    def test_allows_local_directory_named_gguf_if_it_contains_safetensors(self) -> None:
        with tempfile.TemporaryDirectory() as parent:
            directory = Path(parent, "model.gguf")
            directory.mkdir()
            Path(directory, "model.safetensors").write_bytes(b"")

            validate_supported_model_format(str(directory))

    def test_allows_local_directory_with_bin_weights(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "pytorch_model.bin").write_bytes(b"")
            validate_supported_model_format(directory)

    def test_rejects_hf_repo_with_only_gguf_files(self) -> None:
        with (
            patch("heretic.model.is_hf_path", return_value=True),
            patch(
                "heretic.model.huggingface_hub.list_repo_files",
                return_value=["README.md", "gemma-4-q4_0.gguf"],
            ) as mock_list,
        ):
            with self.assertRaises(UnsupportedModelFormatError) as ctx:
                validate_supported_model_format("org/gemma-gguf", revision="abc123")

        mock_list.assert_called_once_with("org/gemma-gguf", revision="abc123")
        message = str(ctx.exception)
        self.assertIn("GGUF", message)
        self.assertIn("Safetensors", message)

    def test_allows_hf_repo_with_both_gguf_and_safetensors(self) -> None:
        with (
            patch("heretic.model.is_hf_path", return_value=True),
            patch(
                "heretic.model.huggingface_hub.list_repo_files",
                return_value=["README.md", "model.gguf", "model.safetensors"],
            ),
        ):
            validate_supported_model_format("org/mixed-model")

    def test_hf_repo_inspection_errors_fall_through_silently(self) -> None:
        for error in [OSError("offline"), RuntimeError("404 Not Found")]:
            with self.subTest(error=error):
                with (
                    patch("heretic.model.is_hf_path", return_value=True),
                    patch(
                        "heretic.model.huggingface_hub.list_repo_files",
                        side_effect=error,
                    ),
                ):
                    validate_supported_model_format("org/unreachable-model")

    def test_invalid_non_gguf_local_path_falls_through_silently(self) -> None:
        validate_supported_model_format("/nonexistent/local/model")

    def test_blank_model_string_does_not_scan_cwd(self) -> None:
        with patch("heretic.model.os.walk") as mock_walk:
            validate_supported_model_format("   ")
        mock_walk.assert_not_called()

    def test_model_init_rejects_gguf_before_loading_tokenizer(self) -> None:
        with patch.object(sys, "argv", ["heretic"]):
            settings = Settings(
                model="/nonexistent/model.gguf",
                model_commit="abc123",
            )
        with (
            patch(
                "heretic.model.validate_supported_model_format",
                side_effect=UnsupportedModelFormatError("rejected"),
            ) as mock_validate,
            patch("heretic.model.AutoTokenizer.from_pretrained") as mock_tokenizer,
        ):
            with self.assertRaises(UnsupportedModelFormatError):
                Model(settings)
        mock_validate.assert_called_once_with("/nonexistent/model.gguf", "abc123")
        mock_tokenizer.assert_not_called()


class CliUnsupportedModelFormatTests(unittest.TestCase):
    def test_cli_exits_with_status_1_and_clean_error_message(self) -> None:
        import heretic.main as main_module

        output = io.StringIO()
        console = Console(file=output, highlight=False, no_color=True, width=200)
        model_path = "/nonexistent/model[1].gguf"

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_dir = os.path.join(directory, "checkpoints")
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "heretic",
                        "--model",
                        model_path,
                        "--study-checkpoint-dir",
                        checkpoint_dir,
                    ],
                ),
                patch.object(main_module, "print", console.print),
                patch("heretic.model.print", console.print),
                patch(
                    "heretic.model.AutoTokenizer.from_pretrained",
                    side_effect=AssertionError("tokenizer should not be loaded"),
                ),
            ):
                with self.assertRaises(SystemExit) as ctx:
                    main_module.run()

        self.assertEqual(ctx.exception.code, 1)
        rendered = output.getvalue()
        self.assertIn("Error:", rendered)
        self.assertIn("GGUF", rendered)
        self.assertIn("Safetensors", rendered)
        self.assertIn(model_path, rendered)
        self.assertNotIn("Traceback", rendered)


if __name__ == "__main__":
    unittest.main()
