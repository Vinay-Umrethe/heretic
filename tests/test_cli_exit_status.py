# SPDX-License-Identifier: AGPL-3.0-or-later

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from sysconfig import get_path


class TestCliExitStatus(unittest.TestCase):
    def run_cli(self, config_text: str, *args: str) -> subprocess.CompletedProcess[str]:
        launcher_name = "heretic.exe" if os.name == "nt" else "heretic"
        executable = Path(get_path("scripts")) / launcher_name
        self.assertTrue(executable.is_file(), f"Console script missing: {executable}")
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.toml"
            config.write_text(config_text, encoding="utf-8")
            excluded = {
                "FORCE_COLOR",
                "PY_COLORS",
                "PYTHONHOME",
                "PYTHONPATH",
                "TTY_COMPATIBLE",
            }
            env = {
                name: value
                for name, value in os.environ.items()
                if not name.upper().startswith("HERETIC_")
                and name.upper() not in excluded
            }
            env.update(
                HERETIC_CONFIG_FILE=str(config),
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                PYTHONIOENCODING="utf-8",
                NO_COLOR="1",
                COLUMNS="100",
            )
            return subprocess.run(
                [executable, *args],
                cwd=directory,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                encoding="utf-8",
                timeout=90,
                check=False,
            )

    def assert_config_error(
        self, result: subprocess.CompletedProcess[str], field: str
    ) -> None:
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 2, output)
        self.assertIn("Configuration contains", output)
        self.assertIn(f"{field}:", output)
        self.assertIn("heretic --help", output)
        self.assertNotIn("Traceback (most recent call last)", output)

    def test_invalid_toml_value(self) -> None:
        self.assert_config_error(
            self.run_cli('model = "unused-in-test"\nbatch_size = -1\n'),
            "batch_size",
        )

    def test_cli_overrides_valid_toml_value(self) -> None:
        self.assert_config_error(
            self.run_cli(
                'model = "unused-in-test"\nbatch_size = 1\n',
                "--batch-size=-1",
            ),
            "batch_size",
        )

    def test_missing_required_model(self) -> None:
        self.assert_config_error(self.run_cli("batch_size = 1\n"), "model")

    def test_help_does_not_fail_on_invalid_config(self) -> None:
        result = self.run_cli('model = "unused-in-test"\nbatch_size = -1\n', "--help")
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
        self.assertIn("usage:", output.lower())
