# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import os
import subprocess
import sysconfig
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from optuna import load_study
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from tiny_model import write_tiny_model

from heretic.config import InitOnlySettings
from heretic.utils import generate_reproduce_json

# The installed console script: these tests run the real CLI in a subprocess.
HERETIC = Path(sysconfig.get_path("scripts")) / "heretic"


def run_heretic(
    directory: Path, *arguments: str, keys: str = "", saves: int = 1
) -> tuple[str, int]:
    """
    Runs heretic in the given directory, typing the given keys, and returns its
    output and exit status. Heretic is stopped if it restores the model a second
    time or saves it more often than expected, because it might never end.
    """

    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("HERETIC_", "HF_"))
    }
    # Keeps Rich from wrapping or coloring the messages checked below.
    environment["COLUMNS"] = "200"
    environment["TTY_COMPATIBLE"] = "0"
    # The model and the prompts are local: nothing may be downloaded.
    environment["HF_HUB_OFFLINE"] = "1"
    # One thread is enough for the tiny model. With more, the runs that are
    # started at the same time slow each other down.
    environment["OMP_NUM_THREADS"] = "1"

    with subprocess.Popen(
        [HERETIC, *arguments],
        cwd=directory,
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
    ) as process:
        assert process.stdin is not None and process.stdout is not None
        # Stops heretic if it hangs in any other way.
        timer = threading.Timer(600, process.kill)
        timer.start()
        process.stdin.write(keys)
        process.stdin.close()
        output = ""

        for line in process.stdout:
            output += line

            if (
                output.count("Restoring model from") > 1
                or output.count("Model saved to") > saves
            ):
                process.kill()
                break

        timer.cancel()

    return output, process.returncode


class PredefinedActionTests(unittest.TestCase):
    root: Path
    original: tuple[str, int]
    reproduction: tuple[str, int]
    interactive_reproduction: tuple[str, int]

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        config = write_tiny_model(cls.root)

        # A run with a predefined action, but without a predefined trial. The keys
        # choose the first trial, then go up from the first entry of the menu
        # to the last one, "Exit program".
        original = cls.root / "original"
        original.mkdir()
        (original / "config.toml").write_text(
            config.replace("trial_index = 0\n", ""), encoding="utf-8"
        )
        cls.original = run_heretic(original, keys="\r" + "\x1b[A" + "\r")

        journals = list((original / "checkpoints").glob("*.jsonl"))

        if len(journals) != 1:
            raise AssertionError(
                f"heretic failed on the tiny model\n\n{cls.original[0]}"
            )

        # The reproduce.json that an upload would create, except that the action
        # is to save the model, and that there are no hashes to compare with.
        study = load_study(
            study_name="heretic",
            storage=JournalStorage(JournalFileBackend(str(journals[0]))),
        )
        settings = InitOnlySettings.model_validate(
            json.loads(study.user_attrs["settings"])
        )

        def reproduce(
            name: str, model_action: str | None, keys: str, saves: int
        ) -> tuple[str, int]:
            directory = cls.root / name
            directory.mkdir()
            (directory / "reproduce.json").write_text(
                generate_reproduce_json(
                    settings.model_copy(update={"model_action": model_action}),
                    study.trials[0],
                    timestamp="2026-01-01T00:00:00",
                    uploaded_model_hashes={},
                    include_system_information=False,
                ),
                encoding="utf-8",
            )
            return run_heretic(
                directory,
                "--reproduce",
                "reproduce.json",
                "--save-directory",
                "out",
                "--ignore-mismatches",
                "true",
                keys=keys,
                saves=saves,
            )

        # The two reproductions don't depend on each other, so they run at the same
        # time, to save time. The keys for the second one choose "Save" twice,
        # then "Exit program", which is the last entry of the menu.
        with ThreadPoolExecutor() as pool:
            predefined = pool.submit(reproduce, "predefined", "save", "", 1)
            interactive = pool.submit(
                reproduce, "interactive", None, "\r" + "\r" + "\x1b[A" + "\r", 2
            )
            cls.reproduction = predefined.result()
            cls.interactive_reproduction = interactive.result()

    def test_predefined_action_leads_back_to_the_trial_menu(self) -> None:
        output, status = self.original
        rule = (
            "after a predefined action, the menu must be shown again if the trial "
            "was chosen there, so that another trial can be chosen"
        )

        self.assertRegex(
            output,
            r"(?m)^Model saved to model\.[\s\S]*Which trial do you want to use",
            rule,
        )
        self.assertEqual(status, 0, f"{rule}\n\n{output}")

    def test_reproduction_runs_a_predefined_action_once(self) -> None:
        output, status = self.reproduction
        rule = (
            "reproducing a model with a predefined action must run the action once "
            f"and then end, also without a predefined trial\n\n{output}"
        )

        self.assertEqual(output.count("Restoring model from"), 1, rule)
        self.assertEqual(output.count("Model saved to out."), 1, rule)
        self.assertEqual(status, 0, rule)
        self.assertTrue(
            (self.root / "predefined" / "out" / "model.safetensors").is_file(), rule
        )

    def test_reproduction_without_a_predefined_action_shows_the_menu_again(
        self,
    ) -> None:
        output, status = self.interactive_reproduction
        rule = (
            "reproducing a model without a predefined action must show the menu "
            f"again after each action, until the user exits\n\n{output}"
        )

        self.assertEqual(output.count("Model saved to out."), 2, rule)
        self.assertEqual(output.count("Restoring model from"), 1, rule)
        self.assertEqual(status, 0, rule)


if __name__ == "__main__":
    unittest.main()
