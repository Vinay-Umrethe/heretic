# SPDX-License-Identifier: AGPL-3.0-or-later

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from heretic import main as cli
from heretic.config import InitOnlySettings


class CheckpointSeedTests(unittest.TestCase):
    def test_model_starts_with_the_restored_seed(self) -> None:
        saved = InitOnlySettings(model="base", seed=123)
        study = SimpleNamespace(
            user_attrs={"finished": False, "settings": saved.model_dump_json()}
        )
        current = InitOnlySettings(
            model="base",
            seed=999,
            checkpoint_action="continue",
            study_checkpoint_dir=self.enterContext(tempfile.TemporaryDirectory()),
        )
        # Stop at model construction. Exercise the actual checkpoint restore
        # without loading any weights or changing process-wide RNG state.
        with (
            patch.object(cli, "Settings", wraps=cli.Settings, return_value=current),
            patch.object(cli.JournalStorage, "get_all_studies", return_value=[study]),
            patch.object(cli, "print"),
            patch.object(cli, "get_accelerator_info"),
            patch.object(cli.questionary, "select"),
            patch.object(cli, "torch"),
            patch.object(cli, "logging"),
            patch.object(cli, "warnings"),
            patch.object(cli, "optuna"),
            patch.object(cli, "transformers") as transformers,
            patch.object(cli, "Model", side_effect=StopIteration) as model,
            self.assertRaises(StopIteration),
        ):
            cli.run()

        self.assertEqual(model.call_args.args[0].seed, saved.seed)
        transformers.set_seed.assert_called_once_with(saved.seed)
