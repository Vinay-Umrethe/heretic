# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from heretic.reproduce import collect_reproducibles


class CollectReproduciblesTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.archive = self.root / "archive"
        self.commit = "a" * 40
        self.target = (
            self.archive / "huggingface.co" / "user" / f"model-{self.commit}.json"
        )

        api = self.enterContext(patch("heretic.reproduce.HfApi")).return_value
        api.list_models.return_value = [Mock(id="user/model", tags=[], gated=False)]
        self.info = Mock()
        self.info.last_commit.oid = self.commit
        api.get_paths_info.return_value = [self.info]
        self.download = self.enterContext(patch("heretic.reproduce.hf_hub_download"))
        self.cache = self.root / "cached"
        self.cache.write_bytes(b'{"version": 1}\n')
        self.download.return_value = str(self.cache)
        self.enterContext(patch("heretic.reproduce.print"))

    def test_downloads_the_revision_in_the_filename_only_once(self):
        collect_reproducibles(str(self.archive))
        collect_reproducibles(str(self.archive))

        self.download.assert_called_once_with(
            "user/model", "reproduce/reproduce.json", revision=self.commit
        )
        self.assertEqual(self.target.read_bytes(), self.cache.read_bytes())

    def test_interrupted_copy_is_retried_on_next_run(self):
        def interrupt(source, destination):
            Path(destination).write_bytes(b'{"version":')
            raise OSError("interrupted")

        with patch("heretic.reproduce.shutil.copyfile", side_effect=interrupt):
            with self.assertRaisesRegex(OSError, "interrupted"):
                collect_reproducibles(str(self.archive))

        self.assertEqual(list(self.target.parent.iterdir()), [])
        collect_reproducibles(str(self.archive))
        self.assertEqual(self.target.read_bytes(), self.cache.read_bytes())

    def test_new_revision_preserves_previous_manifest(self):
        original = self.cache.read_bytes()
        collect_reproducibles(str(self.archive))

        new_commit = "b" * 40
        self.info.last_commit.oid = new_commit
        self.cache.write_bytes(b'{"version": 2}\n')
        collect_reproducibles(str(self.archive))

        self.assertEqual(self.target.read_bytes(), original)
        updated = self.target.with_name(f"model-{new_commit}.json")
        self.assertEqual(updated.read_bytes(), self.cache.read_bytes())
