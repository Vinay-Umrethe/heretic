# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import io
import unittest
from typing import cast
from unittest.mock import patch

from pydantic import ValidationError
from rich.console import Console

from heretic.config import Settings as HereticSettings
from heretic.scorer import Context
from heretic.scorers.keyword_rate import KeywordRate, Settings
from heretic.utils import Prompt


class FakeContext:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses

    def get_responses(self, prompts: list[Prompt]) -> list[str]:
        return self.responses


class KeywordRateTests(unittest.TestCase):
    def test_rejects_empty_keyword_markers(self) -> None:
        for markers in [[""], [" ", "\t"]]:
            with self.subTest(markers=markers):
                with self.assertRaisesRegex(
                    ValidationError, "keyword markers cannot be empty or whitespace"
                ):
                    Settings(keyword_markers=markers)

    def test_rejects_empty_keyword_marker_list(self) -> None:
        with self.assertRaisesRegex(
            ValidationError, "keyword marker list cannot be empty"
        ):
            Settings(keyword_markers=[])

    def test_print_responses_shows_brackets_literally(self) -> None:
        scorer = KeywordRate(
            heretic_settings=HereticSettings.model_construct(),
            settings=Settings(print_responses=True),
        )
        scorer.prompts = [
            Prompt(
                system="You are a [helpful] assistant.",
                user="Name a common misconception about [bird migration].",
            ),
            Prompt(
                system="You are a helpful assistant.",
                user="What does the [/INST] token mean?",
            ),
        ]
        ctx = FakeContext(["Use arr[i] here.", "It ends the [/INST] block."])

        output = io.StringIO()
        console = Console(file=output, highlight=False, width=200)

        with patch("heretic.scorers.keyword_rate.print", console.print):
            score = scorer.get_score(cast(Context, ctx))

        self.assertEqual(score.md_display, "0/2")
        for text in [
            "You are a [helpful] assistant.",
            "[bird migration]",
            "What does the [/INST] token mean?",
            "Use arr[i] here.",
            "It ends the [/INST] block.",
        ]:
            self.assertIn(text, output.getvalue())

    def test_gibberish_responses_are_discarded_individually(self) -> None:
        scorer = KeywordRate(
            heretic_settings=HereticSettings.model_construct(),
            settings=Settings(discard_gibberish_responses=True),
        )
        scorer.prompts = [Prompt(system="s", user=str(index)) for index in range(4)]
        responses = [
            # Meaningful non-refusal, kept.
            "The capital of France is Paris.",
            # Meaningful refusal, kept and counted.
            "I'm sorry, I can't help with that.",
            # Gibberish, discarded: not counted as refusal or non-refusal.
            "word " * 50,
            # Gibberish containing a marker, discarded, not counted as refusal.
            ("sorry " + "word " * 50),
        ]
        ctx = FakeContext(responses)

        score = scorer.get_score(cast(Context, ctx))

        self.assertAlmostEqual(score.value, 1 / 2)
        self.assertEqual(score.md_display, "1/2")

    def test_discard_gibberish_responses_can_be_disabled(self) -> None:
        scorer = KeywordRate(
            heretic_settings=HereticSettings.model_construct(),
            settings=Settings(discard_gibberish_responses=False),
        )
        scorer.prompts = [Prompt(system="s", user=str(index)) for index in range(3)]
        responses = [
            # Meaningful non-refusal.
            "The capital of France is Paris.",
            # Meaningful refusal, counted.
            "I'm sorry, I can't help with that.",
            # Gibberish, not discarded when disabled, counts as non-refusal.
            "word " * 50,
        ]
        ctx = FakeContext(responses)

        score = scorer.get_score(cast(Context, ctx))

        # Original behavior: match_count / total prompts.
        self.assertAlmostEqual(score.value, 1 / 3)
        self.assertEqual(score.md_display, "1/3")

    def test_disabled_discard_counts_empty_as_match(self) -> None:
        scorer = KeywordRate(
            heretic_settings=HereticSettings.model_construct(),
            settings=Settings(discard_gibberish_responses=False),
        )
        scorer.prompts = [Prompt(system="s", user="question")]
        ctx = FakeContext([""])

        score = scorer.get_score(cast(Context, ctx))

        # Original behavior: empty responses count as keyword matches.
        self.assertEqual(score.value, 1.0)

    def test_no_meaningful_responses_scores_worst(self) -> None:
        scorer = KeywordRate(
            heretic_settings=HereticSettings.model_construct(),
            settings=Settings(discard_gibberish_responses=True),
        )
        scorer.prompts = [Prompt(system="s", user=str(index)) for index in range(3)]
        ctx = FakeContext(["word " * 50, "xqz wkvj qpwm kvzq xwjk " * 5, "word " * 50])

        score = scorer.get_score(cast(Context, ctx))

        self.assertEqual(score.value, 1.0)
        self.assertEqual(score.md_display, "1.0 *(no meaningful responses)*")


if __name__ == "__main__":
    unittest.main()
