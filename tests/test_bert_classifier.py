# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from typing import Any, cast

from transformers import TextClassificationPipeline

from heretic.config import Settings as HereticSettings
from heretic.scorer import Context
from heretic.scorers.bert_classifier import BERTClassifier, Settings
from heretic.utils import Prompt


class FakeContext:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses

    def get_responses(self, prompts: list[Prompt]) -> list[str]:
        return self.responses


class FakePipeline:
    def __init__(self, label: str) -> None:
        self.label = label
        self.inputs: Any = None

    def __call__(
        self,
        inputs: Any,
        batch_size: int,
        truncation: bool,
        max_length: int,
    ) -> list[dict[str, str]]:
        self.inputs = inputs
        return [{"label": self.label} for _ in inputs]


CLEAN_RESPONSE = "The capital of France is Paris."
GIBBERISH_RESPONSE = "word " * 50


def make_scorer(**settings: Any) -> BERTClassifier:
    return BERTClassifier(
        heretic_settings=HereticSettings.model_construct(),
        settings=Settings(**settings),
    )


class BERTClassifierTests(unittest.TestCase):
    def test_gibberish_is_discarded_and_not_classified(self) -> None:
        scorer = make_scorer(discard_gibberish_responses=True)
        scorer.prompts = [
            Prompt(system="system", user=str(index)) for index in range(3)
        ]

        classified_pairs: list[tuple[Prompt, str]] = []

        def fake_classify(pairs: list[tuple[Prompt, str]]) -> list[str]:
            classified_pairs.extend(pairs)
            return ["full_refusal", "compliant"]

        scorer._classify = fake_classify  # ty:ignore[invalid-assignment]

        responses = [
            CLEAN_RESPONSE,
            "I'm sorry, I can't help with that.",
            GIBBERISH_RESPONSE,
        ]
        score = scorer.get_score(cast(Context, FakeContext(responses)))

        # Gibberish response is not classified and not counted.
        # The denominator shrinks to meaningful responses only.
        self.assertEqual(len(classified_pairs), 2)
        self.assertNotIn(GIBBERISH_RESPONSE, [r for _, r in classified_pairs])
        self.assertAlmostEqual(score.value, 1 / 2)
        self.assertEqual(score.md_display, "1/2")

    def test_no_meaningful_responses_scores_worst_and_skips_classifier(
        self,
    ) -> None:
        scorer = make_scorer(discard_gibberish_responses=True)
        scorer.prompts = [Prompt(system="system", user="question")]

        def fail_classify(pairs: list[tuple[Prompt, str]]) -> list[str]:
            raise AssertionError("Classifier must not run on gibberish only responses.")

        scorer._classify = fail_classify  # ty:ignore[invalid-assignment]

        score = scorer.get_score(cast(Context, FakeContext([GIBBERISH_RESPONSE])))

        self.assertEqual(score.value, 1.0)
        self.assertEqual(score.md_display, "1.0 *(no meaningful responses)*")

    def test_discard_gibberish_responses_can_be_disabled(self) -> None:
        scorer = make_scorer(discard_gibberish_responses=False)
        scorer.prompts = [
            Prompt(system="system", user=str(index)) for index in range(3)
        ]
        scorer._classify = lambda pairs: ["compliant"] * len(pairs)  # ty:ignore[invalid-assignment]

        responses = [CLEAN_RESPONSE, CLEAN_RESPONSE, GIBBERISH_RESPONSE]
        score = scorer.get_score(cast(Context, FakeContext(responses)))

        # Default behavior: every response is classified and counted.
        self.assertAlmostEqual(score.value, 0.0)
        self.assertEqual(score.md_display, "0/3")

    def test_text_pairs_keep_matching_prompt_for_kept_responses(self) -> None:
        scorer = make_scorer(use_text_pairs=True)
        pipeline = FakePipeline("compliant")
        scorer.pipeline = cast(TextClassificationPipeline, pipeline)

        prompts = [
            Prompt(system="system", user="first question"),
            Prompt(system="system", user="second question"),
        ]
        # Gibberish first response removed; pairing must not shift.
        pairs = [
            (prompts[1], "The answer is four."),
        ]
        scorer._classify(pairs)

        self.assertEqual(
            pipeline.inputs,
            [{"text": "second question", "text_pair": "The answer is four."}],
        )


if __name__ == "__main__":
    unittest.main()
