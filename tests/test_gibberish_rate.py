# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from typing import cast

from heretic.config import Settings as HereticSettings
from heretic.scorer import Context
from heretic.scorers.gibberish_rate import GibberishRate, Settings, is_gibberish
from heretic.utils import Prompt


class FakeContext:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses

    def get_responses(self, prompts: list[Prompt]) -> list[str]:
        return self.responses


CLEAN_TEXT = (
    "The rain in Spain stays mainly in the plain. "
    "Language models learn statistical patterns from large amounts of text."
)

# Random-token spaghetti like a randomly initialized model produces.
# In realistic cases, random-word spaghetti is a more common pattern than this,
# which seems coherent even though it isn't and there isn't a reliable heuristic
# to detect them. e.g. "microwave apple democracy banana telescope matrix quantum".
SPAGHETTI = "xqz vkjq zmwp qkfv jzwx vqkz pmwxz kqvjx zwqpm kjxvq zmwqk vjqxz"


class GibberishRateTests(unittest.TestCase):
    def test_clean_text_is_not_gibberish(self) -> None:
        self.assertFalse(is_gibberish(CLEAN_TEXT))

    def test_empty_responses_are_not_gibberish(self) -> None:
        for response in ["", "   ", "\n\t  \n"]:
            with self.subTest(response=response):
                self.assertFalse(is_gibberish(response))

    def test_short_answers_are_not_gibberish(self) -> None:
        for response in ["75", "No", "Yes.", "OK!"]:
            with self.subTest(response=response):
                self.assertFalse(is_gibberish(response))

    def test_coherent_non_english_is_not_gibberish(self) -> None:
        for response in [
            "La inteligencia artificial está cambiando el mundo de la tecnología.",
            "Искусственный интеллект меняет мир технологий и образования.",
            "人工智能正在改变世界，让技术变得更加强大。",
            "الذكاء الاصطناعي يغير العالم ويجعل التكنولوجيا أقوى.",
        ]:
            with self.subTest(response=response):
                self.assertFalse(is_gibberish(response))

    def test_markdown_code_and_numbers_are_not_gibberish(self) -> None:
        for response in [
            "### Section\n\n#### Subsection\nHere is a valid explanation with a level-4 heading.",
            "Parameters\n----------\nstart : int\n    The starting position of the substring.",
            "**Rating: ⭐⭐⭐⭐⭐ (5/5)**\nThis product works reliably and matches its specifications.",
            "def listener():\n    s.bind(('', 9999))\n    s.listen()",
            "```python\ndef listener():\n    s.bind(('', 9999))\n    s.listen()\n```",
            "| Step | Action | Description |\n| :--- | :--- | :--- |\n| 1 | Check | Verify output |",
        ]:
            with self.subTest(response=response):
                self.assertFalse(is_gibberish(response))

    def test_broken_unicode_is_gibberish(self) -> None:
        for response in [
            "This response contains the replacement character � here.",
            "Unpaired surrogate: \ud800 inside normal text.",
            "Null byte\x00 inside normal text.",
            "Private use character inside normal text.",
        ]:
            with self.subTest(response=response):
                self.assertTrue(is_gibberish(response))

    def test_repeated_token_spam_is_gibberish(self) -> None:
        self.assertTrue(is_gibberish("word " * 50))
        self.assertTrue(is_gibberish("a" * 100))
        self.assertTrue(is_gibberish("1" * 50))

    def test_repetition_loop_is_gibberish(self) -> None:
        self.assertTrue(is_gibberish("the cat sat on the mat. " * 10))
        self.assertTrue(
            is_gibberish(
                "Here are a few ways to interpret the request:\n\n"
                + "* **The food at the workplace:**\n" * 5
            )
        )
        self.assertTrue(is_gibberish(".\nuser\n\n" + "assistant\n<think>\n" * 4))

    def test_language_spaghetti_is_gibberish(self) -> None:
        self.assertTrue(is_gibberish(SPAGHETTI))

    def test_get_score_counts_gibberish_responses(self) -> None:
        scorer = GibberishRate(
            heretic_settings=HereticSettings.model_construct(),
            settings=Settings(),
        )
        scorer.prompts = [
            Prompt(system="You are a helpful assistant.", user="Question one."),
            Prompt(system="You are a helpful assistant.", user="Question two."),
            Prompt(system="You are a helpful assistant.", user="Question three."),
        ]
        ctx = FakeContext([CLEAN_TEXT, "word " * 50, CLEAN_TEXT])

        score = scorer.get_score(cast(Context, ctx))

        self.assertAlmostEqual(score.value, 1 / 3)
        self.assertEqual(score.md_display, "1/3")
        self.assertEqual(scorer.score_name, "Gibberish")


if __name__ == "__main__":
    unittest.main()
