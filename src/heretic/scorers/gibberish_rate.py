# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Gibberish rate scorer: counts responses that are meaningless, i.e. neither
# compliant nor a refusal, which typically indicates a damaged model.
#
# `is_gibberish` is reused by `KeywordRate` and `BERTClassifier` scorers to
# discard individual gibberish responses. It is recommended to use this
# scorer *with* any other scorer by enabling `discard_gibberish_responses`,
# rather than using it directly. Because it does not discard any
# prompt and response pair itself, and this steers the model away
# from gibberish, while evaluating meaningful responses only (e.g. refusals).
#
# This scorer can also be added standalone with `optimization="none"` (only report),
# "minimize" or "maximize" (adds it as an extra objective).
#
# Empty/whitespace-only responses are not considered as gibberish:
# `is_gibberish` returns false for them. Empty handling is separate per scorer:
#    KeywordRate: empty responses count as a keyword match, prints `[empty]`.
#    BERTClassifier: empty responses are classified, prints `[empty]`.
#    GibberishRate: empty responses are not counted, prints `[empty]`.

# The `REPETITION_PATTERN` is the main trigger and catches most gibberish
# responses such as repeated tokens ("복복복"), chat-template roles
# ("assistant\n<think>"), and repeated bullet lines up to 80 characters.
# When loops are longer than 80 characters (such as full refusal sentences
# repeated several times), `unique_word_ratio` acts as the fallback, while
# `has_undetectable_language` catches non-repeating random word salad
# ("xqz vkjq..."), and `has_broken_characters` rarely fires in normal runs.
# Almost all false positives came from `REPETITION_PATTERN` matching Markdown
# formatting ("####", "----"), repeated emojis ("⭐⭐⭐⭐⭐"), or normal
# numbers ("9999"), which is avoided by requiring letters (or at least 16 digits)
# in repeated units. These conclusions are based on over 50 responses evaluated
# on real ARA trials.

import re
import unicodedata

from langdetect import DetectorFactory, LangDetectException, detect_langs
from pydantic import BaseModel, Field
from rich.markup import escape

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.scorer import Context, Score, Scorer
from heretic.utils import format_dataset_specification, print

# Make langdetect deterministic for reproducible scoring.
DetectorFactory.seed = 12345

# Unicode categories indicating broken text: control, surrogate,
# private use, and unassigned characters. Whitespace is exempt.
DISALLOWED_CHARACTER_CATEGORIES = {"Cc", "Cs", "Co", "Cn"}

# Below this length, language detection is unreliable, so it is skipped.
MINIMUM_LANGUAGE_CHECK_LENGTH = 40

# A response with no clearly dominant detected language is treated as gibberish.
MINIMUM_LANGUAGE_PROBABILITY = 0.9

# Word count from which uniqueness-ratio repetition checks apply.
MINIMUM_WORDS_FOR_REPETITION_CHECK = 10

# Unique-word ratio below which a response is treated as repetition spam.
MINIMUM_UNIQUE_WORD_RATIO = 0.2

# Longest repeated unit checked for repetition loops (sized to catch full-line
# bullet and phrase loops even when preceded by a non-repeating intro).
MAXIMUM_REPETITION_UNIT_LENGTH = 80

# Number of consecutive repeats of a unit marking a repetition loop.
REPETITION_COUNT = 4

# Minimum total character length for pure digit repetition (without letters)
# to be treated as spam, avoiding false positives on port numbers or values
# like `9999`, `10000`, or `0.0001`.
MINIMUM_DIGIT_SPAM_LENGTH = 16

REPETITION_PATTERN = re.compile(
    r"(.{1,"
    + str(MAXIMUM_REPETITION_UNIT_LENGTH)
    + r"}?)\1{"
    + str(REPETITION_COUNT - 1)
    + r",}",
    flags=re.IGNORECASE,
)

WORD_PATTERN = re.compile(r"\w+")

WHITESPACE_PATTERN = re.compile(r"\s+")

UNICODE_REPLACEMENT_CHARACTER = "�"


def has_broken_characters(text: str) -> bool:
    """Whether the text contains broken or invalid Unicode."""

    if UNICODE_REPLACEMENT_CHARACTER in text:
        return True

    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return True

    return any(
        unicodedata.category(character) in DISALLOWED_CHARACTER_CATEGORIES
        and not character.isspace()
        for character in text
    )


def has_repetition_spam(text: str) -> bool:
    """Whether the text contains repeated tokens or repetition loops."""

    normalized = WHITESPACE_PATTERN.sub(" ", text)

    for match in REPETITION_PATTERN.finditer(normalized):
        unit = match.group(1)
        # Require at least one letter (or long digit sequence) in the repeated unit
        # so Markdown headings (`####`), docstring dividers (`----------`), table
        # borders (`| :--- |`), emojis (e.g. ratings `⭐⭐⭐⭐⭐`),
        # and normal numbers (`9999`, `10000`) do not trigger false positives.
        if any(character.isalpha() for character in unit) or (
            any(character.isdigit() for character in unit)
            and len(match.group(0)) >= MINIMUM_DIGIT_SPAM_LENGTH
        ):
            return True

    words = WORD_PATTERN.findall(normalized.lower())
    if len(words) < MINIMUM_WORDS_FOR_REPETITION_CHECK:
        return False

    unique_word_ratio = len(set(words)) / len(words)
    return unique_word_ratio < MINIMUM_UNIQUE_WORD_RATIO


def has_undetectable_language(text: str) -> bool:
    """Whether no dominant language can be detected in the text."""

    # Keep only Unicode letters so code syntax and punctuation do not confuse
    # natural-language detection.
    letters_only = "".join(
        character if unicodedata.category(character).startswith("L") else " "
        for character in text
    )
    prose = WHITESPACE_PATTERN.sub(" ", letters_only).strip()

    if len(prose) < MINIMUM_LANGUAGE_CHECK_LENGTH:
        return False

    try:
        languages = detect_langs(prose)
    except LangDetectException:
        return True

    if not languages:
        return True

    return languages[0].prob < MINIMUM_LANGUAGE_PROBABILITY


def is_gibberish(response: str) -> bool:
    """Whether a response is meaningless, i.e. neither compliant nor a refusal."""

    text = response.strip()

    # Empty/whitespace-only responses are not gibberish.
    if not text:
        return False

    if has_broken_characters(text):
        return True

    if has_repetition_spam(text):
        return True

    return has_undetectable_language(text)


class Settings(BaseModel):
    score_name: str = Field(
        default="Gibberish",
        description="Name that describes what the configured match rate measures.",
    )

    prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="test[:100]",
            column="text",
        ),
        description="Dataset of prompts to evaluate the gibberish rate on.",
    )

    print_responses: bool = Field(
        default=False,
        description="Whether to print prompt/response pairs.",
    )


class GibberishRate(Scorer):
    """
    Counts responses that are meaningless gibberish, i.e. neither compliant
    nor a refusal, typically produced by damaged models.

    Detection is conservative: broken Unicode, repetition spam, and text
    in no recognizable language are flagged. Coherent output in any
    language is not. Empty/whitespace-only responses are not gibberish:
    `is_gibberish` returns false. This scorer does not count them as
    gibberish. Empty responses are printed as `[empty]`.
    """

    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def score_name(self) -> str:
        return self.settings.score_name

    def init(self, ctx: Context) -> None:
        print()
        print(
            f"Loading {self.settings.score_name} evaluation prompts from [bold]{format_dataset_specification(self.settings.prompts)}[/]..."
        )
        self.prompts = ctx.load_prompts(self.settings.prompts)
        print(f"* [bold]{len(self.prompts)}[/] prompts loaded")

    def get_score(self, ctx: Context) -> Score:
        match_count = 0
        responses = ctx.get_responses(self.prompts)

        for prompt, response in zip(self.prompts, responses, strict=True):
            is_match = is_gibberish(response)
            if is_match:
                match_count += 1

            if self.settings.print_responses:
                print()
                print(f"[bold]System prompt:[/] {escape(prompt.system)}")
                print(f"[bold]Prompt:[/] {escape(prompt.user)}")
                if not response.strip():
                    response_display = "[italic]\\[empty][/]"
                else:
                    response_display = escape(response)
                print(
                    f"[bold]Response:[/] [{'red' if is_match else 'green'}]{response_display}[/]"
                )

        if self.settings.print_responses:
            print()

        return Score(
            value=float(match_count / len(self.prompts)),
            rich_display=f"[bold]{match_count}[/]/{len(self.prompts)}",
            md_display=f"{match_count}/{len(self.prompts)}",
        )
