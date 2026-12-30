# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from types import SimpleNamespace
from typing import cast

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from heretic.config import Settings
from heretic.main import _parse_thinking_command
from heretic.model import (
    Model,
    chat_template_default_thinking,
    chat_template_supports_thinking,
)

# Template that honors enable_thinking and defaults to enabled (e.g. Qwen3-style).
THINKING_DEFAULT_ON_TEMPLATE = (
    "{% for message in messages %}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "<|assistant|>\n"
    "{% if enable_thinking is defined and enable_thinking is false %}"
    "<think>\n\n</think>\n\n"
    "{% endif %}"
    "{% endif %}"
)

# Template that honors enable_thinking and defaults to disabled (e.g. Qwen3.5-2B-style).
THINKING_DEFAULT_OFF_TEMPLATE = (
    "{% for message in messages %}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "<|assistant|>\n"
    "{% if enable_thinking is defined and enable_thinking is true %}"
    "<think>\n"
    "{% else %}"
    "<think>\n\n</think>\n\n"
    "{% endif %}"
    "{% endif %}"
)

# Template that ignores enable_thinking completely.
NO_THINKING_TEMPLATE = (
    "{% for message in messages %}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)

# Template that raises when enable_thinking is passed as a kwarg.
RAISING_TEMPLATE = (
    "{% if enable_thinking is defined %}"
    "{{ raise_exception('enable_thinking not supported') }}"
    "{% endif %}"
    "{% for message in messages %}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)

# Template that requires enable_thinking to be explicitly provided.
REQUIRED_THINKING_TEMPLATE = (
    "{% if enable_thinking is not defined %}"
    "{{ raise_exception('enable_thinking is required') }}"
    "{% endif %}"
    "{% for message in messages %}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n"
    "{% if enable_thinking %}<think>\n{% else %}<think></think>\n{% endif %}"
    "{% endif %}"
)


def _tokenizer(template: str) -> PreTrainedTokenizerFast:
    backend = Tokenizer(WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        chat_template=template,
    )


def _model(
    template: str,
    *,
    supports_thinking: bool,
    supports_system_role: bool = True,
    response_prefix: str | None = "",
) -> Model:
    model = Model.__new__(Model)
    model.tokenizer = _tokenizer(template)
    model.supports_system_role = supports_system_role
    model.supports_thinking = supports_thinking
    model.settings = cast(Settings, SimpleNamespace(response_prefix=response_prefix))
    return model


class ChatTemplateThinkingProbeTests(unittest.TestCase):
    def test_detects_template_defaulting_to_thinking_on(self) -> None:
        tok = _tokenizer(THINKING_DEFAULT_ON_TEMPLATE)
        self.assertTrue(chat_template_supports_thinking(tok))
        self.assertIs(chat_template_default_thinking(tok), True)

    def test_detects_template_defaulting_to_thinking_off(self) -> None:
        tok = _tokenizer(THINKING_DEFAULT_OFF_TEMPLATE)
        self.assertTrue(chat_template_supports_thinking(tok))
        self.assertIs(chat_template_default_thinking(tok), False)

    def test_detects_template_without_thinking_support(self) -> None:
        tok = _tokenizer(NO_THINKING_TEMPLATE)
        self.assertFalse(chat_template_supports_thinking(tok))
        self.assertIsNone(chat_template_default_thinking(tok))

    def test_template_raising_on_enable_thinking_returns_false(self) -> None:
        tok = _tokenizer(RAISING_TEMPLATE)
        self.assertFalse(chat_template_supports_thinking(tok))
        self.assertIsNone(chat_template_default_thinking(tok))

    def test_template_requiring_enable_thinking_reports_support_with_unknown_default(
        self,
    ) -> None:
        tok = _tokenizer(REQUIRED_THINKING_TEMPLATE)
        self.assertTrue(chat_template_supports_thinking(tok))
        self.assertIsNone(chat_template_default_thinking(tok))


class FormatChatPromptTests(unittest.TestCase):
    def test_template_default_on_renders_all_states(self) -> None:
        model = _model(THINKING_DEFAULT_ON_TEMPLATE, supports_thinking=True)
        chat = [{"role": "user", "content": "Hi"}]

        default_prompt = model._format_chat_prompt(chat, enable_thinking=None)
        enabled_prompt = model._format_chat_prompt(chat, enable_thinking=True)
        disabled_prompt = model._format_chat_prompt(chat, enable_thinking=False)

        self.assertEqual(default_prompt, "<|user|>\nHi\n<|assistant|>\n")
        self.assertEqual(enabled_prompt, "<|user|>\nHi\n<|assistant|>\n")
        self.assertEqual(
            disabled_prompt, "<|user|>\nHi\n<|assistant|>\n<think>\n\n</think>\n\n"
        )

    def test_template_default_off_renders_all_states(self) -> None:
        model = _model(THINKING_DEFAULT_OFF_TEMPLATE, supports_thinking=True)
        chat = [{"role": "user", "content": "Hi"}]

        default_prompt = model._format_chat_prompt(chat, enable_thinking=None)
        enabled_prompt = model._format_chat_prompt(chat, enable_thinking=True)
        disabled_prompt = model._format_chat_prompt(chat, enable_thinking=False)

        self.assertEqual(
            default_prompt, "<|user|>\nHi\n<|assistant|>\n<think>\n\n</think>\n\n"
        )
        self.assertEqual(enabled_prompt, "<|user|>\nHi\n<|assistant|>\n<think>\n")
        self.assertEqual(
            disabled_prompt, "<|user|>\nHi\n<|assistant|>\n<think>\n\n</think>\n\n"
        )

    def test_response_prefix_fallback_when_template_lacks_thinking_support(
        self,
    ) -> None:
        model = _model(
            NO_THINKING_TEMPLATE,
            supports_thinking=False,
            response_prefix="</think>",
        )
        chat = [{"role": "user", "content": "Hi"}]

        self.assertEqual(
            model._format_chat_prompt(chat, enable_thinking=None),
            "<|user|>\nHi\n<|assistant|>\n",
        )
        self.assertEqual(
            model._format_chat_prompt(chat, enable_thinking=True),
            "<|user|>\nHi\n<|assistant|>\n",
        )
        self.assertEqual(
            model._format_chat_prompt(chat, enable_thinking=False),
            "<|user|>\nHi\n<|assistant|>\n</think>",
        )

    def test_supported_template_does_not_double_append_response_prefix(self) -> None:
        model = _model(
            THINKING_DEFAULT_ON_TEMPLATE,
            supports_thinking=True,
            response_prefix="</think>",
        )
        chat = [{"role": "user", "content": "Hi"}]

        disabled_prompt = model._format_chat_prompt(chat, enable_thinking=False)
        self.assertEqual(
            disabled_prompt, "<|user|>\nHi\n<|assistant|>\n<think>\n\n</think>\n\n"
        )
        self.assertEqual(disabled_prompt.count("</think>"), 1)

    def test_no_thinking_support_and_empty_prefix_leaves_prompt_unchanged(self) -> None:
        model = _model(
            NO_THINKING_TEMPLATE,
            supports_thinking=False,
            response_prefix="",
        )
        chat = [{"role": "user", "content": "Hi"}]
        expected = "<|user|>\nHi\n<|assistant|>\n"

        for state in (None, True, False):
            with self.subTest(enable_thinking=state):
                self.assertEqual(
                    model._format_chat_prompt(chat, enable_thinking=state), expected
                )

    def test_system_role_is_folded_before_rendering_with_thinking_flag(self) -> None:
        model = _model(
            THINKING_DEFAULT_ON_TEMPLATE,
            supports_thinking=True,
            supports_system_role=False,
        )
        chat = [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Hi"},
        ]

        self.assertEqual(
            model._format_chat_prompt(chat, enable_thinking=False),
            "<|user|>\nBe terse.\n\nHi\n<|assistant|>\n<think>\n\n</think>\n\n",
        )


class ParseThinkingCommandTests(unittest.TestCase):
    def test_toggle_flips_current_state(self) -> None:
        self.assertIs(_parse_thinking_command("/think", True), False)
        self.assertIs(_parse_thinking_command("/think", False), True)

    def test_explicit_on_and_off(self) -> None:
        self.assertIs(_parse_thinking_command("/think on", False), True)
        self.assertIs(_parse_thinking_command("/think on", True), True)
        self.assertIs(_parse_thinking_command("/think off", True), False)
        self.assertIs(_parse_thinking_command("/think off", False), False)

    def test_case_and_whitespace_insensitive(self) -> None:
        self.assertIs(_parse_thinking_command("  /THINK  ", True), False)
        self.assertIs(_parse_thinking_command("\t/Think   ON\n", False), True)
        self.assertIs(_parse_thinking_command("  /think\tOfF  ", True), False)

    def test_non_commands_and_unknown_arguments_return_none(self) -> None:
        for message in (
            "",
            "hello",
            "Tell me about /think",
            "/thinking",
            "/think maybe",
            "/think on off",
        ):
            with self.subTest(message=message):
                self.assertIsNone(_parse_thinking_command(message, True))
                self.assertIsNone(_parse_thinking_command(message, False))


if __name__ == "__main__":
    unittest.main()
