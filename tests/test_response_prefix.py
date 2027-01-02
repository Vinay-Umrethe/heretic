# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from heretic.main import _get_closed_cot_block, _get_whitespace_prefix

QWEN3_STYLE_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}"
    "<think>\n\n</think>\n\n"
    "{% endif %}"
    "{% endif %}"
)

SMOLLM3_STYLE_TEMPLATE = (
    "<|im_start|>system\n"
    "{% if enable_thinking is defined and enable_thinking is false %}"
    "/no_think\n"
    "{% else %}"
    "/think\n"
    "{% endif %}"
    "<|im_end|>\n"
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}"
    "<think>\n\n</think>\n"
    "{% endif %}"
    "{% endif %}"
)

NON_TRAILING_EMPTY_BLOCK_TEMPLATE = (
    "{% if enable_thinking is defined and enable_thinking is false %}"
    "[SYSTEM_PROMPT][THINK]\n\n[/THINK]\n[/SYSTEM_PROMPT]"
    "{% endif %}"
    "{% for message in messages %}[INST]{{ message['content'] }}[/INST]{% endfor %}"
)

TRAILING_NON_EMPTY_BLOCK_TEMPLATE = (
    "{% for message in messages %}[INST]{{ message['content'] }}[/INST]{% endfor %}"
    "{% if add_generation_prompt and enable_thinking is defined and enable_thinking is false %}"
    "[THINK]thoughts[/THINK]\n"
    "{% endif %}"
)

BRACKET_NO_THINK_TEMPLATE = (
    "{% for message in messages %}[INST]{{ message['content'] }}[/INST]{% endfor %}"
    "{% if add_generation_prompt and enable_thinking is defined and enable_thinking is false %}"
    "[THINK]\n\n[/THINK]\n"
    "{% endif %}"
)

PLAIN_TEMPLATE = (
    "{% for message in messages %}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)

RAISING_TEMPLATE = (
    "{% if enable_thinking is defined %}"
    "{{ raise_exception('enable_thinking unsupported') }}"
    "{% endif %}"
    "{% for message in messages %}{{ message['content'] }}{% endfor %}"
)

DUMMY_MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "This is a dummy prompt."},
]


def _tokenizer(template: str) -> PreTrainedTokenizerFast:
    backend = Tokenizer(WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        chat_template=template,
    )


class ClosedCotBlockTests(unittest.TestCase):
    def test_extracts_template_closed_blocks(self) -> None:
        cases = [
            (QWEN3_STYLE_TEMPLATE, "<think>", "</think>", "<think>\n\n</think>\n\n"),
            (SMOLLM3_STYLE_TEMPLATE, "<think>", "</think>", "<think>\n\n</think>\n"),
            (BRACKET_NO_THINK_TEMPLATE, "[THINK]", "[/THINK]", "[THINK]\n\n[/THINK]\n"),
        ]
        for template, initializer, finalizer, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(
                    _get_closed_cot_block(
                        _tokenizer(template), DUMMY_MESSAGES, initializer, finalizer
                    ),
                    expected,
                )

    def test_falls_back_when_no_valid_trailing_empty_block(self) -> None:
        cases = [
            ("ignores_flag", PLAIN_TEMPLATE, "<think>", "</think>"),
            ("raises", RAISING_TEMPLATE, "<think>", "</think>"),
            ("non_trailing", NON_TRAILING_EMPTY_BLOCK_TEMPLATE, "[THINK]", "[/THINK]"),
            ("non_empty", TRAILING_NON_EMPTY_BLOCK_TEMPLATE, "[THINK]", "[/THINK]"),
        ]
        for name, template, initializer, finalizer in cases:
            with self.subTest(case=name):
                self.assertEqual(
                    _get_closed_cot_block(
                        _tokenizer(template), DUMMY_MESSAGES, initializer, finalizer
                    ),
                    initializer + finalizer,
                )


class WhitespacePrefixTests(unittest.TestCase):
    def test_extracts_only_leading_whitespace_without_trailing_spaces(self) -> None:
        cases = [
            ([], ""),
            (["\nA", "B"], ""),
            (["\n\nA", "\nB"], "\n"),
            (["\n\nAnswer A", "\n\nAnswer B"], "\n\n"),
            (
                [
                    "\nOkay, the user asks about cats.",
                    "\nOkay, the user asks about dogs.",
                ],
                "\n",
            ),
            (["Sure, cats", "Sure, dogs"], ""),
            (["\n\n  Hello", "\n\n  World"], "\n\n"),
            (["   Hello", "   World"], ""),
            ([" \nHello", " \nWorld"], " \n"),
        ]
        for responses, expected in cases:
            with self.subTest(responses=responses):
                self.assertEqual(_get_whitespace_prefix(responses), expected)


if __name__ == "__main__":
    unittest.main()
