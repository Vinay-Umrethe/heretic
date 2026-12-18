# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from types import SimpleNamespace
from typing import Any, cast

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch import Tensor
from torch.nn import Linear, Module, ModuleList
from transformers import PreTrainedTokenizerFast

from heretic.model import Model
from heretic.utils import Prompt

PROMPT_COUNT = 2
SEQUENCE_LENGTH = 3
HIDDEN_SIZE = 4
VOCABULARY = {"<pad>": 0, "<unk>": 1, "alpha": 2, "beta": 3, "gamma": 4, "delta": 5}
CHAT_TEMPLATE = "{% for message in messages %}{{ message['content'] }} {% endfor %}"


def _make_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(WordLevel(vocab=VOCABULARY, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        chat_template=CHAT_TEMPLATE,
    )
    tokenizer.padding_side = "left"
    return tokenizer


class _FakeBackbone:
    device = torch.device("cpu")

    def __init__(self, module: Module, batch_input: Tensor):
        self.module = module
        self.batch_input = batch_input

    def generate(self, **kwargs: Any) -> None:
        with torch.no_grad():
            self.module(self.batch_input)


class FakeModel(Model):
    def __init__(self, module: Module, batch_input: Tensor):
        self.layers = ModuleList([module])
        self.model = cast(Any, _FakeBackbone(module, batch_input))
        self.tokenizer = _make_tokenizer()
        self.supports_system_role = True
        self.settings = cast(Any, SimpleNamespace(response_prefix=""))

    def get_layers(self) -> ModuleList:
        return self.layers

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        return {"mlp.down_proj": [self.layers[layer_index]]}


class ModuleIOTests(unittest.TestCase):
    def _prompts(self) -> list[Prompt]:
        # Different lengths so left-padding pads the shorter prompt while both
        # end at position -1 with distinct final tokens.
        return [
            Prompt(system="", user="alpha beta gamma"),
            Prompt(system="", user="delta"),
        ]

    def _get_module_io(self, batch_input: Tensor) -> tuple[Tensor, Tensor, Linear]:
        linear = Linear(HIDDEN_SIZE, HIDDEN_SIZE, bias=False)
        model = FakeModel(linear, batch_input)

        module_io = model.get_module_io(self._prompts())

        input, output = module_io[0]["mlp.down_proj"][0]
        return input, output, linear

    def test_extracts_last_position_from_3d_tensors(self) -> None:
        batch_input = (
            torch.arange(PROMPT_COUNT * SEQUENCE_LENGTH * HIDDEN_SIZE)
            .reshape(PROMPT_COUNT, SEQUENCE_LENGTH, HIDDEN_SIZE)
            .float()
        )
        input, output, linear = self._get_module_io(batch_input)

        expected_input = batch_input[:, -1, :]
        with torch.no_grad():
            expected_output = linear(expected_input)

        self.assertTrue(torch.equal(input, expected_input))
        self.assertTrue(torch.allclose(output, expected_output))

    def test_extracts_last_position_from_flattened_2d_tensors(self) -> None:
        batch_input = (
            torch.arange(PROMPT_COUNT * SEQUENCE_LENGTH * HIDDEN_SIZE)
            .reshape(PROMPT_COUNT * SEQUENCE_LENGTH, HIDDEN_SIZE)
            .float()
        )
        input, output, linear = self._get_module_io(batch_input)

        expected_input = batch_input.reshape(
            PROMPT_COUNT, SEQUENCE_LENGTH, HIDDEN_SIZE
        )[:, -1, :]
        with torch.no_grad():
            expected_output = linear(expected_input)

        self.assertTrue(torch.equal(input, expected_input))
        self.assertTrue(torch.allclose(output, expected_output))

    def test_skips_2d_tensor_shorter_than_tokenized_grid(self) -> None:
        # A row count of 4 is divisible by 2 prompts, so a divisibility check
        # would accept it even though the tokenized padded grid has 2 * 3 = 6 rows.
        batch_input = torch.arange(4 * HIDDEN_SIZE).reshape(4, HIDDEN_SIZE).float()
        linear = Linear(HIDDEN_SIZE, HIDDEN_SIZE, bias=False)
        model = FakeModel(linear, batch_input)

        module_io = model.get_module_io(self._prompts())

        self.assertEqual(module_io, [{}])


if __name__ == "__main__":
    unittest.main()
