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

HIDDEN_SIZE = 4
OUTPUT_SIZE = 3
VOCABULARY = {"<pad>": 0, "<unk>": 1, "alpha": 2, "beta": 3, "gamma": 4, "delta": 5}
CHAT_TEMPLATE = "{% for message in messages %}{{ message['content'] }} {% endfor %}"
# Exact binary values keep float32 projection results identical.
PROJECTION_WEIGHT = torch.tensor(
    [
        [1.0, 0.0, 2.0, -1.0],
        [0.5, -1.0, 0.0, 3.0],
        [-2.0, 1.0, 0.5, 0.0],
    ],
    dtype=torch.float32,
)


def _make_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(WordLevel(vocab=VOCABULARY, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        chat_template=CHAT_TEMPLATE,
    )
    # Left padding keeps each prompt's final real token at position -1.
    tokenizer.padding_side = "left"
    return tokenizer


class _ProjectionLayer(Module):
    # Applies a Linear projection to 3D batch data or to the same data flattened
    # into a 2D token grid before the projection runs.
    def __init__(self, projection: Linear, flatten: bool):
        super().__init__()
        self.projection = projection
        self.flatten = flatten

    def forward(self, hidden_states: Tensor) -> Tensor:
        if self.flatten:
            batch_size, sequence_length, hidden_size = hidden_states.shape
            flattened = hidden_states.reshape(-1, hidden_size)
            return self.projection(flattened).reshape(batch_size, sequence_length, -1)
        return self.projection(hidden_states)


class _FlatteningOutputModule(Module):
    # Accepts a 3D tensor and outputs a flattened 2D tensor to trigger mixed I/O.
    def __init__(self, projection: Linear):
        super().__init__()
        self.projection = projection

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.projection(hidden_states).reshape(-1, self.projection.out_features)


class _EmbeddingBackbone:
    # Fake model that looks up token embeddings and runs the layer on them.
    device = torch.device("cpu")

    def __init__(self, embeddings: Tensor, layer: Module):
        self.embeddings = embeddings
        self.layer = layer

    def generate(self, input_ids: Tensor, **kwargs: Any) -> Tensor:
        with torch.no_grad():
            # This cast is valid because _ProjectionLayer.forward returns a Tensor.
            return cast(Tensor, self.layer(self.embeddings[input_ids]))


class _FixedInputBackbone:
    # Feeds a fixed tensor through the layer so error tests control exact shapes.
    device = torch.device("cpu")

    def __init__(self, layer: Module, batch_input: Tensor):
        self.layer = layer
        self.batch_input = batch_input

    def generate(self, **kwargs: Any) -> Tensor:
        with torch.no_grad():
            # This cast is valid because _ProjectionLayer.forward returns a Tensor.
            return cast(Tensor, self.layer(self.batch_input))


class FakeModel(Model):
    # Replaces the model setup so get_module_io() still use real tokenization
    # through the inherited Model.generate().
    def __init__(self, layer: Module, backbone: Any):
        self.layers = ModuleList([layer])
        self.model = backbone
        self.tokenizer = _make_tokenizer()
        self.supports_system_role = True
        # This cast is valid because tests only read response_prefix from settings.
        self.settings = cast(Any, SimpleNamespace(response_prefix=""))

    def get_layers(self) -> ModuleList:
        return self.layers

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        # This cast is valid because FakeModel stores only _ProjectionLayer objects.
        layer = cast(_ProjectionLayer, self.layers[layer_index])
        return {"mlp.down_proj": [layer.projection]}


class ModuleIOTests(unittest.TestCase):
    def _prompts(self) -> list[Prompt]:
        # Different lengths so left-padding pads the shorter prompt while both
        # end at position -1 with distinct final tokens.
        return [
            Prompt(system="", user="alpha beta gamma"),
            Prompt(system="", user="delta"),
        ]

    def _capture(self, flatten: bool) -> tuple[Tensor, Tensor, Tensor]:
        # Fixed small values keep float32 projection results exact so captured
        # outputs compare deterministically across CPUs and Python versions.
        embeddings = torch.arange(
            len(VOCABULARY) * HIDDEN_SIZE, dtype=torch.float32
        ).reshape(len(VOCABULARY), HIDDEN_SIZE)
        projection = Linear(HIDDEN_SIZE, OUTPUT_SIZE, bias=False)
        with torch.no_grad():
            projection.weight.copy_(PROJECTION_WEIGHT)

        layer = _ProjectionLayer(projection, flatten)
        model = FakeModel(layer, _EmbeddingBackbone(embeddings, layer))

        module_io = model.get_module_io(self._prompts())
        captured_input, captured_output = module_io[0]["mlp.down_proj"][0]
        return captured_input, captured_output, embeddings

    def _assert_final_token_capture(self, flatten: bool) -> None:
        captured_input, captured_output, embeddings = self._capture(flatten)
        expected_input = embeddings[[VOCABULARY["gamma"], VOCABULARY["delta"]]]
        # Linear multiplies its input by the transpose of its stored weight.
        expected_output = expected_input @ PROJECTION_WEIGHT.T

        self.assertEqual(captured_input.device.type, "cpu")
        self.assertEqual(captured_output.device.type, "cpu")
        self.assertTrue(torch.equal(captured_input, expected_input))
        self.assertTrue(torch.allclose(captured_output, expected_output))

    def test_captures_three_dimensional_projection(self) -> None:
        self._assert_final_token_capture(flatten=False)

    def test_captures_flattened_two_dimensional_projection(self) -> None:
        self._assert_final_token_capture(flatten=True)

    def test_rejects_2d_tensor_shorter_than_tokenized_grid(self) -> None:
        # A row count of 4 is divisible by 2 prompts, so a divisibility check
        # would accept it even though the tokenized padded grid has 2 * 3 = 6 rows.
        batch_input = torch.arange(4 * HIDDEN_SIZE).reshape(4, HIDDEN_SIZE).float()
        layer = _ProjectionLayer(Linear(HIDDEN_SIZE, HIDDEN_SIZE, bias=False), False)
        model = FakeModel(layer, _FixedInputBackbone(layer, batch_input))

        with self.assertRaisesRegex(ValueError, r"\[4\].*Expected 6"):
            model.get_module_io(self._prompts())

    def test_rejects_non_divisible_2d_tensor_and_removes_hooks(self) -> None:
        batch_input = torch.arange(3 * HIDDEN_SIZE).reshape(3, HIDDEN_SIZE).float()
        projection = Linear(HIDDEN_SIZE, HIDDEN_SIZE, bias=False)
        layer = _ProjectionLayer(projection, False)
        model = FakeModel(layer, _FixedInputBackbone(layer, batch_input))

        with self.assertRaisesRegex(ValueError, "not divisible by 2 prompts"):
            model.get_module_io(self._prompts())

        self.assertEqual(len(projection._forward_hooks), 0)

    def test_rejects_mixed_2d_and_3d_module_io_and_removes_hooks(self) -> None:
        batch_input = (
            torch.arange(2 * 3 * HIDDEN_SIZE).reshape(2, 3, HIDDEN_SIZE).float()
        )
        projection = Linear(HIDDEN_SIZE, OUTPUT_SIZE, bias=False)
        mixed_module = _FlatteningOutputModule(projection)

        class _MixedFakeModel(FakeModel):
            def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
                return {"mlp.down_proj": [self.layers[layer_index]]}

        model = _MixedFakeModel(
            mixed_module, _FixedInputBackbone(mixed_module, batch_input)
        )

        with self.assertRaisesRegex(
            ValueError,
            r"matching dimensions.*3D input with shape \(2, 3, 4\) and 2D output with shape \(6, 3\)",
        ):
            model.get_module_io(self._prompts())

        self.assertEqual(len(mixed_module._forward_hooks), 0)

    def test_rejects_unsupported_module_io_dimensions_and_removes_hooks(self) -> None:
        # For example, the 1D shape (4,) and the 4D shape (1, 2, 1, 4) below
        # must raise ValueError without leaving forward hooks registered.
        unsupported_cases = (
            (
                "1D",
                torch.arange(HIDDEN_SIZE).float(),
                r"got 1D with shape \(4,\)",
            ),
            (
                "4D",
                torch.arange(2 * HIDDEN_SIZE).reshape(1, 2, 1, HIDDEN_SIZE).float(),
                r"got 4D with shape \(1, 2, 1, 4\)",
            ),
        )

        for case_name, unsupported_input, expected_pattern in unsupported_cases:
            with self.subTest(dimensions=case_name):
                projection = Linear(HIDDEN_SIZE, HIDDEN_SIZE, bias=False)
                layer = _ProjectionLayer(projection, False)
                backbone = _FixedInputBackbone(layer, unsupported_input)
                model = FakeModel(layer, backbone)

                with self.assertRaisesRegex(ValueError, expected_pattern):
                    model.get_module_io(self._prompts())

                self.assertEqual(len(projection._forward_hooks), 0)


if __name__ == "__main__":
    unittest.main()
