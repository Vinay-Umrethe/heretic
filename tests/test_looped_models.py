# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from types import SimpleNamespace
from typing import Any, cast

import torch
from torch import Tensor
from torch.nn import Linear, Module, ModuleList

from heretic.model import Model

HIDDEN_SIZE = 4
POSITIONS = 3


class FakeModel(Model):
    """
    A Model whose "transformer" is a stack of linear layers that are invoked
    in a configurable order, bypassing model loading entirely.
    """

    def __init__(self, n_layers: int, invocation_order: list[int], batch_size: int):
        # Deliberately does not call super().__init__(), which loads a real model.
        torch.manual_seed(0)
        self.layers = ModuleList(
            Linear(HIDDEN_SIZE, HIDDEN_SIZE) for _ in range(n_layers)
        )
        self.invocation_order = invocation_order
        self.settings = cast(
            Any,
            SimpleNamespace(batch_size=batch_size, offload_outputs_to_cpu=False),
        )
        self.model = cast(Any, SimpleNamespace(config=SimpleNamespace()))
        # The (layer index, input, output) of every layer invocation,
        # at the last position, recorded independently of any hooks.
        self.trace: list[tuple[int, Tensor, Tensor]] = []

    def get_layers(self) -> ModuleList:
        return self.layers

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        return {"proj": [self.layers[layer_index]]}

    def generate(self, prompts: Any, **kwargs: Any) -> Any:
        # Each prompt is a float, so that rows can be traced back to prompts.
        hidden = torch.tensor(prompts).reshape(-1, 1, 1) + torch.randn(
            1, POSITIONS, HIDDEN_SIZE
        )
        hidden_states = [hidden]

        with torch.no_grad():
            for layer_index in self.invocation_order:
                output = self.layers[layer_index](hidden)
                self.trace.append((layer_index, hidden[:, -1], output[:, -1]))
                hidden = output
                hidden_states.append(hidden)

        return (
            {"input_ids": torch.zeros(len(prompts), POSITIONS, dtype=torch.long)},
            SimpleNamespace(hidden_states=(tuple(hidden_states),)),
        )


def expected_io(model: FakeModel, layer_index: int) -> tuple[Tensor, Tensor]:
    # Every invocation of the layer across batches, concatenated in invocation order.
    invocations = [entry for entry in model.trace if entry[0] == layer_index]
    return (
        torch.cat([input for _, input, _ in invocations]),
        torch.cat([output for _, _, output in invocations]),
    )


class ModuleIOTests(unittest.TestCase):
    def _check(self, n_layers: int, invocation_order: list[int]) -> None:
        prompts = cast(Any, [0.0, 1.0, 2.0])
        model = FakeModel(n_layers, invocation_order, batch_size=8)

        module_io = model.get_module_io(prompts)

        self.assertEqual(len(module_io), n_layers)
        for layer_index in range(n_layers):
            self.assertEqual(list(module_io[layer_index]), ["proj"])
            self.assertEqual(list(module_io[layer_index]["proj"]), [0])
            input, output = module_io[layer_index]["proj"][0]
            expected_input, expected_output = expected_io(model, layer_index)
            # Every invocation must be captured, in invocation order.
            self.assertEqual(
                input.shape[0], len(prompts) * invocation_order.count(layer_index)
            )
            self.assertTrue(torch.equal(input, expected_input))
            self.assertTrue(torch.equal(output, expected_output))
            # Each captured pair must be a genuine sample of the module's behavior.
            self.assertTrue(torch.allclose(model.layers[layer_index](input), output))

        # The hooks must not outlive the call.
        for layer in model.layers:
            self.assertEqual(len(layer._forward_hooks), 0)

    def test_sequential_layers(self) -> None:
        self._check(4, [0, 1, 2, 3])

    def test_looped_layers(self) -> None:
        # The layout used by Dory: input layers, looped layers, output layers.
        self._check(4, [0, 1, 2, 1, 2, 3])

    def test_three_loops(self) -> None:
        self._check(3, [0, 1, 1, 1, 2])

    def test_looped_first_and_last_layers(self) -> None:
        self._check(2, [0, 1, 0, 1])

    def test_batched_looped_layers(self) -> None:
        # 5 prompts with batch size 2 gives batches of 2, 2, and 1 prompts.
        prompts = cast(Any, [0.0, 1.0, 2.0, 3.0, 4.0])
        model = FakeModel(4, [0, 1, 2, 1, 2, 3], batch_size=2)

        module_io = model.get_module_io_batched(prompts)

        self.assertEqual(len(module_io), 4)
        for layer_index, invocations in enumerate([1, 2, 2, 1]):
            input, output = module_io[layer_index]["proj"][0]
            expected_input, expected_output = expected_io(model, layer_index)
            self.assertEqual(input.shape[0], len(prompts) * invocations)
            self.assertTrue(torch.equal(input, expected_input))
            self.assertTrue(torch.equal(output, expected_output))


class ResidualTests(unittest.TestCase):
    def test_sequential_layers(self) -> None:
        prompts = cast(Any, [0.0, 1.0, 2.0])
        model = FakeModel(4, [0, 1, 2, 3], batch_size=8)

        residuals = model.get_residuals(prompts)

        # (prompt, embeddings + layers, component)
        self.assertEqual(residuals.shape, (3, 5, HIDDEN_SIZE))
        for layer_index in range(4):
            self.assertTrue(
                torch.equal(residuals[:, layer_index + 1], model.trace[layer_index][2])
            )

    def test_looped_layers_are_rejected(self) -> None:
        # A looped model returns one hidden state per layer invocation. Using them
        # as if there were one per layer would silently misalign layers and residuals.
        model = FakeModel(4, [0, 1, 2, 1, 2, 3], batch_size=8)

        with self.assertRaisesRegex(
            NotImplementedError, "7 hidden states, but 5 were expected"
        ):
            model.get_residuals(cast(Any, [0.0, 1.0, 2.0]))


if __name__ == "__main__":
    unittest.main()
