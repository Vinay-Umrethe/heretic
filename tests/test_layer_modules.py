# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest

from torch.nn import Linear, Module, ModuleList

from heretic.model import Model


class GatedOutputProjection(Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = Linear(4, 8, bias=False)
        self.linear = Linear(8, 4, bias=False)


class NestedOutputProjection(Module):
    def __init__(self):
        super().__init__()
        self.linear = GatedOutputProjection()


class CustomOutputProjection(Module):
    pass


class FakeAttention(Module):
    def __init__(self, o_proj: Module):
        super().__init__()
        self.o_proj = o_proj


class FakeLayer(Module):
    def __init__(self, o_proj: Module):
        super().__init__()
        self.self_attn = FakeAttention(o_proj)


class FakeModel(Model):
    def __init__(self, layer: Module):
        self.layers = ModuleList([layer])

    def get_layers(self) -> ModuleList:
        return self.layers


class OutputProjectionSelectionTests(unittest.TestCase):
    def test_resolves_gated_output_projection(self) -> None:
        projection = GatedOutputProjection()
        model = FakeModel(FakeLayer(projection))

        modules = model.get_layer_modules(0)

        self.assertEqual(modules, {"attn.o_proj": [projection.linear]})

    def test_resolves_nested_output_projection(self) -> None:
        projection = NestedOutputProjection()
        model = FakeModel(FakeLayer(projection))

        modules = model.get_layer_modules(0)

        self.assertEqual(
            modules,
            {"attn.o_proj": [projection.linear.linear]},
        )

    def test_keeps_custom_output_projection_without_linear_child(self) -> None:
        projection = CustomOutputProjection()
        model = FakeModel(FakeLayer(projection))

        modules = model.get_layer_modules(0)

        self.assertEqual(modules, {"attn.o_proj": [projection]})

    def test_keeps_linear_output_projection(self) -> None:
        projection = Linear(4, 4)
        model = FakeModel(FakeLayer(projection))

        modules = model.get_layer_modules(0)

        self.assertEqual(modules, {"attn.o_proj": [projection]})


if __name__ == "__main__":
    unittest.main()
