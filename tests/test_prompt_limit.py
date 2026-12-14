# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Unit tests for the two-phase prompt budget (search_prompt_limit); CPU only."""

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from heretic.config import Settings as HereticSettings
from heretic.model import Model
from heretic.plugin import Context, PromptView
from heretic.utils import Prompt


class FakeModel:
    """Minimal model double recording the prompt lists it is asked to evaluate."""

    def __init__(self) -> None:
        self.response_batches: list[list[Prompt]] = []
        self.logit_batches: list[list[Prompt]] = []

    def get_responses_batched(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        self.response_batches.append(list(prompts))
        return [f"response {p.user}" for p in prompts]

    def get_logits_batched(self, prompts: list[Prompt]) -> torch.Tensor:
        self.logit_batches.append(list(prompts))
        return torch.zeros(len(prompts), 3)

    def get_residuals_batched(self, prompts: list[Prompt]) -> torch.Tensor:
        return torch.zeros(len(prompts), 8)


def make_prompts(count: int) -> list[Prompt]:
    return [Prompt(system="s", user=f"u{i}") for i in range(count)]


def make_context(model: FakeModel, prompt_limit: int | None) -> Context:
    settings = cast(HereticSettings, SimpleNamespace())
    return Context(
        settings=settings, model=cast(Model, model), prompt_limit=prompt_limit
    )


def test_view_outside_active_context_shows_all_prompts() -> None:
    view = PromptView(make_prompts(10))

    assert len(view) == 10
    assert [p.user for p in view] == [f"u{i}" for i in range(10)]
    assert view[3].user == "u3"
    assert isinstance(view[0:2], list) and len(view[0:2]) == 2


def test_view_inside_limited_active_context_shows_prefix() -> None:
    view = PromptView(make_prompts(10))
    ctx = make_context(FakeModel(), prompt_limit=4)

    assert len(view) == 10  # not active yet

    with ctx.active():
        assert len(view) == 4
        assert [p.user for p in view] == ["u0", "u1", "u2", "u3"]
        assert view[3].user == "u3"

        with pytest.raises(IndexError):
            view[4]

    assert len(view) == 10  # active state is restored on exit


def test_context_methods_evaluate_only_the_limit_prompts() -> None:
    model = FakeModel()
    view = PromptView(make_prompts(10))
    ctx = make_context(model, prompt_limit=3)

    responses = ctx.get_responses(view)
    assert len(responses) == 3
    assert len(model.response_batches[0]) == 3
    assert len(ctx.get_logits(view)) == 3
    assert len(model.logit_batches[0]) == 3

    # The full set (e.g. the later finalist re-scoring) is a separate cache entry
    # and is really evaluated, not silently reused from the limited call.
    full_ctx = make_context(model, prompt_limit=None)
    assert len(full_ctx.get_responses(view)) == 10
    assert len(model.response_batches[-1]) == 10


def test_active_context_nesting_restores_previous_limit() -> None:
    model = FakeModel()
    view = PromptView(make_prompts(10))
    limited = make_context(model, prompt_limit=2)
    full = make_context(model, prompt_limit=None)

    with full.active():
        assert len(view) == 10

        with limited.active():
            assert len(view) == 2

        assert len(view) == 10
