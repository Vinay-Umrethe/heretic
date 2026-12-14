# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Unit tests for the Pareto-safe median pruning rule (CPU only)."""

from optuna.study import StudyDirection

from heretic.main import _should_prune_trial

MINIMIZE = StudyDirection.MINIMIZE
MAXIMIZE = StudyDirection.MAXIMIZE


def test_single_objective_prune_when_worse_than_median() -> None:
    completed = [[0.1], [0.2], [0.3], [0.4], [0.5]]

    assert _should_prune_trial([0.6], completed, [MINIMIZE], startup_trials=5)
    assert not _should_prune_trial([0.25], completed, [MINIMIZE], startup_trials=5)
    # A tie with the median is not "strictly worse": keep the trial.
    assert not _should_prune_trial([0.3], completed, [MINIMIZE], startup_trials=5)


def test_single_objective_maximize_prunes_below_median() -> None:
    completed = [[0.5], [0.6], [0.7], [0.8], [0.9]]

    assert _should_prune_trial([0.4], completed, [MAXIMIZE], startup_trials=5)
    assert not _should_prune_trial([0.75], completed, [MAXIMIZE], startup_trials=5)


def test_multi_objective_requires_worse_on_all_objectives() -> None:
    # medians: [0.3, 0.7]
    completed = [[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6], [0.5, 0.5]]

    # Worse on both -> prune.
    assert _should_prune_trial(
        [0.31, 0.71], completed, [MINIMIZE, MINIMIZE], startup_trials=5
    )

    # Better on the second objective -> never prune (Pareto-safe).
    assert not _should_prune_trial(
        [0.31, 0.50], completed, [MINIMIZE, MINIMIZE], startup_trials=5
    )

    # Better on the first objective -> never prune.
    assert not _should_prune_trial(
        [0.25, 0.71], completed, [MINIMIZE, MINIMIZE], startup_trials=5
    )


def test_mixed_directions() -> None:
    # objective 1 minimize (median 3), objective 2 maximize (median 5)
    completed = [[1.0, 9.0], [2.0, 7.0], [3.0, 5.0], [4.0, 3.0], [5.0, 1.0]]

    assert _should_prune_trial([4.5, 4.5], completed, [MINIMIZE, MAXIMIZE], 5)
    assert not _should_prune_trial([4.5, 5.5], completed, [MINIMIZE, MAXIMIZE], 5)


def test_pruning_waits_for_startup_trials() -> None:
    completed = [[0.1], [0.2]]

    assert not _should_prune_trial([9.0], completed, [MINIMIZE], startup_trials=5)
    assert _should_prune_trial([9.0], completed, [MINIMIZE], startup_trials=1)
    assert not _should_prune_trial([9.0], [], [MINIMIZE], startup_trials=1)
