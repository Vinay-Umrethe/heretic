# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Unit tests for per-trial run metrics (CPU only, no GPU required)."""

import csv
from pathlib import Path

from heretic.metrics import (
    CSV_FIELD_NAMES,
    RunMetricsRecorder,
    peak_device_memory_bytes,
    peak_rss_bytes,
)


def read_rows(metrics_file: Path) -> list[dict[str, str]]:
    with metrics_file.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_peak_rss_is_measurable() -> None:
    peak = peak_rss_bytes()
    assert peak is not None
    assert peak > 0


def test_device_peaks_degrade_gracefully() -> None:
    # On a CPU-only machine (this suite and CI) the peaks must come back as
    # None instead of raising; on an accelerator they must be consistent.
    allocated, reserved = peak_device_memory_bytes()

    if allocated is not None:
        assert reserved is not None
        assert reserved >= allocated


def test_recorder_writes_header_and_row(tmp_path: Path) -> None:
    metrics_file = tmp_path / "model.metrics.csv"
    recorder = RunMetricsRecorder(metrics_file)

    recorder.begin_trial()
    recorder.record(trial=1, batch_size=8, search_prompt_limit=32)

    rows = read_rows(metrics_file)
    assert len(rows) == 1
    row = rows[0]

    assert list(row.keys()) == CSV_FIELD_NAMES
    assert row["trial"] == "1"
    assert row["batch_size"] == "8"
    assert row["search_prompt_limit"] == "32"
    assert float(row["wall_time_s"]) > 0
    assert float(row["peak_rss_mib"]) > 0


def test_recorder_appends_without_rewriting_header(tmp_path: Path) -> None:
    metrics_file = tmp_path / "model.metrics.csv"

    first = RunMetricsRecorder(metrics_file)
    first.begin_trial()
    first.record(trial=1, batch_size=2)

    # A second recorder on the same file (resumed run) must not duplicate the header.
    second = RunMetricsRecorder(metrics_file)
    second.begin_trial()
    second.record(trial=2, batch_size=4)

    rows = read_rows(metrics_file)
    assert [row["trial"] for row in rows] == ["1", "2"]

    with metrics_file.open(encoding="utf-8") as file:
        assert file.readline() == ",".join(CSV_FIELD_NAMES) + "\n"
        assert not any(line.startswith(CSV_FIELD_NAMES[0] + ",") for line in file)


def test_record_marks_pruned_trials(tmp_path: Path) -> None:
    metrics_file = tmp_path / "model.metrics.csv"

    recorder = RunMetricsRecorder(metrics_file)
    recorder.begin_trial()
    recorder.record(trial=1, batch_size=2, pruned=True)
    recorder.begin_trial()
    recorder.record(trial=2, batch_size=2)

    rows = read_rows(metrics_file)
    assert rows[0]["pruned"] == "1"
    assert rows[1]["pruned"] == "0"


def test_record_without_begin_trial_leaves_wall_time_empty(tmp_path: Path) -> None:
    metrics_file = tmp_path / "model.metrics.csv"
    recorder = RunMetricsRecorder(metrics_file)

    recorder.record(trial=1, batch_size=1)

    rows = read_rows(metrics_file)
    assert rows[0]["wall_time_s"] == ""
    assert rows[0]["trial"] == "1"
    assert rows[0]["search_prompt_limit"] == ""
