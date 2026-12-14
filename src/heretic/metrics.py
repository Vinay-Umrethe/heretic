# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""
Per-trial run metrics (wall time, peak RAM, peak device memory, batch size).

The metrics make memory and speed work measurable: before/after numbers for an
optimization can only be claimed if the same run records them. Every completed
trial appends exactly one CSV row *immediately*, so partial results survive an
interrupted run and failures show up early instead of at the end.

All measurements are cheap: CPU counters, a `resource`/`psutil` call, and
(best-effort) resettable PyTorch peak-memory counters. When no supported
accelerator is present, the device columns are recorded empty instead of
guessing.
"""

from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

CSV_FIELD_NAMES = [
    "trial",
    "wall_time_s",
    "peak_rss_mib",
    "peak_device_allocated_mib",
    "peak_device_reserved_mib",
    "batch_size",
    "search_prompt_limit",
    "pruned",
]


def peak_rss_bytes() -> int | None:
    """
    Peak resident set size of the current process in bytes.

    Uses the kernel's high-water mark (``ru_maxrss``) where available; on
    platforms without it, falls back to the current RSS, which is a lower
    bound rather than a peak.
    """
    try:
        import resource

        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

        # ru_maxrss is reported in KiB on Linux but in bytes on macOS.
        multiplier = 1 if sys.platform == "darwin" else 1024

        return int(value * multiplier)
    except ImportError:
        try:
            import psutil

            return int(psutil.Process().memory_info().rss)
        except OSError:
            return None


def reset_peak_device_memory_stats() -> None:
    """
    Reset the accelerator's peak-memory counters so the next measurement
    covers a single trial. No-op when no supported accelerator is active.
    """
    try:
        import torch
    except ImportError:
        return

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    elif torch.xpu.is_available():
        torch.xpu.reset_peak_memory_stats()


def peak_device_memory_bytes() -> tuple[int | None, int | None]:
    """
    Peak allocated/reserved device memory in bytes, or (None, None) when no
    supported accelerator is active.
    """
    try:
        import torch
    except ImportError:
        return None, None

    if torch.cuda.is_available():
        return (
            int(torch.cuda.max_memory_allocated()),
            int(torch.cuda.max_memory_reserved()),
        )

    if torch.xpu.is_available():
        return (
            int(torch.xpu.max_memory_allocated()),
            int(torch.xpu.max_memory_reserved()),
        )

    return None, None


class RunMetricsRecorder:
    """
    Appends one CSV row per completed trial to a metrics file.

    The header is written when the file is created; existing files are appended
    to (which is how resumed runs keep their history). Every row is flushed
    immediately after writing.
    """

    def __init__(self, metrics_file: Path) -> None:
        self._metrics_file = Path(metrics_file)
        self._trial_start_time: float | None = None

    def begin_trial(self) -> None:
        """Starts timing a trial and resets the device peak counters."""
        self._trial_start_time = time.perf_counter()
        reset_peak_device_memory_stats()

    def record(
        self,
        trial: int,
        batch_size: int,
        search_prompt_limit: int | None = None,
        pruned: bool = False,
    ) -> None:
        """
        Appends the current trial's metrics row and flushes it to disk.

        Must be preceded by a `begin_trial` call in the same process; without
        one the wall time is recorded as blank because the trial was not timed.
        """
        wall_time = (
            time.perf_counter() - self._trial_start_time
            if self._trial_start_time is not None
            else None
        )

        peak_rss = peak_rss_bytes()
        peak_allocated, peak_reserved = peak_device_memory_bytes()

        row = {
            "trial": trial,
            "wall_time_s": round(wall_time, 6) if wall_time is not None else None,
            "peak_rss_mib": (
                round(peak_rss / 2**20, 1) if peak_rss is not None else None
            ),
            "peak_device_allocated_mib": (
                round(peak_allocated / 2**20, 1) if peak_allocated is not None else None
            ),
            "peak_device_reserved_mib": (
                round(peak_reserved / 2**20, 1) if peak_reserved is not None else None
            ),
            "batch_size": batch_size,
            "search_prompt_limit": search_prompt_limit,
            "pruned": int(pruned),
        }

        self._metrics_file.parent.mkdir(parents=True, exist_ok=True)

        write_header = not self._metrics_file.exists()

        with self._metrics_file.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELD_NAMES)

            if write_header:
                writer.writeheader()

            writer.writerow(row)

    def metrics_file_path(self) -> str:
        """The path of the CSV file being written."""
        return os.fspath(self._metrics_file)
