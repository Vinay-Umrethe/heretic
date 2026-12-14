# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Unit tests for the RAM-gated merge export (CPU only)."""

from heretic.main import _available_ram_bytes, _merge_ram_requirement_bytes


def gib(gibibytes: float) -> float:
    return gibibytes * 1024**3


def test_requirement_matches_upstream_rule_of_thumb() -> None:
    # Upstream's printed rule: "approximately 3x the parameter count in GB RAM",
    # with the examples "a 27B model requires ~80GB RAM". For a bf16 meta-device
    # footprint (2 bytes/param), 3 GB/param is exactly 1.5x the footprint:
    # 27 * 2 GiB * 1.5 = 81 GB ~ 80 GB (upstream rounds; its example uses GB).
    footprint_27b = int(27e9 * 2)

    assert abs(_merge_ram_requirement_bytes(footprint_27b) - 81e9) < 1e6

    # Our 9.65B candidate: 9.65 * 2 GiB * 1.5 ~ 29 GB (the figure used in the plan).
    footprint_9_65b = int(9.65e9 * 2)

    assert abs(_merge_ram_requirement_bytes(footprint_9_65b) - 28.95e9) < 1e6


def test_available_ram_is_measurable() -> None:
    assert _available_ram_bytes() > 0
