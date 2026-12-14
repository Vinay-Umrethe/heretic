# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Unit tests for post-save tensor-name verification (stdlib-only, no GPU)."""

import json
import struct
from pathlib import Path

import pytest

from heretic.save_verify import (
    TensorNameVerification,
    collect_tensor_names,
    partition_missing_names,
    read_tensor_names_from_header,
    verify_saved_tensor_names,
)


def write_fake_safetensors(path: Path, names: list[str]) -> None:
    """Write a header-only .safetensors file with the given tensor names."""
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    for index, name in enumerate(names):
        header[name] = {
            "dtype": "F32",
            "shape": [1],
            "data_offsets": [4 * index, 4 * (index + 1)],
        }

    blob = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\x00" * (4 * len(names)))


def make_checkpoint(directory: Path, tensors: dict[str, list[str]]) -> None:
    """Create a directory of fake safetensors shards: {filename: tensor names}."""
    directory.mkdir(parents=True, exist_ok=True)

    for filename, names in tensors.items():
        write_fake_safetensors(directory / filename, names)


def test_reads_tensor_names_from_header(tmp_path: Path) -> None:
    shard = tmp_path / "model.safetensors"
    write_fake_safetensors(shard, ["a.weight", "b.weight"])

    with shard.open("rb") as file:
        assert read_tensor_names_from_header(file) == {"a.weight", "b.weight"}


def test_truncated_file_is_not_safetensors(tmp_path: Path) -> None:
    shard = tmp_path / "model.safetensors"
    shard.write_bytes(b"garbage")

    with shard.open("rb") as file, pytest.raises(ValueError):
        read_tensor_names_from_header(file)


def test_collect_skips_directories_without_safetensors(tmp_path: Path) -> None:
    (tmp_path / "pytorch_model.bin").write_bytes(b"\x00")

    assert collect_tensor_names(tmp_path) is None


def test_collect_ignores_adapter_shards_without_index(tmp_path: Path) -> None:
    """The "both" strategy writes the adapter next to the merged model."""
    make_checkpoint(
        tmp_path,
        {
            "model-00001-of-00002.safetensors": ["a.weight"],
            "model-00002-of-00002.safetensors": ["b.weight"],
            "adapter_model.safetensors": ["base_model.model.a.lora_A.weight"],
        },
    )

    assert collect_tensor_names(tmp_path) == {"a.weight", "b.weight"}


def test_index_limits_collection_to_listed_shards(tmp_path: Path) -> None:
    """A stale shard left in the directory must not contribute tensor names."""
    make_checkpoint(
        tmp_path,
        {
            "model-00001-of-00002.safetensors": ["a.weight"],
            "model-00002-of-00002.safetensors": ["b.weight"],
        },
    )
    index = {
        "metadata": {},
        "weight_map": {"a.weight": "model-00001-of-00002.safetensors"},
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

    assert collect_tensor_names(tmp_path) == {"a.weight"}


def test_saved_names_match_source(tmp_path: Path) -> None:
    source = tmp_path / "source"
    saved = tmp_path / "saved"

    make_checkpoint(
        source,
        {
            "model-00001.safetensors": ["a.weight", "b.weight"],
            "model-00002.safetensors": ["c.weight"],
        },
    )
    make_checkpoint(saved, {"model.safetensors": ["a.weight", "b.weight", "c.weight"]})

    verification = verify_saved_tensor_names(saved, source)
    assert verification is not None
    assert verification.ok
    assert verification == TensorNameVerification(
        missing=frozenset(), extra=frozenset()
    )


def test_renamed_and_dropped_tensors_are_reported(tmp_path: Path) -> None:
    """Covers both documented transformers bug classes: key doubling and layer loss."""
    source = tmp_path / "source"
    saved = tmp_path / "saved"

    make_checkpoint(
        source,
        {
            "model.safetensors": [
                "model.layers.0.mlp.experts.0.down_proj.weight",
                "model.layers.1.mlp.experts.0.down_proj.weight",
                "model.layers.1.mlp.experts.0.down_proj_blocks.scales",
            ],
        },
    )
    make_checkpoint(
        saved,
        {
            "model.safetensors": [
                "model.layers.0.mlp.experts.0.down_proj.weight",
                # Renamed tensor (MXFP4 5.4.0-5.5.1-style key doubling):
                "model.layers.1.mlp.experts.0.down_proj_blocks_blocks.scales",
            ],
        },
    )

    verification = verify_saved_tensor_names(saved, source)
    assert verification is not None
    assert not verification.ok
    assert "model.layers.1.mlp.experts.0.down_proj.weight" in verification.missing
    assert (
        "model.layers.1.mlp.experts.0.down_proj_blocks.scales" in verification.missing
    )
    assert verification.extra == frozenset(
        {"model.layers.1.mlp.experts.0.down_proj_blocks_blocks.scales"}
    )


def test_tied_lm_head_allowed_when_tie_declared(tmp_path: Path) -> None:
    source = tmp_path / "source"
    saved = tmp_path / "saved"

    make_checkpoint(
        source, {"model.safetensors": ["model.embed_tokens.weight", "lm_head.weight"]}
    )
    make_checkpoint(saved, {"model.safetensors": ["model.embed_tokens.weight"]})

    (source / "config.json").write_text(
        json.dumps({"tie_word_embeddings": True}), encoding="utf-8"
    )

    verification = verify_saved_tensor_names(saved, source)
    assert verification is not None
    assert verification.ok, "tied lm_head must not be reported as missing"


def test_missing_tied_head_without_tie_flag_is_reported(tmp_path: Path) -> None:
    source = tmp_path / "source"
    saved = tmp_path / "saved"

    make_checkpoint(
        source, {"model.safetensors": ["model.embed_tokens.weight", "lm_head.weight"]}
    )
    make_checkpoint(saved, {"model.safetensors": ["model.embed_tokens.weight"]})

    (source / "config.json").write_text(
        json.dumps({"tie_word_embeddings": False}), encoding="utf-8"
    )

    verification = verify_saved_tensor_names(saved, source)
    assert verification is not None
    assert verification.missing == frozenset({"lm_head.weight"})


def test_tie_inside_multimodal_text_config_is_allowed(tmp_path: Path) -> None:
    source = tmp_path / "source"
    saved = tmp_path / "saved"

    make_checkpoint(
        source, {"model.safetensors": ["model.embed_tokens.weight", "lm_head.weight"]}
    )
    make_checkpoint(saved, {"model.safetensors": ["model.embed_tokens.weight"]})

    (source / "config.json").write_text(
        json.dumps({"text_config": {"tie_word_embeddings": True}}), encoding="utf-8"
    )

    verification = verify_saved_tensor_names(saved, source)
    assert verification is not None
    assert verification.ok


def test_check_skipped_when_either_side_lacks_safetensors(tmp_path: Path) -> None:
    source = tmp_path / "source"
    saved = tmp_path / "saved"
    saved.mkdir()

    make_checkpoint(source, {"model.safetensors": ["a.weight"]})
    (saved / "adapter_model.bin").write_bytes(b"\x00")

    assert verify_saved_tensor_names(saved, source) is None


def test_partition_separates_corruption_from_load_drops() -> None:
    # 'mtp.fc.weight' exists in the source checkpoint but the model class does not
    # define it, so transformers drops it at load time: excusable, not corruption.
    # 'model.layers.0.mlp.down_proj.weight' is held by the model, so its absence
    # from the export is real corruption.
    missing = frozenset({"mtp.fc.weight", "model.layers.0.mlp.down_proj.weight"})
    model_names = frozenset(
        {
            "model.layers.0.mlp.down_proj.weight",
            "model.embed_tokens.weight",
        }
    )

    corruption, load_dropped = partition_missing_names(missing, model_names)

    assert corruption == frozenset({"model.layers.0.mlp.down_proj.weight"})
    assert load_dropped == frozenset({"mtp.fc.weight"})


def test_partition_keeps_all_missing_without_model_names() -> None:
    # Without knowledge of the loaded model (empty set — the caller must then skip
    # the excusal entirely), no name may be excused: everything stays corruption.
    missing = frozenset({"a.weight", "b.weight"})

    corruption, load_dropped = partition_missing_names(missing, frozenset())

    assert corruption == missing
    assert load_dropped == frozenset()
