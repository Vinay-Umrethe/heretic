# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""
Post-save verification of exported (merged) models.

Heretic only rewrites tensor *values*; it never renames tensors. Therefore the set
of tensor names written into the exported ``.safetensors`` files must equal the set
of tensor names of the source checkpoint. A mismatch always indicates export
corruption: transformers is known to have shipped serialization bugs that renamed
MXFP4 expert keys (doubled ``*_blocks`` keys on 5.4.0-5.5.1) and, on 5.5.2 onward,
silently dropped expert layers on the MXFP4 dequantize save path. Benchmarks cannot
detect these failures because they run against the in-memory model *before*
``save_pretrained``.

This module implements a cheap (header-only), stdlib-only check so it can run on
any machine without a GPU, and stays importable for unit tests without torch.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import IO, Any

# Name transformers may legitimately drop when word embeddings are tied:
# save_pretrained stores a tied lm_head only once (under the embedding name) and
# records the tie in config.json. Without this allowance the check would report a
# false "missing" for every tied-weights model.
TIED_LM_HEAD_NAME = "lm_head.weight"
TIED_EMBEDDING_NAMES = ("model.embed_tokens.weight", "transformer.wte.weight")


@dataclass(frozen=True)
class TensorNameVerification:
    """Result of comparing saved tensor names against the source checkpoint's."""

    missing: frozenset[str]
    extra: frozenset[str]

    @property
    def ok(self) -> bool:
        """Whether the export contains exactly the source checkpoint's tensors."""
        return not self.missing and not self.extra


def partition_missing_names(
    missing: frozenset[str],
    model_tensor_names: frozenset[str] | set[str],
) -> tuple[frozenset[str], frozenset[str]]:
    """
    Split reported missing names into (corruption, load-time drops).

    A name missing from the export is only corruption if the *loaded model* holds
    that tensor: transformers legitimately discards tensors the model class does
    not define (e.g. auxiliary-module weights such as MTP tensors that exist in
    fine-tuning checkpoints but are not part of the architecture). Those drops
    happen at load time, are visible to every tool, and must not fail export
    verification. Everything the loaded model does hold and the export lacks is
    real corruption. Without knowledge of the loaded model (empty name set)
    nothing may be excused: every missing name stays corruption.
    """
    if not model_tensor_names:
        return frozenset(missing), frozenset()

    corruption = frozenset(name for name in missing if name in model_tensor_names)
    load_dropped = frozenset(missing) - corruption

    return corruption, load_dropped


def read_tensor_names_from_header(file: IO[bytes]) -> set[str]:
    """
    Read tensor names from an open safetensors file by parsing only its header.

    A safetensors file starts with an 8-byte little-endian header length followed
    by a JSON header mapping tensor names (plus an optional ``__metadata__`` key)
    to dtype/shape/offsets. This makes name collection constant-time regardless
    of file size, and lets tests use fabricated header-only byte blobs.
    """
    raw_length = file.read(8)

    if len(raw_length) != 8:
        raise ValueError("not a safetensors file (truncated length prefix)")

    (header_length,) = struct.unpack("<Q", raw_length)

    try:
        header = json.loads(file.read(header_length))
    except json.JSONDecodeError as error:
        raise ValueError(f"malformed safetensors header: {error}") from error

    if not isinstance(header, dict):
        raise TypeError("malformed safetensors header: expected a JSON object")

    return {name for name in header if name != "__metadata__"}


def collect_tensor_names(directory: PurePath) -> set[str] | None:
    """
    Collect the tensor names of the checkpoint's top-level safetensors files.

    When the directory holds a sharded merged model (``model.safetensors.index.json``),
    only the shards listed by the index are read: the "both" export strategy writes
    the LoRA adapter into the same directory, and its tensors (``base_model.model.*``)
    are not part of the merged model, so counting them would report them as
    unexpected names. Without an index, every ``*.safetensors`` file is read except
    adapter shards.

    Returns ``None`` when the directory contains no safetensors files, which means
    the checkpoint format is outside the scope of this check (e.g. legacy pickle).
    """
    directory = Path(directory)

    index_path = directory / "model.safetensors.index.json"
    shards: list[Path] = []

    if index_path.is_file():
        try:
            with index_path.open("rb") as file:
                index: Any = json.load(file)
        except (OSError, json.JSONDecodeError):
            index = {}

        listed = index.get("weight_map") if isinstance(index, dict) else None
        if isinstance(listed, dict):
            shards = [
                directory / str(filename)
                for filename in sorted(set(listed.values()))
                if (directory / str(filename)).is_file()
            ]

    if not shards:
        shards = [
            shard
            for shard in sorted(directory.glob("*.safetensors"))
            if not shard.name.startswith("adapter_model")
        ]

    names: set[str] = set()
    found_any = False

    for shard in shards:
        found_any = True

        with shard.open("rb") as file:
            names |= read_tensor_names_from_header(file)

    return names if found_any else None


def _word_embeddings_tied(directory: PurePath) -> bool:
    """
    Whether the model's config declares tied input/output word embeddings.

    Reads ``tie_word_embeddings`` from the top level of ``config.json`` or, for
    multimodal configs, from its ``text_config`` subsection.
    """
    config_path = Path(directory) / "config.json"

    try:
        with config_path.open("rb") as file:
            config: Any = json.load(file)
    except (OSError, json.JSONDecodeError):
        return False

    if not isinstance(config, dict):
        return False

    if bool(config.get("tie_word_embeddings", False)):
        return True

    text_config = config.get("text_config")

    if isinstance(text_config, dict):
        return bool(text_config.get("tie_word_embeddings", False))

    return False


def verify_saved_tensor_names(
    save_directory: PurePath,
    source_directory: PurePath,
) -> TensorNameVerification | None:
    """
    Check that the tensors written into ``save_directory`` are exactly the source
    checkpoint's tensors (names, not values — values are what Heretic changes).

    Returns ``None`` when the comparison cannot be made because either side has
    no safetensors files; callers should then report the check as skipped.

    Tied word embeddings are the one documented exception: a single stored copy
    (the embedding) while the checkpoint lists both names is accepted, but only
    if the embedding name itself was saved and the config declares the tie.
    """
    source_names = collect_tensor_names(source_directory)
    saved_names = collect_tensor_names(save_directory)

    if source_names is None or saved_names is None:
        return None

    missing = source_names - saved_names
    extra = saved_names - source_names

    if (
        TIED_LM_HEAD_NAME in missing
        and _word_embeddings_tied(Path(source_directory))
        and any(name in saved_names for name in TIED_EMBEDDING_NAMES)
    ):
        missing = missing - {TIED_LM_HEAD_NAME}

    return TensorNameVerification(missing=frozenset(missing), extra=frozenset(extra))


def resolve_source_checkpoint_directory(
    model: str,
    model_commit: str | None = None,
) -> Path | None:
    """
    Locate the source checkpoint directory that Heretic loaded the model from.

    Local model paths are used directly. Hugging Face repositories are resolved
    against the local cache only (``local_files_only``), because verification is
    an optional safety check: when the checkpoint is not available offline, the
    caller must skip the check instead of failing the export.
    """
    # Imported lazily to keep this module importable (and unit-testable) without
    # the Hugging Face stack, and to keep `heretic --help` fast.
    from huggingface_hub import snapshot_download

    local_path = Path(model)

    if local_path.is_dir():
        return local_path

    try:
        return Path(
            snapshot_download(
                model,
                revision=model_commit,
                allow_patterns=["*.safetensors", "config.json"],
                local_files_only=True,
            )
        )
    except Exception:
        return None
