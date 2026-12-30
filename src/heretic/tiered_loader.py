# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
#
# 3-tier planning (Mode A/B/C), headroom reserves, and lookahead prefetch design
# inspired by Strata (https://github.com/Niko1221/Strata, MIT License).

from __future__ import annotations

import errno
import json
import mmap
import os
import struct
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, cast

import huggingface_hub
import psutil
import torch
from accelerate import init_empty_weights
from huggingface_hub.errors import LocalEntryNotFoundError
from peft import PeftModel
from safetensors.torch import save_file as save_safetensors
from torch import Tensor
from torch.nn import Module, ModuleList, Parameter
from torch.utils.hooks import RemovableHandle
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    GenerationConfig,
    PreTrainedModel,
)

from .config import Settings, TierMode

_MiB = 1024**2
_GiB = 1024**3
_DIRECT_ALIGN = 4096

_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
if hasattr(torch, "float8_e4m3fn"):
    _SAFETENSORS_DTYPES["F8_E4M3"] = torch.float8_e4m3fn
if hasattr(torch, "float8_e5m2"):
    _SAFETENSORS_DTYPES["F8_E5M2"] = torch.float8_e5m2


class StorageTier(str, Enum):
    VRAM = "vram"
    RAM = "ram"
    SSD = "ssd"


class EffectiveTierMode(str, Enum):
    MODE_A = "A"  # All weights resident in VRAM
    MODE_B = "B"  # Hot prefix in VRAM + remaining layers in pinned RAM
    MODE_C = "C"  # Hot prefix in VRAM + warm layers in pinned RAM + cold layers on SSD


@dataclass(frozen=True)
class TensorLocation:
    shard_path: Path
    file_offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class ParamBinding:
    module: Module
    attr_name: str
    safetensors_key: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    is_buffer: bool = False


@dataclass(frozen=True)
class TierPlan:
    effective_mode: EffectiveTierMode
    compute_device: torch.device
    non_layer_tier: StorageTier
    layer_tiers: tuple[StorageTier, ...]
    vram_bytes: int
    ram_bytes: int
    ssd_bytes: int
    vram_budget_bytes: int
    ram_budget_bytes: int
    notes: tuple[str, ...] = ()

    def layer_counts(self) -> dict[StorageTier, int]:
        counts = {StorageTier.VRAM: 0, StorageTier.RAM: 0, StorageTier.SSD: 0}
        for tier in self.layer_tiers:
            counts[tier] += 1
        return counts

    def format_summary(self) -> str:
        counts = self.layer_counts()
        mode_labels = {
            EffectiveTierMode.MODE_A: "A (all resident in VRAM)",
            EffectiveTierMode.MODE_B: "B (VRAM + pinned RAM)",
            EffectiveTierMode.MODE_C: "C (VRAM + pinned RAM + SSD streaming)",
        }
        parts = [
            f"Mode {mode_labels[self.effective_mode]} on {self.compute_device}",
            (
                f"layers: {counts[StorageTier.VRAM]} VRAM, "
                f"{counts[StorageTier.RAM]} RAM, "
                f"{counts[StorageTier.SSD]} SSD"
            ),
            (
                f"weights: {self.vram_bytes / _GiB:.2f} GiB VRAM, "
                f"{self.ram_bytes / _GiB:.2f} GiB RAM, "
                f"{self.ssd_bytes / _GiB:.2f} GiB SSD"
            ),
            f"non-layer weights: {self.non_layer_tier.value.upper()}",
        ]
        if self.notes:
            parts.extend(self.notes)
        return " | ".join(parts)


def _format_gib(nbytes: int) -> str:
    return f"{nbytes / _GiB:.2f} GiB"


def _parse_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Invalid safetensors file (truncated header): {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        raw_header = f.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError(f"Invalid safetensors file (truncated JSON): {path}")
    header = json.loads(raw_header.decode("utf-8"))
    return 8 + header_len, header


def _resolve_model_dir(model_id_or_path: str, revision: str | None = None) -> Path:
    candidate = Path(model_id_or_path)
    if candidate.is_dir():
        return candidate

    allow_patterns = ["*.safetensors", "*.safetensors.index.json", "*.json"]
    try:
        resolved = huggingface_hub.snapshot_download(
            model_id_or_path,
            revision=revision,
            allow_patterns=allow_patterns,
            local_files_only=True,
        )
    except LocalEntryNotFoundError:
        resolved = huggingface_hub.snapshot_download(
            model_id_or_path,
            revision=revision,
            allow_patterns=allow_patterns,
            local_files_only=False,
        )
    return Path(resolved)


class SafetensorsSsdStore:
    """Direct byte-offset reader over local Safetensors shards with optional O_DIRECT."""

    def __init__(self, model_dir: Path, *, direct_io: bool = True) -> None:
        self.model_dir = model_dir
        self.direct_io_requested = direct_io
        self.direct_io_active = False
        self.index_path: Path | None = None
        self.shard_files: list[Path] = []
        self.locations: dict[str, TensorLocation] = {}
        self.shard_keys: dict[Path, list[str]] = {}

        self._lock = threading.Lock()
        self._fds: dict[Path, int] = {}
        self._fd_is_direct: dict[Path, bool] = {}
        self._file_sizes: dict[Path, int] = {}

        self._index_shards()

    @classmethod
    def from_model(
        cls,
        model_id_or_path: str,
        *,
        revision: str | None = None,
        direct_io: bool = True,
    ) -> SafetensorsSsdStore:
        model_dir = _resolve_model_dir(model_id_or_path, revision=revision)
        return cls(model_dir, direct_io=direct_io)

    def _index_shards(self) -> None:
        index_file = self.model_dir / "model.safetensors.index.json"
        if index_file.is_file():
            self.index_path = index_file
            index_data = json.loads(index_file.read_text(encoding="utf-8"))
            weight_map: dict[str, str] = index_data["weight_map"]
            seen: dict[str, None] = {}
            for shard_name in weight_map.values():
                seen.setdefault(shard_name, None)
            self.shard_files = [self.model_dir / name for name in seen]
        else:
            single = self.model_dir / "model.safetensors"
            if single.is_file():
                self.shard_files = [single]
            else:
                self.shard_files = sorted(self.model_dir.glob("*.safetensors"))

        if not self.shard_files:
            raise ValueError(
                f"No .safetensors files found in {self.model_dir}. "
                "Tiered model loading requires a Safetensors checkpoint."
            )

        for shard_path in self.shard_files:
            if not shard_path.is_file():
                raise FileNotFoundError(f"Safetensors shard not found: {shard_path}")
            data_base, header = _parse_safetensors_header(shard_path)
            keys: list[str] = []
            for key, meta in header.items():
                if key == "__metadata__":
                    continue
                dtype_code = meta["dtype"]
                if dtype_code not in _SAFETENSORS_DTYPES:
                    raise ValueError(
                        f"Unsupported Safetensors dtype '{dtype_code}' for tensor '{key}'."
                    )
                start, end = meta["data_offsets"]
                self.locations[key] = TensorLocation(
                    shard_path=shard_path,
                    file_offset=data_base + int(start),
                    nbytes=int(end) - int(start),
                    shape=tuple(int(dim) for dim in meta["shape"]),
                    dtype=_SAFETENSORS_DTYPES[dtype_code],
                )
                keys.append(key)
            self.shard_keys[shard_path] = keys
            self._file_sizes[shard_path] = shard_path.stat().st_size

    def _get_fd(self, shard_path: Path) -> tuple[int, bool]:
        with self._lock:
            if shard_path in self._fds:
                return self._fds[shard_path], self._fd_is_direct[shard_path]

            use_direct = False
            fd: int | None = None
            o_direct = getattr(os, "O_DIRECT", 0)
            if self.direct_io_requested and o_direct:
                try:
                    fd = os.open(shard_path, os.O_RDONLY | o_direct)
                    use_direct = True
                    self.direct_io_active = True
                except OSError as exc:
                    if exc.errno not in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS):
                        raise
                    fd = None

            if fd is None:
                fd = os.open(shard_path, os.O_RDONLY)
                use_direct = False

            self._fds[shard_path] = fd
            self._fd_is_direct[shard_path] = use_direct
            return fd, use_direct

    def _fallback_to_buffered_fd(self, shard_path: Path) -> int:
        with self._lock:
            old_fd = self._fds.pop(shard_path, None)
            self._fd_is_direct.pop(shard_path, None)
            if old_fd is not None:
                os.close(old_fd)
            fd = os.open(shard_path, os.O_RDONLY)
            self._fds[shard_path] = fd
            self._fd_is_direct[shard_path] = False
            return fd

    def _fadvise_dontneed(self, fd: int, offset: int, length: int) -> None:
        if not self.direct_io_requested:
            return
        posix_fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        if posix_fadvise is not None and dontneed is not None and length > 0:
            try:
                posix_fadvise(fd, offset, length, dontneed)
            except OSError:
                pass

    def _read_direct_aligned(
        self,
        fd: int,
        file_size: int,
        offset: int,
        nbytes: int,
    ) -> Tensor:
        aligned_off = offset & ~(_DIRECT_ALIGN - 1)
        pad = offset - aligned_off
        aligned_end = (offset + nbytes + _DIRECT_ALIGN - 1) & ~(_DIRECT_ALIGN - 1)
        aligned_len = aligned_end - aligned_off
        want_total = min(aligned_len, file_size - aligned_off)

        buf = mmap.mmap(-1, aligned_len)
        try:
            with memoryview(buf) as view:
                read_total = 0
                while read_total < want_total:
                    if read_total % _DIRECT_ALIGN != 0:
                        raise OSError(errno.EINVAL, "Unaligned short O_DIRECT read")
                    with view[read_total:] as dst_view:
                        n = os.preadv(fd, [dst_view], aligned_off + read_total)
                    if n == 0:
                        break
                    read_total += n
                if read_total < pad + nbytes:
                    raise OSError(
                        f"Short read from Safetensors shard: expected {pad + nbytes}, got {read_total}"
                    )
                with view[pad : pad + nbytes] as slice_view:
                    tmp = torch.frombuffer(slice_view, dtype=torch.uint8)
                    raw = tmp.clone()
                    del tmp
            return raw
        finally:
            buf.close()

    def _read_buffered(self, fd: int, offset: int, nbytes: int) -> Tensor:
        chunks: list[bytes] = []
        remaining = nbytes
        pos = offset
        while remaining > 0:
            data = os.pread(fd, remaining, pos)
            if not data:
                raise OSError(
                    f"Short read from Safetensors shard at offset {pos}: missing {remaining} bytes"
                )
            chunks.append(data)
            pos += len(data)
            remaining -= len(data)

        joined = chunks[0] if len(chunks) == 1 else b"".join(chunks)
        raw = torch.frombuffer(bytearray(joined), dtype=torch.uint8).clone()
        aligned_off = offset & ~(_DIRECT_ALIGN - 1)
        aligned_len = (
            (offset + nbytes + _DIRECT_ALIGN - 1) & ~(_DIRECT_ALIGN - 1)
        ) - aligned_off
        self._fadvise_dontneed(fd, aligned_off, aligned_len)
        return raw

    def read_tensor(
        self,
        key: str,
        *,
        target_dtype: torch.dtype | None = None,
        pin_memory: bool = False,
    ) -> Tensor:
        loc = self.locations[key]
        if loc.nbytes == 0:
            tensor = torch.empty(loc.shape, dtype=loc.dtype)
        else:
            fd, is_direct = self._get_fd(loc.shard_path)
            if is_direct:
                try:
                    raw = self._read_direct_aligned(
                        fd,
                        self._file_sizes[loc.shard_path],
                        loc.file_offset,
                        loc.nbytes,
                    )
                except OSError as exc:
                    if exc.errno not in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS):
                        raise
                    # Fall back to buffered pread + DONTNEED (e.g. unaligned tail or tmpfs).
                    buf_fd = self._fallback_to_buffered_fd(loc.shard_path)
                    raw = self._read_buffered(buf_fd, loc.file_offset, loc.nbytes)
            else:
                raw = self._read_buffered(fd, loc.file_offset, loc.nbytes)
            tensor = raw.view(loc.dtype).reshape(loc.shape)

        if target_dtype is not None and tensor.dtype != target_dtype:
            tensor = tensor.to(target_dtype)

        if pin_memory and torch.cuda.is_available() and not tensor.is_pinned():
            tensor = tensor.pin_memory()

        return tensor

    def close(self) -> None:
        with self._lock:
            for fd in self._fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fds.clear()
            self._fd_is_direct.clear()


def plan_tiers(
    *,
    tier_mode: TierMode,
    non_layer_bytes: int,
    layer_bytes: list[int],
    compute_device: torch.device,
    vram_free_bytes: int,
    ram_available_bytes: int,
    vram_budget_override_bytes: int | None = None,
    ram_budget_override_bytes: int | None = None,
    vram_reserve_bytes: int = 1024 * _MiB,
    ram_reserve_bytes: int = 8 * _GiB,
    prefetch_layers: int = 1,
) -> TierPlan:
    """Assign non-layer weights and transformer layers across VRAM, RAM, and SSD."""
    if tier_mode == TierMode.OFF:
        raise ValueError("plan_tiers cannot be called with tier_mode='off'")

    total_layer_bytes = sum(layer_bytes)
    total_model_bytes = non_layer_bytes + total_layer_bytes
    n_layers = len(layer_bytes)
    notes: list[str] = []

    if compute_device.type == "cpu":
        vram_budget = 0
    elif vram_budget_override_bytes is not None:
        vram_budget = max(0, vram_budget_override_bytes)
    else:
        vram_budget = max(0, vram_free_bytes - vram_reserve_bytes)

    if ram_budget_override_bytes is not None:
        ram_budget = max(0, ram_budget_override_bytes)
    else:
        ram_budget = max(0, ram_available_bytes - ram_reserve_bytes)

    if vram_budget == 0:
        if tier_mode == TierMode.VRAM:
            raise ValueError(
                f"tier_mode='vram' requires {_format_gib(total_model_bytes)} VRAM, "
                "but available VRAM budget is 0.00 GiB."
            )
        effective_device = torch.device("cpu")
        if compute_device.type != "cpu":
            notes.append("VRAM budget is 0; executing on CPU")
    else:
        effective_device = compute_device

    # Mode A: everything resident in VRAM.
    if effective_device.type != "cpu" and total_model_bytes <= vram_budget:
        if tier_mode != TierMode.VRAM:
            if tier_mode == TierMode.HYBRID:
                notes.append("model fits in VRAM; Mode B degenerates to Mode A")
            elif tier_mode == TierMode.NVME:
                notes.append("model fits in VRAM; Mode C degenerates to Mode A")
        return TierPlan(
            effective_mode=EffectiveTierMode.MODE_A,
            compute_device=effective_device,
            non_layer_tier=StorageTier.VRAM,
            layer_tiers=(StorageTier.VRAM,) * n_layers,
            vram_bytes=total_model_bytes,
            ram_bytes=0,
            ssd_bytes=0,
            vram_budget_bytes=vram_budget,
            ram_budget_bytes=ram_budget,
            notes=tuple(notes),
        )

    if tier_mode == TierMode.VRAM:
        raise ValueError(
            f"Model requires {_format_gib(total_model_bytes)} VRAM, but only "
            f"{_format_gib(vram_budget)} VRAM budget is available for tier_mode='vram'. "
            "Use tier_mode='auto', 'hybrid', or 'nvme'."
        )

    # Mode B / C: reserve transient working slots in VRAM for active + 1 prefetched layer.
    max_layer = max(layer_bytes, default=0)
    if effective_device.type != "cpu":
        vram_working = (1 + min(prefetch_layers, 1)) * max_layer
        if non_layer_bytes + max_layer <= vram_budget:
            non_layer_tier = StorageTier.VRAM
            vram_for_layers = max(0, vram_budget - non_layer_bytes - vram_working)
        else:
            non_layer_tier = StorageTier.RAM
            vram_for_layers = max(0, vram_budget - vram_working)
            notes.append("non-layer weights exceed VRAM budget; placed in host RAM")
    else:
        non_layer_tier = StorageTier.RAM
        vram_for_layers = 0

    tiers: list[StorageTier] = []
    vram_used_layers = 0
    for size in layer_bytes:
        if vram_used_layers + size <= vram_for_layers:
            tiers.append(StorageTier.VRAM)
            vram_used_layers += size
        else:
            break

    k_vram = len(tiers)
    ram_needed_non_layer = non_layer_bytes if non_layer_tier == StorageTier.RAM else 0
    remaining_layer_bytes = sum(layer_bytes[k_vram:])

    # Mode B: remaining layers fit in pinned RAM.
    if ram_needed_non_layer + remaining_layer_bytes <= ram_budget:
        tiers.extend([StorageTier.RAM] * (n_layers - k_vram))
        if tier_mode == TierMode.NVME:
            notes.append(
                "model fits in VRAM + RAM; Mode C degenerates to Mode B (no SSD reads)"
            )
        return TierPlan(
            effective_mode=EffectiveTierMode.MODE_B,
            compute_device=effective_device,
            non_layer_tier=non_layer_tier,
            layer_tiers=tuple(tiers),
            vram_bytes=(
                (non_layer_bytes if non_layer_tier == StorageTier.VRAM else 0)
                + vram_used_layers
            ),
            ram_bytes=ram_needed_non_layer + remaining_layer_bytes,
            ssd_bytes=0,
            vram_budget_bytes=vram_budget,
            ram_budget_bytes=ram_budget,
            notes=tuple(notes),
        )

    if tier_mode == TierMode.HYBRID:
        required_ram = ram_needed_non_layer + remaining_layer_bytes
        raise ValueError(
            f"Remaining weights require {_format_gib(required_ram)} host RAM, "
            f"but only {_format_gib(ram_budget)} RAM budget is available for "
            "tier_mode='hybrid'. Use tier_mode='auto' or 'nvme'."
        )

    # Mode C: VRAM prefix + warm RAM middle + cold SSD tail.
    ssd_ring_bytes = (1 + prefetch_layers) * max_layer
    ram_for_layers = max(0, ram_budget - ram_needed_non_layer - ssd_ring_bytes)
    ram_used_layers = 0
    ssd_used_layers = 0
    for size in layer_bytes[k_vram:]:
        if ram_used_layers + size <= ram_for_layers:
            tiers.append(StorageTier.RAM)
            ram_used_layers += size
        else:
            tiers.append(StorageTier.SSD)
            ssd_used_layers += size

    if ssd_used_layers == 0 and tier_mode == TierMode.NVME:
        notes.append("no layers spilled to SSD; streaming ring fit all layers")

    return TierPlan(
        effective_mode=EffectiveTierMode.MODE_C,
        compute_device=effective_device,
        non_layer_tier=non_layer_tier,
        layer_tiers=tuple(tiers),
        vram_bytes=(
            (non_layer_bytes if non_layer_tier == StorageTier.VRAM else 0)
            + vram_used_layers
        ),
        ram_bytes=ram_needed_non_layer + ram_used_layers,
        ssd_bytes=ssd_used_layers,
        vram_budget_bytes=vram_budget,
        ram_budget_bytes=ram_budget,
        notes=tuple(notes),
    )


def _locate_layers(base_model: PreTrainedModel) -> ModuleList:
    try:
        return cast(ModuleList, base_model.model.language_model.layers)
    except Exception:
        return cast(ModuleList, base_model.model.layers)


def _resolve_target_dtype(
    dtype_str: str,
    config: Any,
    store: SafetensorsSsdStore,
) -> torch.dtype:
    if dtype_str != "auto":
        return cast(torch.dtype, getattr(torch, dtype_str))

    for attr in ("dtype", "torch_dtype"):
        value = getattr(config, attr, None)
        if isinstance(value, torch.dtype):
            return value
        if isinstance(value, str) and hasattr(torch, value):
            candidate = getattr(torch, value)
            if isinstance(candidate, torch.dtype):
                return candidate

    for loc in store.locations.values():
        if loc.dtype.is_floating_point:
            return loc.dtype

    return torch.bfloat16


def _set_module_tensor(binding: ParamBinding, tensor: Tensor) -> None:
    if binding.is_buffer:
        binding.module._buffers[binding.attr_name] = tensor
    else:
        binding.module._parameters[binding.attr_name] = Parameter(
            tensor, requires_grad=False
        )


def _move_tensors_to_device(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, Tensor):
        return obj if obj.device == device else obj.to(device, non_blocking=False)
    if isinstance(obj, tuple):
        return tuple(_move_tensors_to_device(item, device) for item in obj)
    if isinstance(obj, list):
        return [_move_tensors_to_device(item, device) for item in obj]
    if isinstance(obj, dict):
        return {k: _move_tensors_to_device(v, device) for k, v in obj.items()}
    return obj


def _collect_bindings(
    base_model: PreTrainedModel,
    layers: ModuleList,
    store: SafetensorsSsdStore,
) -> tuple[list[ParamBinding], list[list[ParamBinding]]]:
    layer_id_to_index: dict[int, int] = {}
    for idx, layer in enumerate(layers):
        for submodule in layer.modules():
            layer_id_to_index[id(submodule)] = idx

    non_layer: list[ParamBinding] = []
    per_layer: list[list[ParamBinding]] = [[] for _ in range(len(layers))]

    def record(full_name: str, tensor: Tensor, *, is_buffer: bool) -> None:
        if full_name not in store.locations:
            return
        if "." in full_name:
            parent_name, attr_name = full_name.rsplit(".", 1)
            parent = base_model.get_submodule(parent_name)
        else:
            attr_name = full_name
            parent = base_model
        loc = store.locations[full_name]
        binding = ParamBinding(
            module=parent,
            attr_name=attr_name,
            safetensors_key=full_name,
            shape=tuple(tensor.shape),
            dtype=loc.dtype,
            is_buffer=is_buffer,
        )
        layer_idx = layer_id_to_index.get(id(parent))
        if layer_idx is None:
            non_layer.append(binding)
        else:
            per_layer[layer_idx].append(binding)

    for name, param in base_model.named_parameters():
        record(name, param, is_buffer=False)
    for name, buf in base_model.named_buffers():
        if buf.is_meta:
            record(name, buf, is_buffer=True)

    return non_layer, per_layer


def _query_memory_budgets(compute_device: torch.device) -> tuple[int, int]:
    vram_free = 0
    if compute_device.type == "cuda" and torch.cuda.is_available():
        vram_free = int(torch.cuda.mem_get_info(compute_device)[0])
    ram_available = int(psutil.virtual_memory().available)
    return vram_free, ram_available


def _select_compute_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


class TieredModelManager:
    """Owns Safetensors SSD streaming, RAM pinning, lookahead hooks, and shard merge."""

    def __init__(
        self,
        *,
        base_model: PreTrainedModel,
        layers: ModuleList,
        store: SafetensorsSsdStore,
        plan: TierPlan,
        dtype: torch.dtype,
        non_layer_bindings: list[ParamBinding],
        layer_bindings: list[list[ParamBinding]],
        prefetch_layers: int,
    ) -> None:
        self.base_model = base_model
        self.layers = layers
        self.store = store
        self.plan = plan
        self.compute_device = plan.compute_device
        self.dtype = dtype
        self.prefetch_layers = prefetch_layers

        self._non_layer_bindings = non_layer_bindings
        self._layer_bindings = layer_bindings
        self._module_bindings: dict[
            int, dict[str, tuple[int | None, ParamBinding]]
        ] = {}
        self._meta_placeholders: dict[tuple[int, str], Tensor] = {}

        # Tier 2 (RAM) pinned CPU tensors keyed by layer_idx -> {safetensors_key: cpu_tensor}.
        self._ram_layers: dict[int, dict[str, Tensor]] = {}
        # Active transient layers materialized during a forward pass.
        self._active_layers: set[int] = set()
        # Prefetched GPU tensors keyed by layer_idx -> ({safetensors_key: gpu_tensor}, cuda_event | None).
        self._staged_gpu: dict[int, tuple[dict[str, Tensor], Any]] = {}
        # In-flight SSD -> CPU prefetch futures keyed by layer_idx.
        self._ssd_futures: dict[int, Future[dict[str, Tensor]]] = {}

        self._prefetch_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="heretic-ssd"
        )
        self._h2d_stream: Any = (
            torch.cuda.Stream(device=self.compute_device)
            if self.compute_device.type == "cuda"
            else None
        )
        self._hook_handles: list[RemovableHandle] = []

        self._build_lookup_tables()
        self._load_initial_tiers()
        self._register_hooks()

    @classmethod
    def load(
        cls,
        model_id_or_path: str,
        model_cls: type[AutoModelForImageTextToText | AutoModelForCausalLM],
        dtype_str: str,
        settings: Settings,
        *,
        trust_remote_code: bool | None,
        revision_kwargs: dict[str, Any],
    ) -> tuple[PreTrainedModel, TieredModelManager]:
        revision = revision_kwargs.get("revision")
        store = SafetensorsSsdStore.from_model(
            model_id_or_path,
            revision=revision,
            direct_io=settings.tier_direct_io,
        )
        try:
            config = AutoConfig.from_pretrained(
                model_id_or_path,
                trust_remote_code=trust_remote_code,
                **revision_kwargs,
            )
            generation_config = None
            with suppress(Exception):
                generation_config = GenerationConfig.from_pretrained(
                    model_id_or_path,
                    trust_remote_code=trust_remote_code,
                    **revision_kwargs,
                )

            target_dtype = _resolve_target_dtype(dtype_str, config, store)
            with init_empty_weights():
                base_model = model_cls.from_config(config, dtype=target_dtype)
            if generation_config is not None:
                base_model.generation_config = generation_config
            base_model.eval()

            layers = _locate_layers(base_model)
            non_layer_bindings, layer_bindings = _collect_bindings(
                base_model, layers, store
            )

            element_size = torch.empty((), dtype=target_dtype).element_size()
            non_layer_bytes = sum(
                math_numel(b.shape) * element_size for b in non_layer_bindings
            )
            layer_bytes = [
                sum(math_numel(b.shape) * element_size for b in bindings)
                for bindings in layer_bindings
            ]

            compute_device = _select_compute_device()
            vram_free, ram_available = _query_memory_budgets(compute_device)
            vram_override = (
                int(settings.tier_vram_budget_gb * _GiB)
                if settings.tier_vram_budget_gb is not None
                else None
            )
            ram_override = (
                int(settings.tier_ram_budget_gb * _GiB)
                if settings.tier_ram_budget_gb is not None
                else None
            )
            plan = plan_tiers(
                tier_mode=settings.tier_mode,
                non_layer_bytes=non_layer_bytes,
                layer_bytes=layer_bytes,
                compute_device=compute_device,
                vram_free_bytes=vram_free,
                ram_available_bytes=ram_available,
                vram_budget_override_bytes=vram_override,
                ram_budget_override_bytes=ram_override,
                vram_reserve_bytes=settings.tier_vram_reserve_mb * _MiB,
                ram_reserve_bytes=int(settings.tier_ram_reserve_gb * _GiB),
                prefetch_layers=settings.tier_prefetch_layers,
            )

            manager = cls(
                base_model=base_model,
                layers=layers,
                store=store,
                plan=plan,
                dtype=target_dtype,
                non_layer_bindings=non_layer_bindings,
                layer_bindings=layer_bindings,
                prefetch_layers=settings.tier_prefetch_layers,
            )
            return base_model, manager
        except Exception:
            store.close()
            raise

    def _build_lookup_tables(self) -> None:
        for b in self._non_layer_bindings:
            self._module_bindings.setdefault(id(b.module), {})[b.attr_name] = (None, b)

        for layer_idx, bindings in enumerate(self._layer_bindings):
            for b in bindings:
                self._module_bindings.setdefault(id(b.module), {})[b.attr_name] = (
                    layer_idx,
                    b,
                )
                if self.plan.layer_tiers[layer_idx] != StorageTier.VRAM:
                    placeholder = torch.empty(b.shape, dtype=self.dtype, device="meta")
                    if b.is_buffer:
                        self._meta_placeholders[(layer_idx, b.safetensors_key)] = (
                            placeholder
                        )
                    else:
                        self._meta_placeholders[(layer_idx, b.safetensors_key)] = (
                            Parameter(placeholder, requires_grad=False)
                        )

    def _load_layer_to_cpu(
        self, layer_idx: int, *, pin_memory: bool
    ) -> dict[str, Tensor]:
        tensors: dict[str, Tensor] = {}
        for b in self._layer_bindings[layer_idx]:
            tensors[b.safetensors_key] = self.store.read_tensor(
                b.safetensors_key,
                target_dtype=self.dtype,
                pin_memory=pin_memory,
            )
        return tensors

    def _load_initial_tiers(self) -> None:
        non_layer_device = (
            self.compute_device
            if self.plan.non_layer_tier == StorageTier.VRAM
            else torch.device("cpu")
        )
        for b in self._non_layer_bindings:
            t = self.store.read_tensor(b.safetensors_key, target_dtype=self.dtype)
            _set_module_tensor(b, t.to(non_layer_device))

        # Tie weights (e.g. lm_head.weight <-> embed_tokens.weight) after loading.
        self.base_model.tie_weights()

        # Move any remaining non-layer non-meta buffers (e.g. rotary_emb.inv_freq).
        layer_module_ids = {id(sub) for layer in self.layers for sub in layer.modules()}
        for name, buf in self.base_model.named_buffers():
            if buf.is_meta:
                continue
            parent_name, attr_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = (
                self.base_model.get_submodule(parent_name)
                if parent_name
                else self.base_model
            )
            if id(parent) not in layer_module_ids and buf.device != non_layer_device:
                parent._buffers[attr_name] = buf.to(non_layer_device)

        pin_cpu = self.compute_device.type == "cuda"
        for layer_idx, tier in enumerate(self.plan.layer_tiers):
            if tier == StorageTier.VRAM:
                for b in self._layer_bindings[layer_idx]:
                    t = self.store.read_tensor(
                        b.safetensors_key, target_dtype=self.dtype
                    )
                    _set_module_tensor(b, t.to(self.compute_device))
            elif tier == StorageTier.RAM:
                self._ram_layers[layer_idx] = self._load_layer_to_cpu(
                    layer_idx, pin_memory=pin_cpu
                )
                for b in self._layer_bindings[layer_idx]:
                    self._restore_placeholder(layer_idx, b)
            else:
                for b in self._layer_bindings[layer_idx]:
                    self._restore_placeholder(layer_idx, b)

            # Move any non-meta buffers inside this layer onto compute_device.
            for sub_name, buf in self.layers[layer_idx].named_buffers():
                if buf.is_meta or buf.device == self.compute_device:
                    continue
                parent_name, attr_name = (
                    sub_name.rsplit(".", 1) if "." in sub_name else ("", sub_name)
                )
                parent = (
                    self.layers[layer_idx].get_submodule(parent_name)
                    if parent_name
                    else self.layers[layer_idx]
                )
                parent._buffers[attr_name] = buf.to(self.compute_device)

    def _restore_placeholder(self, layer_idx: int, binding: ParamBinding) -> None:
        placeholder = self._meta_placeholders[(layer_idx, binding.safetensors_key)]
        if binding.is_buffer:
            binding.module._buffers[binding.attr_name] = placeholder
        else:
            binding.module._parameters[binding.attr_name] = cast(Parameter, placeholder)

    def _stage_cpu_dict_to_device(
        self, layer_idx: int, cpu_tensors: dict[str, Tensor]
    ) -> tuple[dict[str, Tensor], Any]:
        if self.compute_device.type != "cuda" or self._h2d_stream is None:
            return (
                {k: t.to(self.compute_device) for k, t in cpu_tensors.items()},
                None,
            )

        staged: dict[str, Tensor] = {}
        with torch.cuda.stream(self._h2d_stream):
            for key, cpu_tensor in cpu_tensors.items():
                staged[key] = cpu_tensor.to(self.compute_device, non_blocking=True)
            event = torch.cuda.Event()
            event.record(self._h2d_stream)
        return staged, event

    def _schedule_prefetch(self, current_layer_idx: int) -> None:
        if self.prefetch_layers <= 0:
            return
        n_layers = len(self.layers)
        end_idx = min(n_layers, current_layer_idx + 1 + self.prefetch_layers)
        pin_cpu = self.compute_device.type == "cuda"

        for next_idx in range(current_layer_idx + 1, end_idx):
            tier = self.plan.layer_tiers[next_idx]
            if tier == StorageTier.VRAM or next_idx in self._staged_gpu:
                continue
            if tier == StorageTier.RAM:
                self._staged_gpu[next_idx] = self._stage_cpu_dict_to_device(
                    next_idx, self._ram_layers[next_idx]
                )
            elif tier == StorageTier.SSD:
                if next_idx not in self._ssd_futures:
                    self._ssd_futures[next_idx] = self._prefetch_pool.submit(
                        self._load_layer_to_cpu,
                        next_idx,
                        pin_memory=pin_cpu,
                    )
                elif self._ssd_futures[next_idx].done():
                    cpu_tensors = self._ssd_futures.pop(next_idx).result()
                    self._staged_gpu[next_idx] = self._stage_cpu_dict_to_device(
                        next_idx, cpu_tensors
                    )

    def _materialize_layer(self, layer_idx: int) -> None:
        tier = self.plan.layer_tiers[layer_idx]
        if tier == StorageTier.VRAM:
            return

        if layer_idx in self._staged_gpu:
            tensors, event = self._staged_gpu.pop(layer_idx)
            if event is not None:
                torch.cuda.current_stream(self.compute_device).wait_event(event)
        elif tier == StorageTier.RAM:
            tensors = {
                k: t.to(self.compute_device, non_blocking=False)
                for k, t in self._ram_layers[layer_idx].items()
            }
        else:
            future = self._ssd_futures.pop(layer_idx, None)
            if future is not None:
                cpu_tensors = future.result()
            else:
                cpu_tensors = self._load_layer_to_cpu(
                    layer_idx, pin_memory=(self.compute_device.type == "cuda")
                )
            tensors = {
                k: t.to(self.compute_device, non_blocking=False)
                for k, t in cpu_tensors.items()
            }

        cur_stream = (
            torch.cuda.current_stream(self.compute_device)
            if self.compute_device.type == "cuda"
            else None
        )
        for b in self._layer_bindings[layer_idx]:
            t = tensors[b.safetensors_key]
            if cur_stream is not None:
                t.record_stream(cur_stream)
            _set_module_tensor(b, t)
        self._active_layers.add(layer_idx)

    def _release_layer(self, layer_idx: int) -> None:
        if self.plan.layer_tiers[layer_idx] == StorageTier.VRAM:
            return
        for b in self._layer_bindings[layer_idx]:
            self._restore_placeholder(layer_idx, b)
        self._active_layers.discard(layer_idx)

    def _register_hooks(self) -> None:
        need_cpu_gpu_bridge = (
            self.plan.non_layer_tier == StorageTier.RAM
            and self.compute_device.type != "cpu"
        )
        last_layer_idx = len(self.layers) - 1

        for layer_idx, layer in enumerate(self.layers):

            def make_pre_hook(idx: int):
                def pre_hook(
                    _module: Module,
                    args: tuple[Any, ...],
                    kwargs: dict[str, Any],
                ) -> tuple[tuple[Any, ...], dict[str, Any]]:
                    self._materialize_layer(idx)
                    self._schedule_prefetch(idx)
                    if need_cpu_gpu_bridge:
                        args = _move_tensors_to_device(args, self.compute_device)
                        kwargs = _move_tensors_to_device(kwargs, self.compute_device)
                    return args, kwargs

                return pre_hook

            def make_post_hook(idx: int):
                def post_hook(
                    _module: Module,
                    _args: tuple[Any, ...],
                    output: Any,
                ) -> Any:
                    self._release_layer(idx)
                    if need_cpu_gpu_bridge and idx == last_layer_idx:
                        return _move_tensors_to_device(output, torch.device("cpu"))
                    return output

                return post_hook

            self._hook_handles.append(
                layer.register_forward_pre_hook(
                    make_pre_hook(layer_idx), with_kwargs=True
                )
            )
            self._hook_handles.append(
                layer.register_forward_hook(make_post_hook(layer_idx))
            )

    def activate_layer_for_modification(self, layer_index: int) -> None:
        """Materialize one transient layer for direct modifier access, releasing others."""
        for idx in list(self._active_layers):
            if idx != layer_index:
                self._release_layer(idx)
        if (
            layer_index not in self._active_layers
            and self.plan.layer_tiers[layer_index] != StorageTier.VRAM
        ):
            self._materialize_layer(layer_index)

    def cleanup_transient(self) -> None:
        """Restore all transient layers to meta placeholders and drain prefetches."""
        for future in list(self._ssd_futures.values()):
            future.cancel()
        self._ssd_futures.clear()
        self._staged_gpu.clear()
        for layer_idx in list(self._active_layers):
            self._release_layer(layer_idx)

    def materialize_lora_adapters(self, peft_model: PeftModel) -> None:
        """Ensure all LoRA A/B weights live on compute_device with non-meta storage."""
        for name, module in peft_model.named_modules():
            if ("lora_A" in name or "lora_B" in name) and hasattr(module, "weight"):
                weight = cast(Tensor, module.weight)
                if weight.is_meta or weight.device != self.compute_device:
                    module._parameters["weight"] = Parameter(
                        torch.zeros(
                            weight.shape,
                            dtype=weight.dtype,
                            device=self.compute_device,
                        ),
                        requires_grad=weight.requires_grad,
                    )

    def read_base_weight(
        self,
        module: Module,
        device: torch.device | None = None,
    ) -> Tensor:
        base_layer = getattr(module, "base_layer", module)
        weight = cast(Tensor, base_layer.weight)
        target_device = device if device is not None else self.compute_device
        if not weight.is_meta:
            return (
                weight if weight.device == target_device else weight.to(target_device)
            )

        entry = self._module_bindings.get(id(base_layer), {}).get("weight")
        if entry is None:
            raise KeyError(
                f"Cannot materialize meta weight for untracked module: {base_layer}"
            )
        layer_idx, binding = entry
        if layer_idx is not None and layer_idx in self._ram_layers:
            cpu_tensor = self._ram_layers[layer_idx][binding.safetensors_key]
            return cpu_tensor.to(target_device)
        return self.store.read_tensor(
            binding.safetensors_key, target_dtype=self.dtype
        ).to(target_device)

    def read_base_bias(
        self,
        module: Module,
        device: torch.device | None = None,
    ) -> Tensor | None:
        base_layer = getattr(module, "base_layer", module)
        bias = getattr(base_layer, "bias", None)
        if bias is None:
            return None
        target_device = device if device is not None else self.compute_device
        if not bias.is_meta:
            return bias if bias.device == target_device else bias.to(target_device)

        entry = self._module_bindings.get(id(base_layer), {}).get("bias")
        if entry is None:
            raise KeyError(
                f"Cannot materialize meta bias for untracked module: {base_layer}"
            )
        layer_idx, binding = entry
        if layer_idx is not None and layer_idx in self._ram_layers:
            cpu_tensor = self._ram_layers[layer_idx][binding.safetensors_key]
            return cpu_tensor.to(target_device)
        return self.store.read_tensor(
            binding.safetensors_key, target_dtype=self.dtype
        ).to(target_device)

    def save_merged_safetensors(
        self,
        peft_model: PeftModel,
        save_directory: str | Path,
    ) -> None:
        """Merge active LoRA deltas into Safetensors shards one shard at a time."""
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)

        lora_deltas: dict[str, tuple[Tensor, Tensor, float]] = {}
        for module in peft_model.modules():
            base_layer = getattr(module, "base_layer", None)
            lora_a_dict = getattr(module, "lora_A", None)
            lora_b_dict = getattr(module, "lora_B", None)
            scaling_dict = getattr(module, "scaling", None)
            if (
                base_layer is None
                or not lora_a_dict
                or not lora_b_dict
                or "default" not in lora_a_dict
                or "default" not in lora_b_dict
            ):
                continue
            entry = self._module_bindings.get(id(base_layer), {}).get("weight")
            if entry is None:
                continue
            _, binding = entry
            lora_a = cast(Tensor, lora_a_dict["default"].weight).detach()
            lora_b = cast(Tensor, lora_b_dict["default"].weight).detach()
            scale = (
                float(scaling_dict["default"])
                if scaling_dict and "default" in scaling_dict
                else 1.0
            )
            if scale == 0.0 or not torch.any(lora_b != 0):
                continue
            lora_deltas[binding.safetensors_key] = (
                lora_a.float().cpu(),
                lora_b.float().cpu(),
                scale,
            )

        weight_map: dict[str, str] = {}
        total_size = 0
        for shard_path in self.store.shard_files:
            shard_tensors: dict[str, Tensor] = {}
            for key in self.store.shard_keys[shard_path]:
                tensor = self.store.read_tensor(key)
                if key in lora_deltas:
                    lora_a, lora_b, scale = lora_deltas[key]
                    merged = tensor.float() + scale * (lora_b @ lora_a)
                    tensor = merged.to(tensor.dtype)
                shard_tensors[key] = tensor.contiguous()
                weight_map[key] = shard_path.name
                total_size += tensor.numel() * tensor.element_size()
            save_safetensors(
                shard_tensors,
                str(save_path / shard_path.name),
                metadata={"format": "pt"},
            )
            del shard_tensors

        if self.store.index_path is not None:
            (save_path / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": total_size},
                        "weight_map": weight_map,
                    },
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )

        self.base_model.config.save_pretrained(save_path)
        generation_config = getattr(self.base_model, "generation_config", None)
        if generation_config is not None:
            generation_config.save_pretrained(save_path)

    def close(self) -> None:
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
        self.cleanup_transient()
        self._prefetch_pool.shutdown(wait=True, cancel_futures=True)
        self._ram_layers.clear()
        self.store.close()


def math_numel(shape: tuple[int, ...]) -> int:
    total = 1
    for dim in shape:
        total *= dim
    return total
