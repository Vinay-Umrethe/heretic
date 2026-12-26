# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import importlib
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

MLX_VALID_DTYPES = ("float16", "bfloat16", "float32")
MLX_VALID_Q_MODES = ("affine", "mxfp4", "nvfp4", "mxfp8")


class MlxConversionError(RuntimeError):
    pass


class MlxNotInstalledError(MlxConversionError):
    pass


def _mlx_install_hint() -> str:
    if sys.platform == "darwin":
        return "pip install mlx-lm"
    if sys.platform.startswith("linux"):
        return 'pip install "mlx[cpu]" mlx-lm (or pip install "mlx[cuda12]" mlx-lm for NVIDIA CUDA)'
    return "pip install mlx-lm"


def _import_mlx_convert() -> Callable[..., Any]:
    try:
        importlib.import_module("mlx.core")
        mlx_lm = importlib.import_module("mlx_lm")
        convert = getattr(mlx_lm, "convert", None)
        if convert is None:
            raise ImportError("mlx_lm.convert is not available")
    except ImportError as error:
        raise MlxNotInstalledError(
            "MLX conversion requires the optional packages `mlx` and `mlx-lm`. "
            f"Install them with: {_mlx_install_hint()}"
        ) from error

    return convert


def validate_mlx_conversion_ready(
    mlx_path: str | Path,
    *,
    dtype: str | None = None,
    q_mode: str = "affine",
) -> Path:
    if str(mlx_path).strip() == "":
        raise MlxConversionError("Output path must not be empty.")

    output_path = Path(mlx_path)
    if output_path.exists():
        raise MlxConversionError(
            f"Output path already exists: {output_path}. "
            "Please choose a new directory or remove it first."
        )

    if dtype is not None and dtype not in MLX_VALID_DTYPES:
        valid_dtypes = ", ".join(MLX_VALID_DTYPES)
        raise MlxConversionError(
            f"Invalid MLX dtype: {dtype!r}. Must be one of: {valid_dtypes}."
        )

    if q_mode not in MLX_VALID_Q_MODES:
        valid_q_modes = ", ".join(MLX_VALID_Q_MODES)
        raise MlxConversionError(
            f"Invalid MLX quantization mode: {q_mode!r}. Must be one of: {valid_q_modes}."
        )

    _import_mlx_convert()
    return output_path


def convert_to_mlx(
    hf_path: str,
    mlx_path: str | Path,
    *,
    quantize: bool = False,
    q_bits: int | None = None,
    q_group_size: int | None = None,
    q_mode: str = "affine",
    dtype: str | None = None,
    revision: str | None = None,
    trust_remote_code: bool = False,
) -> Path:
    if not hf_path.strip():
        raise MlxConversionError("Source model must not be empty.")

    output_path = validate_mlx_conversion_ready(
        mlx_path,
        dtype=dtype,
        q_mode=q_mode,
    )
    mlx_convert = _import_mlx_convert()

    try:
        mlx_convert(
            hf_path=hf_path,
            mlx_path=str(output_path),
            quantize=quantize,
            q_group_size=q_group_size,
            q_bits=q_bits,
            q_mode=q_mode,
            dtype=dtype,
            revision=revision,
            trust_remote_code=trust_remote_code,
        )
    except ValueError as error:
        raise MlxConversionError(str(error)) from error

    return output_path
