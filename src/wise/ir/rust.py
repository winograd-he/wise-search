from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import importlib
import importlib.machinery
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable, Sequence

import numpy as np

from wise.errors import WiseError

from .layout import Layout


class RustBindingError(WiseError):
    pass


class DiagMethod(str, Enum):
    TOEPLITZ = "toeplitz"
    WINOGRAD2233 = "winograd2233"
    WINOGRAD4433 = "winograd4433"
    WINOGRAD2255 = "winograd2255"
    AVGPOOL = "avgpool"
    AVGPOOLADD = "avgpooladd"
    FC = "fc"

    @classmethod
    def from_value(cls, value: DiagMethod | str) -> DiagMethod:
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except ValueError as exc:
            valid = ", ".join(member.value for member in cls)
            raise ValueError(f"Unknown diagonal-count method {value!r}; expected one of: {valid}") from exc


def _normalize_pair(
    value: int | Sequence[int],
    *,
    name: str,
    allow_scalar: bool,
) -> tuple[int, int]:
    if isinstance(value, int):
        if not allow_scalar:
            raise TypeError(f"{name} must be a length-2 sequence")
        pair = (value, value)
    else:
        pair = tuple(value)
        if len(pair) != 2:
            raise ValueError(f"{name} must have length 2, got {len(pair)}")
        if not all(isinstance(x, int) for x in pair):
            raise TypeError(f"{name} must contain integers")

    if pair[0] <= 0 or pair[1] <= 0:
        raise ValueError(f"{name} values must be > 0")
    return pair


def _normalize_stride(value: int | Sequence[int]) -> int:
    stride_h, stride_w = _normalize_pair(value, name="stride", allow_scalar=True)
    if stride_h != stride_w:
        raise ValueError(
            "Rust num_diags bindings currently support only symmetric stride; "
            f"got stride=({stride_h}, {stride_w})"
        )
    return stride_h


def _normalize_nonnegative_pair(
    value: int | Sequence[int],
    *,
    name: str,
    allow_scalar: bool,
) -> tuple[int, int]:
    if isinstance(value, int):
        if not allow_scalar:
            raise TypeError(f"{name} must be a length-2 sequence")
        pair = (value, value)
    else:
        pair = tuple(value)
        if len(pair) != 2:
            raise ValueError(f"{name} must have length 2, got {len(pair)}")
        if not all(isinstance(x, int) for x in pair):
            raise TypeError(f"{name} must contain integers")

    if pair[0] < 0 or pair[1] < 0:
        raise ValueError(f"{name} values must be >= 0")
    return pair


@dataclass(slots=True)
class NumDiagsJob:
    in_layout: Layout
    out_layout: Layout
    method: DiagMethod | str
    kernel_size: int | Sequence[int]
    stride: int | Sequence[int] = 1
    padding: int | Sequence[int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.in_layout, Layout):
            raise TypeError(f"in_layout must be wise.ir.Layout, got {type(self.in_layout)!r}")
        if not isinstance(self.out_layout, Layout):
            raise TypeError(f"out_layout must be wise.ir.Layout, got {type(self.out_layout)!r}")

        self.method = DiagMethod.from_value(self.method)
        self.kernel_size = _normalize_pair(self.kernel_size, name="kernel_size", allow_scalar=True)
        self.stride = _normalize_stride(self.stride)
        if self.padding is not None:
            self.padding = _normalize_nonnegative_pair(self.padding, name="padding", allow_scalar=True)

    @property
    def r(self) -> int:
        return self.kernel_size[0]

    @property
    def s(self) -> int:
        return self.kernel_size[1]

    def to_binding_job(self, bindings: ModuleType) -> tuple[object, object, str, tuple[int, int], int]:
        return (
            _to_binding_layout(self.in_layout, bindings),
            _to_binding_layout(self.out_layout, bindings),
            self.method.value,
            self.kernel_size,
            self.stride,
            self.padding,
        )


LegacyJob = tuple[Layout, Layout, DiagMethod | str, int | Sequence[int], int | Sequence[int]]
LegacyJobWithPadding = tuple[
    Layout,
    Layout,
    DiagMethod | str,
    int | Sequence[int],
    int | Sequence[int],
    int | Sequence[int] | None,
]
JobLike = NumDiagsJob | LegacyJob | LegacyJobWithPadding


def _coerce_job(job: JobLike | LegacyJobWithPadding) -> NumDiagsJob:
    if isinstance(job, NumDiagsJob):
        return job

    if not isinstance(job, tuple) or len(job) not in {5, 6}:
        raise TypeError(
            "Each job must be a NumDiagsJob or a 5/6-tuple of "
            "(in_layout, out_layout, method, kernel_size, stride[, padding])"
        )

    if len(job) == 5:
        in_layout, out_layout, method, kernel_size, stride = job
        padding = None
    else:
        in_layout, out_layout, method, kernel_size, stride, padding = job
    return NumDiagsJob(
        in_layout=in_layout,
        out_layout=out_layout,
        method=method,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
    )


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _find_local_library() -> Path | None:
    override = os.environ.get("WISE_IR_RS_LIBRARY")
    if override:
        path = Path(override).expanduser().resolve()
        if not path.exists():
            raise RustBindingError(f"WISE_IR_RS_LIBRARY points to a missing file: {path}")
        return path

    build_dir = _project_root() / "ir-rs" / "target" / "release"
    stem = "toeplitz_num_diags_rs"

    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        for filename in (f"{stem}{suffix}", f"lib{stem}{suffix}"):
            candidate = build_dir / filename
            if candidate.exists():
                return candidate

    for pattern in (
        f"{stem}*.so",
        f"lib{stem}*.so",
        f"{stem}*.pyd",
        f"lib{stem}*.pyd",
        f"{stem}*.dll",
        f"lib{stem}*.dll",
        f"{stem}*.dylib",
        f"lib{stem}*.dylib",
    ):
        matches = sorted(build_dir.glob(pattern))
        if matches:
            return matches[0]

    return None


def _load_module_from_path(path: Path) -> ModuleType:
    module_name = "toeplitz_num_diags_rs"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RustBindingError(f"Failed to load Rust extension module from {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _validate_bindings(module: ModuleType) -> ModuleType:
    if not hasattr(module, "Layout"):
        raise RustBindingError("Loaded Rust extension is missing `Layout`")

    if hasattr(module, "num_diags_batch"):
        return module

    if hasattr(module, "toeplitz_num_diags_batch"):
        raise RustBindingError(
            "Loaded a stale Rust extension that still exports `toeplitz_num_diags_batch`.\n"
            "Rebuild the crate in /home/jyh/project/wise-iccad/ir-rs and reinstall it, or use "
            "`cargo build --release` so the local artifact is updated."
        )

    raise RustBindingError("Loaded Rust extension is missing `num_diags_batch`")


@lru_cache(maxsize=1)
def _bindings() -> ModuleType:
    local_library = _find_local_library()
    if local_library is not None:
        return _validate_bindings(_load_module_from_path(local_library))

    try:
        module = importlib.import_module("toeplitz_num_diags_rs")
    except ImportError as exc:
        raise RustBindingError(
            "Could not import the Rust num_diags bindings.\n"
            "Build them with `cargo build --release` in /home/jyh/project/wise-iccad/ir-rs, "
            "or install them into your Python environment with `maturin develop --release`."
        ) from exc

    return _validate_bindings(module)


def rust_bindings_available() -> bool:
    try:
        _bindings()
    except RustBindingError:
        return False
    return True


def _to_binding_layout(layout: Layout, bindings: ModuleType) -> object:
    return bindings.Layout(
        layout.C,
        layout.H,
        layout.W,
        c_real=layout.C_real,
        h_real=layout.H_real,
        w_real=layout.W_real,
        batchsize=layout.batchsize,
        tilesize=layout.tilesize,
        gap=layout.gap,
    )


def num_diags_batch(
    jobs: Iterable[JobLike],
    n_slots: int,
    num_workers: int | None = None,
) -> list[int]:
    bindings = _bindings()
    normalized_jobs = [_coerce_job(job) for job in jobs]
    if not normalized_jobs:
        return []

    resolved_num_workers = os.cpu_count() or 1 if num_workers is None else num_workers
    if resolved_num_workers <= 0:
        raise ValueError(f"num_workers must be > 0, got {resolved_num_workers}")

    binding_jobs = [job.to_binding_job(bindings) for job in normalized_jobs]
    return list(bindings.num_diags_batch(binding_jobs, n_slots, resolved_num_workers))


def num_diags(
    in_layout: Layout,
    out_layout: Layout,
    method: DiagMethod | str,
    kernel_size: int | Sequence[int],
    *,
    stride: int | Sequence[int] = 1,
    padding: int | Sequence[int] | None = None,
    n_slots: int,
    num_workers: int | None = None,
) -> int:
    job = NumDiagsJob(
        in_layout=in_layout,
        out_layout=out_layout,
        method=method,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
    )
    return num_diags_batch([job], n_slots=n_slots, num_workers=num_workers)[0]


def toeplitz_diagonalize(
    in_layout: Layout,
    out_layout: Layout,
    r: int,
    s: int,
    stride: int | Sequence[int],
    kernel: Any,
    *,
    n_slots: int | None = None,
) -> dict[str, Any]:
    if not isinstance(in_layout, Layout):
        raise TypeError(f"in_layout must be wise.ir.Layout, got {type(in_layout)!r}")
    if not isinstance(out_layout, Layout):
        raise TypeError(f"out_layout must be wise.ir.Layout, got {type(out_layout)!r}")

    r, s = _normalize_pair((r, s), name="kernel_size", allow_scalar=False)
    stride_value = _normalize_stride(stride)
    if n_slots is not None and n_slots <= 0:
        raise ValueError(f"n_slots must be > 0, got {n_slots}")

    kernel_array = np.asarray(kernel, dtype=np.float64)
    if kernel_array.ndim != 4:
        raise ValueError(f"kernel must be rank-4, got shape {kernel_array.shape}")
    if kernel_array.shape != (out_layout.C_real, in_layout.C_real, r, s):
        raise ValueError(
            "kernel shape mismatch: expected "
            f"({out_layout.C_real}, {in_layout.C_real}, {r}, {s}), "
            f"got {kernel_array.shape}"
        )

    bindings = _bindings()
    if not hasattr(bindings, "toeplitz_diagonalize"):
        raise RustBindingError(
            "Loaded Rust extension is missing `toeplitz_diagonalize`.\n"
            "Rebuild the crate in /home/jyh/project/wise-iccad/ir-rs and reinstall it, or use "
            "`cargo build --release` so the local artifact is updated."
        )

    return dict(
        bindings.toeplitz_diagonalize(
            _to_binding_layout(in_layout, bindings),
            _to_binding_layout(out_layout, bindings),
            r,
            s,
            stride_value,
            kernel_array.tolist(),
            n_slots,
        )
    )


def winograd2233_diagonalize(
    in_layout: Layout,
    out_layout: Layout,
    r: int,
    s: int,
    stride: int | Sequence[int],
    kernel: Any,
    *,
    n_slots: int | None = None,
) -> dict[str, Any]:
    if not isinstance(in_layout, Layout):
        raise TypeError(f"in_layout must be wise.ir.Layout, got {type(in_layout)!r}")
    if not isinstance(out_layout, Layout):
        raise TypeError(f"out_layout must be wise.ir.Layout, got {type(out_layout)!r}")

    r, s = _normalize_pair((r, s), name="kernel_size", allow_scalar=False)
    stride_value = _normalize_stride(stride)
    if n_slots is not None and n_slots <= 0:
        raise ValueError(f"n_slots must be > 0, got {n_slots}")

    kernel_array = np.asarray(kernel, dtype=np.float64)
    if kernel_array.ndim != 4:
        raise ValueError(f"kernel must be rank-4, got shape {kernel_array.shape}")
    if kernel_array.shape != (out_layout.C_real, in_layout.C_real, r, s):
        raise ValueError(
            "kernel shape mismatch: expected "
            f"({out_layout.C_real}, {in_layout.C_real}, {r}, {s}), "
            f"got {kernel_array.shape}"
        )

    bindings = _bindings()
    if not hasattr(bindings, "winograd2233_diagonalize"):
        raise RustBindingError(
            "Loaded Rust extension is missing `winograd2233_diagonalize`.\n"
            "Rebuild the crate in /home/jyh/project/wise-iccad/ir-rs and reinstall it, or use "
            "`cargo build --release` so the local artifact is updated."
        )

    return dict(
        bindings.winograd2233_diagonalize(
            _to_binding_layout(in_layout, bindings),
            _to_binding_layout(out_layout, bindings),
            r,
            s,
            stride_value,
            kernel_array.tolist(),
            n_slots,
        )
    )


def avgpool_diagonalize(
    in_layout: Layout,
    out_layout: Layout,
    r: int,
    s: int,
    stride: int | Sequence[int],
    *,
    padding: int | Sequence[int] | None = None,
    n_slots: int | None = None,
) -> dict[str, Any]:
    if not isinstance(in_layout, Layout):
        raise TypeError(f"in_layout must be wise.ir.Layout, got {type(in_layout)!r}")
    if not isinstance(out_layout, Layout):
        raise TypeError(f"out_layout must be wise.ir.Layout, got {type(out_layout)!r}")

    r, s = _normalize_pair((r, s), name="kernel_size", allow_scalar=False)
    stride_value = _normalize_stride(stride)
    padding_value = None if padding is None else _normalize_nonnegative_pair(padding, name="padding", allow_scalar=True)
    if n_slots is not None and n_slots <= 0:
        raise ValueError(f"n_slots must be > 0, got {n_slots}")

    bindings = _bindings()
    if not hasattr(bindings, "avgpool_diagonalize"):
        raise RustBindingError(
            "Loaded Rust extension is missing `avgpool_diagonalize`.\n"
            "Rebuild the crate in /home/jyh/project/wise-iccad/ir-rs and reinstall it, or use "
            "`cargo build --release` so the local artifact is updated."
        )

    return dict(
        bindings.avgpool_diagonalize(
            _to_binding_layout(in_layout, bindings),
            _to_binding_layout(out_layout, bindings),
            r,
            s,
            stride_value,
            padding_value,
            n_slots,
        )
    )


def fc_diagonalize(
    in_layout: Layout,
    out_layout: Layout,
    weight: Any,
    *,
    n_slots: int | None = None,
) -> dict[str, Any]:
    if not isinstance(in_layout, Layout):
        raise TypeError(f"in_layout must be wise.ir.Layout, got {type(in_layout)!r}")
    if not isinstance(out_layout, Layout):
        raise TypeError(f"out_layout must be wise.ir.Layout, got {type(out_layout)!r}")
    if n_slots is not None and n_slots <= 0:
        raise ValueError(f"n_slots must be > 0, got {n_slots}")

    weight_array = np.asarray(weight, dtype=np.float64)
    if weight_array.ndim != 2:
        raise ValueError(f"weight must be rank-2, got shape {weight_array.shape}")

    expected_shape = (
        out_layout.C_real * out_layout.H_real * out_layout.W_real,
        in_layout.C_real * in_layout.H_real * in_layout.W_real,
    )
    if weight_array.shape != expected_shape:
        raise ValueError(
            "weight shape mismatch: expected "
            f"{expected_shape}, got {weight_array.shape}"
        )

    bindings = _bindings()
    if not hasattr(bindings, "fc_diagonalize"):
        raise RustBindingError(
            "Loaded Rust extension is missing `fc_diagonalize`.\n"
            "Rebuild the crate in /home/jyh/project/wise-iccad/ir-rs and reinstall it, or use "
            "`cargo build --release` so the local artifact is updated."
        )

    return dict(
        bindings.fc_diagonalize(
            _to_binding_layout(in_layout, bindings),
            _to_binding_layout(out_layout, bindings),
            weight_array.tolist(),
            n_slots,
        )
    )
