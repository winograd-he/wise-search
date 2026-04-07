#!/home/jyh/project/wise-iccad/.venv/bin/python3
# run  := python3 example.py
# dir  := .
# kid  :=

import importlib.util
import importlib.machinery
import sys
from pathlib import Path


def _find_local_library():
    build_dir = Path(__file__).resolve().parent / "target" / "release"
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


def _load_bindings():
    lib_path = _find_local_library()
    if lib_path is not None:
        spec = importlib.util.spec_from_file_location("toeplitz_num_diags_rs", lib_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load Python extension from {lib_path}")

        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    try:
        import toeplitz_num_diags_rs as bindings
        return bindings
    except ImportError:
        raise RuntimeError(
            "Rust extension module is not installed, and the local build artifact "
            "was not found under target/release.\n"
            "Run `maturin develop --release` or `cargo build --release` first."
        ) from None


def _resolve_num_diags_batch(bindings):
    func = getattr(bindings, "num_diags_batch", None)
    if func is not None:
        return func

    if hasattr(bindings, "toeplitz_num_diags_batch"):
        raise RuntimeError(
            "Loaded a stale extension module that still exports "
            "`toeplitz_num_diags_batch`.\n"
            "Rebuild or reinstall the current Rust crate so Python sees "
            "`num_diags_batch`."
        )

    raise RuntimeError("Could not find `num_diags_batch` in the loaded extension module.")


_bindings = _load_bindings()
Layout = _bindings.Layout
num_diags_batch = _resolve_num_diags_batch(_bindings)

jobs = [
    (
        Layout(64, 64, 64, tilesize=(1, 1), gap=(1, 1)),
        Layout(64, 64, 64, tilesize=(1, 1), gap=(1, 1)),
        "toeplitz",
        (3, 3),
        1,
    ),
    (
        Layout(64, 64, 64, tilesize=(2, 2), gap=(1, 1)),
        Layout(64, 64, 64, tilesize=(2, 2), gap=(1, 1)),
        "winograd2233",
        (3, 3),
        1,
    ),
    (
        Layout(64, 64, 64, tilesize=(4, 4), gap=(1, 1)),
        Layout(64, 64, 64, tilesize=(4, 4), gap=(1, 1)),
        "winograd4433",
        (3, 3),
        1,
    ),
    (
        Layout(64, 64, 64, tilesize=(2, 2), gap=(1, 1)),
        Layout(64, 64, 64, tilesize=(2, 2), gap=(1, 1)),
        "winograd2255",
        (5, 5),
        1,
    ),
    (
        Layout(128, 1, 1),
        Layout(256, 1, 1),
        "fc",
        (1, 1),
        1,
    ),
]

print(num_diags_batch(jobs, 1 << 15, 16))
