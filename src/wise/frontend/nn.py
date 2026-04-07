#!/home/jyh/project/wise-iccad/.venv/bin/python3
# run  := python3 main.py
# dir  := /home/jyh/project/wise-iccad
# kid  :=

from __future__ import annotations

from copy import deepcopy
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from collections import defaultdict
from typing import Any, Callable, List, Mapping, Sequence
import json
import os
import pickle
import queue
import sqlite3
import sys
import time
from pathlib import Path
import math
from queue import Queue
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from wise.ir import (
    DiagMethod,
    Layout,
    NumDiagsJob,
    avgpool_diagonalize,
    enumerate_layouts,
    fc_diagonalize,
    num_diags_batch,
    toeplitz_diagonalize,
    winograd2233_diagonalize,
)

from ..backends.factory import build_backend_runner
from ..config import Backend, CompileConfig, get_range_normalization_config
from ..cost_model import BoundNodeQuery, CostBenchmark, CostEvent, NodeCostModel
from ..dtypes import parse_torch_dtype
from ..he_config import load_he_config
from ..ir.types import IRNode
from ..nonlinear_fit import evaluate_scaled_nonlinear, fit_chebyshev_under_depth_budget
from ..polynomial import evaluate_polynomial, polynomial_depth, trim_trailing_zero_coeffs
from .utils import convert_from_bchw, convert_to_bchw, pad_to_kN


def applicable_conv2d_methods(in_layout: Layout, out_layout: Layout, kernel_size: int, stride: int, padding: int, n_slots: int):
    methods = [DiagMethod.TOEPLITZ]
    if in_layout.H != out_layout.H or in_layout.W != out_layout.W:
        return methods
    if in_layout.H_real != out_layout.H_real or in_layout.W_real != out_layout.W_real:
        return methods
    if in_layout.gap != out_layout.gap or in_layout.tilesize != out_layout.tilesize:
        return methods
    if stride != 1:
        return methods

    def is_multiple(total_elements: int, n_slots: int, k: int) -> bool:
        if n_slots <= 0:
            return False
        base = k * n_slots
        return total_elements >= base and total_elements % base == 0
    tilesize = in_layout.tilesize
    total_elements = math.prod(in_layout.batchsize) * in_layout.C * in_layout.H * in_layout.W

    def in_one_cipher() -> bool:
        return in_layout.H * in_layout.W * in_layout.batchsize[2] // math.prod(in_layout.tilesize) >= 1

    H, W = in_layout.H, in_layout.W
    H_real, W_real = in_layout.H_real, in_layout.W_real
    assert H is not None and W is not None and H_real is not None and W_real is not None
    padding_available = (H - H_real >= 2*padding) and (W - W_real >= 2*padding)
    if kernel_size == 3 and tilesize == (2, 2) and is_multiple(total_elements, n_slots, 4) and padding_available:
        methods.append(DiagMethod.WINOGRAD2233)
    # if kernel_size == 3 and tilesize == (4, 4) and is_multiple(total_elements, n_slots, 16):
    #     methods.append(DiagMethod.WINOGRAD4433)
    # if kernel_size == 5 and tilesize == (2, 2) and is_multiple(total_elements, n_slots, 4):
    #     methods.append(DiagMethod.WINOGRAD2255)

    return methods


def applicable_avgpool2d_methods(in_layout: Layout, out_layout: Layout, kernel_size: int, stride: int, n_slots: int):
    methods = [DiagMethod.AVGPOOL]
    if kernel_size != stride:
        return methods
    if in_layout.batchsize != out_layout.batchsize:
        return methods
    if in_layout.C != out_layout.C:
        return methods
    if in_layout.C_real != out_layout.C_real:
        return methods
    if in_layout.gap != out_layout.gap:
        return methods
    if in_layout.H != out_layout.H * stride:
        return methods
    if in_layout.W != out_layout.W * stride:
        return methods
    if in_layout.H_real != out_layout.H_real * stride:
        return methods
    if in_layout.W_real != out_layout.W_real * stride:
        return methods
    if in_layout.tilesize[0] != out_layout.tilesize[0] * stride:
        return methods
    if in_layout.tilesize[1] != out_layout.tilesize[1] * stride:
        return methods

    methods.append(DiagMethod.AVGPOOLADD)
    return methods


WINOGRAD2233_SEARCH_COST_SCALE = 0.8


def _layout_search_effective_cost(raw_cost: float | int, method: DiagMethod) -> float:
    cost = float(raw_cost)
    if method == DiagMethod.WINOGRAD2233:
        return cost * WINOGRAD2233_SEARCH_COST_SCALE
    return cost


def _layout_search_prefers(
    *,
    new_cost: float | int,
    new_method: DiagMethod,
    prev_cost: float | int | None,
    prev_method: DiagMethod | None,
) -> bool:
    if prev_cost is None or prev_method is None:
        return True

    new_effective = _layout_search_effective_cost(new_cost, new_method)
    prev_effective = _layout_search_effective_cost(prev_cost, prev_method)
    if new_effective < prev_effective:
        return True
    if math.isclose(new_effective, prev_effective, rel_tol=1e-12, abs_tol=1e-12):
        return new_method == DiagMethod.WINOGRAD2233 and prev_method != DiagMethod.WINOGRAD2233
    return False


CostTable = dict[Layout, float]
TransferTable = dict[Layout, CostTable]
TraceTable = dict[Layout, dict[Layout, dict[str, Layout]]]
MethodTable = dict[Layout, dict[Layout, DiagMethod]]

SEARCH_NUM_WORKERS = 16
FRONTIER_STATE_LIMIT = 50_000
NUM_DIAGS_CACHE_SCHEMA_VERSION = 3


@dataclass(frozen=True)
class TransferBlock:
    name: str
    kind: str
    entry: str
    exit: str
    nodes: tuple[str, ...]


@dataclass(frozen=True)
class AvgPoolAddScalePlan:
    avgpool_name: str
    target_name: str
    bias_nodes: tuple[str, ...]
    factor: float
    direction: str


def _lattigo_output_rotation_offsets(n_slots: int, output_rotations: int) -> list[int]:
    offsets: list[int] = []
    offset = int(n_slots)
    for _ in range(int(output_rotations)):
        offset >>= 1
        if offset > 0:
            offsets.append(offset)
    return offsets


def _flatten_lattigo_diagonal_block(ds: dict[Any, Any]) -> tuple[list[int], np.ndarray] | None:
    diag_indices = sorted(int(offset) for offset in ds)
    if not diag_indices:
        return None
    diag_vectors = [
        np.asarray(ds[offset], dtype=np.float64).reshape(-1)
        for offset in diag_indices
    ]
    if not diag_vectors:
        return None
    return diag_indices, np.ascontiguousarray(np.concatenate(diag_vectors), dtype=np.float64)


def _lattigo_artifact_paths(artifact_root: Path) -> dict[str, Path]:
    root = artifact_root / "lattigo"
    return {
        "root": root,
        "manifest": root / "manifest.json",
        "keys": root / "keys",
        "lintrans": root / "lintrans",
        "plaintexts": root / "plaintexts",
    }


def _load_lattigo_manifest(artifact_root: Path) -> dict[str, Any] | None:
    manifest_path = _lattigo_artifact_paths(artifact_root)["manifest"]
    if not manifest_path.exists():
        return None
    with manifest_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload if isinstance(payload, dict) else None


def _kib_to_mib(value: Any) -> float:
    return float(value) / 1024.0


def _grouped_lattigo_rotation_switchkeys(
    plan: Mapping[str, Any],
    *,
    output_rotations: int,
    n_slots: int,
) -> int:
    offsets: set[int] = set()
    for values in plan.get("v_bs", []):
        for value in values:
            value = int(value)
            if value != 0:
                offsets.add(value)
    for row in plan.get("rows", []):
        for group in row:
            gs = int(group["gs"])
            if gs != 0:
                offsets.add(gs)
    offsets.update(int(offset) for offset in _lattigo_output_rotation_offsets(n_slots, int(output_rotations)) if int(offset) != 0)
    return len(offsets)


def _grouped_lattigo_plaintext_total(plan: Mapping[str, Any]) -> int:
    return sum(
        len(group["terms"])
        for row in plan.get("rows", [])
        for group in row
    )


def _grouped_lattigo_ciphertext_resources(
    plan: Mapping[str, Any],
    *,
    input_ciphertexts: int,
    output_ciphertexts: int,
    output_rotations: int = 0,
) -> dict[str, int]:
    pre_rotated = sum(len(values) for values in plan.get("v_bs", []))
    output_ciphertexts = int(output_ciphertexts)
    # Grouped BSGS keeps pre-rotated ciphertexts live while row outputs accumulate.
    # If output rotations are requested, one row reduction can transiently materialize
    # a rotated copy and an added result on top of the stored outputs.
    temporary = max(
        pre_rotated + output_ciphertexts,
        output_ciphertexts + (2 if int(output_rotations) > 0 and output_ciphertexts > 0 else 0),
    )
    return {
        "ciphertexts_in": int(input_ciphertexts),
        "ciphertexts_out": output_ciphertexts,
        "temporary_ciphertexts": int(temporary),
        "bsgs_pre_rotated_ciphertexts": int(pre_rotated),
    }


def _winograd2233_lattigo_ciphertext_resources(
    *,
    input_ciphertexts: int,
    output_ciphertexts: int,
    explicit_rotated_ciphertexts: int,
    d_tilde_ciphertexts: int,
    e_tilde_ciphertexts: int,
    stage_output_ciphertexts: int,
    max_stage_temporary_ciphertexts: int,
    max_stage_bsgs_pre_rotated_ciphertexts: int,
    plaintexts: int,
    rotation_switchkeys: int,
) -> dict[str, int]:
    explicit_peak = int(explicit_rotated_ciphertexts) + int(d_tilde_ciphertexts)
    stage_peak = (
        int(d_tilde_ciphertexts)
        + max(0, int(e_tilde_ciphertexts) - int(stage_output_ciphertexts))
        + int(max_stage_temporary_ciphertexts)
    )
    tail_peak = int(e_tilde_ciphertexts) + int(output_ciphertexts)
    return {
        "ciphertexts_in": int(input_ciphertexts),
        "ciphertexts_out": int(output_ciphertexts),
        "temporary_ciphertexts": int(max(explicit_peak, stage_peak, tail_peak)),
        "bsgs_pre_rotated_ciphertexts": int(max_stage_bsgs_pre_rotated_ciphertexts),
        "explicit_rotated_ciphertexts": int(explicit_rotated_ciphertexts),
        "plaintexts": int(plaintexts),
        "rotation_switchkeys": int(rotation_switchkeys),
        "relinearization_keys": 0,
        "bootstrap_keyset": 0,
    }


def _finalize_lattigo_online_profile(profile: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(profile, dict):
        return profile
    nodes = profile.get("nodes", [])
    if not isinstance(nodes, list):
        nodes = []
    profile["nodes"] = nodes
    profile["peak_rss_kib"] = max((int(node.get("peak_rss_kib", 0)) for node in nodes if isinstance(node, dict)), default=0)
    profile["peak_swap_kib"] = max((int(node.get("peak_swap_kib", 0)) for node in nodes if isinstance(node, dict)), default=0)
    profile["peak_memory_kib"] = max((int(node.get("peak_memory_kib", 0)) for node in nodes if isinstance(node, dict)), default=0)
    profile["peak_memory_delta_kib"] = max((int(node.get("peak_memory_delta_kib", 0)) for node in nodes if isinstance(node, dict)), default=0)
    profile["peak_go_alloc_kib"] = max((int(node.get("peak_go_alloc_kib", 0)) for node in nodes if isinstance(node, dict)), default=0)
    profile["peak_go_alloc_delta_kib"] = max((int(node.get("peak_go_alloc_delta_kib", 0)) for node in nodes if isinstance(node, dict)), default=0)
    profile["peak_go_sys_kib"] = max((int(node.get("peak_go_sys_kib", 0)) for node in nodes if isinstance(node, dict)), default=0)
    artifact_plaintexts_total = 0
    for node in nodes:
        if not isinstance(node, dict):
            continue
        resources = node.get("resource_summary")
        if isinstance(resources, dict):
            artifact_plaintexts_total += int(resources.get("plaintexts", 0))
    runtime_constant_plaintexts_total = int(profile.get("runtime_constant_plaintexts_total", 0))
    profile["resource_summary"] = {
        "artifact_plaintexts_total": int(artifact_plaintexts_total),
        "runtime_constant_plaintexts_total": int(runtime_constant_plaintexts_total),
        "network_plaintexts_total": int(artifact_plaintexts_total + runtime_constant_plaintexts_total),
    }
    return profile


def _report_lattigo_online_profile(profile: dict[str, Any] | None) -> None:
    if not isinstance(profile, dict):
        return
    nodes = profile.get("nodes", [])
    if not isinstance(nodes, list):
        nodes = []
    print("[lattigo online profile]")
    for node in nodes:
        if not isinstance(node, dict):
            continue
        name = str(node.get("name", "<unknown>"))
        print(
            "- "
            f"{name}: "
            f"ptxt-ctxt add={int(node.get('ptxt_ctxt_add', 0))}, "
            f"ptxt-ctxt mul={int(node.get('ptxt_ctxt_mul', 0))}, "
            f"ctxt-ctxt add={int(node.get('ctxt_ctxt_add', 0))}, "
            f"ctxt-ctxt mul={int(node.get('ctxt_ctxt_mul', 0))}, "
            f"rotations={int(node.get('rotations', 0))}, "
            f"online_time_s={float(node.get('online_time_s', 0.0)):.6f}"
            + (
                ""
                if str(node.get("counts_source", "actual")) == "actual"
                else f", counts={str(node.get('counts_source'))}"
            )
        )
        detail_parts: list[str] = []
        if int(node.get("lintrans_terms_executed", 0)) > 0:
            detail_parts.append(
                "lintrans("
                f"rows={int(node.get('lintrans_rows_executed', 0))}, "
                f"groups={int(node.get('lintrans_groups_executed', 0))}, "
                f"nonzero_groups={int(node.get('lintrans_nonzero_groups_executed', 0))}, "
                f"terms={int(node.get('lintrans_terms_executed', 0))}, "
                f"pre_rots={int(node.get('lintrans_pre_rotations_executed', 0))}, "
                f"row_finalize={int(node.get('lintrans_row_finalizations_executed', 0))}, "
                f"row_shards={int(node.get('lintrans_row_shards_loaded', 0))}"
                ")"
            )
        if any(key in node for key in ("winograd_explicit_time_s", "winograd_stage_time_s", "winograd_tail_time_s")):
            detail_parts.append(
                "winograd("
                f"stages={int(node.get('winograd_stage_count', 0))}, "
                f"explicit_time_s={float(node.get('winograd_explicit_time_s', 0.0)):.6f}, "
                f"stage_time_s={float(node.get('winograd_stage_time_s', 0.0)):.6f}, "
                f"tail_time_s={float(node.get('winograd_tail_time_s', 0.0)):.6f}, "
                f"explicit_rot={int(node.get('winograd_explicit_rotations', 0))}, "
                f"stage_rot={int(node.get('winograd_stage_rotations', 0))}, "
                f"tail_add={int(node.get('winograd_tail_ctxt_ctxt_add', 0))}"
                ")"
            )
        if detail_parts:
            print(f"  detail: {'; '.join(detail_parts)}")
        resources = node.get("resource_summary")
        if isinstance(resources, dict):
            resource_parts = [
                f"ct_in={int(resources.get('ciphertexts_in', 0))}",
                f"ct_out={int(resources.get('ciphertexts_out', 0))}",
                f"ct_tmp_peak={int(resources.get('temporary_ciphertexts', 0))}",
                f"pt={int(resources.get('plaintexts', 0))}",
                f"rot_keys={int(resources.get('rotation_switchkeys', 0))}",
                f"relin_keys={int(resources.get('relinearization_keys', 0))}",
            ]
            if int(resources.get("bsgs_pre_rotated_ciphertexts", 0)) > 0:
                resource_parts.append(f"bsgs_pre_rot={int(resources.get('bsgs_pre_rotated_ciphertexts', 0))}")
            if int(resources.get("explicit_rotated_ciphertexts", 0)) > 0:
                resource_parts.append(f"explicit_rot_ct={int(resources.get('explicit_rotated_ciphertexts', 0))}")
            if int(resources.get("bootstrap_keyset", 0)) > 0:
                resource_parts.append(f"bootstrap_keyset={int(resources.get('bootstrap_keyset', 0))}")
            print(f"  resources: {', '.join(resource_parts)}")
        if any(key in node for key in ("peak_memory_kib", "peak_rss_kib", "peak_swap_kib")):
            print(
                "  memory: "
                f"peak={_kib_to_mib(node.get('peak_memory_kib', 0)):.1f}MiB, "
                f"delta={_kib_to_mib(node.get('peak_memory_delta_kib', 0)):.1f}MiB, "
                f"rss={_kib_to_mib(node.get('peak_rss_kib', 0)):.1f}MiB, "
                f"swap={_kib_to_mib(node.get('peak_swap_kib', 0)):.1f}MiB, "
                f"go_alloc={_kib_to_mib(node.get('peak_go_alloc_kib', 0)):.1f}MiB"
            )
    print(f"[lattigo total online time] {float(profile.get('total_online_time_s', 0.0)):.6f}s")
    resources = profile.get("resource_summary")
    if isinstance(resources, dict):
        print(
            "[lattigo plaintexts] "
            f"artifact={int(resources.get('artifact_plaintexts_total', 0))}, "
            f"runtime_const={int(resources.get('runtime_constant_plaintexts_total', 0))}, "
            f"total={int(resources.get('network_plaintexts_total', 0))}"
        )
    if any(key in profile for key in ("peak_memory_kib", "peak_rss_kib", "peak_swap_kib")):
        print(
            "[lattigo peak memory] "
            f"peak={_kib_to_mib(profile.get('peak_memory_kib', 0)):.1f}MiB, "
            f"delta={_kib_to_mib(profile.get('peak_memory_delta_kib', 0)):.1f}MiB, "
            f"rss={_kib_to_mib(profile.get('peak_rss_kib', 0)):.1f}MiB, "
            f"swap={_kib_to_mib(profile.get('peak_swap_kib', 0)):.1f}MiB, "
            f"go_alloc={_kib_to_mib(profile.get('peak_go_alloc_kib', 0)):.1f}MiB, "
            f"go_alloc_delta={_kib_to_mib(profile.get('peak_go_alloc_delta_kib', 0)):.1f}MiB"
        )


def _prepare_lattigo_offline_artifacts(
    cfg,
    *,
    config_path: str | os.PathLike[str],
    artifact_root: Path,
    n_slots: int,
) -> None:
    from ..backends.lattigo_bridge import LattigoError, init_context, wise_he_config_to_lattigo_init_config

    paths = _lattigo_artifact_paths(artifact_root)
    for path in paths.values():
        if path.suffix:
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path.mkdir(parents=True, exist_ok=True)

    he_config = load_he_config(config_path)
    node_map = {node.name: node for node in cfg.ir.nodes}
    manifest: dict[str, Any] = {
        "version": 2,
        "keys_dir": str(paths["keys"].relative_to(artifact_root).as_posix()),
        "linear_transforms": {},
        "bias_plaintexts": {},
    }
    planned_steps: list[str] = []
    if any(node.kind == "bootstrap" for node in cfg.ir.nodes):
        planned_steps.append("prepare bootstrapper")
    for node in cfg.ir.nodes:
        best = node.best_algorithm
        if best is None:
            continue
        _, method = best
        artifact_path = artifact_root / f"{node.name}.pkl"
        if node.kind == "bias_add" and artifact_path.exists():
            planned_steps.append(f"encode bias {node.name}")
            continue
        if not artifact_path.exists():
            continue
        if node.kind in {"linear", "conv2d"} and method in {DiagMethod.FC, DiagMethod.TOEPLITZ}:
            planned_steps.append(f"prepare lintrans {node.name}")
            continue
        if node.kind == "avgpool2d" and method == DiagMethod.AVGPOOL:
            planned_steps.append(f"prepare lintrans {node.name}")
            continue
        if node.kind == "conv2d" and method == DiagMethod.WINOGRAD2233:
            planned_steps.append(f"prepare winograd {node.name}")
    planned_steps.append("save context material")
    total_steps = len(planned_steps)
    completed_steps = 0
    offline_start = time.perf_counter()

    try:
        with init_context(wise_he_config_to_lattigo_init_config(he_config)) as ctx:
            if any(node.kind == "bootstrap" for node in cfg.ir.nodes):
                completed_steps += 1
                print(
                    f"[lattigo offline {completed_steps}/{total_steps}] prepare bootstrapper",
                    flush=True,
                )
                step_start = time.perf_counter()
                ctx.prepare_bootstrapper()
                print(f"  done in {time.perf_counter() - step_start:.2f}s", flush=True)

            for node in cfg.ir.nodes:
                best = node.best_algorithm
                if best is None:
                    continue
                _, method = best
                artifact_path = artifact_root / f"{node.name}.pkl"

                if node.kind == "bias_add" and artifact_path.exists():
                    completed_steps += 1
                    print(
                        f"[lattigo offline {completed_steps}/{total_steps}] encode bias {node.name}",
                        flush=True,
                    )
                    step_start = time.perf_counter()
                    with artifact_path.open("rb") as f:
                        bias = pickle.load(f)
                    input_node = node_map[node.inputs[0]]
                    level = int(input_node.meta.get("output_level", node.meta.get("execution_level", 0)))
                    entries: list[str] = []
                    for idx, vec in enumerate(bias):
                        info = ctx.encode_plain(np.asarray(vec, dtype=np.float64).reshape(-1), level=level)
                        path = paths["plaintexts"] / f"{node.name}__{idx}.ptbin"
                        ctx.save_plaintext(int(info["handle"]), path)
                        ctx.free_plaintext(int(info["handle"]))
                        entries.append(path.relative_to(artifact_root).as_posix())
                    manifest["bias_plaintexts"][node.name] = {
                        "level": level,
                        "paths": entries,
                    }
                    print(f"  done in {time.perf_counter() - step_start:.2f}s", flush=True)
                    continue

                if not artifact_path.exists():
                    continue

                with artifact_path.open("rb") as f:
                    payload = pickle.load(f)

                if node.kind in {"linear", "conv2d"} and method in {DiagMethod.FC, DiagMethod.TOEPLITZ}:
                    completed_steps += 1
                    print(
                        f"[lattigo offline {completed_steps}/{total_steps}] prepare lintrans {node.name}",
                        flush=True,
                    )
                    step_start = time.perf_counter()
                    level = int(node.meta.get("execution_level", 0))
                    grouped_plan = _build_grouped_lattigo_linear_plan(
                        payload["diags"],
                        int(payload["T_rows"]),
                        int(payload["T_cols"]),
                        n_slots,
                    )
                    total_rows = len(grouped_plan["rows"])
                    print(
                        f"  grouped rows={total_rows}, cols={int(payload['T_cols'])}, "
                        f"output_rotations={int(payload['output_rotations'])}",
                        flush=True,
                    )
                    row_paths: list[str] = []
                    for row_idx, grouped_spec, grouped_data in _iter_flattened_grouped_lattigo_row_plans(
                        grouped_plan,
                        level_q=level,
                        output_rotations=int(payload["output_rotations"]),
                    ):
                        print(f"  row {row_idx + 1}/{total_rows}", flush=True)
                        info = ctx.create_grouped_linear_transform(grouped_spec, grouped_data)
                        grouped_handle = int(info["handle"])
                        ctx.ensure_grouped_linear_transform_keys(grouped_handle)
                        path = paths["lintrans"] / f"{node.name}__row{row_idx:04d}.gltbin"
                        ctx.save_grouped_linear_transform(grouped_handle, path)
                        ctx.delete_grouped_linear_transform(grouped_handle)
                        row_paths.append(path.relative_to(artifact_root).as_posix())
                    manifest["linear_transforms"][node.name] = {
                        "kind": "grouped_bsgs",
                        "T_rows": int(payload["T_rows"]),
                        "T_cols": int(payload["T_cols"]),
                        "output_rotations": int(payload["output_rotations"]),
                        "storage": "row_sharded",
                        "row_paths": row_paths,
                    }
                    print(f"  done in {time.perf_counter() - step_start:.2f}s", flush=True)
                    continue

                if node.kind == "avgpool2d" and method == DiagMethod.AVGPOOL:
                    completed_steps += 1
                    print(
                        f"[lattigo offline {completed_steps}/{total_steps}] prepare lintrans {node.name}",
                        flush=True,
                    )
                    step_start = time.perf_counter()
                    level = int(node.meta.get("execution_level", 0))
                    grouped_plan = _build_grouped_lattigo_linear_plan(
                        payload["diags"],
                        int(payload["T_rows"]),
                        int(payload["T_cols"]),
                        n_slots,
                    )
                    total_rows = len(grouped_plan["rows"])
                    print(
                        f"  grouped rows={total_rows}, cols={int(payload['T_cols'])}, "
                        f"output_rotations={int(payload['output_rotations'])}",
                        flush=True,
                    )
                    row_paths: list[str] = []
                    for row_idx, grouped_spec, grouped_data in _iter_flattened_grouped_lattigo_row_plans(
                        grouped_plan,
                        level_q=level,
                        output_rotations=int(payload["output_rotations"]),
                    ):
                        print(f"  row {row_idx + 1}/{total_rows}", flush=True)
                        info = ctx.create_grouped_linear_transform(grouped_spec, grouped_data)
                        grouped_handle = int(info["handle"])
                        ctx.ensure_grouped_linear_transform_keys(grouped_handle)
                        path = paths["lintrans"] / f"{node.name}__row{row_idx:04d}.gltbin"
                        ctx.save_grouped_linear_transform(grouped_handle, path)
                        ctx.delete_grouped_linear_transform(grouped_handle)
                        row_paths.append(path.relative_to(artifact_root).as_posix())
                    manifest["linear_transforms"][node.name] = {
                        "kind": "grouped_bsgs",
                        "T_rows": int(payload["T_rows"]),
                        "T_cols": int(payload["T_cols"]),
                        "output_rotations": int(payload["output_rotations"]),
                        "storage": "row_sharded",
                        "row_paths": row_paths,
                    }
                    print(f"  done in {time.perf_counter() - step_start:.2f}s", flush=True)
                    continue

                if node.kind == "conv2d" and method == DiagMethod.WINOGRAD2233:
                    completed_steps += 1
                    print(
                        f"[lattigo offline {completed_steps}/{total_steps}] prepare winograd {node.name}",
                        flush=True,
                    )
                    step_start = time.perf_counter()
                    level = int(node.meta.get("execution_level", 0))
                    explicit_rotations = sorted({
                        int(off)
                        for offsets in payload["i2c_offset"]
                        for off in offsets
                        if int(off) != 0
                    })
                    if explicit_rotations:
                        ctx.ensure_linear_transform_keys([], explicit_rotations)
                    stage_entries: list[dict[str, Any]] = []
                    for stage_idx, diags in enumerate(payload["diagss"]):
                        print(
                            f"  stage {stage_idx + 1}/{len(payload['diagss'])}",
                            flush=True,
                        )
                        grouped_plan = _build_grouped_lattigo_linear_plan(
                            diags,
                            int(payload["T_rows"]),
                            int(payload["T_cols"]),
                            n_slots,
                        )
                        total_rows = len(grouped_plan["rows"])
                        row_paths: list[str] = []
                        for row_idx, grouped_spec, grouped_data in _iter_flattened_grouped_lattigo_row_plans(
                            grouped_plan,
                            level_q=level,
                            output_rotations=int(payload["output_rotations"]),
                        ):
                            print(
                                f"    row {row_idx + 1}/{total_rows}",
                                flush=True,
                            )
                            info = ctx.create_grouped_linear_transform(grouped_spec, grouped_data)
                            grouped_handle = int(info["handle"])
                            ctx.ensure_grouped_linear_transform_keys(grouped_handle)
                            path = paths["lintrans"] / f"{node.name}__stage{stage_idx}__row{row_idx:04d}.gltbin"
                            ctx.save_grouped_linear_transform(grouped_handle, path)
                            ctx.delete_grouped_linear_transform(grouped_handle)
                            row_paths.append(path.relative_to(artifact_root).as_posix())
                        stage_entries.append({
                            "stage": int(stage_idx),
                            "storage": "row_sharded",
                            "row_paths": row_paths,
                        })
                    manifest["linear_transforms"][node.name] = {
                        "kind": "winograd2233_grouped_bsgs",
                        "T_rows": int(payload["T_rows"]),
                        "T_cols": int(payload["T_cols"]),
                        "output_rotations": int(payload["output_rotations"]),
                        "explicit_rotations": explicit_rotations,
                        "stages": stage_entries,
                    }
                    print(f"  done in {time.perf_counter() - step_start:.2f}s", flush=True)

            completed_steps += 1
            print(
                f"[lattigo offline {completed_steps}/{total_steps}] save context material",
                flush=True,
            )
            step_start = time.perf_counter()
            ctx.save_context_material(paths["keys"])
            print(f"  done in {time.perf_counter() - step_start:.2f}s", flush=True)

    except LattigoError as exc:
        print(f"[lattigo offline artifacts skipped] {exc}")
        return

    with paths["manifest"].open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(f"[lattigo offline complete] total={time.perf_counter() - offline_start:.2f}s", flush=True)
    direction: str


@dataclass(frozen=True)
class UpstreamAffinePlan:
    target_name: str
    root_name: str
    root_kind: str
    bias_nodes: tuple[str, ...]


@dataclass(frozen=True)
class DownstreamAffinePlan:
    source_name: str
    target_name: str
    target_kind: str
    bias_nodes: tuple[str, ...]


@dataclass(frozen=True)
class PlacementAction:
    before_node: str
    tensor: str
    input_level_before_drop: int


@dataclass(frozen=True)
class ExecutionRecord:
    node: str
    execution_level: int
    output_level: int
    available_level: int


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve_compile_n_slots(
    *,
    backend: Backend,
    n_slots: int,
    config_path: str | os.PathLike[str] | None,
) -> tuple[int | None, str | None]:
    if backend is Backend.TORCH:
        return None, None if config_path is None else str(Path(config_path).expanduser().resolve())

    resolved_config_path: str | None = None
    config_n_slots: int | None = None
    if config_path is not None:
        cfg = load_he_config(config_path)
        resolved_config_path = str(cfg.path)
        config_n_slots = cfg.infer_n_slots()

    if n_slots > 0 and config_n_slots is not None and n_slots != config_n_slots:
        raise ValueError(
            "n_slots and config_path disagree: "
            f"explicit n_slots={n_slots}, config-derived n_slots={config_n_slots}"
        )

    if n_slots > 0:
        return n_slots, resolved_config_path
    if config_n_slots is not None:
        return config_n_slots, resolved_config_path

    raise ValueError("For FHE backends, provide either a positive n_slots or a valid config_path")


def _prepare_artifact_dir(
    artifact_dir: str | os.PathLike[str] | None,
    *,
    allow_nonempty_artifacts: bool | None,
) -> Path | None:
    if artifact_dir is None:
        return None

    path = Path(artifact_dir).expanduser().resolve()
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(f"artifact_dir must be a directory path, got file: {path}")
    path.mkdir(parents=True, exist_ok=True)

    if any(path.iterdir()):
        if allow_nonempty_artifacts is None:
            if not sys.stdin or not sys.stdin.isatty():
                raise FileExistsError(
                    f"artifact_dir is not empty: {path}. "
                    "Pass allow_nonempty_artifacts=True to continue."
                )
            answer = input(f"artifact_dir is not empty: {path}. Continue? [y/N]: ").strip().lower()
            if answer not in {"y", "yes"}:
                raise FileExistsError(f"Refusing to use non-empty artifact_dir: {path}")
        elif not allow_nonempty_artifacts:
            raise FileExistsError(f"artifact_dir is not empty: {path}")

    return path


def _load_cost_benchmark(config_path: str | None) -> CostBenchmark | None:
    if config_path is None:
        return None
    cfg = load_he_config(config_path)
    return CostBenchmark.from_config_mapping(cfg.benchmark)


def _layout_total_slots(layout: Layout) -> int:
    return math.prod(layout.batchsize) * layout.C * layout.H * layout.W


def _ciphertext_count(layout: Layout, n_slots: int) -> int:
    return math.ceil(_layout_total_slots(layout) / n_slots)


def _shape_numel(shape: Any) -> int:
    dims = tuple(int(v) for v in shape)
    if not dims:
        return 0
    return math.prod(dims)


def _ciphertext_count_from_shape(shape: Any, n_slots: int) -> int:
    if n_slots <= 0:
        raise ValueError(f"n_slots must be > 0, got {n_slots}")
    return math.ceil(_shape_numel(shape) / n_slots)


def _make_query_fn(cost_model: NodeCostModel, benchmark: CostBenchmark) -> Callable[[int], float]:
    return BoundNodeQuery(cost_model=cost_model, benchmark=benchmark)


def _node_levels_consumed(node) -> int:
    cost_model = node.meta.get("cost_model")
    if isinstance(cost_model, dict):
        return int(cost_model.get("levels_consumed", 0))
    return 0


def _freeze_level_state(state: dict[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted((name, int(level)) for name, level in state.items()))


def _fresh_ir_name(base: str, taken: set[str]) -> str:
    candidate = base
    index = 1
    while candidate in taken:
        candidate = f"{base}_{index}"
        index += 1
    return candidate


def _scale_close(lhs: float, rhs: float) -> bool:
    return math.isclose(float(lhs), float(rhs), rel_tol=0.0, abs_tol=1e-12)


def _affine_close(scale: float, shift: float) -> bool:
    return _scale_close(scale, 1.0) and _scale_close(shift, 0.0)


def _transform_interval(low: float, high: float, scale: float, shift: float) -> tuple[float, float]:
    lhs = float(low) * float(scale) + float(shift)
    rhs = float(high) * float(scale) + float(shift)
    return (min(lhs, rhs), max(lhs, rhs))


def _preserve_logical_range_meta(node) -> tuple[float | None, float | None]:
    logical_min = node.meta.get("logical_min")
    logical_max = node.meta.get("logical_max")
    if logical_min is None and "min" in node.meta:
        logical_min = float(node.meta["min"])
        node.meta["logical_min"] = logical_min
    if logical_max is None and "max" in node.meta:
        logical_max = float(node.meta["max"])
        node.meta["logical_max"] = logical_max
    return (
        None if logical_min is None else float(logical_min),
        None if logical_max is None else float(logical_max),
    )


def _preserve_logical_quantile_meta(node) -> tuple[float | None, float | None]:
    logical_low = node.meta.get("logical_quantile_low")
    logical_high = node.meta.get("logical_quantile_high")
    if logical_low is None and "quantile_low" in node.meta:
        logical_low = float(node.meta["quantile_low"])
        node.meta["logical_quantile_low"] = logical_low
    if logical_high is None and "quantile_high" in node.meta:
        logical_high = float(node.meta["quantile_high"])
        node.meta["logical_quantile_high"] = logical_high
    return (
        None if logical_low is None else float(logical_low),
        None if logical_high is None else float(logical_high),
    )


def _node_scale_upper_bound(node) -> float:
    logical_low, logical_high = _preserve_logical_quantile_meta(node)
    if logical_low is None or logical_high is None:
        return 1.0
    cfg = get_range_normalization_config()
    robust_bound = max(abs(logical_low), abs(logical_high))
    if not math.isfinite(robust_bound) or robust_bound <= float(cfg.min_observed_abs_bound):
        return 1.0
    return float(cfg.target_abs_bound) / robust_bound


def _set_scaled_range_meta(node, scale: float) -> None:
    logical_min, logical_max = _preserve_logical_range_meta(node)
    logical_low, logical_high = _preserve_logical_quantile_meta(node)
    node.meta["fhe_value_scale"] = float(scale)
    node.meta["fhe_value_shift"] = 0.0
    node.meta["fhe_range_normalized"] = True
    if logical_min is None or logical_max is None:
        node.meta.pop("min", None)
        node.meta.pop("max", None)
    else:
        node.meta["min"] = logical_min * scale
        node.meta["max"] = logical_max * scale
    if logical_low is None or logical_high is None:
        node.meta.pop("quantile_low", None)
        node.meta.pop("quantile_high", None)
    else:
        node.meta["quantile_low"] = logical_low * scale
        node.meta["quantile_high"] = logical_high * scale


def _set_affine_range_meta(node, *, scale: float, shift: float) -> None:
    logical_min, logical_max = _preserve_logical_range_meta(node)
    logical_low, logical_high = _preserve_logical_quantile_meta(node)
    node.meta["fhe_value_scale"] = float(scale)
    node.meta["fhe_value_shift"] = float(shift)
    node.meta["fhe_range_normalized"] = not _affine_close(scale, shift)
    if logical_min is None or logical_max is None:
        node.meta.pop("min", None)
        node.meta.pop("max", None)
    else:
        transformed_min, transformed_max = _transform_interval(logical_min, logical_max, scale, shift)
        node.meta["min"] = transformed_min
        node.meta["max"] = transformed_max
    if logical_low is None or logical_high is None:
        node.meta.pop("quantile_low", None)
        node.meta.pop("quantile_high", None)
    else:
        transformed_low, transformed_high = _transform_interval(logical_low, logical_high, scale, shift)
        node.meta["quantile_low"] = transformed_low
        node.meta["quantile_high"] = transformed_high


def _compose_affine_range_meta(node, *, scale: float = 1.0, shift: float = 0.0) -> None:
    current_scale = float(node.meta.get("fhe_value_scale", 1.0))
    current_shift = float(node.meta.get("fhe_value_shift", 0.0))
    _set_affine_range_meta(
        node,
        scale=float(scale) * current_scale,
        shift=float(scale) * current_shift + float(shift),
    )


def _node_physical_interval(node) -> tuple[float, float] | None:
    if "min" in node.meta and "max" in node.meta:
        return (float(node.meta["min"]), float(node.meta["max"]))
    if "quantile_low" in node.meta and "quantile_high" in node.meta:
        return (float(node.meta["quantile_low"]), float(node.meta["quantile_high"]))
    return None


def _interval_within_bound(interval: tuple[float, float], bound: float) -> bool:
    low, high = interval
    return low >= -float(bound) and high <= float(bound)


def _fit_interval_for_target_bound(bound: float) -> list[float]:
    return [-float(bound), float(bound)]


def _normalization_affine_for_interval(
    interval: tuple[float, float],
    *,
    target_abs_bound: float,
    min_observed_abs_bound: float,
) -> tuple[float, float]:
    low, high = interval
    width = float(high) - float(low)
    if width <= float(min_observed_abs_bound):
        center = 0.5 * (float(low) + float(high))
        return 1.0, -center
    scale = (2.0 * float(target_abs_bound)) / width
    shift = -scale * (float(low) + float(high)) / 2.0
    return scale, shift


def _batchnorm_affine_params_from_node(node) -> tuple[torch.Tensor, torch.Tensor]:
    running_mean = node.attrs["running_mean"].detach().clone()
    running_var = node.attrs["running_var"].detach().clone()
    eps = float(node.attrs["eps"])

    scale = torch.rsqrt(running_var + eps)
    weight = node.attrs.get("weight")
    bias = node.attrs.get("bias")
    if weight is not None:
        scale = scale * weight.detach().clone().to(device=scale.device, dtype=scale.dtype)

    shift = -running_mean * scale
    if bias is not None:
        shift = shift + bias.detach().clone().to(device=scale.device, dtype=scale.dtype)

    return scale, shift


def _scale_diagonal_blocks(
    diag_blocks: dict[tuple[int, int], dict[int, list[float]]],
    factor: float,
) -> dict[tuple[int, int], dict[int, list[float]]]:
    if _scale_close(factor, 1.0):
        return diag_blocks
    return {
        block: {
            int(offset): [float(factor) * float(value) for value in diag]
            for offset, diag in offsets.items()
        }
        for block, offsets in diag_blocks.items()
    }


def _set_batchnorm_weight_and_bias(node, weight: torch.Tensor, bias: torch.Tensor) -> None:
    reference = node.attrs["running_mean"]
    node.attrs["weight"] = weight.detach().clone().to(device=reference.device, dtype=reference.dtype)
    node.attrs["bias"] = bias.detach().clone().to(device=reference.device, dtype=reference.dtype)


def _scale_batchnorm_output(node, factor: float) -> None:
    reference = node.attrs["running_mean"]
    weight = node.attrs.get("weight")
    bias = node.attrs.get("bias")
    if weight is None:
        weight = torch.ones_like(reference)
    else:
        weight = weight.detach().clone().to(device=reference.device, dtype=reference.dtype)
    if bias is None:
        bias = torch.zeros_like(reference)
    else:
        bias = bias.detach().clone().to(device=reference.device, dtype=reference.dtype)
    _set_batchnorm_weight_and_bias(node, weight * float(factor), bias * float(factor))


def _shift_batchnorm_output(node, shift: float) -> None:
    reference = node.attrs["running_mean"]
    weight = node.attrs.get("weight")
    bias = node.attrs.get("bias")
    if weight is None:
        weight = torch.ones_like(reference)
    else:
        weight = weight.detach().clone().to(device=reference.device, dtype=reference.dtype)
    if bias is None:
        bias = torch.zeros_like(reference)
    else:
        bias = bias.detach().clone().to(device=reference.device, dtype=reference.dtype)
    _set_batchnorm_weight_and_bias(node, weight, bias + float(shift))


def _scale_affine_output_root(node, factor: float) -> None:
    if node.kind in {"conv2d", "linear"}:
        _scale_tensor_attr(node, "weight", factor)
        return
    if node.kind == "batchnorm2d":
        _scale_batchnorm_output(node, factor)
        return
    raise ValueError(f"Unsupported affine output root {node.kind!r}")


def _scale_affine_input_root(node, factor: float) -> None:
    if node.kind in {"conv2d", "linear"}:
        _scale_tensor_attr(node, "weight", factor)
        return
    if node.kind == "batchnorm2d":
        reference = node.attrs["running_mean"]
        weight = node.attrs.get("weight")
        if weight is None:
            weight = torch.ones_like(reference)
        else:
            weight = weight.detach().clone().to(device=reference.device, dtype=reference.dtype)
        bias = node.attrs.get("bias")
        if bias is None:
            bias = torch.zeros_like(reference)
        else:
            bias = bias.detach().clone().to(device=reference.device, dtype=reference.dtype)
        _set_batchnorm_weight_and_bias(node, weight * float(factor), bias)
        return
    raise ValueError(f"Unsupported affine input root {node.kind!r}")


def _choose_he_value_scales(ir) -> dict[str, float]:
    parent = {node.name: node.name for node in ir.nodes}
    node_names = set(parent)

    def find(name: str) -> str:
        root = name
        while parent[root] != root:
            root = parent[root]
        while parent[name] != name:
            nxt = parent[name]
            parent[name] = root
            name = nxt
        return root

    def union(lhs: str, rhs: str) -> None:
        if lhs not in node_names or rhs not in node_names:
            return
        lhs_root = find(lhs)
        rhs_root = find(rhs)
        if lhs_root != rhs_root:
            parent[rhs_root] = lhs_root

    for node in ir.nodes:
        if node.kind in {"bias_add", "bootstrap"} and len(node.inputs) == 1:
            union(node.name, node.inputs[0])
        elif node.kind == "add":
            for input_name in node.inputs:
                union(node.name, input_name)

    components: dict[str, list[str]] = defaultdict(list)
    for name in node_names:
        components[find(name)].append(name)

    node_map = {node.name: node for node in ir.nodes}
    fixed_scale_by_root: dict[str, float] = {}
    for node in ir.nodes:
        if node.kind == "input":
            fixed_scale_by_root[find(node.name)] = 1.0
    for output_name in ir.outputs:
        fixed_scale_by_root[find(output_name)] = 1.0

    scale_by_root: dict[str, float] = {}
    for root, members in components.items():
        fixed = fixed_scale_by_root.get(root)
        if fixed is not None:
            scale_by_root[root] = fixed
            continue
        scale_by_root[root] = min(_node_scale_upper_bound(node_map[name]) for name in members)

    return {name: float(scale_by_root[find(name)]) for name in node_names}


def _normalize_he_value_ranges(ir):
    node_map = {node.name: node for node in ir.nodes}

    for node in ir.nodes:
        logical_min, logical_max = _preserve_logical_range_meta(node)
        logical_low, logical_high = _preserve_logical_quantile_meta(node)
        node.meta["fhe_value_scale"] = 1.0
        node.meta["fhe_value_shift"] = 0.0
        node.meta["fhe_range_normalized"] = False
        if logical_min is None or logical_max is None:
            node.meta.pop("min", None)
            node.meta.pop("max", None)
        else:
            node.meta["min"] = logical_min
            node.meta["max"] = logical_max
        if logical_low is None or logical_high is None:
            node.meta.pop("quantile_low", None)
            node.meta.pop("quantile_high", None)
        else:
            node.meta["quantile_low"] = logical_low
            node.meta["quantile_high"] = logical_high

        if node.kind == "input":
            node.attrs["fhe_scale"] = 1.0
        elif node.kind == "avgpool2d":
            node.attrs["fhe_scale_factor"] = 1.0
        elif node.kind == "nonlinear":
            node.attrs["fhe_input_scale"] = 1.0
            node.attrs["fhe_input_shift"] = 0.0
            node.attrs["fhe_output_scale"] = 1.0
            node.attrs["fhe_output_shift"] = 0.0
            node.attrs.pop("fhe_fit_interval", None)
            node.attrs.pop("approximation", None)

    cfg = get_range_normalization_config()
    target_abs_bound = float(cfg.target_abs_bound)
    min_observed_abs_bound = float(cfg.min_observed_abs_bound)

    for node in ir.nodes:
        if node.kind != "poly":
            continue
        coeffs = list(node.attrs["coeffs"])
        if not coeffs:
            continue
        leading = float(coeffs[-1])
        if _scale_close(leading, 1.0):
            continue
        plan = _plan_downstream_affine_scale_absorption(ir, node.name)
        if plan is None:
            continue
        node.attrs["coeffs"] = [float(coeff) / leading for coeff in coeffs]
        node.attrs["degree"] = max(0, len(node.attrs["coeffs"]) - 1)
        node.attrs["depth"] = polynomial_depth(node.attrs["coeffs"])
        _apply_downstream_affine_scale_plan(ir, plan, factor=leading)
        node.meta["poly_monic_scale_plan"] = {
            "factor": leading,
            "target": plan.target_name,
            "bias_nodes": list(plan.bias_nodes),
        }

    for node in ir.nodes:
        if node.kind != "nonlinear" or len(node.inputs) != 1:
            continue
        input_node = node_map.get(node.inputs[0])
        if input_node is None:
            continue
        interval = _node_physical_interval(input_node)
        if interval is None:
            continue
        if _interval_within_bound(interval, target_abs_bound):
            node.attrs["fhe_fit_interval"] = _fit_interval_for_target_bound(target_abs_bound)
            continue

        plan = _plan_upstream_affine_absorption(ir, node.name)
        scale, shift = _normalization_affine_for_interval(
            interval,
            target_abs_bound=target_abs_bound,
            min_observed_abs_bound=min_observed_abs_bound,
        )
        shift_absorbable = _scale_close(shift, 0.0) or (
            plan is not None and (plan.root_kind == "batchnorm2d" or len(plan.bias_nodes) > 0)
        )
        if plan is not None and shift_absorbable:
            _apply_upstream_affine_plan(ir, plan, scale=scale, shift=shift)
            node.attrs["fhe_input_scale"] = float(node.attrs.get("fhe_input_scale", 1.0)) * scale
            node.attrs["fhe_input_shift"] = float(node.attrs.get("fhe_input_shift", 0.0)) * scale + shift
            node.attrs["fhe_fit_interval"] = _fit_interval_for_target_bound(target_abs_bound)
            node.meta["nonlinear_input_normalization"] = {
                "scale": scale,
                "shift": shift,
                "root": plan.root_name,
                "bias_nodes": list(plan.bias_nodes),
            }
            continue

        node.attrs["fhe_fit_interval"] = [float(interval[0]), float(interval[1])]

    for node in ir.nodes:
        if node.kind == "bootstrap":
            producer = node_map[node.inputs[0]]
            node.meta["logical_min"] = producer.meta.get("logical_min")
            node.meta["logical_max"] = producer.meta.get("logical_max")
            node.meta["logical_quantile_low"] = producer.meta.get("logical_quantile_low")
            node.meta["logical_quantile_high"] = producer.meta.get("logical_quantile_high")
            node.meta["min"] = producer.meta.get("min")
            node.meta["max"] = producer.meta.get("max")
            node.meta["quantile_low"] = producer.meta.get("quantile_low")
            node.meta["quantile_high"] = producer.meta.get("quantile_high")
            node.meta["fhe_value_scale"] = producer.meta.get("fhe_value_scale", 1.0)
            node.meta["fhe_value_shift"] = producer.meta.get("fhe_value_shift", 0.0)
            node.meta["fhe_range_normalized"] = producer.meta.get("fhe_range_normalized", False)

    return ir


def _maybe_fit_nonlinear(node, input_range: tuple[float, float] | None) -> dict[str, Any] | None:
    if node.kind != "nonlinear":
        return None

    requested_depth = int(node.attrs["depth"])
    fit_options = dict(node.attrs.get("fit_options") or {})
    input_scale = float(node.attrs.get("fhe_input_scale", 1.0))
    input_shift = float(node.attrs.get("fhe_input_shift", 0.0))
    output_scale = float(node.attrs.get("fhe_output_scale", 1.0))
    output_shift = float(node.attrs.get("fhe_output_shift", 0.0))
    fit_interval = node.attrs.get("fhe_fit_interval")
    if fit_interval is not None:
        minv, maxv = (float(fit_interval[0]), float(fit_interval[1]))
    elif input_range is not None:
        minv, maxv = (float(input_range[0]), float(input_range[1]))
    else:
        minv, maxv = (-1.0, 1.0)
    function = node.attrs["function"]
    if not (
        _scale_close(input_scale, 1.0)
        and _scale_close(input_shift, 0.0)
        and _scale_close(output_scale, 1.0)
        and _scale_close(output_shift, 0.0)
    ):
        function = lambda x: evaluate_scaled_nonlinear(
            node.attrs["function"],
            x,
            input_scale=input_scale,
            input_shift=input_shift,
            output_scale=output_scale,
            output_shift=output_shift,
        )
    try:
        approximation = fit_chebyshev_under_depth_budget(
            function,
            requested_depth=requested_depth,
            minv=minv,
            maxv=maxv,
            backend=fit_options.get("fit_backend", "fast"),
            grid_size=int(fit_options.get("fit_grid_size", 4097)),
            trim_tol=fit_options.get("fit_trim_tol", 1e-18),
            dps=int(fit_options.get("fit_dps", 100)),
        )
    except Exception:
        if fit_options:
            raise
        return None

    approximation["function_name"] = node.attrs.get("function_name")
    approximation["input_scale"] = input_scale
    approximation["input_shift"] = input_shift
    approximation["output_scale"] = output_scale
    approximation["output_shift"] = output_shift
    approximation["fit_options"] = deepcopy(fit_options)
    return approximation


def _diag_offsets_from_blocks(diag_blocks: dict[tuple[int, int], dict[int, list[float]]]) -> tuple[int, ...]:
    offsets = {int(diag) for block in diag_blocks.values() for diag in block}
    return tuple(sorted(offsets))


@lru_cache(maxsize=512)
def _find_best_n1(diag_offsets: tuple[int, ...], n_slots: int, ratio: int = 1) -> int:
    if not diag_offsets:
        return 1

    min_sum = float("inf")
    min_n1 = 1
    for n1 in range(1, n_slots + 1):
        bs = set()
        gs = set()
        for offset in diag_offsets:
            bs.add(offset % n1)
            gs.add((offset // n1) * n1)
        n_bs = sum(1 for value in bs if value != 0)
        n_gs = sum(1 for value in gs if value != 0)
        score = n_bs + (n_gs * ratio)
        if score < min_sum:
            min_sum = score
            min_n1 = n1
    return min_n1


def _linear_transform_counts(
    diag_blocks: dict[tuple[int, int], dict[int, list[float]]],
    t_rows: int,
    t_cols: int,
    n_slots: int,
    output_rotations: int,
) -> dict[str, int]:
    n1 = _find_best_n1(_diag_offsets_from_blocks(diag_blocks), n_slots, 1)
    pmult = sum(len(block) for block in diag_blocks.values())

    pre_rot = 0
    for by in range(t_cols):
        bs_set = set()
        for bx in range(t_rows):
            block = diag_blocks[(bx, by)]
            for offset in block:
                bs = int(offset) % n1
                if bs != 0:
                    bs_set.add(bs)
        pre_rot += len(bs_set)

    group_rot = 0
    cadd = 0
    for bx in range(t_rows):
        gs_counts: dict[int, int] = {}
        for by in range(t_cols):
            block = diag_blocks[(bx, by)]
            for offset in block:
                gs = ((int(offset) // n1) * n1) % n_slots
                gs_counts[gs] = gs_counts.get(gs, 0) + 1
        if gs_counts:
            cadd += sum(count - 1 for count in gs_counts.values())
            cadd += len(gs_counts) - 1
            group_rot += sum(1 for gs in gs_counts if gs != 0)

    rot = pre_rot + group_rot + (t_rows * output_rotations)
    cadd += t_rows * output_rotations
    return {
        "pmult": pmult,
        "rot": rot,
        "cadd": cadd,
        "padd": 0,
    }


def _build_bsgs_linear_plan(
    diag_blocks: dict[tuple[int, int], dict[int, list[float]]],
    t_rows: int,
    t_cols: int,
    n_slots: int,
) -> dict[str, Any]:
    n1 = _find_best_n1(_diag_offsets_from_blocks(diag_blocks), n_slots, 1)
    rows: list[list[dict[str, Any]]] = [[] for _ in range(t_rows)]
    v_bs: list[set[int]] = [set() for _ in range(t_cols)]

    for (bx, by), block in sorted(diag_blocks.items()):
        diags: list[dict[str, Any]] = []
        for offset in sorted(block):
            raw = np.asarray(block[offset], dtype=np.float64).reshape(-1)
            bs = int(offset) % n1
            gs = ((int(offset) // n1) * n1) % n_slots
            if bs != 0:
                v_bs[int(by)].add(bs)
            diags.append({
                "bs": int(bs),
                "gs": int(gs),
                "values": np.ascontiguousarray(np.roll(raw, gs), dtype=np.float64),
            })
        rows[int(bx)].append({
            "by": int(by),
            "diags": diags,
        })

    return {
        "n1": int(n1),
        "rows": rows,
        "v_bs": [sorted(values) for values in v_bs],
    }


def _build_grouped_lattigo_linear_plan(
    diag_blocks: dict[tuple[int, int], dict[int, list[float]]],
    t_rows: int,
    t_cols: int,
    n_slots: int,
) -> dict[str, Any]:
    plan = _build_bsgs_linear_plan(diag_blocks, t_rows, t_cols, n_slots)
    grouped_rows: list[list[dict[str, Any]]] = []
    for row_blocks in plan["rows"]:
        groups: dict[int, list[dict[str, Any]]] = {}
        for block in row_blocks:
            by = int(block["by"])
            for diag in block["diags"]:
                gs = int(diag["gs"])
                groups.setdefault(gs, []).append({
                    "by": by,
                    "bs": int(diag["bs"]),
                    "values": np.ascontiguousarray(np.asarray(diag["values"], dtype=np.float64).reshape(-1)),
                })
        grouped_rows.append([
            {
                "gs": int(gs),
                "terms": groups[gs],
            }
            for gs in sorted(groups)
        ])

    return {
        "n1": int(plan["n1"]),
        "t_rows": int(t_rows),
        "t_cols": int(t_cols),
        "v_bs": [[int(v) for v in values] for values in plan["v_bs"]],
        "rows": grouped_rows,
    }


def _flatten_grouped_lattigo_linear_plan(
    plan: Mapping[str, Any],
    *,
    level_q: int,
    output_rotations: int,
) -> tuple[dict[str, Any], np.ndarray]:
    flat_parts: list[np.ndarray] = []
    rows_spec: list[dict[str, Any]] = []
    data_offset = 0
    for row in plan["rows"]:
        groups_spec: list[dict[str, Any]] = []
        for group in row:
            terms_spec: list[dict[str, Any]] = []
            for term in group["terms"]:
                values = np.ascontiguousarray(np.asarray(term["values"], dtype=np.float64).reshape(-1))
                flat_parts.append(values)
                terms_spec.append({
                    "by": int(term["by"]),
                    "bs": int(term["bs"]),
                    "data_offset": int(data_offset),
                })
                data_offset += int(values.size)
            groups_spec.append({
                "gs": int(group["gs"]),
                "terms": terms_spec,
            })
        rows_spec.append({"groups": groups_spec})

    spec = {
        "level_q": int(level_q),
        "output_rotations": int(output_rotations),
        "n1": int(plan["n1"]),
        "t_rows": int(plan["t_rows"]),
        "t_cols": int(plan["t_cols"]),
        "v_bs": [[int(v) for v in values] for values in plan["v_bs"]],
        "rows": rows_spec,
    }
    flat_data = (
        np.ascontiguousarray(np.concatenate(flat_parts), dtype=np.float64)
        if flat_parts
        else np.zeros((0,), dtype=np.float64)
    )
    return spec, flat_data


def _iter_flattened_grouped_lattigo_row_plans(
    plan: Mapping[str, Any],
    *,
    level_q: int,
    output_rotations: int,
):
    base = {
        "n1": int(plan["n1"]),
        "t_cols": int(plan["t_cols"]),
        "v_bs": [[int(v) for v in values] for values in plan["v_bs"]],
    }
    for row_idx, row in enumerate(plan["rows"]):
        row_plan = {
            **base,
            "t_rows": 1,
            "rows": [row],
        }
        row_spec, row_data = _flatten_grouped_lattigo_linear_plan(
            row_plan,
            level_q=level_q,
            output_rotations=output_rotations,
        )
        yield int(row_idx), row_spec, row_data


def _grouped_lattigo_linear_profile(
    diag_blocks: dict[tuple[int, int], dict[int, list[float]]],
    t_rows: int,
    t_cols: int,
    n_slots: int,
    output_rotations: int,
) -> dict[str, int]:
    plan = _build_grouped_lattigo_linear_plan(diag_blocks, t_rows, t_cols, n_slots)
    rows_executed = len(plan["rows"])
    groups_executed = sum(len(row) for row in plan["rows"])
    nonzero_groups_executed = sum(
        1
        for row in plan["rows"]
        for group in row
        if int(group["gs"]) != 0
    )
    terms_executed = sum(
        len(group["terms"])
        for row in plan["rows"]
        for group in row
    )
    pre_rotations_executed = sum(len(values) for values in plan["v_bs"])
    return {
        "lintrans_rows_executed": int(rows_executed),
        "lintrans_groups_executed": int(groups_executed),
        "lintrans_nonzero_groups_executed": int(nonzero_groups_executed),
        "lintrans_terms_executed": int(terms_executed),
        "lintrans_pre_rotations_executed": int(pre_rotations_executed),
        "lintrans_output_rotations_executed": int(rows_executed * int(output_rotations)),
        "lintrans_row_finalizations_executed": int(rows_executed),
    }


def _linear_transform_runtime_counts(
    diag_blocks: dict[tuple[int, int], dict[int, list[float]]],
    t_rows: int,
    t_cols: int,
    n_slots: int,
    output_rotations: int,
) -> dict[str, int]:
    counts = _linear_transform_counts(diag_blocks, t_rows, t_cols, n_slots, output_rotations)
    return {
        "ptxt_ctxt_add": int(counts.get("padd", 0)),
        "ptxt_ctxt_mul": int(counts.get("pmult", 0)),
        "ctxt_ctxt_add": int(counts.get("cadd", 0)),
        "ctxt_ctxt_mul": int(counts.get("cmult", 0)),
        "rotations": int(counts.get("rot", 0)),
        "bootstraps": 0,
    }


def _signed_sum_add_count(weights: list[int]) -> int:
    wsum = sum(weights)
    negate = 0 if wsum >= 0 else 1
    pools = [0, 0]
    for weight in weights:
        if weight == 1:
            pools[0 ^ negate] += 1
        elif weight == -1:
            pools[1 ^ negate] += 1

    paired = min(pools[0], pools[1])
    adds = paired
    remaining_pos = pools[0] - paired
    partials = paired + (remaining_pos // 2) + (remaining_pos % 2)
    if partials > 0:
        adds += partials - 1
    if negate == 1 and partials > 0:
        adds += 1
    return adds


def _to_cost_events(counts: dict[str, int]) -> tuple[CostEvent, ...]:
    events = []
    for op in ("pmult", "rot", "cadd", "padd"):
        count = int(counts.get(op, 0))
        if count > 0:
            events.append(CostEvent(op=op, level_offset=0, count=count))
    return tuple(events)


def _build_node_cost_model(
    node,
    in_layout: Layout | None,
    out_layout: Layout,
    method: DiagMethod,
    n_slots: int,
    artifact_payload: dict[str, Any] | None,
    input_range: tuple[float, float] | None = None,
) -> NodeCostModel:
    if node.kind == "add":
        count = _ciphertext_count(out_layout, n_slots)
        return NodeCostModel(kind="add", events=(CostEvent("cadd", 0, count),), levels_consumed=0)

    if node.kind == "bias_add":
        count = _ciphertext_count(out_layout, n_slots)
        return NodeCostModel(kind="bias_add", events=(CostEvent("padd", 0, count),), levels_consumed=0)

    if node.kind == "avgpool2d" and method == DiagMethod.AVGPOOLADD:
        count = _ciphertext_count(out_layout, n_slots)
        return NodeCostModel(
            kind="avgpooladd",
            events=(CostEvent("cadd", 0, count),),
            levels_consumed=0,
            note="sum-only avgpool with divisor absorbed into a neighboring affine transform",
        )

    if node.kind == "batchnorm2d":
        count = _ciphertext_count(out_layout, n_slots)
        return NodeCostModel(
            kind="batchnorm2d",
            events=(CostEvent("pmult", 0, count), CostEvent("padd", 0, count)),
            levels_consumed=1,
            note="approximate: batchnorm modeled as per-ciphertext plaintext affine transform",
        )

    if node.kind == "poly":
        depth = int(node.attrs["depth"])
        return NodeCostModel(
            kind="poly",
            events=tuple(CostEvent("cmult", offset, 1) for offset in range(depth)),
            levels_consumed=depth,
            note=f"exact polynomial evaluation with degree={node.attrs['degree']}",
        )

    if node.kind == "nonlinear":
        approximation = _maybe_fit_nonlinear(node, input_range)
        if approximation is not None:
            node.attrs["approximation"] = approximation
            depth = int(approximation["total_depth"])
            note = (
                "approximate: nonlinear cost modeled as one ciphertext multiplication per consumed "
                f"level; fitted Chebyshev degree={approximation['degree']}"
            )
        else:
            depth = int(node.attrs["depth"])
            note = "approximate: nonlinear cost modeled as one ciphertext multiplication per consumed level"
        return NodeCostModel(
            kind="nonlinear",
            events=tuple(CostEvent("cmult", offset, 1) for offset in range(depth)),
            levels_consumed=depth,
            note=note,
        )

    if method in {DiagMethod.TOEPLITZ, DiagMethod.AVGPOOL, DiagMethod.FC} and artifact_payload is not None:
        counts = _linear_transform_counts(
            artifact_payload["diags"],
            int(artifact_payload["T_rows"]),
            int(artifact_payload["T_cols"]),
            n_slots,
            int(artifact_payload["output_rotations"]),
        )
        return NodeCostModel(kind=method.value, events=_to_cost_events(counts), levels_consumed=1)

    if method == DiagMethod.WINOGRAD2233 and artifact_payload is not None:
        t_rows = int(artifact_payload["T_rows"])
        t_cols = int(artifact_payload["T_cols"])
        ts_out = int(artifact_payload["Ht"]) * int(artifact_payload["Wt"])

        counts = {"pmult": 0, "rot": 0, "cadd": 0, "padd": 0}
        i2c_offset = artifact_payload["i2c_offset"]
        counts["rot"] += t_cols * sum(1 for row in i2c_offset for off in row if int(off) != 0)
        counts["cadd"] += t_cols * sum(
            _signed_sum_add_count([int(value) for value in row])
            for row in artifact_payload["B_kron"]
        )
        for diags in artifact_payload["diagss"]:
            diags_counts = _linear_transform_counts(diags, t_rows, t_cols, n_slots, 0)
            for op, value in diags_counts.items():
                counts[op] += value
        counts["cadd"] += t_rows * sum(
            _signed_sum_add_count([int(value) for value in row])
            for row in artifact_payload["A_kron"]
        )
        output_rotations = int(artifact_payload["output_rotations"])
        counts["rot"] += (ts_out * t_rows) * output_rotations
        counts["cadd"] += (ts_out * t_rows) * output_rotations
        return NodeCostModel(kind="winograd2233", events=_to_cost_events(counts), levels_consumed=1)

    return NodeCostModel(kind=node.kind, events=(), levels_consumed=0)


def _compile_node_artifact(
    node,
    in_layout: Layout | None,
    out_layout: Layout,
    method: DiagMethod,
    n_slots: int,
) -> dict[str, Any] | None:
    if node.kind == "conv2d":
        if in_layout is None:
            raise ValueError(f"conv2d node {node.name} is missing input layout")
        weight = node.attrs["weight"].detach().cpu().numpy()
        stride = _normalize_hw_pair(node.attrs["stride"], name=f"{node.name} stride")
        if stride[0] != stride[1]:
            raise NotImplementedError(f"Non-square conv stride is not supported, got {stride}")
        r, s = _normalize_hw_pair(node.attrs["kernel_size"], name=f"{node.name} kernel_size")
        if method == DiagMethod.TOEPLITZ:
            return toeplitz_diagonalize(in_layout, out_layout, r, s, stride[0], weight, n_slots=n_slots)
        if method == DiagMethod.WINOGRAD2233:
            return winograd2233_diagonalize(in_layout, out_layout, r, s, stride[0], weight, n_slots=n_slots)
        return None

    if node.kind == "avgpool2d":
        if in_layout is None:
            raise ValueError(f"avgpool2d node {node.name} is missing input layout")
        if method == DiagMethod.AVGPOOLADD:
            return None
        kernel_size = _normalize_hw_pair(node.attrs["kernel_size"], name=f"{node.name} kernel_size")
        stride = _normalize_hw_pair(node.attrs["stride"], name=f"{node.name} stride")
        padding = _normalize_nonnegative_hw_pair(node.attrs["padding"], name=f"{node.name} padding")
        if stride[0] != stride[1]:
            raise NotImplementedError(f"Non-square avgpool stride is not supported, got {stride}")
        payload = avgpool_diagonalize(
            in_layout,
            out_layout,
            kernel_size[0],
            kernel_size[1],
            stride[0],
            padding=padding,
            n_slots=n_slots,
        )
        scale_factor = float(node.attrs.get("fhe_scale_factor", 1.0))
        if not _scale_close(scale_factor, 1.0):
            payload["diags"] = _scale_diagonal_blocks(payload["diags"], scale_factor)
        return payload

    if node.kind == "linear":
        if in_layout is None:
            raise ValueError(f"linear node {node.name} is missing input layout")
        weight = node.attrs["weight"].detach().cpu().numpy()
        return fc_diagonalize(in_layout, out_layout, weight, n_slots=n_slots)

    return None


def _attach_cost_model(node, cost_model: NodeCostModel, benchmark: CostBenchmark | None) -> None:
    node.meta["_cost_model_obj"] = cost_model
    node.meta["cost_model"] = cost_model.to_dict()
    node.meta["levels_consumed"] = cost_model.levels_consumed
    if benchmark is not None:
        node.meta["query"] = _make_query_fn(cost_model, benchmark)


def _node_query_exact(node, level: int, benchmark: CostBenchmark) -> float:
    cost_model = node.meta.get("_cost_model_obj")
    if not isinstance(cost_model, NodeCostModel):
        raise TypeError(f"node {node.name} is missing an attached NodeCostModel object")
    return cost_model.query_exact(int(level), benchmark)


def _bootstrap_cost_model_for_shape(
    shape: Any,
    n_slots: int,
    *,
    layout: Layout | None = None,
) -> NodeCostModel:
    count = (
        _ciphertext_count(layout, n_slots)
        if layout is not None
        else _ciphertext_count_from_shape(shape, n_slots)
    )
    return NodeCostModel(
        kind="bootstrap",
        events=(CostEvent("bootstrap", 0, count),),
        levels_consumed=0,
    )


def _drop_levels_cost_model(levels: int) -> NodeCostModel:
    return NodeCostModel(
        kind="drop_levels",
        events=(),
        levels_consumed=int(levels),
        note=f"explicit ciphertext level drop by {int(levels)}",
    )


def _bootstrap_transition_cost(node, benchmark: CostBenchmark, n_slots: int) -> float:
    best = node.best_algorithm
    if best is not None:
        return _ciphertext_count(best[0], n_slots) * benchmark.lookup("bootstrap", 1)
    shape = node.meta.get("shape")
    if shape is None:
        raise ValueError(f"Cannot infer bootstrap cost for node {node.name} without shape or layout")
    return _ciphertext_count_from_shape(shape, n_slots) * benchmark.lookup("bootstrap", 1)


def _block_bootstrap_transitions(
    block: TransferBlock,
    *,
    entry_level: int,
    bootstrap_restore_level: int,
    allow_bootstrap: bool,
    node_map: dict[str, Any],
    benchmark: CostBenchmark,
    n_slots: int,
) -> dict[int, tuple[float, tuple[PlacementAction, ...], tuple[ExecutionRecord, ...]]]:
    block_nodes = block.nodes
    block_set = set(block_nodes)
    sink_name = block.exit

    last_use: dict[str, int] = {}
    for idx, node_name in enumerate(block_nodes):
        for pre in node_map[node_name].inputs:
            if pre == block.entry or pre in block_set:
                last_use[pre] = idx

    states: dict[tuple[tuple[str, int], ...], float] = {
        _freeze_level_state({block.entry: entry_level}): 0.0
    }
    state_actions: dict[tuple[tuple[str, int], ...], tuple[PlacementAction, ...]] = {
        _freeze_level_state({block.entry: entry_level}): ()
    }
    state_records: dict[tuple[tuple[str, int], ...], tuple[ExecutionRecord, ...]] = {
        _freeze_level_state({block.entry: entry_level}): ()
    }

    for idx, node_name in enumerate(block_nodes):
        node = node_map[node_name]
        next_states: dict[tuple[tuple[str, int], ...], float] = {}
        next_actions: dict[tuple[tuple[str, int], ...], tuple[PlacementAction, ...]] = {}
        next_records: dict[tuple[tuple[str, int], ...], tuple[ExecutionRecord, ...]] = {}

        for frozen_state, prefix_cost in states.items():
            live = dict(frozen_state)
            if any(pre not in live for pre in node.inputs):
                continue

            unique_inputs: list[str] = []
            seen_inputs: set[str] = set()
            for pre in node.inputs:
                if pre in seen_inputs:
                    continue
                seen_inputs.add(pre)
                unique_inputs.append(pre)
            bootstrap_candidates = (
                [
                    pre
                    for pre in unique_inputs
                    if live[pre] == 1 and bootstrap_restore_level > 1
                ]
                if allow_bootstrap
                else []
            )

            for mask in range(1 << len(bootstrap_candidates)):
                adjusted_live = dict(live)
                extra_cost = 0.0
                local_actions = list(state_actions[frozen_state])
                for bit, pre in enumerate(bootstrap_candidates):
                    if (mask >> bit) & 1 == 0:
                        continue
                    pre_level = adjusted_live[pre]
                    adjusted_live[pre] = bootstrap_restore_level
                    extra_cost += _bootstrap_transition_cost(node_map[pre], benchmark, n_slots)
                    local_actions.append(
                        PlacementAction(
                            before_node=node_name,
                            tensor=pre,
                            input_level_before_drop=pre_level,
                        )
                    )

                levels_consumed = _node_levels_consumed(node)
                available_level = (
                    min(adjusted_live[pre] for pre in node.inputs)
                    if node.kind == "add"
                    else adjusted_live[node.inputs[0]]
                )

                for start_level in range(available_level + 1):
                    op_cost = _node_query_exact(node, start_level, benchmark)
                    if math.isinf(op_cost):
                        continue

                    out_level = start_level if levels_consumed == 0 else start_level - levels_consumed
                    if out_level < 0:
                        continue

                    new_live = dict(adjusted_live)
                    for pre in node.inputs:
                        if last_use.get(pre) == idx:
                            new_live.pop(pre, None)
                    if node_name == sink_name or last_use.get(node_name, -1) > idx:
                        new_live[node_name] = out_level

                    key = _freeze_level_state(new_live)
                    total = prefix_cost + extra_cost + op_cost
                    if key not in next_states or total < next_states[key]:
                        next_states[key] = total
                        next_actions[key] = tuple(local_actions)
                        next_records[key] = state_records[frozen_state] + (
                            ExecutionRecord(
                                node=node_name,
                                execution_level=start_level,
                                output_level=out_level,
                                available_level=available_level,
                            ),
                        )

        states = next_states
        state_actions = next_actions
        state_records = next_records
        if not states:
            return {}

    out: dict[int, tuple[float, tuple[PlacementAction, ...], tuple[ExecutionRecord, ...]]] = {}
    for frozen_state, total_cost in states.items():
        live = dict(frozen_state)
        exit_level = live.get(sink_name)
        if exit_level is None:
            continue
        prev = out.get(exit_level)
        if prev is None or total_cost < prev[0]:
            out[exit_level] = (total_cost, state_actions[frozen_state], state_records[frozen_state])
    return out


def _plan_bootstrap_actions(
    *,
    blocks: list[TransferBlock],
    node_map: dict[str, Any],
    benchmark: CostBenchmark,
    n_slots: int,
    max_source_level: int,
    bootstrap_restore_level: int,
    allow_bootstrap: bool,
    required_exit_level: int | None = None,
) -> tuple[int, float, tuple[PlacementAction, ...], tuple[ExecutionRecord, ...]]:
    best_plan: tuple[int, float, tuple[PlacementAction, ...], tuple[ExecutionRecord, ...]] | None = None

    for source_level in range(max_source_level + 1):
        dp: dict[int, tuple[float, tuple[PlacementAction, ...], tuple[ExecutionRecord, ...]]] = {
            source_level: (0.0, (), ())
        }
        feasible = True
        for block in blocks:
            next_dp: dict[int, tuple[float, tuple[PlacementAction, ...], tuple[ExecutionRecord, ...]]] = {}
            for entry_level, (prefix_cost, prefix_actions, prefix_records) in dp.items():
                transitions = _block_bootstrap_transitions(
                    block,
                    entry_level=entry_level,
                    bootstrap_restore_level=bootstrap_restore_level,
                    allow_bootstrap=allow_bootstrap,
                    node_map=node_map,
                    benchmark=benchmark,
                    n_slots=n_slots,
                )
                for exit_level, (local_cost, local_actions, local_records) in transitions.items():
                    total = prefix_cost + local_cost
                    combined_actions = prefix_actions + local_actions
                    combined_records = prefix_records + local_records
                    prev = next_dp.get(exit_level)
                    if prev is None or total < prev[0]:
                        next_dp[exit_level] = (total, combined_actions, combined_records)
            if not next_dp:
                feasible = False
                break
            dp = next_dp

        if not feasible or not dp:
            continue

        filtered_dp = (
            {
                level: payload
                for level, payload in dp.items()
                if level == required_exit_level
            }
            if required_exit_level is not None
            else dp
        )
        if not filtered_dp:
            continue

        exit_level, (total_cost, actions, records) = min(filtered_dp.items(), key=lambda item: item[1][0])
        candidate = (source_level, total_cost, actions, records)
        if best_plan is None or candidate[1] < best_plan[1]:
            best_plan = candidate

    if best_plan is None:
        mode = "bootstrap-aware" if allow_bootstrap else "bootstrap-free"
        suffix = "" if required_exit_level is None else f" with required exit level {required_exit_level}"
        raise RuntimeError(f"No feasible {mode} level plan found for any source level{suffix}")
    return best_plan


def _insert_bootstrap_nodes(
    ir,
    *,
    actions: tuple[PlacementAction, ...],
    restore_level: int,
    benchmark: CostBenchmark,
    n_slots: int,
) -> Any:
    if not actions:
        return ir

    actions_by_node: dict[str, list[PlacementAction]] = defaultdict(list)
    for action in actions:
        actions_by_node[action.before_node].append(action)

    original_nodes = {node.name: node for node in ir.nodes}
    taken_names = set(original_nodes)
    current_version: dict[str, str] = {}
    new_nodes: list[IRNode] = []

    for node in ir.nodes:
        for action in actions_by_node.get(node.name, []):
            producer = original_nodes[action.tensor]
            bootstrap_input = current_version.get(action.tensor, action.tensor)
            bootstrap_name = _fresh_ir_name(f"{action.tensor}__bootstrap", taken_names)
            bootstrap_node = IRNode(
                name=bootstrap_name,
                kind="bootstrap",
                inputs=[bootstrap_input],
                attrs={"source_level": restore_level},
                meta=deepcopy(producer.meta),
                best_algorithm=producer.best_algorithm,
            )
            bootstrap_layout = None if bootstrap_node.best_algorithm is None else bootstrap_node.best_algorithm[0]
            cost_model = _bootstrap_cost_model_for_shape(
                bootstrap_node.meta["shape"],
                n_slots,
                layout=bootstrap_layout,
            )
            _attach_cost_model(bootstrap_node, cost_model, benchmark)
            bootstrap_node.meta["execution_level"] = 1
            bootstrap_node.meta["output_level"] = restore_level
            bootstrap_node.meta["input_level_before_drop"] = action.input_level_before_drop
            new_nodes.append(bootstrap_node)
            current_version[action.tensor] = bootstrap_name

        cloned = deepcopy(node)
        cloned.inputs = [current_version.get(name, name) for name in cloned.inputs]
        new_nodes.append(cloned)
        current_version[node.name] = cloned.name

    outputs = [current_version.get(name, name) for name in ir.outputs]
    return type(ir)(nodes=new_nodes, outputs=outputs)


def _insert_drop_level_nodes(
    ir,
    *,
    benchmark: CostBenchmark | None,
) -> Any:
    original_nodes = {node.name: node for node in ir.nodes}
    taken_names = set(original_nodes)
    new_nodes: list[IRNode] = []

    for node in ir.nodes:
        cloned = deepcopy(node)
        if node.inputs and isinstance(node.meta.get("execution_level"), int):
            edge_rewrites: dict[str, str] = {}
            for input_name in node.inputs:
                if input_name in edge_rewrites:
                    continue
                producer = original_nodes[input_name]
                producer_level = producer.meta.get("output_level")
                consumer_level = node.meta.get("execution_level")
                if not isinstance(producer_level, int):
                    continue
                if producer_level <= consumer_level:
                    continue

                levels = producer_level - consumer_level
                drop_name = _fresh_ir_name(f"{input_name}__drop_levels", taken_names)
                drop_node = IRNode(
                    name=drop_name,
                    kind="drop_levels",
                    inputs=[input_name],
                    attrs={"levels": levels},
                    meta=deepcopy(producer.meta),
                    best_algorithm=producer.best_algorithm,
                )
                _attach_cost_model(drop_node, _drop_levels_cost_model(levels), benchmark)
                drop_node.meta["execution_level"] = producer_level
                drop_node.meta["output_level"] = consumer_level
                drop_node.meta["available_level"] = producer_level
                new_nodes.append(drop_node)
                edge_rewrites[input_name] = drop_name

            cloned.inputs = [edge_rewrites.get(input_name, input_name) for input_name in node.inputs]
        new_nodes.append(cloned)

    return type(ir)(nodes=new_nodes, outputs=list(ir.outputs))


def _num_diags_cache_path() -> Path:
    override = os.environ.get("WISE_NUM_DIAGS_CACHE")
    if override:
        return Path(override).expanduser().resolve()
    return _project_root() / ".wise_num_diags_cache.sqlite3"


@lru_cache(maxsize=1)
def _num_diags_cache_connection() -> sqlite3.Connection:
    path = _num_diags_cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS num_diags_cache (
            job_key TEXT PRIMARY KEY,
            cost INTEGER NOT NULL
        )
        """
    )
    return conn


def _layout_payload(layout: Layout) -> dict[str, Any]:
    return {
        "C": layout.C,
        "H": layout.H,
        "W": layout.W,
        "C_real": layout.C_real,
        "H_real": layout.H_real,
        "W_real": layout.W_real,
        "batchsize": list(layout.batchsize),
        "tilesize": list(layout.tilesize),
        "gap": list(layout.gap),
    }


def _job_cache_key(job: NumDiagsJob, n_slots: int) -> str:
    payload = {
        "schema_version": NUM_DIAGS_CACHE_SCHEMA_VERSION,
        "n_slots": n_slots,
        "method": job.method.value,
        "kernel_size": list(job.kernel_size),
        "stride": job.stride,
        "in_layout": _layout_payload(job.in_layout),
        "out_layout": _layout_payload(job.out_layout),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _scaled_search_cost(job: NumDiagsJob, raw_cost: int) -> int:
    if job.method in {DiagMethod.TOEPLITZ, DiagMethod.FC, DiagMethod.AVGPOOL, DiagMethod.AVGPOOLADD}:
        return int(raw_cost)
    if job.method == DiagMethod.WINOGRAD2233:
        return int(raw_cost) * 16
    if job.method in {DiagMethod.WINOGRAD2255, DiagMethod.WINOGRAD4433}:
        return int(raw_cost) * 36
    raise ValueError(f"Unsupported search cost scaling for method {job.method}")


def _cached_num_diags_batch(
    jobs: list[NumDiagsJob],
    n_slots: int,
    num_workers: int,
    stats: dict[str, int] | None = None,
) -> list[int]:
    if not jobs:
        return []

    conn = _num_diags_cache_connection()
    key_to_job: dict[str, NumDiagsJob] = {}
    key_to_indexes: dict[str, list[int]] = defaultdict(list)
    for idx, job in enumerate(jobs):
        key = _job_cache_key(job, n_slots)
        key_to_job.setdefault(key, job)
        key_to_indexes[key].append(idx)

    results: list[int | None] = [None] * len(jobs)
    cached_costs: dict[str, int] = {}
    for key in key_to_job:
        row = conn.execute(
            "SELECT cost FROM num_diags_cache WHERE job_key = ?",
            (key,),
        ).fetchone()
        if row is None:
            continue
        cached_costs[key] = int(row[0])

    miss_keys = [key for key in key_to_job if key not in cached_costs]
    if stats is not None:
        stats["hits"] = stats.get("hits", 0) + (len(key_to_job) - len(miss_keys))
        stats["misses"] = stats.get("misses", 0) + len(miss_keys)

    if miss_keys:
        miss_jobs = [key_to_job[key] for key in miss_keys]
        raw_miss_costs = num_diags_batch(miss_jobs, n_slots, num_workers)
        miss_costs = [_scaled_search_cost(job, raw_cost) for job, raw_cost in zip(miss_jobs, raw_miss_costs)]
        conn.executemany(
            "INSERT OR REPLACE INTO num_diags_cache(job_key, cost) VALUES (?, ?)",
            [(key, cost) for key, cost in zip(miss_keys, miss_costs)],
        )
        conn.commit()
        if stats is not None:
            stats["stores"] = stats.get("stores", 0) + len(miss_keys)
        for key, cost in zip(miss_keys, miss_costs):
            cached_costs[key] = cost

    for key, indexes in key_to_indexes.items():
        cost = cached_costs[key]
        for idx in indexes:
            results[idx] = cost

    if any(cost is None for cost in results):
        raise RuntimeError("num_diags cache did not populate all requested jobs")
    return [int(cost) for cost in results]


def _shape_to_bchw(shape: Any) -> tuple[int, int, int, int]:
    dims = tuple(int(v) for v in shape)
    if len(dims) == 4:
        return dims
    if len(dims) == 2:
        b, c = dims
        return b, c, 1, 1
    raise NotImplementedError(f"Only 2D/4D tensor shapes are supported for layout search, got {dims}")


def _normalize_hw_pair(value: Any, *, name: str) -> tuple[int, int]:
    if isinstance(value, int):
        pair = (value, value)
    else:
        pair = tuple(int(v) for v in value)
        if len(pair) != 2:
            raise ValueError(f"{name} must be an int or length-2 sequence, got {value!r}")

    if pair[0] <= 0 or pair[1] <= 0:
        raise ValueError(f"{name} values must be > 0, got {pair}")
    return pair


def _normalize_nonnegative_hw_pair(value: Any, *, name: str) -> tuple[int, int]:
    if isinstance(value, int):
        pair = (value, value)
    else:
        pair = tuple(int(v) for v in value)
        if len(pair) != 2:
            raise ValueError(f"{name} must be an int or length-2 sequence, got {value!r}")

    if pair[0] < 0 or pair[1] < 0:
        raise ValueError(f"{name} values must be >= 0, got {pair}")
    return pair


def _is_zero_cost_avgpool_pair(in_layout: Layout, out_layout: Layout, stride: int) -> bool:
    return (
        in_layout.C == out_layout.C
        and in_layout.C_real == out_layout.C_real
        and in_layout.H == stride * out_layout.H
        and in_layout.W == stride * out_layout.W
        and in_layout.H_real == stride * out_layout.H_real
        and in_layout.W_real == stride * out_layout.W_real
        and in_layout.tilesize
        == (stride * out_layout.tilesize[0], stride * out_layout.tilesize[1])
    )


def _build_ir_users(ir, *, include_graph_outputs: bool = False) -> dict[str, list[str]]:
    users: dict[str, list[str]] = {node.name: [] for node in ir.nodes}
    for node in ir.nodes:
        for input_name in node.inputs:
            users.setdefault(input_name, []).append(node.name)
    if include_graph_outputs:
        for output_name in ir.outputs:
            users.setdefault(output_name, []).append(f"__graph_output__:{output_name}")
    return users


def _plan_upstream_affine_absorption(ir, target_name: str) -> UpstreamAffinePlan | None:
    node_map = {node.name: node for node in ir.nodes}
    users = _build_ir_users(ir, include_graph_outputs=True)
    target = node_map.get(target_name)
    if target is None:
        raise KeyError(f"Unknown target node {target_name!r}")
    if len(target.inputs) != 1:
        return None

    bias_nodes: list[str] = []
    current_name = target.inputs[0]
    while True:
        current = node_map.get(current_name)
        if current is None:
            return None
        if len(users.get(current.name, [])) != 1:
            return None
        if current.kind == "bias_add":
            if len(current.inputs) != 1:
                return None
            bias_nodes.append(current.name)
            current_name = current.inputs[0]
            continue
        if current.kind in {"conv2d", "linear", "batchnorm2d"}:
            return UpstreamAffinePlan(
                target_name=target_name,
                root_name=current.name,
                root_kind=current.kind,
                bias_nodes=tuple(bias_nodes),
            )
        return None


def _plan_downstream_affine_scale_absorption(ir, source_name: str) -> DownstreamAffinePlan | None:
    node_map = {node.name: node for node in ir.nodes}
    users = _build_ir_users(ir, include_graph_outputs=True)
    if source_name not in node_map:
        raise KeyError(f"Unknown source node {source_name!r}")

    bias_nodes: list[str] = []
    current_name = source_name
    while True:
        next_names = users.get(current_name, [])
        if len(next_names) != 1:
            return None
        current = node_map[next_names[0]]
        if current.kind == "bias_add":
            if len(current.inputs) != 1:
                return None
            bias_nodes.append(current.name)
            current_name = current.name
            continue
        if current.kind in {"conv2d", "linear", "batchnorm2d"}:
            return DownstreamAffinePlan(
                source_name=source_name,
                target_name=current.name,
                target_kind=current.kind,
                bias_nodes=tuple(bias_nodes),
            )
        return None


def _apply_upstream_affine_plan(
    ir,
    plan: UpstreamAffinePlan,
    *,
    scale: float,
    shift: float,
) -> None:
    node_map = {node.name: node for node in ir.nodes}
    root = node_map[plan.root_name]
    _scale_affine_output_root(root, scale)
    _compose_affine_range_meta(root, scale=scale, shift=0.0)

    for bias_name in plan.bias_nodes:
        bias_node = node_map[bias_name]
        _scale_tensor_attr(bias_node, "bias", scale)
        _compose_affine_range_meta(bias_node, scale=scale, shift=0.0)

    if plan.bias_nodes:
        target_bias = node_map[plan.bias_nodes[0]]
        if not _scale_close(shift, 0.0):
            target_bias.attrs["bias"] = target_bias.attrs["bias"].detach().clone() + float(shift)
            _compose_affine_range_meta(target_bias, scale=1.0, shift=shift)
    elif root.kind == "batchnorm2d" and not _scale_close(shift, 0.0):
        _shift_batchnorm_output(root, shift)
        _compose_affine_range_meta(root, scale=1.0, shift=shift)
    elif not _scale_close(shift, 0.0):
        raise ValueError(
            f"Cannot absorb non-zero shift into upstream root {plan.root_name} without a trailing bias node"
        )


def _apply_downstream_affine_scale_plan(
    ir,
    plan: DownstreamAffinePlan,
    *,
    factor: float,
) -> None:
    node_map = {node.name: node for node in ir.nodes}
    for bias_name in plan.bias_nodes:
        bias_node = node_map[bias_name]
        _scale_tensor_attr(bias_node, "bias", 1.0 / factor)
        _compose_affine_range_meta(bias_node, scale=1.0 / factor, shift=0.0)

    source = node_map[plan.source_name]
    _compose_affine_range_meta(source, scale=1.0 / factor, shift=0.0)

    target = node_map[plan.target_name]
    _scale_affine_input_root(target, factor)


def _avgpooladd_scale_factor(node) -> float | None:
    if node.kind != "avgpool2d":
        return None

    kernel_size = _normalize_hw_pair(node.attrs["kernel_size"], name=f"{node.name} kernel_size")
    stride = _normalize_hw_pair(node.attrs["stride"], name=f"{node.name} stride")
    padding = _normalize_nonnegative_hw_pair(node.attrs["padding"], name=f"{node.name} padding")
    divisor_override = node.attrs.get("divisor_override")

    if kernel_size[0] != kernel_size[1]:
        return None
    if stride[0] != stride[1]:
        return None
    if kernel_size != stride:
        return None
    if padding != (0, 0):
        return None
    if divisor_override is not None:
        return None

    return 1.0 / float(kernel_size[0] * kernel_size[1])


def _plan_avgpooladd_scale_absorption(ir, avgpool_name: str) -> AvgPoolAddScalePlan | None:
    node_map = {node.name: node for node in ir.nodes}
    users = _build_ir_users(ir)
    avgpool = node_map.get(avgpool_name)
    if avgpool is None:
        raise KeyError(f"Unknown avgpool node {avgpool_name!r}")

    factor = _avgpooladd_scale_factor(avgpool)
    if factor is None:
        return None

    forward_bias_nodes: list[str] = []
    current_name = avgpool.name
    while True:
        next_names = users.get(current_name, [])
        if len(next_names) != 1:
            break
        next_node = node_map[next_names[0]]
        if next_node.kind == "bias_add":
            forward_bias_nodes.append(next_node.name)
            current_name = next_node.name
            continue
        if next_node.kind in {"conv2d", "linear"}:
            return AvgPoolAddScalePlan(
                avgpool_name=avgpool.name,
                target_name=next_node.name,
                bias_nodes=tuple(forward_bias_nodes),
                factor=factor,
                direction="forward",
            )
        break

    backward_bias_nodes: list[str] = []
    if len(avgpool.inputs) != 1:
        return None
    current_name = avgpool.inputs[0]
    while True:
        current = node_map.get(current_name)
        if current is None:
            return None
        if len(users.get(current.name, [])) != 1:
            return None
        if current.kind == "bias_add":
            if len(current.inputs) != 1:
                return None
            backward_bias_nodes.append(current.name)
            current_name = current.inputs[0]
            continue
        if current.kind in {"conv2d", "linear"}:
            return AvgPoolAddScalePlan(
                avgpool_name=avgpool.name,
                target_name=current.name,
                bias_nodes=tuple(backward_bias_nodes),
                factor=factor,
                direction="backward",
            )
        return None


def _scale_tensor_attr(node, attr_name: str, factor: float) -> None:
    value = node.attrs.get(attr_name)
    if value is None:
        return
    node.attrs[attr_name] = value.detach().clone() * float(factor)


def _apply_avgpooladd_scale_plan(ir, plan: AvgPoolAddScalePlan) -> None:
    node_map = {node.name: node for node in ir.nodes}
    avgpool = node_map[plan.avgpool_name]
    target = node_map[plan.target_name]

    if plan.direction == "forward":
        for bias_name in plan.bias_nodes:
            _scale_tensor_attr(node_map[bias_name], "bias", 1.0 / plan.factor)
        _scale_tensor_attr(target, "weight", plan.factor)
    elif plan.direction == "backward":
        for bias_name in plan.bias_nodes:
            _scale_tensor_attr(node_map[bias_name], "bias", plan.factor)
        _scale_tensor_attr(target, "weight", plan.factor)
        _scale_tensor_attr(target, "bias", plan.factor)
    else:
        raise ValueError(f"Unsupported avgpooladd scale direction {plan.direction!r}")

    avgpool.attrs["fhe_scale_factor"] = 1.0
    avgpool.meta["avgpooladd_scale_plan"] = {
        "direction": plan.direction,
        "factor": plan.factor,
        "target": plan.target_name,
        "bias_nodes": list(plan.bias_nodes),
    }


def _realize_avgpooladd_methods(ir):
    for node in ir.nodes:
        if node.kind != "avgpool2d":
            continue
        best = node.best_algorithm
        if best is None or best[1] != DiagMethod.AVGPOOLADD:
            continue
        plan = _plan_avgpooladd_scale_absorption(ir, node.name)
        if plan is None:
            raise RuntimeError(
                f"avgpooladd selected for {node.name}, but its divisor cannot be absorbed into a neighboring affine node"
            )
        _apply_avgpooladd_scale_plan(ir, plan)
    return ir


def _next_power_of_two(value: int) -> int:
    if value <= 0:
        raise ValueError(f"value must be > 0, got {value}")
    return 1 << (value - 1).bit_length()


def _divisors(value: int) -> tuple[int, ...]:
    out = set()
    for i in range(1, math.isqrt(value) + 1):
        if value % i == 0:
            out.add(i)
            out.add(value // i)
    return tuple(sorted(out))


def _factor_triples(value: int) -> tuple[tuple[int, int, int], ...]:
    triples: list[tuple[int, int, int]] = []
    for a in _divisors(value):
        rem = value // a
        for b in _divisors(rem):
            triples.append((int(a), int(b), int(rem // b)))
    return tuple(triples)


def _round_up_to_multiple(value: int, multiple: int) -> int:
    if multiple <= 0:
        raise ValueError(f"multiple must be > 0, got {multiple}")
    return ((value + multiple - 1) // multiple) * multiple


def _is_linear_family_node(node, node_map: dict[str, Any]) -> bool:
    current = node
    while current is not None:
        if current.kind == "linear":
            return True
        if current.kind not in {"bias_add", "nonlinear", "poly", "bootstrap"} or len(current.inputs) != 1:
            return False
        current = node_map.get(current.inputs[0])
    return False


def _logical_layout_shapes_for_node(
    node,
    *,
    node_map: dict[str, Any],
    power_of_two_pad_non_fc: bool,
) -> tuple[tuple[int, int, int, int, int, int, int], ...]:
    b, c_real, h_real, w_real = _shape_to_bchw(node.meta["shape"])
    original = (b, c_real, h_real, w_real, c_real, h_real, w_real)
    if not power_of_two_pad_non_fc:
        return (original,)

    padded = (
        b,
        _next_power_of_two(c_real),
        _next_power_of_two(h_real),
        _next_power_of_two(w_real),
        c_real,
        h_real,
        w_real,
    )
    if not _is_linear_family_node(node, node_map):
        return (padded,)
    if padded == original:
        return (original,)
    return (original, padded)


def _node_layouts(
    node,
    *,
    node_map: dict[str, Any],
    power_of_two_pad_non_fc: bool,
) -> tuple[Layout, ...]:
    layouts: list[Layout] = []
    seen: set[Layout] = set()
    for b, c, h, w, c_real, h_real, w_real in _logical_layout_shapes_for_node(
        node,
        node_map=node_map,
        power_of_two_pad_non_fc=power_of_two_pad_non_fc,
    ):
        for layout in enumerate_layouts(
            B=b,
            C=c,
            H=h,
            W=w,
            C_real=c_real,
            H_real=h_real,
            W_real=w_real,
        ):
            if layout in seen:
                continue
            seen.add(layout)
            layouts.append(layout)
    return tuple(layouts)


def _infer_orion_gap_map(
    topo_order: Sequence[str],
    *,
    node_map: Mapping[str, Any],
) -> dict[str, tuple[int, int]]:
    gap_map: dict[str, tuple[int, int]] = {}
    for name in topo_order:
        node = node_map[name]
        if node.kind == "input" or len(node.inputs) == 0:
            gap_map[name] = (1, 1)
            continue

        parent_gaps = [gap_map[input_name] for input_name in node.inputs]
        base_gap = parent_gaps[0]
        if any(gap != base_gap for gap in parent_gaps[1:]):
            raise NotImplementedError(
                f"compile_orion requires identical heuristic gaps on multi-input node {name}, got {parent_gaps}"
            )

        if node.kind in {"conv2d", "avgpool2d"}:
            stride = _normalize_hw_pair(node.attrs["stride"], name=f"{name} stride")
            gap_map[name] = (base_gap[0] * stride[0], base_gap[1] * stride[1])
        elif node.kind in {"linear", "batchnorm2d", "bias_add", "nonlinear", "poly", "bootstrap", "drop_levels", "add"}:
            gap_map[name] = base_gap
        else:
            raise NotImplementedError(f"compile_orion does not support node kind {node.kind}")

    return gap_map


def _infer_orion_padded_channels(
    topo_order: Sequence[str],
    *,
    node_map: Mapping[str, Any],
    gap_map: Mapping[str, tuple[int, int]],
) -> dict[str, int]:
    padded_channels = {
        name: _round_up_to_multiple(
            _shape_to_bchw(node_map[name].meta["shape"])[1],
            math.prod(gap_map[name]),
        )
        for name in topo_order
    }

    same_channel_kinds = {
        "avgpool2d",
        "batchnorm2d",
        "bias_add",
        "nonlinear",
        "poly",
        "bootstrap",
        "drop_levels",
    }
    for name in reversed(topo_order):
        node = node_map[name]
        required_c = padded_channels[name]
        if node.kind in same_channel_kinds:
            if node.inputs:
                parent = node.inputs[0]
                padded_channels[parent] = max(padded_channels[parent], required_c)
            continue
        if node.kind == "add":
            for parent in node.inputs:
                padded_channels[parent] = max(padded_channels[parent], required_c)
            continue
        if node.kind in {"input", "conv2d", "linear"}:
            continue
        raise NotImplementedError(f"compile_orion does not support node kind {node.kind}")

    return padded_channels


def _node_layouts_orion(
    node,
    *,
    gap: tuple[int, int],
    padded_channels: int | None = None,
) -> tuple[Layout, ...]:
    b, c_real, h_real, w_real = _shape_to_bchw(node.meta["shape"])
    gap_prod = math.prod(gap)
    c = _round_up_to_multiple(c_real, gap_prod) if padded_channels is None else padded_channels
    if c < c_real:
        raise ValueError(f"padded_channels must be >= C_real, got {c} < {c_real}")
    if c % gap_prod != 0:
        raise ValueError(f"padded_channels must be divisible by gap product, got C={c}, gap={gap}")
    layouts: list[Layout] = []
    seen: set[Layout] = set()
    for batchsize in _factor_triples(b):
        layout = Layout(
            C=c,
            H=h_real,
            W=w_real,
            C_real=c_real,
            H_real=h_real,
            W_real=w_real,
            batchsize=batchsize,
            tilesize=(1, 1),
            gap=gap,
        )
        if layout in seen:
            continue
        seen.add(layout)
        layouts.append(layout)
    return tuple(layouts)


def _freeze_state(state: dict[str, Layout]) -> tuple[tuple[str, Layout], ...]:
    return tuple(sorted(state.items()))


def _prune_frontier_states(
    states: dict[tuple[tuple[str, Layout], ...], int],
    limit: int,
) -> dict[tuple[tuple[str, Layout], ...], int]:
    if len(states) <= limit:
        return states
    keep = sorted(states.items(), key=lambda item: item[1])[:limit]
    return dict(keep)


def _compose_transfer(input_costs: CostTable, transfer: TransferTable) -> CostTable:
    output_costs: CostTable = {}
    for in_layout, prefix_cost in input_costs.items():
        for out_layout, edge_cost in transfer.get(in_layout, {}).items():
            total = prefix_cost + edge_cost
            if out_layout not in output_costs or total < output_costs[out_layout]:
                output_costs[out_layout] = total
    return output_costs


def _compose_transfer_with_choice(
    input_costs: CostTable,
    transfer: TransferTable,
) -> tuple[CostTable, dict[Layout, Layout]]:
    output_costs: CostTable = {}
    choices: dict[Layout, Layout] = {}
    for in_layout, prefix_cost in input_costs.items():
        for out_layout, edge_cost in transfer.get(in_layout, {}).items():
            total = prefix_cost + edge_cost
            if out_layout not in output_costs or total < output_costs[out_layout]:
                output_costs[out_layout] = total
                choices[out_layout] = in_layout
    return output_costs, choices


def _callable_name(function: Callable[[torch.Tensor], torch.Tensor]) -> str:
    name = getattr(function, "__name__", None)
    if isinstance(name, str) and name:
        return name
    qualname = getattr(function, "__qualname__", None)
    if isinstance(qualname, str) and qualname:
        return qualname
    return function.__class__.__name__


class FHELinear(nn.Linear):
    """Torch-compatible linear layer with room for FHE metadata."""

    depth = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            batch, channels, height, width = x.shape
            flattened_features = channels * height * width
            if flattened_features != self.in_features:
                raise ValueError(
                    "FHELinear expected BCHW input with "
                    f"C*H*W={self.in_features}, got {tuple(x.shape)}"
                )
            x = x.reshape(batch, flattened_features)
        elif x.dim() == 2:
            if x.shape[1] != self.in_features:
                raise ValueError(
                    "FHELinear expected rank-2 input with "
                    f"last dimension {self.in_features}, got {tuple(x.shape)}"
                )
        else:
            raise ValueError(
                "FHELinear only supports rank-2 or rank-4 inputs, "
                f"got shape {tuple(x.shape)}"
            )
        return F.linear(x, self.weight, self.bias)


class FHEConv2d(nn.Conv2d):
    """Torch-compatible conv layer with room for FHE metadata."""

    depth = 1


class FHEAvgPool2d(nn.AvgPool2d):
    """Torch-compatible avgpool layer with room for FHE metadata."""

    depth = 0


class FHEBatchNorm2d(nn.BatchNorm2d):
    """Torch-compatible batch norm layer with room for FHE metadata."""

    depth = 0


class FHENonlinear(nn.Module):
    """Shape-preserving unary nonlinear with explicit FHE depth metadata."""

    def __init__(
        self,
        function: Callable[[torch.Tensor], torch.Tensor],
        depth: int,
        *,
        name: str | None = None,
        implementation: Any | None = None,
        fit_backend: str | None = None,
        fit_grid_size: int | None = None,
        fit_trim_tol: float | str | None = None,
        fit_dps: int | None = None,
        **options: Any,
    ) -> None:
        super().__init__()
        if not callable(function):
            raise TypeError(f"FHENonlinear expected a callable, got {type(function)}")

        depth = int(depth)
        if depth < 0:
            raise ValueError(f"FHENonlinear depth must be non-negative, got {depth}")

        self.function = function
        self.function_name = name or _callable_name(function)
        self.depth = depth
        self.implementation = deepcopy(implementation)
        self.fit_options: dict[str, Any] = {}
        if fit_backend is not None:
            normalized = str(fit_backend).lower()
            if normalized not in {"fast", "highprec"}:
                raise ValueError(
                    f"FHENonlinear fit_backend must be 'fast' or 'highprec', got {fit_backend!r}"
                )
            self.fit_options["fit_backend"] = normalized
        if fit_grid_size is not None:
            fit_grid_size = int(fit_grid_size)
            if fit_grid_size < 2:
                raise ValueError(f"FHENonlinear fit_grid_size must be >= 2, got {fit_grid_size}")
            self.fit_options["fit_grid_size"] = fit_grid_size
        if fit_trim_tol is not None:
            self.fit_options["fit_trim_tol"] = fit_trim_tol
        if fit_dps is not None:
            fit_dps = int(fit_dps)
            if fit_dps <= 0:
                raise ValueError(f"FHENonlinear fit_dps must be >= 1, got {fit_dps}")
            self.fit_options["fit_dps"] = fit_dps
        self.options = deepcopy(options)

    def extra_repr(self) -> str:
        parts = [f"name={self.function_name!r}", f"depth={self.depth}"]
        if self.implementation is not None:
            parts.append(f"implementation={self.implementation!r}")
        if self.fit_options:
            parts.append(f"fit_options={self.fit_options!r}")
        if self.options:
            parts.append(f"options={self.options!r}")
        return ", ".join(parts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.function(x)
        if not isinstance(y, torch.Tensor):
            raise TypeError(
                "FHENonlinear function must return a torch.Tensor, "
                f"got {type(y)}"
            )
        if y.shape != x.shape:
            raise ValueError(
                "FHENonlinear must preserve shape, "
                f"got input {tuple(x.shape)} and output {tuple(y.shape)}"
            )
        return y


class FHEPoly(nn.Module):
    """Exact polynomial evaluator with depth inferred from coefficients."""

    def __init__(
        self,
        coeffs: list[float | int] | tuple[float | int, ...],
        *,
        name: str | None = None,
    ) -> None:
        super().__init__()
        self.coeffs = trim_trailing_zero_coeffs(coeffs)
        self.degree = max(0, len(self.coeffs) - 1)
        self.depth = polynomial_depth(self.coeffs)
        self.function_name = name or "poly"

    def extra_repr(self) -> str:
        return (
            f"name={self.function_name!r}, degree={self.degree}, "
            f"depth={self.depth}, coeffs={self.coeffs!r}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return evaluate_polynomial(self.coeffs, x)

class FHEAdd(nn.Module):
    """Explicit add node that survives tracing more predictably."""

    depth = 0

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a + b


class FHEModel(nn.Module):
    """Convenience wrapper for models that will eventually target FHE backends."""

    def compile(
        self,
        *example_inputs: torch.Tensor,
        backend: Backend,
        batch_size: int | None = None,
        n_slots: int = 0,
        config_path: str | os.PathLike[str] | None = None,
        artifact_dir: str | os.PathLike[str] | None = None,
        allow_nonempty_artifacts: bool | None = None,
        _search_plans: tuple[tuple[str, str, bool], ...] | None = None,
    ):
        from ..api import CompiledModel, compile_model

        search_plans = (
            (
                ("original", "default", False),
                ("pow2_pad_non_fc", "default", True),
            )
            if _search_plans is None
            else _search_plans
        )

        resolved_n_slots, resolved_config_path = _resolve_compile_n_slots(
            backend=backend,
            n_slots=n_slots,
            config_path=config_path,
        )

        resolved_artifact_dir = _prepare_artifact_dir(
            artifact_dir,
            allow_nonempty_artifacts=allow_nonempty_artifacts,
        ) if backend is not Backend.TORCH else None

        if backend is Backend.TORCH:
            print("No compilation needed for PyTorch backend.")
        else:
            assert resolved_n_slots is not None
            print(f"Compiling for FHE backend... n_slots={resolved_n_slots}")

        base_cfg = compile_model(
            self,
            example_inputs=example_inputs,
            backend=backend,
            batch_size=batch_size,
        )
        base_cfg.n_slots = resolved_n_slots
        base_cfg.he_config_path = resolved_config_path
        base_cfg.artifact_dir = resolved_artifact_dir

        if backend is Backend.TORCH:
            return base_cfg

        he_cfg = None if resolved_config_path is None else load_he_config(resolved_config_path)
        benchmark = None if he_cfg is None else CostBenchmark.from_config_mapping(he_cfg.benchmark)
        max_source_level = None if he_cfg is None else he_cfg.max_level

        def clone_cfg(cfg: CompiledModel) -> CompiledModel:
            return CompiledModel(
                fx_module=cfg.fx_module,
                ir=deepcopy(cfg.ir),
                backend=cfg.backend,
                runner=cfg.runner,
                n_slots=cfg.n_slots,
                he_config_path=cfg.he_config_path,
                artifact_dir=cfg.artifact_dir,
                source_level=cfg.source_level,
                bootstrap_plan_cost=cfg.bootstrap_plan_cost,
                layout_search_cost=cfg.layout_search_cost,
                search_variant=cfg.search_variant,
            )

        def candidate_objective(cfg: CompiledModel) -> float:
            if cfg.bootstrap_plan_cost is not None:
                return float(cfg.bootstrap_plan_cost)
            if cfg.layout_search_cost is not None:
                return float(cfg.layout_search_cost)
            return float("inf")

        def graph_preprocess(cfg: CompiledModel):
            degree: dict[str, int] = {}
            edges: dict[str, list[str]] = {}
            rev_edges: dict[str, list[str]] = {}
            sources = []
            name2idx: dict[str, int] = {}

            for (idx, node) in enumerate(cfg.ir.nodes):
                degree[node.name] = len(node.inputs)
                edges[node.name] = []
                rev_edges[node.name] = list(node.inputs)
                name2idx[node.name] = idx
                if degree[node.name] == 0:
                    sources.append(node.name)
            if len(sources) != 1:
                raise ValueError(f"Expected exactly one input node, got {len(sources)}")
            source = sources[0]
            for node in cfg.ir.nodes:
                for input in node.inputs:
                    edges[input].append(node.name)
            sinks = [name for name, es in edges.items() if len(es) == 0]
            if len(sinks) != 1:
                raise ValueError(f"Expected exactly one output node, got {len(sinks)}")
            sink = sinks[0]
            return source, sink, degree, edges, rev_edges, name2idx
        def compile_candidate(
            cfg: CompiledModel,
            *,
            search_variant: str,
            layout_strategy: str,
            power_of_two_pad_non_fc: bool,
        ) -> CompiledModel:
            print(f"[layout candidate] {search_variant}")
            cfg.ir = _normalize_he_value_ranges(cfg.ir)

            source, sink, degree, edges, rev_edges, name2idx = graph_preprocess(cfg)
            topo_degree = dict(degree)
            topo_order: list[str] = []
            topo_queue = queue.Queue()
            topo_queue.put(source)
            while not topo_queue.empty():
                name = topo_queue.get()
                topo_order.append(name)
                for nxt in edges[name]:
                    topo_degree[nxt] -= 1
                    if topo_degree[nxt] == 0:
                        topo_queue.put(nxt)

            def fetch_node(cfg: CompiledModel, name: str):
                idx = name2idx[name]
                return cfg.ir.nodes[idx]

            def node_method(name: str) -> DiagMethod:
                node = fetch_node(cfg, name)
                if node.kind == "linear":
                    return DiagMethod.FC
                if node.kind == "avgpool2d":
                    return DiagMethod.AVGPOOL
                return DiagMethod.TOEPLITZ

            topo_pos = {name: idx for idx, name in enumerate(topo_order)}
            node_map = {node.name: node for node in cfg.ir.nodes}
            if layout_strategy == "default":
                layout_cache = {
                    name: _node_layouts(
                        fetch_node(cfg, name),
                        node_map=node_map,
                        power_of_two_pad_non_fc=power_of_two_pad_non_fc,
                    )
                    for name in topo_order
                }
            elif layout_strategy == "orion":
                gap_map = _infer_orion_gap_map(topo_order, node_map=node_map)
                padded_channels_map = _infer_orion_padded_channels(
                    topo_order,
                    node_map=node_map,
                    gap_map=gap_map,
                )
                layout_cache = {
                    name: _node_layouts_orion(
                        fetch_node(cfg, name),
                        gap=gap_map[name],
                        padded_channels=padded_channels_map[name],
                    )
                    for name in topo_order
                }
            else:
                raise ValueError(f"Unknown layout strategy {layout_strategy!r}")
            unary_transfer_cache: dict[str, TransferTable] = {}
            unary_method_cache: dict[str, MethodTable] = {}
            cache_stats = {"hits": 0, "misses": 0, "stores": 0}

            def descendants(start: str) -> set[str]:
                seen: set[str] = set()
                stack = [start]
                while stack:
                    name = stack.pop()
                    for nxt in edges[name]:
                        if nxt not in seen:
                            seen.add(nxt)
                            stack.append(nxt)
                return seen

            def ancestors(start: str) -> set[str]:
                seen: set[str] = set()
                stack = [start]
                while stack:
                    name = stack.pop()
                    for pre in rev_edges[name]:
                        if pre not in seen:
                            seen.add(pre)
                            stack.append(pre)
                return seen

            descendant_cache = {name: descendants(name) for name in topo_order}
            ancestor_cache = {name: ancestors(name) for name in topo_order}

            def node_transfer(node_name: str) -> TransferTable:
                if node_name in unary_transfer_cache:
                    return unary_transfer_cache[node_name]

                node = fetch_node(cfg, node_name)
                if len(node.inputs) != 1:
                    raise NotImplementedError(f"Unary transfer expects exactly one input for {node_name}")

                parent_name = node.inputs[0]
                in_layouts = layout_cache[parent_name]
                out_layouts = layout_cache[node_name]

                if node.kind == "conv2d":
                    strides = node.attrs["stride"]
                    if strides[0] != strides[1]:
                        raise NotImplementedError(f"Non-square strides not supported, got {strides}")
                    kernel_size = node.attrs["kernel_size"]
                    stride = strides[0]
                    paddings = node.attrs["padding"]
                    if paddings[0] != paddings[1]:
                        raise NotImplementedError(f"Non-square padding not supported, got {paddings}")
                    padding = paddings[0]
                    kernel_extent = kernel_size[0] if isinstance(kernel_size, tuple) else kernel_size
                    jobs: list[NumDiagsJob] = []
                    triples: list[tuple[Layout, Layout, DiagMethod]] = []
                    for in_layout in in_layouts:
                        for out_layout in out_layouts:
                            method_candidates = (
                                (DiagMethod.TOEPLITZ,)
                                if layout_strategy == "orion"
                                else applicable_conv2d_methods(
                                    in_layout=in_layout,
                                    out_layout=out_layout,
                                    kernel_size=kernel_extent,
                                    stride=stride,
                                    padding=padding,
                                    n_slots=resolved_n_slots,
                                )
                            )
                            for method in method_candidates:
                                triples.append((in_layout, out_layout, method))
                                jobs.append(
                                    NumDiagsJob(
                                        in_layout=in_layout,
                                        out_layout=out_layout,
                                        method=method,
                                        kernel_size=kernel_size,
                                        stride=stride,
                                    )
                                )

                    costs = _cached_num_diags_batch(
                        jobs,
                        n_slots=resolved_n_slots,
                        num_workers=SEARCH_NUM_WORKERS,
                        stats=cache_stats,
                    )
                    transfer: TransferTable = defaultdict(dict)
                    methods: MethodTable = defaultdict(dict)
                    for (in_layout, out_layout, method), cost in zip(triples, costs):
                        prev = transfer[in_layout].get(out_layout)
                        prev_method = methods[in_layout].get(out_layout)
                        if _layout_search_prefers(
                            new_cost=cost,
                            new_method=method,
                            prev_cost=prev,
                            prev_method=prev_method,
                        ):
                            transfer[in_layout][out_layout] = _layout_search_effective_cost(cost, method)
                            methods[in_layout][out_layout] = method
                    unary_transfer_cache[node_name] = {k: dict(v) for k, v in transfer.items()}
                    unary_method_cache[node_name] = {k: dict(v) for k, v in methods.items()}
                    return unary_transfer_cache[node_name]
                if node.kind == "avgpool2d":
                    strides = _normalize_hw_pair(node.attrs["stride"], name=f"{node_name} stride")
                    if strides[0] != strides[1]:
                        raise NotImplementedError(f"Non-square avgpool strides not supported, got {strides}")
                    stride = strides[0]
                    kernel_size = _normalize_hw_pair(node.attrs["kernel_size"], name=f"{node_name} kernel_size")
                    avgpooladd_available = _plan_avgpooladd_scale_absorption(cfg.ir, node_name) is not None

                    transfer: TransferTable = defaultdict(dict)
                    methods: MethodTable = defaultdict(dict)
                    jobs: list[NumDiagsJob] = []
                    triples: list[tuple[Layout, Layout, DiagMethod]] = []

                    for in_layout in in_layouts:
                        for out_layout in out_layouts:
                            method_candidates = (
                                applicable_avgpool2d_methods(
                                    in_layout=in_layout,
                                    out_layout=out_layout,
                                    kernel_size=kernel_size[0],
                                    stride=stride,
                                    n_slots=resolved_n_slots,
                                )
                                if kernel_size[0] == kernel_size[1]
                                else [DiagMethod.AVGPOOL]
                            )
                            for method in method_candidates:
                                if method == DiagMethod.AVGPOOLADD:
                                    if not avgpooladd_available:
                                        continue
                                    cost = _ciphertext_count(out_layout, resolved_n_slots)
                                    prev = transfer[in_layout].get(out_layout)
                                    prev_method = methods[in_layout].get(out_layout)
                                    if (
                                        prev is None
                                        or cost < prev
                                        or (cost == prev and prev_method == DiagMethod.AVGPOOL)
                                    ):
                                        transfer[in_layout][out_layout] = float(cost)
                                        methods[in_layout][out_layout] = method
                                    continue

                                jobs.append(
                                    NumDiagsJob(
                                        in_layout=in_layout,
                                        out_layout=out_layout,
                                        method=method,
                                        kernel_size=kernel_size,
                                        stride=stride,
                                        padding=node.attrs["padding"],
                                    )
                                )
                                triples.append((in_layout, out_layout, method))

                    if jobs:
                        costs = _cached_num_diags_batch(
                            jobs,
                            n_slots=resolved_n_slots,
                            num_workers=SEARCH_NUM_WORKERS,
                            stats=cache_stats,
                        )
                        for (in_layout, out_layout, method), cost in zip(triples, costs):
                            prev = transfer[in_layout].get(out_layout)
                            prev_method = methods[in_layout].get(out_layout)
                            if _layout_search_prefers(
                                new_cost=cost,
                                new_method=method,
                                prev_cost=prev,
                                prev_method=prev_method,
                            ):
                                transfer[in_layout][out_layout] = _layout_search_effective_cost(cost, method)
                                methods[in_layout][out_layout] = method

                    unary_transfer_cache[node_name] = {k: dict(v) for k, v in transfer.items()}
                    unary_method_cache[node_name] = {k: dict(v) for k, v in methods.items()}
                    return unary_transfer_cache[node_name]

                if node.kind == "linear":
                    method = DiagMethod.FC
                    kernel_size = (1, 1)
                    stride = 1
                elif node.kind in {"batchnorm2d", "bias_add", "nonlinear", "poly"}:
                    transfer: TransferTable = {}
                    methods: MethodTable = {}
                    for in_layout in in_layouts:
                        transfer[in_layout] = {}
                        methods[in_layout] = {}
                        for out_layout in out_layouts:
                            if out_layout == in_layout:
                                transfer[in_layout][out_layout] = 0.0
                                methods[in_layout][out_layout] = DiagMethod.TOEPLITZ
                    unary_transfer_cache[node_name] = transfer
                    unary_method_cache[node_name] = methods
                    return transfer
                else:
                    raise NotImplementedError(
                        f"Transfer is only implemented for conv2d/avgpool2d/linear/batchnorm2d/bias_add/nonlinear/poly, got {node.kind}"
                    )

                jobs: list[NumDiagsJob] = []
                pairs: list[tuple[Layout, Layout]] = []
                for in_layout in in_layouts:
                    for out_layout in out_layouts:
                        pairs.append((in_layout, out_layout))
                        jobs.append(
                            NumDiagsJob(
                                in_layout=in_layout,
                                out_layout=out_layout,
                                method=method,
                                kernel_size=kernel_size,
                                stride=stride,
                            )
                        )

                costs = _cached_num_diags_batch(
                    jobs,
                    n_slots=resolved_n_slots,
                    num_workers=SEARCH_NUM_WORKERS,
                    stats=cache_stats,
                )
                transfer: TransferTable = defaultdict(dict)
                methods: MethodTable = defaultdict(dict)
                for (in_layout, out_layout), cost in zip(pairs, costs):
                    prev = transfer[in_layout].get(out_layout)
                    if prev is None or cost < prev:
                        transfer[in_layout][out_layout] = float(cost)
                        methods[in_layout][out_layout] = method
                unary_transfer_cache[node_name] = {k: dict(v) for k, v in transfer.items()}
                unary_method_cache[node_name] = {k: dict(v) for k, v in methods.items()}
                return unary_transfer_cache[node_name]

            def find_residual_block(entry: str) -> TransferBlock | None:
                children = edges[entry]
                if len(children) < 2:
                    return None

                common_descendants = set(descendant_cache[children[0]]) | {children[0]}
                for child in children[1:]:
                    common_descendants &= set(descendant_cache[child]) | {child}

                merge = None
                for name in topo_order[topo_pos[entry] + 1:]:
                    if name in common_descendants and fetch_node(cfg, name).kind == "add":
                        merge = name
                        break
                if merge is None:
                    return None

                block_names = tuple(
                    name
                    for name in topo_order[topo_pos[entry] + 1: topo_pos[merge] + 1]
                    if name in descendant_cache[entry] and (name == merge or name in ancestor_cache[merge])
                )
                if merge not in block_names:
                    return None

                block_set = set(block_names)
                for name in block_names:
                    node = fetch_node(cfg, name)
                    if name != merge and any(out not in block_set for out in edges[name]):
                        return None
                    if any(pre != entry and pre not in block_set for pre in node.inputs):
                        return None

                return TransferBlock(
                    name=f"{entry}->{merge}",
                    kind="residual",
                    entry=entry,
                    exit=merge,
                    nodes=block_names,
                )

            def build_transfer_blocks() -> list[TransferBlock]:
                blocks: list[TransferBlock] = []
                current = source
                while current != sink:
                    residual = find_residual_block(current)
                    if residual is not None:
                        blocks.append(residual)
                        current = residual.exit
                        continue

                    next_nodes = edges[current]
                    if len(next_nodes) != 1:
                        raise NotImplementedError(
                            f"Transfer search expects a mostly sequential CNN graph, got branch at {current}"
                        )

                    nxt = next_nodes[0]
                    node = fetch_node(cfg, nxt)
                    if len(node.inputs) != 1 or node.inputs[0] != current:
                        raise NotImplementedError(
                            f"Transfer search expects simple single-input operators outside residual blocks, got {nxt}"
                        )

                    blocks.append(
                        TransferBlock(
                            name=nxt,
                            kind=node.kind,
                            entry=current,
                            exit=nxt,
                            nodes=(nxt,),
                        )
                    )
                    current = nxt
                return blocks

            def unary_trace(block: TransferBlock, transfer: TransferTable) -> TraceTable:
                traces: TraceTable = defaultdict(dict)
                for in_layout, out_costs in transfer.items():
                    for out_layout in out_costs:
                        traces[in_layout][out_layout] = {block.exit: out_layout}
                return {k: dict(v) for k, v in traces.items()}

            def residual_transfer(block: TransferBlock) -> tuple[TransferTable, TraceTable]:
                block_nodes = block.nodes
                block_set = set(block_nodes)
                sink_name = block.exit

                last_use: dict[str, int] = {}
                for idx, node_name in enumerate(block_nodes):
                    for pre in fetch_node(cfg, node_name).inputs:
                        if pre == block.entry or pre in block_set:
                            last_use[pre] = idx

                transfer: TransferTable = defaultdict(dict)
                traces: TraceTable = defaultdict(dict)
                for entry_layout in layout_cache[block.entry]:
                    states: dict[tuple[tuple[str, Layout], ...], int] = {
                        _freeze_state({block.entry: entry_layout}): 0
                    }
                    state_traces: dict[tuple[tuple[str, Layout], ...], dict[str, Layout]] = {
                        _freeze_state({block.entry: entry_layout}): {}
                    }

                    for idx, node_name in enumerate(block_nodes):
                        node = fetch_node(cfg, node_name)
                        next_states: dict[tuple[tuple[str, Layout], ...], int] = {}
                        next_state_traces: dict[tuple[tuple[str, Layout], ...], dict[str, Layout]] = {}

                        for frozen_state, prefix_cost in states.items():
                            live = dict(frozen_state)
                            prefix_trace = state_traces[frozen_state]
                            if any(pre not in live for pre in node.inputs):
                                continue

                            if node.kind in {"conv2d", "avgpool2d", "linear", "batchnorm2d", "bias_add", "nonlinear", "poly"}:
                                parent_layout = live[node.inputs[0]]
                                candidates = node_transfer(node_name).get(parent_layout, {})
                            elif node.kind == "add":
                                parent_layouts = [live[pre] for pre in node.inputs]
                                candidates = {}
                                if parent_layouts and all(layout == parent_layouts[0] for layout in parent_layouts):
                                    out_layout = parent_layouts[0]
                                    if out_layout in layout_cache[node_name]:
                                        candidates[out_layout] = 0
                            else:
                                raise NotImplementedError(
                                    f"Residual transfer only supports conv2d/avgpool2d/linear/batchnorm2d/bias_add/nonlinear/poly/add, got {node.kind}"
                                )

                            for out_layout, local_cost in candidates.items():
                                new_live = dict(live)
                                new_trace = dict(prefix_trace)
                                new_trace[node_name] = out_layout
                                for pre in node.inputs:
                                    if last_use.get(pre) == idx:
                                        new_live.pop(pre, None)
                                if node_name == sink_name or last_use.get(node_name, -1) > idx:
                                    new_live[node_name] = out_layout

                                key = _freeze_state(new_live)
                                total = prefix_cost + local_cost
                                if key not in next_states or total < next_states[key]:
                                    next_states[key] = total
                                    next_state_traces[key] = new_trace

                        if len(next_states) > FRONTIER_STATE_LIMIT:
                            keep_keys = sorted(next_states, key=next_states.get)[:FRONTIER_STATE_LIMIT]
                            states = {key: next_states[key] for key in keep_keys}
                            state_traces = {key: next_state_traces[key] for key in keep_keys}
                        else:
                            states = next_states
                            state_traces = next_state_traces

                    for frozen_state, total_cost in states.items():
                        live = dict(frozen_state)
                        out_layout = live.get(sink_name)
                        if out_layout is None:
                            continue
                        best = transfer[entry_layout].get(out_layout)
                        if best is None or total_cost < best:
                            transfer[entry_layout][out_layout] = total_cost
                            traces[entry_layout][out_layout] = dict(state_traces[frozen_state])

                return (
                    {k: dict(v) for k, v in transfer.items()},
                    {k: dict(v) for k, v in traces.items()},
                )

            def fallback_node_dp() -> tuple[dict[str, CostTable], dict[str, dict[Layout, Layout | None]]]:
                dp: dict[str, CostTable] = defaultdict(dict)
                parents: dict[str, dict[Layout, Layout | None]] = defaultdict(dict)
                q = queue.Queue()
                remain_degree = dict(degree)
                q.put(source)

                while not q.empty():
                    name = q.get()
                    node = fetch_node(cfg, name)
                    layouts = layout_cache[name]
                    pre_nodes = [fetch_node(cfg, pre) for pre in node.inputs]

                    if node.kind == "input":
                        for layout in layouts:
                            dp[name][layout] = 0
                            parents[name][layout] = None
                    elif node.kind in {"conv2d", "avgpool2d", "linear", "batchnorm2d", "bias_add", "nonlinear", "poly"}:
                        pre_node = pre_nodes[0]
                        transfer = node_transfer(name)
                        dp[name], parents[name] = _compose_transfer_with_choice(dp[pre_node.name], transfer)
                    elif node.kind == "add":
                        common = set(layouts)
                        for pre in pre_nodes:
                            common &= set(dp[pre.name].keys())
                        for layout in common:
                            cost_sum = sum(dp[pre.name][layout] for pre in pre_nodes)
                            best = dp[name].get(layout)
                            if best is None or cost_sum < best:
                                dp[name][layout] = cost_sum
                                parents[name][layout] = layout
                    else:
                        raise NotImplementedError(f"Fallback DP does not support node kind {node.kind}")

                    for nxt in edges[name]:
                        remain_degree[nxt] -= 1
                        if remain_degree[nxt] == 0:
                            q.put(nxt)

                return dp, parents

            def write_best_algorithms(best_layouts: dict[str, Layout]) -> None:
                for node in cfg.ir.nodes:
                    node.best_algorithm = None

                for node_name, layout in best_layouts.items():
                    node = fetch_node(cfg, node_name)
                    if node.kind in {"conv2d", "avgpool2d", "linear", "batchnorm2d", "bias_add", "nonlinear", "poly"}:
                        pre_layout = best_layouts.get(node.inputs[0])
                        if pre_layout is None:
                            method = node_method(node_name)
                        else:
                            method = unary_method_cache[node_name][pre_layout][layout]
                    else:
                        method = node_method(node_name)
                    node.best_algorithm = (layout, method)

            try:
                blocks = build_transfer_blocks()
                block_transfers: list[TransferTable] = []
                block_traces: list[TraceTable] = []
                block_choices: list[dict[Layout, Layout]] = []
                sink_costs: CostTable = {layout: 0 for layout in layout_cache[source]}
                print("[transfer blocks]")
                for block in blocks:
                    print(f"- {block.name}: {block.kind}")
                    if block.kind == "residual":
                        transfer, trace = residual_transfer(block)
                    else:
                        transfer = node_transfer(block.exit)
                        trace = unary_trace(block, transfer)
                    block_transfers.append(transfer)
                    block_traces.append(trace)
                    sink_costs, choices = _compose_transfer_with_choice(sink_costs, transfer)
                    block_choices.append(choices)

                best_sink_layout = min(sink_costs, key=sink_costs.get)
                selected_layouts: dict[str, Layout] = {}
                current_layout = best_sink_layout
                for idx in range(len(blocks) - 1, -1, -1):
                    block = blocks[idx]
                    out_layout = current_layout
                    in_layout = block_choices[idx][out_layout]
                    selected_layouts[block.entry] = in_layout
                    selected_layouts.update(block_traces[idx][in_layout][out_layout])
                    current_layout = in_layout
                selected_layouts[source] = current_layout
                write_best_algorithms(selected_layouts)
            except NotImplementedError as exc:
                print(f"[transfer fallback] {exc}")
                dp, parents = fallback_node_dp()
                sink_costs = dp[sink]
                blocks = []
                best_sink_layout = min(sink_costs, key=sink_costs.get)
                selected_layouts: dict[str, Layout] = {}
                stack: list[tuple[str, Layout]] = [(sink, best_sink_layout)]
                while stack:
                    node_name, layout = stack.pop()
                    prev = selected_layouts.get(node_name)
                    if prev == layout:
                        continue
                    selected_layouts[node_name] = layout
                    node = fetch_node(cfg, node_name)
                    if node.kind == "input":
                        continue
                    if node.kind in {"conv2d", "avgpool2d", "linear", "batchnorm2d", "bias_add", "nonlinear", "poly"}:
                        pre_layout = parents[node_name][layout]
                        if pre_layout is None:
                            continue
                        stack.append((node.inputs[0], pre_layout))
                    elif node.kind == "add":
                        for pre_name in node.inputs:
                            stack.append((pre_name, layout))
                write_best_algorithms(selected_layouts)

            cfg.ir = _realize_avgpooladd_methods(cfg.ir)
            cfg.layout_search_cost = float(sink_costs[best_sink_layout])
            cfg.search_variant = search_variant

            compiled_layouts = {
                node.name: node.best_algorithm[0]
                for node in cfg.ir.nodes
                if node.best_algorithm is not None
            }
            artifact_nodes = [
                node
                for node in cfg.ir.nodes
                if node.best_algorithm is not None
                and benchmark is not None
                and (
                    node.kind in {"conv2d", "linear"}
                    or (
                        node.kind == "avgpool2d"
                        and node.best_algorithm[1] == DiagMethod.AVGPOOL
                    )
                )
            ]
            artifact_progress = 0
            total_artifact_nodes = len(artifact_nodes)
            if total_artifact_nodes > 0:
                print(f"[artifact compile] {total_artifact_nodes} node(s)", flush=True)

            for node in cfg.ir.nodes:
                best = node.best_algorithm
                if best is None:
                    cost_model = NodeCostModel(kind=node.kind, events=(), levels_consumed=0)
                    artifact_payload = None
                else:
                    out_layout, method = best
                    in_layout = compiled_layouts.get(node.inputs[0]) if len(node.inputs) == 1 else None
                    needs_artifact_payload = benchmark is not None and (
                        node.kind in {"conv2d", "linear"}
                        or (node.kind == "avgpool2d" and method == DiagMethod.AVGPOOL)
                    )
                    artifact_payload = (
                        (
                            print(
                                f"[artifact compile {artifact_progress + 1}/{total_artifact_nodes}] "
                                f"{node.name}: {node.kind} method={method}",
                                flush=True,
                            )
                            or _compile_node_artifact(
                                node,
                                in_layout,
                                out_layout,
                                method,
                                resolved_n_slots,
                            )
                        )
                        if needs_artifact_payload
                        else None
                    )
                    if needs_artifact_payload:
                        artifact_progress += 1
                    input_range = None
                    if node.inputs:
                        input_node = node_map.get(node.inputs[0])
                        if input_node is not None and "min" in input_node.meta and "max" in input_node.meta:
                            input_range = (float(input_node.meta["min"]), float(input_node.meta["max"]))
                    cost_model = _build_node_cost_model(
                        node,
                        in_layout,
                        out_layout,
                        method,
                        resolved_n_slots,
                        artifact_payload,
                        input_range,
                    )
                _attach_cost_model(node, cost_model, benchmark)

            if benchmark is not None and max_source_level is not None:
                print("[bootstrap planning]", flush=True)
                bootstrap_enabled = he_cfg is not None and he_cfg.bootstrap is not None
                bootstrap_restore_level = max_source_level
                source_level, placement_cost, placement_actions, execution_records = _plan_bootstrap_actions(
                    blocks=blocks,
                    node_map=node_map,
                    benchmark=benchmark,
                    n_slots=resolved_n_slots,
                    max_source_level=max_source_level,
                    bootstrap_restore_level=bootstrap_restore_level,
                    allow_bootstrap=bootstrap_enabled,
                    required_exit_level=None if bootstrap_enabled else 0,
                )
                execution_record_map = {record.node: record for record in execution_records}
                for node in cfg.ir.nodes:
                    record = execution_record_map.get(node.name)
                    if record is None:
                        continue
                    node.meta["execution_level"] = record.execution_level
                    node.meta["output_level"] = record.output_level
                    node.meta["available_level"] = record.available_level
                source_node = next((node for node in cfg.ir.nodes if node.kind == "input"), None)
                if source_node is not None:
                    source_node.meta["execution_level"] = source_level
                    source_node.meta["output_level"] = source_level
                    source_node.meta["available_level"] = source_level
                cfg.source_level = source_level
                cfg.bootstrap_plan_cost = placement_cost
                if bootstrap_enabled:
                    cfg.ir = _insert_bootstrap_nodes(
                        cfg.ir,
                        actions=placement_actions,
                        restore_level=bootstrap_restore_level,
                        benchmark=benchmark,
                        n_slots=resolved_n_slots,
                    )
                cfg.ir = _insert_drop_level_nodes(
                    cfg.ir,
                    benchmark=benchmark,
                )
            else:
                cfg.source_level = None
                cfg.bootstrap_plan_cost = None

            for node in cfg.ir.nodes:
                node.meta.pop("artifact_path", None)
            return cfg

        candidates: list[CompiledModel] = []
        candidate_errors: list[tuple[str, Exception]] = []
        search_priority = {
            name: idx
            for idx, (name, _, _) in enumerate(search_plans)
        }
        for search_variant, layout_strategy, power_of_two_pad_non_fc in search_plans:
            try:
                candidates.append(
                    compile_candidate(
                        clone_cfg(base_cfg),
                        search_variant=search_variant,
                        layout_strategy=layout_strategy,
                        power_of_two_pad_non_fc=power_of_two_pad_non_fc,
                    )
                )
            except Exception as exc:
                print(f"[layout candidate failed] {search_variant}: {exc}")
                candidate_errors.append((search_variant, exc))

        if not candidates:
            if candidate_errors:
                _, last_error = candidate_errors[-1]
                raise last_error
            raise RuntimeError("no layout search candidates were produced")

        best_cfg = min(
            candidates,
            key=lambda cfg: (
                candidate_objective(cfg),
                search_priority.get(str(cfg.search_variant), len(search_priority)),
            ),
        )
        print(f"[selected candidate] {best_cfg.search_variant}")
        best_cfg.runner = build_backend_runner(best_cfg.ir, best_cfg.backend)
        with open("graph.dot", "w") as f:
            f.write(best_cfg.dump_graphviz())

        if resolved_artifact_dir is not None:
            assert resolved_n_slots is not None
            best_cfg.pack(resolved_n_slots, resolved_artifact_dir)
            if backend is Backend.LATTIGO and resolved_config_path is not None:
                _prepare_lattigo_offline_artifacts(
                    best_cfg,
                    config_path=resolved_config_path,
                    artifact_root=resolved_artifact_dir,
                    n_slots=resolved_n_slots,
                )
        return best_cfg

    def compile_orion(
        self,
        *example_inputs: torch.Tensor,
        backend: Backend,
        batch_size: int | None = None,
        n_slots: int = 0,
        config_path: str | os.PathLike[str] | None = None,
        artifact_dir: str | os.PathLike[str] | None = None,
        allow_nonempty_artifacts: bool | None = None,
    ):
        return self.compile(
            *example_inputs,
            backend=backend,
            batch_size=batch_size,
            n_slots=n_slots,
            config_path=config_path,
            artifact_dir=artifact_dir,
            allow_nonempty_artifacts=allow_nonempty_artifacts,
            _search_plans=(("orion", "orion", False),),
        )

    def _run_clear(self, *inputs, config_path: str | os.PathLike[str] | None = None, artifact_dir: str | os.PathLike[str] | None = None):
        assert artifact_dir is not None, "artifact_dir must be specified for debug run"
        with (Path(artifact_dir) / "cfg.pkl").open("rb") as f:
            saved = pickle.load(f)
        he_config = load_he_config(config_path)
        levels_after_bootstrap = he_config.max_level

        n_slots, _ = _resolve_compile_n_slots(
            backend=Backend.DEBUG,
            n_slots=0,
            config_path=config_path,
        )
        assert n_slots is not None, "n_slots must be specified for debug run"
        source = saved["source"]
        sink = saved["sink"]
        nodes = saved["nodes"]
        map = saved["map"]

        # simulating HE operations
        @dataclass
        class HEText:
            poly: torch.Tensor
            level: int
            def __add__(self, other: 'HEText') -> 'HEText':
                return HEText(self.poly + other.poly, min(self.level, other.level))
            def __sub__(self, other: 'HEText') -> 'HEText':
                return HEText(self.poly - other.poly, min(self.level, other.level))
            def __mul__(self, other: 'HEText') -> 'HEText':
                level = min(self.level, other.level) - 1
                if level < 0:
                    raise ValueError("Level too low for multiplication")
                return HEText(self.poly * other.poly, level)
            def rotate(self, k: int) -> 'HEText':
                return HEText(torch.roll(self.poly, shifts=-k), self.level)

        def HERotate(x: HEText, k: int) -> HEText:
            return x.rotate(k)

        def encrypt(x: torch.Tensor, level: int):
            return HEText(x, level)

        def encode(x: torch.Tensor, level: int):
            return HEText(x, level)

        def bootstrap(x: HEText, level: int) -> HEText:
            if level < 1:
                raise ValueError("Level too low for bootstrapping")
            return HEText(x.poly, level)

        def drop_level(x: HEText, levels: int) -> HEText:
            if x.level < levels:
                raise ValueError("Not enough levels to drop")
            return HEText(x.poly, x.level - levels)

        def eval_neg_in_place(x: HEText) -> None:
            x.poly = -x.poly

        def eval_add_many(xs: List[HEText]) -> HEText:
            result = xs[0]
            for x in xs[1:]:
                result = result + x
            return result

        def lintrans(x, diags, T_rows, T_cols, output_rotations, n_slots):
            level = x[0].level # assume all texts have the same level
            prototype = x[0].poly
            ys = [encrypt(prototype.new_zeros((n_slots,)), level-1) for _ in range(T_rows)]
            for block_idx, ds in diags.items():
                tx, ty = block_idx
                for offset, d in ds.items():
                    diag_text = encode(torch.as_tensor(d, dtype=x[ty].poly.dtype, device=x[ty].poly.device), level)
                    ys[tx] += HERotate(x[ty], offset) * diag_text

            if output_rotations > 0:
                assert len(ys) == 1, f"Expected batch size of 1 for linear layer with output rotations, got {len(ys)}"
                r, offset = 0, n_slots
                while r < output_rotations:
                    ys[0] += HERotate(ys[0], offset >> 1)
                    r += 1
                    offset >>= 1
            return ys

        def dot_prod_int(ciphers: List[HEText], weight: List[int]) -> HEText:
            level = ciphers[0].level
            out = HEText(torch.zeros_like(ciphers[0].poly), level)
            for c, w in zip(ciphers, weight):
                if w == -1:
                    out -= c
                elif w == 1:
                    out += c
                elif w == 0:
                    pass
                else:
                    raise ValueError(f"dot_prod_int expected weights to be in {-1, 0, 1}, got {w}")
            return out

        def eval_poly(x: HEText, coeffs: List[float]) -> HEText:
            level = x.level
            degree = len(coeffs) - 1
            levels_consumed = degree - (1 if coeffs[-1] == 1.0 else 0)
            n_slots = x.poly.shape[0]
            terms = [x.poly.new_ones((n_slots,))]
            for i in range(1, degree + 1):
                terms.append(terms[-1] * x.poly)
            outputs = x.poly.new_zeros((n_slots,))
            for i in range(degree + 1):
                outputs += coeffs[i] * terms[i]
            return HEText(outputs, level - levels_consumed)

        ciphers = {}
        # source
        best_layout, _ = source.best_algorithm
        x = inputs[0]
        x = convert_from_bchw(x, best_layout)
        x = pad_to_kN(x, n_slots).reshape(-1, n_slots)
        cs = [encrypt(vec, source.meta["output_level"]) for vec in x]
        ciphers[source.name] = cs
        # dag
        for node in nodes[1:]:
            kind = node.kind
            _, method = node.best_algorithm
            if kind == "conv2d" and method == DiagMethod.TOEPLITZ:
                input = map[node.inputs[0]]
                with (Path(artifact_dir) / f"{node.name}.pkl").open("rb") as f:
                    result = pickle.load(f)
                ciphers[node.name] = lintrans(ciphers[input.name], result["diags"], result["T_rows"], result["T_cols"], result["output_rotations"], n_slots)
            elif kind == "conv2d" and method == DiagMethod.WINOGRAD2233:
                R, S = node.attrs["kernel_size"]
                input = map[node.inputs[0]]
                with (Path(artifact_dir) / f"{node.name}.pkl").open("rb") as f:
                    result = pickle.load(f)
                Ht, Wt = result["Ht"], result["Wt"]
                i2c_target, i2c_offset = result["i2c_target"], result["i2c_offset"]
                diagss = result["diagss"]
                output_rotations = result["output_rotations"]

                ts_in, ts_out = (Ht + R - 1) * (Wt + S - 1), Ht * Wt
                T_rows, T_cols = result["T_rows"], result["T_cols"]
                d_tilde = cast(list[list[HEText]], [[None for _ in range(T_cols)] for _ in range(ts_in)])
                xt = cast(list[list[HEText]], [[None for _ in range(T_cols)] for _ in range(ts_out)])
                x = ciphers[input.name]
                for i in range(T_cols * Ht * Wt):
                    tile_idx = i // T_cols
                    cipher_idx = i % T_cols
                    xt[tile_idx][cipher_idx] = x[i]
                c = cast(list[list[HEText]], [[None for _ in range(ts_in)] for _ in range(T_cols)])
                for k in range(ts_out):
                    for i in range(T_cols):
                        for j in range(ts_out):
                            tar, off = i2c_target[k][j], i2c_offset[k][j]
                            c[i][tar] = HERotate(xt[k][i], off)

                for i in range(ts_in):
                    for j in range(T_cols):
                        d_tilde[i][j] = dot_prod_int(c[j], result["B_kron"][i])
                outputs = cast(list[HEText], [None for _ in range(ts_out * T_rows)])
                e_tilde = cast(list[list[HEText]], [[None for _ in range(ts_in)] for _ in range(T_rows)])
                for i in range(ts_in):
                    outs = lintrans(d_tilde[i], diagss[i], T_rows, T_cols, output_rotations, n_slots)
                    for j in range(T_rows):
                        e_tilde[j][i] = outs[j]
                for i in range(T_rows):
                    for j in range(ts_out):
                        idx = j * T_rows + i
                        outputs[idx] = dot_prod_int(e_tilde[i], result["A_kron"][j])
                ciphers[node.name] = outputs
            elif kind == "avgpool2d" and method == DiagMethod.AVGPOOLADD:
                input = map[node.inputs[0]]
                with (Path(artifact_dir) / f"{node.name}.pkl").open("rb") as f:
                    indices = pickle.load(f)
                outs = []
                for src_indices in indices:
                    sources = [ciphers[input.name][i] for i in src_indices]
                    weights = [1 for _ in src_indices]
                    outs.append(dot_prod_int(sources, weights))
                ciphers[node.name] = outs
            elif kind == "avgpool2d" and method == DiagMethod.AVGPOOL:
                input = map[node.inputs[0]]
                with (Path(artifact_dir) / f"{node.name}.pkl").open("rb") as f:
                    result = pickle.load(f)
                ciphers[node.name] = lintrans(
                    ciphers[input.name],
                    result["diags"],
                    result["T_rows"],
                    result["T_cols"],
                    result["output_rotations"],
                    n_slots,
                )
            elif kind == "bias_add":
                input = map[node.inputs[0]]
                with (Path(artifact_dir) / f"{node.name}.pkl").open("rb") as f:
                    bias = pickle.load(f)
                level = ciphers[input.name][0].level # assume all texts have the same level
                bias_encoded = [encode(vec, level) for vec in bias]
                ciphers[node.name] = [c + b for c, b in zip(ciphers[input.name], bias_encoded)]
            elif kind == "poly":
                input = map[node.inputs[0]]
                ciphers[node.name] = [eval_poly(c, node.attrs["coeffs"]) for c in ciphers[input.name]]
            elif kind == "nonlinear":
                input = map[node.inputs[0]]
                approx = node.attrs["approximation"]
                coeffs = approx["coeffs"]
                level = ciphers[input.name][0].level # assume all texts have the same level
                levels_consumed = node.meta["cost_model"]["levels_consumed"]
                a, b = approx["interval"]
                p = np.polynomial.Chebyshev(coeffs, domain=[a, b])
                ciphers[node.name] = [
                    HEText(
                        torch.as_tensor(
                            p(c.poly),
                            dtype=c.poly.dtype,
                            device=c.poly.device,
                        ),
                        level=level - levels_consumed,
                    )
                    for c in ciphers[input.name]
                ]
            elif kind == "linear":
                input = map[node.inputs[0]]
                with (Path(artifact_dir) / f"{node.name}.pkl").open("rb") as f:
                    result = pickle.load(f)
                ciphers[node.name] = lintrans(ciphers[input.name], result["diags"], result["T_rows"], result["T_cols"], result["output_rotations"], n_slots)
            elif kind == "bootstrap":
                input = map[node.inputs[0]]
                ciphers[node.name] = [bootstrap(c, levels_after_bootstrap) for c in ciphers[input.name]]
            elif kind == "add":
                lhs = map[node.inputs[0]]
                rhs = map[node.inputs[1]]
                ciphers[node.name] = [i + j for i, j in zip(ciphers[lhs.name], ciphers[rhs.name])]
            elif kind == "drop_levels":
                input = map[node.inputs[0]]
                levels_consumed = node.meta["cost_model"]["levels_consumed"]
                ciphers[node.name] = [drop_level(c, levels_consumed) for c in ciphers[input.name]]
            else:
                raise NotImplementedError(f"Unsupported node kind {kind} in debug run")
            print(f"Processed node {node.name} ({kind}), level={ciphers[node.name][0].level}")
        # sink
        best_layout, _ = sink.best_algorithm
        output_dimension = math.prod(best_layout.batchsize) * best_layout.C * best_layout.H * best_layout.W
        output = torch.cat([t.poly for t in ciphers[sink.name]], dim=0)[:output_dimension]
        output = convert_to_bchw(output, best_layout)
        return output.flatten()

    def _run_lattigo(
        self,
        *inputs,
        config_path: str | os.PathLike[str] | None = None,
        artifact_dir: str | os.PathLike[str] | None = None,
        _ctx=None,
        _manifest: dict[str, Any] | None = None,
        _resource_cache: dict[str, Any] | None = None,
    ):
        from ..backends.lattigo_bridge import init_context, wise_he_config_to_lattigo_init_config

        assert artifact_dir is not None, "artifact_dir must be specified for lattigo run"
        assert config_path is not None, "config_path must be specified for lattigo run"

        with (Path(artifact_dir) / "cfg.pkl").open("rb") as f:
            saved = pickle.load(f)

        he_config = load_he_config(config_path)
        n_slots, _ = _resolve_compile_n_slots(
            backend=Backend.LATTIGO,
            n_slots=0,
            config_path=config_path,
        )
        assert n_slots is not None, "n_slots must be specified for lattigo run"

        source = saved["source"]
        sink = saved["sink"]
        nodes = saved["nodes"]
        node_map = saved["map"]
        artifact_root = Path(artifact_dir)
        manifest = _manifest if _manifest is not None else _load_lattigo_manifest(artifact_root)
        artifact_paths = _lattigo_artifact_paths(artifact_root)
        keys_dir = artifact_root / str(manifest["keys_dir"]) if isinstance(manifest, dict) and "keys_dir" in manifest else artifact_paths["keys"]

        @dataclass
        class HEText:
            handle: int
            level: int

        def _text_from_info(info: dict[str, Any]) -> HEText:
            return HEText(handle=int(info["handle"]), level=int(info["level"]))

        ctx_manager = init_context(wise_he_config_to_lattigo_init_config(he_config)) if _ctx is None else nullcontext(_ctx)
        with ctx_manager as ctx:
            if _ctx is None and keys_dir.exists():
                ctx.load_context_material(keys_dir)
            const_vector_cache: dict[float, np.ndarray] = {}
            resource_cache = _resource_cache if _resource_cache is not None else {}
            transform_handle_cache = cast(dict[str, int], resource_cache.setdefault("linear_transforms", {}))
            grouped_transform_handle_cache = cast(dict[str, int], resource_cache.setdefault("grouped_linear_transforms", {}))
            plaintext_handle_cache = cast(dict[str, int], resource_cache.setdefault("plaintexts", {}))
            constant_plain_cache = cast(dict[tuple[int, float], int], resource_cache.setdefault("constants", {}))
            freed_handles: set[int] = set()
            remaining_uses: dict[str, int] = defaultdict(int)
            for node in nodes[1:]:
                for input_name in node.inputs:
                    remaining_uses[input_name] += 1

            runtime_profile: dict[str, Any] = {
                "backend": "lattigo",
                "n_slots": int(n_slots),
                "ring_type": str(ctx.info.get("ring_type", "")),
                "total_online_time_s": 0.0,
                "peak_live_ciphertexts": 0,
                "runtime_constant_plaintexts_total": 0,
                "nodes": [],
            }
            count_keys = (
                "ptxt_ctxt_add",
                "ptxt_ctxt_mul",
                "ctxt_ctxt_add",
                "ctxt_ctxt_mul",
                "rotations",
                "bootstraps",
            )
            active_counts: dict[str, int] | None = None

            def _update_peak_live_ciphertexts() -> None:
                live = sum(len(texts) for texts in ciphers.values())
                runtime_profile["peak_live_ciphertexts"] = max(
                    int(runtime_profile["peak_live_ciphertexts"]),
                    int(live),
                )

            def current_runtime_memory_stats() -> dict[str, int]:
                stats = dict(ctx.get_runtime_stats() or {})
                return {
                    "peak_rss_kib": int(stats.get("peak_rss_kib", 0)),
                    "peak_swap_kib": int(stats.get("peak_swap_kib", 0)),
                    "peak_memory_kib": int(stats.get("peak_memory_kib", 0)),
                    "peak_memory_delta_kib": int(stats.get("peak_memory_delta_kib", 0)),
                    "peak_go_alloc_kib": int(stats.get("peak_go_alloc_kib", 0)),
                    "peak_go_alloc_delta_kib": int(stats.get("peak_go_alloc_delta_kib", 0)),
                    "peak_go_sys_kib": int(stats.get("peak_go_sys_kib", 0)),
                }

            def grouped_lintrans_resource_summary(
                diags,
                T_rows,
                T_cols,
                output_rotations,
                n_slots,
                *,
                input_ciphertexts: int,
                output_ciphertexts: int | None = None,
            ) -> dict[str, int]:
                grouped_plan = _build_grouped_lattigo_linear_plan(diags, int(T_rows), int(T_cols), int(n_slots))
                outputs_count = int(T_rows) if output_ciphertexts is None else int(output_ciphertexts)
                resources = _grouped_lattigo_ciphertext_resources(
                    grouped_plan,
                    input_ciphertexts=int(input_ciphertexts),
                    output_ciphertexts=outputs_count,
                    output_rotations=int(output_rotations),
                )
                resources.update({
                    "plaintexts": int(_grouped_lattigo_plaintext_total(grouped_plan)),
                    "rotation_switchkeys": int(
                        _grouped_lattigo_rotation_switchkeys(
                            grouped_plan,
                            output_rotations=int(output_rotations),
                            n_slots=int(n_slots),
                        )
                    ),
                    "relinearization_keys": 0,
                    "bootstrap_keyset": 0,
                })
                return resources

            def zero_actual_counts() -> dict[str, int]:
                return {key: 0 for key in count_keys}

            def merge_actual_counts(dst: dict[str, int], src: Mapping[str, Any] | None) -> None:
                if src is None:
                    return
                for key in count_keys:
                    if key in src:
                        dst[key] += int(src[key])

            def count_op(key: str, value: int = 1) -> None:
                if active_counts is not None:
                    active_counts[key] += int(value)

            def encrypt(x: np.ndarray | torch.Tensor, level: int) -> HEText:
                values = np.asarray(x, dtype=np.float64).reshape(-1)
                return _text_from_info(ctx.encrypt(values, level=level))

            def add(a: HEText, b: HEText) -> HEText:
                count_op("ctxt_ctxt_add")
                return _text_from_info(ctx.add_cipher(a.handle, b.handle))

            def sub(a: HEText, b: HEText) -> HEText:
                count_op("ctxt_ctxt_add")
                return _text_from_info(ctx.sub_cipher(a.handle, b.handle))

            def add_plain(a: HEText, values: np.ndarray | torch.Tensor) -> HEText:
                count_op("ptxt_ctxt_add")
                return _text_from_info(ctx.add_plain(a.handle, np.asarray(values, dtype=np.float64).reshape(-1)))

            def mul_plain(a: HEText, values: np.ndarray | torch.Tensor) -> HEText:
                count_op("ptxt_ctxt_mul")
                return _text_from_info(ctx.mul_plain(a.handle, np.asarray(values, dtype=np.float64).reshape(-1)))

            def add_plaintext(a: HEText, plaintext_handle: int) -> HEText:
                count_op("ptxt_ctxt_add")
                return _text_from_info(ctx.add_plaintext(a.handle, int(plaintext_handle)))

            def mul_plaintext(a: HEText, plaintext_handle: int) -> HEText:
                count_op("ptxt_ctxt_mul")
                return _text_from_info(ctx.mul_plaintext(a.handle, int(plaintext_handle)))

            def mul_cipher(a: HEText, b: HEText) -> HEText:
                count_op("ctxt_ctxt_mul")
                return _text_from_info(ctx.mul_cipher(a.handle, b.handle))

            def rotate(a: HEText, k: int) -> HEText:
                if int(k) != 0:
                    count_op("rotations")
                return _text_from_info(ctx.rotate(a.handle, offset=int(k)))

            def drop_level(a: HEText, levels: int) -> HEText:
                if levels == 0:
                    return a
                return _text_from_info(ctx.drop_level(a.handle, levels=levels))

            def bootstrap(a: HEText) -> HEText:
                count_op("bootstraps")
                return _text_from_info(ctx.bootstrap(a.handle))

            def free_text(text: HEText | None) -> None:
                if text is None or text.handle in freed_handles:
                    return
                ctx.free_ciphertext(text.handle)
                freed_handles.add(text.handle)

            def free_texts(texts: list[HEText]) -> None:
                for text in texts:
                    free_text(text)

            def zero_cipher(level: int) -> HEText:
                return encrypt(np.zeros((n_slots,), dtype=np.float64), level)

            def constant_vector(value: float) -> np.ndarray:
                cached = const_vector_cache.get(float(value))
                if cached is None:
                    cached = np.full((n_slots,), float(value), dtype=np.float64)
                    const_vector_cache[float(value)] = cached
                return cached

            def load_plaintext_cached(path: str) -> int:
                handle = plaintext_handle_cache.get(path)
                if handle is not None:
                    return int(handle)
                info = ctx.load_plaintext(artifact_root / path)
                handle = int(info["handle"])
                plaintext_handle_cache[path] = handle
                return handle

            def load_transform_cached(path: str) -> int:
                handle = transform_handle_cache.get(path)
                if handle is not None:
                    return int(handle)
                info = ctx.load_linear_transform(artifact_root / path)
                handle = int(info["handle"])
                transform_handle_cache[path] = handle
                return handle

            def load_grouped_transform_cached(path: str) -> int:
                handle = grouped_transform_handle_cache.get(path)
                if handle is not None:
                    return int(handle)
                info = ctx.load_grouped_linear_transform(artifact_root / path)
                handle = int(info["handle"])
                grouped_transform_handle_cache[path] = handle
                return handle

            def encoded_constant_plain(value: float, level: int) -> int:
                key = (int(level), float(value))
                handle = constant_plain_cache.get(key)
                if handle is not None:
                    return int(handle)
                info = ctx.encode_plain(constant_vector(value), level=level)
                handle = int(info["handle"])
                constant_plain_cache[key] = handle
                return handle

            def prepare_poly_plaintexts(coeffs: list[float], input_level: int) -> None:
                coeffs = trim_trailing_zero_coeffs(coeffs)
                if not coeffs:
                    return
                degree = len(coeffs) - 1
                for power in range(1, degree + 1):
                    coeff = float(coeffs[power])
                    if math.isclose(coeff, 0.0, rel_tol=0.0, abs_tol=1e-18):
                        continue
                    if math.isclose(coeff, 1.0, rel_tol=0.0, abs_tol=1e-12):
                        continue
                    encoded_constant_plain(coeff, input_level - (power - 1))
                constant = float(coeffs[0])
                if not math.isclose(constant, 0.0, rel_tol=0.0, abs_tol=1e-18):
                    encoded_constant_plain(constant, input_level - polynomial_depth(coeffs))

            def align_ciphertext_level(text: HEText, expected_level: int | None, *, node_name: str) -> HEText:
                if expected_level is None:
                    return text
                if text.level < expected_level:
                    raise RuntimeError(
                        f"Lattigo runtime produced level {text.level} for node {node_name}, "
                        f"below planned output_level {expected_level}"
                    )
                if text.level == expected_level:
                    return text
                aligned = drop_level(text, text.level - expected_level)
                free_text(text)
                return aligned

            def align_ciphertexts_level(texts: list[HEText], expected_level: int | None, *, node_name: str) -> list[HEText]:
                return [align_ciphertext_level(text, expected_level, node_name=node_name) for text in texts]

            def runtime_counts(node) -> dict[str, int]:
                counts = {
                    "ptxt_ctxt_add": 0,
                    "ptxt_ctxt_mul": 0,
                    "ctxt_ctxt_add": 0,
                    "ctxt_ctxt_mul": 0,
                    "rotations": 0,
                    "bootstraps": 0,
                }
                cost_model = node.meta.get("cost_model", {})
                if isinstance(cost_model, dict):
                    for event in cost_model.get("events", []):
                        op = str(event.get("op", ""))
                        count = int(event.get("count", 0))
                        if op == "padd":
                            counts["ptxt_ctxt_add"] += count
                        elif op == "pmult":
                            counts["ptxt_ctxt_mul"] += count
                        elif op == "cadd":
                            counts["ctxt_ctxt_add"] += count
                        elif op == "cmult":
                            counts["ctxt_ctxt_mul"] += count
                        elif op == "rot":
                            counts["rotations"] += count
                        elif op == "bootstrap":
                            counts["bootstraps"] += count
                return counts

            def append_runtime_profile(
                node,
                method: Any,
                online_time_s: float,
                outputs: list[HEText],
                *,
                actual_counts: Mapping[str, Any] | None = None,
                counts_source: str = "actual",
                extra_fields: Mapping[str, Any] | None = None,
            ) -> None:
                counts = runtime_counts(node) if counts_source != "actual" else zero_actual_counts()
                merge_actual_counts(counts, actual_counts)
                runtime_profile["total_online_time_s"] = float(runtime_profile["total_online_time_s"]) + float(online_time_s)
                entry = {
                    "name": node.name,
                    "kind": node.kind,
                    "method": None if method is None else str(method),
                    "execution_level": node.meta.get("execution_level"),
                    "output_level": node.meta.get("output_level"),
                    "num_outputs": len(outputs),
                    "online_time_s": float(online_time_s),
                    "counts_source": counts_source,
                    **counts,
                }
                if extra_fields is not None:
                    entry.update(dict(extra_fields))
                runtime_profile["nodes"].append(entry)

            def snapshot_counts() -> dict[str, int]:
                return zero_actual_counts() if active_counts is None else dict(active_counts)

            def diff_counts(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, int]:
                return {
                    key: int(after.get(key, 0)) - int(before.get(key, 0))
                    for key in count_keys
                }

            def lintrans(x: list[HEText], diags, T_rows, T_cols, output_rotations, n_slots, offline_spec: dict[str, Any] | None = None):
                if not x:
                    return [], 0.0, {}
                input_level = int(x[0].level)
                extra_fields = _grouped_lattigo_linear_profile(
                    diags,
                    int(T_rows),
                    int(T_cols),
                    int(n_slots),
                    int(output_rotations),
                )
                if offline_spec is not None and str(offline_spec.get("kind", "")).endswith("grouped_bsgs"):
                    row_paths = offline_spec.get("row_paths")
                    if isinstance(row_paths, list) and row_paths:
                        prepared_handle: int | None = None
                        outputs: list[HEText] = []
                        online_time_s = 0.0
                        load_paths = [str(path) for path in row_paths]
                        actual_counts = _linear_transform_runtime_counts(
                            diags,
                            int(T_rows),
                            int(T_cols),
                            int(n_slots),
                            int(output_rotations),
                        )
                        try:
                            first_info = ctx.load_grouped_linear_transform(artifact_root / load_paths[0])
                            first_handle = int(first_info["handle"])
                            try:
                                prep_start = time.perf_counter()
                                prep_info = ctx.prepare_grouped_linear_transform_inputs(
                                    [int(text.handle) for text in x],
                                    first_handle,
                                )
                                online_time_s += time.perf_counter() - prep_start
                                prepared_handle = int(prep_info["handle"])

                                eval_start = time.perf_counter()
                                first_payload = ctx.evaluate_prepared_grouped_linear_transform(
                                    prepared_handle,
                                    first_handle,
                                )
                                online_time_s += time.perf_counter() - eval_start
                                outputs.extend(_text_from_info(info) for info in first_payload.get("outputs", []))
                            finally:
                                ctx.delete_grouped_linear_transform(first_handle)

                            for path in load_paths[1:]:
                                row_info = ctx.load_grouped_linear_transform(artifact_root / path)
                                row_handle = int(row_info["handle"])
                                try:
                                    eval_start = time.perf_counter()
                                    payload = ctx.evaluate_prepared_grouped_linear_transform(
                                        prepared_handle,
                                        row_handle,
                                    )
                                    online_time_s += time.perf_counter() - eval_start
                                    outputs.extend(_text_from_info(info) for info in payload.get("outputs", []))
                                finally:
                                    ctx.delete_grouped_linear_transform(row_handle)
                        finally:
                            if prepared_handle is not None:
                                ctx.delete_prepared_grouped_linear_transform(prepared_handle)
                        if active_counts is not None:
                            merge_actual_counts(active_counts, actual_counts)
                        extra_fields["lintrans_row_shards_loaded"] = int(len(load_paths))
                        return outputs, online_time_s, extra_fields

                    grouped_handle = load_grouped_transform_cached(str(offline_spec["path"]))
                    start_time = time.perf_counter()
                    payload = ctx.evaluate_grouped_linear_transform(
                        [int(text.handle) for text in x],
                        grouped_handle,
                        include_stats=True,
                    )
                    online_time_s = time.perf_counter() - start_time
                    if active_counts is not None:
                        merge_actual_counts(active_counts, payload.get("stats"))
                    return ([_text_from_info(info) for info in payload.get("outputs", [])], online_time_s, extra_fields)

                def offline_rows_to_plan(spec: Mapping[str, Any]) -> dict[str, Any]:
                    rows: list[list[dict[str, Any]]] = []
                    for row_entry in spec.get("rows", []):
                        blocks: list[dict[str, Any]] = []
                        for block in row_entry.get("blocks", []):
                            diags_meta = [
                                {
                                    "bs": int(diag["bs"]),
                                    "gs": int(diag["gs"]),
                                    "path": str(diag["path"]),
                                }
                                for diag in block.get("diags", [])
                            ]
                            blocks.append({
                                "by": int(block["by"]),
                                "diags": diags_meta,
                            })
                        rows.append(blocks)
                    return {
                        "rows": rows,
                        "v_bs": [[int(v) for v in values] for values in spec.get("v_bs", [])],
                    }

                runtime_plan = (
                    offline_rows_to_plan(offline_spec)
                    if offline_spec is not None and str(offline_spec.get("kind", "")).endswith("_bsgs")
                    else _build_bsgs_linear_plan(diags, int(T_rows), int(T_cols), int(n_slots))
                )

                def mul_diag(source: HEText, diag_meta: Mapping[str, Any]) -> HEText:
                    path = diag_meta.get("path")
                    if path is not None:
                        return mul_plaintext(source, load_plaintext_cached(str(path)))
                    return mul_plain(source, np.asarray(diag_meta["values"], dtype=np.float64).reshape(-1))

                start_time = time.perf_counter()
                x_bs: list[dict[int, HEText]] = []
                for by, text in enumerate(x):
                    rotations: dict[int, HEText] = {0: text}
                    for bs in runtime_plan["v_bs"][by]:
                        if int(bs) == 0:
                            continue
                        rotations[int(bs)] = rotate(text, int(bs))
                    x_bs.append(rotations)

                try:
                    outputs: list[HEText] = []
                    for bx, row_blocks in enumerate(runtime_plan["rows"]):
                        gs_accs: dict[int, HEText] = {}
                        for block in row_blocks:
                            by = int(block["by"])
                            for diag_meta in block["diags"]:
                                source = x_bs[by][int(diag_meta["bs"])]
                                prod = mul_diag(source, diag_meta)
                                gs = int(diag_meta["gs"])
                                acc = gs_accs.get(gs)
                                if acc is None:
                                    gs_accs[gs] = prod
                                else:
                                    summed = add(acc, prod)
                                    free_text(acc)
                                    free_text(prod)
                                    gs_accs[gs] = summed

                        row_output: HEText | None = None
                        for gs in sorted(gs_accs):
                            term = gs_accs[gs]
                            if gs != 0:
                                rotated = rotate(term, gs)
                                free_text(term)
                                term = rotated
                            if row_output is None:
                                row_output = term
                            else:
                                summed = add(row_output, term)
                                free_text(row_output)
                                free_text(term)
                                row_output = summed
                        outputs.append(zero_cipher(input_level - 1) if row_output is None else row_output)

                    if output_rotations > 0:
                        assert len(outputs) == 1, (
                            "Expected batch size of 1 for linear layer with output rotations, "
                            f"got {len(outputs)}"
                        )
                        acc = outputs[0]
                        for offset in _lattigo_output_rotation_offsets(n_slots, int(output_rotations)):
                            rotated = rotate(acc, offset)
                            summed = add(acc, rotated)
                            free_text(acc)
                            free_text(rotated)
                            acc = summed
                        outputs[0] = acc
                    return outputs, time.perf_counter() - start_time, extra_fields
                finally:
                    for rotations in x_bs:
                        for bs, text in rotations.items():
                            if int(bs) != 0:
                                free_text(text)

            def dot_prod_int(ciphers: list[HEText], weight: list[int]) -> HEText:
                nonzero = [(c, w) for c, w in zip(ciphers, weight) if w != 0]
                if not nonzero:
                    level = ciphers[0].level if ciphers else 0
                    return zero_cipher(level)

                acc: HEText | None = None
                acc_owned = False
                for c, w in nonzero:
                    if w == 1:
                        if acc is None:
                            acc = c
                            acc_owned = False
                        else:
                            prev = acc
                            acc = add(acc, c)
                            if acc_owned:
                                free_text(prev)
                            acc_owned = True
                    elif w == -1:
                        if acc is None:
                            zero = zero_cipher(c.level)
                            acc = sub(zero, c)
                            free_text(zero)
                        else:
                            prev = acc
                            acc = sub(acc, c)
                            if acc_owned:
                                free_text(prev)
                        acc_owned = True
                    else:
                        raise ValueError(f"dot_prod_int expected weights in {{-1, 0, 1}}, got {w}")
                assert acc is not None
                if not acc_owned:
                    zero = zero_cipher(acc.level)
                    cloned = add(acc, zero)
                    free_text(zero)
                    acc = cloned
                return acc

            def eval_poly(x: HEText, coeffs: list[float]) -> HEText:
                coeffs = trim_trailing_zero_coeffs(coeffs)
                degree = len(coeffs) - 1
                target_level = x.level - polynomial_depth(coeffs)
                if degree <= 0:
                    return encrypt(constant_vector(float(coeffs[0])), target_level)

                powers: dict[int, HEText] = {1: x}
                for power in range(2, degree + 1):
                    powers[power] = mul_cipher(powers[power - 1], x)

                def scale_term(term: HEText, coeff: float) -> HEText:
                    if math.isclose(float(coeff), 1.0, rel_tol=0.0, abs_tol=1e-12):
                        return term
                    return mul_plaintext(term, encoded_constant_plain(float(coeff), term.level))

                acc = align_ciphertext_level(
                    scale_term(powers[degree], float(coeffs[degree])),
                    target_level,
                    node_name="poly",
                )

                for power in range(degree - 1, 0, -1):
                    coeff = float(coeffs[power])
                    if math.isclose(coeff, 0.0, rel_tol=0.0, abs_tol=1e-18):
                        continue
                    term = align_ciphertext_level(
                        scale_term(powers[power], coeff),
                        target_level,
                        node_name="poly",
                    )
                    acc = add(acc, term)

                constant = float(coeffs[0])
                if not math.isclose(constant, 0.0, rel_tol=0.0, abs_tol=1e-18):
                    acc = add_plaintext(acc, encoded_constant_plain(constant, target_level))
                return acc

            def eval_nonlinear(x: HEText, approx: dict[str, Any]) -> HEText:
                a, b = approx["interval"]
                payload = ctx.eval_chebyshev(
                    x.handle,
                    approx["coeffs"],
                    interval_a=float(a),
                    interval_b=float(b),
                    include_stats=True,
                )
                if active_counts is not None:
                    merge_actual_counts(active_counts, payload.get("stats"))
                return _text_from_info(payload)

            ciphers: dict[str, list[HEText]] = {}
            if any(node.kind == "bootstrap" for node in nodes):
                ctx.prepare_bootstrapper()
            best_layout, _ = source.best_algorithm
            x = inputs[0]
            x = convert_from_bchw(x, best_layout)
            x = pad_to_kN(x, n_slots).reshape(-1, n_slots)
            cs = [encrypt(vec, source.meta["output_level"]) for vec in x]
            ciphers[source.name] = align_ciphertexts_level(
                cs,
                source.meta.get("output_level"),
                node_name=source.name,
            )
            _update_peak_live_ciphertexts()

            for node in nodes[1:]:
                kind = node.kind
                _, method = node.best_algorithm
                online_time_s = 0.0
                active_counts = zero_actual_counts()
                extra_fields: dict[str, Any] | None = None
                resource_summary: dict[str, int] | None = None
                ctx.reset_runtime_stats()

                if kind == "conv2d" and method == DiagMethod.TOEPLITZ:
                    input = node_map[node.inputs[0]]
                    with (artifact_root / f"{node.name}.pkl").open("rb") as f:
                        result = pickle.load(f)
                    resource_summary = grouped_lintrans_resource_summary(
                        result["diags"],
                        result["T_rows"],
                        result["T_cols"],
                        result["output_rotations"],
                        n_slots,
                        input_ciphertexts=len(ciphers[input.name]),
                    )
                    offline_spec = None if manifest is None else manifest.get("linear_transforms", {}).get(node.name)
                    outputs, online_time_s, extra_fields = lintrans(
                        ciphers[input.name],
                        result["diags"],
                        result["T_rows"],
                        result["T_cols"],
                        result["output_rotations"],
                        n_slots,
                        offline_spec=offline_spec,
                    )
                elif kind == "conv2d" and method == DiagMethod.WINOGRAD2233:
                    input = node_map[node.inputs[0]]
                    with (artifact_root / f"{node.name}.pkl").open("rb") as f:
                        result = pickle.load(f)

                    R, S = node.attrs["kernel_size"]
                    Ht, Wt = result["Ht"], result["Wt"]
                    i2c_target, i2c_offset = result["i2c_target"], result["i2c_offset"]
                    diagss = result["diagss"]
                    output_rotations = result["output_rotations"]
                    ts_in, ts_out = (Ht + R - 1) * (Wt + S - 1), Ht * Wt
                    T_rows, T_cols = result["T_rows"], result["T_cols"]
                    offline_node = None if manifest is None else manifest.get("linear_transforms", {}).get(node.name)
                    explicit_rotations = sorted({
                        int(off)
                        for offsets in i2c_offset
                        for off in offsets
                        if int(off) != 0
                    })
                    explicit_rotated_ciphertexts = int(
                        int(T_cols)
                        * sum(1 for offsets in i2c_offset for off in offsets if int(off) != 0)
                    )
                    stage_plaintexts_total = 0
                    stage_rotation_switchkeys: set[int] = set(int(offset) for offset in explicit_rotations if int(offset) != 0)
                    max_stage_pre_rotated_ciphertexts = 0
                    max_stage_temporary_ciphertexts = 0
                    for diags in diagss:
                        grouped_plan = _build_grouped_lattigo_linear_plan(diags, int(T_rows), int(T_cols), int(n_slots))
                        stage_resources = _grouped_lattigo_ciphertext_resources(
                            grouped_plan,
                            input_ciphertexts=int(T_cols),
                            output_ciphertexts=int(T_rows),
                            output_rotations=int(output_rotations),
                        )
                        stage_plaintexts_total += int(_grouped_lattigo_plaintext_total(grouped_plan))
                        max_stage_pre_rotated_ciphertexts = max(
                            max_stage_pre_rotated_ciphertexts,
                            int(stage_resources["bsgs_pre_rotated_ciphertexts"]),
                        )
                        max_stage_temporary_ciphertexts = max(
                            max_stage_temporary_ciphertexts,
                            int(stage_resources["temporary_ciphertexts"]),
                        )
                        for values in grouped_plan["v_bs"]:
                            for value in values:
                                value = int(value)
                                if value != 0:
                                    stage_rotation_switchkeys.add(value)
                        for row in grouped_plan["rows"]:
                            for group in row:
                                gs = int(group["gs"])
                                if gs != 0:
                                    stage_rotation_switchkeys.add(gs)
                        for offset in _lattigo_output_rotation_offsets(n_slots, int(output_rotations)):
                            if int(offset) != 0:
                                stage_rotation_switchkeys.add(int(offset))
                    resource_summary = _winograd2233_lattigo_ciphertext_resources(
                        input_ciphertexts=int(len(ciphers[input.name])),
                        output_ciphertexts=int(ts_out * T_rows),
                        explicit_rotated_ciphertexts=int(explicit_rotated_ciphertexts),
                        d_tilde_ciphertexts=int(ts_in * T_cols),
                        e_tilde_ciphertexts=int(ts_in * T_rows),
                        stage_output_ciphertexts=int(T_rows),
                        max_stage_temporary_ciphertexts=int(max_stage_temporary_ciphertexts),
                        max_stage_bsgs_pre_rotated_ciphertexts=int(max_stage_pre_rotated_ciphertexts),
                        plaintexts=int(stage_plaintexts_total),
                        rotation_switchkeys=int(len(stage_rotation_switchkeys)),
                    )
                    if explicit_rotations:
                        ctx.ensure_linear_transform_keys([], explicit_rotations)

                    explicit_before = snapshot_counts()
                    explicit_start = time.perf_counter()
                    d_tilde = cast(list[list[HEText]], [[None for _ in range(T_cols)] for _ in range(ts_in)])
                    xt = cast(list[list[HEText]], [[None for _ in range(T_cols)] for _ in range(ts_out)])
                    x = ciphers[input.name]
                    for i in range(T_cols * Ht * Wt):
                        tile_idx = i // T_cols
                        cipher_idx = i % T_cols
                        xt[tile_idx][cipher_idx] = x[i]

                    c = cast(list[list[HEText]], [[None for _ in range(ts_in)] for _ in range(T_cols)])
                    for k in range(ts_out):
                        for i in range(T_cols):
                            for j in range(ts_out):
                                tar, off = i2c_target[k][j], i2c_offset[k][j]
                                c[i][tar] = xt[k][i] if int(off) == 0 else rotate(xt[k][i], int(off))

                    for i in range(ts_in):
                        for j in range(T_cols):
                            d_tilde[i][j] = dot_prod_int(c[j], result["B_kron"][i])
                    explicit_time_s = time.perf_counter() - explicit_start
                    online_time_s += explicit_time_s
                    explicit_after = snapshot_counts()

                    outputs = cast(list[HEText], [None for _ in range(ts_out * T_rows)])
                    e_tilde = cast(list[list[HEText]], [[None for _ in range(ts_in)] for _ in range(T_rows)])
                    stage_before = snapshot_counts()
                    stage_time_s = 0.0
                    stage_profile_totals: dict[str, int] = {
                        "lintrans_rows_executed": 0,
                        "lintrans_groups_executed": 0,
                        "lintrans_nonzero_groups_executed": 0,
                        "lintrans_terms_executed": 0,
                        "lintrans_pre_rotations_executed": 0,
                        "lintrans_output_rotations_executed": 0,
                        "lintrans_row_finalizations_executed": 0,
                    }
                    for i in range(ts_in):
                        stage_spec = None
                        if offline_node is not None and i < len(offline_node.get("stages", [])):
                            stage_spec = offline_node["stages"][i]
                        outs, lintrans_time_s, stage_extra_fields = lintrans(
                            d_tilde[i],
                            diagss[i],
                            T_rows,
                            T_cols,
                            output_rotations,
                            n_slots,
                            offline_spec=stage_spec,
                        )
                        online_time_s += lintrans_time_s
                        stage_time_s += lintrans_time_s
                        for key in stage_profile_totals:
                            stage_profile_totals[key] += int(stage_extra_fields.get(key, 0))
                        for j in range(T_rows):
                            e_tilde[j][i] = outs[j]
                    stage_after = snapshot_counts()
                    tail_before = snapshot_counts()
                    tail_start = time.perf_counter()
                    for i in range(T_rows):
                        for j in range(ts_out):
                            idx = j * T_rows + i
                            outputs[idx] = dot_prod_int(e_tilde[i], result["A_kron"][j])
                    tail_time_s = time.perf_counter() - tail_start
                    online_time_s += tail_time_s
                    tail_after = snapshot_counts()
                    extra_fields = {
                        **stage_profile_totals,
                        "winograd_stage_count": int(ts_in),
                        "winograd_explicit_time_s": float(explicit_time_s),
                        "winograd_stage_time_s": float(stage_time_s),
                        "winograd_tail_time_s": float(tail_time_s),
                    }
                    for prefix, counts in (
                        ("winograd_explicit", diff_counts(explicit_before, explicit_after)),
                        ("winograd_stage", diff_counts(stage_before, stage_after)),
                        ("winograd_tail", diff_counts(tail_before, tail_after)),
                    ):
                        for key, value in counts.items():
                            extra_fields[f"{prefix}_{key}"] = int(value)
                elif kind == "avgpool2d" and method == DiagMethod.AVGPOOLADD:
                    input = node_map[node.inputs[0]]
                    with (artifact_root / f"{node.name}.pkl").open("rb") as f:
                        indices = pickle.load(f)
                    resource_summary = {
                        "ciphertexts_in": int(len(ciphers[input.name])),
                        "ciphertexts_out": int(len(indices)),
                        "temporary_ciphertexts": int(len(indices)),
                        "plaintexts": 0,
                        "rotation_switchkeys": 0,
                        "relinearization_keys": 0,
                        "bootstrap_keyset": 0,
                    }
                    start_time = time.perf_counter()
                    outputs = []
                    for src_indices in indices:
                        sources = [ciphers[input.name][i] for i in src_indices]
                        weights = [1 for _ in src_indices]
                        outputs.append(dot_prod_int(sources, weights))
                    online_time_s = time.perf_counter() - start_time
                elif kind == "avgpool2d" and method == DiagMethod.AVGPOOL:
                    input = node_map[node.inputs[0]]
                    with (artifact_root / f"{node.name}.pkl").open("rb") as f:
                        result = pickle.load(f)
                    resource_summary = grouped_lintrans_resource_summary(
                        result["diags"],
                        result["T_rows"],
                        result["T_cols"],
                        result["output_rotations"],
                        n_slots,
                        input_ciphertexts=len(ciphers[input.name]),
                    )
                    offline_spec = None if manifest is None else manifest.get("linear_transforms", {}).get(node.name)
                    outputs, online_time_s, extra_fields = lintrans(
                        ciphers[input.name],
                        result["diags"],
                        result["T_rows"],
                        result["T_cols"],
                        result["output_rotations"],
                        n_slots,
                        offline_spec=offline_spec,
                    )
                elif kind == "bias_add":
                    input = node_map[node.inputs[0]]
                    offline_bias = None if manifest is None else manifest.get("bias_plaintexts", {}).get(node.name)
                    bias_plaintexts = 0
                    if offline_bias is not None:
                        plain_handles = [load_plaintext_cached(str(path)) for path in offline_bias.get("paths", [])]
                        bias_plaintexts = len(plain_handles)
                        start_time = time.perf_counter()
                        outputs = [
                            add_plaintext(c, pt_handle)
                            for c, pt_handle in zip(ciphers[input.name], plain_handles)
                        ]
                    else:
                        with (artifact_root / f"{node.name}.pkl").open("rb") as f:
                            bias = pickle.load(f)
                        bias_plaintexts = len(bias)
                        start_time = time.perf_counter()
                        outputs = [
                            add_plain(c, vec)
                            for c, vec in zip(ciphers[input.name], bias)
                        ]
                    resource_summary = {
                        "ciphertexts_in": int(len(ciphers[input.name])),
                        "ciphertexts_out": int(bias_plaintexts),
                        "temporary_ciphertexts": int(bias_plaintexts),
                        "plaintexts": int(bias_plaintexts),
                        "rotation_switchkeys": 0,
                        "relinearization_keys": 0,
                        "bootstrap_keyset": 0,
                    }
                    online_time_s = time.perf_counter() - start_time
                elif kind == "poly":
                    input = node_map[node.inputs[0]]
                    coeffs = cast(list[float], node.attrs["coeffs"])
                    constant_plaintexts = 0
                    trimmed_coeffs = trim_trailing_zero_coeffs(coeffs)
                    if trimmed_coeffs:
                        degree = len(trimmed_coeffs) - 1
                        constant_plaintexts += sum(
                            1
                            for power in range(1, degree + 1)
                            if not math.isclose(float(trimmed_coeffs[power]), 0.0, rel_tol=0.0, abs_tol=1e-18)
                            and not math.isclose(float(trimmed_coeffs[power]), 1.0, rel_tol=0.0, abs_tol=1e-12)
                        )
                        if not math.isclose(float(trimmed_coeffs[0]), 0.0, rel_tol=0.0, abs_tol=1e-18):
                            constant_plaintexts += 1
                    resource_summary = {
                        "ciphertexts_in": int(len(ciphers[input.name])),
                        "ciphertexts_out": int(len(ciphers[input.name])),
                        "temporary_ciphertexts": int(max(0, len(trimmed_coeffs) - 2) * len(ciphers[input.name])),
                        "plaintexts": 0,
                        "rotation_switchkeys": 0,
                        "relinearization_keys": int(1 if len(trimmed_coeffs) >= 3 else 0),
                        "bootstrap_keyset": 0,
                        "runtime_constant_plaintexts_requested": int(constant_plaintexts),
                    }
                    for c in ciphers[input.name]:
                        prepare_poly_plaintexts(coeffs, c.level)
                    start_time = time.perf_counter()
                    outputs = [eval_poly(c, coeffs) for c in ciphers[input.name]]
                    online_time_s = time.perf_counter() - start_time
                elif kind == "nonlinear":
                    input = node_map[node.inputs[0]]
                    resource_summary = {
                        "ciphertexts_in": int(len(ciphers[input.name])),
                        "ciphertexts_out": int(len(ciphers[input.name])),
                        "temporary_ciphertexts": 0,
                        "plaintexts": 0,
                        "rotation_switchkeys": 0,
                        "relinearization_keys": 1,
                        "bootstrap_keyset": 0,
                    }
                    start_time = time.perf_counter()
                    outputs = [eval_nonlinear(c, node.attrs["approximation"]) for c in ciphers[input.name]]
                    online_time_s = time.perf_counter() - start_time
                elif kind == "linear":
                    input = node_map[node.inputs[0]]
                    with (artifact_root / f"{node.name}.pkl").open("rb") as f:
                        result = pickle.load(f)
                    resource_summary = grouped_lintrans_resource_summary(
                        result["diags"],
                        result["T_rows"],
                        result["T_cols"],
                        result["output_rotations"],
                        n_slots,
                        input_ciphertexts=len(ciphers[input.name]),
                    )
                    offline_spec = None if manifest is None else manifest.get("linear_transforms", {}).get(node.name)
                    outputs, online_time_s, extra_fields = lintrans(
                        ciphers[input.name],
                        result["diags"],
                        result["T_rows"],
                        result["T_cols"],
                        result["output_rotations"],
                        n_slots,
                        offline_spec=offline_spec,
                    )
                elif kind == "bootstrap":
                    input = node_map[node.inputs[0]]
                    resource_summary = {
                        "ciphertexts_in": int(len(ciphers[input.name])),
                        "ciphertexts_out": int(len(ciphers[input.name])),
                        "temporary_ciphertexts": int(len(ciphers[input.name])),
                        "plaintexts": 0,
                        "rotation_switchkeys": 0,
                        "relinearization_keys": 0,
                        "bootstrap_keyset": 1,
                    }
                    start_time = time.perf_counter()
                    outputs = [bootstrap(c) for c in ciphers[input.name]]
                    online_time_s = time.perf_counter() - start_time
                elif kind == "add":
                    lhs = node_map[node.inputs[0]]
                    rhs = node_map[node.inputs[1]]
                    resource_summary = {
                        "ciphertexts_in": int(len(ciphers[lhs.name]) + len(ciphers[rhs.name])),
                        "ciphertexts_out": int(len(ciphers[lhs.name])),
                        "temporary_ciphertexts": int(len(ciphers[lhs.name])),
                        "plaintexts": 0,
                        "rotation_switchkeys": 0,
                        "relinearization_keys": 0,
                        "bootstrap_keyset": 0,
                    }
                    start_time = time.perf_counter()
                    outputs = [add(i, j) for i, j in zip(ciphers[lhs.name], ciphers[rhs.name])]
                    online_time_s = time.perf_counter() - start_time
                elif kind == "drop_levels":
                    input = node_map[node.inputs[0]]
                    levels_consumed = node.meta["cost_model"]["levels_consumed"]
                    resource_summary = {
                        "ciphertexts_in": int(len(ciphers[input.name])),
                        "ciphertexts_out": int(len(ciphers[input.name])),
                        "temporary_ciphertexts": int(len(ciphers[input.name])),
                        "plaintexts": 0,
                        "rotation_switchkeys": 0,
                        "relinearization_keys": 0,
                        "bootstrap_keyset": 0,
                    }
                    start_time = time.perf_counter()
                    outputs = [drop_level(c, levels_consumed) for c in ciphers[input.name]]
                    online_time_s = time.perf_counter() - start_time
                else:
                    raise NotImplementedError(f"Unsupported node kind {kind} in lattigo run")

                outputs = align_ciphertexts_level(
                    outputs,
                    node.meta.get("output_level"),
                    node_name=node.name,
                )
                if isinstance(resource_summary, dict) and kind in {"poly", "nonlinear"}:
                    resource_summary["relinearization_keys"] = int(active_counts.get("ctxt_ctxt_mul", 0) > 0)
                if isinstance(resource_summary, dict):
                    resource_summary["ciphertexts_out"] = int(len(outputs))
                memory_stats = current_runtime_memory_stats()
                runtime_profile["runtime_constant_plaintexts_total"] = max(
                    int(runtime_profile.get("runtime_constant_plaintexts_total", 0)),
                    int(len(constant_plain_cache)),
                )
                if extra_fields is None:
                    extra_fields = {}
                extra_fields.update(memory_stats)
                if isinstance(resource_summary, dict):
                    extra_fields["resource_summary"] = dict(resource_summary)
                ciphers[node.name] = outputs
                counts_source = "estimated" if kind == "bootstrap" else "actual"
                append_runtime_profile(
                    node,
                    method,
                    online_time_s,
                    outputs,
                    actual_counts=None if counts_source != "actual" else active_counts,
                    counts_source=counts_source,
                    extra_fields=locals().get("extra_fields"),
                )
                for input_name in node.inputs:
                    remaining_uses[input_name] -= 1
                    if remaining_uses[input_name] == 0 and input_name in ciphers and input_name != sink.name:
                        free_texts(ciphers.pop(input_name))
                _update_peak_live_ciphertexts()
                print(f"Processed node {node.name} ({kind}), level={ciphers[node.name][0].level}")

            best_layout, _ = sink.best_algorithm
            output_dimension = math.prod(best_layout.batchsize) * best_layout.C * best_layout.H * best_layout.W
            output = np.concatenate([ctx.decrypt(t.handle) for t in ciphers[sink.name]], axis=0)[:output_dimension]
            output = torch.as_tensor(output, dtype=torch.float64)
            output = convert_to_bchw(output, best_layout)
            self.last_lattigo_profile = _finalize_lattigo_online_profile(runtime_profile)
            return output.flatten()

    def run(
        self,
        *inputs: torch.Tensor,
        backend: Backend,
        config_path: str | os.PathLike[str] | None = None,
        artifact_dir: str | os.PathLike[str] | None = None,
    ):
        target_backend = Backend.from_value(backend)
        if target_backend is Backend.TORCH:
            return self.forward(*inputs)

        if target_backend not in {Backend.DEBUG, Backend.LATTIGO}:
            raise NotImplementedError
        if artifact_dir is None:
            raise AssertionError("artifact_dir must be specified for FHE run")
        if not inputs:
            raise ValueError("run expects at least one input tensor")
        if not all(isinstance(x, torch.Tensor) for x in inputs):
            raise TypeError("run currently only supports tensor inputs")
        if not all(x.ndim >= 1 for x in inputs):
            raise ValueError("run expects batched tensor inputs with rank >= 1")

        with (Path(artifact_dir) / "cfg.pkl").open("rb") as f:
            saved = pickle.load(f)

        source = saved["source"]
        sink = saved["sink"]
        assert source.best_algorithm is not None
        assert sink.best_algorithm is not None
        compiled_batch = int(source.best_algorithm[0].B)
        if compiled_batch <= 0:
            raise ValueError(f"compiled batch size must be positive, got {compiled_batch}")

        input_batches = [int(x.shape[0]) for x in inputs]
        runtime_batch = input_batches[0]
        if not all(batch == runtime_batch for batch in input_batches):
            raise ValueError(
                f"all runtime inputs must share the same batch dimension, got {input_batches}"
            )

        def merge_lattigo_profiles(profiles: list[dict[str, Any]]) -> dict[str, Any] | None:
            if not profiles:
                return None
            merged: dict[str, Any] = {
                "backend": "lattigo",
                "n_slots": profiles[0].get("n_slots"),
                "ring_type": profiles[0].get("ring_type"),
                "chunks": len(profiles),
                "total_online_time_s": sum(float(profile.get("total_online_time_s", 0.0)) for profile in profiles),
                "peak_live_ciphertexts": max(int(profile.get("peak_live_ciphertexts", 0)) for profile in profiles),
                "runtime_constant_plaintexts_total": max(
                    int(profile.get("runtime_constant_plaintexts_total", 0))
                    for profile in profiles
                ),
                "nodes": [],
            }
            max_nodes = max(len(profile.get("nodes", [])) for profile in profiles)
            count_keys = (
                "online_time_s",
                "ptxt_ctxt_add",
                "ptxt_ctxt_mul",
                "ctxt_ctxt_add",
                "ctxt_ctxt_mul",
                "rotations",
                "bootstraps",
            )
            known_keys = {
                "name",
                "kind",
                "method",
                "execution_level",
                "output_level",
                "num_outputs",
                "counts_source",
                *count_keys,
            }
            max_extra_keys = {
                "peak_rss_kib",
                "peak_swap_kib",
                "peak_memory_kib",
                "peak_memory_delta_kib",
                "peak_go_alloc_kib",
                "peak_go_alloc_delta_kib",
                "peak_go_sys_kib",
            }
            for idx in range(max_nodes):
                samples = [
                    profile["nodes"][idx]
                    for profile in profiles
                    if idx < len(profile.get("nodes", []))
                ]
                if not samples:
                    continue
                merged_node = {
                    "name": samples[0].get("name"),
                    "kind": samples[0].get("kind"),
                    "method": samples[0].get("method"),
                    "execution_level": samples[0].get("execution_level"),
                    "output_level": samples[0].get("output_level"),
                    "num_outputs": samples[0].get("num_outputs"),
                    "counts_source": samples[0].get("counts_source", "actual"),
                }
                for key in count_keys:
                    if key == "online_time_s":
                        merged_node[key] = sum(float(sample.get(key, 0.0)) for sample in samples)
                    else:
                        merged_node[key] = sum(int(sample.get(key, 0)) for sample in samples)
                extra_keys = set().union(*(sample.keys() for sample in samples)) - known_keys
                for key in sorted(extra_keys):
                    values = [sample[key] for sample in samples if key in sample]
                    if not values:
                        continue
                    if key in max_extra_keys:
                        merged_node[key] = max(int(value) for value in values)
                        continue
                    if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
                        if all(isinstance(value, int) and not isinstance(value, bool) for value in values):
                            merged_node[key] = sum(int(value) for value in values)
                        else:
                            merged_node[key] = sum(float(value) for value in values)
                    elif all(value == values[0] for value in values[1:]):
                        merged_node[key] = values[0]
                merged["nodes"].append(merged_node)
            return merged

        sink_layout, _ = sink.best_algorithm
        per_sample_output = int(sink_layout.C_real * sink_layout.H_real * sink_layout.W_real)

        if target_backend is Backend.DEBUG:
            def run_once(*chunk_inputs: torch.Tensor) -> torch.Tensor:
                return self._run_clear(
                    *chunk_inputs,
                    config_path=config_path,
                    artifact_dir=artifact_dir,
                )

            if runtime_batch == compiled_batch:
                return run_once(*inputs)

            outputs: list[torch.Tensor] = []
            for start in range(0, runtime_batch, compiled_batch):
                stop = min(start + compiled_batch, runtime_batch)
                chunk_size = stop - start
                chunk_inputs = []
                for x in inputs:
                    chunk = x[start:stop]
                    if chunk_size < compiled_batch:
                        pad = x.new_zeros((compiled_batch - chunk_size, *x.shape[1:]))
                        chunk = torch.cat((chunk, pad), dim=0)
                    chunk_inputs.append(chunk)
                outputs.append(run_once(*chunk_inputs)[:chunk_size * per_sample_output])
            return torch.cat(outputs, dim=0)

        from ..backends.lattigo_bridge import init_context, wise_he_config_to_lattigo_init_config

        assert config_path is not None, "config_path must be specified for lattigo run"
        he_config = load_he_config(config_path)
        artifact_root = Path(artifact_dir)
        manifest = _load_lattigo_manifest(artifact_root)
        keys_dir = artifact_root / str(manifest["keys_dir"]) if isinstance(manifest, dict) and "keys_dir" in manifest else _lattigo_artifact_paths(artifact_root)["keys"]
        resource_cache: dict[str, Any] = {}
        lattigo_profiles: list[dict[str, Any]] = []

        with init_context(wise_he_config_to_lattigo_init_config(he_config)) as lattigo_ctx:
            if keys_dir.exists():
                lattigo_ctx.load_context_material(keys_dir)

            def run_once(*chunk_inputs: torch.Tensor) -> torch.Tensor:
                return self._run_lattigo(
                    *chunk_inputs,
                    config_path=config_path,
                    artifact_dir=artifact_dir,
                    _ctx=lattigo_ctx,
                    _manifest=manifest,
                    _resource_cache=resource_cache,
                )

            if runtime_batch == compiled_batch:
                output = run_once(*inputs)
                self.last_lattigo_profile = _finalize_lattigo_online_profile(getattr(self, "last_lattigo_profile", None))
                _report_lattigo_online_profile(getattr(self, "last_lattigo_profile", None))
                return output

            outputs: list[torch.Tensor] = []
            for start in range(0, runtime_batch, compiled_batch):
                stop = min(start + compiled_batch, runtime_batch)
                chunk_size = stop - start
                chunk_inputs = []
                for x in inputs:
                    chunk = x[start:stop]
                    if chunk_size < compiled_batch:
                        pad = x.new_zeros((compiled_batch - chunk_size, *x.shape[1:]))
                        chunk = torch.cat((chunk, pad), dim=0)
                    chunk_inputs.append(chunk)
                outputs.append(run_once(*chunk_inputs)[:chunk_size * per_sample_output])
                chunk_profile = getattr(self, "last_lattigo_profile", None)
                if isinstance(chunk_profile, dict):
                    lattigo_profiles.append(deepcopy(chunk_profile))

        merged_profile = merge_lattigo_profiles(lattigo_profiles)
        if merged_profile is not None:
            self.last_lattigo_profile = _finalize_lattigo_online_profile(merged_profile)
        _report_lattigo_online_profile(getattr(self, "last_lattigo_profile", None))
        return torch.cat(outputs, dim=0)
