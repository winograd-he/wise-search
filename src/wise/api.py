#!/home/jyh/project/wise-iccad/.venv/bin/python3
# run  := python3 main.py
# dir  := /home/jyh/project/wise-iccad
# kid  :=

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Sequence
import time

import torch
import torch.fx as fx
import torch.nn as nn
from collections import defaultdict

from .backends.factory import build_backend_runner
from .config import Backend, CompileConfig
from .cost_model import CostBenchmark, CostEvent, NodeCostModel
from .dtypes import clone_module_to_fhe_float64, to_fhe_float64_inputs
from .frontend.analysis import analyze_graph, override_batch_size_meta
from .frontend.tracer import trace_model
from .frontend.utils import convert_from_bchw, convert_to_bchw, pad_to_kN
from .he_config import load_he_config
from .ir import IRGraph, lower_to_ir
from .ir.lowering import analyze_lowered_ir
from queue import Queue
import pickle
from wise.ir import (
    DiagMethod,
    avgpool_diagonalize,
    fc_diagonalize,
    toeplitz_diagonalize,
    winograd2233_diagonalize,
)
import math
import numpy as np

@dataclass
class CompiledModel:
    fx_module: fx.GraphModule | None
    ir: IRGraph
    backend: Backend
    runner: Any
    n_slots: int | None = None
    he_config_path: str | None = None
    artifact_dir: Path | None = None
    source_level: int | None = None
    bootstrap_plan_cost: float | None = None
    layout_search_cost: float | None = None
    search_variant: str | None = None

    def __call__(self, *inputs: torch.Tensor):
        return self.runner(*inputs)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["fx_module"] = None
        state["runner"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.runner = build_backend_runner(self.ir, self.backend)

    def _graphviz_benchmark(self) -> CostBenchmark | None:
        if self.he_config_path is None:
            return None
        try:
            return CostBenchmark.from_config_mapping(load_he_config(self.he_config_path).benchmark)
        except Exception:
            return None

    def _node_cost_model(self, node) -> NodeCostModel | None:
        cost_model = node.meta.get("_cost_model_obj")
        if isinstance(cost_model, NodeCostModel):
            return cost_model

        payload = node.meta.get("cost_model")
        if not isinstance(payload, dict):
            return None

        raw_events = payload.get("events", [])
        if not isinstance(raw_events, list):
            return None

        events: list[CostEvent] = []
        for raw_event in raw_events:
            if not isinstance(raw_event, dict):
                return None
            events.append(
                CostEvent(
                    op=str(raw_event["op"]),
                    level_offset=int(raw_event.get("level_offset", 0)),
                    count=int(raw_event.get("count", 0)),
                )
            )
        return NodeCostModel(
            kind=str(payload.get("kind", node.kind)),
            events=tuple(events),
            levels_consumed=int(payload.get("levels_consumed", 0)),
            note=payload.get("note"),
        )

    @staticmethod
    def _format_cost(cost: float | None) -> str | None:
        if cost is None or not math.isfinite(cost):
            return None
        rounded = round(cost)
        if abs(cost - rounded) < 1e-9:
            return str(int(rounded))
        if abs(cost) >= 1000:
            return f"{cost:.1f}"
        return f"{cost:.2f}"

    def _node_graphviz_cost(self, node, benchmark: CostBenchmark | None) -> str | None:
        if benchmark is None:
            return None
        execution_level = node.meta.get("execution_level")
        if not isinstance(execution_level, int):
            return None
        cost_model = self._node_cost_model(node)
        if cost_model is None:
            return None
        return self._format_cost(cost_model.query_exact(execution_level, benchmark))

    def dump_ir(self) -> str:
        lines: List[str] = []
        for node in self.ir.nodes:
            ins = ", ".join(node.inputs)
            summary: List[str] = []
            if node.kind == "nonlinear":
                summary.append(f"fn={node.attrs['function_name']}")
                summary.append(f"depth={node.attrs['depth']}")
            if node.kind == "poly":
                summary.append(f"fn={node.attrs['function_name']}")
                summary.append(f"degree={node.attrs['degree']}")
                summary.append(f"depth={node.attrs['depth']}")
            if node.kind == "bootstrap":
                summary.append(f"source_level={node.attrs['source_level']}")
            if node.kind == "drop_levels":
                summary.append(f"levels={node.attrs['levels']}")
            if "shape" in node.meta:
                summary.append(f"shape={node.meta['shape']}")
            if "min" in node.meta and "max" in node.meta:
                summary.append(f"range=[{node.meta['min']:.4f}, {node.meta['max']:.4f}]")
            lines.append(f"{node.name:12s} = {node.kind:7s}({ins})  {'; '.join(summary)}")
        lines.append(f"return {', '.join(self.ir.outputs)}")
        return "\n".join(lines)

    def dump_graphviz(self) -> str:
        edges = defaultdict(list)
        map = {}
        benchmark = self._graphviz_benchmark()
        s = ""
        s += "digraph {\n"
        s += "    node [shape=record];\n"
        s += "\n"
        for node in self.ir.nodes:
            map[node.name] = node
            assert node.best_algorithm is not None
            best_layout, best_alg = node.best_algorithm
            alg = f"| method={best_alg}" if node.kind in ["conv2d", "avgpool2d", "linear"] else ""
            drop = f"| drop={node.attrs['levels']}" if node.kind == "drop_levels" else ""
            execution_level = node.meta.get("execution_level")
            output_level = node.meta.get("output_level")
            cost = self._node_graphviz_cost(node, benchmark)
            cost_field = "" if cost is None else f"| cost={cost}"
            s += (
                f"    {node.name} [label=\"{{shape={node.meta['shape']} | "
                f"logical=(C={best_layout.C}, H={best_layout.H}, W={best_layout.W}) | "
                f"real=(C={best_layout.C_real}, H={best_layout.H_real}, W={best_layout.W_real}) | "
                f"min={node.meta['min']:.2f}, max={node.meta['max']:.2f} | "
                f"batchsize={best_layout.batchsize}, tilesize={best_layout.tilesize}, gap={best_layout.gap}{alg}{drop} | "
                f"exec={execution_level}, level={output_level}{cost_field}}}\"];\n"
            )
            for i in node.inputs:
                edges[i].append((node.name, node.kind))
        for u, vs in edges.items():
            for v, kind in vs:
                s += f"    {u} -> {v} [label=\"{kind} (levels={map[v].meta['cost_model']['levels_consumed']})\"];\n"
        s += "}\n"
        return s

    def dump_backend_plan(self, target_backend: Backend | str | None = None) -> str:
        backend = self.backend if target_backend is None else Backend.from_value(target_backend)
        lines: List[str] = [f"Backend plan for: {backend.value}"]
        for node in self.ir.nodes:
            if node.kind == "input":
                lines.append(f"- {node.name}: input ciphertext/plaintext placeholder")
            elif node.kind == "linear":
                lines.append(f"- {node.name}: lower Linear -> packed diagonal linear transform")
            elif node.kind == "conv2d":
                lines.append(f"- {node.name}: lower Conv2d -> Toeplitz/diagonal-style linear transform")
            elif node.kind == "avgpool2d":
                lines.append(f"- {node.name}: lower AvgPool2d -> packed diagonal pooling transform")
            elif node.kind == "batchnorm2d":
                lines.append(f"- {node.name}: lower BatchNorm2d -> per-channel affine transform")
            elif node.kind == "bias_add":
                lines.append(f"- {node.name}: lower BiasAdd -> plaintext bias add")
            elif node.kind == "poly":
                lines.append(
                    f"- {node.name}: lower Poly(degree={node.attrs['degree']}) "
                    f"-> exact polynomial evaluation with depth={node.attrs['depth']}"
                )
            elif node.kind == "nonlinear":
                impl = node.attrs.get("implementation")
                impl_suffix = "" if impl is None else f"; implementation={impl!r}"
                lines.append(
                    f"- {node.name}: lower Nonlinear({node.attrs['function_name']}) "
                    f"-> backend-specific approximation with depth<={node.attrs['depth']}{impl_suffix}"
                )
            elif node.kind == "bootstrap":
                lines.append(
                    f"- {node.name}: lower Bootstrap -> refresh ciphertext at level=1 to source_level={node.attrs['source_level']}"
                )
            elif node.kind == "drop_levels":
                lines.append(
                    f"- {node.name}: lower DropLevels -> drop ciphertext from execution_level={node.meta['execution_level']} "
                    f"to output_level={node.meta['output_level']} by {node.attrs['levels']} level(s)"
                )
            elif node.kind == "add":
                lines.append(f"- {node.name}: lower Add -> ciphertext add")
        lines.append("(Only the torch reference backend is executable today.)")
        return "\n".join(lines)

    def pack(self, n_slots, artifact_path):
        def toposort():
            degree: dict[str, int] = {}
            edges: dict[str, list[str]] = {}
            rev_edges: dict[str, list[str]] = {}
            sources = []
            name2idx: dict[str, int] = {}
            map = {}

            for (idx, node) in enumerate(self.ir.nodes):
                map[node.name] = node
                degree[node.name] = len(node.inputs)
                edges[node.name] = []
                rev_edges[node.name] = list(node.inputs)
                name2idx[node.name] = idx
                if degree[node.name] == 0:
                    sources.append(node.name)
            if len(sources) != 1:
                raise ValueError(f"Expected exactly one input node, got {len(sources)}")
            source = sources[0]
            for node in self.ir.nodes:
                for input in node.inputs:
                    edges[input].append(node.name)
            sinks = [name for name, es in edges.items() if len(es) == 0]
            if len(sinks) != 1:
                raise ValueError(f"Expected exactly one output node, got {len(sinks)}")
            sink = sinks[0]
            nodes = []
            q = Queue()
            q.put(source)
            while not q.empty():
                name = q.get()
                nodes.append(self.ir.nodes[name2idx[name]])
                for nxt in edges[name]:
                    degree[nxt] -= 1
                    if degree[nxt] == 0:
                        q.put(nxt)
            return self.ir.nodes[name2idx[source]], self.ir.nodes[name2idx[sink]], nodes, map

        source, sink, nodes, map = toposort()
        packable_kinds = {"conv2d", "avgpool2d", "bias_add", "linear"}
        pack_nodes = [node for node in nodes[1:] if node.kind in packable_kinds]
        total_pack_steps = len(pack_nodes) + 1
        completed_steps = 0
        pack_start = time.perf_counter()

        saved = {
            "source": source,
            "sink": sink,
            "nodes": nodes,
            "map": map,
        }

        # dag
        for node in nodes[1:]:
            kind = node.kind
            out_layout, method = node.best_algorithm
            artifact_file: Path | None = None
            if kind in packable_kinds:
                completed_steps += 1
                print(
                    f"[pack {completed_steps}/{total_pack_steps}] "
                    f"{node.name}: {kind} method={method}",
                    flush=True,
                )
                node_start = time.perf_counter()
            if kind == "conv2d" and method == DiagMethod.TOEPLITZ:
                kernel = node.attrs["weight"]
                stride = node.attrs["stride"]
                R, S = node.attrs["kernel_size"]
                input = map[node.inputs[0]]
                in_layout, _ = input.best_algorithm
                result = toeplitz_diagonalize(in_layout, out_layout, R, S, stride, kernel, n_slots=n_slots)
                artifact_file = artifact_path / f"{node.name}.pkl"
                with artifact_file.open("wb") as f:
                    pickle.dump(result, f)
            elif kind == "conv2d" and method == DiagMethod.WINOGRAD2233:
                kernel = node.attrs["weight"]
                stride = node.attrs["stride"]
                R, S = node.attrs["kernel_size"]
                input = map[node.inputs[0]]
                in_layout, _ = input.best_algorithm
                result = winograd2233_diagonalize(in_layout, out_layout, R, S, stride, kernel, n_slots=n_slots)
                artifact_file = artifact_path / f"{node.name}.pkl"
                with artifact_file.open("wb") as f:
                    pickle.dump(result, f)
            elif kind == "avgpool2d":
                kernel_size = node.attrs["kernel_size"]
                stride = node.attrs["stride"]
                input = map[node.inputs[0]]
                in_layout, _ = input.best_algorithm
                if method == DiagMethod.AVGPOOLADD:
                    num_ciphers = (math.prod(in_layout.batchsize) * in_layout.C * in_layout.H * in_layout.W) // n_slots
                    tilesize_in, tilesize_out = in_layout.tilesize, out_layout.tilesize
                    ciphers_per_tile = num_ciphers // math.prod(tilesize_in)
                    idx_in = np.arange(math.prod(tilesize_in) * ciphers_per_tile).reshape(tilesize_in[0], tilesize_in[1], ciphers_per_tile)
                    idx_out = np.arange(math.prod(tilesize_out) * ciphers_per_tile).reshape(tilesize_out[0], tilesize_out[1], ciphers_per_tile)
                    indices = [[] for _ in range(math.prod(tilesize_out) * ciphers_per_tile)]
                    for x in range(tilesize_out[0]):
                        for y in range(tilesize_out[1]):
                            sx, sy = x * tilesize_out[0], y * tilesize_out[1]
                            for i in range(ciphers_per_tile):
                                target = idx_out[x, y, i]
                                for dx in range(stride[0]):
                                    for dy in range(stride[1]):
                                        source = idx_in[sx + dx, sy + dy, i]
                                        indices[target].append(source)
                    artifact_file = artifact_path / f"{node.name}.pkl"
                    with artifact_file.open("wb") as f:
                        pickle.dump(indices, f)
                else:
                    result = avgpool_diagonalize(
                        in_layout,
                        out_layout,
                        kernel_size[0],
                        kernel_size[1],
                        stride[0],
                        padding=node.attrs["padding"],
                        n_slots=n_slots,
                    )
                    artifact_file = artifact_path / f"{node.name}.pkl"
                    with artifact_file.open("wb") as f:
                        pickle.dump(result, f)
            elif kind == "bias_add":
                bias = node.attrs["bias"]
                B = math.prod(out_layout.batchsize)
                input = map[node.inputs[0]]
                if len(bias.shape) == 1:
                    bias = bias.view(1, bias.shape[0], 1, 1).expand(
                        B,
                        out_layout.C_real,
                        out_layout.H_real,
                        out_layout.W_real,
                    )
                bias = convert_from_bchw(bias, out_layout)
                bias = pad_to_kN(bias, n_slots).reshape(-1, n_slots)
                artifact_file = artifact_path / f"{node.name}.pkl"
                with artifact_file.open("wb") as f:
                    pickle.dump(bias, f)
            elif kind == "poly":
                pass
            elif kind == "nonlinear":
                pass
            elif kind == "linear":
                weight = node.attrs["weight"]
                input = map[node.inputs[0]]
                in_layout, _ = input.best_algorithm
                result = fc_diagonalize(in_layout, out_layout, weight, n_slots=n_slots)
                artifact_file = artifact_path / f"{node.name}.pkl"
                with artifact_file.open("wb") as f:
                    pickle.dump(result, f)
            elif kind == "bootstrap":
                pass
            elif kind == "drop_levels":
                pass
            elif kind == "add":
                pass
            else:
                raise NotImplementedError(f"Unsupported node kind {kind} in debug run")

            if kind in packable_kinds:
                size_note = ""
                if artifact_file is not None and artifact_file.exists():
                    size_note = f", artifact_size={artifact_file.stat().st_size / (1024 ** 2):.1f}MiB"
                print(f"  done in {time.perf_counter() - node_start:.2f}s{size_note}", flush=True)
        completed_steps += 1
        print(f"[pack {completed_steps}/{total_pack_steps}] cfg.pkl", flush=True)
        with (artifact_path / "cfg.pkl").open("wb") as f:
            pickle.dump(saved, f)
        print(f"[pack complete] total={time.perf_counter() - pack_start:.2f}s", flush=True)


def _resolve_compile_config(
    backend: Backend | str | None,
    config: CompileConfig | None,
) -> CompileConfig:
    if config is None:
        resolved_backend = Backend.TORCH if backend is None else Backend.from_value(backend)
        return CompileConfig(backend=resolved_backend)

    if backend is None:
        return config

    resolved_backend = Backend.from_value(backend)
    if resolved_backend != config.backend:
        raise ValueError(
            "backend and config.backend disagree: "
            f"{resolved_backend.value} != {config.backend.value}"
        )
    return config


def compile_model(
    model: nn.Module,
    example_inputs: Sequence[torch.Tensor],
    backend: Backend | str | None = None,
    config: CompileConfig | None = None,
    batch_size: int | None = None,
) -> CompiledModel:
    compile_config = _resolve_compile_config(backend, config)
    prepared_model = clone_module_to_fhe_float64(model).eval()
    prepared_inputs = to_fhe_float64_inputs(example_inputs)
    gm = trace_model(prepared_model)
    if compile_config.collect_stats:
        analyze_graph(gm, *prepared_inputs, stats_batch_size=batch_size)
    override_batch_size_meta(gm.graph.nodes, batch_size)
    ir = lower_to_ir(gm)
    if compile_config.collect_stats:
        analyze_lowered_ir(ir, *prepared_inputs, stats_batch_size=batch_size)
    override_batch_size_meta(ir.nodes, batch_size)
    runner = build_backend_runner(ir, compile_config.backend)
    return CompiledModel(
        fx_module=gm,
        ir=ir,
        backend=compile_config.backend,
        runner=runner,
    )
