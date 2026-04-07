from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Sequence

import torch
import torch.fx as fx

from ..config import get_range_normalization_config


def _floating_tensor_summary(value: torch.Tensor) -> dict[str, float]:
    real = value.real.detach()
    summary = {
        "min": float(real.min().item()),
        "max": float(real.max().item()),
    }
    cfg = get_range_normalization_config()
    flat = real.reshape(-1).to(dtype=torch.float64)
    if flat.numel() > 0:
        quantiles = torch.tensor(
            [float(cfg.lower_quantile), float(cfg.upper_quantile)],
            device=flat.device,
            dtype=flat.dtype,
        )
        q_low, q_high = torch.quantile(flat, quantiles).tolist()
        summary["quantile_low"] = float(q_low)
        summary["quantile_high"] = float(q_high)
    else:
        summary["quantile_low"] = summary["min"]
        summary["quantile_high"] = summary["max"]
    return summary


def update_tensor_stats_meta(meta: dict[str, Any], value: torch.Tensor) -> None:
    meta["shape"] = tuple(value.shape)
    meta["dtype"] = str(value.dtype)
    if value.numel() > 0 and (value.is_floating_point() or value.is_complex()):
        meta.update(_floating_tensor_summary(value))
    else:
        meta.pop("min", None)
        meta.pop("max", None)
        meta.pop("quantile_low", None)
        meta.pop("quantile_high", None)


def accumulate_tensor_stats_meta(meta: dict[str, Any], value: torch.Tensor) -> None:
    if "shape" not in meta or "dtype" not in meta:
        update_tensor_stats_meta(meta, value)
        return

    meta["shape"] = tuple(value.shape)
    meta["dtype"] = str(value.dtype)
    if not (value.numel() > 0 and (value.is_floating_point() or value.is_complex())):
        meta.pop("min", None)
        meta.pop("max", None)
        meta.pop("quantile_low", None)
        meta.pop("quantile_high", None)
        return

    summary = _floating_tensor_summary(value)
    meta["min"] = min(float(meta.get("min", summary["min"])), summary["min"])
    meta["max"] = max(float(meta.get("max", summary["max"])), summary["max"])
    meta["quantile_low"] = min(
        float(meta.get("quantile_low", summary["quantile_low"])),
        summary["quantile_low"],
    )
    meta["quantile_high"] = max(
        float(meta.get("quantile_high", summary["quantile_high"])),
        summary["quantile_high"],
    )


def override_batch_size_meta(nodes: Iterable[Any], batch_size: int | None) -> None:
    if batch_size is None:
        return
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    for node in nodes:
        meta = getattr(node, "meta", None)
        if not isinstance(meta, dict):
            continue

        shape = meta.get("shape")
        if not isinstance(shape, tuple) or len(shape) == 0:
            continue
        if not all(isinstance(dim, int) for dim in shape):
            continue

        meta["shape"] = (int(batch_size), *shape[1:])


def iter_batched_inputs(
    example_inputs: Sequence[torch.Tensor],
    batch_size: int | None,
) -> Iterable[tuple[torch.Tensor, ...]]:
    inputs = tuple(example_inputs)
    if batch_size is None or not inputs:
        yield inputs
        return
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if not all(isinstance(x, torch.Tensor) for x in inputs):
        raise TypeError("example_inputs must be tensors")
    if not all(x.ndim >= 1 for x in inputs):
        yield inputs
        return

    input_batches = [int(x.shape[0]) for x in inputs]
    total_batch = input_batches[0]
    if not all(batch == total_batch for batch in input_batches):
        raise ValueError(
            f"all example_inputs must share the same batch dimension, got {input_batches}"
        )
    if total_batch <= batch_size:
        yield inputs
        return

    for start in range(0, total_batch, batch_size):
        stop = min(start + batch_size, total_batch)
        yield tuple(x[start:stop] for x in inputs)


class StatsProp(fx.Interpreter):
    def run_node(self, n: fx.Node) -> Any:
        result = super().run_node(n)
        if isinstance(result, torch.Tensor):
            # Keep a concrete example on placeholders so IR lowering can restat
            # transformed/fused nodes against the lowered graph.
            if n.op == "placeholder" and "_example_value" not in n.meta:
                n.meta["_example_value"] = result.detach().clone()
            accumulate_tensor_stats_meta(n.meta, result)
        return result


def analyze_graph(
    gm: fx.GraphModule,
    *example_inputs: torch.Tensor,
    stats_batch_size: int | None = None,
) -> None:
    gm.eval()
    with torch.no_grad():
        interpreter = StatsProp(gm)
        for chunk_inputs in iter_batched_inputs(example_inputs, stats_batch_size):
            interpreter.run(*chunk_inputs)
