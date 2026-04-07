from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import operator
from typing import Any, List

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from ..errors import UnsupportedOpError
from ..frontend.analysis import (
    accumulate_tensor_stats_meta,
    iter_batched_inputs,
    update_tensor_stats_meta,
)
from ..frontend.nn import (
    FHEAdd,
    FHEAvgPool2d,
    FHEBatchNorm2d,
    FHEConv2d,
    FHELinear,
    FHEPoly,
    FHENonlinear,
)
from ..polynomial import evaluate_polynomial
from .types import IRGraph, IRNode


_EXAMPLE_VALUE_KEY = "_example_value"


def _as_hw_pair(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, int):
        return (value, value)
    return (int(value[0]), int(value[1]))


def _batchnorm_affine_params(
    mod: nn.BatchNorm2d | FHEBatchNorm2d,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mod.running_mean is None or mod.running_var is None:
        raise UnsupportedOpError(
            "BatchNorm2d without running statistics is not supported in lowered IR"
        )

    inv_std = torch.rsqrt(mod.running_var.detach() + mod.eps)
    scale = inv_std
    if mod.weight is not None:
        scale = scale * mod.weight.detach()

    shift = -mod.running_mean.detach() * scale
    if mod.bias is not None:
        shift = shift + mod.bias.detach()

    return scale.detach().clone(), shift.detach().clone()


def _fold_batchnorm_into_predecessor(
    input_node: fx.Node,
    aliases: dict[str, str],
    ir_nodes: dict[str, IRNode],
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> tuple[str, torch.Tensor] | None:
    if len(input_node.users) != 1:
        return None

    producer_name = _node_name(input_node, aliases)
    producer = ir_nodes.get(producer_name)
    if producer is None or producer.kind not in {"conv2d", "linear"}:
        return None

    weight = producer.attrs["weight"].detach().clone()
    out_channels = weight.shape[0]
    if scale.ndim != 1 or scale.numel() != out_channels:
        raise UnsupportedOpError(
            "BatchNorm2d channel count must match the preceding lowered operator, "
            f"got BatchNorm2d channels={scale.numel()} and producer outputs={out_channels}"
        )

    scale = scale.to(device=weight.device, dtype=weight.dtype)
    shift = shift.to(device=weight.device, dtype=weight.dtype)

    if producer.kind == "conv2d":
        producer.attrs["weight"] = weight * scale.reshape(-1, 1, 1, 1)
    else:
        producer.attrs["weight"] = weight * scale.reshape(-1, 1)

    bias = producer.attrs["bias"]
    if bias is None:
        bias = shift.new_zeros(out_channels)
    else:
        bias = bias.detach().clone().to(device=weight.device, dtype=weight.dtype)

    producer.attrs["bias"] = None
    return producer_name, (bias * scale + shift).detach().clone()


def _fresh_name(base: str, taken: set[str]) -> str:
    candidate = base
    index = 1
    while candidate in taken:
        candidate = f"{base}_{index}"
        index += 1
    return candidate


def _sum_bias_terms(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    lhs = lhs.detach().clone()
    rhs = rhs.detach().clone().to(device=lhs.device, dtype=lhs.dtype)
    if lhs.shape != rhs.shape:
        raise UnsupportedOpError(
            "Cannot merge consecutive bias_add nodes with different bias shapes, "
            f"got {tuple(lhs.shape)} and {tuple(rhs.shape)}"
        )
    return lhs + rhs


def _count_ir_uses(graph: IRGraph) -> dict[str, int]:
    counts: defaultdict[str, int] = defaultdict(int)
    for node in graph.nodes:
        for input_name in node.inputs:
            counts[input_name] += 1
    for output_name in graph.outputs:
        counts[output_name] += 1
    return dict(counts)


def _prepare_linear_input(x: torch.Tensor, in_features: int, node_name: str) -> torch.Tensor:
    if x.dim() == 4:
        batch, channels, height, width = x.shape
        flattened_features = channels * height * width
        if flattened_features != in_features:
            raise ValueError(
                f"IR linear node {node_name} expected BCHW input with "
                f"C*H*W={in_features}, got {tuple(x.shape)}"
            )
        return x.reshape(batch, flattened_features)

    if x.dim() == 2:
        if x.shape[1] != in_features:
            raise ValueError(
                f"IR linear node {node_name} expected rank-2 input with "
                f"last dimension {in_features}, got {tuple(x.shape)}"
            )
        return x

    raise ValueError(
        f"IR linear node {node_name} only supports rank-2 or rank-4 inputs, "
        f"got shape {tuple(x.shape)}"
    )


def _run_bias_add(x: torch.Tensor, bias: torch.Tensor, node_name: str) -> torch.Tensor:
    if bias.dim() != 1:
        raise ValueError(
            f"IR bias_add node {node_name} expected rank-1 bias, got shape {tuple(bias.shape)}"
        )

    if x.dim() == 2:
        if bias.numel() != x.shape[1]:
            raise ValueError(
                f"IR bias_add node {node_name} expected {x.shape[1]} bias values for rank-2 input, "
                f"got {bias.numel()}"
            )
        return x + bias.reshape(1, -1)

    if x.dim() == 4:
        if bias.numel() != x.shape[1]:
            raise ValueError(
                f"IR bias_add node {node_name} expected {x.shape[1]} bias values for BCHW input, "
                f"got {bias.numel()}"
            )
        return x + bias.reshape(1, -1, 1, 1)

    raise ValueError(
        f"IR bias_add node {node_name} only supports rank-2 or rank-4 inputs, "
        f"got shape {tuple(x.shape)}"
    )


def _run_nonlinear(x: torch.Tensor, node_name: str, function) -> torch.Tensor:
    y = function(x)
    if not isinstance(y, torch.Tensor):
        raise TypeError(
            f"IR nonlinear node {node_name} expected torch.Tensor output, got {type(y)}"
        )
    if y.shape != x.shape:
        raise ValueError(
            f"IR nonlinear node {node_name} must preserve shape, "
            f"got input {tuple(x.shape)} and output {tuple(y.shape)}"
        )
    return y


def _update_tensor_meta(meta: dict[str, Any], value: torch.Tensor) -> None:
    meta.pop(_EXAMPLE_VALUE_KEY, None)
    update_tensor_stats_meta(meta, value)


def _accumulate_tensor_meta(meta: dict[str, Any], value: torch.Tensor) -> None:
    meta.pop(_EXAMPLE_VALUE_KEY, None)
    accumulate_tensor_stats_meta(meta, value)


def _evaluate_lowered_ir(
    graph: IRGraph,
    inputs: dict[str, torch.Tensor],
    *,
    meta_updater,
) -> None:
    env: dict[str, torch.Tensor] = {}

    for node in graph.nodes:
        if node.kind == "input":
            value = inputs.get(node.name)
            if not isinstance(value, torch.Tensor):
                return
            env[node.name] = value
            meta_updater(node.meta, value)
            continue

        if node.kind == "linear":
            x = _prepare_linear_input(env[node.inputs[0]], node.attrs["in_features"], node.name)
            y = F.linear(x, node.attrs["weight"], node.attrs["bias"])
        elif node.kind == "conv2d":
            y = F.conv2d(
                env[node.inputs[0]],
                node.attrs["weight"],
                node.attrs["bias"],
                stride=node.attrs["stride"],
                padding=node.attrs["padding"],
                dilation=node.attrs["dilation"],
                groups=node.attrs["groups"],
            )
        elif node.kind == "avgpool2d":
            y = F.avg_pool2d(
                env[node.inputs[0]],
                kernel_size=node.attrs["kernel_size"],
                stride=node.attrs["stride"],
                padding=node.attrs["padding"],
                ceil_mode=node.attrs["ceil_mode"],
                count_include_pad=node.attrs["count_include_pad"],
                divisor_override=node.attrs["divisor_override"],
            )
        elif node.kind == "batchnorm2d":
            y = F.batch_norm(
                env[node.inputs[0]],
                node.attrs["running_mean"],
                node.attrs["running_var"],
                weight=node.attrs["weight"],
                bias=node.attrs["bias"],
                training=False,
                momentum=0.0,
                eps=node.attrs["eps"],
            )
        elif node.kind == "bias_add":
            y = _run_bias_add(env[node.inputs[0]], node.attrs["bias"], node.name)
        elif node.kind == "nonlinear":
            y = _run_nonlinear(env[node.inputs[0]], node.name, node.attrs["function"])
        elif node.kind == "poly":
            y = evaluate_polynomial(node.attrs["coeffs"], env[node.inputs[0]])
        elif node.kind == "add":
            y = env[node.inputs[0]] + env[node.inputs[1]]
        else:
            continue

        env[node.name] = y
        meta_updater(node.meta, y)


def _restat_lowered_ir(graph: IRGraph) -> None:
    inputs: dict[str, torch.Tensor] = {}
    for node in graph.nodes:
        if node.kind != "input":
            continue
        example_value = node.meta.pop(_EXAMPLE_VALUE_KEY, None)
        if not isinstance(example_value, torch.Tensor):
            return
        inputs[node.name] = example_value

    _evaluate_lowered_ir(graph, inputs, meta_updater=_update_tensor_meta)

    for node in graph.nodes:
        node.meta.pop(_EXAMPLE_VALUE_KEY, None)


def analyze_lowered_ir(
    graph: IRGraph,
    *example_inputs: torch.Tensor,
    stats_batch_size: int | None = None,
) -> None:
    input_nodes = [node for node in graph.nodes if node.kind == "input"]
    if len(input_nodes) != len(example_inputs):
        raise ValueError(
            f"expected {len(input_nodes)} example inputs for lowered IR analysis, "
            f"got {len(example_inputs)}"
        )

    with torch.no_grad():
        for chunk_index, chunk_inputs in enumerate(iter_batched_inputs(example_inputs, stats_batch_size)):
            values = {
                node.name: chunk
                for node, chunk in zip(input_nodes, chunk_inputs, strict=True)
            }
            updater = _update_tensor_meta if chunk_index == 0 else _accumulate_tensor_meta
            _evaluate_lowered_ir(graph, values, meta_updater=updater)

    for node in graph.nodes:
        node.meta.pop(_EXAMPLE_VALUE_KEY, None)


def _canonicalize_bias_nodes(graph: IRGraph) -> IRGraph:
    aliases: dict[str, str] = {}
    nodes: List[IRNode] = []
    ir_nodes: dict[str, IRNode] = {}
    taken_names: set[str] = set()
    use_counts = _count_ir_uses(graph)

    def append_ir_node(ir_node: IRNode) -> None:
        nodes.append(ir_node)
        ir_nodes[ir_node.name] = ir_node
        taken_names.add(ir_node.name)

    for node in graph.nodes:
        inputs = [_resolve_alias(name, aliases) for name in node.inputs]

        if node.kind in {"conv2d", "linear"} and node.attrs.get("bias") is not None:
            core_name = _fresh_name(f"{node.name}__core", taken_names)
            core_attrs = deepcopy(node.attrs)
            core_attrs["bias"] = None
            append_ir_node(
                IRNode(
                    name=core_name,
                    kind=node.kind,
                    inputs=inputs,
                    attrs=core_attrs,
                    meta=dict(node.meta),
                    best_algorithm=node.best_algorithm,
                )
            )
            append_ir_node(
                IRNode(
                    name=node.name,
                    kind="bias_add",
                    inputs=[core_name],
                    attrs={"bias": node.attrs["bias"].detach().clone()},
                    meta=dict(node.meta),
                    best_algorithm=node.best_algorithm,
                )
            )
            continue

        if node.kind == "bias_add":
            input_name = inputs[0]
            input_node = ir_nodes.get(input_name)
            if (
                input_node is not None
                and input_node.kind == "bias_add"
                and use_counts.get(node.inputs[0], 0) == 1
            ):
                input_node.attrs["bias"] = _sum_bias_terms(
                    input_node.attrs["bias"],
                    node.attrs["bias"],
                )
                input_node.meta = dict(node.meta)
                aliases[node.name] = input_name
                continue

        append_ir_node(
            IRNode(
                name=node.name,
                kind=node.kind,
                inputs=inputs,
                attrs=deepcopy(node.attrs),
                meta=dict(node.meta),
                best_algorithm=node.best_algorithm,
            )
        )

    outputs = [_resolve_alias(name, aliases) for name in graph.outputs]
    return IRGraph(nodes=nodes, outputs=outputs)


def _resolve_alias(name: str, aliases: dict[str, str]) -> str:
    while name in aliases:
        next_name = aliases[name]
        if next_name == name:
            break
        name = next_name
    return name


def _node_name(x: Any, aliases: dict[str, str] | None = None) -> str:
    if isinstance(x, fx.Node):
        name = x.name
        if aliases is not None:
            return _resolve_alias(name, aliases)
        return name
    raise UnsupportedOpError(f"Expected FX node input, got: {type(x)}")


def _is_flatten_node(node: fx.Node) -> bool:
    if node.op == "call_method" and node.target == "flatten":
        return True
    if node.op == "call_function" and (
        node.target == torch.flatten or getattr(node.target, "__name__", None) == "flatten"
    ):
        return True
    return False


def _flatten_dims(node: fx.Node) -> tuple[int, int]:
    positional = list(node.args[1:])
    start_dim = node.kwargs.get("start_dim", positional[0] if positional else 0)
    end_dim = node.kwargs.get("end_dim", positional[1] if len(positional) > 1 else -1)
    return int(start_dim), int(end_dim)


def _flatten_alias(node: fx.Node, gm: fx.GraphModule, aliases: dict[str, str]) -> str:
    start_dim, end_dim = _flatten_dims(node)
    if (start_dim, end_dim) != (1, -1):
        raise UnsupportedOpError(
            "Only batch-preserving flatten(start_dim=1, end_dim=-1) is supported before Linear, "
            f"got flatten(start_dim={start_dim}, end_dim={end_dim})"
        )

    input_node = node.args[0]
    if not isinstance(input_node, fx.Node):
        raise UnsupportedOpError(f"Expected FX node input to flatten, got: {type(input_node)}")

    input_shape = tuple(input_node.meta.get("shape", ()))
    if input_shape and len(input_shape) not in (2, 4):
        raise UnsupportedOpError(
            "Only rank-2 or rank-4 inputs are supported for flatten before Linear, "
            f"got shape {input_shape}"
        )

    for user in node.users:
        if user.op != "call_module":
            raise UnsupportedOpError(
                "flatten is only supported immediately before Linear modules"
            )
        mod = gm.get_submodule(user.target)
        if not isinstance(mod, (nn.Linear, FHELinear)):
            raise UnsupportedOpError(
                "flatten is only supported immediately before Linear modules, "
                f"got {type(mod).__name__}"
            )

    return _node_name(input_node, aliases)


def lower_to_ir(gm: fx.GraphModule) -> IRGraph:
    nodes: List[IRNode] = []
    outputs: List[str] = []
    aliases: dict[str, str] = {}
    ir_nodes: dict[str, IRNode] = {}

    def append_ir_node(ir_node: IRNode) -> None:
        nodes.append(ir_node)
        ir_nodes[ir_node.name] = ir_node

    for node in gm.graph.nodes:
        if node.op == "placeholder":
            append_ir_node(
                IRNode(
                    name=node.name,
                    kind="input",
                    meta=dict(node.meta),
                )
            )
            continue

        if node.op == "call_module":
            mod = gm.get_submodule(node.target)

            if isinstance(mod, (nn.Linear, FHELinear)):
                x = _node_name(node.args[0], aliases)
                append_ir_node(
                    IRNode(
                        name=node.name,
                        kind="linear",
                        inputs=[x],
                        attrs={
                            "weight": mod.weight.detach().clone(),
                            "bias": None if mod.bias is None else mod.bias.detach().clone(),
                            "in_features": mod.in_features,
                            "out_features": mod.out_features,
                        },
                        meta=dict(node.meta),
                    )
                )
                continue

            if isinstance(mod, (nn.Conv2d, FHEConv2d)):
                x = _node_name(node.args[0], aliases)
                append_ir_node(
                    IRNode(
                        name=node.name,
                        kind="conv2d",
                        inputs=[x],
                        attrs={
                            "weight": mod.weight.detach().clone(),
                            "bias": None if mod.bias is None else mod.bias.detach().clone(),
                            "stride": mod.stride,
                            "padding": mod.padding,
                            "dilation": mod.dilation,
                            "groups": mod.groups,
                            "kernel_size": mod.kernel_size,
                        },
                        meta=dict(node.meta),
                    )
                )
                continue

            if isinstance(mod, (nn.AvgPool2d, FHEAvgPool2d)):
                if mod.ceil_mode:
                    raise UnsupportedOpError("AvgPool2d with ceil_mode=True is not supported")

                x = _node_name(node.args[0], aliases)
                kernel_size = _as_hw_pair(mod.kernel_size)
                stride = _as_hw_pair(mod.stride if mod.stride is not None else mod.kernel_size)
                padding = _as_hw_pair(mod.padding)
                append_ir_node(
                    IRNode(
                        name=node.name,
                        kind="avgpool2d",
                        inputs=[x],
                        attrs={
                            "kernel_size": kernel_size,
                            "stride": stride,
                            "padding": padding,
                            "ceil_mode": mod.ceil_mode,
                            "count_include_pad": mod.count_include_pad,
                            "divisor_override": mod.divisor_override,
                        },
                        meta=dict(node.meta),
                    )
                )
                continue

            if isinstance(mod, (nn.BatchNorm2d, FHEBatchNorm2d)):
                scale, shift = _batchnorm_affine_params(mod)
                x = _node_name(node.args[0], aliases)

                input_node = node.args[0]
                if isinstance(input_node, fx.Node):
                    folded = _fold_batchnorm_into_predecessor(
                        input_node=input_node,
                        aliases=aliases,
                        ir_nodes=ir_nodes,
                        scale=scale,
                        shift=shift,
                    )
                    if folded is not None:
                        producer_name, fused_bias = folded
                        append_ir_node(
                            IRNode(
                                name=node.name,
                                kind="bias_add",
                                inputs=[producer_name],
                                attrs={"bias": fused_bias},
                                meta=dict(node.meta),
                            )
                        )
                        continue

                append_ir_node(
                    IRNode(
                        name=node.name,
                        kind="batchnorm2d",
                        inputs=[x],
                        attrs={
                            "weight": None if mod.weight is None else mod.weight.detach().clone(),
                            "bias": None if mod.bias is None else mod.bias.detach().clone(),
                            "running_mean": mod.running_mean.detach().clone(),
                            "running_var": mod.running_var.detach().clone(),
                            "eps": mod.eps,
                        },
                        meta=dict(node.meta),
                    )
                )
                continue

            if isinstance(mod, FHENonlinear):
                x = _node_name(node.args[0], aliases)
                append_ir_node(
                    IRNode(
                        name=node.name,
                        kind="nonlinear",
                        inputs=[x],
                        attrs={
                            "function": mod.function,
                            "function_name": mod.function_name,
                            "depth": mod.depth,
                            "implementation": deepcopy(mod.implementation),
                            "fit_options": deepcopy(mod.fit_options),
                            "options": deepcopy(mod.options),
                        },
                        meta=dict(node.meta),
                    )
                )
                continue

            if isinstance(mod, FHEPoly):
                x = _node_name(node.args[0], aliases)
                append_ir_node(
                    IRNode(
                        name=node.name,
                        kind="poly",
                        inputs=[x],
                        attrs={
                            "coeffs": deepcopy(mod.coeffs),
                            "degree": mod.degree,
                            "depth": mod.depth,
                            "function_name": mod.function_name,
                        },
                        meta=dict(node.meta),
                    )
                )
                continue

            if isinstance(mod, FHEAdd):
                a = _node_name(node.args[0], aliases)
                b = _node_name(node.args[1], aliases)
                append_ir_node(
                    IRNode(
                        name=node.name,
                        kind="add",
                        inputs=[a, b],
                        meta=dict(node.meta),
                    )
                )
                continue

            raise UnsupportedOpError(
                f"Unsupported call_module target: {node.target} ({type(mod).__name__})"
            )

        if node.op == "call_function":
            if node.target in (operator.add, torch.add):
                a = _node_name(node.args[0], aliases)
                b = _node_name(node.args[1], aliases)
                append_ir_node(
                    IRNode(
                        name=node.name,
                        kind="add",
                        inputs=[a, b],
                        meta=dict(node.meta),
                    )
                )
                continue

            if _is_flatten_node(node):
                aliases[node.name] = _flatten_alias(node, gm, aliases)
                continue

            raise UnsupportedOpError(f"Unsupported call_function target: {node.target}")

        if node.op == "call_method":
            if node.target == "add":
                a = _node_name(node.args[0], aliases)
                b = _node_name(node.args[1], aliases)
                append_ir_node(
                    IRNode(
                        name=node.name,
                        kind="add",
                        inputs=[a, b],
                        meta=dict(node.meta),
                    )
                )
                continue

            if _is_flatten_node(node):
                aliases[node.name] = _flatten_alias(node, gm, aliases)
                continue

            raise UnsupportedOpError(f"Unsupported call_method target: {node.target}")

        if node.op == "output":
            out = node.args[0]
            if isinstance(out, fx.Node):
                outputs = [_node_name(out, aliases)]
            elif isinstance(out, (tuple, list)):
                outputs = [_node_name(x, aliases) for x in out]
            else:
                raise UnsupportedOpError(f"Unsupported output structure: {type(out)}")
            continue

        raise UnsupportedOpError(f"Unsupported FX op kind: {node.op}")

    graph = _canonicalize_bias_nodes(IRGraph(nodes=nodes, outputs=outputs))
    _restat_lowered_ir(graph)
    return graph
