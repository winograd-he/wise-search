from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

from ..dtypes import parse_torch_dtype
from ..errors import UnsupportedOpError
from ..ir import DiagMethod, IRGraph
from ..nonlinear_fit import evaluate_scaled_nonlinear
from ..polynomial import evaluate_polynomial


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


def _run_nonlinear(
    x: torch.Tensor,
    node_name: str,
    function,
    *,
    input_scale: float = 1.0,
    input_shift: float = 0.0,
    output_scale: float = 1.0,
    output_shift: float = 0.0,
) -> torch.Tensor:
    y = evaluate_scaled_nonlinear(
        function,
        x,
        input_scale=input_scale,
        input_shift=input_shift,
        output_scale=output_scale,
        output_shift=output_shift,
    )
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


class TorchReferenceBackend:
    def __init__(self, ir: IRGraph):
        self.ir = ir

    def __call__(self, *inputs: torch.Tensor):
        env: Dict[str, torch.Tensor] = {}
        input_index = 0

        for node in self.ir.nodes:
            if node.kind == "input":
                scale = float(node.attrs.get("fhe_scale", 1.0))
                target_dtype = parse_torch_dtype(node.meta.get("dtype"))
                x = inputs[input_index]
                if target_dtype is not None and (x.is_floating_point() or x.is_complex()):
                    x = x.to(dtype=target_dtype)
                env[node.name] = x * scale
                input_index += 1
                continue

            if node.kind == "linear":
                x = _prepare_linear_input(
                    env[node.inputs[0]],
                    node.attrs["in_features"],
                    node.name,
                )
                env[node.name] = F.linear(
                    x,
                    node.attrs["weight"],
                    node.attrs["bias"],
                )
                continue

            if node.kind == "conv2d":
                x = env[node.inputs[0]]
                env[node.name] = F.conv2d(
                    x,
                    node.attrs["weight"],
                    node.attrs["bias"],
                    stride=node.attrs["stride"],
                    padding=node.attrs["padding"],
                    dilation=node.attrs["dilation"],
                    groups=node.attrs["groups"],
                )
                continue

            if node.kind == "avgpool2d":
                x = env[node.inputs[0]]
                method = DiagMethod.AVGPOOL
                if node.best_algorithm is not None:
                    method = node.best_algorithm[1]
                divisor_override = 1 if method == DiagMethod.AVGPOOLADD else node.attrs["divisor_override"]
                y = F.avg_pool2d(
                    x,
                    kernel_size=node.attrs["kernel_size"],
                    stride=node.attrs["stride"],
                    padding=node.attrs["padding"],
                    ceil_mode=node.attrs["ceil_mode"],
                    count_include_pad=node.attrs["count_include_pad"],
                    divisor_override=divisor_override,
                )
                scale_factor = float(node.attrs.get("fhe_scale_factor", 1.0))
                env[node.name] = y * scale_factor
                continue

            if node.kind == "batchnorm2d":
                x = env[node.inputs[0]]
                env[node.name] = F.batch_norm(
                    x,
                    node.attrs["running_mean"],
                    node.attrs["running_var"],
                    weight=node.attrs["weight"],
                    bias=node.attrs["bias"],
                    training=False,
                    momentum=0.0,
                    eps=node.attrs["eps"],
                )
                continue

            if node.kind == "bias_add":
                x = env[node.inputs[0]]
                env[node.name] = _run_bias_add(
                    x,
                    node.attrs["bias"],
                    node.name,
                )
                continue

            if node.kind == "poly":
                x = env[node.inputs[0]]
                env[node.name] = evaluate_polynomial(node.attrs["coeffs"], x)
                continue

            if node.kind == "nonlinear":
                x = env[node.inputs[0]]
                env[node.name] = _run_nonlinear(
                    x,
                    node.name,
                    node.attrs["function"],
                    input_scale=float(node.attrs.get("fhe_input_scale", 1.0)),
                    input_shift=float(node.attrs.get("fhe_input_shift", 0.0)),
                    output_scale=float(node.attrs.get("fhe_output_scale", 1.0)),
                    output_shift=float(node.attrs.get("fhe_output_shift", 0.0)),
                )
                continue

            if node.kind == "bootstrap":
                env[node.name] = env[node.inputs[0]]
                continue

            if node.kind == "drop_levels":
                env[node.name] = env[node.inputs[0]]
                continue

            if node.kind == "add":
                a = env[node.inputs[0]]
                b = env[node.inputs[1]]
                env[node.name] = a + b
                continue

            raise UnsupportedOpError(f"Unsupported IR node kind: {node.kind}")

        if len(self.ir.outputs) == 1:
            return env[self.ir.outputs[0]]
        return tuple(env[name] for name in self.ir.outputs)
