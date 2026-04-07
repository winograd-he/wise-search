from __future__ import annotations

from copy import deepcopy
from typing import Sequence

import torch
import torch.nn as nn


FHE_FLOAT_DTYPE = torch.float64


def parse_torch_dtype(value) -> torch.dtype | None:
    if isinstance(value, torch.dtype):
        return value
    if isinstance(value, str) and value.startswith("torch."):
        candidate = getattr(torch, value.split(".", 1)[1], None)
        if isinstance(candidate, torch.dtype):
            return candidate
    return None


def to_fhe_float64_tensor(x: torch.Tensor) -> torch.Tensor:
    if x.is_floating_point() or x.is_complex():
        return x.to(dtype=FHE_FLOAT_DTYPE)
    return x


def to_fhe_float64_inputs(inputs: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    return tuple(to_fhe_float64_tensor(x) for x in inputs)


def clone_module_to_fhe_float64(module: nn.Module) -> nn.Module:
    return deepcopy(module).to(dtype=FHE_FLOAT_DTYPE)
