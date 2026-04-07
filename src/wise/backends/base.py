from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from ..config import Backend
from ..errors import BackendNotImplementedError


class BackendRunner(Protocol):
    def __call__(self, *inputs: torch.Tensor):
        ...


@dataclass
class UnimplementedBackendRunner:
    backend: Backend

    def __call__(self, *inputs: torch.Tensor):
        raise BackendNotImplementedError(
            f"Backend '{self.backend.value}' is not implemented yet"
        )
