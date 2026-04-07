from __future__ import annotations

from .base import BackendRunner
from ..config import Backend
from ..errors import BackendNotImplementedError
from ..ir import IRGraph


class _LattigoRuntimeRunner:
    def __init__(self, ir: IRGraph) -> None:
        self.ir = ir

    def __call__(self, *inputs):
        raise BackendNotImplementedError(
            "Direct compiled LATTIGO runner is not wired yet. "
            "Use `model.run(..., backend=Backend.LATTIGO, config_path=..., artifact_dir=...)`."
        )


def build_lattigo_runner(ir: IRGraph) -> BackendRunner:
    return _LattigoRuntimeRunner(ir)
