from __future__ import annotations

from ..config import Backend
from ..ir import IRGraph
from .base import UnimplementedBackendRunner
from .lattigo import build_lattigo_runner
from .openfhe import build_openfhe_runner
from .torch_ref import TorchReferenceBackend


def build_backend_runner(ir: IRGraph, backend: Backend):
    if backend in {Backend.TORCH, Backend.DEBUG}:
        return TorchReferenceBackend(ir)
    if backend is Backend.OPENFHE:
        return build_openfhe_runner(ir)
    if backend is Backend.LATTIGO:
        return build_lattigo_runner(ir)
    return UnimplementedBackendRunner(backend=backend)
