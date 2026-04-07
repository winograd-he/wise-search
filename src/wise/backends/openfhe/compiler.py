from __future__ import annotations

from ...ir import IRGraph
from .runtime import OpenFHEBackendRunner


def build_openfhe_runner(ir: IRGraph):
    return OpenFHEBackendRunner(ir=ir)
