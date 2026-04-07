from __future__ import annotations

from ...config import Backend
from ...ir import IRGraph
from ..base import UnimplementedBackendRunner


class OpenFHEBackendRunner(UnimplementedBackendRunner):
    def __init__(self, ir: IRGraph):
        super().__init__(backend=Backend.OPENFHE)
        self.ir = ir
