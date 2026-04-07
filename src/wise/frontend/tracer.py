from __future__ import annotations

import torch.fx as fx
import torch.nn as nn

from .nn import FHEAdd, FHEAvgPool2d, FHEBatchNorm2d, FHEConv2d, FHELinear, FHEPoly, FHENonlinear


class HighLevelTracer(fx.Tracer):
    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        if isinstance(
            m,
            (
                nn.Linear,
                nn.Conv2d,
                nn.AvgPool2d,
                nn.BatchNorm2d,
                FHELinear,
                FHEConv2d,
                FHEAvgPool2d,
                FHEBatchNorm2d,
                FHEPoly,
                FHENonlinear,
                FHEAdd,
            ),
        ):
            return True
        return super().is_leaf_module(m, module_qualified_name)


def trace_model(model: nn.Module) -> fx.GraphModule:
    tracer = HighLevelTracer()
    graph = tracer.trace(model)
    gm = fx.GraphModule(model, graph)
    gm.graph.lint()
    gm.recompile()
    return gm
