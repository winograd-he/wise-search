from typing import TYPE_CHECKING, Any

from .types import IRGraph, IRNode
from .layout import Layout, enumerate_layouts

if TYPE_CHECKING:
    from .lowering import lower_to_ir
    from .rust import (
        avgpool_diagonalize,
        DiagMethod,
        fc_diagonalize,
        NumDiagsJob,
        RustBindingError,
        num_diags,
        num_diags_batch,
        rust_bindings_available,
        toeplitz_diagonalize,
        winograd2233_diagonalize,
    )

__all__ = [
    "DiagMethod",
    "IRGraph",
    "IRNode",
    "Layout",
    "NumDiagsJob",
    "RustBindingError",
    "avgpool_diagonalize",
    "fc_diagonalize",
    "lower_to_ir",
    "num_diags",
    "num_diags_batch",
    "rust_bindings_available",
    "toeplitz_diagonalize",
    "winograd2233_diagonalize",
    "enumerate_layouts"
]


def __getattr__(name: str) -> Any:
    if name == "lower_to_ir":
        from .lowering import lower_to_ir

        return lower_to_ir

    if name in {
        "avgpool_diagonalize",
        "DiagMethod",
        "fc_diagonalize",
        "NumDiagsJob",
        "RustBindingError",
        "num_diags",
        "num_diags_batch",
        "rust_bindings_available",
        "toeplitz_diagonalize",
        "winograd2233_diagonalize",
    }:
        from . import rust as _rust

        return getattr(_rust, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
