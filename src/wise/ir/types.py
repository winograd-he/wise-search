from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from .layout import Layout
from .rust import DiagMethod


@dataclass
class IRNode:
    name: str
    kind: str
    inputs: List[str] = field(default_factory=list)
    attrs: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    best_algorithm: None | Tuple[Layout, DiagMethod] = None

@dataclass
class IRGraph:
    nodes: List[IRNode]
    outputs: List[str]

# dacapo
