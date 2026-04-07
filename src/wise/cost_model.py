from __future__ import annotations

from dataclasses import dataclass
import math
from bisect import bisect_left
from typing import Any


def _normalize_level_table(table: dict[Any, Any]) -> dict[int, float]:
    normalized: dict[int, float] = {}
    for raw_level, raw_cost in table.items():
        level = int(raw_level)
        if level < 0:
            raise ValueError(f"Benchmark levels must be >= 0, got {level}")
        normalized[level] = float(raw_cost)
    return normalized


@dataclass(frozen=True)
class CostBenchmark:
    tables: dict[str, dict[int, float]]
    bootstrap_cost: float | None = None

    @classmethod
    def from_config_mapping(cls, benchmark: dict[str, Any]) -> "CostBenchmark":
        tables: dict[str, dict[int, float]] = {}
        bootstrap_cost: float | None = None
        for name, value in benchmark.items():
            if name == "bootstrap":
                bootstrap_cost = float(value)
                continue
            if isinstance(value, dict):
                tables[str(name)] = _normalize_level_table(value)
        return cls(tables=tables, bootstrap_cost=bootstrap_cost)

    def lookup(self, op: str, level: int) -> float:
        if op == "bootstrap":
            if self.bootstrap_cost is None:
                raise KeyError("Benchmark table is missing 'bootstrap'")
            return self.bootstrap_cost

        if level < 0:
            return math.inf
        table = self.tables.get(op)
        if table is None:
            raise KeyError(f"Benchmark table is missing {op!r}")

        if level in table:
            return table[level]

        levels = sorted(table)
        if not levels:
            raise KeyError(f"Benchmark table for {op!r} is empty")
        if level <= levels[0]:
            return table[levels[0]]
        if level >= levels[-1]:
            return table[levels[-1]]

        idx = bisect_left(levels, level)
        return table[levels[idx]]


@dataclass(frozen=True)
class CostEvent:
    op: str
    level_offset: int
    count: int

    def to_dict(self) -> dict[str, int | str]:
        return {
            "op": self.op,
            "level_offset": self.level_offset,
            "count": self.count,
        }


@dataclass(frozen=True)
class NodeCostModel:
    kind: str
    events: tuple[CostEvent, ...]
    levels_consumed: int = 0
    note: str | None = None

    def query_exact(self, level: int, benchmark: CostBenchmark) -> float:
        if level < 0:
            return math.inf
        total = 0.0
        for event in self.events:
            event_level = level - event.level_offset
            if not _op_is_legal_at_level(event.op, event_level):
                return math.inf
            total += event.count * benchmark.lookup(event.op, event_level)
        return total

    def query(self, level: int, benchmark: CostBenchmark) -> float:
        if level < 0:
            return math.inf
        best = math.inf
        for candidate in range(level + 1):
            best = min(best, self.query_exact(candidate, benchmark))
        return best

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "events": [event.to_dict() for event in self.events],
            "levels_consumed": self.levels_consumed,
        }
        if self.note is not None:
            out["note"] = self.note
        return out


@dataclass(frozen=True)
class BoundNodeQuery:
    cost_model: NodeCostModel
    benchmark: CostBenchmark

    def __call__(self, level: int) -> float:
        return self.cost_model.query(int(level), self.benchmark)


def _op_is_legal_at_level(op: str, level: int) -> bool:
    if level < 0:
        return False
    if op == "bootstrap":
        return level == 1
    if op in {"pmult", "cmult"}:
        return level >= 1
    return True
