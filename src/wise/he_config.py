from __future__ import annotations

from ast import literal_eval
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


def _normalize_name(value: str) -> str:
    return value.strip().lower().replace("-", "_")


def _parse_scalar(token: str) -> Any:
    token = token.strip()
    if token == "":
        return ""

    lowered = token.lower()
    if lowered in {"null", "none", "~"}:
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False

    try:
        return literal_eval(token)
    except (SyntaxError, ValueError):
        pass

    try:
        return int(token)
    except ValueError:
        pass

    try:
        return float(token)
    except ValueError:
        return token


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[Any, Any]]] = [(-1, root)]

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.rstrip()
        if not line.strip():
            continue
        stripped = line.lstrip(" ")
        if stripped.startswith("#"):
            continue

        indent = len(line) - len(stripped)
        if indent % 2 != 0:
            raise ValueError(f"Unsupported YAML indentation at line {lineno}: {raw_line!r}")
        if stripped.startswith("- "):
            raise ValueError(
                "Unsupported YAML sequence syntax; only inline lists like [1, 2, 3] are supported"
            )

        key_text, sep, value_text = stripped.partition(":")
        if not sep:
            raise ValueError(f"Expected key:value mapping at line {lineno}: {raw_line!r}")

        key = _parse_scalar(key_text)
        value_text = value_text.strip()

        while indent <= stack[-1][0]:
            stack.pop()
        current = stack[-1][1]

        if value_text == "":
            child: dict[Any, Any] = {}
            current[key] = child
            stack.append((indent, child))
        else:
            current[key] = _parse_scalar(value_text)

    return root


def _lookup(mapping: dict[str, Any], *names: str) -> Any:
    normalized = {_normalize_name(str(key)): value for key, value in mapping.items()}
    for name in names:
        key = _normalize_name(name)
        if key in normalized:
            return normalized[key]
    raise KeyError(f"Missing config key; expected one of {names!r}")


@dataclass(frozen=True)
class HEConfig:
    path: Path
    raw: dict[str, Any]

    @property
    def ckks(self) -> dict[str, Any]:
        for name in ("ckks_params", "ckks"):
            if name in self.raw:
                value = self.raw[name]
                if not isinstance(value, dict):
                    raise TypeError(f"Config section {name!r} must be a mapping, got {type(value)!r}")
                return value
        raise KeyError("Missing CKKS config section; expected 'ckks_params' or 'ckks'")

    @property
    def bootstrap(self) -> dict[str, Any] | None:
        for name in ("boot_params", "bootstrap"):
            value = self.raw.get(name)
            if value is None:
                continue
            if not isinstance(value, dict):
                raise TypeError(f"Config section {name!r} must be a mapping, got {type(value)!r}")
            return value
        return None

    @property
    def benchmark(self) -> dict[str, Any]:
        value = self.raw.get("benchmark", {})
        if not isinstance(value, dict):
            raise TypeError(f"Config section 'benchmark' must be a mapping, got {type(value)!r}")
        return value

    @property
    def log_n(self) -> int:
        value = _lookup(self.ckks, "LogN", "log_n", "logN")
        return int(value)

    @property
    def ring_type(self) -> str:
        value = self.ckks.get("RingType", self.ckks.get("ring_type", self.ckks.get("ringType", "standard")))
        if value is None:
            return "standard"
        return str(value)

    @property
    def max_level(self) -> int:
        log_q = _lookup(self.ckks, "LogQ", "log_q", "logQ")
        if not isinstance(log_q, (list, tuple)):
            raise TypeError(f"LogQ must be a list, got {type(log_q)!r}")
        if len(log_q) == 0:
            raise ValueError("LogQ must contain at least one prime")
        return len(log_q) - 1

    def infer_n_slots(self) -> int:
        log_n = self.log_n
        if log_n <= 0:
            raise ValueError(f"LogN must be > 0, got {log_n}")

        ring_type = _normalize_name(self.ring_type)
        if ring_type in {"", "standard"}:
            return 1 << (log_n - 1)
        if ring_type in {"conjugate_invariant", "conjugateinvariant"}:
            return 1 << log_n
        raise ValueError(f"Unsupported RingType {self.ring_type!r}")


def load_he_config(path: str | Path) -> HEConfig:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"HE config file does not exist: {resolved}")
    if not resolved.is_file():
        raise IsADirectoryError(f"HE config path must be a file, got directory: {resolved}")

    suffix = resolved.suffix.lower()
    text = resolved.read_text(encoding="utf-8")

    if suffix in {".json"}:
        raw = json.loads(text)
    elif suffix in {".yml", ".yaml"}:
        raw = _parse_simple_yaml(text)
    else:
        raise ValueError(f"Unsupported HE config format {suffix!r}; expected .json/.yml/.yaml")

    if not isinstance(raw, dict):
        raise TypeError(f"HE config root must be a mapping, got {type(raw)!r}")
    return HEConfig(path=resolved, raw=raw)
