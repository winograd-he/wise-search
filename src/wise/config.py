from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum


class Backend(str, Enum):
    OPENFHE = "openfhe"
    LATTIGO = "lattigo"
    DEBUG = "debug"
    TORCH = "torch"

    @classmethod
    def from_value(cls, value: "Backend | str") -> "Backend":
        if isinstance(value, cls):
            return value
        return cls(value.lower())


@dataclass(frozen=True)
class CompileConfig:
    backend: Backend = Backend.TORCH
    collect_stats: bool = True


@dataclass(frozen=True)
class RangeNormalizationConfig:
    lower_quantile: float = 0.0
    upper_quantile: float = 1.0
    target_abs_bound: float = 1.0
    min_observed_abs_bound: float = 1e-6

    def validate(self) -> "RangeNormalizationConfig":
        lower = float(self.lower_quantile)
        upper = float(self.upper_quantile)
        target = float(self.target_abs_bound)
        floor = float(self.min_observed_abs_bound)
        if not (0.0 <= lower < upper <= 1.0):
            raise ValueError(
                "RangeNormalizationConfig requires 0 <= lower_quantile < upper_quantile <= 1, "
                f"got ({lower}, {upper})"
            )
        if target <= 0.0:
            raise ValueError(f"target_abs_bound must be > 0, got {target}")
        if floor <= 0.0:
            raise ValueError(f"min_observed_abs_bound must be > 0, got {floor}")
        return self


_GLOBAL_RANGE_NORMALIZATION_CONFIG = RangeNormalizationConfig()


def get_range_normalization_config() -> RangeNormalizationConfig:
    return _GLOBAL_RANGE_NORMALIZATION_CONFIG


def set_range_normalization_config(
    config: RangeNormalizationConfig | None = None,
    /,
    **updates: float,
) -> RangeNormalizationConfig:
    global _GLOBAL_RANGE_NORMALIZATION_CONFIG

    if config is not None and updates:
        raise ValueError("Provide either a RangeNormalizationConfig or keyword updates, not both")

    if config is None:
        config = replace(_GLOBAL_RANGE_NORMALIZATION_CONFIG, **updates)

    _GLOBAL_RANGE_NORMALIZATION_CONFIG = config.validate()
    return _GLOBAL_RANGE_NORMALIZATION_CONFIG


def reset_range_normalization_config() -> RangeNormalizationConfig:
    global _GLOBAL_RANGE_NORMALIZATION_CONFIG
    _GLOBAL_RANGE_NORMALIZATION_CONFIG = RangeNormalizationConfig()
    return _GLOBAL_RANGE_NORMALIZATION_CONFIG
