from __future__ import annotations

import math
from typing import Iterable

import torch


POLY_ZERO_TOL = 1e-12
POLY_MONIC_TOL = 1e-12


def normalize_polynomial_coeffs(coeffs: Iterable[float | int]) -> list[float]:
    return [float(value) for value in coeffs]


def trim_trailing_zero_coeffs(coeffs: Iterable[float | int], *, zero_tol: float = POLY_ZERO_TOL) -> list[float]:
    trimmed = normalize_polynomial_coeffs(coeffs)
    while trimmed and math.isclose(trimmed[-1], 0.0, rel_tol=0.0, abs_tol=zero_tol):
        trimmed.pop()
    return trimmed


def polynomial_depth(
    coeffs: Iterable[float | int],
    *,
    zero_tol: float = POLY_ZERO_TOL,
    monic_tol: float = POLY_MONIC_TOL,
) -> int:
    trimmed = trim_trailing_zero_coeffs(coeffs, zero_tol=zero_tol)
    if not trimmed:
        return 0

    degree = len(trimmed) - 1
    leading = trimmed[-1]
    if math.isclose(leading, 1.0, rel_tol=0.0, abs_tol=monic_tol):
        return max(0, degree - 1)
    return degree


def evaluate_polynomial(coeffs: Iterable[float | int], x: torch.Tensor) -> torch.Tensor:
    trimmed = trim_trailing_zero_coeffs(coeffs)
    if not trimmed:
        return torch.zeros_like(x)

    result = torch.full_like(x, trimmed[-1])
    for coeff in reversed(trimmed[:-1]):
        result = result * x + coeff
    return result
