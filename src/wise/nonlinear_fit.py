from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from numpy.polynomial import Chebyshev
from numpy.polynomial.chebyshev import chebtrim
import torch


def change_of_basis_depth(degree: int, minv: float, maxv: float) -> int:
    if degree <= 0:
        return 0
    if math.isclose(minv, -1.0, rel_tol=0.0, abs_tol=1e-12) and math.isclose(
        maxv, 1.0, rel_tol=0.0, abs_tol=1e-12
    ):
        return 0
    return 1


def evaluation_depth(degree: int) -> int:
    if degree <= 0:
        return 0
    return math.ceil(math.log2(degree + 1))


def total_depth(degree: int, minv: float, maxv: float) -> tuple[int, int, int]:
    eval_depth = evaluation_depth(degree)
    cob_depth = change_of_basis_depth(degree, minv, maxv)
    return eval_depth + cob_depth, eval_depth, cob_depth


def max_degree_for_budget(depth: int, minv: float, maxv: float) -> int:
    extra = change_of_basis_depth(1, minv, maxv)
    if depth < extra:
        return 0
    return (1 << (depth - extra)) - 1


def _load_mpmath():
    try:
        import mpmath as mp
    except ImportError as exc:
        raise ImportError(
            "highprec nonlinear fitting requires the optional dependency 'mpmath'"
        ) from exc
    return mp


def _numpy_callable(
    function: Callable[[torch.Tensor], torch.Tensor],
    *,
    dtype: Any = np.float64,
) -> Callable[[Any], np.ndarray]:
    def wrapped(x: Any) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        tensor = torch.from_numpy(arr)
        with torch.no_grad():
            out = function(tensor)
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"nonlinear function must return torch.Tensor, got {type(out)}")
        return np.asarray(out.detach().cpu().numpy(), dtype=dtype)

    return wrapped


def _scalar_torch_callable(function: Callable[[torch.Tensor], torch.Tensor]) -> Callable[[float], float]:
    def wrapped(x: float) -> float:
        tensor = torch.tensor(float(x), dtype=torch.float64)
        with torch.no_grad():
            out = function(tensor)
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"nonlinear function must return torch.Tensor, got {type(out)}")
        if out.numel() != 1:
            raise ValueError(
                "highprec nonlinear fitting requires the function to preserve scalar inputs"
            )
        return float(out.detach().cpu().reshape(()).item())

    return wrapped


def _mp_callable(function: Callable[[torch.Tensor], torch.Tensor]):
    mp = _load_mpmath()
    scalar_fn = _scalar_torch_callable(function)

    def wrapped(x: Any):
        return mp.mpf(scalar_fn(float(x)))

    return wrapped


def _trim_mp_coeffs(coeffs, trim_tol):
    mp = _load_mpmath()
    scale = max(mp.mpf(1), max(abs(c) for c in coeffs))
    cutoff = scale * trim_tol
    coeffs = coeffs[:]
    while len(coeffs) > 1 and abs(coeffs[-1]) <= cutoff:
        coeffs.pop()
    return coeffs


def _chebyshev_coeffs_mp(func, degree, minv, maxv):
    mp = _load_mpmath()
    n = degree + 1
    center = (minv + maxv) / 2
    radius = (maxv - minv) / 2
    thetas = [mp.pi * (j + mp.mpf("0.5")) / n for j in range(n)]
    samples = [func(center + radius * mp.cos(theta)) for theta in thetas]

    coeffs = []
    factor = mp.mpf(2) / n
    for k in range(n):
        coeff = factor * mp.fsum(samples[j] * mp.cos(k * thetas[j]) for j in range(n))
        if k == 0:
            coeff /= 2
        coeffs.append(coeff)
    return coeffs


def _chebyshev_eval_mp(coeffs, minv, maxv, x):
    mp = _load_mpmath()
    if len(coeffs) == 1:
        return coeffs[0]

    t = (2 * x - minv - maxv) / (maxv - minv)
    b1 = mp.mpf(0)
    b2 = mp.mpf(0)
    for coeff in reversed(coeffs[1:]):
        b0 = 2 * t * b1 - b2 + coeff
        b2 = b1
        b1 = b0
    return coeffs[0] + t * b1 - b2


def _fast_numpy_dtype(name: str) -> Any:
    if name == "float64":
        return np.float64
    if name == "longdouble":
        return np.longdouble
    if name == "float128":
        if not hasattr(np, "float128"):
            raise ValueError("numpy.float128 is not available on this platform")
        return np.float128
    raise ValueError(f"unsupported nonlinear fast fit dtype {name!r}")


def evaluate_scaled_nonlinear(
    function: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    *,
    input_scale: float = 1.0,
    input_shift: float = 0.0,
    output_scale: float = 1.0,
    output_shift: float = 0.0,
) -> torch.Tensor:
    if input_scale == 0.0:
        raise ValueError("input_scale must be non-zero")

    logical_x = x
    if not math.isclose(input_shift, 0.0, rel_tol=0.0, abs_tol=1e-12):
        logical_x = logical_x - input_shift
    if not math.isclose(input_scale, 1.0, rel_tol=0.0, abs_tol=1e-12):
        logical_x = logical_x / input_scale
    y = function(logical_x)
    if not isinstance(y, torch.Tensor):
        raise TypeError(f"nonlinear function must return torch.Tensor, got {type(y)}")
    if not math.isclose(output_scale, 1.0, rel_tol=0.0, abs_tol=1e-12):
        y = y * output_scale
    if not math.isclose(output_shift, 0.0, rel_tol=0.0, abs_tol=1e-12):
        y = y + output_shift
    return y


def fit_chebyshev_under_depth_budget(
    function: Callable[[torch.Tensor], torch.Tensor],
    *,
    requested_depth: int,
    minv: float,
    maxv: float,
    backend: str = "fast",
    grid_size: int = 4097,
    trim_tol: float = 1e-18,
    dps: int = 100,
    numpy_dtype: str = "float64",
) -> dict[str, Any]:
    requested_depth = int(requested_depth)
    if requested_depth < 0:
        raise ValueError(f"requested_depth must be >= 0, got {requested_depth}")
    if not math.isfinite(minv) or not math.isfinite(maxv):
        raise ValueError(f"fit interval must be finite, got [{minv}, {maxv}]")
    if minv >= maxv:
        raise ValueError(f"fit interval must satisfy minv < maxv, got [{minv}, {maxv}]")
    if grid_size < 2:
        raise ValueError(f"grid_size must be >= 2, got {grid_size}")
    if dps <= 0:
        raise ValueError(f"dps must be >= 1, got {dps}")

    backend = str(backend).lower()
    best: dict[str, Any] | None = None
    max_raw_degree = max_degree_for_budget(requested_depth, minv, maxv)

    if backend == "fast":
        dtype = _fast_numpy_dtype(str(numpy_dtype))
        func = _numpy_callable(function, dtype=dtype)
        minv_t = dtype(minv)
        maxv_t = dtype(maxv)
        trim_tol_t = dtype(trim_tol)
        xs = np.linspace(minv_t, maxv_t, grid_size, dtype=dtype)
        ys = np.asarray(func(xs), dtype=dtype)

        for raw_degree in range(max_raw_degree + 1):
            poly = Chebyshev.interpolate(func, deg=raw_degree, domain=[minv_t, maxv_t])
            tol = trim_tol_t * max(dtype(1), dtype(np.max(np.abs(poly.coef))))
            coeffs = np.asarray(chebtrim(poly.coef, tol=tol), dtype=dtype)
            degree = len(coeffs) - 1
            total, eval_depth, cob_depth = total_depth(degree, float(minv_t), float(maxv_t))
            if total > requested_depth:
                continue

            approx = Chebyshev(coeffs, domain=[minv_t, maxv_t])(xs)
            err = approx - ys
            candidate = {
                "basis": "chebyshev",
                "coeffs": [float(c) for c in coeffs],
                "degree": degree,
                "interval": [float(minv_t), float(maxv_t)],
                "requested_depth": requested_depth,
                "evaluation_depth": eval_depth,
                "change_of_basis_depth": cob_depth,
                "total_depth": total,
                "max_abs_error": float(np.max(np.abs(err))),
                "rmse": float(np.sqrt(np.mean(err * err))),
                "grid_size": grid_size,
                "fit_method": "numpy_chebyshev_interpolate_search",
                "fit_backend": backend,
                "trim_tol": float(trim_tol_t),
                "numpy_dtype": np.dtype(dtype).name,
            }

            if best is None or candidate["max_abs_error"] < best["max_abs_error"]:
                best = candidate
                continue
            if math.isclose(
                candidate["max_abs_error"],
                best["max_abs_error"],
                rel_tol=1e-12,
                abs_tol=1e-15,
            ) and candidate["degree"] > best["degree"]:
                best = candidate

    elif backend == "highprec":
        mp = _load_mpmath()
        mp.mp.dps = dps
        func = _mp_callable(function)
        minv_m = mp.mpf(minv)
        maxv_m = mp.mpf(maxv)
        trim_tol_m = mp.mpf(trim_tol)

        for raw_degree in range(max_raw_degree + 1):
            coeffs = _trim_mp_coeffs(
                _chebyshev_coeffs_mp(func, raw_degree, minv_m, maxv_m),
                trim_tol_m,
            )
            degree = len(coeffs) - 1
            total, eval_depth, cob_depth = total_depth(degree, float(minv_m), float(maxv_m))
            if total > requested_depth:
                continue

            max_abs_error = mp.mpf(0)
            sq_error_sum = mp.mpf(0)
            for i in range(grid_size):
                alpha = mp.mpf(i) / (grid_size - 1)
                x = minv_m + (maxv_m - minv_m) * alpha
                err = _chebyshev_eval_mp(coeffs, minv_m, maxv_m, x) - func(x)
                max_abs_error = max(max_abs_error, abs(err))
                sq_error_sum += err * err

            candidate = {
                "basis": "chebyshev",
                "coeffs": [float(c) for c in coeffs],
                "degree": degree,
                "interval": [float(minv_m), float(maxv_m)],
                "requested_depth": requested_depth,
                "evaluation_depth": eval_depth,
                "change_of_basis_depth": cob_depth,
                "total_depth": total,
                "max_abs_error": float(max_abs_error),
                "rmse": float(mp.sqrt(sq_error_sum / grid_size)),
                "grid_size": grid_size,
                "fit_method": "mpmath_chebyshev_interpolation_search",
                "fit_backend": backend,
                "trim_tol": float(trim_tol_m),
                "working_dps": dps,
            }

            if best is None or candidate["max_abs_error"] < best["max_abs_error"]:
                best = candidate
                continue
            if math.isclose(
                candidate["max_abs_error"],
                best["max_abs_error"],
                rel_tol=1e-12,
                abs_tol=1e-15,
            ) and candidate["degree"] > best["degree"]:
                best = candidate
    else:
        raise ValueError(
            f"unsupported nonlinear fit backend {backend!r}; expected 'fast' or 'highprec'"
        )

    if best is None:
        raise RuntimeError("no nonlinear approximation fits the requested depth budget")
    return best
