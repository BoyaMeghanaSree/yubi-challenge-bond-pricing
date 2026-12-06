"""Vectorised safeguarded Newton (bisection fallback) for strictly decreasing functions."""
from __future__ import annotations

from typing import Callable, Tuple

import numpy as np

FunDer = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]


def solve_decreasing(fun: FunDer, target: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                     x0: np.ndarray, rtol: float = 1e-13, max_iter: int = 200):
    """Solve fun(x) == target for strictly decreasing fun. Returns (x, converged).
    Newton steps are accepted only inside the live bracket, otherwise bisect, so
    convergence is guaranteed whenever the initial bracket contains the root.
    Targets outside the bracket's range return NaN with converged=False."""
    target = np.asarray(target, dtype=float)
    lo, hi = lo.astype(float).copy(), hi.astype(float).copy()
    with np.errstate(all="ignore"):
        f_lo, _ = fun(lo)
        f_hi, _ = fun(hi)
    bracketed = np.isfinite(target) & (f_lo >= target) & (f_hi <= target)
    x = np.clip(x0.astype(float), lo, hi)
    done = ~bracketed
    out = np.full(target.shape, np.nan)
    for _ in range(max_iter):
        if done.all():
            break
        with np.errstate(all="ignore"):
            val, der = fun(x)
            g = val - target
            tol = rtol * np.maximum(1.0, np.abs(target))
            step = g / der
            # converged on residual, on a negligible Newton step (round-off floor), or bracket collapse
            hit = (np.abs(g) <= tol) | (np.abs(step) <= 1e-14 * np.maximum(1.0, np.abs(x))) | ((hi - lo) < 1e-15)
            newly = hit & ~done
            out[newly] = x[newly]
            done = done | hit
            up = g > 0                       # f(x) too high -> root to the right
            lo = np.where(up & ~done, x, lo)
            hi = np.where(~up & ~done, x, hi)
            nx = x - step
            bad = ~np.isfinite(nx) | (nx <= lo) | (nx >= hi)
            nx = np.where(bad, 0.5 * (lo + hi), nx)
        x = np.where(done, x, nx)
    return out, bracketed & np.isfinite(out)
