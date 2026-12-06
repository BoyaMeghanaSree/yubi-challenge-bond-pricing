"""Price elasticity of demand from RFQ/trade data, plus the Lerner pricing rule."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ElasticityFit:
    elasticity: float   # d ln Q / d ln P
    stderr: float
    ci95: tuple
    r2: float
    n: int


def fit_log_log(price, quantity) -> ElasticityFit:
    """OLS of ln Q on ln P. Rejects non-positive / non-finite observations explicitly."""
    p, q = np.asarray(price, float), np.asarray(quantity, float)
    if p.shape != q.shape or p.ndim != 1:
        raise ValueError("price and quantity must be equal-length 1-D arrays")
    ok = np.isfinite(p) & np.isfinite(q) & (p > 0) & (q > 0)
    p, q = p[ok], q[ok]
    n = p.size
    if n < 5 or np.ptp(np.log(p)) < 1e-12:
        raise ValueError("need >= 5 observations with price variation")
    X = np.column_stack([np.ones(n), np.log(p)])
    y = np.log(q)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = resid @ resid / (n - 2)
    se = float(np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1]))
    r2 = 1.0 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    e = float(beta[1])
    return ElasticityFit(e, se, (e - 1.96 * se, e + 1.96 * se), float(r2), int(n))


def lerner_markup(elasticity: float, cap: float = 0.005) -> float:
    """Profit-maximising proportional markup (P-MC)/P = 1/|e|; capped when demand is inelastic."""
    e = abs(elasticity)
    return cap if e <= 1.0 else min(1.0 / e, cap)


def quoted_spread(mid_price: float, elasticity: float, cap: float = 0.005) -> float:
    return mid_price * lerner_markup(elasticity, cap)
