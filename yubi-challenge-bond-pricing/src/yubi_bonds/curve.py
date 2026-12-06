"""Zero curve with log-linear discount-factor interpolation (market data input)."""
from __future__ import annotations

import csv
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ZeroCurve:
    tenors: np.ndarray   # years, strictly increasing, > 0
    zeros: np.ndarray    # continuously compounded zero rates

    def __post_init__(self):
        t, z = np.asarray(self.tenors, float), np.asarray(self.zeros, float)
        if t.ndim != 1 or t.size < 2 or t.shape != z.shape:
            raise ValueError("need >= 2 matching tenor/zero points")
        if not (np.all(np.diff(t) > 0) and t[0] > 0):
            raise ValueError("tenors must be positive and strictly increasing")
        if not (np.all(np.isfinite(z))):
            raise ValueError("non-finite zero rate")
        object.__setattr__(self, "tenors", t)
        object.__setattr__(self, "zeros", z)

    def _knots(self):
        return np.concatenate([[0.0], self.tenors]), np.concatenate([[0.0], -self.zeros * self.tenors])

    def log_df(self, t: np.ndarray) -> np.ndarray:
        """Linear in ln DF (piecewise-constant forwards); flat forward beyond last knot."""
        t = np.maximum(np.asarray(t, float), 0.0)
        kt, kl = self._knots()
        out = np.interp(t, kt, kl)
        slope = (kl[-1] - kl[-2]) / (kt[-1] - kt[-2])
        return np.where(t > kt[-1], kl[-1] + slope * (t - kt[-1]), out)

    def df(self, t: np.ndarray) -> np.ndarray:
        return np.exp(self.log_df(t))

    @staticmethod
    def from_csv(path: str) -> "ZeroCurve":
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        return ZeroCurve(np.array([float(r["tenor_years"]) for r in rows]),
                         np.array([float(r["zero_rate"]) for r in rows]))
