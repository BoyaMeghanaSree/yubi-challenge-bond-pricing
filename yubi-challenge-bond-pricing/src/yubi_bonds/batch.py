"""Vectorised pricing engine: yield<->price, risk, curve pricing, z-spread.

Cash flows are built once per (bond, settlement) and stored as padded float64 matrices,
so repricing on every market-data tick is pure array math with no Python loops."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date
from typing import Dict, Optional, Sequence

import numpy as np

from .bond import Bond, build_cashflows
from .curve import ZeroCurve
from .dates import Calendar
from .solver import solve_decreasing


class BondBatch:
    def __init__(self, bonds: Sequence[Bond], settlement: date, calendar: Optional[Calendar] = None):
        if not len(bonds):
            raise ValueError("empty bond list")
        cal = calendar or Calendar()
        cfs = [build_cashflows(b, settlement, cal) for b in bonds]
        B, M = len(cfs), max(c.n for c in cfs)
        self.bonds, self.settlement = list(bonds), settlement
        self.amt = np.zeros((B, M))
        self.tau = np.zeros((B, M))      # periods from settlement to each payment
        self.pay_t = np.zeros((B, M))    # ACT/365F years to (adjusted) payment date
        self.freq = np.array([c.bond.freq for c in cfs], dtype=float)
        self.w = np.array([c.w for c in cfs])
        self.n = np.array([c.n for c in cfs])
        self.accrued = np.array([c.accrued for c in cfs])
        self.coupon = np.array([c.bond.coupon for c in cfs])
        for i, c in enumerate(cfs):
            k = c.n
            self.amt[i, :k] = c.amounts
            self.tau[i, :k] = c.w + np.arange(k)
            self.pay_t[i, :k] = [max((d - settlement).days, 0) / 365.0 for d in c.pay_dates]
        self.single = self.n == 1
        self._f = self.freq[:, None]

    def __len__(self):
        return len(self.bonds)

    # ---------------- yield space ----------------
    def _dirty_der(self, y: np.ndarray):
        f = self.freq
        base = 1.0 + y / f
        pv = self.amt * base[:, None] ** (-self.tau)
        dirty = pv.sum(axis=1)
        der = -(pv * self.tau).sum(axis=1) / (f * base)
        s = 1.0 + self.w * y / f                     # N==1: simple-interest last period
        a0 = self.amt[:, 0]
        dirty = np.where(self.single, a0 / s, dirty)
        der = np.where(self.single, -a0 * (self.w / f) / s ** 2, der)
        return dirty, der

    def dirty_from_yield(self, y) -> np.ndarray:
        with np.errstate(all="ignore"):
            return self._dirty_der(self._vec(y))[0]

    def clean_from_yield(self, y) -> np.ndarray:
        return self.dirty_from_yield(y) - self.accrued

    def risk(self, y) -> Dict[str, np.ndarray]:
        y = self._vec(y)
        f = self.freq
        with np.errstate(all="ignore"):
            base = 1.0 + y / f
            pv = self.amt * base[:, None] ** (-self.tau)
            dirty_m = pv.sum(axis=1)
            mac = (pv * self.tau).sum(axis=1) / f / dirty_m
            mod = mac / base
            conv = (pv * self.tau * (self.tau + 1)).sum(axis=1) / (base ** 2 * f ** 2) / dirty_m
            s = 1.0 + self.w * y / f
            tf = self.w / f
            dirty = np.where(self.single, self.amt[:, 0] / s, dirty_m)
            mac = np.where(self.single, tf, mac)
            mod = np.where(self.single, tf / s, mod)
            conv = np.where(self.single, 2 * tf ** 2 / s ** 2, conv)
        return {"dirty": dirty, "clean": dirty - self.accrued, "accrued": self.accrued.copy(),
                "macaulay": mac, "modified": mod, "convexity": conv,
                "dv01": mod * dirty * 1e-4, "price_yield_elasticity": -mod * y}

    def yield_from_clean(self, clean):
        """Street-convention yield. Returns (yield, converged_mask)."""
        target = self._vec(clean) + self.accrued
        return solve_decreasing(self._dirty_der, target, -0.5 * self.freq,
                                np.full(len(self), 50.0), np.full(len(self), 0.05))

    # ---------------- curve space ----------------
    def _curve_fun(self, curve: ZeroCurve):
        df = curve.df(self.pay_t)
        t = self.pay_t

        def fun(z):
            pv = self.amt * df * np.exp(-z[:, None] * t)
            return pv.sum(axis=1), -(pv * t).sum(axis=1)
        return fun

    def dirty_from_curve(self, curve: ZeroCurve, zspread=0.0) -> np.ndarray:
        z = self._vec(zspread)
        return self._curve_fun(curve)(z)[0]

    def zspread_from_clean(self, curve: ZeroCurve, clean):
        target = self._vec(clean) + self.accrued
        n = len(self)
        return solve_decreasing(self._curve_fun(curve), target, np.full(n, -0.5),
                                np.full(n, 5.0), np.zeros(n))

    def _vec(self, v) -> np.ndarray:
        a = np.asarray(v, dtype=float)
        return np.full(len(self), float(a)) if a.ndim == 0 else a


def results_digest(*arrays: np.ndarray, decimals: int = 10) -> str:
    """Platform-robust digest: values rounded before hashing (libm may differ in last ulp)."""
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(np.round(np.nan_to_num(a, nan=-9e99), decimals)).tobytes())
    return h.hexdigest()
