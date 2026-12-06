"""Deterministic synthetic term-sheet / market-data generators and CSV loaders."""
from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from typing import List, Tuple

import numpy as np

from .bond import Bond
from .dates import BusinessDayConvention, DayCount, add_months, month_end

SETTLEMENT = date(2026, 12, 7)
_DCS = [DayCount.THIRTY_360_US, DayCount.ACT_ACT_ICMA, DayCount.ACT_365F, DayCount.ACT_360,
        DayCount.THIRTY_E_360, DayCount.THIRTY_360_BOND]
_BDCS = list(BusinessDayConvention)


def generate_term_sheets(n: int, seed: int, settlement: date = SETTLEMENT) -> List[Tuple[Bond, float]]:
    """Random but valid bonds incl. stubs, EOM / Feb-29 maturities, zero-coupons, all day-counts.
    Returns (bond, quoted_yield)."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        issue = settlement - timedelta(days=rng.randint(1, 3650))
        mat = settlement + timedelta(days=rng.randint(45, 365 * 30))
        r = rng.random()
        if r < 0.15:                                   # force month-end maturities
            mat = date(mat.year, mat.month, month_end(mat.year, mat.month))
        elif r < 0.18:                                 # Feb-29 / Feb-28 edge
            y = mat.year
            mat = date(y, 2, month_end(y, 2))
            if mat <= settlement:
                mat = date(y + 4, 2, month_end(y + 4, 2))
        cpn = 0.0 if rng.random() < 0.05 else rng.randint(1, 60) * 0.00125
        freq = rng.choice([1, 2, 2, 2, 4, 12])
        y = max(-0.005, cpn + rng.gauss(0, 0.012))
        out.append((Bond(f"SYN{i:06d}", issue, mat, cpn, freq, rng.choice(_DCS), rng.choice(_BDCS)), y))
    return out


def write_term_sheets(path: str, rows: List[Tuple[Bond, float]]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "issue", "maturity", "coupon", "freq", "daycount", "bdc", "quoted_yield"])
        for b, y in rows:
            w.writerow([b.bond_id, b.issue, b.maturity, f"{b.coupon:.5f}", b.freq,
                        b.daycount.value, b.bdc.value, f"{y:.6f}"])


def load_term_sheets(path: str) -> List[Tuple[Bond, float]]:
    out = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            b = Bond(r["bond_id"], date.fromisoformat(r["issue"]), date.fromisoformat(r["maturity"]),
                     float(r["coupon"]), int(r["freq"]), DayCount(r["daycount"]),
                     BusinessDayConvention(r["bdc"]))
            out.append((b, float(r["quoted_yield"])))
    return out


def write_curve(path: str) -> None:
    tenors = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30]
    zeros = [0.0510, 0.0505, 0.0490, 0.0465, 0.0450, 0.0445, 0.0450, 0.0460, 0.0480, 0.0475]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tenor_years", "zero_rate"])
        w.writerows(zip(tenors, zeros))


def generate_rfq(n: int, seed: int, true_elasticity: float = -1.8):
    rng = np.random.default_rng(seed)
    price = rng.uniform(90.0, 110.0, n)
    qty = 1e6 * (price / 100.0) ** true_elasticity * np.exp(rng.normal(0, 0.25, n))
    return price, qty


def write_rfq(path: str, price, qty) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["quoted_price", "requested_qty"])
        for p, q in zip(price, qty):
            w.writerow([f"{p:.4f}", f"{q:.2f}"])


def load_rfq(path: str):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    return (np.array([float(r["quoted_price"]) for r in rows]),
            np.array([float(r["requested_qty"]) for r in rows]))
