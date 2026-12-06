"""CLI:  python -m yubi_bonds [demo|price|yield] ..."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import date

import numpy as np

from .batch import BondBatch, results_digest
from .bond import Bond
from .curve import ZeroCurve
from .data import SETTLEMENT, load_rfq, load_term_sheets
from .dates import BusinessDayConvention, DayCount
from .elasticity import fit_log_log, quoted_spread

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _bond_from_args(a) -> Bond:
    return Bond("CLI", date.fromisoformat(a.issue), date.fromisoformat(a.maturity), a.coupon, a.freq,
                DayCount(a.daycount), BusinessDayConvention(a.bdc))


def _add_bond_args(p):
    p.add_argument("--issue", required=True)
    p.add_argument("--maturity", required=True)
    p.add_argument("--settlement", required=True)
    p.add_argument("--coupon", type=float, required=True, help="decimal, 0.0575 = 5.75%%")
    p.add_argument("--freq", type=int, default=2)
    p.add_argument("--daycount", default="30U/360", choices=[d.value for d in DayCount if d is not DayCount.ACT_ACT_ISDA])
    p.add_argument("--bdc", default="MODIFIED_FOLLOWING", choices=[b.value for b in BusinessDayConvention])


def cmd_price(a):
    bb = BondBatch([_bond_from_args(a)], date.fromisoformat(a.settlement))
    r = {k: float(v[0]) for k, v in bb.risk(a.yield_).items()}
    print(json.dumps(r, indent=2))


def cmd_yield(a):
    bb = BondBatch([_bond_from_args(a)], date.fromisoformat(a.settlement))
    y, ok = bb.yield_from_clean(a.clean)
    print(json.dumps({"yield": float(y[0]), "converged": bool(ok[0])}, indent=2))


def cmd_demo(a):
    t0 = time.perf_counter()
    rows = load_term_sheets(os.path.join(a.data, "bonds_sample.csv"))
    bonds = [b for b, _ in rows]
    qy = np.array([y for _, y in rows])
    curve = ZeroCurve.from_csv(os.path.join(a.data, "curve.csv"))
    t1 = time.perf_counter()
    bb = BondBatch(bonds, SETTLEMENT)
    t2 = time.perf_counter()
    risk = bb.risk(qy)
    y_back, ok = bb.yield_from_clean(risk["clean"])
    cdirty = bb.dirty_from_curve(curve)
    z, zok = bb.zspread_from_clean(curve, risk["clean"])
    t3 = time.perf_counter()
    p, q = load_rfq(os.path.join(a.data, "rfq_sample.csv"))
    fit = fit_log_log(p, q)
    max_rt = float(np.nanmax(np.abs(y_back - qy)))
    digest = results_digest(risk["clean"], risk["modified"], risk["convexity"], y_back, cdirty, z)
    summary = {
        "settlement": SETTLEMENT.isoformat(), "bonds": len(bonds),
        "yield_roundtrip_converged": int(ok.sum()), "max_abs_yield_roundtrip_error": max_rt,
        "zspread_converged": int(zok.sum()),
        "clean_price_mean": float(risk["clean"].mean()), "mod_duration_mean": float(risk["modified"].mean()),
        "demand_elasticity": fit.elasticity, "elasticity_ci95": list(fit.ci95),
        "suggested_spread_at_par": quoted_spread(100.0, fit.elasticity),
        "results_sha256": digest,
        "timings_s": {"load": t1 - t0, "build_cashflows": t2 - t1, "price_solve_curve": t3 - t2},
    }
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "results.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "quoted_yield", "clean", "dirty", "accrued", "mod_duration", "convexity",
                    "dv01", "yield_back", "curve_dirty", "z_spread"])
        for i, b in enumerate(bonds):
            w.writerow([b.bond_id, f"{qy[i]:.8f}", f"{risk['clean'][i]:.8f}", f"{risk['dirty'][i]:.8f}",
                        f"{risk['accrued'][i]:.8f}", f"{risk['modified'][i]:.8f}", f"{risk['convexity'][i]:.8f}",
                        f"{risk['dv01'][i]:.8f}", f"{y_back[i]:.10f}", f"{cdirty[i]:.8f}", f"{z[i]:.8f}"])
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    ok_all = ok.all() and max_rt < 1e-9
    print("DEMO OK" if ok_all else "DEMO FAILED", file=sys.stderr)
    return 0 if ok_all else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="yubi_bonds")
    sub = ap.add_subparsers(dest="cmd")
    d = sub.add_parser("demo")
    d.add_argument("--data", default=os.path.join(ROOT, "data"))
    d.add_argument("--out", default=os.path.join(ROOT, "out"))
    pr = sub.add_parser("price")
    _add_bond_args(pr)
    pr.add_argument("--yield", dest="yield_", type=float, required=True)
    yl = sub.add_parser("yield")
    _add_bond_args(yl)
    yl.add_argument("--clean", type=float, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "price":
        return cmd_price(a) or 0
    if a.cmd == "yield":
        return cmd_yield(a) or 0
    if a.cmd is None:
        a = ap.parse_args(["demo"])
    return cmd_demo(a)
