"""Throughput / latency benchmark.  python scripts/benchmark.py [--n 100000]"""
import argparse, json, os, platform, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from yubi_bonds import BondBatch, ZeroCurve
from yubi_bonds.data import SETTLEMENT, generate_term_sheets

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100_000)
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "benchmarks", "results.json"))
a = ap.parse_args()
curve = ZeroCurve.from_csv(os.path.join(os.path.dirname(__file__), "..", "data", "curve.csv"))
rows = generate_term_sheets(a.n, seed=42); bonds = [b for b, _ in rows]; y = np.array([v for _, v in rows])


def best(fn, reps=5):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return min(ts)


t = time.perf_counter(); bb = BondBatch(bonds, SETTLEMENT); t_build = time.perf_counter() - t
clean = bb.clean_from_yield(y)
res = {"env": {"python": platform.python_version(), "numpy": np.__version__, "cpu_count": os.cpu_count(),
               "machine": platform.machine(), "bonds": a.n, "max_cashflows": int(bb.amt.shape[1])},
       "seconds": {"build_cashflows": t_build, "price_from_yield": best(lambda: bb.dirty_from_yield(y)),
                   "risk_all_metrics": best(lambda: bb.risk(y)),
                   "yield_from_price": best(lambda: bb.yield_from_clean(clean), 3),
                   "curve_price": best(lambda: bb.dirty_from_curve(curve)),
                   "zspread_solve": best(lambda: bb.zspread_from_clean(curve, clean), 3)}}
res["bonds_per_second"] = {k: a.n / v for k, v in res["seconds"].items()}
lat = {}
for size in (1, 100, 10_000):
    sub = BondBatch(bonds[:size], SETTLEMENT); ys = y[:size]; ts = []
    for _ in range(500 if size < 10_000 else 100):
        t = time.perf_counter(); sub.clean_from_yield(ys); ts.append((time.perf_counter() - t) * 1e6)
    lat[str(size)] = {f"p{p}_us": float(np.percentile(ts, p)) for p in (50, 95, 99)}
res["reprice_latency_us"] = lat
sy, ok = bb.yield_from_clean(clean)
res["roundtrip"] = {"converged_pct": 100 * float(ok.mean()), "max_abs_yield_err": float(np.nanmax(np.abs(sy - y)))}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=2); print(json.dumps(res, indent=2))
