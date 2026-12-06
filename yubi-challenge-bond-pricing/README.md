# Yubi Challenge – Problem 1: High-Precision Bond Pricing Engine

Deterministic, vectorised fixed-rate bond pricer: term-sheet conventions, day counts, business-day
adjusted schedules, yield <-> price, duration/convexity/DV01, zero-curve pricing + Z-spread, and a
price-elasticity-of-demand module for quote sizing.

## Run (one command, ~20 s)
```bash
make run          # pinned venv -> 40 tests -> end-to-end demo on data/ -> out/results.csv, out/summary.json
# or, container:
docker build -t yubi-bonds . && docker run --rm yubi-bonds
```
Requires Python 3.12. Other targets: `make test`, `make bench` (100k-bond benchmark), `make data`.

## Use
```bash
export PYTHONPATH=src
python -m yubi_bonds price --issue 2007-01-15 --maturity 2017-11-15 --settlement 2008-02-15 --coupon 0.0575 --yield 0.065
python -m yubi_bonds yield --issue 2007-01-15 --maturity 2016-11-15 --settlement 2008-02-15 --coupon 0.0575 --clean 95.04287
```
```python
from datetime import date
from yubi_bonds import Bond, BondBatch
bb = BondBatch([Bond("A", date(2020,1,15), date(2030,1,15), 0.05)], settlement=date(2026,12,7))
bb.risk(0.045)                 # dirty, clean, accrued, macaulay, modified, convexity, dv01, price-yield elasticity
bb.yield_from_clean([101.2])   # -> (yield, converged_mask)
```

## Execution flow
```
CSV term sheets -> Bond (validated) -> schedule.grid() (anchored on maturity, EOM aware)
  -> build_cashflows(settlement): stub-aware amounts, accrued, w=DSC/E, MF-adjusted pay dates
  -> BondBatch: padded float64 matrices (amt, tau, pay_t)  [built ONCE per settlement]
  -> vectorised: price(y) | risk(y) | safeguarded-Newton yield(P) | curve DF + Z-spread solve
```
## Layout
`src/yubi_bonds/` dates · bond · batch · solver · curve · elasticity · reference (Decimal) · data · cli  
`tests/` unit, Excel reference vectors, Decimal parity, property-based invariants, adversarial inputs  
`data/` sample bonds (5,000), zero curve, RFQ sample · `benchmarks/results.json` · `SUBMISSION.md`

## Scope (explicit non-goals)
Fixed-rate bullet / zero-coupon bonds. No callables, floaters, amortisers, or ex-dividend periods.
