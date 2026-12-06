# Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** [Boya Meghana Sree]
**Institution & Roll Identifier:** [VIT-AP &23BCE9868]
**GitHub Repository Link:** [https://github.com/BoyaMeghanaSree/yubi-challenge-bond-pricing]
**Target Commit Hash:** [c36cfc48eec9a1354e531d2e6ae797f73ee469e8
]

## 1. Problem Definition
Price fixed-rate bonds deterministically and at high throughput from term sheets and market data: conventions, schedules (stubs, month-end), accrued interest, yield<->price, risk, curve pricing, and demand elasticity for quote sizing.

## 2. Solution Approach with Use-case
A trader loads term sheets + a zero curve, then:
1. Cash flows are built once per settlement date (`BondBatch`).
2. On each market tick, prices/risk are recomputed from yields in a single array operation.
3. Dealer quotes (clean price) are inverted to yields and Z-spreads.
4. RFQ history yields an elasticity, giving a spread via the Lerner rule.

Trade-offs: (a) NumPy padded matrices over per-bond loops: simple, reproducible, ~230k bonds/s, but pads to the longest bond. (b) Float64 engine plus an independent 60-digit Decimal reference, not Decimal everywhere (far slower). (c) Safeguarded Newton, not pure Newton or Brent: fast with guaranteed convergence.

## 3. User Interface
CLI (`price`, `yield`, `demo`), a Python API, and CSV/JSON outputs (`out/results.csv`, `out/summary.json`).

## 4. System Architecture & Technical Approach
**Formulation (street convention).** With f = frequency, w = DSC/E, y = yield, N coupons left:
dirty P = Σₖ CFₖ·(1+y/f)^-(w+k), k = 0..N-1; for N = 1, P = CF/(1+w·y/f).
Clean = P − accrued; accrued = (C/f)·A/E. Modified duration = Macaulay/(1+y/f); convexity and DV01 are analytic.
Curve: ln DF linear in t (piecewise-flat forwards, flat-forward extrapolation); P(z) = Σ CF·DF(t)·e^(−zt).
**Elasticity:** ε = d ln Q/d ln P by OLS on RFQ data (95% CI); markup = 1/|ε|, capped at 50 bp.
**Choices.** Schedules are anchored on maturity (no drift across Feb-29/EOM). Day-counts: 30U/360, 30/360BB, 30E/360, ACT/360, ACT/365F, ACT/ACT. Business-day rules apply to payment dates only; accrual uses unadjusted dates.

## 5. Invariants, Concurrency & Edge Conditions
Invariants (all in `tests/`): 
- Excel PRICE/YIELD reference vectors match to 1e-8.
- Float vs 60-digit Decimal relative error < 1e-12 on 400 random bonds.
- Price strictly decreasing in yield; convexity > 0.
- Price→yield round-trip error < 1e-9 (property-based, all day-counts and frequencies).
- Analytic duration/convexity match finite differences; par at coupon date when y = coupon.
- Bit-identical output across runs; batch composition or order never changes a bond's price.
- A NaN/inf/invalid input stays local to its own bond.

Edge cases: stubs, settlement on a coupon date, last coupon period, Feb-29/EOM maturities, negative yields, 30-year monthly bonds, invalid settlement/term sheets rejected, unbracketable prices flagged `converged=False`. The engine is pure and stateless, hence thread-safe.

## 6. Empirical Benchmarks
Environment: 1 vCPU x86_64, Python 3.12.3, NumPy 2.5.4; 100,000 synthetic bonds (seed 42, up to 360 cash flows); best of N runs.

| Operation | Time | Throughput |
|---|---|---|
| Price from yield | 0.44 s | 226k bonds/s |
| Full risk set | 0.70 s | 143k/s |
| Yield from price | 5.4 s | 18.6k/s |
| Curve price | 1.19 s | 84k/s |
| Z-spread solve | 6.6 s | 15k/s |
| Build cash flows (once) | 23.8 s | 4.2k/s |

Reprice latency p50/p99: 1 bond 13.5/34 µs; 100 bonds 171/230 µs; 10k bonds 27/34 ms. Yield round-trip: 100% converged, max error 5.9e-13. Elasticity recovered −1.72 (95% CI −1.91…−1.53) vs true −1.8 on 2,000 RFQs. Demo SHA-256 is identical across runs.

## 7. Trade-offs & Scalability (10x)
- **Bottleneck 1 – schedule build** (pure Python, 4.2k/s): at 10x (1M bonds) ≈ 4 min. Fix: cache by (maturity, freq, issue) and generate dates in vectorised/Numba or Rust, or multiprocess shards.
- **Bottleneck 2 – padding** (360 columns for monthly 30y bonds): wastes memory/compute at 10x. Fix: bucket bonds by cash-flow count.
- **Bottleneck 3 – iterative solvers** (15–19k/s): fix by warm-starting from the previous tick's yield (1–2 Newton steps) and by sharding across cores.
- Not covered: callables, floaters, ex-coupon periods.

## 8. AI Assistance Audit Log
Tools: Claude (code generation, test design). [EDIT: list any others you used.]
Flaws found while building (verify and re-describe in your own words before the defense):
1. **NaN from 0·∞.** The first solver bracket lower bound (y = −0.95f) made (1+y/f)^−τ overflow to ∞ on 30-year monthly zero-coupons; padded zero cash flows then gave 0·∞ = NaN, so the bracket check failed silently for 15 of 5,000 bonds. Diagnosis: inspected the non-converged IDs (all long, monthly). Fix: lower bound −0.5f, so exponents stay finite.
2. **Round-off floor.** A residual-only stopping rule could never be met for τ≈300 powers. Fix: also stop on a negligible Newton step.
3. **Wrong test inputs.** The Excel vector first failed because the test issue date sat inside the coupon period, creating a stub; the code was right and the test was wrong.
