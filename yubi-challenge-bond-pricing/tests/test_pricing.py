import math
from datetime import date
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from yubi_bonds import Bond, BondBatch, Calendar, DayCount as D, BusinessDayConvention as B, build_cashflows
from yubi_bonds import reference
from yubi_bonds.data import generate_term_sheets


def mk(settle, issue, mat, cpn, f=2, dc=D.THIRTY_360_US, **kw):
    return BondBatch([Bond("T", issue, mat, cpn, f, dc, **kw)], settle)


# ---------- external reference vectors (Microsoft Excel docs: PRICE / YIELD) ----------
def test_excel_price_vector():
    bb = mk(date(2008, 2, 15), date(2007, 1, 15), date(2017, 11, 15), 0.0575)
    assert bb.clean_from_yield(0.065)[0] == pytest.approx(94.63436162, abs=1e-8)


def test_excel_yield_vector():
    bb = mk(date(2008, 2, 15), date(2007, 1, 15), date(2016, 11, 15), 0.0575)
    y, ok = bb.yield_from_clean(95.04287)
    assert ok[0] and y[0] == pytest.approx(0.065, abs=1e-7)


# ---------- closed-form identities ----------
def test_par_at_coupon_date_when_yield_equals_coupon():
    bb = mk(date(2024, 6, 15), date(2020, 6, 15), date(2030, 6, 15), 0.06)
    assert bb.clean_from_yield(0.06)[0] == pytest.approx(100.0, abs=1e-10)
    assert bb.accrued[0] == 0.0


def test_zero_yield_price_equals_sum_of_cashflows():
    b = Bond("Z", date(2020, 1, 15), date(2031, 7, 15), 0.045, 4, D.ACT_ACT_ICMA)
    bb = BondBatch([b], date(2026, 12, 7))
    assert bb.dirty_from_yield(0.0)[0] == pytest.approx(bb.amt.sum(), rel=1e-14)


def test_zero_coupon_closed_form():
    b = Bond("ZC", date(2026, 1, 1), date(2031, 1, 1), 0.0, 1, D.THIRTY_360_US)
    bb = BondBatch([b], date(2026, 1, 1))
    assert bb.clean_from_yield(0.05)[0] == pytest.approx(100 / 1.05 ** 5, rel=1e-13)
    assert bb.accrued[0] == 0.0


def test_last_coupon_period_uses_simple_interest():
    b = Bond("L", date(2025, 1, 1), date(2027, 1, 1), 0.06, 2, D.THIRTY_360_US)
    bb = BondBatch([b], date(2026, 10, 1))    # 90/180 into the final period
    assert bb.n[0] == 1
    cf = build_cashflows(b, date(2026, 10, 1), Calendar())
    assert cf.w == pytest.approx(0.5)
    assert bb.dirty_from_yield(0.07)[0] == pytest.approx(103.0 / (1 + 0.5 * 0.07 / 2), rel=1e-14)
    assert bb.accrued[0] == pytest.approx(1.5)


def test_stub_first_coupon_is_prorated_and_accrues_from_issue():
    b = Bond("S", date(2020, 3, 1), date(2025, 12, 15), 0.06, 2, D.THIRTY_360_US)
    cf = build_cashflows(b, date(2020, 4, 1), Calendar())
    assert cf.amounts[0] == pytest.approx(3.0 * 104 / 180)          # Mar-1 -> Jun-15, 30/360
    assert cf.accrued == pytest.approx(3.0 * 30 / 180)
    assert build_cashflows(b, date(2020, 3, 1), Calendar()).accrued == 0.0


def test_settlement_on_coupon_date_excludes_that_coupon():
    b = Bond("C", date(2020, 6, 15), date(2030, 6, 15), 0.05, 2, D.THIRTY_360_US)
    cf = build_cashflows(b, date(2026, 12, 15), Calendar())
    assert cf.prev_coupon == date(2026, 12, 15) and cf.accrued == 0.0 and cf.w == pytest.approx(1.0)


def test_eom_grid_for_feb29_maturity():
    b = Bond("E", date(2020, 1, 1), date(2028, 2, 29), 0.05, 2)
    g = b.grid()
    assert date(2027, 8, 31) in g and date(2027, 2, 28) in g and g[-1] == date(2028, 2, 29)
    assert all(g[i] < g[i + 1] for i in range(len(g) - 1))


def test_pay_dates_are_business_days_and_not_before_period_end_for_following():
    b = Bond("P", date(2020, 1, 1), date(2031, 3, 1), 0.05, 12, D.ACT_360, B.FOLLOWING)
    cf = build_cashflows(b, date(2026, 12, 7), Calendar())
    assert all(Calendar().is_business_day(d) for d in cf.pay_dates)
    assert all(p >= e for p, e in zip(cf.pay_dates, cf.accrual_end))


# ---------- parity with arbitrary precision reference ----------
def test_decimal_reference_parity_on_random_portfolio():
    rows = generate_term_sheets(400, seed=11)
    bonds = [b for b, _ in rows]
    ys = np.array([y for _, y in rows])
    bb = BondBatch(bonds, date(2026, 12, 7))
    got = bb.dirty_from_yield(ys)
    worst = 0.0
    for i, b in enumerate(bonds):
        ref = float(reference.dirty_from_yield(build_cashflows(b, date(2026, 12, 7), Calendar()), ys[i]))
        worst = max(worst, abs(got[i] - ref) / ref)
    assert worst < 1e-12


# ---------- risk ----------
def test_dv01_and_convexity_match_finite_differences():
    rows = generate_term_sheets(200, seed=5)
    bonds = [b for b, _ in rows]
    y = np.array([max(yy, 0.001) for _, yy in rows])
    bb = BondBatch(bonds, date(2026, 12, 7))
    h = 1e-5
    p_up, p_dn, p0 = bb.dirty_from_yield(y + h), bb.dirty_from_yield(y - h), bb.dirty_from_yield(y)
    r = bb.risk(y)
    assert np.allclose(-(p_up - p_dn) / (2 * h) / p0, r["modified"], rtol=1e-6)
    assert np.allclose((p_up + p_dn - 2 * p0) / h ** 2 / p0, r["convexity"], rtol=5e-5)
    assert np.all(r["convexity"] > 0) and np.all(r["modified"] > 0)
    assert np.allclose(r["dv01"], r["modified"] * r["dirty"] * 1e-4)


# ---------- invariants (property based) ----------
@settings(max_examples=60, deadline=None)
@given(cpn=st.floats(0, 0.15), y=st.floats(-0.02, 0.4), f=st.sampled_from([1, 2, 4, 12]),
       yrs=st.integers(3, 30), dc=st.sampled_from([d for d in D if d is not D.ACT_ACT_ISDA]),
       off=st.integers(0, 400))
def test_price_yield_roundtrip_and_monotonic(cpn, y, f, yrs, dc, off):
    issue = date(2020, 3, 17)
    mat = date(2020 + yrs, 11, 30)
    settle = date.fromordinal(max(issue.toordinal(), 0) + 400 + off)
    b = Bond("H", issue, mat, cpn, f, dc)
    bb = BondBatch([b], settle)
    p = bb.clean_from_yield(y)
    y2, ok = bb.yield_from_clean(p)
    assert ok[0] and abs(y2[0] - y) < 1e-9
    # strictly decreasing in yield
    assert bb.dirty_from_yield(y + 1e-4)[0] < bb.dirty_from_yield(y)[0]
    # accrued bounded by one coupon, clean <= dirty
    assert 0 <= bb.accrued[0] <= 100 * cpn / f * 1.01 + 1e-12


# ---------- determinism / numerical robustness ----------
def test_bitwise_deterministic_across_runs_and_orderings():
    rows = generate_term_sheets(300, seed=3)
    bonds = [b for b, _ in rows]
    y = np.array([v for _, v in rows])
    a = BondBatch(bonds, date(2026, 12, 7)).risk(y)["clean"]
    b = BondBatch(bonds, date(2026, 12, 7)).risk(y)["clean"]
    assert a.tobytes() == b.tobytes()
    perm = np.random.default_rng(0).permutation(len(bonds))
    c = BondBatch([bonds[i] for i in perm], date(2026, 12, 7)).risk(y[perm])["clean"]
    assert np.allclose(c, a[perm], rtol=1e-13)          # batch composition cannot change a price


def test_garbage_inputs_never_raise_or_corrupt_neighbours():
    rows = generate_term_sheets(4, seed=1)
    bb = BondBatch([b for b, _ in rows], date(2026, 12, 7))
    good = bb.clean_from_yield(np.full(4, 0.05))
    y = np.array([0.05, np.nan, np.inf, -5.0])
    out = bb.clean_from_yield(y)
    assert out[0] == good[0] and np.isnan(out[1])        # NaN stays local
    prices, ok = bb.yield_from_clean(np.array([good[0], np.nan, -10.0, 1e12]))
    assert ok[0] and not ok[1] and not ok[2] and not ok[3]


def test_extreme_yields_and_tiny_prices():
    b = Bond("X", date(2020, 1, 1), date(2056, 1, 1), 0.05, 12, D.ACT_360)
    bb = BondBatch([b], date(2026, 12, 7))
    for y in (-0.02, 0.0, 1.0, 10.0):
        p = bb.clean_from_yield(y)
        y2, ok = bb.yield_from_clean(p)
        assert ok[0] and y2[0] == pytest.approx(y, abs=1e-8)


@pytest.mark.parametrize("settle", [date(2019, 12, 31), date(2030, 6, 15), date(2031, 1, 1)])
def test_invalid_settlement_dates_rejected(settle):
    b = Bond("I", date(2020, 6, 15), date(2030, 6, 15), 0.05)
    with pytest.raises(ValueError):
        BondBatch([b], settle)


@pytest.mark.parametrize("kw", [dict(freq=3), dict(coupon=1.5), dict(coupon=-0.01), dict(redemption=0.0),
                                dict(daycount=D.ACT_ACT_ISDA)])
def test_invalid_term_sheets_rejected(kw):
    base = dict(bond_id="B", issue=date(2020, 1, 1), maturity=date(2030, 1, 1), coupon=0.05)
    base.update(kw)
    with pytest.raises(ValueError):
        Bond(**base)
    with pytest.raises(ValueError):
        Bond("B", date(2030, 1, 1), date(2020, 1, 1), 0.05)


def test_negative_yield_pricing_above_par_zero_coupon():
    b = Bond("N", date(2026, 1, 1), date(2031, 1, 1), 0.0, 1)
    bb = BondBatch([b], date(2026, 1, 1))
    assert bb.clean_from_yield(-0.01)[0] > 100.0
