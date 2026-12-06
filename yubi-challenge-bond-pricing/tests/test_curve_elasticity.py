from datetime import date
import numpy as np
import pytest

from yubi_bonds import Bond, BondBatch, ZeroCurve, DayCount as D, BusinessDayConvention as B
from yubi_bonds import fit_log_log, lerner_markup, quoted_spread
from yubi_bonds.data import generate_rfq, generate_term_sheets


def flat(r):
    return ZeroCurve(np.array([1.0, 5.0, 30.0]), np.full(3, r))


def test_curve_reproduces_knots_and_is_flat_for_flat_zero():
    c = ZeroCurve(np.array([1.0, 2.0, 5.0]), np.array([0.03, 0.035, 0.04]))
    assert c.df(np.array([1.0, 2.0, 5.0])) == pytest.approx(np.exp(-np.array([0.03, 0.07, 0.2])))
    t = np.linspace(0, 40, 101)
    assert np.allclose(flat(0.05).df(t), np.exp(-0.05 * t))
    assert np.all(np.diff(c.df(np.linspace(0, 10, 200))) < 0)         # DF strictly decreasing here


def test_curve_validation():
    with pytest.raises(ValueError):
        ZeroCurve(np.array([2.0, 1.0]), np.array([0.01, 0.02]))
    with pytest.raises(ValueError):
        ZeroCurve(np.array([1.0, 2.0]), np.array([0.01, np.nan]))


def test_curve_price_matches_manual_discounting():
    b = Bond("C", date(2020, 1, 15), date(2030, 1, 15), 0.05, 2, D.THIRTY_360_US, B.UNADJUSTED)
    bb = BondBatch([b], date(2026, 12, 7))
    manual = (bb.amt[0] * np.exp(-0.04 * bb.pay_t[0])).sum()
    assert bb.dirty_from_curve(flat(0.04))[0] == pytest.approx(manual, rel=1e-14)


def test_zspread_roundtrip_and_sign():
    rows = generate_term_sheets(300, seed=9)
    bb = BondBatch([b for b, _ in rows], date(2026, 12, 7))
    c = flat(0.045)
    target = bb.dirty_from_curve(c, 0.0123) - bb.accrued
    z, ok = bb.zspread_from_clean(c, target)
    assert ok.all() and np.allclose(z, 0.0123, atol=1e-10)
    cheap = bb.zspread_from_clean(c, bb.dirty_from_curve(c, 0.0) - bb.accrued - 2.0)[0]
    assert np.all(cheap > 0)                                         # lower price => wider spread


def test_elasticity_recovers_truth_and_is_scale_invariant():
    p, q = generate_rfq(5000, seed=1, true_elasticity=-2.3)
    f = fit_log_log(p, q)
    assert abs(f.elasticity + 2.3) < 3 * f.stderr and f.ci95[0] < -2.3 < f.ci95[1]
    f2 = fit_log_log(p * 7.0, q * 1000.0)
    assert f2.elasticity == pytest.approx(f.elasticity, abs=1e-9)


def test_elasticity_rejects_bad_data_and_filters_nonpositive():
    with pytest.raises(ValueError):
        fit_log_log([100.0] * 10, np.arange(1, 11.0))           # no price variation
    with pytest.raises(ValueError):
        fit_log_log([1, 2], [1, 2])
    p, q = generate_rfq(500, seed=2)
    q2 = q.copy(); q2[0] = -5.0; q2[1] = np.nan
    assert fit_log_log(p, q2).n == 498


def test_lerner_rule():
    assert lerner_markup(-4.0, cap=1.0) == pytest.approx(0.25)
    assert lerner_markup(-0.5) == 0.005                          # inelastic -> capped
    assert quoted_spread(100.0, -1.5) == pytest.approx(0.5)
