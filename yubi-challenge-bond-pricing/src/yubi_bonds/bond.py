"""Term-sheet model and cash-flow schedule generation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import List, Optional

from .dates import (BusinessDayConvention, Calendar, DayCount, add_months,
                    coupon_period_days, day_count_days, is_month_end)

FACE = 100.0


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issue: date
    maturity: date
    coupon: float            # annual rate as a decimal, 0.0575 = 5.75%
    freq: int = 2            # coupons per year: 1, 2, 4, 12
    daycount: DayCount = DayCount.THIRTY_360_US
    bdc: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    redemption: float = 100.0
    eom: Optional[bool] = None   # None => inferred from the maturity date

    def __post_init__(self):
        if self.freq not in (1, 2, 4, 12):
            raise ValueError(f"unsupported frequency {self.freq}")
        if self.maturity <= self.issue:
            raise ValueError("maturity must be after issue")
        if not (0.0 <= self.coupon < 1.0):
            raise ValueError("coupon must be in [0, 1)")
        if self.redemption <= 0:
            raise ValueError("redemption must be positive")
        if self.daycount is DayCount.ACT_ACT_ISDA:
            raise ValueError("use ACT/ACT (ICMA) for coupon bonds")

    @property
    def uses_eom(self) -> bool:
        return is_month_end(self.maturity) if self.eom is None else self.eom

    def grid(self) -> List[date]:
        """Regular coupon grid anchored on maturity (no iterative drift), ascending.
        First element is the notional start of the first period (<= issue)."""
        step = 12 // self.freq
        out, k = [self.maturity], 1
        while True:
            d = add_months(self.maturity, -k * step, eom=self.uses_eom)
            out.append(d)
            if d <= self.issue:
                break
            k += 1
        return out[::-1]


@dataclass(frozen=True)
class CashflowSet:
    """Remaining cash flows of a bond at a settlement date (per 100 face)."""
    bond: Bond
    settlement: date
    amounts: List[float]            # coupon (+ redemption on the last)
    accrual_end: List[date]         # unadjusted period ends
    pay_dates: List[date]           # business-day adjusted payment dates
    w: float                        # DSC/E: fraction of current period until next coupon
    accrued: float                  # accrued interest per 100 face
    prev_coupon: date
    next_coupon: date

    @property
    def n(self) -> int:
        return len(self.amounts)


def build_cashflows(bond: Bond, settlement: date, calendar: Calendar) -> CashflowSet:
    if settlement < bond.issue:
        raise ValueError("settlement before issue")
    if settlement >= bond.maturity:
        raise ValueError("settlement on/after maturity")
    g = bond.grid()
    dc, f = bond.daycount, bond.freq
    full = 100.0 * bond.coupon / f
    amounts, ends = [], []
    first_rem = None
    for i in range(1, len(g)):
        start, end = g[i - 1], g[i]
        if end <= settlement:
            continue
        if first_rem is None:
            first_rem = i
        e = coupon_period_days(dc, start, end, f)
        eff_start = max(start, bond.issue)
        frac = 1.0 if eff_start == start else day_count_days(eff_start, end, dc) / e
        amounts.append(full * frac)
        ends.append(end)
    amounts[-1] += bond.redemption
    prev, nxt = g[first_rem - 1], g[first_rem]
    e = coupon_period_days(dc, prev, nxt, f)
    a_days = day_count_days(max(prev, bond.issue), settlement, dc)
    if dc.is_30_360:
        dsc = e - day_count_days(prev, settlement, dc)
    else:
        dsc = (nxt - settlement).days
    accrued = full * a_days / e
    pays = [calendar.adjust(d, bond.bdc) for d in ends]
    return CashflowSet(bond, settlement, amounts, ends, pays, dsc / e, accrued, prev, nxt)
