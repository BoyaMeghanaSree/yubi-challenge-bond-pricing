"""Calendar, business-day and day-count primitives (pure, deterministic)."""
from __future__ import annotations

import calendar as _cal
import enum
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import FrozenSet, Iterable


class DayCount(str, enum.Enum):
    THIRTY_360_US = "30U/360"      # Excel basis 0 (NASD, incl. February rules)
    THIRTY_360_BOND = "30/360BB"   # ISDA "Bond Basis"
    THIRTY_E_360 = "30E/360"       # Eurobond basis, Excel basis 4
    ACT_360 = "ACT/360"            # Excel basis 2
    ACT_365F = "ACT/365F"          # Excel basis 3
    ACT_ACT_ICMA = "ACT/ACT"       # Excel basis 1 (period based)
    ACT_ACT_ISDA = "ACT/ACT ISDA"  # calendar-year split (curve time only)

    @property
    def is_30_360(self) -> bool:
        return self in (DayCount.THIRTY_360_US, DayCount.THIRTY_360_BOND, DayCount.THIRTY_E_360)


class BusinessDayConvention(str, enum.Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


def month_end(y: int, m: int) -> int:
    return _cal.monthrange(y, m)[1]


def is_month_end(d: date) -> bool:
    return d.day == month_end(d.year, d.month)


def add_months(d: date, n: int, eom: bool = False) -> date:
    """Add n months, clamping the day. With eom=True a month-end stays month-end."""
    idx = d.year * 12 + (d.month - 1) + n
    y, m = divmod(idx, 12)
    m += 1
    last = month_end(y, m)
    day = last if (eom and is_month_end(d)) else min(d.day, last)
    return date(y, m, day)


@dataclass(frozen=True)
class Calendar:
    """Weekend (Sat/Sun) calendar plus an explicit holiday set."""
    name: str = "WEEKENDS"
    holidays: FrozenSet[date] = field(default_factory=frozenset)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        step = -1 if bdc is BusinessDayConvention.PRECEDING else 1
        x = d
        while not self.is_business_day(x):
            x += timedelta(days=step)
        if bdc is BusinessDayConvention.MODIFIED_FOLLOWING and x.month != d.month:
            x = d
            while not self.is_business_day(x):
                x -= timedelta(days=1)
        return x

    def add_business_days(self, d: date, n: int) -> date:
        step = 1 if n >= 0 else -1
        x, left = d, abs(n)
        while left:
            x += timedelta(days=step)
            if self.is_business_day(x):
                left -= 1
        return x

    @staticmethod
    def with_holidays(name: str, holidays: Iterable[date]) -> "Calendar":
        return Calendar(name, frozenset(holidays))


def days360(d1: date, d2: date, conv: DayCount) -> int:
    y1, m1, a = d1.year, d1.month, d1.day
    y2, m2, b = d2.year, d2.month, d2.day
    if conv is DayCount.THIRTY_360_US:
        if m1 == 2 and is_month_end(d1) and m2 == 2 and is_month_end(d2):
            b = 30
        if m1 == 2 and is_month_end(d1):
            a = 30
        if b == 31 and a >= 30:
            b = 30
        if a == 31:
            a = 30
    elif conv is DayCount.THIRTY_360_BOND:
        if a == 31:
            a = 30
        if b == 31 and a == 30:
            b = 30
    elif conv is DayCount.THIRTY_E_360:
        a = min(a, 30)
        b = min(b, 30)
    else:
        raise ValueError(f"{conv} is not a 30/360 convention")
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (b - a)


def day_count_days(d1: date, d2: date, dc: DayCount) -> int:
    return days360(d1, d2, dc) if dc.is_30_360 else (d2 - d1).days


def year_fraction(d1: date, d2: date, dc: DayCount) -> float:
    """Year fraction for curve time (ICMA is period based, so not supported here)."""
    if dc is DayCount.ACT_ACT_ICMA:
        raise ValueError("ACT/ACT ICMA is period based; use coupon_period_days")
    if dc.is_30_360 or dc is DayCount.ACT_360:
        return day_count_days(d1, d2, dc) / 360.0
    if dc is DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    if d2 < d1:
        return -year_fraction(d2, d1, dc)
    total, y = 0.0, d1.year
    while y <= d2.year:
        start = max(d1, date(y, 1, 1))
        end = min(d2, date(y + 1, 1, 1))
        if end > start:
            total += (end - start).days / (366 if _cal.isleap(y) else 365)
        y += 1
    return total


def coupon_period_days(dc: DayCount, prev: date, nxt: date, freq: int) -> float:
    """'E' in the standard price formula: coupon-period length in day-count units."""
    if dc is DayCount.ACT_ACT_ICMA:
        return float((nxt - prev).days)
    if dc is DayCount.ACT_365F:
        return 365.0 / freq
    if dc is DayCount.ACT_ACT_ISDA:
        raise ValueError("ACT/ACT ISDA unsupported for coupon bonds; use ACT/ACT (ICMA)")
    return 360.0 / freq
