from datetime import date
import pytest
from yubi_bonds.dates import (BusinessDayConvention as B, Calendar, DayCount as D, add_months,
                              day_count_days, days360, year_fraction)


def test_30_360_us_february_rules():
    # Excel DAYS360(,,FALSE) reference values
    assert days360(date(2020, 1, 31), date(2020, 3, 31), D.THIRTY_360_US) == 60
    assert days360(date(2021, 2, 28), date(2021, 3, 31), D.THIRTY_360_US) == 30   # Feb EOM start -> 30
    assert days360(date(2020, 2, 29), date(2021, 2, 28), D.THIRTY_360_US) == 360  # both Feb EOM
    assert days360(date(2020, 1, 30), date(2020, 3, 31), D.THIRTY_360_US) == 60


def test_30_360_variants_differ_where_expected():
    d1, d2 = date(2021, 2, 28), date(2021, 3, 31)
    assert days360(d1, d2, D.THIRTY_360_BOND) == 33   # no Feb rule
    assert days360(date(2021, 1, 30), date(2021, 3, 31), D.THIRTY_360_BOND) == 60
    assert days360(date(2021, 1, 29), date(2021, 3, 31), D.THIRTY_E_360) == 61   # E: 31->30 always


def test_actual_conventions():
    assert day_count_days(date(2024, 2, 28), date(2024, 3, 1), D.ACT_365F) == 2
    assert year_fraction(date(2023, 7, 1), date(2024, 7, 1), D.ACT_ACT_ISDA) == pytest.approx(
        184 / 365 + 182 / 366)
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), D.ACT_ACT_ISDA) == pytest.approx(1.0)
    assert year_fraction(date(2024, 1, 1), date(2024, 4, 1), D.ACT_360) == pytest.approx(91 / 360)


def test_add_months_eom_and_leap():
    assert add_months(date(2024, 2, 29), -6, eom=True) == date(2023, 8, 31)
    assert add_months(date(2024, 2, 29), -6, eom=False) == date(2023, 8, 29)
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2023, 1, 31), 1) == date(2023, 2, 28)
    assert add_months(date(2024, 3, 15), -15) == date(2022, 12, 15)


def test_business_day_conventions():
    cal = Calendar()                       # weekends only
    sat, sun = date(2026, 12, 5), date(2026, 12, 6)
    assert cal.adjust(sat, B.FOLLOWING) == date(2026, 12, 7)
    assert cal.adjust(sun, B.PRECEDING) == date(2026, 12, 4)
    month_end_sat = date(2026, 10, 31)     # Saturday
    assert cal.adjust(month_end_sat, B.FOLLOWING) == date(2026, 11, 2)
    assert cal.adjust(month_end_sat, B.MODIFIED_FOLLOWING) == date(2026, 10, 30)
    assert cal.adjust(sat, B.UNADJUSTED) == sat


def test_holidays_and_t_plus_n():
    cal = Calendar.with_holidays("X", [date(2026, 12, 25)])
    assert not cal.is_business_day(date(2026, 12, 25))
    assert cal.add_business_days(date(2026, 12, 24), 1) == date(2026, 12, 28)
