"""Independent arbitrary-precision (Decimal, 60 digits) reference pricer used for parity tests."""
from __future__ import annotations

from decimal import Decimal, localcontext

from .bond import CashflowSet


def dirty_from_yield(cfs: CashflowSet, y: float, prec: int = 60) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = prec
        f, yd, w = Decimal(cfs.bond.freq), Decimal(y), Decimal(cfs.w)
        if cfs.n == 1:
            return Decimal(cfs.amounts[0]) / (1 + w * yd / f)
        base = 1 + yd / f
        total = Decimal(0)
        for k, a in enumerate(cfs.amounts):
            total += Decimal(a) * base ** (-(w + k))
        return +total
