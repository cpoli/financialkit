"""Published reference values for the fixed_income domain (ROADMAP B7).

The bond and duration numbers are from Fabozzi, *Bond Markets, Analysis,
and Strategies* (8th ed., Pearson, 2013), with semiannual coupons and
yields, and from Hull, *Options, Futures, and Other Derivatives* (10th
ed., Pearson, 2018). The prepayment numbers are Fabozzi's PSA examples.
The tolerance is half a unit in the last printed digit, so a perturbed
model fails. Hull's other bond, curve, swap and futures examples are in
``test_bonds.py``, ``test_curves.py``, ``test_duration.py``,
``test_swaps.py`` and ``test_futures.py``.
"""

import pytest

from financialkit.fixed_income import (
    bond_cash_flows,
    bond_price,
    macaulay_duration,
    modified_duration,
    psa_cpr,
    single_monthly_mortality,
    yield_to_maturity,
)


def test_bond_price_fabozzi_chapter_2():
    """Fabozzi, 8th ed., Ch. 2: a 20-year 10% semiannual bond yielding 11% is worth 919.77 per 1,000 face."""
    assert bond_price(1000.0, 0.10, 20.0, 0.11, compounding=2) == pytest.approx(919.77, abs=5e-3)


def test_zero_coupon_price_fabozzi_chapter_2():
    """Fabozzi, 8th ed., Ch. 2: a 15-year zero yielding 9.4% (semiannual) is worth 252.12 per 1,000 face."""
    assert bond_price(1000.0, 0.0, 15.0, 0.094, compounding=2) == pytest.approx(252.12, abs=5e-3)


@pytest.mark.parametrize(
    ("coupon", "maturity", "printed"),
    [(0.09, 5.0, 3.96), (0.09, 25.0, 9.88), (0.06, 5.0, 4.16), (0.06, 25.0, 10.62), (0.0, 5.0, 4.78), (0.0, 25.0, 23.92)],
)
def test_modified_duration_fabozzi_chapter_4(coupon, maturity, printed):
    """Fabozzi, 8th ed., Ch. 4, modified durations of six bonds at a 9% yield (semiannual)."""
    assert modified_duration(bond_cash_flows(100.0, coupon, maturity), 0.09, compounding=2) == pytest.approx(printed, abs=5e-3)


def test_semiannual_modified_duration_hull_section_4_8():
    """Hull, 10th ed., Sec. 4.8: the 3-year 10% bond priced 94.213 yields 12.3673% with semiannual
    compounding, and its modified duration is 2.653 / (1 + 0.123673 / 2) = 2.4985."""
    cf = bond_cash_flows(100.0, 0.10, 3.0)
    y = yield_to_maturity(94.213, cf, compounding=2)
    assert y == pytest.approx(0.123673, abs=5e-7)
    assert macaulay_duration(cf, y, compounding=2) == pytest.approx(2.653, abs=5e-4)
    assert modified_duration(cf, y, compounding=2) == pytest.approx(2.4985, abs=5e-5)


def test_psa_single_monthly_mortality_fabozzi():
    """Fabozzi, 8th ed., agency pass-through chapter: CPR 6% is SMM 0.005143; 100 PSA in month 5 is CPR 1% and SMM 0.000837;
    165 PSA in month 20 is CPR 6.6% and SMM 0.005674."""
    assert single_monthly_mortality(0.06) == pytest.approx(0.005143, abs=5e-7)
    assert psa_cpr(5) == pytest.approx(0.01, abs=1e-12)
    assert single_monthly_mortality(psa_cpr(5)) == pytest.approx(0.000837, abs=5e-7)
    assert psa_cpr(20, 165) == pytest.approx(0.066, abs=1e-12)
    assert single_monthly_mortality(psa_cpr(20, 165)) == pytest.approx(0.005674, abs=5e-7)
