"""Published reference values for the time_value domain (ROADMAP B7).

Every number below is from Brealey, Myers and Allen, *Principles of
Corporate Finance* (13th ed., McGraw-Hill, 2020), Ch. 2 and 5. Each
tolerance is half a unit in the last printed digit, so a perturbed model
fails. Hull's compounding and day-count examples, the ISDA day-count
examples and Brealey-Myers' office-building present value are in
``test_compounding.py``, ``test_day_counts.py``, ``test_schedules.py``
and ``test_present_value.py``.
"""

import numpy as np
import pytest

from financialkit.time_value import annuity_present_value, effective_annual_rate, irr, irr_all, perpetuity_present_value


def test_annuity_kangaroo_autos_brealey_myers_section_2_3():
    """Brealey, Myers and Allen, 13th ed., Sec. 2.3, Kangaroo Autos: three annual instalments of $4,000 at 10%
    are worth $9,947.41 today."""
    assert annuity_present_value(4000.0, 0.10, 3) == pytest.approx(9947.41, abs=5e-3)


def test_growing_perpetuity_brealey_myers_section_2_3():
    """Brealey, Myers and Allen, 13th ed., Sec. 2.3: $100,000 a year at 10% endows $1,000,000; growing at 4%
    it needs $1,666,667."""
    assert perpetuity_present_value(100_000.0, 0.10) == pytest.approx(1_000_000.0, abs=0.5)
    assert perpetuity_present_value(100_000.0, 0.10, growth=0.04) == pytest.approx(1_666_667.0, abs=0.5)


def test_effective_annual_rate_brealey_myers_section_2_5():
    """Brealey, Myers and Allen, 13th ed., Sec. 2.5: 6% a year compounded monthly is 6.17% a year."""
    assert effective_annual_rate(0.06, 12) == pytest.approx(0.0617, abs=5e-5)


def test_irr_brealey_myers_section_5_3():
    """Brealey, Myers and Allen, 13th ed., Sec. 5.3: C0 = -4,000, C1 = +2,000, C2 = +4,000 has an IRR of 28.08%."""
    assert irr([-4000.0, 2000.0, 4000.0]) == pytest.approx(0.2808, abs=5e-5)


def test_multiple_irrs_brealey_myers_section_5_3():
    """Brealey, Myers and Allen, 13th ed., Sec. 5.3, pitfall 2: C0 = -1,600, C1 = +10,000, C2 = -10,000 has two
    IRRs, 25% and 400%."""
    np.testing.assert_allclose(irr_all([-1600.0, 10_000.0, -10_000.0]), [0.25, 4.00], rtol=0, atol=5e-5)
