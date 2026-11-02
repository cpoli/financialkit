"""Published reference values for the credit domain (ROADMAP B7).

The hazard-rate and credit-VaR numbers are from Hull, *Options, Futures,
and Other Derivatives* (10th ed., Pearson, 2018), the Basel IRB numbers
from Hull, *Risk Management and Financial Institutions* (5th ed., Wiley,
2018), and the Z-score constants from Altman, "Financial ratios,
discriminant analysis and the prediction of corporate bankruptcy", *J.
Finance* 23(4), 1968. Each tolerance is half a unit in the last printed
digit, so a perturbed model fails. Hull's Merton (Example 24.3) and CDS
(Sec. 25.2) examples and the CreditMetrics BBB bond are in
``test_structural.py``, ``test_cds.py`` and ``test_migration.py``.
"""

import numpy as np
import pytest

from financialkit.credit import (
    ALTMAN_COEFFICIENTS,
    altman_z_score,
    altman_zone,
    basel_correlation,
    basel_maturity_adjustment,
    hazard_from_spread,
    vasicek_quantile,
)


def test_hazard_from_spread_hull_section_24_3():
    """Hull, 10th ed., Sec. 24.3: a 240 bp spread with 40% recovery is an average hazard rate of 4%."""
    assert hazard_from_spread(0.024, 0.4) == pytest.approx(0.04, abs=5e-5)


def test_vasicek_credit_var_hull_section_24_8():
    """Hull, 10th ed., Sec. 24.8: PD 2%, copula correlation 0.1: the 99.9% worst-case default rate is 12.8%,
    so $100m of loans with 60% loss given default have a one-year 99.9% credit VaR of $7.7m."""
    wcdr = vasicek_quantile(0.999, 0.02, 0.1)
    assert wcdr == pytest.approx(0.128, abs=5e-4)
    assert 100.0 * wcdr * 0.6 == pytest.approx(7.7, abs=0.05)


def test_worst_case_default_rate_table_hull_rmfi():
    """Hull, RMFI, 5th ed., Basel II chapter, table of the 99.9% WCDR: with rho = 0.2 it is 2.8, 9.1, 14.6,
    18.9 and 22.6% for PD 0.1, 0.5, 1, 1.5 and 2%."""
    wcdr = vasicek_quantile(0.999, np.array([0.001, 0.005, 0.01, 0.015, 0.02]), 0.2)
    np.testing.assert_allclose(100 * wcdr, [2.8, 9.1, 14.6, 18.9, 22.6], rtol=0, atol=0.05)


def test_basel_irb_corporate_hull_rmfi():
    """Hull, RMFI, 5th ed., Basel II IRB example: a corporate loan with PD 0.1% and M = 2.5 has
    rho = 0.234, WCDR = 3.4% and maturity adjustment 1.59."""
    rho = basel_correlation(0.001)
    assert rho == pytest.approx(0.234, abs=5e-4)
    assert vasicek_quantile(0.999, 0.001, rho) == pytest.approx(0.034, abs=5e-4)
    assert basel_maturity_adjustment(0.001, 2.5) == pytest.approx(1.59, abs=5e-3)


def test_altman_z_score_constants_altman_1968():
    """Altman (1968): Z = 1.2 X1 + 1.4 X2 + 3.3 X3 + 0.6 X4 + 1.0 X5, distress below 1.81, safe above 2.99."""
    np.testing.assert_array_equal(ALTMAN_COEFFICIENTS, [1.2, 1.4, 3.3, 0.6, 1.0])
    # Ratios 0.1, 0.2, 0.3, 0.4 (equity over liabilities) and 0.5 on 100 of assets and 50 of liabilities.
    z = altman_z_score(10.0, 20.0, 30.0, 20.0, 50.0, 100.0, 50.0)
    assert z == pytest.approx(1.2 * 0.1 + 1.4 * 0.2 + 3.3 * 0.3 + 0.6 * 0.4 + 1.0 * 0.5, rel=1e-12)
    assert [altman_zone(x) for x in (1.80, 1.82, 2.98, 3.00)] == ["distress", "grey", "grey", "safe"]
