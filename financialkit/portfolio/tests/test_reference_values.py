"""Published reference values for the portfolio domain (ROADMAP B7).

The mean-variance numbers are Bodie, Kane and Marcus's two-fund example
in *Investments* (10th ed., McGraw-Hill, 2014), Ch. 7: a bond fund D
with E[r] = 8%, sigma = 12%, a stock fund E with E[r] = 13%,
sigma = 20%, correlation 0.3 and r_f = 5%. The Kelly numbers are from
Thorp, "The Kelly criterion in blackjack, sports betting and the stock
market" (1997; in *Handbook of Asset and Liability Management*, 2008).
Each tolerance is half a unit in the last printed digit, so a perturbed
model fails. He and Litterman's (1999) tables are in ``test_bayesian.py``.
"""

import numpy as np
import pytest

from financialkit.portfolio import kelly_fraction, kelly_growth_rate, min_variance_portfolio, tangency_portfolio, two_fund_allocation

BKM_MU = np.array([0.08, 0.13])
BKM_COV = np.array([[0.12**2, 0.3 * 0.12 * 0.20], [0.3 * 0.12 * 0.20, 0.20**2]])


def test_optimal_risky_portfolio_bkm_chapter_7():
    """Bodie, Kane and Marcus, 10th ed., Sec. 7.3: the tangency portfolio holds 40% D and 60% E, with
    E[r_P] = 11%, sigma_P = 14.2% and a Sharpe ratio of 0.42."""
    p = tangency_portfolio(BKM_MU, BKM_COV, rf=0.05)
    np.testing.assert_allclose(p.weights, [0.40, 0.60], rtol=0, atol=5e-3)
    assert p.expected_return == pytest.approx(0.11, abs=5e-4)
    assert p.volatility == pytest.approx(0.142, abs=5e-4)
    assert (p.expected_return - 0.05) / p.volatility == pytest.approx(0.42, abs=5e-3)


def test_minimum_variance_portfolio_bkm_chapter_7():
    """Bodie, Kane and Marcus, 10th ed., Sec. 7.2: the minimum-variance portfolio holds 82% D and 18% E,
    with E[r] = 8.9% and sigma = 11.45%."""
    p = min_variance_portfolio(BKM_COV, BKM_MU)
    np.testing.assert_allclose(p.weights, [0.82, 0.18], rtol=0, atol=5e-3)
    assert p.expected_return == pytest.approx(0.089, abs=5e-4)
    assert p.volatility == pytest.approx(0.1145, abs=5e-5)


def test_complete_portfolio_bkm_chapter_7():
    """Bodie, Kane and Marcus, 10th ed., Sec. 7.3: with A = 4 the investor holds y* = 74.39% in the risky
    portfolio, 29.76% in D and 44.63% in E."""
    p = two_fund_allocation(BKM_MU, BKM_COV, 0.05, 4.0)
    assert p.weights.sum() == pytest.approx(0.7439, abs=5e-4)
    np.testing.assert_allclose(p.weights, [0.2976, 0.4463], rtol=0, atol=5e-4)


def test_kelly_fraction_thorp():
    """Thorp (1997), Sec. 2: an even-money bet won with p = 0.53 has Kelly fraction f* = 0.06 and
    growth rate G(f*) = 0.0018 per bet."""
    f = kelly_fraction(0.53)
    assert f == pytest.approx(0.06, abs=5e-3)
    assert kelly_growth_rate(f, 0.53) == pytest.approx(0.0018, abs=5e-5)


def test_kelly_growth_is_maximal_at_the_kelly_fraction_thorp():
    """Thorp (1997), Sec. 2: G(f) = p ln(1 + f) + q ln(1 - f) peaks at f* = p - q and is zero again near
    2 f* (here f ~ 0.12)."""
    f = np.linspace(0.0, 0.2, 2001)
    g = kelly_growth_rate(f, 0.53)
    assert f[np.argmax(g)] == pytest.approx(0.06, abs=1e-4)
    assert f[1:][np.argmin(np.abs(g[1:]))] == pytest.approx(0.12, abs=5e-3)
