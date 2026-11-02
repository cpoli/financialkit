"""Published reference values for the asset_pricing domain (ROADMAP B7).

Sources: Brealey, Myers and Allen, *Principles of Corporate Finance* (13th
ed., McGraw-Hill, 2020); Cochrane, *Asset Pricing* (rev. ed., Princeton,
2005); Mehra and Prescott, "The equity premium: a puzzle", *J. Monetary
Econ.* 15, 1985; and Campbell and Cochrane, "By force of habit", *J.
Political Econ.* 107(2), 1999. Each tolerance is half a unit in the last
printed digit, so a perturbed model fails. The Mehra-Prescott and
Campbell-Cochrane calibrations moved here from ``test_consumption.py``.
"""

import numpy as np
import pytest

from financialkit.asset_pricing import CampbellCochrane, MehraPrescott, implied_risk_aversion, levered_cost_of_equity, wacc


def test_wacc_sangria_brealey_myers_chapter_19():
    """Brealey, Myers and Allen, 13th ed., Sec. 19.1, Sangria Corporation: r_D = 6%, r_E = 12.4%, D / V = 0.4,
    T_c = 35% gives an after-tax WACC of 9.0%."""
    assert wacc(0.124, 0.06, 0.4, tax_rate=0.35) == pytest.approx(0.090, abs=5e-4)


def test_mm_proposition_ii_macbeth_brealey_myers_chapter_17():
    """Brealey, Myers and Allen, 13th ed., Ch. 17, Macbeth Spot Removers: r_A = 15%, r_D = 10%, D / E = 1
    gives r_E = 20% (MM proposition II)."""
    assert levered_cost_of_equity(0.15, 0.10, 1.0) == pytest.approx(0.20, abs=5e-3)


def test_equity_premium_risk_aversion_cochrane():
    """Cochrane (2005), Sec. 1.4: a Sharpe ratio of 0.5 (8% premium, 16% volatility) with 1% consumption
    volatility needs a risk aversion of 50."""
    assert implied_risk_aversion(0.08, 0.16, 0.01) == pytest.approx(50.0, abs=0.5)


def test_mehra_prescott_calibration():
    """Mehra and Prescott (1985, Sec. 3): mean growth 1.018, std 0.036, autocorrelation -0.14."""
    mp = MehraPrescott(0.99, 2.0)
    G = mp.growth
    assert mp.stationary @ G == pytest.approx(1.018)
    assert np.sqrt(mp.stationary @ (G - 1.018) ** 2) == pytest.approx(0.036)
    assert mp.growth_autocorr == pytest.approx(-0.14)


def test_campbell_cochrane_calibration():
    """S-bar = 0.057 and S_max = 0.094 (Campbell and Cochrane 1999, Table 1)."""
    cc = CampbellCochrane()
    assert cc.S_bar == pytest.approx(0.057, abs=5e-4)
    assert np.exp(cc.s_max) == pytest.approx(0.094, abs=5e-4)
    assert cc.sensitivity(cc.s_max + 0.1) == 0.0
