"""Published reference values for the interest_rate_models domain (ROADMAP B7).

The tree, swaption and convexity numbers are from Hull, *Options, Futures,
and Other Derivatives* (10th ed., Pearson, 2018), and the prepayment
constants from Richard and Roll, "Prepayments on fixed-rate
mortgage-backed securities", *J. Portfolio Management* 15(3), 1989. Each
tolerance is half a unit in the last printed digit, so a perturbed model
fails. The Hull tests here moved from ``test_callable_bonds.py``,
``test_bond_options.py`` and ``test_curve_fitted.py`` so that the domain's
published values sit in one file.
"""

import numpy as np
import pytest

from financialkit.fixed_income import ZeroCurve
from financialkit.interest_rate_models import (
    black_swaption_price,
    forward_swap_rate,
    futures_convexity_adjustment,
    hull_white_tree,
    richard_roll_cpr,
)

HULL_CURVE = ZeroCurve([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], [0.0343, 0.03824, 0.04183, 0.04512, 0.04812, 0.05086])


def test_hull_white_tree_rates_hull_section_32_7():
    """Hull, 10th ed., Sec. 32.7 (Figures 32.8-32.9).

    a = 0.1, sigma = 0.01, yearly steps: dR = 0.01732, j_max = 2, node A
    3.824%, nodes B-D 6.937/5.205/3.473%, E and I 9.716/2.788%, and Q at
    the second level.
    """
    tree = hull_white_tree(HULL_CURVE, 0.1, 0.01, 3.0, 3)
    assert tree.j_max == 2 and tree.dx == pytest.approx(0.01732, abs=5e-6)
    rates = tree.rates
    assert rates[0, 2] == pytest.approx(0.03824, abs=5e-6)
    assert rates[1, 1:4] == pytest.approx([0.03473, 0.05205, 0.06937], abs=5e-6)
    assert rates[2, [0, 4]] == pytest.approx([0.02788, 0.09716], abs=5e-6)
    assert np.isnan(rates[0, 0]) and np.isnan(rates[1, 4])
    assert tree.arrow_debreu[1, 1:4] == pytest.approx([0.1604, 0.6417, 0.1604], abs=5e-5)


def test_hull_white_tree_probabilities_hull_section_32_7():
    """Hull, 10th ed., Sec. 32.7 (Figure 32.8): (p_u, p_m, p_d) is 0.1667/0.6667/0.1667 at C (j = 0),
    0.1217/0.6567/0.2217 at B (j = 1) and 0.2217/0.6567/0.1217 at D (j = -1). At the edge nodes, where
    branching turns inward, it is 0.8867/0.0267/0.0867 at E (j = 2) and 0.0867/0.0267/0.8867 at I (j = -2).

    Row k is node j = k - 2 and lists its branches from the lowest target node to the highest.
    """
    p = hull_white_tree(HULL_CURVE, 0.1, 0.01, 3.0, 3).probabilities
    assert p[2] == pytest.approx([0.1667, 0.6667, 0.1667], abs=5e-5)
    assert p[3] == pytest.approx([0.2217, 0.6567, 0.1217], abs=5e-5)  # B
    assert p[1] == pytest.approx([0.1217, 0.6567, 0.2217], abs=5e-5)  # D
    assert p[4] == pytest.approx([0.0867, 0.0267, 0.8867], abs=5e-5)  # E: down two, down one, stay
    assert p[0] == pytest.approx([0.8867, 0.0267, 0.0867], abs=5e-5)  # I: stay, up one, up two


def test_black_swaption_hull_example_29_5():
    """Hull, 10th ed., Example 29.5: 5 x 3 payer at 6.2%, flat 6% curve, 20% vol, principal 100: the forward
    swap rate is 6.0909% (semiannual) and the swaption is worth 2.07."""
    assert forward_swap_rate(0.06, 5.0, 3.0) == pytest.approx(0.060909, abs=5e-7)
    assert black_swaption_price(0.06, 5.0, 3.0, 0.062, 0.2, 2, notional=100.0) == pytest.approx(2.07, abs=5e-3)


def test_futures_convexity_hull_example_6_4():
    """Hull, 10th ed., Example 6.4: sigma = 0.012, t1 = 8, t2 = 8.25 gives 0.475%, so a futures rate of 6.038%
    (continuous, actual/365) is a forward rate of 5.563%."""
    adjustment = futures_convexity_adjustment(8.0, 8.25, 0.012)
    assert adjustment == pytest.approx(0.00475, abs=5e-6)
    assert 0.06038 - adjustment == pytest.approx(0.05563, abs=5e-6)
    assert futures_convexity_adjustment(8.0, 8.25, 0.012, a=1e-8) == pytest.approx(adjustment, rel=1e-6)
    assert futures_convexity_adjustment(8.0, 8.25, 0.012, a=0.05) < adjustment


def test_richard_roll_prepayment_constants():
    """Richard and Roll (1989): CPR = [0.28 + 0.14 arctan(-8.57 + 430 (WAC - R))] min(1, t / 30) s_m (0.3 + 0.7 B / B0),
    with seasonality s_m 0.94 in January and 1.23 in November."""
    seasoned = float(richard_roll_cpr(0.08, 0.06, 60, 1))
    assert seasoned == pytest.approx(0.94 * (0.28 + 0.14 * np.arctan(-8.57 + 430 * 0.02)), rel=1e-12)
    assert float(richard_roll_cpr(0.08, 0.06, 15, 1)) == pytest.approx(0.5 * seasoned, rel=1e-12)
    assert float(richard_roll_cpr(0.08, 0.06, 60, 1, pool_factor=0.5)) == pytest.approx(0.65 * seasoned, rel=1e-12)
    assert float(richard_roll_cpr(0.08, 0.06, 60, 11)) == pytest.approx(1.23 / 0.94 * seasoned, rel=1e-12)
    # With no refinancing incentive (WAC = R) only turnover is left: 0.28 + 0.14 arctan(-8.57) = 0.0764.
    assert float(richard_roll_cpr(0.07, 0.07, 30, 1)) / 0.94 == pytest.approx(0.0764, abs=5e-5)
