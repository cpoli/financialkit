"""Published reference values for the monte_carlo domain (ROADMAP B7).

The low-discrepancy points are from Glasserman, *Monte Carlo Methods in
Financial Engineering* (Springer, 2004), Sec. 5.2, and are exact. The
Greeks are Hull's running example in *Options, Futures, and Other
Derivatives* (10th ed., Pearson, 2018), Ch. 19: S = 49, K = 50, r = 5%,
sigma = 20%, T = 20 weeks. Simulated estimates must agree with Hull's
printed value within 4 standard errors plus half a unit in its last
digit, so a perturbed model fails. Hull's Example 15.6 is in
``test_basics.py``.
"""

import numpy as np

from financialkit.monte_carlo import european_option_mc, halton, likelihood_ratio_greeks, pathwise_greeks, van_der_corput

HULL = (49.0, 50.0, 20 / 52, 0.05, 0.20)


def test_van_der_corput_glasserman_table_5_1():
    """Glasserman (2004), Table 5.1: the base-2 radical inverse of k = 1, ..., 7 is
    1/2, 1/4, 3/4, 1/8, 5/8, 3/8, 7/8."""
    np.testing.assert_array_equal(van_der_corput(7), [1 / 2, 1 / 4, 3 / 4, 1 / 8, 5 / 8, 3 / 8, 7 / 8])


def test_halton_points_glasserman_section_5_2_2():
    """Glasserman (2004), Sec. 5.2.2: the Halton sequence pairs the base-2 and base-3 radical inverses,
    (0, 0), (1/2, 1/3), (1/4, 2/3), (3/4, 1/9), (1/8, 4/9), (5/8, 7/9)."""
    expected = [[0, 0], [1 / 2, 1 / 3], [1 / 4, 2 / 3], [3 / 4, 1 / 9], [1 / 8, 4 / 9], [5 / 8, 7 / 9]]
    np.testing.assert_allclose(halton(6, 2), expected, rtol=0, atol=1e-15)


def test_price_hull_chapter_19():
    """Hull, 10th ed., Ch. 19: the option is worth $240,000 on 100,000 shares, 2.40 a share."""
    res = european_option_mc(*HULL, n_paths=400_000, rng=0)
    assert abs(res.estimate - 2.40) < 4 * res.std_error + 5e-3


def test_pathwise_delta_and_vega_hull_chapter_19():
    """Hull, 10th ed., Ch. 19: delta 0.522 and vega 12.1."""
    g = pathwise_greeks(*HULL, n_paths=400_000, rng=1)
    assert abs(g.delta - 0.522) < 4 * g.delta_se + 5e-4
    assert abs(g.vega - 12.1) < 4 * g.vega_se + 0.05


def test_likelihood_ratio_gamma_hull_chapter_19():
    """Hull, 10th ed., Ch. 19: gamma 0.066."""
    g = likelihood_ratio_greeks(*HULL, n_paths=400_000, rng=2)
    assert abs(g.gamma - 0.066) < 4 * g.gamma_se + 5e-4
