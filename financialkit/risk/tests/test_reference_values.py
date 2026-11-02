"""Published reference values for the risk domain (ROADMAP B7).

Sources: Hull, *Options, Futures, and Other Derivatives* (10th ed.,
Pearson, 2018); McNeil, Frey and Embrechts, *Quantitative Risk
Management* (Princeton, 2005), after Demarta and McNeil (2005); Kupiec
(1995) as tabulated in Jorion, *Value at Risk* (3rd ed., McGraw-Hill,
2007); and the Basel Committee's 1996 backtesting framework. Each
tolerance is half a unit in the last printed digit, so a perturbed model
fails. The Hull VaR example and the Kupiec region moved here from
``test_var.py`` and ``test_backtesting.py``; Hull's two-asset example
and the Basel zones remain there.
"""

import numpy as np
import pytest

from financialkit.constants import DEFAULT_RTOL
from financialkit.risk import basel_traffic_light, kupiec_test, parametric_es, parametric_var, t_tail_dependence


def hits(x, n):
    h = np.zeros(n, dtype=bool)
    h[np.linspace(0, n - 1, x).astype(int)] = True
    return h


def test_parametric_var_hull_microsoft():
    """Hull, 10th ed., Ch. 22: $10m at 2% daily vol, ten-day 99% VaR of $1.47m (= sqrt(10) x one-day)."""
    one_day = parametric_var(0.0, 200_000.0, 0.99)
    assert one_day == pytest.approx(465_300, rel=1e-4)
    assert parametric_var(0.0, 200_000.0, 0.99, horizon=10) == pytest.approx(np.sqrt(10) * one_day, rel=DEFAULT_RTOL)
    assert parametric_var(0.0, 200_000.0, 0.99, horizon=10) == pytest.approx(1.47e6, abs=5e3)


def test_expected_shortfall_matches_var_hull_chapter_22():
    """Hull, 10th ed., Ch. 22 (FRTB): for a normal loss the 97.5% ES is 2.338 sigma, close to the 99% VaR of
    2.326 sigma; the 99% ES is 2.665 sigma."""
    assert parametric_es(0.0, 1.0, 0.975) == pytest.approx(2.338, abs=5e-4)
    assert parametric_var(0.0, 1.0, 0.99) == pytest.approx(2.326, abs=5e-4)
    assert parametric_es(0.0, 1.0, 0.99) == pytest.approx(2.665, abs=5e-4)


def test_t_copula_tail_dependence_table():
    """McNeil, Frey and Embrechts (2005), table of t-copula tail dependence (Demarta and McNeil 2005, Table 1):
    rows nu = 2, 4, 10; columns rho = -0.5, 0, 0.5, 0.9."""
    rho = np.array([-0.5, 0.0, 0.5, 0.9])
    table = {2: [0.06, 0.18, 0.39, 0.72], 4: [0.01, 0.08, 0.25, 0.63], 10: [0.00, 0.01, 0.08, 0.46]}
    for nu, printed in table.items():
        np.testing.assert_allclose(t_tail_dependence(rho, nu), printed, rtol=0, atol=5e-3)


@pytest.mark.parametrize(("n_obs", "region"), [(510, (2, 10)), (1000, (5, 16))])
def test_kupiec_non_rejection_region(n_obs, region):
    """Kupiec (1995), Table 3 (as reproduced in Jorion, *Value at Risk*, 3rd ed., Table 6-2): 99% VaR at the 5%
    level accepts 1 < N < 11 exceptions in 510 days and 4 < N < 17 in 1000."""
    accept = [x for x in range(30) if not kupiec_test(hits(x, n_obs)).reject()]
    assert (accept[0], accept[-1]) == region


def test_basel_traffic_light_cumulative_probabilities():
    """Basel Committee (1996), Table 1: with 250 days at 99%, the cumulative probabilities of 4 to 9 exceptions
    are 89.22, 95.88, 98.63, 99.60, 99.89 and 99.97%."""
    printed = [89.22, 95.88, 98.63, 99.60, 99.89, 99.97]
    computed = [100 * basel_traffic_light(k).cumulative_probability for k in range(4, 10)]
    np.testing.assert_allclose(computed, printed, rtol=0, atol=5e-3)
