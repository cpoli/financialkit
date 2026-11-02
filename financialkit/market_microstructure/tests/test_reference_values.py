"""Published reference values for the market_microstructure domain (ROADMAP B7).

The microstructure papers print few numbers, so most tests here pin each
original paper's closed-form result at a parameter set where it can be
evaluated by hand. Avellaneda and Stoikov (2008) do print their spreads.
Each tolerance is half a unit in the last printed digit, or the
discretisation error stated beside it, so a perturbed model fails.
Avellaneda and Stoikov's Table 1 risk comparison and Lee and Ready's
Table 2 are in ``test_dealers.py`` and ``test_spreads.py``.
"""

import numpy as np
import pytest

from financialkit.market_microstructure import (
    avellaneda_stoikov_spread,
    bertsimas_lo,
    glosten_milgrom_quotes,
    kyle_equilibrium,
    obizhaeva_wang,
)


@pytest.mark.parametrize(("gamma", "printed"), [(0.01, 1.33), (0.1, 1.29), (0.5, 1.15)])
def test_avellaneda_stoikov_spreads_tables_1_to_3(gamma, printed):
    """Avellaneda and Stoikov, "High-frequency trading in a limit order book", *Quant. Finance* 8(3), 2008,
    Tables 1-3 (sigma = 2, k = 1.5): average spreads 1.33, 1.29 and 1.15 for gamma = 0.01, 0.1 and 0.5,
    the (2 / gamma) ln(1 + gamma / k) part of eq. (29)-(30)."""
    assert float(avellaneda_stoikov_spread(gamma, 2.0, 0.0, 1.5)) == pytest.approx(printed, abs=5e-3)


def test_kyle_equilibrium_theorem_1():
    """Kyle, "Continuous auctions and insider trading", *Econometrica* 53(6), 1985, Theorem 1: lambda =
    sigma_v / (2 sigma_u), beta = sigma_u / sigma_v, half the prior variance is revealed, and the insider
    expects sigma_v sigma_u / 2. With sigma_v = 2, sigma_u = 4: 0.25, 2, 2 and 4."""
    k = kyle_equilibrium(2.0, 4.0)
    assert (k.lam, k.beta, k.posterior_variance, k.insider_profit) == pytest.approx((0.25, 2.0, 2.0, 4.0), rel=1e-12)


def test_glosten_milgrom_quotes():
    """Glosten and Milgrom, *J. Financial Econ.* 14, 1985: the ask is E[V | buy] and the bid E[V | sell].
    With V in {0, 1}, prior 1/2 and 30% informed traders, P(buy | V = 1) = 0.65, so ask = 0.65 and bid = 0.35."""
    bid, ask = glosten_milgrom_quotes(0.5, 0.3, 0.0, 1.0)
    assert (float(bid), float(ask)) == pytest.approx((0.35, 0.65), rel=1e-12)


def test_bertsimas_lo_naive_strategy_proposition():
    """Bertsimas and Lo, "Optimal control of execution costs", *J. Financial Markets* 1, 1998, Sec. 2: with
    linear permanent impact and no information, the best execution of 100,000 shares over 20 periods is
    5,000 shares a period."""
    res = bertsimas_lo(1e5, 20, 5e-5)
    np.testing.assert_allclose(res.trades, 5000.0, rtol=1e-12)


def test_obizhaeva_wang_proposition():
    """Obizhaeva and Wang, "Optimal trading strategy and supply/demand dynamics", *J. Financial Markets* 16,
    2013: the risk-neutral optimum trades blocks of X / (rho T + 2) at both ends and the rest at the constant
    rate rho X / (rho T + 2); with X = T = 1 and rho = 2, blocks of 0.25 and rate 0.5."""
    n = 1000
    res = obizhaeva_wang(1.0, 1.0, n, 1.0, 2.0)
    assert res.trades[0] == pytest.approx(0.25, abs=1e-3)  # first-order discretisation error 1 / (2 n)
    assert res.trades[-1] == pytest.approx(0.25, abs=1e-3)
    np.testing.assert_allclose(res.trades[1:-1] * n, 0.5, rtol=0, atol=1e-3)
