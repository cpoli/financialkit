"""Published reference values for the stochastic_volatility domain (ROADMAP B7).

Fang and Oosterlee, "A novel pricing method for European options based on
Fourier-cosine series expansions", *SIAM J. Sci. Comput.* 31(2), 2008,
print reference prices to nine decimals; Lewis, *Option Valuation under
Stochastic Volatility* (Finance Press, 2000), gives a Heston benchmark to
fifteen. The Fourier pricers are accurate to about 1e-10 here, so the
tolerance is half a unit in the last printed digit of Fang-Oosterlee and
1e-9 for Lewis, and a perturbed model fails. Fang-Oosterlee's T = 1 Heston
and variance-gamma cases and Kou's (2002) value are in ``test_fourier.py``
and ``test_jumps.py``.
"""

import numpy as np
import pytest

from financialkit.stochastic_volatility import (
    BlackScholesModel,
    HestonModel,
    cos_price,
    heston_price,
    lewis_price,
)

HALF_ULP_9DP = 5e-10

LEWIS_HESTON = HestonModel(v0=0.04, kappa=4.0, theta=0.25, xi=1.0, rho=-0.5)
LEWIS_STRIKES = [80.0, 90.0, 100.0, 110.0, 120.0]
LEWIS_CALLS = [26.774758743998854, 20.933349000596710, 16.070154917028834, 12.132211516709845, 9.024913483457836]


def test_cos_black_scholes_fang_oosterlee_section_5_1():
    """Fang and Oosterlee (2008), Sec. 5.1: S = 100, T = 0.1, r = 0.1, sigma = 0.25 gives calls
    20.799226309, 3.659968453 and 0.044577814 at K = 80, 100, 120."""
    calls = np.asarray(cos_price(BlackScholesModel(0.25), 100.0, [80.0, 100.0, 120.0], 0.1, 0.1))
    np.testing.assert_allclose(calls, [20.799226309, 3.659968453, 0.044577814], rtol=0, atol=HALF_ULP_9DP)


def test_heston_ten_year_fang_oosterlee_section_5_2():
    """Fang and Oosterlee (2008), Sec. 5.2: the Heston test case at T = 10 has reference price 22.318945791."""
    m = HestonModel(v0=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711)
    assert lewis_price(m, 100.0, 100.0, 10.0, 0.0) == pytest.approx(22.318945791, abs=HALF_ULP_9DP)
    assert cos_price(m, 100.0, 100.0, 10.0, 0.0) == pytest.approx(22.318945791, abs=HALF_ULP_9DP)


@pytest.mark.parametrize("pricer", [lewis_price, heston_price, cos_price], ids=lambda f: f.__name__)
def test_heston_lewis_benchmark(pricer):
    """Lewis (2000), Heston benchmark: S = 100, T = 1, r = 1%, q = 2%, v0 = 0.04, kappa = 4,
    theta = 0.25, xi = 1, rho = -0.5, calls at K = 80, ..., 120."""
    calls = np.asarray(pricer(LEWIS_HESTON, 100.0, LEWIS_STRIKES, 1.0, 0.01, 0.02))
    np.testing.assert_allclose(calls, LEWIS_CALLS, rtol=0, atol=1e-9)
