"""Property tests: put-call parity and strike monotonicity for the Monte Carlo European pricer.

Merton (1973), "Theory of rational option pricing", Bell J. Econ. 4(1),
141-183: :math:`c - p = S e^{-qT} - K e^{-rT}` in any model. On common
random numbers the Monte Carlo pair satisfies it up to the sampling error
of the forward alone, :math:`e^{-rT}(\\bar S_T - F)`.
"""

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from financialkit.monte_carlo import european_option_mc
from financialkit.options import parity_residual

spots = st.floats(50.0, 150.0)
strikes = st.floats(50.0, 150.0)
maturities = st.floats(0.05, 2.0)
rates = st.floats(0.0, 0.10)
vols = st.floats(0.05, 0.6)
yields = st.floats(0.0, 0.06)
seeds = st.integers(0, 2**32 - 1)

N_PATHS = 20_000


@given(spots, strikes, maturities, rates, vols, yields, seeds)
def test_mc_put_call_parity_within_standard_errors(S, K, T, r, sigma, q, seed):
    z = np.random.default_rng(seed).standard_normal(N_PATHS)
    c = european_option_mc(S, K, T, r, sigma, q, "call", z=z)
    p = european_option_mc(S, K, T, r, sigma, q, "put", z=z)
    # the residual is the error of the discounted sample forward, whose standard error is this
    se = S * np.exp(-q * T) * np.sqrt(np.expm1(sigma**2 * T) / N_PATHS)
    assert abs(parity_residual(c.estimate, p.estimate, S, K, T, r, q)) < 4 * se


@given(spots, strikes, maturities, rates, vols, yields, seeds)
def test_mc_call_decreasing_and_convex_in_strike(S, K, T, r, sigma, q, seed):
    """On fixed paths the estimate is a mean of ``(S_T - K)^+``, so these hold exactly, not just in expectation."""
    z = np.random.default_rng(seed).standard_normal(N_PATHS)
    c = np.array([european_option_mc(S, k, T, r, sigma, q, z=z).estimate for k in K * np.array([0.9, 1.0, 1.1])])
    assert np.all(np.diff(c) <= 1e-12)
    assert c[0] - 2.0 * c[1] + c[2] >= -1e-9
