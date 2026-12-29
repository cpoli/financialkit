"""Property tests: put-call parity and the early-exercise premium on every finite-difference pricer.

Merton (1973), "Theory of rational option pricing", Bell J. Econ. 4(1),
141-183: European calls and puts satisfy :math:`c - p = S e^{-qT} - K e^{-rT}`
in any model, and an American option is worth at least its European twin.
"""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from financialkit.options import parity_residual
from financialkit.pde_methods import CrankNicolson, ExplicitScheme, HestonADI, ImplicitScheme, ThetaScheme, heat_equation_price, log_explicit_price

spots = st.floats(50.0, 150.0)
strikes = st.floats(50.0, 150.0)
maturities = st.floats(0.05, 2.0)
rates = st.floats(0.0, 0.10)
vols = st.floats(0.05, 0.6)
yields = st.floats(0.0, 0.06)
option_types = st.sampled_from(["call", "put"])


def _explicit(T, sigma):
    """An explicit scheme with a time step inside its stability limit, about 1/(sigma^2 (M-1)^2)."""
    return ExplicitScheme(40, int(np.ceil(1.5 * T * sigma**2 * 39**2)) + 20)


SCHEMES = {
    "explicit": _explicit,
    "implicit": lambda T, sigma: ImplicitScheme(100, 100),
    "crank_nicolson": lambda T, sigma: CrankNicolson(100, 100),
    "rannacher_tavella_randall": lambda T, sigma: ThetaScheme(100, 100, rannacher_steps=2, grid="tavella_randall"),
}


def _parity_tolerance(S, K, T, r, q, n_time):
    """Time-stepping error on the linear payoff ``S - K``.

    Central differences are exact on a linear function and the boundaries
    carry the exact forward, so only the decay of ``K e^{-rT}`` and
    ``S e^{-qT}`` is approximated: backward or forward Euler misses it by
    about ``(r^2 K + q^2 S) T^2 / (2N)``, the theta-method by less. Twice
    that, plus a 1e-6 floor for the spline read-off at the spot.
    """
    return (r * r * K + q * q * S) * T * T / n_time + 1e-6 * (S + K)


@settings(max_examples=25)
@given(st.sampled_from(sorted(SCHEMES)), spots, strikes, maturities, rates, vols, yields)
def test_theta_scheme_put_call_parity(name, S, K, T, r, sigma, q):
    scheme = SCHEMES[name](T, sigma)
    c = scheme.price(S, K, T, r, sigma, q, "call")
    p = scheme.price(S, K, T, r, sigma, q, "put")
    if c.stability is not None:
        assert c.stability.stable
    assert abs(parity_residual(c.price, p.price, S, K, T, r, q)) < _parity_tolerance(S, K, T, r, q, scheme.n_time)


@settings(max_examples=25)
@given(spots, strikes, maturities, rates, vols, yields)
def test_heat_equation_put_call_parity(S, K, T, r, sigma, q):
    c = heat_equation_price(S, K, T, r, sigma, q, "call")
    p = heat_equation_price(S, K, T, r, sigma, q, "put")
    # V = K e^{alpha x + beta tau} u is not linear in x, so the grid also misses
    # the forward by O((alpha dx)^2): measured below (S + K)(alpha dx)^2 / 25
    alpha_dx = c.alpha * (c.x[1] - c.x[0])
    tol = _parity_tolerance(S, K, T, r, q, 100) + 0.25 * (S + K) * alpha_dx**2
    assert abs(parity_residual(c.price, p.price, S, K, T, r, q)) < tol


@settings(max_examples=25)
@given(spots, strikes, maturities, rates, vols, yields)
def test_log_explicit_put_call_parity(S, K, T, r, sigma, q):
    """The tree matches the drift and variance of log S, not the forward, and discounts by 1/(1 + r dt).

    One step then misses ``e^{(r-q) dt}`` by ``dt^2 (sigma^4/8 - b sigma^2/2 + b^2/2)``
    with ``b = r - q``, and ``e^{-r dt}`` by ``r^2 dt^2 / 2``; over ``N`` steps
    the residual is below ``T^2/N [r^2 (S + K) + S (sigma^4/8 + |b| sigma^2/2 + b^2/2)]``
    (measured ratio at most 0.995). Twice that bound.
    """
    n, b = 200, r - q
    c = log_explicit_price(S, K, T, r, sigma, q, "call", n_time=n).price
    p = log_explicit_price(S, K, T, r, sigma, q, "put", n_time=n).price
    tol = 2.0 * T * T / n * (r * r * (S + K) + S * (sigma**4 / 8 + abs(b) * sigma**2 / 2 + b * b / 2)) + 1e-9 * (S + K)
    assert abs(parity_residual(c, p, S, K, T, r, q)) < tol


@settings(max_examples=25)
@given(spots, strikes, maturities, rates, yields, st.floats(0.01, 0.16), st.floats(0.5, 3.0), st.floats(0.01, 0.16), st.floats(0.1, 0.8), st.floats(-0.9, 0.9))
def test_heston_adi_put_call_parity(S, K, T, r, q, v0, kappa, theta, xi, rho):
    """Parity is model-free, so it holds under stochastic volatility too."""
    pde = HestonADI()
    c = pde.price(S, K, T, r, v0, kappa, theta, xi, rho, q, "call").price
    p = pde.price(S, K, T, r, v0, kappa, theta, xi, rho, q, "put").price
    assert abs(parity_residual(c, p, S, K, T, r, q)) < _parity_tolerance(S, K, T, r, q, 20)


@settings(max_examples=25)
@given(st.sampled_from(["psor", "brennan_schwartz", "penalty"]), spots, strikes, maturities, rates, vols, yields, option_types)
def test_theta_scheme_american_at_least_european(american_method, S, K, T, r, sigma, q, option_type):
    scheme = ThetaScheme(100, 100, american_method=american_method)
    european = scheme.price(S, K, T, r, sigma, q, option_type).price
    american = scheme.price(S, K, T, r, sigma, q, option_type, american=True).price
    # the same grid and steps: the projection only raises node values, up to the LCP solver's tolerance
    assert american >= european - 1e-6 * K


@settings(max_examples=25)
@given(spots, strikes, maturities, rates, vols, yields, option_types)
def test_log_explicit_american_at_least_european(S, K, T, r, sigma, q, option_type):
    european = log_explicit_price(S, K, T, r, sigma, q, option_type).price
    american = log_explicit_price(S, K, T, r, sigma, q, option_type, american=True).price
    assert american >= european - 1e-9
