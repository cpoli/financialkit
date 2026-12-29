"""Property tests: no-arbitrage invariants for the Fourier and series pricers under every model.

Merton (1973), "Theory of rational option pricing", Bell J. Econ. 4(1),
141-183, proves them model-free, so they must hold under stochastic
volatility and jumps as well: a call rises in the spot and (without
dividends) in the maturity, falls in the strike and is convex in it, and
calls and puts satisfy put-call parity.
"""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from financialkit.options import parity_residual
from financialkit.stochastic_volatility import (
    BatesModel,
    BlackScholesModel,
    HestonModel,
    KouModel,
    MertonJumpModel,
    VarianceGammaModel,
    carr_madan_price,
    cos_price,
    heston_price,
    hull_white_price,
    lewis_price,
    merton_jump_price,
)

spots = st.floats(50.0, 150.0)
strikes = st.floats(70.0, 130.0)
maturities = st.floats(0.1, 2.0)
rates = st.floats(0.0, 0.10)
yields = st.floats(0.0, 0.06)

MODELS = [
    BlackScholesModel(0.25),
    HestonModel(0.0175, 1.5768, 0.0398, 0.5751, -0.5711),
    MertonJumpModel(0.2, 1.0, -0.1, 0.15),
    KouModel(0.16, 1.0, 0.4, 10.0, 5.0),
    VarianceGammaModel(0.12, 0.2, -0.14),
    BatesModel(0.04, 1.5, 0.05, 0.5, -0.7, 0.5, -0.1, 0.1),
]
models = st.sampled_from(MODELS)

# Fourier truncation and quadrature floor: COS and Carr-Madan agree with
# closed forms to about 1e-7 of the spot at these settings.
TOL = 1e-6


def _cos_terms(model, T):
    """The default term count, except Variance Gamma at short maturity.

    The VG density is singular at the origin when ``T / nu < 1``, so its
    characteristic function decays only algebraically and the default
    :func:`~financialkit.stochastic_volatility.cos_terms` under-resolves it
    (strike convexity fails by 4e-4 at ``T = 0.05``); 4096 terms converge.
    """
    return 4096 if isinstance(model, VarianceGammaModel) and T < 0.25 else None


def _fourier_calls(name, model, S, K, T, r, q):
    if name == "cos":
        return np.asarray(cos_price(model, S, K, T, r, q, N=_cos_terms(model, T)))
    return np.asarray(carr_madan_price(model, S, K, T, r, q))


fourier = st.sampled_from(["cos", "carr_madan"])


@given(fourier, models, spots, strikes, maturities, rates, yields)
def test_fourier_put_call_parity(name, model, S, K, T, r, q):
    if name == "cos":
        c, p = (cos_price(model, S, K, T, r, q, kind, N=_cos_terms(model, T)) for kind in ("call", "put"))
    else:
        c, p = (carr_madan_price(model, S, K, T, r, q, kind) for kind in ("call", "put"))
    assert abs(parity_residual(c, p, S, K, T, r, q)) < TOL * S


@settings(max_examples=10)
@given(models, spots, strikes, maturities, rates, yields)
def test_lewis_put_call_parity(model, S, K, T, r, q):
    c, p = (lewis_price(model, S, K, T, r, q, kind) for kind in ("call", "put"))
    assert abs(parity_residual(c, p, S, K, T, r, q)) < TOL * S


@given(fourier, models, spots, strikes, maturities, rates, yields)
def test_fourier_call_decreasing_and_convex_in_strike(name, model, S, K, T, r, q):
    k = K * np.linspace(0.8, 1.2, 21)
    c = _fourier_calls(name, model, S, k, T, r, q)
    assert np.all(np.diff(c) <= TOL * S)
    assert np.all(np.diff(c, 2) >= -TOL * S)


@given(models, spots, strikes, maturities, rates, yields)
def test_cos_call_increases_in_spot(model, S, K, T, r, q):
    c = [cos_price(model, s, K, T, r, q, N=_cos_terms(model, T)) for s in S * np.linspace(0.9, 1.1, 5)]
    assert np.all(np.diff(c) >= -TOL * S)


@given(models, spots, strikes, maturities, rates)
def test_cos_call_increases_in_maturity_without_dividends(model, S, K, T, r):
    c = [cos_price(model, S, K, t, r, N=_cos_terms(model, t)) for t in T * np.linspace(0.5, 1.0, 5)]
    assert np.all(np.diff(c) >= -TOL * S)


@settings(max_examples=25)
@given(spots, strikes, maturities, rates, yields)
def test_series_and_two_probability_put_call_parity(S, K, T, r, q):
    heston = HestonModel(0.04, 1.5, 0.05, 0.5, -0.7)
    merton = MertonJumpModel(0.2, 1.0, -0.1, 0.15)
    pairs = [
        [heston_price(heston, S, K, T, r, q, kind) for kind in ("call", "put")],
        [merton_jump_price(S, K, T, r, merton, q, kind) for kind in ("call", "put")],
        [hull_white_price(S, K, T, r, 0.2, 0.5, q, kind) for kind in ("call", "put")],
    ]
    for c, p in pairs:
        assert abs(parity_residual(c, p, S, K, T, r, q)) < TOL * S
