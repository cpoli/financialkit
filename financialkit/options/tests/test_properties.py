"""Property tests: the no-arbitrage invariants every European pricer must respect.

Merton (1973), "Theory of rational option pricing", Bell J. Econ. 4(1),
141-183, derives them model-free: a call rises in the spot and (without
dividends) in the maturity, falls in the strike and is convex in it;
European calls and puts satisfy put-call parity; and an American option
is worth at least its European twin.
"""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from financialkit.options import (
    CRRTree,
    LeisenReimerTree,
    RendlemanBartterTree,
    TrinomialTree,
    bachelier_price,
    barone_adesi_whaley,
    bjerksund_stensland,
    black76_price,
    black_scholes_price,
    garman_kohlhagen_price,
    parity_residual,
)

spots = st.floats(50.0, 150.0)
strikes = st.floats(50.0, 150.0)
maturities = st.floats(0.05, 2.0)
rates = st.floats(0.0, 0.10)
vols = st.floats(0.05, 0.6)
yields = st.floats(0.0, 0.06)
option_types = st.sampled_from(["call", "put"])

TREES = [CRRTree(100), RendlemanBartterTree(100), LeisenReimerTree(101), TrinomialTree(100)]

# Rounding only: prices are O(100), so 1e-9 is a few hundred ulps.
TOL = 1e-9


def _closed_form_calls(name, S, K, T, r, sigma, q):
    """Call prices from the closed-form pricer `name`, broadcasting over `S`, `K` or `T`."""
    if name == "black_scholes":
        return black_scholes_price(S, K, T, r, sigma, q)
    if name == "black76":
        return black76_price(S * np.exp((r - q) * T), K, T, r, sigma)
    if name == "garman_kohlhagen":
        return garman_kohlhagen_price(S, K, T, r, q, sigma)
    # a normal volatility of about the same size as sigma * S
    return bachelier_price(S, K, T, r, sigma * 100.0, q)


CLOSED_FORMS = st.sampled_from(["black_scholes", "black76", "garman_kohlhagen", "bachelier"])


@given(CLOSED_FORMS, spots, strikes, maturities, rates, vols, yields)
def test_closed_form_call_increases_in_spot(name, S, K, T, r, sigma, q):
    c = _closed_form_calls(name, S * np.linspace(0.8, 1.2, 21), K, T, r, sigma, q)
    assert np.all(np.diff(c) >= -TOL)


@given(st.sampled_from(["black_scholes", "garman_kohlhagen"]), spots, strikes, maturities, rates, vols)
def test_closed_form_call_increases_in_maturity_without_dividends(name, S, K, T, r, sigma):
    """With no dividends and ``r >= 0`` a longer call is worth more (Merton 1973, Theorem 1)."""
    c = _closed_form_calls(name, S, K, T * np.linspace(0.5, 1.5, 21), r, sigma, 0.0)
    assert np.all(np.diff(c) >= -TOL)


@given(CLOSED_FORMS, spots, strikes, maturities, rates, vols, yields)
def test_closed_form_call_decreasing_and_convex_in_strike(name, S, K, T, r, sigma, q):
    k = K * np.linspace(0.6, 1.4, 41)
    c = _closed_form_calls(name, S, k, T, r, sigma, q)
    slope = np.diff(c) / np.diff(k)
    assert np.all(slope <= TOL)
    assert np.all(slope >= -np.exp(-r * T) - TOL)
    assert np.all(np.diff(c, 2) >= -TOL)


@given(spots, strikes, maturities, rates, vols, yields)
def test_closed_form_put_call_parity(S, K, T, r, sigma, q):
    pairs = [
        (black_scholes_price(S, K, T, r, sigma, q), black_scholes_price(S, K, T, r, sigma, q, "put")),
        (garman_kohlhagen_price(S, K, T, r, q, sigma), garman_kohlhagen_price(S, K, T, r, q, sigma, "put")),
        (bachelier_price(S, K, T, r, 100.0 * sigma, q), bachelier_price(S, K, T, r, 100.0 * sigma, q, "put")),
    ]
    for c, p in pairs:
        assert abs(parity_residual(c, p, S, K, T, r, q)) < TOL
    # Black-76 on the forward F: c - p = e^{-rT}(F - K), the parity of a spot with q = r
    F = S * np.exp((r - q) * T)
    c, p = black76_price(F, K, T, r, sigma), black76_price(F, K, T, r, sigma, "put")
    assert abs(parity_residual(c, p, F, K, T, r, r)) < TOL


@settings(max_examples=25)
@given(st.sampled_from(TREES), spots, strikes, maturities, rates, vols, yields)
def test_tree_put_call_parity(tree, S, K, T, r, sigma, q):
    """Each tree is a martingale for the forward, so parity holds to rounding at any step count."""
    c = tree.price(S, K, T, r, sigma, q, "call").price
    p = tree.price(S, K, T, r, sigma, q, "put").price
    assert abs(parity_residual(c, p, S, K, T, r, q)) < TOL


@settings(max_examples=25)
@given(st.sampled_from(TREES), spots, strikes, maturities, rates, vols, yields)
def test_tree_call_increases_in_spot_and_falls_convexly_in_strike(tree, S, K, T, r, sigma, q):
    """The root value is a positive combination of ``(S u^j d^{n-j} - K)^+``: increasing in S, convex and decreasing in K."""
    up = [tree.price(s, K, T, r, sigma, q).price for s in S * np.array([0.9, 1.0, 1.1])]
    assert np.all(np.diff(up) >= -TOL)
    c = [tree.price(S, k, T, r, sigma, q).price for k in K * np.array([0.9, 1.0, 1.1])]
    assert np.all(np.diff(c) <= TOL)
    assert c[0] - 2.0 * c[1] + c[2] >= -TOL


@settings(max_examples=25)
@given(st.sampled_from(TREES), spots, strikes, maturities, rates, vols, yields, option_types)
def test_tree_american_at_least_european(tree, S, K, T, r, sigma, q, option_type):
    european = tree.price(S, K, T, r, sigma, q, option_type).price
    american = tree.price(S, K, T, r, sigma, q, option_type, american=True).price
    assert american >= european - TOL


@given(st.sampled_from([barone_adesi_whaley, bjerksund_stensland]), spots, strikes, maturities, rates, vols, yields, option_types)
def test_american_approximation_at_least_european(approximation, S, K, T, r, sigma, q, option_type):
    res = approximation(S, K, T, r, sigma, q, option_type)
    european = black_scholes_price(S, K, T, r, sigma, q, option_type)
    assert res.price >= european - TOL
