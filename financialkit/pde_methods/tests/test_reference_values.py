"""Published reference values for the pde_methods domain (ROADMAP B7).

Hull's numbers are from *Options, Futures, and Other Derivatives* (10th
ed., Pearson, 2018), and the Heston value from in 't Hout and Foulon,
"ADI finite difference schemes for option pricing in the Heston model
with correlation", *Int. J. Numer. Anal. Model.* 7(2), 2010. Hull's grid
values are reproduced on his own grid to the printed digit; the other
schemes run on fine grids, with their discretisation error stated beside
each tolerance, so a perturbed model fails. Wilmott's coefficients are in
``test_tridiagonal.py``.
"""

import pytest

from financialkit.pde_methods import CrankNicolson, ExplicitScheme, HestonADI, log_explicit_price

HULL_PUT = (50.0, 50.0, 5 / 12, 0.10, 0.40)


def test_explicit_grid_american_put_hull_section_21_8():
    """Hull, 10th ed., Sec. 21.8, explicit finite-difference grid with dS = 5, S_max = 100 and ten half-month
    steps: the five-month American put (S = K = 50, r = 10%, sigma = 40%) is worth 4.26."""
    res = ExplicitScheme(20, 10, s_max=100.0).price(*HULL_PUT, option_type="put", american=True)
    assert res.price == pytest.approx(4.26, abs=5e-3)


def test_crank_nicolson_american_put_hull_example_21_1():
    """Hull, 10th ed., Example 21.1: the American put above is worth 4.28 (from a fine tree)."""
    res = CrankNicolson(400, 200, rannacher_steps=2).price(*HULL_PUT, option_type="put", american=True)
    assert res.price == pytest.approx(4.28, abs=5e-3)  # grid error about 1e-3 at dS = 0.5


def test_log_space_explicit_american_put_hull_example_21_1():
    """Hull, 10th ed., Sec. 21.8 (the ln S grid) and Example 21.1: 4.28."""
    res = log_explicit_price(*HULL_PUT, option_type="put", american=True, n_time=400)
    assert res.price == pytest.approx(4.28, abs=5e-3)  # grid error about 3e-3


def test_crank_nicolson_european_hull_example_15_6():
    """Hull, 10th ed., Example 15.6: S = 42, K = 40, T = 0.5, r = 10%, sigma = 20% gives c = 4.76 and p = 0.81."""
    cn = CrankNicolson(400, 200, rannacher_steps=2)
    assert cn.price(42.0, 40.0, 0.5, 0.10, 0.20).price == pytest.approx(4.76, abs=5e-3)
    assert cn.price(42.0, 40.0, 0.5, 0.10, 0.20, option_type="put").price == pytest.approx(0.81, abs=5e-3)


def test_heston_adi_t_hout_foulon_case_1():
    """in 't Hout and Foulon (2010), Case 1: kappa = 1.5, eta = 0.04, sigma = 0.3, rho = -0.9, r = 2.5%,
    T = 1, K = 100 gives u(100, 0.04) = 8.8948693."""
    res = HestonADI(200, 100, 50).price(100.0, 100.0, 1.0, 0.025, 0.04, 1.5, 0.04, 0.3, -0.9)
    assert res.price == pytest.approx(8.8948693, abs=1e-3)  # second-order grid error about 8e-4
