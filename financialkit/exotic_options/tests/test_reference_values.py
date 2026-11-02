"""Published reference values for the exotic_options domain (ROADMAP B7).

Hull's numbers are from *Options, Futures, and Other Derivatives* (10th
ed., Pearson, 2018), Ch. 26, and Haug's from *The Complete Guide to
Option Pricing Formulas* (2nd ed., McGraw-Hill, 2007). Each tolerance is
half a unit in the last printed digit, so a perturbed model fails. Haug's
barrier, binary, compound, chooser, forward-start, quanto, geometric
Asian and first lookback values, and Longstaff and Schwartz's Table 1,
are in the other test files of this domain.
"""

import pytest

from financialkit.exotic_options import (
    double_barrier_price,
    fixed_lookback_price,
    floating_lookback_price,
    geometric_asian_price,
    turnbull_wakeman_price,
)

HALF_ULP_4DP = 5e-5


def test_floating_lookbacks_hull_chapter_26():
    """Hull, 10th ed., Ch. 26, lookback example: a new 3-month floating lookback on a non-dividend stock with
    S = 50, r = 10%, sigma = 40% is worth 8.04 as a call and 7.79 as a put."""
    assert floating_lookback_price(50.0, 0.25, 0.10, 0.40) == pytest.approx(8.04, abs=5e-3)
    assert floating_lookback_price(50.0, 0.25, 0.10, 0.40, option_type="put") == pytest.approx(7.79, abs=5e-3)


def test_asian_options_hull_chapter_26():
    """Hull, 10th ed., Ch. 26, Asian example: S = K = 50, r = 10%, sigma = 40%, T = 1 year gives 5.13 for a
    geometric-average call and 5.62 for an arithmetic-average call by moment matching."""
    assert geometric_asian_price(50.0, 50.0, 1.0, 0.10, 0.40) == pytest.approx(5.13, abs=5e-3)
    assert turnbull_wakeman_price(50.0, 50.0, 1.0, 0.10, 0.40) == pytest.approx(5.62, abs=5e-3)


def test_double_barrier_haug_section_4_17_3():
    """Haug, 2nd ed., Sec. 4.17.3, Ikeda-Kunitomo double-barrier knock-out call table: S = X = 100, T = 0.25,
    r = b = 10%, L = 50, U = 150 gives 4.3515 at sigma = 15% and 6.1644 at sigma = 25%."""
    assert double_barrier_price(100.0, 100.0, 50.0, 150.0, 0.25, 0.10, 0.15) == pytest.approx(4.3515, abs=HALF_ULP_4DP)
    assert double_barrier_price(100.0, 100.0, 50.0, 150.0, 0.25, 0.10, 0.25) == pytest.approx(6.1644, abs=1e-4)  # 6.16445, printed truncated


def test_fixed_lookback_calls_haug_table_4_12():
    """Haug, 2nd ed., Table 4-12: S = S_max = 100, T = 0.5, r = b = 10%, sigma = 20% gives fixed-strike lookback
    calls of 18.9263 at X = 95 and 14.1702 at X = 100."""
    assert fixed_lookback_price(100.0, 95.0, 0.5, 0.10, 0.20) == pytest.approx(18.9263, abs=HALF_ULP_4DP)
    assert fixed_lookback_price(100.0, 100.0, 0.5, 0.10, 0.20) == pytest.approx(14.1702, abs=HALF_ULP_4DP)


def test_fixed_lookback_put_haug_table_4_12():
    """Haug, 2nd ed., Table 4-12: S = S_min = 100, X = 100, T = 0.5, r = b = 10%, sigma = 10% gives a
    fixed-strike lookback put of 3.3917."""
    assert fixed_lookback_price(100.0, 100.0, 0.5, 0.10, 0.10, option_type="put") == pytest.approx(3.3917, abs=HALF_ULP_4DP)
