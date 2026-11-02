"""Published reference values for the time_series domain (ROADMAP B7).

The unit-root and cointegration critical values are the asymptotic
coefficients of MacKinnon, "Critical values for cointegration tests",
Queen's Economics Department Working Paper 1227 (2010), Table 2, and the
stationarity critical values are from Kwiatkowski, Phillips, Schmidt and
Shin, *J. Econometrics* 54, 1992, Table 1. Each tolerance is half a unit
in the last printed digit, so a mistyped coefficient fails. Fuller's
(1976) rounded values and the Johansen critical values are in
``test_unit_roots.py``.
"""

import numpy as np
import pytest

from financialkit.time_series import kpss_test, mackinnon_critical_values

ASYMPTOTIC = 10**12
HALF_ULP_5DP = 5e-6


@pytest.mark.parametrize(
    ("regression", "printed"),
    [
        ("n", [-2.56574, -1.94100, -1.61682]),
        ("c", [-3.43035, -2.86154, -2.56677]),
        ("ct", [-3.95877, -3.41049, -3.12705]),
    ],
)
def test_dickey_fuller_asymptotic_critical_values_mackinnon_table_2(regression, printed):
    """MacKinnon (2010), Table 2, N = 1: the 1%, 5% and 10% asymptotic Dickey-Fuller tau critical values."""
    cv = mackinnon_critical_values(ASYMPTOTIC, regression)
    np.testing.assert_allclose([cv["1%"], cv["5%"], cv["10%"]], printed, rtol=0, atol=HALF_ULP_5DP)


@pytest.mark.parametrize(
    ("regression", "printed"),
    [("c", [-3.89644, -3.33613, -3.04445]), ("ct", [-4.32762, -3.78057, -3.49631])],
)
def test_engle_granger_asymptotic_critical_values_mackinnon_table_2(regression, printed):
    """MacKinnon (2010), Table 2, N = 2: the 1%, 5% and 10% asymptotic Engle-Granger critical values."""
    cv = mackinnon_critical_values(ASYMPTOTIC, regression, n_vars=2)
    np.testing.assert_allclose([cv["1%"], cv["5%"], cv["10%"]], printed, rtol=0, atol=HALF_ULP_5DP)


@pytest.mark.parametrize(
    ("regression", "printed"),
    [("c", [0.347, 0.463, 0.574, 0.739]), ("ct", [0.119, 0.146, 0.176, 0.216])],
)
def test_kpss_critical_values_table_1(regression, printed):
    """Kwiatkowski et al. (1992), Table 1: upper-tail 10%, 5%, 2.5% and 1% critical values of eta_mu and eta_tau."""
    cv = kpss_test(np.random.default_rng(0).standard_normal(200), regression).critical_values
    np.testing.assert_allclose([cv["10%"], cv["5%"], cv["2.5%"], cv["1%"]], printed, rtol=0, atol=5e-4)
