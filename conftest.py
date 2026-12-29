"""Test-session setup: force Matplotlib's non-interactive Agg backend
before anything imports pyplot, so the suite (and CI, which has no
display) can exercise the plotting code headlessly, and close every
figure after each test so a full-suite run doesn't accumulate open
figures across the many visualizer smoke tests."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from hypothesis import Phase, settings

# Property tests draw the same examples on every run (reproducible CI), and
# the first call of a lattice or grid pricer may exceed any fixed deadline.
# The explain phase traces lines through sys.monitoring, which makes coverage's
# sysmon core (used in CI) miss most of the package.
settings.register_profile(
    "financialkit",
    deadline=None,
    derandomize=True,
    max_examples=50,
    phases=[phase for phase in Phase if phase is not Phase.explain],
)
settings.load_profile("financialkit")


@pytest.fixture(autouse=True)
def _close_all_figures():
    yield
    plt.close("all")
