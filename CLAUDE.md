# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A quantitative-finance toolkit, conventionally imported as `fk`. It has 14 domain subpackages: `time_value`, `fixed_income`, `options`, `interest_rate_models`, `monte_carlo`, `exotic_options`, `pde_methods`, `stochastic_volatility`, `time_series`, `risk`, `portfolio`, `asset_pricing`, `credit` and `market_microstructure`. They share the SDE integrators, a small constants module and a consistent NumPy-based API. It is educational and research software, not investment advice, and the README and the docs index say so.

financialkit is a structural clone of `../mathematicskit`: same layout, tooling, CI, docs, gallery, history pages, JupyterLite and release flow. Only the domain content differs. When a structural convention seems underspecified, do what mathematicskit does rather than inventing something new. The build plan is `../financialkit-spec.md`, and progress is tracked in `ROADMAP.md`. Domains are built one per session, in the ROADMAP's order.

## Commands

```bash
# setup
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install

# lint / format
ruff check .
ruff format .

# unit tests -- everything, or a single subpackage / file / test
MPLBACKEND=Agg pytest -q -n auto --dist worksteal
# only the tests affected by your changes since the record was written (what CI runs on a
# push; add the same two options to the doctest command, with another record)
MPLBACKEND=Agg python -m pytest -p docs.affected_tests --affected=.affected/unit.json -q -n auto --dist worksteal
pytest financialkit/integrators/tests
pytest financialkit/integrators/tests/test_sde.py::test_gbm_paths_log_moments -q

# the same without the JIT (approximates CI's no-numba job)
NUMBA_DISABLE_JIT=1 MPLBACKEND=Agg pytest -q -n auto --dist worksteal

# docstring examples (every subpackage's doctests)
MPLBACKEND=Agg pytest -n auto --dist worksteal --doctest-modules financialkit --ignore-glob="*/tests/*"

# type check (blocking in CI)
mypy financialkit

# docs (executes the new examples/*/plot_*.py and those whose code changed, see
# docs/gallery_cache.py -- the only way to catch a broken example; do this if you
# touch docs/ or examples/)
pip install -e ".[docs]"
cd docs && make html
```

CI (`.github/workflows/ci.yml`) runs:

- lint, unit tests, doctests and mypy on Python 3.10 and 3.15. A push or PR runs only the affected tests (`docs/affected_tests.py`) on Linux and every test on Windows; the full suite, with coverage and on macOS too, runs nightly and before a release;
- a minimum-dependencies job on Python 3.10 with numpy, scipy, matplotlib and numba pinned to the floors in `pyproject.toml`;
- a no-numba test job, which also uploads coverage because coverage cannot trace `@njit`-compiled bodies;
- a distribution build and `twine check`.

`.github/workflows/docs.yml` builds the Sphinx site without numba, re-running the gallery examples affected since the last passing main build (`docs/gallery_cache.py`), and `docs/check_gallery_times.py` then fails any example over 5 s. `linkcheck.yml` checks external links weekly. `release.yml` publishes to PyPI when a GitHub release is published.

Scope stops at a local, green build. Do not create the GitHub repo, push, tag, release, upload to PyPI or mint a DOI; those steps belong to the author.

## Architecture

**One subpackage per finance domain**, at `financialkit/<name>/`, with its tests in `financialkit/<name>/tests/` (there is no top-level `tests/`). Every subpackage has the same internal layout:

- `core/`: ABCs, result dataclasses and any shared `@njit` kernels;
- `systems/`: concrete models, one module per family;
- `utils/`: domain numerics that support `systems/` without being a model;
- `visualizers/`: matplotlib plotting;
- `tests/`.

Do not add or merge domains. A domain may import from domains earlier in the ROADMAP build order but never from later ones, so there are no cycles. Shared pieces have exactly one implementation: for example, Black-76 lives in `options` and `interest_rate_models` calls it; year fractions live in `time_value`.

**numpy/scipy first.** Call `scipy.stats`, `scipy.optimize` (`brentq`, `minimize`, `least_squares`, `linprog`), `scipy.integrate`, `scipy.fft`, `scipy.stats.qmc`, `scipy.linalg` and `scipy.sparse` directly, and wrap them in financialkit's dataclass results, docstrings, visualizers, tests and examples. Hand-write an algorithm only in two cases:

- when no equivalent exists in the allowed dependencies: binomial and trinomial trees, Longstaff-Schwartz, curve bootstrapping, PSOR, the ARMA and GARCH likelihoods, the ADF test with MacKinnon critical values, Ledoit-Wolf shrinkage;
- when the iteration itself is the lesson.

**Dependencies are fixed.** The core dependencies are numpy, scipy and matplotlib, with numba in the `fast` extra. Do not add pandas, statsmodels, scikit-learn, arch, QuantLib or any data-fetching library. Nothing touches the network: not the runtime, not the tests, not the gallery. Accept array-likes through `np.asarray`. Examples use synthetic data from a seeded `np.random.default_rng`, except where that is circular (an empirical lesson run on data drawn from the model being shown); those use the bundled datasets.

**Bundled datasets.** Three sources ship as small CSVs under `financialkit/datasets/`, in the package data, with loaders that return numpy arrays:

- Robert Shiller's U.S. stock-market data (monthly S&P composite price, dividends, earnings, CPI and long rate since 1871), posted publicly at shillerdata.com;
- FRED constant-maturity Treasury yields (the `DGS*` series), U.S. government data in the public domain;
- Kenneth French's data library (the Fama-French three and five factors, momentum and the risk-free rate). It states no licence, so ship only the trimmed factor series the examples need, and credit French and the CRSP source in the loader docstring and the datasets README.

`scripts/fetch_datasets.py` is the only code allowed to download anything. The author runs it by hand, offline from CI and never from the tests, the gallery or the package; it trims each source and writes the CSVs, which are committed. `financialkit/datasets/README.md` records each file's source URL, terms and retrieval date. Keep the files small (under about 1 MB together) and never re-fetch to refresh a number in an example. A change of data is a deliberate commit by the author.

**`financialkit.integrators`** is the shared SDE module. Domains call it and never reimplement path simulation. It provides:

- `euler_maruyama` and `milstein` (diagonal noise);
- exact `gbm_paths` and `ou_paths`;
- `brownian_increments`, `correlated_increments` (Cholesky), `antithetic_increments` and `sobol_increments` (scrambled `qmc.Sobol`, ordered by Brownian bridge), plus `brownian_bridge`;
- `strong_convergence` and `weak_convergence`, which return a `ConvergenceResult`.

Callbacks use the `f(x, t, params)` convention, where `x` is the whole batch of paths with shape `(n_paths, d)`, so the code stays vectorised without numba.

- A scalar `x0` returns paths of shape `(n_paths, n_steps + 1)`; a vector `x0` returns `(n_paths, n_steps + 1, d)`.
- Every scheme accepts a precomputed `dW`, so antithetic, Sobol and correlated noise work with any scheme, and schemes can be compared on common random numbers.

**Numba is optional.** Import `njit` from `financialkit._jit` (re-exported as `financialkit.integrators.njit`), never from `numba` directly. Without numba it is a no-op decorator, which is what makes Pyodide and JupyterLite work.

- Only loops that run element by element get `@njit`; today that is `pde_methods/core/kernels.py` (PSOR, Brennan-Schwartz, Thomas). Loops vectorised per step (the SDE schemes, trees, Longstaff-Schwartz) stay plain NumPy, because compiling them measured no faster. Run `benchmarks/bench_njit.py` before adding `@njit` anywhere.
- SDE callbacks are plain functions; the scheme kernels are not compiled, so any callable works.
- PDE grid spacing, coefficients and boundary data go through the `params` array, as in mathematicskit's `pde`, so one compiled kernel serves every grid.
- Do not use `cache=True`.
- A test that is only practical with the JIT is gated with `@pytest.mark.skipif(not HAS_NUMBA, ...)`.

**`financialkit.constants`** stays small. It holds:

- `TRADING_DAYS_PER_YEAR` and `CALENDAR_DAYS_PER_YEAR`;
- the `DayCount` enum (`ACT_360`, `ACT_365F`, `THIRTY_360_US`, `THIRTY_E_360`, `ACT_ACT_ISDA`);
- `DEFAULT_ATOL`, `DEFAULT_RTOL` and `DEFAULT_MAX_ITER`, so "did this converge" means the same thing everywhere.

It holds no currency or market data, and the day-count arithmetic itself lives in `time_value`.

**Shared base classes** follow one flow. `core/base.py` defines abstract classes and a small `@dataclass` result per model family; these are never bare tuples, so visualizers have a stable interface. Concrete models in `systems/` implement those classes, and `visualizers/` plots the result dataclasses. Read the target subpackage's `__init__.py` and `core/base.py` before assuming more.

## Conventions

**Finance conventions apply package-wide:**

- Time is in years.
- Rates, volatilities and yields are decimals (`0.05`, not `5`).
- Rates are continuously compounded unless a parameter says otherwise.
- Dividends are a continuous yield `q`, defaulting to `0.0`.
- `option_type` is `"call"` or `"put"`.
- Closed-form pricers and Greeks broadcast over array inputs, so a smile or surface is one call.

**Randomness:**

- Every stochastic function takes `rng: np.random.Generator | int | None = None` and normalises it with `np.random.default_rng(rng)`.
- Random numbers are drawn in Python and passed into kernels as arrays. Kernels never call `np.random`, so results are identical with and without numba.

**Tests:**

- Deterministic results use `DEFAULT_ATOL`/`DEFAULT_RTOL`, or a tolerance justified in a comment.
- Monte Carlo tests are seeded and assert agreement within a few standard errors (for example `abs(est - exact) < 4 * se`), never a bare fixed tolerance.
- Prefer closed forms, parity relations and published values. For published values, use Hull, *Options, Futures, and Other Derivatives*, Haug, *The Complete Guide to Option Pricing Formulas*, or the original paper, and cite the table or example number in the test docstring.
- A visualizer needs only a smoke test.
- Every `@njit` kernel must also pass with numba absent.

**Code style:**

- Single-letter math names (`S`, `K`, `T`, `r`, `q`, `n`, `x`, ...) are intentional. See the deliberate `ruff` ignores in `pyproject.toml` (`E741` and others) rather than "fixing" them.
- Every public function and class needs a NumPy-style docstring with `Parameters`, `Returns` and, where it adds value, an `Examples` section with a runnable doctest. Doctests run in CI.
- Every model cites its source, either a textbook edition or a paper.
- `mypy financialkit` is clean and blocking in CI, so keep it that way. Unannotated bodies are skipped because `check_untyped_defs = false`.

**Rules for each domain:**

- `docs/source/history/<domain>_breakthroughs.rst` needs at least 15 dated breakthroughs, formatted like mathematicskit's linalg page, each with an `*Implementation:*` line. Plan them in `ROADMAP.md` before writing the domain, and make `systems/` implement every one.
- Each breakthrough links its own gallery example or examples via `.. minigallery::`, and no example is linked from two breakthroughs. Each example's title and content must show that breakthrough's subject. Split combined examples into focused ones, and when the match is unclear, change the example rather than the breakthrough.
- Gallery scripts live at `examples/<domain>/<topic>/plot_NN_<slug>.py`. They are in sphinx-gallery format (an RST docstring and `# %%` cells), self-contained and seeded, and each must run in under 5 seconds without numba, so size path counts and grids accordingly.
- Register each new domain in `conf.py`'s `SUBPACKAGES` under its `_CATEGORY_ORDER` category: Foundations, Derivatives, Numerical Methods, Rates & Credit, Portfolios & Asset Pricing, or Risk & Markets.

# Output Guidelines
- **Be Concise:** Provide direct code and answers first. Omit setup text, fluff, and conversational responses.
- **Code Generation:** Output only updated code blocks, functions, or unified diffs. Never output full files unless instructed.
- **Explanations:** Limit inline code comments. Explain high-level logic in 1–2 bullet points after the code block.
- **Format:** Use bulleted lists and tables for comparisons instead of paragraph blocks.
