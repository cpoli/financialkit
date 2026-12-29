# Roadmap

## Where financialkit stands

- **0.1.0** shipped on 2026-10-10 with 14 domains, 236 breakthroughs,
  239 gallery examples, 868 tests at 99% line coverage, 5 tutorials and
  the quickstart notebook.
- **0.2.0** shipped on 2026-10-30 with the work listed under "Done"
  below.
- **The record** of every entry is the history pages in
  `docs/source/history/`. The old per-domain build plans are in git
  history (`git show 681a826:ROADMAP.md`).

Counts today:

| Domain | Breakthroughs | Gallery examples | Latest entry |
|---|---:|---:|---:|
| `time_value` | 16 | 16 | 1998 |
| `fixed_income` | 20 | 21 | 2018 |
| `options` | 21 | 23 | 2020 |
| `interest_rate_models` | 19 | 21 | 2019 |
| `monte_carlo` | 19 | 19 | 2008 |
| `exotic_options` | 17 | 17 | 2001 |
| `pde_methods` | 18 | 18 | 2010 |
| `stochastic_volatility` | 21 | 22 | 2018 |
| `time_series` | 26 | 26 | 2009 |
| `risk` | 21 | 21 | 2016 |
| `portfolio` | 21 | 21 | 2016 |
| `asset_pricing` | 24 | 24 | 2016 |
| `credit` | 22 | 22 | 2011 |
| `market_microstructure` | 20 | 20 | 2014 |

## The 0.1.0 audit

The audit found six weaknesses and a few smaller problems. **All are
resolved**, with the two leftovers noted below.

1. **The examples proved nothing.** No gallery script asserted its
   claim, and the tutorials held pasted output that nothing re-ran.
   - Resolved by B2 (2026-10-21): every gallery script asserts its claim.
   - Resolved by B6 (2026-10-27): the tutorials and the notebook are
     checked line by line.
2. **The domains didn't compose.** `credit` took a flat `r` instead of
   a `CurveLike`, and the Longstaff-Schwartz and exotic Monte Carlo
   pricers simulated their own GBM.
   - Resolved by C1 and C2 (2026-10-21). D11 built XVA on them.
3. **No calibration** beyond SABR and one SVI slice.
   - Resolved by C3-C5 (2026-10-21): Heston, Bates, variance gamma,
     Hull-White and Dupire.
   - G2++ to swaptions followed on 2026-10-27.
4. **No dates.** Bonds and swaps used year fractions and a regular
   `freq`, with no schedules, stubs, rolls or settlement lags.
   - Resolved by C8 (2026-10-21). D1 (2026-10-22) added SOFR in arrears.
5. **Synthetic data only.** The empirical lessons ran on data drawn
   from the model being shown, which is circular.
   - Resolved by E1 and E2 (2026-10-27): `financialkit.datasets`
     bundles Shiller, French and FRED data, and seven examples use it.
   - Left over: the Fama-French five-factor example is still synthetic.
6. **The history pages stopped early** and skipped classics such as
   GMM, regime switching, Johansen, DCC-GARCH and the Kalman filter.
   - Resolved by D1-D3, D7, D9 and D10 (2026-10-22).
   - Left over: `time_value` still ends before 2000.

**Smaller problems**, all resolved on 2026-10-21:

- `implied_volatility` looped forever at `T = 0` and solved one element
  at a time (A2, C9).
- Pricers returned `nan` silently on invalid input (A3, C7).
- `accrued_interest` and `realized_variance` each had two clashing
  implementations (A4).
- Warnings didn't fail the tests (B3).
- Nothing checked that every example is linked from one breakthrough (B1).

## How to work from this file

- **One item per session**, from a prompt such as "Do ROADMAP item C10".
  Each item says what to change and when it is done.
- **Order:** an item marked **After** waits for the items it names.
  Anything else can be done in any order.
- **An item is done when:**
  - `ruff check .`, `ruff format --check .`, `mypy financialkit`,
    `MPLBACKEND=Agg pytest -q`, the same with `NUMBA_DISABLE_JIT=1`, the
    doctests and `cd docs && make html` all pass;
  - CHANGELOG.md has a line for it under `## [Unreleased]`;
  - it is moved from "Open work" to "Done" here, with the date.
- **CLAUDE.md applies to everything:**
  - no new dependencies and nothing on the network;
  - a domain imports only from earlier domains;
  - every model cites its source;
  - every new breakthrough has a dated history entry, its own gallery
    example and a `systems/` implementation;
  - a history page never falls below 15 entries;
  - the public API stays backward compatible: a renamed name keeps the
    old one as a deprecated alias.
- **Sessions may run in parallel.** CHANGELOG.md, this file, the table
  above and `docs/source/conf.py` are shared. Re-read them just before
  editing, and change only your item's lines.

## Open work

At a glance (all can start now except G3):

| Item | What | Who |
|---|---|---|
| D13 | `fixed_income`: floaters, spread measures, Diebold-Li, monotone convex | |
| D14 | `options`: perpetual put, Leland, Kim, implied tree, employee options | |
| D15 | `interest_rate_models`: the LIBOR market model | |
| D16 | `interest_rate_models`: Black-Karasinski, CIR++, CMS convexity | |
| D17 | `monte_carlo`: random tree, optimal importance sampling, unbiased MLMC | |
| D18 | `exotic_options`: static replication, baskets, spreads, dual bounds | |
| D19 | `pde_methods`: uncertain volatility, convertibles, jumps, Andreasen-Huge | |
| D20 | `stochastic_volatility`: SVJJ, volatility swaps, LSV, rough Heston | |
| D21 | `time_series`: SV model, Diebold-Mariano, ACD, bipower variation, GAS | |
| D22 | `risk`: Archimedean copulas and fitting, spectral measures, CAViaR, VaR bounds | |
| D23 | `portfolio`: timing, Treynor-Black, attribution, style analysis | |
| D24 | `asset_pricing`: return and bond-return predictability | |
| D25 | `asset_pricing`: event studies, Shanken, rare disasters, IPCA | |
| D26 | `credit`: logit and ROC, generator estimation, CDS options, wrong-way risk | |
| D27 | `market_microstructure`: Grossman-Stiglitz, information shares, MRR, GLFT | |
| F1 | Exercises, one domain per session | |
| F2 | Two tutorials: two-curve swaps, counterparty risk | |
| F3 | A calibration tutorial | |
| G2-G3 | conda-forge, 1.0 | author |

Sections A (hygiene), B (quality gates) and E (data) have nothing open.
The 2026-11-15 syllabus audit (section D) confirmed that `time_value`
has no pressing curriculum gap. It did not confirm this for
`exotic_options` and `monte_carlo`: see D17 and D18.

### A. Hygiene and bugs

Nothing open: A1-A4 are done.

### B. Quality gates

Nothing open: B1-B8 are done.

### C. Architecture and composability

Nothing open: C1-C10 are done.

### D. Curriculum gaps

D1-D12 are done. D13-D27 come from the syllabus audit of 2026-11-15,
which compared each domain's `__all__`, history page and gallery with
the contents of the text a course would use. New entries join their
domain's history page in chronological order, each with its own gallery
example and a `systems/` implementation.

**What the audit found:**

- `time_value` has no gap worth an item (checked against Brealey, Myers
  and Allen, *Principles of Corporate Finance*, ch. 2, 5 and 6, and
  Kellison, *The Theory of Interest*). Missing are the payback period,
  the profitability index, the equivalent annual cost and the
  time-weighted return: ten-line functions with no dated breakthrough
  behind them. The page ends in 1998 because the field does.
- Every other domain has one item, and `interest_rate_models` and
  `asset_pricing` have two. Nothing listed below exists in
  `financialkit/` today under another name (searched on 2026-11-15).
- Five of the six pages that stop in 2011 or earlier stop early:
  `monte_carlo` (2008; D17 takes it to 2015), `exotic_options` (2001;
  D18, 2004), `pde_methods` (2010; D19, 2011), `time_series` (2009;
  D21, 2013) and `credit` (2011; D26, 2012).
- By how much a lecturer would miss them: D15, D24, D22, D23, D18 and
  D17 first (a whole chapter or part of the text is absent), then D25,
  D26, D21, D20, D14, D19, D16, D13 and D27.

**How to read the items:**

- No item needs another. D15 and D16 share `interest_rate_models`, and
  D24 and D25 share `asset_pricing`, so run each pair one after the
  other, not in parallel.
- **Sources.** Contents pages were read online for Hull, 11th ed.
  (chapters), Brigo and Mercurio, 2nd ed. (sections), McNeil, Frey and
  Embrechts, revised ed. (sections) and Gatheral (chapters). Everything
  else is from memory: each paper's year and authors, the section
  numbers of the other texts, and every reference value. `[check]`
  marks what is most likely to be wrong. The session that implements an
  item checks all of it against the primary source and corrects the
  item if they differ.
- Each breakthrough below needs its history entry, its own gallery
  example and the test named after "Check:".

**D13. `fixed_income`: floaters, spread measures and two curve
methods.** Text: Tuckman and Serrat, *Fixed Income Securities*; Fabozzi,
*Bond Markets, Analysis, and Strategies*. Imports `time_value` only.

- **To do:** four breakthroughs.
  - *c. 1970, the floating-rate note* `[check the year and first
    issuer]` (`systems/floaters.py`): `floating_rate_note_price` and
    `discount_margin` on a `CurveLike`, plus
    `forward_rate_agreement_value` (Hull, ch. 4). Check: at a reset date
    with zero margin the note is at par; a note equals a par bond minus
    the fixed leg of `interest_rate_swap_value`.
  - *2004, O'Kane and Sen, "Credit Spreads Explained"* `[check the
    year]` (`systems/spreads.py`): `z_spread` (a root on
    `ShiftedCurve`), `i_spread` and `asset_swap_spread`. Check: a bond
    priced off the curve has zero Z-spread; the par asset-swap spread
    equals the price gap over `swap_annuity` exactly.
  - *2006, Diebold and Li* (`systems/dynamic_curve.py`):
    `diebold_li_factors` (cross-sectional OLS at fixed lambda) and
    `diebold_li_forecast` (AR(1) by `np.linalg.lstsq`, since
    `time_series` comes later). Check: lambda = 0.0609 puts the
    curvature loading's peak at 30 months; on the bundled Treasury
    yields the three factors track the empirical level, slope and
    curvature (the paper reports correlations 0.97, -0.99 and 0.99
    `[check]`).
  - *2006, Hagan and West* (`systems/curves.py`): `MonotoneConvexCurve`.
    Check: it reprices its inputs to 1e-12, and its forwards stay
    positive and continuous on the paper's example, where a cubic
    spline's go negative `[check the example's data]`.
- **Done when** the page has 24 entries and each new one has its
  example.

**D14. `options`: five gaps against Hull.** Text: Hull, *Options,
Futures, and Other Derivatives*, 11th ed., ch. 16, 19, 20, 26 and 27.
Imports `time_value`, `fixed_income` and `integrators`.

- **To do:** five breakthroughs.
  - *1965, McKean: the perpetual American put* (`systems/american.py`):
    `perpetual_american_price` for calls and puts (Hull, Sec. 26.2
    `[check]`). Check: value matching and smooth pasting at the
    boundary; `bjerksund_stensland` and a long-dated tree tend to it as
    `T` grows.
  - *1985, Leland: hedging with transaction costs*
    (`systems/hedging.py`): `leland_volatility` and a `cost=` argument
    to `delta_hedge`. Check: the adjusted variance is
    `sigma^2 (1 + sqrt(2/pi) k / (sigma sqrt(dt)))`; hedging at it, the
    simulated error has mean zero within 4 standard errors, and at
    `sigma` it is negative.
  - *1990, Kim: the early-exercise premium* (`systems/american.py`):
    `kim_boundary` solves the integral equation and
    `kim_american_price` adds the premium to the European price. Check:
    within 1e-3 of a 5000-step `CRRTree`; the boundary at expiry is
    `K min(1, r/q)`.
  - *1994, Rubinstein (and Derman-Kani): implied binomial trees*
    (`systems/trees.py`): `ImpliedBinomialTree` from terminal
    risk-neutral probabilities (Hull, ch. 27, the IVF model). Check: fed
    the CRR terminal probabilities it gives back the CRR tree node by
    node; it reprices every European option at expiry; under a skew its
    local volatility falls as the spot rises.
  - *2004, Hull and White: employee stock options*
    (`systems/employee.py`): `employee_option_price` on a tree with a
    vesting period, an exit rate and an exercise multiple (Hull, ch. 16).
    Check: no vesting, no exits and an infinite multiple give the
    `CRRTree` American price; the value falls as the exit rate rises.
- **Done when** the page has 26 entries.
- **Left out:** Roll-Geske-Whaley (`discrete_dividend_price` covers
  cash dividends and Hull dropped the formula), trading strategies
  (Hull, ch. 12: payoffs only, nothing to price) and Edgeworth
  expansions.

**D15. `interest_rate_models`: the LIBOR market model.** Text: Brigo and
Mercurio, *Interest Rate Models: Theory and Practice*, 2nd ed., Part III
(ch. 6-8); Hull, ch. 33. The domain prices caps by Black's formula but
cannot simulate the model behind it.

- **To do:** three breakthroughs in `systems/market_models.py`.
  - *1997, Brace-Gatarek-Musiela and Jamshidian: the model simulated*:
    `LiborMarketModel` (volatility and correlation structures),
    `simulate_lmm` (log-Euler and predictor-corrector, spot or terminal
    measure, any number of factors, noise from `integrators`) and
    `lmm_swaption_mc` (Brigo-Mercurio, Sec. 6.3 and 6.10). Check:
    caplets match `cap_floor_price` within 4 standard errors under both
    measures; each forward is a martingale under its own measure.
  - *1998, Rebonato's swaption formula* `[check the year]`:
    `rebonato_swaption_vol` (Brigo-Mercurio, Sec. 6.15). Check: within
    4 standard errors plus a stated bias of `lmm_swaption_mc`, as in
    their ch. 8; exact for a one-period swap.
  - *1999, Rebonato: rank-reduced correlations* `[check the year]`:
    `rebonato_correlation` (angles) and `reduce_rank` (eigenvalue
    zeroing) (Brigo-Mercurio, Sec. 6.9). Check: full rank reproduces the
    input; in the example a ratchet cap (Sec. 13.5) changes price with
    the number of factors and a cap does not.
- **Shared code:** `monte_carlo.systems.adjoint` holds a one-factor
  log-Euler model for its Greeks. `monte_carlo` comes later in the
  build order, so the model lives here; point `adjoint` at its drift,
  or add a test that both give the same swaption price on common random
  numbers.
- **Done when** the page has 22 entries.

**D16. `interest_rate_models`: two short-rate models and convexity
adjustments.** Text: Brigo and Mercurio, Sec. 3.5, 3.9, 3.11.4 and
13.7-13.8; Hull, ch. 30 and 32.

- **To do:** three breakthroughs and one pricer.
  - *1991, Black and Karasinski* (`systems/curve_fitted.py`):
    `black_karasinski_tree`, built like `hull_white_tree` on the log
    rate. Check: it reprices the curve to 1e-12 and every rate is
    positive.
  - *2001, Brigo and Mercurio: CIR++* (`systems/short_rate.py`):
    `CIRPlusPlusModel`, with the deterministic shift, bond options
    through CIR's noncentral chi-squared and exact simulation. Check:
    it reprices any curve; when the curve is CIR's own the shift is
    zero and every price equals `CIRModel`'s.
  - *2003, Hagan: CMS by replication* (`systems/convexity.py`):
    `cms_rate_replication` (a swaption integral),
    `cms_convexity_adjustment`, `libor_in_arrears_adjustment` and
    `timing_adjustment` (Hull, ch. 30). Check: Hull's examples in
    ch. 30 `[check the numbers]`; replication with a flat smile agrees
    with Hull's formula to first order and with Hull-White simulation
    within 4 standard errors.
  - No history entry: `bermudan_swaption_price` on `hull_white_tree`
    (Brigo-Mercurio, Sec. 3.11.4). Check: one exercise date gives
    `jamshidian_swaption`; the value is at least the dearest
    co-terminal European.
- **Done when** the page has 22 entries (25 after D15).

**D17. `monte_carlo`: Glasserman's chapters 8 and 4, and unbiased
multilevel.** Text: Glasserman, *Monte Carlo Methods in Financial
Engineering*, Sec. 4.6, 8.3 and 8.7 `[check the section numbers]`. The
roadmap said this domain had no pressing gap. It has: nothing in it
prices an early-exercise option, and the page stops in 2008.

- **To do:** three breakthroughs.
  - *1997, Broadie and Glasserman: the random tree*
    (`systems/american.py`): `random_tree_bounds` returns the high and
    low estimators with confidence limits. Check: the interval covers a
    Bermudan price from a CRR tree restricted to the same exercise
    dates; the high estimator is above the low one in expectation.
  - *1999, Glasserman, Heidelberger and Shahabuddin*
    (`systems/variance_reduction.py`): `optimal_drift` (the mode of the
    payoff times the density, by `minimize`) and
    `importance_stratified_estimate`, which stratifies along that
    direction. Check: the estimate agrees with crude Monte Carlo within
    4 standard errors, and on an arithmetic Asian call its variance is
    lower by a factor above 100 `[check against the paper's tables]`.
  - *2015, Rhee and Glynn: unbiased estimation*
    (`systems/multilevel.py`): `unbiased_mlmc` randomises the level of
    `mlmc_level`. Check: on a European call under Milstein coupling the
    mean is within 4 standard errors of Black-Scholes, where a
    fixed-level Euler estimate is not.
- **Done when** the page has 22 entries and ends in 2015.
- **Left out:** stochastic mesh, Malliavin Greeks, vibrato Monte Carlo,
  lattice rules, and Glasserman's ch. 2 (scipy samples every
  distribution the package needs). Dual upper bounds are D18, because
  Longstaff-Schwartz lives in the later `exotic_options`.

**D18. `exotic_options`: static replication, baskets, spreads and dual
bounds.** Text: Hull, ch. 26; Haug, *The Complete Guide to Option
Pricing Formulas*; Glasserman, Sec. 8.7. The roadmap said this domain
had no pressing gap. Hull's ch. 26 has three sections it cannot do, and
the page stops in 2001, before the dual bounds that every
Longstaff-Schwartz price is now quoted with.

- **To do:** four breakthroughs.
  - *1992, Levy: basket options by moment matching*
    (`systems/multi_asset.py`): `basket_price` and `basket_option_mc`.
    Check: one asset gives Black-Scholes; the approximation is within a
    stated bias of Monte Carlo.
  - *1995, Kirk: spread options* (`systems/multi_asset.py`):
    `kirk_spread_price`. Check: at `K = 0` it equals `margrabe_price`
    exactly; Haug's example gives 2.1670 (futures 28 and 20, strike 7,
    three months, 5%, volatilities 0.29 and 0.36, correlation 0.42)
    `[check]`.
  - *1995, Derman, Ergener and Kani: static replication*
    (`systems/barriers.py`): `static_replication_portfolio` matches a
    barrier option on the barrier with vanilla options. Check: Hull's
    Table 26.1 `[check]`, an up-and-out call (spot and strike 50,
    barrier 60, nine months, 10%, volatility 30%) worth 0.73 with three
    options, 0.38 with 18 and 0.32 with 100, against 0.31 from
    `barrier_price`.
  - *2004, Andersen and Broadie (with Haugh-Kogan and Rogers): dual
    upper bounds* (`systems/american.py`):
    `andersen_broadie_upper_bound` runs nested simulation under the
    `longstaff_schwartz` policy and takes `paths=`. Check: on a put the
    bounds bracket a 5000-step tree and the gap is under 1%; a Bermudan
    max-call on two assets (nine dates, three years) is 8.08, 13.90 and
    21.34 at spots 90, 100 and 110 `[check against their Table 2]`.
- **Done when** the page has 21 entries and ends in 2004.
- **Left out:** cliquets (a sum of `forward_start_price`), shout,
  Parisian and partial-time barriers (Haug only), autocallables (no
  canonical text), Curran and Geman-Yor (Turnbull-Wakeman and the
  Kemna-Vorst control cover Asians).

**D19. `pde_methods`: four equations the theta scheme cannot solve.**
Text: Tavella and Randall, *Pricing Financial Instruments: The Finite
Difference Method*; Duffy, *Finite Difference Methods in Financial
Engineering* `[contents not read online]`; Hull, Sec. 27.4.

- **To do:** four breakthroughs.
  - *1995, Avellaneda, Levy and Parás: uncertain volatility*
    (`systems/nonlinear.py`): `uncertain_volatility_price` solves the
    Black-Scholes-Barenblatt equation, choosing the volatility by the
    sign of gamma at each node. Check: a convex payoff gives
    Black-Scholes at the high volatility and a concave one at the low;
    a call spread's worst case is above its Black-Scholes price at
    every constant volatility in the band.
  - *1998, Tsiveriotis and Fernandes: convertible bonds*
    (`systems/convertible.py`): `convertible_bond_price`, with the cash
    part discounted at the risky rate, and call and put provisions.
    Check: with no conversion it is the risky bond; with no coupons, no
    call and no dividends it is the bond plus the conversion ratio
    times a European call; it is never below conversion value.
  - *2005, d'Halluin, Forsyth and Vetzal (after Andersen-Andreasen
    2000): jump diffusion* (`systems/jump_diffusion.py`): `MertonPIDE`,
    implicit in the diffusion with the jump integral by FFT and
    fixed-point iteration. Check: Merton's series, written in the test
    from `black_scholes_price` because `merton_jump_price` lives in the
    later `stochastic_volatility`; their test case (spot and strike
    100, three months, 5%, volatility 0.15, intensity 0.1, jump mean
    -0.90, jump deviation 0.45) gives 3.149026 European and 3.241251
    for the American put `[check both and which is the call]`.
  - *2011, Andreasen and Huge: volatility interpolation*
    (`systems/interpolation.py`): `andreasen_huge_surface` fits a
    piecewise-constant local volatility with one implicit step per
    expiry. Check: it reprices the quotes; the call prices it returns
    are convex in strike and rise with expiry on every grid; flat input
    gives flat local volatility.
- **Done when** the page has 22 entries and ends in 2011.
- **Left out:** Asian options by PDE (Rogers-Shi, Vecer), finite
  elements, front fixing, policy iteration and the SABR density PDE.

**D20. `stochastic_volatility`: four models after Heston.** Text:
Gatheral, *The Volatility Surface*, ch. 5, 9 and 11; Bergomi,
*Stochastic Volatility Modeling* `[contents not read online]`.

- **To do:** four breakthroughs.
  - *2000, Duffie, Pan and Singleton: jumps in price and variance*
    (`systems/jumps.py`): `SVJJModel`, a `CharacteristicFunctionModel`.
    Check: with no variance jumps it equals `BatesModel` to 1e-10; the
    forward is a martingale.
  - *2000, Brockhaus and Long: variance and volatility swaps under
    Heston* (`systems/heston.py`): `heston_variance_swap_strike` and
    `heston_volatility_swap_strike`, the second by the Laplace
    transform of integrated variance (Gatheral, ch. 11). Check: the
    variance strike is `theta + (v0 - theta)(1 - e^(-kappa T))/(kappa
    T)`, and equals `exotic_options.variance_swap_strike` on Heston
    prices and `heston_paths` within 4 standard errors; the volatility
    strike is below its square root and near their convexity formula.
  - *2012, Guyon and Henry-Labordère: the particle method*
    (`systems/local_stochastic.py`): `calibrate_leverage` and
    `lsv_paths` for Heston variance times a leverage function. Check:
    with no volatility of volatility the leverage is the Dupire local
    volatility over the root of the variance; the simulated model
    reprices the smile of an `SVISurface` at three expiries within 4
    standard errors; in the example a barrier price lies between the
    local-volatility and Heston prices.
  - *2019, El Euch and Rosenbaum: rough Heston* (`systems/rough.py`):
    `RoughHestonModel`, whose characteristic function solves a
    fractional Riccati equation by the Adams scheme. Check: at
    `H = 1/2` it equals `HestonModel`'s to the scheme's error; the
    at-the-money skew scales as `tau^(H - 1/2)`.
- **Done when** the page has 25 entries and ends in 2019.
- **Left out:** the 3/2 model, CGMY and NIG, Schöbel-Zhu, arbitrage-free
  SABR, Broadie-Kaya exact simulation, sticky-strike and sticky-delta
  rules (Gatheral, ch. 8: a comparison, not a model), and Gatheral's
  ch. 4 (Heston at correlation -1) and ch. 6 (credit).

**D21. `time_series`: five gaps against Tsay.** Text: Tsay, *Analysis of
Financial Time Series*, 3rd ed., ch. 3, 5 and 12 `[section numbers not
read online]`. The page stops in 2009.

- **To do:** five breakthroughs.
  - *1994, Harvey, Ruiz and Shephard: the stochastic volatility model*
    (`systems/stochastic_volatility.py`): `simulate_sv` and
    `fit_sv_qml`, quasi-likelihood on `log r^2` through
    `kalman_filter`. Check: it recovers persistence and the volatility
    of volatility within 3 standard errors on simulated data.
  - *1995, Diebold and Mariano* (`systems/forecast_evaluation.py`):
    `diebold_mariano`, with the Harvey-Leybourne-Newbold correction.
    Check: 5% size under equal accuracy; the example compares GARCH
    and EWMA variance forecasts on the bundled daily returns.
  - *1998, Engle and Russell: autoregressive conditional duration*
    (`systems/durations.py`): `simulate_acd` and `fit_acd`. Check: the
    exponential ACD(1,1) estimates equal `GARCH`'s on the square roots
    of the durations, as the paper shows.
  - *2004, Barndorff-Nielsen and Shephard: bipower variation and
    jumps* (`systems/realized.py`): `bipower_variation` and
    `jump_test`. Check: without jumps bipower and realized variance
    agree and the test has 5% size; with jumps their difference is the
    sum of squared jumps within its standard error.
  - *2013, Creal, Koopman and Lucas: score-driven models*
    (`systems/score_driven.py`): `fit_gas_volatility` with Gaussian or
    Student-t scores. Check: the Gaussian case with inverse-information
    scaling is GARCH(1,1) with `alpha = A` and `beta = B - A`
    `[check]`; the Student-t case moves less than GARCH after an
    outlier.
- **Done when** the page has 31 entries and ends in 2013.
- **Left out:** threshold autoregression and the BDS test (Tsay, ch.
  4), BEKK (DCC carries the lesson), Realized GARCH, the model
  confidence set, two-scale and kernel estimators, ARFIMA,
  Phillips-Perron, and the Garman-Klass family (the Parkinson entry
  names them; three one-line functions).

**D22. `risk`: copulas beyond the elliptical, and aggregate risk.** Text:
McNeil, Frey and Embrechts, *Quantitative Risk Management*, revised
ed., Sec. 7.4, 7.5, 8.2 and 8.4. `systems/copulas.py` samples the
Gaussian and t copulas and fits neither.

- **To do:** five breakthroughs.
  - *1986, Genest and MacKay: Archimedean copulas*
    (`systems/copulas.py`): `clayton_copula_sample`,
    `gumbel_copula_sample` and `frank_copula_sample` (Marshall-Olkin
    frailty sampling), `archimedean_kendall_tau` and
    `archimedean_tail_dependence`. Check: tau is `theta/(theta + 2)`
    for Clayton and `1 - 1/theta` for Gumbel; the lower tail dependence
    of Clayton is `2^(-1/theta)` and the upper of Gumbel
    `2 - 2^(1/theta)`, each within sampling error.
  - *1995, Genest, Ghoudi and Rivest: fitting by pseudo-likelihood*
    (`systems/copulas.py`): `fit_copula` on `pseudo_observations`.
    Check: it recovers each family's parameter within 3 standard
    errors, and AIC picks the family that generated the data.
  - *2002, Acerbi: spectral risk measures* (`systems/coherence.py`):
    `SpectralRiskMeasure`. Check: a step spectrum equals
    `expected_shortfall` exactly; it passes `check_coherence`; a
    spectrum that puts less weight on worse losses fails
    subadditivity.
  - *2004, Engle and Manganelli: CAViaR*
    (`systems/quantile_models.py`): `fit_caviar` and
    `dynamic_quantile_test`. Check: the in-sample hit rate is alpha;
    the test has 5% size on a correct model and rejects
    `historical_var` on the bundled daily returns.
  - *2013, Embrechts, Puccetti and Rüschendorf: the rearrangement
    algorithm* (`systems/aggregation.py`): `rearrangement_algorithm`
    and `var_bounds`. Check: for two risks it gives Makarov's bound;
    the worst-case VaR is above the comonotonic sum; their Pareto
    example `[check the table]`.
- **Done when** the page has 26 entries.
- **Left out:** Fissler-Ziegel scoring (the Acerbi-Szekely example
  already tells the elicitability story), CoVaR and SRISK, conditional
  EVT (filtered historical simulation is its neighbour), operational
  risk (Sec. 13: Panjer lives in the later `credit`) and elliptical
  mixtures (Sec. 6.2).

**D23. `portfolio`: performance evaluation.** Text: Bodie, Kane and
Marcus, *Investments*, ch. 8, 24 and 27 `[chapter numbers not read
online]`; Grinold and Kahn, *Active Portfolio Management*. The domain
has ratios but no timing test, no attribution and no active portfolio.

- **To do:** four breakthroughs.
  - *1966, Treynor and Mazuy: market timing*
    (`systems/performance.py`): `treynor_ratio`, `m_squared`,
    `treynor_mazuy` and `henriksson_merton`, by `np.linalg.lstsq`
    because `jensen_alpha` lives in the later `asset_pricing`. Check: a
    simulated timer has a positive quadratic coefficient and a
    stock-picker has none, each within 3 standard errors.
  - *1973, Treynor and Black* (`systems/active.py`): `treynor_black`.
    Check: the squared Sharpe ratio is the market's plus the sum of
    squared appraisal ratios, and the weights equal
    `tangency_portfolio` on `single_index_covariance` to 1e-10.
  - *1986, Brinson, Hood and Beebower: attribution*
    (`systems/attribution.py`): `brinson_attribution`. Check: the
    effects sum to the active return exactly; Bodie-Kane-Marcus's
    example gives 1.37% = 0.31% allocation + 1.06% selection
    `[check]`.
  - *1992, Sharpe: style analysis* (`systems/attribution.py`):
    `style_analysis`, least squares with weights that are positive and
    sum to one. Check: it recovers a fund built from four of the
    bundled size-value portfolios.
- **Done when** the page has 25 entries.
- **Left out:** Jorion's Bayes-Stein and Jagannathan-Ma (Ledoit-Wolf,
  Michaud, the robust portfolio and DeMiguel already teach estimation
  risk), Cover's universal portfolios, Campbell-Viceira, nonlinear
  shrinkage, the deflated Sharpe ratio and the critical line algorithm.

**D24. `asset_pricing`: predictability.** Text: Cochrane, *Asset
Pricing*, revised ed., ch. 19 and 20. The domain has no predictive
regression, though both bundled datasets were made for one.

- **To do:** five breakthroughs. Before writing, check that the bundled
  constant-maturity yields (1, 2, 3, 5, 7 and 10 years, par)
  bootstrap through `fixed_income.bootstrap_par_curve` to usable
  one- to five-year zeros; the four-year point is interpolated.
  - *1987, Fama and Bliss (and Campbell-Shiller 1991): the
    expectations hypothesis fails* (`systems/term_structure.py`):
    `fama_bliss_regression` and `campbell_shiller_yield_regression`.
    Check: on a simulated expectations-hypothesis economy the slopes
    are 0 and 1; on the bundled yields the forward spread forecasts
    excess returns (Cochrane's Table 20.9 `[check the table number]`).
  - *1988, Fama and French: long-horizon regressions*
    (`systems/predictability.py`): `predictive_regression` with
    overlapping returns and Newey-West or Hodrick errors. Check: on
    Shiller's data the slope and R-squared on the dividend yield rise
    with the horizon, as in Cochrane's Table 20.1 (R-squared 0.15 at
    one year and 0.60 at five, on another sample) `[check]`.
  - *1999, Stambaugh: the bias* (`systems/predictability.py`):
    `stambaugh_bias`. Check: simulation matches
    `-(sigma_uv / sigma_v^2)(1 + 3 rho)/T` within 3 standard errors.
  - *2005, Cochrane and Piazzesi: one factor for bond premia*
    (`systems/term_structure.py`): `cochrane_piazzesi_factor`. Check:
    the restricted R-squared is close to the unrestricted one at every
    maturity; on the bundled yields the loadings are tent-shaped. Say
    in the example how par yields differ from their Fama-Bliss data.
  - *2008, Goyal and Welch: out of sample*
    (`systems/predictability.py`): `out_of_sample_r2`, with Campbell
    and Thompson's sign restrictions. Check: zero for the historical
    mean against itself; on Shiller's data it is far below the
    in-sample value.
- **Done when** the page has 29 entries.

**D25. `asset_pricing`: event studies, Shanken, rare disasters and
IPCA.** Text: Campbell, Lo and MacKinlay, *The Econometrics of
Financial Markets*, ch. 4 `[not read online]`; Cochrane, ch. 12 and
21. The page stops in 2016.

- **To do:** four breakthroughs.
  - *1969, Fama, Fisher, Jensen and Roll (and Brown-Warner 1985):
    the event study* (`systems/event_study.py`):
    `market_model_abnormal_returns`, `cumulative_abnormal_return` and
    `event_study_test`. Check: 5% size with no event on synthetic
    stocks around the bundled daily market return; power rises with
    the abnormal return as in Brown and Warner's tables `[check]`;
    events on one date break the test and the cross-sectional
    statistic repairs it.
  - *1992, Shanken: errors in variables* (`systems/factors.py`): a
    `shanken=` argument to `fama_macbeth`. Check: the variance is
    scaled by `1 + lambda' Sigma_f^-1 lambda` (Cochrane, Sec. 12.2),
    and coverage is nominal in simulation where the uncorrected errors
    under-cover.
  - *2006, Barro (after Rietz 1988): rare disasters*
    (`systems/consumption.py`): `RareDisasters`. Check: with no
    disasters it is the i.i.d. `LucasTree` premium
    `gamma sigma^2`; the Euler equations hold in simulation; Barro's
    calibration gives a premium near the data's at a risk aversion of
    4 `[check]`.
  - *2019, Kelly, Pruitt and Su: IPCA* (`systems/factors.py`): `ipca`
    by alternating least squares. Check: it recovers the loading
    matrix up to rotation on a simulated panel; with constant
    characteristics it is PCA.
- **Done when** the page has 28 entries (33 after D24) and ends in
  2019.
- **Left out:** good-deal bounds (Cochrane, ch. 18), the forward
  premium puzzle (no bundled currency data), Hansen-Jagannathan
  distance, q-factors, betting against beta, and the 2020
  machine-learning papers (trees and networks are out of scope).

**D26. `credit`: scoring, rating histories, CDS options and wrong-way
risk.** Text: Lando, *Credit Risk Modeling*, ch. 4 `[not read
online]`; McNeil, Frey and Embrechts, Sec. 10.2 and 17.2; Brigo and
Mercurio, Sec. 21.4 and 23.2; Hull, ch. 9 and 25. The page stops in
2011.

- **To do:** four breakthroughs.
  - *1980, Ohlson: logit default prediction* (`systems/scoring.py`):
    `fit_logit` (iteratively reweighted least squares), `roc_curve`
    and `accuracy_ratio` (Engelmann, Hayden and Tasche 2003). Check:
    it recovers its coefficients; the accuracy ratio is `2 AUC - 1`;
    on Gaussian classes the logit and `linear_discriminant` rank
    borrowers alike.
  - *2002, Lando and Skødeberg: generators from rating histories*
    (`systems/migration.py`): `simulate_rating_histories`,
    `cohort_transition_matrix` and `duration_generator`
    (`q_ij = N_ij / time spent in i`). Check: it recovers the
    generator within 3 standard errors; where no top-rated borrower
    defaults, the cohort default probability is zero and the duration
    one is positive.
  - *2003, Hull and White: CDS options* (`systems/cds.py`):
    `forward_cds_spread` and `cds_option_price`, Black's formula on
    the risky annuity through `options.black76_price`. Check: payer
    minus receiver is the forward CDS value; a knock-out payer plus
    front-end protection is the non-knock-out one.
  - *2012, Hull and White: CVA with wrong-way risk*
    (`systems/xva.py`): `wrong_way_cva`, with the hazard rate an
    exponential function of the exposure. Check: at zero dependence it
    equals `unilateral_cva`; the calibrated intercept reprices the
    survival curve within 4 standard errors; CVA rises with the
    dependence.
- **Done when** the page has 26 entries and ends in 2012.
- **Left out:** netting, collateral and margin period of risk (worth
  an item of its own if XVA grows), MVA and KVA, IFRS 9 provisioning,
  contagion models, the granularity adjustment and Glasserman-Li
  importance sampling.

**D27. `market_microstructure`: information and price discovery.** Text:
O'Hara, *Market Microstructure Theory*; Hasbrouck, *Empirical Market
Microstructure*; Foucault, Pagano and Röell, *Market Liquidity*
`[none read online]`.

- **To do:** four breakthroughs and one extension.
  - *1980, Grossman and Stiglitz* (`systems/information.py`):
    `grossman_stiglitz_equilibrium`, the price's informativeness and
    the share of traders who buy the signal. Check: the informed and
    uninformed expected utilities are equal at the root; as noise
    vanishes the share of informed traders goes to zero.
  - *1995, Hasbrouck: information shares*
    (`systems/price_discovery.py`): `information_shares` (upper and
    lower bounds over Cholesky orderings) and `gonzalo_granger_weights`,
    on `time_series.fit_var`. Check: when one market leads, its bounds
    bracket its true share of the efficient-price variance.
  - *1997, Madhavan, Richardson and Roomans*
    (`systems/spreads.py`): `mrr_decomposition`. Check: it recovers the
    adverse-selection and cost parameters and the order-flow
    autocorrelation; with neither information nor autocorrelation the
    implied spread is `roll_spread`'s.
  - *2013, Guéant, Lehalle and Fernandez-Tapia*
    (`systems/dealers.py`): `glft_quotes`, exact by a matrix
    exponential with inventory limits, and the asymptotic closed form.
    Check: the two agree far from the horizon and the limits; a
    simulation against `AvellanedaStoikov` shows the bounded inventory.
  - No history entry: `kyle_sequential_equilibrium`, the N-auction
    recursion of Kyle's 1985 paper. Check: one auction gives
    `kyle_equilibrium`; the insider's information is fully in the
    price at the last auction as N grows.
- **Done when** the page has 24 entries.
- **Left out:** Glosten-Harris and Huang-Stoll (MRR carries the
  lesson), Grossman-Miller, Admati-Pfleiderer, frequent batch
  auctions, the queue-reactive model, and automated market makers
  (they belong with decentralized finance in blockchainkit, if
  anywhere).

### E. Data

Nothing open: E1 and E2 are done.

### F. Course material

**F1. Exercises, one domain per session.**

- **To do:** for the domain named in the prompt, add
  `docs/source/exercises/<domain>.rst` with five to ten problems:
  - each one built on a gallery example (change a parameter, predict,
    check with financialkit);
  - solutions in collapsed `sphinx-design` dropdowns that run in the
    docs build and are checked as in B6.
- **Done when** the page builds and its solutions are tested.

**F2. Two tutorials on the new material.** Its prerequisites (D1, D3,
D11 and B6) are done.

- *One swap, two curves:* OIS discounting, SOFR compounding and the
  forward market model.
- *Counterparty risk, end to end:* Hull-White exposure, CVA, DVA and FVA.
- **Done when** both are linked from the galleries they use and run in CI.

**F3. A calibration tutorial.** Its prerequisites (C2, C3 and C5) are
done.

- *From quotes to a model:* an SVI surface, local volatility from it,
  Heston fitted to the same quotes, and the exotic prices the two models
  disagree on.

### G. Releases (the author)

- **G2. conda-forge recipe.** A `recipe.yaml` with only `version` in
  `context`, and `name: financialkit` and the PyPI source URL written
  out.
- **G3. 1.0** freezes the public API (see CONTRIBUTING.md). **After**
  all of B (C10 is done).

### H. Scope decisions

- **Out of scope**, because the dependencies are fixed:
  - deep hedging and other neural-network methods, which need a
    deep-learning framework;
  - market-data fetching;
  - wrappers around QuantLib.
- **Candidate domains**, not scheduled. CLAUDE.md forbids adding a
  domain without the author's decision, and each needs 15 or more
  breakthroughs. The 2026-11-15 audit kept the three candidates and
  added two. They are listed strongest first. Each would be built last
  in the order, so it can call every existing domain. Every year and
  attribution in these drafts is from memory and unchecked.
  - `commodities` (not scheduled; keep). Hull's ch. 35 is a whole
    chapter the package cannot touch. Texts: Hull, ch. 35; Geman,
    *Commodities and Commodity Derivatives*; Clewlow and Strickland,
    *Energy Derivatives*. It reuses `kalman_filter`,
    `longstaff_schwartz`, the trees and D18's Kirk formula. Draft:
    1930 Keynes, normal backwardation; 1939 Kaldor, the convenience
    yield; 1949 Working, the theory of storage; 1965 Samuelson, futures
    volatility rising toward expiry; 1985 Brennan-Schwartz, a mine as an
    option on its commodity; 1990 Gibson-Schwartz, stochastic
    convenience yield; 1997 Schwartz, one, two and three factors fitted
    by the Kalman filter; 1998 Miltersen-Schwartz, futures options with
    stochastic convenience yield and rates; 1999 Clewlow-Strickland, a
    tree fitted to the futures curve; 2000 Schwartz-Smith, short-term
    and long-term factors; 2000 Deng, jumps and spikes in electricity;
    2002 Lucia-Schwartz, seasonality; 2002 Alaton-Djehiche-Stillberger,
    weather derivatives on degree days; 2003 Carmona-Durrleman, spark
    and crack spreads; 2004 Jaillet-Ronn-Tompaidis, swing options; 2006
    Gorton-Rouwenhorst, roll yield and futures returns; 2008
    Boogert-de Jong, gas storage by least-squares Monte Carlo; 2009
    Trolle-Schwartz, unspanned stochastic volatility.
  - `real_options` (not scheduled; keep). Hull's ch. 36 is a whole
    chapter too. Texts: Hull, ch. 36; Dixit and Pindyck, *Investment
    under Uncertainty*; Trigeorgis, *Real Options*. Most entries are
    perpetual-option closed forms (D14's perpetual put comes first) and
    trees. Draft: 1977 Myers, growth options and underinvestment; 1979
    Tourinho, reserves as options; 1985 Brennan-Schwartz, opening and
    closing a mine; 1985 McDonald-Siegel, the option to shut down; 1986
    McDonald-Siegel, the value of waiting; 1987 Majd-Pindyck, time to
    build; 1988 Paddock-Siegel-Smith, offshore leases; 1988 Pindyck,
    irreversible capacity; 1989 Dixit, entry, exit and hysteresis; 1991
    Trigeorgis, a log-transformed tree for several options; 1992
    Ingersoll-Ross, waiting under interest-rate uncertainty; 1993
    Trigeorgis, options that interact; 1994 Dixit-Pindyck, the
    investment trigger; 1996 Grenadier, strategic exercise; 1999
    Berk-Green-Naik, growth options and expected returns; 2000
    Schwartz-Moon, valuing a growth company; 2001 Copeland-Antikarov,
    the marketed-asset disclaimer.
  - `systematic_strategies` (not scheduled; new). Trading rules and
    their backtests have no home: momentum is a factor in
    `asset_pricing`, cointegration a test in `time_series`, and nothing
    trades on either. Texts: Pedersen, *Efficiently Inefficient*; Chan,
    *Algorithmic Trading*. Data: the bundled French factors (momentum
    and the daily market) and seeded synthetic prices. Draft: 1961
    Alexander, filter rules; 1966 Fama-Blume, filter rules after costs;
    1985 De Bondt-Thaler, long-term reversal; 1990 Lo-MacKinlay,
    contrarian profits and lead-lag; 1992 Brock-Lakonishok-LeBaron,
    technical rules under the bootstrap; 1993 Jegadeesh-Titman,
    momentum; 2000 White, the reality check for data snooping; 2005
    Elliott-van der Hoek-Malcolm, pairs as an Ornstein-Uhlenbeck spread;
    2006 Gatev-Goetzmann-Rouwenhorst, pairs by distance; 2010
    Avellaneda-Lee, statistical arbitrage on PCA residuals; 2010
    Bertram, optimal entry and exit thresholds; 2012
    Moskowitz-Ooi-Pedersen, time-series momentum; 2013
    Asness-Moskowitz-Pedersen, value and momentum everywhere; 2014
    Frazzini-Pedersen, betting against beta; 2014
    Bailey-Borwein-López de Prado-Zhu, the probability of backtest
    overfitting; 2015 Leung-Li, mean reversion with a stop-loss; 2016
    Daniel-Moskowitz, momentum crashes; 2017 Moreira-Muir,
    volatility-managed portfolios.
  - `inflation` (not scheduled; keep, but it is the thinnest). Brigo
    and Mercurio's Part VI is six short chapters (read online), and
    only about half the draft is models; the rest is instruments and
    empirical findings. The alternative is two entries in existing
    domains: linkers and breakevens in `fixed_income`, Jarrow-Yildirim
    in `interest_rate_models`. Shiller's CPI is bundled. Draft: 1896
    Fisher, real and nominal rates (in `time_value`); 1981 index-linked
    gilts, the indexation lag and the real yield; 1997 TIPS, the index
    ratio and the deflation floor; 1998 breakeven inflation and its
    risk premium; 1999 Kazziha, forward CPI; 2003 Jarrow-Yildirim, the
    foreign-currency analogy; 2004 Belgrade-Benhamou-Koehler, a market
    model; 2005 Mercurio, zero-coupon and year-on-year swaps; 2005 the
    year-on-year convexity adjustment; 2005 inflation caplets and
    floorlets; 2006 Mercurio-Moreni, stochastic volatility; 2007
    seasonality in the CPI curve; 2008 limited price indexation; 2010
    Gürkaynak-Sack-Wright, the TIPS curve; 2014
    Fleckenstein-Longstaff-Lustig, the TIPS-Treasury puzzle; 2018
    D'Amico-Kim-Wei, the TIPS liquidity premium.
  - `insurance` (not scheduled; new, and the weakest fit: it is
    actuarial science more than quantitative finance). It is listed
    because McNeil, Frey and Embrechts's Sec. 13.2 and Kellison lead
    to it, and de Witt's annuity and Panjer's recursion are already
    in the package. Texts: Bowers et al., *Actuarial Mathematics*;
    Kellison. Draft: 1693 Halley, the life table; 1725 de Moivre,
    annuities on lives; 1825 Gompertz, the law of mortality; 1860
    Makeham, the age-independent term; 1875 Thiele, the reserve's
    differential equation; 1903 Lundberg, the ruin probability; 1930
    Cramér, the adjustment coefficient; 1932 Esscher, the transform;
    1967 Bühlmann, credibility; 1972 Bornhuetter-Ferguson, loss
    reserving; 1976 Brennan-Schwartz, equity-linked guarantees; 1981
    Panjer, the recursion (in `credit`); 1992 Lee-Carter, mortality
    forecasting; 1993 Mack, the chain ladder's standard error; 2000
    Wang, the distortion transform; 2006 Cairns-Blake-Dowd, two-factor
    mortality; 2006 Milevsky-Salisbury, guaranteed withdrawal
    benefits.

## Done

### Since 0.2.0

- B8 (2026-11-02): Hypothesis property tests (`tests/test_properties.py`
  in `options`, `monte_carlo`, `pde_methods` and `stochastic_volatility`)
  check Merton's no-arbitrage invariants on every European pricer: put-call
  parity for the closed forms, the four trees, the theta schemes, the heat
  and log-explicit grids, Heston ADI, COS, Carr-Madan, Lewis, the Heston,
  Merton and Hull-White series and Monte Carlo on common random numbers;
  a call rising in `S` and `T` and falling convexly in `K`; and American
  at least European for the trees, the PDE solvers and both
  approximations. Grid pricers are held to their derived time- and
  space-step error. The tests found three edge-case bugs in the American
  approximations, now fixed.
- B7 (2026-11-02): every domain has a `tests/test_reference_values.py`
  with at least five published values, each held to half a unit in its
  last printed digit (or a stated grid or Monte Carlo error). The 13 new
  files cite Hull, Haug, Fabozzi, Bodie-Kane-Marcus, Brealey-Myers,
  Glasserman, McNeil-Frey-Embrechts, Jorion, Cochrane, Thorp, MacKinnon,
  KPSS, Fang-Oosterlee, Lewis and in 't Hout-Foulon. For
  `interest_rate_models`, `risk` and `asset_pricing`, the existing Hull,
  Kupiec, Mehra-Prescott and Campbell-Cochrane tests moved into the new
  file. `market_microstructure` papers print few numbers, so four of its
  five tests pin each paper's closed form (Kyle, Glosten-Milgrom,
  Bertsimas-Lo, Obizhaeva-Wang) at hand-checkable inputs.
- B5 (2026-10-30): CI runs the test matrix on `windows-latest` for every
  Python from 3.10 to 3.15, and a Python 3.10 job pins numpy 1.24,
  scipy 1.11, matplotlib 3.6 and numba 0.58 (`11d5a8e`, in 0.2.0).
  scipy 1.10 warns on overflow in its non-central chi-squared and
  binomial functions, so the floor rose to 1.11; old scipy's Halton
  ignored a Generator seed's state, so `qmc_engine` now draws an integer
  seed. Making both jobs pass took four round-off fixes, one of them
  user-visible: `implied_volatility` now raises on every platform for a
  price within 16 ulps of a positive lower bound. Both jobs have been
  green on `main` since `f9b33e8`.

### 0.2.0 (2026-10-30)

- G1 (2026-10-30): released 0.2.0 to PyPI and GitHub, with Zenodo
  version DOI 10.5281/zenodo.23795067 in `CITATION.cff` and the README.
- C10 (2026-10-27): the API review before 1.0, written into
  CONTRIBUTING.md as "Public API conventions". Functions and classes
  each keep their job (a model with shared parameters is a class;
  pricers, estimators and tests are functions that take the model).
  One spelling per parameter: `n_sims`, `n_exercise`, `nobs`, `rtol`,
  `ci_level` and `frequency` became `n_paths`, `n_steps`, `n_obs`,
  `tol`, `confidence` and `freq` in 18 functions; PDE grids keep
  `n_space` and `n_time`. One name per result field: `p_value`, `n_obs`,
  `n_iter` and `converged` in 15 result classes. The old spellings are
  deprecated aliases (`renamed_parameter` and `deprecated_field` in
  `financialkit._deprecation`). All 14 domains now export their
  `plot_*` functions.
- E2 (2026-10-27): `financialkit.datasets` loads Shiller's monthly
  data, French's daily market, monthly factors and 25 size-value
  portfolios, and month-end FRED Treasury yields (about 800 KB of CSV)
  as frozen dataclasses of numpy arrays. `scripts/fetch_datasets.py`
  writes the CSVs with the standard library only, including a minimal
  reader for Shiller's binary `.xls`. Ported to real data: Mandelbrot's
  fat tails, Hill, GARCH, Shiller's excess volatility (ratio 4.1 on
  1871-1979), the equity premium (8.6% real, 1927-2025; the consumption
  moments are still Mehra-Prescott's), Fama-French on the 25 portfolios
  and yield-curve PCA. The Fama-French five-factor example is still
  synthetic.
- G2++ to swaptions (2026-10-27), the remainder of audit point 3:
  `interest_rate_models.g2pp_swaption` implements Brigo and Mercurio's
  one-dimensional swaption integral (2nd ed., Theorem 4.2.3), and
  `g2pp_calibrate` fits swaptions through it. The price agrees with
  payer-receiver parity to 1e-13, with Monte Carlo to within 4 standard
  errors and with Jamshidian under Hull-White when the second factor is
  silenced. A 4 x 3 swaption grid from a known model gives back all five
  parameters to 1e-4. New example
  `short_rate/plot_08_g2pp_swaption_calibration.py`.
- B6 (2026-10-27): the five tutorials are `.. plot::` blocks that the
  docs build runs, and `financialkit/tests/test_course_material.py` runs
  them too and compares each print with the `# ` lines under it. The
  quickstart notebook's prints carry the same lines and its code cells
  run in the same test. All 73 printed lines on the pages and 5 in the
  notebook were still right. Scaling `black_scholes_price` by 1.0001
  fails three tutorials and the notebook; the other two tutorials don't
  use it.
- E1 (2026-10-27): the bundled-data policy is in CLAUDE.md. Shiller's
  stock-market data, FRED constant-maturity Treasury yields and Ken
  French's factors ship as small CSVs under `financialkit/datasets/`.
  French's library states no licence, so only the trimmed factor series
  ship, with credit to French and CRSP. `scripts/fetch_datasets.py` is
  the only code that downloads. The author runs it by hand, offline from
  CI, and commits the CSVs. A README records each file's source, terms
  and retrieval date.
- D11 (2026-10-22): five `credit` breakthroughs, so the page has 22
  entries and ends in 2011. `swap_exposure` values a swap on
  `HullWhiteModel` paths by Longstaff-Schwartz regression of the
  realized cash flows on the short rate and the fixed coupon, and
  discounts along each path. The paths reprice the fitted curve to
  within 4 standard errors. Revalued exactly on the same paths, the
  discounted positive exposure at each payment date matches a Jamshidian
  payer swaption to within 4 standard errors. Over 12 seeds the
  regression matches the same swaptions to within 0.5 standard errors
  of the mean, so it is unbiased. On the payment dates `unilateral_cva`
  agrees with the Brigo-Masetti swaption strip. The full exposure grid
  gives about 10% more, because between payments the exposure still
  includes the coming coupon. With first-to-default weighting,
  `bilateral_cva` makes one side's DVA equal to the other's CVA to
  rounding. `funding_valuation_adjustment` lending at the own credit
  spread gives an FBA equal to the DVA to about lambda dt / 2. The ASB
  recursion matches enumeration of every default pattern exactly and
  Monte Carlo within 4 standard errors. `base_correlation` recovers an
  input skew to 1e-8, and `compound_correlations` finds two roots for a
  3-7% quote and none at three times that quote. The work also found
  and fixed an `OverflowError` in finite-pool `expected_tranche_loss`
  and `one_factor_loss_distribution` at high correlation (scipy's
  binomial at p near 1e-307).
- D10 (2026-10-22): seven `asset_pricing` breakthroughs, each with its
  own gallery example. 1982, Hansen: `gmm` (identity, two-step or
  iterated weighting by `least_squares`, Newey-West `S`, sandwich
  errors and the J test). It gives OLS with White's errors exactly, and
  in the example J follows chi-squared(9) with 7.2% size at 5% over 400
  samples. 1982, Hansen-Singleton: `hansen_singleton` recovers a Lucas
  tree's `(beta, gamma)` within 3 standard errors. A 6% unexplained
  premium forces beta 0.61 and gamma 40. 1988, Campbell-Shiller:
  `log_linear_return`, `campbell_shiller_rho` and
  `campbell_shiller_decomposition`. The linearisation error is 0.5% of
  the return's volatility, and the long-run coefficients differ by one.
  1999, Campbell-Cochrane: `CampbellCochrane` solves the
  price-consumption ratio as one linear system on a surplus grid. It
  reproduces their S-bar 0.057 and S_max 0.094 and a constant 0.94%
  riskless rate, and gives a 6.6% premium with a Sharpe ratio of 0.50 at
  gamma = 2. The Euler equations hold in simulation. 2004, Bansal-Yaron:
  `BansalYaron` solves the log-linear model as fixed points in the
  Campbell-Shiller constants. Simulated Euler equations hold for
  psi = 1.5 and 0.5, the log premium is 4.2% a year and the equity
  volatility 19%, and the premium collapses for psi < 1. 2015,
  Fama-French: `fama_french_five` from `two_by_three_portfolios`. In the
  example GRS rejects three factors (p = 2e-5) but not five, and HML is
  spanned by the other four. 2016, Harvey-Liu-Zhu: `adjusted_p_values`
  (Bonferroni, Holm, BH, BHY) and `t_hurdle`, which reproduces their
  3.78 Bonferroni hurdle for 316 factors. The page now has 24 entries
  and ends in 2016.
- D7 (2026-10-22): seven `time_series` breakthroughs, each with its own
  gallery example. 1960, Kalman: `kalman_filter` (prediction-error
  likelihood, NaN observations skipped) and the RTS smoother match direct
  Gaussian conditioning to 1e-9, and `fit_local_level` recovers the noise
  levels of an efficient price behind microstructure noise. 1980, Sims:
  `fit_var` is equation-by-equation OLS, with Cholesky impulse responses,
  FEVD, forecasts and a stability check; 92% of the true responses fall
  inside 90% bootstrap bands in the example. 1988, Johansen:
  `johansen_test` (trace and max-eigenvalue, no deterministic terms or an
  unrestricted constant, two to five series). Its MacKinnon-Haug-Michelis
  asymptotic critical values agree with a 4000-draw simulation at
  T = 1000 for every row, and the size tests hold at 5%. 1989, Hamilton:
  `hamilton_filter` and `kim_smoother` equal brute-force enumeration of
  all regime paths to 1e-10; `fit_markov_switching` (EM) classifies 97%
  of days. 1992, KPSS: `kpss_test` with the paper's Table 1 and the
  nominal size. 2002, Engle: `fit_dcc` (GARCH per series, then the
  correlation likelihood) and `simulate_dcc`. The DCC correlation's mean
  error is 0.016 against 0.109 for a 60-day rolling window. 2009, Corsi:
  `fit_har` beats an AR(1) out of sample on a three-component volatility
  cascade. The page has 26 entries.
- D8 (2026-10-22): four `risk` breakthroughs. `delta_gamma_var`
  inverts the characteristic function of the quadratic P&L (Rouvinez
  1997) by Gil-Pelaez with QUADPACK's Fourier integrator and matches
  the chi-squared closed form to 1e-9. On a short-option book hedged
  to 90% of its delta, the 99% VaR is 70 delta-normal, 690 by
  Cornish-Fisher, 645 exact and 617 by full revaluation.
  `liquidity_adjusted_var` adds the BDSS spread cost; on a simulated
  market whose spreads widen in sell-offs, market VaR has 100
  exceptions where 22.5 are expected, against 27 for LVaR.
  `acerbi_szekely_z1`/`z2`/`_test` reproduce the -0.70 5% critical
  value of Z2, and catch fat tails behind a correct VaR that Kupiec
  misses (75% power for Z1 against Kupiec's 7%).
  `frtb_expected_shortfall` cascades ten-day 97.5% ES over the five
  liquidity horizons. New examples `var/plot_07`, `var/plot_08`,
  `backtesting/plot_04` and `expected_shortfall/plot_04`; the page has
  21 entries.
- D12 (2026-10-22): `market_microstructure.systems.order_flow` holds
  the exponential Hawkes process (simulated by its cluster
  representation, fitted by maximum likelihood with Ozaki's recursion,
  checked by Ogata's compensator residuals), the Cont-Stoikov-Talreja
  book (exact event-by-event simulation, and the probability that the
  mid moves up next from the queues at a one-tick spread, solved as a
  sparse linear system rather than by the paper's Laplace transforms)
  and Cont-Kukanov-Stoikov order-flow imbalance. `obizhaeva_wang` gives
  the exact discrete optimal schedule (end blocks
  `X / (2 + (N - 1)(1 - e^{-rho T/N}))`), which tends to the paper's
  continuous solution. The simulated book's price moves match the
  predicted probability within four standard errors, and OFI explains
  63% of 200 interval price changes against 20% for trade imbalance. Its
  slope falls faster than the paper's 1/depth when the book deepens,
  and the example says so. The page has 20 entries.
- D9 (2026-10-22): three `portfolio` entries, each with a gallery
  example. `fundamental_factor_covariance` is Rosenberg's (1974)
  fundamental factor model: weighted cross-sectional regressions per
  period, fixed or time-varying exposures, and a `FactorRiskResult` that
  splits a portfolio's variance into factor and specific parts. With 100
  stocks and 120 months its minimum-variance portfolio forecasts its own
  risk to within 4%, where the sample covariance's forecasts 6% and
  delivers 37%. `robust_portfolio` is Goldfarb and Iyengar's (2003)
  worst-case mean-variance problem with a box around the means and
  F-norm balls around the factor loadings, solved by SLSQP on split
  long/short weights; the tests build the worst-case inputs and check
  that they attain the reported moments. `garleanu_pedersen` returns
  Gârleanu and Pedersen's (2013) closed-form policy, which matches value
  iteration on the Bellman equation to 1e-8; in the example it beats
  trading any fixed fraction of the way to Markowitz (0.99 against 0.81
  bp a day). The page has 21 entries.
- D2 (2026-10-22): five `options` entries, each with a gallery example.
  `bjerksund_stensland` (1993) reproduces Haug's 5.2704 and stays below
  a 3000-step tree. `discrete_dividend_price` is Haug-Haug-Lewis (2003)
  by nested Gauss-Legendre quadrature split at the kinks: exact for a
  dividend at expiry, and within Monte Carlo error for three dividends.
  `vanna_volga_price` and `vanna_volga_smile` (Castagna-Mercurio 2007)
  reproduce the pillar quotes. `implied_volatility(method="jaeckel")`
  runs Jäckel's "Let's be rational" (2015) on the whole array, with a
  median round-trip error of 0 and a worst of 3e-15 after two
  iterations on out-of-the-money options. `bachelier_implied_volatility`
  covers the 2020 negative oil futures.
- D3 (2026-10-22): three `interest_rate_models` breakthroughs, each with
  its own example. 1989, Richard-Roll: `richard_roll_cpr` (refinancing
  S-curve, seasoning, seasonality, burnout) and `mbs_price`, a monthly
  pass-through simulated along any one-factor short-rate model with its
  10-year yield as the refinancing rate; with a constant CPR it matches
  the present value on the curve within four standard errors, and on
  Hull-White paths the price is concave around today's rates.
  1994, Hull-White trinomial tree: `hull_white_tree` reproduces Hull's
  three-step example (Sec. 32.7: alpha 3.824/5.205/6.252%, Q and the
  edge probabilities), reprices the curve to 1e-12, and a bond callable
  once converges to Jamshidian's European price (2.5e-5 at 640 steps);
  `callable_bond_price` and `option_adjusted_spread` value Bermudan
  callables and invert for the OAS. The example is
  `curve_fitted/plot_06_callable_bond_oas.py`, since C4 took `plot_05`.
  2019, Lyashenko-Mercurio: `fmm_caplet_price` (Black or Bachelier with
  variance `sigma^2 (T_{j-1} + tau/3)`, or the forward-looking caplet,
  which equals `cap_floor_price`'s), `simulate_fmm_rate` with exact
  variance steps, and `fmm_volatility_decay`; simulation matches the
  caplets within four standard errors, and compounded Hull-White short
  rates recover the curve forward.
- D1 (2026-10-22): four `fixed_income` breakthroughs, each with its own
  gallery example. 1977, Treasury bond futures: `conversion_factor`
  (quarterly or monthly rounding), `cheapest_to_deliver` and
  `treasury_futures_price` reproduce Hull's 1.4623, 1.2199, the
  2.69/1.87/2.12 delivery costs and the 71.79 futures price (9th ed.,
  Sec. 6.2). 1985, PSA: `psa_cpr`, `single_monthly_mortality` and
  `mbs_cash_flows` reproduce Fabozzi's $400m pass-through to the dollar
  in month 1 (2,500,000 interest, 267,535 scheduled principal, 267,470
  prepaid). 2010, Piterbarg: `bootstrap_multi_curve` strips OIS with
  `bootstrap_par_curve` and the forecasting curve node by node
  (`bootstrap_forecast_curve`), returning a `MultiCurve` that reprices
  both input sets to 1e-10 and reduces to the par yield with one curve.
  2018, SOFR: `compounded_in_arrears` with ARRC lookback, observation
  shift and lockout on a weekend-plus-holidays calendar, and
  `overnight_forwards`, whose compounded rate equals the curve's simple
  forward to 1e-12. D3's Richard-Roll entry can build on
  `mbs_cash_flows`.

- D6 (2026-10-22): `stochastic_volatility.SSVISurface` is Gatheral and
  Jacquier's SSVI with power-law or Heston-like curvature, checks their
  calendar (Theorem 4.1) and butterfly (Theorem 4.2) conditions, and
  turns its slices into raw SVI; `ssvi_surface` fits it with the
  no-arbitrage bounds built into the parameters, and the fits pass
  Durrleman's test on every slice. `systems/rough.py` holds the
  fractional kernels, here and not in `integrators`: the
  Bayer-Friz-Gatheral joint covariance for exact Cholesky sampling, the
  hybrid scheme (kappa = 1, FFT convolution) and the Riemann sum, plus
  `RoughBergomiModel`, `rough_bergomi_paths` and
  `rough_bergomi_mc_price`. Davies-Harte `fbm_paths` and
  `volatility_roughness` cover the 2018 entry. Hybrid variance is within
  1% of t^(2H) at H = 0.07 (the Riemann sum loses half of it), and the
  rough Bergomi skew scales as tau^-0.39 against H - 1/2 = -0.43. The
  2018 paper is by Gatheral, Jaisson and Rosenbaum; this item's old
  title said "Jaillet".
- D5 (2026-10-22): `pde_methods.utils.splitting.adi_march` steps a
  two-factor operator split by the Douglas, Craig-Sneyd, modified
  Craig-Sneyd or Hundsdorfer-Verwer scheme. `CraigSneydADI` prices
  two-asset payoffs with it, and on Margrabe's exchange option it
  measures order 1.0 in time for Douglas and for Peaceman-Rachford's
  explicit mixed term against 2.0 for Craig-Sneyd. `HestonADI` solves
  the Heston PDE on in 't Hout and Foulon's non-uniform grids. Against
  Heston's formula its error is about 1.5 cents on a 50 x 25 grid for
  their cases A-D and under half a cent on 100 x 50; on Andersen's
  Feller-violating Case I it is 0.4 cents on 200 x 100. New 1988 and
  2010 history entries and examples `multi_factor/plot_02_craig_sneyd.py`
  and `multi_factor/plot_03_heston_adi.py`; the page has 18 entries.
- D4 (2026-10-22): `monte_carlo.lmm_swaption_greeks` simulates Giles
  and Glasserman's one-factor LIBOR market model (Euler steps in log
  rates under the spot measure) and returns a payer-swaption book's
  price with its delta and vega to every forward rate in an `LMMGreeks`,
  by the adjoint sweep or by forward-mode tangents. The two agree to
  rounding and match central differences on common random numbers to
  1e-7. On their test case (80 quarterly rates, 15 swaptions) the
  forward mode is about 50 times slower than the adjoint, and the gap
  grows linearly in the number of rates. New 2006 history entry and
  example `greeks/plot_03_adjoint_greeks.py`; the page has 19 entries.
- B9 (2026-10-22): `docs.yml` builds without numba and then runs
  `docs/check_gallery_times.py`, which reads `sg_execution_times.rst` and
  fails listing every example over 5 s. A no-numba build with a
  `time.sleep(6)` example failed on exactly that example; the other 242
  pass, the slowest at 2.25 s.
- B11 (2026-10-22): `.github/workflows/linkcheck.yml` runs
  `make linkcheck` every Monday without executing the gallery. A local
  run is green: 69 external links work, and the only two failures were
  false alarms, now skipped in `conf.py` (the JupyterLite `lite/` path,
  which exists only in the html build, and GitHub's JavaScript heading
  anchors). No publisher refused the checker, so `linkcheck_ignore`
  names none yet.
- A1 (2026-10-21): the SEO work is committed (`03d6614`): sitemap,
  OpenGraph metadata and a "Related toolkits" rubric, with
  `sphinx-sitemap` and `sphinxext-opengraph` in the `docs` extra. The
  README badges stay on badgen. The working tree is clean.
- B10 (2026-10-21): `benchmarks/bench_njit.py` times the CRR and
  trinomial trees, PSOR, Brennan-Schwartz, Longstaff-Schwartz and the
  Euler and Milstein SDE kernels with numba and in a child process where
  `import numba` fails, checks that both give the same numbers, and
  writes the table on `docs/source/benchmarks.rst`. PSOR is about 35x
  faster with numba and Brennan-Schwartz about 10x. The trees and
  Longstaff-Schwartz have no `@njit` kernel, and the SDE kernels, which
  are vectorised over paths, are no faster compiled (0.8-0.9x).
- C8 (2026-10-21): `time_value.coupon_schedule` generates dates with
  short or long front or back stubs and the end-of-month rule;
  `adjust_date`, `is_business_day` and `settlement_date` roll on a weekend
  calendar plus user-supplied holidays. Bonds (`bond_cash_flows`,
  `bond_price`, `clean_price`, `bond_accrued_interest`) and all three swap
  functions accept a schedule. A bond with a short first coupon reproduces
  the SIA formula and Excel's `ODDFPRICE` value of 113.597717 and its
  `ODDFYIELD` of 7.72% on 30/360. A long first coupon matches the SIA
  formula, and ISDA's 1998 ICMA examples (0.5, 0.41096, 0.91576) and
  Hull's Treasury and corporate accruals (3.3696, 3.3889) hold.
- C9 (2026-10-21): `implied_volatility` solves the whole array at once
  by a safeguarded Newton iteration on the log price, started at
  Manaster and Koehler's inflection point and bisecting whenever a step
  leaves its per-element bracket. A 100 × 100 surface takes about 3 ms
  against 155 ms for the `brentq` loop, which stays as
  `method="brentq"`, and the two agree to `DEFAULT_ATOL`; the benchmark
  is in `options/tests/test_implied_vol.py`. Newton is the more
  accurate of the two on deep out-of-the-money prices. The `method`
  argument is where D2's Jäckel solver plugs in.
- C7 (2026-10-21): `financialkit/_validation.py` holds `positive`,
  `nonnegative`, `finite`, `in_interval`, `one_of` and `option_type`. Every
  sign, interval and choice check in `options`, `exotic_options` and
  `interest_rate_models` goes through it, so each raises
  `"<name> must be positive, got <first bad value>"` and the like;
  `financialkit/tests/test_validation.py` checks 17 pricers across the
  three domains against the exact message. Relational checks (`T1 < T2`,
  `L < U`) and those whose message points to another function stay as
  they were.
- C6 (2026-10-21): `options.bump_greek(pricer, wrt, *args, **kwargs)` takes
  a central finite difference of any pricer in any named input, or in an
  attribute of a model argument (`"model.v0"`, bumped on a copy). A pair
  of names gives gamma, volga or vanna. A pricer that takes `rng` gets
  one integer seed for every evaluation, so Monte Carlo bumps share their
  random numbers. `finite_difference_greeks` is now built on it and gives
  the same numbers. Tests compare it with `black_scholes_greeks` to 1e-6
  and with `pathwise_greeks` on the same normals to within 0.05 standard
  errors. Heston vega in `v0` (Fourier and QE Monte Carlo) and the
  closed-form and Monte Carlo barrier deltas are one call each.
- C5 (2026-10-21): `stochastic_volatility.SVISurface` holds one raw SVI
  slice per expiry in log-forward-moneyness, linear in total variance
  between expiries and flat in implied vol outside them, which keeps a
  calendar-free set of slices calendar-free. `svi_surface` fits it from
  quotes. Butterfly arbitrage is Durrleman's `g` on a grid plus Lee's
  bound `b(1 + |rho|) <= 2`, flagged on Vogt's slice (Gatheral-Jacquier,
  Example 3.1); calendar arbitrage is a negative `w` increment.
  `SVISurface.local_vol` feeds the surface's call prices to
  `dupire_local_vol`. In the test, Crank-Nicolson on Dupire's forward
  equation with that local vol reprices the Heston-generated input
  quotes (3 expiries, strikes 70-130) to within 0.1 vol points. D6's
  SSVI was not scheduled, so the slices are raw SVI.
  `pde_methods.black_scholes_operator` now documents and types an
  array `sigma` (one local vol per interior node).
- C2 (2026-10-21): `longstaff_schwartz`, `barrier_option_mc`,
  `arithmetic_asian_mc` and `lookback_option_mc` take `paths=` and
  `discount=` through one helper, `exotic_options.utils.numerics.spot_paths`,
  which simulates GBM when no paths are given and otherwise checks that
  the paths start at `S` and the discount factors start at 1. Tests
  check that GBM paths passed in reproduce the default prices to the last
  bit (estimate, standard error and exercise boundary), and that discount
  factors replace the constant rate. `sigma` became optional, since only
  GBM, the bridge and the Asian geometric control need it. With supplied
  paths the Asian control is off unless asked for, and Longstaff-Schwartz
  treats the paths as independent for its standard error. The example
  *Longstaff-Schwartz on Heston paths* prices an American put on QE paths
  above the closed-form European put and below the Black-Scholes American
  put. The regression uses the spot only, so the price on a two-factor
  model is a lower bound.
- C4 (2026-10-21): `interest_rate_models.hull_white_calibrate` fits
  `(a, sigma)` to Black cap or swaption vols and `g2pp_calibrate` fits
  G2++ to caps, with `model_implied_vols` and a `ShortRateCalibration`
  result. Round-trip tests recover Hull-White from caps and from
  swaptions, and G2++ from a 20-maturity cap strip, to 1e-6. G2++ is not
  fitted to swaptions: `jamshidian_swaption` needs one factor, so that
  would need Brigo-Mercurio's two-factor swaption integral. New example
  `curve_fitted/plot_05_hull_white_calibration.py`.
- C3 (2026-10-21): `stochastic_volatility.fourier_calibrate` fits any
  characteristic-function model to prices or implied vols across strikes
  and maturities by vega-weighted `least_squares`, returning a
  `FourierCalibration` with the fitted model, parameters, residuals and
  RMSE in vol points. From a distant start, Heston, Bates, variance gamma
  and Kou recover the parameters that generated their prices to 1e-6
  (the fit reaches about 1e-9) in under 0.2 s each. A parameter vector
  the model rejects is penalised at a hundred vol points rather than
  crashing the fit. The second Heston example, *Calibrating Heston to a
  smile*, also fits noisy quotes to their 0.2 vol point noise level.
- C1 (2026-10-21): every `credit` function that discounts takes `r` as
  a number or a `fixed_income` `YieldCurve`, through one helper,
  `credit.utils.discount_factors`. Recovery of face value integrates
  the curve with `quad_vec`. Merton, its calibration and KMV use the zero
  rate to `T`, which is exact for deterministic rates. Tests pin the
  0.1.0 numbers for both a float and a `FlatCurve`, check the CDS legs
  on a bootstrapped par curve against quadrature, and check that an
  upward-sloping curve lowers the par spread of a rising hazard curve and
  raises that of a falling one. Leland (perpetual debt, stationary)
  keeps a flat `r` by design.
- B4 (2026-10-21): CI's no-numba job runs with `--cov-fail-under=100`.
  The premise was stale: 14 subpackages besides `fixed_income` and
  `interest_rate_models` were below 100%, about 207 lines in all. All of
  them are now covered by real tests: published or closed-form values,
  parity at extreme strikes, curves repriced, and validation errors
  matched by message. Two of these tests found bugs, both now fixed. The
  Hull-White moments cancelled catastrophically just above
  `xi^2 T = 1e-4`. Black-Derman-Toy looped forever on a non-positive
  forward rate and now uses an exact bracket. The only exclusion is the
  numba-present branch of `_jit.py`, which can't run in that job.
- B2.stochastic_volatility (2026-10-21): all 17 gallery examples assert
  what they illustrate (Fang and Oosterlee's VG values to 1e-8, Kou's
  9.14732, Andersen's 13.0847, Lewis matching Heston's two integrals,
  COS converging exponentially except on the kinked density, the
  Hull-White series breaking down at xi^2 T = 1.44, Bates's extra skew
  washing out by three years, QE unbiased from four steps a year,
  simulations within three standard errors of the closed forms); the
  slowest takes 0.9 s in the docs build. This was the last domain, so B2
  is done: every gallery example in the package asserts its claim.
- B2.asset_pricing (2026-10-21): all 17 gallery examples assert what
  they illustrate (zero SML and zero-beta pricing errors, GRS's 5% size
  within three binomial standard errors and its rejection of the CAPM but
  not Fama-French, Lucas's log premium of gamma sigma^2 and the Euler
  equation within three standard errors, Mehra and Prescott's 0.35%, only
  gamma = 25 inside the Hansen-Jagannathan bound, Harrison-Kreps's
  arbitrage, Modigliani-Miller's constant WACC, Shiller's violated bound);
  the slowest takes 0.7 s in the docs build.
- B2.risk (2026-10-21): all 17 gallery examples assert what they
  illustrate (Kupiec's power on one year and four, the Basel zones and
  binomial probabilities, Christoffersen rejecting the constant VaR,
  Kendall's tau unmoved by the marginals, VaR failing subadditivity only
  between 92% and 96%, Euler contributions summing to the closed forms,
  POT VaR within 15% of the truth out to 99.99%, filtered historical
  simulation passing conditional coverage where plain historical fails);
  the slowest takes 1.2 s in the docs build.
- B2.portfolio (2026-10-21): all 18 gallery examples assert what they
  illustrate (He and Litterman's equilibrium returns, SLSQP on Merton's
  hyperbola, Tobin separation, equal and budgeted risk contributions,
  CPPI's closed form and gap risk, simulations within three standard
  errors); the slowest takes 2.5 s, with numba or without.
- A3 (2026-10-21): every closed-form pricer and Greek in `options`,
  `exotic_options` and `interest_rate_models` returns its limit or raises
  `ValueError` at `T = 0`, `sigma = 0`, `K = 0`, negative rates and
  negative `S`; `tests/test_degenerate_inputs.py` in each domain checks
  every pricer at every limit, the riskless limits against the payoff of
  the path `S e^{bt}`. It also found and fixed the sign of the gap put.
- B2.exotic_options (2026-10-21): all 17 gallery examples assert what
  they illustrate (Haug's printed values, in-out and compound parity, Monte
  Carlo within 4 standard errors of each closed form and of
  Longstaff-Schwartz's Table 1, the BGK shift against discrete monitoring);
  the slowest takes 0.4 s in the docs build without numba.
- B2.pde_methods (2026-10-21): all 16 gallery examples assert what they
  illustrate (prices against Black-Scholes, Margrabe, the method of images
  and a CRR tree; observed orders of 1 and 2; the explicit scheme stable
  below its limit and blown up above it; Rannacher's gamma within 1e-3);
  the slowest takes 1.8 s in the docs build without numba.
- B2.interest_rate_models (2026-10-21): all 16 gallery examples assert
  what they illustrate (Monte Carlo within 3 standard errors of the closed
  form, cap-floor and swaption parity, Hull's printed values, the HJM
  drift condition); each still runs in under 2 s without numba.
- B7.options (2026-10-21): `options/tests/test_reference_values.py` pins
  seven Haug, 2nd ed., values; B7 stays open for the other domains.
- A4 (2026-10-21): `fixed_income.bond_accrued_interest`,
  `exotic_options.annualized_realized_variance` and
  `fixed_income.plot_discounted_cash_flows` (built on
  `time_value.plot_cash_flows`) replace the clashing names, which remain
  as deprecated aliases; each docstring names its counterpart.
- A2 (2026-10-21): `implied_volatility` raises for `T <= 0`, caps its
  bracket and has regression tests for `T = 0`, the bounds and deep
  out-of-the-money options.
- Five tutorials, the quickstart notebook in Colab and JupyterLite, and
  the `outreach/` drafts.
- B1 (2026-10-21): `financialkit/tests/test_history_conventions.py` checks
  every history page's dated, chronological entries, their
  *Implementation:* lines and minigalleries, and that every gallery
  example exists and is linked from exactly one entry.
- B3 (2026-10-21): `filterwarnings = ["error"]` in `pyproject.toml`; the
  suite and the doctests were already warning-free with numba, with
  `NUMBA_DISABLE_JIT=1` and with numba not installed, so nothing is
  allow-listed.

### 0.1.0 (2026-10-10)

- Scaffold cloned from mathematicskit: CI, docs, gallery, history pages,
  JupyterLite, release workflow, `constants`, `_jit` and `integrators`.
- All 14 domains, built one per session in the order above.
- GitHub repository and Pages, PyPI trusted publishing, the Zenodo
  version DOI and badge, the Codecov token.
