<div align="center">
  <img alt="" width="60" height="50" src="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/logo.svg">

# Unfold for Python

`unfold-py` turns option bids and asks into an arbitrage-free price surface and a risk-neutral distribution for each expiry. It runs on [unfold-core](https://docs.rs/unfold-core) with no third-party Python runtime dependencies.

[![PyPI](https://img.shields.io/pypi/v/unfold-py?style=flat-square&label=PyPI)](https://pypi.org/project/unfold-py/)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square)](https://www.python.org/downloads/)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-586474?style=flat-square)](https://github.com/everett-labs/unfold/blob/main/LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/everett-labs/unfold/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/everett-labs/unfold/actions/workflows/ci.yml)

</div>

![Call and put bids and asks imply a 120-day forward of $98.59 and a 25.8% risk-neutral probability of finishing below $90.](https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/option-chain.png)

## Installation

```sh
pip install unfold-py
```

Prebuilt wheels support CPython 3.9+ on Linux, macOS, and Windows. Import as `unfold_py`.

## Quick start

```python
from unfold_py import call, put, unfold

fit = unfold({
    "spec": {"exercise": "european", "underlying": "spot", "settlement": "linear"},
    "tick": 0.01,
    "expiries": [{
        "maturity": 90 / 365,
        "quotes": [
            call( 90, 10.55, 10.65), put( 90,  0.65,  0.75),
            call( 95,  6.77,  6.87), put( 95,  1.82,  1.92),
            call(100,  3.90,  4.00), put(100,  3.90,  4.00),
            call(105,  1.99,  2.09), put(105,  6.94,  7.04),
            call(110,  0.89,  0.99), put(110, 10.79, 10.89),
        ],
    }],
})

e = fit.surface.expiries[0]
e.forward                                    # 100.00
e.zero_rate                                  # 0.0408
e.atm_iv                                     # 0.2015

k = 102.5
e.prices([("call", k), ("put", k)])          # [2.88, 5.36]
e.iv(k)                                      # 0.2014
e.total_variance(k)                          # 0.01000
c25 = e.smile_at_delta("call", 0.25)         # strike=107.50, iv=0.2011
bg = e.black_greeks("call", k)               # delta=0.4219, gamma=0.0391, vega=19.43
sg = e.surface_greeks("call", k)             # sticky_moneyness_delta=0.4232
dg = e.dual_greeks("call", k)                # delta=-0.3806, gamma=0.0368

mf = e.model_free_variance()
mf.vol                                       # 0.2018
mf.tail_share                                # 0.1536

d = e.distribution
d.density(e.forward)                         # 0.0396
d.cdf(90)                                    # 0.1591
d.prob_above(k)                              # 0.3845
d.normalized().prob_between(0.9, 1.1)        # 0.6839
d.quantile(0.50)                             # 99.51
d.mode()                                     # 98.11
d.condition(high=90).mean()                  # 85.56

short = fit.surface.interpolate_expiry(45 / 365)
short.forward                                # 99.50
short.smile_at_delta("call", 0.25).strike    # 104.61
short.model_free_variance().vol              # 0.2017

grid = e.evaluate(
    [95, 100, 105],
    fields=["iv", "black_call_delta", "density"],
    basis="spot",
)
grid["iv"]                                   # [0.2015, 0.2015, 0.2012]
grid["black_call_delta"]                     # [0.7132, 0.5199, 0.3305]
grid["density"]                              # [0.0375, 0.0396, 0.0331]

fit.audit.passed                             # True
fit.diagnostics.quote_fit.inside_spread_pct  # 100.00
fit.diagnostics.confidence.level             # "informational"
```

Run [quickstart.py](https://github.com/everett-labs/unfold/blob/main/bindings/python/examples/quickstart.py).

## Python conventions

- **Contracts & inputs** — Use plain dicts. Write `ContractSpec` values from the [supported contracts table](https://github.com/everett-labs/unfold#supported-contracts) as `snake_case` strings.
  `premium_style` defaults to `"upfront"`. Maturities are in years, rates and IVs are decimals, and unavailable values are `None`.
  One-sided quotes such as `call(90, bid=10.55)` are supported.
- **Quote coverage** — `e.quoted_strike_range` spans the strikes with selected two-sided quotes, and `d.quoted_mass` gives the fitted probability of finishing in that range.
- **Model-free variance** — `e.model_free_variance()` computes annualized continuous-strike log-contract variance (`variance`, `vol`, `quoted_vol`, `tail_share`, and `breakdown` with `quoted`, `left_tail`, `right_tail`) from the European-equivalent distribution; `e.model_free_variance_in(low=..., high=...)` restricts the strike strip. Both methods also work on `surface.interpolate_expiry(t)` (e.g. `30 / 365` for a 30-day VIX-style measure under the surface's variance clock).
- **Delta smiles & Greeks** — `smile_at_delta`, `strike_for_delta`, and `iv_at_delta` invert signed Black deltas (positive for calls, negative for puts) against strict European-equivalent IV. `black_greeks` returns fixed-IV Black/BSM sensitivities (`delta`, `gamma`, `vega`, `theta`, `vanna`, `volga`, `premium_adjusted_delta`); `surface_greeks` returns IV-independent sticky-moneyness `sticky_moneyness_delta` and `sticky_moneyness_gamma`; `dual_greeks` returns strike derivatives of `european_price` in native contract units. Pass keyword-only `basis="forward"` (default), `"discounted_forward"`, or `"spot"` where supported by the contract. All six scalar methods work on both `Expiry` and `InterpolatedExpiry`, and `Expiry.evaluate(..., fields=[...], basis=...)` adds 16 optional Greek columns.
- **Futures deliveries** — Set `delivery` to the same nonblank string on expiries for the same futures contract. Each omitted or `None` delivery is independent. Read `e.delivery` or `surface.carry.deliveries` in maturity order.
  For multiple expiries, `fit.audit.calendar.checked_pairs` counts comparisons within deliveries and `skipped_pairs` counts adjacent transitions between them. With no comparisons, `passed` and `max_violation` are `None`.
- **Carry & American options** — See [carry.py](https://github.com/everett-labs/unfold/blob/main/bindings/python/examples/carry.py) for `surface.carry.dividends`, `early_exercise_premium`, and `pricer(min_tree_steps=...)`.
  Supply optional `rate_curve` (`[{"maturity": ..., "zero_rate": ...}]`) on upfront linear chains and `declared_dividends` (`[{"ex_time": ..., "amount": ...}]`) on linear American spot chains as soft carry priors; omit or pass `None` / `[]` for reference-free calibration.
  Between expiries, use `surface.carry.interpolate(t)` for forwards and rates or `surface.interpolate_expiry(t)` for European prices.
  Both `Expiry` and `InterpolatedExpiry` expose `distribution`, `atm_iv`, and `atm_total_variance` as properties and support `iv(strike)` and `total_variance(strike)`.
- **Fit config, confidence & checks** — `config={...}` overrides defaults. `anchor=prev.surface` requires the same underlying, a matching contract spec, and a positive `spline.anchor_weight`.
  Read `fit.diagnostics.confidence` (`level`, `reasons`, `suspect_strike`, `sensitivity`) alongside `fit.audit` to distinguish weak carry identification or raw-quote conflicts from arbitrage checks.
  Use `audit_surface(surface, chain)` and `score_quotes(surface, chain)` to recheck any surface.
- **Snapshots** — Save `surface.to_snapshot()` as JSON and pass the decoded dict to
  `Surface.from_snapshot(snapshot)`. Restoration validates schema v1 without refitting or running a full audit. Fit reports are excluded.
- **Types** — The package includes `py.typed`, type stubs and dataclass docstrings.
- **Errors** — `UnfoldError` exposes `kind`, `message`, and `causes`. Its subclasses are
  `InvalidInputError` (`ValueError`), `InsufficientQuotesError` (`ValueError`), and `SolverError` (`RuntimeError`).
  `expiry_indices` is a tuple of the affected zero-based positions in the original
  `chain["expiries"]`, sorted and deduplicated. The tuple is empty for whole-chain errors,
  query errors, and input the Python binding rejects before core validation.

## Building from source

With CPython 3.9+ and Rust 1.85+, run these commands from the root of [everett-labs/unfold](https://github.com/everett-labs/unfold).

```sh
cd bindings/python
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'maturin>=1.16,<2'
maturin develop --release
```

See the [bindings guide](https://github.com/everett-labs/unfold/blob/main/bindings/README.md) for cross-language checks and releases.

## License

Unfold is licensed under the [Apache License, Version 2.0](https://github.com/everett-labs/unfold/blob/main/LICENSE).
