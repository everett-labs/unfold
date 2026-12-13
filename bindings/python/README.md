# Unfold for Python

[![PyPI](https://img.shields.io/pypi/v/unfold-py?style=flat-square&label=PyPI)](https://pypi.org/project/unfold-py/)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square)](https://www.python.org/downloads/)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-586474?style=flat-square)](https://github.com/everett-labs/unfold/blob/main/LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/everett-labs/unfold/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/everett-labs/unfold/actions/workflows/ci.yml)

`unfold-py` turns raw option bid/ask spreads into an arbitrage-free price surface.
Use one fit to price unquoted strikes, recover implied volatility and carry, estimate
cash dividends, and query the risk-neutral distribution at each expiry. With paired
calls and puts, Unfold can infer forwards and discount factors from the quotes.

The Rust engine [unfold-core](https://docs.rs/unfold-core) does the numerical work.
The Python package has no third-party runtime dependencies.

![Call and put spreads imply a 120-day forward of 98.59 and a 25.8% risk-neutral probability of finishing below 90.](https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/option-chain.png)

## Installation

```sh
pip install unfold-py
```

Prebuilt wheels are available for CPython 3.9+ on Linux, macOS, and Windows.
Import the package as `unfold_py`.

## Quick start

Fit five European call–put pairs with 90 days to expiry. The quotes below are the
same ones used in [quickstart.py](https://github.com/everett-labs/unfold/blob/main/bindings/python/examples/quickstart.py).

```python
from unfold_py import OptionChain, call, put, unfold

chain: OptionChain = {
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
}

fit = unfold(chain)
e = fit.surface.expiry(0)
assert e is not None
```

The fitted forward is 100. Price a call and a put at **102.5**, halfway between two
quoted strikes. The comments show rounded results.

```python
print(f"{e.forward:.2f}")                        # 100.00
print(f"{e.zero_rate:.2%}")                      # 4.08%
print(f"{e.atm_iv:.2%}")                         # 19.98%

k = 102.5
c, p = e.prices([("call", k), ("put", k)])
print(f"{c:.6f}, {p:.6f}")                       # 2.853987, 5.328987
print(f"{e.iv(k):.2%}")                          # 20.00%
print(f"{e.total_variance(k):.5f}")              # 0.00986
```

What probability does the market imply for finishing above that strike?
Use the same expiry to query the terminal price distribution.

```python
d = e.distribution
print(f"{d.density(e.forward):.4f}")             # 0.0423
print(f"{d.cdf(90):.2%}")                        # 15.46%
print(f"{d.prob_above(k):.2%}")                  # 37.88%
print(f"{d.normalized().prob_between(0.9, 1.1):.2%}")  # 69.25%
print(f"{d.quantile(0.50):.2f}")                 # 99.56
```

For a chart or table, sample a grid in one call. Check the surface audit and
the fit to the input spreads separately.

```python
grid = e.sample([95, 100, 105], fields=["iv", "density"])
print(grid["strike"])                            # [95.0, 100.0, 105.0]
print([round(x, 4) for x in grid["density"]])    # [0.0373, 0.0423, 0.0336]

if fit.audit is not None:
    print(fit.audit.passed)                      # True
metrics = fit.diagnostics.quote_fit
print(metrics.n_evaluated_quotes)                # 10
print(f"{metrics.inside_spread_pct:.1f}%")       # 100.0%
```

## Supported contracts

Use one row of this table for the chain's `spec` dictionary. The column headings
are the `ContractSpec` keys. You can omit `premium_style` when it is `"upfront"`.

| Market example | `exercise` | `underlying` | `settlement` | `premium_style` |
| --- | --- | --- | --- | --- |
| US equity options | `"american"` | `"spot"` | `"linear"` | `"upfront"` |
| SPX and European-style ETF options | `"european"` | `"spot"` | `"linear"` | `"upfront"` |
| VIX, CFFEX index options, linear crypto | `"european"` | `"futures"` | `"linear"` | `"upfront"` |
| American options on futures | `"american"` | `"futures"` | `"linear"` | `"upfront"` |
| Daily-margined European options on futures | `"european"` | `"futures"` | `"linear"` | `"futures_style"` |
| Daily-margined American options on futures | `"american"` | `"futures"` | `"linear"` | `"futures_style"` |
| Inverse crypto options | `"european"` | `"spot"` | `"inverse"` | `"upfront"` |

## Input conventions

Inputs are ordinary dictionaries with type hints. Use positive, finite numbers
for prices, strikes, ticks, and maturities. Linear premiums are in quote currency,
inverse premiums in units of the underlying. Express each tick in premium units.

| Dictionary | Required fields | Optional fields |
| --- | --- | --- |
| `OptionChain` | `spec`, default `tick`, and an iterable of `expiries` with distinct maturities | `spot_ref` in strike units to guide carry estimation, instrument `label` |
| `ExpiryQuotes` | `maturity` in years and an iterable of `quotes` | Unique nonblank `label`, `public_forward` in strike units for futures or inverse contracts |
| `Quote` | `kind` (`"call"` or `"put"`), `strike`, and at least one of `bid` or `ask` | Per-quote `tick` override, display `label` |

Each expiry can have one call and one put per strike. When both sides are
available, the bid must be at or below the ask. The `call()` and `put()` helpers
also accept one-sided quotes such as `call(90, bid=10.55)` and `put(90, ask=0.75)`.
Omit a missing side or pass `None`.

Rates and annualized implied volatilities (IVs) are decimals, so `0.20` means 20%.
Check for `None` before formatting values that may be unavailable on your chain.

## API overview

### Fit and Surface

`unfold(chain)` returns a `Fit` with a read-only `surface`, fit `diagnostics`,
and an optional `audit`. Python uses the default settings of
[unfold-core](https://docs.rs/unfold-core). Custom `FitConfig` settings and
anchored fits are available through the Rust API.

| On `fit.surface` | Result |
| --- | --- |
| `expiries` | A fresh list of `Expiry` objects in increasing maturity order. |
| `expiry(index)` | A zero-based lookup. Negative or out-of-range indices return `None`. |
| `expiry_by_label(label)` | An exact, case-sensitive match, or `None` if the label is absent. |
| `carry` | A `CarryCurve` snapshot across maturities. |
| `spec` | The resolved `ContractSpec`, including `premium_style`. |
| `quote_selection` | The applied quote selection rule, `"all"` or `"otm_only"`. |

### Expiry and Pricer

Each `Expiry` has a `label`, `maturity`, and `forward`. Inspect `carry_source` to see
how the forward was obtained. Upfront linear contracts expose `discount_factor`,
`prepaid_forward`, and the continuously compounded `zero_rate`. Linear spot
contracts also expose `implied_yield`, including discrete dividends.

The first four methods below work on both `Expiry` and `Pricer`. An `OptionKind`
is either `"call"` or `"put"`.

| Method | Result |
| --- | --- |
| `price(kind, strike)` | Premium under the contract's exercise convention. |
| `prices(contracts)` | Premiums for an iterable of `(kind, strike)` tuples, preserving order and duplicates. |
| `european_price(kind, strike)` | Premium assuming European exercise, even for an American option. |
| `early_exercise_premium(kind, strike)` | Contract price less its European equivalent, zero for European options. |
| `e.pricer(min_tree_steps=300)` | A reusable pricer with its own American tree minimum. Omit the argument to use the fitted minimum. |
| `pricer.normalized()` | A new pricer accepting strike divided by forward (`K / F`) and returning normalized premiums. |
| `pricer.log_moneyness()` | A new pricer accepting `ln(K / F)` and returning normalized premiums. Zero is at the forward. |

Both views keep the tree settings. Normalization divides linear premiums by the
discounted forward, using a discount factor of one for futures-style margining.
Inverse premiums are already normalized.

**Volatility and sampling** use positive strikes in the original price units.

| On `e` | Result |
| --- | --- |
| `iv(strike)` | Annualized Black-76 IV from the European-equivalent price, or `None` if time value is negligible or inversion fails. |
| `iv_smoothed(strike)` | IV blended with the fitted wing prior where time value is low. |
| `total_variance(strike)` | Squared IV times maturity, or `None` when IV is unavailable. |
| `atm_iv`, `atm_total_variance` | IV and total variance at the forward strike. |
| `sample(strikes, fields=...)` | A dictionary of aligned lists in input order, always including `strike`. |

`Sample` covers two return types. By default, `sample()` returns a `DefaultSample`
with `strike`, `call`, `put`, `iv`, and `density`. Passing a list of `fields` returns
a `SelectedSample`. Choose each `SampleField` at most once from `call`, `put`, `iv`,
`density`, `cdf`, `prob_above`, and `total_variance`.

### Distribution

`e.distribution` describes the risk-neutral terminal price. Use `normalized()`
for the ratio of terminal price to forward or `log_returns()` for the natural
log of that ratio. All queries use the chosen view's units.

| On a `Distribution` | Result |
| --- | --- |
| `density(value)` | Probability density per unit of the current coordinate. |
| `cdf(value)` | Probability of finishing at or below the value. |
| `prob_above(value)` | Probability of finishing strictly above the value. |
| `prob_between(lo, hi)` | Probability of finishing in `(lo, hi]`. |
| `quantile(p)` | The quantile at probability `p`, or `None` unless `0 < p < 1`. |

### Carry and dividends

`CarryCurve` aligns `labels`, `maturities`, `forwards`, and `sources` in maturity
order. Each `CarrySource` identifies the origin of a forward. The curve also
reports `spot`, `discount_factors`, `prepaid_forwards`, `zero_rates`, and
`implied_yields` where available.

For linear spot options, `dividends` is a tuple of `ImpliedDividend` estimates,
empty if no payments were detected. Other contracts return `None`. Each window
runs from `earliest` to `latest` in years and can cover several payments.
`estimated_time` is the midpoint used to convert `present_value` to `estimated_cash`.

For an American spot chain, inspect those windows alongside the exercise
premium. [carry.py](https://github.com/everett-labs/unfold/blob/main/bindings/python/examples/carry.py)
loads a complete example with multiple expiries.

```python
def inspect_american(chain: OptionChain) -> None:
    surface = unfold(chain).surface
    for event in surface.carry.dividends or ():
        print(event.earliest, event.latest, event.estimated_cash)

    first = surface.expiries[0]
    print(first.early_exercise_premium("put", first.forward))
```

### AuditReport and Diagnostics

A fit can succeed even if an audit check fails. When `fit.audit` is available,
`fit.audit.passed` summarizes the checks that ran.

| Report | What to check |
| --- | --- |
| `audit.shape` (`ShapeAudit`) | Finiteness, slope bounds, convexity, and continuity of slopes at the tails. |
| `audit.distribution` (`DistributionAudit`) | Total probability and mean terminal price relative to the forward should both equal one within tolerance. |
| `audit.calendar` (`CalendarAudit`) | With multiple expiries, normalized European-equivalent calls should not decrease with maturity at fixed `K / F`. |
| `audit.american_calendar` (`AmericanCalendarAudit`) | For American spot options, compare `checked_pairs` with `total_pairs`. If no adjacent expiries share a strike, `passed` is `None`. |
| `audit.american_calendar.worst` (`AmericanCalendarWorst`) | The largest drop in premium at a shared strike from one expiry to the next, or `None` if no drop was observed. |

`fit.diagnostics` reports `n_expiries`, `n_quotes`, the final `solver_status`, and
the number of extra fitting passes (`american_iterations`). Its `timing` record
(`Timing`) gives elapsed milliseconds by stage.

Use `fit.diagnostics.quote_fit` (`QuoteFitMetrics`) to compare fitted premiums
with selected two-sided quotes. Both `inside_spread_pct` and `within_one_tick_pct`
run from 0 to 100. Errors measure distance to the nearest spread edge and are
zero inside the spread.

### Errors

Catch `UnfoldError` for core failures. Each exception carries a `kind` (`ErrorKind`),
a `message`, and an ordered tuple of `causes`.

| Exception | Also inherits from | `kind` |
| --- | --- | --- |
| `InvalidInputError` | `ValueError` | `"InvalidInput"` |
| `InsufficientQuotesError` | `ValueError` | `"InsufficientQuotes"` |
| `SolverError` | `RuntimeError` | `"SolverFailure"` |

Malformed Python arguments, such as a missing required dictionary key, can raise
`TypeError` before fitting begins.

## Building from source

Contributors need CPython 3.9+ and Rust 1.85+. From the root of a checkout of
[everett-labs/unfold](https://github.com/everett-labs/unfold), run the following
in a POSIX shell.

```sh
cd bindings/python
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'maturin>=1.16,<2'
maturin develop --release
python examples/quickstart.py
python examples/carry.py
python -m unittest discover -s tests
```

See the [bindings guide](https://github.com/everett-labs/unfold/blob/main/bindings/README.md)
for cross-language checks and release instructions.

## License

Unfold is licensed under the [Apache License, Version 2.0](https://github.com/everett-labs/unfold/blob/main/LICENSE).
