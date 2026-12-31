<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/logo.svg">
    <img alt="" width="60" height="50" src="docs/images/logo.svg">
  </picture>

# Unfold

Unfold turns raw option bids and asks into an arbitrage-free price surface and a risk-neutral price distribution for each expiry. With paired calls and puts, it needs no external forward curve or quoted volatilities.

[![CI][ci-badge]][ci-url] [![Fuzz Coverage][fuzz-badge]][fuzz-url] [![crates.io][crates-badge]][crates-url] [![npm][npm-badge]][npm-url] [![PyPI][pypi-badge]][pypi-url] [![docs.rs][docs-badge]][docs-url] [![Rust 1.85 or later][msrv-badge]][msrv-url] [![Apache-2.0 license][license-badge]][license-url]

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/option-chain-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/option-chain.png">
  <img alt="Call and put bids and asks imply a 120-day forward of $98.59 and a 25.8% risk-neutral probability of finishing below $90." src="docs/images/option-chain.png">
</picture>

## Packages

All three packages use the same Rust engine. The JavaScript package runs in Node.js and browsers through WebAssembly.

| Language | Package | Install | Documentation |
| --- | --- | --- | --- |
| Rust | [`unfold-core`][crates-url] | `cargo add unfold-core` | [docs.rs][docs-url] · [Source](crates/unfold-core) |
| Python | [`unfold-py`][pypi-url] | `pip install unfold-py` | [Python guide](bindings/python/README.md) |
| JavaScript / TypeScript | [`@everett-labs/unfold-js`][npm-url] | `npm install @everett-labs/unfold-js` | [JS/TS guide](bindings/wasm/README.md) |

## Quick start

```rust
use unfold_core::ExerciseStyle::European;
use unfold_core::OptionKind::{Call, Put};
use unfold_core::{ContractSpec, ExpectationOptions, ExpiryQuotes, OptionChain, Quote, unfold};

fn main() -> unfold_core::Result<()> {
    let quotes = vec![
        Quote::call( 90.0, 10.55, 10.65),  Quote::put( 90.0,  0.65,  0.75),
        Quote::call( 95.0,  6.77,  6.87),  Quote::put( 95.0,  1.82,  1.92),
        Quote::call(100.0,  3.90,  4.00),  Quote::put(100.0,  3.90,  4.00),
        Quote::call(105.0,  1.99,  2.09),  Quote::put(105.0,  6.94,  7.04),
        Quote::call(110.0,  0.89,  0.99),  Quote::put(110.0, 10.79, 10.89),
    ];

    let spec   = ContractSpec::linear_spot(European);
    let expiry = ExpiryQuotes::new(90.0 / 365.0, quotes);
    let chain  = OptionChain::new(spec, 0.01, vec![expiry]);
    let fit    = unfold(&chain)?;

    for expiry in fit.surface.expiries() {
        let f = expiry.forward();                  // 100.00
        expiry.zero_rate();                        // 4.08%
        expiry.atm_iv();                           // 20.15%

        let k = 102.5;
        expiry.prices(&[(Call, k), (Put, k)])?;    // [2.88, 5.36]
        expiry.iv(k)?;                             // 20.14%
        expiry.total_variance(k)?;                 // 0.01000
        expiry.smile_at_delta(Call, 0.25)?;        // K = 107.50, IV = 20.11%
        expiry.black_greeks(Call, k)?;             // Δ = 0.4219, Γ = 0.0391, ν = 19.43
        expiry.surface_greeks(Call, k)?;           // sticky Δ = 0.4232, Γ = 0.0390
        expiry.dual_greeks(Call, k)?;              // ∂C/∂K = -0.3806, ∂²C/∂K² = 0.0368

        let mf = expiry.model_free_variance()?;
        mf.vol();                                  // 20.18%
        mf.tail_share();                           // 15.36%

        let dist = expiry.distribution();
        dist.density(f);                           // 0.0396
        dist.cdf(90.0);                            // 15.91%
        dist.prob_above(k);                        // 38.45%
        dist.normalized().prob_between(0.9, 1.1);  // 68.39%
        dist.quantile(0.50);                       // 99.51
        dist.mode()?;                              // 98.11
        dist.condition(..=90.0)?.mean()?;          // 85.56
        dist.expectation(|s| (s - k).max(0.0))?;   // 2.91

        let opts = ExpectationOptions::with_breaks(&[100.0, 105.0]);
        let spread = |s: f64| (s - 100.0).clamp(0.0, 5.0);
        dist.expectation_with(opts, spread)?;      // value = 1.93
    }

    let short = fit.surface.interpolate_expiry(45.0 / 365.0)?;
    short.forward();                               // 99.50
    short.smile_at_delta(Call, 0.25)?;             // K = 104.61, IV = 20.10%
    short.model_free_variance()?.vol();            // 20.17%
    Ok(())
}
```

Run the example in [Rust](crates/unfold-core/examples/quickstart.rs) (`cargo run --example quickstart`), [Python](bindings/python/examples/quickstart.py), or [TypeScript](bindings/wasm/examples/quickstart.ts).

## Across expiries

One fit recovers volatility smiles, interest rates, and discrete cash dividends from quoted spreads.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/volatility-carry-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/volatility-carry.png">
  <img alt="The smile crosses the displayed bid/ask bars. An implied $2.36 dividend falls between 60d and 120d. The 50% and 80% price ranges widen with expiry. At 365d, log returns below −20% and above +20% from the forward have probabilities of 28.8% and 23.4%." src="docs/images/volatility-carry.png">
</picture>

Carry examples · [Python](bindings/python/examples/carry.py) · [TypeScript](bindings/wasm/examples/carry.ts) · [American option chain](fixtures/syn_american_discrete_div.json)

## Supported contracts

| Contract | Exercise | Premium |
| --- | --- | --- |
| Linear spot | European / American | Upfront |
| Linear futures | European / American | Upfront / Futures-style (daily margining) |
| Inverse spot | European | Upfront (underlying units) |

For futures, only expiries with matching `delivery` IDs share a forward and are compared for calendar arbitrage.

## How it works

1. **Carry.** Uses paired call and put quotes to estimate forwards and, where possible, discount factors. For linear spot chains, it also estimates discrete dividends.
2. **Surface.** Fits smooth price curves under no-arbitrage constraints across strikes and comparable expiries. It uses both two-sided spreads and one-sided quotes, giving less weight to noisy prices. For American options, it fits the surface and carry jointly with early-exercise pricing until the fit stabilizes.
3. **Distribution.** Derives each expiry's risk-neutral price distribution with smooth tails. A separate audit checks the fitted curves and distributions for violations.

## Development

Run the Rust workspace tests and lint checks from the repository root.

```bash
cargo x test --release
cargo x lint
```

Follow the [Python](bindings/python/README.md) and [Wasm](bindings/wasm/README.md) build instructions, then run the [cross-language parity checks](bindings/README.md) to compare both bindings with native Rust.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

[ci-badge]: https://img.shields.io/github/actions/workflow/status/everett-labs/unfold/ci.yml?branch=main&style=flat-square&label=CI
[ci-url]: https://github.com/everett-labs/unfold/actions/workflows/ci.yml
[fuzz-badge]: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/everett-labs/unfold/badges/fuzz-coverage.json&style=flat-square
[fuzz-url]: https://github.com/everett-labs/unfold/actions/workflows/fuzz.yml
[crates-badge]: https://img.shields.io/crates/v/unfold-core?style=flat-square&label=crates.io
[crates-url]: https://crates.io/crates/unfold-core
[npm-badge]: https://img.shields.io/npm/v/@everett-labs/unfold-js?style=flat-square&label=npm
[npm-url]: https://www.npmjs.com/package/@everett-labs/unfold-js
[pypi-badge]: https://img.shields.io/pypi/v/unfold-py?style=flat-square&label=PyPI
[pypi-url]: https://pypi.org/project/unfold-py/
[docs-badge]: https://img.shields.io/docsrs/unfold-core?style=flat-square&label=docs.rs
[docs-url]: https://docs.rs/unfold-core/
[msrv-badge]: https://img.shields.io/badge/Rust-1.85%2B-586474?style=flat-square&logo=rust&logoColor=white
[msrv-url]: Cargo.toml
[license-badge]: https://img.shields.io/badge/License-Apache--2.0-586474?style=flat-square
[license-url]: LICENSE
