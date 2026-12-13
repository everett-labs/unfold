# Unfold

Unfold turns raw option bids and asks into an arbitrage-free price surface and a risk-neutral price distribution for each expiry. With paired calls and puts, it needs no external forward curve or quoted volatilities.

[![CI][ci-badge]][ci-url] [![crates.io][crates-badge]][crates-url] [![npm][npm-badge]][npm-url] [![PyPI][pypi-badge]][pypi-url] [![docs.rs][docs-badge]][docs-url] [![Rust 1.85 or later][msrv-badge]][msrv-url] [![Apache-2.0 license][license-badge]][license-url]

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

The [Rust](crates/unfold-core/examples/quickstart.rs), [Python](bindings/python/examples/quickstart.py), and [TypeScript](bindings/wasm/examples/quickstart.ts) examples fit the same five call–put pairs for a 90-day expiry. At the unquoted strike of 102.5, the fitted call costs **2.85** and the put costs **5.33**. The risk-neutral probability of finishing above that strike is **37.88%**.

In Rust, pass the strike, bid, and ask to each quote constructor. The maturity is in years and the tick size here is 0.01.

```rust
use unfold_core::ExerciseStyle::European;
use unfold_core::OptionKind::{Call, Put};
use unfold_core::{ContractSpec, ExpiryQuotes, OptionChain, Quote, unfold};

fn main() -> unfold_core::Result<()> {
    let quotes = vec![
        Quote::call( 90.0, 10.55, 10.65),  Quote::put( 90.0,  0.65,  0.75),
        Quote::call( 95.0,  6.77,  6.87),  Quote::put( 95.0,  1.82,  1.92),
        Quote::call(100.0,  3.90,  4.00),  Quote::put(100.0,  3.90,  4.00),
        Quote::call(105.0,  1.99,  2.09),  Quote::put(105.0,  6.94,  7.04),
        Quote::call(110.0,  0.89,  0.99),  Quote::put(110.0, 10.79, 10.89),
    ];

    let spec = ContractSpec::linear_spot(European);
    let expiry = ExpiryQuotes::new(90.0 / 365.0, quotes);
    let chain = OptionChain::new(spec, 0.01, vec![expiry]);
    let fit = unfold(&chain)?;

    if let Some(audit) = &fit.audit {
        println!("Arbitrage audit passed = {}", audit.passed);
    }
    let quality = &fit.diagnostics.quote_fit;
    println!("Inside the spread = {:.2}%", quality.inside_spread_pct);

    for expiry in fit.surface.expiries() {
        let forward = expiry.forward();
        println!("Forward = {forward:.2}");               // 100.00
        if let Some(rate) = expiry.zero_rate() {
            println!("Zero rate = {rate:.4}");            // 0.0408
        }
        if let Some(iv) = expiry.atm_iv() {
            println!("ATM IV = {iv:.4}");                 // 0.1998
        }

        let k = 102.5;
        let prices = expiry.prices(&[(Call, k), (Put, k)])?;
        println!("Call and put at {k} = {prices:.2?}");   // [2.85, 5.33]
        if let Some(iv) = expiry.iv(k)? {
            println!("IV at {k} = {iv:.4}");              // 0.2000
        }
        if let Some(variance) = expiry.total_variance(k)? {
            println!("Total variance = {variance:.5}");   // 0.00986
        }

        let dist = expiry.distribution();
        println!("Density at F = {:.4}", dist.density(forward)); // 0.0423
        println!("P(S_T <= 90) = {:.4}", dist.cdf(90.0));       // 0.1546
        println!("P(S_T > {k}) = {:.4}", dist.prob_above(k));   // 0.3788
        let central = dist.normalized().prob_between(0.9, 1.1);
        println!("P(0.9 F < S_T <= 1.1 F) = {central:.4}");     // 0.6925
        if let Some(median) = dist.quantile(0.50) {
            println!("Median = {median:.2}");                    // 99.56
        }
    }

    Ok(())
}
```

Unfold returns rates, implied volatilities, and probabilities as decimals. Queries such as `zero_rate()` and `atm_iv()` return `Option<f64>`, so the example prints them only when available. Run `cargo run --example quickstart` from the repository root to see the rates, volatilities, and probabilities formatted as percentages.

Check the arbitrage audit and quote fit separately. A surface can pass the checks in `fit.audit` and still miss some bid–ask spreads. `fit.diagnostics.quote_fit` reports the percentage of fitted prices inside the evaluated spreads and the largest miss in ticks.

## Across expiries

A single fit lets you compare volatility smiles, trace the forward curve, and see how the distribution of terminal prices changes with maturity. In the chart below, the implied interest rate holds steady while the forward drops between the 60-day and 120-day expiries. That drop reveals an implied cash dividend.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/volatility-carry-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/volatility-carry.png">
  <img alt="The smile crosses the displayed bid/ask bars. An implied $2.36 dividend falls between 60d and 120d. The 50% and 80% price ranges widen with expiry. At 365d, log returns below −20% and above +20% from the forward have probabilities of 28.8% and 23.4%." src="docs/images/volatility-carry.png">
</picture>

The [Python](bindings/python/examples/carry.py) and [TypeScript](bindings/wasm/examples/carry.ts) carry examples read the `input` field of the same [multi-expiry American option chain](fixtures/syn_american_discrete_div.json). Both print the implied dividend schedule and separate an American put’s price into its European value and early exercise premium.

## Supported contracts

| Contract | Rust constructor |
| --- | --- |
| US equity options | `ContractSpec::linear_spot(ExerciseStyle::American)` |
| SPX options and ETF options on SSE and SZSE | `ContractSpec::linear_spot(ExerciseStyle::European)` |
| VIX options, CFFEX index options, and linear crypto options | `ContractSpec::linear_futures(ExerciseStyle::European, PremiumStyle::Upfront)` |
| American futures options with upfront premiums | `ContractSpec::linear_futures(ExerciseStyle::American, PremiumStyle::Upfront)` |
| European futures options with daily margining | `ContractSpec::linear_futures(ExerciseStyle::European, PremiumStyle::FuturesStyle)` |
| American futures options with daily margining | `ContractSpec::linear_futures(ExerciseStyle::American, PremiumStyle::FuturesStyle)` |
| European inverse crypto options | `ContractSpec::inverse_spot()` |

The [Python](bindings/python/README.md) and [JavaScript / TypeScript](bindings/wasm/README.md) bindings accept the equivalent `snake_case` strings. Set `exercise` to `"european"` or `"american"`. For futures, set `premium_style` to `"upfront"` or `"futures_style"`.

If you have a published forward, set `public_forward` on each applicable expiry. Unfold uses it directly for inverse contracts and as a weighted input for futures. Leave it unset for linear spot options. A chain-level `spot_ref` provides a fallback when Unfold cannot infer a forward.

## How it works

1. **Infer carry.** Unfold uses put–call parity to estimate forwards and, where possible, discount factors from paired call and put spreads. For linear spot options, it also infers discrete cash dividends between expiries.

2. **Fit an arbitrage-free surface.** A sparse convex quadratic program (QP) fits C² cubic call-price splines across all expiries. It enforces convexity across strikes and calendar ordering at fixed strike-to-forward ratios. The fit penalizes prices below the bid or above the ask, uses the available side of one-sided quotes, and gives less weight to noisy quotes.

   For American options, a binomial tree estimates early exercise premiums. Unfold subtracts those premiums from the quotes and repeats the fit until the estimates stabilize or it reaches the iteration limit.

3. **Recover the density and audit the fit.** The curvature of each spline and its analytic tails give the risk-neutral density. An independent audit checks that total probability is one and the mean equals the forward. It also checks monotonicity and convexity across strikes and calendar ordering across expiries.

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
