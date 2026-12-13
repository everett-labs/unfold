# unfold-core

[![CI][ci-badge]][ci-url] [![crates.io][crates-badge]][crates-url] [![docs.rs][docs-badge]][docs-url] [![MSRV 1.85][msrv-badge]][msrv-url] [![Apache-2.0 license][license-badge]][license-url]

`unfold-core` fits an arbitrage-free option price surface to raw bids and asks. Use it to price unquoted strikes, read implied volatility, and query the risk-neutral distribution at each expiry. With paired calls and puts, you can infer the forward curve directly from the quotes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/option-chain-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/option-chain.png">
  <img alt="Call and put spreads imply a 120-day forward of 98.59 and a 25.8% risk-neutral probability of finishing below 90." src="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/option-chain.png">
</picture>

## Installation

With [Rust 1.85 or later][msrv-url], run this command in your project.

```sh
cargo add unfold-core
```

You can also add the dependency directly to `Cargo.toml`.

```toml
[dependencies]
unfold-core = "0.1"
```

## Quick start

Fit five call–put pairs that expire in 90 days, then price a call and a put at the unquoted strike of 102.5. Each quote takes a strike, bid, and ask. The chain uses a tick size of 0.01 and expresses time to expiry in years.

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

    assert!(fit.audit.as_ref().is_some_and(|audit| audit.passed));
    let metrics = &fit.diagnostics.quote_fit;
    assert_eq!(metrics.n_evaluated_quotes, 10);
    assert_eq!(metrics.inside_spread_pct, 100.0);

    for expiry in fit.surface.expiries() {
        println!("Forward = {:.2}", expiry.forward());
        if let Some(iv) = expiry.atm_iv() {
            println!("ATM IV = {:.2}%", 100.0 * iv);
        }
        let k = 102.5;
        let prices = expiry.prices(&[(Call, k), (Put, k)])?;
        println!("Call and put at {k} = {prices:.2?}");
        let tail = expiry.distribution().cdf(90.0);
        println!("P(S_T <= 90) = {:.2}%", 100.0 * tail);
    }
    Ok(())
}
```

The prices appear in the order requested, with the call first. The last line gives the risk-neutral probability of finishing at or below 90.

```text
Forward = 100.00
ATM IV = 19.98%
Call and put at 102.5 = [2.85, 5.33]
P(S_T <= 90) = 15.46%
```

`atm_iv()` returns an `Option<f64>` with volatility as a decimal when available. The cumulative probability from `cdf()` is also a decimal. The example multiplies both by 100 for display. The diagnostic `inside_spread_pct` is already a percentage.

From the repository root, run `cargo run --example quickstart` for the [full example](https://github.com/everett-labs/unfold/blob/main/crates/unfold-core/examples/quickstart.rs), which also prints the zero rate, total variance, density, and median.

## Supported contracts

Choose one `ContractSpec` for the entire chain.

| Contract | Constructor |
| --- | --- |
| European spot | `ContractSpec::linear_spot(ExerciseStyle::European)` |
| American spot | `ContractSpec::linear_spot(ExerciseStyle::American)` |
| European futures, upfront premium | `ContractSpec::linear_futures(ExerciseStyle::European, PremiumStyle::Upfront)` |
| American futures, upfront premium | `ContractSpec::linear_futures(ExerciseStyle::American, PremiumStyle::Upfront)` |
| European futures, daily margining | `ContractSpec::linear_futures(ExerciseStyle::European, PremiumStyle::FuturesStyle)` |
| American futures, daily margining | `ContractSpec::linear_futures(ExerciseStyle::American, PremiumStyle::FuturesStyle)` |
| European inverse spot, premium in underlying units | `ContractSpec::inverse_spot()` |

Set `ExpiryQuotes::public_forward` to the published forward for each expiry that has one. For futures, the fit weighs this price against the option quotes. For inverse contracts, it uses the price directly. Leave the field unset for linear spot. The optional `OptionChain::spot_ref` guides carry estimation for linear spot chains and serves as a fallback when no forward can be inferred.

## Working with a fit

**Check fit quality.** The default audit checks the shape of the surface, the distribution, and consistency across expiries. A fit can pass the audit and still miss some spreads. The quick start checks that all ten prices fall inside their spreads. For market data, use `fit.diagnostics.quote_fit.max_outside_ticks` to see how far the worst miss lies outside its spread. If you disable the audit, `fit.audit` is `None` and quote diagnostics remain available.

**Compare expiries.** Pass one `ExpiryQuotes` per maturity to `OptionChain::new`. Use `Surface::carry` to read forwards and, where available, discount factors and zero rates. For linear spot options, `fit.surface.carry().dividends()` returns a schedule of implied cash dividends. Each event covers a time window that can contain several payments. See the `input` field in [the American option example with discrete dividends](https://github.com/everett-labs/unfold/blob/main/fixtures/syn_american_discrete_div.json).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/volatility-carry-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/volatility-carry.png">
  <img alt="The volatility smile fits the quoted spreads. The carry curve implies a cash dividend between days 60 and 120, and the central price ranges widen with maturity." src="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/volatility-carry.png">
</picture>

**Customize a fit.** Start with `FitConfig::default()`, change settings such as `quote_selection` or `american.min_tree_steps`, and call `unfold_with(&chain, &config)?`.

**Fit successive snapshots.** `Engine::fit_anchored` uses the previous surface as a reference where quotes are sparse. Set `config.spline.anchor_weight` to a positive value before creating the engine. Fit the first snapshot with `let previous = engine.fit(&first)?;`, then call `engine.fit_anchored(&next, &previous.surface)?`. Both snapshots must cover the same underlying and use the same `ContractSpec`.

See the [Rust API reference][docs-url] for configuration options and examples.

## How it works

1. **Infer carry.** Put–call parity relates the call and put spreads at each strike to the forward and discount factor. Unfold combines these constraints across expiries and estimates discrete dividends for linear spot options.
2. **Fit option prices.** A convex optimization fits C² cubic splines to normalized call prices. It penalizes prices outside the spreads and enforces convexity across strikes and calendar ordering at fixed forward moneyness. For American options, a binomial tree estimates the early exercise premium so the engine can remove it and refit.
3. **Recover the distribution.** Negating the slope of the normalized call curve gives the probability of finishing above a strike. The curve’s second derivative gives the density. An independent audit checks that total probability is one and the mean equals the forward.

## Other languages

- Python users can install [`unfold-py` from PyPI](https://pypi.org/project/unfold-py/) and follow the [Python examples on GitHub](https://github.com/everett-labs/unfold/tree/main/bindings/python).
- JavaScript and TypeScript users can install [`@everett-labs/unfold-js` from npm](https://www.npmjs.com/package/@everett-labs/unfold-js) and follow the [WebAssembly examples on GitHub](https://github.com/everett-labs/unfold/tree/main/bindings/wasm).

## License

Licensed under the [Apache License, Version 2.0][license-url].

[ci-badge]: https://img.shields.io/github/actions/workflow/status/everett-labs/unfold/ci.yml?branch=main&style=flat-square&label=CI
[ci-url]: https://github.com/everett-labs/unfold/actions/workflows/ci.yml
[crates-badge]: https://img.shields.io/crates/v/unfold-core?style=flat-square&label=crates.io
[crates-url]: https://crates.io/crates/unfold-core
[docs-badge]: https://img.shields.io/docsrs/unfold-core?style=flat-square&label=docs.rs
[docs-url]: https://docs.rs/unfold-core
[msrv-badge]: https://img.shields.io/badge/Rust-1.85%2B-586474?style=flat-square&logo=rust&logoColor=white
[msrv-url]: https://github.com/everett-labs/unfold/blob/main/Cargo.toml
[license-badge]: https://img.shields.io/badge/License-Apache--2.0-586474?style=flat-square
[license-url]: https://github.com/everett-labs/unfold/blob/main/LICENSE
