# Unfold

Unfold turns raw option bids and asks into an arbitrage-free price surface and a price distribution for each expiry. With paired calls and puts, it needs no external forward curve or quoted volatilities.

[![CI][ci-badge]][ci-url] [![crates.io][crates-badge]][crates-url] [![npm][npm-badge]][npm-url] [![PyPI][pypi-badge]][pypi-url] [![docs.rs][docs-badge]][docs-url] [![Rust 1.85 or later][msrv-badge]][msrv-url] [![Apache-2.0 license][license-badge]][license-url]

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/option-chain-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/option-chain.png">
  <img alt="Call and put bids and asks imply a 120-day forward of $98.59 and a 25.8% risk-neutral probability of finishing below $90." src="docs/images/option-chain.png">
</picture>

## What you can recover

A single fit recovers implied volatility, interest rates, and discrete cash dividends across expiries from the quoted spreads. Each expiry’s distribution shows the central price range and how the probability of a large drop compares with that of a large rise.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/volatility-carry-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/volatility-carry.png">
  <img alt="The smile crosses the displayed bid/ask bars. An implied $2.36 dividend falls between 60d and 120d. The 50% and 80% price ranges widen with expiry. At 365d, log returns below −20% and above +20% from the forward have probabilities of 28.8% and 23.4%." src="docs/images/volatility-carry.png">
</picture>

## Quick start

Fit five call–put pairs, price the unquoted strike of 102.5, and query the 90-day distribution.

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

    let spec   = ContractSpec::linear_spot(European);
    let expiry = ExpiryQuotes::new(90.0 / 365.0, quotes);
    let chain  = OptionChain::new(spec, 0.01, vec![expiry]);
    let fit    = unfold(&chain)?;

    for expiry in fit.surface.expiries() {
        let f = expiry.forward();                  // 100.00
        expiry.zero_rate();                        // 4.08%
        expiry.atm_iv();                           // 19.98%

        let k = 102.5;
        expiry.prices(&[(Call, k), (Put, k)])?;    // [2.85, 5.33]
        expiry.iv(k)?;                             // 20.00%
        expiry.total_variance(k)?;                 // 0.00986

        let dist = expiry.distribution();
        dist.density(f);                           // 0.0423
        dist.cdf(90.0);                            // 15.46%
        dist.prob_above(k);                        // 37.88%
        dist.normalized().prob_between(0.9, 1.1);  // 69.25%
        dist.quantile(0.50);                       // 99.56
    }

    Ok(())
}
```

Run [the example](crates/unfold-core/examples/quickstart.rs) with `cargo run --example quickstart` to print the results. For multiple expiries, see the `input` field in [`syn_american_discrete_div.json`](fixtures/syn_american_discrete_div.json).

## Supported contracts

| Example | `ContractSpec` constructor |
| --- | --- |
| US equities | `ContractSpec::linear_spot(American)` |
| SPX, ETF options on SSE and SZSE | `ContractSpec::linear_spot(European)` |
| VIX, CFFEX index options, linear crypto | `ContractSpec::linear_futures(European, Upfront)` |
| American futures options | `ContractSpec::linear_futures(American, Upfront)` |
| European futures options with daily margining | `ContractSpec::linear_futures(European, FuturesStyle)` |
| American futures options with daily margining | `ContractSpec::linear_futures(American, FuturesStyle)` |
| Inverse crypto | `ContractSpec::inverse_spot()` |

## How it works

1. **Infer carry.** Paired call and put spreads bound forwards and discount factors through put–call parity. Unfold solves for both across expiries, together with discrete cash dividend steps on spot chains. An L1 penalty limits the influence of conflicting quotes.
2. **Fit the surface.** One sparse convex quadratic program fits $C^2$ cubic call-price splines across expiries. It penalizes prices outside the quoted spreads and enforces butterfly convexity across strikes and calendar monotonicity at fixed forward moneyness. For American options, a binomial tree estimates the early-exercise premium. The engine removes that premium and refits until the estimates stabilize or the iteration limit is reached.
3. **Recover density and audit.** The spline curvature and analytic tails give a continuous risk-neutral density with total probability one and mean equal to the forward. An independent audit checks these moments, strike monotonicity and convexity, and calendar ordering between expiries.

## Development

```bash
cargo x test --release
cargo x lint
```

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
