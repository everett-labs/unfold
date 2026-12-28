<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/logo.svg">
    <img alt="" width="60" height="50" src="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/logo.svg">
  </picture>

# unfold-core

`unfold-core` fits an arbitrage-free option price surface to raw bids and asks. Use it to price unquoted strikes, read implied volatility, and query the risk-neutral distribution at each expiry.

[![CI](https://img.shields.io/github/actions/workflow/status/everett-labs/unfold/ci.yml?branch=main&style=flat-square&label=CI)][ci-url] [![crates.io](https://img.shields.io/crates/v/unfold-core?style=flat-square&label=crates.io)][crates-url] [![docs.rs](https://img.shields.io/docsrs/unfold-core?style=flat-square&label=docs.rs)][docs-url] [![MSRV 1.85](https://img.shields.io/badge/Rust-1.85%2B-586474?style=flat-square&logo=rust&logoColor=white)][msrv-url] [![Apache-2.0 license](https://img.shields.io/badge/License-Apache--2.0-586474?style=flat-square)][license-url]

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/option-chain-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/option-chain.png">
  <img alt="Call and put bids and asks imply a 120-day forward of $98.59 and a 25.8% risk-neutral probability of finishing below $90." src="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/option-chain.png">
</picture>

## Installation

```sh
cargo add unfold-core
```

Or add the dependency to `Cargo.toml`.

```toml
[dependencies]
unfold-core = "0.4"
```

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

        let opts = ExpectationOptions { breaks: &[100.0, 105.0], ..Default::default() };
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

Run [the example](https://github.com/everett-labs/unfold/blob/main/crates/unfold-core/examples/quickstart.rs) with `cargo run --example quickstart` to print the results.

## Documentation

- [API reference on docs.rs][docs-url] — `ContractSpec`, `RatePoint`, `DeclaredDividend`, `DeltaBasis`, `DeltaPoint`, `BlackGreeks`, `SurfaceGreeks`, `DualGreeks`, `ModelFreeVariance`, `Distribution`, `ExpectationOptions`, `ExpectationEstimate`, `CarryCurve`, `CalibrationConfidence`, `SurfaceSnapshot`, `FitConfig`, `Engine::fit_anchored`, `audit_surface`, and `score_quotes`.
- [Project overview on GitHub](https://github.com/everett-labs/unfold) — supported contracts, carry and dividends across expiries, and how Unfold works.
- Other languages — [`unfold-py`](https://pypi.org/project/unfold-py/) (Python) and [`@everett-labs/unfold-js`](https://www.npmjs.com/package/@everett-labs/unfold-js) (JavaScript / TypeScript).

## License

Licensed under the [Apache License, Version 2.0][license-url].

[ci-url]: https://github.com/everett-labs/unfold/actions/workflows/ci.yml
[crates-url]: https://crates.io/crates/unfold-core
[docs-url]: https://docs.rs/unfold-core
[msrv-url]: https://github.com/everett-labs/unfold/blob/main/Cargo.toml
[license-url]: https://github.com/everett-labs/unfold/blob/main/LICENSE
