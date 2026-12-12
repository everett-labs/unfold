# Unfold

Unfold turns raw option bids and asks into an arbitrage-free price surface and a price distribution for each expiry. With paired calls and puts, it needs no external forward curve or quoted volatilities.

[![CI][ci-badge]][ci-url] [![Rust 1.85 or later][msrv-badge]][msrv-url] [![Apache-2.0 license][license-badge]][license-url]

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

Group quotes by expiry. Each `ExpiryQuotes` holds a maturity in years and the contracts that expire together. This example reads an `OptionChain` from standard input. For a complete input, extract the `input` field from [a sample chain](fixtures/ext_bimodal_event.json) with `jq '.input' fixtures/ext_bimodal_event.json`.

```rust
use unfold_core::{OptionChain, unfold};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let chain: OptionChain = serde_json::from_reader(std::io::stdin().lock())?;
    let out = unfold(&chain, None)?;
    let surface = &out.surface;
    let carry = surface.carry();
    let f = carry.f[0];
    println!("Carry   | forward {f:.2}, zero rate {:.2}%", 100.0 * carry.r[0]);
    println!("        | dividend PV steps {:.2?}", carry.div_pv_steps);

    let iv = surface.iv_slice_scalar(0, f)
        .map_or_else(|| "unavailable".into(), |v| format!("{:.2}%", 100.0 * v));
    let density = surface.density_at_strike_scalar(0, f);
    let call = surface.european_price_slice_scalar(0, f, true);
    println!("Surface | at the forward: call {call:.2}, IV {iv}, density {density:.4}");
    let passed = out.audit.is_some_and(|a| a.passed);
    println!("Audit   | passed {passed}, {:.2}% inside bid/ask", out.diagnostics.inside_pct);
    Ok(())
}
```

## Building a chain

Each strike can have one call and one put per expiry. Use `Quote::bid_only` or `Quote::ask_only` for a missing bid or ask. The following excerpt illustrates one expiry. Fitting requires enough paired quotes to infer carry and volatility.

```rust
use unfold_core::{ContractSpec, ExerciseStyle, ExpiryQuotes, OptionChain, OptionKind, Quote};

let expiry = ExpiryQuotes::new(0.25, vec![
    Quote::call(100.0, 4.10, 4.20),
    Quote::put(100.0, 3.70, 3.80),
    Quote::ask_only(120.0, OptionKind::Call, 0.05),
]);
let spec = ContractSpec::linear_spot(ExerciseStyle::European);
let chain = OptionChain::new(spec, 0.01, vec![expiry]);
chain.validate()?;
```

In JSON, use `"kind": "call"` or `"kind": "put"` and omit the missing price or set it to `null`. Supplied prices must be positive and finite. Locked quotes are valid. A quote inherits the chain tick unless it supplies its own.

Expiries can arrive in any order. Outputs follow increasing maturity. Expiry labels are optional and must be unique when present. Quote labels can repeat. For futures and inverse contracts, set an optional `public_forward` once per expiry.

`quote.kind` identifies the payoff (`OptionKind::Call` or `OptionKind::Put`). `quote.has_bid_and_ask()` checks whether both prices are present.

`FitConfig::quote_selection` controls which quotes enter the surface fit and its evaluation. The default is `QuoteSelection::All` for linear spot options and `QuoteSelection::OtmOnly` for futures and inverse options. Inverse options require `OtmOnly`. Both policies keep call/put pairs available for carry estimation. The fitted surface reports the effective policy through `quote_selection()`.

## Supported contracts

Choose a constructor by settlement and underlying. Each returns a `ContractSpec` directly. The examples use `ExerciseStyle::{American, European}` and `PremiumStyle::{Upfront, FuturesStyle}`.

| Example | `ContractSpec` constructor |
| --- | --- |
| US equity options | `ContractSpec::linear_spot(American)` |
| European-style spot index options and Chinese ETF options | `ContractSpec::linear_spot(European)` |
| European futures options, Chinese index options, VIX options and linear crypto options | `ContractSpec::linear_futures(European, Upfront)` |
| American futures options with upfront premiums | `ContractSpec::linear_futures(American, Upfront)` |
| European futures options with daily margining | `ContractSpec::linear_futures(European, FuturesStyle)` |
| American futures options with daily margining | `ContractSpec::linear_futures(American, FuturesStyle)` |
| Inverse crypto options with European exercise | `ContractSpec::inverse_spot()` |

When all four conventions come from input data, use `ContractSpec::try_new(exercise, underlying, settlement, premium_style)`. It checks the same combinations as JSON deserialization. An omitted JSON `premium_style` defaults to `"upfront"`.

Use `exercise()`, `underlying()`, `settlement()` and `premium_style()` to read the conventions. To change them, assign a new specification to `chain.spec`.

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
[msrv-badge]: https://img.shields.io/badge/Rust-1.85%2B-586474?style=flat-square&logo=rust&logoColor=white
[msrv-url]: Cargo.toml
[license-badge]: https://img.shields.io/badge/License-Apache--2.0-586474?style=flat-square
[license-url]: LICENSE
