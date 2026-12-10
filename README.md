# Unfold

[![CI][ci-badge]][ci-url]
[![MSRV 1.85][msrv-badge]][msrv-url]
[![License][license-badge]][license-url]

[ci-badge]: https://github.com/everett-labs/unfold/actions/workflows/ci.yml/badge.svg
[ci-url]: https://github.com/everett-labs/unfold/actions/workflows/ci.yml
[msrv-badge]: https://img.shields.io/badge/MSRV-1.85-blue
[msrv-url]: https://releases.rs/docs/1.85.0/
[license-badge]: https://img.shields.io/badge/license-Apache--2.0-blue
[license-url]: LICENSE

**Unfold** is a pure-Rust engine that extracts arbitrage-free risk-neutral probability distributions, forward and dividend term structures, and implied volatility surfaces directly from option `bid/ask` quotes.

Instead of fitting parametric models (SVI, Heston, SABR), it solves a sparse convex optimization problem governed by observed order-book intervals and continuous no-arbitrage geometry.

## How It Works

1. **Carry & Dividends** — Jointly infers discount factors, forwards, and discrete ex-dividends from put-call parity bounds with L1 outlier absorption and static-arbitrage quote filtering.
2. **Wing Prior** — Fits a smooth, monotonic dimensionless wing prior across maturities to anchor unquoted tails.
3. **C² Arbitrage-Free Spline QP** — Jointly solves for normalized call prices and continuous non-negative risk-neutral densities (`f(x) = c''(x) >= 0`) with adaptive Robin tails and exact calendar constraints.
4. **De-Americanization & Audit** — Strips early-exercise premia with a time-consistent binomial tree synchronized to carry and dividends, then independently verifies convexity, calendar monotonicity, and unit density mass/mean across `(0, ∞)`.

## Supported Market Conventions

Contract mechanics are configured explicitly through `ContractSpec`:

- **Exercise**: European, American
- **Underlying**: Spot (shared spot with carry & discrete dividends), Futures (per-expiry forwards)
- **Settlement**: Linear, Inverse (coin-margined)
- **Premium**: Upfront discounted, Futures-style margining
- **Quote Selection**: Both sides, OTM-only

## Quick Start

```rust
use unfold_core::{ContractSpec, OptionChain, QuoteRow, Result, unfold};

fn run(rows: Vec<QuoteRow>) -> Result<()> {
    let chain = OptionChain {
        underlying: "EXAMPLE".into(),
        snapshot_utc: "2026-12-10T00:00:00Z".into(),
        currency: "USD".into(),
        tick: 0.01,
        spec: ContractSpec::eu_index(),
        spot_ref: Some(100.0),
        rows,
    };

    let out = unfold(&chain, None)?;
    assert!(out.audit.as_ref().is_some_and(|a| a.passed));

    let f0 = out.surface.carry().f[0];
    let atm_density = out.surface.density_at_strike_scalar(0, f0);
    let atm_iv = out.surface.iv_slice_scalar(0, f0).expect("ATM IV");
    println!("F={f0:.4}, p(F)={atm_density:.6}, ATM IV={:.2}%", atm_iv * 100.0);
    Ok(())
}
```

## Development

```bash
cargo x test --release
cargo x lint
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
