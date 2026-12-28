<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/logo.svg">
    <img alt="" width="60" height="50" src="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/logo.svg">
  </picture>

# Unfold for JavaScript and TypeScript

Unfold turns option bids and asks into an arbitrage-free price surface and a risk-neutral distribution for each expiry. Node.js and browsers share one Wasm binary powered by [unfold-core](https://crates.io/crates/unfold-core).

[![npm version](https://img.shields.io/npm/v/@everett-labs/unfold-js?style=flat-square&label=npm)](https://www.npmjs.com/package/@everett-labs/unfold-js)
[![Apache-2.0 license](https://img.shields.io/badge/License-Apache--2.0-586474?style=flat-square)](https://github.com/everett-labs/unfold/blob/main/LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/everett-labs/unfold/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/everett-labs/unfold/actions/workflows/ci.yml)

</div>

<img src="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/option-chain.png" alt="Call and put bids and asks imply a 120-day forward of $98.59 and a 25.8% risk-neutral probability of finishing below $90.">

## Installation

```sh
npm install @everett-labs/unfold-js
```

The ESM-only package bundles TypeScript types and `unfold.wasm`. No native addons are required.

## Quick start

```ts
import { call, init, put, unfold } from "@everett-labs/unfold-js";

await init();

const fit = unfold({
  spec: { exercise: "european", underlying: "spot", settlement: "linear" },
  tick: 0.01,
  expiries: [{
    maturity: 90 / 365,
    quotes: [
      call( 90, 10.55, 10.65), put( 90,  0.65,  0.75),
      call( 95,  6.77,  6.87), put( 95,  1.82,  1.92),
      call(100,  3.90,  4.00), put(100,  3.90,  4.00),
      call(105,  1.99,  2.09), put(105,  6.94,  7.04),
      call(110,  0.89,  0.99), put(110, 10.79, 10.89),
    ],
  }],
});

try {
  const [e] = fit.surface.expiries();
  const f = e.forward();                 // 100.00
  e.zeroRate();                          // 0.0408
  e.atmIv();                             // 0.2015

  const k = 102.5;
  e.prices([["call", k], ["put", k]]);   // [2.88, 5.36]
  e.iv(k);                               // 0.2014
  e.totalVariance(k);                    // 0.01000
  e.smileAtDelta("call", 0.25);          // { strike: 107.50, iv: 0.2011, ... }
  e.blackGreeks("call", k);              // { delta: 0.4219, gamma: 0.0391, vega: 19.43, ... }
  e.surfaceGreeks("call", k);            // { sticky_moneyness_delta: 0.4232, ... }
  e.dualGreeks("call", k);               // { delta: -0.3806, gamma: 0.0368 }
  e.evaluate([95, 100, 105], {
    fields: ["iv", "black_call_delta"],
    basis: "spot",
  }).black_call_delta;                   // [0.7132, 0.5199, 0.3305]

  const mf = e.modelFreeVariance();
  mf.vol;                                // 0.2018
  mf.tail_share;                         // 0.1536

  const d = e.distribution();
  d.density(f);                          // 0.0396
  d.cdf(90);                             // 0.1591
  d.probAbove(k);                        // 0.3845
  d.normalized().probBetween(0.9, 1.1);  // 0.6839
  d.quantile(0.50);                      // 99.51
  d.mode();                              // 98.11
  d.condition({ high: 90 }).mean();      // 85.56

  const short = fit.surface.interpolateExpiry(45 / 365);
  short.forward();                       // 99.50
  short.smileAtDelta("call", 0.25);      // { strike: 104.61, iv: 0.2010, ... }
  short.modelFreeVariance().vol;         // 0.2017
} finally {
  fit.free();
}
```

See [quickstart.ts](https://github.com/everett-labs/unfold/blob/main/bindings/wasm/examples/quickstart.ts).

## Runtime and memory

Call `await init()` once before fitting in Node.js 20+ or a modern browser.

- **Node.js** uses conditional exports to select `dist/node.js`, which loads the adjacent `dist/unfold.wasm`.
- On **static sites**, serve `dist/index.js` beside `dist/unfold.wasm` with MIME type `application/wasm` for the binary.
- Configure **Vite, esbuild or Webpack** to emit `unfold.wasm` beside the bundle.

Call `fit.free()` in `finally`. The call is idempotent, and `FinalizationRegistry` is only a fallback.

- **Borrowed views** (`fit.surface`, `Expiry`, `InterpolatedExpiry`, `Pricer`, `Distribution`) throw `ReferenceError` on method calls after their owner is freed.
- **Copied data** survives release, including reports, `surface.spec()`, `evaluate()` results and the arrays in `carry = surface.carry()`. Calling `carry.interpolate(t)` after release throws `ReferenceError`.
- **Restored surfaces** returned by `surfaceFromSnapshot()` own their memory. Call `restored.free()` independently in `finally`.

## JavaScript and TypeScript notes

- **Snapshots** — Save `surface.toSnapshot()` as JSON and pass the parsed object to
  `surfaceFromSnapshot(snapshot)` to validate schema v1 and restore without refitting or running a full audit. Fit reports are excluded.
- **Contracts** are plain `ContractSpec` objects. Use `snake_case` strings for the combinations in the [supported contracts table](https://github.com/everett-labs/unfold#supported-contracts). `premium_style` defaults to `"upfront"`.
- **Inputs** use years for maturities and decimals for rates and IVs. Unavailable values are `null`. One-sided quotes such as `put(95, null, 1.92)` are valid.
- **Quote coverage** — `e.quotedStrikeRange()` spans the strikes with selected two-sided quotes, and `d.quotedMass()` gives the fitted probability of finishing in that range.
- **Model-free variance** — `e.modelFreeVariance()` returns copied annualized continuous-strike log-contract variance (`variance`, `vol`, `quoted_vol`, `tail_share`, and `breakdown` with `quoted`, `left_tail`, `right_tail`) from the European-equivalent distribution; `e.modelFreeVarianceIn({ low, high })` restricts the strike strip. Both methods also work on `surface.interpolateExpiry(t)` (e.g. `30 / 365` for a 30-day VIX-style measure under the surface's variance clock).
- **Delta smiles and Greeks** — `smileAtDelta`, `strikeForDelta`, and `ivAtDelta` invert signed Black deltas (positive for calls, negative for puts) against strict European-equivalent IV. `blackGreeks` returns fixed-IV Black/BSM sensitivities (`delta`, `gamma`, `vega`, `theta`, `vanna`, `volga`, `premium_adjusted_delta`); `surfaceGreeks` returns IV-independent sticky-moneyness `sticky_moneyness_delta` and `sticky_moneyness_gamma`; `dualGreeks` returns strike derivatives of `europeanPrice` in native contract units. Pass `{ basis: "forward" | "discounted_forward" | "spot" }` (default `"forward"`) where supported by the contract. All six scalar methods work on both `Expiry` and `InterpolatedExpiry`, and `e.evaluate(strikes, { fields, basis })` adds 16 optional Greek columns (Black columns are `(number | null)[]`).
- **Futures deliveries** use the same nonblank `delivery` string for expiries on one futures contract. Each omitted or `null` delivery is independent. Read `e.delivery()` or `surface.carry().deliveries` in maturity order.
  For multiple expiries, `fit.audit.calendar.checked_pairs` counts comparisons within deliveries and `skipped_pairs` counts adjacent transitions between them. With no comparisons, `passed` and `max_violation` are `null`.
- **Carry and American options** are covered in [carry.ts](https://github.com/everett-labs/unfold/blob/main/bindings/wasm/examples/carry.ts), including `surface.carry().dividends`, `earlyExercisePremium` and `pricer({ min_tree_steps })`.
  Supply optional `rate_curve` (`[{ maturity, zero_rate }]`) on upfront linear chains and `declared_dividends` (`[{ ex_time, amount }]`) on linear American spot chains as soft carry priors; omit or pass `null` / `[]` for reference-free calibration.
  Between expiries, use `surface.carry().interpolate(t)` for forwards and rates or `surface.interpolateExpiry(t)` for prices and `distribution()`.
- **Fit config, confidence and checks** — In `unfold(chain, { config, anchor })`, `config` overrides defaults. A live `anchor` requires the same underlying, a matching contract spec, and a positive `spline.anchor_weight`.
  Read `fit.diagnostics.confidence` (`level`, `reasons`, `suspect_strike`, `sensitivity`) alongside `fit.audit` to distinguish weak carry identification or raw-quote conflicts from arbitrage checks.
  Use `auditSurface(surface, { chain })` and `scoreQuotes(surface, chain)` to recheck any surface.
- **Types and errors** are documented in the bundled TypeScript declarations and TSDoc. Catch `UnfoldError` and inspect `kind` (`"InvalidInput" | "InsufficientQuotes" | "SolverFailure"`), `message` and `causes`.
  `expiryIndices` is a frozen array of the affected zero-based positions in the original
  `chain.expiries`, sorted and deduplicated. The array is empty for whole-chain errors,
  query errors, and input the JavaScript binding rejects before core validation.

## Building from source

Use Rust 1.85+ with `wasm32-wasip1` and Node.js 24 for the TypeScript examples. Start at the repository root.

```sh
cd bindings/wasm
rustup target add wasm32-wasip1
npm ci && npm run build
npm run quickstart && npm run carry
npm start
```

`npm start` serves the Explorer at `http://127.0.0.1:4173/`. See the [bindings guide](https://github.com/everett-labs/unfold/blob/main/bindings/README.md) for cross-language checks.

## License

Licensed under the [Apache License, Version 2.0](https://github.com/everett-labs/unfold/blob/main/LICENSE).
