# Unfold for JavaScript and TypeScript

[![npm version](https://img.shields.io/npm/v/@everett-labs/unfold-js?style=flat-square&label=npm)](https://www.npmjs.com/package/@everett-labs/unfold-js)
[![Apache-2.0 license](https://img.shields.io/badge/License-Apache--2.0-586474?style=flat-square)](https://github.com/everett-labs/unfold/blob/main/LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/everett-labs/unfold/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/everett-labs/unfold/actions/workflows/ci.yml)

Fit an arbitrage-free option price surface from market bids and asks. Use the same fit to price unquoted strikes, recover implied volatility, infer carry and cash dividends, and query the risk-neutral distribution at each expiry.

Node.js and browsers run the same WebAssembly binary, powered by the Rust [unfold-core](https://crates.io/crates/unfold-core) engine. With paired calls and puts, Unfold can infer the forward and discount factor directly from the spreads.

<img src="https://raw.githubusercontent.com/everett-labs/unfold/main/docs/images/option-chain.png" alt="Call and put spreads imply a 120-day forward of 98.59 and a 25.8% risk-neutral probability of finishing below 90.">

## Installation

```sh
npm install @everett-labs/unfold-js
```

The package is ESM-only and includes TypeScript declarations and the compiled Wasm binary. It uses no native Node.js addons.

## Quick start

Fit five call–put pairs for a [90-day European expiry](https://github.com/everett-labs/unfold/blob/main/bindings/wasm/examples/quickstart.ts). Then price the unquoted strike of 102.5 and estimate the risk-neutral probability of finishing above it.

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
  if (!fit.audit?.passed) console.warn("Check the surface audit", fit.audit);
  console.log(fit.diagnostics.quote_fit);

  const e = fit.surface.expiries()[0];
  const k = 102.5;
  const [callPrice, putPrice] = e.prices([["call", k], ["put", k]]);
  const d = e.distribution();
  console.log({
    forward: e.forward(),
    zeroRate: e.zeroRate(),
    atmIv: e.atmIv(),
    call: callPrice,
    put: putPrice,
    iv: e.iv(k),
    totalVariance: e.totalVariance(k),
    density: d.density(e.forward()),
    cdf90: d.cdf(90),
    probAbove: d.probAbove(k),
    central: d.normalized().probBetween(0.9, 1.1),
    median: d.quantile(0.50),
  });

  const smile = e.sample([95, 100, 105], { fields: ["iv", "density"] });
  console.log(smile.strike, smile.iv, smile.density);
} finally {
  fit.free();
}
```

At 102.5, the call price is about **2.854**, the annualized IV is **20.00%**, and the risk-neutral probability of finishing above the strike is **37.88%**.

## Node.js and browsers

Use Node.js 20+ or a modern browser with ES modules, WebAssembly, `crypto.getRandomValues` and `FinalizationRegistry`. Call `await init()` once before fitting. Concurrent calls share the load, and a failed load can be retried. After initialization, fitting and queries are synchronous.

- **Node.js** selects `dist/node.js` through the package's conditional exports. Its `init()` reads the adjacent `dist/unfold.wasm` with `node:fs/promises`.
- **Static browser hosting** uses `dist/index.js`. Serve it beside `dist/unfold.wasm`. In a module in the same directory, change the quick start import to `import { call, init, put, unfold } from "./index.js"`. The browser fetches `new URL("./unfold.wasm", import.meta.url)`. Serve the binary as `application/wasm` to enable streaming compilation.
- **Vite, esbuild and Webpack** can use the package import from the quick start. Keep the browser build in ESM format. Configure asset handling or a copy step to emit `unfold.wasm` beside the bundle that contains `init()`. If the bundler rewrites the URL, verify that it points to the emitted file in the production build.

### Memory management

Each `Fit` owns a surface in Wasm memory. Call `fit.free()` in a `finally` block to release it promptly. The call is idempotent. `FinalizationRegistry` provides a safety net, but garbage collection has no predictable schedule.

- **Borrowed views** include `fit.surface` and every `Expiry`, `Pricer` and `Distribution` obtained from it. Calling their methods after `free()` throws a `ReferenceError`.
- **JavaScript snapshots** include `fit.diagnostics`, `fit.audit` and results already returned by `surface.carry()`, `surface.spec()` and `expiry.sample()`. You can keep these after freeing the fit.

## Supported contracts

Set `OptionChain.spec` to a `ContractSpec` with one of these seven combinations. You can omit `premium_style` when it is `"upfront"`. Use `"futures_style"` for daily margining.

| Example market | `exercise` | `underlying` | `settlement` | `premium_style` |
| --- | --- | --- | --- | --- |
| US equity options | `"american"` | `"spot"` | `"linear"` | `"upfront"` |
| SPX index options and ETF options on SSE and SZSE | `"european"` | `"spot"` | `"linear"` | `"upfront"` |
| VIX options, CFFEX index options and linear crypto options | `"european"` | `"futures"` | `"linear"` | `"upfront"` |
| American options on commodity futures with upfront premiums | `"american"` | `"futures"` | `"linear"` | `"upfront"` |
| European futures options with daily margining | `"european"` | `"futures"` | `"linear"` | `"futures_style"` |
| American futures options with daily margining | `"american"` | `"futures"` | `"linear"` | `"futures_style"` |
| Inverse BTC and ETH options | `"european"` | `"spot"` | `"inverse"` | `"upfront"` |

## Input conventions

- An `OptionChain` groups `expiries` under one `spec` and a positive default premium increment, `tick`. You can supply an instrument `label` and a positive `spot_ref` to guide carry estimation.
- Each `ExpiryQuotes` entry contains a distinct positive `maturity` in years and a `quotes` array. Expiries can arrive in any order. Optional expiry labels must be nonblank and unique. A `public_forward` is a weighted input for futures and is used directly for inverse options. Omit it for linear spot.
- A `Quote` represents one `"call"` or `"put"` at a positive strike. Use `call(strike, bid, ask, options?)` or `put(strike, bid, ask, options?)`. Options can include a `tick` override and a `label`. Supply at most one of each kind per strike and expiry.
- Use finite, positive premiums in quote currency for linear settlement and in underlying units for inverse settlement. The bid cannot exceed the ask. Use `null` for a missing side, as in `put(95, null, 1.92)`. One-sided quotes are valid, but the fit needs enough two-sided spreads.
- Rates and IV are annualized decimals, so `0.20` means 20%. Unavailable values are `null`.

## API overview

`unfold(chain)` returns a `Fit` using the defaults from `unfold-core`. For custom `FitConfig` settings or anchored fits, use the [Rust API](https://docs.rs/unfold-core).

### Find an expiry

`fit.surface` is a `Surface`. Its `spec()` includes the resolved premium style. `quoteSelection()` returns `"all"` for linear spot and `"otm_only"` for futures and inverse options. The latter selects calls at or above the forward and puts below it.

`surface.expiries()` returns every `Expiry` in increasing maturity order. Use `surface.expiry(0)` for the earliest expiry or `surface.expiryByLabel(label)` for an exact match. Both lookups return `null` if there is no match. Each expiry exposes `label()`, `maturity()` and `forward()`.

### Price contracts and recover volatility

For an expiry `e`, `e.price("put", k)` prices a put at strike `k` using the contract's exercise style. `e.prices([["call", k], ["put", k]])` prices a batch in order, preserving repeats. For American options, compare `e.europeanPrice("put", k)` with the contract price or get the difference directly with `e.earlyExercisePremium("put", k)`.

Use `e.pricer({ min_tree_steps: 300 })` to price American options with at least 300 tree steps. The setting accepts integers of two or more and defaults to the fit's minimum. Each `Pricer` view keeps these settings when you change coordinates, leaving the expiry unchanged.

| View | Strike input | Premium output |
| --- | --- | --- |
| `p = e.pricer()` | Strike `K` | Contract units |
| `p.normalized()` | `K / F` | Normalized |
| `p.logMoneyness()` | `ln(K / F)` | Normalized |

Here `F` is the forward. Normalization divides linear premiums by the discounted forward, with a discount factor of one for daily margining. Inverse premiums are already normalized.

`e.iv(k)` inverts the European-equivalent price for Black-76 IV. If time value is negligible or inversion fails, both `iv(k)` and `totalVariance(k)` return `null`. Otherwise total variance is IV squared times maturity. Use `atmIv()` and `atmTotalVariance()` at the forward, or `ivSmoothed(k)` to blend in the model's wing estimate at low time value.

### Query the terminal distribution

`e.distribution()` returns a risk-neutral `Distribution` in terminal price units. Use `normalized()` for the ratio of terminal price to forward, or `logReturns()` for the natural logarithm of that ratio. For example, `d.normalized().probBetween(0.9, 1.1)` gives the probability of finishing within 10% of the forward.

| Method | Result in the current coordinate |
| --- | --- |
| `density(x)` | Probability density per unit at `x` |
| `cdf(x)` | Probability of finishing at or below `x` |
| `probAbove(x)` | Probability of finishing strictly above `x` |
| `probBetween(lo, hi)` | Probability of finishing in `(lo, hi]` |
| `quantile(p)` | Smallest value whose CDF reaches `p`, or `null` unless `0 < p < 1` |

### Sample a strike grid

`e.sample(strikes)` accepts a number array or `Float64Array` of positive strikes and returns a `Sample` in input order. It always copies `strike`. Pass `{ fields: ["iv", "cdf"] }` as the second argument to replace the default selection. Each `SampleField` can appear once.

| Columns | Included by default | JavaScript type |
| --- | --- | --- |
| `strike` | Always | `Float64Array` |
| `call`, `put`, `density` | Yes | `Float64Array` |
| `iv` | Yes | `(number \| null)[]` |
| `cdf`, `prob_above` | No | `Float64Array` |
| `total_variance` | No | `(number \| null)[]` |

### Inspect carry and dividends

`fit.surface.carry()` returns an immutable `CarryCurve`. Its `forwards` and `sources` line up with `maturities`. For a single expiry, use `carrySource()` to see how the forward was obtained. The methods `discountFactor()`, `prepaidForward()` and `zeroRate()` return values for upfront linear contracts and `null` otherwise. For linear spot, `impliedYield()` includes discrete dividends.

Each `ImpliedDividend` in `curve.dividends` covers a window from `earliest` to `latest` in years from valuation. The window may contain several payments. `estimated_time` is its midpoint, and `estimated_cash` converts `present_value` to cash at that time. An empty array means no dividends were inferred for linear spot. Other contracts return `null`. See the [American options and carry example](https://github.com/everett-labs/unfold/blob/main/bindings/wasm/examples/carry.ts).

### Check fit quality and handle errors

A completed fit can still fail its audit. Check `fit.audit?.passed` before relying on the result. The `AuditReport` covers curve shape, probability mass, mean and applicable calendar checks. For American spot options, compare `american_calendar.checked_pairs` with `total_pairs` when available to see how many adjacent expiries shared strikes.

`fit.diagnostics` contains `Diagnostics` with solver status, iteration count, stage timings in milliseconds and `quote_fit`. Check `inside_spread_pct` and `within_one_tick_pct` on a 0–100 scale. `mean_outside_ticks` includes zero for each fitted price inside its spread.

Catch `UnfoldError` for validation, fitting and query failures. Branch on `error.kind` (`"InvalidInput"`, `"InsufficientQuotes"` or `"SolverFailure"`). Read `error.message` for the summary and `error.causes` for nested messages.

## Building from source

The npm package includes the runtime files. To build the [bindings](https://github.com/everett-labs/unfold/tree/main/bindings) locally, use Node.js 24 to run the TypeScript examples directly and Rust 1.85+ with the `wasm32-wasip1` target. From the repository root, run the following commands.

```sh
cd bindings/wasm
rustup target add wasm32-wasip1
npm ci
npm run build
npm run quickstart
npm run carry
npm start
```

### Local Explorer

`npm start` serves the built Explorer at `http://127.0.0.1:4173/`. Edit the five quote pairs or compare the original results with native Rust. Run `npm test` for Node.js and package checks and `npm run test:browser` for the Chrome suite.

## License

Licensed under the [Apache License, Version 2.0](https://github.com/everett-labs/unfold/blob/main/LICENSE).
