# Unfold for JavaScript and TypeScript

Fit option quotes with [unfold-core 0.1.0](https://crates.io/crates/unfold-core/0.1.0). Node.js and browsers use the same Wasm binary.

## Quick start

```sh
npm install @everett-labs/unfold-js
```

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
  const e = fit.surface.expiries()[0];
  console.log(e.price("call", 102.5));             // ≈ 2.853987
  console.log(e.iv(102.5));                        // ≈ 0.199986
  console.log(e.distribution().probAbove(102.5));  // ≈ 0.378786
  console.log(e.sample([95, 100, 105], { fields: ["iv", "density"] }));
} finally {
  fit.free();
}
```

In browsers, serve `dist/index.js` beside `dist/unfold.wasm` and import from `./index.js`.
Call `init()` once. `fit.free()` releases all views. Copied results remain usable.

Maturities are in years. IV and rates are decimals. Missing values are `null`.
See [carry.ts](https://github.com/everett-labs/unfold/blob/main/bindings/wasm/examples/carry.ts) for implied dividends, early exercise and normalized prices.
Rust errors expose `kind`, `message` and `causes` on `UnfoldError`.

## Run locally

From the repository root with Node.js 24 and Rust 1.85+ installed, run

```sh
cd bindings/wasm
rustup target add wasm32-wasip1
npm ci
npm run build
npm run quickstart
npm run carry
npm start
```

[Explorer](http://127.0.0.1:4173/) compares the five quote pairs with native Rust.
Run `npm test` for Node and package checks, `npm run test:browser` for Chrome,
or `npm run test:bindings` with [Python](https://github.com/everett-labs/unfold/tree/main/bindings#check-both-implementations).
