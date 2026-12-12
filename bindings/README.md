# Unfold bindings

Both bindings call [unfold-core 0.1.0](../crates/unfold-core) directly.
Use `unfold(chain)` with the same [OptionChain](../crates/unfold-core/src/chain.rs)
and independent `call` and `put` quotes.

| Binding | Import | Example |
| --- | --- | --- |
| [Python](python/) | `from unfold_core import call, put, unfold` | [quickstart.py](python/examples/quickstart.py) |
| [JavaScript / TypeScript](wasm/) | `import { call, init, put, unfold } from "@everett-labs/unfold-core"` | [quickstart.ts](wasm/examples/quickstart.ts) |

## Check both implementations

Build both packages, then run `node bindings/tests/check.mjs` from the repository root.
Set `PYTHON` to override `bindings/python/.venv/bin/python`.

The check compares prices, IV, distributions, carry, dividends and errors with native Rust.
Python must match the Rust target and solver status. [Wasm tolerances](wasm/tests/limits.mjs)
account for the audited five-minute case on x86-64.

## Releases

Development and pull requests use the local Rust core. To rehearse a release with
Python 3.11+, run `python3 bindings/prepare_release.py target/release-src`.
Build from `target/release-src/bindings` to use the exact locked crates.io version.

Run the [Python workflow](../.github/workflows/publish-python.yml) manually for a dry run.
Only a matching `python-vX.Y.Z` tag publishes the tested sdist and wheels.
Configure PyPI Trusted Publishing for `publish-python.yml` and the `pypi` environment
first. The npm package remains private.
