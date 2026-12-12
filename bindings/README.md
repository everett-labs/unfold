# Unfold bindings

Both bindings call [unfold-core 0.1.0](../crates/unfold-core) directly.
Use `unfold(chain)` with the same [OptionChain](../crates/unfold-core/src/chain.rs)
and independent `call` and `put` quotes.

| Package | Import | Example |
| --- | --- | --- |
| [`unfold-py`](python/) | `from unfold_py import call, put, unfold` | [quickstart.py](python/examples/quickstart.py) |
| [`@everett-labs/unfold-js`](wasm/) | `import { call, init, put, unfold } from "@everett-labs/unfold-js"` | [quickstart.ts](wasm/examples/quickstart.ts) |

## Check both implementations

Build both packages, then run `node bindings/tests/check.mjs` from the repository root.
Set `PYTHON` to override `bindings/python/.venv/bin/python`.

The check compares prices, IV, distributions, carry, dividends and errors with native Rust.
Python must match the Rust target and solver status. [Wasm tolerances](wasm/tests/limits.mjs)
account for the audited five-minute case on x86-64.

## Releases

Pushes and PRs test the local Rust core. Manual [CI](../.github/workflows/ci.yml)
runs build both bindings against the exact locked version on crates.io. Only the
staged npm package drops `private`. CI never publishes.

1. Set the release versions in `python/Cargo.toml` and `wasm/package.json` and update
   their lockfiles. Run **Actions → CI → Run workflow** on that revision.
2. After **Required** passes, extract the `bindings` artifact into an empty directory.
   Verify the versions, five wheels, one sdist and one npm archive.
3. Check the archives before uploading them from that directory.

| Registry | Check | Publish |
| --- | --- | --- |
| PyPI | `python -m twine check --strict python/*` | `python -m twine upload python/*` |
| npm | `npm publish ./npm/*.tgz --access public --dry-run` | `npm publish ./npm/*.tgz --access public` |

To stage the sources locally with Python 3.11+, run
`python3 bindings/prepare_release.py target/release-src` from the repository root.
