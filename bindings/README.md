# Unfold bindings

Both bindings call [unfold-core](../crates/unfold-core) directly. Pass the same
[OptionChain](../crates/unfold-core/src/chain.rs) structure to `unfold(chain)`
in either language, with separate `call` and `put` quotes.

| Package | Import | Example |
| --- | --- | --- |
| [`unfold-py`](python/) | `from unfold_py import call, put, unfold` | [quickstart.py](python/examples/quickstart.py) |
| [`@everett-labs/unfold-js`](wasm/) | `import { call, init, put, unfold } from "@everett-labs/unfold-js"` | [quickstart.ts](wasm/examples/quickstart.ts) |

## Local setup

Install CPython 3.9+, Rust 1.85+ with the `wasm32-wasip1` target, and Node.js 24
with npm. Node.js 24 runs the `.ts` examples directly.

To build both bindings from the repository root, run the following commands.
Each subshell returns you to the root when it finishes.

```sh
rustup target add wasm32-wasip1
(
  cd bindings/python &&
  python3 -m venv .venv &&
  . .venv/bin/activate &&
  python -m pip install 'maturin>=1.16,<2' &&
  maturin develop --release
)
(
  cd bindings/wasm &&
  npm ci &&
  npm run build
)
```

See the [Python guide](python/README.md) and [Wasm guide](wasm/README.md)
for package-specific examples and tests.

<a name="check-both-implementations"></a>

## Cross-language parity checks

After building both packages, run `node bindings/tests/check.mjs` from the
repository root. It compares Python and Wasm prices, implied volatility (IV),
distributions, carry, dividends, and errors against native Rust.

The check uses `bindings/python/.venv/bin/python` by default. To use another
interpreter with `unfold-py` installed, run
`PYTHON=/path/to/python node bindings/tests/check.mjs`. Python must match the
native Rust target and solver status.

For the [five-minute 0DTE fixture](../fixtures/ext_5min_0dte.json), native Rust
on x86-64 can reach only the relaxed convergence threshold (`AlmostSolved`)
while Wasm reaches the requested threshold (`Solved`). When both audits pass
and the statuses differ in this direction, the [Wasm tolerances](wasm/tests/limits.mjs)
double for IV, density, and the probability of finishing above a strike at the
first expiry only. Price tolerances stay the same.

## Releases

1. Bump the versions in `python/Cargo.toml`, `wasm/Cargo.toml`, and
   `wasm/package.json` under `bindings/`. Update `python/Cargo.lock`,
   `wasm/Cargo.lock`, and `wasm/package-lock.json`. Both Cargo lockfiles must
   resolve the same version of `unfold-core` already published on crates.io.
2. Run [CI](../.github/workflows/ci.yml) on the release revision via
   **Actions → CI → Run workflow** (`workflow_dispatch`). Pushes and pull requests
   test the local core. Manual CI stages both bindings against the exact locked
   version from crates.io and removes `private` only from the staged npm package.
   CI builds and tests the packages without publishing them.
3. Once **Required** passes, review the `bindings` artifact and merge the tested
   revision. Save the numeric artifact ID at the end of its download link.

   [Publish](../.github/workflows/publish.yml) allows only the root `README.md`,
   `bindings/README.md`, and `.github/workflows/publish.yml` to differ between
   the reviewed `workflow_dispatch` revision and `main`. If any other file
   changes, run manual CI again and review the new artifact. This includes
   `bindings/python/README.md` and `bindings/wasm/README.md` because each
   package ships its README.
4. **PyPI** — Run **Publish** on `main` with the artifact ID and the upload
   option unchecked. Compare the SHA-256 checksums for all five wheels and
   the source distribution with the reviewed files. Run **Publish** again
   with the same ID and **Upload unfold-py to PyPI** checked. The workflow
   authenticates to PyPI via OIDC in the `pypi` environment.
5. **npm** — Extract the reviewed `bindings` artifact into an empty directory.
   From that directory, run `npm publish ./npm/*.tgz --access public --dry-run`.
   Review the output, then repeat without `--dry-run` to publish manually.

To reproduce source staging locally, use Python 3.11+ and a new output directory.
From the repository root, run `python3 bindings/prepare_release.py target/release-src`.
