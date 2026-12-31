# Fuzzing Unfold

Run the commands from the repository root. The integration sweep uses the workspace toolchain. For libFuzzer, install nightly and cargo-fuzz. Coverage also needs nightly's LLVM tools.

```sh
rustup toolchain install nightly
cargo install --locked cargo-fuzz
rustup component add --toolchain nightly llvm-tools
cargo x fuzz list
```

| Target | What it checks |
| --- | --- |
| `structured_surface` | Fits synthetic markets with varying rates, dividends, delivery groups and quote noise. Checks pricing, distributions, interpolation, audited snapshots and anchored refits. |
| `chain_arbitrary` | Exercises validation, error indices and successful fits with extreme values and varied fit settings. |
| `snapshot_arbitrary` | Mutates typed snapshot fields and spline data, then queries accepted surfaces. |
| `snapshot_json` | Feeds raw bytes to the JSON loader and checks accepted snapshots. |

## Run and replay

```sh
cargo x fuzz run structured_surface --seconds 60 --workers 4
cargo x fuzz run all --timeout 60 --max-len 2048
cargo x fuzz repro snapshot_json fuzz/artifacts/snapshot_json/crash-HASH
```

The default target for `run`, `merge` and `coverage` is `structured_surface`. Use `all` to process all four in sequence. The run time budget applies to each target. Empty corpora get starter inputs unless you pass `--no-seed`. Worker logs stay in `fuzz/target/logs/<target>/`. Replace `crash-HASH` with the saved artifact filename.

## Sweep integration tests

```sh
cargo x fuzz sweep --seeds 4 --cases 200 --seed-base 0 --workers 8
cargo x fuzz sweep --no-build --random --filter invariance
```

Each matching test runs once per seed, except `api_edges::` tests which run once per sweep. Use `--no-build` only when the release test binary is current. Failures print a replay command with the exact test, seed and case count.

## Minimize and measure

```sh
cargo x fuzz merge snapshot_arbitrary
cargo x fuzz coverage snapshot_arbitrary
cargo x fuzz coverage all --badge-json fuzz/coverage/badge.json
cargo x fuzz coverage all --include-sweep --sweep-cases 20
```

Stop writers before minimizing a corpus. On Unix the CLI uses relative symlinks in `fuzz/corpus/` to switch between corpus directories atomically. Coverage replays the saved inputs, merges profiles for `all`, and lists source files by increasing line coverage. The optional Shields endpoint file contains the total line percentage.

By default, coverage only replays the selected libFuzzer corpora. Add `--include-sweep` to merge in the integration tests with seed 0. Each test runs in a separate process, with up to eight running at once. The default is 20 cases per test. Override it with `--sweep-cases`. The instrumented sweep builds separately in `fuzz/target/sweep-cov/`. The combined report measures lines in `crates/unfold-core/src/`.

## Scheduled coverage

The [fuzz workflow](../.github/workflows/fuzz.yml) runs on Mondays and Thursdays at 03:00 UTC and supports manual runs. It restores cached corpora, runs a randomized sweep and all four targets, then minimizes the corpora. The workflow summary includes coverage and replay commands for failures. Failure artifacts and logs remain available for 30 days.

Successful runs on `main` publish the combined coverage badge to the `badges` branch. The badge uses the fixed-seed coverage sweep. Manual sweep inputs control the separate randomized run.
