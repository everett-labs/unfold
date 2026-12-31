# Fuzzing Unfold

Run the commands from the repository root. For libFuzzer, install nightly and cargo-fuzz. Coverage also needs nightly's LLVM tools.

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

The default target for `run`, `merge` and `coverage` is `structured_surface`. Use `all` to process all four in sequence. The run time budget applies to each target. Use `--rss-limit-mb` to set a positive resident memory limit per worker (default 2048 MB).

Empty corpora get starter inputs unless you pass `--no-seed`. Worker logs stay in `fuzz/target/logs/<target>/`. Replace `crash-HASH` with the saved artifact filename.

## Minimize and measure

```sh
cargo x fuzz merge snapshot_arbitrary
cargo x fuzz coverage snapshot_arbitrary
cargo x fuzz coverage all --badge-json fuzz/coverage/badge.json
```

Stop writers before minimizing a corpus. On Unix the CLI uses relative symlinks in `fuzz/corpus/` to switch between corpus directories atomically. Coverage replays the selected corpora and lists files in `crates/unfold-core/src/` by increasing line coverage. With `all`, it merges the four libFuzzer profiles and reads all four binaries. The optional Shields endpoint file contains the total line percentage.

## Scheduled coverage

The [fuzz workflow](../.github/workflows/fuzz.yml) runs on Mondays and Thursdays at 03:00 UTC and supports manual runs. It restores cached corpora and runs all four targets for 90 seconds each by default. Manual runs can override the time per target with `seconds`.

On failure, the workflow summary provides replay commands. Artifacts and logs remain available for 30 days. On success, the workflow minimizes the corpora and reports line coverage. Successful runs on `main` publish `fuzz-coverage.json` to the `badges` branch.
