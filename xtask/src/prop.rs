// Copyright 2026 Everett Labs Developers
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::collections::hash_map::RandomState;
use std::env::consts::EXE_SUFFIX;
use std::fs;
use std::hash::BuildHasher;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::process::Command;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::SystemTime;

use clap::Args;
use serde::Deserialize;

use crate::ROOT;
use crate::find_command;
use crate::parallelism;
use crate::stdout;

#[derive(Args)]
pub(crate) struct CommandProp {
    #[arg(long, default_value_t = 4)]
    seeds: usize,
    #[arg(long, default_value_t = 200)]
    cases: usize,
    #[arg(long, default_value_t = 0)]
    seed_base: u64,
    /// Mix the base sequence with OS randomness and the clock.
    #[arg(long)]
    random: bool,
    #[arg(long, default_value_t = parallelism().saturating_sub(2).clamp(1, 32))]
    workers: usize,
    /// Only run test names containing this substring.
    #[arg(long)]
    filter: Option<String>,
    /// Reuse the newest release property test executable.
    #[arg(long)]
    no_build: bool,
}

#[derive(Deserialize)]
#[serde(tag = "reason")]
enum CargoMessage {
    #[serde(rename = "compiler-artifact")]
    CompilerArtifact {
        target: CargoTarget,
        executable: Option<PathBuf>,
    },
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
struct CargoTarget {
    name: String,
    kind: Vec<String>,
}

fn cargo_executable(messages: &str) -> Option<PathBuf> {
    messages.lines().find_map(|line| {
        let CargoMessage::CompilerArtifact { target, executable } =
            serde_json::from_str(line).ok()?
        else {
            return None;
        };
        if target.name == "properties" && target.kind.iter().any(|kind| kind == "test") {
            executable
        } else {
            None
        }
    })
}

fn test_names<'a>(listing: &'a str, filter: Option<&str>) -> Vec<&'a str> {
    listing
        .lines()
        .filter_map(|line| line.strip_suffix(": test"))
        .filter(|name| filter.is_none_or(|needle| name.contains(needle)))
        .collect()
}

fn properties_binary(no_build: bool) -> PathBuf {
    if no_build {
        return fs::read_dir(Path::new(ROOT).join("target/release/deps"))
            .expect("build the release property tests first")
            .flatten()
            .filter_map(|entry| {
                let path = entry.path();
                let name = path.file_name()?.to_str()?.strip_prefix("properties-")?;
                let hash = name.strip_suffix(EXE_SUFFIX)?;
                let meta = entry.metadata().ok()?;
                if !meta.is_file()
                    || hash.is_empty()
                    || !hash.bytes().all(|b| b.is_ascii_hexdigit())
                {
                    return None;
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    if meta.permissions().mode() & 0o111 == 0 {
                        return None;
                    }
                }
                Some((meta.modified().ok()?, path))
            })
            .max()
            .expect("no executable found, omit --no-build")
            .1;
    }

    let mut cmd = find_command("cargo");
    cmd.args([
        "test",
        "--release",
        "-p",
        "tests-integration",
        "--test",
        "properties",
        "--no-run",
        "--message-format=json",
    ]);
    cargo_executable(&stdout(&mut cmd)).expect("missing property test executable in cargo output")
}

impl CommandProp {
    pub(crate) fn run(self) {
        assert!(
            self.seeds > 0 && self.cases > 0 && self.workers > 0,
            "seeds, cases and workers must be positive"
        );
        let bin = properties_binary(self.no_build);
        let listing = stdout(Command::new(&bin).arg("--list"));
        let names = test_names(&listing, self.filter.as_deref());
        assert!(!names.is_empty(), "no matching property tests");
        let mut jobs = Vec::new();
        for i in 0..self.seeds {
            let mut seed = self.seed_base.wrapping_add(i as u64);
            if self.random {
                seed = RandomState::new().hash_one((seed, SystemTime::now(), process::id()));
            }
            for &name in &names {
                jobs.push((name, seed));
            }
        }

        run_tests(&bin, &jobs, self.cases, self.workers);
    }
}

fn run_tests(bin: &Path, jobs: &[(&str, u64)], cases: usize, workers: usize) {
    let next = AtomicUsize::new(0);
    let failures = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..workers.min(jobs.len()) {
            scope.spawn(|| {
                while let Some(&(name, seed)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    if !run_test(bin, name, seed, cases) {
                        failures.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    if failures.into_inner() > 0 {
        process::exit(1);
    }
}

fn run_test(bin: &Path, name: &str, seed: u64, cases: usize) -> bool {
    let mut cmd = Command::new(bin);
    cmd.current_dir(Path::new(ROOT).join("tests-integration"))
        .args(["--exact", name])
        .env("UNFOLD_PROP_SEED", seed.to_string())
        .env("UNFOLD_PROP_CASES", cases.to_string());
    let output = cmd.output().expect("run property test");
    if output.status.success() {
        println!("[PASS] {name} seed={seed} cases={cases}");
    } else {
        eprintln!(
            "[FAIL] {name} seed={seed} cases={cases}\n{}{}\n\
             UNFOLD_PROP_SEED={seed} UNFOLD_PROP_CASES={cases} \
             cargo test --release -p tests-integration --test properties -- --exact {name}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    output.status.success()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_only_properties_test_executable() {
        let messages = r#"
not JSON
{"reason":"build-finished","success":true}
{"reason":"compiler-artifact","target":{"kind":["test"],"name":"properties"},"executable":null}
{"reason":"compiler-artifact","target":{"kind":["test"],"name":"properties"}}
{"reason":"compiler-artifact","target":{"kind":["bin"],"name":"properties"},"executable":"/tmp/wrong-bin"}
{"reason":"compiler-artifact","target":{"kind":["test"],"name":"other"},"executable":"/tmp/wrong-test"}
{"reason":"compiler-artifact","target":{"kind":["test"],"name":"properties"},"executable":"C:\\build, \"dir\"\\caf\u00e9-\uD83D\uDE00\\properties-123.exe"}
{"reason":"build-finished","success":true}"#;
        assert_eq!(
            cargo_executable(messages),
            Some(PathBuf::from(
                "C:\\build, \"dir\"\\café-😀\\properties-123.exe"
            ))
        );
    }

    #[test]
    fn ignores_non_matching_or_missing_executables() {
        let messages = r#"
not JSON
{"reason":"build-finished","success":true}
{"reason":"compiler-artifact","target":{"kind":["bin"],"name":"properties"},"executable":"/tmp/wrong-bin"}
{"reason":"compiler-artifact","target":{"kind":["test"],"name":"other"},"executable":"/tmp/wrong-test"}
{"reason":"compiler-artifact","target":{"kind":["test"],"name":"properties"},"executable":null}
{"reason":"compiler-artifact","target":{"kind":["test"],"name":"properties"}}"#;
        assert_eq!(cargo_executable(messages), None);
    }

    #[test]
    fn lists_only_matching_tests() {
        let listing = "contracts_and_tails::bad: test\ninvariance::scale: test\nother: benchmark\n\n2 tests, 1 benchmark";
        assert_eq!(
            test_names(listing, None),
            ["contracts_and_tails::bad", "invariance::scale"]
        );
        assert_eq!(
            test_names(listing, Some("invariance")),
            ["invariance::scale"]
        );
    }
}
