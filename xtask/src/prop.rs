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

// Cargo emits one object per line. Split fields only at the current object depth,
// so nested target metadata and strings containing punctuation cannot spoof keys.
fn field<'a>(object: &'a str, key: &str) -> Option<&'a str> {
    let body = object.trim().strip_prefix('{')?.strip_suffix('}')?;
    let mut depth = 0usize;
    let mut quoted = false;
    let mut escaped = false;
    let mut start = 0;
    for (end, ch) in body.char_indices().chain([(body.len(), ',')]) {
        match ch {
            _ if escaped => escaped = false,
            '\\' if quoted => escaped = true,
            '"' => quoted = !quoted,
            _ if quoted => {}
            '{' | '[' => depth += 1,
            '}' | ']' => depth = depth.checked_sub(1)?,
            ',' if depth == 0 => {
                let (k, v) = body[start..end].split_once(':')?;
                if k.trim().strip_prefix('"')?.strip_suffix('"')? == key {
                    return Some(v.trim());
                }
                start = end + 1;
            }
            _ => {}
        }
    }
    None
}

fn json_string(value: &str) -> Option<String> {
    let mut chars = value.strip_prefix('"')?.strip_suffix('"')?.chars();
    let mut result = String::new();
    while let Some(c) = chars.next() {
        if c != '\\' {
            result.push(c);
            continue;
        }
        result.push(match chars.next()? {
            c @ ('"' | '\\' | '/') => c,
            't' => '\t',
            'n' => '\n',
            'r' => '\r',
            'b' => '\x08',
            'f' => '\x0c',
            'u' => char::from_u32(
                u32::from_str_radix(&chars.by_ref().take(4).collect::<String>(), 16).ok()?,
            )?,
            _ => return None,
        });
    }
    Some(result)
}

fn cargo_executable(messages: &str) -> Option<PathBuf> {
    messages.lines().find_map(|line| {
        if field(line, "reason")? != r#""compiler-artifact""#
            || field(field(line, "target")?, "name")? != r#""properties""#
        {
            return None;
        }
        json_string(field(line, "executable")?).map(PathBuf::from)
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
                if i == 0 || !name.starts_with("api_edges::") {
                    jobs.push((name, seed));
                }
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
    fn extracts_only_properties_executable() {
        let messages = r#"
{"reason":"compiler-artifact","target":{"name":"properties"},"executable":null}
{"reason":"compiler-artifact","target":{"name":"other"},"executable":"/tmp/wrong"}
{"reason":"compiler-artifact","target":{"kind":["test"], "name": "properties"},"executable":"C:\\build, dir\\properties-123.exe"}
{"reason":"build-finished","success":true}"#;
        assert_eq!(
            cargo_executable(messages),
            Some(PathBuf::from(r"C:\build, dir\properties-123.exe"))
        );
        assert_eq!(cargo_executable("not JSON"), None);
    }

    #[test]
    fn lists_only_matching_tests() {
        let listing = "api_edges::bad: test\ninvariance::scale: test\nother: benchmark\n\n2 tests, 1 benchmark";
        assert_eq!(
            test_names(listing, None),
            ["api_edges::bad", "invariance::scale"]
        );
        assert_eq!(
            test_names(listing, Some("invariance")),
            ["invariance::scale"]
        );
    }
}
