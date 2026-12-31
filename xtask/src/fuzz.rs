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
use std::io;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::process::Command;
use std::process::Stdio;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::SystemTime;

use clap::Args;
use clap::Subcommand;
use clap::ValueEnum;

use crate::ensure_installed;
use crate::find_command;
use crate::run_command;

const ROOT: &str = env!("CARGO_WORKSPACE_DIR");
const TARGETS: &[(&str, &str)] = &[
    (
        "structured_surface",
        "Fit synthetic markets and check pricing, distributions and anchoring",
    ),
    (
        "chain_arbitrary",
        "Check input validation and fits for edge-case chains and settings",
    ),
    (
        "snapshot_arbitrary",
        "Mutate snapshot fields, spline knots and controls",
    ),
    (
        "snapshot_json",
        "Deserialize raw JSON snapshots and query accepted surfaces",
    ),
];

#[derive(Clone, Copy, ValueEnum)]
#[value(rename_all = "snake_case")]
pub(crate) enum TargetArg {
    StructuredSurface,
    ChainArbitrary,
    SnapshotArbitrary,
    SnapshotJson,
    All,
}

impl TargetArg {
    fn names(self) -> impl Iterator<Item = &'static str> {
        let arg = self.to_possible_value().unwrap();
        TARGETS
            .iter()
            .map(|&(name, _)| name)
            .filter(move |name| matches!(self, Self::All) || *name == arg.get_name())
    }
}

#[derive(Subcommand)]
pub(crate) enum CommandFuzz {
    /// List fuzz targets and the integration sweep.
    List,
    /// Run each selected target for a fixed time.
    Run(Run),
    /// Run randomized integration tests concurrently.
    Sweep(Sweep),
    /// Replay corpora and report source line coverage.
    Coverage {
        #[arg(value_enum, default_value = "structured_surface")]
        target: TargetArg,
        /// Include a separate instrumented integration sweep with seed zero.
        #[arg(long)]
        include_sweep: bool,
        /// Cases per integration test when --include-sweep is enabled.
        #[arg(long, default_value_t = 20)]
        sweep_cases: usize,
        /// Write a Shields endpoint file.
        #[arg(long)]
        badge_json: Option<PathBuf>,
    },
    /// Minimize each selected corpus while retaining coverage.
    Merge {
        #[arg(value_enum, default_value = "structured_surface")]
        target: TargetArg,
    },
    /// Run one target on a saved input.
    Repro {
        #[arg(value_parser = clap::builder::PossibleValuesParser::new(TARGETS.iter().map(|&(name, _)| name)))]
        target: String,
        artifact: PathBuf,
    },
}

#[derive(Args)]
pub(crate) struct Run {
    #[arg(value_enum, default_value = "structured_surface")]
    target: TargetArg,
    #[arg(long, default_value_t = 60)]
    seconds: u64,
    #[arg(long, default_value_t = (parallelism() / 2).clamp(1, 8))]
    workers: usize,
    #[arg(long, default_value_t = 60)]
    timeout: u64,
    #[arg(long, default_value_t = 2048)]
    max_len: usize,
    /// Leave empty corpora unseeded.
    #[arg(long)]
    no_seed: bool,
}

#[derive(Args)]
pub(crate) struct Sweep {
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
    /// Reuse the newest release fuzz test executable.
    #[arg(long)]
    no_build: bool,
}

fn parallelism() -> usize {
    thread::available_parallelism().map_or(1, usize::from)
}

impl CommandFuzz {
    pub(crate) fn run(self) {
        match self {
            Self::List => {
                for (name, description) in TARGETS {
                    println!("{name:20} {description}");
                }
                println!("{:20} Run seeded randomized integration tests", "sweep");
            }
            Self::Sweep(options) => options.run(),
            Self::Run(options) => {
                assert!(options.workers > 0, "--workers must be positive");
                ensure_installed("cargo-fuzz", "cargo-fuzz");
                if !options.no_seed {
                    seed_empty(options.target);
                }
                for name in options.target.names() {
                    options.run(name);
                }
            }
            Self::Coverage {
                target,
                include_sweep,
                sweep_cases,
                badge_json,
            } => coverage(target, include_sweep.then_some(sweep_cases), badge_json),
            Self::Merge { target } => {
                ensure_installed("cargo-fuzz", "cargo-fuzz");
                for name in target.names() {
                    merge(name);
                }
            }
            Self::Repro { target, artifact } => {
                let path = artifact.canonicalize().expect("cannot resolve artifact");
                assert!(path.is_file(), "expected an artifact file");
                ensure_installed("cargo-fuzz", "cargo-fuzz");
                let mut cmd = build(&target);
                cmd.arg(path);
                run_command(cmd);
            }
        }
    }
}

fn fuzz_dir() -> PathBuf {
    Path::new(ROOT).join("fuzz")
}

fn corpus(name: &str) -> PathBuf {
    fuzz_dir().join("corpus").join(name)
}

fn seed_empty(target: TargetArg) {
    if target
        .names()
        .any(|name| !corpus(name).exists() || file_count(&corpus(name)) == 0)
    {
        for &(name, _) in TARGETS {
            prepare_corpus(&corpus(name)).expect("prepare seed corpus");
        }
        let mut cmd = find_command("cargo");
        cmd.args([
            "+nightly",
            "run",
            "--manifest-path",
            "fuzz/Cargo.toml",
            "--bin",
            "seed_corpus",
            "--release",
            "--",
        ])
        .arg(fuzz_dir().join("corpus"));
        run_command(cmd);
    }
}

fn stdout(cmd: &mut Command) -> String {
    let result = cmd
        .stderr(Stdio::inherit())
        .output()
        .expect("failed to start command");
    assert!(result.status.success(), "{cmd:?} failed: {}", result.status);
    String::from_utf8(result.stdout).expect("expected UTF-8 command output")
}

fn host() -> String {
    stdout(find_command("rustc").args(["+nightly", "-vV"]))
        .lines()
        .find_map(|line| line.strip_prefix("host: "))
        .expect("missing nightly rustc host triple")
        .to_owned()
}

fn cargo_fuzz(action: &str, name: &str) -> Command {
    let mut cmd = find_command("cargo");
    cmd.args(["+nightly", "fuzz", action, "--fuzz-dir"])
        .arg(fuzz_dir())
        .arg(name);
    cmd
}

fn build(name: &str) -> Command {
    run_command(cargo_fuzz("build", name));
    let target = fuzz_dir().join("target");
    let logs = target.join("logs").join(name);
    fs::create_dir_all(&logs).expect("create fuzz log directory");
    let mut cmd = Command::new(
        target
            .join(host())
            .join("release")
            .join(format!("{name}{EXE_SUFFIX}")),
    );
    cmd.current_dir(logs);
    cmd
}

impl Run {
    fn run(&self, name: &str) {
        let corpus = corpus(name);
        let artifacts = fuzz_dir().join("artifacts").join(name);
        prepare_corpus(&corpus).expect("prepare corpus");
        fs::create_dir_all(&artifacts).expect("create artifact directory");
        let mut cmd = build(name);
        cmd.arg(corpus)
            .arg(format!("-artifact_prefix={}/", artifacts.display()))
            .arg(format!("-max_total_time={}", self.seconds))
            .arg(format!("-timeout={}", self.timeout))
            .arg(format!("-max_len={}", self.max_len))
            .arg("-print_final_stats=1");
        if self.workers > 1 {
            cmd.arg(format!("-workers={}", self.workers))
                .arg(format!("-jobs={}", self.workers));
        }
        println!("{cmd:?}");
        if !cmd.status().expect("start libFuzzer").success() {
            eprintln!(
                "Reproduce with cargo x fuzz repro {name} <artifact>\nArtifacts in {}",
                artifacts.display()
            );
            process::exit(1);
        }
    }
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
            || field(field(line, "target")?, "name")? != r#""fuzz""#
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

fn sweep_binary(no_build: bool) -> PathBuf {
    if no_build {
        return fs::read_dir(Path::new(ROOT).join("target/release/deps"))
            .expect("build the release sweep first")
            .flatten()
            .filter_map(|entry| {
                let path = entry.path();
                let name = path.file_name()?.to_str()?.strip_prefix("fuzz-")?;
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
    build_sweep(false)
}

fn build_sweep(instrument: bool) -> PathBuf {
    let mut cmd = find_command("cargo");
    if instrument {
        cmd.arg("+nightly");
    }
    cmd.args([
        "test",
        "--release",
        "-p",
        "tests-integration",
        "--test",
        "fuzz",
        "--no-run",
        "--message-format=json",
    ]);
    if instrument {
        let target = fuzz_dir().join("target/sweep-cov");
        // Build scripts and proc macros can emit profiles too. Keep those out of the report.
        cmd.arg("--target-dir")
            .arg(&target)
            .env("RUSTFLAGS", "-C instrument-coverage")
            .env("LLVM_PROFILE_FILE", target.join("build-%p-%m.profraw"));
    }
    cargo_executable(&stdout(&mut cmd)).expect("missing fuzz test executable in cargo output")
}

impl Sweep {
    fn run(&self) {
        assert!(
            self.seeds > 0 && self.cases > 0 && self.workers > 0,
            "seeds, cases and workers must be positive"
        );
        let bin = sweep_binary(self.no_build);
        let listing = stdout(Command::new(&bin).arg("--list"));
        let names = test_names(&listing, self.filter.as_deref());
        assert!(!names.is_empty(), "no matching fuzz tests");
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

        run_tests(&bin, &jobs, self.cases, self.workers, None);
    }
}

fn run_tests(
    bin: &Path,
    jobs: &[(&str, u64)],
    cases: usize,
    workers: usize,
    profile_dir: Option<&Path>,
) {
    let next = AtomicUsize::new(0);
    let failures = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..workers.min(jobs.len()) {
            scope.spawn(|| {
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(name, seed)) = jobs.get(idx) else {
                        break;
                    };
                    let profile =
                        profile_dir.map(|dir| dir.join(format!("sweep-{idx}-%p-%m.profraw")));
                    if !run_test(bin, name, seed, cases, profile.as_deref()) {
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

fn run_test(bin: &Path, name: &str, seed: u64, cases: usize, profile: Option<&Path>) -> bool {
    let mut cmd = Command::new(bin);
    cmd.current_dir(Path::new(ROOT).join("tests-integration"))
        .args(["--exact", name])
        .env("UNFOLD_FUZZ_SEED", seed.to_string())
        .env("UNFOLD_FUZZ_CASES", cases.to_string());
    if let Some(path) = profile {
        cmd.arg("--test-threads=1").env("LLVM_PROFILE_FILE", path);
    }
    let output = cmd.output().expect("run fuzz test");
    if output.status.success() {
        println!("[PASS] {name} seed={seed} cases={cases}");
    } else {
        eprintln!(
            "[FAIL] {name} seed={seed} cases={cases}\n{}{}\n\
             UNFOLD_FUZZ_SEED={seed} UNFOLD_FUZZ_CASES={cases} \
             cargo test --release -p tests-integration --test fuzz -- --exact {name}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    output.status.success()
}

fn llvm_tool(bin: &Path, name: &str) -> PathBuf {
    let path = bin.join(format!("{name}{EXE_SUFFIX}"));
    assert!(
        path.is_file(),
        "Missing {name}. Run rustup component add --toolchain nightly llvm-tools"
    );
    path
}

fn sweep_coverage(cases: usize, dir: &Path) -> (PathBuf, Vec<PathBuf>) {
    let bin = build_sweep(true);
    if dir.exists() {
        fs::remove_dir_all(dir).expect("clear previous sweep profiles");
    }
    fs::create_dir_all(dir).expect("create sweep profile directory");
    // Listing an instrumented binary also writes a profile. Keep it out of the merge.
    let listing = stdout(Command::new(&bin).arg("--list").env(
        "LLVM_PROFILE_FILE",
        fuzz_dir().join("target/sweep-cov/list-%p-%m.profraw"),
    ));
    let jobs: Vec<_> = test_names(&listing, None)
        .into_iter()
        .map(|name| (name, 0))
        .collect();
    assert!(!jobs.is_empty(), "no integration tests found for coverage");

    // Give each test its own LLVM counters to avoid contention across tests.
    let workers = parallelism().saturating_sub(2).clamp(1, 8);
    run_tests(&bin, &jobs, cases, workers, Some(dir));

    let profiles: Vec<_> = fs::read_dir(dir)
        .expect("read sweep profile directory")
        .map(|entry| entry.expect("read sweep profile").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "profraw") && path.is_file())
        .collect();
    assert!(
        profiles.len() >= jobs.len(),
        "missing sweep coverage profiles"
    );
    (bin, profiles)
}

fn coverage(target: TargetArg, sweep_cases: Option<usize>, badge: Option<PathBuf>) {
    assert!(sweep_cases != Some(0), "--sweep-cases must be positive");
    let triple = host();
    let sysroot = stdout(find_command("rustc").args(["+nightly", "--print", "sysroot"]));
    let tools = Path::new(sysroot.trim())
        .join("lib/rustlib")
        .join(&triple)
        .join("bin");
    let cov = llvm_tool(&tools, "llvm-cov");
    let profdata = llvm_tool(&tools, "llvm-profdata");
    ensure_installed("cargo-fuzz", "cargo-fuzz");
    seed_empty(target);

    let coverage = fuzz_dir().join("coverage");
    // cargo-fuzz builds coverage binaries in a separate target directory under its working
    // directory.
    let binaries = Path::new(ROOT)
        .join("target")
        .join(&triple)
        .join("coverage")
        .join(&triple)
        .join("release");
    let mut profiles = Vec::new();
    let mut report = Command::new(cov);
    report.arg("report");
    for name in target.names() {
        let mut cmd = cargo_fuzz("coverage", name);
        cmd.arg(corpus(name));
        run_command(cmd);
        if !profiles.is_empty() {
            report.arg("-object");
        }
        report.arg(binaries.join(format!("{name}{EXE_SUFFIX}")));
        profiles.push(coverage.join(name).join("coverage.profdata"));
    }
    if let Some(cases) = sweep_cases {
        let (bin, raw) = sweep_coverage(cases, &coverage.join("sweep"));
        profiles.extend(raw);
        report.arg("-object").arg(bin);
    }
    let profile = if profiles.len() == 1 {
        profiles.remove(0)
    } else {
        let merged = coverage.join("all.profdata");
        let mut cmd = Command::new(profdata);
        cmd.args(["merge", "-sparse"])
            .args(profiles)
            .arg("-o")
            .arg(&merged);
        run_command(cmd);
        merged
    };
    report
        .arg("-instr-profile")
        .arg(profile)
        .arg(Path::new(ROOT).join("crates/unfold-core/src"));
    let output = stdout(&mut report);
    let (table, pct) = coverage_table(&output).expect("missing line coverage in llvm-cov report");
    println!("{table}");
    if let Some(path) = badge {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).expect("create badge directory");
        }
        fs::write(path, badge_json(pct)).expect("write coverage badge");
    }
}

// llvm-cov reports regions, functions, lines and (optionally) branches in that order.
fn coverage_table(output: &str) -> Option<(String, f64)> {
    let mut lines = output
        .lines()
        .filter(|line| !line.trim().is_empty() && !line.starts_with("---"));
    let header = lines.next()?;
    let mut rows = Vec::new();
    for line in lines {
        let percent = line
            .split_whitespace()
            .filter_map(|s| s.strip_suffix('%'))
            .nth(2)?
            .parse::<f64>()
            .ok()?;
        if line.split_whitespace().next() == Some("TOTAL") {
            rows.sort_by(|(a, _): &(f64, &str), (b, _)| a.total_cmp(b));
            let table = std::iter::once(header)
                .chain(rows.into_iter().map(|(_, line)| line))
                .chain([line])
                .collect::<Vec<_>>()
                .join("\n");
            return Some((table, percent));
        }
        rows.push((percent, line));
    }
    None
}

fn badge_json(percent: f64) -> String {
    let color = if percent >= 90.0 {
        "brightgreen"
    } else if percent >= 80.0 {
        "green"
    } else if percent >= 70.0 {
        "yellowgreen"
    } else if percent >= 60.0 {
        "yellow"
    } else {
        "orange"
    };
    format!(
        r#"{{"schemaVersion":1,"label":"fuzz coverage","message":"{percent:.1}%","color":"{color}"}}"#
    )
}

fn file_count(dir: &Path) -> usize {
    fs::read_dir(dir)
        .expect("read corpus")
        .filter(|entry| {
            entry
                .as_ref()
                .expect("read corpus entry")
                .file_type()
                .expect("read file type")
                .is_file()
        })
        .count()
}

// On Unix publish new corpora through relative symlinks so a single rename
// replaces the link. Only manage sibling directories created by this CLI.
#[cfg(unix)]
fn managed_target(dir: &Path) -> io::Result<PathBuf> {
    let target = fs::read_link(dir)?;
    let name = dir.file_name().unwrap().to_string_lossy();
    let file = target.to_string_lossy();
    let managed = file == format!(".{name}.initial")
        || file
            .strip_prefix(&format!(".{name}.merge-"))
            .is_some_and(|suffix| {
                !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit() || b == b'-')
            });
    if !managed {
        return Err(io::Error::other(format!(
            "unmanaged corpus symlink {}",
            dir.display()
        )));
    }
    Ok(dir.with_file_name(target))
}

fn prepare_corpus(dir: &Path) -> io::Result<()> {
    if dir.symlink_metadata().is_ok() {
        if dir.is_dir() {
            return Ok(());
        }
        #[cfg(unix)]
        if dir.is_symlink() {
            // A restored cache may contain the link without its backing directory.
            return fs::create_dir(managed_target(dir)?);
        }
        return Err(io::Error::other(format!(
            "expected a corpus directory at {}",
            dir.display()
        )));
    }
    #[cfg(unix)]
    {
        let name = dir.file_name().unwrap().to_string_lossy();
        let initial = dir.with_file_name(format!(".{name}.initial"));
        fs::create_dir_all(&initial)?;
        std::os::unix::fs::symlink(initial.file_name().unwrap(), dir)
    }
    #[cfg(not(unix))]
    fs::create_dir_all(dir)
}

// Remove unfinished output even if the command fails or produces an empty corpus.
struct PendingCorpus {
    path: PathBuf,
    suffix: String,
    published: bool,
}

impl PendingCorpus {
    fn create(dir: &Path) -> io::Result<Self> {
        let name = dir.file_name().unwrap().to_string_lossy();
        let nanos = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let mut counter = 0u64;
        loop {
            let suffix = format!("{nanos}-{}-{counter}", process::id());
            let path = dir.with_file_name(format!(".{name}.merge-{suffix}"));
            match fs::create_dir(&path) {
                Ok(()) => {
                    return Ok(Self {
                        path,
                        suffix,
                        published: false,
                    });
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => counter += 1,
                Err(err) => return Err(err),
            }
        }
    }
}

impl Drop for PendingCorpus {
    fn drop(&mut self) {
        if self.published {
            return;
        }
        if let Err(err) = fs::remove_dir_all(&self.path) {
            eprintln!("Failed to clean up {}: {err}", self.path.display());
        }
    }
}

fn replace_corpus(dir: &Path, mut new: PendingCorpus) -> io::Result<()> {
    let name = dir.file_name().unwrap().to_string_lossy();
    let suffix = &new.suffix;
    #[cfg(unix)]
    if dir.is_symlink() {
        let old = managed_target(dir)?;
        let link = dir.with_file_name(format!(".{name}.link-{suffix}"));
        std::os::unix::fs::symlink(new.path.file_name().unwrap(), &link)?;
        if let Err(err) = fs::rename(&link, dir) {
            fs::remove_file(link)?;
            return Err(err);
        }
        new.published = true;
        return fs::remove_dir_all(old);
    }
    // Keep a backup of a plain directory until the new one is in place.
    let backup = dir.with_file_name(format!(".{name}.backup-{suffix}"));
    fs::rename(dir, &backup)?;
    if let Err(err) = fs::rename(&new.path, dir) {
        fs::rename(backup, dir)?;
        return Err(err);
    }
    new.published = true;
    fs::remove_dir_all(backup)
}

fn merge(name: &str) {
    let dir = corpus(name);
    if !dir.exists() || file_count(&dir) == 0 {
        println!("{name}: empty corpus, skipping");
        return;
    }
    let mut cmd = build(name);
    let before = file_count(&dir);
    let new = PendingCorpus::create(&dir).expect("create temporary corpus");
    cmd.arg("-merge=1")
        .arg(&new.path)
        .arg(&dir)
        .arg("-timeout=30");
    run_command(cmd);
    let after = file_count(&new.path);
    assert!(
        after > 0,
        "merge produced no inputs, original corpus retained"
    );
    replace_corpus(&dir, new).expect("replace corpus");
    println!("{name}: {before} -> {after} corpus files");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_merge_discards_only_the_pending_directory() {
        let root = PendingCorpus::create(&std::env::temp_dir().join("fuzz-test")).unwrap();
        let dir = root.path.join("sample");
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("original"), b"seed").unwrap();
        let first = PendingCorpus::create(&dir).unwrap();
        let second = PendingCorpus::create(&dir).unwrap();
        assert_ne!(first.path, second.path);
        let discarded = first.path.clone();
        fs::write(first.path.join("partial"), b"input").unwrap();
        drop(first);
        assert!(!discarded.exists());
        assert!(dir.join("original").is_file());
        fs::write(second.path.join("new"), b"input").unwrap();
        replace_corpus(&dir, second).unwrap();
        assert!(dir.join("new").is_file());
        assert_eq!(fs::read_dir(&root.path).unwrap().count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn repairs_missing_managed_directory_and_replaces_link() {
        let root = PendingCorpus::create(&std::env::temp_dir().join("fuzz-test")).unwrap();
        let dir = root.path.join("sample");
        prepare_corpus(&dir).unwrap();
        let old = managed_target(&dir).unwrap();
        fs::remove_dir(&old).unwrap();
        prepare_corpus(&dir).unwrap();
        assert!(dir.is_dir());
        let new = PendingCorpus::create(&dir).unwrap();
        fs::write(new.path.join("new"), b"input").unwrap();
        replace_corpus(&dir, new).unwrap();
        assert!(!old.exists());
        assert!(dir.join("new").is_file());
        assert_eq!(fs::read_dir(&root.path).unwrap().count(), 2);

        let other = root.path.join("other");
        std::os::unix::fs::symlink("unmanaged", &other).unwrap();
        assert!(prepare_corpus(&other).is_err());
        assert!(!root.path.join("unmanaged").exists());
    }

    #[test]
    fn extracts_only_fuzz_executable() {
        let messages = r#"
{"reason":"compiler-artifact","target":{"name":"fuzz"},"executable":null}
{"reason":"compiler-artifact","target":{"name":"other"},"executable":"/tmp/wrong"}
{"reason":"compiler-artifact","target":{"kind":["test"], "name": "fuzz"},"executable":"C:\\build, dir\\fuzz-123.exe"}
{"reason":"build-finished","success":true}"#;
        assert_eq!(
            cargo_executable(messages),
            Some(PathBuf::from(r"C:\build, dir\fuzz-123.exe"))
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

    #[test]
    fn sorts_lines_and_keeps_total_last() {
        let output = "Filename Regions Missed Cover Functions Missed Cover Lines Missed Cover Branches Missed Cover
------------------
two words.rs 1 1 0% 1 1 0% 10 1 90% 0 0 -
a.rs 1 0 100% 1 0 100% 10 8 20% 2 0 100%
------------------
TOTAL 2 1 50% 2 1 50% 20 9 55.00% 2 0 100%";
        let (table, pct) = coverage_table(output).unwrap();
        assert_eq!(pct, 55.0);
        assert!(table.lines().nth(1).unwrap().starts_with("a.rs"));
        assert!(table.lines().last().unwrap().starts_with("TOTAL"));
        assert!(coverage_table("Filename\n---").is_none());
    }

    #[test]
    fn formats_badge() {
        assert_eq!(
            badge_json(81.27),
            r#"{"schemaVersion":1,"label":"fuzz coverage","message":"81.3%","color":"green"}"#
        );
        assert!(badge_json(50.0).contains("orange"));
        assert!(badge_json(90.0).contains("brightgreen"));
    }
}
