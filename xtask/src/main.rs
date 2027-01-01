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

#![deny(clippy::tests_outside_test_module)]

mod docs;
mod fuzz;
mod lint;
mod lint_config;
mod prop;

use std::process::Command as StdCommand;
use std::process::Stdio;
use std::thread;

use clap::Parser;
use clap::Subcommand;

use crate::docs::check as check_docs;
use crate::fuzz::CommandFuzz;
use crate::lint::check as check_sources;
use crate::lint_config::check as check_lint_config;
use crate::prop::CommandProp;

const ROOT: &str = env!("CARGO_WORKSPACE_DIR");

#[derive(Parser)]
struct Command {
    #[clap(subcommand)]
    sub: SubCommand,
}

impl Command {
    fn run(self) {
        match self.sub {
            SubCommand::Build(cmd) => cmd.run(),
            SubCommand::CheckDocs => check_docs(),
            SubCommand::Fuzz(cmd) => cmd.run(),
            SubCommand::Lint(cmd) => cmd.run(),
            SubCommand::Prop(cmd) => cmd.run(),
            SubCommand::Test(cmd) => cmd.run(),
        }
    }
}

#[derive(Subcommand)]
enum SubCommand {
    #[clap(about = "Compile workspace packages.")]
    Build(CommandBuild),
    #[clap(about = "Check README links and registry compatibility.")]
    CheckDocs,
    #[command(subcommand, about = "Run coverage-guided libFuzzer targets.")]
    Fuzz(CommandFuzz),
    #[clap(about = "Run format, clippy, TOML, spellcheck, license, README, and rustdoc checks.")]
    Lint(CommandLint),
    #[command(about = "Run randomized property tests across multiple seeds.")]
    Prop(CommandProp),
    #[clap(about = "Run workspace tests.")]
    Test(CommandTest),
}

#[derive(Parser)]
struct CommandBuild {
    #[arg(long, help = "Assert that `Cargo.lock` will remain unchanged.")]
    locked: bool,
}

impl CommandBuild {
    fn run(self) {
        run_command(make_build_cmd(self.locked));
    }
}

#[derive(Parser)]
struct CommandTest {
    #[arg(long, help = "Run tests in release mode.")]
    release: bool,
    #[arg(long, help = "Do not capture test output.")]
    no_capture: bool,
}

impl CommandTest {
    fn run(self) {
        run_command(self.command());
    }

    fn command(&self) -> StdCommand {
        let mut cmd = find_command("cargo");
        cmd.args(["test", "--workspace"]);
        if self.release {
            cmd.arg("--release");
        }
        if self.no_capture {
            cmd.args(["--", "--nocapture"]);
        }
        cmd
    }
}

#[derive(Parser)]
#[clap(name = "lint")]
struct CommandLint {
    #[arg(long, help = "Automatically apply lint suggestions.")]
    fix: bool,
}

impl CommandLint {
    fn run(self) {
        check_docs();
        check_sources().expect("failed to read production sources");
        check_lint_config().expect("failed to read lint configuration");
        run_command(make_clippy_cmd(self.fix));
        run_command(make_format_cmd(self.fix));
        run_command(make_taplo_cmd(self.fix));
        run_command(make_typos_cmd());
        run_command(make_hawkeye_cmd(self.fix));
        run_command(make_doc_cmd());
    }
}

fn parallelism() -> usize {
    thread::available_parallelism().map_or(1, usize::from)
}

fn stdout(cmd: &mut StdCommand) -> String {
    let result = cmd
        .stderr(Stdio::inherit())
        .output()
        .expect("failed to start command");
    let failure = format!("{cmd:?} failed: {}", result.status);
    let output = result
        .status
        .success()
        .then_some(result.stdout)
        .expect(&failure);
    String::from_utf8(output).expect("expected UTF-8 command output")
}

fn find_command(cmd: &str) -> StdCommand {
    let missing = format!("{cmd} not found");
    let exe = which::which(cmd).expect(&missing);
    let mut cmd = StdCommand::new(exe);
    cmd.current_dir(ROOT);
    cmd
}

fn ensure_installed(bin: &str, crate_name: &str) {
    if which::which(bin).is_err() {
        let mut cmd = find_command("cargo");
        cmd.args(["install", "--locked", crate_name]);
        run_command(cmd);
    }
}

fn run_command(mut cmd: StdCommand) {
    println!("{cmd:?}");
    let status = cmd.status().expect("failed to execute process");
    let failure = format!("command failed: {status}");
    status.success().then_some(()).expect(&failure);
}

fn make_build_cmd(locked: bool) -> StdCommand {
    let mut cmd = find_command("cargo");
    cmd.args([
        "build",
        "--workspace",
        "--all-features",
        "--tests",
        "--examples",
        "--benches",
        "--bins",
    ]);
    if locked {
        cmd.arg("--locked");
    }
    cmd
}

fn make_format_cmd(fix: bool) -> StdCommand {
    let mut cmd = find_command("cargo");
    cmd.args(["+nightly", "fmt", "--all"]);
    if !fix {
        cmd.arg("--check");
    }
    cmd
}

fn make_clippy_cmd(fix: bool) -> StdCommand {
    let mut cmd = find_command("cargo");
    cmd.args([
        "+nightly",
        "clippy",
        "--tests",
        "--all-features",
        "--all-targets",
        "--workspace",
    ]);
    if fix {
        cmd.args(["--allow-staged", "--allow-dirty", "--fix"]);
    } else {
        cmd.args(["--", "-D", "warnings"]);
    }
    cmd
}

fn make_doc_cmd() -> StdCommand {
    let mut cmd = find_command("cargo");
    cmd.env("RUSTDOCFLAGS", "-D warnings --cfg docsrs");
    cmd.args([
        "+nightly",
        "doc",
        "--workspace",
        "--all-features",
        "--no-deps",
    ]);
    cmd
}

fn make_hawkeye_cmd(fix: bool) -> StdCommand {
    ensure_installed("hawkeye", "hawkeye");
    let mut cmd = find_command("hawkeye");
    if fix {
        cmd.args(["format"]);
    } else {
        cmd.args(["check"]);
    }
    cmd
}

fn make_typos_cmd() -> StdCommand {
    ensure_installed("typos", "typos-cli");
    find_command("typos")
}

fn make_taplo_cmd(fix: bool) -> StdCommand {
    ensure_installed("taplo", "taplo-cli");
    let mut cmd = find_command("taplo");
    if fix {
        cmd.args(["format"]);
    } else {
        cmd.args(["format", "--check"]);
    }
    cmd
}

fn main() {
    let cmd = Command::parse();
    cmd.run()
}
