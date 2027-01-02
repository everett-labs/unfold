// Copyright 2027 Everett Labs Developers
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

mod imports;
mod layers;
mod syntax;
mod visibility;

use super::*;

const CORE: &str = "unfold-core";
const SAMPLE: &str = "sample";
const LIB: &str = "src/lib.rs";

type Files<'a> = &'a [(&'a str, &'a str)];

fn fixture(crate_name: &str, files: Files<'_>) -> CrateScan {
    let mut scan = CrateScan::new(crate_name, Path::new("src"));
    for &(path, source) in files {
        let names = path.split('/');
        let scope = names.fold(SourceScope::Production, classify_entry);
        scan.collect_source(Path::new(path), scope, source.into());
    }
    scan
}

fn scan_files(crate_name: &str, files: Files<'_>) -> Vec<String> {
    fixture(crate_name, files).run(RULES, &WorkspaceModules::new())
}

fn scan_rule(rule: &dyn Rule, crate_name: &str, files: Files<'_>) -> Vec<String> {
    fixture(crate_name, files).run(&[rule], &WorkspaceModules::new())
}

fn scan_one(source: &str) -> Vec<String> {
    scan_files(SAMPLE, &[(LIB, source)])
}

fn count(errors: &[String], substring: &str) -> usize {
    errors
        .iter()
        .filter(|error| error.contains(substring))
        .count()
}

#[track_caller]
fn assert_counts(errors: &[String], expected: &[(&str, usize)]) {
    for &(substring, expected_count) in expected {
        assert_eq!(
            count(errors, substring),
            expected_count,
            "{substring}: {errors:?}"
        );
    }
    let total: usize = expected.iter().map(|(_, count)| count).sum();
    assert_eq!(errors.len(), total, "{errors:?}");
}

#[track_caller]
fn assert_one(errors: &[String], substring: &str) {
    assert_counts(errors, &[(substring, 1)]);
}

#[track_caller]
fn accepts(errors: &[String]) {
    assert!(errors.is_empty(), "{errors:?}");
}

#[track_caller]
fn rejects(errors: &[String], substring: &str) {
    assert!(count(errors, substring) > 0, "{substring}: {errors:?}");
}
