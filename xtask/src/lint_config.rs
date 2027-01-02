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

//! Verify standalone binding lint tables against the workspace and check
//! crate-level guards in libraries and bindings against `unfold-core`.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::path::Path;

use syn::Meta;
use syn::punctuated::Punctuated;

use crate::ROOT;
use crate::lint::entries;
use crate::lint::finish;

pub(super) fn check() -> io::Result<()> {
    let root = Path::new(ROOT);
    let mut errors = Vec::new();
    let read = |path: &str| fs::read_to_string(root.join(path));
    let mut libs = Vec::new();
    let mut bindings = Vec::new();

    for parent in ["bindings", "crates"] {
        for (name, dir) in entries(&root.join(parent))? {
            if !dir.join("Cargo.toml").is_file() {
                continue;
            }
            let path = format!("{parent}/{name}/src/lib.rs");
            if parent == "bindings" {
                let manifest = format!("{parent}/{name}/Cargo.toml");
                let source = read(&manifest)?;
                bindings.push((name, manifest, source));
            }
            if path != CORE_LIB && root.join(&path).is_file() {
                libs.push((path.clone(), read(&path)?));
            } else if parent == "bindings" {
                errors.push(format!("{path}: missing crate root"));
            }
        }
    }

    if bindings.is_empty() {
        errors.push("bindings/: no binding crates with Cargo.toml found".into());
    } else {
        check_manifest_sync(&read("Cargo.toml")?, &bindings, &mut errors);
        check_crate_guard_sync(&read(CORE_LIB)?, &libs, &mut errors);
    }
    finish(errors, "Lint config checks passed");
    Ok(())
}

pub(super) fn meta_list_args(meta: &Meta) -> Option<Punctuated<Meta, syn::Token![,]>> {
    let list = meta.require_list().ok()?;
    list.parse_args_with(Punctuated::parse_terminated).ok()
}

const GUARD: &str = "`#![cfg_attr(not(test), deny(...))]`";
const CORE_LIB: &str = "crates/unfold-core/src/lib.rs";

type Table = BTreeMap<String, String>;

type Manifest = (String, String, String);

fn check_manifest_sync(root: &str, bindings: &[Manifest], errors: &mut Vec<String>) {
    let mut table = |section| parse_table("Cargo.toml", root, section, errors);
    let rust = table("workspace.lints.rust");
    let clippy = table("workspace.lints.clippy");
    let (Some(rust), Some(clippy)) = (rust, clippy) else {
        return;
    };

    for (name, path, source) in bindings {
        for (section, root) in [("lints.rust", &rust), ("lints.clippy", &clippy)] {
            let Some(actual) = parse_table(path, source, section, errors) else {
                continue;
            };
            let prefix = format!("{path}: [{section}]");
            let expected = binding_lints(root, name, section, &prefix, errors);

            for (key, expected_value) in &expected {
                match actual.get(key) {
                    None => errors.push(format!("{prefix} missing `{key} = {expected_value}`")),
                    Some(actual_value) if actual_value != expected_value => errors.push(format!(
                        "{prefix} `{key}` is {actual_value}, expected {expected_value}"
                    )),
                    _ => {}
                }
            }
            for (key, value) in actual {
                if !expected.contains_key(&key) {
                    errors.push(format!(
                        "{prefix} unexpected `{key} = {value}` not in Cargo.toml"
                    ));
                }
            }
        }
    }
}

// Standalone bindings mirror the workspace except for these deliberate differences.
// Report stale exceptions when the corresponding workspace lint changes.
fn binding_lints(
    root: &Table,
    binding: &str,
    section: &str,
    prefix: &str,
    errors: &mut Vec<String>,
) -> Table {
    let mut expected = root.clone();
    match (section, binding) {
        ("lints.clippy", _) => {
            let extra = "tests_outside_test_module";
            if expected.insert(extra.into(), "\"deny\"".into()).is_some() {
                errors.push(format!(
                    "{prefix} extra lint `{extra}` is already present in root Cargo.toml"
                ));
            }
        }
        ("lints.rust", "shared") => {
            if expected
                .insert("unsafe_code".into(), "\"forbid\"".into())
                .is_none()
            {
                errors.push(format!(
                    "{prefix} override `unsafe_code` is not present in root Cargo.toml"
                ));
            }
        }
        ("lints.rust", "wasm") => {
            if expected.remove("unsafe_code").is_none() {
                errors.push(format!(
                    "{prefix} omitted lint `unsafe_code` is not present in root Cargo.toml"
                ));
            }
        }
        _ => {}
    }
    expected
}

fn parse_table(path: &str, source: &str, section: &str, errors: &mut Vec<String>) -> Option<Table> {
    let mut entries = Table::new();
    let mut active = false;
    let mut found = false;
    let mut lines = source
        .lines()
        .enumerate()
        .map(|(i, line)| (i + 1, scan_toml_code(line).0.trim()))
        .filter(|(_, line)| !line.is_empty());

    while let Some((line_number, line)) = lines.next() {
        let location = format!("{path}:{line_number}");
        if let Some(header) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            let header = header.trim();
            active = header == section;
            if active && found {
                errors.push(format!("{location}: duplicate [{section}] section"));
            }
            found |= active;
            let suffix = header.strip_prefix(section).unwrap_or_default();
            if suffix.trim_start().starts_with('.') {
                errors.push(format!(
                    "{location}: declare lints directly inside [{section}] \
                     instead of subtable [{header}]"
                ));
            }
            continue;
        }
        if !active {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            errors.push(format!("{location}: expected `key = value` in [{section}]"));
            continue;
        };

        let key = key.trim();
        let mut value = value.trim().to_owned();
        while scan_toml_code(&value).1 > 0 {
            let Some((_, tail)) = lines.next() else {
                errors.push(format!(
                    "{location}: unterminated inline table for `{key}` in [{section}]"
                ));
                return Some(entries);
            };
            value.push(' ');
            value.push_str(tail);
        }
        let normalized = value.split_whitespace().collect::<Vec<_>>().join(" ");
        if entries.insert(key.into(), normalized).is_some() {
            errors.push(format!("{location}: duplicate lint `{key}` in [{section}]"));
        }
    }

    if !found {
        errors.push(format!("{path}: missing [{section}] section"));
    }
    found.then_some(entries)
}

// Ignore comments and count inline-table delimiters outside quoted text.
fn scan_toml_code(line: &str) -> (&str, isize) {
    let mut depth = 0;
    let mut quote = None;
    let mut chars = line.char_indices();
    while let Some((i, ch)) = chars.next() {
        match (quote, ch) {
            (Some('"'), '\\') => {
                chars.next();
            }
            (Some(q), c) if q == c => quote = None,
            (Some(_), _) => {}
            (None, '"' | '\'') => quote = Some(ch),
            (None, '#') => return (&line[..i], depth),
            (None, '{') => depth += 1,
            (None, '}') => depth -= 1,
            _ => {}
        }
    }
    (line, depth)
}

fn check_crate_guard_sync(core_lib: &str, libs: &[(String, String)], errors: &mut Vec<String>) {
    let Some(expected) = production_guards(CORE_LIB, core_lib, errors) else {
        return;
    };
    if expected.is_empty() {
        errors.push(format!("{CORE_LIB}: expected non-empty {GUARD} guard"));
        return;
    }
    for (path, source) in libs {
        let Some(actual) = production_guards(path, source, errors) else {
            continue;
        };
        for lint in expected.difference(&actual) {
            errors.push(format!(
                "{path}: missing `{lint}` in {GUARD} (present in {CORE_LIB})"
            ));
        }
        for lint in actual.difference(&expected) {
            errors.push(format!(
                "{path}: unexpected `{lint}` in {GUARD} (missing from {CORE_LIB})"
            ));
        }
    }
}

fn is_not_test(meta: &Meta) -> bool {
    meta.path().is_ident("not")
        && meta_list_args(meta).is_some_and(|args| {
            args.len() == 1 && matches!(&args[0], Meta::Path(path) if path.is_ident("test"))
        })
}

type Guards = BTreeSet<String>;

fn production_guards(path: &str, source: &str, errors: &mut Vec<String>) -> Option<Guards> {
    let file = syn::parse_file(source)
        .map_err(|error| errors.push(format!("{path}: failed to parse Rust source: {error}")))
        .ok()?;

    let mut denies = BTreeSet::new();
    let mut unconditional = BTreeSet::new();
    for attr in file.attrs {
        if attr.path().is_ident("cfg_attr") {
            let Some(args) = meta_list_args(&attr.meta) else {
                continue;
            };
            if args.first().is_some_and(is_not_test) {
                for meta in args.iter().skip(1) {
                    collect_denies(meta, path, &mut denies, errors)?;
                }
            }
        } else {
            collect_denies(&attr.meta, path, &mut unconditional, errors)?;
        }
    }

    if path.starts_with("crates/") && !unconditional.contains("clippy::tests_outside_test_module") {
        errors.push(format!(
            "{path}: missing `#![deny(clippy::tests_outside_test_module)]`"
        ));
    }
    Some(denies)
}

fn collect_denies(
    meta: &Meta,
    path: &str,
    denies: &mut Guards,
    errors: &mut Vec<String>,
) -> Option<()> {
    if !matches!(meta, Meta::List(list) if list.path.is_ident("deny")) {
        return Some(());
    }
    let Some(args) = meta_list_args(meta) else {
        errors.push(format!("{path}: failed to parse `deny(...)` lint list"));
        return None;
    };

    for arg in args {
        if let Meta::Path(lint) = arg {
            let segments: Vec<_> = lint
                .segments
                .iter()
                .map(|segment| segment.ident.to_string())
                .collect();
            denies.insert(segments.join("::"));
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOT_TABLE: &str = r#"
        [workspace.lints.rust]
        unknown_lints = "deny"
        unsafe_code = "deny"
        unused_must_use = "deny"

        [workspace.lints.clippy]
        dbg_macro = "deny"
        excessive_nesting = "deny"
    "#;

    const EXTRA: &str = "tests_outside_test_module = \"deny\"\n";
    const GUARD: &str = "#![cfg_attr(not(test), deny(clippy::panic))]";
    const TESTS: &str = "#![deny(clippy::tests_outside_test_module)]";

    fn manifest() -> String {
        ROOT_TABLE.replace("workspace.", "") + EXTRA
    }

    fn binding(name: &str, source: String) -> Manifest {
        (name.into(), format!("bindings/{name}/Cargo.toml"), source)
    }

    fn assert_diagnostics(errors: &[String], expected: &[&str]) {
        for message in expected {
            assert!(
                errors.iter().any(|error| error.contains(message)),
                "missing {message}: {errors:?}"
            );
        }
    }

    #[test]
    fn toml_scanner_ignores_escaped_quotes_braces_and_comment_markers() {
        let code = r##"{ reason = "say \"#}\"", level = 'deny' } "##;
        assert_eq!(scan_toml_code(&format!("{code}# trailing")), (code, 0));
    }

    #[test]
    fn bindings_can_override_or_omit_unsafe_code() {
        let shared = manifest().replace("unsafe_code = \"deny\"", "unsafe_code = \"forbid\"");
        let wasm = manifest().replace(r#"unsafe_code = "deny""#, "").replace(
            r#"unknown_lints = "deny""#,
            r#"unknown_lints = "deny" # inline comment"#,
        );
        let mut errors = Vec::new();
        let manifests = [binding("shared", shared), binding("wasm", wasm)];
        check_manifest_sync(ROOT_TABLE, &manifests, &mut errors);
        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn manifest_reports_duplicate_missing_extra_and_changed_lints() {
        let drift = r#"
            [lints.rust]
            unknown_lints = "warn"
            unsafe_code = "deny"
            unsafe_code = "deny"
            extra_rust = "deny"

            [lints.clippy]
            dbg_macro = "deny"
            tests_outside_test_module = "deny"
        "#;
        let mut errors = Vec::new();
        check_manifest_sync(ROOT_TABLE, &[binding("python", drift.into())], &mut errors);
        assert_diagnostics(
            &errors,
            &[
                "duplicate lint `unsafe_code`",
                "`unknown_lints` is \"warn\", expected \"deny\"",
                "missing `unused_must_use = \"deny\"`",
                "unexpected `extra_rust = \"deny\"`",
                "missing `excessive_nesting = \"deny\"`",
            ],
        );
    }

    #[test]
    fn manifest_rejects_duplicate_sections_subtables_and_stale_exceptions() {
        let root = format!("{ROOT_TABLE}tests_outside_test_module = \"forbid\"\n");
        let source = manifest().replace(
            "[lints.clippy]",
            r#"
                [lints.rust]
                [lints.rust.unsafe_code]
                level = "allow"
                [lints.clippy]
            "#,
        );
        let mut errors = Vec::new();
        check_manifest_sync(&root, &[binding("python", source)], &mut errors);
        assert_diagnostics(
            &errors,
            &[
                "duplicate [lints.rust] section",
                "instead of subtable [lints.rust.unsafe_code]",
                "extra lint `tests_outside_test_module` is already present",
            ],
        );
    }

    #[test]
    fn kernel_libraries_require_production_and_unconditional_guards() {
        let core = format!("{GUARD}\n{TESTS}");
        let lint = "tests_outside_test_module";
        for name in ["unfold-math", "unfold-pricing"] {
            let path = &format!("crates/{name}/src/lib.rs");
            for (source, missing) in [(GUARD, lint), (TESTS, "clippy::panic")] {
                let errors = guards(&core, path, source);
                assert_eq!(errors.len(), 1, "{errors:?}");
                assert!(errors[0].starts_with(path) && errors[0].contains(missing));
            }
            assert!(guards(&core, path, &core).is_empty());
        }
    }

    fn guards(core: &str, path: &str, source: &str) -> Vec<String> {
        let mut errors = Vec::new();
        check_crate_guard_sync(core, &[(path.into(), source.into())], &mut errors);
        errors
    }

    const CORE_GUARDS: &str = r#"
        #![cfg_attr(
            not(test),
            deny(clippy::panic, clippy::unwrap_used)
        )]
        #![deny(clippy::tests_outside_test_module)]
    "#;

    #[test]
    fn bindings_can_split_denies_across_attributes() {
        let split = r#"
            #![cfg_attr(not(test), deny(clippy::unwrap_used))]
            #![cfg_attr(not(test), deny(clippy::panic))]
        "#;
        assert!(guards(CORE_GUARDS, "bindings/python/src/lib.rs", split).is_empty());
    }

    #[test]
    fn binding_guards_report_missing_and_unexpected_denies() {
        let drift = "#![cfg_attr(not(test), deny(clippy::panic, clippy::expect_used))]";
        let errors = guards(CORE_GUARDS, "bindings/wasm/src/lib.rs", drift);
        assert_diagnostics(
            &errors,
            &[
                "missing `clippy::unwrap_used`",
                "unexpected `clippy::expect_used`",
            ],
        );
    }
}
