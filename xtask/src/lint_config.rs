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
use std::process;

use syn::AttrStyle;
use syn::Meta;
use syn::Token;
use syn::punctuated::Punctuated;

use crate::ROOT;

pub(super) fn check() -> io::Result<()> {
    let root = Path::new(ROOT);
    let mut errors = Vec::new();
    collect_errors(root, &mut errors)?;
    if !errors.is_empty() {
        errors.sort();
        for error in errors {
            eprintln!("{error}");
        }
        process::exit(1);
    }
    println!("Lint config checks passed");
    Ok(())
}

const CORE_LIB: &str = "crates/unfold-core/src/lib.rs";

#[derive(Clone, Copy)]
struct TableDelta {
    overrides: &'static [(&'static str, &'static str)],
    omitted: &'static [&'static str],
    extra: &'static [(&'static str, &'static str)],
}

const EMPTY_DELTA: TableDelta = TableDelta {
    overrides: &[],
    omitted: &[],
    extra: &[],
};

const BINDING_CLIPPY_DELTA: TableDelta = TableDelta {
    overrides: &[],
    omitted: &[],
    // Root omits `tests_outside_test_module` because `tests-integration` is a member crate.
    extra: &[("tests_outside_test_module", "\"deny\"")],
};

fn rust_delta(binding: &str) -> TableDelta {
    match binding {
        "shared" => TableDelta {
            // `bindings/shared` has no FFI boundary and strengthens `deny` to `forbid`.
            overrides: &[("unsafe_code", "\"forbid\"")],
            omitted: &[],
            extra: &[],
        },
        "wasm" => TableDelta {
            // `bindings/wasm` exposes raw pointer FFI exports guarded by `unsafe_op_in_unsafe_fn`.
            overrides: &[],
            omitted: &["unsafe_code"],
            extra: &[],
        },
        _ => EMPTY_DELTA,
    }
}

fn collect_errors(root: &Path, errors: &mut Vec<String>) -> io::Result<()> {
    let bindings = discover_crates(&root.join("bindings"))?;
    if bindings.is_empty() {
        errors.push("bindings/: no binding crates with Cargo.toml found".to_owned());
        return Ok(());
    }

    let root_manifest = fs::read_to_string(root.join("Cargo.toml"))?;
    let core_lib = fs::read_to_string(root.join(CORE_LIB))?;

    let mut binding_manifests = Vec::with_capacity(bindings.len());
    let mut libs = Vec::new();
    for name in &bindings {
        let manifest_rel = format!("bindings/{name}/Cargo.toml");
        binding_manifests.push((
            name.as_str(),
            manifest_rel.clone(),
            fs::read_to_string(root.join(&manifest_rel))?,
        ));
        let lib_rel = format!("bindings/{name}/src/lib.rs");
        let lib_path = root.join(&lib_rel);
        if lib_path.is_file() {
            libs.push((lib_rel, fs::read_to_string(lib_path)?));
        } else {
            errors.push(format!("{lib_rel}: missing crate root"));
        }
    }

    for name in discover_crates(&root.join("crates"))? {
        let lib_rel = format!("crates/{name}/src/lib.rs");
        let lib_path = root.join(&lib_rel);
        if lib_rel != CORE_LIB && lib_path.is_file() {
            libs.push((lib_rel, fs::read_to_string(lib_path)?));
        }
    }

    check_manifest_sync(&root_manifest, &binding_manifests, errors);
    check_crate_guard_sync(&core_lib, &libs, errors);
    Ok(())
}

fn discover_crates(dir: &Path) -> io::Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() && path.join("Cargo.toml").is_file() {
            names.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    names.sort();
    Ok(names)
}

fn check_manifest_sync(
    root_manifest: &str,
    bindings: &[(&str, String, String)],
    errors: &mut Vec<String>,
) {
    let root_rust = parse_lint_table("Cargo.toml", root_manifest, "workspace.lints.rust", errors);
    let root_clippy = parse_lint_table(
        "Cargo.toml",
        root_manifest,
        "workspace.lints.clippy",
        errors,
    );
    let (Some(root_rust), Some(root_clippy)) = (root_rust, root_clippy) else {
        return;
    };

    for (name, path, content) in bindings {
        compare_section(
            path,
            content,
            "lints.rust",
            &root_rust,
            rust_delta(name),
            errors,
        );
        compare_section(
            path,
            content,
            "lints.clippy",
            &root_clippy,
            BINDING_CLIPPY_DELTA,
            errors,
        );
    }
}

fn compare_section(
    path: &str,
    content: &str,
    section: &str,
    root_table: &BTreeMap<String, String>,
    delta: TableDelta,
    errors: &mut Vec<String>,
) {
    let Some(actual) = parse_lint_table(path, content, section, errors) else {
        return;
    };
    let mut expected = root_table.clone();
    for &(key, value) in delta.overrides {
        if expected.insert(key.to_owned(), value.to_owned()).is_none() {
            errors.push(format!(
                "{path}: [{section}] override `{key}` is not present in root Cargo.toml"
            ));
        }
    }
    for &key in delta.omitted {
        if expected.remove(key).is_none() {
            errors.push(format!(
                "{path}: [{section}] omitted lint `{key}` is not present in root Cargo.toml"
            ));
        }
    }
    for &(key, value) in delta.extra {
        if expected.insert(key.to_owned(), value.to_owned()).is_some() {
            errors.push(format!(
                "{path}: [{section}] extra lint `{key}` is already present in root Cargo.toml"
            ));
        }
    }

    for (key, expected_val) in &expected {
        match actual.get(key) {
            None => errors.push(format!(
                "{path}: [{section}] missing `{key} = {expected_val}`"
            )),
            Some(actual_val) if actual_val != expected_val => errors.push(format!(
                "{path}: [{section}] `{key}` is {actual_val}, expected {expected_val}"
            )),
            Some(_) => {}
        }
    }
    for (key, actual_val) in &actual {
        if !expected.contains_key(key) {
            errors.push(format!(
                "{path}: [{section}] unexpected `{key} = {actual_val}` not in Cargo.toml"
            ));
        }
    }
}

fn parse_lint_table(
    path: &str,
    source: &str,
    target_section: &str,
    errors: &mut Vec<String>,
) -> Option<BTreeMap<String, String>> {
    let mut entries = BTreeMap::new();
    let mut in_section = false;
    let mut found = false;
    let mut pending_key: Option<(usize, String, String)> = None;

    for (idx, raw_line) in source.lines().enumerate() {
        let line_no = idx + 1;
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if let Some((start_line, key, mut value)) = pending_key.take() {
            value.push(' ');
            value.push_str(line);
            if brace_balance(&value) > 0 {
                pending_key = Some((start_line, key, value));
                continue;
            }
            insert_entry(
                path,
                target_section,
                start_line,
                key,
                value,
                &mut entries,
                errors,
            );
            continue;
        }
        if let Some(header) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            let header = header.trim();
            if header == target_section {
                if found {
                    errors.push(format!(
                        "{path}:{line_no}: duplicate [{target_section}] section"
                    ));
                }
                in_section = true;
                found = true;
            } else if header
                .strip_prefix(target_section)
                .is_some_and(|rest| rest.trim_start().starts_with('.'))
            {
                errors.push(format!(
                    "{path}:{line_no}: declare lints directly inside [{target_section}] instead of subtable [{header}]"
                ));
                in_section = false;
            } else {
                in_section = false;
            }
            continue;
        }
        if !in_section {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            errors.push(format!(
                "{path}:{line_no}: expected `key = value` in [{target_section}]"
            ));
            continue;
        };
        let key = key.trim().to_owned();
        let value = value.trim().to_owned();
        if brace_balance(&value) > 0 {
            pending_key = Some((line_no, key, value));
            continue;
        }
        insert_entry(
            path,
            target_section,
            line_no,
            key,
            value,
            &mut entries,
            errors,
        );
    }
    if let Some((start_line, key, _)) = pending_key {
        errors.push(format!(
            "{path}:{start_line}: unterminated inline table for `{key}` in [{target_section}]"
        ));
    }
    if !found {
        errors.push(format!("{path}: missing [{target_section}] section"));
        return None;
    }
    Some(entries)
}

fn insert_entry(
    path: &str,
    section: &str,
    line_no: usize,
    key: String,
    value: String,
    entries: &mut BTreeMap<String, String>,
    errors: &mut Vec<String>,
) {
    let normalized = value.split_whitespace().collect::<Vec<_>>().join(" ");
    if entries.insert(key.clone(), normalized).is_some() {
        errors.push(format!(
            "{path}:{line_no}: duplicate lint `{key}` in [{section}]"
        ));
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '#' => return &line[..idx],
                _ => {}
            }
        }
    }
    line
}

fn brace_balance(text: &str) -> isize {
    let mut depth = 0isize;
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for ch in text.chars() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '{' => depth += 1,
                '}' => depth -= 1,
                _ => {}
            }
        }
    }
    depth
}

fn check_crate_guard_sync(core_lib: &str, libs: &[(String, String)], errors: &mut Vec<String>) {
    let Some(expected) = production_guards(CORE_LIB, core_lib, errors) else {
        return;
    };
    if expected.is_empty() {
        errors.push(format!(
            "{CORE_LIB}: expected non-empty `#![cfg_attr(not(test), deny(...))]` guard"
        ));
        return;
    }
    for (path, source) in libs {
        let Some(actual) = production_guards(path, source, errors) else {
            continue;
        };
        for lint in expected.difference(&actual) {
            errors.push(format!(
                "{path}: missing `{lint}` in `#![cfg_attr(not(test), deny(...))]` (present in {CORE_LIB})"
            ));
        }
        for lint in actual.difference(&expected) {
            errors.push(format!(
                "{path}: unexpected `{lint}` in `#![cfg_attr(not(test), deny(...))]` (missing from {CORE_LIB})"
            ));
        }
    }
}

fn production_guards(
    path: &str,
    source: &str,
    errors: &mut Vec<String>,
) -> Option<BTreeSet<String>> {
    let file = match syn::parse_file(source) {
        Ok(file) => file,
        Err(err) => {
            errors.push(format!("{path}: failed to parse Rust source: {err}"));
            return None;
        }
    };
    let mut denies = BTreeSet::new();
    let mut unconditional = BTreeSet::new();
    for attr in &file.attrs {
        if !matches!(attr.style, AttrStyle::Inner(_)) {
            continue;
        }
        if attr.path().is_ident("deny") {
            collect_denies(&attr.meta, path, &mut unconditional, errors)?;
            continue;
        }
        if !attr.path().is_ident("cfg_attr") {
            continue;
        }
        let Ok(nested) = attr.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
        else {
            continue;
        };
        let mut iter = nested.iter();
        if !iter.next().is_some_and(is_not_test) {
            continue;
        }
        for meta in iter {
            collect_denies(meta, path, &mut denies, errors)?;
        }
    }
    // Standalone bindings enforce this lint in their manifests instead.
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
    denies: &mut BTreeSet<String>,
    errors: &mut Vec<String>,
) -> Option<()> {
    let Meta::List(list) = meta else {
        return Some(());
    };
    if !list.path.is_ident("deny") {
        return Some(());
    }
    let Ok(lints) = list.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated) else {
        errors.push(format!("{path}: failed to parse `deny(...)` lint list"));
        return None;
    };
    for lint in lints {
        if let Meta::Path(lint_path) = lint {
            let canonical = lint_path
                .segments
                .iter()
                .map(|seg| seg.ident.to_string())
                .collect::<Vec<_>>()
                .join("::");
            denies.insert(canonical);
        }
    }
    Some(())
}

fn is_not_test(meta: &Meta) -> bool {
    let Meta::List(list) = meta else {
        return false;
    };
    if !list.path.is_ident("not") {
        return false;
    }
    let Ok(inner) = list.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated) else {
        return false;
    };
    inner.len() == 1
        && inner
            .first()
            .is_some_and(|item| matches!(item, Meta::Path(p) if p.is_ident("test")))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_ROOT: &str = r#"
[workspace.lints.rust]
unknown_lints = "deny"
unsafe_code = "deny"
unused_must_use = "deny"

[workspace.lints.clippy]
dbg_macro = "deny"
excessive_nesting = "deny"
"#;

    #[test]
    fn manifest_sync_accepts_expected_binding_deltas() {
        let shared = r#"
[lints.rust]
unknown_lints = "deny"
unsafe_code = "forbid"
unused_must_use = "deny"

[lints.clippy]
dbg_macro = "deny"
excessive_nesting = "deny"
tests_outside_test_module = "deny"
"#;
        let wasm = r#"
[lints.rust]
unknown_lints = "deny" # inline comment
unused_must_use = "deny"

[lints.clippy]
dbg_macro = "deny"
excessive_nesting = "deny"
tests_outside_test_module = "deny"
"#;
        let bindings = [
            ("shared", "bindings/shared/Cargo.toml".into(), shared.into()),
            ("wasm", "bindings/wasm/Cargo.toml".into(), wasm.into()),
        ];
        let mut errors = Vec::new();
        check_manifest_sync(SAMPLE_ROOT, &bindings, &mut errors);
        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn manifest_sync_reports_missing_mismatched_extra_and_duplicate_entries() {
        let drifted = r#"
[lints.rust]
unknown_lints = "warn"
unsafe_code = "deny"
unsafe_code = "deny"
extra_rust = "deny"

[lints.clippy]
dbg_macro = "deny"
tests_outside_test_module = "deny"
"#;
        let bindings = [(
            "python",
            "bindings/python/Cargo.toml".into(),
            drifted.into(),
        )];
        let mut errors = Vec::new();
        check_manifest_sync(SAMPLE_ROOT, &bindings, &mut errors);
        assert!(
            errors
                .iter()
                .any(|e| e.contains("duplicate lint `unsafe_code`")),
            "{errors:?}"
        );
        assert!(
            errors
                .iter()
                .any(|e| e.contains("`unknown_lints` is \"warn\", expected \"deny\"")),
            "{errors:?}"
        );
        assert!(
            errors
                .iter()
                .any(|e| e.contains("missing `unused_must_use = \"deny\"`")),
            "{errors:?}"
        );
        assert!(
            errors
                .iter()
                .any(|e| e.contains("unexpected `extra_rust = \"deny\"`")),
            "{errors:?}"
        );
        assert!(
            errors
                .iter()
                .any(|e| e.contains("missing `excessive_nesting = \"deny\"`")),
            "{errors:?}"
        );
    }

    #[test]
    fn manifest_sync_rejects_lint_subtables_duplicate_sections_and_stale_extras() {
        let root_with_extra = format!("{SAMPLE_ROOT}tests_outside_test_module = \"forbid\"\n");
        let binding = r#"
[lints.rust]
unknown_lints = "deny"
unsafe_code = "deny"
unused_must_use = "deny"

[lints.rust]
[lints.rust.unsafe_code]
level = "allow"

[lints.clippy]
dbg_macro = "deny"
excessive_nesting = "deny"
tests_outside_test_module = "deny"
"#;
        let bindings = [(
            "python",
            "bindings/python/Cargo.toml".into(),
            binding.into(),
        )];
        let mut errors = Vec::new();
        check_manifest_sync(&root_with_extra, &bindings, &mut errors);
        assert!(
            errors
                .iter()
                .any(|e| e.contains("duplicate [lints.rust] section")),
            "{errors:?}"
        );
        assert!(
            errors
                .iter()
                .any(|e| e.contains("instead of subtable [lints.rust.unsafe_code]")),
            "{errors:?}"
        );
        assert!(
            errors
                .iter()
                .any(|e| e.contains("extra lint `tests_outside_test_module` is already present")),
            "{errors:?}"
        );
    }

    #[test]
    fn kernel_crates_require_both_production_and_test_module_guards() {
        let production = "#![cfg_attr(not(test), deny(clippy::panic))]";
        let tests = "#![deny(clippy::tests_outside_test_module)]";
        let core = format!("{production}\n{tests}");
        for path in [
            "crates/unfold-math/src/lib.rs",
            "crates/unfold-pricing/src/lib.rs",
        ] {
            for (source, missing) in [
                (production, "tests_outside_test_module"),
                (tests, "clippy::panic"),
            ] {
                let mut errors = Vec::new();
                check_crate_guard_sync(&core, &[(path.into(), source.into())], &mut errors);
                assert!(
                    matches!(&errors[..], [error] if error.starts_with(path) && error.contains(missing)),
                    "{errors:?}"
                );
            }

            let mut errors = Vec::new();
            check_crate_guard_sync(&core, &[(path.into(), core.clone())], &mut errors);
            assert!(errors.is_empty(), "{errors:?}");
        }
    }

    #[test]
    fn crate_guard_sync_accepts_split_attributes_and_flags_drift() {
        let core = r#"
#![cfg_attr(
    not(test),
    deny(clippy::panic, clippy::unwrap_used)
)]
#![deny(clippy::tests_outside_test_module)]
"#;
        let split_ok = r#"
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
#![cfg_attr(not(test), deny(clippy::panic))]
"#;
        let drifted = r#"
#![cfg_attr(not(test), deny(clippy::panic, clippy::expect_used))]
"#;
        let mut ok_errors = Vec::new();
        check_crate_guard_sync(
            core,
            &[("bindings/python/src/lib.rs".into(), split_ok.into())],
            &mut ok_errors,
        );
        assert!(ok_errors.is_empty(), "{ok_errors:?}");

        let mut drift_errors = Vec::new();
        check_crate_guard_sync(
            core,
            &[("bindings/wasm/src/lib.rs".into(), drifted.into())],
            &mut drift_errors,
        );
        assert!(
            drift_errors
                .iter()
                .any(|e| e.contains("missing `clippy::unwrap_used`")),
            "{drift_errors:?}"
        );
        assert!(
            drift_errors
                .iter()
                .any(|e| e.contains("unexpected `clippy::expect_used`")),
            "{drift_errors:?}"
        );
    }
}
