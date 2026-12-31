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

//! AST-based source checks routed by explicit source scope (`Production` vs `Test`).
//!
//! Runs before macro expansion so checks inspect user-written calls without
//! flagging assertions generated inside `debug_assert*!` or `self_cell!`.

mod imports;
mod macros;
mod walk;

use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::io;
use std::path::Path;
use std::path::PathBuf;
use std::process;

use proc_macro2::Span;
use proc_macro2::TokenStream;
use syn::File;
use syn::Item;
use syn::ItemUse;
use syn::Macro;

const RULES: &[&dyn Rule] = &[&macros::ForbiddenMacros, &imports::ImportPaths];

pub fn check() -> io::Result<()> {
    let mut errors = Vec::new();
    for parent in ["crates", "bindings"] {
        let dir = Path::new(super::ROOT).join(parent);
        for entry in fs::read_dir(dir)? {
            let src = entry?.path().join("src");
            if src.is_dir() {
                check_crate(&src, &mut errors)?;
            }
        }
    }
    if !errors.is_empty() {
        errors.sort();
        for error in errors {
            eprintln!("{error}");
        }
        process::exit(1);
    }
    println!("AST checks passed");
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SourceScope {
    Production,
    Test,
}

pub(super) struct FileContext<'a> {
    pub scope: SourceScope,
    pub in_block: bool,
    pub module_path: &'a [String],
    pub crate_modules: &'a BTreeSet<Vec<String>>,
}

struct ParsedSource {
    relative: PathBuf,
    scope: SourceScope,
    module_path: Vec<String>,
    file: File,
}

fn check_crate(src: &Path, errors: &mut Vec<String>) -> io::Result<()> {
    let mut parsed = Vec::new();
    let mut crate_modules = BTreeSet::new();
    collect_dir(
        src,
        src,
        SourceScope::Production,
        &mut crate_modules,
        &mut parsed,
        errors,
    )?;
    for entry in parsed {
        let mut diagnostics = Diagnostics {
            path: &entry.relative,
            errors,
        };
        walk::walk_file(
            &entry.file,
            entry.scope,
            entry.module_path,
            &crate_modules,
            RULES,
            &mut diagnostics,
        );
    }
    Ok(())
}

fn collect_dir(
    src_root: &Path,
    dir: &Path,
    inherited: SourceScope,
    crate_modules: &mut BTreeSet<Vec<String>>,
    parsed: &mut Vec<ParsedSource>,
    errors: &mut Vec<String>,
) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let scope = classify_entry(inherited, &name);
        if entry.file_type()?.is_dir() {
            collect_dir(src_root, &path, scope, crate_modules, parsed, errors)?;
        } else if name.ends_with(".rs") {
            let relative = path
                .strip_prefix(super::ROOT)
                .unwrap_or(&path)
                .to_path_buf();
            let module_path = module_path_for(src_root, &path);
            let source = fs::read_to_string(&path)?;
            match syn::parse_file(&source) {
                Ok(file) => {
                    if scope == SourceScope::Production && !walk::is_test_only(&file.attrs) {
                        if !module_path.is_empty() {
                            crate_modules.insert(module_path.clone());
                        }
                        collect_inline_mods(&file.items, &module_path, crate_modules);
                    }
                    parsed.push(ParsedSource {
                        relative,
                        scope,
                        module_path,
                        file,
                    });
                }
                Err(err) => {
                    let mut diagnostics = Diagnostics {
                        path: &relative,
                        errors,
                    };
                    diagnostics.report(
                        err.span(),
                        format_args!("failed to parse Rust source: {err}"),
                    );
                }
            }
        }
    }
    Ok(())
}

fn module_path_for(src_root: &Path, file: &Path) -> Vec<String> {
    let rel = file.strip_prefix(src_root).unwrap_or(file);
    let mut parts: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    if let Some(last) = parts.pop() {
        let stem = last.strip_suffix(".rs").unwrap_or(&last);
        if !matches!(stem, "lib" | "main" | "mod") {
            parts.push(stem.to_owned());
        }
    }
    parts
}

fn collect_inline_mods(
    items: &[Item],
    prefix: &[String],
    crate_modules: &mut BTreeSet<Vec<String>>,
) {
    for item in items {
        if let Item::Mod(item_mod) = item {
            if walk::is_test_only(&item_mod.attrs) {
                continue;
            }
            let mut path = prefix.to_vec();
            path.push(item_mod.ident.to_string());
            crate_modules.insert(path.clone());
            if let Some((_, nested)) = &item_mod.content {
                collect_inline_mods(nested, &path, crate_modules);
            }
        }
    }
}

fn classify_entry(parent: SourceScope, name: &str) -> SourceScope {
    if parent == SourceScope::Test || is_test_entry(name) {
        SourceScope::Test
    } else {
        SourceScope::Production
    }
}

fn is_test_entry(name: &str) -> bool {
    matches!(name, "tests" | "tests.rs" | "test_support.rs") || name.ends_with("_tests.rs")
}

#[cfg(test)]
fn scan_with_rules(
    path: &Path,
    scope: SourceScope,
    module_path: Vec<String>,
    crate_modules: &BTreeSet<Vec<String>>,
    source: &str,
    rules: &[&dyn Rule],
    errors: &mut Vec<String>,
) {
    let mut diagnostics = Diagnostics { path, errors };
    match syn::parse_file(source) {
        Ok(file) => walk::walk_file(
            &file,
            scope,
            module_path,
            crate_modules,
            rules,
            &mut diagnostics,
        ),
        Err(err) => diagnostics.report(
            err.span(),
            format_args!("failed to parse Rust source: {err}"),
        ),
    }
}

struct Diagnostics<'a> {
    path: &'a Path,
    errors: &'a mut Vec<String>,
}

impl Diagnostics<'_> {
    fn report(&mut self, span: Span, message: impl fmt::Display) {
        let pos = span.start();
        self.errors.push(format!(
            "{}:{}:{}: {message}",
            self.path.display(),
            pos.line,
            pos.column + 1,
        ));
    }
}

trait Rule {
    fn applies_to(&self, scope: SourceScope) -> bool;
    fn check_macro(&self, _mac: &Macro, _diagnostics: &mut Diagnostics<'_>) {}
    fn check_verbatim(&self, _tokens: &TokenStream, _diagnostics: &mut Diagnostics<'_>) {}
    fn check_use(
        &self,
        _item: &ItemUse,
        _ctx: &FileContext<'_>,
        _diagnostics: &mut Diagnostics<'_>,
    ) {
    }
    fn check_path(
        &self,
        _path: &syn::Path,
        _ctx: &FileContext<'_>,
        _diagnostics: &mut Diagnostics<'_>,
    ) {
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diagnostics_in(scope: SourceScope, source: &str) -> Vec<String> {
        let modules = BTreeSet::new();
        let mut errors = Vec::new();
        scan_with_rules(
            Path::new("src/lib.rs"),
            scope,
            Vec::new(),
            &modules,
            source,
            RULES,
            &mut errors,
        );
        errors
    }

    fn diagnostics(source: &str) -> Vec<String> {
        diagnostics_in(SourceScope::Production, source)
    }

    #[test]
    fn only_conventional_test_entries_route_to_test_scope() {
        for name in ["tests", "tests.rs", "price_tests.rs", "test_support.rs"] {
            assert_eq!(
                classify_entry(SourceScope::Production, name),
                SourceScope::Test
            );
        }
        for name in ["testing", "contests.rs", "test_utils.rs", "lib.rs"] {
            assert_eq!(
                classify_entry(SourceScope::Production, name),
                SourceScope::Production
            );
            assert_eq!(classify_entry(SourceScope::Test, name), SourceScope::Test);
        }
        assert!(diagnostics_in(SourceScope::Test, "fn f() { assert!(false); }").is_empty());
    }

    #[test]
    fn qualified_and_spaced_calls_report_the_macro_name_position() {
        let errors = diagnostics(
            "fn f() {\nstd::assert !(x);\n  core::assert_eq /* gap */ ![a,b];\nλ(); assert_ne!{a,b}\n}",
        );
        assert_eq!(
            errors,
            [
                "src/lib.rs:2:6: forbidden macro assert!",
                "src/lib.rs:3:9: forbidden macro assert_eq!",
                "src/lib.rs:4:6: forbidden macro assert_ne!",
            ]
        );
    }

    #[test]
    fn macro_bodies_are_checked_without_expanding_invocations() {
        let errors = diagnostics(
            r#"
            self_cell!(struct Cell { owner: Owner, dependent: Borrow });
            fn f() {
                debug_assert!(x);
                debug_assert_eq!(x, y);
                debug_assert_ne!(x, y);
                let assert = x != y;
                if assert != x {}
            }
            macro_rules! fail { () => { panic!("bad"); todo!(); unimplemented!() } }
        "#,
        );
        assert_eq!(errors.len(), 3, "{errors:?}");
        assert!(errors[0].ends_with("panic!"));
        assert!(errors[1].ends_with("todo!"));
        assert!(errors[2].ends_with("unimplemented!"));
    }

    #[test]
    fn comments_and_literals_do_not_create_calls_or_hide_following_code() {
        let errors = diagnostics(
            r###"
            // assert!(false);
            /* nested /* } */ panic!() */
            fn f() {
                let _ = "escaped \" assert!(x) \\";
                let _ = r##" "# todo!() "##;
                let _ = (b"panic!()", c"assert_eq!(x,y)", r"todo!()");
                let _ = (br#" " unimplemented!() "#, cr#" " assert_ne!(x,y) "#);
                let _ = ('"', '\'', '\\', 'λ', b'"', b'\'', '\u{7d}');
                fn borrow<'a>(x: &'a str) { assert!(x.is_empty()); }
                'outer: loop { panic!(); }
            }
        "###,
        );
        assert_eq!(errors.len(), 2, "{errors:?}");
        assert!(errors[0].ends_with("assert!"));
        assert!(errors[1].ends_with("panic!"));
    }

    #[test]
    fn only_required_test_predicates_exclude_an_item() {
        for cfg in [
            "test",
            "all(test, unix)",
            "all(unix, test, feature = \"x\")",
            "all(any(a, b), test)",
            "all(unix, all(test, windows))",
        ] {
            let source = format!(
                "#[cfg({cfg})] #[inline] pub(crate) fn f() {{ panic!() }}\nfn g() {{ todo!() }}"
            );
            let errors = diagnostics(&source);
            assert_eq!(errors.len(), 1, "{cfg}: {errors:?}");
            assert!(errors[0].ends_with("todo!"), "{cfg}: {errors:?}");
        }
        for cfg in [
            "not(test)",
            "any(target_arch = \"wasm32\", test)",
            "all(unix, any(test, windows))",
            "all(not(test), unix)",
            "feature = \"test\"",
        ] {
            let source = format!("#[cfg({cfg})] fn f() {{ panic!() }}");
            assert_eq!(diagnostics(&source).len(), 1, "{cfg}");
        }
    }

    #[test]
    fn inner_test_cfg_excludes_entire_file_or_module() {
        assert!(diagnostics("#![cfg(test)]\nfn f() { panic!(); }").is_empty());
        assert!(diagnostics("mod m { #![cfg(test)] fn f() { assert!(false); } }").is_empty());
    }

    fn assert_only_live_call(source: &str) {
        assert_eq!(
            diagnostics(source),
            ["src/lib.rs:2:1: forbidden macro assert!"],
            "{source}"
        );
    }

    #[test]
    fn gated_fields_and_variants_leave_live_members_and_functions_visible() {
        for source in [
            "struct S { #[cfg(test)] pub x: [u8; { panic!(); 1 }], y: [u8; {\nassert!(true); 1 }] }",
            "struct S { #[cfg(test)] x: u8 } fn live() {\nassert!(true); }",
            "enum E { #[cfg(test)] A = { panic!(); 0 }, B = {\nassert!(true); 1 } }",
            "enum E { #[cfg(test)] A(u8, u8), B([u8; {\nassert!(true); 1 }]) }",
            "enum E { #[cfg(test)] A { x: u8 }, B([u8; {\nassert!(true); 1 }]) }",
            "enum E { #[cfg(test)] A } fn live() {\nassert!(true); }",
            "fn f() { let _ = S { #[cfg(test)] a: panic!(), b: {\nassert!(true); 1 } }; }",
        ] {
            assert_only_live_call(source);
        }
    }

    #[test]
    fn gated_match_arms_end_at_a_comma_or_block() {
        for arm in ["0 => panic!(),", "0 => { panic!() }"] {
            let source = format!(
                "fn f() {{ match x {{ #[cfg(test)] {arm} _ => {{\nassert!(live); 2 }} }} }}"
            );
            assert_only_live_call(&source);
        }
    }

    #[test]
    fn gated_expressions_stop_at_their_block_or_enclosing_delimiter() {
        for source in [
            "fn f() { #[cfg(test)] const { assert!(true); }\nassert!(false); }",
            "fn f() { #[cfg(test)] panic!() } fn live() {\nassert!(true); }",
            "fn f() { let _ = call(#[cfg(test)] panic!()) + {\nassert!(true); 1 }; }",
            "fn f() { let _ = [#[cfg(test)] panic!()][{\nassert!(true); 0 }]; }",
            "fn f() { call(#[cfg(test)] nested(a, b),\nassert!(true)); }",
        ] {
            assert_only_live_call(source);
        }
    }

    #[test]
    fn gated_items_end_before_the_next_production_call() {
        for item in [
            "mod m { fn f() { panic!() } }",
            "fn f() -> [u8; 2] { panic!() }",
            "pub const fn f() { panic!() }",
            "pub(crate) fn f<T, U>() { panic!() }",
            "macro_rules! f { () => { panic!() } }",
            "async fn f() { panic!() }",
            "unsafe fn f() { panic!() }",
            "extern \"C\" fn f() { panic!() }",
            "impl S { fn f() { panic!() } }",
            "trait T { fn f() { panic!() } }",
            "struct S { field: [u8; panic!()] }",
            "enum E { A = panic!() }",
            "union U { field: [u8; panic!()] }",
            "mod tests;",
            "use a::{b, c};",
            "type T = [u8; panic!()];",
            "const X: S = S { x: panic!() };",
            "static X: [u8; 2] = { panic!() };",
            "struct Pair([u8; 2], [u8; panic!()]);",
            "struct Unit;",
        ] {
            let source = format!("#[cfg(test)] {item}\nfn live() {{\nassert!(live);\n}}");
            assert_eq!(
                diagnostics(&source),
                ["src/lib.rs:3:1: forbidden macro assert!"],
                "{item}"
            );
        }
        let local_source = "fn f() { #[cfg(test)] let x = { 1 } + panic!();\nassert!(live); }";
        assert_only_live_call(local_source);
    }

    #[test]
    fn raw_identifier_macros_and_inline_const_patterns_are_caught() {
        let errors = diagnostics(
            r#"
            fn f(x: i32) {
                r#panic!("boom");
                core::r#assert!(x > 0);
                match x {
                    const { panic!() } => {}
                    _ => {}
                }
            }
            macro_rules! m { () => { r#todo!() } }
        "#,
        );
        assert_eq!(errors.len(), 4, "{errors:?}");
        assert!(errors[0].ends_with("panic!"));
        assert!(errors[1].ends_with("assert!"));
        assert!(errors[2].ends_with("panic!"));
        assert!(errors[3].ends_with("todo!"));
    }

    #[test]
    fn gated_assignment_statements_and_pattern_fields_are_excluded() {
        assert_only_live_call("fn f(mut x: i32) { #[cfg(test)] x = panic!();\nassert!(true); }");
        assert_only_live_call("fn f(mut x: i32) { #[cfg(test)] x += panic!();\nassert!(true); }");
        assert_only_live_call(
            "fn f(s: S) { let S { #[cfg(test)] a: const { panic!() }, b } = s;\nassert!(b); }",
        );
        // Parenthesized left operand must NOT gate the surrounding expression or statement.
        for source in [
            "fn f(a: i32) { (#[cfg(test)] a) + panic!(); }",
            "fn f(a: i32) { let _ = (#[cfg(test)] a) + panic!(); }",
        ] {
            let errors = diagnostics(source);
            assert_eq!(errors.len(), 1, "{source}: {errors:?}");
            assert!(errors[0].ends_with("panic!"), "{source}: {errors:?}");
        }
    }

    #[test]
    fn syntax_errors_fail_loudly_instead_of_skipping_file() {
        let errors = diagnostics("fn broken( {");
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].contains("failed to parse Rust source"));
    }
}
