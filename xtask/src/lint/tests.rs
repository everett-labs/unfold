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

use super::*;

fn scan_module(
    scope: SourceScope,
    module_path: &[&str],
    crate_modules: &[&[&str]],
    source: &str,
) -> Vec<String> {
    let mut scan = CrateScan::new("sample", Path::new("src"));
    scan.crate_modules.extend(
        crate_modules
            .iter()
            .map(|parts| parts.iter().map(|s| (*s).to_owned()).collect()),
    );
    let path: Vec<String> = module_path.iter().map(|s| (*s).to_owned()).collect();
    scan.collect_source(PathBuf::from("src/lib.rs"), scope, path, source);
    scan.run(RULES, &Default::default())
}

fn diagnostics_in(scope: SourceScope, source: &str) -> Vec<String> {
    scan_module(scope, &[], &[], source)
}

fn diagnostics(source: &str) -> Vec<String> {
    diagnostics_in(SourceScope::Production, source)
}

#[test]
fn only_conventional_test_entries_route_to_test_scope() {
    for name in ["tests", "tests.rs", "price_tests.rs", "testing.rs"] {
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
fn wide_tuples_are_rejected_in_production_parameter_types() {
    for source in [
        "fn f(x: (u8, u8, u8, u8)) {}",
        "fn f(xs: &[(f64, f64, [u8; 2], bool)]) {}",
        "fn f<'a>(it: impl ExactSizeIterator<Item = (usize, f64, Option<&'a str>, Option<&'a str>)>) {}",
        "trait T { fn f(&self, it: &dyn Iterator<Item = (u8, u8, u8, u8)>); }",
        "impl S { fn f(&self, x: *const [Option<((u8, u8, u8, u8))>; 2]) {} }",
    ] {
        let errors = diagnostics(source);
        assert_eq!(errors.len(), 1, "{source}: {errors:?}");
        assert!(errors[0].contains("named struct"), "{source}: {errors:?}");
    }
}

#[test]
fn each_wide_tuple_is_reported_at_its_opening_paren() {
    let errors = diagnostics("fn f(x: (\n    (u8, u8, u8, u8),\n    (u8, u8, u8, u8, u8),\n)) {}");
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(errors[0].starts_with("src/lib.rs:2:5:"));
    assert!(errors[1].starts_with("src/lib.rs:3:5:"));
}

#[test]
fn small_tuples_returns_and_callback_signatures_are_exempt() {
    for source in [
        "fn f(x: (u8, u8), y: (u8, u8, u8)) -> (u8, u8, u8, u8) { (x.0, y.0, y.1, y.2) }",
        "fn f(cb: fn((u8, u8, u8, u8)) -> (u8, u8, u8, u8)) {}",
        "fn f(cb: impl Fn((u8, u8, u8, u8)) -> (u8, u8, u8, u8)) {}",
        "fn f(x: [u8; size_of::<(u8, u8, u8, u8)>()]) {}",
    ] {
        let errors = diagnostics(source);
        assert!(errors.is_empty(), "{source}: {errors:?}");
    }
}

#[test]
fn wide_tuple_parameters_skip_test_files_items_and_arguments() {
    let source = "fn f(x: (u8, u8, u8, u8)) {}";
    assert!(diagnostics_in(SourceScope::Test, source).is_empty());
    assert!(diagnostics(&format!("#[cfg(test)] {source}")).is_empty());
    assert!(diagnostics("fn f(#[cfg(test)] x: (u8, u8, u8, u8)) {}").is_empty());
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
            "fn g() {{ todo!() }}\n#[cfg({cfg})] #[inline] pub(crate) fn f() {{ panic!() }}"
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
        let source =
            format!("fn f() {{ match x {{ #[cfg(test)] {arm} _ => {{\nassert!(live); 2 }} }} }}");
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
            [
                "src/lib.rs:2:1: move #[cfg(test)] items to the end of the module",
                "src/lib.rs:3:1: forbidden macro assert!",
            ],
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

#[test]
fn production_accepts_crate_imports_pub_reexports_and_local_enum_use() {
    let source = r#"
mod child;

use crate::black::erfcx;
use crate::spline_qp::direct::DirectFit;

pub use crate::sample::child;
pub use crate::sample::child::Exported;

pub(crate) use crate::sample::child::Internal;
pub(super) use crate::sample::child::ParentOnly;
pub(in crate::sample) use crate::sample::child::Scoped;

pub(super) struct VisibleToParent;

enum Mode { Fast }

fn run() {
    use Mode::*;
    use Mode::Fast;
    let _ = Fast;
}
"#;
    let errors = scan_module(
        SourceScope::Production,
        &["sample", "nested", "leaf"],
        &[&["black"], &["spline_qp", "direct"], &["sample", "child"]],
        source,
    );
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn production_rejects_unqualified_child_and_restricted_bare_module_reexports() {
    let source = r#"
mod child;
pub use child;
pub use child::Exported;
pub use child::{self, Grouped};

pub(crate) use child::Internal;
pub(super) use child::ParentOnly;
pub(in crate::sample) use child::Scoped;

pub(crate) use crate::sample::child;
pub(super) use crate::sample::child as alias;
pub(self) use crate::sample::child;
"#;
    let errors = scan_module(
        SourceScope::Production,
        &["sample"],
        &[&["sample", "child"]],
        source,
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("bare child module `child`"))
            .count(),
        7,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("bare-import local module `crate::sample::child`"))
            .count(),
        3,
        "{errors:?}"
    );
    assert_eq!(
        errors.iter().filter(|e| e.contains("noncanonical")).count(),
        2
    );
    assert_eq!(errors.len(), 12, "{errors:?}");
}

fn workspace_import_diagnostics(source: &str) -> Vec<String> {
    let workspace_modules = WorkspaceModules::from([
        (
            "unfold_core".into(),
            BTreeSet::from([vec!["config".into()]]),
        ),
        ("unfold_math".into(), BTreeSet::new()),
        (
            "unfold_pricing".into(),
            BTreeSet::from([
                vec!["american".into()],
                vec!["american".into(), "tangent".into()],
            ]),
        ),
    ]);
    let mut scan = CrateScan::new("sample", Path::new("src"));
    scan.collect_source("src/lib.rs".into(), SourceScope::Production, vec![], source);
    scan.run(&[&ImportPaths], &workspace_modules)
}

#[test]
fn production_rejects_bare_workspace_crates_and_modules() {
    for source in [
        "use unfold_pricing;",
        "use unfold_math as math;",
        "use unfold_core::{self, OptionKind};",
        "use unfold_pricing::american;",
        "use unfold_pricing::american::tangent;",
        "use ::r#unfold_pricing::r#american::{self as tree, ExerciseTree};",
        "pub(crate) use unfold_core::config;",
        "macro_rules! imports { () => { use unfold_pricing::american::tangent as t; } }",
        "fn f() { use unfold_core::config; }",
    ] {
        let errors = workspace_import_diagnostics(source);
        assert_eq!(
            errors
                .iter()
                .filter(|e| e.contains("bare-import workspace"))
                .count(),
            1,
            "{source}: {errors:?}"
        );
    }
}

#[test]
fn workspace_items_public_reexports_and_non_workspace_modules_remain_available() {
    let errors = workspace_import_diagnostics(
        r#"
use std::fmt;

use unfold_core::config::AmericanConfig;
use unfold_math::norm_cdf;
use unfold_pricing::american::ExerciseTree;
use unfold_pricing::american::tangent::Tangent as KernelTangent;
use unfold_pricing::black_price as kernel_black_price;

pub use unfold_pricing::american;

fn convert(kind: unfold_pricing::OptionKind) {}
macro_rules! imports { () => { use unfold_pricing::BlackTerms; } }
"#,
    );
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn production_rejects_relative_bare_module_unqualified_child_and_block_use() {
    let source = r#"
use child::Baz;

use super::Foo;
use self::child::Bar;
use self as me;
use crate::black;
use crate::black::{self};
use crate::black::{self as blk};
use crate::spline_qp::direct as dir;

pub(in super::parent) fn bad(x: super::Arg) {
    use std::thread;
    super::macro_call!();
    self::macro_call!();
    let _ = (self::helper(), super::other(), x);
}
"#;
    let errors = scan_module(
        SourceScope::Production,
        &["sample"],
        &[&["black"], &["spline_qp", "direct"], &["sample", "child"]],
        source,
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("relative `super::...` import")),
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("relative `self::...` import"))
            .count(),
        2,
        "{errors:?}"
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("bare child module `child`")),
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("bare-import local module `crate::black`"))
            .count(),
        3,
        "{errors:?}"
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("bare-import local module `crate::spline_qp::direct`")),
        "{errors:?}"
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("move `use` statement to module top level")),
        "{errors:?}"
    );
    assert!(
        errors
            .iter()
            .filter(|e| e.contains("relative `super::...` path"))
            .count()
            >= 4,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("relative `self::...` path"))
            .count(),
        2,
        "{errors:?}"
    );
}

#[test]
fn tests_allow_super_glob_and_reject_specific_nested_and_self_paths() {
    let source = r#"
#[cfg(test)]
mod tests {
    use super::*;
    use super::specific;
    use super::super::fit;
    use self::local;

    #[test]
    fn sample() {
        super::macro_call!();
        let _ = super::helper();
        let _ = super::super::other();
        let _ = self::local_fn();
    }
}
"#;
    let errors = scan_module(SourceScope::Production, &["sample"], &[], source);
    assert_eq!(errors.len(), 7, "{errors:?}");
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("use super::*;"))
            .count(),
        5,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("relative `self::...`"))
            .count(),
        2,
        "{errors:?}"
    );
}

#[test]
fn test_only_inline_mods_do_not_pollute_crate_modules() {
    let file = syn::parse_file(
        r#"
mod live_mod {}
#[cfg(test)]
mod helper {}
"#,
    )
    .unwrap();
    let mut scan = CrateScan::new("sample", Path::new("src"));
    scan.collect_modules(&file.items, &["sample".to_owned()]);
    let modules = scan.crate_modules;
    assert!(modules.contains(&vec!["sample".to_owned(), "live_mod".to_owned()]));
    assert!(!modules.contains(&vec!["sample".to_owned(), "helper".to_owned()]));
}

#[test]
fn import_groups_accept_ordered_separated_attributed_and_commented_blocks() {
    let source = r#"
use alloc::vec::Vec;
use core::fmt;
use ::std::collections::BTreeMap;
#[cfg(unix)]
use std::io;
// Comment-separated import in the same group.
use std::path::Path;

use ::ext::Item;
use serde::Serialize;

use crate::a::Alpha;
use crate::b::Beta;

pub use serde::Deserialize;

/// Re-export of Alpha.
pub use crate::a::Exported;

/// Re-export of Beta.
pub use crate::b::Other;

pub(crate) use crate::a::Internal;
pub(super) use crate::b::ParentOnly;

mod inner {
    use std::fmt;

    use crate::a::Alpha;

    pub use crate::a::Exported;
}

#[cfg(test)]
use std::collections::HashMap;

#[cfg(test)]
mod tests {
    use std::fmt;

    use serde::Serialize;

    use super::*;
    use crate::a::Alpha;
}
"#;
    let errors = scan_module(
        SourceScope::Production,
        &["sample"],
        &[&["a"], &["b"]],
        source,
    );
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn import_groups_reject_out_of_order_visibility_and_origin() {
    let source = r#"
use crate::a::Alpha;

use std::io;

pub use crate::a::Exported;

use crate::b::Beta;

pub(crate) use crate::a::Internal;

pub use crate::b::Other;
"#;
    let errors = scan_module(
        SourceScope::Production,
        &["sample"],
        &[&["a"], &["b"]],
        source,
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("`use` origin groups must be ordered"))
            .count(),
        1,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("`use` groups must be ordered"))
            .count(),
        2,
        "{errors:?}"
    );
    assert_eq!(errors.len(), 3, "{errors:?}");
}

#[test]
fn import_groups_reject_missing_and_spurious_blank_lines_and_mixed_origins() {
    let source = r#"
use std::fmt;

use std::io;
use serde::Serialize;
#[cfg(unix)]
use crate::a::Alpha;
// Comment alone does not replace the blank line between groups.
pub use crate::a::Exported;
/// Doc comment alone does not replace the blank line between groups.
pub(crate) use crate::a::Internal;

use {std::path::Path, crate::b::Beta};
use ::{std::io as std_io, serde::Deserialize};
"#;
    let errors = scan_module(
        SourceScope::Production,
        &["sample"],
        &[&["a"], &["b"]],
        source,
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("remove blank line splitting a single `use` group"))
            .count(),
        1,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("separate distinct `use` groups with a blank line"))
            .count(),
        4,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("do not mix `std`, external, and local imports"))
            .count(),
        2,
        "{errors:?}"
    );
    assert_eq!(errors.len(), 7, "{errors:?}");
}

#[test]
fn import_groups_are_enforced_inside_inline_and_test_modules() {
    let source = r#"
mod inner {
    use std::io;
    use crate::a::Alpha;
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fmt;
}
"#;
    let errors = scan_module(SourceScope::Production, &["sample"], &[&["a"]], source);
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("separate distinct `use` groups with a blank line"))
            .count(),
        1,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("`use` origin groups must be ordered"))
            .count(),
        1,
        "{errors:?}"
    );
    assert_eq!(errors.len(), 2, "{errors:?}");
}

fn scan_crate(files: &[(&str, SourceScope, &[&str], &str)]) -> Vec<String> {
    scan_named_crate("sample", files)
}

fn scan_named_crate(name: &str, files: &[(&str, SourceScope, &[&str], &str)]) -> Vec<String> {
    let mut scan = CrateScan::new(name, Path::new("src"));
    for (relative, scope, module_path, source) in files {
        let path: Vec<String> = module_path.iter().map(|s| (*s).to_owned()).collect();
        scan.collect_source(PathBuf::from(relative), *scope, path, source);
    }
    scan.run(RULES, &Default::default())
}

#[test]
fn production_rejects_imports_and_paths_through_crate_root_reexports() {
    let root = r#"
mod error;
mod exported_mod;
mod surface;

pub use crate::error::ErrorKind::{self, SolverFailure};
pub use crate::exported_mod::{self, ExportedItem};
pub use crate::surface::Surface;
pub use crate::surface::Trait as _;

pub(crate) use crate::surface::Hidden as Aliased;

pub fn defined_in_root() {}

#[cfg(test)]
pub use crate::surface::TestOnlyReexport;
"#;
    let consumer = r#"
use crate::Aliased;
use crate::ErrorKind::*;
use crate::ErrorKind::SolverFailure;
use crate::ExportedItem;
use crate::SolverFailure;
use crate::Surface;

fn f(s: crate::Surface) {
    let _ = (
        crate::Surface::new(),
        crate::ErrorKind::SolverFailure,
        crate::Aliased::default(),
        s,
    );
}
"#;
    // Collect consumer before lib.rs and module file after lib.rs to verify order independence.
    let errors = scan_crate(&[
        (
            "src/consumer.rs",
            SourceScope::Production,
            &["consumer"],
            consumer,
        ),
        ("src/lib.rs", SourceScope::Production, &[], root),
        (
            "src/exported_mod.rs",
            SourceScope::Production,
            &["exported_mod"],
            "",
        ),
        ("src/surface.rs", SourceScope::Production, &["surface"], ""),
        ("src/error.rs", SourceScope::Production, &["error"], ""),
    ]);
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("crate-root re-export `crate::Surface`"))
            .count(),
        3,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("crate-root re-export `crate::ErrorKind`"))
            .count(),
        3,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("crate-root re-export `crate::Aliased`"))
            .count(),
        2,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("crate-root re-export `crate::ExportedItem`"))
            .count(),
        1,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("crate-root re-export `crate::SolverFailure`"))
            .count(),
        1,
        "{errors:?}"
    );
    assert_eq!(errors.len(), 10, "{errors:?}");
}

#[test]
fn production_accepts_defining_module_root_definitions_and_reexported_modules() {
    let root = r#"
mod error;
mod exported_mod;
mod surface;

use crate::surface::PrivateRootUse;

pub use crate::error::ErrorKind;
pub use crate::exported_mod::{self, ExportedItem};
pub use crate::surface::Hidden as Aliased;
pub use crate::surface::Surface;
pub use crate::surface::Trait as _;

pub fn defined_in_root() {}

#[cfg(test)]
pub use crate::surface::TestOnlyReexport;
"#;
    let consumer = r#"
use crate::Hidden;
use crate::PrivateRootUse;
use crate::TestOnlyReexport;
use crate::Trait;
use crate::defined_in_root;
use crate::error::ErrorKind;
use crate::exported_mod::ExportedItem;
use crate::exported_mod::helper;
use crate::surface::Surface;

fn f() {
    defined_in_root();
    let _ = (helper(), ErrorKind::SolverFailure, Surface::new());
}

#[cfg(test)]
mod tests {
    use crate::Surface;

    #[test]
    fn tests_may_use_root_reexports() {
        let _ = crate::Surface::new();
    }
}
"#;
    let errors = scan_crate(&[
        ("src/lib.rs", SourceScope::Production, &[], root),
        (
            "src/consumer.rs",
            SourceScope::Production,
            &["consumer"],
            consumer,
        ),
        (
            "src/exported_mod.rs",
            SourceScope::Production,
            &["exported_mod"],
            "",
        ),
        ("src/surface.rs", SourceScope::Production, &["surface"], ""),
        ("src/error.rs", SourceScope::Production, &["error"], ""),
    ]);
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn production_rejects_inline_local_paths_in_code_macros_and_verbatim() {
    for source in [
        "fn f(_: crate::defining::Item) { child_mod::helper(); }",
        "macro_rules! m { () => { (crate::defining::Item, child_mod::helper()) } }",
        "fn f() { let _ = vec![crate::defining::Item, child_mod::helper()]; }",
        "macro m() { (crate::defining::Item, child_mod::helper()) }",
    ] {
        let errors = scan_module(
            SourceScope::Production,
            &["sample"],
            &[&["sample", "child_mod"]],
            source,
        );
        assert_eq!(errors.len(), 2, "{source}: {errors:?}");
        assert!(errors[0].contains("inline `crate::...` path"), "{errors:?}");
        assert!(
            errors[1].contains("child module `child_mod::...` inline"),
            "{errors:?}"
        );
    }
}

#[test]
fn child_module_check_respects_module_scope_and_macro_hygiene() {
    let errors = diagnostics(
        r#"
mod sample {
    mod r#type {}
    fn f() { r#type::helper(); }
    macro_rules! m {
        ($child:ident) => { (r#type::helper(), $child::helper(), ::r#type::helper()) };
    }
}
fn external() { r#type::helper(); }
"#,
    );
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(
        errors
            .iter()
            .all(|e| e.contains("child module `type::...` inline")),
        "{errors:?}"
    );
}

#[test]
fn production_allows_crate_visibility_imports_and_attribute_literals() {
    let source = r#"
pub(in crate::sample) use crate::defining::Item;

/// See crate::defining::Item.
pub(in crate::sample) fn f(_: Item) {}
#[serde(rename = "crate::sample::Data")]
pub(in crate::sample) struct Data;

macro_rules! items {
    () => {
        pub(in crate::sample) use crate::defining::Item;
        pub(in crate::sample) fn f(_: Item) {}
        #[serde(with = "crate::sample::codec")]
        pub(in crate::sample) struct Data;
    };
}
"#;
    let errors = scan_module(
        SourceScope::Production,
        &["sample", "inner", "leaf"],
        &[],
        source,
    );
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn restricted_visibility_still_checks_relative_paths_and_following_inline_paths() {
    for parent in ["super::parent", "self::child"] {
        let items = format!(
            "pub(in {parent}) use crate::defining::Item;
             pub(in {parent}) fn f(_: crate::defining::Item) {{}}"
        );
        for source in [
            items.clone(),
            format!("macro_rules! m {{ () => {{ {items} }} }}"),
        ] {
            let mut scan = CrateScan::new("sample", Path::new("src"));
            scan.collect_source("lib.rs".into(), SourceScope::Production, vec![], &source);
            let errors = scan.run(&[&ImportPaths], &Default::default());
            assert_eq!(errors.len(), 3, "{source}: {errors:?}");
            assert_eq!(
                errors.iter().filter(|e| e.contains("relative")).count(),
                2,
                "{errors:?}"
            );
            assert!(errors[2].contains("inline `crate::...` path"), "{errors:?}");
        }
    }
}

#[test]
fn tests_allow_inline_local_paths_in_code_and_macros() {
    let errors = scan_module(
        SourceScope::Test,
        &["sample"],
        &[&["sample", "child_mod"]],
        r#"
use super::*;
fn f() {
    let _ = crate::Surface::new();
    let _ = vec![crate::Surface::new(), child_mod::helper()];
}
"#,
    );
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn production_macros_and_verbatim_reject_relative_and_root_reexport_imports_and_paths() {
    let root = r#"
mod defining;

pub use crate::defining::RootReexport;
"#;
    let consumer = r#"
macro_rules! bad_rules {
    ($x:ident) => {
        use super::foo;
        use self::bar;
        use crate::RootReexport;
        pub use crate::RootReexport;
        pub(in super::parent) use crate::defining::Item;
        let _ = (
            super::foo(),
            self::bar(),
            crate::RootReexport::X,
            0..super::MAX,
            super::$x,
        );
    };
}

macro bad_verbatim() {
    use super::from_verbatim;
    let _ = crate::RootReexport::Y;
}

fn bad_invocations() {
    let _ = vec![
        super::foo(),
        self::bar(),
        crate::RootReexport::X,
    ];
    block_macro! {
        use crate::defining::Item;
    };
}
"#;
    let errors = scan_crate(&[
        ("src/lib.rs", SourceScope::Production, &[], root),
        (
            "src/consumer.rs",
            SourceScope::Production,
            &["consumer"],
            consumer,
        ),
        (
            "src/defining.rs",
            SourceScope::Production,
            &["defining"],
            "",
        ),
    ]);
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("relative `super::...` import"))
            .count(),
        2,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("relative `self::...` import"))
            .count(),
        1,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("relative `super::...` path"))
            .count(),
        5,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("relative `self::...` path"))
            .count(),
        2,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("crate-root re-export `crate::RootReexport`"))
            .count(),
        5,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("move `use` statement to module top level"))
            .count(),
        1,
        "{errors:?}"
    );
    assert_eq!(errors.len(), 16, "{errors:?}");
}

#[test]
fn production_macros_accept_imports_hygienic_dollar_crate_and_self_receivers() {
    let root = r#"
mod defining;

pub use crate::defining::RootReexport;
"#;
    let consumer = r#"
use crate::defining::Item;

macro_rules! good_rules {
    ($self:ident) => {
        use crate::defining::Item;
        use $crate::RootReexport;
        pub(super) use crate::defining::Item;
        fn method(&self) -> impl Iterator<Item = ()> + use<'_> {
            let _ = (
                self.method(),
                $crate::defining::Item,
                $crate::RootReexport,
                $crate::RootReexport::X,
                ::super::foo(),
                ::self::bar(),
                ::crate::RootReexport::X,
                $self,
            );
            std::iter::empty()
        }
    };
}

fn good_invocations(&self) {
    let _ = vec![
        &self,
        self.method(),
        Item,
        ::crate::RootReexport::X,
    ];
    block_macro! {
        use Mode::*;
    };
}
"#;
    let errors = scan_crate(&[
        ("src/lib.rs", SourceScope::Production, &[], root),
        (
            "src/consumer.rs",
            SourceScope::Production,
            &["consumer"],
            consumer,
        ),
        (
            "src/defining.rs",
            SourceScope::Production,
            &["defining"],
            "",
        ),
    ]);
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn test_macros_allow_super_glob_and_reject_specific_super_and_self_paths() {
    let root = r#"
mod defining;

pub use crate::defining::RootReexport;
"#;
    let consumer = r#"
#[cfg(test)]
macro_rules! test_helper {
    () => {
        use super::*;
        use crate::RootReexport;
        use super::foo;
        use self::bar;
        let _ = (
            crate::RootReexport::X,
            super::foo(),
            self::bar(),
        );
    };
}
"#;
    let errors = scan_crate(&[
        ("src/lib.rs", SourceScope::Production, &[], root),
        (
            "src/consumer.rs",
            SourceScope::Production,
            &["consumer"],
            consumer,
        ),
        (
            "src/defining.rs",
            SourceScope::Production,
            &["defining"],
            "",
        ),
    ]);
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("only `use super::*;` is allowed in tests"))
            .count(),
        1,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(
                |e| e.contains("use `crate::...` or `use super::*;` instead of `super::...` path")
            )
            .count(),
        1,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("relative `self::...` import"))
            .count(),
        1,
        "{errors:?}"
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("relative `self::...` path"))
            .count(),
        1,
        "{errors:?}"
    );
    assert_eq!(errors.len(), 4, "{errors:?}");
}

#[test]
fn core_rejects_nested_reexports_in_source_and_macro_templates() {
    for vis in ["pub", "pub(crate)", "pub(super)", "pub(in crate::query)"] {
        let export = format!("{vis} use crate::query::carry::CarryPoint;");
        for source in [
            export.clone(),
            format!("macro_rules! m {{ () => {{ {export} }} }}"),
            format!("macro m() {{ {export} }}"),
            format!("macro_rules! m {{ ($p:path) => {{ {vis} use $p; }} }}"),
        ] {
            let errors = scan_named_crate(
                "unfold-core",
                &[(
                    "src/query/expiry/delta.rs",
                    SourceScope::Production,
                    &["query", "expiry", "delta"],
                    &source,
                )],
            );
            assert_eq!(errors.len(), 1, "{source}: {errors:?}");
            assert!(
                errors[0].contains("re-exports are only allowed"),
                "{errors:?}"
            );
        }
    }
}

fn scan_engine_facade(facade: &str, definitions: &str) -> Vec<String> {
    scan_named_crate(
        "unfold-core",
        &[
            (
                "src/engine.rs",
                SourceScope::Production,
                &["engine"],
                facade,
            ),
            (
                "src/engine/fit.rs",
                SourceScope::Production,
                &["engine", "fit"],
                definitions,
            ),
        ],
    )
}

#[test]
fn facade_accepts_types_traits_and_aliases() {
    let errors = scan_engine_facade(
        r#"
            mod fit;
            pub use crate::engine::fit::{Data, Mode as Choice, Behavior};

            pub(crate) use crate::engine::fit::{Bits, Pair};
        "#,
        r#"
            pub struct Data;
            pub enum Mode { First }
            pub trait Behavior {}
            pub(crate) union Bits { raw: u32 }
            pub(crate) type Pair = (Data, Data);
        "#,
    );
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn facade_rejects_every_value_even_when_renamed_or_sharing_a_type_name() {
    let errors = scan_engine_facade(
        r#"
            mod fit;
            pub use crate::engine::fit::{run as Execute, LIMIT, Mode, Mode::First};

            pub(crate) use crate::engine::fit::{STATE, Both};
        "#,
        r#"
            pub enum Mode { First }
            pub fn run() {}
            pub const LIMIT: usize = 3;
            pub(crate) static STATE: usize = 1;
            pub(crate) type Both = usize;
            pub(crate) const Both: usize = 1;
        "#,
    );
    assert_eq!(errors.len(), 5, "{errors:?}");
    for name in ["run", "LIMIT", "STATE", "Both", "Mode::First"] {
        let expected =
            format!("facade `engine` may only re-export types, not `crate::engine::fit::{name}`");
        assert!(errors.iter().any(|e| e.contains(&expected)), "{errors:?}");
    }
}

#[test]
fn test_only_facade_exports_cannot_justify_production_visibility() {
    let errors = scan_engine_facade(
        "mod fit; #[cfg(test)] pub(crate) use crate::engine::fit::Data;",
        "pub(crate) struct Data;",
    );
    assert_eq!(errors.len(), 3, "{errors:?}");
    assert!(
        errors
            .iter()
            .any(|e| e.contains("fit::Data") && e.ends_with("make it private")),
        "{errors:?}"
    );
    assert!(
        errors.iter().any(|e| e.contains("test-only re-exports")),
        "{errors:?}"
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("needs a pub(crate) re-export")),
        "{errors:?}"
    );
}

#[test]
fn facade_exports_match_the_defining_path_and_visibility() {
    let errors = scan_named_crate(
        "unfold-core",
        &[
            (
                "src/lib.rs",
                SourceScope::Production,
                &[],
                r#"
            mod engine;
            pub use exn::Exn;

            pub use crate::engine::Settings;

            pub mod config { pub use crate::engine::Settings; }
        "#,
            ),
            (
                "src/engine/fit.rs",
                SourceScope::Production,
                &["engine", "fit"],
                r#"
            pub struct Settings;
            pub(crate) struct ResultData;
            pub(super) fn helper() {}
            pub struct Internal;
            pub(crate) static UNLISTED: u8 = 0;
            mod nested { pub struct Settings; }

            #[cfg(test)] pub fn test_only() {}
        "#,
            ),
            (
                "src/engine.rs",
                SourceScope::Production,
                &["engine"],
                r#"
            mod fit;
            pub use crate::engine::fit::Settings;

            pub(crate) use crate::engine::fit::ResultData as Data;
            pub(crate) use crate::engine::fit::Internal;
        "#,
            ),
        ],
    );
    assert_eq!(errors.len(), 5, "{errors:?}");
    for name in ["fit::helper", "fit::UNLISTED"] {
        assert!(
            errors
                .iter()
                .any(|e| e.contains(name) && e.ends_with("make it private")),
            "{errors:?}"
        );
    }
    for name in ["fit::Internal", "fit::UNLISTED", "fit::nested::Settings"] {
        assert!(
            errors
                .iter()
                .any(|e| e.contains(name) && e.contains("re-export in facade")),
            "{errors:?}"
        );
    }
}

#[test]
fn named_and_tuple_fields_cannot_outscope_their_struct() {
    let errors = scan_module(
        SourceScope::Production,
        &["a", "b", "c", "d"],
        &[],
        r#"
        pub struct Public(pub u8);
        pub(crate) struct Internal { pub wide: u8, pub(crate) equal: u8, pub(super) local: u8 }
        pub(super) struct Parent(pub u8, pub(crate) u8, pub(super) u8, u8);
        pub(in crate::a::b) struct Branch(pub(in crate::a) u8, pub(in crate::a::b) u8, pub(super) u8);
        struct Local { pub wide: u8, #[cfg(test)] pub test_only: u8, local: u8 }
    "#,
    );
    assert_eq!(errors.len(), 5, "{errors:?}");
    assert!(
        errors
            .iter()
            .all(|e| e.contains("field visibility is wider")),
        "{errors:?}"
    );
}

#[test]
fn inherent_members_use_the_defining_type_scope_across_files() {
    let errors = scan_crate(&[
        (
            "src/a/ops.rs",
            SourceScope::Production,
            &["a", "ops"],
            r#"
            use crate::a::data::Record as Local;
            impl Local {
                pub fn too_wide() {}
                pub(crate) const C: u8 = 1;
                pub type Output = u8;
                pub(super) fn equal() {}
                fn helper() {}
                #[cfg(test)] pub fn test_only() {}
            }
            impl SomeTrait for Local { fn method() {} }
        "#,
        ),
        (
            "src/a/data.rs",
            SourceScope::Production,
            &["a", "data"],
            r#"
            pub(super) enum Record {}
            mod child {
                use crate::a::data::Hidden;
                impl Hidden { pub(super) fn equal() {} }
            }
            struct Hidden;
            impl Hidden { pub(super) fn too_wide() {} }
        "#,
        ),
    ]);
    assert_eq!(errors.len(), 4, "{errors:?}");
    assert!(
        errors
            .iter()
            .all(|e| e.contains("associated item visibility is wider")),
        "{errors:?}"
    );
}

#[test]
fn restricted_visibility_is_canonical_at_the_declaration_site() {
    let errors = scan_module(
        SourceScope::Production,
        &["a", "b", "c"],
        &[],
        r#"
        pub(in crate::a::b) mod child {}
        pub(in crate) struct Data(pub(self) u8, pub(in crate::a::b::c) u8);
        impl Data { pub(in super::super) fn f() {} }
        pub(in self) const BAD: u8 = 0;
        pub(super) fn parent() {}
        pub(in crate::a) fn ancestor() {}
        #[cfg(test)] pub(self) fn test_only() {}
    "#,
    );
    let canonical: Vec<_> = errors
        .iter()
        .filter(|e| e.contains("noncanonical visibility"))
        .collect();
    assert_eq!(canonical.len(), 6, "{errors:?}");
    assert!(canonical[0].ends_with("use pub(super)"), "{errors:?}");
    assert!(canonical[1].ends_with("use pub(crate)"), "{errors:?}");
}

fn scan_visibility(source: &str, importer: &[&str], imports: &str) -> Vec<String> {
    let path = format!("src/{}.rs", importer.join("/"));
    scan_named_crate(
        "unfold-core",
        &[
            (
                "src/pricing/black.rs",
                SourceScope::Production,
                &["pricing", "black"],
                source,
            ),
            (&path, SourceScope::Production, importer, imports),
        ],
    )
}

#[test]
fn descendants_inherit_private_items() {
    let errors = scan_visibility(
        "pub(crate) fn price() {} pub(super) const SCALE: u8 = 1;",
        &["pricing", "black", "grid"],
        "use crate::pricing::black::{price, SCALE};",
    );
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(
        errors.iter().all(|e| e.ends_with(
            "is only used within its own module or child submodules in production; make it private"
        )),
        "{errors:?}"
    );
}

#[test]
fn sibling_import_only_needs_parent_visibility() {
    let errors = scan_visibility(
        "pub(crate) static RATE: u8 = 0;",
        &["pricing", "carry"],
        "use crate::pricing::black::RATE as BASE;",
    );
    assert_eq!(
        errors,
        [
            "src/pricing/black.rs:1:1: item `crate::pricing::black::RATE` is only used within `crate::pricing` in production; narrow visibility to `pub(super)`"
        ]
    );
}

#[test]
fn imports_across_subtrees_need_the_common_ancestor() {
    let errors = scan_visibility(
        "pub(crate) mod units {\npub(crate) struct Price;\n}",
        &["pricing", "american"],
        "use crate::pricing::black::units::Price;",
    );
    assert_eq!(
        errors,
        [
            "src/pricing/black.rs:1:1: item `crate::pricing::black::units` is only used within `crate::pricing` in production; narrow visibility to `pub(super)`",
            "src/pricing/black.rs:2:1: item `crate::pricing::black::units::Price` is only used within `crate::pricing` in production; narrow visibility to `pub(in crate::pricing)`"
        ]
    );
    let errors = scan_visibility(
        "pub(crate) enum Side { Buy }",
        &["pricing", "american"],
        "use crate::pricing::black::Side::Buy;",
    );
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].ends_with("narrow visibility to `pub(super)`"));
}

#[test]
fn test_files_items_blocks_and_templates_do_not_widen_visibility() {
    let errors = scan_named_crate(
        "unfold-core",
        &[
            (
                "src/ir/carry.rs",
                SourceScope::Production,
                &["ir", "carry"],
                "pub(crate) fn schedule() {}",
            ),
            (
                "src/pricing/american.rs",
                SourceScope::Production,
                &["pricing", "american"],
                r#"
            fn f() { #[cfg(test)] { use crate::ir::carry::schedule; } }
            macro_rules! m { () => { #[cfg(test)] use crate::ir::carry::schedule; } }
            #[cfg(test)] use crate::ir::carry::schedule;
            #[cfg(test)] mod checks { use crate::ir::carry::schedule; }
            #[cfg(test)] mod helpers;
        "#,
            ),
            (
                "src/pricing/american/helpers.rs",
                SourceScope::Production,
                &["pricing", "american", "helpers"],
                "use crate::ir::carry::schedule;",
            ),
            (
                "src/pricing/american/tests.rs",
                SourceScope::Test,
                &["pricing", "american", "tests"],
                "use crate::ir::carry::schedule;",
            ),
        ],
    );
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(
        errors[0].contains("carry::schedule") && errors[0].ends_with("make it private"),
        "{errors:?}"
    );
}

#[test]
fn cross_layer_imports_and_macro_imports_require_crate_visibility() {
    let errors = scan_visibility(
        "pub(crate) trait Tick {} pub(crate) union Bits { raw: u8 } pub(crate) const MASK: u8 = 1;",
        &["calibrate", "american"],
        r#"
            use crate::pricing::black::Tick as _;
            macro_rules! m { () => {
                use crate::pricing::black::Bits;
                use $crate::pricing::black::MASK;
            } }
        "#,
    );
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn inferred_types_propagate_through_methods_aliases_and_fields_to_a_fixed_point() {
    let errors = scan_visibility(
        r#"
            pub(crate) struct A;
            pub(crate) enum B { Value(A) }
            pub(crate) struct C { pub(crate) field: B }
            pub(crate) type Data = Option<C>;
            pub(crate) struct Owner;
            impl Owner { pub(crate) fn measure(&self) -> Data { None } }
            pub(crate) fn make() -> Owner { Owner }
        "#,
        &["calibrate", "american"],
        "use crate::pricing::black::make;",
    );
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn associated_types_and_imported_impl_owners_propagate_visibility() {
    let errors = scan_named_crate(
        "unfold-core",
        &[
            (
                "src/ir/chain.rs",
                SourceScope::Production,
                &["ir", "chain"],
                "pub(crate) struct Owner;",
            ),
            (
                "src/ir/carry.rs",
                SourceScope::Production,
                &["ir", "carry"],
                r#"
            use crate::ir::chain::Owner as Local;
            pub(crate) struct Output;
            pub(crate) struct Extra;
            pub(crate) trait Measure { type Value; fn extra(&self) -> Extra; }
            impl Measure for Local { type Value = Output; fn extra(&self) -> Extra { Extra } }
        "#,
            ),
            (
                "src/pricing/american.rs",
                SourceScope::Production,
                &["pricing", "american"],
                "use crate::ir::chain::Owner;",
            ),
        ],
    );
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn private_and_gated_members_and_method_bodies_do_not_expose_types() {
    let errors = scan_visibility(
        r#"
            pub(crate) struct Hidden;
            pub(crate) struct Owner { inner: Hidden, #[cfg(test)] pub(crate) test: Hidden }
            impl Owner {
                pub(crate) fn run(&self, #[cfg(test)] x: Hidden) { let _: Hidden; }
                fn inner(&self) -> Hidden { Hidden }
                #[cfg(test)] pub(crate) fn test(&self) -> Hidden { Hidden }
            }
        "#,
        &["calibrate", "american"],
        "use crate::pricing::black::Owner;",
    );
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("black::Hidden") && errors[0].ends_with("make it private"));
}

#[test]
fn serde_with_callbacks_are_used_by_the_deriving_parent() {
    let errors = scan_visibility(
        r#"
            pub struct Data { #[serde(with = "units")] value: u8 }
            mod units { pub(super) fn serialize() {} pub(super) fn deserialize() {} }
        "#,
        &["pricing", "american"],
        "",
    );
    assert!(errors.is_empty(), "{errors:?}");
}
