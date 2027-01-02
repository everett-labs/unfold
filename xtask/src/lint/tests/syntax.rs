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
use crate::lint::SourceScope::Production;
use crate::lint::SourceScope::Test;

fn layout(source: &str) -> Vec<String> {
    scan_rule(&ItemLayout, SAMPLE, &[(LIB, source)])
}

fn assert_calls(source: &str, expected: &[&str]) {
    let errors = scan_one(source);
    assert_eq!(errors.len(), expected.len(), "{source}: {errors:?}");
    for (error, name) in errors.iter().zip(expected) {
        assert!(error.ends_with(name), "{source}: {error}");
    }
}

fn assert_only_live_call(source: &str) {
    // The final assertion follows the gated expression or declaration.
    let (prefix, _) = source.rsplit_once("assert!").unwrap();
    let line = prefix.matches('\n').count() + 1;
    let column = prefix.rsplit('\n').next().unwrap().chars().count() + 1;
    let expected = format!("{LIB}:{line}:{column}: forbidden macro assert!");
    assert_eq!(scan_one(source), [expected], "{source}");
}

#[test]
fn only_conventional_test_entries_route_to_test_scope() {
    for name in ["tests", "tests.rs", "price_tests.rs", "testing.rs"] {
        assert_eq!(classify_entry(Production, name), Test);
    }
    for name in ["testing", "contests.rs", "test_utils.rs", "lib.rs"] {
        assert_eq!(classify_entry(Production, name), Production);
        assert_eq!(classify_entry(Test, name), Test);
    }
    let source = "fn f() { assert!(false); }";
    accepts(&scan_files(SAMPLE, &[("src/tests.rs", source)]));
}

#[test]
fn wide_parameter_tuples_report_each_opening_paren() {
    for source in [
        "fn f(x: (u8, u8, u8, u8)) {}",
        "fn f(xs: &[(f64, f64, [u8; 2], bool)]) {}",
        "fn f<'a>(it: impl ExactSizeIterator<Item = (usize, f64, Option<&'a str>, Option<&'a str>)>) {}",
        "trait T { fn f(&self, it: &dyn Iterator<Item = (u8, u8, u8, u8)>); }",
        "impl S { fn f(&self, x: *const [Option<((u8, u8, u8, u8))>; 2]) {} }",
    ] {
        assert_one(&scan_one(source), "named struct");
    }

    let source = r#"
        fn f(x: (
            (u8, u8, u8, u8),
            (u8, u8, u8, u8, u8),
        )) {}
    "#;
    let errors = scan_one(source);
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(errors[0].starts_with("src/lib.rs:3:13:"));
    assert!(errors[1].starts_with("src/lib.rs:4:13:"));
}

#[test]
fn wide_tuple_exemptions_cover_callbacks_returns_and_tests() {
    for source in [
        "fn f(x: (u8, u8), y: (u8, u8, u8)) -> (u8, u8, u8, u8) { (x.0, y.0, y.1, y.2) }",
        "fn f(cb: fn((u8, u8, u8, u8)) -> (u8, u8, u8, u8)) {}",
        "fn f(cb: impl Fn((u8, u8, u8, u8)) -> (u8, u8, u8, u8)) {}",
        "fn f(x: [u8; size_of::<(u8, u8, u8, u8)>()]) {}",
    ] {
        accepts(&scan_one(source));
    }

    let source = "fn f(x: (u8, u8, u8, u8)) {}";
    accepts(&scan_files(SAMPLE, &[("src/tests.rs", source)]));
    accepts(&scan_one(&format!("#[cfg(test)] {source}")));
    accepts(&scan_one("fn f(#[cfg(test)] x: (u8, u8, u8, u8)) {}"));
}

#[test]
fn qualified_and_spaced_calls_report_the_macro_name_position() {
    let source = r#"
        fn f() {
            std::assert !(x);
            core::assert_eq /* gap */ ![a,b];
            λ(); assert_ne!{a,b}
        }
    "#;
    assert_eq!(
        scan_one(source),
        [
            "src/lib.rs:3:18: forbidden macro assert!",
            "src/lib.rs:4:19: forbidden macro assert_eq!",
            "src/lib.rs:5:18: forbidden macro assert_ne!",
        ]
    );
}

#[test]
fn macro_bodies_raw_identifiers_and_const_patterns_are_checked() {
    let source = r#"
        self_cell!(struct Cell { owner: Owner, dependent: Borrow });
        fn f() {
            debug_assert!(x);
            debug_assert_eq!(x, y);
            debug_assert_ne!(x, y);
            let assert = x != y;
            if assert != x {}
        }

        macro_rules! fail {
            () => {
                panic!("bad");
                todo!();
                unimplemented!()
            }
        }
    "#;
    assert_calls(source, &["panic!", "todo!", "unimplemented!"]);

    let source = r#"
        fn f(x: i32) {
            r#panic!("boom");
            core::r#assert!(x > 0);
            match x {
                const { panic!() } => {}
                _ => {}
            }
        }
        macro_rules! m { () => { r#todo!() } }
    "#;
    assert_calls(source, &["panic!", "assert!", "panic!", "todo!"]);
}

#[test]
fn comments_and_literals_do_not_create_calls_or_hide_following_code() {
    let source = r###"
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
    "###;
    assert_calls(source, &["assert!", "panic!"]);
}

#[test]
fn cfg_gates_exclude_files_modules_and_macro_blocks_only_within_their_scope() {
    let source = "wrap!(#[cfg(test)] #[allow(unused)] { panic!() } assert!(x));";
    assert_one(&scan_one(source), "forbidden macro assert!");

    let source = r#"fn f() { let _ = vec![#[cfg(test)] 1, panic!("live")]; }"#;
    assert_one(&scan_one(source), "forbidden macro panic!");

    for source in [
        "#![cfg(test)] fn f() { panic!(); }",
        "mod m { #![cfg(test)] fn f() { assert!(false); } }",
    ] {
        accepts(&scan_one(source));
    }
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
            r#"
                fn g() {{ todo!() }}
                #[cfg({cfg})] #[inline]
                pub(crate) fn f() {{ panic!() }}
            "#
        );
        assert_calls(&source, &["todo!"]);
    }

    for cfg in [
        "not(test)",
        "any(target_arch = \"wasm32\", test)",
        "all(unix, any(test, windows))",
        "all(not(test), unix)",
        "feature = \"test\"",
    ] {
        let source = format!("#[cfg({cfg})] fn f() {{ panic!() }}");
        assert_eq!(scan_one(&source).len(), 1, "{cfg}");
    }
}

#[test]
fn gated_fields_variants_and_patterns_leave_following_code_visible() {
    for source in [
        "struct S { #[cfg(test)] pub x: [u8; { panic!(); 1 }], y: [u8; { assert!(true); 1 }] }",
        "struct S { #[cfg(test)] x: u8 } fn live() { assert!(true); }",
        "enum E { #[cfg(test)] A = { panic!(); 0 }, B = { assert!(true); 1 } }",
        "enum E { #[cfg(test)] A(u8, u8), B([u8; { assert!(true); 1 }]) }",
        "enum E { #[cfg(test)] A { x: u8 }, B([u8; { assert!(true); 1 }]) }",
        "enum E { #[cfg(test)] A } fn live() { assert!(true); }",
        "fn f() { let _ = S { #[cfg(test)] a: panic!(), b: { assert!(true); 1 } }; }",
        "fn f(s: S) { let S { #[cfg(test)] a: const { panic!() }, b } = s; assert!(b); }",
    ] {
        assert_only_live_call(source);
    }
}

#[test]
fn gates_end_at_the_enclosing_statement_expression_or_match_arm() {
    for source in [
        "fn f() { #[cfg(test)] const { assert!(true); } assert!(false); }",
        "fn f() { #[cfg(test)] panic!() } fn live() { assert!(true); }",
        "fn f() { let _ = call(#[cfg(test)] panic!()) + { assert!(true); 1 }; }",
        "fn f() { let _ = [#[cfg(test)] panic!()][{ assert!(true); 0 }]; }",
        "fn f() { call(#[cfg(test)] nested(a, b), assert!(true)); }",
        "fn f() { #[cfg(test)] let x = { 1 } + panic!(); assert!(live); }",
        "fn f(mut x: i32) { #[cfg(test)] x = panic!(); assert!(true); }",
        "fn f(mut x: i32) { #[cfg(test)] x += panic!(); assert!(true); }",
    ] {
        assert_only_live_call(source);
    }

    for source in [
        "fn f(a: i32) { (#[cfg(test)] a) + panic!(); }",
        "fn f(a: i32) { let _ = (#[cfg(test)] a) + panic!(); }",
    ] {
        assert_calls(source, &["panic!"]);
    }

    for arm in ["0 => panic!(),", "0 => { panic!() }"] {
        let arms = format!("#[cfg(test)] {arm} _ => {{ assert!(live); 2 }}");
        let source = format!("fn f() {{ match x {{ {arms} }} }}");
        assert_only_live_call(&source);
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
        let source = format!(
            r#"
                #[cfg(test)] {item}
                fn live() {{ assert!(live); }}
            "#
        );
        let layout = "src/lib.rs:3:17: move #[cfg(test)] items to the end of the module";
        let call = "src/lib.rs:3:29: forbidden macro assert!";
        assert_eq!(scan_one(&source), [layout, call], "{item}");
    }
}

#[test]
fn syntax_errors_fail_loudly_instead_of_skipping_file() {
    let errors = scan_one("fn broken( {");
    assert_one(&errors, "failed to parse Rust source");
}

#[test]
fn each_module_orders_visible_items_before_private_helpers() {
    let source = r#"
        pub(crate) fn internal() {}
        pub fn entry() {}
        mod inner {
            pub(super) fn entry() {}
            fn helper() {}
            #[cfg(test)] pub fn fixture() {}
        }
        fn helper() {}
        struct Value;
        impl Value {
            pub fn public() {}
            fn private() {}
        }
        const LIMIT: usize = 1;
        #[cfg(test)] mod tests {
            fn helper() {}
            pub fn fixture() {}
        }
        #[cfg(test)] pub fn fixture() {}
    "#;
    accepts(&layout(source));

    let source = r#"
        fn first() {}
        struct S;
        pub fn entry() {}
        pub(crate) fn internal() {}
    "#;
    let order = "place externally visible items before private helpers (newspaper order)";
    let expected = [4, 5].map(|line| format!("{LIB}:{line}:9: {order}"));
    assert_eq!(layout(source), expected);
}

#[test]
fn production_items_precede_tests_in_root_and_inline_modules() {
    let source = r#"
        #[cfg(all(test, unix))]
        mod tests;
        const N: u8 = 0;
        #[cfg(not(test))]
        fn run() {}
    "#;
    let message = "move #[cfg(test)] items to the end of the module";
    let expected = [4, 5].map(|line| format!("{LIB}:{line}:9: {message}"));
    assert_eq!(layout(source), expected);

    let source = r#"
        mod m {
            fn helper() {}
            #[cfg(test)]
            use a::B;
            pub(in crate::m) fn run() {}
        }
    "#;
    assert_eq!(layout(source), [format!("{LIB}:6:13: {message}")]);
    accepts(&scan_rule(&ItemLayout, SAMPLE, &[("src/tests.rs", source)]));
    accepts(&layout(&format!("#![cfg(test)]\n{source}")));
}

#[test]
fn module_declarations_precede_imports_and_both_precede_the_body() {
    for body in ["fn f() {}", "pub struct S;"] {
        for header in ["mod m;", "extern crate dep;", "use a::B;", "pub use a::B;"] {
            let source = format!("{body}\n{header}");
            assert_eq!(layout(&source).len(), 1, "{source}");
        }
    }

    accepts(&layout("mod child; use a::B;"));
    let errors = layout("use a::B; mod child;");
    assert_one(&errors, "external module declarations");
}

#[test]
fn inline_modules_and_item_kinds_respect_visibility_order() {
    let source = r#"
        use a::B;
        pub mod config {}
        pub struct Data;
        mod helper {}
    "#;
    accepts(&layout(source));

    for source in [
        "mod helper {} use a::B;",
        "pub mod config {} use a::B;",
        "mod helper {} pub struct Data;",
        "fn helper() {} pub mod config {}",
        "fn deserialize_spec() {} pub struct SurfaceSnapshot;",
        "const N: u8 = 0; pub(crate) fn run() {}",
        "static X: u8 = 1; pub(super) const N: u8 = 0;",
        "struct S; pub union U { x: u8 }",
        "union U { x: u8 } pub enum E {}",
        "type T = u8; pub trait A {}",
        "trait A {} pub type T = u8;",
        "enum E {} pub static X: u8 = 1;",
    ] {
        assert_eq!(layout(source).len(), 1, "{source}");
    }
}

#[test]
fn impls_follow_their_types_and_imported_targets_are_visible() {
    let source = r#"
        pub struct Surface;
        impl Surface { fn helper() {} }
        impl From<&Surface> for SurfaceSnapshot {}
        struct Local;
        impl Local { pub fn entry() {} }
        impl Debug for &Local {}
        trait Internal {}
        impl Internal for Imported {}
        fn helper() {}
    "#;
    accepts(&layout(source));

    for source in [
        "impl Local {} pub struct Surface; struct Local;",
        "pub struct S; fn helper() {} impl self::S {}",
        "pub struct S<T>(T); fn helper() {} impl<T> S<T> {}",
        "mod m { pub struct S; fn helper() {} impl crate::m::S {} }",
        "struct S; impl Trait for foreign::S {}",
        "pub trait T {} fn helper() {} impl T for Imported {}",
    ] {
        assert_eq!(layout(source).len(), 1, "{source}");
    }
}

#[test]
fn macros_can_straddle_only_the_visibility_boundary() {
    let source = r#"
        use a::B;
        macro_rules! make { () => {} }
        make!();
        pub fn run() { make!(); }
        fn helper() {}
        make!();
        #[macro_export] macro_rules! exported { () => {} }
        #[cfg(test)] mod tests {}
    "#;
    accepts(&layout(source));

    for source in [
        "macro_rules! make { () => {} } use a::B;",
        "make!(); mod m;",
        "fn helper() {} make!(); pub struct S;",
        "#[cfg(test)] mod tests {} make!();",
    ] {
        assert_eq!(layout(source).len(), 1, "{source}");
    }
}

#[test]
fn inherent_impls_order_their_own_methods_and_trail_test_items() {
    let source = r#"
        #[cfg(not(test))] pub struct S;
        #[cfg(not(test))] impl S {}
        pub(in crate) fn run() {}
        #[cfg(test)] struct S;
        #[cfg(test)] impl S {
            fn helper() {}
            pub fn fixture() {}
        }
    "#;
    accepts(&layout(source));

    let source = r#"
        impl S {
            fn helper() {}
            #[cfg(test)] const TEST: u8 = 1;
            pub(crate) fn entry() {}
            more!();
        }
    "#;
    let errors = layout(source);
    assert_eq!(errors.len(), 3);
    assert!(errors[0].contains("end of the inherent impl"));
    assert!(errors[1].contains("visible methods"));
    assert!(errors[2].contains("end of the inherent impl"));

    let source = r#"
        impl S {
            fn helper() {}
            #[cfg(test)] pub fn fixture() {}
        }
        impl S {
            pub fn entry() {}
            fn helper2() {}
            #[cfg(test)] more!();
        }
        impl T for S {
            #[cfg(test)] fn fixture() {}
            fn entry() {}
        }
    "#;
    accepts(&layout(source));
}
