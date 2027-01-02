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
fn each_module_orders_items_from_public_to_private() {
    let source = r#"
        pub fn entry() {}
        pub(crate) fn internal() {}
        pub(self) fn local() {}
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
}

#[test]
fn modules_and_inherent_methods_reject_each_visibility_inversion() {
    let ordered = r#"
        pub fn entry() {}
        pub(crate) fn internal() {}
        pub(super) fn shared() {}
        fn helper() {}
    "#;
    accepts(&layout(&format!("mod m {{ {ordered} }}")));
    accepts(&layout(&format!(
        "mod m {{ struct S; impl S {{ const N: u8 = 1; {ordered} }} }}"
    )));

    for body in [
        "pub(crate) fn a() {} pub fn b() {}",
        "pub(super) fn a() {} pub(crate) fn b() {}",
        "pub(in crate::m) fn a() {} pub(in crate) fn b() {}",
        "fn a() {} pub(super) fn b() {}",
    ] {
        let module = format!("mod m {{ {body} }}");
        let methods = format!("mod m {{ struct S; impl S {{ {body} }} }}");
        assert_one(&layout(&module), "order items by visibility");
        assert_one(&layout(&methods), "order methods by visibility");
    }

    let body = "fn a() {} pub fn b() {} pub(crate) fn c() {}";
    assert_counts(&layout(body), &[("order items by visibility", 2)]);
    let methods = format!("impl S {{ {body} }}");
    assert_counts(&layout(&methods), &[("order methods by visibility", 2)]);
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
fn impls_inherit_the_local_type_or_trait_visibility() {
    let source = r#"
        pub struct Surface;
        impl Surface { fn helper() {} }
        impl From<&Surface> for SurfaceSnapshot {}
        impl TryFrom<SurfaceSnapshot> for Surface {}
        pub(crate) struct Config;
        impl Config { pub fn entry() {} }
        pub(crate) trait Internal {}
        impl Internal for Imported {}
        struct Local;
        impl Local { pub fn entry() {} }
        impl Debug for &Local {}
        fn helper() {}
    "#;
    accepts(&layout(source));

    for source in [
        "impl Debug for Local {} pub struct Surface; struct Local;",
        "struct S; impl Trait for foreign::S {}",
        "pub trait T {} fn helper() {} impl T for Imported {}",
        "pub(crate) struct S; fn helper() {} impl Debug for self::S {}",
    ] {
        assert_one(&layout(source), "order items by visibility");
    }
}

#[test]
fn imported_inherent_impls_use_the_widest_production_member() {
    let source = r#"
        pub(crate) fn entry() {}
        impl Lattice {
            const N: u8 = 1;
            pub(crate) fn step() {}
            fn helper() {}
            #[cfg(test)] pub fn fixture() {}
        }
        pub(crate) fn next() {}
        fn helper() {}
        impl Empty {}
        impl LocalOnly { #[cfg(test)] pub const N: u8 = 1; }
    "#;
    accepts(&layout(source));

    for source in [
        "impl Imported {} pub(crate) fn f() {}",
        "impl Imported { fn helper() {} } pub fn f() {}",
        "impl Imported { pub(super) fn f() {} } pub(crate) fn g() {}",
        "pub(crate) fn f() {} impl Imported { pub fn g() {} }",
        "pub(crate) fn f() {} impl Imported { fn g() {} pub const N: u8 = 0; }",
        "fn f() {} impl Imported { pub(crate) type Output = u8; }",
    ] {
        assert_one(&layout(source), "order items by visibility");
    }
}

#[test]
fn local_types_allow_adjacent_impls_and_trailing_test_impls() {
    let source = r#"
        struct S;
        impl S {}
        enum E {}
        impl Default for E {}
        impl E {}
        struct Expiry<'a>(&'a str);
        impl<'a> self::Expiry<'a> { pub fn new() {} }
        impl Debug for Expiry<'_> {}
        fn helper() {}
        #[cfg(test)] impl S {}
    "#;
    accepts(&layout(source));
}

#[test]
fn local_inherent_impls_cannot_precede_or_be_separated_from_their_type() {
    for source in [
        "impl T {} struct T;",
        "struct T; struct Other; impl T {}",
        "struct T; const C: u8 = 0; impl T {}",
        "struct T; fn helper() {} impl self::T {}",
        "struct T<V>(V); type Alias = u8; impl<V> T<V> {}",
        "mod m { enum T {} trait Other {} impl crate::m::T {} }",
        "struct Other; struct T; impl From<T> for Other {} impl T {}",
        "struct T; fn gap() {} impl Debug for T {} impl T {}",
    ] {
        assert_one(&layout(source), "place inherent impl `T`");
    }

    let split = "struct T; impl Debug for T {} struct Other;\nimpl T {}";
    let errors = layout(split);
    assert_one(&errors, "place inherent impl `T`");
    assert!(errors[0].starts_with("src/lib.rs:2:1:"), "{errors:?}");
}

#[test]
fn primary_inherent_impls_stay_in_the_declaration_group_even_with_narrower_members() {
    for source in [
        "pub struct T; impl T { fn helper() {} } pub struct Other;",
        "pub enum T {} impl T { pub(crate) fn a() {} } pub fn b() {}",
        "pub struct T; impl T {} pub(crate) fn b() {}",
        "pub struct T; impl T { fn a() {} } #[pymethods] impl T {}",
        "pub struct T<V>(V); impl T<u32> {} impl T<u64> {} pub struct Other;",
    ] {
        accepts(&layout(source));
    }
    let source = r#"
        pub(super) struct Step;
        impl Step { fn exercise_cash(&self) {} }
        pub(super) struct ExerciseEvent;
        impl ExerciseEvent { fn exercise_cash(&self) {} }
    "#;
    accepts(&layout(source));

    for source in [
        "pub struct T; pub struct Other; impl T { pub fn a() {} }",
        "pub struct T; pub struct Other; impl T { fn helper() {} }",
        "pub enum T {} pub fn gap() {} impl T { pub(crate) fn a() {} }",
        "impl T { fn helper() {} } pub struct T;",
    ] {
        assert_one(
            &layout(source),
            "place inherent impl `T` immediately after its type declaration",
        );
    }
}

#[test]
fn split_inherent_impls_follow_their_own_visibility_section() {
    let source = r#"
        pub struct Foo;
        impl Foo { pub fn a() {} #[cfg(test)] fn fixture() {} }
        pub enum Bar {}
        impl Bar { fn helper() {} }
        pub struct Other;
        impl Foo { pub(crate) fn b() {} }
        impl ExpiryView<'_> { pub(crate) fn a() {} }
        impl ExpiryView<'_> { pub(super) fn b() {} fn c() {} }
        impl Foo { fn c() {} }
    "#;
    accepts(&layout(source));

    let source = r#"
        pub struct Foo;
        impl Foo { pub fn a() {} }
        impl Debug for Foo {}
        impl Foo { pub(crate) fn b() {} }
    "#;
    accepts(&layout(source));

    let primary = "pub struct T; impl T { pub fn a() {} }";
    let split = "impl T { fn helper() {} }";
    accepts(&layout(&format!("{primary} pub struct Other; {split}")));
    assert_one(
        &layout(&format!("{primary} {split} pub struct Other;")),
        "order items by visibility",
    );
    let closed = format!("{primary} {split} #[pymethods] impl T {{}}");
    assert_counts(
        &layout(&closed),
        &[
            ("order items by visibility", 1),
            ("place inherent impl `T`", 1),
        ],
    );
}

#[test]
fn local_alias_impls_use_declaration_then_member_visibility_without_adjacency() {
    let source = r#"
        pub type Alias = T;
        pub struct Other;
        impl Alias { pub(crate) fn a() {} }
        pub fn entry() {}
        impl Alias { fn b() {} }
    "#;
    accepts(&layout(source));
    assert_one(
        &layout(&format!("{source} pub(crate) fn later() {{}}")),
        "order items by visibility",
    );
}

#[test]
fn invalid_local_splits_report_only_the_split_error_even_when_separated() {
    for source in [
        "pub struct T; impl T { pub fn a() {} } pub struct Other; impl T { pub fn b() {} }",
        "pub struct T; impl T { pub(crate) fn a() {} } pub struct Other; impl T { pub fn b() {} }",
        "pub struct T; impl T { fn a() {} } pub struct Other; impl T { fn b() {} }",
        "pub struct T; impl T { pub fn a() {} } impl T { fn b() {} } impl T { pub fn c() {} }",
    ] {
        assert_one(
            &layout(source),
            "split inherent impl `T` only into strictly narrower visibility blocks",
        );
    }
}

#[test]
fn invalid_local_splits_preserve_adjacency_for_sibling_impls() {
    for source in [
        "pub struct T; impl T { pub fn a() {} } impl T { pub fn b() {} } #[pymethods] impl T {}",
        r#"
            pub struct T<V>(V);
            impl T<u32> { pub fn a() {} }
            impl T<u32> { pub fn b() {} }
            impl T<u64> { pub fn c() {} }
        "#,
    ] {
        assert_one(&layout(source), "split inherent impl `T`");
    }
}

#[test]
fn invalid_local_splits_after_test_items_still_report_module_order() {
    let source = r#"
        pub struct T;
        impl T { pub fn a() {} }
        #[cfg(test)] mod tests {}
        impl T { pub fn b() {} }
    "#;
    assert_counts(
        &layout(source),
        &[
            ("split inherent impl `T`", 1),
            ("move #[cfg(test)] items to the end of the module", 1),
        ],
    );
}

#[test]
fn splits_must_narrow_the_effective_visibility_of_local_types() {
    for source in [
        "struct S; impl S { pub fn a() {} } impl S { fn b() {} }",
        "pub(crate) struct S; impl S { pub fn a() {} } impl S { pub(crate) fn b() {} }",
    ] {
        assert_one(&layout(source), "split inherent impl `S`");
    }

    let source = r#"
        pub(crate) struct S;
        impl S { pub(crate) fn a() {} }
        pub(crate) struct Other;
        impl S { fn b() {} }
    "#;
    accepts(&layout(source));
}

#[test]
fn duplicate_inherent_impls_share_a_key_across_lifetimes_and_local_paths() {
    for source in [
        "pub struct T; impl T { pub fn a() {} } impl T { pub fn b() {} }",
        "struct T; impl self::T {} impl T {}",
        "mod m { enum T {} impl T {} impl crate::m::T {} }",
        "struct T<V>(V); impl<V> T<V> {} impl<V> self::T<V> {}",
        "struct Expiry<'a>(&'a str); impl<'a> Expiry<'a> {} impl self::Expiry<'_> {}",
        "impl<'a> Expiry<'a> {} impl Expiry<'_> {}",
        "impl Ratio { fn a() {} } impl Other {} impl Ratio { fn b() {} }",
        "impl<'a> view::T<Vec<&'a str>> {} impl view::T<Vec<&'_ str>> {}",
        "impl<'a, T: 'a> Foo<'a, T> {} impl<'b, T: 'b> Foo<'b, T> {}",
        "impl<'a, 'b> Pair<'a, 'b> {} impl Pair<'_, '_> {}",
        "impl<'a, 'b: 'a> Pair<'a, 'b> {} impl<'x, 'y: 'x> Pair<'x, 'y> {}",
        "impl<'a, 'b> Pair<'a, 'b> where 'b: 'a {} impl<'x, 'y> Pair<'x, 'y> where 'y: 'x {}",
        "#[cfg(unix)] impl T {} #[cfg(unix)] impl T {}",
    ] {
        assert_one(
            &layout(source),
            "only into strictly narrower visibility blocks",
        );
    }
    let errors = layout("impl other::Ratio {}\n#[doc = \"more\"]\nimpl other::Ratio {}");
    assert_eq!(
        errors,
        [
            "src/lib.rs:3:1: split inherent impl `other::Ratio` only into strictly narrower visibility blocks"
        ]
    );
}

#[test]
fn mixed_visibility_blocks_reserve_their_entire_range() {
    for member in ["fn helper() {}", "const N: usize = 1;", "type Output = u8;"] {
        let first = format!("pub struct T; impl T {{ pub fn a() {{}} {member} }}");
        accepts(&layout(&first));
        let source = format!("{first} impl T {{ fn b() {{}} }}");
        assert_one(&layout(&source), "split inherent impl `T`");
    }
    let source = r#"
        impl T { pub fn a() {} fn helper() {} }
        impl T { pub(crate) fn b() {} }
        impl T { pub(super) fn c() {} }
    "#;
    assert_counts(&layout(source), &[("split inherent impl `T`", 2)]);
}

#[test]
fn inherent_impls_distinguish_specializations_bounds_and_cfg() {
    let source = r#"
        struct Foo<T>(T);
        impl Foo<u32> {}
        impl Foo<u64> {}
        impl<T: Copy> Foo<T> {}
        impl<T: Debug> Foo<T> {}
        impl<T> Foo<T> where T: Copy {}
        impl<T> Foo<T> where T: Debug {}
        #[cfg(unix)] impl<T> Foo<T> {}
        #[cfg(windows)] impl<T> Foo<T> {}
        impl Array<1> {}
        impl Array<2> {}
        impl<const N: usize> Array<N> {}
        impl left::T {}
        impl right::T {}
        mod nested { impl left::T {} }
    "#;
    accepts(&layout(source));

    for source in [
        "impl Expiry<'static> {} impl<'a> Expiry<'a> {}",
        "impl Expiry<'static> {} impl Expiry<'_> {}",
        "impl Foo<&'static str> {} impl<'a> Foo<&'a str> {}",
        "impl<T: 'static> Foo<T> {} impl<'a, T: 'a> Foo<'a, T> {}",
        "impl<'a, T: 'static> Foo<'a, T> {} impl<'a, T: 'a> Foo<'a, T> {}",
        "impl<'a, T> Foo<'a, T> where T: 'static {} impl<'a, T> Foo<'a, T> where T: 'a {}",
        "impl<'a> Pair<'a, 'a> {} impl<'a, 'b> Pair<'a, 'b> {}",
        "impl<'a> Pair<'a, 'a> {} impl Pair<'_, '_> {}",
        "impl<'a> Foo<&'a str, &'a str> {} impl Foo<&'_ str, &'_ str> {}",
        "impl Callback<fn(&str)> {} impl<'a> Callback<fn(&'a str)> {}",
        "impl<F: Fn(&str)> Wrapper<F> {} impl<'a, F: Fn(&'a str)> Wrapper<F> {}",
        "impl Transform<fn(&str) -> &str> {} impl<'a, 'b> Transform<fn(&'a str) -> &'b str> {}",
        "impl<'a, 'b: 'a> Pair<'a, 'b> {} impl<'a, 'b> Pair<'a, 'b> {}",
        "impl<'a, 'b> Pair<'a, 'b> where 'b: 'a {} impl<'a, 'b> Pair<'a, 'b> {}",
    ] {
        accepts(&layout(source));
    }
}

#[test]
fn export_impls_join_the_declaration_group_separately_from_rust_methods() {
    for attr in [
        "pymethods",
        "pyo3::pymethods",
        "wasm_bindgen",
        "wasm_bindgen::wasm_bindgen",
    ] {
        let source = format!(
            r#"
            #[{attr}] impl Imported {{ fn exported() {{}} }}
            pub struct Surface;
            #[{attr}] impl Surface {{ fn exported() {{}} }}
            impl Debug for Surface {{}}
            impl Surface {{ pub fn new() {{}} }}
            pub struct Other;
            impl Surface {{ fn helper() {{}} }}
        "#
        );
        accepts(&layout(&source));
    }
    let source = "pub struct T; #[pymethods] impl T {}\n#[pymethods]\nimpl self::T {}";
    assert_eq!(
        layout(source),
        ["src/lib.rs:3:1: duplicate export inherent impl `T`"]
    );
    for source in [
        "pub struct T; pub struct Other; #[wasm_bindgen] impl T {}",
        "#[pymethods] impl T {} pub struct T;",
    ] {
        assert_one(&layout(source), "place inherent impl `T`");
    }
}

#[test]
fn duplicate_local_exports_report_only_the_duplicate_and_preserve_adjacency() {
    for source in [
        "pub struct T; #[pymethods] impl T {} pub struct Other; #[pymethods] impl T {}",
        "pub struct T; #[pymethods] impl T {} fn helper() {} #[pymethods] impl T {}",
        "pub struct T; #[pymethods] impl T {} #[pymethods] impl T {} impl T {}",
    ] {
        assert_one(&layout(source), "duplicate export inherent impl `T`");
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
    assert!(errors[1].contains("order methods by visibility"));
    assert!(errors[2].contains("end of the inherent impl"));

    let source = r#"
        pub struct S;
        impl S {
            pub fn entry() {}
            #[cfg(test)] pub fn fixture() {}
        }
        impl T for S {
            #[cfg(test)] fn fixture() {}
            fn entry() {}
        }
        impl S {
            fn helper() {}
            fn helper2() {}
            #[cfg(test)] more!();
        }
    "#;
    accepts(&layout(source));
}

#[test]
fn dynamic_two_arg_clamp_is_rejected_in_production_and_allowed_for_static_bounds_and_tests() {
    for source in [
        "fn f(x: f64, lo: f64, hi: f64) -> f64 { x.clamp(lo, hi) }",
        "fn f(x: f64, hi: f64) -> f64 { x.clamp(0.0, hi) }",
        "fn f(x: f64, lo: f64) -> f64 { x.clamp(lo, 1.0) }",
        "fn f(x: f64, cfg: Cfg) -> f64 { x.clamp(0.0, cfg.max_rate) }",
        "fn f(x: f64) -> f64 { x.clamp(f64::NAN, 1.0) }",
        "fn f(x: f64) -> f64 { x.clamp(-f64::NAN, 1.0) }",
        "fn f(x: f64, a: f64, b: f64) -> f64 { x.clamp(a.min(b), a.max(b)) }",
        "fn f(x: f64, lo: f64, hi: f64) -> f64 { f64::clamp(x, lo, hi) }",
        "fn f(x: f64, lo: f64, hi: f64) -> f64 { <f64>::clamp(x, lo, hi) }",
        "fn f(x: f64) -> f64 { x.clamp(Foo::from(0.0), 1.0) }",
    ] {
        assert_one(&scan_one(source), "avoid dynamic two-argument `.clamp");
    }

    for source in [
        "fn f(x: f64) -> f64 { x.clamp(0.0, 1.0) }",
        "fn f(x: f64) -> f64 { f64::clamp(x, 0.0, 1.0) }",
        "fn f(x: f64) -> f64 { x.clamp(-1.0, 1.0) }",
        "fn f(x: f64) -> f64 { x.clamp(MIN_VOL, MAX_VOL) }",
        "fn f(x: f64) -> f64 { x.clamp(MIN_PROB, 1.0 - MIN_PROB) }",
        "fn f(x: i64) -> i64 { x.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) }",
        "fn f(s: Section) -> Section { s.clamp(Section::Public, Section::Private) }",
        "fn f(bounds: Bounds, x: f64) -> f64 { bounds.clamp(x) }",
    ] {
        accepts(&scan_one(source));
    }

    let dynamic = "fn f(x: f64, lo: f64, hi: f64) -> f64 { x.clamp(lo, hi) }";
    accepts(&scan_files(SAMPLE, &[("src/tests.rs", dynamic)]));
    accepts(&scan_one(&format!("#[cfg(test)] {dynamic}")));
}
