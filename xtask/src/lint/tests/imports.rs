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

const SAMPLE_MODULES: &[&str] = &["black", "spline_qp/direct", "sample/child"];

fn module_key(path: &str) -> Key {
    path.split('/').map(str::to_owned).collect()
}

fn scan_with_modules(path: &str, modules: &[&str], source: &str) -> Vec<String> {
    let mut scan = fixture(SAMPLE, &[(path, source)]);
    let keys = modules.iter().map(|path| module_key(path));
    scan.index.modules.extend(keys);
    scan.run(RULES, &WorkspaceModules::new())
}

fn scan_macro_consumer(source: &str) -> Vec<String> {
    let root = "mod defining; pub use crate::defining::RootReexport;";
    let files = [
        (LIB, root),
        ("src/consumer.rs", source),
        ("src/defining.rs", ""),
    ];
    scan_files(SAMPLE, &files)
}

#[test]
fn child_modules_require_qualified_imports_and_named_reexports() {
    let valid = r#"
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
    let errors = scan_with_modules("src/sample/nested/leaf.rs", SAMPLE_MODULES, valid);
    accepts(&errors);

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
    let expected = [
        ("bare child module `child`", 7),
        ("bare-import local module `crate::sample::child`", 3),
        ("noncanonical", 2),
    ];
    let errors = scan_with_modules("src/sample.rs", &["sample/child"], source);
    assert_counts(&errors, &expected);
}

#[test]
fn workspace_imports_distinguish_bare_modules_from_items_and_public_exports() {
    let modules = |paths: &[&str]| paths.iter().map(|path| module_key(path)).collect();
    let pricing = modules(&["american", "american/tangent"]);
    let workspace = WorkspaceModules::from([
        ("unfold_core".into(), modules(&["config"])),
        ("unfold_math".into(), BTreeSet::new()),
        ("unfold_pricing".into(), pricing),
    ]);
    let scan = |source| fixture(SAMPLE, &[(LIB, source)]).run(&[&ImportPaths], &workspace);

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
        let errors = scan(source);
        assert_eq!(count(&errors, "bare-import workspace"), 1, "{source}");
    }

    let items = r#"
        use std::fmt;

        use unfold_core::config::AmericanConfig;
        use unfold_math::norm_cdf;
        use unfold_pricing::american::ExerciseTree;
        use unfold_pricing::american::tangent::Tangent as KernelTangent;
        use unfold_pricing::black_price as kernel_black_price;

        pub use unfold_pricing::american;

        fn convert(kind: unfold_pricing::OptionKind) {}
        macro_rules! imports { () => { use unfold_pricing::BlackTerms; } }
    "#;
    accepts(&scan(items));
}

#[test]
fn production_rejects_relative_paths_bare_modules_and_block_imports() {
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
    let expected = [
        ("relative `super::...` import", 1),
        ("relative `self::...` import", 2),
        ("bare child module `child`", 1),
        ("bare-import local module `crate::black`", 3),
        ("bare-import local module `crate::spline_qp::direct`", 1),
        ("move `use` statement to module top level", 1),
        ("noncanonical", 1),
        ("relative `super::...` path", 4),
        ("relative `self::...` path", 2),
    ];
    let errors = scan_with_modules("src/sample.rs", SAMPLE_MODULES, source);
    assert_counts(&errors, &expected);
}

#[test]
fn tests_allow_inline_paths_and_only_the_super_glob_import() {
    let source = r#"
        #[cfg(test)] mod tests {
            use super::*;
            use super::specific;
            use super::super::fit;
            use self::local;
            #[test] fn sample() {
                super::macro_call!();
                let _ = super::helper();
                let _ = super::super::other();
                let _ = self::local_fn();
            }
        }
    "#;
    let errors = scan_with_modules("src/sample.rs", &[], source);
    let expected = [("use super::*;", 5), ("relative `self::...`", 2)];
    assert_counts(&errors, &expected);

    let source = r#"
        use super::*;
        fn f() {
            let _ = crate::Surface::new();
            let _ = vec![crate::Surface::new(), child_mod::helper()];
        }
    "#;
    let modules = ["tests/sample/child_mod"];
    accepts(&scan_with_modules("src/tests/sample.rs", &modules, source));
}

#[test]
fn gated_inline_modules_are_absent_from_the_crate_index() {
    let source = "mod live_mod {} #[cfg(test)] mod helper {}";
    let modules = fixture(SAMPLE, &[("src/sample.rs", source)]).index.modules;
    assert!(modules.contains(&module_key("sample/live_mod")));
    assert!(!modules.contains(&module_key("sample/helper")));
}

#[test]
fn import_groups_accept_ordered_separated_attributed_and_commented_blocks() {
    let source = r#"
        use alloc::vec::Vec;
        use core::fmt;
        use ::std::collections::BTreeMap;
        #[cfg(unix)] use std::io;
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

        #[cfg(test)] use std::collections::HashMap;

        #[cfg(test)] mod tests {
            use std::fmt;

            use serde::Serialize;

            use super::*;
            use crate::a::Alpha;
        }
    "#;
    accepts(&scan_with_modules("src/sample.rs", &["a", "b"], source));
}

#[test]
fn import_groups_check_order_spacing_and_nested_modules() {
    let scan = |source| scan_with_modules("src/sample.rs", &["a", "b"], source);

    let source = r#"
        use crate::a::Alpha;

        use std::io;

        pub use crate::a::Exported;

        use crate::b::Beta;

        pub(crate) use crate::a::Internal;

        pub use crate::b::Other;
    "#;
    let expected = [
        ("`use` origin groups must be ordered", 1),
        ("`use` groups must be ordered", 2),
    ];
    assert_counts(&scan(source), &expected);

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
    let expected = [
        ("remove blank line splitting a single `use` group", 1),
        ("separate distinct `use` groups with a blank line", 4),
        ("do not mix `std`, external, and local imports", 2),
    ];
    assert_counts(&scan(source), &expected);

    let source = r#"
        mod inner {
            use std::io;
            use crate::a::Alpha;
        }

        #[cfg(test)] mod tests {
            use super::*;

            use std::fmt;
        }
    "#;
    let expected = [
        ("separate distinct `use` groups with a blank line", 1),
        ("`use` origin groups must be ordered", 1),
    ];
    let errors = scan_with_modules("src/sample.rs", &["a"], source);
    assert_counts(&errors, &expected);
}

#[test]
fn root_reexports_respect_definitions_aliases_and_scan_order() {
    let exported = ("src/exported_mod.rs", "");
    let surface = ("src/surface.rs", "");
    let error = ("src/error.rs", "");
    let scan = |first, second| scan_files(SAMPLE, &[first, second, exported, surface, error]);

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
        #[cfg(test)] pub use crate::surface::TestOnlyReexport;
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
                crate::Surface::new(), crate::ErrorKind::SolverFailure,
                crate::Aliased::default(), s,
            );
        }
    "#;
    // Collect consumer before lib.rs and module file after lib.rs to verify order independence.
    let errors = scan(("src/consumer.rs", consumer), (LIB, root));
    let expected = [
        ("crate-root re-export `crate::Surface`", 3),
        ("crate-root re-export `crate::ErrorKind`", 3),
        ("crate-root re-export `crate::Aliased`", 2),
        ("crate-root re-export `crate::ExportedItem`", 1),
        ("crate-root re-export `crate::SolverFailure`", 1),
    ];
    assert_counts(&errors, &expected);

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
        #[cfg(test)] pub use crate::surface::TestOnlyReexport;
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

        #[cfg(test)] mod tests {
            use crate::Surface;

            #[test] fn tests_may_use_root_reexports() { let _ = crate::Surface::new(); }
        }
    "#;
    accepts(&scan((LIB, root), ("src/consumer.rs", consumer)));
}

#[test]
fn inline_paths_respect_child_module_scope_and_macro_hygiene() {
    for source in [
        "fn f(_: crate::defining::Item) { child_mod::helper(); }",
        "macro_rules! m { () => { (crate::defining::Item, child_mod::helper()) } }",
        "fn f() { let _ = vec![crate::defining::Item, child_mod::helper()]; }",
        "macro m() { (crate::defining::Item, child_mod::helper()) }",
    ] {
        let errors = scan_with_modules("src/sample.rs", &["sample/child_mod"], source);
        assert_eq!(errors.len(), 2, "{source}: {errors:?}");
        assert!(errors[0].contains("inline `crate::...` path"), "{errors:?}");
        assert!(errors[1].contains("child module `child_mod::...` inline"));
    }

    let source = "fn f() { let _ = vec![#[cfg(test)] 1, crate::parity::screen::secret()]; }";
    assert_one(&scan_one(source), "inline `crate::...` path");

    let source = r#"
        mod sample {
            mod r#type {}
            fn f() { r#type::helper(); }
            macro_rules! m {
                ($child:ident) => { (r#type::helper(), $child::helper(), ::r#type::helper()) };
            }
        }
        fn external() { r#type::helper(); }
    "#;
    assert_counts(&scan_one(source), &[("child module `type::...` inline", 2)]);
}

#[test]
fn restricted_visibility_ignores_crate_paths_but_still_checks_relative_paths() {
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
    let errors = scan_with_modules("src/sample/inner/leaf.rs", &[], source);
    accepts(&errors);

    for parent in ["super::parent", "self::child"] {
        let items = format!(
            r#"
                pub(in {parent}) use crate::defining::Item;
                pub(in {parent}) fn f(_: crate::defining::Item) {{}}
            "#
        );
        let wrapped = format!("macro_rules! m {{ () => {{ {items} }} }}");
        for source in [items, wrapped] {
            let errors = scan_rule(&ImportPaths, SAMPLE, &[(LIB, &source)]);
            assert_counts(&errors, &[("relative", 2), ("inline `crate::...` path", 1)]);
            assert!(errors[2].contains("inline `crate::...` path"));
        }
    }
}

#[test]
fn production_macros_and_verbatim_reject_relative_and_root_reexport_imports_and_paths() {
    let consumer = r#"
        macro_rules! bad_rules {
            ($x:ident) => {
                use super::foo;
                use self::bar;
                use crate::RootReexport;
                pub use crate::RootReexport;
                pub(in super::parent) use crate::defining::Item;
                let _ = (
                    super::foo(), self::bar(), crate::RootReexport::X, 0..super::MAX,
                    super::$x,
                );
            };
        }

        macro bad_verbatim() {
            use super::from_verbatim;
            let _ = crate::RootReexport::Y;
        }

        fn bad_invocations() {
            let _ = vec![super::foo(), self::bar(), crate::RootReexport::X,];
            block_macro! { use crate::defining::Item; };
        }
    "#;
    let expected = [
        ("relative `super::...` import", 2),
        ("relative `self::...` import", 1),
        ("relative `super::...` path", 5),
        ("relative `self::...` path", 2),
        ("crate-root re-export `crate::RootReexport`", 5),
        ("move `use` statement to module top level", 1),
    ];
    assert_counts(&scan_macro_consumer(consumer), &expected);
}

#[test]
fn macro_imports_respect_hygiene_receivers_and_absolute_paths() {
    let consumer = r#"
        use crate::defining::Item;

        macro_rules! good_rules {
            ($self:ident) => {
                use crate::defining::Item;
                use $crate::RootReexport;
                pub(super) use crate::defining::Item;
                fn method(&self) -> impl Iterator<Item = ()> + use<'_> {
                    let _ = (
                        self.method(), $crate::defining::Item, $crate::RootReexport,
                        $crate::RootReexport::X, ::super::foo(), ::self::bar(),
                        ::crate::RootReexport::X, $self,
                    );
                    std::iter::empty()
                }
            };
        }

        fn good_invocations(&self) {
            let _ = vec![&self, self.method(), Item, ::crate::RootReexport::X,];
            block_macro! { use Mode::*; };
        }
    "#;
    accepts(&scan_macro_consumer(consumer));

    for source in [
        "macro_rules! m { () => { use {super::foo, $crate::bar}; }; }",
        "macro_rules! m { () => { use {super::foo, ::bar}; }; }",
    ] {
        assert_one(&scan_one(source), "relative `super::...` path");
    }
}

#[test]
fn gated_macros_allow_super_glob_and_reject_specific_super_and_self_paths() {
    let consumer = r#"
        #[cfg(test)]
        macro_rules! test_helper {
            () => {
                use super::*;
                use crate::RootReexport;
                use super::foo;
                use self::bar;
                let _ = (crate::RootReexport::X, super::foo(), self::bar(),);
            };
        }
    "#;
    let expected = [
        ("only `use super::*;` is allowed in tests", 1),
        (
            "use `crate::...` or `use super::*;` instead of `super::...` path",
            1,
        ),
        ("relative `self::...` import", 1),
        ("relative `self::...` path", 1),
    ];
    assert_counts(&scan_macro_consumer(consumer), &expected);
}
