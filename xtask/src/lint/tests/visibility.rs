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

fn facade(source: &str, definitions: &str) -> Vec<String> {
    let files = [
        ("src/engine.rs", source),
        ("src/engine/fit.rs", definitions),
    ];
    scan_files(CORE, &files)
}

fn pricing(source: &str, importer: &str, imports: &str) -> Vec<String> {
    let files = [("src/pricing/black.rs", source), (importer, imports)];
    scan_files(CORE, &files)
}

fn assert_private(errors: &[String], name: &str) {
    let private = errors
        .iter()
        .any(|error| error.contains(name) && error.ends_with("make it private"));
    assert!(private, "{name}: {errors:?}");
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
            let errors = scan_files(CORE, &[("src/query/expiry/delta.rs", &source)]);
            assert_one(&errors, "re-exports are only allowed");
        }
    }
}

#[test]
fn facades_export_types_traits_and_aliases_but_not_values() {
    let exports = r#"
        mod fit;
        pub use crate::engine::fit::{Data, Mode as Choice, Behavior};

        pub(crate) use crate::engine::fit::{Bits, Pair};
    "#;
    let definitions = r#"
        pub struct Data;
        pub enum Mode { First }
        pub trait Behavior {}
        pub(crate) union Bits { raw: u32 }
        pub(crate) type Pair = (Data, Data);
    "#;
    accepts(&facade(exports, definitions));

    let exports = r#"
        mod fit;
        pub use crate::engine::fit::{run as Execute, LIMIT, Mode, Mode::First};

        pub(crate) use crate::engine::fit::{STATE, Both};
    "#;
    let definitions = r#"
        pub enum Mode { First }
        pub fn run() {}
        pub const LIMIT: usize = 3;
        pub(crate) static STATE: usize = 1;
        pub(crate) type Both = usize;
        pub(crate) const Both: usize = 1;
    "#;
    let errors = facade(exports, definitions);
    assert_eq!(errors.len(), 5, "{errors:?}");
    for name in ["run", "LIMIT", "STATE", "Both", "Mode::First"] {
        let expected =
            format!("facade `engine` may only re-export types, not `crate::engine::fit::{name}`");
        rejects(&errors, &expected);
    }
}

#[test]
fn facade_exports_match_the_defining_path_and_visibility() {
    let root = r#"
        mod engine;
        pub use exn::Exn;

        pub use crate::engine::Settings;
        pub mod config { pub use crate::engine::Settings; }
    "#;
    let definitions = r#"
        pub struct Settings;
        pub(crate) struct ResultData;
        pub(super) fn helper() {}
        pub struct Internal;
        pub(crate) static UNLISTED: u8 = 0;
        mod nested { pub struct Settings; }
        #[cfg(test)] pub fn gated_only() {}
    "#;
    let entry = r#"
        mod fit;
        pub use crate::engine::fit::Settings;

        pub(crate) use crate::engine::fit::ResultData as Data;
        pub(crate) use crate::engine::fit::Internal;
    "#;
    let files = [
        (LIB, root),
        ("src/engine/fit.rs", definitions),
        ("src/engine.rs", entry),
    ];
    let errors = scan_files(CORE, &files);
    assert_eq!(errors.len(), 5, "{errors:?}");
    for name in ["fit::helper", "fit::UNLISTED"] {
        assert_private(&errors, name);
    }
    for name in ["fit::Internal", "fit::UNLISTED", "fit::nested::Settings"] {
        let missing = errors
            .iter()
            .any(|error| error.contains(name) && error.contains("re-export in facade"));
        assert!(missing, "{name}: {errors:?}");
    }
}

#[test]
fn gated_facade_exports_cannot_justify_production_visibility() {
    let exports = r#"
        mod fit;
        #[cfg(test)] pub(crate) use crate::engine::fit::Data;
    "#;
    let errors = facade(exports, "pub(crate) struct Data;");
    assert_eq!(errors.len(), 3, "{errors:?}");
    assert_private(&errors, "fit::Data");
    rejects(&errors, "test-only re-exports");
    rejects(&errors, "needs a pub(crate) re-export");
}

#[test]
fn named_and_tuple_fields_cannot_outscope_their_struct() {
    let source = r#"
        pub struct Public(pub u8);
        pub(crate) struct Internal { pub wide: u8, pub(crate) equal: u8, pub(super) local: u8 }
        pub(super) struct Parent(pub u8, pub(crate) u8, pub(super) u8, u8);
        pub(in crate::a::b) struct Branch(
            pub(in crate::a) u8,
            pub(in crate::a::b) u8,
            pub(super) u8
        );
        struct Local { pub wide: u8, #[cfg(test)] pub test_only: u8, local: u8 }
    "#;
    let errors = scan_files(SAMPLE, &[("src/a/b/c/d.rs", source)]);
    assert_counts(&errors, &[("field visibility is wider", 5)]);
}

#[test]
fn inherent_members_use_the_defining_type_scope_across_files() {
    let operations = r#"
        use crate::a::data::Record as Local;
        impl Local {
            pub fn too_wide() {}
            pub(crate) const C: u8 = 1;
            pub type Output = u8;
            pub(super) fn equal() {}
            fn helper() {}
            #[cfg(test)] pub fn gated_only() {}
        }
        impl SomeTrait for Local { fn method() {} }
    "#;
    let data = r#"
        pub(super) enum Record {}
        mod child {
            use crate::a::data::Hidden;
            impl Hidden { pub(super) fn equal() {} }
        }
        struct Hidden;
        impl Hidden { pub(super) fn too_wide() {} }
    "#;
    let files = [("src/a/ops.rs", operations), ("src/a/data.rs", data)];
    let errors = scan_files(SAMPLE, &files);
    assert_counts(&errors, &[("associated item visibility is wider", 4)]);
}

#[test]
fn absolute_impl_targets_do_not_resolve_to_local_declarations() {
    let absolute = r#"
        pub(crate) struct Output;
        struct Foreign;
        impl ::Foreign { pub fn get() -> Output {} }
    "#;
    let files = [("src/ir/chain.rs", absolute), ("src/ir/carry.rs", "")];
    accepts(&scan_rule(&VisibilityHygiene, CORE, &files));
}

#[test]
fn restricted_visibility_is_canonical_at_the_declaration_site() {
    let source = r#"
        pub(in crate::a::b) mod child {}
        pub(in crate) struct Data(pub(self) u8, pub(in crate::a::b::c) u8);
        impl Data { pub(in super::super) fn f() {} }
        pub(in self) const BAD: u8 = 0;
        pub(super) fn parent() {}
        pub(in crate::a) fn ancestor() {}
        #[cfg(test)] pub(self) fn gated_only() {}
    "#;
    let errors = scan_files(SAMPLE, &[("src/a/b/c.rs", source)]);
    let canonical: Vec<_> = errors
        .iter()
        .filter(|error| error.contains("noncanonical visibility"))
        .collect();
    assert_eq!(canonical.len(), 6, "{errors:?}");
    assert!(canonical[0].ends_with("use pub(super)"), "{errors:?}");
    assert!(canonical[1].ends_with("use pub(crate)"), "{errors:?}");
}

#[test]
fn descendants_inherit_private_items() {
    let definitions = r#"
        pub(crate) fn price() {}
        pub(super) const SCALE: u8 = 1;
    "#;
    let imports = "use crate::pricing::black::{price, SCALE};";
    let errors = pricing(definitions, "src/pricing/black/grid.rs", imports);
    let expected =
        "is only used within its own module or child submodules in production; make it private";
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(
        errors.iter().all(|error| error.ends_with(expected)),
        "{errors:?}"
    );
}

#[test]
fn sibling_and_subtree_imports_need_only_the_common_ancestor() {
    let narrow = |location: &str, name: &str, scope: &str| {
        format!(
            "src/pricing/black.rs:{location}: item `crate::pricing::black::{name}` is only \
             used within `crate::pricing` in production; narrow visibility to `{scope}`"
        )
    };
    let rate = "pub(crate) static RATE: u8 = 0;";
    let imports = "use crate::pricing::black::RATE as BASE;";
    let errors = pricing(rate, "src/pricing/carry.rs", imports);
    assert_eq!(errors, [narrow("1:1", "RATE", "pub(super)")]);

    let importer = "src/pricing/american.rs";
    let units = r#"
        pub(crate) mod units {
            pub(crate) struct Price;
        }
    "#;
    let imports = "use crate::pricing::black::units::Price;";
    let errors = pricing(units, importer, imports);
    let parent = narrow("2:9", "units", "pub(super)");
    let child = narrow("3:13", "units::Price", "pub(in crate::pricing)");
    assert_eq!(errors, [parent, child]);

    let side = "pub(crate) enum Side { Buy }";
    let errors = pricing(side, importer, "use crate::pricing::black::Side::Buy;");
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].ends_with("narrow visibility to `pub(super)`"));
}

#[test]
fn gated_files_items_blocks_and_templates_do_not_widen_visibility() {
    let gated = r#"
        fn f() { #[cfg(test)] { use crate::ir::carry::schedule; } }
        macro_rules! m { () => { #[cfg(test)] use crate::ir::carry::schedule; } }
        #[cfg(test)] use crate::ir::carry::schedule;
        #[cfg(test)] mod checks { use crate::ir::carry::schedule; }
        #[cfg(test)] mod helpers;
    "#;
    let import = "use crate::ir::carry::schedule;";
    let files = [
        ("src/ir/carry.rs", "pub(crate) fn schedule() {}"),
        ("src/pricing/american.rs", gated),
        ("src/pricing/american/helpers.rs", import),
        ("src/pricing/american/tests.rs", import),
    ];
    let errors = scan_files(CORE, &files);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_private(&errors, "carry::schedule");
}

#[test]
fn cross_layer_imports_and_macro_imports_require_crate_visibility() {
    let definitions = r#"
        pub(crate) trait Tick {}
        pub(crate) union Bits { raw: u8 }
        pub(crate) const MASK: u8 = 1;
    "#;
    let imports = r#"
        use crate::pricing::black::Tick as _;
        macro_rules! m {
            () => {
                use crate::pricing::black::Bits;
                use $crate::pricing::black::MASK;
            }
        }
    "#;
    accepts(&pricing(definitions, "src/calibrate/american.rs", imports));
}

#[test]
fn inferred_types_propagate_through_methods_aliases_and_fields_to_a_fixed_point() {
    let definitions = r#"
        pub(crate) struct A;
        pub(crate) enum B { Value(A) }
        pub(crate) struct C { pub(crate) field: B }
        pub(crate) type Data = Option<C>;
        pub(crate) struct Owner;
        impl Owner {
            pub(crate) fn measure(&self) -> Data { None }
        }
        pub(crate) fn make() -> Owner { Owner }
    "#;
    let imports = "use crate::pricing::black::make;";
    accepts(&pricing(definitions, "src/calibrate/american.rs", imports));
}

#[test]
fn associated_types_and_imported_impl_owners_propagate_visibility() {
    let carry = r#"
        use crate::ir::chain::Owner as Local;
        pub(crate) struct Output;
        pub(crate) struct Extra;
        pub(crate) trait Measure {
            type Value;
            fn extra(&self) -> Extra;
        }
        impl Measure for Local {
            type Value = Output;
            fn extra(&self) -> Extra { Extra }
        }
    "#;
    let files = [
        ("src/ir/chain.rs", "pub(crate) struct Owner;"),
        ("src/ir/carry.rs", carry),
        ("src/pricing/american.rs", "use crate::ir::chain::Owner;"),
    ];
    accepts(&scan_files(CORE, &files));
}

#[test]
fn private_and_gated_members_and_method_bodies_do_not_expose_types() {
    let definitions = r#"
        pub(crate) struct Hidden;
        pub(crate) struct Owner {
            inner: Hidden,
            #[cfg(test)] pub(crate) test: Hidden
        }
        impl Owner {
            pub(crate) fn run(&self, #[cfg(test)] x: Hidden) { let _: Hidden; }
            fn inner(&self) -> Hidden { Hidden }
            #[cfg(test)] pub(crate) fn test(&self) -> Hidden { Hidden }
        }
    "#;
    let imports = "use crate::pricing::black::Owner;";
    let errors = pricing(definitions, "src/calibrate/american.rs", imports);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_private(&errors, "black::Hidden");
}

#[test]
fn serde_with_callbacks_are_used_by_the_deriving_parent() {
    let source = r#"
        pub struct Data {
            #[serde(with = "units")] value: u8
        }
        mod units {
            pub(super) fn serialize() {}
            pub(super) fn deserialize() {}
        }
    "#;
    accepts(&pricing(source, "src/pricing/american.rs", ""));
}
