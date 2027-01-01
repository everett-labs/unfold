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

//! Order each category independently within modules and inherent impls.

use syn::ImplItem;
use syn::Item;
use syn::Visibility;
use syn::spanned::Spanned;

use crate::lint::Diagnostics;
use crate::lint::FileContext;
use crate::lint::Rule;
use crate::lint::SourceScope;
use crate::lint::walk::is_test_only;
use crate::lint::walk::item_attrs;

pub(super) struct ItemLayout;

impl Rule for ItemLayout {
    fn applies_to(&self, scope: SourceScope) -> bool {
        scope == SourceScope::Production
    }

    fn check_items(
        &self,
        items: &[Item],
        _ctx: &FileContext<'_>,
        diagnostics: &mut Diagnostics<'_>,
    ) {
        let mut saw_test = false;
        let mut functions = VisibilityOrder::default();
        let mut types = VisibilityOrder::default();
        let mut constants = VisibilityOrder::default();
        for item in items {
            if is_test_only(item_attrs(item)) {
                saw_test = true;
                continue;
            }
            if saw_test {
                diagnostics.report(
                    item.span(),
                    "move #[cfg(test)] items to the end of the module",
                );
            }
            let (order, vis, category) = match item {
                Item::Fn(f) => (&mut functions, &f.vis, "functions"),
                Item::Struct(t) => (&mut types, &t.vis, "types"),
                Item::Enum(t) => (&mut types, &t.vis, "types"),
                Item::Type(t) => (&mut types, &t.vis, "types"),
                Item::Trait(t) => (&mut types, &t.vis, "types"),
                Item::Const(c) => (&mut constants, &c.vis, "constants and statics"),
                Item::Static(c) => (&mut constants, &c.vis, "constants and statics"),
                Item::Impl(block) if block.trait_.is_none() => {
                    check_inherent_impl(&block.items, diagnostics);
                    continue;
                }
                _ => continue,
            };
            order.check(vis, item, category, diagnostics);
        }
    }
}

#[derive(Default)]
struct VisibilityOrder {
    saw_private: bool,
}

impl VisibilityOrder {
    fn check(
        &mut self,
        vis: &Visibility,
        item: &impl Spanned,
        category: &str,
        diagnostics: &mut Diagnostics<'_>,
    ) {
        if matches!(vis, Visibility::Inherited) {
            self.saw_private = true;
        } else if self.saw_private {
            diagnostics.report(
                item.span(),
                format_args!(
                    "place externally visible {category} before private helpers (newspaper order)"
                ),
            );
        }
    }
}

fn check_inherent_impl(items: &[ImplItem], diagnostics: &mut Diagnostics<'_>) {
    let mut saw_test = false;
    let mut methods = VisibilityOrder::default();
    for item in items {
        let attrs = match item {
            ImplItem::Const(c) => &c.attrs,
            ImplItem::Fn(f) => &f.attrs,
            ImplItem::Type(t) => &t.attrs,
            ImplItem::Macro(m) => &m.attrs,
            _ => continue,
        };
        if is_test_only(attrs) {
            saw_test = true;
            continue;
        }
        if saw_test {
            diagnostics.report(
                item.span(),
                "move #[cfg(test)] items to the end of the inherent impl",
            );
        }
        if let ImplItem::Fn(f) = item {
            methods.check(&f.vis, f, "methods", diagnostics);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::lint::CrateScan;
    use crate::lint::SourceScope;
    use crate::lint::layout::ItemLayout;

    fn check(scope: SourceScope, source: &str) -> Vec<String> {
        let mut errors = Vec::new();
        let mut scan = CrateScan::new("sample", Path::new("src"), &mut errors);
        scan.collect_source("src/lib.rs".into(), scope, vec![], source);
        scan.run(&[&ItemLayout]);
        errors
    }

    #[test]
    fn each_module_orders_only_its_own_production_functions() {
        let source = r#"
            pub(crate) fn internal() {}
            pub fn entry() {}
            fn helper() {}
            struct Value;
            impl Value { pub fn public() {} fn private() {} }
            mod inner {
                pub(super) fn entry() {}
                fn helper() {}
                #[cfg(test)] pub fn fixture() {}
            }
            const LIMIT: usize = 1;
            #[cfg(test)] mod tests { fn helper() {} pub fn fixture() {} }
            #[cfg(test)] pub fn fixture() {}
        "#;
        assert!(check(SourceScope::Production, source).is_empty());
    }

    #[test]
    fn reports_each_visible_function_after_a_private_helper() {
        let source = "fn first() {}\nstruct S;\npub fn entry() {}\npub(crate) fn internal() {}";
        let errors = check(SourceScope::Production, source);
        assert_eq!(
            errors,
            [
                "src/lib.rs:3:1: place externally visible functions before private helpers (newspaper order)",
                "src/lib.rs:4:1: place externally visible functions before private helpers (newspaper order)",
            ]
        );
    }

    #[test]
    fn reports_production_items_after_test_items() {
        let source =
            "#[cfg(all(test, unix))] mod tests;\nconst N: u8 = 0;\n#[cfg(not(test))] fn run() {}";
        assert_eq!(
            check(SourceScope::Production, source),
            [
                "src/lib.rs:2:1: move #[cfg(test)] items to the end of the module",
                "src/lib.rs:3:1: move #[cfg(test)] items to the end of the module",
            ]
        );
    }

    #[test]
    fn both_rules_apply_independently_in_inline_modules() {
        let source =
            "mod m {\nfn helper() {}\n#[cfg(test)] use a::B;\npub(in crate::m) fn run() {}\n}";
        assert_eq!(
            check(SourceScope::Production, source),
            [
                "src/lib.rs:4:1: move #[cfg(test)] items to the end of the module",
                "src/lib.rs:4:1: place externally visible functions before private helpers (newspaper order)",
            ]
        );
        assert!(check(SourceScope::Test, source).is_empty());
        assert!(check(SourceScope::Production, &format!("#![cfg(test)]\n{source}")).is_empty());
    }

    #[test]
    fn type_and_constant_orders_are_independent_and_allow_paired_impls() {
        let source = r#"
            pub struct A;
            impl A { fn helper() {} }
            pub(crate) static B: u8 = 1;
            const C: u8 = 2;
            pub enum D {}
            impl D { pub fn entry() {} }
            type E = A;
            trait F {}
            #[cfg(test)] pub struct G;
        "#;
        assert!(check(SourceScope::Production, source).is_empty());
    }

    #[test]
    fn all_type_kinds_share_one_order() {
        for private in ["struct S;", "enum E {}", "type T = u8;", "trait A {}"] {
            let source = format!(
                "{private} pub struct B; pub(super) enum C {{}} pub type D = B; pub(crate) trait F {{}}"
            );
            assert_eq!(check(SourceScope::Production, &source).len(), 4);
        }
    }

    #[test]
    fn constants_and_statics_share_one_order() {
        for source in [
            "const A: u8 = 1; pub static B: u8 = 2;",
            "static A: u8 = 1; pub(crate) const B: u8 = 2;",
        ] {
            let errors = check(SourceScope::Production, source);
            assert_eq!(errors.len(), 1);
            assert!(errors[0].contains("constants and statics"));
        }
    }

    #[test]
    fn inherent_impl_orders_methods_and_trails_all_test_items() {
        let source = r#"impl S {
            fn helper() {}
            #[cfg(test)] const TEST: u8 = 1;
            pub(crate) fn entry() {}
            more!();
        }"#;
        let errors = check(SourceScope::Production, source);
        assert_eq!(errors.len(), 3);
        assert!(errors[0].contains("end of the inherent impl"));
        assert!(errors[1].contains("visible methods"));
        assert!(errors[2].contains("end of the inherent impl"));
    }

    #[test]
    fn ignores_trait_impls_and_orders_each_inherent_impl_separately() {
        let source = r#"
            impl S { fn helper() {} #[cfg(test)] pub fn fixture() {} }
            impl S { pub fn entry() {} fn helper2() {} #[cfg(test)] more!(); }
            impl T for S { #[cfg(test)] fn fixture() {} fn entry() {} }
        "#;
        assert!(check(SourceScope::Production, source).is_empty());
    }
}
