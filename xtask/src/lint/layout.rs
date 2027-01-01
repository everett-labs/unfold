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

//! Order module declarations, imports, visible items, private helpers and tests.

use std::collections::BTreeMap;

use syn::Ident;
use syn::ImplItem;
use syn::Item;
use syn::Path;
use syn::Visibility;
use syn::spanned::Spanned;

use crate::lint::Diagnostics;
use crate::lint::FileContext;
use crate::lint::Rule;
use crate::lint::SourceScope;
use crate::lint::walk::is_test_only;
use crate::lint::walk::item_attrs;
use crate::lint::walk::nominal_path;
use crate::lint::walk::type_declaration;

pub(super) struct ItemLayout;

impl Rule for ItemLayout {
    fn applies_to(&self, scope: SourceScope) -> bool {
        scope == SourceScope::Production
    }

    fn check_items(
        &self,
        items: &[Item],
        ctx: &FileContext<'_>,
        diagnostics: &mut Diagnostics<'_>,
    ) {
        // Resolve impls even when their declarations follow them.
        let local: BTreeMap<_, _> = items
            .iter()
            .filter(|item| !is_test_only(item_attrs(item)))
            .filter_map(type_declaration)
            .map(|(name, vis)| (name, Section::visibility(vis)))
            .collect();
        let lookup = |path: &Path| {
            local_name(path, ctx.module_path).and_then(|name| local.get(name).copied())
        };
        let mut current = Section::Mod;
        for item in items {
            let section = match item {
                _ if is_test_only(item_attrs(item)) => Section::Test,
                Item::Mod(m) if m.content.is_none() => Section::Mod,
                Item::ExternCrate(_) => Section::Mod,
                Item::Mod(m) => Section::visibility(&m.vis),
                Item::Use(_) => Section::Use,
                Item::Fn(f) => Section::visibility(&f.vis),
                Item::Const(c) => Section::visibility(&c.vis),
                Item::Static(s) => Section::visibility(&s.vis),
                Item::Impl(block) => {
                    if block.trait_.is_none() {
                        check_inherent_impl(&block.items, diagnostics);
                    }
                    // A local target takes precedence. For foreign targets,
                    // follow a local trait if present, otherwise stay visible.
                    nominal_path(&block.self_ty)
                        .and_then(lookup)
                        .or_else(|| block.trait_.as_ref().and_then(|(_, path, _)| lookup(path)))
                        .unwrap_or(Section::Visible)
                }
                // Macro definitions and invocations have textual scope. Like
                // other items without visibility, they must follow imports
                // and precede tests, but do not start the private section.
                _ => type_declaration(item)
                    .map(|(_, vis)| Section::visibility(vis))
                    .unwrap_or_else(|| current.clamp(Section::Visible, Section::Private)),
            };
            if section < current {
                let message = match (current, section) {
                    (Section::Test, _) => "move #[cfg(test)] items to the end of the module",
                    (_, Section::Mod) => {
                        "place external module declarations and extern crates before imports and other items"
                    }
                    (_, Section::Use) => "place imports before other items",
                    _ => "place externally visible items before private helpers (newspaper order)",
                };
                diagnostics.report(item.span(), message);
            } else {
                current = section;
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Section {
    Mod,
    Use,
    Visible,
    Private,
    Test,
}

impl Section {
    fn visibility(vis: &Visibility) -> Self {
        match vis {
            Visibility::Inherited => Self::Private,
            _ => Self::Visible,
        }
    }
}

fn local_name<'a>(path: &'a Path, module: &[String]) -> Option<&'a Ident> {
    if path.leading_colon.is_some() {
        return None;
    }
    let mut parts = path.segments.iter();
    let name = &parts.next_back()?.ident;
    match parts.next() {
        None => Some(name),
        Some(head) if head.ident == "self" && parts.next().is_none() => Some(name),
        Some(head) if head.ident == "crate" => {
            parts.map(|part| &part.ident).eq(module).then_some(name)
        }
        _ => None,
    }
}

fn check_inherent_impl(items: &[ImplItem], diagnostics: &mut Diagnostics<'_>) {
    let mut saw_test = false;
    let mut saw_private = false;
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
            if matches!(f.vis, Visibility::Inherited) {
                saw_private = true;
            } else if saw_private {
                diagnostics.report(
                    f.span(),
                    "place externally visible methods before private helpers (newspaper order)",
                );
            }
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
    fn each_module_orders_its_own_production_items() {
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
            impl Value { pub fn public() {} fn private() {} }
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
                "src/lib.rs:3:1: place externally visible items before private helpers (newspaper order)",
                "src/lib.rs:4:1: place externally visible items before private helpers (newspaper order)",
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
    fn test_section_is_last_in_inline_modules() {
        let source =
            "mod m {\nfn helper() {}\n#[cfg(test)] use a::B;\npub(in crate::m) fn run() {}\n}";
        assert_eq!(
            check(SourceScope::Production, source),
            ["src/lib.rs:4:1: move #[cfg(test)] items to the end of the module"]
        );
        assert!(check(SourceScope::Test, source).is_empty());
        assert!(check(SourceScope::Production, &format!("#![cfg(test)]\n{source}")).is_empty());
    }

    #[test]
    fn declarations_and_imports_precede_the_body() {
        for body in ["fn f() {}", "pub struct S;"] {
            for header in ["mod m;", "extern crate dep;", "use a::B;", "pub use a::B;"] {
                let source = format!("{body} {header}");
                assert_eq!(check(SourceScope::Production, &source).len(), 1, "{source}");
            }
        }
        assert!(check(SourceScope::Production, "mod child; use a::B;").is_empty());
        let errors = check(SourceScope::Production, "use a::B; mod child;");
        assert!(matches!(&errors[..], [e] if e.contains("external module declarations")));
    }

    #[test]
    fn inline_modules_follow_imports_and_respect_visibility() {
        let source = "use a::B; pub mod config {} pub struct Data; mod helper {}";
        assert!(check(SourceScope::Production, source).is_empty());
        for source in [
            "mod helper {} use a::B;",
            "pub mod config {} use a::B;",
            "mod helper {} pub struct Data;",
            "fn helper() {} pub mod config {}",
        ] {
            assert_eq!(check(SourceScope::Production, source).len(), 1, "{source}");
        }
    }

    #[test]
    fn visibility_order_crosses_item_kinds() {
        for source in [
            "fn deserialize_spec() {} pub struct SurfaceSnapshot;",
            "const N: u8 = 0; pub(crate) fn run() {}",
            "static X: u8 = 1; pub(super) const N: u8 = 0;",
            "struct S; pub union U { x: u8 }",
            "union U { x: u8 } pub enum E {}",
            "type T = u8; pub trait A {}",
            "trait A {} pub type T = u8;",
            "enum E {} pub static X: u8 = 1;",
        ] {
            assert_eq!(check(SourceScope::Production, source).len(), 1, "{source}");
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
        assert!(check(SourceScope::Production, source).is_empty());
        for source in [
            "impl Local {} pub struct Surface; struct Local;",
            "pub struct S; fn helper() {} impl self::S {}",
            "pub struct S<T>(T); fn helper() {} impl<T> S<T> {}",
            "mod m { pub struct S; fn helper() {} impl crate::m::S {} }",
            "struct S; impl Trait for foreign::S {}",
            "pub trait T {} fn helper() {} impl T for Imported {}",
        ] {
            assert_eq!(check(SourceScope::Production, source).len(), 1, "{source}");
        }
    }

    #[test]
    fn test_only_declarations_do_not_classify_production_impls() {
        let source = r#"
            #[cfg(not(test))] pub struct S;
            #[cfg(not(test))] impl S {}
            pub(in crate) fn run() {}
            #[cfg(test)] struct S;
            #[cfg(test)] impl S { fn helper() {} pub fn fixture() {} }
        "#;
        assert!(check(SourceScope::Production, source).is_empty());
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
        assert!(check(SourceScope::Production, source).is_empty());
        for source in [
            "macro_rules! make { () => {} } use a::B;",
            "make!(); mod m;",
            "fn helper() {} make!(); pub struct S;",
            "#[cfg(test)] mod tests {} make!();",
        ] {
            assert_eq!(check(SourceScope::Production, source).len(), 1, "{source}");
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
