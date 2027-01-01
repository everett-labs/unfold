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

//! Keep visible free functions before helpers and test-only items last in each module.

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
        let mut saw_private_fn = false;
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
            if let Item::Fn(function) = item {
                if matches!(function.vis, Visibility::Inherited) {
                    saw_private_fn = true;
                } else if saw_private_fn {
                    diagnostics.report(
                        function.span(),
                        "place externally visible functions before private helpers (newspaper order)",
                    );
                }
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
    fn each_module_orders_only_its_own_production_functions() {
        let source = r#"
            pub(crate) fn internal() {}
            pub fn entry() {}
            fn helper() {}
            struct Value;
            impl Value { fn private() {} pub fn public() {} }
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
}
