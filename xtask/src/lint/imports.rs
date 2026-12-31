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

//! Policy enforcing canonical `crate::...` import paths:
//! - Production code must use `crate::...` rather than relative `super::` / `self::` paths or
//!   unqualified private child-module imports.
//! - Production code must not bare-import local modules (`use crate::foo::bar;`) or hide non-enum
//!   `use` statements inside function/block bodies.
//! - Test code may use `use super::*;` to access tested private items, but must use `crate::...`
//!   for all other local imports and paths (no `super::super`).

use proc_macro2::Span;
use syn::ItemUse;
use syn::Path;
use syn::UseTree;
use syn::Visibility;
use syn::spanned::Spanned;

use super::Diagnostics;
use super::FileContext;
use super::Rule;
use super::SourceScope;

pub(super) struct ImportPaths;

impl Rule for ImportPaths {
    fn applies_to(&self, _scope: SourceScope) -> bool {
        true
    }

    fn check_use(&self, item: &ItemUse, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        match ctx.scope {
            SourceScope::Production => check_production_use(item, ctx, diagnostics),
            SourceScope::Test => check_test_use(item, diagnostics),
        }
    }

    fn check_path(&self, path: &Path, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        if path.leading_colon.is_some() || path.segments.len() < 2 {
            return;
        }
        let Some(first) = path.segments.first() else {
            return;
        };
        let ident = first.ident.to_string();
        match (ctx.scope, ident.as_str()) {
            (SourceScope::Production, "super") => diagnostics.report(
                first.ident.span(),
                "use `crate::...` instead of relative `super::...` path",
            ),
            (SourceScope::Production, "self") => diagnostics.report(
                first.ident.span(),
                "use `crate::...` instead of relative `self::...` path",
            ),
            (SourceScope::Test, "super") => diagnostics.report(
                first.ident.span(),
                "use `crate::...` or `use super::*;` instead of `super::...` path",
            ),
            (SourceScope::Test, "self") => diagnostics.report(
                first.ident.span(),
                "use `crate::...` instead of relative `self::...` path",
            ),
            _ => {}
        }
    }
}

fn check_production_use(item: &ItemUse, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
    if ctx.in_block && !is_local_enum_use(item) {
        diagnostics.report(
            item.use_token.span,
            "move `use` statement to module top level",
        );
    }

    let is_private = matches!(item.vis, Visibility::Inherited);
    let mut leaves = Vec::new();
    flatten_use_tree(&item.tree, &mut Vec::new(), &mut leaves);

    for leaf in leaves {
        let Some(first) = leaf.segments.first().map(String::as_str) else {
            continue;
        };
        match first {
            "super" => diagnostics.report(
                leaf.span,
                "use `crate::...` instead of relative `super::...` import",
            ),
            "self" => diagnostics.report(
                leaf.span,
                "use `crate::...` instead of relative `self::...` import",
            ),
            "crate" => {
                if is_private && !leaf.is_glob {
                    let rel = &leaf.segments[1..];
                    if !rel.is_empty() && ctx.crate_modules.contains(rel) {
                        diagnostics.report(
                            leaf.span,
                            format_args!(
                                "do not bare-import local module `crate::{}`; import specific items instead",
                                rel.join("::")
                            ),
                        );
                    }
                }
            }
            _ => {
                if is_private && item.leading_colon.is_none() {
                    let mut candidate = ctx.module_path.to_vec();
                    candidate.push(first.to_owned());
                    if ctx.crate_modules.contains(&candidate) {
                        diagnostics.report(
                            leaf.span,
                            format_args!(
                                "qualify local import with `crate::...` instead of bare child module `{first}`"
                            ),
                        );
                    }
                }
            }
        }
    }
}

fn check_test_use(item: &ItemUse, diagnostics: &mut Diagnostics<'_>) {
    if is_use_super_glob(item) {
        return;
    }
    let mut leaves = Vec::new();
    flatten_use_tree(&item.tree, &mut Vec::new(), &mut leaves);
    for leaf in leaves {
        match leaf.segments.first().map(String::as_str) {
            Some("super") => diagnostics.report(
                leaf.span,
                "only `use super::*;` is allowed in tests; use `crate::...` instead",
            ),
            Some("self") => diagnostics.report(
                leaf.span,
                "use `crate::...` instead of relative `self::...` import",
            ),
            _ => {}
        }
    }
}

fn is_use_super_glob(item: &ItemUse) -> bool {
    if item.leading_colon.is_some() {
        return false;
    }
    matches!(
        &item.tree,
        UseTree::Path(path) if path.ident == "super" && matches!(*path.tree, UseTree::Glob(_))
    )
}

// Local enum-variant shorthands (`use Enum::*;` or `use Enum::Variant;`) start
// with an UpperCamelCase type name followed by `::`.
fn is_local_enum_use(item: &ItemUse) -> bool {
    if item.leading_colon.is_some() {
        return false;
    }
    match &item.tree {
        UseTree::Path(path) => path
            .ident
            .to_string()
            .chars()
            .next()
            .is_some_and(|ch| ch.is_ascii_uppercase()),
        _ => false,
    }
}

struct UseLeaf {
    segments: Vec<String>,
    span: Span,
    is_glob: bool,
}

fn flatten_use_tree(tree: &UseTree, prefix: &mut Vec<String>, out: &mut Vec<UseLeaf>) {
    match tree {
        UseTree::Path(path) => {
            prefix.push(path.ident.to_string());
            flatten_use_tree(&path.tree, prefix, out);
            prefix.pop();
        }
        UseTree::Name(name) => {
            let mut segments = prefix.clone();
            if name.ident != "self" || segments.is_empty() {
                segments.push(name.ident.to_string());
            }
            out.push(UseLeaf {
                segments,
                span: name.span(),
                is_glob: false,
            });
        }
        UseTree::Rename(rename) => {
            let mut segments = prefix.clone();
            if rename.ident != "self" || segments.is_empty() {
                segments.push(rename.ident.to_string());
            }
            out.push(UseLeaf {
                segments,
                span: rename.span(),
                is_glob: false,
            });
        }
        UseTree::Glob(glob) => {
            out.push(UseLeaf {
                segments: prefix.clone(),
                span: glob.span(),
                is_glob: true,
            });
        }
        UseTree::Group(group) => {
            for item in &group.items {
                flatten_use_tree(item, prefix, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::Path;

    use super::super::RULES;
    use super::super::SourceScope;
    use super::super::collect_inline_mods;
    use super::super::scan_with_rules;

    fn check(
        scope: SourceScope,
        module_path: &[&str],
        crate_modules: &[&[&str]],
        source: &str,
    ) -> Vec<String> {
        let modules: BTreeSet<Vec<String>> = crate_modules
            .iter()
            .map(|parts| parts.iter().map(|s| (*s).to_owned()).collect())
            .collect();
        let path: Vec<String> = module_path.iter().map(|s| (*s).to_owned()).collect();
        let mut errors = Vec::new();
        scan_with_rules(
            Path::new("src/sample.rs"),
            scope,
            path,
            &modules,
            source,
            RULES,
            &mut errors,
        );
        errors
    }

    #[test]
    fn production_accepts_crate_imports_pub_child_reexports_and_local_enum_use() {
        let source = r#"
mod child;
pub use child::Exported;
pub(super) struct VisibleToParent;

use crate::black::erfcx;
use crate::spline_qp::direct::DirectFit;

enum Mode { Fast }

fn run() {
    use Mode::*;
    use Mode::Fast;
    let _ = Fast;
}
"#;
        let errors = check(
            SourceScope::Production,
            &["sample"],
            &[&["black"], &["spline_qp", "direct"], &["sample", "child"]],
            source,
        );
        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn production_rejects_relative_bare_module_unqualified_child_and_block_use() {
        let source = r#"
use super::Foo;
use self::child::Bar;
use self as me;
use child::Baz;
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
        let errors = check(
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
        let errors = check(SourceScope::Production, &["sample"], &[], source);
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
        let mut modules = BTreeSet::new();
        collect_inline_mods(&file.items, &["sample".to_owned()], &mut modules);
        assert!(modules.contains(&vec!["sample".to_owned(), "live_mod".to_owned()]));
        assert!(!modules.contains(&vec!["sample".to_owned(), "helper".to_owned()]));
    }
}
