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
//!   unqualified child-module imports (including `pub use`, `pub(crate) use`, and `pub(super) use`
//!   re-exports).
//! - Production code must not bare-import local modules in private or restricted `use` items (`use
//!   crate::foo::bar;`, `pub(crate) use crate::foo::bar;`) or hide non-enum `use` statements inside
//!   function/block bodies (`pub use crate::foo::bar;` public module re-exports remain allowed).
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

    let is_public = matches!(item.vis, Visibility::Public(_));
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
                if !is_public && !leaf.is_glob {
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
                if item.leading_colon.is_none() {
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
