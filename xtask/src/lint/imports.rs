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

//! Policy enforcing canonical `crate::...` import paths and `use` grouping:
//! - Production code must use `crate::...` rather than relative `super::` / `self::` paths or
//!   unqualified child-module imports (including `pub use`, `pub(crate) use`, and `pub(super) use`
//!   re-exports).
//! - Import local items at module level. Inline paths through `crate` or a child module are
//!   forbidden except in restricted visibility such as `pub(in crate::parent)`.
//! - Production code outside the crate root must import items from their defining modules rather
//!   than through crate-root re-exports (`use crate::Reexport;` or inline `crate::Reexport::...`).
//! - Production code must not bare-import local modules in private or restricted `use` items (`use
//!   crate::foo::bar;`, `pub(crate) use crate::foo::bar;`) or hide non-enum `use` statements inside
//!   function/block bodies (`pub use crate::foo::bar;` public module re-exports remain allowed).
//! - Test code may use inline local paths and `use super::*;` to access tested private items. Other
//!   relative `super::` and `self::` imports and paths are forbidden.
//! - Contiguous `use` runs must be grouped and blank-line separated by `(visibility, origin)`:
//!   private `use`, then `pub use`, then restricted `pub(...) use`, each ordered `std`/`core`/
//!   `alloc`, external crates, then local (`crate`/`super`/`self`).

use std::cmp::Ordering;

use proc_macro2::Span;
use proc_macro2::TokenStream;
use syn::Item;
use syn::ItemUse;
use syn::Macro;
use syn::Path;
use syn::UseTree;
use syn::Visibility;
use syn::spanned::Spanned;

use crate::lint::Diagnostics;
use crate::lint::FileContext;
use crate::lint::Rule;
use crate::lint::SourceScope;
use crate::lint::tokens::ScannedItem;
use crate::lint::tokens::normalize_ident;
use crate::lint::tokens::scan_tokens;
use crate::lint::walk::is_test_only;

pub(super) struct ImportPaths;

impl Rule for ImportPaths {
    fn applies_to(&self, _scope: SourceScope) -> bool {
        true
    }

    fn check_items(
        &self,
        items: &[Item],
        ctx: &FileContext<'_>,
        diagnostics: &mut Diagnostics<'_>,
    ) {
        check_use_groups(items, ctx, diagnostics);
    }

    fn check_use(&self, item: &ItemUse, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        check_use_item(item, ctx, diagnostics);
    }

    fn check_path(&self, path: &Path, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        if path.leading_colon.is_some() || path.segments.len() < 2 {
            return;
        }
        let Some(first) = path.segments.first() else {
            return;
        };
        let first_raw = first.ident.to_string();
        let second_raw = path
            .segments
            .get(1)
            .map(|seg| (seg.ident.to_string(), seg.ident.span()));
        check_path_head(
            normalize_ident(&first_raw),
            first.ident.span(),
            second_raw
                .as_ref()
                .map(|(name, span)| (normalize_ident(name), *span)),
            ctx,
            diagnostics,
        );
    }

    fn check_macro(&self, mac: &Macro, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        scan_import_tokens(&mac.tokens, ctx, diagnostics);
    }

    fn check_verbatim(
        &self,
        tokens: &TokenStream,
        ctx: &FileContext<'_>,
        diagnostics: &mut Diagnostics<'_>,
    ) {
        scan_import_tokens(tokens, ctx, diagnostics);
    }
}

fn check_use_item(item: &ItemUse, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
    match ctx.scope {
        SourceScope::Production => check_production_use(item, ctx, diagnostics),
        SourceScope::Test => check_test_use(item, diagnostics),
    }
}

fn check_path_head(
    first_name: &str,
    first_span: Span,
    second: Option<(&str, Span)>,
    ctx: &FileContext<'_>,
    diagnostics: &mut Diagnostics<'_>,
) {
    match (ctx.scope, first_name) {
        (SourceScope::Production, "super") => diagnostics.report(
            first_span,
            "use `crate::...` instead of relative `super::...` path",
        ),
        (SourceScope::Production, "self") => diagnostics.report(
            first_span,
            "use `crate::...` instead of relative `self::...` path",
        ),
        (SourceScope::Production, _) if ctx.in_visibility => {}
        (SourceScope::Production, "crate") => {
            if let Some((name, span)) = second.filter(|(name, _)| is_root_reexport(name, ctx)) {
                report_root_reexport(name, span, diagnostics);
            } else {
                diagnostics.report(
                    first_span,
                    "import items at module top level instead of using inline `crate::...` path",
                );
            }
        }
        (SourceScope::Production, first) if is_child_module(first, ctx) => diagnostics.report(
            first_span,
            format_args!(
                "import items from `crate::...` at module top level instead of referencing child module `{first}::...` inline"
            ),
        ),
        (SourceScope::Test, "super") => diagnostics.report(
            first_span,
            "use `crate::...` or `use super::*;` instead of `super::...` path",
        ),
        (SourceScope::Test, "self") => diagnostics.report(
            first_span,
            "use `crate::...` instead of relative `self::...` path",
        ),
        _ => {}
    }
}

fn scan_import_tokens(
    tokens: &TokenStream,
    ctx: &FileContext<'_>,
    diagnostics: &mut Diagnostics<'_>,
) {
    scan_tokens(tokens, &mut |scanned| match scanned {
        ScannedItem::Use(item) => check_use_item(item, ctx, diagnostics),
        ScannedItem::Path(path) => {
            if path.leading_colon || path.preceded_by_dollar {
                return;
            }
            let Some(first) = path.segments.first() else {
                return;
            };
            let second = path
                .segments
                .get(1)
                .map(|seg| (seg.name.as_str(), seg.span));
            check_path_head(
                &first.name,
                first.span,
                second,
                &FileContext {
                    in_visibility: path.in_visibility,
                    ..*ctx
                },
                diagnostics,
            );
        }
    });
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
                let rel = &leaf.segments[1..];
                if !is_public && !leaf.is_glob && !rel.is_empty() && ctx.crate_modules.contains(rel)
                {
                    diagnostics.report(
                        leaf.span,
                        format_args!(
                            "do not bare-import local module `crate::{}`; import specific items instead",
                            rel.join("::")
                        ),
                    );
                } else if let Some(name) = rel.first().filter(|name| is_root_reexport(name, ctx)) {
                    report_root_reexport(name, leaf.span, diagnostics);
                }
            }
            _ if item.leading_colon.is_none() && is_child_module(first, ctx) => {
                diagnostics.report(
                    leaf.span,
                    format_args!(
                        "qualify local import with `crate::...` instead of bare child module `{first}`"
                    ),
                );
            }
            _ => {}
        }
    }
}

fn is_child_module(first: &str, ctx: &FileContext<'_>) -> bool {
    let mut candidate = ctx.module_path.to_vec();
    candidate.push(normalize_ident(first).to_owned());
    ctx.crate_modules.contains(&candidate)
}

fn is_root_reexport(name: &str, ctx: &FileContext<'_>) -> bool {
    !ctx.module_path.is_empty() && ctx.root_reexports.contains(normalize_ident(name))
}

fn report_root_reexport(name: &str, span: Span, diagnostics: &mut Diagnostics<'_>) {
    let name = normalize_ident(name);
    diagnostics.report(
        span,
        format_args!(
            "import `{name}` from its defining module instead of crate-root re-export `crate::{name}`"
        ),
    );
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum VisibilityGroup {
    Private,
    Public,
    Restricted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum OriginGroup {
    Std,
    External,
    Local,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ImportGroup {
    visibility: VisibilityGroup,
    origin: OriginGroup,
}

struct PrevUse {
    group: ImportGroup,
    end_line: usize,
}

fn check_use_groups(items: &[Item], ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
    let mut prev: Option<PrevUse> = None;

    for item in items {
        let Item::Use(item_use) = item else {
            prev = None;
            continue;
        };
        if ctx.scope == SourceScope::Production && is_test_only(&item_use.attrs) {
            prev = None;
            continue;
        }

        let origin = match item_origin_group(item_use) {
            Ok(origin) => origin,
            Err(span) => {
                diagnostics.report(
                    span,
                    "do not mix `std`, external, and local imports in a single `use` item",
                );
                prev = None;
                continue;
            }
        };
        let group = ImportGroup {
            visibility: visibility_group(&item_use.vis),
            origin,
        };
        let (cur_start, cur_end) = item_use_line_range(item_use);

        if let Some(prev_use) = &prev {
            match group.cmp(&prev_use.group) {
                Ordering::Less => {
                    if group.visibility < prev_use.group.visibility {
                        diagnostics.report(
                            item_use.span(),
                            "`use` groups must be ordered: private (`std`, external, `crate`), then `pub use`, then restricted `pub(...) use`",
                        );
                    } else {
                        diagnostics.report(
                            item_use.span(),
                            "`use` origin groups must be ordered: `std`/`core`/`alloc`, external, then `crate`/`super`/`self`",
                        );
                    }
                }
                Ordering::Greater => {
                    let has_blank_line =
                        intervening_lines(ctx.source, prev_use.end_line, cur_start)
                            .any(|line| line.trim().is_empty());
                    if !has_blank_line {
                        diagnostics.report(
                            item_use.span(),
                            "separate distinct `use` groups with a blank line",
                        );
                    }
                }
                Ordering::Equal => {
                    let has_doc = item_use
                        .attrs
                        .iter()
                        .any(|attr| attr.path().is_ident("doc"));
                    if !has_doc
                        && cur_start > prev_use.end_line + 1
                        && intervening_lines(ctx.source, prev_use.end_line, cur_start)
                            .all(|line| line.trim().is_empty())
                    {
                        diagnostics.report(
                            item_use.span(),
                            "remove blank line splitting a single `use` group",
                        );
                    }
                }
            }
        }

        prev = Some(PrevUse {
            group,
            end_line: cur_end,
        });
    }
}

fn visibility_group(vis: &Visibility) -> VisibilityGroup {
    match vis {
        Visibility::Inherited => VisibilityGroup::Private,
        Visibility::Public(_) => VisibilityGroup::Public,
        Visibility::Restricted(_) => VisibilityGroup::Restricted,
    }
}

fn item_origin_group(item: &ItemUse) -> Result<OriginGroup, Span> {
    let mut leaves = Vec::new();
    flatten_use_tree(&item.tree, &mut Vec::new(), &mut leaves);
    let mut origin = None;
    for leaf in &leaves {
        let leaf_origin = match leaf.segments.first().map(String::as_str) {
            Some("std" | "core" | "alloc") => OriginGroup::Std,
            Some("crate" | "super" | "self") if item.leading_colon.is_none() => OriginGroup::Local,
            _ => OriginGroup::External,
        };
        if let Some(prev) = origin {
            if prev != leaf_origin {
                return Err(leaf.span);
            }
        } else {
            origin = Some(leaf_origin);
        }
    }
    Ok(origin.unwrap_or(OriginGroup::External))
}

fn item_use_line_range(item: &ItemUse) -> (usize, usize) {
    let span = item.span();
    let start = item.attrs.iter().fold(span.start().line, |min_line, attr| {
        min_line.min(attr.span().start().line)
    });
    let end = span.end().line.max(item.semi_token.span.end().line);
    (start, end)
}

fn intervening_lines(
    source: &str,
    prev_end_line: usize,
    cur_start_line: usize,
) -> impl Iterator<Item = &str> {
    source
        .lines()
        .skip(prev_end_line)
        .take(cur_start_line.saturating_sub(prev_end_line.saturating_add(1)))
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
