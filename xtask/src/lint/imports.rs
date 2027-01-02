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

//! Canonical paths and grouping of consecutive imports by visibility and origin.

use std::cmp::Ordering;

use proc_macro2::Span;
use syn::Item;
use syn::Path;
use syn::UseTree;
use syn::Visibility;
use syn::spanned::Spanned;

use crate::lint::Diagnostics;
use crate::lint::SourceScope;
use crate::lint::tokens::ScannedSegment;
use crate::lint::tokens::TokenEvent;
use crate::lint::use_leaves;
use crate::lint::walk::Context;
use crate::lint::walk::Rule;
use crate::lint::walk::is_test_only;

pub(super) struct ImportPaths;

impl Rule for ImportPaths {
    fn applies_to(&self, _: SourceScope) -> bool {
        true
    }

    fn check_item(&self, item: &Item, ctx: &Context, diag: &mut Diagnostics) {
        if let Item::Use(item_use) = item {
            check_use(item_use, ctx, diag);
        }
    }

    fn check_path(&self, path: &Path, ctx: &Context, diag: &mut Diagnostics) {
        if path.leading_colon.is_none() && path.segments.len() >= 2 {
            let segment = |index: usize| ScannedSegment::from(&path.segments[index].ident);
            let parts = [segment(0), segment(1)];
            check_head(&parts, ctx.in_visibility, ctx, diag);
        }
    }

    fn check_token(&self, event: &TokenEvent, ctx: &Context, diag: &mut Diagnostics) {
        match event {
            TokenEvent::Use {
                item,
                dollar_crate: false,
            } => check_use(item, ctx, diag),
            TokenEvent::Path(path) if !path.leading_colon && !path.preceded_by_dollar => {
                check_head(&path.segments, path.in_visibility, ctx, diag);
            }
            _ => {}
        }
    }

    fn check_items(&self, items: &[Item], ctx: &Context, diag: &mut Diagnostics) {
        let mut previous = None;
        for item in items {
            let last = previous.take();
            let Item::Use(item_use) = item else { continue };
            if ctx.scope != SourceScope::Test && is_test_only(&item_use.attrs) {
                continue;
            }
            let Some(group) = use_group(item_use, diag) else {
                continue;
            };
            let (start, end) = item_use_line_range(item_use);
            previous = Some((group, end));
            let Some((previous_group, line)) = last else {
                continue;
            };
            let count = start.saturating_sub(line + 1);
            let mut gap = ctx.source.lines().skip(line).take(count);
            let blank = |line: &str| line.trim().is_empty();
            let documented = item_use
                .attrs
                .iter()
                .any(|attr| attr.path().is_ident("doc"));
            let message = match group.cmp(&previous_group) {
                Ordering::Less if group.0 < previous_group.0 => {
                    "`use` groups must be ordered: private (`std`, external, `crate`), \
                     then `pub use`, then restricted `pub(...) use`"
                }
                Ordering::Less => {
                    "`use` origin groups must be ordered: `std`/`core`/`alloc`, \
                     external, then `crate`/`super`/`self`"
                }
                Ordering::Greater if !gap.any(blank) => {
                    "separate distinct `use` groups with a blank line"
                }
                Ordering::Equal if !documented && count > 0 && gap.all(blank) => {
                    "remove blank line splitting a single `use` group"
                }
                _ => continue,
            };
            diag.report(item_use.span(), message);
        }
    }
}

fn check_head(
    parts: &[ScannedSegment],
    in_visibility: bool,
    ctx: &Context,
    diag: &mut Diagnostics,
) {
    let first = parts[0].name.as_str();
    let span = parts[0].span;
    let in_test = ctx.scope == SourceScope::Test;
    match first {
        "super" if in_test => diag.report(
            span,
            "use `crate::...` or `use super::*;` instead of `super::...` path",
        ),
        "super" | "self" => diag.report(
            span,
            format_args!("use `crate::...` instead of relative `{first}::...` path"),
        ),
        _ if in_test || in_visibility => {}
        "crate" => {
            if let Some(segment) = parts
                .get(1)
                .filter(|segment| is_root_reexport(&segment.name, ctx))
            {
                report_root_reexport(&segment.name, segment.span, diag);
            } else {
                diag.report(
                    span,
                    "import items at module top level instead of using inline `crate::...` path",
                );
            }
        }
        _ if is_child_module(first, ctx) => diag.report(
            span,
            format_args!(
                "import items from `crate::...` at module top level \
                 instead of referencing child module `{first}::...` inline"
            ),
        ),
        _ => {}
    }
}

fn check_use(item: &syn::ItemUse, ctx: &Context, diag: &mut Diagnostics) {
    let in_test = ctx.scope == SourceScope::Test;
    let relative = item.leading_colon.is_none();
    let head = match &item.tree {
        UseTree::Path(path) if relative => Some(path),
        _ => None,
    };
    if in_test
        && head.is_some_and(|path| path.ident == "super" && matches!(*path.tree, UseTree::Glob(_)))
    {
        return;
    }
    let uppercase = |first: char| first.is_ascii_uppercase();
    let local_enum = head.is_some_and(|path| path.ident.to_string().starts_with(uppercase));
    if !in_test && ctx.in_block && !local_enum {
        diag.report(
            item.use_token.span,
            "move `use` statement to module top level",
        );
    }
    for leaf in use_leaves(&item.tree) {
        let Some((first, remaining)) = leaf.segments.split_first() else {
            continue;
        };
        let bare = !matches!(item.vis, Visibility::Public(_)) && !leaf.is_glob;
        let span = leaf.span;
        let workspace = ctx.workspace_modules.get(first);
        match first.as_str() {
            "super" if in_test => diag.report(
                span,
                "only `use super::*;` is allowed in tests; use `crate::...` instead",
            ),
            "super" | "self" => diag.report(
                span,
                format_args!("use `crate::...` instead of relative `{first}::...` import"),
            ),
            _ if in_test => {}
            "crate" if bare && !remaining.is_empty() && ctx.index.modules.contains(remaining) => {
                diag.report(
                    span,
                    format_args!(
                        "do not bare-import local module `crate::{}`; \
                         import specific items instead",
                        remaining.join("::"),
                    ),
                );
            }
            "crate" => {
                if let Some(name) = remaining.first().filter(|name| is_root_reexport(name, ctx)) {
                    report_root_reexport(name, span, diag);
                }
            }
            _ if relative && is_child_module(first, ctx) => {
                diag.report(
                    span,
                    format_args!(
                        "qualify local import with `crate::...` \
                         instead of bare child module `{first}`"
                    ),
                );
            }
            _ if bare
                && workspace
                    .is_some_and(|modules| remaining.is_empty() || modules.contains(remaining)) =>
            {
                let kind = if remaining.is_empty() {
                    "crate"
                } else {
                    "module"
                };
                diag.report(
                    span,
                    format_args!(
                        "do not bare-import workspace {kind} `{}`; import specific items instead",
                        leaf.segments.join("::")
                    ),
                );
            }
            _ => {}
        }
    }
}

fn is_child_module(first: &str, ctx: &Context) -> bool {
    let mut candidate = ctx.module_path.to_vec();
    candidate.push(first.to_owned());
    ctx.index.modules.contains(&candidate)
}

fn is_root_reexport(name: &str, ctx: &Context) -> bool {
    !ctx.module_path.is_empty() && ctx.index.root_reexports.contains(name)
}

fn report_root_reexport(name: &str, span: Span, diag: &mut Diagnostics) {
    diag.report(
        span,
        format_args!(
            "import `{name}` from its defining module \
             instead of crate-root re-export `crate::{name}`"
        ),
    );
}

// Lexicographic order is visibility first, then origin.
fn use_group(item: &syn::ItemUse, diag: &mut Diagnostics) -> Option<(u8, u8)> {
    let visibility = match item.vis {
        Visibility::Inherited => 0,
        Visibility::Public(_) => 1,
        Visibility::Restricted(_) => 2,
    };
    let mut origin = None;
    for leaf in use_leaves(&item.tree) {
        let next = match leaf.segments.first().map(String::as_str) {
            Some("std" | "core" | "alloc") => 0,
            Some("crate" | "super" | "self") if item.leading_colon.is_none() => 2,
            _ => 1,
        };
        if origin
            .replace(next)
            .is_some_and(|previous| previous != next)
        {
            diag.report(
                leaf.span,
                "do not mix `std`, external, and local imports in a single `use` item",
            );
            return None;
        }
    }
    Some((visibility, origin.unwrap_or(1)))
}

fn item_use_line_range(item: &syn::ItemUse) -> (usize, usize) {
    let span = item.span();
    let start = item.attrs.iter().fold(span.start().line, |min_line, attr| {
        min_line.min(attr.span().start().line)
    });
    let end = span.end().line.max(item.semi_token.span.end().line);
    (start, end)
}
