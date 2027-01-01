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

//! Declarative layered DAG and external-crate boundary policy for `unfold-core`.
//!
//! Production dependencies point to the same layer or an allowed earlier layer.
//! The policy table also orders submodules and confines Clarabel to the two solvers.
//! Runtime caches such as `OnceLock` belong outside the intermediate representation.

use std::fmt;

use proc_macro2::Span;
use proc_macro2::TokenStream;
use syn::File;
use syn::Item;
use syn::ItemMod;
use syn::ItemUse;
use syn::Macro;
use syn::Meta;
use syn::Path;
use syn::Token;
use syn::Visibility;
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;

use crate::lint::Diagnostics;
use crate::lint::FileContext;
use crate::lint::Rule;
use crate::lint::SourceScope;
use crate::lint::UseLeaf;
use crate::lint::flatten_use_tree;
use crate::lint::layers::InternalOrder::Independent;
use crate::lint::layers::InternalOrder::Ordered;
use crate::lint::layers::InternalOrder::Unrestricted;
use crate::lint::layers::InternalTarget::Module;
use crate::lint::layers::InternalTarget::Submodule;
use crate::lint::layers::ModuleKind::Facade;
use crate::lint::layers::ModuleKind::Library;
use crate::lint::macros::for_each_macro;
use crate::lint::tokens::ScannedItem;
use crate::lint::tokens::normalize_ident;
use crate::lint::tokens::scan_tokens;
use crate::lint::walk::is_test_only;

const TARGET_CRATE: &str = "unfold-core";

const LAYER_POLICIES: &[LayerPolicy] = &[
    LayerPolicy {
        module: "support",
        layer: "L0",
        allowed_internal: &[Module("support")],
        kind: Library(Independent(&["error", "numerics", "parallel"])),
        forbidden_external: &["clarabel"],
    },
    LayerPolicy {
        module: "ir",
        layer: "L1",
        allowed_internal: &[
            Submodule("support", "error"),
            Submodule("support", "numerics"),
            Module("ir"),
        ],
        kind: Library(Ordered(&[
            "prices", "contract", "input", "chain", "carry", "spline",
        ])),
        forbidden_external: &["clarabel"],
    },
    LayerPolicy {
        module: "pricing",
        layer: "L2",
        allowed_internal: &[Module("support"), Module("ir"), Module("pricing")],
        kind: Library(Ordered(&["black", "surface", "american", "calendar"])),
        forbidden_external: &["clarabel"],
    },
    LayerPolicy {
        module: "prepare",
        layer: "L3a",
        allowed_internal: &[
            Module("support"),
            Module("ir"),
            Module("pricing"),
            Module("prepare"),
        ],
        kind: Facade,
        forbidden_external: &["clarabel"],
    },
    LayerPolicy {
        module: "parity",
        layer: "L3b",
        allowed_internal: &[
            Module("support"),
            Module("ir"),
            Module("pricing"),
            Module("prepare"),
            Module("parity"),
        ],
        kind: Facade,
        forbidden_external: &[],
    },
    LayerPolicy {
        module: "calibrate",
        layer: "L3b",
        allowed_internal: &[
            Module("support"),
            Module("ir"),
            Module("pricing"),
            Module("prepare"),
            Module("calibrate"),
        ],
        kind: Facade,
        forbidden_external: &[],
    },
    LayerPolicy {
        module: "query",
        layer: "L3b",
        allowed_internal: &[
            Module("support"),
            Module("ir"),
            Module("pricing"),
            Module("query"),
        ],
        kind: Library(Unrestricted(&["audit", "carry", "expiry"])),
        forbidden_external: &["clarabel"],
    },
    LayerPolicy {
        module: "snapshot",
        layer: "L3b",
        allowed_internal: &[
            Module("support"),
            Module("ir"),
            Module("pricing"),
            Module("snapshot"),
        ],
        kind: Facade,
        forbidden_external: &["clarabel"],
    },
    LayerPolicy {
        module: "engine",
        layer: "L4",
        allowed_internal: &[
            Module("support"),
            Module("ir"),
            Module("pricing"),
            Module("prepare"),
            Module("parity"),
            Module("calibrate"),
            Module("query"),
            Module("snapshot"),
            Module("engine"),
        ],
        kind: Facade,
        forbidden_external: &["clarabel"],
    },
];

pub(super) struct LayerBoundaries;

impl Rule for LayerBoundaries {
    fn applies_to(&self, scope: SourceScope) -> bool {
        scope == SourceScope::Production
    }

    fn check_file(&self, file: &File, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        if ctx.crate_name != TARGET_CRATE {
            return;
        }
        if ctx.is_crate_root {
            check_crate_root(&file.items, diagnostics);
            return;
        }
        let span = file
            .items
            .first()
            .map_or_else(Span::call_site, Spanned::span);
        let Some(top) = ctx.module_path.first().map(String::as_str) else {
            return;
        };
        let Some(policy) = policy_for(top) else {
            diagnostics.report(
                span,
                format_args!(
                    "unregistered top-level module `{top}` in `{TARGET_CRATE}`; add it to the layer table in `xtask/src/lint/layers.rs`"
                ),
            );
            return;
        };
        if let Some(sub) = ctx.module_path.get(1) {
            if !is_test_only(&file.attrs) {
                check_registered_submodule(policy, sub, span, diagnostics);
            }
            return;
        }
        // Check the entire entry before the walker skips test-only items.
        for item in &file.items {
            match policy.kind {
                Library(_) => check_library_item(policy, item, diagnostics),
                Facade => check_facade_item(policy, item, ctx, diagnostics),
            }
        }
    }

    fn check_mod(&self, item: &ItemMod, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        if ctx.crate_name == TARGET_CRATE {
            for attr in &item.attrs {
                if sets_path(&attr.meta) {
                    diagnostics.report(attr.span(), "`#[path]` is forbidden on production modules");
                }
            }
        }
    }

    fn check_items(
        &self,
        items: &[Item],
        ctx: &FileContext<'_>,
        diagnostics: &mut Diagnostics<'_>,
    ) {
        let Some(policy) = active_policy(ctx) else {
            return;
        };
        for item in items {
            if let Item::ExternCrate(ext) = item {
                let raw = ext.ident.to_string();
                let name = normalize_ident(&raw);
                if !is_test_only(&ext.attrs) && policy.forbidden_external.contains(&name) {
                    report_forbidden_external(policy, ctx, name, ext.ident.span(), diagnostics);
                }
            }
        }
    }

    fn check_use(&self, item: &ItemUse, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        if ctx.crate_name != TARGET_CRATE {
            return;
        }
        let mut leaves = Vec::new();
        flatten_use_tree(&item.tree, &mut Vec::new(), &mut leaves);
        for leaf in leaves {
            let segments: Vec<String> = leaf
                .segments
                .iter()
                .map(|seg| normalize_ident(seg).to_owned())
                .collect();
            check_path_ref(
                PathRef {
                    leading_colon: item.leading_colon.is_some(),
                    segments: &segments,
                    span: leaf.span,
                    kind: PathKind::Use {
                        is_glob: leaf.is_glob,
                    },
                },
                ctx,
                diagnostics,
            );
        }
    }

    fn check_path(&self, path: &Path, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        if ctx.crate_name != TARGET_CRATE {
            return;
        }
        let leading_colon = path.leading_colon.is_some();
        if ctx.in_visibility {
            return;
        }
        if !leading_colon && path.segments.len() == 1 {
            let ident = &path.segments[0].ident;
            if let Some(policy) = active_policy(ctx) {
                check_cache(
                    policy,
                    normalize_ident(&ident.to_string()),
                    ident.span(),
                    ctx,
                    diagnostics,
                );
            }
            return;
        }
        let segments: Vec<String> = path
            .segments
            .iter()
            .map(|seg| normalize_ident(&seg.ident.to_string()).to_owned())
            .collect();
        let span = path
            .segments
            .first()
            .map_or_else(|| path.span(), |seg| seg.ident.span());
        check_path_ref(
            PathRef {
                leading_colon,
                segments: &segments,
                span,
                kind: PathKind::Inline,
            },
            ctx,
            diagnostics,
        );
    }

    fn check_macro(&self, mac: &Macro, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        if ctx.crate_name == TARGET_CRATE {
            if let Some(segment) = mac.path.segments.last() {
                check_include(&segment.ident, diagnostics);
            }
            self.check_verbatim(&mac.tokens, ctx, diagnostics);
        }
    }

    fn check_verbatim(
        &self,
        tokens: &TokenStream,
        ctx: &FileContext<'_>,
        diagnostics: &mut Diagnostics<'_>,
    ) {
        if ctx.crate_name != TARGET_CRATE {
            return;
        }
        for_each_macro(tokens, &mut |ident| check_include(ident, diagnostics));
        let check_ident = |name: &str, span, diagnostics: &mut Diagnostics<'_>| {
            if let Some(policy) = active_policy(ctx) {
                check_cache(policy, name, span, ctx, diagnostics);
            }
        };
        scan_tokens(tokens, &mut |item| match item {
            ScannedItem::Use(item) => self.check_use(item, ctx, diagnostics),
            ScannedItem::Ident(ident) => {
                check_ident(&ident.name, ident.span, diagnostics);
            }
            ScannedItem::Path(path) => {
                let Some(first) = path.segments.first() else {
                    return;
                };
                if path.in_visibility {
                    return;
                }
                if path.preceded_by_dollar && first.name != "crate" {
                    // The metavariable is unknown, but a literal suffix still names a type.
                    for segment in &path.segments[1..] {
                        check_ident(&segment.name, segment.span, diagnostics);
                    }
                    return;
                }
                let segments: Vec<_> = path.segments.iter().map(|s| s.name.clone()).collect();
                check_path_ref(
                    PathRef {
                        leading_colon: path.leading_colon,
                        segments: &segments,
                        span: first.span,
                        kind: PathKind::Inline,
                    },
                    ctx,
                    diagnostics,
                );
            }
        });
    }
}

enum PathKind {
    Use { is_glob: bool },
    Inline,
}

struct PathRef<'a> {
    leading_colon: bool,
    segments: &'a [String],
    span: Span,
    kind: PathKind,
}

#[derive(Clone, Copy)]
enum InternalTarget {
    Module(&'static str),
    Submodule(&'static str, &'static str),
}

impl InternalTarget {
    fn matches(self, rel: &[String]) -> bool {
        match self {
            Self::Module(module) => rel.first().map(String::as_str) == Some(module),
            Self::Submodule(module, sub) => {
                rel.first().map(String::as_str) == Some(module)
                    && rel.get(1).map(String::as_str) == Some(sub)
            }
        }
    }
}

impl fmt::Display for InternalTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Module(module) => f.write_str(module),
            Self::Submodule(module, sub) => write!(f, "{module}::{sub}"),
        }
    }
}

#[derive(Clone, Copy)]
enum InternalOrder {
    Unrestricted(&'static [&'static str]),
    Independent(&'static [&'static str]),
    Ordered(&'static [&'static str]),
}

#[derive(Clone, Copy)]
enum ModuleKind {
    Library(InternalOrder),
    Facade,
}

struct LayerPolicy {
    module: &'static str,
    layer: &'static str,
    allowed_internal: &'static [InternalTarget],
    kind: ModuleKind,
    forbidden_external: &'static [&'static str],
}

fn sets_path(meta: &Meta) -> bool {
    match meta {
        Meta::List(list) if list.path.is_ident("cfg_attr") => list
            .parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
            .is_ok_and(|args| args.iter().skip(1).any(sets_path)),
        _ => meta
            .path()
            .get_ident()
            .is_some_and(|id| normalize_ident(&id.to_string()) == "path"),
    }
}

fn check_include(ident: &proc_macro2::Ident, diagnostics: &mut Diagnostics<'_>) {
    if normalize_ident(&ident.to_string()) == "include" {
        diagnostics.report(ident.span(), "`include!` is forbidden in production code");
    }
}

fn is_crate_visibility(vis: &Visibility) -> bool {
    matches!(vis, Visibility::Restricted(v) if v.in_token.is_none() && v.path.is_ident("crate"))
}

fn is_public_use(item: &Item) -> bool {
    matches!(item, Item::Use(u) if matches!(u.vis, Visibility::Public(_)))
}

fn check_crate_root(items: &[Item], diagnostics: &mut Diagnostics<'_>) {
    let mut seen_config = false;
    for item in items {
        if is_public_use(item) {
            continue;
        }
        if let Item::Mod(module) = item {
            let raw = module.ident.to_string();
            let name = normalize_ident(&raw);
            match (&module.vis, &module.content) {
                (Visibility::Inherited, None) if policy_for(name).is_some() => continue,
                (Visibility::Public(_), Some((_, nested))) if name == "config" && !seen_config => {
                    seen_config = true;
                    for child in nested {
                        if !is_public_use(child) {
                            diagnostics.report(
                                child.span(),
                                "`lib.rs` config permits only `pub use` items",
                            );
                        }
                    }
                    continue;
                }
                _ => {}
            }
        }
        diagnostics.report(item.span(), "`lib.rs` permits only registered private external modules, `pub mod config { ... }`, and `pub use` items");
    }
}

fn check_library_item(policy: &LayerPolicy, item: &Item, diagnostics: &mut Diagnostics<'_>) {
    match item {
        Item::Mod(module) if module.content.is_none() && is_crate_visibility(&module.vis) => {
            let raw = module.ident.to_string();
            let name = normalize_ident(&raw);
            if policy.module == "support" && name == "testing" && is_test_only(&module.attrs) {
                return;
            }
            check_registered_submodule(policy, name, module.ident.span(), diagnostics);
        }
        _ => diagnostics.report(
            item.span(),
            format_args!(
                "library entry `{}` permits only registered `pub(crate) mod name;` declarations",
                policy.module
            ),
        ),
    }
}

fn check_facade_item(
    policy: &LayerPolicy,
    item: &Item,
    ctx: &FileContext<'_>,
    diagnostics: &mut Diagnostics<'_>,
) {
    let facade = policy.module;
    match item {
        Item::Mod(module) if matches!(module.vis, Visibility::Inherited)
            && module.content.is_none() && !is_test_only(&module.attrs) => {}
        Item::Use(export) if matches!(export.vis, Visibility::Public(_)) || is_crate_visibility(&export.vis) => {
            let mut leaves = Vec::new();
            flatten_use_tree(&export.tree, &mut Vec::new(), &mut leaves);
            if leaves.is_empty() {
                diagnostics.report(export.span(), "facade re-exports must name an item");
            }
            for leaf in leaves {
                check_facade_export(facade, export, leaf, ctx, diagnostics);
            }
        }
        _ => diagnostics.report(
            item.span(),
            format_args!(
                "facade entry `{facade}` permits only private external modules and named `pub use` or `pub(crate) use` items"
            ),
        ),
    }
}

fn check_facade_export(
    facade: &str,
    export: &ItemUse,
    leaf: UseLeaf,
    ctx: &FileContext<'_>,
    diagnostics: &mut Diagnostics<'_>,
) {
    let segments: Vec<_> = leaf
        .segments
        .iter()
        .map(|s| normalize_ident(s).to_owned())
        .collect();
    if leaf.is_glob {
        diagnostics.report(leaf.span, "glob re-exports are forbidden in facades");
    } else if leaf.is_anonymous {
        diagnostics.report(leaf.span, "facade re-exports must name an item");
    } else if export.leading_colon.is_some()
        || segments.len() < 3
        || segments[0] != "crate"
        || segments[1] != facade
    {
        diagnostics.report(
            leaf.span,
            format_args!("facade re-exports must start with `crate::{facade}::`"),
        );
    } else if ctx.crate_modules.contains(&segments[1..]) {
        diagnostics.report(
            leaf.span,
            format_args!("facade cannot re-export module `{}`", segments.join("::")),
        );
    }
}

fn check_facade_access(
    path: &PathRef<'_>,
    ctx: &FileContext<'_>,
    diagnostics: &mut Diagnostics<'_>,
) {
    let rel = &path.segments[1..];
    let Some(facade) = rel.first() else { return };
    if (!ctx.is_crate_root && ctx.module_path.first() == Some(facade))
        || !matches!(policy_for(facade).map(|p| p.kind), Some(Facade))
    {
        return;
    }

    let glob = matches!(path.kind, PathKind::Use { is_glob: true });
    if rel.len() >= 2
        && ctx.crate_modules.contains(&rel[..2])
        && (rel.len() > 2 || glob || !ctx.value_reexports.contains(rel))
    {
        let sub = &rel[1];
        diagnostics.report(path.span, format_args!("cannot reach into private submodule `crate::{facade}::{sub}`; import from facade `crate::{facade}::...` instead"));
    } else if ctx.is_crate_root && (rel.len() != 2 || glob) {
        diagnostics.report(
            path.span,
            format_args!("`lib.rs` must re-export a named item from `crate::{facade}::Item`"),
        );
    }
}

fn active_policy(ctx: &FileContext<'_>) -> Option<&'static LayerPolicy> {
    if ctx.crate_name != TARGET_CRATE || ctx.is_crate_root {
        return None;
    }

    let top = ctx.module_path.first().map(String::as_str)?;
    policy_for(top)
}

fn policy_for(module: &str) -> Option<&'static LayerPolicy> {
    LAYER_POLICIES.iter().find(|policy| policy.module == module)
}

fn source_label(ctx: &FileContext<'_>) -> String {
    ctx.module_path.join("::")
}

fn format_allowed_internal(allowed: &[InternalTarget]) -> String {
    allowed
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

fn check_registered_submodule(
    policy: &LayerPolicy,
    sub: &str,
    span: Span,
    diagnostics: &mut Diagnostics<'_>,
) {
    let declared = match policy.kind {
        Facade => return,
        Library(Independent(subs) | Ordered(subs) | Unrestricted(subs)) => subs,
    };
    if !declared.contains(&sub) {
        diagnostics.report(
            span,
            format_args!(
                "unregistered submodule `{}::{sub}` in `{TARGET_CRATE}` ({}); add it to `{}`'s submodule policy in `xtask/src/lint/layers.rs`",
                policy.module, policy.layer, policy.module
            ),
        );
    }
}

fn report_forbidden_external(
    policy: &LayerPolicy,
    ctx: &FileContext<'_>,
    crate_name: &str,
    span: Span,
    diagnostics: &mut Diagnostics<'_>,
) {
    diagnostics.report(
        span,
        format_args!(
            "layer violation in `{}` ({}): external crate `{crate_name}` is forbidden in `{}`",
            source_label(ctx),
            policy.layer,
            policy.module,
        ),
    );
}

fn check_cache(
    policy: &LayerPolicy,
    name: &str,
    span: Span,
    ctx: &FileContext<'_>,
    diagnostics: &mut Diagnostics<'_>,
) {
    if policy.module == "ir" && name == "OnceLock" {
        diagnostics.report(
            span,
            format_args!(
                "layer violation in `{}` (L1): `OnceLock` is forbidden in `ir`",
                source_label(ctx)
            ),
        );
    }
}

fn check_path_ref(path: PathRef<'_>, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
    let Some(first) = path.segments.first().map(String::as_str) else {
        return;
    };
    if !path.leading_colon && first == "crate" {
        check_facade_access(&path, ctx, diagnostics);
    }

    let Some(policy) = active_policy(ctx) else {
        return;
    };
    for segment in path.segments {
        check_cache(policy, segment, path.span, ctx, diagnostics);
    }

    let (is_use, is_glob) = match path.kind {
        PathKind::Use { is_glob } => (true, is_glob),
        PathKind::Inline => (false, false),
    };
    if !path.leading_colon && first == "crate" {
        check_internal(
            policy,
            &path.segments[1..],
            path.span,
            is_glob,
            ctx,
            diagnostics,
        );
    } else if (is_use || path.leading_colon || path.segments.len() >= 2)
        && policy.forbidden_external.contains(&first)
    {
        report_forbidden_external(policy, ctx, first, path.span, diagnostics);
    }
}

fn check_internal(
    policy: &LayerPolicy,
    rel: &[String],
    span: Span,
    is_glob: bool,
    ctx: &FileContext<'_>,
    diagnostics: &mut Diagnostics<'_>,
) {
    let Some(target_top) = rel.first().map(String::as_str) else {
        diagnostics.report(
            span,
            format_args!(
                "layer violation in `{}` ({}): cannot import crate root directly",
                source_label(ctx),
                policy.layer,
            ),
        );
        return;
    };
    // Crate-root re-exports are reported with a more specific diagnostic by `imports.rs`.
    if ctx.root_reexports.contains(target_top) {
        return;
    }

    if !policy.allowed_internal.iter().any(|rule| rule.matches(rel)) {
        let target = format_forbidden_target(policy, target_top, rel.get(1).map(String::as_str));
        diagnostics.report(
            span,
            format_args!(
                "layer violation in `{}` ({}): `{target}` is not an allowed dependency of `{}` (allowed: {})",
                source_label(ctx),
                policy.layer,
                policy.module,
                format_allowed_internal(policy.allowed_internal),
            ),
        );
        return;
    }

    if target_top == policy.module {
        check_internal_order(
            policy,
            rel.get(1).map(String::as_str),
            span,
            is_glob,
            ctx,
            diagnostics,
        );
    }
}

fn format_forbidden_target(
    policy: &LayerPolicy,
    target_top: &str,
    target_sub: Option<&str>,
) -> String {
    let has_submodule_rule = policy
        .allowed_internal
        .iter()
        .any(|rule| matches!(rule, Submodule(m, _) if *m == target_top));
    if let Some(sub) = target_sub.filter(|_| has_submodule_rule) {
        return format!("crate::{target_top}::{sub}");
    }

    format!("crate::{target_top}")
}

fn check_internal_order(
    policy: &LayerPolicy,
    target_sub: Option<&str>,
    span: Span,
    is_glob: bool,
    ctx: &FileContext<'_>,
    diagnostics: &mut Diagnostics<'_>,
) {
    let Some(src_sub) = ctx.module_path.get(1).map(String::as_str) else {
        return;
    };
    let Library(order) = policy.kind else {
        return;
    };
    match (order, target_sub) {
        (Unrestricted(_), _) => {}
        (Independent(_) | Ordered(_), None) => {
            if is_glob {
                diagnostics.report(
                    span,
                    format_args!(
                        "layer violation in `{}` ({}): cannot glob-import parent module `crate::{}::*` across constrained submodules",
                        source_label(ctx),
                        policy.layer,
                        policy.module,
                    ),
                );
            }
        }
        (Independent(leaves), Some(dst_sub)) => {
            if leaves.contains(&src_sub) && dst_sub != src_sub {
                diagnostics.report(
                    span,
                    format_args!(
                        "layer violation in `{}` ({}): independent leaf may not depend on sibling `crate::{}::{dst_sub}`",
                        source_label(ctx),
                        policy.layer,
                        policy.module,
                    ),
                );
            }
        }
        (Ordered(order), Some(dst_sub)) => {
            let Some(src_idx) = order.iter().position(|&name| name == src_sub) else {
                return;
            };
            match order.iter().position(|&name| name == dst_sub) {
                Some(dst_idx) if dst_idx <= src_idx => {}
                Some(_) => diagnostics.report(
                    span,
                    format_args!(
                        "layer violation in `{}` ({}): reverse internal dependency on `crate::{}::{dst_sub}` (allowed order: {})",
                        source_label(ctx),
                        policy.layer,
                        policy.module,
                        order.join(" -> "),
                    ),
                ),
                None => diagnostics.report(
                    span,
                    format_args!(
                        "layer violation in `{}` ({}): target `crate::{}::{dst_sub}` is not a registered submodule in `{}` (allowed order: {})",
                        source_label(ctx),
                        policy.layer,
                        policy.module,
                        policy.module,
                        order.join(" -> "),
                    ),
                ),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::path::PathBuf;

    use crate::lint::CrateScan;
    use crate::lint::RULES;
    use crate::lint::SourceScope;
    use crate::lint::layers::LayerBoundaries;

    fn scan_unfold(scope: SourceScope, module_path: &[&str], source: &str) -> Vec<String> {
        let mut errors = Vec::new();
        let mut scan = CrateScan::new("unfold-core", Path::new("src"), &mut errors);
        if module_path.first() != Some(&"parity") {
            scan.collect_source(
                "src/parity.rs".into(),
                SourceScope::Production,
                vec!["parity".into()],
                "mod screen;",
            );
        }
        let rel = if module_path.is_empty() {
            PathBuf::from("crates/unfold-core/src/lib.rs")
        } else {
            PathBuf::from(format!(
                "crates/unfold-core/src/{}.rs",
                module_path.join("/")
            ))
        };
        let path: Vec<String> = module_path.iter().map(|s| (*s).to_owned()).collect();
        scan.collect_source(rel, scope, path, source);
        scan.run(&[&LayerBoundaries]);
        errors
    }

    #[test]
    fn workspace_rules_enforce_layers_only_in_unfold_core() {
        for name in ["unfold-core", "xtask", "bindings"] {
            let mut errors = Vec::new();
            let mut scan = CrateScan::new(name, Path::new("src"), &mut errors);
            scan.collect_source(
                PathBuf::from("src/ir/input.rs"),
                SourceScope::Production,
                vec!["ir".into(), "input".into()],
                "use std::sync::OnceLock;",
            );
            scan.run(RULES);
            assert_eq!(
                errors.len(),
                usize::from(name == "unfold-core"),
                "{name}: {errors:?}"
            );
        }
    }

    #[test]
    fn valid_downward_edges_and_test_exemptions_pass() {
        let ir_carry = r#"
use crate::ir::chain::PreparedChain;
use crate::ir::contract::ContractSpec;
use crate::ir::prices::RawPrice;
use crate::support::error::Result;
use crate::support::numerics::interp_clamped;

#[cfg(test)]
mod tests {
    use clarabel::solver::DefaultSolver;

    use crate::engine::unfold;
    use crate::pricing::surface::Surface;
    use crate::support::parallel::map_indices;

    #[test]
    fn test_code_is_exempt() {
        let _ = (
            crate::pricing::black::black_price,
            ::clarabel::algebra::CscMatrix,
        );
    }
}
"#;
        assert!(scan_unfold(SourceScope::Production, &["ir", "carry"], ir_carry).is_empty());

        let calibrate_qp = r#"
use clarabel::algebra::CscMatrix;
use clarabel::solver::DefaultSolver;

use crate::pricing::surface::Surface;
use crate::prepare::Contrast;
use crate::pricing::american::ExerciseTree;
use crate::support::parallel::map_indices;
"#;
        assert!(
            scan_unfold(SourceScope::Production, &["calibrate", "qp"], calibrate_qp).is_empty()
        );

        let parity_qp = r#"
use clarabel::solver::DefaultSolver;

use crate::ir::carry::CarryCurve;
use crate::prepare::Contrast;
use crate::pricing::black::black_price;
use crate::support::error::Result;
"#;
        assert!(scan_unfold(SourceScope::Production, &["parity", "qp"], parity_qp).is_empty());

        let pricing_calendar = r#"
use crate::pricing::surface::Surface;
use crate::pricing::american::ExerciseTree;
use crate::pricing::black::black_price;
use crate::support::error::Result;
"#;
        assert!(
            scan_unfold(
                SourceScope::Production,
                &["pricing", "calendar"],
                pricing_calendar
            )
            .is_empty()
        );

        let lib_root = r#"
pub mod config {
    pub use crate::calibrate::SplineConfig;
    pub use crate::parity::CarryConfig;
    pub use crate::pricing::american::AmericanConfig;
}
"#;
        assert!(scan_unfold(SourceScope::Production, &[], lib_root).is_empty());
    }

    #[test]
    fn upward_edges_across_layers_are_rejected() {
        for (module_path, source, expected_target) in [
            (
                &["ir", "spline"][..],
                "use crate::pricing::black::black_price;",
                "crate::pricing",
            ),
            (
                &["pricing", "american"][..],
                "use crate::calibrate::SplineConfig;",
                "crate::calibrate",
            ),
            (
                &["query", "audit"][..],
                "use crate::engine::FitConfig;",
                "crate::engine",
            ),
            (
                &["support", "error"][..],
                "use crate::ir::prices::RawPrice;",
                "crate::ir",
            ),
        ] {
            let errors = scan_unfold(SourceScope::Production, module_path, source);
            assert_eq!(errors.len(), 1, "{module_path:?}: {errors:?}");
            assert!(
                errors[0].contains(expected_target),
                "{module_path:?}: {errors:?}"
            );
        }
    }

    #[test]
    fn ir_forbids_support_parallel_and_reverse_internal_edges() {
        let parallel_err = scan_unfold(
            SourceScope::Production,
            &["ir", "carry"],
            "use crate::support::parallel::map_indices;\nuse crate::support::*;\nfn f() { crate::support::parallel::map_slice(&[], |x| *x); }",
        );
        assert_eq!(parallel_err.len(), 3, "{parallel_err:?}");
        assert!(
            parallel_err.iter().all(|e| e.contains("crate::support")),
            "{parallel_err:?}"
        );

        let reverse_err = scan_unfold(
            SourceScope::Production,
            &["ir", "carry"],
            "use crate::ir::spline::CallSpline;\nuse crate::ir::*;",
        );
        assert_eq!(reverse_err.len(), 2, "{reverse_err:?}");
        assert!(
            reverse_err[0].contains("reverse internal dependency on `crate::ir::spline`"),
            "{reverse_err:?}"
        );
        assert!(
            reverse_err[1].contains("cannot glob-import parent module `crate::ir::*`"),
            "{reverse_err:?}"
        );

        let forward_ok = scan_unfold(
            SourceScope::Production,
            &["ir", "spline"],
            "use crate::ir::carry::CarryCurve;\nuse crate::support::error::Result;\nuse crate::support::numerics::norm_cdf;",
        );
        assert!(forward_ok.is_empty(), "{forward_ok:?}");
    }

    #[test]
    fn support_leaves_and_pricing_dag_forbid_invalid_intra_module_edges() {
        let support_cross = scan_unfold(
            SourceScope::Production,
            &["support", "error"],
            "use crate::support::numerics::norm_cdf;",
        );
        assert_eq!(support_cross.len(), 1, "{support_cross:?}");
        assert!(
            support_cross[0]
                .contains("independent leaf may not depend on sibling `crate::support::numerics`"),
            "{support_cross:?}"
        );

        let pricing_reverse = scan_unfold(
            SourceScope::Production,
            &["pricing", "black"],
            "use crate::pricing::american::ExerciseTree;",
        );
        assert_eq!(pricing_reverse.len(), 1, "{pricing_reverse:?}");
        assert!(
            pricing_reverse[0]
                .contains("reverse internal dependency on `crate::pricing::american`"),
            "{pricing_reverse:?}"
        );
    }

    #[test]
    fn ordered_layers_only_allow_dependencies_on_current_or_earlier_modules() {
        for (layer, modules) in [
            (
                "ir",
                &["prices", "contract", "input", "chain", "carry", "spline"][..],
            ),
            ("pricing", &["black", "surface", "american", "calendar"][..]),
        ] {
            for (i, src) in modules.iter().enumerate() {
                for (j, dst) in modules.iter().enumerate() {
                    let source = format!("use crate::{layer}::{dst}::Item;");
                    let errors = scan_unfold(SourceScope::Production, &[layer, src], &source);
                    if j <= i {
                        assert!(errors.is_empty(), "{src} imports {dst}: {errors:?}");
                    } else {
                        assert!(
                            matches!(&errors[..], [e] if e.contains("reverse internal dependency")),
                            "{src} imports {dst}: {errors:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn ir_rejects_cache_imports_and_paths_including_macro_tokens() {
        for source in [
            "use std::sync::OnceLock;",
            "use ::std::sync::{Arc, OnceLock as Cache};",
            "type Cache = std::sync::OnceLock<u8>;",
            "struct Data { cache: OnceLock<u8> }",
            "fn f() { let _ = OnceLock::new(); }",
            "make!(std::sync::OnceLock::new());",
            "make!(nested!(OnceLock<u8>));",
            "macro_rules! cache { ($sync:ident) => { $sync::OnceLock::new() } }",
            "make!(use std::sync::{r#OnceLock as Cache};);",
        ] {
            let errors = scan_unfold(
                SourceScope::Production,
                &["ir", "chain", "delivery"],
                source,
            );
            assert!(
                matches!(&errors[..], [e] if e.contains("`OnceLock` is forbidden")),
                "{source}: {errors:?}"
            );
            let allowed = scan_unfold(SourceScope::Production, &["pricing", "surface"], source);
            assert!(allowed.is_empty(), "{source}: {allowed:?}");
        }
    }

    #[test]
    fn ir_cache_check_skips_tests_and_literals() {
        let source = r#"
            #[cfg(test)]
            mod tests { use std::sync::OnceLock; }
            fn describe() { explain!("OnceLock"); }
        "#;
        assert!(scan_unfold(SourceScope::Production, &["ir", "input"], source).is_empty());
        assert!(
            scan_unfold(
                SourceScope::Test,
                &["ir", "spline"],
                "use std::sync::OnceLock;"
            )
            .is_empty()
        );
    }

    #[test]
    fn horizontal_l3b_edges_and_inline_path_bypasses_are_rejected() {
        for (module_path, source, expected_target) in [
            (
                &["calibrate", "european"][..],
                "use crate::parity::estimate;",
                "crate::parity",
            ),
            (
                &["parity", "joint"][..],
                "use crate::calibrate::SplineConfig;",
                "crate::calibrate",
            ),
            (
                &["query", "expiry"][..],
                "use crate::prepare::Contrast;",
                "crate::prepare",
            ),
            (
                &["snapshot", "codec"][..],
                "use crate::query::audit::AuditReport;",
                "crate::query",
            ),
            (
                &["calibrate", "european"][..],
                "fn bypass() { let _ = crate::parity::estimate(x); }",
                "crate::parity",
            ),
            (
                &["calibrate", "european"][..],
                "fn macro_bypass() { let _ = vec![crate::parity::estimate(x)]; }",
                "crate::parity",
            ),
        ] {
            let errors = scan_unfold(SourceScope::Production, module_path, source);
            assert_eq!(errors.len(), 1, "{module_path:?}: {errors:?}");
            assert!(
                errors[0].contains(expected_target),
                "{module_path:?}: {errors:?}"
            );
        }
    }

    #[test]
    fn clarabel_is_rejected_outside_parity_and_calibrate() {
        let source = r#"
extern crate clarabel;
use clarabel as cl;
use clarabel::solver::DefaultSolver;
use ::clarabel::algebra::CscMatrix;

fn inline_uses() {
    let _ = clarabel::solver::DefaultSettings::default();
    let _ = ::clarabel::algebra::CscMatrix::zeros((1, 1));
    let _ = vec![::clarabel::solver::DefaultSolver];
}
"#;
        for module_path in [
            &["support", "numerics"][..],
            &["ir", "spline"][..],
            &["pricing", "american"][..],
            &["prepare", "quotes"][..],
            &["query", "expiry"][..],
            &["snapshot", "codec"][..],
            &["engine", "pipeline"][..],
        ] {
            let errors = scan_unfold(SourceScope::Production, module_path, source);
            assert_eq!(errors.len(), 7, "{module_path:?}: {errors:?}");
            assert!(
                errors
                    .iter()
                    .all(|e| e.contains("external crate `clarabel` is forbidden")),
                "{module_path:?}: {errors:?}"
            );
        }
    }

    #[test]
    fn unknown_top_level_module_and_submodule_fail_loudly() {
        let unknown_top = scan_unfold(SourceScope::Production, &["mystery"], "pub fn f() {}");
        assert_eq!(unknown_top.len(), 1, "{unknown_top:?}");
        assert!(
            unknown_top[0].contains("unregistered top-level module `mystery`"),
            "{unknown_top:?}"
        );

        let unknown_sub = scan_unfold(SourceScope::Production, &["ir", "mystery"], "");
        assert_eq!(unknown_sub.len(), 1, "{unknown_sub:?}");
        assert!(
            unknown_sub[0].contains("unregistered submodule `ir::mystery`"),
            "{unknown_sub:?}"
        );
    }

    fn accepts(module: &[&str], source: &str) {
        let errors = scan_unfold(SourceScope::Production, module, source);
        assert!(errors.is_empty(), "{module:?}: {source}: {errors:?}");
    }

    fn rejects(module: &[&str], source: &str, message: &str) {
        let errors = scan_unfold(SourceScope::Production, module, source);
        assert!(
            errors.iter().any(|e| e.contains(message)),
            "{module:?}: {source}: expected {message:?}, got {errors:?}"
        );
    }

    #[test]
    fn root_allows_only_registered_modules_public_exports_and_config() {
        accepts(
            &[],
            "mod parity; pub use crate::engine::Fit; pub mod config { pub use crate::parity::CarryConfig; }",
        );
        for source in [
            "mod hack { fn run() {} }",
            "mod extra;",
            "pub mod engine;",
            "pub(crate) mod parity;",
            "mod parity {}",
            "pub mod config;",
            "pub mod config {} pub mod config {}",
            "use crate::engine::Fit;",
            "pub(crate) use crate::engine::Fit;",
            "fn run() {}",
            "struct Data;",
            "impl Data {}",
            "macro_rules! make { () => {} }",
            "#[cfg(test)] const VALUE: usize = 0;",
        ] {
            rejects(&[], source, "`lib.rs` permits only");
        }
        for child in [
            "fn run() {}",
            "struct Data;",
            "mod hack;",
            "use std::fmt;",
            "#[cfg(test)] mod tests {}",
        ] {
            rejects(
                &[],
                &format!("pub mod config {{ {child} }}"),
                "config permits only",
            );
        }
    }

    #[test]
    fn root_and_inline_config_cannot_reach_into_facades() {
        for source in [
            "pub use crate::parity::screen::Foo;",
            "pub mod config { pub use crate::parity::{CarryConfig, screen::Foo as Bar}; }",
            "mod parity { pub use crate::parity::screen::Foo; }",
        ] {
            rejects(
                &[],
                source,
                "cannot reach into private submodule `crate::parity::screen`",
            );
        }
        rejects(
            &[],
            "pub use crate::parity::*;",
            "must re-export a named item",
        );
    }

    #[test]
    fn libraries_require_registered_external_crate_visible_modules() {
        for (library, child) in [
            ("ir", "carry"),
            ("pricing", "surface"),
            ("support", "error"),
            ("query", "expiry"),
        ] {
            accepts(&[library], &format!("pub(crate) mod {child};"));
            for source in [
                "fn f() {}".to_owned(),
                "use std::fmt;".to_owned(),
                "#[cfg(test)] struct Hidden;".to_owned(),
                format!("mod {child};"),
                format!("pub mod {child};"),
                format!("pub(crate) mod {child} {{}}"),
            ] {
                rejects(&[library], &source, "library entry");
            }
            rejects(
                &[library],
                "pub(crate) mod extra;",
                "unregistered submodule",
            );
            rejects(
                &[library],
                "#[cfg(test)] pub(crate) mod extra;",
                "unregistered submodule",
            );
        }
        accepts(&["support"], "#[cfg(test)] pub(crate) mod testing;");
        rejects(
            &["support"],
            "pub(crate) mod testing;",
            "unregistered submodule",
        );
        rejects(
            &["query"],
            "#[cfg(test)] pub(crate) mod testing;",
            "unregistered submodule",
        );
        rejects(&["query", "extra"], "", "unregistered submodule");
    }

    #[test]
    fn facades_reject_implementation_items_even_in_test_scope() {
        for facade in ["prepare", "parity", "calibrate", "snapshot", "engine"] {
            for source in [
                "fn run() {}",
                "struct Data;",
                "const N: u8 = 0;",
                "trait Extra {}",
                "impl Data {}",
                "extern crate other;",
                "macro_rules! make { () => {} }",
                "#[cfg(test)] mod tests { fn hidden() {} }",
                "#[cfg(test)] mod tests;",
                "#![cfg(test)] fn hidden() {}",
            ] {
                rejects(&[facade], source, "facade entry");
            }
        }
    }

    #[test]
    fn facade_visibility_is_exact_for_modules_and_exports() {
        accepts(
            &["parity"],
            "mod screen; pub use crate::parity::screen::{Foo, Bar as Baz}; pub(crate) use crate::parity::screen::screen_american;",
        );
        for source in [
            "pub mod screen;",
            "pub(crate) mod screen;",
            "pub(in crate::engine) mod screen;",
            "mod screen {}",
            "use crate::parity::screen::Foo;",
            "pub(super) use crate::parity::screen::Foo;",
            "pub(in crate) use crate::parity::screen::Foo;",
        ] {
            rejects(&["parity"], source, "facade entry");
        }
    }

    #[test]
    fn facade_exports_must_be_named_and_local_on_every_leaf() {
        for source in [
            "pub(crate) use crate::parity::screen::*;",
            "#[cfg(test)] pub use crate::parity::screen::{Foo, *};",
        ] {
            rejects(&["parity"], source, "glob re-exports");
        }
        for source in [
            "pub(crate) use crate::ir::carry::CarryCurve;",
            "pub use crate::{parity::screen::Foo, ir::carry::CarryCurve};",
            "pub use std::fmt::Debug;",
            "pub use ::foreign::Foo;",
            "pub use crate::parity;",
        ] {
            rejects(&["parity"], source, "must start with `crate::parity::`");
        }
        rejects(
            &["parity"],
            "pub use crate::parity::screen::Foo as _;",
            "must name an item",
        );
    }

    #[test]
    fn facade_exports_cannot_rename_or_group_modules() {
        for source in [
            "pub use crate::parity::screen;",
            "pub(crate) use crate::parity::screen;",
            "pub use crate::parity::screen as Alias;",
            "pub use crate::parity::r#screen::{self as Alias, Foo};",
            "pub use crate::parity::screen::{Foo, self};",
        ] {
            rejects(
                &["parity"],
                &format!("mod screen; {source}"),
                "cannot re-export module",
            );
        }
    }

    #[test]
    fn private_paths_are_rejected_in_imports_expressions_and_macro_tokens() {
        for source in [
            "use crate::parity::screen::screen_american;",
            "use crate::parity::{CarryConfig, r#screen::Foo as Bar};",
            "use crate::parity::screen::*;",
            "fn run() { crate::parity::screen::run(); }",
            "wrap!(nested!(crate::parity::screen::run()));",
            "wrap!(use crate::parity::screen::Foo;);",
            "macro_rules! m { () => { $crate::parity::screen::run() } }",
            "macro m() { crate::parity::screen::run() }",
        ] {
            rejects(
                &["engine", "pipeline"],
                source,
                "cannot reach into private submodule `crate::parity::screen`",
            );
        }
        accepts(
            &["parity", "estimate"],
            "use crate::parity::screen::ExercisePlateau;",
        );
        accepts(
            &["engine", "pipeline"],
            "use crate::parity::screen_american; fn f() { let _ = crate::calibrate::CashPolicy::Allow; }",
        );
    }

    #[test]
    fn exported_function_sharing_a_module_name_does_not_expose_its_contents() {
        let mut errors = Vec::new();
        let mut scan = CrateScan::new("unfold-core", Path::new("src"), &mut errors);
        scan.collect_source(
            "src/parity.rs".into(),
            SourceScope::Production,
            vec!["parity".into()],
            "mod estimate;\n\npub(crate) use crate::parity::estimate::estimate;",
        );
        scan.collect_source(
            "src/engine/pipeline.rs".into(),
            SourceScope::Production,
            vec!["engine".into(), "pipeline".into()],
            "use crate::parity::estimate;\nuse crate::parity::estimate::hidden;",
        );
        scan.run(RULES);
        assert!(
            matches!(&errors[..], [e] if e.contains("private submodule `crate::parity::estimate`")),
            "{errors:?}"
        );
    }

    #[test]
    fn path_attributes_are_forbidden_on_production_modules_at_any_depth() {
        for source in [
            r#"#[path = "other.rs"] mod hack;"#,
            r#"#[cfg_attr(unix, path = "other.rs")] mod hack;"#,
            r#"mod nested { #[path = "other.rs"] mod hack; }"#,
            r#"fn f() { #[path = "other.rs"] mod hack; }"#,
        ] {
            rejects(&["engine", "api"], source, "`#[path]` is forbidden");
        }
        rejects(
            &[],
            r#"#[path = "other.rs"] mod parity;"#,
            "`#[path]` is forbidden",
        );
        accepts(
            &["engine", "api"],
            r#"#[cfg(test)] #[path = "other.rs"] mod hack;"#,
        );
    }

    #[test]
    fn include_is_forbidden_in_production_even_in_macro_templates() {
        for source in [
            r#"include!("hack.rs");"#,
            r#"std::include!("hack.rs");"#,
            r#"core::include!("hack.rs");"#,
            r#"fn f() { ::core::include!("hack.rs"); }"#,
            r#"wrap!(::std::include!("hack.rs"));"#,
            r#"macro_rules! m { () => { include!("hack.rs"); } }"#,
        ] {
            rejects(&["engine", "api"], source, "`include!` is forbidden");
        }
        rejects(&[], r#"include!("hack.rs");"#, "`include!` is forbidden");
        accepts(
            &["engine", "api"],
            r#"#[cfg(test)] include!("test.rs"); const TEXT: &str = include_str!("text");"#,
        );
    }
}
