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

//! Declarative layered DAG and external-crate boundary policy for the workspace libraries.
//!
//! Production dependencies point to the same layer or an allowed earlier layer.
//! The policy table also orders submodules and confines Clarabel to the two solvers.
//! Runtime caches such as `OnceLock` belong outside the intermediate representation.

use std::fmt;
use std::iter;
use std::slice::from_ref;

use proc_macro2::Span;
use proc_macro2::TokenStream;
use syn::File;
use syn::GenericArgument;
use syn::Item;
use syn::ItemImpl;
use syn::ItemMod;
use syn::ItemUse;
use syn::Macro;
use syn::Meta;
use syn::Path;
use syn::PathArguments;
use syn::Token;
use syn::Type;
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
use crate::lint::layers::InternalTarget::RootItem;
use crate::lint::layers::InternalTarget::Submodule;
use crate::lint::layers::ModuleKind::Branch;
use crate::lint::layers::ModuleKind::Facade;
use crate::lint::layers::ModuleKind::Leaf;
use crate::lint::layers::ModuleKind::Library;
use crate::lint::macros::for_each_macro;
use crate::lint::tokens::ScannedItem;
use crate::lint::tokens::normalize_ident;
use crate::lint::tokens::scan_tokens;
use crate::lint::walk::is_test_only;
use crate::lint::walk::item_attrs;
use crate::lint::walk::nominal_path;

pub(super) struct LayerBoundaries;

impl Rule for LayerBoundaries {
    fn applies_to(&self, scope: SourceScope) -> bool {
        scope == SourceScope::Production
    }

    fn check_file(&self, file: &File, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        if !enforces_layers(ctx.crate_name) {
            return;
        }
        if ctx.is_crate_root {
            match ctx.crate_name {
                MATH => check_math_root(&file.items, diagnostics),
                PRICING => check_pricing_root(&file.items, diagnostics),
                _ => check_crate_root(&file.items, diagnostics),
            }
            return;
        }
        let span = file
            .items
            .first()
            .map_or_else(Span::call_site, Spanned::span);
        let Some(top) = ctx.module_path.first().map(String::as_str) else {
            return;
        };
        let Some(policy) = policy_for(ctx.crate_name, top) else {
            diagnostics.report(
                span,
                format_args!(
                    "unregistered top-level module `{top}` in `{}`; add it to the layer table in `xtask/src/lint/layers.rs`", ctx.crate_name
                ),
            );
            return;
        };
        if let Some(sub) = ctx.module_path.get(1) {
            if !is_test_only(&file.attrs) {
                check_registered_submodule(ctx.crate_name, policy, sub, span, diagnostics);
                if top == "ir" && ctx.module_path.len() > 2 {
                    diagnostics.report(span, FLAT_IR_STAGE);
                }
            }
            return;
        }
        // Check the entire entry before the walker skips test-only items.
        for item in &file.items {
            match policy.kind {
                // Modules with definitions are checked by the normal item walker.
                Leaf | Branch(_) => return,
                Library(_) => check_library_item(policy, item, ctx, diagnostics),
                Facade => check_facade_item(policy, item, ctx, diagnostics),
            }
        }
    }

    fn check_impl(
        &self,
        item: &ItemImpl,
        ctx: &FileContext<'_>,
        diagnostics: &mut Diagnostics<'_>,
    ) {
        let Some(policy) = active_policy(ctx) else {
            return;
        };
        let src = policy.module;
        if is_test_only(&item.attrs) {
            return;
        }
        let ty = nominal_path(&item.self_ty);
        if ty.is_some_and(|path| local_path(path, ctx, false)) {
            return;
        }
        let name = ty.and_then(|path| path.segments.last()).map_or_else(
            || "non-nominal type".to_owned(),
            |segment| segment.ident.to_string(),
        );
        let Some((_, trait_path, _)) = &item.trait_ else {
            diagnostics.report(
                item.span(),
                format_args!(
                    "inherent impl for `{name}` must live in its defining top-level module, not `{src}`"
                ),
            );
            return;
        };
        if local_path(trait_path, ctx, true) {
            return;
        }
        let Some(last) = trait_path.segments.last() else {
            return;
        };
        if has_local_input(item, &last.arguments, ctx) {
            return;
        }
        diagnostics.report(
            item.span(),
            format_args!(
                "orphan impl of `{}` for `{name}` in `{src}`: define the trait, self type or a trait argument in this top-level module",
                last.ident
            ),
        );
    }

    fn check_mod(&self, item: &ItemMod, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        if let Some(policy) = active_policy(ctx) {
            if matches!(policy.kind, Leaf) {
                diagnostics.report(
                    item.ident.span(),
                    "leaf modules cannot declare production submodules",
                );
            } else if matches!(policy.kind, Branch(_)) && ctx.module_path.len() == 1 {
                let name = item.ident.to_string();
                check_registered_submodule(
                    ctx.crate_name,
                    policy,
                    normalize_ident(&name),
                    item.ident.span(),
                    diagnostics,
                );
            } else if policy.module == "ir" && ctx.module_path.len() >= 2 {
                diagnostics.report(item.ident.span(), FLAT_IR_STAGE);
            }
        }
        if enforces_layers(ctx.crate_name) {
            for attr in &item.attrs {
                if sets_path(&attr.meta) {
                    diagnostics.report(attr.span(), "`#[path]` is forbidden on production modules");
                }
            }
        }
    }

    fn check_item(&self, item: &Item, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        // syn leaves derive paths in attribute token streams. A fully qualified
        // derive can otherwise introduce a dependency without any import.
        if matches!(ctx.crate_name, MATH | PRICING) {
            for attr in item_attrs(item) {
                let Meta::List(list) = &attr.meta else {
                    continue;
                };
                if list.path.is_ident("derive") || list.path.is_ident("cfg_attr") {
                    self.check_verbatim(&list.tokens, ctx, diagnostics);
                }
            }
        }
        let Item::ExternCrate(ext) = item else {
            return;
        };
        let Some(policy) = dependency_policy(ctx) else {
            return;
        };
        let raw = ext.ident.to_string();
        let name = normalize_ident(&raw);
        if matches!(policy.kind, Leaf | Branch(_)) && !matches!(ext.vis, Visibility::Inherited) {
            check_export_location(ext.vis.span(), ctx, diagnostics);
        }
        if name == "self" {
            diagnostics.report(
                ext.ident.span(),
                "layers must use `crate::` for internal dependencies instead of `extern crate self`",
            );
        }
        if policy.forbidden_external.contains(&name) {
            report_forbidden_external(policy, ctx, name, ext.ident.span(), diagnostics);
        }
    }

    fn check_use(&self, item: &ItemUse, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        if !enforces_layers(ctx.crate_name) {
            return;
        }
        // check_pricing_root validates exports separately from OptionKind's dependencies.
        if ctx.crate_name == PRICING
            && ctx.is_crate_root
            && !ctx.in_block
            && matches!(item.vis, Visibility::Public(_))
        {
            return;
        }
        if !matches!(item.vis, Visibility::Inherited) {
            check_export_location(item.vis.span(), ctx, diagnostics);
        }
        let mut leaves = Vec::new();
        flatten_use_tree(&item.tree, &mut Vec::new(), &mut leaves);
        for leaf in leaves {
            check_path_ref(
                PathRef {
                    leading_colon: item.leading_colon.is_some(),
                    segments: &leaf.segments,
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
        if !enforces_layers(ctx.crate_name) {
            return;
        }
        let leading_colon = path.leading_colon.is_some();
        if ctx.in_visibility {
            return;
        }
        if !ctx.is_crate_root && !leading_colon && path.segments.len() == 1 {
            let ident = &path.segments[0].ident;
            if let Some(policy) = active_policy(ctx) {
                check_ir_name(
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
        if enforces_layers(ctx.crate_name) {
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
        if !enforces_layers(ctx.crate_name) {
            return;
        }
        for_each_macro(tokens, &mut |ident| check_include(ident, diagnostics));
        scan_tokens(tokens, &mut |item| match item {
            ScannedItem::Impl(item) => self.check_impl(item, ctx, diagnostics),
            ScannedItem::Use(item) => self.check_use(item, ctx, diagnostics),
            ScannedItem::UnparsedExport(span) => check_export_location(span, ctx, diagnostics),
            ScannedItem::Ident(ident) => {
                // A standalone `crate` can be a visibility token in `pub(crate)`.
                if ident.name != "crate" {
                    check_path_ref(
                        PathRef {
                            leading_colon: false,
                            segments: from_ref(&ident.name),
                            span: ident.span,
                            kind: PathKind::Inline,
                        },
                        ctx,
                        diagnostics,
                    );
                }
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
                    if let Some(policy) = active_policy(ctx) {
                        for segment in &path.segments[1..] {
                            check_ir_name(policy, &segment.name, segment.span, ctx, diagnostics);
                        }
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

pub(super) fn enforces_layers(crate_name: &str) -> bool {
    !policies(crate_name).is_empty()
}

pub(super) fn is_facade(crate_name: &str, module: &str) -> bool {
    matches!(policy_for(crate_name, module).map(|p| p.kind), Some(Facade))
}

pub(super) fn is_crate_visibility(vis: &Visibility) -> bool {
    matches!(vis, Visibility::Restricted(v) if v.in_token.is_none() && v.path.is_ident("crate"))
}

const FLAT_IR_STAGE: &str = "IR stages must be flat files without production submodules";

const CORE: &str = "unfold-core";
const MATH: &str = "unfold-math";
const PRICING: &str = "unfold-pricing";
const KERNEL_FORBIDDEN: &[&str] = &["serde", "exn", "clarabel", "rayon"];

const MATH_POLICIES: &[LayerPolicy] = &[
    LayerPolicy {
        module: "arithmetic",
        layer: "L0",
        allowed_internal: &[Module("arithmetic")],
        kind: Leaf,
        forbidden_external: KERNEL_FORBIDDEN,
    },
    LayerPolicy {
        module: "gaussian",
        layer: "L0",
        allowed_internal: &[Module("gaussian")],
        kind: Leaf,
        forbidden_external: KERNEL_FORBIDDEN,
    },
    LayerPolicy {
        module: "interp",
        layer: "L0",
        allowed_internal: &[Module("interp")],
        kind: Leaf,
        forbidden_external: KERNEL_FORBIDDEN,
    },
    LayerPolicy {
        module: "stats",
        layer: "L0",
        allowed_internal: &[Module("stats")],
        kind: Leaf,
        forbidden_external: KERNEL_FORBIDDEN,
    },
];

// The root enum is shared by the kernels and cannot depend on any of them.
const PRICING_ROOT: LayerPolicy = LayerPolicy {
    module: "OptionKind",
    layer: "root",
    allowed_internal: &[RootItem("OptionKind")],
    kind: Leaf,
    forbidden_external: KERNEL_FORBIDDEN,
};

const PRICING_POLICIES: &[LayerPolicy] = &[
    LayerPolicy {
        module: "black",
        layer: "L1",
        allowed_internal: &[Module("black"), RootItem("OptionKind")],
        kind: Leaf,
        forbidden_external: KERNEL_FORBIDDEN,
    },
    LayerPolicy {
        module: "american",
        layer: "L2",
        allowed_internal: &[Module("black"), Module("american"), RootItem("OptionKind")],
        kind: Branch(&["grid", "rollback", "tangent"]),
        forbidden_external: KERNEL_FORBIDDEN,
    },
];

const CORE_POLICIES: &[LayerPolicy] = &[
    LayerPolicy {
        module: "support",
        layer: "L0",
        allowed_internal: &[Module("support")],
        kind: Library(Independent(&["error", "parallel", "serialization"])),
        forbidden_external: &["clarabel", "unfold_math"],
    },
    LayerPolicy {
        module: "contract",
        layer: "L1a",
        allowed_internal: &[Submodule("support", "error"), Module("contract")],
        kind: Leaf,
        forbidden_external: &["clarabel", "unfold_math"],
    },
    LayerPolicy {
        module: "ir",
        layer: "L1b",
        allowed_internal: &[Module("contract"), Module("ir")],
        kind: Library(Ordered(&["chain", "carry", "spline", "surface"])),
        forbidden_external: &["clarabel", "exn", "unfold_math"],
    },
    LayerPolicy {
        module: "pricing",
        layer: "L2",
        allowed_internal: &[
            Module("support"),
            Module("contract"),
            Module("ir"),
            Module("pricing"),
        ],
        kind: Library(Ordered(&[
            "black", "carry", "shape", "clock", "american", "pricer", "calendar",
        ])),
        forbidden_external: &["clarabel"],
    },
    LayerPolicy {
        module: "book",
        layer: "L3a",
        allowed_internal: &[
            Module("support"),
            Module("contract"),
            Module("ir"),
            Module("pricing"),
            Module("book"),
        ],
        kind: Facade,
        forbidden_external: &["clarabel"],
    },
    LayerPolicy {
        module: "parity",
        layer: "L3b",
        allowed_internal: &[
            Module("support"),
            Module("contract"),
            Module("ir"),
            Module("pricing"),
            Module("book"),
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
            Module("contract"),
            Module("ir"),
            Module("pricing"),
            Module("book"),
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
            Module("contract"),
            Module("ir"),
            Module("pricing"),
            Module("query"),
        ],
        kind: Library(Unrestricted(&["audit", "cache", "carry", "expiry"])),
        forbidden_external: &["clarabel"],
    },
    LayerPolicy {
        module: "snapshot",
        layer: "L3b",
        allowed_internal: &[
            Module("support"),
            Module("contract"),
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
            Module("contract"),
            Module("ir"),
            Module("pricing"),
            Module("book"),
            Module("parity"),
            Module("calibrate"),
            Module("query"),
            Module("snapshot"),
            Module("engine"),
        ],
        kind: Facade,
        forbidden_external: &["clarabel"],
    },
    LayerPolicy {
        module: "api",
        layer: "L5",
        allowed_internal: &[
            Module("support"),
            Module("contract"),
            Module("ir"),
            Module("pricing"),
            Module("book"),
            Module("parity"),
            Module("calibrate"),
            Module("query"),
            Module("snapshot"),
            Module("engine"),
            Module("api"),
        ],
        kind: Library(Ordered(&["carry", "expiry", "surface", "engine"])),
        forbidden_external: &["clarabel"],
    },
];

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
    RootItem(&'static str),
    Module(&'static str),
    Submodule(&'static str, &'static str),
}

impl InternalTarget {
    fn matches(self, rel: &[String]) -> bool {
        match self {
            Self::RootItem(name) | Self::Module(name) => {
                rel.first().map(String::as_str) == Some(name)
            }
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
            Self::RootItem(name) => write!(f, "crate::{name}"),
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
    Leaf,
    // An implementation module with shared parent items and ordered children.
    Branch(&'static [&'static str]),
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

// For a foreign trait, inspect Self first, then each type argument in order.
// An uncovered parameter before the first local input makes the impl orphaned.
fn has_local_input(item: &ItemImpl, args: &PathArguments, ctx: &FileContext<'_>) -> bool {
    let args = match args {
        PathArguments::AngleBracketed(args) => Some(&args.args),
        _ => None,
    };
    let types = args.into_iter().flatten().filter_map(|arg| match arg {
        GenericArgument::Type(ty) => Some(ty),
        _ => None,
    });
    let inputs = iter::once(item.self_ty.as_ref()).chain(types);
    for path in inputs.filter_map(trait_input_path) {
        if item.generics.type_params().any(|p| path.is_ident(&p.ident)) {
            return false;
        }
        if local_path(path, ctx, false) {
            return true;
        }
    }
    false
}

// Box, like a reference, is fundamental for trait coherence.
fn trait_input_path(ty: &Type) -> Option<&Path> {
    let path = nominal_path(ty)?;
    let last = path.segments.last()?;
    let boxed = last.ident == "Box"
        && (path.segments.len() == 1
            || (path.segments.len() == 3
                && path.segments[1].ident == "boxed"
                && (path.segments[0].ident == "std" || path.segments[0].ident == "alloc")));
    let (true, PathArguments::AngleBracketed(args)) = (boxed, &last.arguments) else {
        return Some(path);
    };
    match args.args.first() {
        Some(GenericArgument::Type(inner)) => trait_input_path(inner),
        _ => Some(path),
    }
}

fn local_path(path: &Path, ctx: &FileContext<'_>, is_trait: bool) -> bool {
    let src = &ctx.module_path[0];
    let defs = ctx.definitions.get(src);
    let (Some(defs), Some(last)) = (defs, path.segments.last()) else {
        return false;
    };
    if path.leading_colon.is_some() {
        return false;
    }
    if path.segments.len() > 1
        && !(path.segments[0].ident == "crate" && path.segments[1].ident == src.as_str())
    {
        return false;
    }
    let names = if is_trait { &defs.traits } else { &defs.types };
    let name = normalize_ident(&last.ident.to_string()).to_owned();
    let key = if path.segments.len() == 1 {
        let mut key = ctx.module_path.to_vec();
        key.push(name.clone());
        key
    } else {
        path.segments
            .iter()
            .skip(1)
            .map(|part| normalize_ident(&part.ident.to_string()).to_owned())
            .collect()
    };
    match defs.bindings.get(&key) {
        Some(Some(original)) => names.contains(original),
        Some(None) => false,
        None => names.contains(&name),
    }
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

fn check_export_location(span: Span, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
    if !ctx.is_crate_root && !matches!(ctx.module_path, [top] if is_facade(ctx.crate_name, top)) {
        diagnostics.report(
            span,
            "re-exports are only allowed in lib.rs and facade entries",
        );
    }
}

fn is_public_use(item: &Item) -> bool {
    matches!(item, Item::Use(u) if matches!(u.vis, Visibility::Public(_)))
}

fn is_named_leaf_export(crate_name: &str, export: &ItemUse) -> bool {
    if !matches!(export.vis, Visibility::Public(_)) || export.leading_colon.is_some() {
        return false;
    }
    let mut leaves = Vec::new();
    flatten_use_tree(&export.tree, &mut Vec::new(), &mut leaves);
    !leaves.is_empty()
        && leaves.iter().all(|leaf| {
            let [root, module, _] = &leaf.segments[..] else {
                return false;
            };
            !leaf.is_glob
                && !leaf.is_anonymous
                && root == "crate"
                && policy_for(crate_name, module).is_some_and(|p| matches!(p.kind, Leaf))
        })
}

fn check_math_root(items: &[Item], diagnostics: &mut Diagnostics<'_>) {
    for item in items {
        let registered = match item {
            Item::Mod(module) => {
                let raw = module.ident.to_string();
                module.content.is_none()
                    && matches!(module.vis, Visibility::Inherited)
                    && policy_for(MATH, normalize_ident(&raw)).is_some()
            }
            Item::Use(export) => is_named_leaf_export(MATH, export),
            _ => false,
        };
        if !registered {
            diagnostics.report(
                item.span(),
                "`lib.rs` permits only registered private external modules and named public re-exports from those modules",
            );
        }
    }
}

fn check_pricing_root(items: &[Item], diagnostics: &mut Diagnostics<'_>) {
    for item in items {
        let registered = match item {
            Item::Mod(module) => {
                let raw = module.ident.to_string();
                let kind = policy_for(PRICING, normalize_ident(&raw)).map(|p| p.kind);
                module.content.is_none()
                    && matches!(
                        (&module.vis, kind),
                        (Visibility::Inherited, Some(Leaf))
                            | (Visibility::Public(_), Some(Branch(_)))
                    )
            }
            Item::Use(export) => is_named_leaf_export(PRICING, export),
            Item::Enum(kind) => {
                kind.ident == "OptionKind" && matches!(kind.vis, Visibility::Public(_))
            }
            Item::Impl(block) => {
                block.trait_.is_none()
                    && nominal_path(&block.self_ty).is_some_and(|path| path.is_ident("OptionKind"))
            }
            _ => false,
        };
        if !registered {
            diagnostics.report(
                item.span(),
                "`lib.rs` permits only `mod black;`, named public re-exports from `crate::black`, `pub mod american;`, the `OptionKind` enum and its inherent impl",
            );
        }
    }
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
                (Visibility::Inherited, None) if policy_for(CORE, name).is_some() => continue,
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

fn check_library_item(
    policy: &LayerPolicy,
    item: &Item,
    ctx: &FileContext<'_>,
    diagnostics: &mut Diagnostics<'_>,
) {
    match item {
        Item::Mod(module) if module.content.is_none() && is_crate_visibility(&module.vis) => {
            let raw = module.ident.to_string();
            let name = normalize_ident(&raw);
            if policy.module == "support" && name == "testing" && is_test_only(&module.attrs) {
                return;
            }
            check_registered_submodule(
                ctx.crate_name,
                policy,
                name,
                module.ident.span(),
                diagnostics,
            );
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
            if is_test_only(&export.attrs) {
                diagnostics.report(export.span(), format_args!(
                    "facade `{facade}` cannot contain test-only re-exports"
                ));
            }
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
    let segments = leaf.segments;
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
    } else if !ctx.crate_modules.contains(&segments[1..segments.len() - 1])
        || ctx.visibility.is_type(&segments[1..]) == Some(false)
    {
        diagnostics.report(
            leaf.span,
            format_args!(
                "facade `{facade}` may only re-export types, not `{}`; attach operations to a domain type instead",
                segments.join("::")
            ),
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
        || !is_facade(ctx.crate_name, facade)
    {
        return;
    }

    let glob = matches!(path.kind, PathKind::Use { is_glob: true });
    if rel.len() >= 2 && ctx.crate_modules.contains(&rel[..2]) {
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
    if ctx.is_crate_root {
        return None;
    }
    policy_for(ctx.crate_name, ctx.module_path.first()?)
}

fn dependency_policy(ctx: &FileContext<'_>) -> Option<&'static LayerPolicy> {
    if ctx.is_crate_root && ctx.crate_name == PRICING {
        Some(&PRICING_ROOT)
    } else {
        active_policy(ctx)
    }
}

fn policies(crate_name: &str) -> &'static [LayerPolicy] {
    match crate_name {
        CORE => CORE_POLICIES,
        MATH => MATH_POLICIES,
        PRICING => PRICING_POLICIES,
        _ => &[],
    }
}

fn policy_for(crate_name: &str, module: &str) -> Option<&'static LayerPolicy> {
    policies(crate_name)
        .iter()
        .find(|policy| policy.module == module)
}

fn source_label(ctx: &FileContext<'_>) -> String {
    if ctx.is_crate_root {
        ctx.crate_name.to_owned()
    } else {
        ctx.module_path.join("::")
    }
}

fn format_allowed_internal(allowed: &[InternalTarget]) -> String {
    allowed
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

fn check_registered_submodule(
    crate_name: &str,
    policy: &LayerPolicy,
    sub: &str,
    span: Span,
    diagnostics: &mut Diagnostics<'_>,
) {
    let declared: &[&str] = match policy.kind {
        Facade => return,
        Leaf => &[],
        Branch(subs) | Library(Independent(subs) | Ordered(subs) | Unrestricted(subs)) => subs,
    };
    if !declared.contains(&sub) {
        diagnostics.report(
            span,
            format_args!(
                "unregistered submodule `{}::{sub}` in `{crate_name}` ({}); add it to `{}`'s submodule policy in `xtask/src/lint/layers.rs`",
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

fn check_ir_name(
    policy: &LayerPolicy,
    name: &str,
    span: Span,
    ctx: &FileContext<'_>,
    diagnostics: &mut Diagnostics<'_>,
) {
    if policy.module == "ir"
        && (matches!(
            name,
            "OnceLock"
                | "LazyLock"
                | "RefCell"
                | "Cell"
                | "OnceCell"
                | "LazyCell"
                | "UnsafeCell"
                | "Mutex"
                | "RwLock"
                | "Arc"
        ) || name.starts_with("Atomic"))
    {
        diagnostics.report(
            span,
            format_args!(
                "layer violation in `{}` ({}): `{name}` is forbidden in `ir`",
                source_label(ctx),
                policy.layer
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

    let Some(policy) = dependency_policy(ctx) else {
        return;
    };
    if let ("ir", "std" | "core", Some(module @ ("cell" | "sync"))) = (
        policy.module,
        first,
        path.segments.get(1).map(String::as_str),
    ) {
        diagnostics.report(
            path.span,
            format_args!(
                "layer violation in `{}` ({}): `{first}::{module}` is forbidden in `ir`",
                source_label(ctx),
                policy.layer
            ),
        );
        return;
    }
    for segment in path.segments {
        check_ir_name(policy, segment, path.span, ctx, diagnostics);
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
    } else if ctx.is_crate_root && !path.leading_colon && ctx.root_reexports.contains(first) {
        // Root exports are also in scope without a `crate::` prefix inside OptionKind.
        check_internal(policy, path.segments, path.span, is_glob, ctx, diagnostics);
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
    if !ctx.is_crate_root && ctx.root_reexports.contains(target_top) {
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
        check_internal_order(policy, rel, span, is_glob, ctx, diagnostics);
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
    rel: &[String],
    span: Span,
    is_glob: bool,
    ctx: &FileContext<'_>,
    diagnostics: &mut Diagnostics<'_>,
) {
    let parent = policy.module;
    let Some(src_sub) = ctx.module_path.get(1).map(String::as_str) else {
        return;
    };
    let target_sub = rel.get(1).map(String::as_str);
    let order = match policy.kind {
        Library(order) => order,
        // Parent items such as ExerciseTree are shared. Compare immediate
        // children even for deeper paths such as tangent::adjoint.
        Branch(children) if target_sub.is_some_and(|name| !children.contains(&name)) => return,
        Branch(children) => Ordered(children),
        Leaf | Facade => return,
    };
    match (order, target_sub) {
        (Unrestricted(_), _) => {}
        (Independent(_) | Ordered(_), None) => {
            if is_glob {
                diagnostics.report(
                    span,
                    format_args!(
                        "layer violation in `{}` ({}): cannot glob-import parent module `crate::{parent}::*` across constrained submodules",
                        source_label(ctx),
                        policy.layer,
                    ),
                );
            }
        }
        (Independent(leaves), Some(dst_sub)) => {
            if leaves.contains(&src_sub) && dst_sub != src_sub {
                diagnostics.report(
                    span,
                    format_args!(
                        "layer violation in `{}` ({}): independent leaf may not depend on sibling `crate::{parent}::{dst_sub}`",
                        source_label(ctx),
                        policy.layer,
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
                        "layer violation in `{}` ({}): reverse internal dependency on `crate::{parent}::{dst_sub}` (allowed order: {})",
                        source_label(ctx),
                        policy.layer,
                        order.join(" -> "),
                    ),
                ),
                None => diagnostics.report(
                    span,
                    format_args!(
                        "layer violation in `{}` ({}): target `crate::{parent}::{dst_sub}` is not a registered submodule in `{parent}` (allowed order: {})",
                        source_label(ctx),
                        policy.layer,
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
        scan_layer("unfold-core", scope, module_path, source)
    }

    fn scan_pricing(module_path: &[&str], source: &str) -> Vec<String> {
        scan_layer(
            "unfold-pricing",
            SourceScope::Production,
            module_path,
            source,
        )
    }

    fn scan_layer(
        crate_name: &str,
        scope: SourceScope,
        module_path: &[&str],
        source: &str,
    ) -> Vec<String> {
        let mut scan = CrateScan::new(crate_name, Path::new("src"));
        if crate_name == "unfold-core" && module_path.first() != Some(&"parity") {
            scan.collect_source(
                "src/parity.rs".into(),
                SourceScope::Production,
                vec!["parity".into()],
                "mod screen;",
            );
        }
        let rel = if module_path.is_empty() {
            PathBuf::from(format!("crates/{crate_name}/src/lib.rs"))
        } else {
            PathBuf::from(format!(
                "crates/{crate_name}/src/{}.rs",
                module_path.join("/")
            ))
        };
        let path: Vec<String> = module_path.iter().map(|s| (*s).to_owned()).collect();
        scan.collect_source(rel, scope, path, source);
        scan.run(&[&LayerBoundaries], &Default::default())
    }

    #[test]
    fn workspace_rules_enforce_layers_only_in_registered_crates() {
        for name in [
            "unfold-core",
            "unfold-math",
            "unfold-pricing",
            "xtask",
            "bindings",
        ] {
            let mut scan = CrateScan::new(name, Path::new("src"));
            scan.collect_source(
                PathBuf::from("src/ir/chain.rs"),
                SourceScope::Production,
                vec!["ir".into(), "chain".into()],
                "use std::sync::OnceLock;",
            );
            let errors = scan.run(RULES, &Default::default());
            assert_eq!(
                errors.len(),
                usize::from(matches!(
                    name,
                    "unfold-core" | "unfold-math" | "unfold-pricing"
                )),
                "{name}: {errors:?}"
            );
        }
    }

    #[test]
    fn valid_downward_edges_and_test_exemptions_pass() {
        let ir_carry = r#"
use crate::contract::ContractSpec;
use crate::ir::chain::PreparedChain;
use crate::ir::chain::RawPrice;

#[cfg(test)]
mod tests {
    use clarabel::solver::DefaultSolver;

    use crate::engine::unfold;
    use crate::ir::surface::SurfaceRef;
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

        let pricing_carry = r#"
use crate::ir::carry::Carry;
use crate::support::error::Result;
use unfold_math::interp_clamped;
use exn::bail;
"#;
        accepts(&["pricing", "carry"], pricing_carry);

        let calibrate_qp = r#"
use clarabel::algebra::CscMatrix;
use clarabel::solver::DefaultSolver;

use crate::ir::surface::SurfaceRef;
use crate::book::Contrast;
use crate::pricing::american::ExerciseTree;
use crate::support::parallel::map_indices;
"#;
        assert!(
            scan_unfold(SourceScope::Production, &["calibrate", "qp"], calibrate_qp).is_empty()
        );

        let parity_qp = r#"
use clarabel::solver::DefaultSolver;

use crate::ir::carry::Carry;
use crate::book::Contrast;
use crate::pricing::black::black_price;
use crate::support::error::Result;
"#;
        assert!(scan_unfold(SourceScope::Production, &["parity", "qp"], parity_qp).is_empty());

        let pricing_calendar = r#"
use crate::ir::surface::SurfaceRef;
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
    fn contract_depends_only_on_support_errors_and_itself() {
        accepts(&["contract"], "use serde::Serialize;");
        accepts(
            &["contract"],
            "use crate::support::error::Result; use crate::contract::OptionKind::Call; pub enum OptionKind { Call }",
        );
        for source in [
            "use crate::ir::chain::RawPrice;",
            "use crate::support::serialization::serialize_finite;",
            "use crate::support::parallel::map_indices;",
        ] {
            rejects(&["contract"], source, "not an allowed dependency");
        }
        accepts(&["ir", "chain"], "use crate::contract::ContractSpec;");
        rejects(
            &["support", "error"],
            "use crate::contract::ContractSpec;",
            "not an allowed dependency",
        );
    }

    #[test]
    fn all_layers_reject_extern_crate_self() {
        for module in [
            &["contract"][..],
            &["ir", "chain"],
            &["pricing", "black"],
            &["engine", "fit"],
        ] {
            for source in [
                "extern crate self;",
                "extern crate self as local; use local::ir::chain::RawPrice;",
                "fn f() { extern crate self as local; let _: Option<local::ir::chain::RawPrice> = None; }",
            ] {
                rejects(module, source, "must use `crate::`");
            }
            accepts(module, "#[cfg(test)] extern crate self as local;");
        }
    }

    #[test]
    fn leaf_modules_allow_definitions_but_no_production_children_or_reexports() {
        accepts(&[], "mod contract; pub use crate::contract::ContractSpec;");
        accepts(
            &["contract"],
            "pub struct ContractSpec; impl ContractSpec {} #[cfg(test)] mod tests {}",
        );
        for source in ["mod child;", "pub(crate) mod child {}"] {
            rejects(&["contract"], source, "leaf modules cannot declare");
        }
        rejects(&["contract", "child"], "", "unregistered submodule");
        for source in [
            "pub use crate::support::error::Result;",
            "pub(crate) use crate::support::error::Result;",
            "pub extern crate serde;",
            "pub(crate) extern crate serde;",
        ] {
            rejects(&["contract"], source, "re-exports are only allowed");
        }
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
                "use crate::ir::chain::RawPrice;",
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
    fn ir_stages_forbid_nested_production_modules_and_files() {
        accepts(&["ir"], "pub(crate) mod chain;");
        accepts(&["ir", "chain"], "#[cfg(test)] mod tests;");
        accepts(&["ir", "carry"], "#[cfg(test)] mod tests { mod helper {} }");
        for source in ["mod child;", "pub(crate) mod child {}", "mod tests {}"] {
            rejects(&["ir", "chain"], source, "IR stages must be flat");
        }
        rejects(&["ir", "spline", "child"], "", "IR stages must be flat");
        accepts(&["ir", "surface", "child"], "#![cfg(test)]");
        assert!(scan_unfold(SourceScope::Test, &["ir", "chain", "tests"], "mod child;").is_empty());
        accepts(&["pricing", "black"], "mod child;");
        accepts(&["pricing", "black", "child"], "");
    }

    #[test]
    fn ir_rejects_support_and_exn() {
        let module = &["ir", "carry"];
        for source in [
            "use crate::support::error::Result;",
            "use crate::support::serialization::serialize_finite;",
        ] {
            rejects(module, source, "not an allowed dependency");
        }
        for source in ["use exn::bail;", "fn fail() { exn::bail!(err); }"] {
            rejects(module, source, "external crate `exn` is forbidden");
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
            "use crate::ir::carry::Carry;",
        );
        assert!(forward_ok.is_empty(), "{forward_ok:?}");
    }

    #[test]
    fn support_leaves_and_pricing_dag_forbid_invalid_intra_module_edges() {
        let support_cross = scan_unfold(
            SourceScope::Production,
            &["support", "error"],
            "use crate::support::serialization::serialize_finite;",
        );
        assert_eq!(support_cross.len(), 1, "{support_cross:?}");
        assert!(
            support_cross[0].contains(
                "independent leaf may not depend on sibling `crate::support::serialization`"
            ),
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
            ("ir", &["chain", "carry", "spline", "surface"][..]),
            (
                "pricing",
                &[
                    "black", "carry", "shape", "clock", "american", "pricer", "calendar",
                ][..],
            ),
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
    fn core_foundations_cannot_reach_extracted_numerics() {
        for module in [&["support", "error"][..], &["contract"], &["ir", "carry"]] {
            rejects(
                module,
                "use unfold_math::log_ratio;",
                "external crate `unfold_math` is forbidden",
            );
        }
    }

    #[test]
    fn math_leaves_are_independent() {
        let modules = ["arithmetic", "gaussian", "interp", "stats"];
        for src in modules {
            for dst in modules {
                let source = format!("use crate::{dst}::Item;");
                let errors = scan_layer("unfold-math", SourceScope::Production, &[src], &source);
                if src == dst {
                    assert!(errors.is_empty(), "{src} imports {dst}: {errors:?}");
                } else {
                    assert!(
                        matches!(&errors[..], [e] if e.contains("not an allowed dependency")),
                        "{src} imports {dst}: {errors:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn math_root_only_exposes_named_items_from_registered_leaves() {
        let scan = |source| scan_layer("unfold-math", SourceScope::Production, &[], source);
        let errors = scan("mod gaussian; pub use crate::gaussian::norm_pdf;");
        assert!(errors.is_empty(), "{errors:?}");
        for source in [
            "pub mod gaussian;",
            "mod unknown;",
            "pub use crate::stats::*;",
            "pub use serde::Serialize;",
        ] {
            let errors = scan(source);
            assert!(
                matches!(&errors[..], [e] if e.contains("named public re-exports")),
                "{source}: {errors:?}"
            );
        }
    }

    #[test]
    fn pricing_layers_reject_reverse_dependencies() {
        let layers = ["black", "american"];
        for (i, src) in layers.iter().enumerate() {
            for (j, dst) in layers.iter().enumerate() {
                let source = format!("use crate::{dst}::Item;");
                let errors = scan_pricing(&[src], &source);
                if j <= i {
                    assert!(errors.is_empty(), "{src} imports {dst}: {errors:?}");
                } else {
                    assert!(
                        matches!(&errors[..], [e] if e.contains("not an allowed dependency")),
                        "{src} imports {dst}: {errors:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn pricing_root_exposes_named_black_items_and_the_american_module() {
        let errors = scan_pricing(
            &[],
            "mod black; pub mod american; pub use crate::black::BlackTerms; pub use crate::black::black_price;",
        );
        assert!(errors.is_empty(), "{errors:?}");
        for source in [
            "pub mod black;",
            "pub use crate::black::*;",
            "pub use crate::black::black_price as _;",
            "pub use crate::american::ExerciseTree;",
            "mod american;",
            "mod unknown;",
            "pub use unfold_math::norm_cdf;",
        ] {
            let errors = scan_pricing(&[], source);
            assert!(
                matches!(&errors[..], [e] if e.contains("named public re-exports")),
                "{source}: {errors:?}"
            );
        }
    }

    #[test]
    fn pricing_option_kind_is_shared_but_cannot_depend_on_kernels_or_serde() {
        let root =
            "mod black; pub mod american; pub enum OptionKind { Call, Put } impl OptionKind {}";
        let errors = scan_pricing(&[], root);
        assert!(errors.is_empty(), "{errors:?}");
        let errors = scan_pricing(
            &["black"],
            "use crate::OptionKind; struct Price; impl Price {}",
        );
        assert!(errors.is_empty(), "{errors:?}");
        let errors = scan_pricing(
            &[],
            "#[derive(serde::Serialize)] pub enum OptionKind { Call, Put }",
        );
        assert!(
            matches!(&errors[..], [e] if e.contains("external crate `serde`")),
            "{errors:?}"
        );
        for body in [
            "crate::american::run();",
            "use crate::black::black_price;",
            "crate::black::black_price();",
            "crate::black_price();",
            "black_price();",
        ] {
            let source = format!(
                "pub use crate::black::black_price; impl OptionKind {{ fn leak() {{ {body} }} }}"
            );
            let errors = scan_pricing(&[], &source);
            assert!(
                matches!(&errors[..], [e] if e.contains("not an allowed dependency")),
                "{body}: {errors:?}"
            );
        }
    }

    #[test]
    fn pricing_macros_cannot_reach_black_exports_inside_option_kind() {
        let scan = |value: &str| {
            let source = format!(
                "pub use crate::black::MIN_VARIANCE;
                 impl OptionKind {{ fn check(x: f64) {{ debug_assert!({value} > 0.0); }} }}"
            );
            scan_pricing(&[], &source)
        };
        let errors = scan("x");
        assert!(errors.is_empty(), "{errors:?}");
        let errors = scan("MIN_VARIANCE");
        assert!(
            matches!(&errors[..], [e] if e.contains("not an allowed dependency")),
            "{errors:?}"
        );
    }

    #[test]
    fn kernel_crates_reject_heavy_dependencies() {
        for source in [
            "use serde::Serialize;",
            "extern crate exn as errors;",
            "type Solver = ::clarabel::Solver;",
            "run!(rayon::join);",
            "#[derive(serde::Serialize)] struct Data;",
        ] {
            for (crate_name, module) in [
                ("unfold-math", &["arithmetic"][..]),
                ("unfold-math", &["gaussian"]),
                ("unfold-math", &["interp"]),
                ("unfold-math", &["stats"]),
                ("unfold-pricing", &["black"]),
                ("unfold-pricing", &["american", "tangent", "adjoint"]),
            ] {
                let errors = scan_layer(crate_name, SourceScope::Production, module, source);
                assert!(
                    matches!(&errors[..], [e] if e.contains("external crate")),
                    "{source}: {errors:?}"
                );
            }
        }
    }

    #[test]
    fn american_children_can_use_parent_items_and_earlier_stages() {
        for module in [
            &["american", "grid"][..],
            &["american", "rollback"],
            &["american", "tangent"],
            &["american", "tangent", "adjoint"],
        ] {
            let errors = scan_pricing(
                module,
                "use crate::american::ExerciseTree; use crate::black::black_price; use unfold_math::log_ratio;",
            );
            assert!(errors.is_empty(), "{module:?}: {errors:?}");
        }
        let errors = scan_pricing(
            &["american", "rollback"],
            "use crate::american::grid::Lattice;",
        );
        assert!(errors.is_empty(), "{errors:?}");
        for module in [
            &["american", "tangent"][..],
            &["american", "tangent", "adjoint"],
        ] {
            let errors = scan_pricing(
                module,
                "use crate::american::{grid::Lattice, rollback::MAX_VOL, tangent::Jet, tangent::adjoint::Trace};",
            );
            assert!(errors.is_empty(), "{module:?}: {errors:?}");
        }
    }

    #[test]
    fn american_grid_and_rollback_reject_later_stages_including_adjoint() {
        let grid = &["american", "grid"];
        let errors = scan_pricing(grid, "use crate::american::rollback::MAX_VOL;");
        assert!(
            matches!(&errors[..], [e] if e.contains("reverse internal dependency on `crate::american::rollback`")),
            "{errors:?}"
        );
        for module in [grid, &["american", "rollback"]] {
            for source in [
                "use crate::american::tangent::Jet;",
                "use crate::american::tangent::adjoint::Trace;",
                "type T = crate::american::tangent::Jet;",
                "wrap!(crate::american::tangent::adjoint::Trace);",
            ] {
                let errors = scan_pricing(module, source);
                assert!(
                    matches!(&errors[..], [e] if e.contains("reverse internal dependency on `crate::american::tangent`")),
                    "{source}: {errors:?}"
                );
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
            let errors = scan_unfold(SourceScope::Production, &["ir", "chain"], source);
            assert!(
                !errors.is_empty() && errors.iter().all(|e| e.contains("is forbidden in `ir`")),
                "{source}: {errors:?}"
            );
            let allowed = scan_unfold(SourceScope::Production, &["pricing", "american"], source);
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
        assert!(scan_unfold(SourceScope::Production, &["ir", "chain"], source).is_empty());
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
                "use crate::book::Contrast;",
                "crate::book",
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
            &["support", "serialization"][..],
            &["contract"][..],
            &["ir", "spline"][..],
            &["pricing", "american"][..],
            &["book", "quotes"][..],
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
            ("pricing", "american"),
            ("support", "error"),
            ("query", "expiry"),
            ("api", "engine"),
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
        for facade in ["book", "parity", "calibrate", "snapshot", "engine"] {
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
            "mod screen; pub use crate::parity::screen::{Foo, Bar as Baz}; pub(crate) use crate::parity::screen::ScreenedCarry;",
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
            "pub(crate) use crate::ir::carry::Carry;",
            "pub use crate::{parity::screen::Foo, ir::carry::Carry};",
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
    fn same_named_function_cannot_mask_a_facade_submodule() {
        let mut scan = CrateScan::new("unfold-core", Path::new("src"));
        scan.collect_source(
            "src/parity.rs".into(),
            SourceScope::Production,
            vec!["parity".into()],
            "mod estimate;\n\npub(crate) use crate::parity::estimate::estimate;",
        );
        scan.collect_source(
            "src/parity/estimate.rs".into(),
            SourceScope::Production,
            vec!["parity".into(), "estimate".into()],
            "pub(crate) fn estimate() {}",
        );
        scan.collect_source(
            "src/engine/pipeline.rs".into(),
            SourceScope::Production,
            vec!["engine".into(), "pipeline".into()],
            "use crate::parity::estimate;\nuse crate::parity::estimate::hidden;",
        );
        let errors = scan.run(RULES, &Default::default());
        assert!(
            errors
                .iter()
                .any(|e| e.contains("may only re-export types")),
            "{errors:?}"
        );
        assert_eq!(
            errors
                .iter()
                .filter(|e| e.contains("private submodule `crate::parity::estimate`"))
                .count(),
            2,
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

    #[test]
    fn ir_rejects_cell_and_sync_modules_even_behind_groups_and_macros() {
        for source in [
            "use std::cell::RefCell;",
            "use core::{cell::{Cell as Slot}};",
            "type Lock = std::sync::Mutex<u8>;",
            "struct S { cache: std::sync::OnceLock<u8> }",
            "fn read() { let _ = core::sync::atomic::AtomicBool::new(false); }",
            "use std::sync as shared;",
            "use core::cell::*;",
            "make!(nested!(::core::sync::atomic::Ordering::Relaxed));",
            "macro_rules! m { () => { use std::{sync::mpsc, cell::Ref}; } }",
            "make!(RefCell<u8>, RwLock<u8>, Arc<u8>, LazyLock<u8>, AtomicUsize);",
        ] {
            rejects(&["ir", "surface"], source, "is forbidden in `ir`");
            accepts(&["query", "cache"], source);
            accepts(&["api", "surface"], source);
        }
        accepts(
            &["ir", "surface"],
            "use core::ops::Range; use std::iter::once;",
        );
    }

    #[test]
    fn api_assembles_lower_layers_without_creating_reverse_edges() {
        accepts(&[], "mod api; pub use crate::api::surface::Surface;");
        accepts(&["api"], "pub(crate) mod surface;");
        rejects(
            &["api", "expiry"],
            "use crate::api::surface::Surface;",
            "reverse internal dependency",
        );
        accepts(
            &["api", "surface"],
            "use crate::ir::surface::SurfaceRef; use crate::engine::FitConfig;",
        );
        rejects(
            &["engine", "fit"],
            "use crate::api::surface::Surface;",
            "not an allowed dependency",
        );
        rejects(
            &["api", "surface"],
            "use clarabel::solver::DefaultSolver;",
            "is forbidden",
        );
    }

    #[test]
    fn impl_ownership_is_collected_across_files_before_checking() {
        let mut scan = CrateScan::new("unfold-core", Path::new("src"));
        for (module, file, source) in [
            (
                "book",
                "quotes",
                "impl Chain {} impl Local for Remote {} impl Remote {}",
            ),
            ("book", "input", "struct Chain; trait Local {}"),
            ("ir", "chain", "struct Remote; impl Remote {}"),
        ] {
            scan.collect_source(
                format!("src/{module}/{file}.rs").into(),
                SourceScope::Production,
                vec![module.into(), file.into()],
                source,
            );
        }
        let errors = scan.run(&[&LayerBoundaries], &Default::default());
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].contains(
            "inherent impl for `Remote` must live in its defining top-level module, not `book`"
        ));
    }

    #[test]
    fn only_nominal_definitions_confer_inherent_impl_ownership() {
        let module = &["query", "expiry"];
        accepts(
            module,
            "struct A<T>(T); impl<T> A<T> {} enum B {} impl B {} union C { v:u32 } impl C {}",
        );
        accepts(
            module,
            "mod inner { struct S; impl S {} } #[cfg(test)] impl Remote {}",
        );
        for source in [
            "type Alias = Remote; impl Alias {}",
            "type Alias<T> = Remote<T>; impl<T> Alias<T> {}",
            "struct Local; impl Remote<Local> {}",
            "struct Local; impl crate::ir::chain::Local {}",
            "#[cfg(test)] struct Remote; impl Remote {}",
            "fn f() { impl Remote {} }",
        ] {
            rejects(module, source, "inherent impl for");
        }
    }

    #[test]
    fn explicit_bindings_shadow_unrelated_local_names() {
        let module = &["query", "expiry"];
        accepts(
            module,
            "mod inner { pub struct A; } use crate::query::expiry::inner::A as Local; impl Local {}",
        );
        for source in [
            "mod inner { struct A; } type A = Remote; impl A {}",
            "mod inner { struct A; } use crate::ir::chain::A; impl A {}",
            "mod inner { struct A; } use crate::ir::chain::Remote as A; impl A {}",
        ] {
            rejects(module, source, "inherent impl for");
        }
    }

    #[test]
    fn trait_impl_needs_local_trait_self_or_direct_argument() {
        let module = &["api", "surface"];
        accepts(
            module,
            r#"
            struct Local;
            trait Here {}
            impl Here for Remote {}
            impl fmt::Display for Local {}
            impl From<&Local> for Remote {}
            impl<'a> From<&'a mut Local> for Remote {}
            impl Other<Remote, Local> for Foreign {}
        "#,
        );
        for source in [
            "impl fmt::Display for Remote {}",
            "struct Local; impl Display for Remote<Local> {}",
            "struct Local; impl From<Vec<Local>> for Remote {}",
            "type Alias = Remote; impl From<&Alias> for Foreign {}",
            "impl From<&Other> for Remote {}",
        ] {
            rejects(module, source, "orphan impl");
        }
    }

    #[test]
    fn trait_inputs_require_locality_before_an_uncovered_parameter() {
        let module = &["api", "surface"];
        accepts(module, "struct Local; impl Display for Box<Local> {}");
        accepts(
            module,
            "struct Local; impl<T> Other<&Local, T> for Remote {}",
        );
        accepts(
            module,
            "struct Local; impl<T> Other<Vec<T>, Local> for Remote {}",
        );
        for source in [
            "struct Local; impl<T> From<Local> for T {}",
            "struct Local; impl<T> Other<&T, Local> for Remote {}",
            "struct Local; impl<T> Other<Box<T>, Local> for Remote {}",
        ] {
            rejects(module, source, "orphan impl");
        }
    }

    #[test]
    fn macro_templates_check_impl_headers_independently_of_method_bodies() {
        let module = &["query", "expiry"];
        accepts(
            module,
            "struct Local; macro_rules! m { () => { impl Local {} } }",
        );
        accepts(
            module,
            "make!(fn f() -> impl Iterator<Item=u8> { values() });",
        );
        accepts(
            module,
            "macro_rules! m { () => { #[cfg(test)] impl Remote {} } }",
        );
        rejects(
            module,
            "macro_rules! m { ($body:block) => { impl Remote { fn run() $body } } }",
            "inherent impl for `Remote`",
        );
        rejects(
            module,
            "outer!(inner!(impl Display for Remote {}));",
            "orphan impl",
        );
        rejects(
            module,
            "macro_rules! m { () => { impl $crate::ir::chain::Remote {} } }",
            "inherent impl for `Remote`",
        );
    }
}
