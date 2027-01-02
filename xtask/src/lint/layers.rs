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
                if !matches!(item.vis, Visibility::Inherited) {
                    diagnostics.report(item.vis.span(), "branch children must be private");
                }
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
        let children = match active_policy(ctx).map(|policy| policy.kind) {
            Some(Branch(children)) if ctx.module_path.len() == 1 && !ctx.in_block => Some(children),
            _ => None,
        };
        check_use_item(item, children, ctx, diagnostics);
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
            ScannedItem::Use(item) => check_use_item(item, None, ctx, diagnostics),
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

fn check_use_item(
    item: &ItemUse,
    branch_children: Option<&[&str]>,
    ctx: &FileContext<'_>,
    diagnostics: &mut Diagnostics<'_>,
) {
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
    let mut leaves = Vec::new();
    flatten_use_tree(&item.tree, &mut Vec::new(), &mut leaves);
    if !matches!(item.vis, Visibility::Inherited) {
        if let Some(children) = branch_children {
            if !is_named_branch_export(item, &leaves, children, ctx) {
                diagnostics.report(
                    item.vis.span(),
                    "branches permit only named public re-exports from registered direct children",
                );
            }
        } else {
            check_export_location(item.vis.span(), ctx, diagnostics);
        }
    }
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

fn check_export_location(span: Span, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
    if !ctx.is_crate_root && !matches!(ctx.module_path, [top] if is_facade(ctx.crate_name, top)) {
        diagnostics.report(
            span,
            "re-exports are only allowed in lib.rs, facade entries and explicit branch entry imports",
        );
    }
}

fn is_public_use(item: &Item) -> bool {
    matches!(item, Item::Use(u) if matches!(u.vis, Visibility::Public(_)))
}

fn is_named_branch_export(
    export: &ItemUse,
    leaves: &[UseLeaf],
    children: &[&str],
    ctx: &FileContext<'_>,
) -> bool {
    matches!(export.vis, Visibility::Public(_))
        && export.leading_colon.is_none()
        && !leaves.is_empty()
        && leaves.iter().all(|leaf| {
            let [root, parent, child, item] = &leaf.segments[..] else {
                return false;
            };
            !leaf.is_glob
                && !leaf.is_anonymous
                && root == "crate"
                && parent == &ctx.module_path[0]
                && children.contains(&child.as_str())
                && !children.contains(&leaf.rename.as_deref().unwrap_or(item))
                && !ctx.crate_modules.contains(&leaf.segments[1..])
        })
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
        Branch(children) => {
            // Shared parent definitions are allowed. Branch imports must not bypass child ordering.
            if let Some(name) = target_sub.filter(|name| !children.contains(name)) {
                if ctx
                    .definitions
                    .get(parent)
                    .is_some_and(|defs| defs.imports.contains(name))
                {
                    diagnostics.report(
                        span,
                        format_args!("import `{name}` from its defining module instead of branch import `crate::{parent}::{name}`"),
                    );
                }
                return;
            }
            Ordered(children)
        }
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
mod tests;
