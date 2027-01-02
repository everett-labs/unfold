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

use std::slice::from_ref;

use proc_macro2::Span;
use syn::GenericArgument;
use syn::Item;
use syn::Meta;
use syn::Path;
use syn::PathArguments;
use syn::Type;
use syn::Visibility;
use syn::spanned::Spanned;

use crate::lint::Diagnostics;
use crate::lint::ImportTarget;
use crate::lint::UseLeaf;
use crate::lint::ident_name;
use crate::lint::is_crate_vis;
use crate::lint::layers::Kind::Branch;
use crate::lint::layers::Kind::Facade;
use crate::lint::layers::Kind::Leaf;
use crate::lint::layers::Kind::Library;
use crate::lint::layers::Order::Independent;
use crate::lint::layers::Order::Ordered;
use crate::lint::layers::Order::Unrestricted;
use crate::lint::nominal_path;
use crate::lint::path_segments;
use crate::lint::qualified;
use crate::lint::tokens::TokenEvent;
use crate::lint::tokens::scan_tokens;
use crate::lint::use_leaves;
use crate::lint::walk::Context;
use crate::lint::walk::Rule;
use crate::lint::walk::is_test_only;
use crate::lint::walk::item_attrs;
use crate::lint_config::meta_list_args;

pub(super) struct LayerBoundaries;

impl Rule for LayerBoundaries {
    fn check_file(&self, file: &syn::File, ctx: &Context, diag: &mut Diagnostics) {
        let name = ctx.crate_name();
        if !enforces_layers(name) {
            return;
        }
        let Some(top) = ctx.module_path.first() else {
            return check_root(name, &file.items, diag);
        };
        let span = file.items.first().map_or_else(Span::call_site, Item::span);
        let Some(policy) = policy_for(name, top) else {
            return diag.report(
                span,
                format_args!(
                    "unregistered top-level module `{top}` in `{name}`; \
                     add it to the layer table in `xtask/src/lint/layers.rs`"
                ),
            );
        };
        let path = &ctx.module_path;
        if path.len() == 1 {
            // A file-level test gate skips the item walk that validates branch imports and modules.
            if matches!(policy.kind, Branch(_)) && is_test_only(&file.attrs) {
                return diag.report(
                    file.span(),
                    format_args!("branch entry `{top}` cannot be test-only"),
                );
            }
            for item in &file.items {
                check_entry(policy, item, ctx, diag);
            }
        } else if !is_test_only(&file.attrs) {
            for (depth, child) in path.iter().enumerate().skip(1) {
                check_registered_submodule(name, policy, &path[..depth], child, span, diag);
                if !matches!(policy.kind, Branch(_)) {
                    break;
                }
            }
            if top == "ir" && path.len() > 2 {
                diag.report(span, FLAT_IR_STAGE);
            }
        }
    }

    fn check_item(&self, item: &Item, ctx: &Context, diag: &mut Diagnostics) {
        if !enforces_layers(ctx.crate_name()) {
            return;
        }
        if matches!(ctx.crate_name(), MATH | PRICING) {
            let attrs = item_attrs(item);
            for list in attrs
                .iter()
                .filter_map(|attr| attr.meta.require_list().ok())
            {
                if list.path.is_ident("derive") || list.path.is_ident("cfg_attr") {
                    scan_tokens(&list.tokens, ctx.scope, &mut |event, scope| {
                        if self.applies_to(scope) {
                            self.check_token(&event, ctx, diag);
                        }
                    });
                }
            }
        }
        match item {
            Item::Mod(module) => check_mod(module, ctx, diag),
            Item::Impl(item_impl) => check_impl(item_impl, ctx, diag),
            Item::Use(item_use) => {
                let children = policy(ctx)
                    .filter(|_| !ctx.in_block)
                    .and_then(|policy| branch_children(policy.kind, &ctx.module_path));
                check_use(item_use, children, ctx, diag);
            }
            Item::ExternCrate(external_crate) => {
                let Some(policy) = policy(ctx) else {
                    return;
                };
                let name = ident_name(&external_crate.ident);
                if matches!(policy.kind, Leaf | Branch(_))
                    && !matches!(external_crate.vis, Visibility::Inherited)
                {
                    check_export_location(external_crate.vis.span(), ctx, diag);
                }
                if name == "self" {
                    diag.report(
                        external_crate.ident.span(),
                        "layers must use `crate::` for internal dependencies \
                         instead of `extern crate self`",
                    );
                }
                check_external_crate(policy, ctx, &name, None, external_crate.ident.span(), diag);
            }
            _ => {}
        }
    }

    fn check_path(&self, path: &Path, ctx: &Context, diag: &mut Diagnostics) {
        if !ctx.in_visibility && enforces_layers(ctx.crate_name()) {
            let parts = path_segments(path);
            let span = path.segments[0].ident.span();
            let absolute = path.leading_colon.is_some();
            check_dependency(&parts, span, absolute, None, ctx, diag);
        }
    }

    fn check_token(&self, event: &TokenEvent, ctx: &Context, diag: &mut Diagnostics) {
        if !enforces_layers(ctx.crate_name()) {
            return;
        }
        match event {
            TokenEvent::MacroCall(ident) if ident_name(ident) == "include" => {
                diag.report(ident.span(), "`include!` is forbidden in production code")
            }
            TokenEvent::Impl(item_impl) => check_impl(item_impl, ctx, diag),
            TokenEvent::Use { item, .. } => check_use(item, None, ctx, diag),
            TokenEvent::UnparsedExport(span) => check_export_location(*span, ctx, diag),
            TokenEvent::Ident(ident) if ident.name != "crate" => {
                check_dependency(from_ref(&ident.name), ident.span, false, None, ctx, diag)
            }
            TokenEvent::Path(path) if !path.in_visibility => {
                let first = &path.segments[0];
                if path.preceded_by_dollar && first.name != "crate" {
                    for segment in &path.segments[1..] {
                        if let Some(message) = check_ir_name(ctx, &segment.name) {
                            layer_err(ctx, diag, segment.span, message);
                        }
                    }
                    return;
                }
                let parts: Vec<_> = path
                    .segments
                    .iter()
                    .map(|segment| segment.name.clone())
                    .collect();
                check_dependency(&parts, first.span, path.leading_colon, None, ctx, diag);
            }
            _ => {}
        }
    }
}

pub(super) fn enforces_layers(name: &str) -> bool {
    !policies(name).is_empty()
}

pub(super) fn is_facade(name: &str, top: &str) -> bool {
    policy_for(name, top).is_some_and(|policy| matches!(policy.kind, Facade))
}

const FLAT_IR_STAGE: &str = "IR stages must be flat files without production submodules";
const CORE: &str = "unfold-core";
const MATH: &str = "unfold-math";
const PRICING: &str = "unfold-pricing";
const KERNEL_FORBIDDEN: &[&str] = &["serde", "exn", "clarabel", "rayon"];

type NameList = &'static [&'static str];

#[derive(Clone, Copy)]
enum Order {
    Independent(NameList),
    Ordered(NameList),
    Unrestricted(NameList),
}

#[derive(Clone, Copy)]
enum Kind {
    Leaf,
    Facade,
    Branch(NameList),
    Library(Order),
}

struct ExternalConfinement {
    crate_name: &'static str,
    submodule: Option<&'static str>,
    allowed_modules: NameList,
}

const CORE_EXTERNAL_CONFINEMENT: &[ExternalConfinement] = &[
    ExternalConfinement {
        crate_name: "clarabel",
        submodule: None,
        allowed_modules: &["parity::qp", "parity::sparse", "calibrate::qp"],
    },
    ExternalConfinement {
        crate_name: "ricemath_quad",
        submodule: None,
        allowed_modules: &["query::expiry::distribution"],
    },
    ExternalConfinement {
        crate_name: "unfold_pricing",
        submodule: Some("american"),
        allowed_modules: &["pricing", "calibrate::american::seed"],
    },
];

struct Policy {
    module: &'static str,
    layer: &'static str,
    kind: Kind,
    allowed: NameList,
    forbidden: NameList,
}

// Allowed targets are module names, module::child restrictions, or crate-root items.
macro_rules! layer_table {
    ($table:ident { $($module:ident $layer:ident: $kind:expr => $allowed:expr, $deny:expr;)+ }) => {
        const $table: &[Policy] = &[
            $(
                Policy {
                    module: stringify!($module),
                    layer: stringify!($layer),
                    kind: $kind,
                    allowed: $allowed,
                    forbidden: $deny,
                },
            )+
        ];
    };
}

macro_rules! foundation {
    ($($extra:literal),*) => {
        &["support", "contract", "ir", "pricing", $($extra),*]
    };
}

layer_table! {
    MATH_POLICIES {
        arithmetic L0: Leaf => &["arithmetic"], KERNEL_FORBIDDEN;
        gaussian L0: Leaf => &["gaussian"], KERNEL_FORBIDDEN;
        interp L0: Leaf => &["interp"], KERNEL_FORBIDDEN;
        stats L0: Leaf => &["stats"], KERNEL_FORBIDDEN;
    }
}

const OPTION: &str = "crate::OptionKind";

layer_table! {
    PRICING_ROOT {
        OptionKind root: Leaf => &[OPTION], KERNEL_FORBIDDEN;
    }
}

layer_table! {
    PRICING_POLICIES {
        black L1: Leaf => &["black", OPTION], KERNEL_FORBIDDEN;
        american L2: Branch(&["grid", "lattice", "tree", "tangent"]) =>
            &["black", "american", OPTION], KERNEL_FORBIDDEN;
    }
}

// Nested branches own their orchestration. Their children follow the same
// ordering and direct-import rules as the top-level branch.
fn branch_children(kind: Kind, parent: &[String]) -> Option<NameList> {
    match (kind, parent) {
        (Branch(children), [_]) => Some(children),
        (Branch(_), [top, child]) if top == "american" && child == "tangent" => {
            Some(&["jet", "spot", "forward", "adjoint"])
        }
        _ => None,
    }
}

fn tangent_stage(path: &[String]) -> Option<&str> {
    match path {
        [top, child, stage] if top == "american" && child == "tangent" => Some(stage),
        _ => None,
    }
}

const BASE_DENY: NameList = &["clarabel", "unfold_math"];
const SOLVER: NameList = &["clarabel"];
const STAGES: NameList = &[
    "black", "carry", "shape", "clock", "american", "pricer", "calendar",
];

layer_table! {
    CORE_POLICIES {
        support L0: Library(Independent(&["error", "parallel", "serialization"])) =>
            &["support"], BASE_DENY;
        contract L1a: Leaf => &["support::error", "contract"], BASE_DENY;
        ir L1b: Library(Ordered(&["chain", "carry", "spline", "surface"])) =>
            &["contract", "ir"], &["clarabel", "exn", "unfold_math"];
        pricing L2: Library(Ordered(STAGES)) => foundation!(), SOLVER;
        book L3a: Facade => foundation!("book"), SOLVER;
        parity L3b: Facade => foundation!("book", "parity"), &[];
        calibrate L3b: Facade => foundation!("book", "calibrate"), &[];
        query L3b: Library(Unrestricted(&["audit", "cache", "carry", "expiry"])) =>
            foundation!("query"), SOLVER;
        snapshot L3b: Facade => foundation!("snapshot"), SOLVER;
        engine L4: Facade =>
            foundation!("book", "parity", "calibrate", "query", "snapshot", "engine"), SOLVER;
        api L5: Library(Ordered(&["carry", "expiry", "surface", "engine"])) =>
            foundation!("book", "parity", "calibrate", "query", "snapshot", "engine", "api"), SOLVER;
    }
}

fn policy(ctx: &Context) -> Option<&'static Policy> {
    let name = ctx.crate_name();
    match (name, ctx.is_crate_root) {
        (PRICING, true) => PRICING_ROOT.first(),
        (_, true) => None,
        _ => policy_for(name, ctx.module_path.first()?),
    }
}

fn policies(crate_name: &str) -> &'static [Policy] {
    match crate_name {
        CORE => CORE_POLICIES,
        MATH => MATH_POLICIES,
        PRICING => PRICING_POLICIES,
        _ => &[],
    }
}

fn policy_for(name: &str, module: &str) -> Option<&'static Policy> {
    policies(name).iter().find(|policy| policy.module == module)
}

fn check_registered_submodule(
    name: &str,
    policy: &Policy,
    parent: &[String],
    submodule: &str,
    span: Span,
    diag: &mut Diagnostics,
) {
    let children = match policy.kind {
        Facade => return,
        Leaf => &[][..],
        Branch(_) => branch_children(policy.kind, parent).unwrap_or_default(),
        Library(Independent(list) | Ordered(list) | Unrestricted(list)) => list,
    };
    if !children.contains(&submodule) {
        let module = parent.join("::");
        diag.report(
            span,
            format_args!(
                "unregistered submodule `{module}::{submodule}` in `{name}` ({}); \
                 add it to `{module}`'s submodule policy in `xtask/src/lint/layers.rs`",
                policy.layer,
            ),
        );
    }
}

fn check_root(name: &str, items: &[Item], diag: &mut Diagnostics) {
    let message = match name {
        CORE => {
            "`lib.rs` permits only registered private external modules, \
             `pub mod config { ... }`, and `pub use` items"
        }
        PRICING => {
            "`lib.rs` permits only `mod black;`, named public re-exports from `crate::black`, \
             `pub mod american;`, the `OptionKind` enum and its inherent impl"
        }
        _ => {
            "`lib.rs` permits only registered private external modules \
             and named public re-exports from those modules"
        }
    };
    let mut seen_config = false;
    for item in items {
        let valid = match item {
            Item::Mod(module) => {
                let module_name = ident_name(&module.ident);
                let kind = policy_for(name, &module_name).map(|policy| policy.kind);
                let config = name == CORE && module_name == "config" && !seen_config;
                match (&module.content, &module.vis, kind) {
                    (None, Visibility::Public(_), Some(Branch(_))) => true,
                    (None, Visibility::Inherited, Some(module_kind)) => {
                        !matches!(module_kind, Branch(_))
                    }
                    (Some((_, children)), Visibility::Public(_), _) if config => {
                        seen_config = true;
                        for child in children.iter().filter(|child| !is_public_use(child)) {
                            diag.report(
                                child.span(),
                                "`lib.rs` config permits only `pub use` items",
                            );
                        }
                        true
                    }
                    _ => false,
                }
            }
            Item::Use(item_use) if is_public_use(item) => {
                name == CORE || is_named_leaf_export(name, item_use)
            }
            Item::Enum(item_enum) if name == PRICING => {
                item_enum.ident == "OptionKind" && matches!(item_enum.vis, Visibility::Public(_))
            }
            Item::Impl(item_impl) if name == PRICING => {
                item_impl.trait_.is_none()
                    && nominal_path(&item_impl.self_ty)
                        .is_some_and(|path| path.is_ident("OptionKind"))
            }
            _ => false,
        };
        if !valid {
            diag.report(item.span(), message);
        }
    }
}

fn is_public_use(item: &Item) -> bool {
    matches!(item, Item::Use(item_use) if matches!(item_use.vis, Visibility::Public(_)))
}

fn is_named_branch_export(
    item: &syn::ItemUse,
    leaves: &[UseLeaf],
    children: NameList,
    ctx: &Context,
) -> bool {
    let named = |leaf: &UseLeaf| {
        let [root, parent @ .., child, name] = leaf.segments.as_slice() else {
            return false;
        };
        !leaf.is_glob
            && !leaf.is_anonymous
            && root == "crate"
            && parent == ctx.module_path
            && children.contains(&child.as_str())
            && !children.contains(&leaf.rename.as_deref().unwrap_or(name))
            && !ctx.index.modules.contains(&leaf.segments[1..])
    };
    matches!(item.vis, Visibility::Public(_))
        && item.leading_colon.is_none()
        && !leaves.is_empty()
        && leaves.iter().all(named)
}

fn is_named_leaf_export(name: &str, item: &syn::ItemUse) -> bool {
    let leaves = use_leaves(&item.tree);
    let named = |leaf: &UseLeaf| {
        let [root, module, _] = leaf.segments.as_slice() else {
            return false;
        };
        root == "crate"
            && !leaf.is_glob
            && !leaf.is_anonymous
            && policy_for(name, module).is_some_and(|policy| matches!(policy.kind, Leaf))
    };
    item.leading_colon.is_none() && !leaves.is_empty() && leaves.iter().all(named)
}

fn check_entry(policy: &Policy, item: &Item, ctx: &Context, diag: &mut Diagnostics) {
    let top = policy.module;
    let gated = is_test_only(item_attrs(item));
    match (policy.kind, item) {
        (Library(_), Item::Mod(module))
            if module.content.is_none() && is_crate_vis(&module.vis) =>
        {
            let name = ident_name(&module.ident);
            if !(top == "support" && name == "testing" && gated) {
                check_registered_submodule(
                    ctx.crate_name(),
                    policy,
                    &ctx.module_path,
                    &name,
                    module.ident.span(),
                    diag,
                );
            }
        }
        (Library(_), _) => diag.report(
            item.span(),
            format_args!(
                "library entry `{top}` permits only registered \
                 `pub(crate) mod name;` declarations"
            ),
        ),
        // check_mod and check_use validate the declarations and export paths.
        (Branch(_), Item::Mod(module)) if !gated || (module.ident == "tests"
            && module.content.is_none() && matches!(module.vis, Visibility::Inherited)) => {}
        (Branch(_), Item::Use(import)) if !gated && !matches!(import.vis, Visibility::Inherited) => {}
        (Branch(_), _) => diag.report(
            item.span(),
            format_args!(
                "branch entry `{top}` permits only private external modules and named public re-exports"
            ),
        ),
        (Facade, Item::Mod(module))
            if !gated
                && module.content.is_none()
                && matches!(module.vis, Visibility::Inherited) => {}
        (Facade, Item::Use(item_use)) if is_public_use(item) || is_crate_vis(&item_use.vis) => {
            if gated {
                diag.report(
                    item_use.span(),
                    format_args!("facade `{top}` cannot contain test-only re-exports"),
                );
            }
            let leaves = use_leaves(&item_use.tree);
            if leaves.is_empty() {
                diag.report(item_use.span(), "facade re-exports must name an item");
            }
            for leaf in leaves {
                check_facade_export(top, item_use, &leaf, ctx, diag);
            }
        }
        (Facade, _) => diag.report(
            item.span(),
            format_args!(
                "facade entry `{top}` permits only private external modules \
                 and named `pub use` or `pub(crate) use` items"
            ),
        ),
        _ => {}
    }
}

fn check_facade_export(
    facade: &str,
    item_use: &syn::ItemUse,
    leaf: &UseLeaf,
    ctx: &Context,
    diag: &mut Diagnostics,
) {
    let parts = leaf.segments.as_slice();
    let local = matches!(parts, [root, module, _, ..] if root == "crate" && module == facade);
    let index = ctx.index;
    if leaf.is_glob {
        diag.report(leaf.span, "glob re-exports are forbidden in facades");
    } else if leaf.is_anonymous {
        diag.report(leaf.span, "facade re-exports must name an item");
    } else if item_use.leading_colon.is_some() || !local {
        diag.report(
            leaf.span,
            format_args!("facade re-exports must start with `crate::{facade}::`"),
        );
    } else if index.modules.contains(&parts[1..]) {
        diag.report(
            leaf.span,
            format_args!("facade cannot re-export module `{}`", parts.join("::")),
        );
    } else if !index.modules.contains(&parts[1..parts.len() - 1])
        || index.is_type(&parts[1..]) == Some(false)
    {
        diag.report(
            leaf.span,
            format_args!(
                "facade `{facade}` may only re-export types, not `{}`; \
                 attach operations to a domain type instead",
                parts.join("::"),
            ),
        );
    }
}

fn check_mod(module: &syn::ItemMod, ctx: &Context, diag: &mut Diagnostics) {
    let span = module.ident.span();
    for attr in module.attrs.iter().filter(|attr| sets_path(&attr.meta)) {
        diag.report(attr.span(), "`#[path]` is forbidden on production modules");
    }
    let Some(policy) = policy(ctx) else { return };
    match policy.kind {
        _ if ctx.is_crate_root => {}
        Leaf => diag.report(span, "leaf modules cannot declare production submodules"),
        Branch(_) => {
            if module.content.is_some() || ctx.in_block {
                diag.report(
                    span,
                    "branch children must be external modules at module scope",
                );
            }
            if !matches!(module.vis, Visibility::Inherited) {
                diag.report(module.vis.span(), "branch children must be private");
            }
            let name = ident_name(&module.ident);
            check_registered_submodule(
                ctx.crate_name(),
                policy,
                &ctx.module_path,
                &name,
                span,
                diag,
            );
        }
        _ if policy.module == "ir" && ctx.module_path.len() >= 2 => {
            diag.report(span, FLAT_IR_STAGE)
        }
        _ => {}
    }
}

fn sets_path(meta: &Meta) -> bool {
    match meta {
        Meta::List(list) if list.path.is_ident("cfg_attr") => {
            meta_list_args(meta).is_some_and(|args| args.iter().skip(1).any(sets_path))
        }
        _ => meta
            .path()
            .get_ident()
            .is_some_and(|ident| ident_name(ident) == "path"),
    }
}

fn check_export_location(span: Span, ctx: &Context, diag: &mut Diagnostics) {
    if !ctx.is_crate_root
        && !matches!(ctx.module_path.as_slice(), [top] if is_facade(ctx.crate_name(), top))
    {
        diag.report(
            span,
            "re-exports are only allowed in lib.rs, facade entries and explicit branch entry imports",
        );
    }
}

fn check_impl(item: &syn::ItemImpl, ctx: &Context, diag: &mut Diagnostics) {
    let Some(policy) = policy(ctx) else { return };
    let source_layer = policy.module;
    let ty = nominal_path(&item.self_ty);
    if ctx.is_crate_root {
        // Root items are checked by check_root.
        return;
    }
    let exact = item.trait_.is_none() && matches!(ctx.crate_name(), MATH | PRICING);
    let local = ty.is_some_and(|path| {
        if exact {
            // An unresolved name cannot establish ownership in a sibling module.
            ctx.resolve_type(path).is_some_and(
                |key| matches!(key.as_slice(), [module @ .., _] if module == ctx.module_path),
            )
        } else {
            local_path(path, ctx, false)
        }
    });
    if local {
        return;
    }
    let name = ty
        .and_then(|path| path.segments.last())
        .map(|segment| segment.ident.to_string())
        .unwrap_or_else(|| "non-nominal type".into());
    let Some((_, path, _)) = &item.trait_ else {
        let (scope, source) = if exact {
            ("module", ctx.module_path.join("::"))
        } else {
            ("top-level module", source_layer.to_owned())
        };
        return diag.report(
            item.span(),
            format_args!(
                "inherent impl for `{name}` must live in its defining {scope}, not `{source}`"
            ),
        );
    };
    let Some(last) = path.segments.last() else {
        return;
    };
    if !local_path(path, ctx, true) && !has_local_input(item, &last.arguments, ctx) {
        diag.report(
            item.span(),
            format_args!(
                "orphan impl of `{}` for `{name}` in `{source_layer}`: \
                 define the trait, self type or a trait argument in this top-level module",
                last.ident,
            ),
        );
    }
}

// For a foreign trait, inspect Self first, then each type argument in order.
// An uncovered parameter before the first local input makes the impl orphaned.
fn has_local_input(item: &syn::ItemImpl, args: &PathArguments, ctx: &Context) -> bool {
    let mut inputs = vec![item.self_ty.as_ref()];
    if let PathArguments::AngleBracketed(args) = args {
        inputs.extend(args.args.iter().filter_map(|arg| match arg {
            GenericArgument::Type(ty) => Some(ty),
            _ => None,
        }));
    }
    for path in inputs.into_iter().filter_map(trait_input_path) {
        if item
            .generics
            .type_params()
            .any(|param| path.is_ident(&param.ident))
        {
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
    let name = path_segments(path).join("::");
    let boxed = matches!(
        name.as_str(),
        "Box" | "std::boxed::Box" | "alloc::boxed::Box"
    );
    let (true, PathArguments::AngleBracketed(args)) = (boxed, &last.arguments) else {
        return Some(path);
    };
    match args.args.first() {
        Some(GenericArgument::Type(inner)) => trait_input_path(inner),
        _ => Some(path),
    }
}

fn local_path(path: &Path, ctx: &Context, is_trait: bool) -> bool {
    let top = &ctx.module_path[0];
    let index = ctx.index;
    let local = match is_trait {
        true => index.layer_traits.get(top),
        false => index.layer_types.get(top),
    };
    let Some(names) = local else { return false };
    if path.leading_colon.is_some() {
        return false;
    }
    let parts = path_segments(path);
    let key = match parts.as_slice() {
        [_] => qualified(&ctx.module_path, &path.segments[0].ident),
        [root, layer, ..] if root == "crate" && layer == top => parts[1..].to_vec(),
        _ => return false,
    };
    // Explicit aliases and foreign bindings shadow bare sibling definitions.
    let target = match index.imports.get(&key) {
        Some(ImportTarget::Crate(target)) if target.first() == Some(top) => target,
        Some(_) => return false,
        None => &key,
    };
    target.last().is_some_and(|name| names.contains(name))
}

fn check_use(
    item: &syn::ItemUse,
    branch_children: Option<NameList>,
    ctx: &Context,
    diag: &mut Diagnostics,
) {
    let export = !ctx.in_block && matches!(item.vis, Visibility::Public(_));
    if export && ctx.crate_name() == PRICING && ctx.is_crate_root {
        return;
    }
    let leaves = use_leaves(&item.tree);
    if !matches!(item.vis, Visibility::Inherited) {
        match branch_children {
            Some(children) if !is_named_branch_export(item, &leaves, children, ctx) => {
                diag.report(
                    item.vis.span(),
                    "branches permit only named public re-exports from registered direct children",
                );
            }
            Some(_) => {}
            None => check_export_location(item.vis.span(), ctx, diag),
        }
    }
    let absolute = item.leading_colon.is_some();
    for leaf in leaves {
        let kind = Some(leaf.is_glob);
        check_dependency(&leaf.segments, leaf.span, absolute, kind, ctx, diag);
    }
}

// Inline references have no import kind, imports carry the glob flag.
fn check_dependency(
    parts: &[String],
    span: Span,
    absolute: bool,
    import: Option<bool>,
    ctx: &Context,
    diag: &mut Diagnostics,
) {
    let Some(first) = parts.first() else { return };
    let internal = !absolute && first == "crate";
    let glob = import == Some(true);
    if internal {
        check_facade_access(&parts[1..], span, glob, ctx, diag);
    }
    let Some(policy) = policy(ctx) else { return };
    let submodule = parts.get(1).map(String::as_str);
    if let ("ir", "std" | "core", Some(group @ ("cell" | "sync"))) =
        (policy.module, first.as_str(), submodule)
    {
        let message = format!("`{first}::{group}` is forbidden in `ir`");
        return layer_err(ctx, diag, span, message);
    }
    for message in parts.iter().filter_map(|part| check_ir_name(ctx, part)) {
        layer_err(ctx, diag, span, message);
    }
    let relative_path = if internal {
        &parts[1..]
    } else if ctx.is_crate_root && !absolute && ctx.index.root_reexports.contains(first) {
        parts
    } else {
        if import.is_some() || absolute || parts.len() > 1 {
            check_external_crate(policy, ctx, first, submodule, span, diag);
        }
        return;
    };
    check_internal_dependency(policy, relative_path, span, glob, ctx, diag);
}

fn check_internal_dependency(
    policy: &Policy,
    relative_path: &[String],
    span: Span,
    glob: bool,
    ctx: &Context,
    diag: &mut Diagnostics,
) {
    let Some(top) = relative_path.first() else {
        return layer_err(ctx, diag, span, "cannot import crate root directly".into());
    };
    if !ctx.is_crate_root && ctx.index.root_reexports.contains(top) {
        return;
    }
    let parent = policy.module;
    if let Some(stage) = tangent_stage(&ctx.module_path) {
        let target = relative_path.get(1).map(String::as_str);
        if matches!(
            (stage, top.as_str(), target),
            ("jet", "american", Some("grid" | "lattice" | "tree"))
                | ("jet" | "spot" | "adjoint", "black", _)
        ) {
            let target = relative_path.join("::");
            return layer_err(
                ctx,
                diag,
                span,
                format!("`crate::{target}` is not an allowed dependency of `{stage}`"),
            );
        }
    }
    if top != parent {
        let prefix = format!("{top}::");
        let restricted = policy
            .allowed
            .iter()
            .any(|allowed| allowed.starts_with(&prefix));
        let target = match relative_path.get(1) {
            Some(submodule) if restricted => format!("{prefix}{submodule}"),
            _ => top.clone(),
        };
        if policy.allowed.contains(&target.as_str())
            || policy
                .allowed
                .contains(&format!("crate::{target}").as_str())
        {
            return;
        }
        let allowed = policy.allowed.join(", ");
        let message = format!(
            "`crate::{target}` is not an allowed dependency of `{parent}` (allowed: {allowed})"
        );
        return layer_err(ctx, diag, span, message);
    }
    let Some(source) = ctx.module_path.get(1).map(String::as_str) else {
        return;
    };
    let target = relative_path.get(1).map(String::as_str);
    let message = match (policy.kind, target) {
        (Branch(_), _) => branch_dependency(policy.kind, &ctx.module_path, relative_path),
        (Library(Unrestricted(_)), _) | (Leaf | Facade, _) => None,
        (_, None) if glob => Some(format!(
            "cannot glob-import parent module `crate::{parent}::*` across constrained submodules"
        )),
        (Library(Independent(children)), Some(destination))
            if children.contains(&source) && destination != source =>
        {
            Some(format!(
                "independent leaf may not depend on sibling `crate::{parent}::{destination}`"
            ))
        }
        (Library(Ordered(children)), Some(destination)) => {
            ordered_dependency(children, parent, source, destination)
        }
        _ => None,
    };
    if let Some(message) = message {
        layer_err(ctx, diag, span, message);
    }
}

// At the first differing segment the source and target must be ordered
// siblings. A path ending at an ancestor or one of its exports bypasses that order.
fn branch_dependency(kind: Kind, source: &[String], target: &[String]) -> Option<String> {
    for depth in 1..source.len() {
        let parent = &source[..depth];
        let children = branch_children(kind, parent)?;
        let destination = target.get(depth).map(String::as_str);
        if destination == Some(&source[depth]) {
            continue;
        }
        let Some(child) = destination.filter(|name| children.contains(name)) else {
            return Some(format!(
                "cannot depend on parent branch `crate::{}`; import items from their defining modules",
                parent.join("::")
            ));
        };
        return ordered_dependency(children, &parent.join("::"), &source[depth], child);
    }
    None
}

fn ordered_dependency(
    children: NameList,
    parent: &str,
    source: &str,
    target: &str,
) -> Option<String> {
    let source_index = children.iter().position(|&name| name == source)?;
    let allowed = children.join(" -> ");
    match children.iter().position(|&name| name == target) {
        Some(target_index) if target_index <= source_index => None,
        Some(_) => Some(format!(
            "reverse internal dependency on `crate::{parent}::{target}` (allowed order: {allowed})"
        )),
        None => Some(format!(
            "target `crate::{parent}::{target}` is not a registered submodule \
             in `{parent}` (allowed order: {allowed})"
        )),
    }
}

fn check_facade_access(
    relative_path: &[String],
    span: Span,
    glob: bool,
    ctx: &Context,
    diag: &mut Diagnostics,
) {
    let Some(facade) = relative_path.first() else {
        return;
    };
    if !ctx.is_crate_root && ctx.module_path.first() == Some(facade)
        || !is_facade(ctx.crate_name(), facade)
    {
        return;
    }
    if relative_path.len() >= 2 && ctx.index.modules.contains(&relative_path[..2]) {
        let submodule = &relative_path[1];
        diag.report(
            span,
            format_args!(
                "cannot reach into private submodule `crate::{facade}::{submodule}`; \
                 import from facade `crate::{facade}::...` instead"
            ),
        );
    } else if ctx.is_crate_root && (relative_path.len() != 2 || glob) {
        diag.report(
            span,
            format_args!("`lib.rs` must re-export a named item from `crate::{facade}::Item`"),
        );
    }
}

fn check_external_crate(
    policy: &Policy,
    ctx: &Context,
    name: &str,
    submodule: Option<&str>,
    span: Span,
    diag: &mut Diagnostics,
) {
    if policy.forbidden.contains(&name) {
        let message = format!(
            "external crate `{name}` is forbidden in `{}`",
            policy.module
        );
        layer_err(ctx, diag, span, message);
        return;
    }
    if ctx.crate_name() != CORE {
        return;
    }
    for rule in CORE_EXTERNAL_CONFINEMENT {
        if rule.crate_name != name {
            continue;
        }
        if rule
            .submodule
            .is_some_and(|required_sub| submodule.is_some_and(|sub| sub != required_sub))
        {
            continue;
        }
        if !rule
            .allowed_modules
            .iter()
            .any(|prefix| module_within(&ctx.module_path, prefix))
        {
            let target = match rule.submodule {
                Some(sub) => format!("{name}::{sub}"),
                None => name.to_owned(),
            };
            let allowed = rule.allowed_modules.join(", ");
            let message = format!("external dependency `{target}` is confined to [{allowed}]");
            layer_err(ctx, diag, span, message);
        }
    }
}

fn module_within(module_path: &[String], prefix: &str) -> bool {
    let expected: Vec<&str> = prefix.split("::").collect();
    module_path.len() >= expected.len()
        && module_path
            .iter()
            .zip(expected)
            .all(|(actual, want)| actual == want)
}

fn check_ir_name(ctx: &Context, name: &str) -> Option<String> {
    let cells = ["RefCell", "Cell", "OnceCell", "LazyCell", "UnsafeCell"];
    let locks = ["OnceLock", "LazyLock", "Mutex", "RwLock", "Arc"];
    let forbidden = cells.contains(&name) || locks.contains(&name) || name.starts_with("Atomic");
    (forbidden && policy(ctx)?.module == "ir").then(|| format!("`{name}` is forbidden in `ir`"))
}

fn layer_err(ctx: &Context, diag: &mut Diagnostics, span: Span, message: String) {
    if let Some(policy) = policy(ctx) {
        let path = ctx.module_path.join("::");
        let source_layer = if ctx.is_crate_root {
            ctx.crate_name()
        } else {
            &path
        };
        diag.report(
            span,
            format_args!(
                "layer violation in `{source_layer}` ({}): {message}",
                policy.layer
            ),
        );
    }
}
