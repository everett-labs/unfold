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

//! Check visibility against the enclosing type, facade and production callers.
//! The name index is complete before the walk collects imports and signature
//! dependencies. Only after all files have been visited can we narrow a declaration.

use std::collections::BTreeMap;
use std::mem;
use std::path::PathBuf;

use proc_macro2::Span;
use syn::Expr;
use syn::ImplItem;
use syn::Item;
use syn::Lit;
use syn::Meta;
use syn::Path;
use syn::Visibility;
use syn::spanned::Spanned;
use syn::visit;
use syn::visit::Visit;

use crate::lint::CrateIndex;
use crate::lint::DeclKind;
use crate::lint::Diagnostics;
use crate::lint::ImportTarget;
use crate::lint::Key;
use crate::lint::Scope;
use crate::lint::is_crate_vis;
use crate::lint::item_decl;
use crate::lint::layers::enforces_layers;
use crate::lint::layers::is_facade;
use crate::lint::nominal_path;
use crate::lint::path_segments;
use crate::lint::qualified;
use crate::lint::resolve_path;
use crate::lint::tokens::TokenEvent;
use crate::lint::use_leaves;
use crate::lint::walk::Context;
use crate::lint::walk::Rule;
use crate::lint::walk::is_test_only;
use crate::lint_config::meta_list_args;

pub(super) struct VisibilityHygiene;

impl Rule for VisibilityHygiene {
    fn check_restricted(&self, vis: &syn::VisRestricted, ctx: &Context, diag: &mut Diagnostics) {
        let parts = path_segments(&vis.path);
        let module = ctx.module_path.as_slice();
        let reason = match parts.as_slice() {
            [ident] if ident == "self" => "omit redundant private visibility",
            _ if vis.in_token.is_none() => return,
            [ident] if ident == "crate" => "use pub(crate)",
            [root, ..] if root != "crate" => "use pub(super) or pub(in crate::...)",
            [_, path @ ..] if path == module => "omit redundant private visibility",
            [_, path @ ..]
                if module
                    .strip_prefix(path)
                    .is_some_and(|remainder| remainder.len() == 1) =>
            {
                "use pub(super)"
            }
            _ => return,
        };
        diag.report(
            vis.span(),
            format_args!("noncanonical visibility: {reason}"),
        );
    }

    fn check_item(&self, item: &Item, ctx: &Context, diag: &mut Diagnostics) {
        if cross_module(ctx) {
            let mut production = ctx.index.production.borrow_mut();
            if let Item::Use(item_use) = item {
                production.import(item_use, ctx);
            } else if !ctx.in_block {
                production.item(item, ctx, diag);
            }
        }

        let module = ctx.module_path.as_slice();
        let mut check = |owner: &Scope, visibility: &Visibility, kind: &str| {
            if !matches!(visibility, Visibility::Inherited)
                && !owner.contains(&Scope::from_vis(visibility, module))
            {
                diag.report(
                    visibility.span(),
                    format_args!("{kind} visibility is wider than its owner"),
                );
            }
        };
        match item {
            Item::Struct(item_struct) => {
                let owner = Scope::from_vis(&item_struct.vis, module);
                for field in item_struct
                    .fields
                    .iter()
                    .filter(|field| !is_test_only(&field.attrs))
                {
                    check(&owner, &field.vis, "field");
                }
            }
            Item::Impl(item_impl) if item_impl.trait_.is_none() => {
                let owner =
                    nominal_path(&item_impl.self_ty).and_then(|path| ctx.resolve_type(path));
                let Some(key) = owner else { return };
                for vis in item_impl.items.iter().filter_map(live_member_visibility) {
                    check(&ctx.index.types[&key], vis, "associated item");
                }
            }
            _ => {}
        }
        check_facade_visibility(item, ctx, diag);
    }

    fn check_token(&self, event: &TokenEvent, ctx: &Context, _: &mut Diagnostics) {
        if let (TokenEvent::Use { item, .. }, true) = (event, cross_module(ctx)) {
            ctx.index.production.borrow_mut().import(item, ctx);
        }
    }
}

#[derive(Default)]
pub(super) struct Production {
    declarations: BTreeMap<Key, (Scope, PathBuf, Span)>,
    required: BTreeMap<Key, Scope>,
    signatures: BTreeMap<Key, Vec<(Key, Scope)>>,
}

impl Production {
    pub(super) fn check(mut self, errors: &mut Vec<String>) {
        // A caller can use a return value (and its members) without ever
        // importing its type. Propagate through aliases and cycles until stable.
        let signatures = mem::take(&mut self.signatures);
        loop {
            let mut changed = false;
            for (owner, references) in &signatures {
                let Some(scope) = self.required.get(owner).cloned() else {
                    continue;
                };
                for (target, limit) in references {
                    let exposed = if scope.contains(limit) { limit } else { &scope };
                    changed |= self.widen(target, exposed);
                }
            }
            if !changed {
                break;
            }
        }
        for (key, (declared, path, span)) in self.declarations {
            let module = &key[..key.len() - 1];
            let default = Scope::Restricted(module.to_vec());
            let needed = self.required.get(&key).unwrap_or(&default);
            let Scope::Restricted(scope) = needed else {
                continue;
            };
            if !declared.contains(needed) || &declared == needed {
                continue;
            }
            let name = key.join("::");
            let mut diag = Diagnostics::new(&path, errors);
            if scope == module {
                diag.report(
                    span,
                    format_args!(
                        "item `crate::{name}` is only used within its own module \
                         or child submodules in production; make it private"
                    ),
                );
            } else {
                let ancestor = scope.join("::");
                let visibility = if scope.len() + 1 == module.len() {
                    "pub(super)".to_owned()
                } else {
                    format!("pub(in crate::{ancestor})")
                };
                diag.report(
                    span,
                    format_args!(
                        "item `crate::{name}` is only used within `crate::{ancestor}` \
                         in production; narrow visibility to `{visibility}`"
                    ),
                );
            }
        }
    }

    fn item(&mut self, item: &Item, ctx: &Context, diag: &Diagnostics) {
        let module = ctx.module_path.as_slice();
        let (owner, inherited) = if let Item::Impl(item_impl) = item {
            let ty = nominal_path(&item_impl.self_ty).and_then(|path| ctx.resolve_type(path));
            let owner = ty.or_else(|| ctx.resolve_type(&item_impl.trait_.as_ref()?.1));
            (owner, item_impl.trait_.is_some())
        } else {
            let Some((ident, vis, kind)) = item_decl(item) else {
                return;
            };
            let key = qualified(module, ident);
            if kind == DeclKind::Mod && module.len() <= 1 {
                return;
            }
            if matches!(vis, Visibility::Public(_)) {
                self.widen(&key, &Scope::Public);
            } else if !module.is_empty() && matches!(vis, Visibility::Restricted(_)) {
                let scope = Scope::from_vis(vis, module);
                let decl = (scope, diag.path.to_owned(), vis.span());
                self.declarations.insert(key.clone(), decl);
            }
            if kind == DeclKind::Mod {
                return;
            }
            (Some(key), matches!(item, Item::Enum(_)))
        };
        Signature {
            production: self,
            ctx,
            owner,
            limit: Scope::Public,
            inherited,
        }
        .visit_item(item);
    }

    fn import(&mut self, item: &syn::ItemUse, ctx: &Context) {
        if item.leading_colon.is_some() || is_test_only(&item.attrs) {
            return;
        }
        let module = ctx.module_path.as_slice();
        let access = Scope::Restricted(module.to_vec());
        let scope = Scope::from_vis(&item.vis, module);
        for leaf in use_leaves(&item.tree) {
            let key = resolve_path(module, &leaf.segments);
            // A re-export exposes the leaf. Only the importer needs to be
            // able to traverse the modules leading to it.
            for len in 1..key.len() {
                self.widen(&key[..len], &access);
            }
            self.widen(&key, &scope);
            if let Some(target) = ctx.index.resolve(key, true) {
                self.widen(&target, &scope);
            }
        }
    }

    fn widen(&mut self, key: &[String], scope: &Scope) -> bool {
        let [module @ .., _] = key else { return false };
        let default = || Scope::Restricted(module.to_vec());
        let required = self.required.entry(key.to_vec()).or_insert_with(default);
        if required.contains(scope) {
            return false;
        }
        *required = required.join(scope);
        true
    }
}

impl CrateIndex {
    // An external module may be declared without its source in a partial scan.
    pub(super) fn is_type(&self, target: &[String]) -> Option<bool> {
        let (name, module) = target.split_last()?;
        let values = self.values.get(module)?;
        // A type and a separately declared value can share a name in Rust.
        Some(
            (self.types.contains_key(target) || self.aliases.contains(target))
                && !values.contains(name),
        )
    }

    fn resolve(&self, mut key: Key, stop_at_alias: bool) -> Option<Key> {
        // Resolve explicit imports (including renamed modules) and type aliases.
        // Bound the search even when scanning a cyclic, non-compiling fixture.
        for _ in 0..=self.imports.len() {
            if self.types.contains_key(&key) || (stop_at_alias && self.aliases.contains(&key)) {
                return Some(key);
            }
            let (len, target) = (1..=key.len())
                .rev()
                .find_map(|len| self.imports.get(&key[..len]).map(|target| (len, target)))?;
            let target = match target {
                ImportTarget::Crate(path) => path,
                ImportTarget::Alias(path) => path.as_ref()?,
            };
            key.splice(..len, target.iter().cloned());
        }
        None
    }
}

impl Context<'_> {
    pub(super) fn resolve_type(&self, path: &Path) -> Option<Key> {
        if path.leading_colon.is_some() {
            return None;
        }
        let key = resolve_path(&self.module_path, &path_segments(path));
        self.index.resolve(key, false)
    }
}

fn check_facade_visibility(item: &Item, ctx: &Context, diag: &mut Diagnostics) {
    let module = ctx.module_path.as_slice();
    if ctx.in_block || module.len() < 2 || !is_facade(ctx.crate_name(), &module[0]) {
        return;
    }
    let Some((ident, vis, _)) = item_decl(item) else {
        return;
    };
    let required = match vis {
        Visibility::Public(_) => "pub",
        _ if is_crate_vis(vis) => "pub(crate)",
        _ => return,
    };
    let key = qualified(module, ident);
    let exported = ctx.index.exports.get(&key);
    if !exported.is_some_and(|scope| scope.contains(&Scope::from_vis(vis, module))) {
        diag.report(
            vis.span(),
            format_args!(
                "`crate::{}` needs a {required} re-export in facade `{}.rs` \
                 or narrower visibility",
                key.join("::"),
                module[0]
            ),
        );
    }
}

fn cross_module(ctx: &Context) -> bool {
    let test_prefix = |path: &Key| ctx.module_path.starts_with(path);
    enforces_layers(ctx.crate_name())
        && ctx.index.modules.len() > 1
        && !ctx.index.test_modules.iter().any(test_prefix)
}

fn live_member_visibility(item: &ImplItem) -> Option<&Visibility> {
    let (vis, attrs) = match item {
        ImplItem::Fn(member) => (&member.vis, &member.attrs),
        ImplItem::Const(member) => (&member.vis, &member.attrs),
        ImplItem::Type(member) => (&member.vis, &member.attrs),
        _ => return None,
    };
    (!is_test_only(attrs)).then_some(vis)
}

macro_rules! live_nodes {
    ($($method:ident($ty:ty, $node:ident) => $attrs:expr),+ $(,)?) => {
        $(
            fn $method(&mut self, $node: &'ast $ty) {
                if $attrs.is_some_and(|attrs| !is_test_only(attrs)) {
                    visit::$method(self, $node);
                }
            }
        )+
    };
}

// Visit only the interface. A field or inherent member can expose a
// dependency no further than both its own visibility and its owner's.
struct Signature<'a, 'p> {
    production: &'p mut Production,
    ctx: &'a Context<'a>,
    limit: Scope,
    inherited: bool,
    owner: Option<Key>,
}

impl<'ast> Visit<'ast> for Signature<'_, '_> {
    // Serde generates calls in the annotated module. These paths do not
    // occur in a use tree and do not escape in the type's interface.
    fn visit_attribute(&mut self, attr: &'ast syn::Attribute) {
        if !attr.path().is_ident("serde") {
            return;
        }
        let module = &self.ctx.module_path;
        let scope = Scope::Restricted(module.clone());
        for meta in meta_list_args(&attr.meta).into_iter().flatten() {
            let Meta::NameValue(pair) = meta else {
                continue;
            };
            let Expr::Lit(lit) = pair.value else { continue };
            let Lit::Str(literal) = lit.lit else { continue };
            let Ok(path) = literal.parse::<Path>() else {
                continue;
            };
            let mut key = resolve_path(module, &path_segments(&path));
            if pair.path.is_ident("with") {
                for name in ["serialize", "deserialize"] {
                    key.push(name.into());
                    self.production.widen(&key, &scope);
                    key.pop();
                }
            } else if pair.path.is_ident("serialize_with") || pair.path.is_ident("deserialize_with")
            {
                self.production.widen(&key, &scope);
            }
        }
    }

    live_nodes!(
        visit_fn_arg(syn::FnArg, arg) => enum_attrs!(arg, FnArg::{Typed, Receiver}),
        visit_generic_param(syn::GenericParam, param) =>
            enum_attrs!(param, GenericParam::{Lifetime, Type, Const}),
        visit_trait_item(syn::TraitItem, trait_item) =>
            enum_attrs!(trait_item, TraitItem::{Fn, Const, Type}),
        visit_variant(syn::Variant, variant) => Some(variant.attrs.as_slice()),
    );

    fn visit_visibility(&mut self, _: &Visibility) {}

    fn visit_block(&mut self, _: &syn::Block) {}

    fn visit_expr(&mut self, _: &Expr) {}

    fn visit_path(&mut self, path: &'ast Path) {
        if path.leading_colon.is_none() {
            let key = resolve_path(&self.ctx.module_path, &path_segments(path));
            let references = &mut self.production.signatures;
            match (self.ctx.index.resolve(key, true), &self.owner) {
                (Some(target), Some(owner)) => {
                    let edges = references.entry(owner.clone()).or_default();
                    edges.push((target, self.limit.clone()));
                }
                (Some(target), None) => {
                    self.production.widen(&target, &self.limit);
                }
                _ => {}
            }
        }
        visit::visit_path(self, path);
    }

    fn visit_field(&mut self, field: &'ast syn::Field) {
        if !is_test_only(&field.attrs) {
            self.member(&field.vis, |visitor| visit::visit_field(visitor, field));
        }
    }

    fn visit_impl_item(&mut self, item: &'ast ImplItem) {
        if let Some(vis) = live_member_visibility(item) {
            self.member(vis, |visitor| visit::visit_impl_item(visitor, item));
        }
    }
}

impl Signature<'_, '_> {
    fn member(&mut self, vis: &Visibility, visit: impl FnOnce(&mut Self)) {
        if !self.inherited {
            self.limit = Scope::from_vis(vis, &self.ctx.module_path);
        }
        visit(self);
        self.limit = Scope::Public;
    }
}
