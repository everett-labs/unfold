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

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::mem;
use std::path::PathBuf;

use proc_macro2::Span;
use proc_macro2::TokenStream;
use syn::Attribute;
use syn::Block;
use syn::Expr;
use syn::Field;
use syn::FnArg;
use syn::GenericParam;
use syn::Ident;
use syn::ImplItem;
use syn::Item;
use syn::ItemImpl;
use syn::ItemUse;
use syn::Lit;
use syn::Macro;
use syn::Meta;
use syn::Path;
use syn::Token;
use syn::TraitItem;
use syn::Variant;
use syn::VisRestricted;
use syn::Visibility;
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::visit;
use syn::visit::Visit;

use crate::lint::Diagnostics;
use crate::lint::FileContext;
use crate::lint::Rule;
use crate::lint::SourceScope;
use crate::lint::flatten_use_tree;
use crate::lint::layers::TARGET_CRATE;
use crate::lint::layers::is_crate_visibility;
use crate::lint::layers::is_facade;
use crate::lint::tokens::normalize_ident;
use crate::lint::tokens::scan_production_uses;
use crate::lint::walk::is_test_only;
use crate::lint::walk::item_attrs;
use crate::lint::walk::nominal_path;
use crate::lint::walk::type_declaration;

pub(super) struct VisibilityHygiene;

impl Rule for VisibilityHygiene {
    fn applies_to(&self, scope: SourceScope) -> bool {
        scope == SourceScope::Production
    }

    fn check_restricted(
        &self,
        vis: &VisRestricted,
        ctx: &FileContext<'_>,
        diagnostics: &mut Diagnostics<'_>,
    ) {
        let path = &vis.path;
        let message = if path.is_ident("self") {
            "omit redundant private visibility"
        } else if vis.in_token.is_none() {
            return;
        } else if path.is_ident("crate") {
            "use pub(crate)"
        } else if path.segments[0].ident != "crate" {
            "use pub(super) or pub(in crate::...)"
        } else {
            let target = segments(path);
            let parent = ctx.module_path.split_last().map(|(_, parent)| parent);
            if &target[1..] == ctx.module_path {
                "omit redundant private visibility"
            } else if Some(&target[1..]) == parent {
                "use pub(super)"
            } else {
                return;
            }
        };
        diagnostics.report(
            vis.span(),
            format_args!("noncanonical visibility: {message}"),
        );
    }

    fn check_item(&self, item: &Item, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        if cross_module(ctx) && !ctx.in_block {
            ctx.visibility
                .production
                .borrow_mut()
                .item(item, ctx, diagnostics);
        }
        if let Item::Struct(s) = item {
            let owner = Scope::new(&s.vis, ctx.module_path);
            for field in &s.fields {
                if !is_test_only(&field.attrs) {
                    owner.check_member(&field.vis, ctx, "field", diagnostics);
                }
            }
        }
        if ctx.crate_name != TARGET_CRATE
            || ctx.in_block
            || ctx.module_path.len() < 2
            || !is_facade(&ctx.module_path[0])
        {
            return;
        }
        let (ident, vis) = match item {
            Item::Mod(i) => (&i.ident, &i.vis),
            _ => match value_declaration(item).or_else(|| type_declaration(item)) {
                Some(pair) => pair,
                None => return,
            },
        };
        let public = matches!(vis, Visibility::Public(_));
        if !public && !is_crate_visibility(vis) {
            return;
        }
        let key = qualified(ctx.module_path, ident);
        let exported = ctx.visibility.exports.get(&key);
        if !exported.is_some_and(|scope| scope.contains(&Scope::new(vis, ctx.module_path))) {
            let required = if public { "pub" } else { "pub(crate)" };
            diagnostics.report(vis.span(), format_args!(
                "`crate::{}` needs a {required} re-export in facade `{}.rs` or narrower visibility",
                key.join("::"), ctx.module_path[0]
            ));
        }
    }

    fn check_use(&self, item: &ItemUse, ctx: &FileContext<'_>, _: &mut Diagnostics<'_>) {
        if cross_module(ctx) {
            ctx.visibility.production.borrow_mut().import(item, ctx);
        }
    }

    fn check_macro(&self, mac: &Macro, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        self.check_verbatim(&mac.tokens, ctx, diagnostics);
    }

    fn check_verbatim(&self, tokens: &TokenStream, ctx: &FileContext<'_>, _: &mut Diagnostics<'_>) {
        if cross_module(ctx) {
            let mut production = ctx.visibility.production.borrow_mut();
            scan_production_uses(tokens, &mut |import| production.import(import, ctx));
        }
    }

    fn check_impl(
        &self,
        item: &ItemImpl,
        ctx: &FileContext<'_>,
        diagnostics: &mut Diagnostics<'_>,
    ) {
        if item.trait_.is_some() {
            return;
        }
        let Some(owner) = nominal_path(&item.self_ty)
            .and_then(|path| ctx.visibility.owner(path, ctx.module_path))
        else {
            return;
        };
        for member in &item.items {
            let (vis, attrs) = match member {
                ImplItem::Fn(i) => (&i.vis, &i.attrs),
                ImplItem::Const(i) => (&i.vis, &i.attrs),
                ImplItem::Type(i) => (&i.vis, &i.attrs),
                _ => continue,
            };
            if !is_test_only(attrs) {
                owner.check_member(vis, ctx, "associated item", diagnostics);
            }
        }
    }
}

#[derive(Default)]
pub(super) struct VisibilityIndex {
    // The shared AST walker routes only live nodes to VisibilityHygiene.
    // Keep its observations separate from the immutable name index.
    production: RefCell<Production>,
    test_modules: BTreeSet<Key>,
    types: BTreeMap<Key, Scope>,
    aliases: BTreeSet<Key>,
    values: BTreeMap<Key, BTreeSet<String>>,
    imports: BTreeMap<Key, Key>,
    exports: BTreeMap<Key, Scope>,
}

impl VisibilityIndex {
    pub(super) fn finish(self, errors: &mut Vec<String>) {
        self.production.into_inner().check(errors);
    }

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

    pub(super) fn collect(&mut self, crate_name: &str, items: &[Item], module: &[String]) {
        let facade = crate_name == TARGET_CRATE && matches!(module, [name] if is_facade(name));
        let mut values = BTreeSet::new();
        for item in items {
            match item {
                // A gated external module can have an ordinary file name.
                Item::Mod(m) if m.content.is_none() && is_test_only(&m.attrs) => {
                    if !items.iter().any(|other| {
                        matches!(other, Item::Mod(live)
                        if live.ident == m.ident && !is_test_only(&live.attrs))
                    }) {
                        self.test_modules.insert(qualified(module, &m.ident));
                    }
                }
                _ if is_test_only(item_attrs(item)) => continue,
                Item::Use(import) if import.leading_colon.is_none() => {
                    self.collect_import(import, module, facade);
                }
                Item::Type(alias) => {
                    self.aliases.insert(qualified(module, &alias.ident));
                    if let Some(path) =
                        nominal_path(&alias.ty).filter(|p| p.leading_colon.is_none())
                    {
                        self.imports.insert(
                            qualified(module, &alias.ident),
                            local_path(module, &segments(path)),
                        );
                    }
                }
                _ => {
                    if let Some((name, _)) = value_declaration(item) {
                        values.insert(normalize_ident(&name.to_string()).to_owned());
                    } else if let Some((name, vis)) = type_declaration(item) {
                        self.types
                            .insert(qualified(module, name), Scope::new(vis, module));
                    }
                }
            }
        }
        self.values
            .entry(module.to_vec())
            .or_default()
            .extend(values);
    }

    fn collect_import(&mut self, import: &ItemUse, module: &[String], facade: bool) {
        let mut leaves = Vec::new();
        flatten_use_tree(&import.tree, &mut Vec::new(), &mut leaves);
        for leaf in leaves {
            if leaf.is_glob || leaf.is_anonymous {
                continue;
            }
            let path: Vec<_> = leaf
                .segments
                .iter()
                .map(|s| normalize_ident(s).to_owned())
                .collect();
            let Some(name) = path.last() else { continue };
            if facade && path.first().is_some_and(|s| s == "crate") && path.get(1) == module.first()
            {
                let target = path[1..].to_vec();
                if matches!(import.vis, Visibility::Public(_)) {
                    self.exports.insert(target, Scope::Public);
                } else if is_crate_visibility(&import.vis) {
                    self.exports.entry(target).or_insert(Scope::Crate);
                }
            }
            let mut key = module.to_vec();
            key.push(leaf.rename.unwrap_or_else(|| name.clone()));
            self.imports.insert(key, local_path(module, &path));
        }
    }

    fn owner(&self, path: &Path, module: &[String]) -> Option<&Scope> {
        if path.leading_colon.is_some() {
            return None;
        }
        let key = self.resolve(local_path(module, &segments(path)), false)?;
        self.types.get(&key)
    }

    fn resolve(&self, mut key: Vec<String>, stop_at_alias: bool) -> Option<Vec<String>> {
        // Resolve explicit imports (including renamed modules) and type aliases.
        // Bound the search even when scanning a cyclic, non-compiling fixture.
        for _ in 0..=self.imports.len() {
            if self.types.contains_key(&key) || (stop_at_alias && self.aliases.contains(&key)) {
                return Some(key);
            }
            let (len, target) = (1..=key.len())
                .rev()
                .find_map(|len| self.imports.get(&key[..len]).map(|target| (len, target)))?;
            key.splice(..len, target.iter().cloned());
        }
        None
    }
}

#[derive(Clone, PartialEq, Eq)]
enum Scope {
    Restricted(Vec<String>),
    Crate,
    Public,
}

impl Scope {
    fn new(vis: &Visibility, module: &[String]) -> Self {
        match vis {
            // An impl in a child can use pub(super) to reach a private
            // owner in its parent without exposing the member any further.
            Visibility::Inherited => Self::Restricted(module.to_vec()),
            Visibility::Public(_) => Self::Public,
            Visibility::Restricted(r) if r.path.is_ident("crate") => Self::Crate,
            Visibility::Restricted(r) => Self::Restricted(local_path(module, &segments(&r.path))),
        }
    }

    fn contains(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Public, _) => true,
            (Self::Crate, Self::Crate | Self::Restricted(_)) => true,
            (Self::Restricted(owner), Self::Restricted(child)) => child.starts_with(owner),
            _ => false,
        }
    }

    fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Public, _) | (_, Self::Public) => Self::Public,
            (Self::Crate, _) | (_, Self::Crate) => Self::Crate,
            (Self::Restricted(a), Self::Restricted(b)) => {
                let common = a.iter().zip(b).take_while(|(x, y)| x == y).count();
                if common == 0 {
                    Self::Crate
                } else {
                    Self::Restricted(a[..common].to_vec())
                }
            }
        }
    }

    fn check_member(
        &self,
        vis: &Visibility,
        ctx: &FileContext<'_>,
        kind: &str,
        diagnostics: &mut Diagnostics<'_>,
    ) {
        if matches!(vis, Visibility::Inherited) {
            return;
        }
        if !self.contains(&Self::new(vis, ctx.module_path)) {
            diagnostics.report(
                vis.span(),
                format_args!("{kind} visibility is wider than its owner"),
            );
        }
    }
}

fn value_declaration(item: &Item) -> Option<(&Ident, &Visibility)> {
    match item {
        Item::Const(i) => Some((&i.ident, &i.vis)),
        Item::Static(i) => Some((&i.ident, &i.vis)),
        Item::Fn(i) => Some((&i.sig.ident, &i.vis)),
        _ => None,
    }
}

fn qualified(module: &[String], name: &Ident) -> Vec<String> {
    let mut key = module.to_vec();
    key.push(normalize_ident(&name.to_string()).to_owned());
    key
}

fn segments(path: &Path) -> Vec<String> {
    path.segments
        .iter()
        .map(|s| normalize_ident(&s.ident.to_string()).to_owned())
        .collect()
}

fn local_path(module: &[String], path: &[String]) -> Vec<String> {
    let mut result = module.to_vec();
    for segment in path {
        match segment.as_str() {
            "crate" => result.clear(),
            "self" => {}
            "super" => {
                result.pop();
            }
            _ => result.push(segment.clone()),
        }
    }
    result
}

fn cross_module(ctx: &FileContext<'_>) -> bool {
    ctx.crate_name == TARGET_CRATE
        && ctx.crate_modules.len() > 1
        && !ctx
            .visibility
            .test_modules
            .iter()
            .any(|path| ctx.module_path.starts_with(path))
}

type Key = Vec<String>;

#[derive(Default)]
struct Production {
    declarations: BTreeMap<Key, (Scope, PathBuf, Span)>,
    required: BTreeMap<Key, Scope>,
    signatures: BTreeMap<Key, Vec<(Key, Scope)>>,
}

impl Production {
    fn item(&mut self, item: &Item, ctx: &FileContext<'_>, diagnostics: &Diagnostics<'_>) {
        let module = ctx.module_path;
        let owner = match item {
            Item::Impl(i) => {
                let resolve = |p: &Path| {
                    ctx.visibility
                        .resolve(local_path(module, &segments(p)), false)
                };
                nominal_path(&i.self_ty)
                    .and_then(resolve)
                    .or_else(|| i.trait_.as_ref().and_then(|(_, path, _)| resolve(path)))
            }
            _ => {
                let (ident, vis) = match item {
                    Item::Mod(i) if module.len() > 1 => (&i.ident, &i.vis),
                    _ => match value_declaration(item).or_else(|| type_declaration(item)) {
                        Some(pair) => pair,
                        None => return,
                    },
                };
                let key = qualified(module, ident);
                if matches!(vis, Visibility::Public(_)) {
                    self.widen(&key, &Scope::Public);
                } else if !module.is_empty() && matches!(vis, Visibility::Restricted(_)) {
                    self.declarations.insert(
                        key.clone(),
                        (
                            Scope::new(vis, module),
                            diagnostics.path.to_owned(),
                            vis.span(),
                        ),
                    );
                }
                if matches!(item, Item::Mod(_)) {
                    return;
                }
                Some(key)
            }
        };
        Signature {
            production: self,
            ctx,
            owner,
            limit: Scope::Public,
            inherited: matches!(
                item,
                Item::Enum(_)
                    | Item::Impl(ItemImpl {
                        trait_: Some(_),
                        ..
                    })
            ),
        }
        .visit_item(item);
    }

    fn import(&mut self, item: &ItemUse, ctx: &FileContext<'_>) {
        if item.leading_colon.is_some() || is_test_only(&item.attrs) {
            return;
        }
        let module = ctx.module_path;
        let access = Scope::Restricted(module.to_vec());
        let scope = Scope::new(&item.vis, module);
        let mut leaves = Vec::new();
        flatten_use_tree(&item.tree, &mut Vec::new(), &mut leaves);
        for leaf in leaves {
            let path: Vec<_> = leaf
                .segments
                .iter()
                .map(|s| normalize_ident(s).to_owned())
                .collect();
            let key = local_path(module, &path);
            // A re-export exposes the leaf. Only the importer needs to be
            // able to traverse the modules leading to it.
            for len in 1..key.len() {
                self.widen(&key[..len], &access);
            }
            self.widen(&key, &scope);
            if let Some(target) = ctx.visibility.resolve(key, true) {
                self.widen(&target, &scope);
            }
        }
    }

    fn widen(&mut self, key: &[String], scope: &Scope) -> bool {
        let Some((_, module)) = key.split_last() else {
            return false;
        };
        let required = self
            .required
            .entry(key.to_vec())
            .or_insert_with(|| Scope::Restricted(module.to_vec()));
        if required.contains(scope) {
            return false;
        }
        *required = required.join(scope);
        true
    }

    fn check(mut self, errors: &mut Vec<String>) {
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
            let needed = self
                .required
                .remove(&key)
                .unwrap_or_else(|| Scope::Restricted(module.to_vec()));
            if !declared.contains(&needed) || declared == needed {
                continue;
            }
            let Scope::Restricted(scope) = needed else {
                continue;
            };
            let name = key.join("::");
            let mut diagnostics = Diagnostics {
                path: &path,
                errors,
            };
            if scope == module {
                diagnostics.report(span, format_args!(
                    "item `crate::{name}` is only used within its own module or child submodules in production; make it private"
                ));
            } else {
                let ancestor = scope.join("::");
                let visibility = if scope.len() + 1 == module.len() {
                    "pub(super)".to_owned()
                } else {
                    format!("pub(in crate::{ancestor})")
                };
                diagnostics.report(span, format_args!(
                    "item `crate::{name}` is only used within `crate::{ancestor}` in production; narrow visibility to `{visibility}`"
                ));
            }
        }
    }
}

// Visit only the interface. A field or inherent member can expose a
// dependency no further than both its own visibility and its owner's.
struct Signature<'a, 'p> {
    production: &'p mut Production,
    ctx: &'a FileContext<'a>,
    limit: Scope,
    inherited: bool,
    owner: Option<Key>,
}

impl<'ast> Visit<'ast> for Signature<'_, '_> {
    // Serde generates calls in the annotated module. These paths do not
    // occur in a use tree and do not escape in the type's interface.
    fn visit_attribute(&mut self, attr: &'ast Attribute) {
        if !attr.path().is_ident("serde") {
            return;
        }
        let Ok(options) = attr.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
        else {
            return;
        };
        for option in options {
            let Meta::NameValue(pair) = option else {
                continue;
            };
            let Expr::Lit(value) = pair.value else {
                continue;
            };
            let Lit::Str(path) = value.lit else { continue };
            let Ok(path) = path.parse::<Path>() else {
                continue;
            };
            let module = self.ctx.module_path;
            let mut key = local_path(module, &segments(&path));
            let scope = Scope::Restricted(module.to_vec());
            if pair.path.is_ident("with") {
                for method in ["serialize", "deserialize"] {
                    key.push(method.to_owned());
                    self.production.widen(&key, &scope);
                    key.pop();
                }
            } else if pair.path.is_ident("serialize_with") || pair.path.is_ident("deserialize_with")
            {
                self.production.widen(&key, &scope);
            }
        }
    }

    fn visit_fn_arg(&mut self, arg: &'ast FnArg) {
        let attrs = match arg {
            FnArg::Typed(a) => &a.attrs,
            FnArg::Receiver(a) => &a.attrs,
        };
        if !is_test_only(attrs) {
            visit::visit_fn_arg(self, arg);
        }
    }

    fn visit_generic_param(&mut self, param: &'ast GenericParam) {
        let attrs = match param {
            GenericParam::Type(p) => &p.attrs,
            GenericParam::Lifetime(p) => &p.attrs,
            GenericParam::Const(p) => &p.attrs,
        };
        if !is_test_only(attrs) {
            visit::visit_generic_param(self, param);
        }
    }

    fn visit_visibility(&mut self, _: &Visibility) {}
    fn visit_block(&mut self, _: &Block) {}
    fn visit_expr(&mut self, _: &Expr) {}

    fn visit_path(&mut self, path: &'ast Path) {
        if path.leading_colon.is_none() {
            let key = local_path(self.ctx.module_path, &segments(path));
            if let Some(target) = self.ctx.visibility.resolve(key, true) {
                if let Some(owner) = &self.owner {
                    self.production
                        .signatures
                        .entry(owner.clone())
                        .or_default()
                        .push((target, self.limit.clone()));
                } else {
                    // Trait impl on a foreign owner.
                    self.production.widen(&target, &self.limit);
                }
            }
        }
        visit::visit_path(self, path);
    }

    fn visit_variant(&mut self, variant: &'ast Variant) {
        if !is_test_only(&variant.attrs) {
            visit::visit_variant(self, variant);
        }
    }

    fn visit_field(&mut self, field: &'ast Field) {
        if !is_test_only(&field.attrs) {
            if !self.inherited {
                self.limit = Scope::new(&field.vis, self.ctx.module_path);
            }
            visit::visit_field(self, field);
            self.limit = Scope::Public;
        }
    }

    fn visit_impl_item(&mut self, item: &'ast ImplItem) {
        let (vis, attrs) = match item {
            ImplItem::Fn(i) => (&i.vis, &i.attrs),
            ImplItem::Const(i) => (&i.vis, &i.attrs),
            ImplItem::Type(i) => (&i.vis, &i.attrs),
            _ => return,
        };
        if !is_test_only(attrs) {
            if !self.inherited {
                self.limit = Scope::new(vis, self.ctx.module_path);
            }
            visit::visit_impl_item(self, item);
            self.limit = Scope::Public;
        }
    }

    fn visit_trait_item(&mut self, item: &'ast TraitItem) {
        let attrs = match item {
            TraitItem::Fn(i) => &i.attrs,
            TraitItem::Const(i) => &i.attrs,
            TraitItem::Type(i) => &i.attrs,
            _ => return,
        };
        if !is_test_only(attrs) {
            visit::visit_trait_item(self, item);
        }
    }
}
