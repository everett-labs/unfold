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

//! Check declared visibility against the enclosing type and the domain facade.

use std::collections::BTreeMap;
use std::collections::BTreeSet;

use syn::Ident;
use syn::ImplItem;
use syn::Item;
use syn::ItemImpl;
use syn::ItemUse;
use syn::Path;
use syn::VisRestricted;
use syn::Visibility;
use syn::spanned::Spanned;

use crate::lint::Diagnostics;
use crate::lint::FileContext;
use crate::lint::Rule;
use crate::lint::SourceScope;
use crate::lint::flatten_use_tree;
use crate::lint::layers::TARGET_CRATE;
use crate::lint::layers::is_crate_visibility;
use crate::lint::layers::is_facade;
use crate::lint::tokens::normalize_ident;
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
    types: BTreeMap<Vec<String>, Scope>,
    aliases: BTreeSet<Vec<String>>,
    values: BTreeMap<Vec<String>, BTreeSet<String>>,
    imports: BTreeMap<Vec<String>, Vec<String>>,
    exports: BTreeMap<Vec<String>, Scope>,
}

impl VisibilityIndex {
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
        let mut key = local_path(module, &segments(path));
        // Resolve explicit imports (including renamed modules) and type aliases.
        // Bound the search even when scanning a cyclic, non-compiling fixture.
        for _ in 0..=self.imports.len() {
            if let Some(owner) = self.types.get(&key) {
                return Some(owner);
            }
            let (len, target) = (1..=key.len())
                .rev()
                .find_map(|len| self.imports.get(&key[..len]).map(|target| (len, target)))?;
            key.splice(..len, target.iter().cloned());
        }
        None
    }
}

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
