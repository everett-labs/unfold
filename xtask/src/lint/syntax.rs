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

//! Single-file checks on syntax and item order.

use std::collections::BTreeMap;

use syn::Expr;
use syn::FnArg;
use syn::ImplItem;
use syn::Item;
use syn::ParenthesizedGenericArguments;
use syn::Path;
use syn::Visibility;
use syn::spanned::Spanned;
use syn::visit;
use syn::visit::Visit;

use crate::lint::DeclKind;
use crate::lint::Diagnostics;
use crate::lint::ident_name;
use crate::lint::item_decl;
use crate::lint::nominal_path;
use crate::lint::tokens::TokenEvent;
use crate::lint::walk::Context;
use crate::lint::walk::Rule;
use crate::lint::walk::is_test_only;
use crate::lint::walk::item_attrs;

pub(super) struct ForbiddenMacros;

impl Rule for ForbiddenMacros {
    fn check_token(&self, event: &TokenEvent, _: &Context, diag: &mut Diagnostics) {
        let TokenEvent::MacroCall(ident) = event else {
            return;
        };
        let name = ident_name(ident);
        if matches!(
            name.as_str(),
            "assert" | "assert_eq" | "assert_ne" | "panic" | "todo" | "unimplemented"
        ) {
            diag.report(ident.span(), format_args!("forbidden macro {name}!"));
        }
    }
}

pub(super) struct WideTupleParameters;

impl Rule for WideTupleParameters {
    fn check_fn_arg(&self, arg: &FnArg, _ctx: &Context, diag: &mut Diagnostics) {
        if let FnArg::Typed(param) = arg {
            ParameterTypes { diagnostics: diag }.visit_type(&param.ty);
        }
    }
}

pub(super) struct ItemLayout;

impl Rule for ItemLayout {
    fn check_items(&self, items: &[Item], ctx: &Context, diag: &mut Diagnostics) {
        // Resolve impls even when their declarations follow them.
        let local: BTreeMap<_, _> = items
            .iter()
            .filter(|item| !is_test_only(item_attrs(item)))
            .filter_map(|item| {
                let (name, vis, kind) = item_decl(item)?;
                match kind {
                    DeclKind::Mod | DeclKind::Value => None,
                    _ => Some((name, (Section::visibility(vis), item))),
                }
            })
            .collect();
        let mut current = Section::Mod;
        let mut adjacent = None;
        for item in items {
            // Only an impl for the same type can extend a declaration's group.
            let previous = adjacent.take();
            let section = match item {
                _ if is_test_only(item_attrs(item)) => Section::Test,
                Item::Mod(module) if module.content.is_none() => Section::Mod,
                Item::ExternCrate(_) => Section::Mod,
                Item::Use(_) => Section::Use,
                Item::Impl(block) => {
                    let name = nominal_path(&block.self_ty)
                        .and_then(|path| local_name(path, &ctx.module_path));
                    adjacent = previous.filter(|&ty| Some(ty) == name);
                    let target = name.and_then(|name| local.get(name));
                    let fallback = if let Some((_, path, _)) = &block.trait_ {
                        local_name(path, &ctx.module_path)
                            .and_then(|name| local.get(name))
                            .map_or(Section::Public, |&(section, _)| section)
                    } else {
                        let separated = adjacent.is_none()
                            && matches!(target, Some((_, Item::Struct(_) | Item::Enum(_))));
                        if let Some(name) = name.filter(|_| separated) {
                            diag.report(
                                block.impl_token.span,
                                format_args!(
                                    "place inherent impl `{name}` immediately after its type declaration"
                                ),
                            );
                        }
                        check_inherent_impl(&block.items, diag)
                    };
                    target.map_or(fallback, |&(section, _)| section)
                }
                _ => match item_decl(item) {
                    Some((name, vis, _)) => {
                        if matches!(item, Item::Struct(_) | Item::Enum(_)) {
                            adjacent = Some(name);
                        }
                        Section::visibility(vis)
                    }
                    // Macros have textual scope and do not start a narrower section.
                    None => current.clamp(Section::Public, Section::Private),
                },
            };

            if section >= current {
                current = section;
                continue;
            }

            let message = match (current, section) {
                (Section::Test, _) => "move #[cfg(test)] items to the end of the module",
                (_, Section::Mod) => {
                    "place external module declarations and extern crates before imports and other items"
                }
                (_, Section::Use) => "place imports before other items",
                _ => {
                    "order items by visibility (pub, pub(crate), pub(super) or restricted, private)"
                }
            };
            diag.report(item.span(), message);
        }
    }
}

struct ParameterTypes<'a, 'b> {
    diagnostics: &'a mut Diagnostics<'b>,
}

impl<'ast> Visit<'ast> for ParameterTypes<'_, '_> {
    fn visit_type_tuple(&mut self, tuple: &'ast syn::TypeTuple) {
        if tuple.elems.len() >= 4 {
            self.diagnostics.report(
                tuple.paren_token.span.open(),
                format_args!(
                    "use a named struct instead of a {}-element tuple in a parameter type",
                    tuple.elems.len()
                ),
            );
        }
        visit::visit_type_tuple(self, tuple);
    }

    // Callback signatures and const expressions describe no fields of this parameter.
    fn visit_type_bare_fn(&mut self, _: &'ast syn::TypeBareFn) {}

    fn visit_parenthesized_generic_arguments(&mut self, _: &ParenthesizedGenericArguments) {}

    fn visit_expr(&mut self, _: &'ast Expr) {}
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Section {
    Mod,
    Use,
    Public,
    Crate,
    Restricted,
    Private,
    Test,
}

impl Section {
    fn visibility(vis: &Visibility) -> Self {
        match vis {
            Visibility::Public(_) => Self::Public,
            Visibility::Restricted(r) if r.path.is_ident("crate") => Self::Crate,
            Visibility::Restricted(_) => Self::Restricted,
            Visibility::Inherited => Self::Private,
        }
    }
}

fn local_name<'a>(path: &'a Path, module: &[String]) -> Option<&'a syn::Ident> {
    if path.leading_colon.is_some() {
        return None;
    }
    let mut parts = path.segments.iter();
    let name = &parts.next_back()?.ident;
    match parts.next() {
        None => Some(name),
        Some(head) if head.ident == "self" && parts.next().is_none() => Some(name),
        Some(head) if head.ident == "crate" => {
            parts.map(|part| &part.ident).eq(module).then_some(name)
        }
        _ => None,
    }
}

fn check_inherent_impl(items: &[ImplItem], diag: &mut Diagnostics) -> Section {
    let mut saw_test = false;
    let mut current = Section::Public;
    let mut widest = Section::Private;
    for item in items {
        let attrs = enum_attrs!(item, ImplItem::{Const, Fn, Type, Macro});
        let Some(attrs) = attrs else { continue };
        if is_test_only(attrs) {
            saw_test = true;
            continue;
        }
        if saw_test {
            diag.report(
                item.span(),
                "move #[cfg(test)] items to the end of the inherent impl",
            );
        }
        let vis = match item {
            ImplItem::Const(item) => &item.vis,
            ImplItem::Fn(method) => &method.vis,
            ImplItem::Type(item) => &item.vis,
            _ => continue,
        };
        let section = Section::visibility(vis);
        widest = widest.min(section);
        if matches!(item, ImplItem::Fn(_)) {
            if section < current {
                diag.report(
                    item.span(),
                    "order methods by visibility (pub, pub(crate), pub(super) or restricted, private)",
                );
            }
            current = current.max(section);
        }
    }
    widest
}
