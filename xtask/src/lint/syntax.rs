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
            .filter_map(item_decl)
            .filter(|(_, _, kind)| !matches!(kind, DeclKind::Mod | DeclKind::Value))
            .map(|(name, vis, _)| (name, Section::visibility(vis)))
            .collect();
        let lookup = |path: &Path| {
            local_name(path, &ctx.module_path).and_then(|name| local.get(name).copied())
        };
        let mut current = Section::Mod;
        for item in items {
            let section = match item {
                _ if is_test_only(item_attrs(item)) => Section::Test,
                Item::Mod(module) if module.content.is_none() => Section::Mod,
                Item::ExternCrate(_) => Section::Mod,
                Item::Use(_) => Section::Use,
                Item::Impl(block) => {
                    if block.trait_.is_none() {
                        check_inherent_impl(&block.items, diag);
                    }
                    nominal_path(&block.self_ty)
                        .and_then(lookup)
                        .or_else(|| block.trait_.as_ref().and_then(|(_, path, _)| lookup(path)))
                        .unwrap_or(Section::Visible)
                }
                // Macros have textual scope and do not start the private section.
                _ => item_decl(item)
                    .map(|(_, vis, _)| Section::visibility(vis))
                    .unwrap_or_else(|| current.clamp(Section::Visible, Section::Private)),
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
                _ => "place externally visible items before private helpers (newspaper order)",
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
    Visible,
    Private,
    Test,
}

impl Section {
    fn visibility(vis: &Visibility) -> Self {
        match vis {
            Visibility::Inherited => Self::Private,
            _ => Self::Visible,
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

fn check_inherent_impl(items: &[ImplItem], diag: &mut Diagnostics) {
    let mut saw_test = false;
    let mut saw_private = false;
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
        if let ImplItem::Fn(method) = item {
            if matches!(method.vis, Visibility::Inherited) {
                saw_private = true;
            } else if saw_private {
                diag.report(
                    method.span(),
                    "place externally visible methods before private helpers (newspaper order)",
                );
            }
        }
    }
}
