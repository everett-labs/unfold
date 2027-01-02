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
use std::collections::HashMap;
use std::collections::hash_map::Entry;

use syn::BinOp;
use syn::Expr;
use syn::FnArg;
use syn::GenericParam;
use syn::ImplItem;
use syn::Item;
use syn::ItemImpl;
use syn::ParenthesizedGenericArguments;
use syn::Path;
use syn::UnOp;
use syn::Visibility;
use syn::WherePredicate;
use syn::fold::Fold;
use syn::spanned::Spanned;
use syn::visit;
use syn::visit::Visit;

use crate::lint::DeclKind;
use crate::lint::Diagnostics;
use crate::lint::ident_name;
use crate::lint::item_decl;
use crate::lint::nominal_path;
use crate::lint::path_segments;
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

pub(super) struct SafeFloatClamp;

impl Rule for SafeFloatClamp {
    fn check_expr(&self, expr: &Expr, _ctx: &Context, diag: &mut Diagnostics) {
        let (span, lo, hi) = match expr {
            Expr::MethodCall(call) if call.method == "clamp" && call.args.len() == 2 => {
                (call.method.span(), &call.args[0], &call.args[1])
            }
            Expr::Call(call) if call.args.len() == 3 => {
                let Expr::Path(path) = call.func.as_ref() else {
                    return;
                };
                let is_qualified = path.qself.is_some() || path.path.segments.len() >= 2;
                let Some(last) = path
                    .path
                    .segments
                    .last()
                    .filter(|seg| is_qualified && seg.ident == "clamp")
                else {
                    return;
                };
                (last.ident.span(), &call.args[1], &call.args[2])
            }
            _ => return,
        };
        if is_static_bound(lo) && is_static_bound(hi) {
            return;
        }
        diag.report(
            span,
            "avoid dynamic two-argument `.clamp(lo, hi)` in production code \
             (panics if `lo > hi` or either bound is `NaN`); use `unfold_math::clamp_to` \
             or a validated bounds type",
        );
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
        const TESTS_LAST: &str = "move #[cfg(test)] items to the end of the module";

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
        let mut inherent = HashMap::new();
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
                    let target = name.and_then(|name| local.get(name));
                    let decl = target.map(|&(section, _)| section);
                    let section = if let Some((_, path, _)) = &block.trait_ {
                        decl.or_else(|| {
                            let name = local_name(path, &ctx.module_path)?;
                            local.get(name).map(|&(section, _)| section)
                        })
                        .unwrap_or(Section::Public)
                    } else if let Some(section) =
                        inherent_section(block, name, decl, &mut inherent, diag)
                    {
                        section
                    } else {
                        // A rejected block can still extend its own declaration group.
                        adjacent = previous.filter(|&ty| Some(ty) == name);
                        if current == Section::Test {
                            diag.report(item.span(), TESTS_LAST);
                        }
                        continue;
                    };

                    if Some(section) == decl {
                        adjacent = previous.filter(|&ty| Some(ty) == name);
                        let separated = block.trait_.is_none()
                            && adjacent.is_none()
                            && matches!(target, Some((_, Item::Struct(_) | Item::Enum(_))));
                        if let Some(name) = name.filter(|_| separated) {
                            diag.report(
                                block.impl_token.span,
                                format_args!(
                                    "place inherent impl `{name}` immediately after its type declaration"
                                ),
                            );
                        }
                    }
                    section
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
                (Section::Test, _) => TESTS_LAST,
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

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum InherentKind {
    Plain,
    Export,
}

impl InherentKind {
    fn of(block: &ItemImpl) -> Self {
        for attr in &block.attrs {
            let Some(part) = attr.path().segments.last() else {
                continue;
            };
            if part.ident == "pymethods" || part.ident == "wasm_bindgen" {
                return Self::Export;
            }
        }
        Self::Plain
    }
}

#[derive(PartialEq, Eq, Hash)]
struct InherentKey {
    kind: InherentKind,
    target: Path,
    params: Vec<GenericParam>,
    predicates: Vec<WherePredicate>,
    cfg: Vec<syn::Attribute>,
}

impl InherentKey {
    fn new(block: &ItemImpl, path: &Path, local: bool, kind: InherentKind) -> Self {
        // Strip self:: or crate::module:: while keeping the type's arguments.
        let target = if local {
            Path {
                leading_colon: None,
                segments: path.segments.last().cloned().into_iter().collect(),
            }
        } else {
            path.clone()
        };
        // Number lifetimes by first use in the target, then reuse those names in bounds.
        let mut normalize = NormalizeLifetimes::default();
        let target = normalize.fold_path(target);
        let params = block
            .generics
            .params
            .iter()
            .filter(|param| !matches!(param, GenericParam::Lifetime(lt) if lt.bounds.is_empty()))
            .map(|param| normalize.fold_generic_param(param.clone()))
            .collect();
        let predicates = block
            .generics
            .where_clause
            .iter()
            .flat_map(|clause| &clause.predicates)
            .map(|pred| normalize.fold_where_predicate(pred.clone()))
            .collect();
        let cfg = block
            .attrs
            .iter()
            .filter(|attr| attr.path().is_ident("cfg"))
            .cloned()
            .collect();
        Self {
            kind,
            target,
            params,
            predicates,
            cfg,
        }
    }
}

#[derive(Default)]
struct NormalizeLifetimes {
    named: HashMap<syn::Ident, syn::Lifetime>,
    next: usize,
}

impl Fold for NormalizeLifetimes {
    fn fold_lifetime(&mut self, lifetime: syn::Lifetime) -> syn::Lifetime {
        if lifetime.ident == "static" {
            return lifetime;
        }
        if let Some(name) = self.named.get(&lifetime.ident) {
            return name.clone();
        }
        let name = syn::Lifetime::new(&format!("'_{}", self.next), lifetime.span());
        self.next += 1;
        // Each anonymous lifetime denotes a fresh parameter.
        if lifetime.ident != "_" {
            self.named.insert(lifetime.ident, name.clone());
        }
        name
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

fn inherent_section(
    block: &ItemImpl,
    name: Option<&syn::Ident>,
    decl: Option<Section>,
    seen: &mut HashMap<InherentKey, Section>,
    diag: &mut Diagnostics,
) -> Option<Section> {
    let (widest, narrowest) = check_inherent_impl(&block.items, diag);
    let kind = InherentKind::of(block);
    // Both ends of a split must reflect the visibility of the type itself.
    let (widest, narrowest) = match (kind, decl) {
        (InherentKind::Plain, Some(d)) => (widest.max(d), narrowest.max(d)),
        (InherentKind::Plain, None) => (widest, narrowest),
        // Exported methods can be syntactically private in Rust.
        (InherentKind::Export, _) => {
            let section = decl.unwrap_or(Section::Public);
            (section, section)
        }
    };
    let Some(path) = nominal_path(&block.self_ty) else {
        return Some(widest);
    };
    let key = InherentKey::new(block, path, name.is_some(), kind);
    let previous = match seen.entry(key) {
        Entry::Vacant(entry) => {
            // Place the primary block with its type, but reserve its full member range.
            entry.insert(narrowest);
            return Some(decl.unwrap_or(widest));
        }
        Entry::Occupied(mut entry) => entry.insert(narrowest.max(*entry.get())),
    };
    if kind == InherentKind::Export || widest <= previous {
        let name = name.map_or_else(|| path_segments(path).join("::"), ident_name);
        let message = match kind {
            InherentKind::Export => format!("duplicate export inherent impl `{name}`"),
            InherentKind::Plain => format!(
                "split inherent impl `{name}` only into strictly narrower visibility blocks"
            ),
        };
        diag.report(block.impl_token.span, message);
        if decl.is_some() {
            return None;
        }
    }
    Some(widest)
}

fn check_inherent_impl(items: &[ImplItem], diag: &mut Diagnostics) -> (Section, Section) {
    let mut saw_test = false;
    let mut current = Section::Public;
    let mut widest = Section::Private;
    let mut narrowest = Section::Public;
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
        narrowest = narrowest.max(section);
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
    // With no production members, both ends default to private.
    (widest, narrowest.max(widest))
}

fn is_static_bound(expr: &Expr) -> bool {
    match expr {
        Expr::Lit(_) => true,
        Expr::Paren(inner) => is_static_bound(&inner.expr),
        Expr::Group(inner) => is_static_bound(&inner.expr),
        Expr::Cast(inner) => is_static_bound(&inner.expr),
        Expr::Unary(inner) if matches!(inner.op, UnOp::Neg(_) | UnOp::Not(_)) => {
            is_static_bound(&inner.expr)
        }
        Expr::Binary(inner)
            if matches!(
                inner.op,
                BinOp::Add(_) | BinOp::Sub(_) | BinOp::Mul(_) | BinOp::Div(_)
            ) =>
        {
            is_static_bound(&inner.left) && is_static_bound(&inner.right)
        }
        Expr::Path(path) => path.path.segments.last().is_some_and(|last| {
            let name = ident_name(&last.ident);
            if name == "NAN" {
                return false;
            }
            let is_const = name.chars().any(|c| c.is_ascii_uppercase())
                && name
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');
            let is_variant =
                path.path.segments.len() >= 2 && name.starts_with(|c: char| c.is_ascii_uppercase());
            is_const || is_variant
        }),
        Expr::Call(call) if call.args.len() == 1 => {
            let is_primitive_from = match call.func.as_ref() {
                Expr::Path(path) if path.qself.is_none() && path.path.segments.len() == 2 => {
                    let ty = ident_name(&path.path.segments[0].ident);
                    let method = ident_name(&path.path.segments[1].ident);
                    method == "from"
                        && matches!(
                            ty.as_str(),
                            "i8" | "i16"
                                | "i32"
                                | "i64"
                                | "i128"
                                | "isize"
                                | "u8"
                                | "u16"
                                | "u32"
                                | "u64"
                                | "u128"
                                | "usize"
                                | "f32"
                                | "f64"
                        )
                }
                _ => false,
            };
            is_primitive_from && is_static_bound(&call.args[0])
        }
        _ => false,
    }
}
