// Copyright 2026 Everett Labs Developers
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

//! AST traversal that dispatches live nodes to lint rules, switching
//! `#[cfg(test)]`-only subtrees from `SourceScope::Production` to `SourceScope::Test`.

use proc_macro2::TokenStream;
use syn::Expr;
use syn::File;
use syn::Item;
use syn::Meta;
use syn::Path;
use syn::Stmt;
use syn::visit;
use syn::visit::Visit;

use crate::lint::CrateIndex;
use crate::lint::Diagnostics;
use crate::lint::Key;
use crate::lint::SourceScope;
use crate::lint::WorkspaceModules;
use crate::lint::ident_name;
use crate::lint::tokens::TokenEvent;
use crate::lint::tokens::scan_tokens;
use crate::lint_config::meta_list_args;

pub(super) struct Context<'a> {
    pub(super) index: &'a CrateIndex,
    pub(super) workspace_modules: &'a WorkspaceModules,
    pub(super) scope: SourceScope,
    pub(super) module_path: Key,
    pub(super) is_crate_root: bool,
    pub(super) in_block: bool,
    pub(super) in_visibility: bool,
    pub(super) source: &'a str,
}

impl Context<'_> {
    pub(super) fn crate_name(&self) -> &str {
        &self.index.crate_name
    }
}

pub(super) trait Rule {
    fn applies_to(&self, scope: SourceScope) -> bool {
        scope == SourceScope::Production
    }

    fn check_file(&self, _: &File, _: &Context, _: &mut Diagnostics) {}

    fn check_items(&self, _: &[Item], _: &Context, _: &mut Diagnostics) {}

    fn check_item(&self, _: &Item, _: &Context, _: &mut Diagnostics) {}

    fn check_expr(&self, _: &Expr, _: &Context, _: &mut Diagnostics) {}

    fn check_path(&self, _: &Path, _: &Context, _: &mut Diagnostics) {}

    fn check_token(&self, _: &TokenEvent, _: &Context, _: &mut Diagnostics) {}

    fn check_fn_arg(&self, _: &syn::FnArg, _: &Context, _: &mut Diagnostics) {}

    fn check_restricted(&self, _: &syn::VisRestricted, _: &Context, _: &mut Diagnostics) {}
}

pub(super) fn walk_file(file: &File, ctx: Context, rules: &[&dyn Rule], diag: &mut Diagnostics) {
    AstWalker { ctx, rules, diag }.visit_file(file);
}

macro_rules! enum_attrs {
    ($value:expr, $enum:ident :: { $($variant:ident),+ $(,)? }) => {
        match Some($value) {
            $(Some(syn::$enum::$variant(inner)) => Some(inner.attrs.as_slice()),)+
            _ => None,
        }
    };
}

pub(super) fn item_attrs(item: &Item) -> &[syn::Attribute] {
    enum_attrs!(item, Item::{
        Const, Enum, ExternCrate, Fn, ForeignMod, Impl, Macro, Mod, Static, Struct, Trait,
        TraitAlias, Type, Union, Use,
    })
    .unwrap_or_default()
}

// Only a required `test` predicate excludes an AST node from production builds.
pub(super) fn is_test_only(attrs: &[syn::Attribute]) -> bool {
    attrs
        .iter()
        .filter(|attr| attr.path().is_ident("cfg"))
        .filter_map(|attr| attr.parse_args().ok())
        .any(|meta| requires_test(&meta))
}

macro_rules! dispatch {
    ($walker:ident, $method:ident, $node:expr) => {
        for rule in $walker.rules {
            if rule.applies_to($walker.ctx.scope) {
                rule.$method($node, &$walker.ctx, $walker.diag);
            }
        }
    };
}

struct AstWalker<'a, 'b> {
    ctx: Context<'a>,
    rules: &'a [&'a dyn Rule],
    diag: &'a mut Diagnostics<'b>,
}

impl AstWalker<'_, '_> {
    fn gated(&mut self, test: bool, visit: impl FnOnce(&mut Self)) {
        let previous = self.ctx.scope;
        if test {
            self.ctx.scope = SourceScope::Test;
        }
        visit(self);
        self.ctx.scope = previous;
    }

    fn scan(&mut self, tokens: &TokenStream) {
        let outer = self.ctx.scope;
        scan_tokens(tokens, outer, &mut |event, scope| {
            self.ctx.scope = scope;
            dispatch!(self, check_token, &event);
        });
        self.ctx.scope = outer;
    }
}

// The default syn visitor descends through every node. Divert opaque tokens and
// restore the incoming scope after each attributed node.
macro_rules! visit_nodes {
    ($(
        $method:ident($ty:ident, $node:ident) $(::$opaque:ident)?
            => $test:expr $(, $hook:ident)? $(=> set $flag:ident)?;
    )+) => {
        $(
            fn $method(&mut self, $node: &'ast syn::$ty) {
                $(
                    if let syn::$ty::$opaque(tokens) = $node {
                        return self.scan(tokens);
                    }
                )?
                self.gated($test, |walker| {
                    $(dispatch!(walker, $hook, $node);)?
                    $(
                        let previous = walker.ctx.$flag;
                        walker.ctx.$flag = true;
                    )?
                    visit::$method(walker, $node);
                    $(walker.ctx.$flag = previous;)?
                });
            }
        )+
    };
}

impl<'ast> Visit<'ast> for AstWalker<'_, '_> {
    visit_nodes! {
        visit_block(Block, block) => false => set in_block;
        visit_vis_restricted(VisRestricted, vis) => false, check_restricted => set in_visibility;
        visit_stmt(Stmt, stmt) => match stmt {
            Stmt::Expr(expr, _) => stmt_expr_is_test_only(expr),
            _ => enum_attrs!(stmt, Stmt::{Local, Macro}).is_some_and(is_test_only),
        };
        visit_field(Field, field) => is_test_only(&field.attrs);
        visit_variant(Variant, variant) => is_test_only(&variant.attrs);
        visit_arm(Arm, arm) => is_test_only(&arm.attrs);
        visit_field_pat(FieldPat, field) => is_test_only(&field.attrs);
        visit_field_value(FieldValue, field) => is_test_only(&field.attrs);
        visit_path(Path, path) => false, check_path;
        visit_fn_arg(FnArg, arg) =>
            enum_attrs!(arg, FnArg::{Typed, Receiver}).is_some_and(is_test_only), check_fn_arg;
        visit_generic_param(GenericParam, param) =>
            enum_attrs!(param, GenericParam::{Lifetime, Type, Const}).is_some_and(is_test_only);
        visit_item(Item, item)::Verbatim => is_test_only(item_attrs(item)), check_item;
        visit_expr(Expr, expr)::Verbatim => expr_attrs(expr).is_some_and(is_test_only), check_expr;
        visit_impl_item(ImplItem, item)::Verbatim =>
            enum_attrs!(item, ImplItem::{Const, Fn, Type, Macro}).is_some_and(is_test_only);
        visit_trait_item(TraitItem, item)::Verbatim =>
            enum_attrs!(item, TraitItem::{Const, Fn, Type, Macro}).is_some_and(is_test_only);
        visit_foreign_item(ForeignItem, item)::Verbatim =>
            enum_attrs!(item, ForeignItem::{Fn, Static, Type, Macro}).is_some_and(is_test_only);
        visit_pat(Pat, pattern)::Verbatim => false;
        visit_type(Type, ty)::Verbatim => false;
        visit_type_param_bound(TypeParamBound, bound)::Verbatim => false;
    }

    fn visit_file(&mut self, file: &'ast File) {
        dispatch!(self, check_file, file);
        self.gated(is_test_only(&file.attrs), |walker| {
            dispatch!(walker, check_items, &file.items);
            visit::visit_file(walker, file);
        });
    }

    fn visit_item_mod(&mut self, module: &'ast syn::ItemMod) {
        for attr in &module.attrs {
            self.visit_attribute(attr);
        }
        self.visit_visibility(&module.vis);
        if let Some((_, items)) = &module.content {
            let previous = self.ctx.in_block;
            self.ctx.in_block = false;
            self.ctx.module_path.push(ident_name(&module.ident));
            dispatch!(self, check_items, items);
            for item in items {
                self.visit_item(item);
            }
            self.ctx.module_path.pop();
            self.ctx.in_block = previous;
        }
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        if let Some(last) = mac.path.segments.last() {
            dispatch!(self, check_token, &TokenEvent::MacroCall(&last.ident));
        }
        self.scan(&mac.tokens);
        visit::visit_macro(self, mac);
    }
}

fn stmt_expr_is_test_only(mut expr: &Expr) -> bool {
    while !expr_attrs(expr).is_some_and(is_test_only) {
        expr = match expr {
            Expr::Assign(inner) => &inner.left,
            Expr::Binary(inner) => &inner.left,
            Expr::Cast(inner) => &inner.expr,
            _ => return false,
        };
    }
    true
}

fn expr_attrs(expr: &Expr) -> Option<&[syn::Attribute]> {
    enum_attrs!(expr, Expr::{
        Array, Assign, Async, Await, Binary, Block, Break, Call, Cast, Closure, Const,
        Continue, Field, ForLoop, Group, If, Index, Infer, Let, Lit, Loop, Macro, Match,
        MethodCall, Paren, Path, Range, RawAddr, Reference, Repeat, Return, Struct, Try,
        TryBlock, Tuple, Unary, Unsafe, While, Yield,
    })
}

fn requires_test(meta: &Meta) -> bool {
    match meta {
        Meta::Path(path) => path.is_ident("test"),
        Meta::List(list) if list.path.is_ident("all") => {
            meta_list_args(meta).is_some_and(|items| items.iter().any(requires_test))
        }
        _ => false,
    }
}
