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

use std::collections::BTreeMap;
use std::collections::BTreeSet;

use syn::Arm;
use syn::Attribute;
use syn::Block;
use syn::Expr;
use syn::Field;
use syn::FieldPat;
use syn::FieldValue;
use syn::File;
use syn::FnArg;
use syn::ForeignItem;
use syn::GenericParam;
use syn::Ident;
use syn::ImplItem;
use syn::Item;
use syn::ItemMod;
use syn::ItemUse;
use syn::Macro;
use syn::Meta;
use syn::Pat;
use syn::Path;
use syn::Stmt;
use syn::Token;
use syn::TraitItem;
use syn::Type;
use syn::TypeParamBound;
use syn::Variant;
use syn::VisRestricted;
use syn::Visibility;
use syn::punctuated::Punctuated;
use syn::visit;
use syn::visit::Visit;

use crate::lint::Definitions;
use crate::lint::Diagnostics;
use crate::lint::FileContext;
use crate::lint::Rule;
use crate::lint::SourceScope;
use crate::lint::WorkspaceModules;
use crate::lint::tokens::normalize_ident;
use crate::lint::visibility::VisibilityIndex;

// References preserve locality. A local type nested in Vec<Local> does not
// make Vec local, nor does an associated type inherit its owner's locality.
pub(super) fn nominal_path(ty: &Type) -> Option<&Path> {
    match ty {
        Type::Reference(r) => nominal_path(&r.elem),
        Type::Group(g) => nominal_path(&g.elem),
        Type::Paren(p) => nominal_path(&p.elem),
        Type::Path(p) if p.qself.is_none() => Some(&p.path),
        _ => None,
    }
}

pub(super) fn type_declaration(item: &Item) -> Option<(&Ident, &Visibility)> {
    match item {
        Item::Struct(t) => Some((&t.ident, &t.vis)),
        Item::Enum(t) => Some((&t.ident, &t.vis)),
        Item::Union(t) => Some((&t.ident, &t.vis)),
        Item::Trait(t) => Some((&t.ident, &t.vis)),
        Item::TraitAlias(t) => Some((&t.ident, &t.vis)),
        Item::Type(t) => Some((&t.ident, &t.vis)),
        _ => None,
    }
}

pub(super) struct WalkInput<'a> {
    pub(super) crate_name: &'a str,
    pub(super) scope: SourceScope,
    pub(super) module_path: Vec<String>,
    pub(super) crate_modules: &'a BTreeSet<Vec<String>>,
    pub(super) workspace_modules: &'a WorkspaceModules,
    pub(super) visibility: &'a VisibilityIndex,
    pub(super) definitions: &'a BTreeMap<String, Definitions>,
    pub(super) root_reexports: &'a BTreeSet<String>,
    pub(super) source: &'a str,
    pub(super) rules: &'a [&'a dyn Rule],
}

pub(super) fn walk_file(file: &File, input: WalkInput<'_>, diagnostics: &mut Diagnostics<'_>) {
    AstWalker {
        crate_name: input.crate_name,
        scope: input.scope,
        in_block: false,
        in_visibility: false,
        is_crate_root: input.module_path.is_empty(),
        module_path: input.module_path,
        crate_modules: input.crate_modules,
        workspace_modules: input.workspace_modules,
        visibility: input.visibility,
        definitions: input.definitions,
        root_reexports: input.root_reexports,
        source: input.source,
        rules: input.rules,
        diagnostics,
    }
    .visit_file(file);
}

macro_rules! enum_attrs {
    ($value:expr, $enum:ident :: { $($variant:ident),+ $(,)? }) => {
        match $value {
            $($enum::$variant(inner) => Some(inner.attrs.as_slice()),)+
            _ => None,
        }
    };
}

pub(super) fn item_attrs(item: &Item) -> &[Attribute] {
    enum_attrs!(item, Item::{
        Const, Enum, ExternCrate, Fn, ForeignMod, Impl, Macro, Mod, Static, Struct, Trait,
        TraitAlias, Type, Union, Use,
    })
    .unwrap_or_default()
}

// Only a required `test` predicate excludes an AST node from production builds.
pub(super) fn is_test_only(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| {
        attr.path().is_ident("cfg")
            && attr
                .parse_args::<Meta>()
                .is_ok_and(|meta| requires_test(&meta))
    })
}

struct AstWalker<'a, 'b> {
    crate_name: &'a str,
    scope: SourceScope,
    in_block: bool,
    in_visibility: bool,
    is_crate_root: bool,
    module_path: Vec<String>,
    crate_modules: &'a BTreeSet<Vec<String>>,
    workspace_modules: &'a WorkspaceModules,
    visibility: &'a VisibilityIndex,
    definitions: &'a BTreeMap<String, Definitions>,
    root_reexports: &'a BTreeSet<String>,
    source: &'a str,
    rules: &'a [&'a dyn Rule],
    diagnostics: &'a mut Diagnostics<'b>,
}

impl AstWalker<'_, '_> {
    fn dispatch(
        &mut self,
        mut check: impl FnMut(&dyn Rule, &FileContext<'_>, &mut Diagnostics<'_>),
    ) {
        let ctx = FileContext {
            crate_name: self.crate_name,
            scope: self.scope,
            in_block: self.in_block,
            in_visibility: self.in_visibility,
            module_path: &self.module_path,
            is_crate_root: self.is_crate_root,
            crate_modules: self.crate_modules,
            workspace_modules: self.workspace_modules,
            visibility: self.visibility,
            definitions: self.definitions,
            root_reexports: self.root_reexports,
            source: self.source,
        };
        for rule in self.rules {
            if rule.applies_to(ctx.scope) {
                check(*rule, &ctx, self.diagnostics);
            }
        }
    }

    fn has_test_rules(&self) -> bool {
        self.rules
            .iter()
            .any(|rule| rule.applies_to(SourceScope::Test))
    }

    fn in_cfg_scope(&mut self, attrs: &[Attribute], visit_node: impl FnOnce(&mut Self)) {
        if self.scope == SourceScope::Production && is_test_only(attrs) {
            if !self.has_test_rules() {
                return;
            }
            self.scope = SourceScope::Test;
            visit_node(self);
            self.scope = SourceScope::Production;
        } else {
            visit_node(self);
        }
    }

    fn check_file(&mut self, file: &File) {
        self.dispatch(|rule, ctx, diagnostics| rule.check_file(file, ctx, diagnostics));
    }

    fn check_items(&mut self, items: &[Item]) {
        self.dispatch(|rule, ctx, diagnostics| rule.check_items(items, ctx, diagnostics));
    }

    fn check_verbatim_tokens(&mut self, tokens: &proc_macro2::TokenStream) {
        self.dispatch(|rule, ctx, diagnostics| rule.check_verbatim(tokens, ctx, diagnostics));
    }
}

macro_rules! visit_cfg_nodes {
    ($($method:ident($ty:ident)),+ $(,)?) => {
        $(
            fn $method(&mut self, node: &'ast $ty) {
                self.in_cfg_scope(&node.attrs, |this| visit::$method(this, node));
            }
        )+
    };
}

macro_rules! visit_cfg_enums {
    ($($method:ident($enum:ident) => { $($variant:ident),+ $(,)? }),+ $(,)?) => {
        $(
            fn $method(&mut self, node: &'ast $enum) {
                if let $enum::Verbatim(tokens) = node {
                    self.check_verbatim_tokens(tokens);
                } else if let Some(attrs) = enum_attrs!(node, $enum::{ $($variant),+ }) {
                    self.in_cfg_scope(attrs, |this| visit::$method(this, node));
                } else {
                    visit::$method(self, node);
                }
            }
        )+
    };
}

macro_rules! visit_verbatim {
    ($($method:ident($enum:ident)),+ $(,)?) => {
        $(
            fn $method(&mut self, node: &'ast $enum) {
                if let $enum::Verbatim(tokens) = node {
                    self.check_verbatim_tokens(tokens);
                } else {
                    visit::$method(self, node);
                }
            }
        )+
    };
}

impl<'ast> Visit<'ast> for AstWalker<'_, '_> {
    visit_cfg_nodes!(
        visit_field(Field),
        visit_variant(Variant),
        visit_arm(Arm),
        visit_field_pat(FieldPat),
        visit_field_value(FieldValue),
    );

    fn visit_item(&mut self, item: &'ast Item) {
        if let Item::Verbatim(tokens) = item {
            self.check_verbatim_tokens(tokens);
        } else {
            self.in_cfg_scope(item_attrs(item), |this| {
                this.dispatch(|rule, ctx, diagnostics| rule.check_item(item, ctx, diagnostics));
                visit::visit_item(this, item);
            });
        }
    }

    visit_cfg_enums!(
        visit_impl_item(ImplItem) => { Const, Fn, Type, Macro },
        visit_trait_item(TraitItem) => { Const, Fn, Type, Macro },
        visit_foreign_item(ForeignItem) => { Fn, Static, Type, Macro },
    );

    visit_verbatim!(
        visit_pat(Pat),
        visit_type(Type),
        visit_type_param_bound(TypeParamBound),
    );

    fn visit_file(&mut self, file: &'ast File) {
        self.check_file(file);
        self.in_cfg_scope(&file.attrs, |this| {
            this.check_items(&file.items);
            visit::visit_file(this, file);
        });
    }

    fn visit_block(&mut self, block: &'ast Block) {
        let prev = self.in_block;
        self.in_block = true;
        visit::visit_block(self, block);
        self.in_block = prev;
    }

    fn visit_item_impl(&mut self, item: &'ast syn::ItemImpl) {
        self.dispatch(|rule, ctx, diagnostics| rule.check_impl(item, ctx, diagnostics));
        visit::visit_item_impl(self, item);
    }

    fn visit_item_mod(&mut self, item: &'ast ItemMod) {
        self.dispatch(|rule, ctx, diagnostics| rule.check_mod(item, ctx, diagnostics));
        // A module declaration's visibility is relative to the enclosing module.
        for attr in &item.attrs {
            self.visit_attribute(attr);
        }
        self.visit_visibility(&item.vis);
        let prev_in_block = self.in_block;
        self.in_block = false;
        self.module_path
            .push(normalize_ident(&item.ident.to_string()).to_owned());
        if let Some((_, items)) = &item.content {
            self.check_items(items);
            for child in items {
                self.visit_item(child);
            }
        }
        self.module_path.pop();
        self.in_block = prev_in_block;
    }

    fn visit_item_use(&mut self, item: &'ast ItemUse) {
        self.dispatch(|rule, ctx, diagnostics| rule.check_use(item, ctx, diagnostics));
        visit::visit_item_use(self, item);
    }

    fn visit_vis_restricted(&mut self, vis: &'ast VisRestricted) {
        self.dispatch(|rule, ctx, diagnostics| rule.check_restricted(vis, ctx, diagnostics));
        let prev = self.in_visibility;
        self.in_visibility = true;
        visit::visit_vis_restricted(self, vis);
        self.in_visibility = prev;
    }

    fn visit_path(&mut self, path: &'ast Path) {
        self.dispatch(|rule, ctx, diagnostics| rule.check_path(path, ctx, diagnostics));
        visit::visit_path(self, path);
    }

    fn visit_fn_arg(&mut self, arg: &'ast FnArg) {
        let attrs = match arg {
            FnArg::Receiver(inner) => &inner.attrs,
            FnArg::Typed(inner) => &inner.attrs,
        };
        self.in_cfg_scope(attrs, |this| {
            this.dispatch(|rule, ctx, diagnostics| rule.check_fn_arg(arg, ctx, diagnostics));
            visit::visit_fn_arg(this, arg);
        });
    }

    fn visit_generic_param(&mut self, param: &'ast GenericParam) {
        let attrs = match param {
            GenericParam::Lifetime(inner) => &inner.attrs,
            GenericParam::Type(inner) => &inner.attrs,
            GenericParam::Const(inner) => &inner.attrs,
        };
        self.in_cfg_scope(attrs, |this| visit::visit_generic_param(this, param));
    }

    fn visit_stmt(&mut self, stmt: &'ast Stmt) {
        match stmt {
            Stmt::Local(local) => {
                self.in_cfg_scope(&local.attrs, |this| visit::visit_stmt(this, stmt));
            }
            Stmt::Macro(mac) => {
                self.in_cfg_scope(&mac.attrs, |this| visit::visit_stmt(this, stmt));
            }
            // `syn` pushes outer statement attributes on `Assign`/`Binary`/`Cast`
            // down onto the leftmost operand expression.
            Stmt::Expr(expr, _)
                if self.scope == SourceScope::Production && stmt_expr_is_test_only(expr) =>
            {
                if self.has_test_rules() {
                    self.scope = SourceScope::Test;
                    visit::visit_stmt(self, stmt);
                    self.scope = SourceScope::Production;
                }
            }
            _ => visit::visit_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &'ast Expr) {
        if let Expr::Verbatim(tokens) = expr {
            self.check_verbatim_tokens(tokens);
        } else if let Some(attrs) = expr_attrs(expr) {
            self.in_cfg_scope(attrs, |this| visit::visit_expr(this, expr));
        } else {
            visit::visit_expr(self, expr);
        }
    }

    fn visit_macro(&mut self, mac: &'ast Macro) {
        self.dispatch(|rule, ctx, diagnostics| rule.check_macro(mac, ctx, diagnostics));
        visit::visit_macro(self, mac);
    }
}

fn stmt_expr_is_test_only(mut expr: &Expr) -> bool {
    loop {
        if expr_attrs(expr).is_some_and(is_test_only) {
            return true;
        }
        expr = match expr {
            Expr::Assign(e) => &e.left,
            Expr::Binary(e) => &e.left,
            Expr::Cast(e) => &e.expr,
            _ => return false,
        };
    }
}

fn expr_attrs(expr: &Expr) -> Option<&[Attribute]> {
    enum_attrs!(
        expr,
        Expr::{
            Array, Assign, Async, Await, Binary, Block, Break, Call, Cast, Closure, Const,
            Continue, Field, ForLoop, Group, If, Index, Infer, Let, Lit, Loop, Macro, Match,
            MethodCall, Paren, Path, Range, RawAddr, Reference, Repeat, Return, Struct, Try,
            TryBlock, Tuple, Unary, Unsafe, While, Yield,
        }
    )
}

fn requires_test(meta: &Meta) -> bool {
    match meta {
        Meta::Path(path) => path.is_ident("test"),
        Meta::List(list) if list.path.is_ident("all") => list
            .parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
            .is_ok_and(|items| items.iter().any(requires_test)),
        _ => false,
    }
}
