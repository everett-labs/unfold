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

//! AST traversal that dispatches live nodes to lint rules, pruning
//! `#[cfg(test)]`-only subtrees when walking `SourceScope::Production`.

use syn::Arm;
use syn::Attribute;
use syn::Expr;
use syn::Field;
use syn::FieldPat;
use syn::FieldValue;
use syn::File;
use syn::FnArg;
use syn::ForeignItem;
use syn::GenericParam;
use syn::ImplItem;
use syn::Item;
use syn::Macro;
use syn::Meta;
use syn::Pat;
use syn::Stmt;
use syn::Token;
use syn::TraitItem;
use syn::Type;
use syn::TypeParamBound;
use syn::Variant;
use syn::punctuated::Punctuated;
use syn::visit;
use syn::visit::Visit;

use super::Diagnostics;
use super::Rule;
use super::SourceScope;

pub(super) fn walk_file(
    file: &File,
    scope: SourceScope,
    rules: &[&dyn Rule],
    diagnostics: &mut Diagnostics<'_>,
) {
    AstWalker {
        prune_cfg_test: scope == SourceScope::Production,
        rules,
        diagnostics,
    }
    .visit_file(file);
}

struct AstWalker<'a, 'b> {
    prune_cfg_test: bool,
    rules: &'a [&'a dyn Rule],
    diagnostics: &'a mut Diagnostics<'b>,
}

impl AstWalker<'_, '_> {
    fn should_prune(&self, attrs: &[Attribute]) -> bool {
        self.prune_cfg_test && is_test_only(attrs)
    }
}

macro_rules! enum_attrs {
    ($value:expr, $enum:ident :: { $($variant:ident),+ $(,)? }) => {
        match $value {
            $($enum::$variant(inner) => Some(inner.attrs.as_slice()),)+
            _ => None,
        }
    };
}

macro_rules! visit_cfg_nodes {
    ($($method:ident($ty:ident)),+ $(,)?) => {
        $(
            fn $method(&mut self, node: &'ast $ty) {
                if !self.should_prune(&node.attrs) {
                    visit::$method(self, node);
                }
            }
        )+
    };
}

macro_rules! visit_cfg_enums {
    ($($method:ident($enum:ident) => { $($variant:ident),+ $(,)? }),+ $(,)?) => {
        $(
            fn $method(&mut self, node: &'ast $enum) {
                if let $enum::Verbatim(tokens) = node {
                    for rule in self.rules {
                        rule.check_verbatim(tokens, self.diagnostics);
                    }
                } else if !enum_attrs!(node, $enum::{ $($variant),+ })
                    .is_some_and(|attrs| self.should_prune(attrs))
                {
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
                    for rule in self.rules {
                        rule.check_verbatim(tokens, self.diagnostics);
                    }
                } else {
                    visit::$method(self, node);
                }
            }
        )+
    };
}

impl<'ast> Visit<'ast> for AstWalker<'_, '_> {
    visit_cfg_nodes!(
        visit_file(File),
        visit_field(Field),
        visit_variant(Variant),
        visit_arm(Arm),
        visit_field_pat(FieldPat),
        visit_field_value(FieldValue),
    );

    visit_cfg_enums!(
        visit_item(Item) => {
            Const, Enum, ExternCrate, Fn, ForeignMod, Impl, Macro, Mod, Static, Struct, Trait,
            TraitAlias, Type, Union, Use,
        },
        visit_impl_item(ImplItem) => { Const, Fn, Type, Macro },
        visit_trait_item(TraitItem) => { Const, Fn, Type, Macro },
        visit_foreign_item(ForeignItem) => { Fn, Static, Type, Macro },
    );

    visit_verbatim!(
        visit_pat(Pat),
        visit_type(Type),
        visit_type_param_bound(TypeParamBound),
    );

    fn visit_fn_arg(&mut self, arg: &'ast FnArg) {
        let attrs = match arg {
            FnArg::Receiver(inner) => &inner.attrs,
            FnArg::Typed(inner) => &inner.attrs,
        };
        if !self.should_prune(attrs) {
            visit::visit_fn_arg(self, arg);
        }
    }

    fn visit_generic_param(&mut self, param: &'ast GenericParam) {
        let attrs = match param {
            GenericParam::Lifetime(inner) => &inner.attrs,
            GenericParam::Type(inner) => &inner.attrs,
            GenericParam::Const(inner) => &inner.attrs,
        };
        if !self.should_prune(attrs) {
            visit::visit_generic_param(self, param);
        }
    }

    fn visit_stmt(&mut self, stmt: &'ast Stmt) {
        match stmt {
            Stmt::Local(local) if self.should_prune(&local.attrs) => return,
            Stmt::Macro(mac) if self.should_prune(&mac.attrs) => return,
            // `syn` pushes outer statement attributes on `Assign`/`Binary`/`Cast`
            // down onto the leftmost operand expression.
            Stmt::Expr(expr, _) if self.prune_cfg_test && stmt_expr_is_test_only(expr) => return,
            _ => {}
        }
        visit::visit_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &'ast Expr) {
        if let Expr::Verbatim(tokens) = expr {
            for rule in self.rules {
                rule.check_verbatim(tokens, self.diagnostics);
            }
        } else if !expr_attrs(expr).is_some_and(|attrs| self.should_prune(attrs)) {
            visit::visit_expr(self, expr);
        }
    }

    fn visit_macro(&mut self, mac: &'ast Macro) {
        for rule in self.rules {
            rule.check_macro(mac, self.diagnostics);
        }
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

// Only a required `test` predicate excludes an AST node from production builds.
fn is_test_only(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| {
        attr.path().is_ident("cfg")
            && attr
                .parse_args::<Meta>()
                .is_ok_and(|meta| requires_test(&meta))
    })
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
