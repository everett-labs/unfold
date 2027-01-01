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

//! Prefer named records for wide tuples in production parameter types.

use syn::Expr;
use syn::FnArg;
use syn::ParenthesizedGenericArguments;
use syn::TypeBareFn;
use syn::TypeTuple;
use syn::visit;
use syn::visit::Visit;

use crate::lint::Diagnostics;
use crate::lint::FileContext;
use crate::lint::Rule;
use crate::lint::SourceScope;

pub(super) struct WideTupleParameters;

impl Rule for WideTupleParameters {
    fn applies_to(&self, scope: SourceScope) -> bool {
        scope == SourceScope::Production
    }

    fn check_fn_arg(&self, arg: &FnArg, _ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        if let FnArg::Typed(param) = arg {
            ParameterTypes { diagnostics }.visit_type(&param.ty);
        }
    }
}

struct ParameterTypes<'a, 'b> {
    diagnostics: &'a mut Diagnostics<'b>,
}

impl<'ast> Visit<'ast> for ParameterTypes<'_, '_> {
    fn visit_type_tuple(&mut self, tuple: &'ast TypeTuple) {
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
    fn visit_type_bare_fn(&mut self, _: &'ast TypeBareFn) {}

    fn visit_parenthesized_generic_arguments(&mut self, _: &'ast ParenthesizedGenericArguments) {}

    fn visit_expr(&mut self, _: &'ast Expr) {}
}
