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

//! Policy forbidding panicking assertion and placeholder macros in production code.

use proc_macro2::Ident;
use proc_macro2::Spacing;
use proc_macro2::TokenStream;
use proc_macro2::TokenTree;
use syn::Macro;

use crate::lint::Diagnostics;
use crate::lint::FileContext;
use crate::lint::Rule;
use crate::lint::SourceScope;

pub(super) struct ForbiddenMacros;

impl Rule for ForbiddenMacros {
    fn applies_to(&self, scope: SourceScope) -> bool {
        scope == SourceScope::Production
    }
    fn check_macro(&self, mac: &Macro, _ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        if let Some(segment) = mac.path.segments.last() {
            check_macro_ident(&segment.ident, diagnostics);
        }
        for_each_macro(&mac.tokens, &mut |ident| {
            check_macro_ident(ident, diagnostics)
        });
    }

    fn check_verbatim(
        &self,
        tokens: &TokenStream,
        _ctx: &FileContext<'_>,
        diagnostics: &mut Diagnostics<'_>,
    ) {
        for_each_macro(tokens, &mut |ident| check_macro_ident(ident, diagnostics));
    }
}

fn check_macro_ident(ident: &Ident, diagnostics: &mut Diagnostics<'_>) {
    let raw = ident.to_string();
    let name = raw.strip_prefix("r#").unwrap_or(&raw);
    if is_forbidden_macro(name) {
        diagnostics.report(ident.span(), format_args!("forbidden macro {name}!"));
    }
}

// Inspect unexpanded macro bodies (such as `macro_rules!` templates or
// wrapper macros) for user-written forbidden macro invocations.
pub(super) fn for_each_macro(tokens: &TokenStream, visit: &mut impl FnMut(&Ident)) {
    let trees: Vec<TokenTree> = tokens.clone().into_iter().collect();
    for i in 0..trees.len() {
        match &trees[i] {
            TokenTree::Ident(ident) => match (trees.get(i + 1), trees.get(i + 2)) {
                (Some(TokenTree::Punct(bang)), Some(TokenTree::Group(_)))
                    if bang.as_char() == '!' && bang.spacing() == Spacing::Alone =>
                {
                    visit(ident);
                }
                _ => {}
            },
            TokenTree::Group(group) => for_each_macro(&group.stream(), visit),
            TokenTree::Punct(_) | TokenTree::Literal(_) => {}
        }
    }
}

fn is_forbidden_macro(name: &str) -> bool {
    matches!(
        name,
        "assert" | "assert_eq" | "assert_ne" | "panic" | "todo" | "unimplemented"
    )
}
