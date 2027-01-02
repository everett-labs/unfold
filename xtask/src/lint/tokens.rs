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

//! Shared token-stream scanner for macro bodies and verbatim AST fragments.

use proc_macro2::Delimiter;
use proc_macro2::Group;
use proc_macro2::Ident;
use proc_macro2::Spacing;
use proc_macro2::Span;
use proc_macro2::TokenStream;
use proc_macro2::TokenTree;
use proc_macro2::TokenTree::Group as Delimited;
use proc_macro2::TokenTree::Ident as Word;
use proc_macro2::TokenTree::Punct;
use syn::Attribute;
use syn::parse::Parser;

use crate::lint::SourceScope;
use crate::lint::ident_name;
use crate::lint::walk::is_test_only;

pub(super) struct ScannedSegment {
    pub(super) name: String,
    pub(super) span: Span,
}

impl From<&Ident> for ScannedSegment {
    fn from(ident: &Ident) -> Self {
        Self {
            name: ident_name(ident),
            span: ident.span(),
        }
    }
}

pub(super) struct ScannedPath {
    pub(super) in_visibility: bool,
    pub(super) leading_colon: bool,
    pub(super) preceded_by_dollar: bool,
    pub(super) segments: Vec<ScannedSegment>,
}

pub(super) enum TokenEvent<'a> {
    Impl(&'a syn::ItemImpl),
    MacroCall(&'a Ident),
    Use {
        item: &'a syn::ItemUse,
        dollar_crate: bool,
    },
    UnparsedExport(Span),
    Ident(&'a ScannedSegment),
    Path(&'a ScannedPath),
}

pub(super) fn scan_tokens(tokens: &TokenStream, scope: SourceScope, emit: &mut Emit) {
    scan_group(tokens, scope, false, emit);
}

type Emit<'a> = dyn FnMut(TokenEvent<'_>, SourceScope) + 'a;

fn scan_group(tokens: &TokenStream, scope: SourceScope, in_visibility: bool, emit: &mut Emit) {
    let trees: Vec<_> = tokens.clone().into_iter().collect();
    let mut cursor = 0;

    while cursor < trees.len() {
        let (before, rest) = trees.split_at(cursor);
        cursor += 1;

        // A path may already have consumed the macro's name. Recognize the call at the bang.
        match (before, rest) {
            ([.., Word(ident)], [Punct(bang), Delimited(_), ..])
                if bang.as_char() == '!' && bang.spacing() == Spacing::Alone =>
            {
                emit(TokenEvent::MacroCall(ident), scope);
            }
            _ => {}
        }

        if let Delimited(group) = &rest[0] {
            let nested = group.stream();
            let restricted = group.delimiter() == Delimiter::Parenthesis
                && matches!(before, [.., Word(ident)] if ident == "pub")
                && matches!(nested.clone().into_iter().next(), Some(Word(ident)) if ident == "in");
            let nested_scope = group_scope(scope, before, group);
            scan_group(&nested, nested_scope, restricted, emit);
            continue;
        }
        if single_dot(before) {
            continue;
        }

        let preceded_by_dollar = before.last().is_some_and(|token| punct(token, '$'));
        if let Some(prefix) = use_prefix(rest).filter(|_| !preceded_by_dollar) {
            if let Some((item, dollar_crate, consumed)) = parse_use(before, rest, prefix) {
                let item_scope = attributed_scope(scope, &item.attrs);
                if let [_, Delimited(visibility)] = &rest[..prefix] {
                    scan_group(&visibility.stream(), item_scope, true, emit);
                }
                emit(
                    TokenEvent::Use {
                        item: &item,
                        dollar_crate,
                    },
                    item_scope,
                );
                cursor = before.len() + consumed;
                continue;
            }
            // A metavariable can prevent parsing a literal export prefix.
            if prefix > 0 {
                emit(TokenEvent::UnparsedExport(rest[0].span()), scope);
            }
        }

        if let Some(item) = parse_impl(before, rest) {
            emit(
                TokenEvent::Impl(&item),
                attributed_scope(scope, &item.attrs),
            );
        }

        let leading_colon = double_colon(rest);
        let start = if leading_colon { 2 } else { 0 };
        let (segments, consumed) = scan_segments(rest, start);
        if segments.is_empty() {
            continue;
        }
        cursor = before.len() + consumed;
        if segments.len() > 1 || double_colon(&rest[consumed..]) {
            let path = ScannedPath {
                segments,
                in_visibility,
                leading_colon,
                preceded_by_dollar,
            };
            emit(TokenEvent::Path(&path), scope);
        } else if !preceded_by_dollar {
            emit(TokenEvent::Ident(&segments[0]), scope);
        }
    }
}

fn attributed_scope(scope: SourceScope, attrs: &[Attribute]) -> SourceScope {
    if is_test_only(attrs) {
        SourceScope::Test
    } else {
        scope
    }
}

// A cfg predicate belongs to the immediately following block. Siblings inherit
// the enclosing scope even in comma-separated lists and macro templates.
fn group_scope(scope: SourceScope, before: &[TokenTree], group: &Group) -> SourceScope {
    if group.delimiter() != Delimiter::Brace {
        return scope;
    }
    let attrs = rewind_attrs(before, before.len());
    if attrs.is_empty() {
        return scope;
    }
    Attribute::parse_outer
        .parse2(attrs)
        .map_or(scope, |attrs| attributed_scope(scope, &attrs))
}

fn scan_segments(rest: &[TokenTree], mut cursor: usize) -> (Vec<ScannedSegment>, usize) {
    let mut segments = Vec::new();
    while let Some(Word(ident)) = rest.get(cursor) {
        segments.push(ident.into());
        cursor += 1;
        if !double_colon(&rest[cursor..]) || !matches!(rest.get(cursor + 2), Some(Word(_))) {
            break;
        }
        cursor += 2;
    }
    (segments, cursor)
}

fn use_prefix(rest: &[TokenTree]) -> Option<usize> {
    match rest {
        [Word(ident), ..] if ident == "use" => Some(0),
        [Word(ident), Word(next), ..] if ident == "pub" && next == "use" => Some(1),
        [Word(ident), Delimited(group), Word(next), ..] if ident == "pub" && next == "use" => {
            (group.delimiter() == Delimiter::Parenthesis).then_some(2)
        }
        _ => None,
    }
}

fn parse_use(
    before: &[TokenTree],
    rest: &[TokenTree],
    prefix: usize,
) -> Option<(syn::ItemUse, bool, usize)> {
    let len = rest.iter().position(|token| punct(token, ';'))? + 1;
    let tail = &rest[prefix + 1..len];
    // Only the import root can be hygienic. Leave grouped imports intact for recursive scanning.
    let dollar_crate =
        matches!(tail, [token, Word(ident), ..] if punct(token, '$') && ident == "crate");
    let mut tokens = rewind_attrs(before, before.len());
    tokens.extend(rest[..=prefix].iter().cloned());
    tokens.extend(tail[usize::from(dollar_crate)..].iter().cloned());
    Some((syn::parse2(tokens).ok()?, dollar_crate, len))
}

// Only parse the header. The method bodies may still contain metavariables.
fn parse_impl(before: &[TokenTree], rest: &[TokenTree]) -> Option<syn::ItemImpl> {
    if !matches!(&rest[0], Word(ident) if ident == "impl")
        || before.last().is_some_and(|token| punct(token, '>'))
    {
        return None;
    }
    let start = match before {
        [.., Word(ident)] if ident == "unsafe" => before.len() - 1,
        _ => before.len(),
    };
    let mut header = rewind_attrs(before, start);
    for token in rest {
        match token {
            Delimited(group) if group.delimiter() == Delimiter::Brace => {
                header.extend([Delimited(Group::new(Delimiter::Brace, TokenStream::new()))]);
                return syn::parse2(header).ok();
            }
            _ if punct(token, ';') => return None,
            _ if punct(token, '$') => continue,
            _ => header.extend([token.clone()]),
        }
    }
    None
}

fn rewind_attrs(before: &[TokenTree], mut start: usize) -> TokenStream {
    while let [.., hash, Delimited(group)] = &before[..start] {
        if !punct(hash, '#') || group.delimiter() != Delimiter::Bracket {
            break;
        }
        start -= 2;
    }
    before[start..].iter().cloned().collect()
}

fn punct(token: &TokenTree, ch: char) -> bool {
    matches!(token, Punct(punctuation) if punctuation.as_char() == ch)
}

fn double_colon(rest: &[TokenTree]) -> bool {
    matches!(
        rest,
        [Punct(first), second, ..]
            if first.as_char() == ':' && first.spacing() == Spacing::Joint && punct(second, ':')
    )
}

fn single_dot(before: &[TokenTree]) -> bool {
    matches!(before, [.., last] if punct(last, '.'))
        && !matches!(
            before,
            [.., Punct(first), _] if first.as_char() == '.' && first.spacing() == Spacing::Joint
        )
}
