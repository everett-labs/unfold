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
use proc_macro2::Spacing;
use proc_macro2::Span;
use proc_macro2::TokenStream;
use proc_macro2::TokenTree;
use syn::Attribute;
use syn::ItemImpl;
use syn::ItemUse;
use syn::parse::Parser;

use crate::lint::walk::is_test_only;

pub(super) struct ScannedSegment {
    pub(super) name: String,
    pub(super) span: Span,
}

pub(super) struct ScannedPath {
    pub(super) in_visibility: bool,
    pub(super) leading_colon: bool,
    pub(super) preceded_by_dollar: bool,
    pub(super) segments: Vec<ScannedSegment>,
}

pub(super) enum ScannedItem<'a> {
    Impl(&'a ItemImpl),
    Use(&'a ItemUse),
    UnparsedExport(Span),
    Ident(&'a ScannedSegment),
    Path(&'a ScannedPath),
}

pub(super) fn normalize_ident(raw: &str) -> &str {
    raw.strip_prefix("r#").unwrap_or(raw)
}

/// Scans a macro or verbatim token stream for `use` items, identifiers and qualified paths,
/// recursing into every delimited group.
pub(super) fn scan_tokens(tokens: &TokenStream, on_item: &mut impl FnMut(ScannedItem<'_>)) {
    scan_group(tokens, false, on_item);
}

// Macro templates may include test-only imports or entire gated blocks.
// Skip those subtrees without interpreting the rest of the template as Rust.
pub(super) fn scan_production_uses(tokens: &TokenStream, on_use: &mut impl FnMut(&ItemUse)) {
    // Treat the hygienic $crate root as a local path for syn.
    let mut tokens = tokens.clone().into_iter().peekable();
    let mut trees = Vec::new();
    while let Some(token) = tokens.next() {
        if matches!(&token, TokenTree::Punct(p) if p.as_char() == '$')
            && matches!(tokens.peek(), Some(TokenTree::Ident(id)) if id == "crate")
        {
            continue;
        }
        trees.push(token);
    }
    let mut i = 0;
    while i < trees.len() {
        if matches!(&trees[i..], [TokenTree::Punct(hash), TokenTree::Group(attr), ..]
            if hash.as_char() == '#' && attr.delimiter() == Delimiter::Bracket)
        {
            let attribute = trees[i..i + 2].iter().cloned().collect();
            i += 2;
            if Attribute::parse_outer
                .parse2(attribute)
                .is_ok_and(|attrs| is_test_only(&attrs))
            {
                while let Some(token) = trees.get(i) {
                    i += 1;
                    if matches!(token, TokenTree::Punct(p) if p.as_char() == ';')
                        || matches!(token, TokenTree::Group(g) if g.delimiter() == Delimiter::Brace)
                    {
                        break;
                    }
                }
            }
            continue;
        }
        if let Some((item, next)) =
            use_prefix(&trees, i).and_then(|(idx, _)| try_parse_use_item(&trees, i, idx))
        {
            on_use(&item);
            i = next;
            continue;
        }
        if let TokenTree::Group(group) = &trees[i] {
            scan_production_uses(&group.stream(), on_use);
        }
        i += 1;
    }
}

fn scan_group(
    tokens: &TokenStream,
    in_visibility: bool,
    on_item: &mut impl FnMut(ScannedItem<'_>),
) {
    let trees: Vec<TokenTree> = tokens.clone().into_iter().collect();
    let mut i = 0;
    while i < trees.len() {
        let previous = trees[..i].last();
        if let TokenTree::Group(group) = &trees[i] {
            // Restricted visibility on non-use items, e.g. pub(in crate::parent) fn.
            let nested = group.stream();
            let visibility = group.delimiter() == Delimiter::Parenthesis
                && matches!(previous, Some(TokenTree::Ident(ident)) if ident == "pub")
                && matches!(nested.clone().into_iter().next(), Some(TokenTree::Ident(ident)) if ident == "in");
            scan_group(&nested, visibility, on_item);
            i += 1;
            continue;
        }

        if is_preceded_by_single_dot(&trees, i) {
            i += 1;
            continue;
        }

        let preceded_by_dollar = matches!(
            previous,
            Some(TokenTree::Punct(p)) if p.as_char() == '$'
        );

        if let Some((use_idx, vis_tokens)) = (!preceded_by_dollar)
            .then(|| use_prefix(&trees, i))
            .flatten()
        {
            if let Some((item, next)) = try_parse_use_item(&trees, i, use_idx) {
                if let Some(tokens) = vis_tokens {
                    scan_group(&tokens, true, on_item);
                }
                on_item(ScannedItem::Use(&item));
                i = next;
                continue;
            }
            // Metavariables in the path can prevent parsing the use tree.
            // Report the literal export prefix and keep scanning its contents.
            if use_idx != i {
                on_item(ScannedItem::UnparsedExport(trees[i].span()));
            }
        }

        if let Some(item) = try_parse_impl(&trees, i) {
            on_item(ScannedItem::Impl(&item));
        }

        let leading_colon = is_double_colon(&trees, i);
        let start = if leading_colon { i + 2 } else { i };

        if let Some(TokenTree::Ident(first)) = trees.get(start) {
            let mut segments = vec![ScannedSegment {
                name: normalize_ident(&first.to_string()).to_owned(),
                span: first.span(),
            }];
            let mut cursor = start + 1;
            while is_double_colon(&trees, cursor) {
                if let Some(TokenTree::Ident(next)) = trees.get(cursor + 2) {
                    segments.push(ScannedSegment {
                        name: normalize_ident(&next.to_string()).to_owned(),
                        span: next.span(),
                    });
                    cursor += 3;
                } else {
                    break;
                }
            }
            let has_trailing_colon = is_double_colon(&trees, cursor);
            if segments.len() >= 2 || has_trailing_colon {
                let path = ScannedPath {
                    in_visibility,
                    leading_colon,
                    preceded_by_dollar,
                    segments,
                };
                on_item(ScannedItem::Path(&path));
            } else if !preceded_by_dollar {
                on_item(ScannedItem::Ident(&segments[0]));
            }
            i = cursor;
            continue;
        }

        i += 1;
    }
}

// Parse just the header. A macro template's method bodies need not be valid Rust
// until expansion. Continue scanning the original tokens for paths and nested impls.
fn try_parse_impl(trees: &[TokenTree], start: usize) -> Option<ItemImpl> {
    if !matches!(&trees[start], TokenTree::Ident(ident) if ident == "impl") {
        return None;
    }
    // An opaque return type can also be immediately followed by a body.
    if matches!(trees[..start].last(), Some(TokenTree::Punct(p)) if p.as_char()=='>') {
        return None;
    }
    // Preserve outer attributes so test-only templates follow the AST scope rule.
    let mut begin = start;
    if matches!(trees[..begin].last(), Some(TokenTree::Ident(id)) if id == "unsafe") {
        begin -= 1;
    }
    while let [.., TokenTree::Punct(hash), TokenTree::Group(attr)] = &trees[..begin] {
        if hash.as_char() != '#' || attr.delimiter() != Delimiter::Bracket {
            break;
        }
        begin -= 2;
    }
    let mut header: TokenStream = trees[begin..start].iter().cloned().collect();
    for token in &trees[start..] {
        match token {
            TokenTree::Group(g) if g.delimiter() == Delimiter::Brace => {
                header.extend([TokenTree::Group(proc_macro2::Group::new(
                    Delimiter::Brace,
                    TokenStream::new(),
                ))]);
                return syn::parse2(header).ok();
            }
            TokenTree::Punct(p) if p.as_char() == ';' => return None,
            TokenTree::Punct(p) if p.as_char() == '$' => continue,
            _ => header.extend([token.clone()]),
        }
    }
    None
}

fn use_prefix(trees: &[TokenTree], start: usize) -> Option<(usize, Option<TokenStream>)> {
    Some(match trees.get(start) {
        Some(TokenTree::Ident(ident)) if ident == "use" => (start, None),
        Some(TokenTree::Ident(ident)) if ident == "pub" => match trees.get(start + 1) {
            Some(TokenTree::Ident(next)) if next == "use" => (start + 1, None),
            Some(TokenTree::Group(group))
                if group.delimiter() == Delimiter::Parenthesis
                    && matches!(
                        trees.get(start + 2),
                        Some(TokenTree::Ident(next)) if next == "use"
                    ) =>
            {
                (start + 2, Some(group.stream()))
            }
            _ => return None,
        },
        _ => return None,
    })
}

fn try_parse_use_item(
    trees: &[TokenTree],
    start: usize,
    use_idx: usize,
) -> Option<(ItemUse, usize)> {
    // Skip precise-capturing `use<...>` and other non-`ItemUse` forms quickly.
    match trees.get(use_idx + 1) {
        Some(TokenTree::Ident(_)) => {}
        Some(TokenTree::Group(group)) if group.delimiter() == Delimiter::Brace => {}
        Some(TokenTree::Punct(p)) if matches!(p.as_char(), ':' | '*') => {}
        _ => return None,
    }

    let semi_idx = trees
        .iter()
        .enumerate()
        .skip(use_idx + 1)
        .find_map(|(idx, tree)| {
            matches!(tree, TokenTree::Punct(p) if p.as_char() == ';').then_some(idx)
        })?;

    let stream: TokenStream = trees[start..=semi_idx].iter().cloned().collect();
    let item = syn::parse2::<ItemUse>(stream).ok()?;
    Some((item, semi_idx + 1))
}

fn is_preceded_by_single_dot(trees: &[TokenTree], idx: usize) -> bool {
    let Some(prev_idx) = idx.checked_sub(1) else {
        return false;
    };
    let is_dot = matches!(
        trees.get(prev_idx),
        Some(TokenTree::Punct(p)) if p.as_char() == '.'
    );
    if !is_dot {
        return false;
    }
    let is_range_dot = matches!(
        prev_idx.checked_sub(1).and_then(|pp| trees.get(pp)),
        Some(TokenTree::Punct(p)) if p.as_char() == '.' && p.spacing() == Spacing::Joint
    );
    !is_range_dot
}

fn is_double_colon(trees: &[TokenTree], idx: usize) -> bool {
    matches!(
        (trees.get(idx), trees.get(idx + 1)),
        (Some(TokenTree::Punct(a)), Some(TokenTree::Punct(b)))
            if a.as_char() == ':' && a.spacing() == Spacing::Joint && b.as_char() == ':'
    )
}
