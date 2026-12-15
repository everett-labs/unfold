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

//! Extract the Markdown and HTML constructs used in our READMEs.

use std::collections::HashSet;

pub(super) enum Item<'a> {
    Link(&'a str),
    MissingReference(&'a str),
    Math(&'a str),
    Tag(&'a str),
}

// Select prose (None) or a fenced language, leaving blank lines for diagnostics.
pub(super) fn lines<'a>(text: &'a str, language: Option<&str>) -> impl Iterator<Item = &'a str> {
    let mut fence = None;
    text.lines().map(move |line| {
        let trimmed = line.trim();
        if let Some((mark, size, lang)) = fence {
            if trimmed.len() >= size && run(trimmed, mark) == trimmed.len() {
                fence = None;
                return "";
            }
            return if language == Some(lang) { line } else { "" };
        }
        if let Some(mark @ ('`' | '~')) = trimmed.chars().next() {
            let size = run(trimmed, mark);
            if size >= 3 && (mark == '~' || !trimmed[size..].contains('`')) {
                let lang = trimmed[size..].split_whitespace().next().unwrap_or("");
                fence = Some((mark, size, lang));
                return "";
            }
        }
        if language.is_none() { line } else { "" }
    })
}

fn run(text: &str, mark: char) -> usize {
    text.len() - text.trim_start_matches(mark).len()
}

fn escaped(prefix: &str) -> bool {
    (prefix.len() - prefix.trim_end_matches('\\').len()) % 2 == 1
}

fn span_end(text: &str, size: usize) -> Option<usize> {
    let mut rest = text;
    while let Some(pos) = rest.find('`') {
        let len = run(&rest[pos..], '`');
        rest = &rest[pos + len..];
        if len == size {
            return Some(text.len() - rest.len());
        }
    }
    None
}

// Only hide a span if a matching run of backticks closes it. Keep newlines for diagnostics.
pub(super) fn prose(text: &str) -> String {
    let text = lines(text, None).collect::<Vec<_>>().join("\n");
    let mut result = String::new();
    let mut rest = text.as_str();
    while let Some((before, after)) = rest.split_once('`') {
        result.push_str(before);
        let size = 1 + run(after, '`');
        rest = &after[size - 1..];
        match span_end(rest, size) {
            Some(end) if !escaped(before) => {
                result.push(' ');
                result.extend(rest[..end].chars().filter(|&c| c == '\n'));
                rest = &rest[end..];
            }
            _ => result.push_str(&"`".repeat(size)),
        }
    }
    result.push_str(rest);
    result
}

fn destination(input: &str) -> &str {
    let input = input.trim_start();
    if let Some(path) = input.strip_prefix('<').and_then(|s| s.split_once('>')) {
        return path.0;
    }
    let mut depth = 0;
    for (i, c) in input.char_indices() {
        match c {
            '(' => depth += 1,
            ')' if depth > 0 => depth -= 1,
            ')' => return &input[..i],
            _ if c.is_whitespace() => return &input[..i],
            _ => (),
        }
    }
    input
}

fn label_key(label: &str) -> String {
    label
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

pub(super) fn items(text: &str) -> Vec<(usize, Item<'_>)> {
    let mut found = Vec::new();
    let mut definitions = HashSet::new();
    let mut references = Vec::new();
    let mut brackets = Vec::new();
    let mut skip = 0;
    let mut line = 1;
    for (i, c) in text.char_indices() {
        if c == '\n' {
            line += 1;
            continue;
        }
        if (i < skip && c != '$') || escaped(&text[..i]) {
            continue;
        }
        let after = &text[i + c.len_utf8()..];
        match c {
            '[' => brackets.push(i + 1),
            ']' => {
                let Some(start) = brackets.pop() else {
                    continue;
                };
                let label = &text[start..i];
                if let Some(input) = after.strip_prefix(['(', ':']) {
                    if after.starts_with(':') {
                        definitions.insert(label_key(label));
                    }
                    let url = destination(input);
                    found.push((line, Item::Link(url)));
                    skip = text.len() - input.trim_start().len() + url.len();
                } else if let Some((id, _)) =
                    after.strip_prefix('[').and_then(|s| s.split_once(']'))
                {
                    references.push((line, if id.is_empty() { label } else { id }));
                    skip = i + 3 + id.len();
                }
            }
            '<' if after.starts_with(|c: char| c.is_ascii_alphabetic()) => {
                let Some(tag) = tag_contents(after) else {
                    continue;
                };
                if after_scheme(tag).is_some() {
                    found.push((line, Item::Link(tag)));
                } else {
                    html(tag, |item| found.push((line, item)));
                }
                skip = i + tag.len() + 2;
            }
            'h' | 'H' if is_url(&text[i..]) => {
                let url = text[i..]
                    .split([' ', '\n', '\t', '<', '>', '"', '\''])
                    .next()
                    .unwrap()
                    .trim_end_matches(['.', ',', ')', ']']);
                found.push((line, Item::Link(url)));
                skip = i + url.len();
            }
            '$' => {
                if let Some(math) = latex(&text[i..]) {
                    found.push((line, Item::Math(math)));
                }
            }
            _ => (),
        }
    }
    for (line, id) in references {
        if !definitions.contains(&label_key(id)) {
            found.push((line, Item::MissingReference(id)));
        }
    }
    found
}

// A pair of prices such as $98.59 and $90 also has two unescaped dollar signs.
fn latex(text: &str) -> Option<&str> {
    let (expr, _) = text[1..].lines().next()?.split_once('$')?;
    let math = expr.starts_with(|c: char| c.is_ascii_alphabetic() || c == '\\')
        && !escaped(expr)
        && expr.contains(['^', '_', '\\']);
    math.then(|| &text[..expr.len() + 2])
}

fn is_url(text: &str) -> bool {
    ["https://", "http://"].iter().any(|prefix| {
        text.get(..prefix.len())
            .is_some_and(|s| s.eq_ignore_ascii_case(prefix))
    })
}

pub(super) fn after_scheme(url: &str) -> Option<&str> {
    let (name, rest) = url.split_once(':')?;
    let valid = name.starts_with(|c: char| c.is_ascii_alphabetic())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"+.-".contains(&b));
    valid.then_some(rest)
}

// A '>' in quoted alt text does not close the tag.
fn tag_contents(text: &str) -> Option<&str> {
    let mut quote = None;
    for (i, c) in text.char_indices() {
        match (quote, c) {
            (None, '>') => return Some(&text[..i]),
            (None, '"' | '\'') => quote = Some(c),
            (Some(open), _) if c == open => quote = None,
            _ => (),
        }
    }
    None
}

fn html<'a>(tag: &'a str, mut emit: impl FnMut(Item<'a>)) {
    let name = tag.split_whitespace().next().unwrap().trim_end_matches('/');
    if name.eq_ignore_ascii_case("picture") || name.eq_ignore_ascii_case("source") {
        emit(Item::Tag(name));
    }
    let mut rest = tag[name.len()..].trim_start();
    while !rest.is_empty() {
        let end = rest
            .find(|c: char| c.is_whitespace() || c == '=')
            .unwrap_or(rest.len());
        let key = &rest[..end];
        rest = rest[end..].trim_start();
        let Some(value) = rest.strip_prefix('=') else {
            continue;
        };
        let value = value.trim_start();
        let (attr, tail) = if let Some(quote @ ('"' | '\'')) = value.chars().next() {
            value[1..].split_once(quote).unwrap_or((&value[1..], ""))
        } else {
            value.split_once(char::is_whitespace).unwrap_or((value, ""))
        };
        rest = tail.trim_start();
        match key.to_ascii_lowercase().as_str() {
            "href" | "src" => emit(Item::Link(attr)),
            "srcset" => {
                for candidate in attr.split(',') {
                    if let Some(url) = candidate.split_whitespace().next() {
                        emit(Item::Link(url));
                    }
                }
            }
            _ => (),
        }
    }
}

pub(super) fn headings(text: &str) -> HashSet<String> {
    let mut slugs = HashSet::new();
    let mut previous = "";
    for line in lines(text, None) {
        let line = line.trim();
        let hashes = run(line, '#');
        let heading =
            if (1..=6).contains(&hashes) && line[hashes..].starts_with(char::is_whitespace) {
                Some(line[hashes..].trim())
            } else if !previous.is_empty()
                && !line.is_empty()
                && (run(line, '=') == line.len() || run(line, '-') == line.len())
            {
                Some(previous)
            } else {
                None
            };
        previous = line;
        if let Some(heading) = heading {
            let slug = slug(heading);
            let mut candidate = slug.clone();
            let mut suffix = 0;
            while !slugs.insert(candidate.clone()) {
                suffix += 1;
                candidate = format!("{slug}-{suffix}");
            }
        }
    }
    slugs
}

fn slug(heading: &str) -> String {
    let mut visible = String::new();
    let mut chars = heading.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '<' => {
                chars.find(|&c| c == '>');
            }
            ']' if chars.peek() == Some(&'(') => {
                chars.find(|&c| c == ')');
            }
            '-' | '_' | ' ' => visible.push(c),
            _ if c.is_alphanumeric() => visible.extend(c.to_lowercase()),
            _ => (),
        }
    }
    visible.trim().replace(' ', "-")
}
