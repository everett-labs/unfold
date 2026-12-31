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

//! Check macro calls in library source before expansion adds assertions from other macros.

use std::fs;
use std::io;
use std::path::Path;

pub fn check() -> io::Result<()> {
    let mut errors = Vec::new();
    for parent in ["crates", "bindings"] {
        let dir = Path::new(super::ROOT).join(parent);
        for entry in fs::read_dir(dir)? {
            let src = entry?.path().join("src");
            if src.is_dir() {
                visit(&src, &mut errors)?;
            }
        }
    }
    if !errors.is_empty() {
        errors.sort();
        for error in errors {
            eprintln!("{error}");
        }
        std::process::exit(1);
    }
    println!("Production macro checks passed");
    Ok(())
}

fn visit(dir: &Path, errors: &mut Vec<String>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if is_test_path(&name) {
            continue;
        }
        if entry.file_type()?.is_dir() {
            visit(&path, errors)?;
        } else if name.ends_with(".rs") {
            let source = fs::read_to_string(&path)?;
            let relative = path.strip_prefix(super::ROOT).unwrap_or(&path);
            scan(relative, &source, errors);
        }
    }
    Ok(())
}

fn is_test_path(name: &str) -> bool {
    matches!(name, "tests" | "tests.rs" | "test_support.rs") || name.ends_with("_tests.rs")
}

fn scan(path: &Path, source: &str, errors: &mut Vec<String>) {
    let mut tokens = Tokens { rest: source };
    while let Some(word) = tokens.next() {
        if word == "#" && tokens.eat("[") && tokens.clone().test_cfg() {
            tokens.skip_group();
            tokens.skip_item();
        } else if matches!(
            word,
            "assert" | "assert_eq" | "assert_ne" | "panic" | "todo" | "unimplemented"
        ) {
            let mut lookahead = tokens.clone();
            if lookahead.eat("!") && matches!(lookahead.next(), Some("(" | "[" | "{")) {
                let before = &source[..source.len() - tokens.rest.len() - word.len()];
                let line = before.matches('\n').count() + 1;
                let col = before
                    .rsplit_once('\n')
                    .map_or(before, |(_, tail)| tail)
                    .chars()
                    .count()
                    + 1;
                errors.push(format!(
                    "{}:{line}:{col}: forbidden macro {word}!",
                    path.display()
                ));
            }
        }
    }
}

#[derive(Clone)]
struct Tokens<'a> {
    rest: &'a str,
}

impl Tokens<'_> {
    fn eat(&mut self, word: &str) -> bool {
        let mut next = self.clone();
        if next.next() != Some(word) {
            return false;
        }
        *self = next;
        true
    }

    // The opening delimiter has already been consumed.
    fn skip_group(&mut self) {
        let mut depth = 1;
        for word in self {
            match word {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
        }
    }

    // Only a required, bare test predicate excludes production builds.
    fn test_cfg(mut self) -> bool {
        if !self.eat("cfg") || !self.eat("(") {
            return false;
        }
        if self.eat("test") {
            return self.eat(")") || self.eat(",");
        }
        if !self.eat("all") || !self.eat("(") {
            return false;
        }
        while let Some(word) = self.next() {
            match word {
                "test" if self.eat(",") || self.eat(")") => return true,
                "(" | "[" | "{" => self.skip_group(),
                ")" => break,
                _ => {}
            }
        }
        false
    }

    fn skip_item(&mut self) {
        enum Target {
            Semicolon,
            Item,
            Entry,
        }

        while self.eat("#") && self.eat("[") {
            self.skip_group();
        }
        if self.eat("pub") && self.eat("(") {
            self.skip_group();
        }

        // Look ahead without consuming the first token, which may itself open a group.
        let mut head = self.clone();
        let target = match head.next() {
            Some("use" | "type" | "static" | "let") => Target::Semicolon,
            Some("const") => match head.next() {
                Some("fn" | "unsafe" | "extern" | "async" | "{") => Target::Item,
                _ => Target::Semicolon,
            },
            Some(
                "mod" | "fn" | "async" | "unsafe" | "extern" | "impl" | "trait" | "struct" | "enum"
                | "union" | "macro_rules",
            ) => Target::Item,
            _ => Target::Entry,
        };
        while let Some(word) = self.next() {
            match word {
                ";" | ")" | "]" | "}" => break,
                "," if matches!(target, Target::Entry) => break,
                "{" if !matches!(target, Target::Semicolon) => {
                    self.skip_group();
                    break;
                }
                "(" | "[" | "{" => self.skip_group(),
                _ => {}
            }
        }
    }
}

impl<'a> Iterator for Tokens<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let s = self.rest.trim_start();
            if let Some(comment) = s.strip_prefix("//") {
                self.rest = comment.split_once('\n').map_or("", |(_, tail)| tail);
            } else if let Some(mut comment) = s.strip_prefix("/*") {
                let mut depth = 1;
                while depth > 0 {
                    let i = comment.find(['/', '*'])?;
                    comment = &comment[i..];
                    if let Some(tail) = comment.strip_prefix("/*") {
                        depth += 1;
                        comment = tail;
                    } else if let Some(tail) = comment.strip_prefix("*/") {
                        depth -= 1;
                        comment = tail;
                    } else {
                        comment = &comment[1..];
                    }
                }
                self.rest = comment;
            } else {
                let first = s.chars().next()?;
                let len = if let Some(len) = literal_len(s) {
                    len
                } else if ident_char(first) {
                    s.len() - s.trim_start_matches(ident_char).len()
                } else {
                    first.len_utf8()
                };
                self.rest = &s[len..];
                return Some(&s[..len]);
            }
        }
    }
}

fn ident_char(c: char) -> bool {
    c == '_' || c.is_ascii_alphanumeric() || (!c.is_ascii() && !c.is_whitespace())
}

fn literal_len(s: &str) -> Option<usize> {
    let plain = s.strip_prefix(['b', 'c']).unwrap_or(s);
    if let Some(raw) = plain.strip_prefix('r') {
        let quoted = raw.trim_start_matches('#');
        let body = quoted.strip_prefix('"')?;
        let hashes = &raw[..raw.len() - quoted.len()];
        let end = body
            .match_indices('"')
            .find(|(i, _)| body[i + 1..].starts_with(hashes))?
            .0;
        return Some(s.len() - body.len() + end + 1 + hashes.len());
    }
    let quote = plain.chars().next()?;
    if quote == '\'' {
        // A lifetime or label lacks a closing quote after the first character.
        let mut chars = plain[1..].chars();
        if chars.next()? != '\\' && chars.next() != Some('\'') {
            return None;
        }
    } else if quote != '"' {
        return None;
    }
    let mut chars = plain[1..].chars();
    while let Some(c) = chars.next() {
        if c == quote {
            return Some(s.len() - chars.as_str().len());
        }
        if c == '\\' {
            chars.next();
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diagnostics(source: &str) -> Vec<String> {
        let mut errors = Vec::new();
        scan(Path::new("src/lib.rs"), source, &mut errors);
        errors
    }

    #[test]
    fn only_conventional_test_paths_are_excluded() {
        for name in ["tests", "tests.rs", "price_tests.rs", "test_support.rs"] {
            assert!(is_test_path(name));
        }
        for name in ["testing", "contests.rs", "test_utils.rs", "lib.rs"] {
            assert!(!is_test_path(name));
        }
    }

    #[test]
    fn qualified_and_spaced_calls_report_the_macro_name_position() {
        let errors = diagnostics(
            "std::assert !(x);\n  core::assert_eq /* gap */ ![a,b];\nλ(); assert_ne!{a,b}",
        );
        assert_eq!(
            errors,
            [
                "src/lib.rs:1:6: forbidden macro assert!",
                "src/lib.rs:2:9: forbidden macro assert_eq!",
                "src/lib.rs:3:6: forbidden macro assert_ne!",
            ]
        );
    }

    #[test]
    fn macro_bodies_are_checked_without_expanding_invocations() {
        let errors = diagnostics(
            r#"
            self_cell!(struct Cell { owner: Owner, dependent: Borrow });
            debug_assert!(x);
            debug_assert_eq!(x, y);
            debug_assert_ne!(x, y);
            let assert = x != y;
            if assert != x {}
            macro_rules! fail { () => { panic!("bad"); todo!(); unimplemented!() } }
        "#,
        );
        assert_eq!(errors.len(), 3);
        assert!(errors[0].ends_with("panic!"));
        assert!(errors[1].ends_with("todo!"));
        assert!(errors[2].ends_with("unimplemented!"));
    }

    #[test]
    fn comments_and_literals_do_not_create_calls_or_hide_following_code() {
        let errors = diagnostics(
            r###"
            // assert!(false);
            /* nested /* } */ panic!() */
            let _ = "escaped \" assert!(x) \\";
            let _ = r##" "# todo!() "##;
            let _ = (b"panic!()", c"assert_eq!(x,y)", r"todo!()");
            let _ = (br#" " unimplemented!() "#, cr#" " assert_ne!(x,y) "#);
            let _ = ('"', '\'', '\\', 'λ', b'"', b'\'', '\u{7d}');
            fn borrow<'a>(x: &'a str) { assert!(x.is_empty()); }
            'outer: loop { panic!(); }
        "###,
        );
        assert_eq!(errors.len(), 2);
        assert!(errors[0].ends_with("assert!"));
        assert!(errors[1].ends_with("panic!"));
    }

    #[test]
    fn only_required_test_predicates_exclude_an_item() {
        for cfg in [
            "test",
            "all(test, unix)",
            "all(unix, test, feature = \"x\")",
            "all(any(a,b), test)",
        ] {
            let source =
                format!("#[cfg({cfg})] #[inline] pub(crate) fn f() {{ panic!() }} todo!()");
            assert_eq!(diagnostics(&source).len(), 1, "{cfg}");
            assert!(diagnostics(&source)[0].ends_with("todo!"));
        }
        for cfg in [
            "not(test)",
            "any(target_arch = \"wasm32\", test)",
            "all(unix, any(test, windows))",
            "all(not(test), unix)",
            "feature = \"test\"",
        ] {
            let source = format!("#[cfg({cfg})] fn f() {{ panic!() }}");
            assert_eq!(diagnostics(&source).len(), 1, "{cfg}");
        }
    }

    fn assert_only_live_call(source: &str) {
        assert_eq!(
            diagnostics(source),
            ["src/lib.rs:2:1: forbidden macro assert!"],
            "{source}"
        );
    }

    #[test]
    fn gated_fields_and_variants_leave_live_members_and_functions_visible() {
        for source in [
            "struct S { #[cfg(test)] pub x: u8, y: [u8; {\nassert!(true); 1 }] }",
            "struct S { #[cfg(test)] x: u8 } fn live() {\nassert!(true); }",
            "enum E { #[cfg(test)] A, B = {\nassert!(true); 1 } }",
            "enum E { #[cfg(test)] A(u8, u8), B([u8; {\nassert!(true); 1 }]) }",
            "enum E { #[cfg(test)] A { x: u8 }, B([u8; {\nassert!(true); 1 }]) }",
            "enum E { #[cfg(test)] A } fn live() {\nassert!(true); }",
        ] {
            assert_only_live_call(source);
        }
    }

    #[test]
    fn gated_match_arms_end_at_a_comma_or_block() {
        for arm in ["0 => 1,", "0 => { panic!() }"] {
            let source = format!("match x {{ #[cfg(test)] {arm} _ => {{\nassert!(live); 2 }} }}");
            assert_only_live_call(&source);
        }
    }

    #[test]
    fn gated_expressions_stop_at_their_block_or_enclosing_delimiter() {
        for source in [
            "fn f() { #[cfg(test)] const { assert!(true); }\nassert!(false); }",
            "fn f() { #[cfg(test)] panic!() } fn live() {\nassert!(true); }",
            "call(#[cfg(test)] panic!()) + {\nassert!(true); 1 }",
            "[#[cfg(test)] panic!()][{\nassert!(true); 0 }]",
            "call(#[cfg(test)] nested(a, b),\nassert!(true))",
        ] {
            assert_only_live_call(source);
        }
    }

    #[test]
    fn gated_items_end_before_the_next_production_call() {
        for item in [
            "mod m { fn f() { panic!() } }",
            "fn f() -> [u8; 2] { panic!() }",
            "pub const fn f() { panic!() }",
            "pub(crate) fn f<T, U>() { panic!() }",
            "macro_rules! f { () => { panic!() } }",
            "let x = { 1 } + panic!();",
            "async fn f() { panic!() }",
            "unsafe fn f() { panic!() }",
            "extern \"C\" fn f() { panic!() }",
            "impl S { fn f() { panic!() } }",
            "trait T { fn f() { panic!() } }",
            "struct S { field: [u8; panic!()] }",
            "enum E { A = panic!() }",
            "union U { field: [u8; panic!()] }",
            "mod tests;",
            "use a::{b, c};",
            "type T = [u8; panic!()];",
            "const X: S = S { x: panic!() };",
            "static X: [u8; 2] = { panic!() };",
            "struct Pair([u8; 2], [u8; panic!()]);",
            "struct Unit;",
        ] {
            let source = format!("#[cfg(test)] {item}\nassert!(live);");
            assert_only_live_call(&source);
        }
    }
}
