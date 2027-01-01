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

mod markdown;

use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::process;

use crate::docs::markdown::Item;
use crate::docs::markdown::after_scheme;
use crate::docs::markdown::headings;
use crate::docs::markdown::items;
use crate::docs::markdown::lines;
use crate::docs::markdown::prose;

const REPO: &[&str] = &["README.md", "bindings/README.md"];
const CORE: &str = "crates/unfold-core/README.md";
const PYPI: &str = "bindings/python/README.md";
const REGISTRY: &[&str] = &[CORE, PYPI, "bindings/wasm/README.md"];

pub(super) fn check() {
    let mut errors = Vec::new();
    for &file in REPO.iter().chain(REGISTRY) {
        match fs::read_to_string(root().join(file)) {
            Ok(text) => {
                errors.extend(check_readme(file, &text));
                errors.extend(check_dependency(
                    file,
                    &text,
                    include_str!("../../Cargo.toml"),
                ));
            }
            Err(e)
                if e.kind() == ErrorKind::NotFound && file != CORE && REGISTRY.contains(&file) =>
            {
                continue;
            }
            Err(e) => errors.push(format!("{file}: {e}")),
        }
    }
    if !errors.is_empty() {
        for error in errors {
            eprintln!("{error}");
        }
        process::exit(1);
    }
    println!("README checks passed");
}

fn root() -> &'static Path {
    Path::new(env!("CARGO_WORKSPACE_DIR"))
}

// The manifest and installation snippet both use simple quoted assignments.
fn assignment<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let (name, value) = line.split('#').next()?.split_once('=')?;
    (name.trim() == key).then(|| value.trim())
}

fn check_dependency(file: &str, text: &str, manifest: &str) -> Vec<String> {
    if file != CORE {
        return Vec::new();
    }
    // Show major.minor even after 1.0. For 0.0.x each patch can break compatibility.
    let expected = manifest
        .lines()
        .map(str::trim)
        .skip_while(|&line| line != "[workspace.package]")
        .skip(1)
        .take_while(|line| !line.starts_with('['))
        .find_map(|line| assignment(line, "version"))
        .and_then(|value| {
            let version = value.trim_matches(['"', '\'']);
            let (series, _) = version.rsplit_once('.')?;
            Some(if series == "0.0" { version } else { series })
        });
    let Some(expected) = expected else {
        return vec!["Cargo.toml: missing or invalid workspace.package.version".into()];
    };
    let quoted = [format!("\"{expected}\""), format!("'{expected}'")];
    let mut entries = lines(text, Some("toml"))
        .enumerate()
        .filter_map(|(i, line)| Some((i + 1, assignment(line, "unfold-core")?)))
        .peekable();
    if entries.peek().is_none() {
        return vec![format!(
            "{file}: missing unfold-core dependency in a TOML block"
        )];
    }
    entries
        .filter(|(_, value)| !quoted.iter().any(|valid| valid == value))
        .map(|(line, value)| {
            format!("{file}:{line}: expected unfold-core = \"{expected}\", found {value}")
        })
        .collect()
}

fn check_readme(file: &str, text: &str) -> Vec<String> {
    let prose = prose(text);
    let mut errors = Vec::new();
    for (line, item) in items(&prose) {
        let message = match item {
            Item::Link(url) => match check_link(file, text, url) {
                Ok(()) => continue,
                Err(reason) => format!("{url} — {reason}"),
            },
            Item::MissingReference(label) => format!("undefined link reference [{label}]"),
            Item::Math(expr) => format!("raw LaTeX {expr} — use Unicode or inline code"),
            Item::Tag(tag) if file == PYPI => format!("PyPI strips <{tag}> — use <img> instead"),
            Item::Tag(_) => continue,
        };
        errors.push(format!("{file}:{line}: {message}"));
    }
    errors
}

fn check_link(file: &str, text: &str, url: &str) -> Result<(), String> {
    let registry = REGISTRY.contains(&file);
    let lower = url.to_ascii_lowercase();
    let scheme = after_scheme(&lower);
    let remote = scheme.unwrap_or(&lower).strip_prefix("//");
    if let Some(remote) = remote {
        let authority = remote.split(['/', '?', '#']).next().unwrap();
        let host = authority
            .rsplit('@')
            .next()
            .unwrap()
            .split(':')
            .next()
            .unwrap();
        if matches!(host.trim_end_matches('.'), "localhost" | "127.0.0.1") {
            return Err("put localhost URLs in inline code".into());
        }
        if registry
            && remote
                .strip_prefix("crates.io/crates/unfold-core/")
                .is_some_and(|tail| tail.starts_with(|c: char| c.is_ascii_digit()))
        {
            return Err(
                "remove the version and link to https://crates.io/crates/unfold-core".into(),
            );
        }
        if lower.starts_with("https://") && !host.is_empty() && !host.contains(char::is_whitespace)
        {
            return Ok(());
        }
    }
    if registry && (!url.starts_with('#') || url == "#") {
        return Err("registry README links must use https:// or #anchor".into());
    }
    if scheme.is_none() && remote.is_none() {
        return check_local(file, text, url);
    }
    Ok(())
}

fn check_local(file: &str, text: &str, url: &str) -> Result<(), String> {
    let (path, fragment) = url.split_once('#').unwrap_or((url, ""));
    let path = decode(path.split('?').next().unwrap());
    let source = root().join(file);
    let target = if path.is_empty() {
        source.clone()
    } else if let Some(path) = path.strip_prefix('/') {
        root().join(path)
    } else {
        source.parent().unwrap().join(path)
    };
    if target != source && !target.exists() {
        return Err("local target does not exist".into());
    }
    let is_markdown = target
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("md"));
    if fragment.is_empty() || !is_markdown {
        return Ok(());
    }
    let headings = if target == source {
        headings(text)
    } else {
        headings(&fs::read_to_string(target).map_err(|e| e.to_string())?)
    };
    if !headings.contains(&decode(fragment)) {
        return Err("no matching Markdown heading".into());
    }
    Ok(())
}

// URL paths and heading fragments can contain percent-encoded spaces or Unicode.
fn decode(value: &str) -> String {
    let mut bytes = Vec::new();
    let mut rest = value.as_bytes();
    while let Some((&first, tail)) = rest.split_first() {
        if first == b'%' && tail.len() >= 2 {
            let hex = |b: u8| (b as char).to_digit(16);
            if let (Some(a), Some(b)) = (hex(tail[0]), hex(tail[1])) {
                bytes.push((16 * a + b) as u8);
                rest = &tail[2..];
                continue;
            }
        }
        bytes.push(first);
        rest = tail;
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    const README: &str = "README.md";

    #[test]
    fn installation_tracks_the_workspace_release_series() {
        for (version, valid, stale) in [
            ("0.2.0", "0.2", "0.1"),
            ("0.2.1", "0.2", "0.1"),
            ("0.0.4", "0.0.4", "0.0.3"),
            ("1.3.2", "1.3", "1.2"),
        ] {
            let manifest =
                format!("[workspace.package]\nrust-version = \"1.85\"\nversion = \"{version}\"");
            let snippet = |v| format!("~~~toml\n[dependencies]\nunfold-core = \"{v}\"\n~~~");
            assert!(check_dependency(CORE, &snippet(valid), &manifest).is_empty());
            let text = format!("{}\n{}", snippet(valid), snippet(stale));
            let errors = check_dependency(CORE, &text, &manifest);
            assert_eq!(errors.len(), 1);
            assert!(errors[0].starts_with(&format!("{CORE}:7:")), "{errors:?}");
            assert!(errors[0].contains(valid), "{errors:?}");
        }
    }

    #[test]
    fn only_the_core_readme_requires_a_fenced_toml_dependency() {
        let manifest = "[workspace.package]\nversion = \"0.2.0\"";
        let text = "unfold-core = \"0.2\"\n```md\nunfold-core = \"0.2\"\n```\n```toml\nother = \"0.2\"\n```";
        assert_eq!(check_dependency(CORE, text, manifest).len(), 1);
        assert!(check_dependency(PYPI, "```toml\nunfold-core = \"0.1\"\n```", manifest).is_empty());
        for invalid in ["0.2", "\"0.2'"] {
            let text = format!("```toml\nunfold-core = {invalid}\n```");
            assert_eq!(check_dependency(CORE, &text, manifest).len(), 1);
        }
    }

    fn passes(file: &str, text: &str) {
        let errors = check_readme(file, text);
        assert!(errors.is_empty(), "{errors:?}");
    }

    fn fails(file: &str, text: &str, expected: &str) {
        let errors = check_readme(file, text);
        assert_eq!(errors.len(), 1, "{text}: {errors:?}");
        assert!(errors[0].contains(expected), "{errors:?}");
    }

    #[test]
    fn local_paths_are_relative_to_the_readme() {
        passes(
            "bindings/README.md",
            "[license](../LICENSE) [package](python/) [root](../README.md?plain=1)",
        );
        fails(
            README,
            "![missing](images/not-here.png \"title\")",
            "images/not-here.png",
        );
        fails(README, "[file](<missing file.md>)", "missing file.md");
        fails(README, "[file](missing(1).md)", "missing(1).md");
    }

    #[test]
    fn reference_links_and_nested_badges() {
        passes(
            README,
            "[![Build][badge]][CI]\n[badge]: ./LICENSE\n[ci]: <Cargo.toml> \"title\"",
        );
        fails(
            README,
            "[read][doc]\n[doc]: missing.md",
            "README.md:2: missing.md",
        );
        fails(README, "[read][no-definition]", "undefined link reference");
        fails(README, "[read][]\n[read]:\n  not-here.md", "not-here.md");
    }

    #[test]
    fn html_attributes_and_each_srcset_candidate() {
        passes(
            README,
            r#"<img alt="src='fake'" SRC = 'LICENSE' srcset="LICENSE 1x, Cargo.toml 2x">"#,
        );
        for attr in [
            "href='missing'",
            "SRC=missing",
            "srcset=\"LICENSE 1x, missing 2x\"",
        ] {
            fails(README, &format!("<img alt='x > y'\n {attr}>"), "missing");
        }
    }

    #[test]
    fn checks_headings_in_the_target_file() {
        passes("bindings/README.md", "[root](../README.md#unfold)");
        fails(
            "bindings/README.md",
            "# Here\n[wrong](../README.md#here)",
            "no matching Markdown heading",
        );
        fails(
            README,
            "[see][id]\n[id]: #missing",
            "no matching Markdown heading",
        );
    }

    #[test]
    fn github_heading_slugs() {
        passes(
            README,
            "## Use `unfold_core` (Rust)!\n## Use unfold_core Rust\n[one](#use-unfold_core-rust) [two](#use-unfold_core-rust-1)",
        );
        passes(
            README,
            "[Café](https://example.org) & Tea\n---\n[see](#caf%C3%A9--tea)",
        );
        fails(
            README,
            "~~~md\n# Example\n~~~\n<a href='#example'>",
            "no matching Markdown heading",
        );
    }

    #[test]
    fn code_is_ignored_but_adjacent_links_are_checked() {
        let example = "[a](missing) <picture> $C^2$ http://127.0.0.1:4173/";
        for code in [
            format!("`{example}`"),
            format!("``a ` tick\n{example}``"),
            format!("````md\n```\n{example}\n````"),
            format!("  ~~~\n{example}\n  ~~~~  "),
        ] {
            passes(PYPI, &code);
            fails(PYPI, &format!("{code}\n[`label`](local)"), "local");
        }
        fails(
            README,
            "```\nignored\n```\n`code` [link](missing)",
            "README.md:4:",
        );
    }

    #[test]
    fn localhost_links_including_autolinks() {
        for link in [
            "[example](http://127.0.0.1:4173/)",
            "<a href='https://LOCALHOST:443'>",
            "[example]: //localhost/example",
            "<http://localhost/>",
            "Visit http://127.0.0.1:8000/",
        ] {
            fails(README, link, "localhost URLs");
        }
        passes(
            README,
            "`http://127.0.0.1:4173/` [ok](https://localhost.example.org/)",
        );
    }

    #[test]
    fn raw_math_and_escaped_dollars() {
        for math in [r"$C^2$", r"$x_i$", r"$\alpha$"] {
            fails(README, math, "raw LaTeX");
        }
        passes(README, r"\$C^2\$ and `$C^2$` and C²");
        fails(README, "$98.59 and $90 before $C^2$", "$C^2$");
    }

    #[test]
    fn currency_in_prose_and_image_alt_text_is_not_math() {
        passes(
            README,
            r#"<img alt="Call and put bids and asks imply a 120-day forward of $98.59 and a 25.8% risk-neutral probability of finishing below $90." src="docs/images/option-chain.png">"#,
        );
        passes(
            README,
            "A $98.59 forward, a $2.36 dividend and a strike below $90.",
        );
    }

    #[test]
    fn published_readmes_require_https_or_a_valid_anchor() {
        for &file in REGISTRY {
            passes(
                file,
                "# Start\n[here](#start) ![img](https://example.org/img)",
            );
            fails(file, "[wrong](#wrong)", "no matching Markdown heading");
            for link in [
                "[file](README.md)",
                "[file]: ../README.md",
                "<ftp://example.org/file>",
                "[empty](#)",
                "![img](local.png)",
                "<a href='http://example.org/'>",
                "<img src='//example.org/image'>",
                "<img srcset='https://example.org/one 1x, local 2x'>",
            ] {
                fails(file, link, "registry README");
            }
        }
    }

    #[test]
    fn published_crate_links_are_unversioned() {
        for &file in REGISTRY {
            passes(file, "[core](https://crates.io/crates/unfold-core)");
            fails(
                file,
                "[core](https://crates.io/crates/unfold-core/0.1.0)",
                "remove the version",
            );
            fails(
                file,
                "[core]: https://crates.io/crates/unfold-core/2.1.0-beta.1",
                "remove the version",
            );
        }
    }

    #[test]
    fn pypi_strips_picture_and_source() {
        for tag in ["<picture>", "<SOURCE srcset='https://example.org/image'>"] {
            fails(PYPI, tag, "PyPI strips");
            passes("bindings/wasm/README.md", tag);
        }
    }
}
