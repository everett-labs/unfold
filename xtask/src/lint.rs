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

//! AST-based source checks routed by explicit source scope (`Production` vs `Test`).
//!
//! Runs before macro expansion so checks inspect user-written calls without
//! flagging assertions generated inside `debug_assert*!` or `self_cell!`.

mod imports;
mod layers;
mod layout;
mod macros;
mod tokens;
mod visibility;
mod walk;

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::io;
use std::path::Path;
use std::path::PathBuf;
use std::process;

use proc_macro2::Span;
use proc_macro2::TokenStream;
use syn::File;
use syn::Item;
use syn::ItemUse;
use syn::Macro;
use syn::UseTree;
use syn::Visibility;
use syn::spanned::Spanned;

use crate::ROOT;
use crate::lint::imports::ImportPaths;
use crate::lint::layers::LayerBoundaries;
use crate::lint::layout::ItemLayout;
use crate::lint::macros::ForbiddenMacros;
use crate::lint::tokens::normalize_ident;
use crate::lint::visibility::VisibilityHygiene;
use crate::lint::visibility::VisibilityIndex;
use crate::lint::walk::WalkInput;
use crate::lint::walk::is_test_only;
use crate::lint::walk::item_attrs;
use crate::lint::walk::walk_file;

pub(super) fn check() -> io::Result<()> {
    let mut errors = Vec::new();
    for parent in ["crates", "bindings"] {
        let dir = Path::new(ROOT).join(parent);
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let crate_name = entry.file_name();
            let crate_name = crate_name.to_string_lossy();
            let src = entry.path().join("src");
            if src.is_dir() {
                check_crate(&crate_name, &src, &mut errors)?;
            }
        }
    }
    check_crate("xtask", &Path::new(ROOT).join("xtask/src"), &mut errors)?;
    if !errors.is_empty() {
        errors.sort();
        for error in errors {
            eprintln!("{error}");
        }
        process::exit(1);
    }
    println!("AST checks passed");
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SourceScope {
    Production,
    Test,
}

pub(super) struct FileContext<'a> {
    crate_name: &'a str,
    scope: SourceScope,
    in_block: bool,
    in_visibility: bool,
    module_path: &'a [String],
    is_crate_root: bool,
    value_reexports: &'a BTreeSet<Vec<String>>,
    crate_modules: &'a BTreeSet<Vec<String>>,
    visibility: &'a VisibilityIndex,
    definitions: &'a BTreeMap<String, Definitions>,
    root_reexports: &'a BTreeSet<String>,
    source: &'a str,
}

const RULES: &[&dyn Rule] = &[
    &ForbiddenMacros,
    &ImportPaths,
    &LayerBoundaries,
    &ItemLayout,
    &VisibilityHygiene,
];

#[derive(Default)]
struct Definitions {
    types: BTreeSet<String>,
    traits: BTreeSet<String>,
    // An explicit binding shadows same-named declarations in sibling modules.
    // Only imports from this layer may resolve to a local nominal definition.
    bindings: BTreeMap<Vec<String>, Option<String>>,
}

struct ParsedSource {
    relative: PathBuf,
    scope: SourceScope,
    module_path: Vec<String>,
    source: String,
    file: File,
}

struct CrateScan<'a> {
    crate_name: &'a str,
    src_root: &'a Path,
    crate_modules: BTreeSet<Vec<String>>,
    value_reexports: BTreeSet<Vec<String>>,
    root_reexports: BTreeSet<String>,
    visibility: VisibilityIndex,
    definitions: BTreeMap<String, Definitions>,
    parsed: Vec<ParsedSource>,
    errors: &'a mut Vec<String>,
}

impl<'a> CrateScan<'a> {
    fn new(crate_name: &'a str, src_root: &'a Path, errors: &'a mut Vec<String>) -> Self {
        Self {
            crate_name,
            src_root,
            crate_modules: BTreeSet::new(),
            value_reexports: BTreeSet::new(),
            root_reexports: BTreeSet::new(),
            visibility: VisibilityIndex::default(),
            definitions: BTreeMap::new(),
            parsed: Vec::new(),
            errors,
        }
    }

    fn collect_dir(&mut self, dir: &Path, inherited: SourceScope) -> io::Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let scope = classify_entry(inherited, &name);
            if entry.file_type()?.is_dir() {
                self.collect_dir(&path, scope)?;
            } else if name.ends_with(".rs") {
                self.collect_file(&path, scope)?;
            }
        }
        Ok(())
    }

    fn collect_file(&mut self, path: &Path, scope: SourceScope) -> io::Result<()> {
        let relative = path.strip_prefix(ROOT).unwrap_or(path).to_path_buf();
        let module_path = module_path_for(self.src_root, path);
        let source = fs::read_to_string(path)?;
        self.collect_source(relative, scope, module_path, &source);
        Ok(())
    }

    fn collect_source(
        &mut self,
        relative: PathBuf,
        scope: SourceScope,
        module_path: Vec<String>,
        source: &str,
    ) {
        match syn::parse_file(source) {
            Ok(file) => {
                if scope == SourceScope::Production && !is_test_only(&file.attrs) {
                    if module_path.is_empty() {
                        collect_reexports(&file.items, &mut self.root_reexports);
                    } else {
                        self.crate_modules.insert(module_path.clone());
                        collect_value_reexports(
                            &file.items,
                            &module_path,
                            &mut self.value_reexports,
                        );
                    }
                    self.collect_modules(&file.items, &module_path);
                    if self.crate_name == "unfold-core" {
                        collect_definitions(&file.items, &module_path, &mut self.definitions);
                    }
                }
                self.parsed.push(ParsedSource {
                    relative,
                    scope,
                    module_path,
                    source: source.to_owned(),
                    file,
                });
            }
            Err(err) => {
                let mut diagnostics = Diagnostics {
                    path: &relative,
                    errors: self.errors,
                };
                diagnostics.report(
                    err.span(),
                    format_args!("failed to parse Rust source: {err}"),
                );
            }
        }
    }

    fn collect_modules(&mut self, items: &[Item], prefix: &[String]) {
        self.visibility.collect(self.crate_name, items, prefix);
        for item in items {
            if let Item::Mod(module) = item {
                if is_test_only(&module.attrs) {
                    continue;
                }
                let mut path = prefix.to_vec();
                path.push(normalize_ident(&module.ident.to_string()).to_owned());
                self.crate_modules.insert(path.clone());
                if let Some((_, nested)) = &module.content {
                    self.collect_modules(nested, &path);
                }
            }
        }
    }

    fn run(mut self, rules: &[&dyn Rule]) {
        self.root_reexports
            .retain(|name| !self.crate_modules.contains(&vec![name.clone()]));
        for entry in self.parsed {
            let mut diagnostics = Diagnostics {
                path: &entry.relative,
                errors: self.errors,
            };
            walk_file(
                &entry.file,
                WalkInput {
                    crate_name: self.crate_name,
                    scope: entry.scope,
                    module_path: entry.module_path,
                    crate_modules: &self.crate_modules,
                    value_reexports: &self.value_reexports,
                    visibility: &self.visibility,
                    definitions: &self.definitions,
                    root_reexports: &self.root_reexports,
                    source: &entry.source,
                    rules,
                },
                &mut diagnostics,
            );
        }
    }
}

fn check_crate(crate_name: &str, src: &Path, errors: &mut Vec<String>) -> io::Result<()> {
    let mut scan = CrateScan::new(crate_name, src, errors);
    scan.collect_dir(src, SourceScope::Production)?;
    scan.run(RULES);
    Ok(())
}

fn module_path_for(src_root: &Path, file: &Path) -> Vec<String> {
    let rel = file.strip_prefix(src_root).unwrap_or(file);
    let mut parts: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    if let Some(last) = parts.pop() {
        let stem = last.strip_suffix(".rs").unwrap_or(&last);
        if !matches!(stem, "lib" | "main" | "mod") {
            parts.push(stem.to_owned());
        }
    }
    parts
}

// A private child and a re-exported function can share a name (e.g.
// parity::estimate). Only the value is visible outside the parent module.
fn collect_value_reexports(items: &[Item], parent: &[String], values: &mut BTreeSet<Vec<String>>) {
    let mut exports = BTreeSet::new();
    collect_reexports(items, &mut exports);
    for item in items {
        let Item::Mod(child) = item else { continue };
        let raw = child.ident.to_string();
        let name = normalize_ident(&raw);
        if matches!(child.vis, Visibility::Inherited)
            && !is_test_only(&child.attrs)
            && exports.contains(name)
        {
            let mut path = parent.to_vec();
            path.push(name.to_owned());
            values.insert(path);
        }
    }
}

fn collect_reexports(items: &[Item], exports: &mut BTreeSet<String>) {
    for item in items {
        if let Item::Use(item_use) = item {
            if matches!(item_use.vis, Visibility::Inherited) || is_test_only(&item_use.attrs) {
                continue;
            }
            collect_reexport_names(&item_use.tree, None, exports);
        }
    }
}

fn collect_reexport_names(tree: &UseTree, parent: Option<&str>, exports: &mut BTreeSet<String>) {
    match tree {
        UseTree::Path(path) => {
            let ident = path.ident.to_string();
            collect_reexport_names(&path.tree, Some(normalize_ident(&ident)), exports);
        }
        UseTree::Group(group) => {
            for item in &group.items {
                collect_reexport_names(item, parent, exports);
            }
        }
        UseTree::Name(name) => {
            if name.ident != "self" {
                exports.insert(normalize_ident(&name.ident.to_string()).to_owned());
            } else if let Some(parent) =
                parent.filter(|p| !matches!(*p, "crate" | "self" | "super"))
            {
                exports.insert(parent.to_owned());
            }
        }
        UseTree::Rename(rename) => {
            if rename.rename != "self" && rename.rename != "_" {
                exports.insert(normalize_ident(&rename.rename.to_string()).to_owned());
            }
        }
        UseTree::Glob(_) => {}
    }
}

// Index the entire layer before checking any impl. An alias introduces no nominal type.
fn collect_definitions(
    items: &[Item],
    path: &[String],
    definitions: &mut BTreeMap<String, Definitions>,
) {
    for item in items {
        if is_test_only(item_attrs(item)) {
            continue;
        }
        if let Item::Mod(module) = item {
            if let Some((_, children)) = &module.content {
                let mut nested = path.to_vec();
                nested.push(normalize_ident(&module.ident.to_string()).to_owned());
                collect_definitions(children, &nested, definitions);
            }
            continue;
        }
        let Some(top) = path.first() else { continue };
        let defs = definitions.entry(top.clone()).or_default();
        let (set, ident) = match item {
            Item::Struct(s) => (&mut defs.types, &s.ident),
            Item::Enum(e) => (&mut defs.types, &e.ident),
            Item::Union(u) => (&mut defs.types, &u.ident),
            Item::Trait(t) => (&mut defs.traits, &t.ident),
            Item::Type(alias) => {
                let mut key = path.to_vec();
                key.push(normalize_ident(&alias.ident.to_string()).to_owned());
                defs.bindings.insert(key, None);
                continue;
            }
            Item::Use(import) => {
                collect_bindings(import, path, defs);
                continue;
            }
            _ => continue,
        };
        set.insert(normalize_ident(&ident.to_string()).to_owned());
    }
}

fn collect_bindings(import: &ItemUse, path: &[String], defs: &mut Definitions) {
    let mut leaves = Vec::new();
    flatten_use_tree(&import.tree, &mut Vec::new(), &mut leaves);
    for leaf in leaves {
        if leaf.is_glob || leaf.is_anonymous {
            continue;
        }
        let Some(name) = leaf.segments.last() else {
            continue;
        };
        let name = normalize_ident(name).to_owned();
        let mut key = path.to_vec();
        key.push(leaf.rename.unwrap_or_else(|| name.clone()));
        let local = leaf.segments.first().is_some_and(|root| root == "crate")
            && leaf.segments.get(1) == path.first();
        defs.bindings.insert(key, local.then_some(name));
    }
}

fn classify_entry(parent: SourceScope, name: &str) -> SourceScope {
    if parent == SourceScope::Test || is_test_entry(name) {
        SourceScope::Test
    } else {
        SourceScope::Production
    }
}

fn is_test_entry(name: &str) -> bool {
    matches!(name, "tests" | "tests.rs" | "testing.rs") || name.ends_with("_tests.rs")
}

struct Diagnostics<'a> {
    path: &'a Path,
    errors: &'a mut Vec<String>,
}

impl Diagnostics<'_> {
    fn report(&mut self, span: Span, message: impl fmt::Display) {
        let pos = span.start();
        self.errors.push(format!(
            "{}:{}:{}: {message}",
            self.path.display(),
            pos.line,
            pos.column + 1,
        ));
    }
}

struct UseLeaf {
    segments: Vec<String>,
    span: Span,
    is_glob: bool,
    is_anonymous: bool,
    rename: Option<String>,
}

fn flatten_use_tree(tree: &UseTree, prefix: &mut Vec<String>, out: &mut Vec<UseLeaf>) {
    match tree {
        UseTree::Path(path) => {
            prefix.push(path.ident.to_string());
            flatten_use_tree(&path.tree, prefix, out);
            prefix.pop();
        }
        UseTree::Name(name) => {
            let mut segments = prefix.clone();
            if name.ident != "self" || segments.is_empty() {
                segments.push(name.ident.to_string());
            }
            out.push(UseLeaf {
                segments,
                span: name.span(),
                is_glob: false,
                is_anonymous: false,
                rename: None,
            });
        }
        UseTree::Rename(rename) => {
            let mut segments = prefix.clone();
            if rename.ident != "self" || segments.is_empty() {
                segments.push(rename.ident.to_string());
            }
            out.push(UseLeaf {
                segments,
                span: rename.span(),
                is_glob: false,
                is_anonymous: rename.rename == "_",
                rename: Some(normalize_ident(&rename.rename.to_string()).to_owned()),
            });
        }
        UseTree::Glob(glob) => {
            out.push(UseLeaf {
                segments: prefix.clone(),
                span: glob.span(),
                is_glob: true,
                is_anonymous: false,
                rename: None,
            });
        }
        UseTree::Group(group) => {
            for item in &group.items {
                flatten_use_tree(item, prefix, out);
            }
        }
    }
}

trait Rule {
    fn applies_to(&self, scope: SourceScope) -> bool;
    fn check_file(&self, _file: &File, _ctx: &FileContext<'_>, _diagnostics: &mut Diagnostics<'_>) {
    }
    fn check_item(&self, _item: &Item, _ctx: &FileContext<'_>, _diagnostics: &mut Diagnostics<'_>) {
    }
    fn check_restricted(
        &self,
        _vis: &syn::VisRestricted,
        _ctx: &FileContext<'_>,
        _diagnostics: &mut Diagnostics<'_>,
    ) {
    }
    fn check_items(
        &self,
        _items: &[Item],
        _ctx: &FileContext<'_>,
        _diagnostics: &mut Diagnostics<'_>,
    ) {
    }
    fn check_impl(
        &self,
        _item: &syn::ItemImpl,
        _ctx: &FileContext<'_>,
        _diagnostics: &mut Diagnostics<'_>,
    ) {
    }
    fn check_mod(
        &self,
        _item: &syn::ItemMod,
        _ctx: &FileContext<'_>,
        _diagnostics: &mut Diagnostics<'_>,
    ) {
    }
    fn check_macro(
        &self,
        _mac: &Macro,
        _ctx: &FileContext<'_>,
        _diagnostics: &mut Diagnostics<'_>,
    ) {
    }
    fn check_verbatim(
        &self,
        _tokens: &TokenStream,
        _ctx: &FileContext<'_>,
        _diagnostics: &mut Diagnostics<'_>,
    ) {
    }
    fn check_use(
        &self,
        _item: &ItemUse,
        _ctx: &FileContext<'_>,
        _diagnostics: &mut Diagnostics<'_>,
    ) {
    }
    fn check_path(
        &self,
        _path: &syn::Path,
        _ctx: &FileContext<'_>,
        _diagnostics: &mut Diagnostics<'_>,
    ) {
    }
}

#[cfg(test)]
mod tests;
