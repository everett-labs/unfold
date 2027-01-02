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

#[macro_use]
mod walk;

mod imports;
mod layers;
mod syntax;
mod tokens;
mod visibility;

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::io;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::slice::from_ref;

use proc_macro2::Span;
use syn::Item;
use syn::Type;
use syn::UseTree;
use syn::Visibility;
use syn::spanned::Spanned;

use crate::ROOT;
use crate::lint::imports::ImportPaths;
use crate::lint::layers::LayerBoundaries;
use crate::lint::layers::enforces_layers;
use crate::lint::layers::is_facade;
use crate::lint::syntax::ForbiddenMacros;
use crate::lint::syntax::ItemLayout;
use crate::lint::syntax::SafeFloatClamp;
use crate::lint::syntax::WideTupleParameters;
use crate::lint::visibility::Production;
use crate::lint::visibility::VisibilityHygiene;
use crate::lint::walk::Context;
use crate::lint::walk::Rule;
use crate::lint::walk::is_test_only;
use crate::lint::walk::item_attrs;
use crate::lint::walk::walk_file;

pub(super) fn check() -> io::Result<()> {
    // Index all libraries before walking any consumers, regardless of directory order.
    let mut scans = Vec::new();
    let root = Path::new(ROOT);
    let mut workspace = WorkspaceModules::new();
    for parent in ["crates", "bindings"] {
        for (name, path) in entries(&root.join(parent))? {
            let source_dir = path.join("src");
            if source_dir.is_dir() {
                let scan = CrateScan::collect(&name, &source_dir)?;
                if parent == "crates" && source_dir.join("lib.rs").is_file() {
                    workspace.insert(name.replace('-', "_"), scan.index.modules.clone());
                }
                scans.push(scan);
            }
        }
    }
    scans.push(CrateScan::collect("xtask", &root.join("xtask/src"))?);
    let errors = scans
        .into_iter()
        .flat_map(|scan| scan.run(RULES, &workspace));
    finish(errors.collect(), "AST checks passed");
    Ok(())
}

pub(super) fn entries(dir: &Path) -> io::Result<Vec<(String, PathBuf)>> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        entries.push((name, entry.path()));
    }
    Ok(entries)
}

pub(super) fn finish(mut errors: Vec<String>, message: &str) {
    if !errors.is_empty() {
        errors.sort();
        for error in errors {
            eprintln!("{error}");
        }
        process::exit(1);
    }
    println!("{message}");
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SourceScope {
    Production,
    Test,
}

const RULES: &[&dyn Rule] = &[
    &ForbiddenMacros,
    &ImportPaths,
    &LayerBoundaries,
    &ItemLayout,
    &SafeFloatClamp,
    &VisibilityHygiene,
    &WideTupleParameters,
];

type Key = Vec<String>;

type WorkspaceModules = BTreeMap<String, BTreeSet<Key>>;

type Names = BTreeMap<String, BTreeSet<String>>;

enum ImportTarget {
    Crate(Key),
    Alias(Option<Key>),
}

#[derive(Default)]
struct CrateIndex {
    crate_name: String,
    modules: BTreeSet<Key>,
    test_modules: BTreeSet<Key>,
    root_reexports: BTreeSet<String>,
    types: BTreeMap<Key, Scope>,
    aliases: BTreeSet<Key>,
    values: BTreeMap<Key, BTreeSet<String>>,
    imports: BTreeMap<Key, ImportTarget>,
    exports: BTreeMap<Key, Scope>,
    layer_types: Names,
    layer_traits: Names,
    layer_imports: Names,
    production: RefCell<Production>,
}

impl CrateIndex {
    fn collect_items(&mut self, items: &[Item], module: &[String]) {
        let layer = module.first().filter(|_| enforces_layers(&self.crate_name));
        let mut values = BTreeSet::new();
        let mut gated_modules = BTreeSet::new();
        let mut live_modules = BTreeSet::new();

        for item in items {
            match item {
                Item::Mod(child) if child.content.is_none() && is_test_only(&child.attrs) => {
                    gated_modules.insert(qualified(module, &child.ident));
                }
                _ if is_test_only(item_attrs(item)) => continue,
                Item::Mod(child) => {
                    let path = qualified(module, &child.ident);
                    if let Some((_, children)) = &child.content {
                        self.collect_items(children, &path);
                    }
                    live_modules.insert(path);
                }
                Item::Use(item_use) => self.collect_import(item_use, module),
                Item::Type(alias) => {
                    let key = qualified(module, &alias.ident);
                    let target = nominal_path(&alias.ty)
                        .filter(|path| path.leading_colon.is_none())
                        .map(|path| resolve_path(module, &path_segments(path)));
                    self.aliases.insert(key.clone());
                    self.imports.insert(key, ImportTarget::Alias(target));
                }
                _ => {
                    let Some((ident, visibility, kind)) = item_decl(item) else {
                        continue;
                    };
                    if kind == DeclKind::Value {
                        values.insert(ident_name(ident));
                        continue;
                    }

                    let scope = Scope::from_vis(visibility, module);
                    self.types.insert(qualified(module, ident), scope);

                    let Some(layer) = layer else { continue };
                    let owners = match item {
                        Item::Trait(_) => &mut self.layer_traits,
                        Item::TraitAlias(_) => continue,
                        _ => &mut self.layer_types,
                    };
                    owners
                        .entry(layer.clone())
                        .or_default()
                        .insert(ident_name(ident));
                }
            }
        }

        // A production sibling can share the name of a test-only declaration.
        self.test_modules
            .extend(gated_modules.difference(&live_modules).cloned());
        self.modules.extend(live_modules);
        self.values
            .entry(module.to_vec())
            .or_default()
            .extend(values);
    }

    fn collect_import(&mut self, item: &syn::ItemUse, module: &[String]) {
        let relative = item.leading_colon.is_none();
        let facade = match module {
            [top] if is_facade(&self.crate_name, top) => Some(top),
            _ => None,
        };

        for leaf in use_leaves(&item.tree) {
            let parts = leaf.segments;
            let Some(last) = parts.last() else { continue };
            if leaf.is_glob || leaf.is_anonymous {
                continue;
            }

            let name = leaf.rename.unwrap_or_else(|| last.clone());
            if module.len() == 1 && enforces_layers(&self.crate_name) {
                self.layer_imports
                    .entry(module[0].clone())
                    .or_default()
                    .insert(name.clone());
            }
            if module.is_empty()
                && !matches!(item.vis, Visibility::Inherited)
                && !matches!(name.as_str(), "crate" | "self" | "super")
            {
                self.root_reexports.insert(name.clone());
            }

            let crate_rooted = relative && parts[0] == "crate";
            if crate_rooted && facade.is_some_and(|top| parts.get(1) == Some(top)) {
                let target = parts[1..].to_vec();
                if matches!(item.vis, Visibility::Public(_)) {
                    self.exports.insert(target, Scope::Public);
                } else if is_crate_vis(&item.vis) {
                    self.exports.entry(target).or_insert(Scope::Crate);
                }
            }

            let mut key = module.to_vec();
            key.push(name);
            let target = if crate_rooted {
                ImportTarget::Crate(parts[1..].to_vec())
            } else {
                ImportTarget::Alias(relative.then(|| resolve_path(module, &parts)))
            };
            self.imports.insert(key, target);
        }
    }
}

struct ParsedSource {
    relative: PathBuf,
    scope: SourceScope,
    module_path: Key,
    source: String,
    file: syn::File,
}

#[derive(Default)]
struct CrateScan {
    index: CrateIndex,
    src_root: PathBuf,
    parsed: Vec<ParsedSource>,
    errors: Vec<String>,
}

impl CrateScan {
    fn new(name: &str, source_dir: &Path) -> Self {
        Self {
            index: CrateIndex {
                crate_name: name.to_owned(),
                ..CrateIndex::default()
            },
            src_root: source_dir.to_owned(),
            ..Self::default()
        }
    }

    fn collect(name: &str, source_dir: &Path) -> io::Result<Self> {
        let mut scan = Self::new(name, source_dir);
        scan.collect_dir(source_dir, SourceScope::Production)?;
        Ok(scan)
    }

    fn collect_dir(&mut self, dir: &Path, inherited: SourceScope) -> io::Result<()> {
        for (name, path) in entries(dir)? {
            let scope = classify_entry(inherited, &name);
            if path.symlink_metadata()?.is_dir() {
                self.collect_dir(&path, scope)?;
            } else if name.ends_with(".rs") {
                self.collect_source(&path, scope, fs::read_to_string(&path)?);
            }
        }
        Ok(())
    }

    fn collect_source(&mut self, path: &Path, scope: SourceScope, source: String) {
        let relative = path.strip_prefix(ROOT).unwrap_or(path).to_owned();
        let module_path = module_path_for(&self.src_root, path);
        let file = match syn::parse_file(&source) {
            Ok(file) => file,
            Err(error) => {
                let mut diag = Diagnostics::new(&relative, &mut self.errors);
                return diag.report(
                    error.span(),
                    format_args!("failed to parse Rust source: {error}"),
                );
            }
        };
        if scope == SourceScope::Production && !is_test_only(&file.attrs) {
            if !module_path.is_empty() {
                self.index.modules.insert(module_path.clone());
            }
            self.index.collect_items(&file.items, &module_path);
        }
        self.parsed.push(ParsedSource {
            relative,
            scope,
            module_path,
            source,
            file,
        });
    }

    fn run(mut self, rules: &[&dyn Rule], workspace_modules: &WorkspaceModules) -> Vec<String> {
        let index = &mut self.index;
        index
            .root_reexports
            .retain(|name| !index.modules.contains(from_ref(name)));

        for entry in self.parsed {
            let mut diag = Diagnostics::new(&entry.relative, &mut self.errors);
            let ctx = Context {
                index,
                workspace_modules,
                scope: entry.scope,
                is_crate_root: entry.module_path.is_empty(),
                module_path: entry.module_path,
                in_block: false,
                in_visibility: false,
                source: &entry.source,
            };
            walk_file(&entry.file, ctx, rules, &mut diag);
        }

        self.index.production.into_inner().check(&mut self.errors);
        self.errors
    }
}

fn module_path_for(src_root: &Path, file: &Path) -> Key {
    let rel = file.strip_prefix(src_root).unwrap_or(file);
    let mut key: Key = rel
        .iter()
        .map(|component| component.to_string_lossy().into())
        .collect();
    if let Some(last) = key.pop() {
        let stem = last.strip_suffix(".rs").unwrap_or(&last);
        if !matches!(stem, "lib" | "main" | "mod") {
            key.push(stem.into());
        }
    }
    key
}

fn classify_entry(parent: SourceScope, name: &str) -> SourceScope {
    match name {
        "tests" | "tests.rs" | "testing.rs" => SourceScope::Test,
        _ if name.ends_with("_tests.rs") => SourceScope::Test,
        _ => parent,
    }
}

struct Diagnostics<'a> {
    path: &'a Path,
    errors: &'a mut Vec<String>,
}

impl<'a> Diagnostics<'a> {
    fn new(path: &'a Path, errors: &'a mut Vec<String>) -> Self {
        Self { path, errors }
    }

    fn report(&mut self, span: Span, message: impl fmt::Display) {
        let position = span.start();
        let location = format!(
            "{}:{}:{}",
            self.path.display(),
            position.line,
            position.column + 1
        );
        self.errors.push(format!("{location}: {message}"));
    }
}

struct UseLeaf {
    segments: Vec<String>,
    span: Span,
    is_glob: bool,
    is_anonymous: bool,
    rename: Option<String>,
}

fn use_leaves(tree: &UseTree) -> Vec<UseLeaf> {
    fn visit(tree: &UseTree, prefix: &mut Key, leaves: &mut Vec<UseLeaf>) {
        let (ident, rename) = match tree {
            UseTree::Path(path) => {
                prefix.push(ident_name(&path.ident));
                visit(&path.tree, prefix, leaves);
                prefix.pop();
                return;
            }
            UseTree::Group(group) => {
                for child in &group.items {
                    visit(child, prefix, leaves);
                }
                return;
            }
            UseTree::Name(name) => (Some(&name.ident), None),
            UseTree::Rename(rename) => (Some(&rename.ident), Some(ident_name(&rename.rename))),
            UseTree::Glob(_) => (None, None),
        };
        let mut segments = prefix.clone();
        if let Some(name) = ident.filter(|name| *name != "self" || segments.is_empty()) {
            segments.push(ident_name(name));
        }
        leaves.push(UseLeaf {
            segments,
            span: tree.span(),
            is_glob: ident.is_none(),
            is_anonymous: rename.as_deref() == Some("_"),
            rename,
        });
    }

    let mut leaves = Vec::new();
    visit(tree, &mut Vec::new(), &mut leaves);
    leaves
}

fn normalize_ident(raw: &str) -> &str {
    raw.strip_prefix("r#").unwrap_or(raw)
}

fn ident_name(ident: &syn::Ident) -> String {
    normalize_ident(&ident.to_string()).to_owned()
}

fn path_segments(path: &syn::Path) -> Key {
    path.segments
        .iter()
        .map(|segment| ident_name(&segment.ident))
        .collect()
}

fn qualified(module: &[String], ident: &syn::Ident) -> Key {
    let mut key = module.to_vec();
    key.push(ident_name(ident));
    key
}

fn resolve_path(module: &[String], path: &[String]) -> Key {
    let mut result = module.to_vec();
    for segment in path {
        match segment.as_str() {
            "crate" => result.clear(),
            "self" => {}
            "super" => {
                result.pop();
            }
            _ => result.push(segment.clone()),
        }
    }
    result
}

// References preserve locality. A local type nested in Vec<Local> does not
// make Vec local, nor does an associated type inherit its owner's locality.
fn nominal_path(ty: &Type) -> Option<&syn::Path> {
    match ty {
        Type::Reference(reference) => nominal_path(&reference.elem),
        Type::Group(group) => nominal_path(&group.elem),
        Type::Paren(path) => nominal_path(&path.elem),
        Type::Path(path) if path.qself.is_none() => Some(&path.path),
        _ => None,
    }
}

fn is_crate_vis(vis: &Visibility) -> bool {
    matches!(
        vis,
        Visibility::Restricted(restricted)
            if restricted.in_token.is_none() && restricted.path.is_ident("crate")
    )
}

#[derive(PartialEq)]
enum DeclKind {
    Type,
    Trait,
    Alias,
    Value,
    Mod,
}

fn item_decl(item: &Item) -> Option<(&syn::Ident, &Visibility, DeclKind)> {
    Some(match item {
        Item::Struct(declaration) => (&declaration.ident, &declaration.vis, DeclKind::Type),
        Item::Union(declaration) => (&declaration.ident, &declaration.vis, DeclKind::Type),
        Item::Enum(declaration) => (&declaration.ident, &declaration.vis, DeclKind::Type),
        Item::Trait(declaration) => (&declaration.ident, &declaration.vis, DeclKind::Trait),
        Item::TraitAlias(declaration) => (&declaration.ident, &declaration.vis, DeclKind::Trait),
        Item::Type(declaration) => (&declaration.ident, &declaration.vis, DeclKind::Alias),
        Item::Fn(declaration) => (&declaration.sig.ident, &declaration.vis, DeclKind::Value),
        Item::Const(declaration) => (&declaration.ident, &declaration.vis, DeclKind::Value),
        Item::Static(declaration) => (&declaration.ident, &declaration.vis, DeclKind::Value),
        Item::Mod(declaration) => (&declaration.ident, &declaration.vis, DeclKind::Mod),
        _ => return None,
    })
}

#[derive(Clone, PartialEq, Eq)]
enum Scope {
    Restricted(Key),
    Crate,
    Public,
}

impl Scope {
    fn from_vis(vis: &Visibility, module: &[String]) -> Self {
        match vis {
            Visibility::Inherited => Self::Restricted(module.to_vec()),
            Visibility::Public(_) => Self::Public,
            Visibility::Restricted(restricted) if restricted.path.is_ident("crate") => Self::Crate,
            Visibility::Restricted(restricted) => {
                Self::Restricted(resolve_path(module, &path_segments(&restricted.path)))
            }
        }
    }

    fn contains(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Public, _) | (Self::Crate, Self::Crate | Self::Restricted(_)) => true,
            (Self::Restricted(owner), Self::Restricted(child)) => child.starts_with(owner),
            _ => false,
        }
    }

    fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Public, _) | (_, Self::Public) => Self::Public,
            (Self::Restricted(left), Self::Restricted(right)) => {
                let common = left.iter().zip(right).take_while(|(a, b)| a == b).count();
                if common == 0 {
                    Self::Crate
                } else {
                    Self::Restricted(left[..common].to_vec())
                }
            }
            _ => Self::Crate,
        }
    }
}

#[cfg(test)]
mod tests;
