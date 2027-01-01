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

//! Declarative layered DAG and external-crate boundary policy for `unfold-core`.
//!
//! Production dependencies point to the same layer or an allowed earlier layer.
//! The policy table also orders submodules and confines Clarabel to the two solvers.
//! Runtime caches such as `OnceLock` belong outside the intermediate representation.

use std::fmt;

use proc_macro2::Span;
use proc_macro2::TokenStream;
use syn::File;
use syn::Item;
use syn::ItemUse;
use syn::Macro;
use syn::Path;
use syn::spanned::Spanned;

use crate::lint::Diagnostics;
use crate::lint::FileContext;
use crate::lint::Rule;
use crate::lint::SourceScope;
use crate::lint::flatten_use_tree;
use crate::lint::layers::InternalOrder::Independent;
use crate::lint::layers::InternalOrder::Ordered;
use crate::lint::layers::InternalOrder::Unrestricted;
use crate::lint::layers::InternalTarget::Module;
use crate::lint::layers::InternalTarget::Submodule;
use crate::lint::tokens::ScannedItem;
use crate::lint::tokens::normalize_ident;
use crate::lint::tokens::scan_tokens;
use crate::lint::walk::is_test_only;

enum PathKind {
    Use { is_glob: bool },
    Inline,
}

struct PathRef<'a> {
    leading_colon: bool,
    segments: &'a [String],
    span: Span,
    kind: PathKind,
}

const TARGET_CRATE: &str = "unfold-core";

#[derive(Clone, Copy)]
enum InternalTarget {
    Module(&'static str),
    Submodule(&'static str, &'static str),
}

impl InternalTarget {
    fn matches(self, rel: &[String]) -> bool {
        match self {
            Self::Module(module) => rel.first().map(String::as_str) == Some(module),
            Self::Submodule(module, sub) => {
                rel.first().map(String::as_str) == Some(module)
                    && rel.get(1).map(String::as_str) == Some(sub)
            }
        }
    }
}

impl fmt::Display for InternalTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Module(module) => f.write_str(module),
            Self::Submodule(module, sub) => write!(f, "{module}::{sub}"),
        }
    }
}

#[derive(Clone, Copy)]
enum InternalOrder {
    Unrestricted,
    Independent(&'static [&'static str]),
    Ordered(&'static [&'static str]),
}

struct LayerPolicy {
    module: &'static str,
    layer: &'static str,
    allowed_internal: &'static [InternalTarget],
    internal_order: InternalOrder,
    forbidden_external: &'static [&'static str],
}

const LAYER_POLICIES: &[LayerPolicy] = &[
    LayerPolicy {
        module: "support",
        layer: "L0",
        allowed_internal: &[Module("support")],
        internal_order: Independent(&["error", "numerics", "parallel"]),
        forbidden_external: &["clarabel"],
    },
    LayerPolicy {
        module: "ir",
        layer: "L1",
        allowed_internal: &[
            Submodule("support", "error"),
            Submodule("support", "numerics"),
            Module("ir"),
        ],
        internal_order: Ordered(&["prices", "contract", "input", "chain", "carry", "spline"]),
        forbidden_external: &["clarabel"],
    },
    LayerPolicy {
        module: "pricing",
        layer: "L2",
        allowed_internal: &[Module("support"), Module("ir"), Module("pricing")],
        internal_order: Ordered(&["black", "surface", "american", "calendar"]),
        forbidden_external: &["clarabel"],
    },
    LayerPolicy {
        module: "prepare",
        layer: "L3a",
        allowed_internal: &[
            Module("support"),
            Module("ir"),
            Module("pricing"),
            Module("prepare"),
        ],
        internal_order: Unrestricted,
        forbidden_external: &["clarabel"],
    },
    LayerPolicy {
        module: "parity",
        layer: "L3b",
        allowed_internal: &[
            Module("support"),
            Module("ir"),
            Module("pricing"),
            Module("prepare"),
            Module("parity"),
        ],
        internal_order: Unrestricted,
        forbidden_external: &[],
    },
    LayerPolicy {
        module: "calibrate",
        layer: "L3b",
        allowed_internal: &[
            Module("support"),
            Module("ir"),
            Module("pricing"),
            Module("prepare"),
            Module("calibrate"),
        ],
        internal_order: Unrestricted,
        forbidden_external: &[],
    },
    LayerPolicy {
        module: "query",
        layer: "L3b",
        allowed_internal: &[
            Module("support"),
            Module("ir"),
            Module("pricing"),
            Module("query"),
        ],
        internal_order: Unrestricted,
        forbidden_external: &["clarabel"],
    },
    LayerPolicy {
        module: "snapshot",
        layer: "L3b",
        allowed_internal: &[
            Module("support"),
            Module("ir"),
            Module("pricing"),
            Module("snapshot"),
        ],
        internal_order: Unrestricted,
        forbidden_external: &["clarabel"],
    },
    LayerPolicy {
        module: "engine",
        layer: "L4",
        allowed_internal: &[
            Module("support"),
            Module("ir"),
            Module("pricing"),
            Module("prepare"),
            Module("parity"),
            Module("calibrate"),
            Module("query"),
            Module("snapshot"),
            Module("engine"),
        ],
        internal_order: Unrestricted,
        forbidden_external: &["clarabel"],
    },
];

pub(super) struct LayerBoundaries;

impl Rule for LayerBoundaries {
    fn applies_to(&self, scope: SourceScope) -> bool {
        scope == SourceScope::Production
    }

    fn check_file(&self, file: &File, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        if ctx.crate_name != TARGET_CRATE {
            return;
        }
        let span = file
            .items
            .first()
            .map_or_else(Span::call_site, Spanned::span);
        let Some(top) = ctx.module_path.first().map(String::as_str) else {
            return;
        };
        let Some(policy) = policy_for(top) else {
            diagnostics.report(
                span,
                format_args!(
                    "unregistered top-level module `{top}` in `{TARGET_CRATE}`; add it to the layer table in `xtask/src/lint/layers.rs`"
                ),
            );
            return;
        };
        if let Some(sub) = ctx.module_path.get(1).map(String::as_str) {
            check_registered_submodule(policy, sub, span, diagnostics);
        }
    }

    fn check_items(
        &self,
        items: &[Item],
        ctx: &FileContext<'_>,
        diagnostics: &mut Diagnostics<'_>,
    ) {
        let Some(policy) = active_policy(ctx) else {
            return;
        };
        for item in items {
            match item {
                Item::ExternCrate(ext) if !is_test_only(&ext.attrs) => {
                    let raw = ext.ident.to_string();
                    let name = normalize_ident(&raw);
                    if policy.forbidden_external.contains(&name) {
                        report_forbidden_external(policy, ctx, name, ext.ident.span(), diagnostics);
                    }
                }
                Item::Mod(item_mod)
                    if !is_test_only(&item_mod.attrs)
                        && item_mod.content.is_some()
                        && ctx.module_path.len() == 1 =>
                {
                    let raw = item_mod.ident.to_string();
                    let sub = normalize_ident(&raw);
                    check_registered_submodule(policy, sub, item_mod.ident.span(), diagnostics);
                }
                _ => {}
            }
        }
    }

    fn check_use(&self, item: &ItemUse, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        let Some(policy) = active_policy(ctx) else {
            return;
        };
        let mut leaves = Vec::new();
        flatten_use_tree(&item.tree, &mut Vec::new(), &mut leaves);
        for leaf in leaves {
            let segments: Vec<String> = leaf
                .segments
                .iter()
                .map(|seg| normalize_ident(seg).to_owned())
                .collect();
            check_path_ref(
                policy,
                PathRef {
                    leading_colon: item.leading_colon.is_some(),
                    segments: &segments,
                    span: leaf.span,
                    kind: PathKind::Use {
                        is_glob: leaf.is_glob,
                    },
                },
                ctx,
                diagnostics,
            );
        }
    }

    fn check_path(&self, path: &Path, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        let Some(policy) = active_policy(ctx) else {
            return;
        };
        let leading_colon = path.leading_colon.is_some();
        if ctx.in_visibility {
            return;
        }
        if !leading_colon && path.segments.len() == 1 {
            let ident = &path.segments[0].ident;
            if policy.module == "ir" {
                check_cache(
                    policy,
                    normalize_ident(&ident.to_string()),
                    ident.span(),
                    ctx,
                    diagnostics,
                );
            }
            return;
        }
        let segments: Vec<String> = path
            .segments
            .iter()
            .map(|seg| normalize_ident(&seg.ident.to_string()).to_owned())
            .collect();
        let span = path
            .segments
            .first()
            .map_or_else(|| path.span(), |seg| seg.ident.span());
        check_path_ref(
            policy,
            PathRef {
                leading_colon,
                segments: &segments,
                span,
                kind: PathKind::Inline,
            },
            ctx,
            diagnostics,
        );
    }

    fn check_macro(&self, mac: &Macro, ctx: &FileContext<'_>, diagnostics: &mut Diagnostics<'_>) {
        self.check_verbatim(&mac.tokens, ctx, diagnostics);
    }

    fn check_verbatim(
        &self,
        tokens: &TokenStream,
        ctx: &FileContext<'_>,
        diagnostics: &mut Diagnostics<'_>,
    ) {
        let Some(policy) = active_policy(ctx) else {
            return;
        };
        scan_tokens(tokens, &mut |item| match item {
            ScannedItem::Use(item) => self.check_use(item, ctx, diagnostics),
            ScannedItem::Ident(ident) => {
                check_cache(policy, &ident.name, ident.span, ctx, diagnostics);
            }
            ScannedItem::Path(path) => {
                let Some(first) = path.segments.first() else {
                    return;
                };
                if path.in_visibility {
                    return;
                }
                if path.preceded_by_dollar && first.name != "crate" {
                    // The metavariable is unknown, but a literal suffix still names a type.
                    for segment in &path.segments[1..] {
                        check_cache(policy, &segment.name, segment.span, ctx, diagnostics);
                    }
                    return;
                }
                let segments: Vec<_> = path.segments.iter().map(|s| s.name.clone()).collect();
                check_path_ref(
                    policy,
                    PathRef {
                        leading_colon: path.leading_colon,
                        segments: &segments,
                        span: first.span,
                        kind: PathKind::Inline,
                    },
                    ctx,
                    diagnostics,
                );
            }
        });
    }
}

fn active_policy(ctx: &FileContext<'_>) -> Option<&'static LayerPolicy> {
    if ctx.crate_name != TARGET_CRATE {
        return None;
    }
    let top = ctx.module_path.first().map(String::as_str)?;
    policy_for(top)
}

fn policy_for(module: &str) -> Option<&'static LayerPolicy> {
    LAYER_POLICIES.iter().find(|policy| policy.module == module)
}

fn source_label(ctx: &FileContext<'_>) -> String {
    ctx.module_path.join("::")
}

fn format_allowed_internal(allowed: &[InternalTarget]) -> String {
    allowed
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

fn check_registered_submodule(
    policy: &LayerPolicy,
    sub: &str,
    span: Span,
    diagnostics: &mut Diagnostics<'_>,
) {
    let declared = match policy.internal_order {
        Unrestricted => return,
        Independent(subs) | Ordered(subs) => subs,
    };
    if !declared.contains(&sub) {
        diagnostics.report(
            span,
            format_args!(
                "unregistered submodule `{}::{sub}` in `{TARGET_CRATE}` ({}); add it to `{}`'s submodule policy in `xtask/src/lint/layers.rs`",
                policy.module, policy.layer, policy.module
            ),
        );
    }
}

fn report_forbidden_external(
    policy: &LayerPolicy,
    ctx: &FileContext<'_>,
    crate_name: &str,
    span: Span,
    diagnostics: &mut Diagnostics<'_>,
) {
    diagnostics.report(
        span,
        format_args!(
            "layer violation in `{}` ({}): external crate `{crate_name}` is forbidden in `{}`",
            source_label(ctx),
            policy.layer,
            policy.module,
        ),
    );
}

fn check_cache(
    policy: &LayerPolicy,
    name: &str,
    span: Span,
    ctx: &FileContext<'_>,
    diagnostics: &mut Diagnostics<'_>,
) {
    if policy.module == "ir" && name == "OnceLock" {
        diagnostics.report(
            span,
            format_args!(
                "layer violation in `{}` (L1): `OnceLock` is forbidden in `ir`",
                source_label(ctx)
            ),
        );
    }
}

fn check_path_ref(
    policy: &LayerPolicy,
    path: PathRef<'_>,
    ctx: &FileContext<'_>,
    diagnostics: &mut Diagnostics<'_>,
) {
    let Some(first) = path.segments.first().map(String::as_str) else {
        return;
    };
    for segment in path.segments {
        check_cache(policy, segment, path.span, ctx, diagnostics);
    }
    let (is_use, is_glob) = match path.kind {
        PathKind::Use { is_glob } => (true, is_glob),
        PathKind::Inline => (false, false),
    };
    if !path.leading_colon && first == "crate" {
        check_internal(
            policy,
            &path.segments[1..],
            path.span,
            is_glob,
            ctx,
            diagnostics,
        );
    } else if (is_use || path.leading_colon || path.segments.len() >= 2)
        && policy.forbidden_external.contains(&first)
    {
        report_forbidden_external(policy, ctx, first, path.span, diagnostics);
    }
}

fn check_internal(
    policy: &LayerPolicy,
    rel: &[String],
    span: Span,
    is_glob: bool,
    ctx: &FileContext<'_>,
    diagnostics: &mut Diagnostics<'_>,
) {
    let Some(target_top) = rel.first().map(String::as_str) else {
        diagnostics.report(
            span,
            format_args!(
                "layer violation in `{}` ({}): cannot import crate root directly",
                source_label(ctx),
                policy.layer,
            ),
        );
        return;
    };
    // Crate-root re-exports are reported with a more specific diagnostic by `imports.rs`.
    if ctx.root_reexports.contains(target_top) {
        return;
    }

    if !policy.allowed_internal.iter().any(|rule| rule.matches(rel)) {
        let target = format_forbidden_target(policy, target_top, rel.get(1).map(String::as_str));
        diagnostics.report(
            span,
            format_args!(
                "layer violation in `{}` ({}): `{target}` is not an allowed dependency of `{}` (allowed: {})",
                source_label(ctx),
                policy.layer,
                policy.module,
                format_allowed_internal(policy.allowed_internal),
            ),
        );
        return;
    }

    if target_top == policy.module {
        check_internal_order(
            policy,
            rel.get(1).map(String::as_str),
            span,
            is_glob,
            ctx,
            diagnostics,
        );
    }
}

fn format_forbidden_target(
    policy: &LayerPolicy,
    target_top: &str,
    target_sub: Option<&str>,
) -> String {
    let has_submodule_rule = policy
        .allowed_internal
        .iter()
        .any(|rule| matches!(rule, Submodule(m, _) if *m == target_top));
    if let Some(sub) = target_sub.filter(|_| has_submodule_rule) {
        return format!("crate::{target_top}::{sub}");
    }
    format!("crate::{target_top}")
}

fn check_internal_order(
    policy: &LayerPolicy,
    target_sub: Option<&str>,
    span: Span,
    is_glob: bool,
    ctx: &FileContext<'_>,
    diagnostics: &mut Diagnostics<'_>,
) {
    let Some(src_sub) = ctx.module_path.get(1).map(String::as_str) else {
        return;
    };
    match (policy.internal_order, target_sub) {
        (Unrestricted, _) => {}
        (Independent(_) | Ordered(_), None) => {
            if is_glob {
                diagnostics.report(
                    span,
                    format_args!(
                        "layer violation in `{}` ({}): cannot glob-import parent module `crate::{}::*` across constrained submodules",
                        source_label(ctx),
                        policy.layer,
                        policy.module,
                    ),
                );
            }
        }
        (Independent(leaves), Some(dst_sub)) => {
            if leaves.contains(&src_sub) && dst_sub != src_sub {
                diagnostics.report(
                    span,
                    format_args!(
                        "layer violation in `{}` ({}): independent leaf may not depend on sibling `crate::{}::{dst_sub}`",
                        source_label(ctx),
                        policy.layer,
                        policy.module,
                    ),
                );
            }
        }
        (Ordered(order), Some(dst_sub)) => {
            let Some(src_idx) = order.iter().position(|&name| name == src_sub) else {
                return;
            };
            match order.iter().position(|&name| name == dst_sub) {
                Some(dst_idx) if dst_idx <= src_idx => {}
                Some(_) => diagnostics.report(
                    span,
                    format_args!(
                        "layer violation in `{}` ({}): reverse internal dependency on `crate::{}::{dst_sub}` (allowed order: {})",
                        source_label(ctx),
                        policy.layer,
                        policy.module,
                        order.join(" -> "),
                    ),
                ),
                None => diagnostics.report(
                    span,
                    format_args!(
                        "layer violation in `{}` ({}): target `crate::{}::{dst_sub}` is not a registered submodule in `{}` (allowed order: {})",
                        source_label(ctx),
                        policy.layer,
                        policy.module,
                        policy.module,
                        order.join(" -> "),
                    ),
                ),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::path::PathBuf;

    use crate::lint::CrateScan;
    use crate::lint::RULES;
    use crate::lint::SourceScope;
    use crate::lint::layers::LayerBoundaries;

    fn scan_unfold(scope: SourceScope, module_path: &[&str], source: &str) -> Vec<String> {
        let mut errors = Vec::new();
        let mut scan = CrateScan::new("unfold-core", Path::new("src"), &mut errors);
        let rel = if module_path.is_empty() {
            PathBuf::from("crates/unfold-core/src/lib.rs")
        } else {
            PathBuf::from(format!(
                "crates/unfold-core/src/{}.rs",
                module_path.join("/")
            ))
        };
        let path: Vec<String> = module_path.iter().map(|s| (*s).to_owned()).collect();
        scan.collect_source(rel, scope, path, source);
        scan.run(&[&LayerBoundaries]);
        errors
    }

    #[test]
    fn workspace_rules_enforce_layers_only_in_unfold_core() {
        for name in ["unfold-core", "xtask", "bindings"] {
            let mut errors = Vec::new();
            let mut scan = CrateScan::new(name, Path::new("src"), &mut errors);
            scan.collect_source(
                PathBuf::from("src/ir/input.rs"),
                SourceScope::Production,
                vec!["ir".into(), "input".into()],
                "use std::sync::OnceLock;",
            );
            scan.run(RULES);
            assert_eq!(
                errors.len(),
                usize::from(name == "unfold-core"),
                "{name}: {errors:?}"
            );
        }
    }

    #[test]
    fn valid_downward_edges_and_test_exemptions_pass() {
        let ir_carry = r#"
use crate::ir::chain::PreparedChain;
use crate::ir::contract::ContractSpec;
use crate::ir::prices::RawPrice;
use crate::support::error::Result;
use crate::support::numerics::interp_clamped;

#[cfg(test)]
mod tests {
    use clarabel::solver::DefaultSolver;

    use crate::engine::unfold;
    use crate::pricing::surface::Surface;
    use crate::support::parallel::map_indices;

    #[test]
    fn test_code_is_exempt() {
        let _ = (
            crate::pricing::black::black_price,
            ::clarabel::algebra::CscMatrix,
        );
    }
}
"#;
        assert!(scan_unfold(SourceScope::Production, &["ir", "carry"], ir_carry).is_empty());

        let calibrate_qp = r#"
use clarabel::algebra::CscMatrix;
use clarabel::solver::DefaultSolver;

use crate::pricing::surface::Surface;
use crate::prepare::quotes::Screen;
use crate::pricing::american::ExerciseTree;
use crate::support::parallel::map_indices;
"#;
        assert!(
            scan_unfold(SourceScope::Production, &["calibrate", "qp"], calibrate_qp).is_empty()
        );

        let parity_qp = r#"
use clarabel::solver::DefaultSolver;

use crate::ir::carry::CarryCurve;
use crate::prepare::quotes::Screen;
use crate::pricing::black::black_price;
use crate::support::error::Result;
"#;
        assert!(scan_unfold(SourceScope::Production, &["parity", "qp"], parity_qp).is_empty());

        let pricing_calendar = r#"
use crate::pricing::surface::Surface;
use crate::pricing::american::ExerciseTree;
use crate::pricing::black::black_price;
use crate::support::error::Result;
"#;
        assert!(
            scan_unfold(
                SourceScope::Production,
                &["pricing", "calendar"],
                pricing_calendar
            )
            .is_empty()
        );

        let lib_root = r#"
pub mod config {
    pub use crate::calibrate::SplineConfig;
    pub use crate::parity::CarryConfig;
    pub use crate::pricing::american::AmericanConfig;
}
"#;
        assert!(scan_unfold(SourceScope::Production, &[], lib_root).is_empty());
    }

    #[test]
    fn upward_edges_across_layers_are_rejected() {
        for (module_path, source, expected_target) in [
            (
                &["ir", "spline"][..],
                "use crate::pricing::black::black_price;",
                "crate::pricing",
            ),
            (
                &["pricing", "american"][..],
                "use crate::calibrate::SplineConfig;",
                "crate::calibrate",
            ),
            (
                &["query", "audit"][..],
                "use crate::engine::FitConfig;",
                "crate::engine",
            ),
            (
                &["support", "error"][..],
                "use crate::ir::prices::RawPrice;",
                "crate::ir",
            ),
        ] {
            let errors = scan_unfold(SourceScope::Production, module_path, source);
            assert_eq!(errors.len(), 1, "{module_path:?}: {errors:?}");
            assert!(
                errors[0].contains(expected_target),
                "{module_path:?}: {errors:?}"
            );
        }
    }

    #[test]
    fn ir_forbids_support_parallel_and_reverse_internal_edges() {
        let parallel_err = scan_unfold(
            SourceScope::Production,
            &["ir", "carry"],
            "use crate::support::parallel::map_indices;\nuse crate::support::*;\nfn f() { crate::support::parallel::map_slice(&[], |x| *x); }",
        );
        assert_eq!(parallel_err.len(), 3, "{parallel_err:?}");
        assert!(
            parallel_err.iter().all(|e| e.contains("crate::support")),
            "{parallel_err:?}"
        );

        let reverse_err = scan_unfold(
            SourceScope::Production,
            &["ir", "carry"],
            "use crate::ir::spline::CallSpline;\nuse crate::ir::*;",
        );
        assert_eq!(reverse_err.len(), 2, "{reverse_err:?}");
        assert!(
            reverse_err[0].contains("reverse internal dependency on `crate::ir::spline`"),
            "{reverse_err:?}"
        );
        assert!(
            reverse_err[1].contains("cannot glob-import parent module `crate::ir::*`"),
            "{reverse_err:?}"
        );

        let forward_ok = scan_unfold(
            SourceScope::Production,
            &["ir", "spline"],
            "use crate::ir::carry::CarryCurve;\nuse crate::support::error::Result;\nuse crate::support::numerics::norm_cdf;",
        );
        assert!(forward_ok.is_empty(), "{forward_ok:?}");
    }

    #[test]
    fn support_leaves_and_pricing_dag_forbid_invalid_intra_module_edges() {
        let support_cross = scan_unfold(
            SourceScope::Production,
            &["support", "error"],
            "use crate::support::numerics::norm_cdf;",
        );
        assert_eq!(support_cross.len(), 1, "{support_cross:?}");
        assert!(
            support_cross[0]
                .contains("independent leaf may not depend on sibling `crate::support::numerics`"),
            "{support_cross:?}"
        );

        let pricing_reverse = scan_unfold(
            SourceScope::Production,
            &["pricing", "black"],
            "use crate::pricing::american::ExerciseTree;",
        );
        assert_eq!(pricing_reverse.len(), 1, "{pricing_reverse:?}");
        assert!(
            pricing_reverse[0]
                .contains("reverse internal dependency on `crate::pricing::american`"),
            "{pricing_reverse:?}"
        );
    }

    #[test]
    fn ordered_layers_only_allow_dependencies_on_current_or_earlier_modules() {
        for (layer, modules) in [
            (
                "ir",
                &["prices", "contract", "input", "chain", "carry", "spline"][..],
            ),
            ("pricing", &["black", "surface", "american", "calendar"][..]),
        ] {
            for (i, src) in modules.iter().enumerate() {
                for (j, dst) in modules.iter().enumerate() {
                    let source = format!("use crate::{layer}::{dst}::Item;");
                    let errors = scan_unfold(SourceScope::Production, &[layer, src], &source);
                    if j <= i {
                        assert!(errors.is_empty(), "{src} imports {dst}: {errors:?}");
                    } else {
                        assert!(
                            matches!(&errors[..], [e] if e.contains("reverse internal dependency")),
                            "{src} imports {dst}: {errors:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn ir_rejects_cache_imports_and_paths_including_macro_tokens() {
        for source in [
            "use std::sync::OnceLock;",
            "use ::std::sync::{Arc, OnceLock as Cache};",
            "type Cache = std::sync::OnceLock<u8>;",
            "struct Data { cache: OnceLock<u8> }",
            "fn f() { let _ = OnceLock::new(); }",
            "make!(std::sync::OnceLock::new());",
            "make!(nested!(OnceLock<u8>));",
            "macro_rules! cache { ($sync:ident) => { $sync::OnceLock::new() } }",
            "make!(use std::sync::{r#OnceLock as Cache};);",
        ] {
            let errors = scan_unfold(
                SourceScope::Production,
                &["ir", "chain", "delivery"],
                source,
            );
            assert!(
                matches!(&errors[..], [e] if e.contains("`OnceLock` is forbidden")),
                "{source}: {errors:?}"
            );
            let allowed = scan_unfold(SourceScope::Production, &["pricing", "surface"], source);
            assert!(allowed.is_empty(), "{source}: {allowed:?}");
        }
    }

    #[test]
    fn ir_cache_check_skips_tests_and_literals() {
        let source = r#"
            #[cfg(test)]
            mod tests { use std::sync::OnceLock; }
            fn describe() { explain!("OnceLock"); }
        "#;
        assert!(scan_unfold(SourceScope::Production, &["ir", "input"], source).is_empty());
        assert!(
            scan_unfold(
                SourceScope::Test,
                &["ir", "spline"],
                "use std::sync::OnceLock;"
            )
            .is_empty()
        );
    }

    #[test]
    fn horizontal_l3b_edges_and_inline_path_bypasses_are_rejected() {
        for (module_path, source, expected_target) in [
            (
                &["calibrate", "european"][..],
                "use crate::parity::estimate_carry;",
                "crate::parity",
            ),
            (
                &["parity", "joint"][..],
                "use crate::calibrate::SplineConfig;",
                "crate::calibrate",
            ),
            (
                &["query", "expiry"][..],
                "use crate::prepare::quotes::Screen;",
                "crate::prepare",
            ),
            (
                &["snapshot"][..],
                "use crate::query::audit::AuditReport;",
                "crate::query",
            ),
            (
                &["calibrate", "european"][..],
                "fn bypass() { let _ = crate::parity::estimate_carry(x); }",
                "crate::parity",
            ),
            (
                &["calibrate", "european"][..],
                "fn macro_bypass() { let _ = vec![crate::parity::estimate_carry(x)]; }",
                "crate::parity",
            ),
        ] {
            let errors = scan_unfold(SourceScope::Production, module_path, source);
            assert_eq!(errors.len(), 1, "{module_path:?}: {errors:?}");
            assert!(
                errors[0].contains(expected_target),
                "{module_path:?}: {errors:?}"
            );
        }
    }

    #[test]
    fn clarabel_is_rejected_outside_parity_and_calibrate() {
        let source = r#"
extern crate clarabel;
use clarabel as cl;
use clarabel::solver::DefaultSolver;
use ::clarabel::algebra::CscMatrix;

fn inline_uses() {
    let _ = clarabel::solver::DefaultSettings::default();
    let _ = ::clarabel::algebra::CscMatrix::zeros((1, 1));
    let _ = vec![::clarabel::solver::DefaultSolver];
}
"#;
        for module_path in [
            &["support", "numerics"][..],
            &["ir", "spline"][..],
            &["pricing", "american"][..],
            &["prepare", "quotes"][..],
            &["query", "expiry"][..],
            &["snapshot"][..],
            &["engine", "pipeline"][..],
        ] {
            let errors = scan_unfold(SourceScope::Production, module_path, source);
            assert_eq!(errors.len(), 7, "{module_path:?}: {errors:?}");
            assert!(
                errors
                    .iter()
                    .all(|e| e.contains("external crate `clarabel` is forbidden")),
                "{module_path:?}: {errors:?}"
            );
        }
    }

    #[test]
    fn unknown_top_level_module_and_submodule_fail_loudly() {
        let unknown_top = scan_unfold(SourceScope::Production, &["mystery"], "pub fn f() {}");
        assert_eq!(unknown_top.len(), 1, "{unknown_top:?}");
        assert!(
            unknown_top[0].contains("unregistered top-level module `mystery`"),
            "{unknown_top:?}"
        );

        let unknown_sub = scan_unfold(SourceScope::Production, &["ir", "mystery"], "");
        assert_eq!(unknown_sub.len(), 1, "{unknown_sub:?}");
        assert!(
            unknown_sub[0].contains("unregistered submodule `ir::mystery`"),
            "{unknown_sub:?}"
        );
    }
}
