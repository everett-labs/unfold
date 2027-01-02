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

use super::*;

const MATH: &str = "unfold-math";
const PRICING: &str = "unfold-pricing";
const DENIED: &str = "not an allowed dependency";
const PRIVATE_SUB: &str = "cannot reach into private submodule `crate::parity::screen`";

fn layer(name: &str, module: &str, source: &str) -> Vec<String> {
    let path = format!("src/{module}.rs");
    let mut files = vec![(path.as_str(), source)];
    if name == CORE && module.split('/').next() != Some("parity") {
        files.push(("src/parity.rs", "mod screen;"));
    }
    scan_rule(&LayerBoundaries, name, &files)
}

fn core(module: &str, source: &str) -> Vec<String> {
    layer(CORE, module, source)
}

fn scan_pricing(module: &str, source: &str) -> Vec<String> {
    layer(PRICING, module, source)
}

#[test]
fn layer_rules_only_apply_to_registered_crates() {
    for name in [CORE, MATH, PRICING, "xtask", "bindings"] {
        let errors = scan_files(name, &[("src/ir/chain.rs", "use std::sync::OnceLock;")]);
        let active = matches!(name, CORE | MATH | PRICING);
        assert_eq!(errors.len(), usize::from(active));
    }
}

#[test]
fn valid_downward_edges_and_test_exemptions_pass() {
    let carry = r#"
        use crate::contract::ContractSpec;
        use crate::ir::chain::PreparedChain;
        use crate::ir::chain::RawPrice;
        #[cfg(test)] mod tests {
            use clarabel::solver::DefaultSolver;
            use crate::engine::unfold;
            use crate::ir::surface::SurfaceRef;
            use crate::support::parallel::map_indices;
            #[test] fn gated_code_is_exempt() {
                let _ = (crate::pricing::black::black_price, ::clarabel::algebra::CscMatrix,);
            }
        }
    "#;
    accepts(&core("ir/carry", carry));

    let pricing = r#"
        use crate::ir::carry::Carry;
        use crate::support::error::Result;
        use unfold_math::interp_clamped;
        use exn::bail;
    "#;
    accepts(&core("pricing/carry", pricing));

    let calendar = r#"
        use crate::ir::surface::SurfaceRef;
        use crate::pricing::american::ExerciseTree;
        use crate::pricing::black::black_price;
        use crate::support::error::Result;
    "#;
    accepts(&core("pricing/calendar", calendar));

    let calibration = r#"
        use clarabel::algebra::CscMatrix;
        use clarabel::solver::DefaultSolver;
        use crate::ir::surface::SurfaceRef;
        use crate::book::Contrast;
        use crate::pricing::american::ExerciseTree;
        use crate::support::parallel::map_indices;
    "#;
    accepts(&core("calibrate/qp", calibration));

    let parity = r#"
        use clarabel::solver::DefaultSolver;
        use crate::ir::carry::Carry;
        use crate::book::Contrast;
        use crate::pricing::black::black_price;
        use crate::support::error::Result;
    "#;
    accepts(&core("parity/qp", parity));
}

#[test]
fn contract_is_a_leaf_with_limited_dependencies_and_no_reexports() {
    accepts(&core("contract", "use serde::Serialize;"));
    let imports = r#"
        use crate::support::error::Result;
        use crate::contract::OptionKind::Call;
        pub enum OptionKind { Call }
    "#;
    accepts(&core("contract", imports));
    let items = r#"
        pub struct ContractSpec;
        impl ContractSpec {}
        #[cfg(test)] mod tests {}
    "#;
    accepts(&core("contract", items));

    for source in [
        "use crate::ir::chain::RawPrice;",
        "use crate::support::serialization::serialize_finite;",
        "use crate::support::parallel::map_indices;",
    ] {
        rejects(&core("contract", source), DENIED);
    }

    let errors = core("support/error", "use crate::contract::ContractSpec;");
    rejects(&errors, DENIED);

    for source in ["mod child;", "pub(crate) mod child {}"] {
        rejects(&core("contract", source), "leaf modules cannot declare");
    }
    rejects(&core("contract/child", ""), "unregistered submodule");

    for source in [
        "pub use crate::support::error::Result;",
        "pub(crate) use crate::support::error::Result;",
        "pub extern crate serde;",
        "pub(crate) extern crate serde;",
    ] {
        rejects(&core("contract", source), "re-exports are only allowed");
    }
}

#[test]
fn ir_stages_are_flat_except_in_tests() {
    accepts(&core("ir", "pub(crate) mod chain;"));
    accepts(&core("ir/chain", "use crate::contract::ContractSpec;"));
    accepts(&core("ir/chain", "#[cfg(test)] mod tests;"));
    accepts(&core("ir/spline", "use crate::ir::carry::Carry;"));

    for source in ["mod child;", "pub(crate) mod child {}", "mod tests {}"] {
        rejects(&core("ir/chain", source), "IR stages must be flat");
    }
    rejects(&core("ir/spline/child", ""), "IR stages must be flat");

    let gated = "#[cfg(test)] mod tests { mod helper {} }";
    accepts(&core("ir/carry", gated));
    accepts(&core("ir/surface/child", "#![cfg(test)]"));
    accepts(&core("ir/chain/tests", "mod child;"));

    accepts(&core("pricing/black", "mod child;"));
    accepts(&core("pricing/black/child", ""));
}

#[test]
fn ir_rejects_disallowed_dependencies_and_parent_globs() {
    for item in ["error::Result", "serialization::serialize_finite"] {
        let source = format!("use crate::support::{item};");
        rejects(&core("ir/carry", &source), DENIED);
    }
    for source in ["use exn::bail;", "fn fail() { exn::bail!(err); }"] {
        let errors = core("ir/carry", source);
        rejects(&errors, "external crate `exn` is forbidden");
    }

    let source = r#"
        use crate::support::parallel::map_indices;
        use crate::support::*;
        fn f() { crate::support::parallel::map_slice(&[], |x| *x); }
    "#;
    assert_counts(&core("ir/carry", source), &[("crate::support", 3)]);

    let source = "use crate::ir::spline::CallSpline; use crate::ir::*;";
    let errors = core("ir/carry", source);
    assert_eq!(errors.len(), 2);
    assert!(errors[0].contains("reverse internal dependency on `crate::ir::spline`"));
    assert!(errors[1].contains("cannot glob-import parent module `crate::ir::*`"));
}

#[test]
fn api_depends_on_ir_and_engine_but_not_the_solver_or_later_stages() {
    accepts(&core("api", "pub(crate) mod surface;"));
    let source = "use crate::ir::surface::SurfaceRef; use crate::engine::FitConfig;";
    accepts(&core("api/surface", source));

    let surface = "use crate::api::surface::Surface;";
    rejects(&core("api/expiry", surface), "reverse internal dependency");
    rejects(&core("engine/fit", surface), DENIED);
    let solver = "use clarabel::solver::DefaultSolver;";
    rejects(&core("api/surface", solver), "is forbidden");
}

#[test]
fn extern_crate_self_cannot_bypass_layer_checks() {
    for module in ["contract", "ir/chain", "pricing/black", "engine/fit"] {
        for source in [
            "extern crate self;",
            "extern crate self as local; use local::ir::chain::RawPrice;",
            r#"
                fn f() {
                    extern crate self as local;
                    let _: Option<local::ir::chain::RawPrice> = None;
                }
            "#,
        ] {
            rejects(&core(module, source), "must use `crate::`");
        }
        accepts(&core(module, "#[cfg(test)] extern crate self as local;"));
    }
}

#[test]
fn external_crates_are_restricted_by_layer() {
    for module in ["support/error", "contract", "ir/carry"] {
        let errors = core(module, "use unfold_math::log_ratio;");
        rejects(&errors, "external crate `unfold_math` is forbidden");
    }

    let solver = r#"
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
    for module in [
        "support/serialization",
        "contract",
        "ir/spline",
        "pricing/american",
        "book/quotes",
        "query/expiry",
        "snapshot/codec",
        "engine/pipeline",
    ] {
        let errors = core(module, solver);
        assert_counts(&errors, &[("external crate `clarabel` is forbidden", 7)]);
    }
}

#[test]
fn cross_layer_references_report_the_forbidden_dependency() {
    for (module, target, item) in [
        ("ir/spline", "pricing", "black::black_price"),
        ("pricing/american", "calibrate", "SplineConfig"),
        ("query/audit", "engine", "FitConfig"),
        ("support/error", "ir", "chain::RawPrice"),
        ("calibrate/european", "parity", "estimate"),
        ("parity/joint", "calibrate", "SplineConfig"),
        ("query/expiry", "book", "Contrast"),
        ("snapshot/codec", "query", "audit::AuditReport"),
    ] {
        let source = format!("use crate::{target}::{item};");
        assert_one(&core(module, &source), &format!("crate::{target}"));
    }

    for source in [
        "fn bypass() { let _ = crate::parity::estimate(x); }",
        "fn macro_bypass() { let _ = vec![crate::parity::estimate(x)]; }",
    ] {
        assert_one(&core("calibrate/european", source), "crate::parity");
    }
}

#[test]
fn unregistered_modules_and_invalid_sibling_dependencies_are_diagnosed() {
    let top = core("mystery", "pub fn f() {}");
    assert_one(&top, "unregistered top-level module `mystery`");
    let child = core("ir/mystery", "");
    assert_one(&child, "unregistered submodule `ir::mystery`");

    let serialize = "use crate::support::serialization::serialize_finite;";
    let isolated = "independent leaf may not depend on sibling `crate::support::serialization`";
    assert_one(&core("support/error", serialize), isolated);

    let tree = "use crate::pricing::american::ExerciseTree;";
    let reverse = "reverse internal dependency on `crate::pricing::american`";
    assert_one(&core("pricing/black", tree), reverse);
}

#[test]
fn stage_dependency_matrices_enforce_order_and_independence() {
    let pricing = "black carry shape clock american pricer calendar";
    let reverse = "reverse internal dependency";
    for (name, parent, children, error) in [
        (CORE, "ir/", "chain carry spline surface", reverse),
        (CORE, "pricing/", pricing, reverse),
        (MATH, "", "arithmetic gaussian interp stats", DENIED),
        (PRICING, "american/", "grid lattice tree tangent", reverse),
        (
            PRICING,
            "american/tangent/",
            "jet spot forward adjoint",
            reverse,
        ),
    ] {
        let prefix = parent.replace('/', "::");
        for (source_index, source) in children.split_whitespace().enumerate() {
            for (target_index, target) in children.split_whitespace().enumerate() {
                let import = format!("use crate::{prefix}{target}::Item;");
                let errors = layer(name, &format!("{parent}{source}"), &import);
                if source_index == target_index || (source_index > target_index && name != MATH) {
                    accepts(&errors);
                } else {
                    assert_one(&errors, error);
                }
            }
        }
    }
}

#[test]
fn math_root_requires_known_modules_and_named_public_reexports() {
    let source = "mod gaussian; pub use crate::gaussian::norm_pdf;";
    accepts(&layer(MATH, "lib", source));
    for source in [
        "pub mod gaussian;",
        "mod unknown;",
        "pub use crate::stats::*;",
        "pub use serde::Serialize;",
    ] {
        assert_one(&layer(MATH, "lib", source), "named public re-exports");
    }
}

#[test]
fn pricing_root_exports_black_and_defines_option_kind() {
    let exports = r#"
        mod black;
        pub mod american;
        pub use crate::black::BlackTerms;
        pub use crate::black::black_price;
    "#;
    accepts(&layer(PRICING, "lib", exports));

    let option = r#"
        mod black;
        pub mod american;
        pub enum OptionKind { Call, Put }
        impl OptionKind {}
    "#;
    accepts(&layer(PRICING, "lib", option));

    let source = r#"
        use crate::OptionKind;
        struct Price;
        impl Price {}
    "#;
    accepts(&layer(PRICING, "black", source));

    let source = "#[derive(serde::Serialize)] pub enum OptionKind { Call, Put }";
    assert_one(&layer(PRICING, "lib", source), "external crate `serde`");

    for source in [
        "pub mod black;",
        "pub use crate::black::*;",
        "pub use crate::black::black_price as _;",
        "pub use crate::american::ExerciseTree;",
        "mod american;",
        "mod unknown;",
        "pub use unfold_math::norm_cdf;",
    ] {
        assert_one(&layer(PRICING, "lib", source), "named public re-exports");
    }
}

#[test]
fn option_kind_methods_cannot_depend_on_root_reexports() {
    let scan = |export: &str, method: &str| {
        let source = format!(
            r#"
                pub use crate::black::{export};
                impl OptionKind {{ {method} }}
            "#
        );
        layer(PRICING, "lib", &source)
    };
    for body in [
        "crate::american::run();",
        "use crate::black::black_price;",
        "crate::black::black_price();",
        "crate::black_price();",
        "black_price();",
    ] {
        let method = format!("fn leak() {{ {body} }}");
        assert_one(&scan("black_price", &method), DENIED);
    }
    let check = |value: &str| {
        let method = format!("fn check(x: f64) {{ debug_assert!({value} > 0.0); }}");
        scan("MIN_VARIANCE", &method)
    };
    accepts(&check("x"));
    assert_one(&check("MIN_VARIANCE"), DENIED);
}

#[test]
fn kernel_dependencies_are_checked_in_imports_types_macros_and_attributes() {
    for source in [
        "use serde::Serialize;",
        "extern crate exn as errors;",
        "type Solver = ::clarabel::Solver;",
        "run!(rayon::join);",
        "#[derive(serde::Serialize)] struct Data;",
        "#[cfg_attr(unix, derive(serde::Serialize))] struct Data;",
    ] {
        for module in ["arithmetic", "gaussian", "interp", "stats"] {
            assert_one(&layer(MATH, module, source), "external crate");
        }
        for module in ["black", "american/tangent/adjoint"] {
            assert_one(&layer(PRICING, module, source), "external crate");
        }
    }
}

#[test]
fn american_entry_exports_only_named_items_from_private_direct_children() {
    let entry = r#"
        mod grid;
        mod lattice;
        mod tree;
        mod tangent;
        pub use crate::american::{grid::TreeSchedule, tree::{ExerciseTree, TreePrices}, tangent::Tangent};
        #[cfg(test)] mod tests;
    "#;
    accepts(&scan_pricing("american", entry));

    for source in ["pub mod tangent;", "pub(crate) mod lattice;"] {
        let errors = scan_pricing("american", source);
        assert_counts(&errors, &[("branch children must be private", 1)]);
    }
    for source in [
        "pub(crate) use crate::american::tangent::Tangent;",
        "pub use crate::american::tangent::{Tangent, trace_fits as _};",
        "pub use crate::american::tangent::trace_fits as tree;",
        "pub use crate::american::tangent::tree;",
        "pub use crate::american::tangent::*;",
        "pub use crate::american::tangent::Decision::*;",
        "pub use crate::american::tangent::{self, Tangent};",
        "pub use crate::american::tangent::forward::TraceUnavailable;",
        "pub use crate::american::unknown::Item;",
        "pub use crate::black::black_price;",
        "pub use crate::black::tangent::Tangent;",
        "pub use other::american::tangent::Tangent;",
        "pub use self::tangent::Tangent;",
        "pub use ::crate::american::tangent::Tangent;",
        "pub use crate::american::tangent::{};",
    ] {
        let errors = scan_pricing("american", source);
        assert_one(&errors, "named public re-exports");
    }
}

#[test]
fn american_entry_cannot_be_test_only() {
    let source = "#![cfg(test)] pub mod hack {} pub(crate) use crate::black::black_price;";
    assert_one(&scan_pricing("american", source), "cannot be test-only");
}

#[test]
fn american_entry_cannot_reexport_a_nested_module() {
    let entry = "mod tangent; pub use crate::american::tangent::adjoint;";
    let files = [
        ("src/american.rs", entry),
        ("src/american/tangent.rs", "mod adjoint;"),
        ("src/american/tangent/adjoint.rs", ""),
    ];
    assert_one(&scan_files(PRICING, &files), "named public re-exports");
}

#[test]
fn american_entry_is_a_pure_branch() {
    for source in [
        "pub struct ExerciseTree;",
        "fn price() {}",
        "type Price = f64;",
        "impl ExerciseTree {}",
        "use crate::black::black_price;",
        "pub extern crate unfold_math;",
        "wrap!(pub use crate::american::tangent::Tangent;);",
        "fn f() { pub use crate::american::tangent::Tangent; }",
    ] {
        rejects(&scan_pricing("american", source), "branch entry `american`");
    }
    assert_one(&scan_pricing("american", "mod tree {}"), "external modules");
}

#[test]
fn tangent_orchestrates_and_reexports_direct_children() {
    let entry = r#"
        mod jet;
        mod spot;
        mod forward;
        mod adjoint;

        use crate::american::tangent::adjoint::SpotAdjoint;

        pub use crate::american::tangent::forward::TraceUnavailable;
        pub use crate::american::tangent::jet::ExerciseGradient;
        pub use crate::american::tangent::spot::DividendSpec;
        pub use crate::american::tangent::spot::SpotKnot;

        pub struct Tangent { adjoint: SpotAdjoint }
        impl Tangent { pub fn trace_fits() -> bool { true } }
        pub struct TangentPrice { pub gradient: ExerciseGradient }
    "#;
    accepts(&scan_files(
        PRICING,
        &[
            (
                "src/american.rs",
                "mod tangent; pub use crate::american::tangent::ExerciseGradient;",
            ),
            ("src/american/tangent.rs", entry),
            (
                "src/american/tangent/jet.rs",
                "pub struct ExerciseGradient;",
            ),
            (
                "src/american/tangent/spot.rs",
                "pub struct SpotKnot; pub struct DividendSpec;",
            ),
            (
                "src/american/tangent/forward.rs",
                "pub struct TraceUnavailable;",
            ),
            (
                "src/american/tangent/adjoint.rs",
                "pub(super) struct SpotAdjoint;",
            ),
        ],
    ));
    for source in [
        "pub use crate::american::tangent::jet::*;",
        "pub use crate::american::tangent::jet::ExerciseGradient as spot;",
        "pub use crate::american::tangent::spot::inner::SpotKnot;",
        "pub use crate::american::tree::ExerciseTree;",
        "pub use crate::american::tangent::other::Item;",
        "pub(crate) use crate::american::tangent::jet::Jet;",
    ] {
        assert_one(
            &scan_pricing("american/tangent", source),
            "named public re-exports",
        );
    }
    for source in [
        "pub extern crate unfold_math;",
        "wrap!(pub use crate::american::tangent::spot::SpotKnot;);",
        "fn f() { pub use crate::american::tangent::jet::Jet; }",
    ] {
        assert_one(
            &scan_pricing("american/tangent", source),
            "re-exports are only allowed",
        );
    }
}

#[test]
fn only_registered_external_children_are_allowed_in_branches() {
    for (parent, child) in [
        ("american", "extra"),
        ("american/grid", "extra"),
        ("american/lattice", "extra"),
        ("american/tree", "extra"),
        ("american/tangent", "extra"),
        ("american/tangent/spot", "extra"),
        ("american/tangent/forward", "extra"),
    ] {
        let declaration = format!("mod {child};");
        assert_one(
            &scan_pricing(parent, &declaration),
            "unregistered submodule",
        );
        assert_one(
            &scan_pricing(&format!("{parent}/{child}"), ""),
            "unregistered submodule",
        );
    }
    assert_one(
        &scan_pricing("american/tangent", "pub mod jet;"),
        "branch children must be private",
    );
    assert_one(
        &scan_pricing("american/tangent", "mod jet {}"),
        "external modules",
    );
}

#[test]
fn branch_children_cannot_depend_on_ancestor_items_or_reexports() {
    for (module, source) in [
        ("american/grid", "use crate::american::TreeSchedule;"),
        ("american/tree", "use crate::american::TreePrices;"),
        ("american/lattice", "use crate::american as tree;"),
        ("american/tangent", "use crate::american::ExerciseTree;"),
        (
            "american/tangent/jet",
            "use crate::american::tangent::Tangent;",
        ),
        (
            "american/tangent/spot",
            "use crate::american::tangent::ExerciseGradient;",
        ),
        (
            "american/tangent/forward",
            "use crate::american::tangent::SpotKnot;",
        ),
        (
            "american/tangent/adjoint",
            "type T = crate::american::tangent::TangentPrice;",
        ),
        (
            "american/tangent/adjoint",
            "use crate::american::tangent::*;",
        ),
        (
            "american/tangent/adjoint",
            "wrap!(crate::american::SpotKnot);",
        ),
    ] {
        assert_one(
            &scan_pricing(module, source),
            "cannot depend on parent branch",
        );
    }
}

#[test]
fn american_stages_can_use_preceding_stages() {
    assert_one(
        &scan_pricing("black", "use crate::american::Tangent;"),
        DENIED,
    );
    let shared = r#"
        use crate::OptionKind;
        use crate::black::black_price;
        use unfold_math::log_ratio;
    "#;
    for stage in ["grid", "lattice", "tree", "tangent", "tangent/forward"] {
        accepts(&scan_pricing(&format!("american/{stage}"), shared));
    }
    for target in ["grid::Grid", "lattice::rollback", "tree::ExerciseTree"] {
        let import = format!("use crate::american::{target};");
        assert_one(&scan_pricing("american/tangent/jet", &import), DENIED);
    }
    for module in [
        "american/tangent/jet",
        "american/tangent/spot",
        "american/tangent/adjoint",
    ] {
        assert_one(
            &scan_pricing(module, "use crate::black::black_price;"),
            DENIED,
        );
    }
    let stages = "use crate::american::{grid::Grid, lattice::rollback, tree::ExerciseTree};";
    for module in [
        "american/tangent",
        "american/tangent/spot",
        "american/tangent/forward",
        "american/tangent/adjoint",
    ] {
        accepts(&scan_pricing(module, stages));
    }
    for source in [
        "type T = crate::american::tangent::adjoint::SpotAdjoint;",
        "wrap!(crate::american::tangent::adjoint::SpotAdjoint);",
    ] {
        assert_one(
            &scan_pricing("american/tangent/forward", source),
            "jet -> spot -> forward -> adjoint",
        );
        assert_one(
            &scan_pricing("american/tree", source),
            "grid -> lattice -> tree -> tangent",
        );
    }
}

#[test]
fn kernel_inherent_impls_must_resolve_to_the_defining_module() {
    for (name, module) in [(MATH, "stats"), (PRICING, "american/tree")] {
        let local =
            "struct Local; impl Local {} impl Display for Local {} #[cfg(test)] impl Other {}";
        accepts(&layer(name, module, local));
    }

    let tree = |source: &str| {
        scan_rule(
            &LayerBoundaries,
            PRICING,
            &[
                ("src/american/tree.rs", source),
                ("src/american/grid.rs", "pub(super) struct Step;"),
            ],
        )
    };
    let import = "use crate::american::grid::Step as Imported;";
    accepts(&tree(&format!("{import} impl Display for Imported {{}}")));
    for block in [
        "impl Imported {}",
        "type Alias = Imported; impl Alias {}",
        "impl crate::american::grid::Step {}",
        "wrap!(impl Imported {});",
    ] {
        assert_one(
            &tree(&format!("{import} {block}")),
            "must live in its defining module, not `american::tree`",
        );
    }

    for (name, owner, other) in [
        (MATH, "stats", "interp"),
        (PRICING, "american/tree", "american/lattice"),
    ] {
        let import = format!(
            "use crate::{}::Data; impl Data {{}}",
            owner.replace('/', "::")
        );
        let errors = scan_rule(
            &LayerBoundaries,
            name,
            &[
                (&format!("src/{owner}.rs"), "pub struct Data;"),
                (&format!("src/{other}.rs"), &import),
            ],
        );
        rejects(
            &errors,
            "inherent impl for `Data` must live in its defining module",
        );
    }
}

#[test]
fn ir_rejects_once_lock_in_production_but_ignores_tests_and_literals() {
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
        r#"
            macro_rules! m {
                () => { struct S { #[cfg(test)] a: u8, b: std::sync::OnceLock<u8> } };
            }
        "#,
    ] {
        let errors = core("ir/chain", source);
        let forbidden = count(&errors, "is forbidden in `ir`");
        assert!(forbidden > 0, "{source}");
        assert_eq!(forbidden, errors.len(), "{errors:?}");
        accepts(&core("pricing/american", source));
    }

    let source = r#"
        #[cfg(test)] mod tests { use std::sync::OnceLock; }
        fn describe() { explain!("OnceLock"); }
    "#;
    accepts(&core("ir/chain", source));
    accepts(&core("ir/spline/tests", "use std::sync::OnceLock;"));

    let imports = "use core::ops::Range; use std::iter::once;";
    accepts(&core("ir/surface", imports));
}

#[test]
fn ir_rejects_interior_mutability_and_synchronization() {
    for source in [
        "use std::cell::RefCell;",
        "use core::{cell::{Cell as Slot}};",
        "type Lock = std::sync::Mutex<u8>;",
        "struct S { cache: std::sync::OnceLock<u8> }",
        "fn read() { let _ = core::sync::atomic::AtomicBool::new(false); }",
        "use std::sync as shared;",
        "use core::cell::*;",
        "make!(nested!(::core::sync::atomic::Ordering::Relaxed));",
        "macro_rules! m { () => { use std::{sync::mpsc, cell::Ref}; } }",
        "make!(RefCell<u8>, RwLock<u8>, Arc<u8>, LazyLock<u8>, AtomicUsize);",
    ] {
        rejects(&core("ir/surface", source), "is forbidden in `ir`");
        accepts(&core("query/cache", source));
        accepts(&core("api/surface", source));
    }
}

#[test]
fn core_root_accepts_registered_modules_named_exports_and_config() {
    for (module, item) in [("contract", "ContractSpec"), ("api", "surface::Surface")] {
        let source = format!("mod {module};\npub use crate::{module}::{item};");
        accepts(&core("lib", &source));
    }
    let source = r#"
        mod parity;
        pub use crate::engine::Fit;
        pub mod config { pub use crate::parity::CarryConfig; }
    "#;
    accepts(&core("lib", source));

    let config = r#"
        pub mod config {
            pub use crate::calibrate::SplineConfig;
            pub use crate::parity::CarryConfig;
            pub use crate::pricing::american::AmericanConfig;
        }
    "#;
    for module in ["lib", "mod"] {
        accepts(&core(module, config));
    }
}

#[test]
fn core_root_and_config_reject_unregistered_modules_and_invalid_exports() {
    for source in [
        "mod hack { fn run() {} }",
        "mod extra;",
        "pub mod engine;",
        "pub(crate) mod parity;",
        "mod parity {}",
        "pub mod config;",
        "pub mod config {} pub mod config {}",
        "use crate::engine::Fit;",
        "pub(crate) use crate::engine::Fit;",
        "fn run() {}",
        "struct Data;",
        "impl Data {}",
        "macro_rules! make { () => {} }",
        "#[cfg(test)] const VALUE: usize = 0;",
    ] {
        rejects(&core("lib", source), "`lib.rs` permits only");
    }

    for source in [
        "pub use crate::parity::screen::Foo;",
        "pub mod config { pub use crate::parity::{CarryConfig, screen::Foo as Bar}; }",
        "mod parity { pub use crate::parity::screen::Foo; }",
    ] {
        rejects(&core("lib", source), PRIVATE_SUB);
    }
    let glob = core("lib", "pub use crate::parity::*;");
    rejects(&glob, "must re-export a named item");

    for child in [
        "fn run() {}",
        "struct Data;",
        "mod hack;",
        "use std::fmt;",
        "#[cfg(test)] mod tests {}",
    ] {
        let source = format!("pub mod config {{ {child} }}");
        rejects(&core("lib", &source), "config permits only");
    }
}

#[test]
fn library_entries_require_registered_crate_visible_children() {
    for (lib, child) in [
        ("ir", "carry"),
        ("pricing", "american"),
        ("support", "error"),
        ("query", "expiry"),
        ("api", "engine"),
    ] {
        accepts(&core(lib, &format!("pub(crate) mod {child};")));
        for source in [
            "fn f() {}",
            "use std::fmt;",
            "#[cfg(test)] struct Hidden;",
            &format!("mod {child};"),
            &format!("pub mod {child};"),
            &format!("pub(crate) mod {child} {{}}"),
        ] {
            rejects(&core(lib, source), "library entry");
        }
        let extra = "pub(crate) mod extra;";
        for source in [extra, &format!("#[cfg(test)] {extra}")] {
            rejects(&core(lib, source), "unregistered submodule");
        }
    }

    let gated = "#[cfg(test)] pub(crate) mod testing;";
    accepts(&core("support", gated));
    let unknown = "unregistered submodule";
    rejects(&core("support", "pub(crate) mod testing;"), unknown);
    rejects(&core("query", gated), unknown);
    rejects(&core("query/extra", ""), unknown);
}

#[test]
fn facades_require_private_external_children_and_named_exports() {
    let source = r#"
        mod screen;
        pub use crate::parity::screen::{Foo, Bar as Baz};
        pub(crate) use crate::parity::screen::ScreenedCarry;
    "#;
    accepts(&core("parity", source));

    for source in [
        "pub mod screen;",
        "pub(crate) mod screen;",
        "pub(in crate::engine) mod screen;",
        "mod screen {}",
        "use crate::parity::screen::Foo;",
        "pub(super) use crate::parity::screen::Foo;",
        "pub(in crate) use crate::parity::screen::Foo;",
    ] {
        rejects(&core("parity", source), "facade entry");
    }

    let anonymous = "pub use crate::parity::screen::Foo as _;";
    rejects(&core("parity", anonymous), "must name an item");
}

#[test]
fn facades_forbid_globs_foreign_exports_and_module_exports() {
    for source in [
        "pub(crate) use crate::parity::screen::*;",
        "#[cfg(test)] pub use crate::parity::screen::{Foo, *};",
    ] {
        rejects(&core("parity", source), "glob re-exports");
    }

    for source in [
        "pub(crate) use crate::ir::carry::Carry;",
        "pub use crate::{parity::screen::Foo, ir::carry::Carry};",
        "pub use std::fmt::Debug;",
        "pub use ::foreign::Foo;",
        "pub use crate::parity;",
    ] {
        rejects(&core("parity", source), "must start with `crate::parity::`");
    }

    for export in [
        "pub use crate::parity::screen;",
        "pub(crate) use crate::parity::screen;",
        "pub use crate::parity::screen as Alias;",
        "pub use crate::parity::r#screen::{self as Alias, Foo};",
        "pub use crate::parity::screen::{Foo, self};",
    ] {
        let source = format!("mod screen;\n{export}");
        rejects(&core("parity", &source), "cannot re-export module");
    }
}

#[test]
fn facades_reject_definitions_and_tests() {
    for module in ["book", "parity", "calibrate", "snapshot", "engine"] {
        for source in [
            "fn run() {}",
            "struct Data;",
            "const N: u8 = 0;",
            "trait Extra {}",
            "impl Data {}",
            "extern crate other;",
            "macro_rules! make { () => {} }",
            "#[cfg(test)] mod tests { fn hidden() {} }",
            "#[cfg(test)] mod tests;",
            "#![cfg(test)] fn hidden() {}",
        ] {
            rejects(&core(module, source), "facade entry");
        }
    }
}

#[test]
fn facade_children_are_only_accessible_within_the_facade() {
    for source in [
        "use crate::parity::screen::screen_american;",
        "use crate::parity::{CarryConfig, r#screen::Foo as Bar};",
        "use crate::parity::screen::*;",
        "fn run() { crate::parity::screen::run(); }",
        "wrap!(nested!(crate::parity::screen::run()));",
        "wrap!(use crate::parity::screen::Foo;);",
        "macro_rules! m { () => { $crate::parity::screen::run() } }",
        "macro m() { crate::parity::screen::run() }",
        "macro_rules! m { () => { use $crate::parity::screen::Foo; } }",
        "fn f() { let _ = vec![#[cfg(test)] 1, crate::parity::screen::secret()]; }",
        r#"
            macro_rules! m {
                () => { fn f(#[cfg(test)] _a: u8, _b: crate::parity::screen::Foo) {} };
            }
        "#,
    ] {
        rejects(&core("engine/pipeline", source), PRIVATE_SUB);
    }

    let sibling = "use crate::parity::screen::ExercisePlateau;";
    accepts(&core("parity/estimate", sibling));

    let source = r#"
        use crate::parity::screen_american;
        fn f() { let _ = crate::calibrate::CashPolicy::Allow; }
    "#;
    accepts(&core("engine/pipeline", source));
}

#[test]
fn production_modules_cannot_override_paths_or_include_source() {
    for source in [
        r#"#[path = "other.rs"] mod hack;"#,
        r#"#[cfg_attr(unix, path = "other.rs")] mod hack;"#,
        r#"mod nested { #[path = "other.rs"] mod hack; }"#,
        r#"fn f() { #[path = "other.rs"] mod hack; }"#,
    ] {
        rejects(&core("engine/api", source), "`#[path]` is forbidden");
    }
    let errors = core("lib", r#"#[path = "other.rs"] mod parity;"#);
    rejects(&errors, "`#[path]` is forbidden");

    for source in [
        r#"include!("hack.rs");"#,
        r#"std::include!("hack.rs");"#,
        r#"core::include!("hack.rs");"#,
        r#"fn f() { ::core::include!("hack.rs"); }"#,
        r#"wrap!(::std::include!("hack.rs"));"#,
        r#"macro_rules! m { () => { include!("hack.rs"); } }"#,
    ] {
        rejects(&core("engine/api", source), "`include!` is forbidden");
    }
    let errors = core("lib", r#"include!("hack.rs");"#);
    rejects(&errors, "`include!` is forbidden");

    let gated = r#"#[cfg(test)] #[path = "other.rs"] mod hack;"#;
    accepts(&core("engine/api", gated));
    let source = r#"#[cfg(test)] include!("test.rs"); const TEXT: &str = include_str!("text");"#;
    accepts(&core("engine/api", source));
}

#[test]
fn a_same_named_function_cannot_mask_a_private_submodule() {
    let entry = r#"
        mod estimate;

        pub(crate) use crate::parity::estimate::estimate;
    "#;
    let uses = "use crate::parity::estimate; use crate::parity::estimate::hidden;";
    let files = [
        ("src/parity.rs", entry),
        ("src/parity/estimate.rs", "pub(crate) fn estimate() {}"),
        ("src/engine/pipeline.rs", uses),
    ];
    let errors = scan_files(CORE, &files);
    rejects(&errors, "may only re-export types");
    let hidden = "private submodule `crate::parity::estimate`";
    assert_eq!(count(&errors, hidden), 2);
}

#[test]
fn impl_ownership_resolves_types_and_traits_across_files_in_the_same_layer() {
    let quotes = r#"
        impl Chain {}
        impl Local for Remote {}
        impl Remote {}
    "#;
    let input = "struct Chain; trait Local {}";
    let chain = "struct Remote; impl Remote {}";
    let files = [
        ("src/book/quotes.rs", quotes),
        ("src/book/input.rs", input),
        ("src/ir/chain.rs", chain),
    ];
    let errors = scan_rule(&LayerBoundaries, CORE, &files);
    let expected =
        "inherent impl for `Remote` must live in its defining top-level module, not `book`";
    assert_one(&errors, expected);
}

#[test]
fn inherent_impls_allow_local_types_and_ignore_gated_code_and_impl_trait() {
    for source in [
        r#"
            struct A<T>(T);
            impl<T> A<T> {}
            enum B {}
            impl B {}
            union C { v: u32 }
            impl C {}
        "#,
        r#"
            mod inner { struct S; impl S {} }
            #[cfg(test)] impl Remote {}
        "#,
        r#"
            mod inner { pub struct A; }
            use crate::query::expiry::inner::A as Local;
            impl Local {}
        "#,
        "struct Local; macro_rules! m { () => { impl Local {} } }",
        "macro_rules! m { () => { #[cfg(test)] impl Remote {} } }",
        r#"wrap!(#[cfg(test)] use $crate::engine::Fit; #[cfg(test)] { include!("a"); });"#,
        "make!(fn f() -> impl Iterator<Item=u8> { values() });",
    ] {
        accepts(&core("query/expiry", source));
    }
}

#[test]
fn aliases_and_local_type_arguments_do_not_grant_impl_ownership() {
    for source in [
        "type Alias = Remote; impl Alias {}",
        "type Alias<T> = Remote<T>; impl<T> Alias<T> {}",
        "struct Local; impl Remote<Local> {}",
        "struct Local; impl crate::ir::chain::Local {}",
        "#[cfg(test)] struct Remote; impl Remote {}",
        "fn f() { impl Remote {} }",
    ] {
        rejects(&core("query/expiry", source), "inherent impl for");
    }

    for binding in [
        "type A = Remote;",
        "use crate::ir::chain::A;",
        "use crate::ir::chain::Remote as A;",
        "use foreign::A;",
    ] {
        let source = ["mod inner { struct A; }", binding, "impl A {}"].join("\n");
        rejects(&core("query/expiry", &source), "inherent impl for");
    }

    for source in [
        "macro_rules! m { ($body:block) => { impl Remote { fn run() $body } } }",
        "macro_rules! m { () => { impl $crate::ir::chain::Remote {} } }",
    ] {
        rejects(&core("query/expiry", source), "inherent impl for `Remote`");
    }

    let nested = "outer!(inner!(impl Display for Remote {}));";
    rejects(&core("query/expiry", nested), "orphan impl");
}

#[test]
fn trait_impls_follow_locality_and_type_parameter_coverage_rules() {
    let source = r#"
        struct Local;
        trait Here {}
        impl Here for Remote {}
        impl fmt::Display for Local {}
        impl From<&Local> for Remote {}
        impl<'a> From<&'a mut Local> for Remote {}
        impl Other<Remote, Local> for Foreign {}
    "#;
    accepts(&core("api/surface", source));
    for source in [
        "struct Local; impl Display for Box<Local> {}",
        "struct Local; impl<T> Other<&Local, T> for Remote {}",
        "struct Local; impl<T> Other<Vec<T>, Local> for Remote {}",
    ] {
        accepts(&core("api/surface", source));
    }

    for source in [
        "struct Local; impl Display for Remote<Local> {}",
        "struct Local; impl From<Vec<Local>> for Remote {}",
        "struct Local; impl<T> From<Local> for T {}",
        "struct Local; impl<T> Other<&T, Local> for Remote {}",
        "struct Local; impl<T> Other<Box<T>, Local> for Remote {}",
        "impl fmt::Display for Remote {}",
        "impl From<&Other> for Remote {}",
        "type Alias = Remote; impl From<&Alias> for Foreign {}",
    ] {
        rejects(&core("api/surface", source), "orphan impl");
    }
}

#[test]
fn external_solvers_are_confined_to_approved_submodules() {
    let clarabel_use = "use clarabel::solver::DefaultSolver;";
    for allowed in ["parity/qp", "parity/sparse", "calibrate/qp"] {
        accepts(&core(allowed, clarabel_use));
    }
    for denied in [
        "parity/joint",
        "parity/pairs",
        "calibrate/american",
        "calibrate/spline",
    ] {
        rejects(
            &core(denied, clarabel_use),
            "external dependency `clarabel` is confined to",
        );
    }

    let quad_use = "use ricemath_quad::quad;";
    for allowed in [
        "query/expiry/distribution",
        "query/expiry/distribution/expectation",
        "query/expiry/distribution/integration",
    ] {
        accepts(&core(allowed, quad_use));
    }
    for denied in ["query/expiry/delta", "calibrate/spline", "pricing/black"] {
        rejects(
            &core(denied, quad_use),
            "external dependency `ricemath_quad` is confined to",
        );
    }

    let tree_use = "use unfold_pricing::american::ExerciseTree;";
    for allowed in [
        "pricing/american",
        "pricing/pricer",
        "calibrate/american/seed",
    ] {
        accepts(&core(allowed, tree_use));
    }
    for denied in [
        "calibrate/american/step",
        "calibrate/spline",
        "parity/pairs",
        "query/expiry",
    ] {
        rejects(
            &core(denied, tree_use),
            "external dependency `unfold_pricing::american` is confined to",
        );
    }
    for bypass in [
        "use unfold_pricing::*;",
        "extern crate unfold_pricing as up;",
        "use unfold_pricing as up;",
    ] {
        rejects(
            &core("calibrate/american/step", bypass),
            "external dependency `unfold_pricing::american` is confined to",
        );
    }
    // Non-american helpers from unfold_pricing remain allowed across layers.
    accepts(&core(
        "calibrate/american/step",
        "use unfold_pricing::total_variance;",
    ));
    // Test-only imports remain exempt.
    accepts(&core(
        "parity/pairs",
        "#[cfg(test)] mod tests { use clarabel::solver::DefaultSolver; }",
    ));
}
