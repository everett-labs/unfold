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
use crate::lint::SourceScope::Production;
use crate::lint::tests::assert_error_counts;
use crate::lint::tests::collect_prod_crate;
use crate::lint::tests::scan_prod_crate;

fn scan_unfold(module: &[&str], source: &str) -> Vec<String> {
    scan_layer("unfold-core", Production, module, source)
}

#[track_caller]
fn accepts_test(module: &[&str], source: &str) {
    let errors = scan_layer("unfold-core", SourceScope::Test, module, source);
    assert!(errors.is_empty(), "{module:?}: {source}: {errors:?}");
}

#[track_caller]
fn accepts(module: &[&str], source: &str) {
    let errors = scan_unfold(module, source);
    assert!(errors.is_empty(), "{module:?}: {source}: {errors:?}");
}

#[track_caller]
fn rejects(module: &[&str], source: &str, message: &str) {
    let errors = scan_unfold(module, source);
    assert!(
        errors.iter().any(|e| e.contains(message)),
        "{module:?}: {source}: expected {message:?}, got {errors:?}"
    );
}

#[track_caller]
fn rejects_once(module: &[&str], source: &str, message: &str) {
    let errors = scan_unfold(module, source);
    assert!(
        matches!(&errors[..], [e] if e.contains(message)),
        "{module:?}: {source}: expected only {message:?}, got {errors:?}"
    );
}

fn scan_pricing(module_path: &[&str], source: &str) -> Vec<String> {
    scan_layer("unfold-pricing", Production, module_path, source)
}

fn scan_layer(
    crate_name: &str,
    scope: SourceScope,
    module_path: &[&str],
    source: &str,
) -> Vec<String> {
    let extra = if crate_name == "unfold-core" && module_path.first() != Some(&"parity") {
        &[("src/parity.rs", "mod screen;")][..]
    } else {
        &[]
    };
    let mut scan = collect_prod_crate(crate_name, extra);
    let file = if module_path.is_empty() {
        "lib".to_owned()
    } else {
        module_path.join("/")
    };
    let rel = format!("crates/{crate_name}/src/{file}.rs");
    let path = module_path.iter().map(|s| (*s).to_owned()).collect();
    scan.collect_source(rel.into(), scope, path, source);
    scan.run(&[&LayerBoundaries], &Default::default())
}

#[test]
fn workspace_rules_enforce_layers_only_in_registered_crates() {
    for (name, expected) in [
        ("unfold-core", 1),
        ("unfold-math", 1),
        ("unfold-pricing", 1),
        ("xtask", 0),
        ("bindings", 0),
    ] {
        let errors = scan_prod_crate(name, &[("src/ir/chain.rs", "use std::sync::OnceLock;")]);
        assert_eq!(errors.len(), expected, "{name}: {errors:?}");
    }
}

#[test]
fn valid_downward_edges_and_test_exemptions_pass() {
    let ir_carry = r#"
use crate::contract::ContractSpec;
use crate::ir::chain::PreparedChain;
use crate::ir::chain::RawPrice;

#[cfg(test)]
mod tests {
    use clarabel::solver::DefaultSolver;

    use crate::engine::unfold;
    use crate::ir::surface::SurfaceRef;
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
    accepts(&["ir", "carry"], ir_carry);

    let pricing_carry = r#"
use crate::ir::carry::Carry;
use crate::support::error::Result;
use unfold_math::interp_clamped;
use exn::bail;
"#;
    accepts(&["pricing", "carry"], pricing_carry);

    let calibrate_qp = r#"
use clarabel::algebra::CscMatrix;
use clarabel::solver::DefaultSolver;

use crate::ir::surface::SurfaceRef;
use crate::book::Contrast;
use crate::pricing::american::ExerciseTree;
use crate::support::parallel::map_indices;
"#;
    accepts(&["calibrate", "qp"], calibrate_qp);

    let parity_qp = r#"
use clarabel::solver::DefaultSolver;

use crate::ir::carry::Carry;
use crate::book::Contrast;
use crate::pricing::black::black_price;
use crate::support::error::Result;
"#;
    accepts(&["parity", "qp"], parity_qp);

    let pricing_calendar = r#"
use crate::ir::surface::SurfaceRef;
use crate::pricing::american::ExerciseTree;
use crate::pricing::black::black_price;
use crate::support::error::Result;
"#;
    accepts(&["pricing", "calendar"], pricing_calendar);

    let lib_root = r#"
pub mod config {
    pub use crate::calibrate::SplineConfig;
    pub use crate::parity::CarryConfig;
    pub use crate::pricing::american::AmericanConfig;
}
"#;
    accepts(&[], lib_root);
}

#[test]
fn contract_depends_only_on_support_errors_and_itself() {
    accepts(&["contract"], "use serde::Serialize;");
    accepts(
        &["contract"],
        "use crate::support::error::Result; use crate::contract::OptionKind::Call; pub enum OptionKind { Call }",
    );
    for source in [
        "use crate::ir::chain::RawPrice;",
        "use crate::support::serialization::serialize_finite;",
        "use crate::support::parallel::map_indices;",
    ] {
        rejects(&["contract"], source, "not an allowed dependency");
    }
    accepts(&["ir", "chain"], "use crate::contract::ContractSpec;");
    rejects(
        &["support", "error"],
        "use crate::contract::ContractSpec;",
        "not an allowed dependency",
    );
}

#[test]
fn all_layers_reject_extern_crate_self() {
    for module in [
        &["contract"][..],
        &["ir", "chain"],
        &["pricing", "black"],
        &["engine", "fit"],
    ] {
        for source in [
            "extern crate self;",
            "extern crate self as local; use local::ir::chain::RawPrice;",
            "fn f() { extern crate self as local; let _: Option<local::ir::chain::RawPrice> = None; }",
        ] {
            rejects(module, source, "must use `crate::`");
        }
        accepts(module, "#[cfg(test)] extern crate self as local;");
    }
}

#[test]
fn leaf_modules_allow_definitions_but_no_production_children_or_reexports() {
    accepts(&[], "mod contract; pub use crate::contract::ContractSpec;");
    accepts(
        &["contract"],
        "pub struct ContractSpec; impl ContractSpec {} #[cfg(test)] mod tests {}",
    );
    for source in ["mod child;", "pub(crate) mod child {}"] {
        rejects(&["contract"], source, "leaf modules cannot declare");
    }
    rejects(&["contract", "child"], "", "unregistered submodule");
    for source in [
        "pub use crate::support::error::Result;",
        "pub(crate) use crate::support::error::Result;",
        "pub extern crate serde;",
        "pub(crate) extern crate serde;",
    ] {
        rejects(&["contract"], source, "re-exports are only allowed");
    }
}

#[track_caller]
fn rejects_import(module: &[&str], layer: &str, item: &str) {
    let target = format!("crate::{layer}");
    rejects_once(module, &format!("use {target}::{item};"), &target);
}

#[test]
fn upward_edges_across_layers_are_rejected() {
    rejects_import(&["ir", "spline"], "pricing", "black::black_price");
    rejects_import(&["pricing", "american"], "calibrate", "SplineConfig");
    rejects_import(&["query", "audit"], "engine", "FitConfig");
    rejects_import(&["support", "error"], "ir", "chain::RawPrice");
}

#[test]
fn ir_stages_forbid_nested_production_modules_and_files() {
    accepts(&["ir"], "pub(crate) mod chain;");
    accepts(&["ir", "chain"], "#[cfg(test)] mod tests;");
    accepts(&["ir", "carry"], "#[cfg(test)] mod tests { mod helper {} }");
    for source in ["mod child;", "pub(crate) mod child {}", "mod tests {}"] {
        rejects(&["ir", "chain"], source, "IR stages must be flat");
    }
    rejects(&["ir", "spline", "child"], "", "IR stages must be flat");
    accepts(&["ir", "surface", "child"], "#![cfg(test)]");
    accepts_test(&["ir", "chain", "tests"], "mod child;");
    accepts(&["pricing", "black"], "mod child;");
    accepts(&["pricing", "black", "child"], "");
}

#[test]
fn ir_rejects_support_and_exn() {
    let module = &["ir", "carry"];
    for source in [
        "use crate::support::error::Result;",
        "use crate::support::serialization::serialize_finite;",
    ] {
        rejects(module, source, "not an allowed dependency");
    }
    for source in ["use exn::bail;", "fn fail() { exn::bail!(err); }"] {
        rejects(module, source, "external crate `exn` is forbidden");
    }

    let errors = scan_unfold(
        module,
        "use crate::support::parallel::map_indices;\nuse crate::support::*;\nfn f() { crate::support::parallel::map_slice(&[], |x| *x); }",
    );
    assert_error_counts(&errors, &[("crate::support", 3)]);
}

#[test]
fn ir_reports_reverse_and_parent_glob_imports_in_source_order() {
    let errors = scan_unfold(
        &["ir", "carry"],
        "use crate::ir::spline::CallSpline;\nuse crate::ir::*;",
    );
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(
        errors[0].contains("reverse internal dependency on `crate::ir::spline`"),
        "{errors:?}"
    );
    assert!(
        errors[1].contains("cannot glob-import parent module `crate::ir::*`"),
        "{errors:?}"
    );
}

#[test]
fn support_leaves_cannot_depend_on_each_other() {
    rejects_once(
        &["support", "error"],
        "use crate::support::serialization::serialize_finite;",
        "independent leaf may not depend on sibling `crate::support::serialization`",
    );
}

#[test]
fn ordered_layers_only_allow_dependencies_on_current_or_earlier_modules() {
    for (layer, modules) in [
        ("ir", &["chain", "carry", "spline", "surface"][..]),
        (
            "pricing",
            &[
                "black", "carry", "shape", "clock", "american", "pricer", "calendar",
            ][..],
        ),
    ] {
        for (i, src) in modules.iter().enumerate() {
            for (j, dst) in modules.iter().enumerate() {
                let source = format!("use crate::{layer}::{dst}::Item;");
                if j <= i {
                    accepts(&[layer, src], &source);
                } else {
                    let message = format!("reverse internal dependency on `crate::{layer}::{dst}`");
                    rejects_once(&[layer, src], &source, &message);
                }
            }
        }
    }
}

#[test]
fn core_foundations_cannot_reach_extracted_numerics() {
    for module in [&["support", "error"][..], &["contract"], &["ir", "carry"]] {
        rejects(
            module,
            "use unfold_math::log_ratio;",
            "external crate `unfold_math` is forbidden",
        );
    }
}

fn check_kernel_edges(name: &str, modules: &[&str], allowed: impl Fn(usize, usize) -> bool) {
    for (i, src) in modules.iter().enumerate() {
        for (j, dst) in modules.iter().enumerate() {
            let source = format!("use crate::{dst}::Item;");
            let errors = scan_layer(name, Production, &[src], &source);
            if allowed(i, j) {
                assert!(errors.is_empty(), "{src} imports {dst}: {errors:?}");
            } else {
                assert!(
                    matches!(&errors[..], [e] if e.contains("not an allowed dependency")),
                    "{src} imports {dst}: {errors:?}"
                );
            }
        }
    }
}

#[test]
fn math_leaves_are_independent() {
    check_kernel_edges(
        "unfold-math",
        &["arithmetic", "gaussian", "interp", "stats"],
        |i, j| i == j,
    );
}

#[test]
fn math_root_only_exposes_named_items_from_registered_leaves() {
    let scan = |source| scan_layer("unfold-math", Production, &[], source);
    let errors = scan("mod gaussian; pub use crate::gaussian::norm_pdf;");
    assert!(errors.is_empty(), "{errors:?}");
    for source in [
        "pub mod gaussian;",
        "mod unknown;",
        "pub use crate::stats::*;",
        "pub use serde::Serialize;",
    ] {
        let errors = scan(source);
        assert!(
            matches!(&errors[..], [e] if e.contains("named public re-exports")),
            "{source}: {errors:?}"
        );
    }
}

#[test]
fn pricing_layers_reject_reverse_dependencies() {
    check_kernel_edges("unfold-pricing", &["black", "american"], |i, j| j <= i);
}

#[test]
fn pricing_root_exposes_named_black_items_and_the_american_module() {
    let errors = scan_pricing(
        &[],
        "mod black; pub mod american; pub use crate::black::BlackTerms; pub use crate::black::black_price;",
    );
    assert!(errors.is_empty(), "{errors:?}");
    for source in [
        "pub mod black;",
        "pub use crate::black::*;",
        "pub use crate::black::black_price as _;",
        "pub use crate::american::ExerciseTree;",
        "mod american;",
        "mod unknown;",
        "pub use unfold_math::norm_cdf;",
    ] {
        let errors = scan_pricing(&[], source);
        assert!(
            matches!(&errors[..], [e] if e.contains("named public re-exports")),
            "{source}: {errors:?}"
        );
    }
}

#[test]
fn pricing_option_kind_is_shared_but_cannot_depend_on_kernels_or_serde() {
    let root = "mod black; pub mod american; pub enum OptionKind { Call, Put } impl OptionKind {}";
    let errors = scan_pricing(&[], root);
    assert!(errors.is_empty(), "{errors:?}");
    let errors = scan_pricing(
        &["black"],
        "use crate::OptionKind; struct Price; impl Price {}",
    );
    assert!(errors.is_empty(), "{errors:?}");
    let errors = scan_pricing(
        &[],
        "#[derive(serde::Serialize)] pub enum OptionKind { Call, Put }",
    );
    assert_error_counts(&errors, &[("external crate `serde`", 1)]);
    for body in [
        "crate::american::run();",
        "use crate::black::black_price;",
        "crate::black::black_price();",
        "crate::black_price();",
        "black_price();",
    ] {
        let source = format!(
            "pub use crate::black::black_price; impl OptionKind {{ fn leak() {{ {body} }} }}"
        );
        let errors = scan_pricing(&[], &source);
        assert!(
            matches!(&errors[..], [e] if e.contains("not an allowed dependency")),
            "{body}: {errors:?}"
        );
    }
}

#[test]
fn pricing_macros_cannot_reach_black_exports_inside_option_kind() {
    let scan = |value: &str| {
        let source = format!(
            "pub use crate::black::MIN_VARIANCE;
                 impl OptionKind {{ fn check(x: f64) {{ debug_assert!({value} > 0.0); }} }}"
        );
        scan_pricing(&[], &source)
    };
    let errors = scan("x");
    assert!(errors.is_empty(), "{errors:?}");
    let errors = scan("MIN_VARIANCE");
    assert_error_counts(&errors, &[("not an allowed dependency", 1)]);
}

#[test]
fn kernel_crates_reject_heavy_dependencies() {
    for source in [
        "use serde::Serialize;",
        "extern crate exn as errors;",
        "type Solver = ::clarabel::Solver;",
        "run!(rayon::join);",
        "#[derive(serde::Serialize)] struct Data;",
    ] {
        for (crate_name, module) in [
            ("unfold-math", &["arithmetic"][..]),
            ("unfold-math", &["gaussian"]),
            ("unfold-math", &["interp"]),
            ("unfold-math", &["stats"]),
            ("unfold-pricing", &["black"]),
            ("unfold-pricing", &["american", "tangent", "adjoint"]),
        ] {
            let errors = scan_layer(crate_name, Production, module, source);
            assert!(
                matches!(&errors[..], [e] if e.contains("external crate")),
                "{source}: {errors:?}"
            );
        }
    }
}

#[test]
fn american_entry_exports_only_named_items_from_private_direct_children() {
    let entry = &["american"];
    let errors = scan_pricing(
        entry,
        "mod rollback; mod tangent; use crate::black::black_price;
         pub use crate::american::{rollback::TreePrices, tangent::{Tangent, trace_fits}};",
    );
    assert!(errors.is_empty(), "{errors:?}");
    for source in ["pub mod tangent;", "pub(crate) mod rollback;"] {
        let errors = scan_pricing(entry, source);
        assert_error_counts(&errors, &[("branch children must be private", 1)]);
    }
    for source in [
        "pub(crate) use crate::american::tangent::Tangent;",
        "pub use crate::american::tangent::{Tangent, trace_fits as _};",
        "pub use crate::american::tangent::trace_fits as grid;",
        "pub use crate::american::tangent::rollback;",
        "pub use crate::american::tangent::*;",
        "pub use crate::american::tangent::Decision::*;",
        "pub use crate::american::tangent::{self, Tangent};",
        "mod tangent { pub mod adjoint; } pub use crate::american::tangent::adjoint;",
        "pub use crate::american::tangent::adjoint::Trace;",
        "pub use crate::american::unknown::Item;",
        "pub use crate::black::black_price;",
        "pub use crate::black::tangent::Tangent;",
        "pub use other::american::tangent::Tangent;",
        "pub use self::tangent::Tangent;",
    ] {
        let errors = scan_pricing(entry, source);
        assert!(
            matches!(&errors[..], [e] if e.contains("named public re-exports")),
            "{source}: {errors:?}"
        );
    }
}

#[test]
fn american_exports_require_an_explicit_use_at_the_branch_root() {
    for source in [
        "pub extern crate unfold_math;",
        "wrap!(pub use crate::american::tangent::Tangent;);",
        "fn f() { pub use crate::american::tangent::Tangent; }",
        "mod tangent { pub use crate::american::rollback::TreePrices; }",
    ] {
        let errors = scan_pricing(&["american"], source);
        assert!(
            matches!(&errors[..], [e] if e.contains("re-exports are only allowed")),
            "{source}: {errors:?}"
        );
    }
}

#[test]
fn american_children_can_use_parent_items_and_earlier_stages() {
    for module in [
        &["american", "grid"][..],
        &["american", "rollback"],
        &["american", "tangent"],
        &["american", "tangent", "adjoint"],
    ] {
        let errors = scan_pricing(
            module,
            "use crate::american::ExerciseTree; use crate::black::black_price; use unfold_math::log_ratio;",
        );
        assert!(errors.is_empty(), "{module:?}: {errors:?}");
    }
    let errors = scan_pricing(
        &["american", "rollback"],
        "use crate::american::grid::Lattice;",
    );
    assert!(errors.is_empty(), "{errors:?}");
    for module in [
        &["american", "tangent"][..],
        &["american", "tangent", "adjoint"],
    ] {
        let errors = scan_pricing(
            module,
            "use crate::american::{grid::Lattice, rollback::MAX_VOL, tangent::Jet, tangent::adjoint::Trace};",
        );
        assert!(errors.is_empty(), "{module:?}: {errors:?}");
    }
}

#[test]
fn american_children_import_items_from_their_defining_modules() {
    let scan = |child: &str| {
        scan_pricing(
            &["american"],
            &format!(
                "pub struct ExerciseTree;
                 use crate::american::rollback::price;
                 use crate::american::tangent as t;
                 pub use crate::american::grid::Lattice;
                 pub use crate::american::tangent::{{Tangent as Sensitivities, trace_fits}};
                 {child}"
            ),
        )
    };
    let errors = scan("mod rollback { use crate::american::{ExerciseTree, grid::Lattice}; }");
    assert!(errors.is_empty(), "{errors:?}");
    for child in [
        "mod rollback { use crate::american::Lattice; }",
        "mod grid { use crate::american::price; }",
        "mod grid { use crate::american::t::Tangent; }",
        "mod grid { fn f() { crate::american::price(); } }",
        "mod grid { use crate::american::Sensitivities; }",
        "mod rollback { fn f() { crate::american::trace_fits(2); } }",
    ] {
        let errors = scan(child);
        assert_error_counts(&errors, &[("from its defining module", 1)]);
    }
}

#[test]
fn american_grid_and_rollback_reject_later_stages_including_adjoint() {
    let grid = &["american", "grid"];
    let errors = scan_pricing(grid, "use crate::american::rollback::MAX_VOL;");
    let reverse = "reverse internal dependency on `crate::american::rollback`";
    assert_error_counts(&errors, &[(reverse, 1)]);
    for module in [grid, &["american", "rollback"]] {
        for source in [
            "use crate::american::tangent::Jet;",
            "use crate::american::tangent::adjoint::Trace;",
            "type T = crate::american::tangent::Jet;",
            "wrap!(crate::american::tangent::adjoint::Trace);",
        ] {
            let errors = scan_pricing(module, source);
            assert!(
                matches!(&errors[..], [e] if e.contains("reverse internal dependency on `crate::american::tangent`")),
                "{source}: {errors:?}"
            );
        }
    }
}

#[test]
fn ir_rejects_caches_cell_and_sync_in_paths_groups_and_macro_tokens() {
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
        for stage in ["chain", "surface"] {
            let errors = scan_unfold(&["ir", stage], source);
            assert!(
                !errors.is_empty() && errors.iter().all(|e| e.contains("is forbidden in `ir`")),
                "{stage}: {source}: {errors:?}"
            );
        }
        accepts(&["pricing", "american"], source);
        accepts(&["query", "cache"], source);
        accepts(&["api", "surface"], source);
    }
    accepts(
        &["ir", "surface"],
        "use core::ops::Range; use std::iter::once;",
    );
}

#[test]
fn ir_cache_check_skips_tests_and_literals() {
    let source = r#"
            #[cfg(test)]
            mod tests { use std::sync::OnceLock; }
            fn describe() { explain!("OnceLock"); }
        "#;
    accepts(&["ir", "chain"], source);
    accepts_test(&["ir", "spline"], "use std::sync::OnceLock;");
}

#[test]
fn horizontal_l3b_edges_and_inline_path_bypasses_are_rejected() {
    for source in [
        "use crate::parity::estimate;",
        "fn bypass() { let _ = crate::parity::estimate(x); }",
        "fn macro_bypass() { let _ = vec![crate::parity::estimate(x)]; }",
    ] {
        rejects_once(&["calibrate", "european"], source, "crate::parity");
    }
    rejects_import(&["parity", "joint"], "calibrate", "SplineConfig");
    rejects_import(&["query", "expiry"], "book", "Contrast");
    rejects_import(&["snapshot", "codec"], "query", "audit::AuditReport");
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
        &["support", "serialization"][..],
        &["contract"][..],
        &["ir", "spline"][..],
        &["pricing", "american"][..],
        &["book", "quotes"][..],
        &["query", "expiry"][..],
        &["snapshot", "codec"][..],
        &["engine", "pipeline"][..],
    ] {
        let errors = scan_unfold(module_path, source);
        assert_error_counts(&errors, &[("external crate `clarabel` is forbidden", 7)]);
    }
}

#[test]
fn unknown_top_level_module_and_submodule_fail_loudly() {
    rejects_once(
        &["mystery"],
        "pub fn f() {}",
        "unregistered top-level module `mystery`",
    );
    rejects_once(
        &["ir", "mystery"],
        "",
        "unregistered submodule `ir::mystery`",
    );
}

#[test]
fn root_allows_only_registered_modules_public_exports_and_config() {
    accepts(
        &[],
        "mod parity; pub use crate::engine::Fit; pub mod config { pub use crate::parity::CarryConfig; }",
    );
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
        rejects(&[], source, "`lib.rs` permits only");
    }
    for child in [
        "fn run() {}",
        "struct Data;",
        "mod hack;",
        "use std::fmt;",
        "#[cfg(test)] mod tests {}",
    ] {
        rejects(
            &[],
            &format!("pub mod config {{ {child} }}"),
            "config permits only",
        );
    }
}

#[test]
fn root_and_inline_config_cannot_reach_into_facades() {
    for source in [
        "pub use crate::parity::screen::Foo;",
        "pub mod config { pub use crate::parity::{CarryConfig, screen::Foo as Bar}; }",
        "mod parity { pub use crate::parity::screen::Foo; }",
    ] {
        rejects(
            &[],
            source,
            "cannot reach into private submodule `crate::parity::screen`",
        );
    }
    rejects(
        &[],
        "pub use crate::parity::*;",
        "must re-export a named item",
    );
}

#[test]
fn libraries_require_registered_external_crate_visible_modules() {
    for (library, child) in [
        ("ir", "carry"),
        ("pricing", "american"),
        ("support", "error"),
        ("query", "expiry"),
        ("api", "engine"),
    ] {
        accepts(&[library], &format!("pub(crate) mod {child};"));
        for source in [
            "fn f() {}".to_owned(),
            "use std::fmt;".to_owned(),
            "#[cfg(test)] struct Hidden;".to_owned(),
            format!("mod {child};"),
            format!("pub mod {child};"),
            format!("pub(crate) mod {child} {{}}"),
        ] {
            rejects(&[library], &source, "library entry");
        }
        for source in [
            "pub(crate) mod extra;",
            "#[cfg(test)] pub(crate) mod extra;",
        ] {
            rejects(&[library], source, "unregistered submodule");
        }
    }
    accepts(&["support"], "#[cfg(test)] pub(crate) mod testing;");
    rejects(
        &["support"],
        "pub(crate) mod testing;",
        "unregistered submodule",
    );
    rejects(
        &["query"],
        "#[cfg(test)] pub(crate) mod testing;",
        "unregistered submodule",
    );
    rejects(&["query", "extra"], "", "unregistered submodule");
}

#[test]
fn facades_reject_implementation_items_even_in_test_scope() {
    for facade in ["book", "parity", "calibrate", "snapshot", "engine"] {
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
            rejects(&[facade], source, "facade entry");
        }
    }
}

#[test]
fn facade_visibility_is_exact_for_modules_and_exports() {
    accepts(
        &["parity"],
        "mod screen; pub use crate::parity::screen::{Foo, Bar as Baz}; pub(crate) use crate::parity::screen::ScreenedCarry;",
    );
    for source in [
        "pub mod screen;",
        "pub(crate) mod screen;",
        "pub(in crate::engine) mod screen;",
        "mod screen {}",
        "use crate::parity::screen::Foo;",
        "pub(super) use crate::parity::screen::Foo;",
        "pub(in crate) use crate::parity::screen::Foo;",
    ] {
        rejects(&["parity"], source, "facade entry");
    }
}

#[test]
fn facade_exports_must_be_named_and_local_on_every_leaf() {
    for source in [
        "pub(crate) use crate::parity::screen::*;",
        "#[cfg(test)] pub use crate::parity::screen::{Foo, *};",
    ] {
        rejects(&["parity"], source, "glob re-exports");
    }
    for source in [
        "pub(crate) use crate::ir::carry::Carry;",
        "pub use crate::{parity::screen::Foo, ir::carry::Carry};",
        "pub use std::fmt::Debug;",
        "pub use ::foreign::Foo;",
        "pub use crate::parity;",
    ] {
        rejects(&["parity"], source, "must start with `crate::parity::`");
    }
    rejects(
        &["parity"],
        "pub use crate::parity::screen::Foo as _;",
        "must name an item",
    );
}

#[test]
fn facade_exports_cannot_rename_or_group_modules() {
    for source in [
        "pub use crate::parity::screen;",
        "pub(crate) use crate::parity::screen;",
        "pub use crate::parity::screen as Alias;",
        "pub use crate::parity::r#screen::{self as Alias, Foo};",
        "pub use crate::parity::screen::{Foo, self};",
    ] {
        rejects(
            &["parity"],
            &format!("mod screen; {source}"),
            "cannot re-export module",
        );
    }
}

#[test]
fn private_paths_are_rejected_in_imports_expressions_and_macro_tokens() {
    for source in [
        "use crate::parity::screen::screen_american;",
        "use crate::parity::{CarryConfig, r#screen::Foo as Bar};",
        "use crate::parity::screen::*;",
        "fn run() { crate::parity::screen::run(); }",
        "wrap!(nested!(crate::parity::screen::run()));",
        "wrap!(use crate::parity::screen::Foo;);",
        "macro_rules! m { () => { $crate::parity::screen::run() } }",
        "macro m() { crate::parity::screen::run() }",
    ] {
        rejects(
            &["engine", "pipeline"],
            source,
            "cannot reach into private submodule `crate::parity::screen`",
        );
    }
    accepts(
        &["parity", "estimate"],
        "use crate::parity::screen::ExercisePlateau;",
    );
    accepts(
        &["engine", "pipeline"],
        "use crate::parity::screen_american; fn f() { let _ = crate::calibrate::CashPolicy::Allow; }",
    );
}

#[test]
fn same_named_function_cannot_mask_a_facade_submodule() {
    let errors = scan_prod_crate(
        "unfold-core",
        &[
            (
                "src/parity.rs",
                "mod estimate;\n\npub(crate) use crate::parity::estimate::estimate;",
            ),
            ("src/parity/estimate.rs", "pub(crate) fn estimate() {}"),
            (
                "src/engine/pipeline.rs",
                "use crate::parity::estimate;\nuse crate::parity::estimate::hidden;",
            ),
        ],
    );
    assert_error_counts(
        &errors,
        &[
            ("may only re-export types", 1),
            ("bare-import local module `crate::parity::estimate`", 1),
            ("private submodule `crate::parity::estimate`", 2),
        ],
    );
}

#[test]
fn path_attributes_are_forbidden_on_production_modules_at_any_depth() {
    for source in [
        r#"#[path = "other.rs"] mod hack;"#,
        r#"#[cfg_attr(unix, path = "other.rs")] mod hack;"#,
        r#"mod nested { #[path = "other.rs"] mod hack; }"#,
        r#"fn f() { #[path = "other.rs"] mod hack; }"#,
    ] {
        rejects(&["engine", "api"], source, "`#[path]` is forbidden");
    }
    rejects(
        &[],
        r#"#[path = "other.rs"] mod parity;"#,
        "`#[path]` is forbidden",
    );
    accepts(
        &["engine", "api"],
        r#"#[cfg(test)] #[path = "other.rs"] mod hack;"#,
    );
}

#[test]
fn include_is_forbidden_in_production_even_in_macro_templates() {
    for source in [
        r#"include!("hack.rs");"#,
        r#"std::include!("hack.rs");"#,
        r#"core::include!("hack.rs");"#,
        r#"fn f() { ::core::include!("hack.rs"); }"#,
        r#"wrap!(::std::include!("hack.rs"));"#,
        r#"macro_rules! m { () => { include!("hack.rs"); } }"#,
    ] {
        rejects(&["engine", "api"], source, "`include!` is forbidden");
    }
    rejects(&[], r#"include!("hack.rs");"#, "`include!` is forbidden");
    accepts(
        &["engine", "api"],
        r#"#[cfg(test)] include!("test.rs"); const TEXT: &str = include_str!("text");"#,
    );
}

#[test]
fn api_assembles_lower_layers_without_creating_reverse_edges() {
    accepts(&[], "mod api; pub use crate::api::surface::Surface;");
    accepts(&["api"], "pub(crate) mod surface;");
    rejects(
        &["api", "expiry"],
        "use crate::api::surface::Surface;",
        "reverse internal dependency",
    );
    accepts(
        &["api", "surface"],
        "use crate::ir::surface::SurfaceRef; use crate::engine::FitConfig;",
    );
    rejects(
        &["engine", "fit"],
        "use crate::api::surface::Surface;",
        "not an allowed dependency",
    );
    rejects(
        &["api", "surface"],
        "use clarabel::solver::DefaultSolver;",
        "is forbidden",
    );
}

#[test]
fn impl_ownership_is_collected_across_files_before_checking() {
    let scan = collect_prod_crate(
        "unfold-core",
        &[
            (
                "src/book/quotes.rs",
                "impl Chain {} impl Local for Remote {} impl Remote {}",
            ),
            ("src/book/input.rs", "struct Chain; trait Local {}"),
            ("src/ir/chain.rs", "struct Remote; impl Remote {}"),
        ],
    );
    let errors = scan.run(&[&LayerBoundaries], &Default::default());
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains(
        "inherent impl for `Remote` must live in its defining top-level module, not `book`"
    ));
}

#[test]
fn only_nominal_definitions_confer_inherent_impl_ownership() {
    let module = &["query", "expiry"];
    for source in [
        "struct A<T>(T); impl<T> A<T> {} enum B {} impl B {} union C { v:u32 } impl C {}",
        "mod inner { struct S; impl S {} } #[cfg(test)] impl Remote {}",
    ] {
        accepts(module, source);
    }
    for source in [
        "type Alias = Remote; impl Alias {}",
        "type Alias<T> = Remote<T>; impl<T> Alias<T> {}",
        "struct Local; impl Remote<Local> {}",
        "struct Local; impl crate::ir::chain::Local {}",
        "#[cfg(test)] struct Remote; impl Remote {}",
        "fn f() { impl Remote {} }",
    ] {
        rejects(module, source, "inherent impl for");
    }
}

#[test]
fn explicit_bindings_shadow_unrelated_local_names() {
    let module = &["query", "expiry"];
    accepts(
        module,
        "mod inner { pub struct A; } use crate::query::expiry::inner::A as Local; impl Local {}",
    );
    for source in [
        "mod inner { struct A; } type A = Remote; impl A {}",
        "mod inner { struct A; } use crate::ir::chain::A; impl A {}",
        "mod inner { struct A; } use crate::ir::chain::Remote as A; impl A {}",
    ] {
        rejects(module, source, "inherent impl for");
    }
}

#[test]
fn trait_impl_needs_local_trait_self_or_direct_argument() {
    let module = &["api", "surface"];
    accepts(
        module,
        r#"
            struct Local;
            trait Here {}
            impl Here for Remote {}
            impl fmt::Display for Local {}
            impl From<&Local> for Remote {}
            impl<'a> From<&'a mut Local> for Remote {}
            impl Other<Remote, Local> for Foreign {}
        "#,
    );
    for source in [
        "impl fmt::Display for Remote {}",
        "struct Local; impl Display for Remote<Local> {}",
        "struct Local; impl From<Vec<Local>> for Remote {}",
        "type Alias = Remote; impl From<&Alias> for Foreign {}",
        "impl From<&Other> for Remote {}",
    ] {
        rejects(module, source, "orphan impl");
    }
}

#[test]
fn trait_inputs_require_locality_before_an_uncovered_parameter() {
    let module = &["api", "surface"];
    for source in [
        "struct Local; impl Display for Box<Local> {}",
        "struct Local; impl<T> Other<&Local, T> for Remote {}",
        "struct Local; impl<T> Other<Vec<T>, Local> for Remote {}",
    ] {
        accepts(module, source);
    }
    for source in [
        "struct Local; impl<T> From<Local> for T {}",
        "struct Local; impl<T> Other<&T, Local> for Remote {}",
        "struct Local; impl<T> Other<Box<T>, Local> for Remote {}",
    ] {
        rejects(module, source, "orphan impl");
    }
}

#[test]
fn macro_templates_check_impl_headers_independently_of_method_bodies() {
    let module = &["query", "expiry"];
    for source in [
        "struct Local; macro_rules! m { () => { impl Local {} } }",
        "make!(fn f() -> impl Iterator<Item=u8> { values() });",
        "macro_rules! m { () => { #[cfg(test)] impl Remote {} } }",
    ] {
        accepts(module, source);
    }
    for source in [
        "macro_rules! m { ($body:block) => { impl Remote { fn run() $body } } }",
        "macro_rules! m { () => { impl $crate::ir::chain::Remote {} } }",
    ] {
        rejects(module, source, "inherent impl for `Remote`");
    }
    rejects(
        module,
        "outer!(inner!(impl Display for Remote {}));",
        "orphan impl",
    );
}
