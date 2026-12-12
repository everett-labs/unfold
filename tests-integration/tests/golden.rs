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

//! Golden fixture integration tests.
//!
//! Verifies all 4 checkpoints against recorded golden outputs:
//!   1. Carry curve (F, D, S0, discrete dividends)
//!   2. Prior term structure (theta, z_shift)
//!   3. Sampled surface values (c_norm, density, IV, American prices)
//!   4. No-arbitrage audit invariants and declared scenario assertions

use std::fs;
use std::path::Path;
use std::path::PathBuf;

use serde::Deserialize;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::black::normalized_call_from_w;
use unfold_core::unfold;

#[derive(Deserialize)]
struct Manifest {
    fixtures: Vec<ManifestEntry>,
}

#[derive(Deserialize)]
struct ManifestEntry {
    file: String,
}

#[derive(Deserialize)]
struct FixtureFile {
    name: String,
    input: OptionChain,
    expected: Expected,
}

#[derive(Deserialize)]
struct Expected {
    carry: ExpectedCarry,
    prior: ExpectedPrior,
    slices: Vec<ExpectedSlice>,
    invariants: ExpectedInvariants,
    tolerances: Tolerances,
    #[serde(default)]
    extra_assertions: ExtraAssertions,
}

#[derive(Deserialize)]
struct ExpectedCarry {
    #[serde(rename = "S0")]
    s0: f64,
    #[serde(rename = "F")]
    f: Vec<f64>,
    #[serde(rename = "D")]
    d: Vec<f64>,
}

#[derive(Deserialize)]
struct ExpectedPrior {
    theta: Vec<f64>,
    #[serde(default)]
    z_shift: Option<Vec<f64>>,
}

#[derive(Deserialize)]
struct ExpectedSlice {
    #[serde(rename = "K")]
    k: Vec<f64>,
    x: Vec<f64>,
    c_norm: Vec<f64>,
    density: Vec<f64>,
    iv: Vec<f64>,
    #[serde(default)]
    otm_is_call: Option<Vec<bool>>,
    #[serde(default)]
    american_price_otm: Option<Vec<f64>>,
}

#[derive(Deserialize)]
struct ExpectedInvariants {
    audit_passed: bool,
    within_one_tick_pct: f64,
    slice0_peaks: usize,
}

#[derive(Deserialize)]
struct Tolerances {
    carry_rel: f64,
    iv_vp: f64,
    american_price_ticks: f64,
    w1t_drop_pct: f64,
}

#[derive(Default, Deserialize)]
struct ExtraAssertions {
    #[serde(default)]
    min_w1t: Option<f64>,
    #[serde(default)]
    require_bimodal_slice0: bool,
    #[serde(default)]
    require_unimodal: bool,
    #[serde(default)]
    require_right_skew: bool,
    #[serde(default)]
    expect_div_detected: bool,
    #[serde(default, rename = "require_D_eq_1")]
    require_d_eq_1: bool,
    #[serde(default, rename = "expected_F0")]
    expected_f0: Option<f64>,
    #[serde(default, rename = "F0_tol_rel")]
    f0_tol_rel: Option<f64>,
    #[serde(default, rename = "F_tol_rel")]
    f_tol_rel: Option<f64>,
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

fn update_max_checked(acc: &mut f64, val: f64, label: &str, errs: &mut Vec<String>) {
    if !val.is_finite() {
        errs.push(format!("{label} is non-finite ({val})"));
    } else if val > *acc {
        *acc = val;
    }
}

fn count_peaks(slice: &[f64]) -> usize {
    let fmax = slice.iter().copied().fold(0.0_f64, f64::max);
    if fmax <= 0.0 {
        return 0;
    }
    (1..(slice.len().saturating_sub(1)))
        .filter(|&i| slice[i] > slice[i - 1] && slice[i] >= slice[i + 1] && slice[i] > 0.05 * fmax)
        .count()
}

fn verify_fixture(path: &Path) -> Result<(), String> {
    let raw = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let fx: FixtureFile =
        serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {path:?}: {e}"));
    let out = unfold(&fx.input).unwrap_or_else(|e| panic!("unfold {}: {e:?}", fx.name));

    let exp = &fx.expected;
    let tol = &exp.tolerances;
    let extra = &exp.extra_assertions;
    let mut errs: Vec<String> = Vec::new();

    let audit = out
        .audit
        .as_ref()
        .expect("default FitConfig must run audit");
    if !audit.passed || !exp.invariants.audit_passed {
        errs.push(format!(
            "audit failed: got={} exp={} report={:?}",
            audit.passed, exp.invariants.audit_passed, audit
        ));
    }

    let carry = out.surface.carry();
    let prior = out.surface.prior();
    let forwards = carry.forwards();
    // Golden fixtures store the pricing convention D = 1 even when rates are unavailable.
    // Recover the actual pricing scale from C(0) in that case.
    let discounts: Vec<_> = forwards
        .iter()
        .enumerate()
        .map(|(j, &f)| {
            if let Some(d) = carry.discount_factors() {
                d[j]
            } else {
                let scale = out.surface.expiry(j).unwrap().european_price(Call, 0.0);
                if fx.input.spec.is_inverse() {
                    scale
                } else {
                    scale / f
                }
            }
        })
        .collect();

    if forwards.len() != exp.carry.f.len() || discounts.len() != exp.carry.d.len() {
        errs.push(format!(
            "carry length mismatch: got F={} D={}, exp F={} D={}",
            forwards.len(),
            discounts.len(),
            exp.carry.f.len(),
            exp.carry.d.len()
        ));
        return Err(format!("{}: {}", fx.name, errs.join("; ")));
    }

    // Stage 1: Carry curve (F, D, S0)
    let mut max_f_rel = 0.0_f64;
    let mut max_d_abs = 0.0_f64;
    // The legacy internal schedule starts at F[0] when there is no spot.
    let s0 = carry.spot().unwrap_or(forwards[0]);
    let s0_rel = (s0 - exp.carry.s0).abs() / exp.carry.s0.max(1e-8);
    if !s0_rel.is_finite() || s0_rel > tol.carry_rel {
        errs.push(format!("S0 rel err {s0_rel:.2e} > {}", tol.carry_rel));
    }
    for j in 0..exp.carry.f.len() {
        let f_rel = (forwards[j] - exp.carry.f[j]).abs() / exp.carry.f[j].max(1e-8);
        let d_abs = (discounts[j] - exp.carry.d[j]).abs();
        update_max_checked(&mut max_f_rel, f_rel, "F rel err", &mut errs);
        update_max_checked(&mut max_d_abs, d_abs, "D abs err", &mut errs);
    }
    if max_f_rel > tol.carry_rel {
        errs.push(format!("F rel err {max_f_rel:.2e} > {}", tol.carry_rel));
    }
    if max_d_abs > tol.carry_rel {
        errs.push(format!("D abs err {max_d_abs:.2e} > {}", tol.carry_rel));
    }

    // Stage 2: Prior theta & z_shift
    let mut max_th_rel = 0.0_f64;
    if prior.theta.len() != exp.prior.theta.len() {
        errs.push(format!(
            "prior theta length mismatch: got {} exp {}",
            prior.theta.len(),
            exp.prior.theta.len()
        ));
    } else {
        for j in 0..exp.prior.theta.len() {
            let r = (prior.theta[j] - exp.prior.theta[j]).abs() / exp.prior.theta[j].max(1e-10);
            update_max_checked(&mut max_th_rel, r, "prior theta rel err", &mut errs);
        }
        if max_th_rel > 0.02 {
            errs.push(format!("prior theta rel err {max_th_rel:.2e}"));
        }
    }
    if let Some(exp_zs) = &exp.prior.z_shift {
        let mut max_zs = 0.0_f64;
        for (&got, &exp_z) in prior.z_shift.iter().zip(exp_zs) {
            let dz = (got - exp_z).abs();
            update_max_checked(&mut max_zs, dz, "prior z_shift err", &mut errs);
        }
        if max_zs > 0.05 {
            errs.push(format!("prior z_shift err {max_zs:.3e} > 0.05"));
        }
    }

    // Stage 3: Sampled c_norm, density, IV & American prices
    let mut max_c_err = 0.0_f64;
    let mut max_dens_err = 0.0_f64;
    let mut max_iv_vp = 0.0_f64;
    let mut max_am_t = 0.0_f64;
    for (j, sl) in exp.slices.iter().enumerate() {
        let dens_scale = sl.density.iter().copied().fold(1.0_f64, f64::max);
        let expiry = out
            .surface
            .expiry(j)
            .ok_or_else(|| format!("missing fitted expiry {j}"))?;
        let pricer = expiry.pricer().normalized();
        let dist = expiry.distribution().normalized();
        let tj = expiry.maturity();
        for (i, (&k, &x)) in sl.k.iter().zip(&sl.x).enumerate() {
            let c_got = pricer.european_price(Call, x);
            let d_got = dist.density(x);
            let iv_got = expiry.iv(k).unwrap_or(f64::NAN);
            if iv_got.is_finite() {
                let x_actual = k / forwards[j];
                let c_actual = pricer.european_price(Call, x_actual);
                let c_rt = normalized_call_from_w(x_actual, iv_got * iv_got * tj);
                let rt_err = (c_rt - c_actual).abs();
                if !rt_err.is_finite() || rt_err > 1e-8 {
                    errs.push(format!(
                        "slice {j} K={k}: exact IV round-trip err {rt_err:.2e} > 1e-8"
                    ));
                }
            }
            update_max_checked(
                &mut max_c_err,
                (c_got - sl.c_norm[i]).abs(),
                "c_norm err",
                &mut errs,
            );
            update_max_checked(
                &mut max_dens_err,
                (d_got - sl.density[i]).abs() / dens_scale,
                "density rel err",
                &mut errs,
            );
            update_max_checked(
                &mut max_iv_vp,
                (iv_got - sl.iv[i]).abs() * 100.0,
                "IV err",
                &mut errs,
            );
        }
        if let (Some(is_c), Some(am_exp)) = (&sl.otm_is_call, &sl.american_price_otm) {
            let contracts: Vec<_> =
                sl.k.iter()
                    .zip(is_c)
                    .map(|(&k, &is_call)| (if is_call { Call } else { Put }, k))
                    .collect();
            let am_got = expiry.prices(&contracts);
            for i in 0..contracts.len() {
                let err_t = (am_got[i] - am_exp[i]).abs() / fx.input.tick;
                update_max_checked(&mut max_am_t, err_t, "American price err", &mut errs);
            }
        }
    }
    if max_c_err > 5e-4 {
        errs.push(format!("c_norm err {max_c_err:.3e} > 5e-4"));
    }
    if max_dens_err > 2e-2 {
        errs.push(format!("density rel err {max_dens_err:.3e} > 2e-2"));
    }
    if max_iv_vp > tol.iv_vp {
        errs.push(format!("IV err {max_iv_vp:.4}vp > {}", tol.iv_vp));
    }
    if max_am_t > tol.american_price_ticks {
        errs.push(format!(
            "American price err {max_am_t:.3}t > {}",
            tol.american_price_ticks
        ));
    }

    // Stage 4: Fit quality & declared scenario assertions
    if out.diagnostics.quote_fit.within_one_tick_pct + tol.w1t_drop_pct
        < exp.invariants.within_one_tick_pct
    {
        errs.push(format!(
            "w1t dropped: {:.1}% vs exp {:.1}%",
            out.diagnostics.quote_fit.within_one_tick_pct, exp.invariants.within_one_tick_pct
        ));
    }
    if let Some(min_w1t) = extra
        .min_w1t
        .filter(|&m| out.diagnostics.quote_fit.within_one_tick_pct < m)
    {
        errs.push(format!(
            "w1t {:.1}% < min_w1t {:.1}%",
            out.diagnostics.quote_fit.within_one_tick_pct, min_w1t
        ));
    }
    if extra.require_d_eq_1 {
        let max_d1 = discounts
            .iter()
            .map(|&d| (d - 1.0).abs())
            .fold(0.0_f64, f64::max);
        if max_d1 > 1e-12 {
            errs.push(format!(
                "futures-style margin D != 1 (max err {max_d1:.2e})"
            ));
        }
    }
    if extra.expect_div_detected {
        let max_div = carry
            .dividends()
            .unwrap()
            .events()
            .iter()
            .map(|event| event.present_value)
            .fold(0.0_f64, f64::max);
        if max_div <= 1e-3 * s0 {
            errs.push(format!("expected discrete dividend, max_div={max_div:.4}"));
        }
    }
    if let Some(exp_f0) = extra.expected_f0 {
        let f_tol = extra.f0_tol_rel.or(extra.f_tol_rel).unwrap_or(0.01);
        let rel = (forwards[0] - exp_f0).abs() / exp_f0;
        if rel > f_tol {
            errs.push(format!(
                "F0={} deviates from expected {exp_f0} (rel={rel:.4} > {f_tol})",
                forwards[0]
            ));
        }
    }
    if extra.require_bimodal_slice0 {
        let m = out.surface.n_grid();
        let peaks = count_peaks(&out.surface.f_nodes()[..m]);
        if peaks < 2 || exp.invariants.slice0_peaks < 2 {
            errs.push(format!("expected bimodal slice0, got peaks={peaks}"));
        }
    }
    if extra.require_unimodal {
        let m = out.surface.n_grid();
        for j in 0..out.surface.n_expiries() {
            let peaks = count_peaks(&out.surface.f_nodes()[j * m..(j + 1) * m]);
            if peaks != 1 {
                errs.push(format!("slice {j} expected unimodal, got peaks={peaks}"));
            }
        }
    }
    if extra.require_right_skew {
        let expiry = out.surface.expiry(0).unwrap();
        let f0 = expiry.forward();
        let iv_lo = expiry.iv(0.90 * f0).unwrap_or(f64::NAN);
        let iv_hi = expiry.iv(1.15 * f0).unwrap_or(f64::NAN);
        if !iv_hi.is_finite() || !iv_lo.is_finite() || iv_hi <= iv_lo {
            errs.push(format!(
                "expected right skew (iv_hi={iv_hi:.4} <= iv_lo={iv_lo:.4})"
            ));
        }
    }

    let tag = if errs.is_empty() { "PASS" } else { "FAIL" };
    println!(
        "{tag}  {:28} F_rel={:.1e} c={:.1e} dens={:.1e} IV={:.4}vp Am={:.3}t w1t={:5.1}% | fit={:6.1}ms{}",
        fx.name,
        max_f_rel,
        max_c_err,
        max_dens_err,
        max_iv_vp,
        max_am_t,
        out.diagnostics.quote_fit.within_one_tick_pct,
        out.diagnostics.timing.total.as_secs_f64() * 1000.0,
        if errs.is_empty() {
            String::new()
        } else {
            format!("  << {}", errs.join("; "))
        }
    );
    if errs.is_empty() {
        Ok(())
    } else {
        Err(format!("{}: {}", fx.name, errs.join("; ")))
    }
}

#[test]
fn test_golden_fixtures() {
    let fixtures_dir = workspace_root().join("fixtures");
    let m_raw = fs::read_to_string(fixtures_dir.join("manifest.json")).expect("read manifest");
    let manifest: Manifest = serde_json::from_str(&m_raw).expect("parse manifest");
    assert_eq!(manifest.fixtures.len(), 10);
    let mut failures = Vec::new();
    for entry in &manifest.fixtures {
        if let Err(e) = verify_fixture(&fixtures_dir.join(&entry.file)) {
            failures.push(e);
        }
    }
    assert!(
        failures.is_empty(),
        "Golden fixture failures:\n{}",
        failures.join("\n")
    );
}
