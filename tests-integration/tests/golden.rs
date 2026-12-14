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
//! Verifies carry, sampled surface values, audit invariants and scenario assertions.
//! The core crate checks the wing prior and density knots against the same fixtures.

use std::fs;
use std::path::Path;
use std::path::PathBuf;

use approx::abs_diff_ne;
use serde::Deserialize;
use tests_integration::reference_call;
use unfold_core::Distribution;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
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
}

#[derive(Deserialize)]
struct Tolerances {
    carry_rel: f64,
    iv_vp: f64,
    american_price_ticks: f64,
    w1t_drop_pct: f64,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ExtraAssertions {
    min_w1t: Option<f64>,
    max_rev: Option<usize>,
    require_unimodal: bool,
    require_bimodal_slice0: bool,
    require_audit_passed: bool,
    require_right_skew: bool,
    expect_div_detected: bool,
    #[serde(rename = "require_D_eq_1")]
    require_d_eq_1: bool,
    #[serde(rename = "expected_F0")]
    expected_f0: Option<f64>,
    #[serde(rename = "F0_tol_rel")]
    f0_tol_rel: Option<f64>,
    #[serde(rename = "F_tol_rel")]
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

fn density_peaks(dist: Distribution<'_>, xs: &[f64]) -> usize {
    // Sample between the fixture strikes so a second peak cannot hide between them.
    let lo = xs.first().expect("lower moneyness").ln();
    let hi = xs.last().expect("upper moneyness").ln();
    assert!(lo < hi);
    let density: Vec<_> = (0..=512)
        .map(|i| dist.density((lo + (hi - lo) * f64::from(i) / 512.0).exp()))
        .collect();
    assert!(density.iter().all(|d| d.is_finite()));
    // Use the same relative cutoff as the core fixture checks for small tail ripples.
    let threshold = 0.05 * density.iter().copied().fold(0.0_f64, f64::max);
    density
        .windows(3)
        .filter(|w| w[1] > w[0] && w[1] >= w[2] && w[1] > threshold)
        .count()
}

// In strike order, count a peak only after both the rise and the fall exceed one IV basis point.
fn iv_reversals(ivs: impl IntoIterator<Item = f64>) -> usize {
    const THRESHOLD: f64 = 1e-4;
    let mut trough = f64::INFINITY;
    let mut peak = None;
    let mut count = 0;
    for iv in ivs {
        match peak {
            Some(high) if high > iv + THRESHOLD => {
                count += 1;
                trough = iv;
                peak = None;
            }
            Some(high) => peak = Some(iv.max(high)),
            None if iv > trough + THRESHOLD => peak = Some(iv),
            None => trough = trough.min(iv),
        }
    }
    count
}

#[test]
fn iv_reversals_count_significant_humps_across_flat_and_gradual_slopes() {
    assert_eq!(iv_reversals([0.0581, 0.0575, 0.0581]), 0);
    assert_eq!(iv_reversals([0.0575, 0.0581, 0.0575]), 1);
    assert_eq!(iv_reversals([0.0575, 0.0581, 0.0581, 0.0575]), 1);
    assert_eq!(iv_reversals([0.0575, 0.05756, 0.05762, 0.05756, 0.0575]), 1);
    assert_eq!(iv_reversals([0.0575, 0.05759, 0.0575]), 0);
    assert_eq!(iv_reversals([1e-4, 2e-4, 0.5e-4]), 0);
    assert_eq!(iv_reversals([0.5e-4, 2e-4, 1e-4]), 0);
    assert_eq!(iv_reversals([1e-4, 2.01e-4, 1e-4, 2.01e-4, 1e-4]), 2);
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
        .ok_or("default FitConfig must run audit")?;
    if extra.require_audit_passed && !audit.passed {
        errs.push(format!("require_audit_passed failed: {audit:?}"));
    } else if !audit.passed || !exp.invariants.audit_passed {
        errs.push(format!(
            "audit failed: got={} exp={} report={:?}",
            audit.passed, exp.invariants.audit_passed, audit
        ));
    }

    let carry = out.surface.carry();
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
                let scale = out
                    .surface
                    .expiry(j)
                    .expect("each fitted forward has an expiry")
                    .european_price(Call, 0.0)
                    .expect("zero strike is valid for pricing");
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

    // Carry curve (F, D, S0)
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

    // Sampled c_norm, density, IV & American prices
    let mut max_c_err = 0.0_f64;
    let mut max_dens_err = 0.0_f64;
    let mut max_iv_vp = 0.0_f64;
    let mut max_am_t = 0.0_f64;
    assert_eq!(
        exp.slices.len(),
        out.surface.expiries().len(),
        "{}",
        fx.name
    );
    for (j, sl) in exp.slices.iter().enumerate() {
        assert!(!sl.k.is_empty(), "{} slice {j}: empty K", fx.name);
        let n = sl.k.len();
        assert_eq!(sl.x.len(), n, "{} slice {j}: x", fx.name);
        assert_eq!(sl.c_norm.len(), n, "{} slice {j}: c_norm", fx.name);
        assert_eq!(sl.density.len(), n, "{} slice {j}: density", fx.name);
        assert_eq!(sl.iv.len(), n, "{} slice {j}: iv", fx.name);
        let american = match (&sl.otm_is_call, &sl.american_price_otm) {
            (None, None) => None,
            (Some(flags), Some(prices)) => {
                assert_eq!(flags.len(), n, "{} slice {j}: otm_is_call", fx.name);
                assert_eq!(prices.len(), n, "{} slice {j}: american_price_otm", fx.name);
                Some((flags, prices))
            }
            _ => panic!(
                "{} slice {j}: otm_is_call and american_price_otm must appear together",
                fx.name
            ),
        };
        let dens_scale = sl.density.iter().copied().fold(1.0_f64, f64::max);
        let expiry = out
            .surface
            .expiry(j)
            .ok_or_else(|| format!("missing fitted expiry {j}"))?;
        let pricer = expiry.pricer().normalized();
        let dist = expiry.distribution().normalized();
        let bimodal = j == 0 && extra.require_bimodal_slice0;
        if extra.require_unimodal || bimodal {
            let peaks = density_peaks(dist, &sl.x);
            if extra.require_unimodal && peaks != 1 {
                errs.push(format!("slice {j}: expected one density peak, got {peaks}"));
            }
            if bimodal && peaks < 2 {
                errs.push(format!(
                    "slice 0: expected at least two density peaks, got {peaks}"
                ));
            }
        }
        let tj = expiry.maturity();
        let mut iv_samples = Vec::new();
        for (i, (&k, &x)) in sl.k.iter().zip(&sl.x).enumerate() {
            let c_got = pricer.european_price(Call, x).expect("fixture moneyness");
            let d_got = dist.density(x);
            let iv_got = expiry.iv(k).expect("fixture strike").unwrap_or(f64::NAN);
            if iv_got.is_finite() {
                iv_samples.push((k, iv_got));
                let x_actual = k / forwards[j];
                let c_actual = pricer
                    .european_price(Call, x_actual)
                    .expect("round-trip moneyness");
                let c_rt = reference_call(x_actual, iv_got * iv_got * tj);
                if abs_diff_ne!(c_rt, c_actual, epsilon = 1e-8) {
                    let rt_err = (c_rt - c_actual).abs();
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
        if let Some(limit) = extra.max_rev {
            iv_samples.sort_by(|a, b| a.0.total_cmp(&b.0));
            let reversals = iv_reversals(iv_samples.iter().map(|&(_, iv)| iv));
            if iv_samples.len() < 3 {
                errs.push(format!(
                    "slice {j}: max_rev needs at least three finite IV samples"
                ));
            } else if reversals > limit {
                errs.push(format!(
                    "slice {j}: {reversals} IV reversals exceed max_rev={limit}"
                ));
            }
        }
        if let Some((is_c, am_exp)) = american {
            let contracts: Vec<_> =
                sl.k.iter()
                    .zip(is_c)
                    .map(|(&k, &is_call)| (if is_call { Call } else { Put }, k))
                    .collect();
            let am_got = expiry.prices(&contracts).expect("fixture contracts");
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

    // Fit quality & declared scenario assertions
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
    if extra.require_right_skew {
        let expiry = out.surface.expiry(0).expect("first expiry for skew check");
        let f0 = expiry.forward();
        let iv_lo = expiry
            .iv(0.90 * f0)
            .expect("lower strike")
            .unwrap_or(f64::NAN);
        let iv_hi = expiry
            .iv(1.15 * f0)
            .expect("upper strike")
            .unwrap_or(f64::NAN);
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
