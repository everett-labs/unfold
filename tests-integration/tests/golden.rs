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
//! Check carry, pricing, distributions and fit quality on the quoted strike grids.
//! Only scenario assertions are read from the expected results.

use std::collections::BTreeMap;
use std::fs;

use approx::assert_abs_diff_eq;
use serde::Deserialize;
use tests_integration::TestResult;
use tests_integration::assert_audit_passed;
use tests_integration::assert_close;
use tests_integration::density_peaks;
use tests_integration::fixtures_dir;
use tests_integration::harness::assert_fit_invariants;
use tests_integration::reference_call;
use unfold_core::Expiry;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::Quote;
use unfold_core::Result;
use unfold_core::SolverStatus;
use unfold_core::Surface;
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
    extra_assertions: ExtraAssertions,
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "Flat serde schema for golden fixture assertion flags"
)]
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

fn verify_distribution(
    j: usize,
    expiry: Expiry<'_>,
    strikes: &[f64],
    extra: &ExtraAssertions,
) -> Result<()> {
    const STEPS: usize = 512;

    let f = expiry.forward();
    let lo = strikes[0] / f;
    let hi = strikes[strikes.len() - 1] / f;
    assert!(0. < lo && lo < hi && hi.is_finite());
    let dist = expiry.distribution().normalized();
    // Sample densely between quoted strikes to catch interior peaks.
    // Integrate in x, using the actual widths of the log-spaced intervals.
    let step = (hi / lo).ln() / STEPS as f64;
    let mut density = [0.0; STEPS + 1];
    density[0] = dist.density(lo);
    let mut integral = 0.0;
    let mut left = lo;
    for i in 1..=STEPS {
        let right = if i == STEPS {
            hi
        } else {
            lo * (step * i as f64).exp()
        };
        density[i] = dist.density(right);
        integral += (right - left) * (density[i - 1] + density[i]) * 0.5;
        left = right;
    }
    assert!(density.iter().all(|&d| d.is_finite() && d >= 0.));
    let mass = dist.prob_between(lo, hi);
    assert!((0.0..=1.).contains(&mass));
    assert_close(mass, dist.cdf(hi) - dist.cdf(lo), 1e-11);
    assert_close(integral, mass, 1e-3);
    let peaks = density_peaks(&density, 0.05);
    if extra.require_unimodal {
        assert_eq!(peaks, 1, "slice {j}");
    }
    if j == 0 && extra.require_bimodal_slice0 {
        assert!(peaks >= 2);
    }

    let normalized = expiry.pricer().normalized();
    let mut previous = None;
    for &k in strikes {
        let x = k / f;
        let c = normalized.european_price(Call, x)?;
        let density = dist.density(x);
        let cdf = dist.cdf(x);
        let above = dist.prob_above(x);
        assert!(density.is_finite() && density >= 0.);
        assert!((0.0..=1.).contains(&cdf) && (0.0..=1.).contains(&above));
        assert_close(cdf + above, 1., 1e-12);
        if let Some((prev_x, prev_cdf, prev_above, prev_c)) = previous {
            // The negative call slope lies between the two digital prices.
            let chord = (prev_c - c) / (x - prev_x);
            assert!((above - 1e-6..=prev_above + 1e-6).contains(&chord), "K={k}");
            let mass = dist.prob_between(prev_x, x);
            assert!(cdf >= prev_cdf && (0.0..=1.).contains(&mass));
            assert_close(mass, cdf - prev_cdf, 1e-11);
        }
        previous = Some((x, cdf, above, c));
    }
    Ok(())
}

fn verify_american(j: usize, expiry: Expiry<'_>, quotes: &[Quote], level: f64) -> Result<f64> {
    let pricer = expiry.pricer();
    let mut max_premium = 0.0_f64;
    for q in quotes {
        let (kind, k) = (q.kind, q.strike);
        let intrinsic = match kind {
            Call => (level - k).max(0.0),
            Put => (k - level).max(0.0),
        };
        let price = pricer.price(kind, k)?;
        let european = pricer.european_price(kind, k)?;
        let premium = pricer.early_exercise_premium(kind, k)?;
        assert!(
            price.is_finite()
                && price >= 0.
                && price >= european - 1e-12
                && price >= intrinsic - 1e-12,
            "slice {j} {q:?}"
        );
        assert!(premium.is_finite() && premium >= -1e-12);
        assert_close(price - european, premium, 1e-12);
        max_premium = max_premium.max(premium);
    }
    Ok(max_premium)
}

fn verify_prices(
    e: Expiry<'_>,
    strikes: Vec<f64>,
    discount: f64,
    inverse: bool,
    extra: &ExtraAssertions,
) -> Result<()> {
    let t = e.maturity();
    let f = e.forward();
    let normalized = e.pricer().normalized();
    let mut ivs = Vec::new();
    for k in strikes {
        let x = k / f;
        let diff = e.european_price(Call, k)? - e.european_price(Put, k)?;
        let (parity, scale) = if inverse {
            (1. - x, 1_f64.max(x))
        } else {
            (discount * (f - k), discount * f.max(k))
        };
        assert_close(diff, parity, 1e-8 * scale);
        let c = normalized.european_price(Call, x)?;
        if let Some(iv) = e.iv(k)? {
            assert!(iv.is_finite() && iv > 0.);
            assert_close(reference_call(x, iv * iv * t), c, 1e-8);
            ivs.push(iv);
        } else {
            assert!(c - (1. - x).max(0.) <= 1e-4, "t={t} K={k}");
        }
    }
    assert!(!ivs.is_empty());
    if let Some(limit) = extra.max_rev {
        assert!(ivs.len() >= 3 && iv_reversals(ivs) <= limit, "t={t}");
    }
    Ok(())
}

fn verify_fixture(fx: &FixtureFile) -> Result<()> {
    let input = &fx.input;
    let fit = unfold(input)?;
    assert_fit_invariants(input, &FitConfig::default(), &fit, true, &fx.name);
    assert_eq!(fit.diagnostics.solver_status, SolverStatus::Solved);
    let extra = &fx.expected.extra_assertions;
    if extra.require_audit_passed {
        assert_audit_passed(&fit);
    }
    let pct = fit.diagnostics.quote_fit.within_one_tick_pct;
    assert!(
        (extra.min_w1t.unwrap_or(95.)..=100.).contains(&pct),
        "{} {pct}",
        fx.name
    );
    let surface = &fit.surface;
    let carry = surface.carry();
    let spec = input.spec;
    let f0 = carry.forwards()[0];
    if spec.is_inverse() {
        assert_eq!(carry.spot(), input.spot_ref);
    }
    if let Some(target) = extra.expected_f0 {
        let tol = extra.f0_tol_rel.or(extra.f_tol_rel).unwrap_or(0.01);
        assert_close(f0, target, tol * target);
    }
    if extra.expect_div_detected {
        let min = 1e-3 * carry.spot().unwrap();
        assert!(
            carry
                .dividends()
                .unwrap()
                .iter()
                .any(|d| d.present_value > min)
        );
    }
    if extra.require_right_skew {
        let first = surface.expiry(0).unwrap();
        let low = first.iv(0.90 * f0)?.unwrap();
        let high = first.iv(1.15 * f0)?.unwrap();
        assert!(low.is_finite() && high.is_finite() && high > low);
    }
    verify_books(input, surface, extra)
}

fn verify_books(input: &OptionChain, surface: &Surface, extra: &ExtraAssertions) -> Result<()> {
    let carry = surface.carry();
    let spec = input.spec;
    let mut books: Vec<_> = input.expiries.iter().collect();
    books.sort_by(|a, b| a.maturity.total_cmp(&b.maturity));
    assert_eq!(surface.expiries().len(), books.len());
    let mut max_premium = 0_f64;
    for (j, (book, e)) in books.into_iter().zip(surface.expiries()).enumerate() {
        let t = e.maturity();
        let f = carry.forwards()[j];
        assert_abs_diff_eq!(t, book.maturity);
        let d = match carry.discount_factors() {
            Some(ds) => {
                let cap = if spec.is_futures() && book.public_forward.is_some() {
                    0.06
                } else {
                    0.15
                };
                assert!(((-cap * t).exp() - 1e-9..=1. + 1e-9).contains(&ds[j]));
                ds[j]
            }
            None if spec.is_inverse() => e.european_price(Call, 0.)?,
            None => e.european_price(Call, 0.)? / f,
        };
        assert!(d.is_finite() && d > 0.);
        if spec.is_futures_style_margin() || extra.require_d_eq_1 {
            assert_close(d, 1., 1e-12);
        }
        let mut strikes: Vec<_> = book.quotes.iter().map(|q| q.strike).collect();
        strikes.sort_by(f64::total_cmp);
        strikes.dedup();
        assert!(strikes.len() >= 2);
        verify_distribution(j, e, &strikes, extra)?;
        let discount = if spec.is_futures_style_margin() {
            1.
        } else {
            d
        };
        assert_eq!(e.forward(), f);
        verify_prices(e, strikes, discount, spec.is_inverse(), extra)?;
        if spec.is_american() {
            let level = if spec.is_futures() {
                f
            } else {
                carry.spot().unwrap()
            };
            max_premium = max_premium.max(verify_american(j, e, &book.quotes, level)?);
        }
    }
    if spec.is_american() && !spec.is_futures() && !spec.is_inverse() {
        assert!(max_premium.is_finite() && max_premium > input.tick);
    }
    Ok(())
}

#[test]
fn golden_fixtures_pass_scenario_assertions() -> TestResult {
    let dir = fixtures_dir();
    let manifest: Manifest = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    let mut inventory = BTreeMap::from([
        ("ext_5min_0dte.json", (174, 5)),
        ("ext_bimodal_event.json", (148, 3)),
        ("ext_crash_250iv.json", (193, 64)),
        ("ext_limit_up_fut.json", (138, 0)),
        ("ext_short_squeeze.json", (181, 7)),
        ("ext_ultra_low_vol.json", (173, 15)),
        ("syn_american_discrete_div.json", (227, 5)),
        ("syn_crypto_inverse_pure.json", (122, 0)),
        ("syn_dirty_parity_and_poison.json", (34, 7)),
        ("syn_futures_style_margin.json", (125, 2)),
    ]);
    for entry in manifest.fixtures {
        let fx: FixtureFile = serde_json::from_slice(&fs::read(dir.join(&entry.file))?)?;
        let expected = inventory.remove(entry.file.as_str()).expect(&entry.file);
        let quotes = fx.input.expiries.iter().flat_map(|e| &e.quotes);
        assert!(quotes.clone().all(|q| q.ask.is_some()));
        let ask_only = quotes.clone().filter(|q| q.bid.is_none()).count();
        assert_eq!((quotes.count(), ask_only), expected, "{}", fx.name);
        verify_fixture(&fx)?;
    }
    assert!(inventory.is_empty(), "missing fixtures {inventory:?}");
    Ok(())
}
