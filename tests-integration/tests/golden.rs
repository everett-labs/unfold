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

use std::error::Error;
use std::fs;
use std::path::Path;
use std::path::PathBuf;

use approx::abs_diff_eq;
use serde::Deserialize;
use tests_integration::reference_call;
use unfold_core::Expiry;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::Quote;
use unfold_core::SolverStatus;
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

type Check<T = ()> = Result<T, Box<dyn Error>>;

// Report the first failure per fixture and continue through the manifest.
macro_rules! ensure {
    ($condition:expr, $($msg:tt)+) => {
        if !$condition {
            return Err(format!($($msg)+).into());
        }
    };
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

fn verify_distribution(
    j: usize,
    expiry: Expiry<'_>,
    strikes: &[f64],
    extra: &ExtraAssertions,
) -> Check<f64> {
    let f = expiry.forward();
    let lo = strikes[0] / f;
    let hi = strikes[strikes.len() - 1] / f;
    ensure!(
        0.0 < lo && lo < hi && hi.is_finite(),
        "slice {j}: invalid moneyness range [{lo}, {hi}]"
    );
    let dist = expiry.distribution().normalized();
    // Sample densely between quoted strikes to catch interior peaks.
    // Integrate in x, using the actual widths of the log-spaced intervals.
    const STEPS: usize = 512;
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
    ensure!(
        density.iter().all(|&d| d.is_finite() && d >= 0.0),
        "slice {j}: invalid density on integration grid"
    );
    let range_mass = dist.prob_between(lo, hi);
    let cdf_diff = dist.cdf(hi) - dist.cdf(lo);
    ensure!(
        (0.0..=1.0).contains(&range_mass) && abs_diff_eq!(range_mass, cdf_diff, epsilon = 1e-11),
        "slice {j} ({lo}, {hi}]: prob_between={range_mass}, CDF difference={cdf_diff}"
    );
    ensure!(
        abs_diff_eq!(integral, range_mass, epsilon = 1e-3),
        "slice {j}: density integral={integral}, prob_between={range_mass}"
    );

    let bimodal = j == 0 && extra.require_bimodal_slice0;
    if extra.require_unimodal || bimodal {
        // Ignore small tail ripples.
        let threshold = 0.05 * density.iter().copied().fold(0.0_f64, f64::max);
        let peaks = density
            .windows(3)
            .filter(|w| w[1] > w[0] && w[1] >= w[2] && w[1] > threshold)
            .count();
        ensure!(
            !extra.require_unimodal || peaks == 1,
            "slice {j}: expected one density peak, got {peaks}"
        );
        ensure!(
            !bimodal || peaks >= 2,
            "slice 0: expected at least two density peaks, got {peaks}"
        );
    }

    let normalized = expiry.pricer().normalized();
    let mut previous = None;
    for &k in strikes {
        let x = k / f;
        let c = normalized.european_price(Call, x)?;
        let density = dist.density(x);
        let cdf = dist.cdf(x);
        let above = dist.prob_above(x);
        ensure!(
            density.is_finite() && density >= 0.0,
            "slice {j} K={k}: density={density}"
        );
        ensure!(
            (0.0..=1.0).contains(&cdf)
                && (0.0..=1.0).contains(&above)
                && abs_diff_eq!(cdf + above, 1.0, epsilon = 1e-12),
            "slice {j} K={k}: cdf={cdf}, prob_above={above}"
        );
        if let Some((prev_x, prev_cdf, prev_above, prev_c)) = previous {
            // The negative call slope is the probability of finishing above strike.
            let chord = (prev_c - c) / (x - prev_x);
            ensure!(
                above - 1e-6 <= chord && chord <= prev_above + 1e-6,
                "slice {j} ({prev_x}, {x}]: call chord={chord} outside [{above}, {prev_above}]"
            );
            let mass = dist.prob_between(prev_x, x);
            ensure!(
                cdf >= prev_cdf
                    && (0.0..=1.0).contains(&mass)
                    && abs_diff_eq!(mass, cdf - prev_cdf, epsilon = 1e-11),
                "slice {j} ({prev_x}, {x}]: prob_between={mass}, cdf={prev_cdf} -> {cdf}"
            );
        }
        previous = Some((x, cdf, above, c));
    }
    Ok((integral - range_mass).abs())
}

fn verify_american(j: usize, expiry: Expiry<'_>, quotes: &[Quote], level: f64) -> Check<f64> {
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
        ensure!(
            price.is_finite()
                && price >= 0.0
                && price >= european - 1e-12
                && price >= intrinsic - 1e-12
                && premium.is_finite()
                && premium >= -1e-12
                && abs_diff_eq!(price - european, premium, epsilon = 1e-12),
            "slice {j} {kind:?} K={k}: American={price}, European={european}, intrinsic={intrinsic}, premium={premium}"
        );
        max_premium = max_premium.max(premium);
    }
    Ok(max_premium)
}

fn verify_fixture(fx: &FixtureFile) -> Check {
    let out = unfold(&fx.input)?;
    ensure!(
        out.diagnostics.solver_status == SolverStatus::Solved,
        "fit required reduced solver accuracy"
    );
    let extra = &fx.expected.extra_assertions;
    let spec = fx.input.spec;
    let audit = out.audit.as_ref().ok_or("missing arbitrage audit")?;
    ensure!(
        audit.passed,
        "audit failed (require_audit_passed={}): {audit:?}",
        extra.require_audit_passed
    );
    let w1t = out.diagnostics.quote_fit.within_one_tick_pct;
    let floor = extra.min_w1t.unwrap_or(95.0);
    ensure!(
        (floor..=100.0).contains(&w1t),
        "within one tick {w1t:.2}% outside [{floor}%, 100%]"
    );

    let carry = out.surface.carry();
    let spot = carry.spot();
    if spec.is_futures() {
        ensure!(spot.is_none(), "unexpected futures spot {spot:?}");
    } else if spec.is_inverse() {
        ensure!(
            spot == fx.input.spot_ref,
            "inverse spot {spot:?} differs from {:?}",
            fx.input.spot_ref
        );
    } else {
        ensure!(spot.is_some(), "missing linear spot");
    }
    if let Some(s) = spot {
        ensure!(s.is_finite() && s > 0.0, "invalid spot {s}");
    }
    let forwards = carry.forwards();
    let discounts = carry.discount_factors();
    let n = fx.input.expiries.len();
    ensure!(
        n > 0 && forwards.len() == n && out.surface.expiries().len() == n,
        "expected {n} expiries, got {} forwards and {} slices",
        forwards.len(),
        out.surface.expiries().len()
    );
    if spec.is_inverse() || spec.is_futures_style_margin() {
        ensure!(discounts.is_none(), "unexpected discount curve");
    } else {
        let ds = discounts.ok_or("missing upfront linear discounts")?;
        ensure!(ds.len() == n, "expected {n} discounts, got {}", ds.len());
    }
    if let Some(f0) = extra.expected_f0 {
        let tol = extra.f0_tol_rel.or(extra.f_tol_rel).unwrap_or(0.01);
        ensure!(
            abs_diff_eq!(forwards[0], f0, epsilon = tol * f0),
            "F0={} outside {f0} ± {:.2}%",
            forwards[0],
            100.0 * tol
        );
    }
    if extra.expect_div_detected {
        let spot = spot.ok_or("missing spot")?;
        let dividends = carry.dividends().ok_or("missing dividend schedule")?;
        ensure!(
            dividends
                .events()
                .iter()
                .any(|event| event.present_value > 1e-3 * spot),
            "expected a discrete dividend above 0.1% of spot"
        );
    }
    if extra.require_right_skew {
        let expiry = out.surface.expiry(0).ok_or("missing first expiry")?;
        let low = expiry.iv(0.90 * forwards[0])?.ok_or("missing 90% IV")?;
        let high = expiry.iv(1.15 * forwards[0])?.ok_or("missing 115% IV")?;
        ensure!(
            low.is_finite() && high.is_finite() && high > low,
            "expected right skew, IV(90%)={low}, IV(115%)={high}"
        );
    }

    // Surface expiries are in maturity order even if the input was shuffled.
    let mut inputs: Vec<_> = fx.input.expiries.iter().collect();
    inputs.sort_by(|a, b| a.maturity.total_cmp(&b.maturity));
    let mut strike_count = 0;
    let mut round_trips = 0;
    let mut max_premium = 0.0_f64;
    let mut max_mass_error = 0.0_f64;
    for (j, (input, expiry)) in inputs.into_iter().zip(out.surface.expiries()).enumerate() {
        let t = expiry.maturity();
        let f = forwards[j];
        ensure!(
            abs_diff_eq!(t, input.maturity),
            "slice {j}: maturity mismatch"
        );
        ensure!(f.is_finite() && f > 0.0, "slice {j}: invalid F={f}");
        // Without a rate curve C(0) is one coin (inverse) or F (daily margin).
        let d = match discounts {
            Some(ds) => {
                let max_rate = if spec.is_futures() && input.public_forward.is_some() {
                    0.06
                } else {
                    0.15
                };
                let lower = (-max_rate * t).exp();
                ensure!(
                    (lower - 1e-9..=1.0 + 1e-9).contains(&ds[j]),
                    "slice {j}: D={} outside [{lower}, 1]",
                    ds[j]
                );
                ds[j]
            }
            None if spec.is_inverse() => expiry.european_price(Call, 0.0)?,
            None => expiry.european_price(Call, 0.0)? / f,
        };
        ensure!(d.is_finite() && d > 0.0, "slice {j}: invalid D={d}");
        if spec.is_futures_style_margin() || extra.require_d_eq_1 {
            ensure!(
                abs_diff_eq!(d, 1.0, epsilon = 1e-12),
                "slice {j}: expected D=1, got {d}"
            );
        }

        let mut strikes: Vec<_> = input.quotes.iter().map(|q| q.strike).collect();
        strikes.sort_by(f64::total_cmp);
        strikes.dedup();
        ensure!(strikes.len() >= 2, "slice {j}: need two distinct strikes");
        max_mass_error = max_mass_error.max(verify_distribution(j, expiry, &strikes, extra)?);

        let discount = if spec.is_futures_style_margin() {
            1.0
        } else {
            d
        };
        let normalized = expiry.pricer().normalized();
        let mut ivs = Vec::new();
        strike_count += strikes.len();
        for k in strikes {
            let x = k / f;
            let call = expiry.european_price(Call, k)?;
            let put = expiry.european_price(Put, k)?;
            let (parity, scale) = if spec.is_inverse() {
                (1.0 - x, 1.0_f64.max(x))
            } else {
                (discount * (f - k), discount * f.max(k))
            };
            ensure!(
                abs_diff_eq!(call - put, parity, epsilon = 1e-8 * scale),
                "slice {j} K={k}: C-P={} vs {parity}",
                call - put
            );

            let c = normalized.european_price(Call, x)?;
            let time_value = if x >= 1.0 { c } else { c - (1.0 - x) };
            let iv = expiry.iv(k)?;
            ensure!(
                time_value <= 1e-4 || iv.is_some(),
                "slice {j} K={k}: missing IV with normalized time value {time_value}"
            );
            if let Some(iv) = iv {
                ensure!(
                    iv.is_finite() && iv > 0.0,
                    "slice {j} K={k}: invalid IV={iv}"
                );
                let black = reference_call(x, iv * iv * t);
                ensure!(
                    abs_diff_eq!(black, c, epsilon = 1e-8),
                    "slice {j} K={k}: Black-76 round trip {black} vs {c}"
                );
                ivs.push(iv);
            }
        }
        let minimum = if extra.max_rev.is_some() { 3 } else { 1 };
        ensure!(
            ivs.len() >= minimum,
            "slice {j}: {} IV round trips, need {minimum}",
            ivs.len()
        );
        round_trips += ivs.len();
        if let Some(limit) = extra.max_rev {
            let reversals = iv_reversals(ivs);
            ensure!(
                reversals <= limit,
                "slice {j}: {reversals} IV reversals exceed max_rev={limit}"
            );
        }

        if spec.is_american() {
            let level = if spec.is_futures() {
                f
            } else {
                spot.ok_or("missing exercise spot")?
            };
            max_premium = max_premium.max(verify_american(j, expiry, &input.quotes, level)?);
        }
    }
    if spec.is_american() && !spec.is_futures() && !spec.is_inverse() {
        ensure!(
            max_premium.is_finite() && max_premium > fx.input.tick,
            "maximum early exercise premium {max_premium} must exceed one tick ({})",
            fx.input.tick
        );
    }

    println!(
        "PASS  {:28} slices={n} strikes={strike_count:3} IV={round_trips:3} w1t={w1t:5.1}% max_mass_err={max_mass_error:e}{}",
        fx.name,
        if spec.is_american() {
            format!(" max_premium={max_premium:.6}")
        } else {
            String::new()
        }
    );
    Ok(())
}

#[test]
fn test_golden_fixtures() {
    let fixtures_dir = workspace_root().join("fixtures");
    let m_raw = fs::read_to_string(fixtures_dir.join("manifest.json")).expect("read manifest");
    let manifest: Manifest = serde_json::from_str(&m_raw).expect("parse manifest");
    assert_eq!(manifest.fixtures.len(), 10);
    let mut failures = Vec::new();
    for entry in &manifest.fixtures {
        let path = fixtures_dir.join(&entry.file);
        let raw = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
        let fx: FixtureFile =
            serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {path:?}: {e}"));
        if let Err(e) = verify_fixture(&fx) {
            println!("FAIL  {:28} {e}", fx.name);
            failures.push(format!("{}: {e}", fx.name));
        }
    }
    assert!(
        failures.is_empty(),
        "Golden fixture failures:\n{}",
        failures.join("\n")
    );
}
