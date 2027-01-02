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

use std::ops::Bound;

use unfold_core::CarryCurve;
use unfold_core::CarryQuery;
use unfold_core::DeltaBasis;
use unfold_core::Distribution;
use unfold_core::DividendPolicy;
use unfold_core::ExpectationOptions;
use unfold_core::Expiry;
use unfold_core::InterpolatedExpiry;
use unfold_core::ModelFreeVariance;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::Surface;
use unfold_core::SurfaceSnapshot;
use unfold_core::audit_surface;
use unfold_core::score_quotes;

const BASES: [DeltaBasis; 3] = [
    DeltaBasis::Forward,
    DeltaBasis::DiscountedForward,
    DeltaBasis::Spot,
];

#[track_caller]
fn positive(x: f64) {
    assert!(
        x.is_finite() && x > 0.0,
        "expected a positive finite value, got {x}"
    );
}

#[track_caller]
fn nonnegative(x: f64) {
    assert!(
        x.is_finite() && x >= 0.0,
        "expected a nonnegative finite value, got {x}"
    );
}

pub fn verify_distribution(
    dist: Distribution<'_>,
    scale: f64,
    is_log: bool,
    shape_valid: bool,
    run_quadrature: bool,
) {
    let points = if is_log {
        [-0.8, -0.3, 0.0, 0.3, 0.8]
    } else {
        [0.4, 0.8, 1.0, 1.2, 1.8].map(|m| m * scale)
    };
    let batch_cdfs = dist.cdfs(&points);
    let batch_above = dist.probs_above(&points);
    let batch_densities = dist.densities(&points);
    assert_eq!(batch_cdfs.len(), points.len());
    assert_eq!(batch_above.len(), points.len());
    assert_eq!(batch_densities.len(), points.len());

    let mut previous = 0.0;
    for (i, x) in points.into_iter().enumerate() {
        let cdf = batch_cdfs[i];
        let above = batch_above[i];
        let density = batch_densities[i];
        // Unaudited fits can have signed densities. Exercise every query regardless.
        if !shape_valid {
            continue;
        }
        assert!(
            (0.0..=1.0).contains(&cdf) && cdf + 1e-12 >= previous,
            "cdf({x})={cdf}, previous={previous}"
        );
        assert!(
            (0.0..=1.0).contains(&above) && (cdf + above - 1.0).abs() <= 1e-9,
            "cdf={cdf}, survival={above} at {x}"
        );
        previous = cdf;
        if !is_log && scale != 1.0 {
            // Dividing by a tiny forward can overflow a valid price density.
            assert!(
                !density.is_nan() && density >= 0.0,
                "density({x})={density}"
            );
        } else {
            nonnegative(density);
        }
    }

    // Exercise extreme tail and invalid-input probes without panicking.
    if is_log {
        let _ = dist.cdf(-1000.0);
        let _ = dist.prob_above(50.0);
        let _ = dist.density(-1000.0);
        let _ = dist.prob_between(-1000.0, -500.0);
    } else {
        let _ = dist.cdf(0.0);
        let _ = dist.prob_above(f64::INFINITY);
        let _ = dist.density(0.0);
    }
    assert_eq!(dist.prob_between(points[3], points[1]), 0.0);
    assert_eq!(dist.prob_between(points[2], points[2]), 0.0);
    let _ = dist.prob_between(f64::NAN, points[2]);

    let mass = dist.prob_between(points[1], points[3]);
    if shape_valid {
        assert!(
            (0.0..=1.0).contains(&mass),
            "invalid interval probability {mass}"
        );
    }
    if let Some(qmass) = dist.quoted_mass()
        && shape_valid
    {
        assert!(
            (0.0..=1.0 + 1e-9).contains(&qmass),
            "invalid quoted mass {qmass}"
        );
    }

    let probs = [0.02, 0.1, 0.5, 0.9, 0.98];
    let qs = dist.quantiles(&probs);
    assert_eq!(qs.len(), probs.len());
    let mut last = f64::NEG_INFINITY;
    for (p, q) in probs.into_iter().zip(qs) {
        if let Some(q) = q
            && shape_valid
        {
            assert!(
                q.is_finite() && q + 1e-9 * scale.max(1.0) >= last,
                "quantile({p})={q}, previous={last}"
            );
            last = q;
        }
    }
    assert!(dist.quantile(0.0).is_none());
    assert!(dist.quantile(1.0).is_none());
    assert!(dist.quantile(f64::NAN).is_none());
    if let Some(q_lo) = dist.quantile(1e-9)
        && shape_valid
    {
        assert!(q_lo.is_finite());
    }
    if let Some(q_hi) = dist.quantile(1.0 - 1e-9)
        && shape_valid
    {
        assert!(q_hi.is_finite());
    }

    if let Ok(mean) = dist.mean()
        && shape_valid
    {
        assert!(mean.is_finite());
    }
    if let Ok(m) = dist.moments()
        && shape_valid
    {
        assert!(m.mean.is_finite() && m.variance.is_finite() && m.variance >= -1e-12);
        assert!(
            m.skewness.is_none_or(f64::is_finite) && m.excess_kurtosis.is_none_or(f64::is_finite)
        );
    }
    if let Ok(Some(mode)) = dist.mode()
        && shape_valid
    {
        assert!(mode.is_finite());
    }
    if !run_quadrature {
        return;
    }
    if let Ok(value) = dist.expectation(|x| x.clamp(-1e6, 1e6))
        && shape_valid
    {
        assert!(value.is_finite());
    }
    let options = ExpectationOptions {
        breaks: &points[1..4],
        max_evaluations: 1200,
        ..Default::default()
    };
    // Exercise endpoint singularities, non-smooth kinks, and divergent tails.
    for estimate in [
        dist.expectation_with(options, |x| (x - points[2]).abs().min(1e6)),
        dist.expectation_with(options, |x| (x - points[2]).abs().sqrt().min(1e4)),
        dist.expectation_with(options, |x| {
            (x - points[2]).abs().max(1e-12).powf(-0.4).min(1e6)
        }),
    ]
    .into_iter()
    .flatten()
    {
        if shape_valid {
            assert!(estimate.value.is_finite());
            nonnegative(estimate.estimated_abs_error);
        }
    }
    let _ = dist.expectation_with(
        ExpectationOptions {
            max_evaluations: 400,
            ..Default::default()
        },
        |x| (x / scale.max(1.0)).abs().powi(12),
    );
    // Exercise option validation and non-finite payoff rejection paths.
    let bad_opts = ExpectationOptions {
        max_evaluations: 0,
        ..Default::default()
    };
    assert!(dist.expectation_with(bad_opts, |x| x).is_err());
    let unsorted_breaks = [points[3], points[1], points[1]];
    let _ = dist.expectation_with(
        ExpectationOptions {
            breaks: &unsorted_breaks,
            max_evaluations: 400,
            ..Default::default()
        },
        |_| 1.0,
    );
    let _ = dist.expectation(|_| f64::NAN);
}

fn distributions(dist: Distribution<'_>, f: f64, full: bool, shape_valid: bool) {
    let _ = format!("{dist:?}");
    verify_distribution(dist, f, false, shape_valid, full);
    verify_distribution(dist.normalized(), 1.0, false, shape_valid, full);
    verify_distribution(dist.log_returns(), 1.0, true, shape_valid, full);
    if full {
        let lo = 0.8 * f;
        let hi = 1.25 * f;
        if let Ok(bounded) = dist.condition(lo..=hi) {
            // Exercise endpoint-singularity refinement and explicit `abs_tol` stopping.
            let _ = bounded.expectation_with(
                ExpectationOptions {
                    abs_tol: Some(1e-7),
                    rel_tol: 1e-6,
                    max_evaluations: 400,
                    ..Default::default()
                },
                |x| {
                    (x - lo).abs().max(1e-12).powf(-0.45).min(1e6)
                        + (hi - x).abs().max(1e-12).powf(-0.45).min(1e6)
                },
            );
            let _ = bounded.expectation_with(
                ExpectationOptions {
                    abs_tol: Some(0.0),
                    rel_tol: 1e-12,
                    max_evaluations: 60,
                    ..Default::default()
                },
                |x| ((x - lo) / (hi - lo).max(1e-12) * 40.0).sin(),
            );
        }
        for conditional in [
            dist.condition(..f),
            dist.condition(f..),
            dist.condition(lo..=hi),
            dist.condition((Bound::Excluded(0.85 * f), Bound::Excluded(1.2 * f))),
        ]
        .into_iter()
        .flatten()
        {
            verify_distribution(conditional, f, false, shape_valid, true);
            verify_distribution(conditional.normalized(), 1.0, false, shape_valid, false);
            verify_distribution(conditional.log_returns(), 1.0, true, shape_valid, true);
        }
        let _ = dist.condition(1.2 * f..0.8 * f);
        let _ = dist.condition(f64::NAN..f);
    }
}

fn variance(value: ModelFreeVariance) {
    nonnegative(value.variance);
    nonnegative(value.vol());
    if let Some(v) = value.quoted_vol() {
        nonnegative(v);
    }
    if let Some(share) = value.tail_share() {
        assert!((0.0..=1.0 + 1e-9).contains(&share), "tail share {share}");
    }
}

fn verify_carry(carry: &CarryCurve) {
    let _ = format!("{carry:?}");
    let n = carry.maturities().len();
    assert_eq!(carry.labels().len(), n);
    assert_eq!(carry.deliveries().len(), n);
    assert_eq!(carry.forwards().len(), n);
    assert_eq!(carry.sources().len(), n);
    for &f in carry.forwards() {
        positive(f);
    }
    if let Some(spot) = carry.spot() {
        positive(spot);
    }
    if let Some(dfs) = carry.discount_factors() {
        assert_eq!(dfs.len(), n);
        for &d in dfs {
            positive(d);
        }
    }
    if let Some(a) = carry.prepaid_forwards() {
        assert_eq!(a.len(), n);
        for &v in a {
            positive(v);
        }
    }
    if let Some(r) = carry.zero_rates() {
        assert_eq!(r.len(), n);
        assert!(r.iter().all(|v| v.is_finite()));
    }
    if let Some(q) = carry.implied_yields() {
        assert_eq!(q.len(), n);
        assert!(q.iter().all(|v| v.is_finite()));
    }
    if let Some(divs) = carry.dividends() {
        for d in divs {
            assert!(d.present_value.is_finite() && d.present_value >= 0.0);
            assert!(d.estimated_cash.is_finite() && d.estimated_cash >= 0.0);
            positive(d.estimated_time);
        }
    }
}

fn verify_expiry(exp: Expiry<'_>, monotone: bool, full: bool, shape_valid: bool) {
    let f = exp.forward();
    positive(f);
    positive(exp.maturity());
    let _ = exp.label();
    let _ = exp.delivery();
    let _ = exp.carry_source();
    let _ = exp.quoted_strike_range();
    let _ = format!("{exp:?}");
    if let Some(df) = exp.discount_factor() {
        positive(df);
    }
    if let Some(pf) = exp.prepaid_forward() {
        positive(pf);
    }
    if let Some(r) = exp.zero_rate() {
        assert!(r.is_finite());
    }
    if let Some(q) = exp.implied_yield() {
        assert!(q.is_finite());
    }
    if let Some(v) = exp.atm_total_variance() {
        nonnegative(v);
    }
    if let Ok(batch) = exp.prices(&[(Call, 0.9 * f), (Put, 1.1 * f)]) {
        batch.into_iter().for_each(nonnegative);
    }
    let mut last_call = f64::INFINITY;
    for k in [0.0, 0.6 * f, 0.9 * f, f, 1.15 * f, 1.5 * f] {
        for kind in [Call, Put] {
            if let Ok(price) = exp.price(kind, k) {
                nonnegative(price);
                if monotone && kind == Call {
                    assert!(
                        price <= last_call + 1e-6 * f.max(1.0),
                        "call({k})={price}, previous={last_call}"
                    );
                    last_call = price;
                }
            }
            if let Ok(price) = exp.european_price(kind, k) {
                nonnegative(price);
            }
            if let Ok(premium) = exp.early_exercise_premium(kind, k) {
                assert!(premium.is_finite());
            }
        }
        if k == 0.0 {
            continue;
        }
        if let Ok(Some(iv)) = exp.iv(k) {
            positive(iv);
        }
        if let Ok(iv) = exp.iv_smoothed(k) {
            positive(iv);
        }
        if let Ok(Some(v)) = exp.total_variance(k) {
            nonnegative(v);
        }
        if let Ok(g) = exp.dual_greeks(Call, k) {
            assert!(g.delta.is_finite() && g.gamma.is_finite());
        }
        if let Ok(g) = exp.surface_greeks(Put, k) {
            assert!(g.sticky_moneyness_delta.is_finite() && g.sticky_moneyness_gamma.is_finite());
        }
        if let Ok(Some(g)) = exp.black_greeks(Call, k) {
            positive(g.iv);
        }
        for basis in BASES {
            if let Ok(g) = exp.surface_greeks_with(Call, k, basis) {
                assert!(
                    g.sticky_moneyness_delta.is_finite() && g.sticky_moneyness_gamma.is_finite()
                );
            }
            if let Ok(Some(g)) = exp.black_greeks_with(Put, k, basis) {
                positive(g.iv);
                assert!(
                    [
                        g.delta,
                        g.gamma,
                        g.vega,
                        g.theta,
                        g.vanna,
                        g.volga,
                        g.premium_adjusted_delta
                    ]
                    .into_iter()
                    .all(f64::is_finite)
                );
            }
        }
    }
    if let Some(iv) = exp.atm_iv() {
        positive(iv);
    }
    if let Ok(v) = exp.model_free_variance() {
        variance(v);
    }
    for v in [
        exp.model_free_variance_in(..f),
        exp.model_free_variance_in(f..),
        exp.model_free_variance_in(0.8 * f..1.25 * f),
    ]
    .into_iter()
    .flatten()
    {
        nonnegative(v);
    }
    let _ = exp.model_free_variance_in(1.2 * f..0.8 * f);

    let pricer = exp.pricer();
    let _ = format!("{pricer:?}");
    let norm = pricer.normalized();
    let logm = pricer.log_moneyness();
    for p in [
        pricer.price(Call, f),
        pricer.european_price(Put, f),
        pricer.early_exercise_premium(Put, f),
        norm.price(Call, 1.0),
        norm.european_price(Put, 1.0),
        norm.early_exercise_premium(Put, 1.0),
        logm.price(Call, 0.0),
        logm.european_price(Put, 0.0),
        logm.early_exercise_premium(Put, 0.0),
    ]
    .into_iter()
    .flatten()
    {
        assert!(p.is_finite());
    }
    for prices in [
        norm.prices(&[(Call, 0.9), (Put, 1.1)]),
        logm.prices(&[(Call, -0.1), (Put, 0.1)]),
    ]
    .into_iter()
    .flatten()
    {
        prices.into_iter().for_each(nonnegative);
    }
    if full && let Ok(tree) = pricer.with_min_tree_steps(64) {
        if let Ok(price) = tree.price(Put, f) {
            nonnegative(price);
        }
        if let Ok(prices) = tree.prices(&[(Call, 0.9 * f), (Put, 1.1 * f)]) {
            prices.into_iter().for_each(nonnegative);
        }
    }

    let deltas: &[f64] = if full {
        &[1e-4, 0.03, 0.25, 0.5, 0.75, 0.95, 0.9995]
    } else {
        &[0.25]
    };
    if let Ok(Some(pt)) = exp.smile_at_delta(Call, 0.25) {
        positive(pt.strike);
    }
    if let Ok(Some(k)) = exp.strike_for_delta(Put, -0.25) {
        positive(k);
    }
    if let Ok(Some(iv)) = exp.iv_at_delta(Call, 0.25) {
        positive(iv);
    }
    for basis in BASES {
        for &d in deltas {
            for (kind, delta) in [(Call, d), (Put, -d)] {
                if let Ok(Some(point)) = exp.smile_at_delta_with(kind, delta, basis) {
                    positive(point.strike);
                    positive(point.iv);
                    assert!(point.delta.is_finite());
                }
            }
        }
        let _ = exp.strike_for_delta_with(Call, 0.25, basis);
        let _ = exp.iv_at_delta_with(Put, -0.25, basis);
    }
    distributions(exp.distribution(), f, full, shape_valid);
}

fn verify_interpolation(exp: InterpolatedExpiry<'_>, full: bool, shape_valid: bool) {
    let f = exp.forward();
    positive(f);
    positive(exp.maturity());
    let _ = exp.delivery();
    let _ = exp.carry();
    let _ = format!("{exp:?}");
    if let Some(df) = exp.discount_factor() {
        positive(df);
    }
    if let Some(pf) = exp.prepaid_forward() {
        positive(pf);
    }
    if let Some(r) = exp.zero_rate() {
        assert!(r.is_finite());
    }
    if let Some(q) = exp.implied_yield() {
        assert!(q.is_finite());
    }
    for kind in [Call, Put] {
        if let Ok(price) = exp.european_price(kind, f) {
            nonnegative(price);
        }
        if let Ok(g) = exp.dual_greeks(kind, f) {
            assert!(g.delta.is_finite() && g.gamma.is_finite());
        }
        if let Ok(g) = exp.surface_greeks(kind, f) {
            assert!(g.sticky_moneyness_delta.is_finite() && g.sticky_moneyness_gamma.is_finite());
        }
        if let Ok(Some(g)) = exp.black_greeks(kind, f) {
            positive(g.iv);
        }
        for basis in BASES {
            let _ = exp.surface_greeks_with(kind, f, basis);
            let _ = exp.black_greeks_with(kind, f, basis);
        }
    }
    for k in [0.85 * f, f, 1.15 * f] {
        if let Ok(Some(iv)) = exp.iv(k) {
            positive(iv);
        }
        if let Ok(Some(v)) = exp.total_variance(k) {
            nonnegative(v);
        }
    }
    if let Ok(Some(iv)) = exp.atm_iv() {
        positive(iv);
    }
    if let Ok(Some(v)) = exp.atm_total_variance() {
        nonnegative(v);
    }
    let _ = exp.smile_at_delta(Call, 0.25);
    let _ = exp.strike_for_delta(Put, -0.25);
    let _ = exp.iv_at_delta(Call, 0.25);
    for basis in BASES {
        let _ = exp.smile_at_delta_with(Call, 0.25, basis);
        let _ = exp.smile_at_delta_with(Put, -0.25, basis);
        let _ = exp.strike_for_delta_with(Call, 0.5, basis);
        let _ = exp.iv_at_delta_with(Put, -0.5, basis);
    }
    if let Ok(v) = exp.model_free_variance() {
        variance(v);
    }
    for v in [
        exp.model_free_variance_in(..f),
        exp.model_free_variance_in(0.8 * f..1.25 * f),
    ]
    .into_iter()
    .flatten()
    {
        nonnegative(v);
    }
    distributions(exp.distribution(), f, full, shape_valid);
}

pub fn verify_surface(
    surface: &Surface,
    chain: Option<&OptionChain>,
    audit_passed: bool,
    full: bool,
) {
    let n = surface.n_expiries();
    let _ = surface.quote_selection();
    let _ = surface.expiry(0);
    assert!(surface.expiry(n).is_none());
    let _ = surface.expiry_by_label("E0");
    let _ = surface.expiry_by_label("__missing__");
    let _ = format!("{surface:?}");

    if audit_passed {
        let snapshot = surface.to_snapshot();
        let bytes = serde_json::to_vec(&snapshot).expect("serialize audited snapshot");
        let parsed: SurfaceSnapshot =
            serde_json::from_slice(&bytes).expect("deserialize audited snapshot");
        let reloaded = Surface::from_snapshot(parsed).expect("reload audited surface");
        let audit = audit_surface(&reloaded, None, 1e-4, 1e-4).expect("audit reloaded surface");
        assert!(audit.passed, "audit changed after reload: {audit:?}");
    }
    if let Some(chain) = chain {
        if let Ok(bytes) = serde_json::to_vec(chain) {
            let _: Result<OptionChain, _> = serde_json::from_slice(&bytes);
        }
        if let Ok(metrics) = score_quotes(surface, chain, 1e-4) {
            assert!((0.0..=100.0).contains(&metrics.inside_spread_pct));
            assert!((metrics.inside_spread_pct..=100.0).contains(&metrics.within_one_tick_pct));
            nonnegative(metrics.mean_outside_ticks);
            nonnegative(metrics.max_outside_ticks);
            nonnegative(metrics.max_outside_price);
        }
    }
    verify_queries(
        surface,
        full,
        audit_passed,
        audit_passed && !surface.spec().is_american(),
    );
}

fn verify_queries(surface: &Surface, full: bool, shape_valid: bool, monotone: bool) {
    let carry = surface.carry();
    verify_carry(carry);

    let n = surface.n_expiries();
    for (idx, exp) in surface.expiries().enumerate() {
        // Run deep quadrature/conditioning on boundary expiries to maximize throughput
        // while keeping full coverage on every expiry's pricing, greeks, and distribution.
        let deep = full && (idx == 0 || idx + 1 == n);
        verify_expiry(exp, monotone, deep, shape_valid);
    }
    let times = surface.maturities();
    let Some(&first) = times.first() else { return };
    let discrete = CarryQuery {
        delivery: carry.deliveries()[0].as_deref(),
        dividends: DividendPolicy::DiscreteAtEstimatedTime,
    };
    let continuous = CarryQuery {
        delivery: carry.deliveries()[0].as_deref(),
        dividends: DividendPolicy::Smooth,
    };
    let middle = times
        .windows(2)
        .take(2)
        .map(|pair| pair[0].midpoint(pair[1]));
    for (idx, t) in std::iter::once(first * 0.5).chain(middle).enumerate() {
        for point in [
            carry.interpolate(t),
            carry.interpolate_with(t, discrete),
            carry.interpolate_with(t, continuous),
        ]
        .into_iter()
        .flatten()
        {
            positive(point.forward);
            if let Some(df) = point.discount_factor {
                positive(df);
            }
        }
        let deep = full && idx <= 1;
        if let Ok(exp) = surface.interpolate_expiry(t) {
            verify_interpolation(exp, deep, shape_valid);
        }
        if let Ok(exp) = surface.interpolate_expiry_with(t, discrete) {
            positive(exp.forward());
            if let Ok(v) = exp.model_free_variance() {
                variance(v);
            }
        }
        if let Ok(exp) = surface.interpolate_expiry_with(t, continuous) {
            positive(exp.forward());
        }
    }
}

pub fn verify_reloaded_surface(surface: &Surface) {
    let _ = audit_surface(surface, None, 1e-4, 1e-4);
    let snapshot = surface.to_snapshot();
    let bytes = serde_json::to_vec(&snapshot).expect("serialize accepted snapshot");
    let parsed: SurfaceSnapshot =
        serde_json::from_slice(&bytes).expect("deserialize accepted snapshot");
    Surface::from_snapshot(parsed).expect("reload accepted snapshot");
    // Loading validates the representation without requiring a successful calendar audit.
    verify_queries(surface, true, true, false);
}
