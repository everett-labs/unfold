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

pub fn verify_distribution(dist: Distribution<'_>, scale: f64, is_log: bool, shape_valid: bool) {
    let points = if is_log {
        [-0.8, -0.3, 0.0, 0.3, 0.8]
    } else {
        [0.4, 0.8, 1.0, 1.2, 1.8].map(|m| m * scale)
    };
    let mut previous = 0.0;
    for x in points {
        let cdf = dist.cdf(x);
        let above = dist.prob_above(x);
        let density = dist.density(x);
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
    let mass = dist.prob_between(points[1], points[3]);
    if shape_valid {
        assert!(
            (0.0..=1.0).contains(&mass),
            "invalid interval probability {mass}"
        );
    }
    let mut last = f64::NEG_INFINITY;
    for p in [0.02, 0.1, 0.5, 0.9, 0.98] {
        if let Some(q) = dist.quantile(p)
            && shape_valid
        {
            assert!(
                q.is_finite() && q + 1e-9 * scale.max(1.0) >= last,
                "quantile({p})={q}, previous={last}"
            );
            last = q;
        }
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
    if let Ok(value) = dist.expectation(|x| x.clamp(-1e6, 1e6))
        && shape_valid
    {
        assert!(value.is_finite());
    }
    let options = ExpectationOptions {
        breaks: &points[1..4],
        max_evaluations: 2000,
        ..Default::default()
    };
    // A square root leaves a singular derivative at the panel boundary even after splitting.
    for estimate in [
        dist.expectation_with(options, |x| (x - points[2]).abs().min(1e6)),
        dist.expectation_with(options, |x| (x - points[2]).abs().sqrt().min(1e4)),
    ]
    .into_iter()
    .flatten()
    {
        if shape_valid {
            assert!(estimate.value.is_finite());
            nonnegative(estimate.estimated_abs_error);
        }
    }
}

fn distributions(dist: Distribution<'_>, f: f64, full: bool, shape_valid: bool) {
    verify_distribution(dist, f, false, shape_valid);
    verify_distribution(dist.normalized(), 1.0, false, shape_valid);
    verify_distribution(dist.log_returns(), 1.0, true, shape_valid);
    if full {
        for conditional in [dist.condition(..f), dist.condition(0.8 * f..=1.25 * f)]
            .into_iter()
            .flatten()
        {
            verify_distribution(conditional, f, false, shape_valid);
            verify_distribution(conditional.log_returns(), 1.0, true, shape_valid);
        }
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

fn verify_expiry(exp: Expiry<'_>, monotone: bool, full: bool, shape_valid: bool) {
    let f = exp.forward();
    positive(f);
    if let Some(df) = exp.discount_factor() {
        positive(df);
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
        exp.model_free_variance_in(0.8 * f..1.25 * f),
    ]
    .into_iter()
    .flatten()
    {
        nonnegative(v);
    }
    let pricer = exp.pricer();
    for prices in [
        pricer.normalized().prices(&[(Call, 0.9), (Put, 1.1)]),
        pricer.log_moneyness().prices(&[(Call, -0.1), (Put, 0.1)]),
    ]
    .into_iter()
    .flatten()
    {
        prices.into_iter().for_each(nonnegative);
    }
    if full && let Ok(tree) = pricer.with_min_tree_steps(80) {
        if let Ok(price) = tree.price(Put, f) {
            nonnegative(price);
        }
        if let Ok(prices) = tree.prices(&[(Call, 0.9 * f), (Put, 1.1 * f)]) {
            prices.into_iter().for_each(nonnegative);
        }
    }
    let deltas: &[f64] = if full {
        &[0.03, 0.25, 0.75, 0.95]
    } else {
        &[0.25]
    };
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
    }
    distributions(exp.distribution(), f, full, shape_valid);
}

fn verify_interpolation(exp: InterpolatedExpiry<'_>, full: bool, shape_valid: bool) {
    let f = exp.forward();
    positive(f);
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
    }
    if let Ok(Some(iv)) = exp.atm_iv() {
        positive(iv);
    }
    if let Ok(v) = exp.model_free_variance() {
        variance(v);
    }
    if let Ok(v) = exp.model_free_variance_in(0.8 * f..1.25 * f) {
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
    if audit_passed {
        let reloaded =
            Surface::from_snapshot(surface.to_snapshot()).expect("reload audited surface");
        let audit = audit_surface(&reloaded, None, 1e-4, 1e-4).expect("audit reloaded surface");
        assert!(audit.passed, "audit changed after reload: {audit:?}");
    }
    if let Some(chain) = chain
        && let Ok(metrics) = score_quotes(surface, chain, 1e-4)
    {
        assert!((0.0..=100.0).contains(&metrics.inside_spread_pct));
        assert!((metrics.inside_spread_pct..=100.0).contains(&metrics.within_one_tick_pct));
        nonnegative(metrics.mean_outside_ticks);
        nonnegative(metrics.max_outside_ticks);
        nonnegative(metrics.max_outside_price);
    }
    verify_queries(
        surface,
        full,
        audit_passed,
        audit_passed && !surface.spec().is_american(),
    );
}

fn verify_queries(surface: &Surface, full: bool, shape_valid: bool, monotone: bool) {
    for exp in surface.expiries() {
        verify_expiry(exp, monotone, full, shape_valid);
    }
    let times = surface.maturities();
    let Some(&first) = times.first() else { return };
    let query = CarryQuery {
        delivery: surface.carry().deliveries()[0].as_deref(),
        dividends: DividendPolicy::DiscreteAtEstimatedTime,
    };
    let middle = times
        .windows(2)
        .take(2)
        .map(|pair| pair[0].midpoint(pair[1]));
    for t in std::iter::once(first * 0.5).chain(middle) {
        let carry = surface.carry();
        for point in [carry.interpolate(t), carry.interpolate_with(t, query)]
            .into_iter()
            .flatten()
        {
            positive(point.forward);
            if let Some(df) = point.discount_factor {
                positive(df);
            }
        }
        if let Ok(exp) = surface.interpolate_expiry(t) {
            verify_interpolation(exp, full, shape_valid);
        }
        if let Ok(exp) = surface.interpolate_expiry_with(t, query) {
            positive(exp.forward());
            if let Ok(v) = exp.model_free_variance() {
                variance(v);
            }
        }
    }
}

pub fn verify_reloaded_surface(surface: &Surface) {
    let _ = audit_surface(surface, None, 1e-4, 1e-4);
    Surface::from_snapshot(surface.to_snapshot()).expect("reload accepted snapshot");
    // Loading validates the representation without requiring a successful calendar audit.
    verify_queries(surface, true, true, false);
}
