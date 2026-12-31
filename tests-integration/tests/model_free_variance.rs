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

//! Model-free variance must replicate European OTM strips, normalize each
//! terminal law, and preserve strike partitions across fits and interpolations.

use std::f64::consts::SQRT_2;
use std::f64::consts::TAU;
use std::ops::Bound::Excluded;
use std::ops::Bound::Included;
use std::ops::Bound::Unbounded;

use approx::assert_abs_diff_eq;
use approx::assert_relative_eq;
use serde_json::Value;
use serde_json::json;
use tests_integration::TestResult;
use tests_integration::load_fixture;
use tests_integration::reference_call;
use tests_integration::spot::spot_book;
use unfold_core::ContractSpec;
use unfold_core::DeclaredDividend;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::Expiry;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::InterpolatedExpiry;
use unfold_core::ModelFreeVariance;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::Quote;
use unfold_core::Surface;
use unfold_core::SurfaceSnapshot;
use unfold_core::VarianceBreakdown;
use unfold_core::unfold;
use unfold_core::unfold_with;

fn triangle(forward: f64) -> Value {
    json!({
        "version": 1, "spot": forward, "default_min_tree_steps": 75, "solver_tol": 1e-8,
        "spec": {"exercise":"european", "premium_style":"upfront",
                 "settlement":"linear", "underlying":"spot"},
        "expiries": [{
            "maturity": 0.5, "quote_selection": "all", "forward": forward,
            "prepaid_forward": forward, "discount_factor": 1., "dividend_pv_step": 0.,
            "carry_source": {"kind":"joint_fit", "parity_pairs": 3},
            "width": 0.2, "quoted_strike_range": [0.8 * forward, 1.2 * forward],
            "breakpoints": [0.25, 0.5, 1., 1.5, 1.75],
            "controls": [0.75, 2. / 3., 5. / 12., 0., 0., 0., 0.],
            "left_tail_alpha": 2., "right_tail_lambda": 4., "left_tail_put": 0.
        }]
    })
}

fn triangle_with_power_wing(join: f64) -> TestResult<Surface> {
    // Density min(x, 2-x) on [0, 2]. The put x³/6 joins the spline
    // with mass join²/2. Above one the call is (2-x)³/6.
    let mut wire = triangle(1.);
    let row = &mut wire["expiries"][0];
    let put = join.powi(3) / 6.;
    row["breakpoints"] = json!([join, 1., 1.25, 1.5, 2.]);
    row["controls"] = json!([
        1. - join + put,
        (2. - join).powi(2) / 6.,
        (2. - join) / 8.,
        1. / 16.,
        0.,
        0.,
        0.
    ]);
    row["left_tail_alpha"] = json!(3.);
    row["left_tail_put"] = json!(put);
    restore(wire)
}

fn restore(wire: Value) -> TestResult<Surface> {
    let snapshot: SurfaceSnapshot = serde_json::from_value(wire)?;
    Ok(Surface::from_snapshot(snapshot)?)
}

// Integrating the triangular density against (K-X)+ and (X-K)+ gives
// (2/3) |K-edge|^3 on each OTM half. Integrate those cubics over K^2
// analytically, exchanging the order of the strike and payoff integrals.
fn triangle_strip(a: f64, b: f64) -> f64 {
    let primitive = |x: f64, edge: f64| {
        x * x / 2. - 3. * edge * x + 3. * edge.powi(2) * x.ln() + edge.powi(3) / x
    };
    let put = |x: f64| primitive(x.clamp(0.5, 1.), 0.5);
    let call = |x: f64| primitive(x.clamp(1., 1.5), 1.5);
    (2. / 3.) * (put(b) - put(a) + call(a) - call(b))
}

#[test]
fn triangular_density_matches_exact_strips_and_partitions_at_knots() -> TestResult {
    let surface = restore(triangle(1.))?;
    let e = surface.expiry(0).unwrap();
    let full = e.model_free_variance()?;
    assert_abs_diff_eq!(
        full.variance,
        2. / e.maturity() * triangle_strip(0., 2.),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        e.model_free_variance_in(..)?,
        full.variance,
        epsilon = 1e-14
    );
    for (a, b) in [(0.61, 0.91), (1.08, 1.41), (0.63, 1.2), (0.1, 1.8)] {
        let actual = e.model_free_variance_in(a..b)?;
        assert_abs_diff_eq!(
            actual,
            2. / e.maturity() * triangle_strip(a, b),
            epsilon = 1e-12
        );
    }
    let mut sum = 0.;
    let mut last = 0.;
    for k in [0.25, 0.5, 0.76, 1., 1.19, 1.5, 1.75] {
        let part = e.model_free_variance_in(last..k)?;
        assert!(part >= 0., "negative contribution {part} on {last}..{k}");
        sum += part;
        assert_abs_diff_eq!(e.model_free_variance_in(..k)?, sum, epsilon = 1e-14);
        last = k;
    }
    sum += e.model_free_variance_in(last..)?;
    assert_abs_diff_eq!(sum, full.variance, epsilon = 1e-14);
    assert_eq!(e.model_free_variance_in(..0.25)?, 0.);
    assert_eq!(e.model_free_variance_in(1.75..)?, 0.);
    Ok(())
}

#[test]
fn strip_beyond_the_last_unsplit_quadrature_node_remains_visible() -> TestResult {
    let surface = restore(triangle(1.))?;
    let e = surface.expiry(0).unwrap();
    let actual = e.model_free_variance_in(1.499..)?;
    assert!(actual > 0., "lost the final 0.001 of support, got {actual}");
    // Integrate (2/3) y^3 / (1.5-y)^2 from zero to h by its convergent
    // series. Subtracting primitive values here would lose several digits.
    let h = 1.5_f64 - 1.499;
    let series: f64 = (0..8)
        .map(|n| f64::from(n + 1) / f64::from(n + 4) * (h / 1.5).powi(n))
        .sum();
    let expected = 2. / e.maturity() * (2. / 3.) * h.powi(4) / 1.5_f64.powi(2) * series;
    assert_relative_eq!(actual, expected, epsilon = 0., max_relative = 1e-12);
    Ok(())
}

#[test]
fn quoted_boundaries_can_lie_on_either_side_or_coincide() -> TestResult {
    for (lo, hi) in [(60., 90.), (110., 140.), (95., 95.), (85., 126.)] {
        let mut wire = triangle(100.);
        wire["expiries"][0]["quoted_strike_range"] = json!([lo, hi]);
        let surface = restore(wire)?;
        let e = surface.expiry(0).unwrap();
        let value: ModelFreeVariance = e.model_free_variance()?;
        let VarianceBreakdown {
            left_tail,
            quoted,
            right_tail,
        } = value.breakdown.unwrap();
        assert_eq!(left_tail + quoted + right_tail, value.variance);
        assert_eq!(left_tail, e.model_free_variance_in(..lo)?);
        assert_eq!(quoted, e.model_free_variance_in(lo..hi)?);
        assert_eq!(right_tail, e.model_free_variance_in(hi..)?);
        assert_eq!(value.vol(), value.variance.sqrt());
        assert_eq!(value.quoted_vol(), Some(quoted.sqrt()));
        let share = value.tail_share().unwrap();
        assert!(
            (0. ..=1.).contains(&share),
            "invalid share {share} for {lo}..{hi}"
        );
        if lo == hi {
            assert_eq!(quoted, 0.);
            assert_eq!(share, 1.);
        }
    }
    Ok(())
}

#[test]
fn unavailable_or_unrepresentable_metadata_preserves_full_variance() -> TestResult {
    for (forward, span) in [
        (1., Value::Null),
        (1e10, json!([1e-320, 1.])),
        (100., json!([52., next_up(52.)])),
    ] {
        let mut wire = triangle(forward);
        wire["expiries"][0]["quoted_strike_range"] = span;
        let surface = restore(wire)?;
        let e = surface.expiry(0).unwrap();
        let value = e.model_free_variance()?;
        assert_eq!(value.breakdown, None);
        assert_eq!(value.tail_share(), None);
        assert_eq!(value.quoted_vol(), None);
        assert_eq!(value.variance, e.model_free_variance_in(..)?);
        assert!(value.variance.is_finite(), "nonfinite variance {value:?}");
    }
    Ok(())
}

fn next_up(x: f64) -> f64 {
    f64::from_bits(x.to_bits() + 1)
}

#[test]
fn range_validation_precedes_empty_interval_handling() -> TestResult {
    let surface = restore(triangle(100.))?;
    let e = surface.expiry(0).unwrap();
    let listed = surface.interpolate_expiry(e.maturity())?;
    let full = e.model_free_variance_in(..)?;
    assert_eq!(full, e.model_free_variance_in(0. ..)?);
    assert_eq!(full, e.model_free_variance_in(-0. ..)?);
    assert_eq!(full, e.model_free_variance_in((Excluded(0.), Unbounded))?);
    assert_eq!(full, e.model_free_variance_in((Excluded(-0.), Unbounded))?);
    assert_eq!(e.model_free_variance_in(..0.)?, 0.);
    assert_eq!(e.model_free_variance_in(..=0.)?, 0.);
    for k in [0., 76.] {
        assert_eq!(e.model_free_variance_in(k..k)?, 0.);
        assert_eq!(e.model_free_variance_in(k..=k)?, 0.);
    }
    let value = e.model_free_variance_in(76. ..115.)?;
    for low in [Included(76.), Excluded(76.)] {
        for high in [Included(115.), Excluded(115.)] {
            assert_eq!(value, listed.model_free_variance_in((low, high))?);
        }
    }
    for k in [-1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for range in [
            (Excluded(k), Unbounded),
            (Unbounded, Included(k)),
            (Included(k), Included(k)),
        ] {
            assert_eq!(
                e.model_free_variance_in(range).unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
        }
    }
    for (f, a, b) in [
        (100., 52., next_up(52.)),
        (100., 100., 50.),
        (1e10, 1e-320, 1e-320),
        (1e10, 0., 1e-320),
        (0.5, f64::MAX, f64::MAX),
        (0.5, 1., f64::MAX),
    ] {
        let surface = restore(triangle(f))?;
        let e = surface.expiry(0).unwrap();
        assert_eq!(
            e.model_free_variance_in(a..b).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        let listed = surface.interpolate_expiry(e.maturity())?;
        assert_eq!(
            listed.model_free_variance_in(a..=b).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    let surface = restore(triangle(1.))?;
    for k in [0.8, 1., 1.2] {
        let value = surface
            .expiry(0)
            .unwrap()
            .model_free_variance_in(k..next_up(k))?;
        assert!(
            value > 0.,
            "one-ULP strip at {k} lost its mass, got {value}"
        );
    }
    Ok(())
}

#[test]
fn power_wings_match_closed_form_even_near_the_log_singularity() -> TestResult {
    for alpha in [1.0001_f64, 1.5, 2., 50.] {
        let k = alpha - 1.;
        let premium = (2e-6 / (alpha * k)).min(5e-7);
        let mut wire = triangle(1.);
        let row = &mut wire["expiries"][0];
        row["left_tail_alpha"] = json!(alpha);
        row["left_tail_put"] = json!(premium);
        let surface = restore(wire)?;
        let e = surface.expiry(0).unwrap();
        let weight = alpha * premium / 0.25;
        let tiny = f64::from_bits(1);
        let subnormal = (alpha < 2.).then_some((tiny, 2. * tiny));
        for (a, b) in [(0_f64, 0.25_f64), (0.01, 0.2), (0.21, 0.25), (1e-300, 0.25)]
            .into_iter()
            .chain(subnormal)
        {
            let expected = (2. / e.maturity()) * weight / (1. + weight) / (k * (k + 1.))
                * (b / 0.25).powf(k)
                * -((a / b).ln() * k).exp_m1();
            assert_relative_eq!(
                e.model_free_variance_in(a..b)?,
                expected,
                epsilon = 0.,
                max_relative = 1e-13
            );
        }
    }
    Ok(())
}

fn with_right_wing(rate: f64, premium: f64) -> Value {
    let mut wire = triangle(1.);
    let row = &mut wire["expiries"][0];
    row["right_tail_lambda"] = json!(rate);
    // A constant shift changes the premium without changing the spline density.
    for value in row["controls"].as_array_mut().unwrap() {
        *value = json!(value.as_f64().unwrap() + premium);
    }
    wire
}

#[test]
fn exponential_wings_cover_slow_and_fast_decay_without_overflow() -> TestResult {
    // Independent 70-digit values of H(1.75) - H(b), where
    // H(x) = exp(-k(x-1.75))/x - k exp(1.75k) E1(kx).
    for (k, infinite, finite) in [
        (1e-300, 0.5714285714285714, 0.07142857142857142),
        (1e-4, 0.5706210617355911, 0.07142771829625956),
        (1., 0.17154880105059883, 0.06355141929355179),
        (100., 0.0032286138531671792, 0.0032286138531328014),
    ] {
        let premium = 5e-9;
        let surface = restore(with_right_wing(k, premium))?;
        let e = surface.expiry(0).unwrap();
        let scale = 2. / e.maturity() * premium / (1. + k * premium);
        assert_relative_eq!(
            e.model_free_variance_in(1.75..)?,
            scale * infinite,
            epsilon = 0.,
            max_relative = 1e-12
        );
        assert_relative_eq!(
            e.model_free_variance_in(1.75..2.)?,
            scale * finite,
            epsilon = 0.,
            max_relative = 1e-12
        );
        // For strikes below the join, integrate the affine call premium
        // C(K) = premium * (1 + k * (1.75 - K)).
        let below = (1. + 1.75 * k) * (1. / 1.5 - 1. / 1.75) - k * (1.75_f64 / 1.5).ln();
        assert_abs_diff_eq!(
            e.model_free_variance_in(1.5..)?,
            scale * (below + infinite),
            epsilon = 1e-15
        );
        assert_abs_diff_eq!(
            e.model_free_variance()?.variance,
            e.model_free_variance_in(..)?,
            epsilon = 1e-14
        );
    }
    Ok(())
}

#[test]
fn positive_premium_with_unrepresentable_mass_fails_explicitly() -> TestResult {
    let surface = restore(with_right_wing(1e-320, 1e-7))?;
    let e = surface.expiry(0).unwrap();
    assert_eq!(
        e.model_free_variance().unwrap_err().kind(),
        ErrorKind::SolverFailure
    );
    assert_eq!(
        e.model_free_variance_in(1.75..).unwrap_err().kind(),
        ErrorKind::SolverFailure
    );
    let short = surface.interpolate_expiry(e.maturity() / 2.)?;
    assert_eq!(
        short.model_free_variance().unwrap_err().kind(),
        ErrorKind::SolverFailure
    );
    Ok(())
}

#[test]
fn blending_normalizes_unequal_component_masses_before_weighting() -> TestResult {
    let mut wire = triangle(1.);
    let mut second = wire["expiries"][0].clone();
    // Widen the second triangle to separate the ATM variance clock values.
    second["breakpoints"] = json!([0.25, 0.4, 1., 1.6, 1.75]);
    second["controls"] = json!([0.75, 0.7, 0.45, 0., 0., 0., 0.]);
    second["maturity"] = json!(1.);
    second["forward"] = json!(1.25);
    second["prepaid_forward"] = json!(1.25);
    second["left_tail_put"] = json!(8e-7);
    for row in [&mut wire["expiries"][0], &mut second] {
        row["left_tail_alpha"] = json!(1.0001);
    }
    wire["expiries"].as_array_mut().unwrap().push(second);
    let surface = restore(wire)?;
    let first = surface.expiry(0).unwrap();
    let last = surface.expiry(1).unwrap();
    // With two knots the ATM variance clock is linear.
    let mid = surface.interpolate_expiry(0.75)?;
    let value = mid.model_free_variance()?;
    assert_eq!(value.breakdown, None);
    let lo = first.maturity() * first.model_free_variance()?.variance;
    let hi = last.maturity() * last.model_free_variance()?.variance;
    let expected = (lo + hi) / 2.;
    // Only the second component has mass below the left join.
    let weight =
        mid.distribution().normalized().cdf(0.25) / last.distribution().normalized().cdf(0.25);
    assert_abs_diff_eq!(weight, 0.5, epsilon = 1e-13);
    let mass = 1. + 1.0001 * 8e-7 / 0.25;
    let raw = (lo + mass * hi) / (1. + mass);
    assert!(
        (raw - expected).abs() > 1e-9,
        "raw mixture {raw} too close to {expected}"
    );
    assert_abs_diff_eq!(mid.maturity() * value.variance, expected, epsilon = 1e-12);
    let band = |e: Expiry<'_>| -> TestResult<f64> {
        Ok(e.maturity() * e.model_free_variance_in(0.7 * e.forward()..1.1 * e.forward())?)
    };
    let actual =
        mid.maturity() * mid.model_free_variance_in(0.7 * mid.forward()..1.1 * mid.forward())?;
    assert_abs_diff_eq!(actual, 0.5 * (band(first)? + band(last)?), epsilon = 1e-12);
    Ok(())
}

#[test]
fn contracting_log_returns_approach_the_log_variance_limit() -> TestResult {
    let fit = unfold(&load_fixture("ext_bimodal_event"))?;
    let first = fit.surface.expiry(0).unwrap();
    let t = first.maturity();
    let limit = first.distribution().log_returns().moments()?.variance / t;
    let mut previous = first.model_free_variance()?.variance * t;
    let mut error = f64::INFINITY;
    for s in [1e-1, 1e-3, 1e-6, 1e-10] {
        let short = fit.surface.interpolate_expiry(t * s * s)?;
        let value = short.model_free_variance()?;
        assert_eq!(value.breakdown, None);
        let total = value.variance * short.maturity();
        assert!(
            total > 0. && total < previous,
            "s={s}, total {total}, previous {previous}"
        );
        previous = total;
        let delta = (value.variance - limit).abs();
        assert!(delta < error, "s={s}, error {delta}, previous {error}");
        error = delta;
        let f = short.forward();
        let a = f * (-0.1 * s).exp();
        let b = f * (0.1 * s).exp();
        let parts = short.model_free_variance_in(..a)?
            + short.model_free_variance_in(a..b)?
            + short.model_free_variance_in(b..)?;
        assert_relative_eq!(parts, value.variance, max_relative = 1e-12);
    }
    assert!(error < 1e-11 * limit, "final error {error}, limit {limit}");
    check_forward_split(&fit.surface.interpolate_expiry(t * 1e-17 * 1e-17)?)
}

fn check_forward_split(short: &InterpolatedExpiry<'_>) -> TestResult {
    let f = short.forward();
    let left = short.model_free_variance_in(..f)?;
    let right = short.model_free_variance_in(f..)?;
    let full = short.model_free_variance()?.variance;
    assert!(left > 0. && right > 0., "left={left}, right={right}");
    assert_relative_eq!(left + right, full, epsilon = 0., max_relative = 1e-12);
    Ok(())
}

#[test]
fn contracted_variance_retains_power_mass_when_the_join_rounds_to_one() -> TestResult {
    let surface = triangle_with_power_wing(0.25)?;
    let first = surface.expiry(0).unwrap();
    assert_abs_diff_eq!(first.distribution().cdf(0.25), 1. / 32., epsilon = 1e-14);
    let t = first.maturity();
    let limit = first.distribution().log_returns().moments()?.variance / t;
    let mut error = f64::INFINITY;
    for s in [1e-1, 1e-3, 1e-10, 1e-13, 1e-17] {
        let short = surface.interpolate_expiry(t * s * s)?;
        let value = short.model_free_variance()?.variance;
        let delta = (value - limit).abs();
        assert!(delta < error, "s={s}, error {delta}, previous {error}");
        error = delta;
        if s <= 1e-10 {
            assert_relative_eq!(value, limit, epsilon = 0., max_relative = 1e-10);
        }
        if s == 1e-17 {
            check_forward_split(&short)?;
        }
    }
    Ok(())
}

#[test]
fn contracted_power_wing_above_the_forward_matches_option_strips() -> TestResult {
    let join = 31. / 32.;
    let surface = triangle_with_power_wing(join)?;
    let t = surface.expiry(0).unwrap().maturity();
    let short = surface.interpolate_expiry(t / 4.)?;
    // For s = 1/2 the contracted ratio is sqrt(X) / E[sqrt(X)].
    let mean = (4. * SQRT_2 - 2.) / 3.75;
    let end = join.sqrt() / mean;
    let hi = (1. + end) / 2.;
    assert!(1. < hi && hi < end, "hi={hi}, end={end}");
    assert!(short.distribution().cdf(hi) < join.powi(2) / 2.);
    let calls = |k: f64| Ok(short.european_price(Call, k)? / k.powi(2));
    let puts = |k: f64| Ok(short.european_price(Put, k)? / k.powi(2));
    let scale = 2. / short.maturity();
    let full = scale * (gauss(0., 1., puts)? + gauss(1., SQRT_2 / mean, calls)?);
    let band = scale * gauss(1., hi, calls)?;
    assert_relative_eq!(
        short.model_free_variance()?.variance,
        full,
        epsilon = 0.,
        max_relative = 1e-10
    );
    assert_relative_eq!(
        short.model_free_variance_in(1. ..hi)?,
        band,
        epsilon = 0.,
        max_relative = 1e-10
    );

    // With only a few ULPs to the join, compare the same density with
    // the join moved below the forward so the spline covers the call strip.
    let s = 1e-14;
    let short = surface.interpolate_expiry(t * s * s)?;
    let other = triangle_with_power_wing(0.25)?;
    let spline = other.interpolate_expiry(t * s * s)?;
    let hi = next_up(1.);
    assert!(short.distribution().cdf(hi) < join.powi(2) / 2.);
    let value = short.model_free_variance_in(1. ..hi)?;
    let expected = spline.model_free_variance_in(1. ..hi)?;
    assert!(value > 0.);
    assert_relative_eq!(value, expected, epsilon = 0., max_relative = 1e-10);
    Ok(())
}

// Composite eight-point Gauss-Legendre rule, independent of the core's
// adaptive integration against terminal density.
fn gauss(a: f64, b: f64, f: impl Fn(f64) -> TestResult<f64>) -> TestResult<f64> {
    let h = (b - a) / 512.;
    let mut sum = 0.;
    for i in 0..512 {
        let mid = a + (f64::from(i) + 0.5) * h;
        for (node, weight) in [
            (0.1834346424956498, 0.362683783378362),
            (0.525532409916329, 0.3137066458778873),
            (0.7966664774136267, 0.2223810344533745),
            (0.9602898564975363, 0.1012285362903763),
        ] {
            let dx = node * h * 0.5;
            sum += weight * (f(mid - dx)? + f(mid + dx)?);
        }
    }
    Ok(0.5 * h * sum)
}

fn price_strip(e: Expiry<'_>, scale: f64, a: f64, b: f64) -> TestResult<f64> {
    let mut sum = 0.;
    if a < 1. {
        // x = u^4 resolves small put strikes.
        sum += gauss(a.sqrt().sqrt(), b.min(1.).sqrt().sqrt(), |u| {
            let x = u.powi(4);
            Ok(4. * e.european_price(Put, x * e.forward())? / (x * u))
        })?;
    }
    if b > 1. {
        // x = 1/u maps the full call wing to a finite interval.
        sum += gauss(b.recip(), a.max(1.).recip(), |u| {
            Ok(e.european_price(Call, e.forward() / u)?)
        })?;
    }
    Ok(2. * sum / scale / e.maturity())
}

const BANDS: [(f64, f64); 3] = [(0.72, 0.97), (1.025, 1.38), (0.89, 1.17)];

#[test]
fn european_price_strips_replicate_variance_across_contracts() -> TestResult {
    let margin = load_fixture("syn_futures_style_margin");
    let mut american = margin.clone();
    american.spec = ContractSpec::linear_futures(American, FuturesStyle);
    for chain in [
        load_fixture("ext_bimodal_event"),
        load_fixture("syn_american_discrete_div"),
        margin,
        american,
        load_fixture("syn_crypto_inverse_pure"),
    ] {
        let fit = unfold(&chain)?;
        for e in fit.surface.expiries() {
            let f = e.forward();
            let scale = if fit.surface.spec().is_inverse() {
                1.
            } else {
                e.prepaid_forward().unwrap_or(f)
            };
            let full = price_strip(e, scale, 0., f64::INFINITY)?;
            let actual = e.model_free_variance()?.variance;
            assert_abs_diff_eq!(actual, full, epsilon = 5e-10);
            for (a, b) in BANDS {
                let oracle = price_strip(e, scale, a, b)?;
                let value = e.model_free_variance_in(f * a..f * b)?;
                assert_abs_diff_eq!(value, oracle, epsilon = 1e-11);
            }
        }
    }
    Ok(())
}

// Integrate Q(x)/x² by parts. The boundary term is -Q(x)/x, and
// Q'(x) is Phi(-d2) for puts or -Phi(d2) for calls. In log strike,
// the remaining primitive follows from integral z phi(z) dz = -phi(z).
fn black_strip(a: f64, b: f64, s: f64) -> f64 {
    let cdf = |z: f64| 0.5 * libm::erfc(-z / SQRT_2);
    let boundary = |x: f64, sign: f64| {
        if x == 0. || x.is_infinite() {
            return 0.;
        }
        let d1 = -x.ln() / s + 0.5 * s;
        let z = sign * (d1 - s);
        let price = sign * (cdf(sign * d1) - x * cdf(z));
        let pdf = (-0.5 * z * z).exp() / TAU.sqrt();
        s * (z * cdf(z) + pdf) - price / x
    };
    boundary(b.min(1.), -1.) - boundary(a.min(1.), -1.) + boundary(b.max(1.), 1.)
        - boundary(a.max(1.), 1.)
}

#[test]
fn tight_black_scholes_quotes_recover_full_and_truncated_variance() -> TestResult {
    let t = 0.5_f64;
    let sigma = 0.25;
    let s = sigma * t.sqrt();
    let mut quotes = Vec::new();
    let tick = 0.0001;
    for k in (55..=195).map(f64::from) {
        let call = 100. * reference_call(k / 100., s * s);
        let put = call + k - 100.;
        quotes.push(Quote::call(k, call - tick, call + tick));
        quotes.push(Quote::put(k, put - tick, put + tick));
    }
    let chain = OptionChain::new(
        ContractSpec::linear_spot(European),
        tick,
        vec![ExpiryQuotes::new(t, quotes)],
    );
    let fit = unfold(&chain)?;
    let e = fit.surface.expiry(0).unwrap();
    let expected = 2. / t * black_strip(0., f64::INFINITY, s);
    assert_abs_diff_eq!(expected, sigma * sigma, epsilon = 1e-15);
    assert_abs_diff_eq!(e.model_free_variance()?.variance, expected, epsilon = 3e-6);
    for (a, b) in BANDS {
        let value = e.model_free_variance_in(a * e.forward()..b * e.forward())?;
        let exact = 2. / t * black_strip(a, b, s);
        assert_abs_diff_eq!(value, exact, epsilon = 1e-6);
    }
    Ok(())
}

#[test]
fn american_margin_fits_agree_across_tree_resolutions() -> TestResult {
    // Daily margining removes the discount-driven exercise premium, so
    // even the calibration can be repeated with a different pricing floor.
    let mut chain = load_fixture("syn_futures_style_margin");
    chain.spec = ContractSpec::linear_futures(American, FuturesStyle);
    let base = unfold(&chain)?;
    let mut config = FitConfig::default();
    config.american.min_tree_steps = 300;
    let refined = unfold_with(&chain, &config)?;
    for (a, b) in base.surface.expiries().zip(refined.surface.expiries()) {
        assert_abs_diff_eq!(
            a.model_free_variance()?.variance,
            b.model_free_variance()?.variance,
            epsilon = 1e-12
        );
    }
    Ok(())
}

#[test]
fn fitted_american_variance_is_independent_of_pricing_tree_and_round_trips() -> TestResult {
    let fit = unfold(&load_fixture("syn_american_discrete_div"))?;
    let restored = Surface::from_snapshot(fit.surface.to_snapshot())?;
    // Keep calibration fixed and change only the pricing floor.
    let mut wire = serde_json::to_value(fit.surface.to_snapshot())?;
    wire["default_min_tree_steps"] = json!(400);
    let repriced = restore(wire)?;
    for (i, e) in fit.surface.expiries().enumerate() {
        let listed = fit.surface.interpolate_expiry(e.maturity())?;
        let value = e.model_free_variance()?;
        assert!(
            value.breakdown.is_some(),
            "missing quoted span for expiry {i}"
        );
        assert_eq!(value, listed.model_free_variance()?);
        let band = 0.93 * e.forward()..1.1 * e.forward();
        let truncated = e.model_free_variance_in(band.clone())?;
        assert_eq!(truncated, listed.model_free_variance_in(band.clone())?);
        for surface in [&restored, &repriced] {
            let other = surface.expiry(i).unwrap();
            assert_eq!(value, other.model_free_variance()?);
            assert_eq!(truncated, other.model_free_variance_in(band.clone())?);
        }
    }
    Ok(())
}

#[test]
fn total_variance_increases_with_maturity_at_matching_forward_ratios() -> TestResult {
    let mut chain = load_fixture("syn_futures_style_margin");
    for row in &mut chain.expiries {
        row.delivery = Some("shared".into());
    }
    let fit = unfold(&chain)?;
    let mut previous = [0.; 4];
    for e in fit.surface.expiries() {
        let mut values = vec![e.model_free_variance()?.variance];
        for (a, b) in BANDS {
            values.push(e.model_free_variance_in(a * e.forward()..b * e.forward())?);
        }
        for (last, v) in previous.iter_mut().zip(values) {
            let total = e.maturity() * v;
            assert!(
                total >= *last,
                "T={}, total {total} fell from {last}",
                e.maturity()
            );
            *last = total;
        }
    }
    Ok(())
}

#[test]
fn rescaling_a_fixed_surface_preserves_normalized_strips() -> TestResult {
    let base = restore(triangle(1.))?;
    let e = base.expiry(0).unwrap();
    for f in [0.001, 1000.] {
        let scaled = restore(triangle(f))?;
        let other = scaled.expiry(0).unwrap();
        assert_eq!(e.model_free_variance()?, other.model_free_variance()?);
        for (a, b) in BANDS {
            assert_abs_diff_eq!(
                e.model_free_variance_in(a..b)?,
                other.model_free_variance_in(a * f..b * f)?,
                epsilon = 1e-14
            );
        }
    }
    Ok(())
}

#[test]
fn changing_price_units_preserves_quoted_and_tail_contributions() -> TestResult {
    let mut chain = spot_book(&[800], &[(400, 1.)], 0.);
    chain.spot_ref = Some(100.);
    chain
        .declared_dividends
        .push(DeclaredDividend::cash(0.5, 1.));
    let base = unfold(&chain)?;
    let reference = base.surface.expiry(0).unwrap().model_free_variance()?;
    for scale in [1000., 0.001] {
        let mut scaled = chain.clone();
        scaled.spot_ref = scaled.spot_ref.map(|x| x * scale);
        scaled.tick *= scale;
        for event in &mut scaled.declared_dividends {
            event.amount = event.amount.map(|x| x * scale);
        }
        for row in &mut scaled.expiries {
            for q in &mut row.quotes {
                q.strike *= scale;
                q.bid = q.bid.map(|x| x * scale);
                q.ask = q.ask.map(|x| x * scale);
                q.tick = q.tick.map(|x| x * scale);
            }
        }
        let fit = unfold(&scaled)?;
        let other = fit.surface.expiry(0).unwrap().model_free_variance()?;
        assert_abs_diff_eq!(reference.variance, other.variance, epsilon = 1e-11);
        let (a, b) = (reference.breakdown.unwrap(), other.breakdown.unwrap());
        assert_abs_diff_eq!(a.left_tail, b.left_tail, epsilon = 1e-11);
        assert_abs_diff_eq!(a.quoted, b.quoted, epsilon = 1e-11);
        assert_abs_diff_eq!(a.right_tail, b.right_tail, epsilon = 1e-11);
    }
    Ok(())
}
