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

//! Blended probabilities, statistics and option strips use the same component weights.

use std::ops::Bound::Excluded;

use approx::assert_abs_diff_eq;
use approx::assert_relative_eq;
use serde_json::json;
use tests_integration::load_fixture;
use tests_integration::snapshot::linear;
use tests_integration::snapshot::restore;
use tests_integration::snapshot::triangle_pair;
use unfold_core::ErrorKind::SolverFailure;
use unfold_core::ExpectationOptions;
use unfold_core::FitConfig;
use unfold_core::Moments;
use unfold_core::unfold_with;

#[test]
fn unequal_masses_preserve_the_variance_clock_weights() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    // A second mean-one triangle with peak at 0.9, plus a uniform wing on [0, 0.25].
    let late = &mut value["expiries"][1];
    late["breakpoints"] = json!([0.25, 0.4, 0.9, 1.7, 2.]);
    late["controls"] = json!([0.75, 0.7, 1. - (0.25 + 0.4 + 0.9) / 3., 0., 0., 0., 0.]);
    let put = 5e-7;
    late["left_tail_put"] = json!(put);
    let extra = 2. * put / 0.25;
    let surface = restore(&value)?;

    // Between the two peaks the slopes oppose each other. Balance them
    // halfway through the mass correction so only the normalized sum rises.
    let fall = 2. / (1.3 * 0.8);
    let w = 4. / (4. + fall / (1. + extra / 2.));
    let d = surface
        .interpolate_expiry(t * (1. + w))?
        .distribution()
        .normalized();
    let a = surface.expiry(0).unwrap().distribution().normalized();
    let b = surface.expiry(1).unwrap().distribution().normalized();
    let blend = |x, y| (1. - w) * x + w * y;
    let x = 0.8;
    let ma = a.moments()?;
    let mb = b.moments()?;
    let mean = blend(ma.mean, mb.mean);
    let variance = blend(ma.variance, mb.variance) + w * (1. - w) * (ma.mean - mb.mean).powi(2);
    // Translate each component's central moments to the common mean.
    let about_mean = |m: Moments| {
        let d = m.mean - mean;
        let v = m.variance;
        let third = m.skewness.unwrap() * v * v.sqrt();
        let fourth = (m.excess_kurtosis.unwrap() + 3.) * v * v;
        [
            third + 3. * d * v + d.powi(3),
            fourth + 4. * d * third + 6. * d * d * v + d.powi(4),
        ]
    };
    let [a3, a4] = about_mean(ma);
    let [b3, b4] = about_mean(mb);
    let skew = blend(a3, b3) / variance.powf(1.5);
    let excess = blend(a4, b4) / variance.powi(2) - 3.;
    let full = d.condition(..)?;
    for view in [d, full] {
        assert_abs_diff_eq!(view.cdf(x), blend(a.cdf(x), b.cdf(x)), epsilon = 1e-13);
        assert_abs_diff_eq!(
            view.prob_between(x, 1.2),
            blend(a.prob_between(x, 1.2), b.prob_between(x, 1.2)),
            epsilon = 1e-13
        );
        let moments = view.moments()?;
        assert_abs_diff_eq!(view.mean()?, mean, epsilon = 1e-13);
        assert_abs_diff_eq!(moments.mean, mean, epsilon = 1e-13);
        assert_abs_diff_eq!(moments.variance, variance, epsilon = 1e-13);
        assert_abs_diff_eq!(moments.skewness.unwrap(), skew, epsilon = 1e-13);
        assert_abs_diff_eq!(moments.excess_kurtosis.unwrap(), excess, epsilon = 1e-13);
        assert_eq!(view.mode()?, Some(1.));
    }
    let band = d.condition(0.6..1.2)?;
    let mass = blend(a.prob_between(0.6, 1.2), b.prob_between(0.6, 1.2));
    let p = blend(a.prob_between(0.6, x), b.prob_between(0.6, x)) / mass;
    // Both triangles are on their rising spans at x.
    let late_density = 2. * (x - 0.4) / (1.3 * 0.5 * (1. + extra));
    let density = blend(4. * (x - 0.5), late_density);
    assert_abs_diff_eq!(b.density(x), late_density, epsilon = 1e-13);
    assert_abs_diff_eq!(d.density(x), density, epsilon = 1e-13);
    for view in [b, d] {
        let full = view.condition(..)?;
        assert_eq!(view.density(x), full.density(x));
        assert_eq!(
            view.log_returns().density(x.ln()),
            full.log_returns().density(x.ln())
        );
        // The midpoint rule is exact on this linear span.
        assert_abs_diff_eq!(
            view.density(x) * 0.1,
            view.prob_between(x - 0.05, x + 0.05),
            epsilon = 1e-13
        );
    }
    assert_abs_diff_eq!(band.cdf(x), p, epsilon = 1e-13);
    assert_abs_diff_eq!(band.prob_above(x), 1. - p, epsilon = 1e-13);
    assert_abs_diff_eq!(band.density(x), density / mass, epsilon = 1e-13);
    assert_abs_diff_eq!(band.quantile(p).unwrap(), x, epsilon = 1e-13);
    assert_eq!(band.condition(0.91..=0.99)?.mode()?, Some(0.99));
    let mid = surface.interpolate_expiry(1.5 * t)?.distribution();
    assert_eq!(mid.normalized().condition(0.6..1.2)?.cdf(1.2), 1.);
    Ok(())
}

fn dyadic_triangle_pair() -> (serde_json::Value, f64) {
    let (mut value, t) = triangle_pair();
    for row in value["expiries"].as_array_mut().unwrap() {
        row["breakpoints"] = json!([0.25, 0.625, 1., 1.375, 1.75, 2.125]);
        row["controls"] = json!([0.75, 0.625, 0.375, 0., 0., 0., 0., 0.]);
    }
    value["expiries"][1]["maturity"] = json!(4. * t);
    (value, t)
}

#[test]
fn subnormal_components_preserve_exact_conditional_mass() -> unfold_core::Result<()> {
    let (mut value, t) = dyadic_triangle_pair();
    // The last eighth of each uniform wing has mass equal to the put.
    // Both half-weighted masses round down before the gap begins at 0.25.
    let put = f64::from_bits(f64::MIN_POSITIVE.to_bits() + 1);
    for row in value["expiries"].as_array_mut().unwrap() {
        row["left_tail_put"] = json!(put);
    }
    let surface = restore(&value)?;
    let tail = surface
        .interpolate_expiry(2.5 * t)?
        .distribution()
        .normalized()
        .condition(0.21875..=0.5)?;
    assert_eq!(tail.cdf(0.25), 1.);
    assert_eq!(tail.cdf(0.5), 1.);
    assert_abs_diff_eq!(tail.cdf(15. / 64.), 0.5, epsilon = 1e-14);
    Ok(())
}

#[test]
fn tiny_component_densities_add_before_rounding_to_price_units() -> unfold_core::Result<()> {
    let (mut value, t) = dyadic_triangle_pair();
    // Each half-weighted wing has density 16 times the smallest positive
    // float. Dividing by 48 too early rounds both contributions to zero.
    let tiny = f64::from_bits(1);
    for row in value["expiries"].as_array_mut().unwrap() {
        linear(row, 48., 1.);
        row["left_tail_put"] = json!(tiny);
    }
    let surface = restore(&value)?;
    let d = surface.interpolate_expiry(2.5 * t)?.distribution();
    assert_eq!(d.density(6.), tiny);
    assert_eq!(d.condition(..)?.density(6.), tiny);
    Ok(())
}

#[test]
fn conditioning_recovers_a_remote_exponential_tail_after_weighting() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    let late = &mut value["expiries"][1];
    let rate = 1e-20;
    late["right_tail_lambda"] = json!(rate);
    late["controls"][6] = json!(1e-9);
    let surface = restore(&value)?;
    let d = surface
        .interpolate_expiry(t * (1. + 1e-7))?
        .distribution()
        .normalized();
    // Only the late wing survives. Its mass is normal even though its
    // density is subnormal before weighting and rounds to zero afterwards.
    let low = 618. / rate;
    let x = low + 0.5 / rate;
    let late = surface.expiry(1).unwrap().distribution().normalized();
    assert!(late.density(x) > 0., "{late:?}");
    assert_eq!(d.density(x), 0.);
    // The log Jacobian makes this same contribution representable.
    // Only one exponential remains, so its hazard is the known rate.
    // Farther out, even the unweighted ratio density rounds to zero.
    let far = x + 25. / rate;
    assert_eq!(late.density(far), 0.);
    for z in [x, far] {
        let log_density = d.log_returns().density(z.ln());
        assert_relative_eq!(
            log_density,
            (z * rate) * d.prob_above(z),
            epsilon = 0.,
            max_relative = 2e-6
        );
        assert_eq!(log_density, d.condition(..)?.log_returns().density(z.ln()));
    }
    let tail = d.condition(low..)?;
    let decay = rate * (x - low);
    assert_relative_eq!(
        tail.density(x),
        rate * (-decay).exp(),
        epsilon = 0.,
        max_relative = 2e-6
    );
    for end in [f64::from_bits(low.to_bits() + 1), x] {
        let p = -(-rate * (end - low)).exp_m1();
        assert_relative_eq!(tail.cdf(end), p, epsilon = 0., max_relative = 1e-12);
        assert_relative_eq!(
            tail.prob_between(low, end),
            p,
            epsilon = 0.,
            max_relative = 1e-12
        );
    }
    assert_relative_eq!(
        tail.quantile(0.5).unwrap(),
        low + 2_f64.ln() / rate,
        epsilon = 0.,
        max_relative = 1e-14
    );
    Ok(())
}

#[test]
fn rounded_clock_excludes_a_singular_wing_and_an_unrepresentable_tail() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    let late = &mut value["expiries"][1];
    let alpha = 1.0001;
    late["left_tail_alpha"] = json!(alpha);
    late["left_tail_put"] = json!(1e-8);
    late["right_tail_lambda"] = json!(1e-320);
    late["controls"][6] = json!(1e-9);
    let surface = restore(&value)?;
    let first = surface.expiry(0).unwrap();
    let last = surface.expiry(1).unwrap();
    assert!(last.model_free_variance().is_err(), "{last:?}");
    assert_eq!(last.distribution().mode()?, None);

    // One step past the first maturity still rounds to its ATM variance.
    let mid = surface.interpolate_expiry(f64::from_bits(t.to_bits() + 1))?;
    let a = first.distribution().normalized();
    let b = mid.distribution().normalized();
    let tiny = f64::from_bits(1);
    assert_eq!(
        last.distribution().normalized().density(tiny),
        f64::INFINITY
    );
    // For a power wing the log density is its exponent times the CDF,
    // even when the corresponding ratio density has overflowed.
    let wing = last.distribution().log_returns();
    assert_relative_eq!(
        wing.density(tiny.ln()),
        (alpha - 1.) * wing.cdf(tiny.ln()),
        epsilon = 0.,
        max_relative = 1e-14
    );
    assert_eq!(b.density(tiny), a.density(tiny));
    for (expected, actual) in [(a, b), (a.condition(0.7..1.1)?, b.condition(0.7..1.1)?)] {
        assert_eq!(actual.cdf(0.8), expected.cdf(0.8));
        assert_eq!(actual.prob_between(0.8, 1.), expected.prob_between(0.8, 1.));
        assert_abs_diff_eq!(actual.mean()?, expected.mean()?, epsilon = 1e-14);
        let (m, n) = (actual.moments()?, expected.moments()?);
        assert_abs_diff_eq!(m.variance, n.variance, epsilon = 1e-14);
        assert_abs_diff_eq!(m.skewness.unwrap(), n.skewness.unwrap(), epsilon = 1e-14);
        assert_abs_diff_eq!(
            m.excess_kurtosis.unwrap(),
            n.excess_kurtosis.unwrap(),
            epsilon = 1e-14
        );
        assert_eq!(actual.quantile(0.75), expected.quantile(0.75));
        assert_eq!(actual.mode()?, expected.mode()?);
    }
    assert_abs_diff_eq!(
        mid.maturity() * mid.model_free_variance()?.variance,
        t * first.model_free_variance()?.variance,
        epsilon = 1e-13
    );
    Ok(())
}

#[test]
fn rounded_clock_excludes_a_singular_first_expiry() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    for row in value["expiries"].as_array_mut().unwrap() {
        row["left_tail_alpha"] = json!(1.0001);
    }
    value["expiries"][0]["left_tail_put"] = json!(1e-8);
    let surface = restore(&value)?;
    let tiny = f64::from_bits(1);
    let first = surface.expiry(0).unwrap().distribution().normalized();
    assert_eq!(first.density(tiny), f64::INFINITY);
    let d = surface
        .interpolate_expiry(f64::from_bits((2. * t).to_bits() - 1))?
        .distribution()
        .normalized();
    assert_eq!(d.density(tiny), 0.);
    assert_eq!(d.condition(..)?.mode()?, Some(1.));
    Ok(())
}

#[test]
fn full_conditioning_preserves_the_left_edge_of_a_density_gap() -> unfold_core::Result<()> {
    let (mut value, t) = dyadic_triangle_pair();
    // A triangle ends at 1.375. Only the later expiry resumes at 1.75.
    let late = &mut value["expiries"][1];
    late["controls"][7] = json!(1e-7);
    late["left_tail_put"] = json!(1.8e-8);
    let surface = restore(&value)?;
    for time in [2.6 * t, 2.8 * t] {
        let d = surface
            .interpolate_expiry(time)?
            .distribution()
            .normalized();
        let p = d.cdf(1.5);
        assert_eq!(d.quantile(p), Some(1.375), "{time}");
        assert_eq!(d.condition(..)?.quantile(p), Some(1.375), "{time}");
    }
    Ok(())
}

#[test]
fn shallow_power_quantiles_survive_ratio_underflow() -> unfold_core::Result<()> {
    let mut cfg = FitConfig::default();
    cfg.spline.left_tail_alpha = Some(1.5);
    let surface = unfold_with(&load_fixture("ext_crash_250iv"), &cfg)?.surface;
    let first = surface.expiry(0).unwrap();
    let next = surface.expiry(1).unwrap();
    let mid = surface.interpolate_expiry((first.maturity() + next.maturity()) / 2.)?;
    let a = first.distribution().normalized();
    let b = next.distribution().normalized();
    let blend = mid.distribution().normalized();
    // On the common power wing, F(x) = 2 x f(x). Anchor the log quantiles
    // with ratio densities evaluated well above underflow.
    let x = 1e-4_f64;
    let p = 1e-165_f64;
    let [early, late, mixed] = [a, b, blend].map(|d| 2. * x * d.density(x));
    assert!(
        early.min(late) < mixed && mixed < early.max(late),
        "{early} {mixed} {late}"
    );
    for (d, mass) in [(a, early), (blend, mixed), (a.condition(..x)?, 1.)] {
        let log = d.log_returns();
        let expected = x.ln() + 2. * (p / mass).ln();
        assert_eq!(d.quantile(p), None);
        let q = log.quantile(p).unwrap();
        assert_abs_diff_eq!(q, expected, epsilon = 1e-11);
        assert_relative_eq!(log.cdf(q), p, epsilon = 0., max_relative = 1e-12);
    }
    Ok(())
}

#[test]
fn blend_quantiles_survive_one_component_underflow() -> unfold_core::Result<()> {
    let (mut wire, t) = dyadic_triangle_pair();
    let k = 0.01_f64;
    let put = 1e-8;
    for row in wire["expiries"].as_array_mut().unwrap() {
        row["left_tail_alpha"] = json!(1. + k);
    }
    wire["expiries"][0]["left_tail_put"] = json!(put);
    let surface = restore(&wire)?;
    let first = surface.expiry(0).unwrap().distribution().normalized();
    let mid = surface.interpolate_expiry(2.5 * t)?;
    let price = mid.distribution();
    // Only the first triangle has a power wing. Halving its mass shifts
    // this log quantile from below -760 to above -700.
    let wing = (1. + k) * put / 0.25;
    let p = wing / (1. + wing) * (-760. * k).exp();
    assert_eq!(first.quantile(p), None);
    let log = price.log_returns().quantile(p).unwrap();
    let expected = 0.25_f64.ln() - 760. + 2_f64.ln() / k;
    assert_abs_diff_eq!(log, expected, epsilon = 1e-11);
    for (view, scale) in [(price.normalized(), 1.), (price, mid.forward())] {
        assert_relative_eq!(
            view.quantile(p).unwrap(),
            scale * log.exp(),
            epsilon = 0.,
            max_relative = 1e-12
        );
    }
    Ok(())
}

#[test]
fn increasing_log_wings_peak_only_at_a_closed_upper_endpoint() -> unfold_core::Result<()> {
    let (mut wire, t) = triangle_pair();
    for row in wire["expiries"].as_array_mut().unwrap() {
        row["left_tail_alpha"] = json!(1.5);
        row["left_tail_put"] = json!(1e-8);
    }
    let surface = restore(&wire)?;
    let first = surface.expiry(0).unwrap().distribution();
    let mid = surface.interpolate_expiry(1.5 * t)?.distribution();
    for log in [first.log_returns(), mid.log_returns()] {
        // Both bounds project to zero or to the same positive subnormal.
        for (lo, hi) in [(-800., -746.), (-745., -744.8)] {
            assert_eq!(log.condition(lo..=hi)?.mode()?, Some(hi));
            assert_eq!(log.condition(lo..hi)?.mode()?, None);
        }
    }
    Ok(())
}

#[test]
fn log_conditions_distinguish_a_wing_from_its_rounded_spline_join() -> unfold_core::Result<()> {
    let (mut wire, t) = triangle_pair();
    let join = 0.9_f64;
    let h = 1. - join;
    let put = 1e-8;
    for row in wire["expiries"].as_array_mut().unwrap() {
        // A symmetric triangle plus a uniform wing. Raising the first control
        // adds a falling triangle of height 6 put / h², above the wing limit.
        row["breakpoints"] = json!([join, 1., 1. + h, 1.2, 1.3]);
        row["controls"] = json!([h + put, 2. * h / 3., 0., 0., 0., 0., 0.]);
        row["left_tail_put"] = json!(put);
    }
    let surface = restore(&wire)?;
    let first = surface.expiry(0).unwrap().distribution();
    let mid = surface.interpolate_expiry(1.5 * t)?.distribution();
    let end = join.ln();
    let lo = libm::nextafter(end, f64::NEG_INFINITY);
    assert_eq!(lo.exp(), join);
    let wing = -2. * put / join * (lo - end).exp_m1();
    let spline = 0.5 + 3. * put / h;
    let expected = wing / (wing + spline);
    let breaks = [end];
    let options = ExpectationOptions::with_breaks(&breaks);
    for log in [first.log_returns(), mid.log_returns()] {
        assert_eq!(log.condition(lo..=end)?.mode()?, Some(end));
        assert_eq!(log.condition(lo..end)?.mode()?, None);
        let past_join = libm::nextafter(end, f64::INFINITY);
        assert_eq!(log.condition(lo..past_join)?.mode()?, Some(end));

        // Inside the rising spline, the bound itself determines attainment.
        let top = libm::nextafter(0.95_f64.ln(), f64::INFINITY);
        assert_eq!(log.condition(end..=top)?.mode()?, Some(top));
        assert_eq!(log.condition(end..top)?.mode()?, None);

        // Only the included lower bound can sample the wing before the jump.
        let band = log.condition(lo..0.)?;
        let digital = band.expectation_with(options, |y| {
            assert_ne!(y, end);
            f64::from(y < end)
        })?;
        assert_relative_eq!(digital.value, expected, epsilon = 0., max_relative = 1e-12);
        let open = log.condition((Excluded(lo), Excluded(0.)))?;
        let err = open
            .expectation_with(options, |_| unreachable!())
            .unwrap_err();
        assert_eq!(err.kind(), SolverFailure);
    }
    Ok(())
}

#[test]
fn falling_log_density_peaks_at_the_join_above_a_rounded_lower_bound() -> unfold_core::Result<()> {
    let (mut wire, t) = triangle_pair();
    let join = 0.9_f64;
    let h = 1. - join;
    // The spline falls from just above the wing to zero at 1. A second
    // triangle centered at 1 + b carries the remaining mass and mean.
    // At this height the density recheck rounds down, so the spline
    // must identify its own maximum independently of the wing.
    let height = 13.6;
    let alpha = 91.;
    let wing = join * (height - 1e-5) / (alpha - 1.);
    let put = join * wing / alpha;
    let rest = 1. - wing - height * h / 2.;
    let c0 = h + put;
    let c1 = c0 - h * (1. - wing) / 3.;
    let b = c1 / rest - 2. * h / 3.;
    let c2 = rest * (h + 2. * b) / 3.;
    for row in wire["expiries"].as_array_mut().unwrap() {
        row["breakpoints"] = json!([join, 1., 1. + b, 1. + 2. * b, 1. + 3. * b]);
        row["controls"] = json!([c0, c1, c2, 0., 0., 0., 0.]);
        row["left_tail_alpha"] = json!(alpha);
        row["left_tail_put"] = json!(put);
    }
    let surface = restore(&wire)?;
    let first = surface.expiry(0).unwrap().distribution();
    let mid = surface.interpolate_expiry(1.5 * t)?.distribution();
    let end = join.ln();
    let lo = libm::nextafter(end, f64::NEG_INFINITY);
    assert_eq!(lo.exp(), join);
    for log in [first.log_returns(), mid.log_returns()] {
        assert_eq!(log.condition(lo..0.)?.mode()?, Some(end));
        let open = log.condition((Excluded(lo), Excluded(0.)))?;
        assert_eq!(open.mode()?, Some(end));

        // Within the falling span the actual bound still owns the maximum.
        let inside = libm::nextafter(0.95_f64.ln(), f64::NEG_INFINITY);
        assert_eq!(log.condition(inside..0.)?.mode()?, Some(inside));
        assert_eq!(
            log.condition((Excluded(inside), Excluded(0.)))?.mode()?,
            None
        );
    }
    Ok(())
}

#[test]
fn negative_density_invalidates_fitted_and_blended_quantiles() -> unfold_core::Result<()> {
    let mut cfg = FitConfig {
        run_audit: false,
        ..FitConfig::default()
    };
    cfg.spline.solver_tol = 1.;
    cfg.spline.density_smooth = 0.;
    let surface = unfold_with(&load_fixture("ext_ultra_low_vol"), &cfg)?.surface;
    let a = surface.expiry(0).unwrap();
    let b = surface.expiry(1).unwrap();
    let mid = surface.interpolate_expiry((a.maturity() + b.maturity()) / 2.)?;
    let low = a.distribution().normalized().density(0.7);
    assert!(low < 0., "{low}");
    assert!(b.distribution().quantile(0.5).is_some(), "{b:?}");
    for d in [a.distribution(), mid.distribution()] {
        assert_eq!(d.quantile(0.5), None);
    }
    Ok(())
}

#[test]
fn exponential_quantiles_reject_unrepresentable_ratios() -> unfold_core::Result<()> {
    let (mut wire, t) = triangle_pair();
    let call = 1e-9;
    for row in wire["expiries"].as_array_mut().unwrap() {
        row["controls"][6] = json!(call);
    }
    let rate = 1e-308;
    wire["expiries"][1]["right_tail_lambda"] = json!(rate);
    let surface = restore(&wire)?;
    let d = surface
        .interpolate_expiry(1.5 * t)?
        .distribution()
        .normalized();
    // Retain a normal mass from the fast wing. The slower wing still has
    // about 1e-11 of the conditional probability beyond f64::MAX.
    let low = 1.75 + (4. * call / (8. * f64::MIN_POSITIVE)).ln() / 4.;
    let tail = d.condition(low..)?;
    // The slow component alone has no representable 90th percentile.
    let q = tail.quantile(0.9).unwrap();
    assert_abs_diff_eq!(tail.cdf(q), 0.9, epsilon = 1e-12);
    assert_eq!(tail.quantile(1. - 1e-13), None);

    // Keep more fast mass so the slow wing has a share near 1e-14.
    // Its ratio density rounds to zero even as its survival halves.
    let low = 1.75 + (4e-14_f64 / rate).ln() / 4.;
    let tail = d.condition(low..)?;
    let p = 1. - 5e-15;
    let q = tail.quantile(p).unwrap();
    assert_relative_eq!(
        tail.prob_above(q),
        1. - p,
        epsilon = 0.,
        max_relative = 2e-6
    );
    Ok(())
}
