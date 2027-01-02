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

use serde_json::Value;
use serde_json::json;
use tests_integration::assert_close;
use tests_integration::check_relative;
use tests_integration::load_fixture;
use tests_integration::snapshot::linear;
use tests_integration::snapshot::normalized_at;
use tests_integration::snapshot::restore;
use tests_integration::snapshot::rows;
use tests_integration::snapshot::triangle_pair;
use unfold_core::Distribution;
use unfold_core::ErrorKind::SolverFailure;
use unfold_core::ExpectationOptions;
use unfold_core::FitConfig;
use unfold_core::Moments;
use unfold_core::Result;
use unfold_core::Surface;
use unfold_core::unfold_with;

#[test]
fn unequal_masses_preserve_the_variance_clock_weights() -> Result<()> {
    let (mut value, t) = triangle_pair();
    // A second mean-one triangle with peak at 0.9, plus a uniform wing on [0, 0.25].
    let late = &mut rows(&mut value)[1];
    late["breakpoints"] = json!([0.25, 0.4, 0.9, 1.7, 2.]);
    late["controls"] = json!([0.75, 0.7, 1. - (0.25 + 0.4 + 0.9) / 3., 0., 0., 0., 0.]);
    let put = 5e-7;
    late["left_tail_put"] = json!(put);
    let extra = 2. * put / 0.25;
    let surface = restore(&value)?;

    // Balance opposing slopes halfway through the mass correction so only the normalized sum rises.
    let fall = 2. / (1.3 * 0.8);
    let w = 4. / (4. + fall / (1. + extra / 2.));
    let d = normalized_at(&surface, t * (1. + w))?;
    let [a, b] = [0, 1].map(|i| surface.expiry(i).unwrap().distribution().normalized());
    let blend = |x, y| (1. - w) * x + w * y;
    let mass = |lo, hi| blend(a.prob_between(lo, hi), b.prob_between(lo, hi));
    let x = 0.8;
    let (ma, mb) = (a.moments()?, b.moments()?);
    let mean = blend(ma.mean, mb.mean);
    let variance = blend(ma.variance, mb.variance) + w * (1. - w) * (ma.mean - mb.mean).powi(2);
    // Translate each component's central moments to the common mean.
    let about_mean = |m: Moments| {
        let (d, v) = (m.mean - mean, m.variance);
        let third = m.skewness.unwrap() * v * v.sqrt();
        let fourth = (m.excess_kurtosis.unwrap() + 3.) * v * v;
        [
            third + 3. * d * v + d.powi(3),
            fourth + 4. * d * third + 6. * d * d * v + d.powi(4),
        ]
    };
    let [[a3, a4], [b3, b4]] = [ma, mb].map(about_mean);
    let skew = blend(a3, b3) / variance.powf(1.5);
    let excess = blend(a4, b4) / variance.powi(2) - 3.;
    for view in [d, d.condition(..)?] {
        assert_close(view.cdf(x), blend(a.cdf(x), b.cdf(x)), 1e-13);
        assert_close(view.prob_between(x, 1.2), mass(x, 1.2), 1e-13);
        let moments = view.moments()?;
        assert_close(view.mean()?, mean, 1e-13);
        assert_close(moments.mean, mean, 1e-13);
        assert_close(moments.variance, variance, 1e-13);
        assert_close(moments.skewness.unwrap(), skew, 1e-13);
        assert_close(moments.excess_kurtosis.unwrap(), excess, 1e-13);
        assert_eq!(view.mode()?, Some(1.));
    }
    let band = d.condition(0.6..1.2)?;
    let band_mass = mass(0.6, 1.2);
    let p = mass(0.6, x) / band_mass;
    // Both triangles are on their rising spans at x.
    let late_density = 2. * (x - 0.4) / (1.3 * 0.5 * (1. + extra));
    let density = blend(4. * (x - 0.5), late_density);
    assert_close(b.density(x), late_density, 1e-13);
    assert_close(d.density(x), density, 1e-13);
    for view in [b, d] {
        let full = view.condition(..)?;
        assert_eq!(view.density(x), full.density(x));
        let log_density = view.log_returns().density(x.ln());
        assert_eq!(log_density, full.log_returns().density(x.ln()));
        // The midpoint rule is exact on this linear span.
        let area = view.prob_between(x - 0.05, x + 0.05);
        assert_close(view.density(x) * 0.1, area, 1e-13);
    }
    assert_close(band.cdf(x), p, 1e-13);
    assert_close(band.prob_above(x), 1. - p, 1e-13);
    assert_close(band.density(x), density / band_mass, 1e-13);
    assert_close(band.quantile(p).unwrap(), x, 1e-13);
    assert_eq!(band.condition(0.91..=0.99)?.mode()?, Some(0.99));
    let mid = normalized_at(&surface, 1.5 * t)?;
    assert_eq!(mid.condition(0.6..1.2)?.cdf(1.2), 1.);
    Ok(())
}

fn dyadic_triangle_pair() -> (Value, f64) {
    let (mut value, t) = triangle_pair();
    for row in rows(&mut value) {
        row["breakpoints"] = json!([0.25, 0.625, 1., 1.375, 1.75, 2.125]);
        row["controls"] = json!([0.75, 0.625, 0.375, 0., 0., 0., 0., 0.]);
    }
    rows(&mut value)[1]["maturity"] = json!(4. * t);
    (value, t)
}

#[test]
fn subnormal_components_preserve_exact_conditional_mass() -> Result<()> {
    let (mut value, t) = dyadic_triangle_pair();
    // Each last eighth weighs one put. Both half-weights round down before the gap at 0.25.
    let put = f64::from_bits(f64::MIN_POSITIVE.to_bits() + 1);
    for row in rows(&mut value) {
        row["left_tail_put"] = json!(put);
    }
    let surface = restore(&value)?;
    let tail = normalized_at(&surface, 2.5 * t)?.condition(0.21875..=0.5)?;
    assert_eq!(tail.cdf(0.25), 1.);
    assert_eq!(tail.cdf(0.5), 1.);
    assert_close(tail.cdf(15. / 64.), 0.5, 1e-14);
    Ok(())
}

#[test]
fn tiny_component_densities_add_before_rounding_to_price_units() -> Result<()> {
    let (mut value, t) = dyadic_triangle_pair();
    // Dividing each half-weighted density (16 × tiny) by 48 too early rounds both to zero.
    let tiny = f64::from_bits(1);
    for row in rows(&mut value) {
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
fn conditioning_recovers_a_remote_exponential_tail_after_weighting() -> Result<()> {
    let (mut value, t) = triangle_pair();
    let late = &mut rows(&mut value)[1];
    let rate = 1e-20;
    late["right_tail_lambda"] = json!(rate);
    late["controls"][6] = json!(1e-9);
    let surface = restore(&value)?;
    let d = normalized_at(&surface, t * (1. + 1e-7))?;
    // The late wing has normal mass but weighting rounds its subnormal density to zero.
    let low = 618. / rate;
    let x = low + 0.5 / rate;
    let late = surface.expiry(1).unwrap().distribution().normalized();
    assert!(late.density(x) > 0., "{late:?}");
    assert_eq!(d.density(x), 0.);
    // The log Jacobian recovers the known exponential even where ratio density rounds to zero.
    let far = x + 25. / rate;
    assert_eq!(late.density(far), 0.);
    for z in [x, far] {
        let log_density = d.log_returns().density(z.ln());
        check_relative(log_density, (z * rate) * d.prob_above(z), 2e-6);
        assert_eq!(log_density, d.condition(..)?.log_returns().density(z.ln()));
    }
    let tail = d.condition(low..)?;
    let decay = rate * (x - low);
    check_relative(tail.density(x), rate * (-decay).exp(), 2e-6);
    for end in [f64::from_bits(low.to_bits() + 1), x] {
        let p = -(-rate * (end - low)).exp_m1();
        check_relative(tail.cdf(end), p, 1e-12);
        check_relative(tail.prob_between(low, end), p, 1e-12);
    }
    check_relative(tail.quantile(0.5).unwrap(), low + 2_f64.ln() / rate, 1e-14);
    Ok(())
}

#[test]
fn rounded_clock_excludes_a_singular_wing_and_an_unrepresentable_tail() -> Result<()> {
    let (mut value, t) = triangle_pair();
    let late = &mut rows(&mut value)[1];
    let alpha = 1.0001;
    late["left_tail_alpha"] = json!(alpha);
    late["left_tail_put"] = json!(1e-8);
    late["right_tail_lambda"] = json!(1e-320);
    late["controls"][6] = json!(1e-9);
    let surface = restore(&value)?;
    let [first, last] = [0, 1].map(|i| surface.expiry(i).unwrap());
    assert!(last.model_free_variance().is_err(), "{last:?}");
    assert_eq!(last.distribution().mode()?, None);

    // One step past the first maturity still rounds to its ATM variance.
    let mid = surface.interpolate_expiry(f64::from_bits(t.to_bits() + 1))?;
    let a = first.distribution().normalized();
    let b = mid.distribution().normalized();
    let tiny = f64::from_bits(1);
    let last_density = last.distribution().normalized().density(tiny);
    assert_eq!(last_density, f64::INFINITY);
    // Log density is the power exponent times CDF, even when ratio density overflows.
    let wing = last.distribution().log_returns();
    let y = tiny.ln();
    check_relative(wing.density(y), (alpha - 1.) * wing.cdf(y), 1e-14);
    assert_eq!(b.density(tiny), a.density(tiny));
    for (expected, actual) in [(a, b), (a.condition(0.7..1.1)?, b.condition(0.7..1.1)?)] {
        assert_eq!(actual.cdf(0.8), expected.cdf(0.8));
        assert_eq!(actual.prob_between(0.8, 1.), expected.prob_between(0.8, 1.));
        assert_close(actual.mean()?, expected.mean()?, 1e-14);
        let (m, n) = (actual.moments()?, expected.moments()?);
        assert_close(m.variance, n.variance, 1e-14);
        assert_close(m.skewness.unwrap(), n.skewness.unwrap(), 1e-14);
        let kurtosis = n.excess_kurtosis.unwrap();
        assert_close(m.excess_kurtosis.unwrap(), kurtosis, 1e-14);
        assert_eq!(actual.quantile(0.75), expected.quantile(0.75));
        assert_eq!(actual.mode()?, expected.mode()?);
    }
    let total = mid.maturity() * mid.model_free_variance()?.variance;
    assert_close(total, t * first.model_free_variance()?.variance, 1e-13);
    Ok(())
}

#[test]
fn rounded_clock_excludes_a_singular_first_expiry() -> Result<()> {
    let (mut value, t) = triangle_pair();
    for row in rows(&mut value) {
        row["left_tail_alpha"] = json!(1.0001);
    }
    rows(&mut value)[0]["left_tail_put"] = json!(1e-8);
    let surface = restore(&value)?;
    let tiny = f64::from_bits(1);
    let first = surface.expiry(0).unwrap().distribution().normalized();
    assert_eq!(first.density(tiny), f64::INFINITY);
    let d = normalized_at(&surface, f64::from_bits((2. * t).to_bits() - 1))?;
    assert_eq!(d.density(tiny), 0.);
    assert_eq!(d.condition(..)?.mode()?, Some(1.));
    Ok(())
}

#[test]
fn full_conditioning_preserves_the_left_edge_of_a_density_gap() -> Result<()> {
    let (mut value, t) = dyadic_triangle_pair();
    // A triangle ends at 1.375. Only the later expiry resumes at 1.75.
    let late = &mut rows(&mut value)[1];
    late["controls"][7] = json!(1e-7);
    late["left_tail_put"] = json!(1.8e-8);
    let surface = restore(&value)?;
    for time in [2.6 * t, 2.8 * t] {
        let d = normalized_at(&surface, time)?;
        let p = d.cdf(1.5);
        assert_eq!(d.quantile(p), Some(1.375), "{time}");
        assert_eq!(d.condition(..)?.quantile(p), Some(1.375), "{time}");
    }
    Ok(())
}

#[test]
fn shallow_power_quantiles_survive_ratio_underflow() -> Result<()> {
    let mut cfg = FitConfig::default();
    cfg.spline.left_tail_alpha = Some(1.5);
    let surface = unfold_with(&load_fixture("ext_crash_250iv"), &cfg)?.surface;
    let [first, next] = [0, 1].map(|i| surface.expiry(i).unwrap());
    let blend = normalized_at(&surface, (first.maturity() + next.maturity()) / 2.)?;
    let [a, b] = [first, next].map(|e| e.distribution().normalized());
    // On the common wing F(x) = 2 x f(x). Anchor quantiles with densities above underflow.
    let (x, p) = (1e-4_f64, 1e-165_f64);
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
        assert_close(q, expected, 1e-11);
        check_relative(log.cdf(q), p, 1e-12);
    }
    Ok(())
}

#[test]
fn blend_quantiles_survive_one_component_underflow() -> Result<()> {
    let (mut wire, t) = dyadic_triangle_pair();
    let (k, put) = (0.01_f64, 1e-8);
    for row in rows(&mut wire) {
        row["left_tail_alpha"] = json!(1. + k);
    }
    rows(&mut wire)[0]["left_tail_put"] = json!(put);
    let surface = restore(&wire)?;
    let first = surface.expiry(0).unwrap().distribution().normalized();
    let mid = surface.interpolate_expiry(2.5 * t)?;
    let price = mid.distribution();
    // Halving the first triangle's power-wing mass shifts this log quantile above -700.
    let wing = (1. + k) * put / 0.25;
    let p = wing / (1. + wing) * (-760. * k).exp();
    assert_eq!(first.quantile(p), None);
    let log = price.log_returns().quantile(p).unwrap();
    let expected = 0.25_f64.ln() - 760. + 2_f64.ln() / k;
    assert_close(log, expected, 1e-11);
    for (view, scale) in [(price.normalized(), 1.), (price, mid.forward())] {
        check_relative(view.quantile(p).unwrap(), scale * log.exp(), 1e-12);
    }
    Ok(())
}

fn listed_and_mid_logs(surface: &Surface, t: f64) -> Result<[Distribution<'_>; 2]> {
    let first = surface.expiry(0).unwrap().distribution();
    let mid = surface.interpolate_expiry(1.5 * t)?.distribution();
    Ok([first.log_returns(), mid.log_returns()])
}

fn rounded_join(join: f64) -> (f64, f64) {
    let end = join.ln();
    let lo = libm::nextafter(end, f64::NEG_INFINITY);
    assert_eq!(lo.exp(), join);
    (lo, end)
}

#[test]
fn increasing_log_wings_peak_only_at_a_closed_upper_endpoint() -> Result<()> {
    let (mut wire, t) = triangle_pair();
    for row in rows(&mut wire) {
        row["left_tail_alpha"] = json!(1.5);
        row["left_tail_put"] = json!(1e-8);
    }
    let surface = restore(&wire)?;
    for log in listed_and_mid_logs(&surface, t)? {
        // Both bounds project to zero or to the same positive subnormal.
        for (lo, hi) in [(-800., -746.), (-745., -744.8)] {
            assert_eq!(log.condition(lo..=hi)?.mode()?, Some(hi));
            assert_eq!(log.condition(lo..hi)?.mode()?, None);
        }
    }
    Ok(())
}

#[test]
fn log_conditions_distinguish_a_wing_from_its_rounded_spline_join() -> Result<()> {
    let (mut wire, t) = triangle_pair();
    let join = 0.9_f64;
    let h = 1. - join;
    let put = 1e-8;
    for row in rows(&mut wire) {
        // Raising the first control adds a falling peak of height 6 put / h² above the wing.
        row["breakpoints"] = json!([join, 1., 1. + h, 1.2, 1.3]);
        row["controls"] = json!([h + put, 2. * h / 3., 0., 0., 0., 0., 0.]);
        row["left_tail_put"] = json!(put);
    }
    let surface = restore(&wire)?;
    let (lo, end) = rounded_join(join);
    let wing = -2. * put / join * (lo - end).exp_m1();
    let spline = 0.5 + 3. * put / h;
    let expected = wing / (wing + spline);
    let breaks = [end];
    let options = ExpectationOptions::with_breaks(&breaks);
    for log in listed_and_mid_logs(&surface, t)? {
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
        check_relative(digital.value, expected, 1e-12);
        let open = log.condition((Excluded(lo), Excluded(0.)))?;
        let result = open.expectation_with(options, |_| unreachable!());
        assert_eq!(result.unwrap_err().kind(), SolverFailure);
    }
    Ok(())
}

#[test]
fn falling_log_density_peaks_at_the_join_above_a_rounded_lower_bound() -> Result<()> {
    let (mut wire, t) = triangle_pair();
    let join = 0.9_f64;
    let h = 1. - join;
    // The spline falls to zero at 1. A triangle at 1 + b carries the remaining mass and mean.
    // The density recheck rounds down, so the spline must find its own peak above the wing.
    let (height, alpha) = (13.6, 91.);
    let wing = join * (height - 1e-5) / (alpha - 1.);
    let put = join * wing / alpha;
    let rest = 1. - wing - height * h / 2.;
    let c0 = h + put;
    let c1 = c0 - h * (1. - wing) / 3.;
    let b = c1 / rest - 2. * h / 3.;
    let c2 = rest * (h + 2. * b) / 3.;
    for row in rows(&mut wire) {
        row["breakpoints"] = json!([join, 1., 1. + b, 1. + 2. * b, 1. + 3. * b]);
        row["controls"] = json!([c0, c1, c2, 0., 0., 0., 0.]);
        row["left_tail_alpha"] = json!(alpha);
        row["left_tail_put"] = json!(put);
    }
    let surface = restore(&wire)?;
    let (lo, end) = rounded_join(join);
    for log in listed_and_mid_logs(&surface, t)? {
        assert_eq!(log.condition(lo..0.)?.mode()?, Some(end));
        let open = log.condition((Excluded(lo), Excluded(0.)))?;
        assert_eq!(open.mode()?, Some(end));

        // Within the falling span the actual bound still owns the maximum.
        let inside = libm::nextafter(0.95_f64.ln(), f64::NEG_INFINITY);
        assert_eq!(log.condition(inside..0.)?.mode()?, Some(inside));
        let excluded = log.condition((Excluded(inside), Excluded(0.)))?;
        assert_eq!(excluded.mode()?, None);
    }
    Ok(())
}

#[test]
fn negative_density_invalidates_fitted_and_blended_quantiles() -> Result<()> {
    let mut cfg = FitConfig {
        run_audit: false,
        ..FitConfig::default()
    };
    cfg.spline.solver_tol = 1.;
    cfg.spline.density_smooth = 0.;
    let surface = unfold_with(&load_fixture("ext_ultra_low_vol"), &cfg)?.surface;
    let [a, b] = [0, 1].map(|i| surface.expiry(i).unwrap());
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
fn exponential_quantiles_reject_unrepresentable_ratios() -> Result<()> {
    let (mut wire, t) = triangle_pair();
    let call = 1e-9;
    for row in rows(&mut wire) {
        row["controls"][6] = json!(call);
    }
    let rate = 1e-308;
    rows(&mut wire)[1]["right_tail_lambda"] = json!(rate);
    let surface = restore(&wire)?;
    let d = normalized_at(&surface, 1.5 * t)?;
    // Keep normal fast mass as the slow wing puts about 1e-11 conditional mass beyond f64::MAX.
    let low = 1.75 + (4. * call / (8. * f64::MIN_POSITIVE)).ln() / 4.;
    let tail = d.condition(low..)?;
    // The slow component alone has no representable 90th percentile.
    let q = tail.quantile(0.9).unwrap();
    assert_close(tail.cdf(q), 0.9, 1e-12);
    assert_eq!(tail.quantile(1. - 1e-13), None);

    // At a slow-wing share near 1e-14 its density rounds to zero even as survival halves.
    let low = 1.75 + (4e-14_f64 / rate).ln() / 4.;
    let tail = d.condition(low..)?;
    let p = 1. - 5e-15;
    let q = tail.quantile(p).unwrap();
    check_relative(tail.prob_above(q), 1. - p, 2e-6);
    Ok(())
}
