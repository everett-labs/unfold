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

//! Conditional probabilities and distribution summaries.

use std::ops::Bound::Excluded;
use std::ops::Bound::Included;
use std::ops::Bound::Unbounded;

use approx::assert_abs_diff_eq;
use serde::Deserialize;
use unfold_core::Distribution;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::Result;
use unfold_core::Surface;
use unfold_core::unfold;
use unfold_core::unfold_with;

#[derive(Deserialize)]
struct Fixture {
    input: OptionChain,
}

const RATE: f64 = 32.;

fn event() -> Result<Surface> {
    event_with_rate(RATE)
}

fn event_with_rate(rate: f64) -> Result<Surface> {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../fixtures/ext_bimodal_event.json")).unwrap();
    let mut cfg = FitConfig::default();
    cfg.spline.right_tail_lambda = Some(rate);
    Ok(unfold_with(&fixture.input, &cfg)?.surface)
}

#[test]
fn narrow_interval_and_remote_tail() -> Result<()> {
    let surface = event()?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    let hi = 1. + 1e-8;
    let mid = (1. + hi) / 2.;
    let narrow = d.condition((Excluded(1.), Included(hi)))?;
    assert_abs_diff_eq!(narrow.quantile(0.5).unwrap(), mid, epsilon = 1e-15);
    let area = d.density(mid) * (hi - 1.);
    assert_abs_diff_eq!(d.prob_between(1., hi) / area, 1., epsilon = 1e-12);
    assert_abs_diff_eq!(
        narrow.moments()?.variance / (hi - 1.).powi(2),
        1. / 12.,
        epsilon = 1e-8
    );
    let ulp = d.condition(1.0..=1. + f64::EPSILON)?.moments()?;
    assert_abs_diff_eq!(
        ulp.variance / f64::EPSILON.powi(2),
        1. / 12.,
        epsilon = 1e-13
    );
    assert_abs_diff_eq!(ulp.skewness.unwrap(), 0., epsilon = 1e-13);

    assert!(d.prob_above(3.) < 1e-18);
    let tail = d.condition((Excluded(3.), Unbounded))?;
    let median = 3. + 2_f64.ln() / RATE;
    assert_abs_diff_eq!(tail.quantile(0.5).unwrap(), median, epsilon = 1e-12);
    assert_abs_diff_eq!(tail.prob_above(median), 0.5, epsilon = 1e-12);
    let blend = surface
        .interpolate_expiry(0.04)?
        .distribution()
        .normalized();
    for view in [d, blend] {
        let low = 3. + (view.prob_above(3.).ln() - 1e-307_f64.ln()) / RATE;
        let remote = view.condition(low..)?;
        assert_abs_diff_eq!(remote.mean()?, low + 1. / RATE, epsilon = 1e-12);
        // The displacement is smaller than one ULP at this lower bound.
        assert_eq!(remote.quantile(1e-18), Some(low));
    }
    let far = 3. + (d.prob_above(3.).ln() - 1e-310_f64.ln()) / RATE;
    assert!(d.prob_above(far).is_subnormal());
    assert!(d.condition(far..).is_err());

    let exponent = (d.density(0.1) / d.density(0.05)).log2() + 1.;
    let high = 0.05 * (1e-307 / d.cdf(0.05)).powf(1. / exponent);
    for high in [0.05, high] {
        let left = d.condition(..=high)?;
        assert_abs_diff_eq!(
            left.mean()? / high,
            exponent / (exponent + 1.),
            epsilon = 1e-12
        );
    }
    Ok(())
}

#[test]
fn exponential_tail_moments_ignore_a_remote_upper_bound() -> Result<()> {
    let surface = event()?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    for tail in [d.condition(3.0..)?, d.condition(3.0..1e100)?] {
        let m = tail.moments()?;
        assert_abs_diff_eq!(m.mean, 3. + 1. / RATE, epsilon = 1e-12);
        assert_abs_diff_eq!(m.variance, 1. / RATE.powi(2), epsilon = 1e-15);
        assert_abs_diff_eq!(m.skewness.unwrap(), 2., epsilon = 1e-12);
        assert_abs_diff_eq!(m.excess_kurtosis.unwrap(), 6., epsilon = 1e-12);
    }
    Ok(())
}

#[test]
fn endpoint_membership_uses_the_active_coordinate() -> Result<()> {
    let surface = event()?;
    let e = surface.expiry(0).unwrap();
    let price = e.distribution();
    let d = price.normalized();
    for (source, x) in [(price, e.forward()), (d, 1.)] {
        let open = source.condition((Excluded(x), Unbounded))?;
        let closed = source.condition(..=x)?;
        assert_eq!(open.density(x), 0.);
        assert!(closed.density(x) > 0.);
        // Both neighbors exponentiate to 1.
        assert!(open.log_returns().density(1e-17) > 0.);
        assert_eq!(closed.log_returns().density(1e-17), 0.);
        assert!(source.condition(..x)?.log_returns().density(-1e-17) > 0.);
        assert_eq!(source.condition(x..)?.log_returns().density(-1e-17), 0.);
    }
    let tail = d.condition(3.0..)?.log_returns();
    let z = 3.0_f64.ln();
    assert!(tail.condition(z..z).is_err());
    assert!(tail.condition(..z).is_err());
    tail.condition(z..3.01_f64.ln())?;

    let log = 3.06_f64.ln();
    assert!(d.condition(..=3.06)?.log_returns().density(log) > 0.);
    let chained = d.condition(..3.06)?.condition(1.0..=3.06)?;
    assert_eq!(chained.log_returns().density(log), 0.);
    assert!(chained.condition(..1.).is_err());
    Ok(())
}

#[test]
fn restrictions_follow_the_original_forward() -> Result<()> {
    let surface = event()?;
    let e = surface.expiry(0).unwrap();
    let f = e.forward();
    let price = e.distribution().condition(3. * f..)?;
    let x = 3. + 4_f64.ln() / RATE;
    for (view, expected) in [
        (price, f * x),
        (price.normalized(), x),
        (price.log_returns(), x.ln()),
    ] {
        assert_abs_diff_eq!(view.quantile(0.75).unwrap(), expected, epsilon = 1e-10);
        assert_abs_diff_eq!(view.cdf(expected), 0.75, epsilon = 1e-12);
    }
    let d = e.distribution().normalized();
    let (_, high) = e.quoted_strike_range().unwrap();
    let above = d.condition(1.0..)?;
    let expected = d.prob_between(1., high / f) / d.prob_above(1.);
    assert_abs_diff_eq!(above.prob_between(0., high / f), expected, epsilon = 1e-12);
    assert_abs_diff_eq!(
        above.log_returns().quoted_mass().unwrap(),
        expected,
        epsilon = 1e-12
    );
    Ok(())
}

#[test]
fn invalid_bounds_are_rejected() -> Result<()> {
    let surface = event()?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    for (a, b) in [
        (f64::NAN, 1.),
        (1., f64::NAN),
        (1.1, 1.),
        (1., 1.),
        (-1., 0.),
        (f64::NEG_INFINITY, 1.),
        (1., f64::INFINITY),
    ] {
        assert!(d.condition(a..b).is_err());
    }
    Ok(())
}

#[test]
fn only_attained_wing_peaks_are_modes() -> Result<()> {
    let surface = event()?;
    let e = surface.expiry(0).unwrap();
    let price = e.distribution();
    let d = price.normalized();
    for (closed, open, x) in [
        (
            d.condition(3.0..)?,
            d.condition((Excluded(3.), Unbounded))?,
            3.,
        ),
        (d.condition(..=0.05)?, d.condition(..0.05)?, 0.05),
    ] {
        assert_eq!(closed.mode()?, Some(x));
        assert!(closed.density(x) > 0.);
        assert_eq!(open.density(x), 0.);
        assert_eq!(open.mode()?, None);
        let chained = open
            .log_returns()
            .condition((Included(x.ln().min(0.) - 1.), Unbounded))?
            .normalized();
        assert_eq!(chained.density(x), 0.);
        assert_eq!(chained.mode()?, None);
    }
    let tail = d.condition(3.06..)?;
    let priced = price.condition(3.06 * e.forward()..)?;
    for view in [tail.log_returns(), priced, priced.normalized()] {
        let m = view.mode()?.unwrap();
        assert!(view.density(m) > 0.);
        assert_eq!(view.cdf(m), 0.);
    }
    let open = tail
        .log_returns()
        .condition((Excluded(3.06f64.ln()), Unbounded))?;
    assert_eq!(open.normalized().condition(3.06..)?.mode()?, None);
    Ok(())
}

#[test]
fn conditioned_moments_follow_the_original_forward() -> Result<()> {
    let surface = event()?;
    let e = surface.expiry(0).unwrap();
    let f = e.forward();
    let price = e.distribution().condition(0.8 * f..1.1 * f)?;
    let log = e
        .distribution()
        .normalized()
        .condition(0.8..)?
        .log_returns()
        .condition(..1.1f64.ln())?;
    let a = price.moments()?;
    let b = log.normalized().moments()?;
    assert_abs_diff_eq!(a.mean / f, b.mean, epsilon = 1e-12);
    assert_abs_diff_eq!(a.variance / f.powi(2), b.variance, epsilon = 1e-12);
    assert_abs_diff_eq!(a.skewness.unwrap(), b.skewness.unwrap(), epsilon = 1e-11);
    assert_abs_diff_eq!(
        a.excess_kurtosis.unwrap(),
        b.excess_kurtosis.unwrap(),
        epsilon = 1e-11
    );
    let x = price.normalized();
    for p in [0.03, 0.5, 0.94] {
        let q = price.quantile(p).unwrap() / f;
        assert_abs_diff_eq!(q, x.quantile(p).unwrap(), epsilon = 1e-12);
        assert_abs_diff_eq!(q.ln(), log.quantile(p).unwrap(), epsilon = 1e-12);
    }
    Ok(())
}

#[test]
fn batch_queries_preserve_order_and_invalid_inputs() -> Result<()> {
    let surface = event()?;
    let e = surface.expiry(0).unwrap();
    let d = e.distribution();
    let f = e.forward();
    let price = d.condition(0.8 * f..1.1 * f)?;
    let values = [0.9, -1., f64::NAN, 0.2, 0.9, 1., 1.1, f];
    for view in [price, price.normalized(), price.log_returns(), d] {
        assert!(view.densities(&[]).is_empty());
        assert!(view.cdfs(&[]).is_empty());
        assert!(view.probs_above(&[]).is_empty());
        assert!(view.quantiles(&[]).is_empty());
        for (batch, expected) in [
            (view.densities(&values), values.map(|v| view.density(v))),
            (view.cdfs(&values), values.map(|v| view.cdf(v))),
            (
                view.probs_above(&values),
                values.map(|v| view.prob_above(v)),
            ),
        ] {
            assert_eq!(batch.len(), expected.len());
            for (actual, scalar) in batch.into_iter().zip(expected) {
                assert!(actual == scalar || (actual.is_nan() && scalar.is_nan()));
            }
        }
        assert_eq!(view.quantiles(&values), values.map(|p| view.quantile(p)));
    }
    Ok(())
}

// Midpoint integration in log price gives independent coverage of both
// wings without dropping the region close to zero on a uniform price grid.
fn density_grid(
    view: Distribution<'_>,
    mean: f64,
    scale: Option<f64>,
    lo: f64,
    hi: f64,
) -> ([f64; 5], f64) {
    let count = 400_000;
    let step = (hi - lo) / f64::from(count);
    let mut sums = [0.; 5];
    let mut peak = 0_f64;
    for i in 0..count {
        let t = lo + (f64::from(i) + 0.5) * step;
        let (x, jac) = scale.map_or((t, 1.), |s| {
            let x = s * t.exp();
            (x, x)
        });
        let density = view.density(x);
        peak = peak.max(density);
        let mut term = density * jac * step;
        for sum in &mut sums {
            *sum += term;
            term *= x - mean;
        }
    }
    (sums, peak)
}

#[test]
fn moments_match_density_quadrature() -> Result<()> {
    let input =
        serde_json::from_str::<Fixture>(include_str!("../../fixtures/ext_crash_250iv.json"))
            .unwrap()
            .input;
    let fit = unfold(&input)?;
    let e = fit.surface.expiries().next_back().unwrap();
    let d = e.distribution();
    let f = e.forward();
    for (dist, lo, hi) in [
        (d, -24., 4.),
        (
            d.condition(0.02 * f..0.025 * f)?,
            0.02f64.ln(),
            0.025f64.ln(),
        ),
        (d.condition(0.12 * f..4. * f)?, 0.12f64.ln(), 4f64.ln()),
        (d.condition(5. * f..)?, 5f64.ln(), 4.),
    ] {
        for (view, scale) in [
            (dist, Some(f)),
            (dist.normalized(), Some(1.)),
            (dist.log_returns(), None),
        ] {
            let m = view.moments()?;
            let (sums, _) = density_grid(view, m.mean, scale, lo, hi);
            let v = sums[2] / sums[0];
            assert_abs_diff_eq!(view.mean()?, m.mean, epsilon = 1e-12);
            assert!((sums[1] / sums[0]).abs() < 1e-6 * v.sqrt());
            assert_abs_diff_eq!(m.variance / v, 1., epsilon = 1e-6);
            assert_abs_diff_eq!(
                m.skewness.unwrap(),
                sums[3] / sums[0] / v.powf(1.5),
                epsilon = 1e-5
            );
            assert_abs_diff_eq!(
                m.excess_kurtosis.unwrap(),
                sums[4] / sums[0] / v.powi(2) - 3.,
                epsilon = 1e-5
            );
        }
    }
    Ok(())
}

#[test]
fn log_density_can_peak_inside_the_exponential_wing() -> Result<()> {
    let surface = event_with_rate(0.1)?;
    let tail = surface
        .expiry(0)
        .unwrap()
        .distribution()
        .normalized()
        .condition(3.0..)?;
    assert_eq!(tail.mode()?, Some(3.));
    assert_abs_diff_eq!(
        tail.log_returns().mode()?.unwrap(),
        10f64.ln(),
        epsilon = 1e-12
    );
    let blend = surface
        .interpolate_expiry(0.04)?
        .distribution()
        .normalized();
    assert_eq!(blend.condition((Excluded(3.), Unbounded))?.mode()?, None);
    assert_abs_diff_eq!(
        blend.condition(3.0..)?.log_returns().mode()?.unwrap(),
        10f64.ln(),
        epsilon = 1e-12
    );
    Ok(())
}

#[test]
fn interpolated_smile_and_distribution_share_the_same_blend() -> Result<()> {
    use unfold_core::OptionKind::Call;
    let surface = event()?;
    let lo = surface.expiry(0).unwrap();
    let hi = surface.expiry(1).unwrap();
    let mid = surface.interpolate_expiry((lo.maturity() + hi.maturity()) / 2.)?;
    let f = mid.forward();
    let d = mid.distribution();
    let n = d.normalized();
    assert_eq!(d.quoted_mass(), None);
    assert_abs_diff_eq!(d.mean()? / f, 1., epsilon = 1e-6);
    let mut calls = Vec::new();
    for i in 70..=130 {
        let x = f64::from(i) / 100.;
        let a = lo.pricer().normalized().european_price(Call, x)?;
        let b = hi.pricer().normalized().european_price(Call, x)?;
        let c = mid.european_price(Call, x * f)? / mid.prepaid_forward().unwrap();
        assert!(a <= c + 1e-8 && c <= b + 1e-8);
        assert_abs_diff_eq!(c, (a + b) / 2., epsilon = 1e-12);
        calls.push(c);
    }
    assert!(calls.windows(3).all(|p| p[0] + p[2] >= 2. * p[1] - 1e-10));
    let a = lo.distribution().normalized();
    let b = hi.distribution().normalized();
    let xs = [1.04, 0.97, 1.];
    let densities = n.densities(&xs);
    let probs = n.cdfs(&xs);
    let above = n.probs_above(&xs);
    let quantiles = n.quantiles(&probs);
    for (i, x) in xs.into_iter().enumerate() {
        assert_abs_diff_eq!(
            densities[i],
            (a.density(x) + b.density(x)) / 2.,
            epsilon = 1e-13
        );
        assert_abs_diff_eq!(probs[i], (a.cdf(x) + b.cdf(x)) / 2., epsilon = 1e-14);
        assert_abs_diff_eq!(above[i], 1. - probs[i], epsilon = 1e-14);
        assert_abs_diff_eq!(quantiles[i].unwrap(), x, epsilon = 1e-10);
    }
    let iv = mid.iv(f)?.unwrap();
    assert_abs_diff_eq!(
        tests_integration::reference_call(1., iv * iv * mid.maturity()),
        mid.european_price(Call, f)? / mid.prepaid_forward().unwrap(),
        epsilon = 1e-10
    );
    let restricted = d
        .condition(0.8 * f..)?
        .log_returns()
        .condition(..=1.1f64.ln())?;
    let mass = (a.prob_between(0.8, 1.1) + b.prob_between(0.8, 1.1)) / 2.;
    assert_abs_diff_eq!(
        restricted.normalized().cdf(1.),
        n.prob_between(0.8, 1.) / mass,
        epsilon = 1e-9
    );
    for (view, scale) in [
        (n, Some(1.)),
        (restricted.normalized(), Some(1.)),
        (restricted, None),
    ] {
        let m = view.moments()?;
        let (sums, peak) = density_grid(view, m.mean, scale, -2., 2.);
        assert!(peak <= view.density(view.mode()?.unwrap()) + 1e-8);
        assert_abs_diff_eq!(sums[0], 1., epsilon = 1e-4);
        assert_abs_diff_eq!(sums[1], 0., epsilon = 1e-5);
        assert_abs_diff_eq!(sums[2] / m.variance, 1., epsilon = 1e-4);
        assert_abs_diff_eq!(
            sums[3] / m.variance.powf(1.5),
            m.skewness.unwrap(),
            epsilon = 1e-4
        );
        assert_abs_diff_eq!(
            sums[4] / m.variance.powi(2) - 3.,
            m.excess_kurtosis.unwrap(),
            epsilon = 1e-3
        );
        assert_abs_diff_eq!(
            view.cdf(view.quantile(0.75).unwrap()),
            0.75,
            epsilon = 1e-12
        );
    }
    Ok(())
}

#[test]
fn short_spot_prices_are_convex_and_ordered_up_to_the_first_smile() -> Result<()> {
    use unfold_core::OptionKind::Call;
    use unfold_core::OptionKind::Put;
    let surface = event()?;
    let first = surface.expiry(0).unwrap();
    let mut previous = [0.; 61];
    for fraction in [1e-6, 0.25, 0.64, 1. - 1e-10] {
        let view = surface.interpolate_expiry(first.maturity() * fraction)?;
        let f = view.forward();
        let scale = view.prepaid_forward().unwrap();
        let d = view.distribution().normalized();
        assert!(d.moments()?.variance > 0.);
        assert!(view.iv(f)?.unwrap().is_finite());
        for x in [0.9999, 1.0001] {
            assert!(view.iv(x * f)?.is_some_and(f64::is_finite));
        }
        let mut slope = -0.01;
        let mut last = 0.;
        for (i, earlier) in previous.iter_mut().enumerate() {
            let x = (70 + i) as f64 / 100.;
            let call = view.european_price(Call, x * f)? / scale;
            let put = view.european_price(Put, x * f)? / scale;
            assert_abs_diff_eq!(call - put, 1. - x, epsilon = 1e-14);
            assert!(call >= *earlier - 1e-13);
            *earlier = call;
            if i > 0 {
                assert!(call - last >= slope - 1e-13);
                slope = call - last;
            }
            last = call;
            if fraction == 1e-6 {
                assert!((call - (1. - x).max(0.)).abs() < 1e-4);
                assert!(d.density(x).is_finite());
                assert_abs_diff_eq!(d.cdf(x) + d.prob_above(x), 1., epsilon = 1e-12);
            }
            if fraction > 0.99 {
                let listed = first.european_price(Call, x * first.forward())?
                    / first.prepaid_forward().unwrap();
                assert_abs_diff_eq!(call, listed, epsilon = 1e-6);
            }
        }
        assert_abs_diff_eq!(d.cdf(d.quantile(0.3).unwrap()), 0.3, epsilon = 1e-10);
    }
    Ok(())
}

#[test]
fn short_spot_distribution_matches_density_in_each_coordinate() -> Result<()> {
    use unfold_core::OptionKind::Call;
    use unfold_core::OptionKind::Put;
    let surface = event()?;
    let view = surface.interpolate_expiry(surface.maturities()[0] / 4.)?;
    let f = view.forward();
    let d = view.distribution();
    assert_eq!(d.quoted_mass(), None);
    let restricted = d.condition(0.96 * f..=1.04 * f)?;
    assert!(d.density(1.04 * f) > 0.);
    assert_eq!(restricted.condition(..1.04 * f)?.density(1.04 * f), 0.);
    assert!(restricted.density(0.96 * f) > 0.);
    for (dist, lo, hi) in [(d, -1., 1.), (restricted, 0.96f64.ln(), 1.04f64.ln())] {
        for (v, scale) in [
            (dist, Some(f)),
            (dist.normalized(), Some(1.)),
            (dist.log_returns(), None),
        ] {
            let m = v.moments()?;
            let (sums, peak) = density_grid(v, m.mean, scale, lo, hi);
            assert_abs_diff_eq!(sums[0], 1., epsilon = 1e-6);
            assert_abs_diff_eq!(sums[1] / m.variance.sqrt(), 0., epsilon = 1e-6);
            assert_abs_diff_eq!(sums[2] / m.variance, 1., epsilon = 1e-6);
            assert_abs_diff_eq!(
                sums[3] / m.variance.powf(1.5),
                m.skewness.unwrap(),
                epsilon = 1e-5
            );
            assert_abs_diff_eq!(
                sums[4] / m.variance.powi(2) - 3.,
                m.excess_kurtosis.unwrap(),
                epsilon = 1e-5
            );
            assert!(v.density(v.mode()?.unwrap()) >= peak * (1. - 1e-10));
            let [a, b] = [0.1, 0.85].map(|p| v.quantile(p).unwrap());
            assert_abs_diff_eq!(v.cdf(a), 0.1, epsilon = 1e-12);
            assert_abs_diff_eq!(v.prob_above(b), 0.15, epsilon = 1e-12);
            assert_abs_diff_eq!(v.prob_between(a, b), 0.75, epsilon = 1e-12);
        }
    }
    for (kind, x, lo, hi) in [
        (Put, 0.98_f64, -1., 0.98f64.ln()),
        (Call, 1.02, 1.02f64.ln(), 1.),
    ] {
        let (sums, _) = density_grid(d.normalized(), x, Some(1.), lo, hi);
        assert_abs_diff_eq!(
            view.european_price(kind, x * f)? / view.prepaid_forward().unwrap(),
            sums[1].abs(),
            epsilon = 1e-8
        );
    }
    Ok(())
}

#[test]
fn short_spot_preserves_log_shape_and_handles_unrepresentable_inverse_strikes() -> Result<()> {
    use unfold_core::OptionKind::Call;
    use unfold_core::OptionKind::Put;
    let surface = event()?;
    let first = surface.expiry(0).unwrap();
    let base = first.distribution().log_returns().moments()?;
    let view = surface.interpolate_expiry(first.maturity() * 1e-6)?;
    let d = view.distribution().normalized();
    let m = d.log_returns().moments()?;
    assert_abs_diff_eq!(m.variance / base.variance, 1e-6, epsilon = 1e-18);
    assert_abs_diff_eq!(m.skewness.unwrap(), base.skewness.unwrap(), epsilon = 1e-10);
    // Both tails of this fitted smile decay below floating-point range.
    for (x, kind, cdf) in [(0.25, Put, 0.), (4., Call, 1.)] {
        let strike = x * view.forward();
        assert_eq!(view.european_price(kind, strike)?, 0.);
        assert_eq!(view.iv(strike)?, None);
        assert_eq!(d.density(x), 0.);
        assert_eq!(d.cdf(x), cdf);
        assert_eq!(d.prob_above(x), 1. - cdf);
        assert!(d.condition(x..1.1 * x).is_err());
    }
    let interior = d.condition(0.25..4.)?.prob_between(0.99999, 1.00001);
    assert!(interior > 0. && interior < 1.);
    Ok(())
}
