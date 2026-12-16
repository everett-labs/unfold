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
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../fixtures/ext_bimodal_event.json")).unwrap();
    let mut cfg = FitConfig::default();
    cfg.spline.right_tail_lambda = Some(RATE);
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
    let low = 3. + (d.prob_above(3.).ln() - 1e-307_f64.ln()) / RATE;
    assert_abs_diff_eq!(
        d.condition(low..)?.mean()?,
        low + 1. / RATE,
        epsilon = 1e-12
    );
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
    Ok(())
}

// Midpoint integration in log price gives independent coverage of both
// wings without dropping the region close to zero on a uniform price grid.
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
        for (view, scale) in [(dist, f), (dist.normalized(), 1.), (dist.log_returns(), 0.)] {
            let m = view.moments()?;
            let mut sums = [0.; 5];
            let count = 200_000;
            for i in 0..count {
                let t = lo + (hi - lo) * (f64::from(i) + 0.5) / f64::from(count);
                let (x, jac) = if scale == 0. {
                    (t, 1.)
                } else {
                    (scale * t.exp(), scale * t.exp())
                };
                let mut term = view.density(x) * jac;
                for s in &mut sums {
                    *s += term;
                    term *= x - m.mean;
                }
            }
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
