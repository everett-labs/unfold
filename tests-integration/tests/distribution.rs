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
use unfold_core::unfold;
use unfold_core::unfold_with;

#[derive(Deserialize)]
struct Fixture {
    input: OptionChain,
}

fn event() -> OptionChain {
    serde_json::from_str::<Fixture>(include_str!("../../fixtures/ext_bimodal_event.json"))
        .unwrap()
        .input
}

#[test]
fn local_mass_and_inversion_survive_rounding() -> Result<()> {
    let fit = unfold(&event())?;
    let d = fit.surface.expiry(0).unwrap().distribution().normalized();
    let width = 1e-8;
    let narrow = d.condition(1.0..=1. + width)?;
    let mid = 1. + 0.5 * width;
    assert_abs_diff_eq!(narrow.quantile(0.5).unwrap(), mid, epsilon = 1e-15);
    assert_abs_diff_eq!(narrow.density(mid) * width, 1., epsilon = 1e-7);
    assert_abs_diff_eq!(
        narrow.moments()?.variance / width.powi(2),
        1. / 12.,
        epsilon = 1e-8
    );
    // A locally flat slice in either wing has the same limiting quartiles.
    for low in [0.05, 3.] {
        let slice = d.condition(low..low + width)?;
        for p in [0.25, 0.75] {
            assert_abs_diff_eq!(
                (slice.quantile(p).unwrap() - low) / width,
                p,
                epsilon = 1e-6
            );
        }
    }
    let ulp = d.condition(1.0..=1. + f64::EPSILON)?.moments()?;
    assert_abs_diff_eq!(
        ulp.variance / f64::EPSILON.powi(2),
        1. / 12.,
        epsilon = 1e-13
    );
    assert_abs_diff_eq!(ulp.skewness.unwrap(), 0., epsilon = 1e-13);
    let rate = (d.density(3.) / d.density(4.)).ln();
    for low in [3., 6., 73.1, 73.15, 100.] {
        let tail = d.condition(low..)?;
        assert_abs_diff_eq!(tail.density(low), rate, epsilon = 1e-12);
        let median = low + 2f64.ln() / rate;
        assert_abs_diff_eq!(tail.quantile(0.5).unwrap(), median, epsilon = 1e-12);
        assert_abs_diff_eq!(tail.cdf(median), 0.5, epsilon = 1e-12);
        assert_abs_diff_eq!(tail.prob_above(median), 0.5, epsilon = 1e-12);
        assert_abs_diff_eq!(tail.mean()?, low + 1. / rate, epsilon = 1e-12);
    }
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
    let exponent = (d.density(0.1) / d.density(0.05)).log2() + 1.;
    for high in [1e-16, 1e-30] {
        let left = d.condition(..=high)?;
        assert_abs_diff_eq!(
            left.mean()? / high,
            exponent / (exponent + 1.),
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(left.cdf(left.quantile(0.5).unwrap()), 0.5, epsilon = 1e-12);
    }
    for low in [-1., 0.] {
        assert_eq!(d.condition(low..)?.cdf(1.), d.condition(..)?.cdf(1.));
    }
    assert!(narrow.condition(..1.).is_err());
    assert!(narrow.condition(..mid).is_ok());
    assert!(d.log_returns().condition(..1000.).is_err());
    assert!(d.log_returns().condition(-1000.0..).is_err());
    Ok(())
}

#[test]
fn only_attained_wing_peaks_are_modes() -> Result<()> {
    let fit = unfold(&event())?;
    let e = fit.surface.expiry(0).unwrap();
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
fn restrictions_follow_the_original_forward() -> Result<()> {
    let fit = unfold(&event())?;
    let e = fit.surface.expiry(0).unwrap();
    let f = e.forward();
    let price = e.distribution().condition(0.8 * f..1.1 * f)?;
    let x = price.normalized();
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
    for p in [0.03, 0.5, 0.94] {
        let q = price.quantile(p).unwrap() / f;
        assert_abs_diff_eq!(q, x.quantile(p).unwrap(), epsilon = 1e-12);
        assert_abs_diff_eq!(q.ln(), log.quantile(p).unwrap(), epsilon = 1e-12);
    }
    let values = [0.9, -1., f64::NAN, 0.2, 0.9, 1., f];
    for view in [price, x, log, e.distribution()] {
        for (batch, expected) in [
            (view.densities(&values), values.map(|v| view.density(v))),
            (view.cdfs(&values), values.map(|v| view.cdf(v))),
            (
                view.probs_above(&values),
                values.map(|v| view.prob_above(v)),
            ),
        ] {
            assert_eq!(
                batch.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
                expected.map(f64::to_bits)
            );
        }
        assert_eq!(view.quantiles(&values), values.map(|p| view.quantile(p)));
    }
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

#[test]
fn log_density_can_peak_inside_the_exponential_wing() -> Result<()> {
    let mut config = FitConfig::default();
    config.spline.right_tail_lambda = Some(0.1);
    let fit = unfold_with(&event(), &config)?;
    let tail = fit
        .surface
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
    Ok(())
}
