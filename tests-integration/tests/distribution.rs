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

//! Distribution coordinates, quoted mass, conditional probabilities and moments.

use std::ops::Bound::Excluded;
use std::ops::Bound::Included;
use std::ops::Bound::Unbounded;

use approx::assert_relative_eq;
use tests_integration::assert_close;
use tests_integration::check_relative;
use tests_integration::load_fixture;
use tests_integration::parity_chain;
use tests_integration::reference_call;
use tests_integration::snapshot::normalized_at;
use tests_integration::snapshot::power;
use tests_integration::snapshot::restore;
use tests_integration::snapshot::triangle;
use unfold_core::ContractSpec;
use unfold_core::Distribution;
use unfold_core::ErrorKind::InvalidInput;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpectationOptions as Options;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::QuoteSelection::All;
use unfold_core::QuoteSelection::ContractDefault;
use unfold_core::QuoteSelection::OtmOnly;
use unfold_core::Result;
use unfold_core::Surface;
use unfold_core::score_quotes;
use unfold_core::unfold;
use unfold_core::unfold_with;

const RATE: f64 = 32.;

fn event() -> Result<Surface> {
    event_with_rate(RATE)
}

fn event_with_rate(rate: f64) -> Result<Surface> {
    let mut cfg = FitConfig::default();
    cfg.spline.right_tail_lambda = Some(rate);
    Ok(unfold_with(&load_fixture("ext_bimodal_event"), &cfg)?.surface)
}

#[test]
fn narrow_interval_and_remote_tail() -> Result<()> {
    let surface = event()?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    let hi = 1. + 1e-8;
    let mid = (1. + hi) / 2.;
    let narrow = d.condition((Excluded(1.), Included(hi)))?;
    assert_close(narrow.quantile(0.5).unwrap(), mid, 1e-15);
    let area = d.density(mid) * (hi - 1.);
    assert_close(d.prob_between(1., hi) / area, 1., 1e-12);
    let variance = narrow.moments()?.variance;
    assert_close(variance / (hi - 1.).powi(2), 1. / 12., 1e-8);
    let ulp = d.condition(1.0..=1. + f64::EPSILON)?.moments()?;
    assert_close(ulp.variance / f64::EPSILON.powi(2), 1. / 12., 1e-13);
    assert_close(ulp.skewness.unwrap(), 0., 1e-13);

    assert!(d.prob_above(3.) < 1e-18);
    let tail = d.condition((Excluded(3.), Unbounded))?;
    let median = 3. + 2_f64.ln() / RATE;
    assert_close(tail.quantile(0.5).unwrap(), median, 1e-12);
    assert_close(tail.prob_above(median), 0.5, 1e-12);
    for view in [d, normalized_at(&surface, 0.04)?] {
        let low = 3. + (view.prob_above(3.).ln() - 1e-307_f64.ln()) / RATE;
        let remote = view.condition(low..)?;
        assert_close(remote.mean()?, low + 1. / RATE, 1e-12);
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
        assert_close(left.mean()? / high, exponent / (exponent + 1.), 1e-12);
    }
    Ok(())
}

#[test]
fn exponential_tail_moments_ignore_a_remote_upper_bound() -> Result<()> {
    let surface = event()?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    for tail in [d.condition(3.0..)?, d.condition(3.0..1e100)?] {
        let m = tail.moments()?;
        assert_close(m.mean, 3. + 1. / RATE, 1e-12);
        assert_close(m.variance, 1. / RATE.powi(2), 1e-15);
        assert_close(m.skewness.unwrap(), 2., 1e-12);
        assert_close(m.excess_kurtosis.unwrap(), 6., 1e-12);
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
        let chained = open.log_returns().condition(1e-17..)?;
        assert_eq!(chained.normalized().density(1.), 0.);
        assert_eq!(chained.density(5e-18), 0.);
        assert!(chained.density(1e-17) > 0.);
        let repeated = chained.normalized().condition((Excluded(1.), Unbounded))?;
        assert!(repeated.log_returns().density(1e-17) > 0.);
        assert_eq!(closed.log_returns().density(1e-17), 0.);
        assert!(source.condition(..x)?.log_returns().density(-1e-17) > 0.);
        assert_eq!(source.condition(x..)?.log_returns().density(-1e-17), 0.);
    }
    let tail = d.condition(3.0..)?.log_returns();
    let z = 3.0_f64.ln();
    assert_eq!(tail.cdf(z), 0.);
    assert!(tail.condition(z..z).is_err());
    assert!(tail.condition(..z).is_err());
    tail.condition(z..3.01_f64.ln())?;

    let log = 3.06_f64.ln();
    let left = d.condition(..=3.06)?.log_returns();
    assert!(left.density(log) > 0.);
    assert_eq!(left.prob_above(log), 0.);
    let chained = d.condition(..3.06)?.condition(1.0..=3.06)?;
    assert_eq!(chained.log_returns().density(log), 0.);
    assert!(chained.condition(..1.).is_err());
    Ok(())
}

#[test]
fn distinct_ratios_can_share_one_log_quantile() -> Result<()> {
    let surface = event()?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    let narrow = d.condition(3.0..=3.0000000000000004)?.log_returns();
    let q = narrow.quantile(0.99).unwrap();
    assert_eq!(q, 3.0_f64.ln());
    let below = f64::from_bits(q.to_bits() - 1);
    assert_eq!(narrow.cdf(below), 0.);
    assert_eq!(narrow.prob_between(below, q), 1.);
    assert_eq!(narrow.cdf(q), 1.);
    assert_eq!(narrow.prob_above(q), 0.);
    assert!(narrow.density(q) > 0.);
    Ok(())
}

#[test]
fn conditioned_endpoints_keep_their_input_precision() -> Result<()> {
    let surface = event()?;
    let price = surface.expiry(0).unwrap().distribution();
    let log = price.log_returns();
    for (view, x) in [
        (log, 0.1_f64),
        (log, 0.01),
        (price, 105.),
        (price.normalized(), 1.05),
    ] {
        let below = f64::from_bits(x.to_bits() - 1);
        let above = f64::from_bits(x.to_bits() + 1);
        let (right, left) = (view.condition(x..)?, view.condition(..=x)?);
        assert!(view.density(x) > 0.);
        assert_close(right.density(x), view.density(x) / view.prob_above(x), 1e-9);
        assert_close(left.density(x), view.density(x) / view.cdf(x), 1e-9);
        assert_eq!(right.density(below), 0.);
        assert_eq!(left.density(above), 0.);
        assert_eq!(right.cdf(x), 0.);
        assert_eq!(left.prob_above(x), 0.);
        assert_eq!(right.quantile(0.), None);
        assert_eq!(left.quantile(1.), None);
        assert!(right.quantile(1e-20).unwrap() >= x);
        assert!(left.quantile(1. - f64::EPSILON).unwrap() <= x);
        let open = view.condition((Excluded(x), Unbounded))?;
        assert_eq!(open.density(x), 0.);
        assert!(open.density(above) > 0.);
        assert_eq!(view.condition(..x)?.density(x), 0.);
    }
    Ok(())
}

#[test]
fn chained_bounds_distinguish_neighbors_with_the_same_ratio() -> Result<()> {
    let surface = event()?;
    let log = surface.expiry(0).unwrap().distribution().log_returns();
    let x = 0.1_f64;
    let next = f64::from_bits(x.to_bits() + 1);
    assert_eq!(x.exp(), next.exp());
    let lower = log.condition(x..)?;
    let projected = lower.normalized().condition(x.exp()..)?.log_returns();
    for closed in [
        log.condition(x..=0.3)?,
        lower.condition(..=0.3)?,
        projected.condition(..=0.3)?,
    ] {
        assert!(closed.density(x) > 0.);
        assert!(closed.density(0.3) > 0.);
        assert_eq!(closed.prob_between(x, 0.3), 1.);
        let open = closed.condition((Excluded(x), Excluded(0.3)))?;
        assert_eq!(open.density(x), 0.);
        assert_eq!(open.density(0.3), 0.);
        assert!(open.density(next) > 0.);
        let tighter = open.condition(next..)?;
        assert_eq!(tighter.density(x), 0.);
        assert!(tighter.density(next) > 0.);
    }
    Ok(())
}

#[test]
fn conditioned_modes_respect_closed_log_bounds() -> Result<()> {
    let surface = unfold(&load_fixture("syn_american_discrete_div"))?.surface;
    let log = surface.expiry(0).unwrap().distribution().log_returns();
    assert_eq!(log.condition(0.01..)?.mode()?, Some(0.01));
    assert_eq!(log.condition(..=-0.01)?.mode()?, Some(-0.01));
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
        assert_close(view.quantile(0.75).unwrap(), expected, 1e-10);
        assert_close(view.cdf(expected), 0.75, 1e-12);
    }
    let d = e.distribution().normalized();
    let (_, high) = e.quoted_strike_range().unwrap();
    let above = d.condition(1.0..)?;
    let expected = d.prob_between(1., high / f) / d.prob_above(1.);
    assert_close(above.prob_between(0., high / f), expected, 1e-12);
    assert_quoted_mass(above, expected);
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
    let right = d.condition((Excluded(3.), Unbounded))?;
    for (closed, open, x) in [
        (d.condition(3.0..)?, right, 3.),
        (d.condition(..=0.05)?, d.condition(..0.05)?, 0.05),
    ] {
        assert_eq!(closed.mode()?, Some(x));
        assert!(closed.density(x) > 0.);
        assert_eq!(open.density(x), 0.);
        assert_eq!(open.mode()?, None);
        let bounds = (Included(x.ln().min(0.) - 1.), Unbounded);
        let chained = open.log_returns().condition(bounds)?.normalized();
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
    let bound = Excluded(3.06f64.ln());
    let open = tail.log_returns().condition((bound, Unbounded))?;
    assert_eq!(open.normalized().condition(3.06..)?.mode()?, None);
    Ok(())
}

#[test]
fn conditioned_moments_follow_the_original_forward() -> Result<()> {
    let surface = event()?;
    let e = surface.expiry(0).unwrap();
    let f = e.forward();
    let price = e.distribution().condition(0.8 * f..1.1 * f)?;
    let ratios = e.distribution().normalized().condition(0.8..)?;
    let log = ratios.log_returns().condition(..1.1f64.ln())?;
    let (a, b) = (price.moments()?, log.normalized().moments()?);
    assert_close(a.mean / f, b.mean, 1e-12);
    assert_close(a.variance / f.powi(2), b.variance, 1e-12);
    assert_close(a.skewness.unwrap(), b.skewness.unwrap(), 1e-11);
    let excess = a.excess_kurtosis.unwrap();
    assert_close(excess, b.excess_kurtosis.unwrap(), 1e-11);
    let x = price.normalized();
    for p in [0.03, 0.5, 0.94] {
        let q = price.quantile(p).unwrap() / f;
        assert_close(q, x.quantile(p).unwrap(), 1e-12);
        assert_close(q.ln(), log.quantile(p).unwrap(), 1e-12);
    }
    Ok(())
}

#[test]
fn batch_queries_preserve_order_and_invalid_inputs() -> Result<()> {
    let surface = event()?;
    let e = surface.expiry(0).unwrap();
    let (d, f) = (e.distribution(), e.forward());
    let price = d.condition(0.8 * f..1.1 * f)?;
    let values = [0.9, -1., f64::NAN, 0.2, 0.9, 1., 1.1, f];
    for view in [price, price.normalized(), price.log_returns(), d] {
        assert!(view.densities(&[]).is_empty());
        assert!(view.cdfs(&[]).is_empty());
        assert!(view.probs_above(&[]).is_empty());
        assert!(view.quantiles(&[]).is_empty());
        let above = values.map(|v| view.prob_above(v));
        for (batch, expected) in [
            (view.densities(&values), values.map(|v| view.density(v))),
            (view.cdfs(&values), values.map(|v| view.cdf(v))),
            (view.probs_above(&values), above),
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

// Use log midpoints for both wings. The price and ratio views need a Jacobian.
fn density_sample(d: Distribution<'_>, scale: Option<f64>, t: f64, step: f64) -> (f64, f64, f64) {
    let x = scale.map_or(t, |s| s * t.exp());
    let density = d.density(x);
    let jac = if scale.is_some() { x } else { 1. };
    (x, density, density * jac * step)
}

fn density_grid(
    view: Distribution<'_>,
    mean: f64,
    scale: Option<f64>,
    (lo, hi): (f64, f64),
) -> ([f64; 5], f64) {
    let count = 400_000;
    let step = (hi - lo) / f64::from(count);
    let mut sums = [0.; 5];
    let mut peak = 0_f64;
    for i in 0..count {
        let t = lo + (f64::from(i) + 0.5) * step;
        let (x, density, mut term) = density_sample(view, scale, t, step);
        peak = peak.max(density);
        for sum in &mut sums {
            *sum += term;
            term *= x - mean;
        }
    }
    (sums, peak)
}

fn coordinates(d: Distribution<'_>, f: f64) -> [(Distribution<'_>, Option<f64>); 3] {
    [
        (d, Some(f)),
        (d.normalized(), Some(1.)),
        (d.log_returns(), None),
    ]
}

enum Grid {
    Listed,
    Blend,
    Short,
}

#[track_caller]
fn assert_moments_match_quadrature(
    d: Distribution<'_>,
    scale: Option<f64>,
    bounds: (f64, f64),
    grid: Grid,
) -> Result<()> {
    let m = d.moments()?;
    let ([mass, first, second, third, fourth], peak) = density_grid(d, m.mean, scale, bounds);
    // Only the truncated listed grid uses its measured mass for normalization.
    let (weight, v, skew_tol, excess_tol) = match grid {
        Grid::Listed => {
            let v = second / mass;
            assert_close(d.mean()?, m.mean, 1e-12);
            assert!((first / mass).abs() < 1e-6 * v.sqrt(), "{m:?}");
            assert_close(m.variance / v, 1., 1e-6);
            (mass, v, 1e-5, 1e-5)
        }
        Grid::Blend => {
            assert!(peak <= d.density(d.mode()?.unwrap()) + 1e-8, "{peak}");
            assert_close(mass, 1., 1e-4);
            assert_close(first, 0., 1e-5);
            assert_close(second / m.variance, 1., 1e-4);
            (1., m.variance, 1e-4, 1e-3)
        }
        Grid::Short => {
            let height = d.density(d.mode()?.unwrap());
            assert!(height >= peak * (1. - 1e-10), "{height} {peak}");
            assert_close(mass, 1., 1e-6);
            assert_close(first / m.variance.sqrt(), 0., 1e-6);
            assert_close(second / m.variance, 1., 1e-6);
            (1., m.variance, 1e-5, 1e-5)
        }
    };
    assert_close(third / weight / v.powf(1.5), m.skewness.unwrap(), skew_tol);
    let excess = fourth / weight / v.powi(2) - 3.;
    assert_close(excess, m.excess_kurtosis.unwrap(), excess_tol);
    Ok(())
}

#[test]
fn moments_match_density_quadrature() -> Result<()> {
    let fit = unfold(&load_fixture("ext_crash_250iv"))?;
    let e = fit.surface.expiries().next_back().unwrap();
    let (d, f) = (e.distribution(), e.forward());
    let narrow = d.condition(0.02 * f..0.025 * f)?;
    for (dist, lo, hi) in [
        (d, -24., 4.),
        (narrow, 0.02f64.ln(), 0.025f64.ln()),
        (d.condition(0.12 * f..4. * f)?, 0.12f64.ln(), 4f64.ln()),
        (d.condition(5. * f..)?, 5f64.ln(), 4.),
    ] {
        for (view, scale) in coordinates(dist, f) {
            assert_moments_match_quadrature(view, scale, (lo, hi), Grid::Listed)?;
        }
    }
    Ok(())
}

#[test]
fn log_density_can_peak_inside_the_exponential_wing() -> Result<()> {
    let surface = event_with_rate(0.1)?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    let tail = d.condition(3.0..)?;
    assert_eq!(tail.mode()?, Some(3.));
    assert_close(tail.log_returns().mode()?.unwrap(), 10f64.ln(), 1e-12);
    let open = tail.condition(..10.000000000000002)?.log_returns();
    assert_eq!(open.density(10f64.ln()), 0.);
    assert_eq!(open.mode()?, None);
    let blend = normalized_at(&surface, 0.04)?;
    assert_eq!(blend.condition((Excluded(3.), Unbounded))?.mode()?, None);
    let log = blend.condition(3.0..)?.log_returns();
    assert_close(log.mode()?.unwrap(), 10f64.ln(), 1e-12);
    Ok(())
}

#[test]
fn interpolated_smile_and_distribution_share_the_same_blend() -> Result<()> {
    let surface = event()?;
    let [lo, hi] = [0, 1].map(|i| surface.expiry(i).unwrap());
    let mid = surface.interpolate_expiry((lo.maturity() + hi.maturity()) / 2.)?;
    let (f, d) = (mid.forward(), mid.distribution());
    let n = d.normalized();
    assert_eq!(d.quoted_mass(), None);
    assert_close(d.mean()? / f, 1., 1e-6);
    let mut calls = Vec::new();
    for i in 70..=130 {
        let x = f64::from(i) / 100.;
        let a = lo.pricer().normalized().european_price(Call, x)?;
        let b = hi.pricer().normalized().european_price(Call, x)?;
        let c = mid.european_price(Call, x * f)? / mid.prepaid_forward().unwrap();
        assert!(a <= c + 1e-8 && c <= b + 1e-8);
        assert_close(c, (a + b) / 2., 1e-12);
        calls.push(c);
    }
    assert!(calls.windows(3).all(|p| p[0] + p[2] >= 2. * p[1] - 1e-10));
    let [a, b] = [lo, hi].map(|e| e.distribution().normalized());
    let xs = [1.04, 0.97, 1.];
    let densities = n.densities(&xs);
    let probs = n.cdfs(&xs);
    let above = n.probs_above(&xs);
    let quantiles = n.quantiles(&probs);
    for (i, x) in xs.into_iter().enumerate() {
        assert_close(densities[i], (a.density(x) + b.density(x)) / 2., 1e-13);
        assert_close(probs[i], (a.cdf(x) + b.cdf(x)) / 2., 1e-14);
        assert_close(above[i], 1. - probs[i], 1e-14);
        assert_close(quantiles[i].unwrap(), x, 1e-10);
    }
    let iv = mid.iv(f)?.unwrap();
    let atm = mid.european_price(Call, f)? / mid.prepaid_forward().unwrap();
    assert_close(reference_call(1., iv * iv * mid.maturity()), atm, 1e-10);
    let lower = d.condition(0.8 * f..)?.log_returns();
    let restricted = lower.condition(..=1.1f64.ln())?;
    let mass = (a.prob_between(0.8, 1.1) + b.prob_between(0.8, 1.1)) / 2.;
    let expected = n.prob_between(0.8, 1.) / mass;
    assert_close(restricted.normalized().cdf(1.), expected, 1e-9);
    for (view, scale) in [
        (n, Some(1.)),
        (restricted.normalized(), Some(1.)),
        (restricted, None),
    ] {
        assert_moments_match_quadrature(view, scale, (-2., 2.), Grid::Blend)?;
        assert_close(view.cdf(view.quantile(0.75).unwrap()), 0.75, 1e-12);
    }
    Ok(())
}

#[test]
fn short_spot_prices_are_convex_and_ordered_up_to_the_first_smile() -> Result<()> {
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
            assert_close(call - put, 1. - x, 1e-14);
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
                assert_close(d.cdf(x) + d.prob_above(x), 1., 1e-12);
            }
            if fraction > 0.99 {
                let listed = first.european_price(Call, x * first.forward())?
                    / first.prepaid_forward().unwrap();
                assert_close(call, listed, 1e-6);
            }
        }
        assert_close(d.cdf(d.quantile(0.3).unwrap()), 0.3, 1e-10);
    }
    Ok(())
}

#[test]
fn short_spot_distribution_matches_density_in_each_coordinate() -> Result<()> {
    let surface = event()?;
    let view = surface.interpolate_expiry(surface.maturities()[0] / 4.)?;
    let (f, d) = (view.forward(), view.distribution());
    assert_eq!(d.quoted_mass(), None);
    let restricted = d.condition(0.96 * f..=1.04 * f)?;
    assert!(d.density(1.04 * f) > 0.);
    assert_eq!(restricted.condition(..1.04 * f)?.density(1.04 * f), 0.);
    assert!(restricted.density(0.96 * f) > 0.);
    for (dist, lo, hi) in [(d, -1., 1.), (restricted, 0.96f64.ln(), 1.04f64.ln())] {
        for (v, scale) in coordinates(dist, f) {
            assert_moments_match_quadrature(v, scale, (lo, hi), Grid::Short)?;
            let [a, b] = [0.1, 0.85].map(|p| v.quantile(p).unwrap());
            assert_close(v.cdf(a), 0.1, 1e-12);
            assert_close(v.prob_above(b), 0.15, 1e-12);
            assert_close(v.prob_between(a, b), 0.75, 1e-12);
        }
    }
    for (kind, x, lo, hi) in [
        (Put, 0.98_f64, -1., 0.98f64.ln()),
        (Call, 1.02, 1.02f64.ln(), 1.),
    ] {
        let (sums, _) = density_grid(d.normalized(), x, Some(1.), (lo, hi));
        let price = view.european_price(kind, x * f)? / view.prepaid_forward().unwrap();
        assert_close(price, sums[1].abs(), 1e-8);
    }
    Ok(())
}

#[test]
fn short_spot_preserves_log_shape_and_handles_unrepresentable_inverse_strikes() -> Result<()> {
    let surface = event()?;
    let first = surface.expiry(0).unwrap();
    let base = first.distribution().log_returns().moments()?;
    let view = surface.interpolate_expiry(first.maturity() * 1e-6)?;
    let d = view.distribution().normalized();
    let m = d.log_returns().moments()?;
    assert_close(m.variance / base.variance, 1e-6, 1e-18);
    assert_close(m.skewness.unwrap(), base.skewness.unwrap(), 1e-10);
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

fn assert_quoted_mass(d: Distribution<'_>, expected: f64) {
    for view in [d, d.normalized(), d.log_returns()] {
        assert_close(view.quoted_mass().unwrap(), expected, 1e-12);
    }
}

#[test]
fn quoted_mass_uses_only_selected_spreads_in_every_coordinate() -> Result<()> {
    // 115 / 100 * 100 rounds away from the listed strike.
    let quotes = vec![
        Quote::ask_only(Call, 150., 0.1),
        Quote::call(115., 0.3, 0.4),
        // Exercise covers the bid, but the listed quote is still two-sided.
        Quote::call(98., 2., 5.1),
        Quote::call(105., 1.9, 2.),
    ];
    let mut book = ExpiryQuotes::new(0.25, quotes);
    book.public_forward = Some(100.);
    let spec = ContractSpec::linear_futures(American, Upfront);
    let mut chain = OptionChain::new(spec, 0.01, vec![book]);
    let check = |chain: &OptionChain, quote_selection, lo, count| -> Result<()> {
        let cfg = FitConfig {
            quote_selection,
            ..FitConfig::default()
        };
        let fit = unfold_with(chain, &cfg)?;
        assert_eq!(fit.diagnostics.quote_fit.n_evaluated_quotes, count);
        let score = score_quotes(&fit.surface, chain, 1e-4)?;
        assert_eq!(score, fit.diagnostics.quote_fit);
        let expiry = fit.surface.expiry(0).unwrap();
        assert_eq!(expiry.quoted_strike_range(), Some((lo, 115.)));
        let price = expiry.distribution();
        let expected = price.cdf(115.) - price.cdf(lo);
        assert!(expected > 0. && price.cdf(150.) > price.cdf(115.));
        assert!(price.cdf(lo) > price.cdf(70.));
        assert_quoted_mass(price, expected);
        Ok(())
    };
    check(&chain, OtmOnly, 105., 2)?;
    check(&chain, All, 98., 3)?;

    // Even a bid far above neighboring call bounds leaves a listed spread.
    for bid in [6.5, 25.] {
        let mut extended = chain.clone();
        let call = Quote::call(95., bid, bid + 0.1);
        extended.expiries[0].quotes.push(call);
        for selection in [OtmOnly, ContractDefault] {
            check(&extended, selection, 105., 2)?;
        }
        check(&extended, All, 95., 4)?;
    }

    let puts = [Quote::put(90., 0.7, 0.8), Quote::ask_only(Put, 70., 0.1)];
    chain.expiries[0].quotes.extend(puts);
    check(&chain, OtmOnly, 90., 3)
}

#[test]
fn american_quoted_mass_keeps_listed_strikes_when_carry_moves() -> Result<()> {
    let (lo, hi) = (85., 115.);
    let mut chain = parity_chain(&[lo, 95., 100., 105., hi], |_| (0.01, 0.));
    chain.spec = ContractSpec::linear_futures(American, Upfront);
    let published = 105.;
    chain.expiries[0].public_forward = Some(published);

    let fit = unfold(&chain)?;
    let expiry = fit.surface.expiry(0).unwrap();
    assert!(fit.diagnostics.american_iterations > 0);
    assert!((expiry.forward() - published).abs() > chain.tick);
    assert_eq!(expiry.quoted_strike_range(), Some((lo, hi)));
    let price = expiry.distribution();
    let expected = price.prob_between(lo, hi);
    assert!(expected > 0. && expected < 1.);
    assert_quoted_mass(price, expected);
    Ok(())
}

#[test]
fn quoted_mass_distinguishes_a_single_strike_from_an_unquoted_span() -> Result<()> {
    let book = |time, quotes| {
        let mut expiry = ExpiryQuotes::new(time, quotes);
        expiry.public_forward = Some(100.);
        expiry.delivery = Some("shared".into());
        expiry
    };
    let spec = ContractSpec::linear_futures(European, FuturesStyle);
    let single = book(0.25, vec![Quote::call(100., 3.9, 4.1)]);
    let ask = Quote::ask_only(Call, 110., 3.);
    let bid = Quote::bid_only(Put, 90., 1.);
    let chain = OptionChain::new(spec, 0.01, vec![single, book(0.5, vec![ask, bid])]);
    let fit = unfold(&chain)?;
    let [near, far] = [0, 1].map(|i| fit.surface.expiry(i).unwrap());
    assert_eq!(near.quoted_strike_range(), Some((100., 100.)));
    assert_eq!(near.distribution().quoted_mass(), Some(0.));
    assert_eq!(far.quoted_strike_range(), None);
    assert_eq!(far.distribution().quoted_mass(), None);
    Ok(())
}

#[test]
fn distribution_coordinates_preserve_events_and_transform_density() -> Result<()> {
    let surface = unfold(&load_fixture("syn_american_discrete_div"))?.surface;
    for expiry in surface.expiries() {
        let price = expiry.distribution();
        let norm = price.normalized();
        let log = norm.log_returns();
        let f = expiry.forward();
        for x in [0.8_f64, 0.98, 1.0, 1.05, 1.25] {
            let (k, r) = (x * f, x.ln());
            assert_eq!(norm.cdf(x), log.normalized().cdf(x));
            assert_close(price.cdf(k), norm.cdf(x), 1e-12);
            assert_close(price.prob_above(k), log.prob_above(r), 1e-12);
            assert_close(price.density(k) * f, norm.density(x), 1e-10);
            assert_close(price.density(k) * k, log.density(r), 1e-10);
        }
        for p in [0.1, 0.5, 0.9] {
            let x = norm.quantile(p).unwrap();
            assert_eq!(price.quantile(p), Some(x * f));
            assert_eq!(log.quantile(p), Some(x.ln()));
        }
    }
    Ok(())
}

#[test]
fn distribution_inverts_both_wings() -> Result<()> {
    for name in [
        "ext_crash_250iv",
        "ext_bimodal_event",
        "ext_5min_0dte",
        "syn_crypto_inverse_pure",
    ] {
        let surface = unfold(&load_fixture(name))?.surface;
        for expiry in surface.expiries() {
            let dist = expiry.distribution().normalized();
            let mut previous = 0.0;
            let probabilities = [1e-12, 1e-6, 0.01, 0.1, 0.5, 0.9, 0.99];
            for p in probabilities.into_iter().chain([1. - 1e-6, 1. - 1e-12]) {
                let x = dist.quantile(p).unwrap();
                assert!(x > previous);
                assert_close(dist.cdf(x), p, 1e-11);
                previous = x;
            }
            let [lo, hi] = [0.1, 0.9].map(|p| dist.quantile(p).unwrap());
            assert_close(dist.prob_between(lo, hi), 0.8, 1e-11);
        }
    }
    Ok(())
}

#[test]
fn distribution_endpoints() -> Result<()> {
    let surface = unfold(&load_fixture("ext_crash_250iv"))?.surface;
    let last = surface.expiries().next_back().unwrap();
    let dist = last.distribution().normalized();
    for p in [-1.0, 0.0, 1.0, 2.0, f64::NAN, f64::INFINITY] {
        assert_eq!(dist.quantile(p), None);
    }
    assert!(dist.cdf(f64::NAN).is_nan());
    assert!(dist.density(f64::NAN).is_nan());
    assert!(dist.prob_between(0.2, f64::NAN).is_nan());
    assert_eq!(dist.prob_between(1.2, 0.8), 0.0);
    assert_eq!(dist.prob_between(0.8, 0.8), 0.0);
    assert_eq!(dist.prob_between(0.0, f64::INFINITY), 1.0);
    assert_eq!(dist.density(-1.0), 0.0);
    assert_eq!(dist.cdf(0.0), 0.0);
    assert_eq!(dist.log_returns().cdf(0.0), dist.cdf(1.0));
    assert_eq!(dist.log_returns().density(1000.0), 0.0);
    Ok(())
}

#[test]
fn inverse_parity_and_strike_density_moments() -> Result<()> {
    let surface = unfold(&load_fixture("syn_crypto_inverse_pure"))?.surface;
    for expiry in surface.expiries() {
        let (f, dist) = (expiry.forward(), expiry.distribution());
        for k in [0.8 * f, f, 1.2 * f] {
            let call = expiry.european_price(Call, k)?;
            let put = expiry.european_price(Put, k)?;
            assert_close(call - put, 1.0 - k / f, 1e-12);
        }
        // On a log-strike grid the quote-currency forward measure gives E[K / F] = 1.
        let (mut mass, mut mean) = (0., 0.);
        let step = 0.0001;
        for i in -80_000..80_000 {
            let t = (f64::from(i) + 0.5) * step;
            let (k, _, weight) = density_sample(dist, Some(f), t, step);
            assert!(weight >= 0.0, "{k} {weight}");
            mass += weight;
            mean += weight * k / f;
        }
        assert_close(mass, 1.0, 1e-5);
        assert_close(mean, 1.0, 1e-5);
    }
    Ok(())
}

#[test]
fn log_power_probabilities_resolve_subnormal_and_zero_ratios() -> Result<()> {
    let k = 0.01;
    let surface = power(k)?;
    let log = surface.expiry(0).unwrap().distribution().log_returns();
    // The fixture adds this power wing to a triangle of unit mass.
    let wing = (1. + k) * 1e-8 / 0.25;
    let cdf = |y: f64| wing / (1. + wing) * (k * (y - 0.25_f64.ln())).exp();
    for y in [-745., -746., -800.] {
        check_relative(log.cdf(y), cdf(y), 1e-12);
        assert_close(log.prob_above(y), 1. - cdf(y), 1e-15);
        check_relative(log.density(y), k * cdf(y), 1e-12);
    }
    for (lo, hi) in [(-746., -745.), (-800., -746.), (-800., -800. + 1e-9)] {
        let mass = -cdf(hi) * (k * (lo - hi)).exp_m1();
        check_relative(log.prob_between(lo, hi), mass, 1e-12);
    }
    let (lo, hi) = (-800., -746.);
    let band = log.condition(lo..hi)?;
    let median = hi + ((cdf(lo) / cdf(hi) + 1.) / 2.).ln() / k;
    assert_close(band.quantile(0.5).unwrap(), median, 1e-11);
    assert_close(band.cdf(median), 0.5, 1e-12);
    let density = |x| k * cdf(x) / (cdf(hi) - cdf(lo));
    assert_relative_eq!(band.density(median), density(median), max_relative = 1e-12);
    let ratios = band.normalized();
    assert_eq!(ratios.quantile(0.5), None);
    // Both endpoints round to zero, but every retained ratio is positive.
    assert!(ratios.condition(..0.).is_err(), "{ratios:?}");
    assert!(ratios.condition(..=0.).is_err(), "{ratios:?}");
    assert!(ratios.condition(-1. ..0.).is_err(), "{ratios:?}");
    let positive = ratios.condition((Excluded(0.), Unbounded))?.log_returns();
    assert_relative_eq!(positive.density(lo), density(lo), max_relative = 1e-12);
    // Both ends project to the same nonzero subnormal ratio.
    let narrow = log.condition(-745.0..-744.8)?;
    assert_close(narrow.expectation(|y| y)?, narrow.mean()?, 1e-10);

    // Recomputing lo as hi - (hi - lo) moves it left one float. No new panel should appear.
    let (lo, hi) = (-3.9, -1.7);
    let band = log.condition(lo..hi)?;
    let whole = band.expectation_with(Options::with_breaks(&[lo]), |_| 1.)?;
    assert_close(whole.value, 1., 1e-12);

    let (lo, cut, hi) = (-744.8, -744.6, f64::from_bits(1).ln());
    let band = log.condition(lo..hi)?;
    let digital = band.expectation_with(Options::with_breaks(&[cut]), |y| f64::from(y < cut))?;
    let expected = (k * (cut - lo)).exp_m1() / (k * (hi - lo)).exp_m1();
    assert_close(digital.value, expected, 1e-12);
    Ok(())
}

fn contracted_log(surface: &Surface, s: f64) -> Result<Distribution<'_>> {
    let short = surface.interpolate_expiry(surface.maturities()[0] * s * s)?;
    Ok(short.distribution().log_returns())
}

#[test]
fn short_expiry_distinguishes_log_returns_that_exponentiate_to_one() -> Result<()> {
    let surface = restore(&triangle())?;
    let s = 1e-16;
    let log = contracted_log(&surface, s)?;
    // For the triangle Z, ln E[Z^s] / s equals E[ln Z] to working precision.
    // Map Z = 1.25, where the remaining triangle has area 1/8 and height 1.
    let mean = 0.5 * 0.5_f64.ln() + 4.5 * 1.5_f64.ln() - 1.5;
    let y = s * (1.25_f64.ln() - mean);
    assert_eq!(y.exp(), 1.);
    assert_close(log.cdf(y), 0.875, 1e-12);
    assert_close(s * log.density(y), 1.25, 1e-12);
    let start = -s * mean;
    assert_close(log.prob_between(start, y), 0.375, 1e-12);
    // The log density is proportional to Z (1.5 - Z) on this falling span.
    let falling = s * (1.125_f64.ln() - mean);
    assert_eq!(log.condition(falling..=y)?.mode()?, Some(falling));
    let band = log.condition(start..y)?;
    let q = band.quantile(0.5).unwrap();
    assert_close(band.cdf(q), 0.5, 1e-12);

    // On the rising span, integrate the triangle up to a log payoff jump.
    let (lo, cut, hi) = (-1e-17, -4e-18, 0.);
    assert_eq!(log.condition(lo..=hi)?.mode()?, Some(hi));
    let cdf = |x: f64| 2. * ((x / s + mean).exp() - 0.5).powi(2);
    let band = log.condition(lo..hi)?;
    let digital = band.expectation_with(Options::with_breaks(&[cut]), |x| f64::from(x < cut))?;
    let expected = (cdf(cut) - cdf(lo)) / (cdf(hi) - cdf(lo));
    assert_close(digital.value, expected, 1e-12);
    Ok(())
}

#[test]
fn contracted_break_at_a_spline_knot_stays_between_spans() -> Result<()> {
    let surface = restore(&triangle())?;
    let log = contracted_log(&surface, 0.99)?;
    // Both log neighbors of the peak map back to the triangle's central knot.
    let knot = log.mode()?.unwrap();
    let above = libm::nextafter(knot, f64::INFINITY);
    let breaks = [knot];
    let options = Options::with_breaks(&breaks);
    for (lo, hi, expected) in [
        (-0.3, above, 1.),
        (libm::nextafter(knot, f64::NEG_INFINITY), 0.3, 0.),
    ] {
        let digital = log.condition(lo..hi)?.expectation_with(options, |y| {
            assert_ne!(y, knot);
            f64::from(y < knot)
        })?;
        assert_close(digital.value, expected, 1e-12);
    }
    // Clipping must still reject distinct cuts that project to the same knot.
    let band = log.condition(-0.3..libm::nextafter(above, f64::INFINITY))?;
    let cuts = [knot, above];
    let options = Options::with_breaks(&cuts);
    let result = band.expectation_with(options, |_| unreachable!());
    assert_eq!(result.unwrap_err().kind(), InvalidInput);
    Ok(())
}

#[test]
fn contracted_power_mean_stays_inside_the_log_condition() -> Result<()> {
    let (k, s) = (0.01, 1e-16);
    let surface = power(k)?;
    let (lo, hi) = (-2e-16, -1.5e-16);
    let band = contracted_log(&surface, s)?.condition(lo..=hi)?;
    let mean = band.mean()?;
    assert!(lo < mean && mean < hi, "{mean}");
    // On this wing the distance below hi is a truncated exponential of rate k / s.
    let width = hi - lo;
    let expected = hi - s / k + width / (width * k / s).exp_m1();
    check_relative(mean, expected, 1e-12);
    Ok(())
}

#[test]
fn narrow_log_condition_preserves_quantile_order() -> Result<()> {
    let surface = power(1e-6)?;
    let lo = -800_f64;
    let hi = lo + 1e-11;
    let log = surface.expiry(0).unwrap().distribution().log_returns();
    let band = log.condition(lo..hi)?;
    // Over this width the power density is constant to working precision.
    for p in [0.25, 0.5, 0.75] {
        let q = band.quantile(p).unwrap();
        assert_close(q, lo + p * (hi - lo), f64::EPSILON * lo.abs());
    }
    Ok(())
}
