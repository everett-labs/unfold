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

//! Explicit payoff boundaries, requested accuracy and strict callback budgets.

use approx::assert_abs_diff_eq;
use approx::assert_relative_eq;
use serde_json::json;
use tests_integration::snapshot::linear;
use tests_integration::snapshot::power;
use tests_integration::snapshot::restore;
use tests_integration::snapshot::tiny_exponential;
use tests_integration::snapshot::triangle;
use tests_integration::snapshot::triangle_pair;
use unfold_core::Distribution;
use unfold_core::ErrorKind::InvalidInput;
use unfold_core::ErrorKind::SolverFailure;
use unfold_core::ExpectationOptions as Options;
use unfold_core::Surface;

fn normalized(surface: &Surface) -> Distribution<'_> {
    surface.expiry(0).unwrap().distribution().normalized()
}

fn options(breaks: &[f64]) -> Options<'_> {
    Options::with_breaks(breaks)
}

#[test]
fn invalid_controls_and_collapsed_log_breaks_reject_before_sampling() -> unfold_core::Result<()> {
    assert_eq!(Options::with_breaks(&[]), Options::default());
    let surface = restore(&triangle())?;
    let log = normalized(&surface).log_returns().condition(-1. ..=1.)?;
    let base = options(&[]);
    let invalid = |o: Options| {
        assert_eq!(o.validate().unwrap_err().kind(), InvalidInput);
        let err = log.expectation_with(o, |_| panic!()).unwrap_err();
        assert_eq!(err.kind(), InvalidInput);
    };
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.] {
        invalid(Options {
            rel_tol: bad,
            ..base
        });
        invalid(Options {
            abs_tol: Some(bad),
            ..base
        });
        if !bad.is_finite() {
            invalid(options(&[1000., bad]));
        }
    }
    invalid(Options {
        max_evaluations: 0,
        ..base
    });
    for abs_tol in [None, Some(0.)] {
        let floor = Options {
            rel_tol: 50. * f64::EPSILON,
            abs_tol,
            ..base
        };
        floor.validate()?;
        invalid(Options {
            rel_tol: 49. * f64::EPSILON,
            ..floor
        });
    }
    // The first pair rounds to the same interior ratio. The singleton rounds to the knot at one.
    for cuts in [&[1e-6, 1e-6 + 1e-17][..], &[1e-18]] {
        let err = log
            .expectation_with(options(cuts), |_| panic!())
            .unwrap_err();
        assert_eq!(err.kind(), InvalidInput);
    }
    let x = 1.1_f64;
    let adjacent = [x, f64::from_bits(x.to_bits() + 1)];
    let err = log
        .normalized()
        .expectation_with(options(&adjacent), |_| panic!())
        .unwrap_err();
    assert_eq!(err.kind(), SolverFailure);
    Ok(())
}

fn digital(d: Distribution, k: f64) -> unfold_core::Result<()> {
    let result = d.expectation_with(options(&[k]), |x| {
        assert_ne!(x, k);
        f64::from(x > k)
    })?;
    assert_relative_eq!(result.value, d.prob_above(k), max_relative = 1e-10);
    Ok(())
}

#[test]
fn declared_cuts_resolve_digitals_narrow_corridors_and_spreads() -> unfold_core::Result<()> {
    let surface = restore(&triangle())?;
    let d = normalized(&surface);
    let (a, b) = (1.1234, 1.1235);
    digital(d, a)?;
    let corridor = |x| f64::from(a < x && x < b);
    let clean = d.expectation_with(options(&[a, b]), corridor)?;
    assert_relative_eq!(clean.value, d.prob_between(a, b), max_relative = 1e-10);
    let noisy = &[b, -1., a, -0., 0., b, 1000.];
    assert_eq!(d.expectation_with(options(noisy), corridor)?, clean);

    let k = 1.3421;
    let spread = |x: f64| (x - a).max(0.) - (x - k).max(0.);
    let split = d.expectation_with(options(&[k, a]), spread)?;
    let adaptive = d.expectation_with(options(&[]), spread)?;
    let call = |x: f64| 2. * (1.5 - x).powi(3) / 3.;
    assert_abs_diff_eq!(split.value, call(a) - call(k), epsilon = 1e-14);
    assert!(
        split.evaluations * 4 < adaptive.evaluations,
        "{split:?} {adaptive:?}"
    );

    let log = d.log_returns().condition(-1. ..=1.)?;
    let payoff = |x| f64::from(x > 0.);
    let plain = log.expectation_with(options(&[0.]), payoff)?;
    let extra = options(&[1000., -0., 0., -1000.]);
    assert_eq!(log.expectation_with(extra, payoff)?, plain);
    Ok(())
}

#[test]
fn conditioning_and_knot_boundaries_remain_open_to_the_callback() -> unfold_core::Result<()> {
    let surface = restore(&triangle())?;
    let d = normalized(&surface).condition(0.73..=1.28)?;
    let cuts = [0.73, 0.913, 1., 1.28];
    let result = d.expectation_with(options(&cuts), |x| {
        assert!(!cuts.contains(&x) && 0.73 < x && x < 1.28, "{x}");
        f64::from(x > cuts[1])
    })?;
    assert_abs_diff_eq!(result.value, d.prob_above(cuts[1]), epsilon = 1e-14);
    Ok(())
}

#[test]
fn rounded_power_nodes_stay_on_the_declared_side() -> unfold_core::Result<()> {
    let mut wire = triangle();
    wire["spot"] = json!(10.);
    let row = &mut wire["expiries"][0];
    linear(row, 10., 1.);
    row["left_tail_put"] = json!(1e-8);
    let surface = restore(&wire)?;
    let d = surface.expiry(0).unwrap().distribution().condition(..2.5)?;
    // The reconstructed lower price rounds down. A node strictly inside that
    // projection can still equal the declared strike.
    let cuts = [2.02, 2.02 + 2_f64.powi(-19)];
    let result = d.expectation_with(options(&cuts), |x| {
        assert!(!cuts.contains(&x), "{x}");
        f64::from(x > cuts[0])
    })?;
    assert_abs_diff_eq!(result.value, 1. - cuts[0] / 2.5, epsilon = 1e-13);
    Ok(())
}

#[test]
fn shallow_power_digitals_remain_open_near_geometric_joins() -> unfold_core::Result<()> {
    let surface = power(0.35)?;
    let d = normalized(&surface).condition(..0.25)?;
    let strike = |y: f64| 0.25 * y.exp();
    for y in [-1., -2., -1. + 1e-14] {
        digital(d, strike(y))?;
    }
    digital(d.condition(strike(-1.)..)?, 0.125)
}

#[test]
fn narrow_log_corridors_preserve_both_wing_probabilities() -> unfold_core::Result<()> {
    for (surface, a) in [(power(2.)?, -2.), (tiny_exponential()?, 1.)] {
        let d = normalized(&surface).log_returns();
        let b = a + 1e-7;
        let result = d.expectation_with(options(&[a, b]), |x| f64::from(a < x && x < b))?;
        // prob_between rounds both log bounds to ratios before subtracting.
        assert_relative_eq!(
            result.value,
            d.prob_between(a, b),
            epsilon = 0.,
            max_relative = 2. * f64::EPSILON / (b - a)
        );
    }
    Ok(())
}

#[test]
fn each_component_resolves_the_same_cut_in_its_own_domain() -> unfold_core::Result<()> {
    let (mut wire, t) = triangle_pair();
    for row in wire["expiries"].as_array_mut().unwrap() {
        row["controls"][6] = json!(1e-9);
        row["left_tail_put"] = json!(1e-9);
    }
    wire["expiries"][1]["right_tail_lambda"] = json!(2.);
    let surface = restore(&wire)?;
    let mix = surface.interpolate_expiry(1.5 * t)?.distribution();
    // At 1.85 the first component is exponential, the second still linear.
    digital(mix.normalized(), 1.85)?;
    let early = surface.interpolate_expiry(t / 4.)?;
    let short = early.distribution();
    for k in [0.4_f64, 1.1, 1.45] {
        digital(short.normalized(), k)?;
        digital(short.log_returns(), k.ln())?;
    }
    digital(short, 0.4 * early.forward())?;
    // Opposite log endpoints both round to a ratio of one.
    let log = short.log_returns();
    digital(log.condition(..=-1e-20)?, -1e-20)?;
    digital(log.condition(1e-20..)?, 1e-20)?;
    Ok(())
}

#[test]
fn tiny_rising_spline_retains_conditional_mass() -> unfold_core::Result<()> {
    let mut wire = triangle();
    wire["expiries"][0]["controls"][6] = json!(1e-308);
    let surface = restore(&wire)?;
    let d = normalized(&surface);
    // Density rises from zero, so the first fraction u of the width carries mass u².
    let u = 2_f64.powi(-34);
    let cut = 1.5 + 0.25 * u;
    let result = d
        .condition(1.5..1.75)?
        .expectation_with(options(&[cut]), |x| f64::from(x < cut))?;
    assert_relative_eq!(result.value, u * u, epsilon = 0., max_relative = 1e-12);
    let local = d.expectation_with(options(&[1.5, cut]), |x| {
        if 1.5 < x && x < cut { 1e300 } else { 0. }
    })?;
    let expected = 1e300 * d.prob_between(1.5, 1.75) * u * u;
    assert_relative_eq!(local.value, expected, epsilon = 0., max_relative = 1e-12);
    Ok(())
}

#[test]
fn remote_breaks_retain_conditional_survival() -> unfold_core::Result<()> {
    let rate = 4.;
    let surface = tiny_exponential()?;
    let bond = normalized(&surface).expectation_with(options(&[177.]), |_| 1.)?;
    assert_abs_diff_eq!(bond.value, 1., epsilon = 1e-12);
    let low = 1.75 + (1e287_f64).ln() / rate;
    let tail = normalized(&surface).condition(low..)?;
    let cut = low + 100. / rate;
    let result = tail.expectation_with(options(&[cut]), |x| if x > cut { 1e44 } else { 0. })?;
    assert_relative_eq!(result.value, 1e44 * (-100_f64).exp(), max_relative = 1e-12);
    for rel_tol in [0., 1e-300] {
        let absolute = Options {
            rel_tol,
            abs_tol: Some(1e-6),
            ..options(&[])
        };
        let mut calls = 0;
        let mean = tail.expectation_with(absolute, |x| {
            calls += 1;
            x - low
        })?;
        assert_abs_diff_eq!(mean.value, rate.recip(), epsilon = 1e-6);
        assert_eq!(calls, mean.evaluations);
        assert!((0. ..=1e-6).contains(&mean.estimated_abs_error), "{mean:?}");
    }
    Ok(())
}

#[test]
fn remote_strikes_retain_finite_payoffs_and_expose_divergence() -> unfold_core::Result<()> {
    // Rescale the triangle around one so the right wing starts at 1.1.
    let mut wire = triangle();
    let row = &mut wire["expiries"][0];
    let scale = 0.1 / 0.75;
    let h = 0.5 * scale;
    let rate = 200.;
    row["breakpoints"] = json!([0.9, 1. - h, 1., 1. + h, 1.1]);
    for control in row["controls"].as_array_mut().unwrap() {
        *control = json!(scale * control.as_f64().unwrap());
    }
    row["controls"][6] = json!(1e-20 / rate);
    row["right_tail_lambda"] = json!(rate);
    let surface = restore(&wire)?;
    let d = normalized(&surface);
    let config = options(&[1., 5.]);
    let spread = d.expectation_with(config, |x| (x - 1.).clamp(0., 4.))?;
    assert_abs_diff_eq!(spread.value, h / 6., epsilon = 1e-12);

    // Survival beyond 5 underflows, but its product with the payout does not.
    let decay = rate * (5. - 1.1);
    for payout in [1e300_f64, -1e300] {
        let result = d.expectation_with(config, |x| if x > 5. { payout } else { 0. })?;
        let expected = d.prob_above(1.1) * (payout.abs().ln() - decay).exp().copysign(payout);
        assert_relative_eq!(result.value, expected, epsilon = 0., max_relative = 1e-10);
    }
    // Shifting the exponent keeps the first samples finite but the integral still diverges.
    for shift in [0., 5.] {
        let growth = d.expectation_with(config, |x| {
            if x > 5. {
                (rate * (x - shift)).exp()
            } else {
                0.
            }
        });
        assert_eq!(growth.unwrap_err().kind(), SolverFailure);
    }
    Ok(())
}

#[test]
fn finite_log_and_price_breaks_survive_ratio_overflow() -> unfold_core::Result<()> {
    let mut wire = triangle();
    let forward = 1e-200;
    wire["spot"] = json!(forward);
    let row = &mut wire["expiries"][0];
    linear(row, forward, 1.);
    row["controls"][6] = json!(1e-9);
    let rate = 1e-309_f64;
    row["right_tail_lambda"] = json!(rate);
    let surface = restore(&wire)?;
    // Include the preceding span because the wing alone has subnormal mass.
    let price = surface
        .expiry(0)
        .unwrap()
        .distribution()
        .condition(1.5 * forward..)?;
    let mass = price.normalized().prob_above(1.75);
    for (view, cut, decay) in [
        (price.log_returns(), 711., (rate.ln() + 711.).exp()),
        (price, 1e109, rate / forward * 1e109),
    ] {
        let result = view.expectation_with(options(&[cut]), |x| f64::from(x > cut))?;
        assert_relative_eq!(result.value / mass, (-decay).exp(), max_relative = 1e-10);
    }
    Ok(())
}

#[test]
fn default_accuracy_allows_one_subnormal_step_near_a_singularity() -> unfold_core::Result<()> {
    let surface = restore(&triangle())?;
    let (a, b) = (2_f64.powi(-42), 0.1);
    let d = normalized(&surface).condition(1. + a..1. + b)?;
    let tiny = 1e-318;
    let payoff = |x: f64| tiny * (x - 1.).powf(-0.8);
    // U = X - 1 has conditional density proportional to 1 - 2u on (a, b).
    let integral = |u: f64| u.powf(0.2) / 0.2 - 2. * u.powf(1.2) / 1.2;
    let expected = tiny * ((integral(b) - integral(a)) / ((b - a) * (1. - a - b)));
    assert_abs_diff_eq!(
        d.expectation(payoff)?,
        expected,
        epsilon = f64::from_bits(1)
    );
    let strict = Options {
        abs_tol: Some(0.),
        ..Default::default()
    };
    assert_eq!(
        d.expectation_with(strict, payoff).unwrap_err().kind(),
        SolverFailure
    );
    Ok(())
}

#[test]
fn absolute_accuracy_controls_shallow_power_moments() -> unfold_core::Result<()> {
    let k = 0.02;
    let surface = power(k)?;
    let d = normalized(&surface).condition(..0.25)?;
    for (scale, abs, rel_tol) in [(1e6, 1e-5, 0.), (1., 1e-6, 1e-14), (1., 1e-6, 1.2e-14)] {
        let config = Options {
            rel_tol,
            abs_tol: Some(abs),
            ..Default::default()
        };
        let result = d.expectation_with(config, |x| scale * (x / 0.25).powf(-0.019))?;
        assert_abs_diff_eq!(result.value, scale * k / (k - 0.019), epsilon = abs);
        assert!(
            (0. ..=abs).contains(&result.estimated_abs_error),
            "{result:?}"
        );
    }
    Ok(())
}

#[test]
fn explicit_tolerances_respect_cancellation_and_roundoff() -> unfold_core::Result<()> {
    let surface = restore(&triangle())?;
    let d = normalized(&surface);
    let hedge = |x| 6e6 * (x - 1.) + 1.;
    let base = options(&[]);
    let estimate = |abs_tol| d.expectation_with(Options { abs_tol, ..base }, hedge);
    assert_abs_diff_eq!(estimate(None)?.value, 1., epsilon = 1e-7);
    let result = estimate(Some(1e-7))?;
    assert_abs_diff_eq!(result.value, 1., epsilon = 1e-7);
    assert!(
        (1e-10..=1e-7).contains(&result.estimated_abs_error),
        "{result:?}"
    );
    for a in [1e-10, 0.] {
        assert_eq!(estimate(Some(a)).unwrap_err().kind(), SolverFailure);
    }
    Ok(())
}

#[test]
fn callback_budget_covers_initial_panels_and_adaptive_refinement() -> unfold_core::Result<()> {
    let surface = power(0.35)?;
    let ratio = |t: f64| 0.25 * (-t / 0.35).exp();
    let d = normalized(&surface).condition(ratio(0.9)..0.25)?;
    // This cut must leave both geometric joins at 0.35 and 0.70 in place.
    let cuts = [ratio(0.55)];
    let mut config = options(&cuts);
    let measure = |options| {
        let mut calls = 0;
        let result = d.expectation_with(options, |x| {
            calls += 1;
            (x - 0.13).abs()
        });
        (result, calls)
    };
    let (result, calls) = measure(config);
    assert_eq!(result?.evaluations, calls);
    for budget in [45, calls - 1] {
        config.max_evaluations = budget;
        let (result, used) = measure(config);
        assert_eq!(result.unwrap_err().kind(), SolverFailure);
        assert_eq!(used == 0, budget == 45, "{used} calls for budget {budget}");
        assert!(used <= budget, "{used} > {budget}");
    }
    Ok(())
}
