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

//! Payoff expectations respect coordinates, conditioning and integrability of every active tail.

use std::ops::Bound::Excluded;
use std::ops::Bound::Unbounded;

use approx::assert_relative_eq;
use approx::assert_ulps_eq;
use serde_json::json;
use tests_integration::assert_close;
use tests_integration::assert_invalid_query;
use tests_integration::check_relative;
use tests_integration::load_fixture;
use tests_integration::snapshot::normalized_at;
use tests_integration::snapshot::power;
use tests_integration::snapshot::restore;
use tests_integration::snapshot::rows;
use tests_integration::snapshot::tiny_exponential;
use tests_integration::snapshot::triangle;
use tests_integration::snapshot::triangle_pair;
use tests_integration::snapshot::triangle_snapshot;
use unfold_core::Distribution;
use unfold_core::ErrorKind::SolverFailure;
use unfold_core::ExpectationOptions as Options;
use unfold_core::Result;
use unfold_core::Surface;
use unfold_core::unfold;

fn exponential(forward: f64, rate: f64, premium: f64) -> Result<Surface> {
    let mut wire = triangle_snapshot(forward, 1., forward, [80., 120.]);
    let row = &mut rows(&mut wire)[0];
    row["controls"][6] = json!(premium);
    row["right_tail_lambda"] = json!(rate);
    restore(&wire)
}

fn scaled_power(forward: f64, k: f64) -> Result<Surface> {
    let mut wire = triangle_snapshot(forward, 1., forward, [80., 120.]);
    let row = &mut rows(&mut wire)[0];
    row["left_tail_alpha"] = json!(1. + k);
    row["left_tail_put"] = json!(1e-8);
    restore(&wire)
}

// Wings start at 1.75 and 2, decaying at rates 4 and 2 respectively.
fn overlapping_wings() -> (serde_json::Value, f64) {
    let (mut wire, t) = triangle_pair();
    for row in rows(&mut wire) {
        row["controls"][6] = json!(1e-9);
        row["left_tail_put"] = json!(1e-9);
    }
    wire["expiries"][1]["right_tail_lambda"] = json!(2.);
    (wire, t)
}

fn normalized(surface: &Surface) -> Distribution<'_> {
    surface.expiry(0).unwrap().distribution().normalized()
}

fn close(actual: f64, expected: f64) {
    assert_relative_eq!(actual, expected, epsilon = 1e-10, max_relative = 1e-9);
}

fn fails<T>(result: Result<T>) {
    assert_eq!(result.err().unwrap().kind(), SolverFailure);
}

#[test]
fn triangle_integrates_squares_and_centered_payoffs_in_each_view() -> Result<()> {
    let surface = restore(&triangle())?;
    let e = surface.expiry(0).unwrap();
    let d = e.distribution();
    let f = e.forward();
    let square = |x: f64| x * x;
    let second = 1. + square(0.5) / 6.;
    close(d.expectation(square)?, square(f) * second);
    close(d.normalized().expectation(square)?, second);
    // Twice integrate log² against the triangle's changes of slope.
    let g = |x: f64| square(x) / 2. * (square(x.ln()) - 3. * x.ln() + 3.5);
    let log_second = 4. * (g(0.5) - 2. * g(1.) + g(1.5));
    close(d.log_returns().expectation(square)?, log_second);

    let band = d.condition(f..)?.normalized().condition(0.75..1.25)?;
    // Conditional density proportional to 2 - 4u for u = x - 1 in [0, 1/4].
    close(band.expectation(|x| square(x - 1.))?, 5. / 288.);

    // At fair value the signed forward and delta-hedged call cancel.
    let hedged = |x: f64| (x - f).max(0.) - (x - f) / 2. - f / 12.;
    close(d.expectation(|x| x - f)?, 0.);
    close(d.expectation(hedged)?, 0.);
    Ok(())
}

#[test]
fn interpolated_expiries_recenter_contractions_and_normalize_blends() -> Result<()> {
    let (mut wire, t) = triangle_pair();
    let late = &mut wire["expiries"][1];
    late["breakpoints"] = json!([0.25, 0.4, 1., 1.6, 2.]);
    late["controls"] = json!([0.75, 0.7, 0.45, 0., 0., 0., 0.]);
    late["left_tail_put"] = json!(5e-7);
    let surface = restore(&wire)?;
    // Y = sqrt(X) / E[sqrt(X)], so E[Y²] = 1 / E[sqrt(X)]².
    let mean_root = 16. / 15. * (0.5_f64.powf(2.5) - 2. + 1.5_f64.powf(2.5));
    let d = normalized_at(&surface, t / 4.)?;
    close(d.expectation(|y| y * y)?, mean_root.powi(-2));

    let second = |h: f64| 1. + h * h / 6.;
    let extra = 2. * 5e-7 / 0.25; // Uniform on [0, 1/4].
    let later = (second(0.6) + extra * 0.25_f64.powi(2) / 3.) / (1. + extra);
    let d = normalized_at(&surface, 1.5 * t)?;
    close(d.expectation(|x| x * x)?, (second(0.5) + later) / 2.);
    Ok(())
}

#[test]
fn shallow_power_wing_preserves_log_payoffs_and_mass() -> Result<()> {
    let k = 0.03;
    let surface = power(k)?;
    let d = normalized(&surface).condition(..0.25)?;
    close(d.log_returns().expectation(|y| y)?, 0.25_f64.ln() - 1. / k);
    close(d.expectation(|_| 1.)?, 1.);
    close(d.expectation(|x| x / 0.25)?, k / (k + 1.));

    // A bounded payoff approaching zero moves away from its near-join value.
    let k = 0.02;
    let surface = power(k)?;
    let tail = normalized(&surface).condition(..0.25)?;
    for exponent in [0.001, 0.01, 0.03, 0.05] {
        let moment = tail.expectation(|x| (x / 0.25).powf(exponent))?;
        close(moment, k / (k + exponent));
    }
    for c in [-1e-8, 1e-8, -0.1, 0.1] {
        let shifted = tail.expectation(|x| 1. + c * (x / 0.25).powf(0.01))?;
        close(shifted, 1. + c * 2. / 3.);
    }
    // A price can remain representable after the ratio rounds to zero.
    let surface = scaled_power(1e100, 0.01)?;
    let e = surface.expiry(0).unwrap();
    let price = e.distribution().condition(..2.5e99)?;
    close(price.expectation(|_| 1.)?, 1.);
    fails(price.normalized().expectation(|_| 1.));
    Ok(())
}

#[test]
fn shallow_power_wing_resolves_small_payoffs_added_to_a_constant() -> Result<()> {
    let (b, k) = (0.25_f64, 0.02);
    let surface = power(k)?;
    let tail = normalized(&surface).condition(..b)?;
    // T = ln(b / X) is exponential with rate k, so ln X = ln b - T.
    let mean = b.ln() - 1. / k;
    assert_ulps_eq!(
        tail.expectation(|x| 1. + 1e-14 * (x / b).powf(0.001))?,
        1. + 1e-14 * k / (k + 0.001)
    );
    for p in [0.01, 0.015] {
        for c in [1e-8, 1e-12] {
            let value = tail.expectation(|x| 1. + c * (x / b).powf(-p))?;
            assert_ulps_eq!(value, 1. + c * k / (k - p));
        }
    }
    let linear = tail.expectation(|x| 1. - 1e-8 * x.ln())?;
    assert_close(linear, 1. - 1e-8 * mean, 1e-12);
    let square = tail.expectation(|x| 1. + 1e-10 * x.ln().powi(2))?;
    assert_close(square, 1. + 1e-10 * (mean.powi(2) + k.powi(-2)), 1e-12);
    let (sin, cos) = b.ln().sin_cos();
    let oscillating = tail.expectation(|x| 1. + 1e-8 * x.ln().sin())?;
    let expected = 1. + 1e-8 * k * (k * sin - cos) / (1. + k * k);
    assert_close(oscillating, expected, 1e-12);
    // Cancellation can make the signed endpoint integral smaller than its error.
    let (w, phase) = (0.05, 0.5_f64);
    let sine = k * (k * phase.sin() - w * phase.cos()) / (k * k + w * w);
    assert_ulps_eq!(
        tail.expectation(|x| 1. + 1e-12 * (w * (x / b).ln() + phase).sin())?,
        1. + 1e-12 * sine
    );
    Ok(())
}

#[test]
fn shallow_power_moments_survive_local_cancellation() -> Result<()> {
    let surface = power(0.02)?;
    let tail = normalized(&surface).condition(..0.25)?;
    // U = (X / b)^k is uniform. Subtract the mean of sqrt(U) on the
    // deepest eighth of the probability remaining after log offset 0.64.
    let c = 2. / 3. * (0.125 * (-0.64_f64).exp()).sqrt();
    let shifted = tail.expectation(|x| (x / 0.25).powf(0.01) - c)?;
    close(shifted, 2. / 3. - c);
    let tiny = tail.expectation(|x| 1e-315 * ((x / 0.25).powf(0.01) - c))?;
    assert_close(tiny, 1e-315 * (2. / 3. - c), f64::from_bits(1));
    Ok(())
}

#[test]
fn shallow_power_moments_retain_subnormal_precision() -> Result<()> {
    let k = 0.02;
    let surface = power(k)?;
    let tail = normalized(&surface).condition(..0.25)?;
    let tiny = 1e-315;
    for p in [0.001, 0.01, 0.07, 0.1, 0.5] {
        let moment = tail.expectation(|x| tiny * (x / 0.25).powf(p))?;
        assert_close(moment, tiny * (k / (k + p)), f64::from_bits(1));
    }
    Ok(())
}

#[test]
fn shallow_power_wing_rejects_harmonic_growth_even_away_from_the_join() -> Result<()> {
    let surface = power(0.02)?;
    let d = normalized(&surface);
    // With t = -ln(x / b), the singular term integrates as dt / t even for t >= ln 2.
    for upper in [0.125, 0.25] {
        let tail = d.condition(..upper)?;
        for (bond, c) in [(1., 1e-14), (1., 1e-16), (1e-315, 3e-9)] {
            for sign in [-1., 1.] {
                fails(tail.expectation(|x| {
                    let u = x / 0.25;
                    bond * (1. + sign * c * u.powf(-0.02) / u.ln().abs())
                }));
            }
        }
    }
    Ok(())
}

#[test]
fn power_wing_distinguishes_integrable_and_divergent_singularities() -> Result<()> {
    let b = 0.25;
    for (k, truncated) in [
        (2., None),
        (1.1, None),
        (1., Some(4_f64.ln() / (0.75 * b))),
        (0.5, Some(2. / b)),
    ] {
        let surface = power(k)?;
        let e = surface.expiry(0).unwrap();
        let d = normalized(&surface);
        if let Some(expected) = truncated {
            fails(d.condition(..b)?.expectation(f64::recip));
            close(d.condition(b / 4. ..b)?.expectation(f64::recip)?, expected);
        } else {
            let tail = e.distribution().condition(..b * e.forward())?;
            close(tail.expectation(f64::ln)?, (b * e.forward()).ln() - 1. / k);
            close(tail.normalized().expectation(f64::ln)?, b.ln() - 1. / k);
            let inverse = tail.normalized().expectation(f64::recip)?;
            close(inverse, k / (b * (k - 1.)));
        }
    }
    Ok(())
}

#[test]
fn deep_otm_payoffs_retain_their_wing_premiums() -> Result<()> {
    let (a, rate) = (1.75, 4.);
    let surface = tiny_exponential()?;
    let tail = normalized(&surface).condition(a..)?;
    // Near the second deepest node, moving the kink slightly can push
    // the proposed substitution past the range of representable samples.
    let strikes = [6., 6.5, 7., 7.5, 8.5, 9., 10., 12.];
    for strike in strikes.into_iter().chain([13.251_270_777, 13.251_270_8]) {
        let call = tail.expectation(|x| (x - strike).max(0.))?;
        let expected = (-rate * (strike - a)).exp() / rate;
        check_relative(call, expected, 1e-9);
    }

    let (b, k) = (0.25, 4.);
    let surface = power(k)?;
    let tail = normalized(&surface).condition(..b)?;
    for strike in [0.0002, 0.0001] {
        let put = tail.expectation(|x| (strike - x).max(0.))?;
        let expected = strike * (strike / b).powf(k) / (k + 1.);
        check_relative(put, expected, 1e-9);
    }
    Ok(())
}

#[test]
fn deep_otm_options_can_be_added_to_a_bond() -> Result<()> {
    let (a, rate) = (1.75, 4.);
    let surface = tiny_exponential()?;
    let tail = normalized(&surface).condition(a..)?;
    let call = |x: f64| (x - 15.).max(0.);
    let survival = (-rate * (15. - a)).exp();
    for c in [1e-4, -1e-4, 1e-6, 1e-10, 1e-15] {
        let value = tail.expectation(|x| 1. + c * call(x))?;
        assert_ulps_eq!(value, 1. + c * survival / rate);
    }
    let tiny = tail.expectation(|x| 1e-315 * (1. + 1e-4 * call(x)))?;
    assert_close(
        tiny,
        1e-315 * (1. + 1e-4 * survival / rate),
        f64::from_bits(1),
    );
    let large = tail.expectation(|x| 10_000. + call(x))?;
    assert_ulps_eq!(large, 10_000. + survival / rate);
    let square = tail.expectation(|x| 1. + 1e-6 * call(x).powi(2))?;
    assert_ulps_eq!(square, 1. + 1e-6 * survival * 2. / rate.powi(2));

    // Below strike, ln(1 + exp(z)) <= exp(z), above it <= z + ln(2).
    // Integrating these bounds gives a premium below one ULP of the bond.
    let smooth = tail.expectation(|x| {
        let z = 10. * (x - 15.);
        1. + 1e-6 * if x > 20. { z } else { z.exp().ln_1p() }
    })?;
    assert_ulps_eq!(smooth, 1.);

    let (b, k, strike) = (0.25, 16., 0.0096);
    let surface = power(k)?;
    let tail = normalized(&surface).condition(..b)?;
    let put = tail.expectation(|x| 1. + 1e-4 * (strike - x).max(0.))?;
    assert_ulps_eq!(put, 1. + 1e-4 * strike * (strike / b).powf(k) / (k + 1.));
    Ok(())
}

#[test]
fn bounded_call_spread_integrates_alone_and_with_a_bond() -> Result<()> {
    let (a, rate, width) = (1.75, 4., 0.001);
    let surface = tiny_exponential()?;
    let tail = normalized(&surface).condition(a..)?;
    let spread = |x: f64| {
        let y = (x - 15.).max(0.);
        y / (width + y)
    };
    // Conditional on exercise, Y is exponential. E[width / (width + Y)] = z exp(z) E1(z).
    let z: f64 = rate * width;
    let euler_gamma = 0.577_215_664_901_532_9;
    let e1 = -euler_gamma - z.ln() + z - z.powi(2) / 4. + z.powi(3) / 18.;
    let premium = (-rate * (15. - a)).exp() * (1. - z * z.exp() * e1);
    check_relative(tail.expectation(spread)?, premium, 1e-9);
    assert_ulps_eq!(tail.expectation(|x| 1. + spread(x))?, 1. + premium);
    Ok(())
}

#[test]
fn bounded_oscillations_integrate_on_the_exponential_wing() -> Result<()> {
    let (a, rate, frequency) = (1.75, 4., 10.);
    let surface = tiny_exponential()?;
    let tail = normalized(&surface).condition(a..)?;
    let cosine = tail.expectation(|x| (frequency * x).cos())?;
    let (sin, cos) = (frequency * a).sin_cos();
    let expected = rate * (rate * cos - frequency * sin) / (rate * rate + frequency * frequency);
    close(cosine, expected);
    assert_close(
        tail.expectation(|x| 1. + 1e-10 * (frequency * x).cos())?,
        1. + 1e-10 * expected,
        1e-12,
    );
    let sine = rate * (rate * a.sin() + a.cos()) / (rate * rate + 1.);
    assert_ulps_eq!(
        tail.expectation(|x| 1. + 1e-15 * x.sin())?,
        1. + 1e-15 * sine,
        max_ulps = 2
    );
    Ok(())
}

#[test]
fn oscillations_cannot_hide_nondecaying_exponential_growth() -> Result<()> {
    let surface = tiny_exponential()?;
    let d = normalized(&surface);
    fails(d.expectation(|x| 1. + 1e-25 * (1. + (10. * x).sin()) * (4. * x).exp()));
    // Troughs at the deepest samples can shift the visible peak farther toward the join.
    let tail = d.condition(1.75..)?;
    for (w, c) in [(10., 1e-28), (1., 1e-29)] {
        fails(tail.expectation(|x| 1. + c * (1. + (w * x).sin()) * (4. * x).exp()));
    }
    for c in [1e-19, 1e-20, 1e-23] {
        fails(tail.expectation(|x| 1. + c * (x - 16.82).sin().powi(2) * (4. * x).exp()));
    }
    fails(tail.expectation(|x| 1. + 1e-20 * (0.875 * (x - 16.82)).sin().powi(4) * (4. * x).exp()));
    Ok(())
}

#[test]
fn tiny_exponential_wing_distinguishes_growth_from_divergence() -> Result<()> {
    let (a, rate) = (1.75, 4.);
    let surface = tiny_exponential()?;
    let d = normalized(&surface);
    let tail = d.condition(a..)?;
    close(tail.expectation(|x| (a - x).max(0.))?, 0.);
    for c in [0.5 * rate, 0.9 * rate] {
        let mgf = tail.expectation(|x| (c * x).exp())?;
        close(mgf, (c * a).exp() * rate / (rate - c));
    }
    for c in [1e-20, 1e-25] {
        let value = tail.expectation(|x| 1. + c * (3.9 * (x - a)).exp())?;
        assert_ulps_eq!(value, 1. + c * rate / (rate - 3.9));
    }
    // The transformed density can underflow before multiplying by the payoff.
    let slow = tail.expectation(|x| (0.993 * rate * (x - a) - 300.).exp())?;
    check_relative(slow, (-300_f64).exp() / 0.007, 1e-9);
    // In probability space this is almost flat except close to the finite cutoff.
    let capped = tail.condition(..a + 16.)?;
    let growth = capped.expectation(|x| (3. * (x - a)).exp())?;
    close(growth, 4. * (-16_f64).exp_m1() / (-64_f64).exp_m1());
    let tenth = tail.expectation(|x| (x - a).powi(10))?;
    close(tenth, 3_628_800. / rate.powi(10));
    for sign in [-1., 1.] {
        fails(d.expectation(|x| sign * (rate * x).exp()));
        fails(d.expectation(|x| 1. + sign * 1e-30 * (rate * x).exp()));
        for c in [1e-15, 1e-24] {
            fails(d.expectation(|x| 1. + sign * c * (rate * x).exp() / x));
        }
        for c in [1e-16, 1e-30] {
            fails(d.expectation(|x| 1. + sign * c * x.cos().powi(2) * (rate * x).exp()));
        }
        close(
            d.expectation(|x| 1. + sign * 1e-24 * (0.9 * rate * x).exp())?,
            1.,
        );
    }
    fails(d.expectation(|x| x.sin() * (rate * x).exp()));
    fails(d.expectation(|x| x.cos().powi(2) * (rate * x).exp()));
    fails(d.expectation(|x| (rate * x).exp() / x));
    for coefficient in [1e-5, 1e-12, 1e-16, 1e-24, -1e-29] {
        fails(d.expectation(|x| 1. + coefficient * (rate * x).exp()));
    }
    Ok(())
}

#[test]
fn tiny_power_wing_rejects_harmonic_and_oscillating_singularities() -> Result<()> {
    let mut wire = triangle();
    wire["expiries"][0]["left_tail_put"] = json!(1e-20 * 0.25 / 2.);
    let surface = restore(&wire)?;
    // Keep the singularity at x = 1 outside the interval, with some body mass retained.
    let d = normalized(&surface).condition(..0.75)?;
    fails(d.expectation(|x| 1. / (x * x.ln().abs())));
    fails(d.expectation(|x| x.ln().sin() / x));
    for sign in [-1., 1.] {
        fails(d.expectation(|x| 1. + sign * 1e-13 / (x * x.ln().abs())));
    }
    Ok(())
}

#[test]
fn vanishing_tail_samples_preserve_subnormal_constants() -> Result<()> {
    let surface = tiny_exponential()?;
    let d = normalized(&surface);
    let tiny = 1e-322;
    assert_close(d.expectation(|_| tiny)?, tiny, f64::from_bits(1));
    let tail = d.condition(1.75..)?;
    assert_close(tail.expectation(|_| tiny)?, tiny, f64::from_bits(1));
    close(d.expectation(|x| if x < 1.5 { 1. } else { tiny })?, 1.);
    // Every weighted panel can round to zero before the sum is formed.
    let fitted = unfold(&load_fixture("ext_bimodal_event"))?.surface;
    let d = normalized(&fitted);
    let tiny = f64::from_bits(3);
    assert_eq!(d.expectation(|_| tiny)?, tiny);
    Ok(())
}

#[test]
fn remote_finite_cutoff_avoids_excessive_refinement() -> Result<()> {
    // The steep wing forces more widely spaced nodes to keep prices distinct.
    for rate in [4., 1e12] {
        let surface = exponential(100., rate, 1e-20 / rate)?;
        let d = normalized(&surface);
        let mut calls = 0;
        let mass = d.condition(1.75..1.75 + 740. / rate)?.expectation(|_| {
            calls += 1;
            1.
        })?;
        close(mass, 1.);
        assert!(calls < 100, "rate {rate} required {calls} samples");
    }
    Ok(())
}

#[test]
fn zero_mass_spline_and_power_slivers_skip_the_payoff() -> Result<()> {
    let mut wire = triangle();
    let row = &mut wire["expiries"][0];
    row["controls"][6] = json!(f64::from_bits(1));
    row["left_tail_alpha"] = json!(1.03);
    row["left_tail_put"] = json!(f64::from_bits(1));
    let surface = restore(&wire)?;
    let band = normalized(&surface).condition(..1.5 + 1. / 32.)?;
    let mass = band.expectation(|x| {
        assert!(x < 1.5, "sampled zero-mass sliver at {x}");
        1.
    })?;
    close(mass, 1.);
    Ok(())
}

#[test]
fn clipped_mass_can_vanish_but_structural_mass_must_be_representable() -> Result<()> {
    // A log sample can survive an overflowing ratio if the wing mass is representable.
    let surface = exponential(100., 1e-309, 1e-9)?;
    let d = surface.expiry(0).unwrap().distribution();
    close(d.log_returns().expectation(|_| 1.)?, 1.);
    close(d.normalized().condition(0.5..2.)?.expectation(|_| 1.)?, 1.);
    fails(d.normalized().expectation(|_| 1.));

    // A positive premium whose mass underflows cannot be treated as an empty wing.
    let surface = exponential(100., 1e-200, 1e-200)?;
    let d = surface.expiry(0).unwrap().distribution();
    fails(d.expectation(|_| 1.));
    close(d.normalized().condition(..1.5)?.expectation(|_| 1.)?, 1.);
    let short = surface.interpolate_expiry(surface.expiry(0).unwrap().maturity() / 4.)?;
    fails(short.distribution().expectation(|_| 1.));
    Ok(())
}

#[test]
fn only_a_slower_wing_can_cover_unbounded_underflow() -> Result<()> {
    let (mut wire, t) = triangle_pair();
    let rows = rows(&mut wire);
    // Match the exponential's value, slope and density at each spline join.
    for (i, h, rate, premium) in [(0, 0.25, 10., 1e-6), (1, 0.5, 0.5, 1e-2)] {
        let slope = rate * premium;
        let prev = slope * (1. + h * rate / 2.);
        let c5 = premium + h * slope / 3.;
        let c4 = c5 + (h + 0.5) * prev / 3.;
        let c3 = c4 + (h + 1.) * prev / 3.;
        rows[i]["right_tail_lambda"] = json!(rate);
        rows[i]["controls"] = json!([0.75, 2. / 3., 5. / 12., c3, c4, c5, premium]);
    }
    rows[0]["left_tail_alpha"] = json!(101.);
    rows[0]["left_tail_put"] = json!(1e-10);
    rows[1]["left_tail_alpha"] = json!(3.);
    rows[1]["left_tail_put"] = json!(1e-9);
    let surface = restore(&wire)?;
    let mix = normalized_at(&surface, 1.5 * t)?;
    close(mix.condition(100. ..)?.expectation(|_| 1.)?, 1.);
    close(mix.condition(100. ..105.)?.expectation(|_| 1.)?, 1.);
    close(mix.condition(..1e-4)?.expectation(|_| 1.)?, 1.);

    // Now the slower component vanishes first, so the remaining one cannot bound it.
    let (mut wire, t) = triangle_pair();
    wire["expiries"][0]["right_tail_lambda"] = json!(1.);
    wire["expiries"][0]["controls"][6] = json!(1e-9);
    wire["expiries"][1]["right_tail_lambda"] = json!(0.5);
    wire["expiries"][1]["controls"][6] = json!(1e-300);
    let surface = restore(&wire)?;
    let mix = normalized_at(&surface, 1.5 * t)?;
    fails(mix.condition(130. ..)?.expectation(|_| 1.));
    close(mix.condition(130. ..135.)?.expectation(|_| 1.)?, 1.);
    Ok(())
}

#[test]
fn slower_overlapping_wing_matters_only_at_positive_weight() -> Result<()> {
    let (mut wire, t) = overlapping_wings();
    wire["expiries"][0]["left_tail_alpha"] = json!(3.);
    let surface = restore(&wire)?;
    let first = normalized_at(&surface, f64::from_bits(t.to_bits() + 1))?;
    let mix = normalized_at(&surface, 1.5 * t)?;
    close(first.condition(..0.25)?.expectation(f64::recip)?, 8.);
    fails(mix.condition(..0.25)?.expectation(f64::recip));
    let (first, mix) = (first.condition(2.0..)?, mix.condition(2.0..)?);
    for c in [2., 3.] {
        let payoff = |x: f64| (c * x).exp();
        close(first.expectation(payoff)?, (2. * c).exp() * 4. / (4. - c));
        fails(mix.expectation(payoff));
    }
    Ok(())
}

#[test]
fn invalid_values_and_unresolvable_intervals_fail() -> Result<()> {
    let surface = restore(&triangle())?;
    let d = normalized(&surface);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
        fails(d.expectation(|_| bad));
    }
    let open = d.condition((Excluded(0.9), Excluded(1.1)))?;
    let mean = open.expectation(|x| {
        assert!(0.9 < x && x < 1.1, "outside open interval at {x}");
        x
    })?;
    close(mean, 1.);
    // The tighter included log bound still projects to the excluded ratio.
    let projected = d
        .log_returns()
        .condition((Excluded(0.), Unbounded))?
        .condition(1e-17..)?
        .normalized();
    let mean = projected.expectation(|x| {
        assert!(x > 1., "sampled excluded projection at {x}");
        x
    })?;
    close(mean, 1. + 0.5 / 3.);
    let narrow = d.condition(1.0..=1. + f64::EPSILON)?;
    fails(narrow.expectation(|x| panic!("sampled {x}")));
    Ok(())
}

#[test]
fn fitted_and_blended_log_payoffs_replicate_model_free_variance() -> Result<()> {
    let surface = unfold(&load_fixture("ext_bimodal_event"))?.surface;
    let [t, end] = [0, 1].map(|i| surface.expiry(i).unwrap().maturity());
    for time in [t, (t + end) / 2.] {
        let e = surface.interpolate_expiry(time)?;
        let d = e.distribution();
        let drift = d.normalized().mean()? - 1.;
        assert_close(drift, 0., 1e-6);
        let log_contract = -2. / time * d.log_returns().expectation(|y| y)?;
        let tolerance = 2. / time * (drift.abs() + 1e-10);
        let variance = e.model_free_variance()?.variance;
        assert_close(log_contract, variance, tolerance);
    }
    Ok(())
}

fn options(breaks: &[f64]) -> Options<'_> {
    Options::with_breaks(breaks)
}

#[test]
fn invalid_controls_and_collapsed_log_breaks_reject_before_sampling() -> Result<()> {
    assert_eq!(options(&[]), Options::default());
    let surface = restore(&triangle())?;
    let log = normalized(&surface).log_returns().condition(-1. ..=1.)?;
    let base = options(&[]);
    let invalid = |o: Options| {
        assert_invalid_query(o.validate());
        assert_invalid_query(log.expectation_with(o, |_| panic!()));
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
        assert_invalid_query(log.expectation_with(options(cuts), |_| panic!()));
    }
    let x = 1.1_f64;
    let adjacent = [x, f64::from_bits(x.to_bits() + 1)];
    let ratio = log.normalized();
    fails(ratio.expectation_with(options(&adjacent), |_| panic!()));
    Ok(())
}

fn digital(d: Distribution, k: f64) -> Result<()> {
    let result = d.expectation_with(options(&[k]), |x| {
        assert_ne!(x, k);
        f64::from(x > k)
    })?;
    assert_relative_eq!(result.value, d.prob_above(k), max_relative = 1e-10);
    Ok(())
}

#[test]
fn declared_cuts_resolve_digitals_narrow_corridors_and_spreads() -> Result<()> {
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
    assert_close(split.value, call(a) - call(k), 1e-14);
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
fn conditioning_and_knot_boundaries_remain_open_to_the_callback() -> Result<()> {
    let surface = restore(&triangle())?;
    let d = normalized(&surface).condition(0.73..=1.28)?;
    let cuts = [0.73, 0.913, 1., 1.28];
    let result = d.expectation_with(options(&cuts), |x| {
        assert!(!cuts.contains(&x) && 0.73 < x && x < 1.28, "{x}");
        f64::from(x > cuts[1])
    })?;
    assert_close(result.value, d.prob_above(cuts[1]), 1e-14);
    Ok(())
}

#[test]
fn rounded_power_nodes_stay_on_the_declared_side() -> Result<()> {
    let surface = scaled_power(10., 1.)?;
    let d = surface.expiry(0).unwrap().distribution().condition(..2.5)?;
    // The reconstructed lower price rounds down. A node strictly inside that
    // projection can still equal the declared strike.
    let cuts = [2.02, 2.02 + 2_f64.powi(-19)];
    let result = d.expectation_with(options(&cuts), |x| {
        assert!(!cuts.contains(&x), "{x}");
        f64::from(x > cuts[0])
    })?;
    assert_close(result.value, 1. - cuts[0] / 2.5, 1e-13);
    Ok(())
}

#[test]
fn shallow_power_digitals_remain_open_near_geometric_joins() -> Result<()> {
    let surface = power(0.35)?;
    let d = normalized(&surface).condition(..0.25)?;
    let strike = |y: f64| 0.25 * y.exp();
    for y in [-1., -2., -1. + 1e-14] {
        digital(d, strike(y))?;
    }
    digital(d.condition(strike(-1.)..)?, 0.125)
}

#[test]
fn narrow_log_corridors_preserve_both_wing_probabilities() -> Result<()> {
    for (surface, a) in [(power(2.)?, -2.), (tiny_exponential()?, 1.)] {
        let d = normalized(&surface).log_returns();
        let b = a + 1e-7;
        let result = d.expectation_with(options(&[a, b]), |x| f64::from(a < x && x < b))?;
        // prob_between rounds both log bounds to ratios before subtracting.
        check_relative(
            result.value,
            d.prob_between(a, b),
            2. * f64::EPSILON / (b - a),
        );
    }
    Ok(())
}

#[test]
fn each_component_resolves_the_same_cut_in_its_own_domain() -> Result<()> {
    let (wire, t) = overlapping_wings();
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
fn tiny_rising_spline_retains_conditional_mass() -> Result<()> {
    let surface = exponential(100., 4., 1e-308)?;
    let d = normalized(&surface);
    // Density rises from zero, so the first fraction u of the width carries mass u².
    let u = 2_f64.powi(-34);
    let cut = 1.5 + 0.25 * u;
    let result = d
        .condition(1.5..1.75)?
        .expectation_with(options(&[cut]), |x| f64::from(x < cut))?;
    check_relative(result.value, u * u, 1e-12);
    let local = d.expectation_with(options(&[1.5, cut]), |x| {
        if 1.5 < x && x < cut { 1e300 } else { 0. }
    })?;
    let expected = 1e300 * d.prob_between(1.5, 1.75) * u * u;
    check_relative(local.value, expected, 1e-12);
    Ok(())
}

#[test]
fn remote_breaks_retain_conditional_survival() -> Result<()> {
    let rate = 4.;
    let surface = tiny_exponential()?;
    let d = normalized(&surface);
    let bond = d.expectation_with(options(&[177.]), |_| 1.)?;
    assert_close(bond.value, 1., 1e-12);
    let low = 1.75 + (1e287_f64).ln() / rate;
    let tail = d.condition(low..)?;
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
        assert_close(mean.value, rate.recip(), 1e-6);
        assert_eq!(calls, mean.evaluations);
        assert!((0. ..=1e-6).contains(&mean.estimated_abs_error), "{mean:?}");
    }
    Ok(())
}

#[test]
fn remote_strikes_retain_finite_payoffs_and_expose_divergence() -> Result<()> {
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
    assert_close(spread.value, h / 6., 1e-12);

    // Survival beyond 5 underflows, but its product with the payout does not.
    let decay = rate * (5. - 1.1);
    for payout in [1e300_f64, -1e300] {
        let result = d.expectation_with(config, |x| if x > 5. { payout } else { 0. })?;
        let expected = d.prob_above(1.1) * (payout.abs().ln() - decay).exp().copysign(payout);
        check_relative(result.value, expected, 1e-10);
    }
    // Shifting the exponent keeps the first samples finite but the integral still diverges.
    for shift in [0., 5.] {
        let growth = |x: f64| (rate * (x - shift)).exp();
        fails(d.expectation_with(config, |x| if x > 5. { growth(x) } else { 0. }));
    }
    Ok(())
}

#[test]
fn finite_log_and_price_breaks_survive_ratio_overflow() -> Result<()> {
    let (forward, rate) = (1e-200, 1e-309_f64);
    let surface = exponential(forward, rate, 1e-9)?;
    // Include the preceding span because the wing alone has subnormal mass.
    let d = surface.expiry(0).unwrap().distribution();
    let price = d.condition(1.5 * forward..)?;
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
fn default_accuracy_allows_one_subnormal_step_near_a_singularity() -> Result<()> {
    let surface = restore(&triangle())?;
    let (a, b) = (2_f64.powi(-42), 0.1);
    let d = normalized(&surface).condition(1. + a..1. + b)?;
    let tiny = 1e-318;
    let payoff = |x: f64| tiny * (x - 1.).powf(-0.8);
    // U = X - 1 has conditional density proportional to 1 - 2u on (a, b).
    let integral = |u: f64| u.powf(0.2) / 0.2 - 2. * u.powf(1.2) / 1.2;
    let expected = tiny * ((integral(b) - integral(a)) / ((b - a) * (1. - a - b)));
    assert_close(d.expectation(payoff)?, expected, f64::from_bits(1));
    let strict = Options {
        abs_tol: Some(0.),
        ..Default::default()
    };
    fails(d.expectation_with(strict, payoff));
    Ok(())
}

#[test]
fn absolute_accuracy_controls_shallow_power_moments() -> Result<()> {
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
        assert_close(result.value, scale * k / (k - 0.019), abs);
        assert!(
            (0. ..=abs).contains(&result.estimated_abs_error),
            "{result:?}"
        );
    }
    Ok(())
}

#[test]
fn explicit_tolerances_respect_cancellation_and_roundoff() -> Result<()> {
    let surface = restore(&triangle())?;
    let d = normalized(&surface);
    let hedge = |x| 6e6 * (x - 1.) + 1.;
    let base = options(&[]);
    let estimate = |abs_tol| d.expectation_with(Options { abs_tol, ..base }, hedge);
    assert_close(estimate(None)?.value, 1., 1e-7);
    let result = estimate(Some(1e-7))?;
    assert_close(result.value, 1., 1e-7);
    assert!(
        (1e-10..=1e-7).contains(&result.estimated_abs_error),
        "{result:?}"
    );
    for a in [1e-10, 0.] {
        fails(estimate(Some(a)));
    }
    Ok(())
}

#[test]
fn callback_budget_covers_initial_panels_and_adaptive_refinement() -> Result<()> {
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
        fails(result);
        assert_eq!(used == 0, budget == 45, "{used} calls for budget {budget}");
        assert!(used <= budget, "{used} > {budget}");
    }
    Ok(())
}
