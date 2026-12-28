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

use approx::assert_abs_diff_eq;
use approx::assert_relative_eq;
use approx::assert_ulps_eq;
use serde_json::json;
use tests_integration::load_fixture;
use tests_integration::snapshot::linear;
use tests_integration::snapshot::restore;
use tests_integration::snapshot::triangle;
use tests_integration::snapshot::triangle_pair;
use unfold_core::ErrorKind::SolverFailure;
use unfold_core::Surface;
use unfold_core::unfold;

fn close(actual: f64, expected: f64) {
    assert_relative_eq!(actual, expected, epsilon = 1e-10, max_relative = 1e-9);
}

fn fails(result: unfold_core::Result<f64>) {
    assert_eq!(result.unwrap_err().kind(), SolverFailure);
}

#[test]
fn triangle_integrates_squares_and_centered_payoffs_in_each_view() -> unfold_core::Result<()> {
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
fn interpolated_expiries_recenter_contractions_and_normalize_blends() -> unfold_core::Result<()> {
    let (mut wire, t) = triangle_pair();
    let late = &mut wire["expiries"][1];
    late["breakpoints"] = json!([0.25, 0.4, 1., 1.6, 2.]);
    late["controls"] = json!([0.75, 0.7, 0.45, 0., 0., 0., 0.]);
    late["left_tail_put"] = json!(5e-7);
    let surface = restore(&wire)?;
    let short = surface.interpolate_expiry(t / 4.)?;
    // Y = sqrt(X) / E[sqrt(X)], so E[Y²] = 1 / E[sqrt(X)]².
    let mean_root = 16. / 15. * (0.5_f64.powf(2.5) - 2. + 1.5_f64.powf(2.5));
    let d = short.distribution().normalized();
    close(d.expectation(|y| y * y)?, mean_root.powi(-2));

    let mid = surface.interpolate_expiry(1.5 * t)?;
    let second = |h: f64| 1. + h * h / 6.;
    let extra = 2. * 5e-7 / 0.25; // Uniform on [0, 1/4].
    let later = (second(0.6) + extra * 0.25_f64.powi(2) / 3.) / (1. + extra);
    let d = mid.distribution().normalized();
    close(d.expectation(|x| x * x)?, (second(0.5) + later) / 2.);
    Ok(())
}

fn power(k: f64) -> unfold_core::Result<Surface> {
    let mut wire = triangle();
    let row = &mut wire["expiries"][0];
    row["left_tail_alpha"] = json!(1. + k);
    row["left_tail_put"] = json!(1e-8);
    restore(&wire)
}

#[test]
fn shallow_power_wing_preserves_log_payoffs_and_mass() -> unfold_core::Result<()> {
    let k = 0.03;
    let surface = power(k)?;
    let e = surface.expiry(0).unwrap();
    let d = e.distribution().normalized().condition(..0.25)?;
    close(d.log_returns().expectation(|y| y)?, 0.25_f64.ln() - 1. / k);
    close(d.expectation(|_| 1.)?, 1.);
    close(d.expectation(|x| x / 0.25)?, k / (k + 1.));

    // A bounded payoff approaching zero moves away from its near-join value.
    let k = 0.02;
    let surface = power(k)?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    for exponent in [0.001, 0.01, 0.03, 0.05] {
        let moment = d
            .condition(..0.25)?
            .expectation(|x| (x / 0.25).powf(exponent))?;
        close(moment, k / (k + exponent));
    }

    // A constant shift must not turn the same bounded moment into a singularity.
    for c in [-1e-8, 1e-8, -0.1, 0.1] {
        let shifted = d
            .condition(..0.25)?
            .expectation(|x| 1. + c * (x / 0.25).powf(0.01))?;
        close(shifted, 1. + c * 2. / 3.);
    }

    // A price can remain representable after the ratio rounds to zero.
    let mut wire = triangle();
    wire["spot"] = json!(1e100);
    let row = &mut wire["expiries"][0];
    linear(row, 1e100, 1.);
    row["left_tail_alpha"] = json!(1.01);
    row["left_tail_put"] = json!(1e-8);
    let surface = restore(&wire)?;
    let e = surface.expiry(0).unwrap();
    let price = e.distribution().condition(..2.5e99)?;
    close(price.expectation(|_| 1.)?, 1.);
    fails(price.normalized().expectation(|_| 1.));
    Ok(())
}

#[test]
fn shallow_power_wing_resolves_small_payoffs_added_to_a_constant() -> unfold_core::Result<()> {
    let (b, k) = (0.25_f64, 0.02);
    let surface = power(k)?;
    let tail = surface
        .expiry(0)
        .unwrap()
        .distribution()
        .normalized()
        .condition(..b)?;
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
    assert_abs_diff_eq!(
        tail.expectation(|x| 1. - 1e-8 * x.ln())?,
        1. - 1e-8 * mean,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        tail.expectation(|x| 1. + 1e-10 * x.ln().powi(2))?,
        1. + 1e-10 * (mean.powi(2) + k.powi(-2)),
        epsilon = 1e-12
    );
    let (sin, cos) = b.ln().sin_cos();
    assert_abs_diff_eq!(
        tail.expectation(|x| 1. + 1e-8 * x.ln().sin())?,
        1. + 1e-8 * k * (k * sin - cos) / (1. + k * k),
        epsilon = 1e-12
    );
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
fn shallow_power_moments_survive_local_cancellation() -> unfold_core::Result<()> {
    let surface = power(0.02)?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    let tail = d.condition(..0.25)?;
    // U = (X / b)^k is uniform. Subtract the mean of sqrt(U) on the
    // deepest eighth of the probability remaining after log offset 0.64.
    let c = 2. / 3. * (0.125 * (-0.64_f64).exp()).sqrt();
    let shifted = tail.expectation(|x| (x / 0.25).powf(0.01) - c)?;
    close(shifted, 2. / 3. - c);
    let tiny = tail.expectation(|x| 1e-315 * ((x / 0.25).powf(0.01) - c))?;
    assert_abs_diff_eq!(tiny, 1e-315 * (2. / 3. - c), epsilon = f64::from_bits(1));
    Ok(())
}

#[test]
fn shallow_power_moments_retain_subnormal_precision() -> unfold_core::Result<()> {
    let k = 0.02;
    let surface = power(k)?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    let tail = d.condition(..0.25)?;
    let tiny = 1e-315;
    for p in [0.001, 0.01, 0.07, 0.1, 0.5] {
        let moment = tail.expectation(|x| tiny * (x / 0.25).powf(p))?;
        assert_abs_diff_eq!(moment, tiny * (k / (k + p)), epsilon = f64::from_bits(1));
    }
    Ok(())
}

#[test]
fn shallow_power_wing_rejects_harmonic_growth_even_away_from_the_join() -> unfold_core::Result<()> {
    let surface = power(0.02)?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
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
fn power_wing_distinguishes_integrable_and_divergent_singularities() -> unfold_core::Result<()> {
    let b = 0.25;
    for k in [2., 1.1] {
        let surface = power(k)?;
        let e = surface.expiry(0).unwrap();
        let d = e.distribution().condition(..b * e.forward())?;
        close(d.expectation(f64::ln)?, (b * e.forward()).ln() - 1. / k);
        close(d.normalized().expectation(f64::ln)?, b.ln() - 1. / k);
        close(d.normalized().expectation(f64::recip)?, k / (b * (k - 1.)));
    }
    for (k, expected) in [(1., 4_f64.ln() / (0.75 * b)), (0.5, 2. / b)] {
        let surface = power(k)?;
        let d = surface.expiry(0).unwrap().distribution().normalized();
        fails(d.condition(..b)?.expectation(f64::recip));
        close(d.condition(b / 4. ..b)?.expectation(f64::recip)?, expected);
    }
    Ok(())
}

fn tiny_exponential() -> unfold_core::Result<Surface> {
    let mut wire = triangle();
    wire["expiries"][0]["controls"][6] = json!(1e-20 / 4.);
    restore(&wire)
}

#[test]
fn deep_otm_payoffs_retain_their_wing_premiums() -> unfold_core::Result<()> {
    let (a, rate) = (1.75, 4.);
    let surface = tiny_exponential()?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    let tail = d.condition(a..)?;
    // Near the second deepest node, moving the kink slightly can push
    // the proposed substitution past the range of representable samples.
    let strikes = [
        6.,
        6.5,
        7.,
        7.5,
        8.5,
        9.,
        10.,
        12.,
        13.251_270_777,
        13.251_270_8,
    ];
    for strike in strikes {
        let call = tail.expectation(|x| (x - strike).max(0.))?;
        let expected = (-rate * (strike - a)).exp() / rate;
        assert_relative_eq!(call, expected, epsilon = 0., max_relative = 1e-9);
    }

    let (b, k) = (0.25, 4.);
    let surface = power(k)?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    let tail = d.condition(..b)?;
    for strike in [0.0002, 0.0001] {
        let put = tail.expectation(|x| (strike - x).max(0.))?;
        let expected = strike * (strike / b).powf(k) / (k + 1.);
        assert_relative_eq!(put, expected, epsilon = 0., max_relative = 1e-9);
    }
    Ok(())
}

#[test]
fn deep_otm_options_can_be_added_to_a_bond() -> unfold_core::Result<()> {
    let (a, rate) = (1.75, 4.);
    let surface = tiny_exponential()?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    let tail = d.condition(a..)?;
    let call = |x: f64| (x - 15.).max(0.);
    let survival = (-rate * (15. - a)).exp();
    for c in [1e-4, -1e-4, 1e-6, 1e-10, 1e-15] {
        let value = tail.expectation(|x| 1. + c * call(x))?;
        assert_ulps_eq!(value, 1. + c * survival / rate);
    }
    let tiny = tail.expectation(|x| 1e-315 * (1. + 1e-4 * call(x)))?;
    assert_abs_diff_eq!(
        tiny,
        1e-315 * (1. + 1e-4 * survival / rate),
        epsilon = f64::from_bits(1)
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
    let d = surface.expiry(0).unwrap().distribution().normalized();
    let put = d
        .condition(..b)?
        .expectation(|x| 1. + 1e-4 * (strike - x).max(0.))?;
    assert_ulps_eq!(put, 1. + 1e-4 * strike * (strike / b).powf(k) / (k + 1.));
    Ok(())
}

#[test]
fn bounded_call_spread_integrates_alone_and_with_a_bond() -> unfold_core::Result<()> {
    let (a, rate, width) = (1.75, 4., 0.001);
    let surface = tiny_exponential()?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    let tail = d.condition(a..)?;
    let spread = |x: f64| {
        let y = (x - 15.).max(0.);
        y / (width + y)
    };
    // Conditional on exercise, Y is exponential. E[width / (width + Y)] = z exp(z) E1(z).
    let z: f64 = rate * width;
    let euler_gamma = 0.577_215_664_901_532_9;
    let e1 = -euler_gamma - z.ln() + z - z.powi(2) / 4. + z.powi(3) / 18.;
    let premium = (-rate * (15. - a)).exp() * (1. - z * z.exp() * e1);
    assert_relative_eq!(
        tail.expectation(spread)?,
        premium,
        epsilon = 0.,
        max_relative = 1e-9
    );
    assert_ulps_eq!(tail.expectation(|x| 1. + spread(x))?, 1. + premium);
    Ok(())
}

#[test]
fn bounded_oscillations_integrate_on_the_exponential_wing() -> unfold_core::Result<()> {
    let (a, rate, frequency) = (1.75, 4., 10.);
    let surface = tiny_exponential()?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    let tail = d.condition(a..)?;
    let cosine = tail.expectation(|x| (frequency * x).cos())?;
    let (sin, cos) = (frequency * a).sin_cos();
    let expected = rate * (rate * cos - frequency * sin) / (rate * rate + frequency * frequency);
    close(cosine, expected);
    assert_abs_diff_eq!(
        tail.expectation(|x| 1. + 1e-10 * (frequency * x).cos())?,
        1. + 1e-10 * expected,
        epsilon = 1e-12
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
fn oscillations_cannot_hide_nondecaying_exponential_growth() -> unfold_core::Result<()> {
    let surface = tiny_exponential()?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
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
fn a_constant_cannot_hide_divergence_on_a_tiny_exponential_wing() -> unfold_core::Result<()> {
    let rate = 4.;
    let surface = tiny_exponential()?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    fails(d.expectation(|x| 1. - 1e-29 * (rate * x).exp()));
    for sign in [-1., 1.] {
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
    Ok(())
}

#[test]
fn tiny_exponential_wing_distinguishes_growth_from_divergence() -> unfold_core::Result<()> {
    let (a, rate) = (1.75, 4.);
    let surface = tiny_exponential()?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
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
    assert_relative_eq!(
        slow,
        (-300_f64).exp() / 0.007,
        epsilon = 0.,
        max_relative = 1e-9
    );
    // In probability space this is almost flat except close to the finite cutoff.
    let capped = tail.condition(..a + 16.)?;
    let growth = capped.expectation(|x| (3. * (x - a)).exp())?;
    close(growth, 4. * (-16_f64).exp_m1() / (-64_f64).exp_m1());
    let tenth = tail.expectation(|x| (x - a).powi(10))?;
    close(tenth, 3_628_800. / rate.powi(10));
    fails(d.expectation(|x| (rate * x).exp()));
    fails(d.expectation(|x| -(rate * x).exp()));
    fails(d.expectation(|x| x.sin() * (rate * x).exp()));
    fails(d.expectation(|x| x.cos().powi(2) * (rate * x).exp()));
    fails(d.expectation(|x| (rate * x).exp() / x));
    for coefficient in [1e-5, 1e-12, 1e-16, 1e-24] {
        fails(d.expectation(|x| 1. + coefficient * (rate * x).exp()));
    }
    Ok(())
}

#[test]
fn tiny_power_wing_rejects_harmonic_and_oscillating_singularities() -> unfold_core::Result<()> {
    let mut wire = triangle();
    wire["expiries"][0]["left_tail_put"] = json!(1e-20 * 0.25 / 2.);
    let surface = restore(&wire)?;
    // Keep the singularity at x = 1 outside the interval, with some body mass retained.
    let d = surface
        .expiry(0)
        .unwrap()
        .distribution()
        .normalized()
        .condition(..0.75)?;
    fails(d.expectation(|x| 1. / (x * x.ln().abs())));
    fails(d.expectation(|x| x.ln().sin() / x));
    for sign in [-1., 1.] {
        fails(d.expectation(|x| 1. + sign * 1e-13 / (x * x.ln().abs())));
    }
    Ok(())
}

#[test]
fn vanishing_tail_samples_preserve_subnormal_constants() -> unfold_core::Result<()> {
    let surface = tiny_exponential()?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    let tiny = 1e-322;
    assert_abs_diff_eq!(d.expectation(|_| tiny)?, tiny, epsilon = f64::from_bits(1));
    assert_abs_diff_eq!(
        d.condition(1.75..)?.expectation(|_| tiny)?,
        tiny,
        epsilon = f64::from_bits(1)
    );
    close(d.expectation(|x| if x < 1.5 { 1. } else { tiny })?, 1.);
    // Every weighted panel can round to zero before the sum is formed.
    let fitted = unfold(&load_fixture("ext_bimodal_event"))?.surface;
    let d = fitted.expiry(0).unwrap().distribution().normalized();
    let tiny = f64::from_bits(3);
    assert_eq!(d.expectation(|_| tiny)?, tiny);
    Ok(())
}

#[test]
fn remote_finite_cutoff_avoids_excessive_refinement() -> unfold_core::Result<()> {
    let mut wire = triangle();
    // The steep wing forces more widely spaced nodes to keep prices distinct.
    for rate in [4., 1e12] {
        wire["expiries"][0]["right_tail_lambda"] = json!(rate);
        wire["expiries"][0]["controls"][6] = json!(1e-20 / rate);
        let surface = restore(&wire)?;
        let d = surface.expiry(0).unwrap().distribution().normalized();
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
fn zero_mass_spline_and_power_slivers_skip_the_payoff() -> unfold_core::Result<()> {
    let mut wire = triangle();
    let row = &mut wire["expiries"][0];
    row["controls"][6] = json!(f64::from_bits(1));
    row["left_tail_alpha"] = json!(1.03);
    row["left_tail_put"] = json!(f64::from_bits(1));
    let surface = restore(&wire)?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
    let band = d.condition(..1.5 + 1. / 32.)?;
    close(
        band.expectation(|x| {
            assert!(x < 1.5, "sampled zero-mass sliver at {x}");
            1.
        })?,
        1.,
    );
    Ok(())
}

#[test]
fn clipped_mass_can_vanish_but_structural_mass_must_be_representable() -> unfold_core::Result<()> {
    let mut wire = triangle();
    // A log sample can survive an overflowing ratio if the wing mass is representable.
    wire["expiries"][0]["controls"][6] = json!(1e-9);
    wire["expiries"][0]["right_tail_lambda"] = json!(1e-309);
    let surface = restore(&wire)?;
    let d = surface.expiry(0).unwrap().distribution();
    close(d.log_returns().expectation(|_| 1.)?, 1.);
    close(d.normalized().condition(0.5..2.)?.expectation(|_| 1.)?, 1.);
    fails(d.normalized().expectation(|_| 1.));

    // A positive premium whose mass underflows cannot be treated as an empty wing.
    wire["expiries"][0]["controls"][6] = json!(1e-200);
    wire["expiries"][0]["right_tail_lambda"] = json!(1e-200);
    let surface = restore(&wire)?;
    let d = surface.expiry(0).unwrap().distribution();
    fails(d.expectation(|_| 1.));
    close(d.normalized().condition(..1.5)?.expectation(|_| 1.)?, 1.);
    let short = surface.interpolate_expiry(surface.expiry(0).unwrap().maturity() / 4.)?;
    fails(short.distribution().expectation(|_| 1.));
    Ok(())
}

#[test]
fn only_a_slower_wing_can_cover_unbounded_underflow() -> unfold_core::Result<()> {
    let (mut wire, t) = triangle_pair();
    let rows = &mut wire["expiries"];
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
    let mix = surface
        .interpolate_expiry(1.5 * t)?
        .distribution()
        .normalized();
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
    let mix = surface
        .interpolate_expiry(1.5 * t)?
        .distribution()
        .normalized();
    fails(mix.condition(130. ..)?.expectation(|_| 1.));
    close(mix.condition(130. ..135.)?.expectation(|_| 1.)?, 1.);
    Ok(())
}

#[test]
fn slower_overlapping_wing_matters_only_at_positive_weight() -> unfold_core::Result<()> {
    let (mut wire, t) = triangle_pair();
    // Wings start at 1.75 and 2, decaying at rates 4 and 2 respectively.
    for row in wire["expiries"].as_array_mut().unwrap() {
        row["controls"][6] = json!(1e-9);
        row["left_tail_put"] = json!(1e-9);
    }
    wire["expiries"][1]["right_tail_lambda"] = json!(2.);
    wire["expiries"][0]["left_tail_alpha"] = json!(3.);
    let surface = restore(&wire)?;
    let near = surface.interpolate_expiry(f64::from_bits(t.to_bits() + 1))?;
    let first = near.distribution().normalized();
    let mix = surface
        .interpolate_expiry(1.5 * t)?
        .distribution()
        .normalized();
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
fn invalid_values_and_unresolvable_intervals_fail() -> unfold_core::Result<()> {
    let surface = restore(&triangle())?;
    let d = surface.expiry(0).unwrap().distribution().normalized();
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
fn fitted_and_blended_log_payoffs_replicate_model_free_variance() -> unfold_core::Result<()> {
    let surface = unfold(&load_fixture("ext_bimodal_event"))?.surface;
    let [t, end] = [0, 1].map(|i| surface.expiry(i).unwrap().maturity());
    for time in [t, (t + end) / 2.] {
        let e = surface.interpolate_expiry(time)?;
        let d = e.distribution();
        let drift = d.normalized().mean()? - 1.;
        assert_abs_diff_eq!(drift, 0., epsilon = 1e-6);
        let log_contract = -2. / time * d.log_returns().expectation(|y| y)?;
        let tolerance = 2. / time * (drift.abs() + 1e-10);
        let variance = e.model_free_variance()?.variance;
        assert_abs_diff_eq!(log_contract, variance, epsilon = tolerance);
    }
    Ok(())
}
