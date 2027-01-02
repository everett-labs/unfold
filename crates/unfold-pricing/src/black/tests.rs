// Copyright 2027 Everett Labs Developers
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

//! Black pricing, inversion, fixed delta and hedge sensitivities.

use std::f64::consts::SQRT_2;

use approx::abs_diff_eq;
use approx::assert_abs_diff_eq;

use super::*;

const FORWARD: BlackHedge = BlackHedge::forward(1., 1., 0.);

fn hedges(r: f64, q: f64) -> [BlackHedge; 3] {
    let d = (-r).exp();
    [
        FORWARD,
        BlackHedge::forward(1., d, r),
        BlackHedge::spot(1., (q - r).exp(), (-q).exp(), d, r, q),
    ]
}

#[test]
fn call_put_parity_holds_for_both_forward_and_spot_hedges() {
    let (r, q) = (-0.04_f64, -0.07_f64);
    let d = (-r).exp();
    let [forward, discounted, spot] = hedges(r, q);
    for (hedge, m, discount, rate, yield_rate) in [
        (forward, 1., 1., 0., 0.),
        (discounted, d, d, r, r),
        (spot, (-q).exp(), d, r, q),
    ] {
        for x in [0.7, 1., 1.3] {
            let c = hedge.greeks(OptionKind::Call, x, 1., 0.3);
            let p = hedge.greeks(OptionKind::Put, x, 1., 0.3);
            let carry = yield_rate - rate * x;
            assert!((c.delta - p.delta - m).abs() < 1e-15);
            assert!((c.premium_adjusted_delta - p.premium_adjusted_delta - m * x).abs() < 1e-15);
            assert!((c.theta - p.theta - discount * carry).abs() < 1e-15);
            assert_eq!(
                (c.gamma, c.vega, c.vanna, c.volga),
                (p.gamma, p.vega, p.vanna, p.volga)
            );
        }
    }
}

#[test]
fn strict_width_below_the_pricing_cutoff_still_has_time_sensitivities() {
    let g = FORWARD.greeks(OptionKind::Call, 1., 1e-18, 0.5);
    let phi = 1. / (2. * PI).sqrt();
    assert!((g.gamma * 5e-10 - phi).abs() < 1e-15);
    assert!((g.vega / 1e-9 - phi).abs() < 1e-15);
    assert!((g.theta * 4e-9 + phi).abs() < 1e-15);
    assert!(g.vanna > 0. && g.volga < 0.);

    // At T=1 the carry contribution remains visible at tiny ATM widths.
    // The ATM premium is phi(0) * s up to a cubic correction.
    let s = 5e-9;
    let (r, q) = (0.08_f64, 0.03_f64);
    let d = (-r).exp();
    let [_, discounted, spot] = hedges(r, q);
    for (kind, sign) in [(OptionKind::Call, 1.), (OptionKind::Put, -1.)] {
        let g = discounted.greeks(kind, 1., 1., s);
        assert!((g.theta / (d * phi * s) - (r - 0.5)).abs() < 1e-15);
        let g = spot.greeks(kind, 1., 1., s);
        let expected = 0.5 * d * (sign * (q - r) + (q + r - 1.) * phi * s);
        assert!((g.theta - expected).abs() < 1e-16);
    }
}

#[test]
fn premium_adjustment_survives_an_underflowed_strike_probability() {
    let x = f64::MAX;
    let g = FORWARD.greeks(OptionKind::Call, x, 1., 25.);
    let d1 = 12.5 - x.ln() / 25.;
    let a = 25. - d1;
    assert_eq!(norm_cdf(-a), 0.);
    // Mills bounds for Phi(-a) / phi(a).
    let ratio = g.premium_adjusted_delta / norm_pdf(d1);
    assert!(a / (a * a + 1.) < ratio && ratio < 1. / a);
}

#[test]
fn otm_price_preserves_width_when_the_coordinates_round_together() {
    // At two standard deviations, the leading premium per unit width
    // is the Gaussian excess E[(Z - 2)+]. The next correction is O(s).
    let s = f64::EPSILON / 2.;
    let expected = (-2_f64).exp() / (2. * PI).sqrt() - libm::erfc(SQRT_2);
    for x in [1. - 2. * s, 1. + 2. * s] {
        let price = BlackTerms::from_ratio(x, s).otm_price();
        assert_abs_diff_eq!(price / s, expected, epsilon = 1e-14);
    }
}

#[test]
fn deep_put_delta_survives_when_call_delta_rounds_to_one() {
    let x = 0.1;
    let width = 0.2;
    let call = black_forward_delta(Call, x, width);
    let put = black_forward_delta(Put, x, width);

    // Reflect d1 about zero to price the same small tail on the call side.
    let mirror = (width * width).exp() / x;
    let reflected = black_forward_delta(Call, mirror, width);
    assert_eq!(call, 1.);
    assert!(put < 0.);
    assert_abs_diff_eq!(reflected / -put, 1., epsilon = 1e-12);
}

#[test]
fn signed_delta_preserves_the_smaller_tail_before_division() {
    let m = 1.3_f64;
    let d = f64::from_bits(m.to_bits() - 1);
    let z = -norm_cdf_inv((m - d) / m);
    for (kind, sign) in [(OptionKind::Call, 1.), (OptionKind::Put, -1.)] {
        let target = FixedDelta::from_signed(kind, sign * d, m).unwrap();
        assert_eq!(target.log_moneyness(1.), 0.5 - sign * z);
        let middle = FixedDelta::from_signed(kind, sign * m / 2., m).unwrap();
        assert_eq!(middle.log_moneyness(1.), 0.5);
        for invalid in [0., -sign * d, sign * m] {
            assert_eq!(
                FixedDelta::from_signed(kind, invalid, m).unwrap_err(),
                DeltaError::OutOfRange
            );
        }
    }
    let tiny = f64::from_bits(1);
    assert_eq!(
        FixedDelta::from_signed(OptionKind::Call, tiny, 3.).unwrap_err(),
        DeltaError::Underflow
    );
    assert!(
        FixedDelta::from_signed(OptionKind::Call, tiny, 1.)
            .unwrap()
            .log_moneyness(1.)
            .is_finite()
    );
}

#[test]
fn fixed_delta_retains_d2_when_the_minimum_ratio_rounds_to_one() {
    let d1 = 1e-9;
    let fixed = FixedDelta::from_d1(d1);
    assert_eq!(fixed.abs_d2(1.), d1);
    let above = 1. + f64::EPSILON;
    let expected = d1.hypot((2. * f64::EPSILON.ln_1p()).sqrt());
    assert_abs_diff_eq!(
        fixed.abs_d2(above),
        expected,
        epsilon = expected * f64::EPSILON
    );
}

#[test]
fn fixed_d1_premiums_resolve_both_put_branches_and_tiny_widths() {
    // Direct high-precision evaluations of the Black CDF differences.
    for (z, s, expected) in [
        (-10., 1e-12, 7.474560254588601e-37),
        (-2., 1e-9, 8.490702613945274e-12),
        (0., 1e-6, 3.9894203040156567e-7),
        (2., 1e-4, 8.490991062238884e-7),
        (10., 1e-9, 7.474560255315792e-34),
        (-2., 0.2, 0.0015896193420728358),
        (2., 0.2, 0.001821226713835877),
        (2., 3., 0.1649792559821348),
        (2., 50., 0.9761255438147285),
    ] {
        let price = FixedDelta::from_d1(z).otm_price(s);
        assert!((price / expected - 1.).abs() < 1e-13, "z={z}, s={s}");
    }
}

// Evaluate the call directly on both wings, independently of BlackTerms.
fn reference_call(x: f64, s: f64) -> f64 {
    let cdf = |z: f64| 0.5 * (1.0 + libm::erf(z / SQRT_2));
    let z = (1.0 / x).ln() / s;
    cdf(z + s / 2.0) - x * cdf(z - s / 2.0)
}

#[test]
fn inversion_distinguishes_intrinsic_from_invalid_quotes() {
    assert_eq!(
        BlackInversion::from_normalized_call(0.5, 0.5 - 1e-15).width(),
        0.0
    );
    assert!(
        BlackInversion::from_normalized_call(0.5, 0.49)
            .width()
            .is_nan()
    );
    assert!(
        BlackInversion::from_normalized_call(1.2, 1.0)
            .width()
            .is_nan()
    );
    assert!(
        BlackInversion::from_normalized_call(0.0, 1.0)
            .width()
            .is_nan()
    );
}

#[test]
fn inversion_expands_the_initial_bracket_near_the_call_limit() {
    let target = reference_call(1., 10.);
    assert_abs_diff_eq!(
        BlackInversion::from_time_value(1., target).width(),
        10.,
        epsilon = 1e-9
    );
}

#[test]
fn inversion_validates_inputs_before_allowing_intrinsic_rounding() {
    for x in [f64::NAN, 0., -1., f64::INFINITY, f64::NEG_INFINITY] {
        for target in [-1e-15, 0., 1e-4] {
            assert!(BlackInversion::from_time_value(x, target).width().is_nan());
        }
    }
    for target in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(BlackInversion::from_time_value(1., target).width().is_nan());
    }
    for t in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0., -1.] {
        assert!(
            BlackInversion::from_normalized_call(1., 0.1)
                .implied_vol(t)
                .is_nan()
        );
    }
    assert_eq!(BlackInversion::from_time_value(1., 0.).width(), 0.);
}

#[test]
fn inversion_preserves_tiny_time_values_on_either_wing_and_at_the_forward() {
    for target in [1e-12, 1e-20, 1e-30, 1e-31, 1e-50, 1e-100, 1e-250] {
        for x in [1., 1.25, 2., 0.5, 0.8] {
            let s = BlackInversion::from_time_value(x, target).width();
            let price = BlackTerms::from_ratio(x, s).otm_price();
            assert!(
                (price - target).abs() <= 1e-12 * target,
                "x={x}, target={target:e}, s={s:e}, price={price:e}"
            );
            if x == 1. {
                // The ATM expansion starts with s / sqrt(2 pi).
                assert!((s / target - (2. * PI).sqrt()).abs() < 1e-14);
                continue;
            }

            // Bound s independently using the monotone difference of Gaussian tails.
            let reference = |width: f64| {
                let z = x.ln().abs() / width;
                let tail = |d: f64| 0.5 * libm::erfc(d * FRAC_1_SQRT_2);
                x.min(1.) * tail(z - width / 2.) - x.max(1.) * tail(z + width / 2.)
            };
            assert!(reference(s * (1. - 1e-11)) < target);
            assert!(reference(s * (1. + 1e-11)) > target);
        }
    }
}

#[test]
fn prices_respect_variance_limits_and_propagate_invalid_inputs() {
    assert_eq!(normalized_price(OptionKind::Call, 2., f64::INFINITY), 1.);
    let put = |x, sigma| black_price(OptionKind::Put, 1., x, 1., sigma, 1.);
    assert_eq!(put(2., f64::INFINITY), 2.);
    assert!(put(2., f64::NAN).is_nan());
    assert!(normalized_price(OptionKind::Call, 2., f64::NAN).is_nan());
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(normalized_price(OptionKind::Call, x, 0.).is_nan());
        assert!(put(x, 1.).is_nan());
    }
    for w in [f64::NEG_INFINITY, -1., 0., MIN_VARIANCE] {
        assert_eq!(normalized_price(OptionKind::Call, 0.5, w), 0.5);
    }
}

#[test]
fn implied_deviation_round_trips_resolvable_time_values() {
    let deviations = [0.01, 0.05, 0.25, 0.8, 2.2];
    for &x in &[0.35, 0.7, 0.99, 1.0, 1.01, 1.5, 2.5, 5.0] {
        let mut checked = 0;
        for s in deviations {
            let tv = reference_call(x, s) - (1.0 - x).max(0.0);
            if tv > 1e-13 {
                let c = normalized_price(OptionKind::Call, x, s * s);
                let s_inv = BlackInversion::from_normalized_call(x, c).width();
                assert!(
                    abs_diff_eq!(s_inv, s, epsilon = 1e-9),
                    "x={x} s={s} c={c} s_inv={s_inv}"
                );
                checked += 1;
            }
        }
        // Near the forward even the two smallest deviations are resolvable.
        let expected = if (0.99..=1.01).contains(&x) {
            deviations.len()
        } else {
            3
        };
        assert_eq!(checked, expected, "x={x}");
    }
}

#[test]
fn black_prices_inversion_and_vega_match_the_direct_call_formula() {
    let (forward, discount, t, sigma) = (100.0, 0.97, 0.5_f64, 0.3);
    let s = sigma * t.sqrt();
    for x in [0.8_f64, 1.0, 1.2] {
        let reference = |vol: f64| reference_call(x, vol * t.sqrt());
        let call = reference(sigma);
        assert!(
            abs_diff_eq!(
                normalized_price(OptionKind::Call, x, s * s),
                call,
                epsilon = 1e-12
            ),
            "x={x}"
        );
        let implied = BlackInversion::from_normalized_call(x, call).width();
        assert!(abs_diff_eq!(implied, s, epsilon = 1e-9), "x={x}");

        let strike = forward * x;
        let price = |kind| black_price(kind, forward, strike, t, sigma, discount);
        let call_price = price(OptionKind::Call);
        assert!(
            abs_diff_eq!(call_price, discount * forward * call, epsilon = 1e-10),
            "x={x}"
        );
        let spread = call_price - price(OptionKind::Put);
        assert!(
            abs_diff_eq!(spread, discount * (forward - strike), epsilon = 1e-10),
            "x={x}"
        );

        let h = 1e-5;
        let slope = (reference(sigma + h) - reference(sigma - h)) / (2.0 * h);
        assert!(
            abs_diff_eq!(normalized_vega(x, s, t), slope, epsilon = 1e-8),
            "x={x}"
        );
    }
}

#[test]
fn vega_uses_the_pricing_cutoff_in_variance_units() {
    let cutoff = 1e-8_f64.to_bits();
    let below = f64::from_bits(cutoff - 1);
    let above = f64::from_bits(cutoff + 1);
    assert_eq!(normalized_vega(1., below, 1.), 0.);
    assert_abs_diff_eq!(
        normalized_vega(1., above, 1.),
        1. / (2. * PI).sqrt(),
        epsilon = 1e-15
    );
}

#[test]
fn black_price_preserves_total_variance_when_annual_variance_overflows() {
    let s = 1.;
    let t = 1e-309_f64;
    let sigma = s / t.sqrt();
    assert_abs_diff_eq!(total_variance(sigma, t), s * s, epsilon = 1e-15);
    let call = black_price(OptionKind::Call, 1., 1., t, sigma, 1.);
    assert_abs_diff_eq!(call, reference_call(1., s), epsilon = 1e-15);
    assert_eq!(total_variance(0.25, 0.5), 1. / 32.);
    assert_eq!(total_variance(sigma, 0.), 0.);
    assert_eq!(total_variance(0., t), 0.);
}
