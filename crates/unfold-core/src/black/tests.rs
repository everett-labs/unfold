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

use approx::abs_diff_eq;

use super::*;

#[test]
fn scaled_erfc_preserves_relative_accuracy_into_the_asymptotic_tail() {
    for i in 0..=200 {
        let x = f64::from(i) / 10.;
        let expected = (x * x).exp() * libm::erfc(x);
        assert!((erfcx(x) / expected - 1.).abs() < 4e-14, "x={x}");
    }
    for (x, expected) in [
        (3., 0.17900115118138996),
        (10., 0.05614099274382259),
        (100., 0.005641613782989433),
        (1e6, 5.641895835474742e-7),
        (1e150, 5.641895835477563e-151),
    ] {
        assert!((erfcx(x) / expected - 1.).abs() < 5e-16, "x={x}");
    }
    assert!(erfcx(f64::MAX) > 0.);
}

#[test]
fn normal_quantile_preserves_the_probability_just_below_half() {
    let p = f64::from_bits(0.5_f64.to_bits() - 1);
    // The first neglected term of the inverse CDF is cubic in p - 1/2.
    let expected = (p - 0.5) * (2. * PI).sqrt();
    assert!((norm_cdf_inv(p) / expected - 1.).abs() <= f64::EPSILON);
}

#[test]
fn normal_quantile_round_trips_central_and_subnormal_probabilities() {
    for p in (1..100).map(|i| f64::from(i) / 100.).chain([
        1e-12,
        1e-50,
        1e-200,
        1e-300,
        f64::MIN_POSITIVE,
        1e-315,
        f64::from_bits(1),
    ]) {
        let z = norm_cdf_inv(p);
        assert!((norm_cdf(z) / p - 1.).abs() < 5e-13, "p={p}, z={z}");
    }
    for p in [0.5, 0.125, 0.03125, 2_f64.powi(-52)] {
        assert_eq!(norm_cdf_inv(1. - p), -norm_cdf_inv(p));
    }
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
        let price = black_otm_price_at_fixed_d1(z, s);
        assert!(
            (price / expected - 1.).abs() < 1e-13,
            "z={z}, s={s}, price={price}"
        );
    }
    for z in [-40., -5., 0., 2., 40.] {
        assert_eq!(black_otm_price_at_fixed_d1(z, 0.), 0.);
        for s in [1e-12, 1e-4, 0.1, 1., 50., 200.] {
            let price = black_otm_price_at_fixed_d1(z, s);
            assert!((0. ..=1.).contains(&price));
            assert!(price > 0. || z.abs() > 38.);
        }
    }
}

// Evaluate the call directly on both wings, independently of BlackTerms.
fn reference_call(x: f64, s: f64) -> f64 {
    let cdf = |z: f64| 0.5 * (1.0 + libm::erf(z / std::f64::consts::SQRT_2));
    let z = (1.0 / x).ln() / s;
    cdf(z + s / 2.0) - x * cdf(z - s / 2.0)
}

#[test]
fn inversion_distinguishes_intrinsic_from_invalid_quotes() {
    assert_eq!(implied_s_from_normalized_call(0.5, 0.5 - 1e-15), 0.0);
    assert!(implied_s_from_normalized_call(0.5, 0.49).is_nan());
    assert!(implied_s_from_normalized_call(1.2, 1.0).is_nan());
    assert!(implied_s_from_normalized_call(0.0, 1.0).is_nan());
}

#[test]
fn inversion_preserves_tiny_time_values_on_either_wing_and_at_the_forward() {
    let price = 1e-30;
    let atm = implied_s_from_time_value(1., price);
    // The ATM expansion starts with s / sqrt(2 pi).
    assert!((atm / price - (2. * PI).sqrt()).abs() < 1e-12);
    for x in [0.5_f64, 2.] {
        let s = implied_s_from_time_value(x, price);
        let z = x.ln().abs() / s;
        let tail = |d: f64| 0.5 * libm::erfc(d * FRAC_1_SQRT_2);
        let expected = x.min(1.) * tail(z - s / 2.) - x.max(1.) * tail(z + s / 2.);
        assert!(
            (expected / price - 1.).abs() < 1e-8,
            "x={x}, s={s}, price={expected}"
        );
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
                let c = normalized_call_from_w(x, s * s);
                let s_inv = implied_s_from_normalized_call(x, c);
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
            abs_diff_eq!(normalized_call_from_w(x, s * s), call, epsilon = 1e-12),
            "x={x}"
        );
        assert!(
            abs_diff_eq!(implied_s_from_normalized_call(x, call), s, epsilon = 1e-9),
            "x={x}"
        );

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
            abs_diff_eq!(normalized_vega_sigma(x, s * s, t), slope, epsilon = 1e-8),
            "x={x}"
        );
    }
}

fn forward_scale(f: f64) -> GreekScale {
    GreekScale {
        basis: DeltaBasis::Forward,
        multiplier: 1.,
        underlying: f,
        discount: 1.,
        rate: 0.,
        yield_rate: None,
    }
}

#[test]
fn analytic_greeks_match_price_differences_with_negative_carry() {
    use approx::assert_abs_diff_eq;

    let (f, k, t, vol) = (100., 104., 0.7_f64, 0.31);
    for basis in [
        DeltaBasis::Forward,
        DeltaBasis::DiscountedForward,
        DeltaBasis::Spot,
    ] {
        let r = if basis == DeltaBasis::Forward {
            0.
        } else {
            -0.04
        };
        let q = (basis == DeltaBasis::Spot).then_some(-0.07);
        let d = (-r * t).exp();
        let u = q.map_or(f, |q| f * ((q - r) * t).exp());
        let scale = GreekScale {
            basis,
            multiplier: d * f / u,
            underlying: u,
            discount: d,
            rate: r,
            yield_rate: q,
        };
        let [call, put] = [OptionKind::Call, OptionKind::Put].map(|kind| {
            let g = scale.black(kind, f, k / f, t, vol);
            let price = |u: f64, v: f64, t: f64| {
                let forward = q.map_or(u, |q| u * ((r - q) * t).exp());
                black_price(kind, forward, k, t, v, (-r * t).exp())
            };
            let (h, b) = (0.005, 0.0001);
            let p = price(u, vol, t);
            let delta = |v| (price(u + h, v, t) - price(u - h, v, t)) / (2. * h);
            let gamma = (price(u + h, vol, t) + price(u - h, vol, t) - 2. * p) / (h * h);
            let vega = (price(u, vol + b, t) - price(u, vol - b, t)) / (2. * b);
            let theta = (price(u, vol, t - b) - price(u, vol, t + b)) / (2. * b);
            let vanna = (delta(vol + b) - delta(vol - b)) / (2. * b);
            let volga = (price(u, vol + b, t) + price(u, vol - b, t) - 2. * p) / (b * b);
            assert_abs_diff_eq!(g.delta, delta(vol), epsilon = 1e-8);
            assert_abs_diff_eq!(g.premium_adjusted_delta, delta(vol) - p / u, epsilon = 1e-8);
            assert_abs_diff_eq!(g.gamma, gamma, epsilon = 1e-8);
            assert_abs_diff_eq!(g.vega, vega, epsilon = 1e-7);
            assert_abs_diff_eq!(g.theta, theta, epsilon = 1e-7);
            assert_abs_diff_eq!(g.vanna, vanna, epsilon = 1e-7);
            assert_abs_diff_eq!(g.volga, volga, epsilon = 5e-6);
            g
        });
        let theta = d * (q.unwrap_or(r) * f - r * k);
        assert_abs_diff_eq!(call.theta - put.theta, theta, epsilon = 3e-15);
        assert_abs_diff_eq!(
            call.premium_adjusted_delta - put.premium_adjusted_delta,
            scale.multiplier * k / f,
            epsilon = 5e-16
        );
    }
}

#[test]
fn strict_width_below_the_pricing_cutoff_still_has_time_sensitivities() {
    let g = forward_scale(1.).black(OptionKind::Call, 1., 1., 1e-18, 0.5);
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
    let discounted = GreekScale {
        basis: DeltaBasis::DiscountedForward,
        multiplier: d,
        discount: d,
        rate: r,
        ..forward_scale(1.)
    };
    let spot = GreekScale {
        basis: DeltaBasis::Spot,
        multiplier: (-q).exp(),
        underlying: (q - r).exp(),
        yield_rate: Some(q),
        ..discounted
    };
    for (kind, sign) in [(OptionKind::Call, 1.), (OptionKind::Put, -1.)] {
        let g = discounted.black(kind, 1., 1., 1., s);
        assert!((g.theta / (d * phi * s) - (r - 0.5)).abs() < 1e-15);
        let g = spot.black(kind, 1., 1., 1., s);
        let expected = 0.5 * d * (sign * (q - r) + (q + r - 1.) * phi * s);
        assert!((g.theta - expected).abs() < 1e-16);
    }
}

#[test]
fn premium_adjustment_survives_an_underflowed_strike_probability() {
    let x = f64::MAX;
    let g = forward_scale(1.).black(OptionKind::Call, 1., x, 1., 25.);
    let d1 = 12.5 - x.ln() / 25.;
    let a = 25. - d1;
    assert_eq!(norm_cdf(-a), 0.);
    // Mills bounds for Phi(-a) / phi(a).
    let ratio = g.premium_adjusted_delta / norm_pdf(d1);
    assert!(a / (a * a + 1.) < ratio && ratio < 1. / a);
}
