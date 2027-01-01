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

use std::f64::consts::E;

use approx::assert_abs_diff_eq;
use approx::assert_relative_eq;

use crate::contract::OptionKind::Call;
use crate::ir::spline::CallSpline;
use crate::pricing::black::black_price;
use crate::pricing::calendar::calendar_step;
use crate::pricing::calendar::violations;

#[test]
fn calendar_step_skips_prices_below_the_exercise_trees_iv_floor() {
    // With F=K=100 and one year left, a one-basis-point IV gives
    // about 0.004 of time value. Only the larger bump is usable as is.
    for gap in [0.003, 0.005] {
        let (step, sigma) = calendar_step(0., 100., 1., 1., gap).expect("usable step");
        assert!(sigma > 1e-4);
        assert_eq!(step == gap, gap == 0.005);
    }
}

#[test]
fn calendar_step_stays_inside_both_call_bounds_in_contract_units() {
    // F=100, K=10 and D=1 put the call between 90 and 100. From 95
    // a six-unit inversion crosses both bounds. Either side alone
    // still has room for a full step from 93 or 97.
    for (call, full_step) in [(93., true), (95., false), (97., true)] {
        let (step, sigma) = calendar_step(call, 100., 0.1, 1., 6.).expect("interior price");
        let trial = black_price(Call, 100., 10., 1., sigma, 1.);
        assert!(trial > 90. && trial < 100. && trial != call);
        assert!((trial - call - step).abs() < 1e-9);
        assert_eq!(step.abs() == 6., full_step);
    }
}

fn single_span(piece: [f64; 4], put: f64, call: f64, power: f64, rate: f64) -> CallSpline {
    CallSpline::from_pieces(vec![0.5, 1.5], vec![piece], put, call, power, rate)
}

#[test]
fn mixed_spans_isolate_hidden_maxima_even_with_matching_endpoint_slope_signs() {
    // Tangent plus 4 v² (1 - 1.2 v), v = u - 1/4, has a second
    // turn before the right endpoint. Moving it down a tiny amount
    // makes a narrow breach around the original contact.
    let tangent = |value, slope, shift| {
        let u = 0.25;
        let v = value - shift - u * slope;
        [
            v + 4. * u * u * (1. + 1.2 * u),
            slope - 8. * u - 14.4 * u * u,
            4. + 14.4 * u,
            -4.8,
        ]
    };
    let width = 1. / 128.;
    for (alpha, premium, h) in [
        (1. + f64::EPSILON, 0.01, width),
        (2., 0.01, width),
        (3., 0.01, width),
        (35., 0.01, width),
        (2., 0., 16. * f64::EPSILON),
    ] {
        let x: f64 = 0.5 - 0.75 * h;
        let y: f64 = 1.5 + 0.25 * h;
        let early = single_span([0.; 4], premium, premium, alpha, 2.);
        let put = premium * (x / 0.5).powf(alpha);
        let call = premium * (-2. * (y - 1.5)).exp();
        let late = |shift| {
            CallSpline::from_pieces(
                vec![0.5 - h, 0.5, 1.5, 1.5 + h],
                vec![
                    tangent(1. - x + put, h * (alpha * put / x - 1.), shift),
                    [0.; 4],
                    tangent(call, -2. * h * call, shift),
                ],
                0.01,
                0.01,
                1. + f64::EPSILON,
                1.,
            )
        };
        assert!(violations(&early, &late(0.), 1e-14).unwrap().is_empty());
        let cuts = violations(&early, &late(1e-10), 1e-14).unwrap();
        assert_eq!(cuts.len(), 2, "{cuts:?}");
        for ((k, gap), peak) in cuts.into_iter().zip([x, y]) {
            assert_abs_diff_eq!(k, peak, epsilon = 1e-14);
            assert_abs_diff_eq!(gap, 1e-10, epsilon = 1e-14);
        }
    }
}

#[test]
fn outer_joins_compare_premiums_even_when_polynomials_are_ordered() {
    let early = single_span([0.; 4], 0.125, 0.125, 3., 2.);
    let late = |put, call| {
        CallSpline::from_pieces(vec![0.25, 2.], vec![[1., 0., 0., 0.]], put, call, 2., 1.)
    };
    let left = 0.125 / 8.;
    let right = 0.125 / E;
    assert!(
        violations(&early, &late(left, right), 1e-15)
            .unwrap()
            .is_empty()
    );
    let cuts = violations(&early, &late(0., 0.), 0.).unwrap();
    assert_eq!(cuts.len(), 2);
    assert_eq!(cuts[0], (0.25, left));
    assert_eq!(cuts[1].0, 2.);
    assert_abs_diff_eq!(cuts[1].1, right, epsilon = 1e-15);
}

#[test]
fn signed_roundoff_in_outer_tails_preserves_the_true_maximum() {
    let residual = -1e-14;
    let curve = |power, rate| single_span([0.; 4], residual, residual, power, rate);
    let early = curve(4., 2.);
    assert!(violations(&early, &early, 0.).unwrap().is_empty());
    // On each wing the gap is |residual| z(1-z), with z = (x/L)^2
    // or exp(-(x-R)). Equal join values hide both interior peaks.
    let cuts = violations(&early, &curve(2., 1.), 0.).unwrap();
    assert_eq!(cuts.len(), 2);
    for ((x, gap), peak) in cuts.into_iter().zip([0.5 / 2_f64.sqrt(), 1.5 + 2_f64.ln()]) {
        assert_abs_diff_eq!(x, peak, epsilon = 1e-14);
        assert_abs_diff_eq!(gap / -residual, 0.25, epsilon = 1e-14);
    }
    // For adjacent rates the peak approaches |residual| * relative spacing / e.
    let k = 2_f64.powi(-100);
    let cuts = violations(&curve(2., k * (1. + f64::EPSILON)), &curve(2., k), 0.).unwrap();
    assert_eq!(cuts.len(), 1, "{cuts:?}");
    assert_relative_eq!(
        cuts[0].1,
        -residual * f64::EPSILON / E,
        max_relative = 1e-12
    );
}

#[test]
fn adjacent_tail_rates_preserve_the_peak_when_their_ratio_rounds_up() {
    // The rates differ by one ulp, but dividing first overstates the
    // relative spacing by 50% and moves the peak away from 1 / rate.
    let rate = 1.5;
    let early = single_span([0.; 4], 0., -1., 2., rate + f64::EPSILON);
    let late = single_span([0.; 4], 0., -1., 2., rate);
    let cuts = violations(&early, &late, 0.).unwrap();
    assert_eq!(cuts.len(), 1, "{cuts:?}");
    assert_relative_eq!(cuts[0].0, 1.5 + 1. / rate, max_relative = 1e-12);
    assert_relative_eq!(
        cuts[0].1,
        f64::EPSILON / rate / E,
        epsilon = 0.,
        max_relative = 1e-12
    );
}

#[test]
fn cubic_peak_survives_a_tiny_discriminant() {
    // u(1-u²) peaks at 1/sqrt(3), even when squaring a coefficient underflows.
    let s = 1e-200;
    let early = single_span([0., s, 0., -s], 0., 0., 2., 1.);
    let late = single_span([0.; 4], 0., 0., 2., 1.);
    assert!(violations(&early, &late, s).unwrap().is_empty());
    let cuts = violations(&early, &late, 0.).unwrap();
    assert_eq!(cuts.len(), 1, "{cuts:?}");
    assert_abs_diff_eq!(cuts[0].0, 0.5 + 1. / 3_f64.sqrt(), epsilon = 1e-14);
}

#[test]
fn overflowing_exterior_roots_preserve_interior_peaks_and_endpoints() {
    let early = single_span([0.5, -0.5, 0.25, 1e-315], 0., 0., 2., 1.);
    let late = single_span([0.5, -1., 0.75, 0.], 0., 0., 2., 1.);
    assert_eq!(violations(&early, &late, 0.).unwrap(), [(1., 0.125)]);
    let linear = single_span([0.5, -0.5, 1e-315, 0.], 0., 0., 2., 1.);
    let flat = single_span([0.5, 0., 0., 0.], 0., 0., 2., 1.);
    assert!(violations(&linear, &flat, 0.).unwrap().is_empty());
}

#[test]
fn steep_tails_keep_both_sides_of_the_last_bisection_bracket() {
    let early = single_span([0.; 4], -1., -1e-8, 1e20, 1e200);
    let late = CallSpline::from_pieces(
        vec![0.25, 0.5, 1.5, 1e150],
        vec![[0.75, -1.25, 0., 0.], [0.; 4], [-1e-8, 1e-8, 0., 0.]],
        0.,
        0.,
        2.,
        1.,
    );
    assert!(violations(&early, &late, 1.).unwrap().is_empty());
    let cuts = violations(&early, &late, 0.).unwrap();
    assert!(cuts.iter().any(|&(x, g)| x <= 0.5 && g > 0.99), "{cuts:?}");
    assert!(
        cuts.iter().any(|&(x, g)| x >= 1.5 && g > 0.99e-8),
        "{cuts:?}"
    );
}

#[test]
fn rounded_partitions_at_cubic_turns_preserve_both_wing_peaks() {
    // P' = ±3d (u - 1/2) (u - 1/2 - delta) gives a double root or two close ones.
    let close_roots = |d: f64, delta: f64, rate: f64| {
        let b = 1.5 * d * (0.5 + delta);
        let c = 1.5 * d * (1. + delta);
        let peak = d / 8.;
        (
            [0.75 + peak, -0.25 - b, c, -d],
            [-peak, b, -c, d],
            peak,
            rate,
        )
    };
    // The negative tail masks each peak at its join. Include turns
    // at both endpoints and a double root at the far endpoint.
    for (left, right, peak, rate) in [
        ([0.75, 0.35, -0.8, 0.], [-0.2, 1., -0.8, 0.], 0.2, 1e17),
        ([0.75, -0.25, -1.5, 1.], [-0.5, 0., 1.5, -1.], 0.5, 1e17),
        ([0.75, -0.25, 0., -1.], [-1., 3., -3., 1.], 1., 1e17),
        close_roots(0.75, 0., 2e16),
        close_roots(1., f64::EPSILON, 1e17),
    ] {
        let early = single_span([0.; 4], -1., -1., rate, rate);
        let late = CallSpline::from_pieces(
            vec![0.25, 0.5, 1.5, 2.5],
            vec![left, [0.; 4], right],
            0.,
            0.,
            2.,
            1.,
        );
        assert!(violations(&early, &late, peak + 1e-12).unwrap().is_empty());
        let cuts = violations(&early, &late, peak - 1e-12).unwrap();
        assert!(cuts.iter().any(|&(x, _)| x <= 0.5), "{peak}: {cuts:?}");
        assert!(cuts.iter().any(|&(x, _)| x >= 1.5), "{peak}: {cuts:?}");
    }
}

#[test]
fn one_ulp_partition_dip_preserves_the_peak_near_the_right_join() {
    // Perturb the double root of 30(u - 1/4)² so P'(1/4) is still zero
    // but Q is negative there and positive at the next float.
    let b = f64::from_bits(1.875_f64.to_bits() + 2);
    let c = -f64::from_bits(7.5_f64.to_bits() + 1);
    let peak = 0.15625;
    let early = single_span([0.; 4], 0., -1., 2., 1e17);
    let late = CallSpline::from_pieces(
        vec![0.5, 1.5, 2.5],
        vec![[0.; 4], [-peak, b, c, 10.]],
        0.,
        0.,
        2.,
        1.,
    );
    assert!(violations(&early, &late, peak).unwrap().is_empty());
    let cuts = violations(&early, &late, peak - 1e-12).unwrap();
    assert!(cuts.iter().any(|&(x, _)| x > 1.5 && x < 2.), "{cuts:?}");
}

#[test]
fn subnormal_cubic_preserves_a_peak_inside_a_narrow_power_span() {
    let x = 1e-300;
    let end = x + 1e-315;
    let s = 2. * (end - x);
    let early = single_span([0.; 4], 0., 0., 1e30, 1.);
    let late = CallSpline::from_pieces(
        vec![x, end, 0.5, 1.5],
        vec![[1. - x, 0., -1.5 * s, s], [1., 0., 0., 0.], [0.; 4]],
        0.,
        0.,
        2.,
        1.,
    );
    // The gap s u(1-u)(u-1/2) peaks at s sqrt(3)/36.
    assert!(violations(&early, &late, 0.049 * s).unwrap().is_empty());
    let cuts = violations(&early, &late, 0.047 * s).unwrap();
    assert!(cuts.iter().any(|&(k, _)| x < k && k < end), "{cuts:?}");
}

#[test]
fn narrow_mixed_span_resolves_decay_before_rounding_the_strike() {
    // The early call is -exp(-2u), tangent to the late line at u=1/2.
    let h = 3. * f64::EPSILON;
    let early = single_span([0.; 4], 0., -1., 2., 2. / h);
    let slope = 2. / E;
    let late = |shift| {
        CallSpline::from_pieces(
            vec![0.5, 1.5, 1.5 + h],
            vec![[0.; 4], [-slope - shift, slope, 0., 0.]],
            0.,
            0.,
            2.,
            1.,
        )
    };
    assert!(violations(&early, &late(0.), 1e-14).unwrap().is_empty());
    let cuts = violations(&early, &late(1e-8), 1e-14).unwrap();
    assert_eq!(cuts.len(), 1, "{cuts:?}");
    assert_abs_diff_eq!(cuts[0].1, 1e-8, epsilon = 1e-14);
}

#[test]
fn extreme_decay_does_not_invalidate_ordered_mixed_spans() {
    let early = single_span([0.; 4], 0.1, 0.1, f64::MAX, f64::MAX);
    let late = CallSpline::from_pieces(vec![1e-300, 4.], vec![[1., 0., 0., 0.]], 0., 0., 2., 1.);
    assert!(violations(&early, &late, 0.).unwrap().is_empty());
}

#[test]
fn coincident_cuts_keep_the_largest_gap_and_exclude_the_threshold() {
    let early = single_span([0.125, 0., 0., 0.], 0.25, 0.0625, 2., 1.);
    let late = single_span([0.; 4], 0., 0., 2., 1.);
    assert_eq!(violations(&early, &late, 0.125).unwrap(), [(0.5, 0.25)]);
    assert_eq!(
        violations(&early, &late, 0.).unwrap(),
        [(0.5, 0.25), (1.5, 0.125)]
    );
}

#[test]
fn uncertifiable_calendar_pairs_fail_closed() {
    let curve =
        |l, r, a, k| CallSpline::from_pieces(vec![l, r], vec![[1., 0., 0., 0.]], 0., 0., a, k);
    let early = curve(0.5, 1.5, 3., 2.);
    assert!(violations(&early, &early, 0.).unwrap().is_empty());
    for tol in [-1., f64::NAN, f64::INFINITY] {
        assert!(violations(&early, &early, tol).is_none(), "{tol}");
    }
    let mut missing_piece =
        CallSpline::from_pieces(vec![0.5, 1., 1.5], vec![[0.; 4]; 2], 0., 0., 2., 1.);
    missing_piece.pieces.truncate(1);
    for late in [
        single_span([0.; 4], f64::INFINITY, 0., 2., 1.),
        single_span([0.; 4], 0., f64::NAN, 2., 1.),
        missing_piece,
        curve(0.6, 1.5, 3., 2.),
        curve(0.5, 1.4, 3., 2.),
        curve(0.5, 1.5, 4., 2.),
        curve(0.5, 1.5, 3., 3.),
        // Debug builds reject infinite breakpoints at axis construction.
        #[cfg(not(debug_assertions))]
        curve(0.5, f64::INFINITY, 3., 2.),
    ] {
        let cuts = violations(&early, &late, 0.);
        assert!(cuts.is_none(), "{late:?} {cuts:?}");
    }
    let mut overflow = curve(0.25, 1.5, 3., 2.);
    overflow.pieces[0][3] = f64::MAX;
    assert!(violations(&early, &overflow, 0.).is_none());
}
