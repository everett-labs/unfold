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

use approx::assert_abs_diff_eq;
use approx::assert_relative_eq;

use super::*;
use crate::engine::SolverStatus;

fn single_span(piece: [f64; 4], put: f64, call: f64, power: f64, rate: f64) -> Curve {
    Curve::from_pieces(vec![0.5, 1.5], vec![piece], put, call, power, rate)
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
            Curve::from_pieces(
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
        assert!(violations(&early, &late(0.), 1e-14).is_empty());
        let cuts = violations(&early, &late(1e-10), 1e-14);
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
    let late =
        |put, call| Curve::from_pieces(vec![0.25, 2.], vec![[1., 0., 0., 0.]], put, call, 2., 1.);
    let left = 0.125 / 8.;
    let right = 0.125 / std::f64::consts::E;
    assert!(violations(&early, &late(left, right), 1e-15).is_empty());
    let cuts = violations(&early, &late(0., 0.), 0.);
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
    assert!(violations(&early, &early, 0.).is_empty());
    // On each wing the gap is |residual| z(1-z), with z = (x/L)^2
    // or exp(-(x-R)). Equal join values hide both interior peaks.
    let cuts = violations(&early, &curve(2., 1.), 0.);
    assert_eq!(cuts.len(), 2);
    for ((x, gap), peak) in cuts.into_iter().zip([0.5 / 2_f64.sqrt(), 1.5 + 2_f64.ln()]) {
        assert_abs_diff_eq!(x, peak, epsilon = 1e-14);
        assert_abs_diff_eq!(gap / -residual, 0.25, epsilon = 1e-14);
    }
    // For adjacent rates the peak approaches |residual| * relative spacing / e.
    let k = 2_f64.powi(-100);
    let cuts = violations(&curve(2., k * (1. + f64::EPSILON)), &curve(2., k), 0.);
    assert_eq!(cuts.len(), 1, "{cuts:?}");
    assert_relative_eq!(
        cuts[0].1,
        -residual * f64::EPSILON / std::f64::consts::E,
        max_relative = 1e-12
    );
}

#[test]
fn cubic_peak_survives_a_tiny_discriminant() {
    // u(1-u²) peaks at 1/sqrt(3), even when squaring a coefficient underflows.
    let s = 1e-200;
    let early = single_span([0., s, 0., -s], 0., 0., 2., 1.);
    let late = single_span([0.; 4], 0., 0., 2., 1.);
    assert!(violations(&early, &late, s).is_empty());
    let cuts = violations(&early, &late, 0.);
    assert_eq!(cuts.len(), 1, "{cuts:?}");
    assert_abs_diff_eq!(cuts[0].0, 0.5 + 1. / 3_f64.sqrt(), epsilon = 1e-14);
}

#[test]
fn overflowing_exterior_roots_preserve_interior_peaks_and_endpoints() {
    let early = single_span([0.5, -0.5, 0.25, 1e-315], 0., 0., 2., 1.);
    let late = single_span([0.5, -1., 0.75, 0.], 0., 0., 2., 1.);
    assert_eq!(violations(&early, &late, 0.), [(1., 0.125)]);
    let linear = single_span([0.5, -0.5, 1e-315, 0.], 0., 0., 2., 1.);
    let flat = single_span([0.5, 0., 0., 0.], 0., 0., 2., 1.);
    assert!(violations(&linear, &flat, 0.).is_empty());
}

#[test]
fn steep_tails_keep_both_sides_of_the_last_bisection_bracket() {
    let early = single_span([0.; 4], -1., -1e-8, 1e20, 1e200);
    let late = Curve::from_pieces(
        vec![0.25, 0.5, 1.5, 1e150],
        vec![[0.75, -1.25, 0., 0.], [0.; 4], [-1e-8, 1e-8, 0., 0.]],
        0.,
        0.,
        2.,
        1.,
    );
    assert!(violations(&early, &late, 1.).is_empty());
    let cuts = violations(&early, &late, 0.);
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
        let late = Curve::from_pieces(
            vec![0.25, 0.5, 1.5, 2.5],
            vec![left, [0.; 4], right],
            0.,
            0.,
            2.,
            1.,
        );
        assert!(violations(&early, &late, peak + 1e-12).is_empty());
        let cuts = violations(&early, &late, peak - 1e-12);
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
    let late = Curve::from_pieces(
        vec![0.5, 1.5, 2.5],
        vec![[0.; 4], [-peak, b, c, 10.]],
        0.,
        0.,
        2.,
        1.,
    );
    assert!(violations(&early, &late, peak).is_empty());
    let cuts = violations(&early, &late, peak - 1e-12);
    assert!(cuts.iter().any(|&(x, _)| x > 1.5 && x < 2.), "{cuts:?}");
}

#[test]
fn subnormal_cubic_preserves_a_peak_inside_a_narrow_power_span() {
    let x = 1e-300;
    let end = x + 1e-315;
    let s = 2. * (end - x);
    let early = single_span([0.; 4], 0., 0., 1e30, 1.);
    let late = Curve::from_pieces(
        vec![x, end, 0.5, 1.5],
        vec![[1. - x, 0., -1.5 * s, s], [1., 0., 0., 0.], [0.; 4]],
        0.,
        0.,
        2.,
        1.,
    );
    // The gap s u(1-u)(u-1/2) peaks at s sqrt(3)/36.
    assert!(violations(&early, &late, 0.049 * s).is_empty());
    let cuts = violations(&early, &late, 0.047 * s);
    assert!(cuts.iter().any(|&(k, _)| x < k && k < end), "{cuts:?}");
}

#[test]
fn narrow_mixed_span_resolves_decay_before_rounding_the_strike() {
    // The early call is -exp(-2u), tangent to the late line at u=1/2.
    let h = 3. * f64::EPSILON;
    let early = single_span([0.; 4], 0., -1., 2., 2. / h);
    let slope = 2. / std::f64::consts::E;
    let late = |shift| {
        Curve::from_pieces(
            vec![0.5, 1.5, 1.5 + h],
            vec![[0.; 4], [-slope - shift, slope, 0., 0.]],
            0.,
            0.,
            2.,
            1.,
        )
    };
    assert!(violations(&early, &late(0.), 1e-14).is_empty());
    let cuts = violations(&early, &late(1e-8), 1e-14);
    assert_eq!(cuts.len(), 1, "{cuts:?}");
    assert_abs_diff_eq!(cuts[0].1, 1e-8, epsilon = 1e-14);
}

#[test]
fn extreme_decay_does_not_invalidate_ordered_mixed_spans() {
    let early = single_span([0.; 4], 0.1, 0.1, f64::MAX, f64::MAX);
    let late = Curve::from_pieces(vec![1e-300, 4.], vec![[1., 0., 0., 0.]], 0., 0., 2., 1.);
    assert!(violations(&early, &late, 0.).is_empty());
}

#[test]
fn coincident_cuts_keep_the_largest_gap_and_exclude_the_threshold() {
    let early = single_span([0.125, 0., 0., 0.], 0.25, 0.0625, 2., 1.);
    let late = single_span([0.; 4], 0., 0., 2., 1.);
    assert_eq!(violations(&early, &late, 0.125), [(0.5, 0.25)]);
    assert_eq!(violations(&early, &late, 0.), [(0.5, 0.25), (1.5, 0.125)]);
}

#[test]
fn uncertifiable_calendar_pairs_fail_closed() {
    let curve = |l, r, a, k| Curve::from_pieces(vec![l, r], vec![[1., 0., 0., 0.]], 0., 0., a, k);
    let early = curve(0.5, 1.5, 3., 2.);
    assert!(violations(&early, &early, 0.).is_empty());
    for tol in [-1., f64::NAN, f64::INFINITY] {
        assert!(violations(&early, &early, tol)[0].1.is_nan(), "{tol}");
    }
    for late in [
        single_span([0.; 4], f64::INFINITY, 0., 2., 1.),
        single_span([0.; 4], 0., f64::NAN, 2., 1.),
        Curve::from_pieces(vec![0.5, 1., 1.5], vec![[0.; 4]], 0., 0., 2., 1.),
        curve(0.6, 1.5, 3., 2.),
        curve(0.5, 1.4, 3., 2.),
        curve(0.5, 1.5, 4., 2.),
        curve(0.5, 1.5, 3., 3.),
        curve(0.5, f64::INFINITY, 3., 2.),
    ] {
        let cuts = violations(&early, &late, 0.);
        assert!(cuts[0].1.is_nan(), "{late:?} {cuts:?}");
    }
    let mut overflow = curve(0.25, 1.5, 3., 2.);
    overflow.pieces[0][3] = f64::MAX;
    assert!(violations(&early, &overflow, 0.)[0].1.is_nan());
}

#[test]
fn singular_left_power_scales_before_overflow() {
    let curve = |put| Curve::from_pieces(vec![0.5, 1.5], vec![[0.; 4]], put, 0., 1.01, 4.);
    let x = 5e-321;
    assert_eq!(curve(0.).density(x), 0.);
    // Split x^-0.99 into a bounded power and a ratio of similar small numbers.
    let expected = 1.01 * 0.01 * (1e-320 / x) * (x / 0.5_f64).powf(0.01) / 0.5;
    assert!((curve(1e-320).density(x) / expected - 1.).abs() < 1e-12);
}

#[test]
fn tiny_right_premium_keeps_density_finite() {
    let curve = Curve::from_pieces(vec![0.5, 1.5], vec![[0.; 4]], 0., 1e-320, 2., 1e155);
    assert!(curve.density(2.).is_finite());
}

#[test]
fn wing_guide_enforces_outer_floor_only_when_wing_is_quoted() -> crate::Result<()> {
    let w = 0.15;
    let knots: Vec<f64> = (-6..=6).map(|k| (k as f64 * 0.6 * w).exp()).collect();
    let local = LocalWidth::flat(w);
    let guide = WingGuide {
        left: w,
        right: w,
        power: 6.0,
        grade: 1.0,
        coarse: false,
    };
    let solve_with_quoted = |quoted: (f64, f64)| -> crate::Result<Curve> {
        let mut pilot_qp = Qp::default();
        let pilot_basis = Basis::new(&mut pilot_qp, knots.clone(), 6.0, 6.0);
        pilot_basis.regularize(&mut pilot_qp, &local, 0.05, 0.002);
        let (psol, _) = pilot_qp.solve(1e-10)?;
        let pilot = pilot_basis.solve(&psol);

        let mut qp = Qp::default();
        let basis = Basis::around(&mut qp, &pilot, 1e-4, 0.);
        basis.regularize(&mut qp, &local, 0.05, 0.002);
        basis.density_smooth(&mut qp, &local, 0.1, quoted, Some(guide));
        // Push outer right-wing call price down to test whether the
        // advisory outer lower-bound deficit prevents a density cliff to zero.
        let x_mid = (1.5 * w).exp();
        let c_mid = crate::black::normalized_call_from_w(x_mid, w * w);
        qp.penalty((basis.call(x_mid) - Row::constant(c_mid)) * 1e3, 1.0);
        qp.penalty(basis.call(*knots.last().unwrap()) * 1e4, 1.0);
        let (sol, _) = qp.solve(1e-10)?;
        Ok(basis.solve(&sol))
    };

    // Quoted right wing (> w): outer deficit prevents the far right tail from collapsing to 0.
    let quoted_curve = solve_with_quoted((-1.8 * w, 1.8 * w))?;
    let far_right = *knots.last().unwrap();
    let inner_right = knots[knots.len() - 3];
    assert!(
        quoted_curve.density(far_right) > 1e-8 * quoted_curve.density(inner_right),
        "expected WingGuide outer floor to keep quoted wing density positive: far={}, inner={}",
        quoted_curve.density(far_right),
        quoted_curve.density(inner_right)
    );
    // Unquoted right wing (<= w): outer deficit is inactive so the harsh upper
    // penalty can drive the unquoted outer tail arbitrarily close to zero.
    let unquoted_curve = solve_with_quoted((-0.5 * w, 0.5 * w))?;
    assert!(
        unquoted_curve.density(far_right) < 0.25 * quoted_curve.density(far_right),
        "unquoted wing should not inherit quoted-wing outer floor: unquoted={}, quoted={}",
        unquoted_curve.density(far_right),
        quoted_curve.density(far_right)
    );
    Ok(())
}

#[test]
fn wing_guide_yields_to_hard_calendar_cut_without_infeasibility() -> crate::Result<()> {
    // Two expiries sharing a wide delivery grid where a hard outer-wing
    // density floor on the earlier expiry conflicts with a hard calendar
    // cut capping its outer call price below the later expiry.
    let w = 0.06;
    let knots: Vec<f64> = (-6..=10).map(|k| (k as f64 * 0.6 * w).exp()).collect();
    let local = LocalWidth::flat(w);
    let guide = WingGuide {
        left: w,
        right: w,
        power: 4.0,
        grade: 1.0,
        coarse: false,
    };
    let mut pilot_qp = Qp::default();
    let pilot_basis = Basis::new(&mut pilot_qp, knots.clone(), 4.0, 4.0);
    pilot_basis.regularize(&mut pilot_qp, &local, 0.05, 0.002);
    let (psol, _) = pilot_qp.solve(1e-10)?;
    let pilot = pilot_basis.solve(&psol);

    let mut qp = Qp::default();
    let basis = Basis::around(&mut qp, &pilot, 1e-4, 0.);
    basis.regularize(&mut qp, &local, 0.05, 0.002);
    basis.density_smooth(&mut qp, &local, 0.1, (-2.4 * w, 2.4 * w), Some(guide));
    // Anchor positive time value at the outer edge of the quoted core
    // while imposing a hard upper bound at the next outer knot (emulating
    // a binding calendar / early-exercise cut). A hard outer-wing density
    // floor (`outer >= inner * r_min`) conflicts with this bound and goes
    // PrimalInfeasible, whereas the advisory inequality yields cleanly.
    let x_edge = (2.4 * w).exp();
    let c_edge = crate::black::normalized_call_from_w(x_edge, w * w);
    qp.le(Row::constant(c_edge), basis.call(x_edge));
    let x_far = (3.6 * w).exp();
    qp.le(basis.call(x_far), Row::constant(1e-12));

    let (sol, _) = qp.solve(1e-10)?;
    let curve = basis.solve(&sol);
    assert!(
        curve.call(x_far) <= 1e-7,
        "hard upper calendar bound must hold: call({x_far:.4}) = {}",
        curve.call(x_far)
    );
    assert!(
        curve.call(x_edge) >= c_edge - 1e-7,
        "quoted edge lower bound must hold: call({x_edge:.4}) = {} < {c_edge}",
        curve.call(x_edge)
    );
    Ok(())
}

fn intrinsic_pilot(knots: Vec<f64>, power: f64, rate: f64) -> Curve {
    let mut qp = Qp::default();
    let basis = Basis::new(&mut qp, knots, power, rate);
    basis.solve(&vec![0.; qp.num_vars()])
}

fn assert_wing_distribution(curve: &Curve, power: f64, rate: f64) {
    let knots = curve.breaks();
    let (l, r) = (knots[0], knots[knots.len() - 1]);
    let put = curve.call(l) - (1. - l);
    let call = curve.call(r);
    assert!(put > 0. && call > 0., "{knots:?}, put={put}, call={call}");

    // Integrate both analytical tails and each linear density segment.
    let mut mass = put * power / l + call * rate;
    let mut moment = put * (power - 1.) + call * (1. + r * rate);
    for pair in knots.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let (fa, fb) = (curve.density(a), curve.density(b));
        assert!(fa >= 0. && fb >= 0., "{pair:?}, {fa}, {fb}");
        mass += (b - a) * (fa + fb) / 2.;
        moment += (b - a) * ((2. * a + b) * fa + (a + 2. * b) * fb) / 6.;
    }
    assert_abs_diff_eq!(mass, 1., epsilon = 1e-10);
    assert_abs_diff_eq!(moment, 1., epsilon = 1e-10);
}

#[test]
fn american_tail_floors_survive_wide_cells_and_decay_underflow() -> crate::Result<()> {
    let (l, r) = ((-0.45_f64).exp(), 0.45_f64.exp());
    let left = [0.99, 0.96, 0.9, l];
    let right = [1.01, 1.04, 1.1, r];
    let knots = left.into_iter().rev().chain([1.]).chain(right).collect();
    let (power, rate) = (4., 4.);
    let pilot = intrinsic_pilot(knots, power, rate);
    // At the smaller width both end cells span over 20,000 widths,
    // so exponential decay underflows on both sides.
    for w in [5e-4, 1e-5] {
        let mut qp = Qp::default();
        // Magnify the reserve to separate it from solver residuals.
        let basis = Basis::around(&mut qp, &pilot, 0.001, 1e-4);
        basis.density_smooth(&mut qp, &LocalWidth::flat(w), 0.1, (-0.02, 0.02), None);
        // Pull both wings toward intrinsic, including the knots just
        // inside the joins where unshifted decay would require huge mass.
        qp.cost(&basis.call(0.96), 1.);
        qp.cost(&basis.call(1.04), 1.);
        let (sol, status) = qp.solve(1e-12)?;
        assert_eq!(status, SolverStatus::Solved, "w={w}");
        let curve = basis.solve(&sol);
        assert_wing_distribution(&curve, power, rate);
        for wing in [left, right] {
            for pair in wing.windows(2) {
                let inner = curve.density(pair[0]);
                let outer = curve.density(pair[1]);
                assert!(outer <= inner + 1e-8, "w={w}, {pair:?}, {outer} > {inner}");
            }
        }
    }
    Ok(())
}

#[test]
fn american_tail_decay_still_binds_above_the_floor() -> crate::Result<()> {
    let knots = vec![0.5, 0.75, 0.875, 1., 1.125, 1.25, 1.5];
    let pilot = intrinsic_pilot(knots, 4., 4.);
    let tick = 0.001;
    let decay_ratio = |margin| -> crate::Result<f64> {
        let mut qp = Qp::default();
        let basis = Basis::around(&mut qp, &pilot, tick, margin);
        // Maximize the join premium within the quoted range to push
        // the last cell against its decay bound.
        basis.density_smooth(&mut qp, &LocalWidth::flat(0.025), 0.1, (-0.5, 0.5), None);
        qp.cost(&basis.call(1.5), -1.);
        let (sol, status) = qp.solve(1e-11)?;
        assert_eq!(status, SolverStatus::Solved, "margin={margin}");
        let curve = basis.solve(&sol);
        let outer = curve.density(1.5);
        let inner = curve.density(1.25);
        assert!(
            outer > 0. && outer < 0.75 * inner,
            "margin={margin}, outer={outer}, inner={inner}"
        );
        Ok(outer / inner)
    };
    let baseline = decay_ratio(0.)?;
    let ordinary = decay_ratio(f64::EPSILON.sqrt() * tick)?;
    let raised = decay_ratio(0.01)?;
    assert_relative_eq!(ordinary, baseline, max_relative = 1e-5);
    assert!(
        raised > 1.01 * baseline,
        "baseline={baseline}, raised={raised}"
    );
    Ok(())
}

#[test]
fn american_join_reserves_fit_both_wing_budgets() -> crate::Result<()> {
    for (knots, power, rate, margin) in [
        // Tiny end cells leave almost all the floor mass farther inward.
        (
            vec![0.5, 0.51, 0.52, 0.9, 1., 1.1, 1.98, 1.99, 2.],
            50.,
            100.,
            1e-3,
        ),
        // The last cell straddles 1. Its triangle consumes more first
        // moment than the short flat extension, with little room on the
        // left to compensate for an excessive right reserve.
        (
            vec![0.9, 0.902, 0.904, 0.906, 0.908, 0.91, 1.005],
            500.,
            2.,
            0.1,
        ),
    ] {
        let pilot = intrinsic_pilot(knots, power, rate);
        let mut qp = Qp::default();
        let basis = Basis::around(&mut qp, &pilot, 1e-4, margin);
        basis.density_smooth(&mut qp, &LocalWidth::flat(5e-4), 0.1, (-0.11, 0.1), None);
        let (sol, status) = qp.solve(1e-11)?;
        assert_eq!(status, SolverStatus::Solved, "{:?}", pilot.breaks());
        let curve = basis.solve(&sol);
        assert_wing_distribution(&curve, power, rate);
    }
    Ok(())
}

#[test]
fn wing_controls_allow_only_bounded_roundoff_in_call_and_put_prices() {
    let knots: Vec<_> = (0..=8).map(|i| f64::from(4 + 3 * i) / 16.).collect();
    let tol = 2_f64.powi(-32);
    // On this uniform grid the two tested Greville points are 5/8 and 11/8.
    let pilot = intrinsic_pilot(knots.clone(), 2., 2.);
    for (i, floor) in [(3, 3. / 8.), (7, 0.)] {
        let valid = |shortfall| {
            let mut calls = pilot.controls().to_vec();
            calls[i] = floor - shortfall;
            Curve::from_controls(&knots, calls, 0., 2., 2.).valid_controls(tol)
        };
        assert!(valid(tol), "control {i} at tolerance");
        assert!(!valid(tol + f64::EPSILON), "control {i} beyond tolerance");
    }

    let tail =
        |power| Curve::from_controls(&knots, pilot.controls().to_vec(), -tol / 16., power, 2.);
    assert!(tail(2.).valid_controls(tol), "bounded left density");
    assert!(
        !tail(1.5).valid_controls(tol),
        "unbounded negative left density"
    );
}

#[test]
fn put_roundoff_beyond_tolerance_is_rejected_even_when_controls_pass() {
    let knots: Vec<_> = (1..=15).map(|i| f64::from(i) * 0.1).collect();
    let pilot = intrinsic_pilot(knots.clone(), 2., 2.);
    let tol = 2_f64.powi(-32);
    let mut calls = pilot.controls().to_vec();
    // Three adjacent puts exactly at the floor. At the shared knot the
    // cubic rounds one call ulp lower when converted to the power basis.
    for call in &mut calls[3..=5] {
        let intrinsic = *call;
        *call -= tol;
        assert_eq!(*call - intrinsic, -tol, "put control at the boundary");
    }
    let curve = Curve::from_controls(&knots, calls, 0., 2., 2.);
    let put = curve.call(knots[3]) - (1. - knots[3]);
    let minimum = crate::audit::measure_curve(&curve).min_premium;
    assert!(put < -tol, "put at the shared knot: {put}");
    assert!(!curve.valid_controls(tol), "minimum put: {minimum}");
    assert!(curve.valid_controls(-minimum), "minimum put: {minimum}");
}
