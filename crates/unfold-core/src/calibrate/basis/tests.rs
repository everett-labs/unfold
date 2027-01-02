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

use approx::assert_abs_diff_eq;
use approx::assert_relative_eq;
use unfold_pricing::OptionKind::Call as BlackCall;
use unfold_pricing::normalized_price;

use super::*;
use crate::support::error::SolverStatus;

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
    let solve_with_quoted = |quoted: (f64, f64)| -> crate::Result<CallSpline> {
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
        let c_mid = normalized_price(BlackCall, x_mid, w * w);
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
    let c_edge = normalized_price(BlackCall, x_edge, w * w);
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

fn intrinsic_pilot(knots: Vec<f64>, power: f64, rate: f64) -> CallSpline {
    let mut qp = Qp::default();
    let basis = Basis::new(&mut qp, knots, power, rate);
    basis.solve(&vec![0.; qp.num_vars()])
}

fn assert_wing_distribution(curve: &CallSpline, power: f64, rate: f64) {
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
