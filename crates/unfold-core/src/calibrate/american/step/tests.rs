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

mod spot;

use std::slice;

use super::*;
use crate::ContractSpec;
use crate::ErrorKind::SolverFailure;
use crate::ExpiryQuotes;
use crate::OptionChain;
use crate::Quote;
use crate::calibrate::american::AmericanFit;
use crate::calibrate::american::AmericanFitConfig;
use crate::calibrate::american::AmericanSolver;
use crate::calibrate::american::CalendarLimit;
use crate::calibrate::american::CashPolicy;
use crate::calibrate::american::CutStatus;
use crate::calibrate::american::Trial;
use crate::calibrate::american::Trust;
use crate::calibrate::american::propagate_bounds;
use crate::calibrate::probe::Probe;
use crate::calibrate::qp::PredictorPolicy;
use crate::engine::FitConfig;
use crate::engine::Pipeline;
use crate::parity::CarryConfig;
use crate::parity::ParitySolver;
use crate::query::expiry::listed_expiry;
use crate::support::error::SolverStatus;

fn levels(spot: f64, f: f64, discount: Vec<f64>, payments: Vec<f64>) -> DecodedCarry {
    DecodedCarry {
        spot,
        forward: vec![f; discount.len()],
        discount,
        payments,
    }
}

fn futures(forward: f64, discount: Vec<f64>) -> DecodedCarry {
    levels(0., forward, discount, vec![])
}

const SPOT_TIMES: [f64; 3] = [0.25, 0.5, 0.75];

fn bounded(raw: DecodedCarry, monotone: bool) -> Result<DecodedCarry> {
    raw.bounded(None, Some(&SPOT_TIMES), monotone, &[(0.9, 1.); 3])
}

#[test]
fn tiny_bend_clip_preserves_loss_and_slope_with_bounded_slacks() -> Result<()> {
    let scale = BendScale {
        distance: 0.5,
        span: 0.5,
        area: 1.,
        resolution: 1e-4,
        rate_share: 1.,
        linked: true,
        resolved: false,
    };
    // A mandatory move takes the standardized bend from -1 to +1.
    let unit = scale.resolution / scale.distance;
    let clip = 1e-7;
    let bend = scale.penalty(Row::fixed_step(2. * unit), unit, 0., clip, 2., 0.);
    let mut qp = Qp::default();
    bend.add(&mut qp);
    let (x, _) = qp.solve(1e-10)?;
    let s = 1. - clip;
    let loss = 2. * clip * (1. - 0.5 * clip);
    assert!(x.iter().all(|v| v.abs() < 2.), "slacks {x:?}");
    approx::assert_abs_diff_eq!(x[0], s, epsilon = 1e-9);
    // The solver omits the constant half-weighted square at zero slack.
    approx::assert_abs_diff_eq!(qp.eval_objective(&x) + 1., loss, epsilon = 1e-9);
    approx::assert_abs_diff_eq!(qp.eval_objective(&[s, s]) + 1., loss, epsilon = 1e-15);
    approx::assert_abs_diff_eq!(qp.regularizer()(&[s, s]), 0., epsilon = 1e-15);
    approx::assert_abs_diff_eq!(qp.directional_derivative(&x), -4. * clip, epsilon = 1e-15);
    approx::assert_abs_diff_eq!(bend.loss(2. * unit), loss, epsilon = 1e-15);
    Ok(())
}

#[test]
fn disabled_bend_skips_overflowing_residual_and_keeps_ridge() {
    for (weight, clip) in [(0., 1.), (1., 0.)] {
        let bend = Bend {
            row: Row::constant(2.),
            target: f64::MAX,
            scale: 0.5,
            clip,
            weight,
            ridge: 3.,
        };
        assert_eq!(bend.loss(2.), 12.);
    }
}

#[test]
fn pair_terms_handle_locked_wide_and_invalid_pairs() -> Result<()> {
    let tick = 0.05;
    let input = OptionChain::new(
        ContractSpec::linear_spot(crate::ExerciseStyle::American),
        tick,
        vec![ExpiryQuotes::new(
            0.5,
            vec![
                // Locked two-sided pair: upper - lower == 0.0 must saturate without NaN.
                Quote::call(95., 8.0, 8.0),
                Quote::put(95., 3.0, 3.0),
                // Tight pair: combined spread == 2 * (tick_c + tick_p) == 0.20 saturates at 0.5.
                Quote::call(100., 4.95, 5.05),
                Quote::put(100., 4.95, 5.05),
                // Wide pair: combined spread == 4 * (tick_c + tick_p) == 0.40 attenuates by 0.5^6.
                Quote::call(105., 2.90, 3.10),
                Quote::put(105., 7.90, 8.10),
                // One-sided put cannot form an executable parity interval.
                Quote::call(110., 1.0, 1.1),
                Quote::bid_only(OptionKind::Put, 110., 10.9),
            ],
        )],
    );
    let chain = input.prepare()?;
    let row = |strike: f64, kind: OptionKind| {
        chain
            .rows
            .iter()
            .find(|r| r.strike == strike && r.kind == kind)
            .unwrap()
    };
    let leg = |strike: f64, kind: OptionKind, noise: f64, weight: f64| PairLeg {
        row: row(strike, kind),
        noise,
        weight,
    };

    let locked = PairTerms::from_legs(
        leg(95., OptionKind::Call, 0.3, 0.8),
        leg(95., OptionKind::Put, 0.4, 0.6),
    )
    .unwrap();
    approx::assert_abs_diff_eq!(locked.lower, 5.0, epsilon = 1e-15);
    approx::assert_abs_diff_eq!(locked.upper, 5.0, epsilon = 1e-15);
    approx::assert_abs_diff_eq!(locked.mid, 5.0, epsilon = 1e-15);
    approx::assert_abs_diff_eq!(locked.half, 0.0, epsilon = 1e-15);
    approx::assert_abs_diff_eq!(locked.noise, 0.5, epsilon = 1e-15);
    approx::assert_abs_diff_eq!(locked.weight, 0.5 * 0.6, epsilon = 1e-15);

    let tight = PairTerms::from_legs(
        leg(100., OptionKind::Call, 0.3, 0.8),
        leg(100., OptionKind::Put, 0.4, 0.6),
    )
    .unwrap();
    approx::assert_abs_diff_eq!(tight.weight, 0.5 * 0.6, epsilon = 1e-15);

    let wide = PairTerms::from_legs(
        leg(105., OptionKind::Call, 0.3, 0.8),
        leg(105., OptionKind::Put, 0.4, 0.6),
    )
    .unwrap();
    approx::assert_abs_diff_eq!(
        wide.weight,
        (0.1 + 0.4 * 0.5_f64.powi(6)) * 0.6,
        epsilon = 1e-15
    );

    // Invalid ordering, mismatched strikes, one-sided legs, and zero weights are rejected.
    assert!(
        PairTerms::from_legs(
            leg(100., OptionKind::Put, 0.3, 1.0),
            leg(100., OptionKind::Call, 0.4, 1.0),
        )
        .is_none()
    );
    assert!(
        PairTerms::from_legs(
            leg(100., OptionKind::Call, 0.3, 1.0),
            leg(105., OptionKind::Put, 0.4, 1.0),
        )
        .is_none()
    );
    assert!(
        PairTerms::from_legs(
            leg(110., OptionKind::Call, 0.3, 1.0),
            leg(110., OptionKind::Put, 0.4, 1.0),
        )
        .is_none()
    );
    assert!(
        PairTerms::from_legs(
            leg(100., OptionKind::Call, 0.3, 1.0),
            leg(100., OptionKind::Put, 0.4, 0.0),
        )
        .is_none()
    );
    Ok(())
}

#[test]
fn spot_bounds_check_raw_and_snapped_cash() -> Result<()> {
    let max_h = carry_caps(SPOT_TIMES[1]).1 * 100.;
    let max_a = carry_caps(SPOT_TIMES[0]).0 * 100.;
    let cash = |a, b| levels(100., 100., vec![1.; 3], vec![a, b, 0.]);
    let rejects = |raw| assert!(bounded(raw, true).is_err_and(|e| e.kind() == SolverFailure));
    for excess in [0.009, 0.011] {
        let negative = cash(-excess, 0.);
        let cumulative = cash(5., max_h - 5. + excess);
        let mut prepaid = cash(0., 0.);
        prepaid.forward[0] = max_a + excess;
        assert_eq!(bounded(prepaid.clone(), false)?.forward[0], max_a + excess);
        if excess < 0.01 {
            assert_eq!(bounded(negative, true)?.payments[0], 0.);
            assert_eq!(bounded(cumulative, true)?.payments[1], max_h - 5.);
            assert_eq!(bounded(prepaid, true)?.forward[0], max_a);
        } else {
            [negative, cumulative, prepaid]
                .into_iter()
                .for_each(rejects);
        }
    }
    assert!(bounded(cash(-0.009, max_h + 0.012), true).is_err());
    assert!(bounded(cash(10.009, max_h - 10. + 0.009), true).is_err());
    // A positive bilinear term df*dd from a feasible linearized step
    // (A + D*df + F*dd <= max_a) is projected rather than rejected, while
    // an actual linearized breach beyond cash_tol still fails.
    let prev_input = OptionChain::new(
        ContractSpec::linear_spot(crate::ExerciseStyle::American),
        0.01,
        SPOT_TIMES
            .into_iter()
            .map(|t| {
                ExpiryQuotes::new(
                    t,
                    vec![Quote::call(100., 4.9, 5.1), Quote::put(100., 4.9, 5.1)],
                )
            })
            .collect(),
    );
    let prev_chain = prev_input.prepare()?;
    let base = ParitySolver::new(&CarryConfig::default()).estimate(&prev_chain)?;
    let at = trial_carry(
        &base,
        &prev_chain,
        100.,
        vec![100.; 3],
        vec![0.95; 3],
        vec![0.; 3],
    )?;
    let df = 5.;
    let dd = (max_a - at.a[0] - at.d[0] * df) / at.f[0];
    let mut bilinear = levels(100., at.f[0] + df, vec![at.d[0] + dd; 3], vec![0.; 3]);
    assert!(bilinear.forward[0] * bilinear.discount[0] > max_a + 0.01);
    let projected =
        bilinear
            .clone()
            .bounded(Some(&at), Some(&SPOT_TIMES), true, &[(0.9, 1.); 3])?;
    assert!((projected.forward[0] * projected.discount[0] - max_a).abs() < 1e-12);
    bilinear.forward[0] += 0.02 / bilinear.discount[0];
    assert!(
        bilinear
            .bounded(Some(&at), Some(&SPOT_TIMES), true, &[(0.9, 1.); 3])
            .is_err_and(|e| e.kind() == SolverFailure)
    );
    for bad in [0., -1., f64::INFINITY, f64::NAN] {
        rejects(levels(bad, 100., vec![1.; 3], vec![0.; 3]));
        rejects(levels(100., bad, vec![1.; 3], vec![0.; 3]));
        rejects(levels(100., 100., vec![bad; 3], vec![0.; 3]));
        if bad != 0. {
            assert!(bounded(levels(100., 100., vec![1.; 3], vec![bad; 3]), true).is_err());
        }
    }
    Ok(())
}

#[test]
fn realized_merit_uses_snapped_forward_and_payment() -> Result<()> {
    const TICK: f64 = 0.01;
    let at = levels(100., 100., vec![1.; 3], vec![0.; 3]);
    let mut raw = at.clone();
    let cap = carry_caps(SPOT_TIMES[0]).0 * at.spot;
    raw.forward[0] = cap + 0.008;
    raw.payments[1] = -0.009;
    let mut qp = Qp::default();
    let mut model = Variables::default();
    let df = model.free(&mut qp, CarryVar::Forward(0), TICK);
    let dh = model.free(&mut qp, CarryVar::Payment(1), 2. * TICK);
    qp.penalty(df + dh, 3.);
    model.regularizer = Regularizer::new(qp.regularizer());
    let (f, h) = (raw.forward[0] - at.forward[0], raw.payments[1]);
    let x = [f / TICK, h / (2. * TICK)];
    let predicted = 3. * (f + h).powi(2);
    model.evaluate(&x, 0., &at, &bounded(raw, true)?);
    approx::assert_abs_diff_eq!(model.predicted, predicted, epsilon = 1e-12);
    approx::assert_abs_diff_eq!(model.change, 3. * (cap - 100.).powi(2), epsilon = 1e-12);
    Ok(())
}

#[test]
fn decoded_carry_only_snaps_within_one_basis_point() -> Result<()> {
    let decode =
        |f, a, b, monotone| futures(f, vec![a, b]).bounded(None, None, monotone, &[(0.9, 1.); 2]);
    assert_eq!(decode(100., 1.00009, 0.89991, true)?.discount, [1., 0.9]);
    assert_eq!(decode(100., 0.95, 0.95009, true)?.discount, [0.95; 2]);
    assert_eq!(decode(100., 0.95, 0.98, false)?.discount, [0.95, 0.98]);
    for (a, b) in [
        (1.00011, 0.95),
        (0.95, 0.89989),
        (0.95, 0.95011),
        (0.89991, 0.90009),
    ] {
        assert!(decode(100., a, b, true).is_err_and(|e| e.kind() == SolverFailure));
    }
    Ok(())
}

#[test]
fn decoded_carry_requires_finite_positive_levels() {
    let decode = |f, d| futures(f, vec![d]).bounded(None, None, false, &[(0., 1.)]);
    assert!(decode(100., 0.94).is_ok());
    for bad in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(decode(bad, 0.94).is_err());
        assert!(decode(100., bad).is_err());
    }
}

#[test]
fn fixed_discount_and_heterogeneous_bounds() -> Result<()> {
    for fixed in [0.98, 0.985] {
        let mut bounds = [(0.9, 1.), (fixed, fixed), (0.95, 0.99)];
        propagate_bounds(&mut bounds);
        assert_eq!(bounds, [(fixed, 1.), (fixed, fixed), (0.95, fixed)]);
        let raw = futures(100., vec![fixed - 0.00001, fixed, fixed + 0.00001]);
        assert_eq!(raw.bounded(None, None, true, &bounds)?.discount, [fixed; 3]);
    }
    Ok(())
}

#[test]
fn snapped_discount_uses_realized_carry_merit() -> Result<()> {
    let at = [0.98, 0.98];
    let mut qp = Qp::default();
    let mut model = Variables::default();
    let _forward = qp.var();
    for (j, scale) in [1e-4, 2e-4].into_iter().enumerate() {
        let dd = model.free(&mut qp, CarryVar::Discount(j), scale);
        model.metric.push((dd.clone(), 1.));
        qp.penalty(Row::constant(at[j] - 1.) + dd, 1.);
    }
    model.regularizer = Regularizer::new(qp.regularizer());
    let x = [0., -0.2, 0.25];
    let raw = futures(100., vec![0.97998, 0.98005]);
    let cost = |d: &[f64]| d.iter().map(|v| (1. - v).powi(2)).sum::<f64>();
    let predicted = cost(&raw.discount) - cost(&at);
    let bounded = raw.bounded(None, None, true, &[(0.9, 1.); 2])?;
    let actual = cost(&bounded.discount) - cost(&at);
    assert!(predicted < 0. && actual > 0.);
    model.evaluate(&x, 1., &futures(100., at.to_vec()), &bounded);
    assert!((model.predicted - predicted).abs() < 1e-16);
    assert!((model.change - actual).abs() < 1e-16);
    assert!((model.gradient - 2. * 0.00002_f64.hypot(0.00005)).abs() < 1e-16);
    Ok(())
}

#[test]
fn american_futures_step_improves_repriced_merit() -> Result<()> {
    check_step(StepCase::Merit)
}

#[test]
fn fallback_iv_stays_fixed_under_forward_moves() -> Result<()> {
    check_step(StepCase::CompactSupport)
}

#[test]
fn verify_uses_the_finer_tick_only_for_shared_premium_checks() -> Result<()> {
    check_step(StepCase::MixedTicks(OptionKind::Call))?;
    check_step(StepCase::MixedTicks(OptionKind::Put))?;
    check_step(StepCase::ExcludedCall)
}

enum StepCase {
    Merit,
    CompactSupport,
    MixedTicks(OptionKind),
    ExcludedCall,
}

fn futures_step<'a>(
    probe: &'a Probe<'a>,
    cfg: &'a AmericanFitConfig,
    current: &'a Candidate,
    bounds: &'a [(f64, f64)],
    selected: &'a [bool],
    reliability: &'a [f64],
) -> Step<'a> {
    Step {
        calendar_limit: None,
        spot: None,
        predictor: PredictorPolicy::StandardOnly,
        tangents: None,
        cuts: CutStatus::default(),
        current,
        reliability,
        dynamic_weights: None,
        probe,
        bounds,
        cfg,
        selected,
        damping: 0.1,
        scaled: false,
        basis: 0.0,
        basis_active: false,
        funding_prior: None,
        dividend_prior: None,
        fixed_curve_shift: None,
        model: Variables::default(),
    }
}

fn calendar_book() -> OptionChain {
    let spec =
        ContractSpec::linear_futures(crate::ExerciseStyle::American, crate::PremiumStyle::Upfront);
    let books = [(0.25, 4.), (1., 8.)].map(|(t, mid)| {
        let quotes = vec![
            Quote::call(100., mid - 0.01, mid + 0.01),
            Quote::put(100., mid - 0.01, mid + 0.01),
        ];
        let mut e = ExpiryQuotes::new(t, quotes);
        e.delivery = Some("A".into());
        e
    });
    OptionChain::new(spec, 0.01, books.into())
}

#[test]
fn line_search_checks_repriced_gain_and_full_step_convergence() -> crate::Result<()> {
    use crate::QuoteSelection::All;

    let mut input = calendar_book();
    input.expiries.truncate(1);
    let chain = input.prepare()?;
    let cfg = AmericanFitConfig::default();
    let base = ParitySolver::new(&cfg.carry_config()).estimate(&chain)?;
    let selection = [ResolvedQuoteSelection::All];
    let probe = Probe::fit(&chain, &base, All, &cfg.spline, &selection)?;
    let steps = cfg.american.min_tree_steps;
    let tol = cfg.spline.solver_tol;
    let make = |s, c| Candidate::new(s, c, input.spec, selection.to_vec(), steps, tol);
    let current = make(probe.solution(), base.clone());
    let mut step = futures_step(&probe, &cfg, &current, &[(0.9, 1.)], &[false; 2], &[1.; 2]);
    step.damping = Trust::INITIAL;
    // Isolate a quadratic loss on a one-unit forward move.
    let start = base.f[0];
    let moved = trial_carry(
        &base,
        &chain,
        base.s0,
        vec![start + 1.],
        base.d.clone(),
        vec![],
    )?;
    step.model.quotes.push(vec![]);
    step.model.pairs.push(vec![]);
    step.model.reg_solution = vec![1.];
    step.model.max_extrapolation = 4.;
    let mut advance =
        |loss: fn(f64) -> f64, slope, ratio, damping_work, outer| -> crate::Result<f64> {
            step.model.regularizer = Regularizer::new(move |x| loss(x[0]));
            step.model.change = loss(1.);
            step.model.slope = slope;
            step.model.predicted = step.model.change / ratio;
            step.model.damping_work = damping_work;
            let candidate = make(probe.solution(), moved.clone());
            let mut trial = Trial::verify(
                &step,
                (candidate, SolverStatus::Solved, TerminalPrices::default()),
            )?;
            trial.accelerate(&step, &make, outer);
            Ok(trial.candidate.surface.carry().forwards()[0])
        };

    // The minimum at 1.5 is feasible and improves the loss in every case.
    let short = |x: f64| 0.4 * x * (x - 3.);
    for (ratio, work) in [(0.8, 0.), (1.15, 0.), (0.8, 0.6)] {
        assert_eq!(
            advance(short, -1.2, ratio, work, None)?,
            start + 1.,
            "ratio={ratio}, work={work}"
        );
    }
    for (ratio, work) in [(1.16, 0.), (0.85, 0.6)] {
        let alpha = advance(short, -1.2, ratio, work, None)? - start;
        assert!(
            alpha > 1. && short(alpha) < short(1.),
            "ratio={ratio}, work={work}, alpha={alpha}"
        );
    }

    // Overshooting a minimum at 0.6 still decreases the loss, so an
    // accept/reject-only policy would keep crossing it.
    let overshoot = |x: f64| x * (x - 1.2);
    let forward = advance(overshoot, -1.2, 1. / 3., 0., None)?;
    approx::assert_abs_diff_eq!(forward, start + 0.6, epsilon = 1e-12);

    // A proposal for a longer move may use a relaxed gain check,
    // but that cannot justify contracting an already accurate step.
    let steep = |x: f64| x * (0.9 * x - 1.);
    assert_eq!(advance(steep, -1., 0.8, 0., Some(1.45))?, start + 1.);

    let concave = |x: f64| -x * (1. + x);
    let forward = advance(concave, -1., 4., 0., None)?;
    assert!(concave(forward - start) < concave(1.), "forward={forward}");

    let exact = |x: f64| (x - 1.).powi(2) - 1.;
    let forward = advance(exact, -2., 1., 0., Some(2.))?;
    assert!(
        forward > start + 1. && forward <= start + 1.45,
        "forward={forward}, start={start}"
    );
    assert!(
        exact(forward - start) < 0.75 * exact(1.),
        "forward={forward}, start={start}"
    );

    // Cross the kink of 200 |x| + 50 y + y²/2 a quarter of the way
    // along a heavily damped step. Halving improves the loss, but the
    // remaining y gradient alone rules out convergence.
    step.scaled = true;
    step.damping = 5e6;
    let dx = 200. / (2. * step.damping);
    let dy = -50. / (2. * step.damping);
    let loss = move |p: &[f64]| {
        200. * ((p[0] - dx / 4.).abs() - dx / 4.) + 50. * p[1] + 0.5 * p[1].powi(2)
    };
    step.model.reg_solution = vec![dx, dy];
    step.model.regularizer = Regularizer::new(loss);
    step.model.change = loss(&[dx, dy]);
    step.model.gradient = 200_f64.hypot(50.);
    let slope = -200. * dx + 50. * dy;
    let predicted = slope + 0.5 * dy.powi(2);
    for (slope, predicted, adopted) in [
        (slope, -0.006, false),
        (f64::NAN, predicted, false),
        (slope, predicted, true),
    ] {
        step.model.slope = slope;
        step.model.predicted = predicted;
        let mut trial = Trial::verify(
            &step,
            (
                make(probe.solution(), moved.clone()),
                SolverStatus::Solved,
                TerminalPrices::default(),
            ),
        )?;
        assert_eq!(trial.bracket(&step, &make, 0.1, 1.), adopted);
        assert_eq!(trial.change < 0., adopted);
        assert!(
            !trial.converged(0.1, 1.),
            "slope={slope}, predicted={predicted}"
        );
    }
    Ok(())
}

#[test]
fn single_comparable_delivery_tracks_the_trial_forward_on_both_sides_of_the_seed()
-> crate::Result<()> {
    let mut input = calendar_book();
    // The tick is large enough that the forward sets the tolerance cap.
    input.tick = 0.02;
    let chain = input.prepare()?;
    let cfg = AmericanFitConfig::default();
    let base = ParitySolver::new(&cfg.carry_config()).estimate(&chain)?;
    let selection = [ResolvedQuoteSelection::All; 2];
    let probe = Probe::fit(
        &chain,
        &base,
        crate::QuoteSelection::All,
        &cfg.spline,
        &selection,
    )?;
    let current = Candidate::new(
        probe.solution(),
        base.clone(),
        input.spec,
        selection.to_vec(),
        cfg.american.min_tree_steps,
        cfg.spline.solver_tol,
    );
    let mut step = futures_step(
        &probe,
        &cfg,
        &current,
        &[(0.9, 1.); 2],
        &[true; 4],
        &[1.; 4],
    );

    let mut mixed = input.clone();
    let mut other = ExpiryQuotes::new(0.5, vec![Quote::call(25., 1.98, 2.02)]);
    other.delivery = Some("B".into());
    other.public_forward = Some(25.);
    mixed.expiries.push(other);
    let mixed = mixed.prepare()?;
    let seed = ParitySolver::new(&cfg.carry_config())
        .screen_american(&mixed, crate::QuoteSelection::All)?
        .carry;
    for (full, raw) in [(&chain, &base), (&mixed, &seed)] {
        step.calendar_limit = CalendarLimit::for_futures(full, raw, &cfg.spline);
        for forward in [95., 105.] {
            let trial = trial_carry(
                &base,
                &chain,
                base.s0,
                vec![forward; 2],
                base.d.clone(),
                vec![],
            )?;
            approx::assert_abs_diff_eq!(
                step.calendar_tolerance(&trial),
                1e-4 * forward,
                epsilon = 1e-12
            );
        }
    }
    Ok(())
}

#[test]
fn futures_calendar_moves_both_legs_with_one_forward() -> crate::Result<()> {
    use crate::OptionKind::Call;
    use crate::QuoteSelection;

    let input = calendar_book();
    let spec = input.spec;
    let chain = input.prepare()?;
    let cfg = AmericanFitConfig::default();
    let base = ParitySolver::new(&cfg.carry_config()).estimate(&chain)?;
    let carry = trial_carry(&base, &chain, base.s0, vec![100.; 2], vec![1.; 2], vec![])?;
    let selection = [ResolvedQuoteSelection::All; 2];
    let probe = Probe::fit(&chain, &carry, QuoteSelection::All, &cfg.spline, &selection)?;
    let current = Candidate::new(
        probe.solution(),
        carry.clone(),
        spec,
        selection.to_vec(),
        cfg.american.min_tree_steps,
        cfg.spline.solver_tol,
    );
    let mut step = futures_step(
        &probe,
        &cfg,
        &current,
        &[(0.9, 1.); 2],
        &[true; 4],
        &[1.; 4],
    );
    let mut qp = Qp::default();
    let bases = [0, 1].map(|j| {
        let tick = input.tick / carry.a[j];
        Basis::around(&mut qp, current.curve(j), tick, f64::EPSILON.sqrt() * tick)
    });
    step.build(&mut qp, &bases, &mut vec![])?;
    let movement = step
        .calendar_move(0, 1, Call, 100.)
        .expect("both legs quoted");
    assert!(step.calendar_move(0, 1, Call, 110.).is_none());

    let mut columns = Vec::new();
    step.calendar_columns(&current, &bases, |direction, surface| {
        columns.push((direction, surface.clone()));
    })?;
    let (_, shifted) = columns
        .iter()
        .find(|(_, s)| s.carry().forwards()[0] > 100.)
        .expect("shared forward perturbation");
    let forwards = shifted.carry().forwards();
    assert_eq!(forwards[0], forwards[1]);
    for j in [0, 1] {
        assert!(
            columns.iter().any(|(_, s)| s.carry().d[j] < 1.),
            "missing discount perturbation at expiry {j}"
        );
    }

    // At zero rates, direct repricing isolates the shared forward derivative.
    let gap = |s: &Candidate| -> Result<f64> {
        Ok(listed_expiry(s.queries(), 0).unwrap().price(Call, 100.)?
            - listed_expiry(s.queries(), 1).unwrap().price(Call, 100.)?)
    };
    let delta = gap(shifted)? - gap(&current)?;
    assert!(
        delta.abs() > 1e-7,
        "forward displacement changed gap by {delta}"
    );
    let mut x = vec![0.; qp.num_vars()];
    let &(_, col, scale) = step
        .model
        .free_carry
        .iter()
        .find(|(var, _, _)| matches!(var, CarryVar::Forward(_)))
        .unwrap();
    x[col] = (forwards[0] - 100.) / scale;
    approx::assert_abs_diff_eq!(movement.eval(&x), delta, epsilon = 1e-7);
    Ok(())
}

fn verify_mixed_tick_step(
    step: &Step<'_>,
    current: &Candidate,
    trial: &Candidate,
    strike: f64,
    fine: f64,
    fine_call: bool,
) -> Result<()> {
    let before = listed_expiry(current.queries(), 0).unwrap().pricer();
    let after = listed_expiry(trial.queries(), 0).unwrap().pricer();
    let delta = |kind| -> Result<_> {
        let price = before.price(kind, strike)? - after.price(kind, strike)?;
        let old = before.early_exercise_premium(kind, strike)?;
        let new = after.early_exercise_premium(kind, strike)?;
        Ok((price.abs(), (old - new).abs()))
    };
    let (call, shared) = delta(OptionKind::Call)?;
    let (put, premium) = delta(OptionKind::Put)?;
    // The call price dominates only when the call has the finer tick.
    assert!(call > shared && shared > put.max(premium).max(0.01 * (100. - strike)));
    let (_, movement) = step.verify(trial, &mut TerminalPrices::default())?;
    let expected = if fine_call { call } else { shared };
    approx::assert_abs_diff_eq!(movement, expected / fine, epsilon = 1e-8);
    Ok(())
}

fn verify_regularized_step(
    chain: &PreparedChain<'_>,
    carry: &Carry,
    reliability: &[f64],
    step: &Step<'_>,
    current: &Candidate,
    trial: &Candidate,
    fixed: f64,
) -> Result<()> {
    assert_eq!(trial.carry().d[0], fixed);
    // One ATM pair leaves the published discount prior at full strength.
    let radius = (1. - (-0.03_f64).exp()) / 2.;
    let cost = |f: f64, d: f64| {
        1e-6 * ((f - carry.f[0]) / 0.01).powi(2)
            + 0.5 * ((f - 100.) / 0.05).powi(2)
            + 2. * (d - 1.).powi(2)
            + 0.08 * ((d - 1. + radius) / radius).powi(2)
    };
    let regularizer = cost(trial.carry().f[0], fixed) - cost(carry.f[0], carry.d[0]);
    let (change, movement) = step.verify(trial, &mut TerminalPrices::default())?;
    assert!(step.model.predicted < 0. && change < 0.);
    let before = listed_expiry(current.queries(), 0).unwrap().pricer();
    let after = listed_expiry(trial.queries(), 0).unwrap().pricer();
    let (mut largest, mut loss_change) = (0_f64, 0.);
    for (r, weight) in chain.rows.iter().zip(reliability) {
        let mid = r.raw_spread().unwrap().midpoint().value();
        let loss = |price: f64| {
            let z = (price - mid).abs() / r.tick.hypot(0.1);
            if z <= 1. { z * z / 2. } else { z - 0.5 }
        };
        let a = before.price(r.kind, r.strike)?;
        let b = after.price(r.kind, r.strike)?;
        loss_change += weight * (loss(b) - loss(a));
        let parity = |c: &Carry| c.d[0] * (c.f[0] - r.strike);
        let new = trial.carry();
        largest = largest
            .max((new.f[0] - carry.f[0]).abs() / r.tick)
            .max((parity(new) - parity(carry)).abs() / r.tick)
            .max((b - a).abs() / r.tick);
        for kind in [OptionKind::Call, OptionKind::Put] {
            let old_eep = before.early_exercise_premium(kind, r.strike)?;
            let new_eep = after.early_exercise_premium(kind, r.strike)?;
            largest = largest.max((new_eep - old_eep).abs() / r.tick);
        }
    }
    assert!((change - regularizer - loss_change).abs() < 1e-8);
    assert!(largest > 0. && (movement - largest).abs() < 1e-8);
    Ok(())
}

fn check_step(case: StepCase) -> Result<()> {
    use crate::ExerciseStyle::American;
    use crate::PremiumStyle::Upfront;
    use crate::QuoteSelection;

    let spec = ContractSpec::linear_futures(American, Upfront);
    let mut quotes = vec![
        Quote::put(90., 1.4, 1.6),
        Quote::put(100., 5.5, 5.7),
        Quote::call(100., 5.5, 5.7),
        Quote::call(110., 1.9, 2.1),
    ];
    let compact_support = matches!(case, StepCase::CompactSupport);
    let mixed = matches!(case, StepCase::MixedTicks(_) | StepCase::ExcludedCall);
    let fine_call = matches!(case, StepCase::MixedTicks(OptionKind::Call));
    let (k, fine) = (97.5, 0.0001);
    if mixed {
        let mut put = Quote::put(k, 4.3, 4.5);
        let mut call = Quote::call(k, 6.76, 6.96);
        call.tick = fine_call.then_some(fine);
        put.tick = (!fine_call).then_some(fine);
        if matches!(case, StepCase::ExcludedCall) {
            // Same-side bids cannot form a parity pair. Only the OTM put is selected.
            put.ask = None;
            call.ask = None;
        }
        quotes.extend([put, call]);
    }
    if compact_support {
        let mut itm = Quote::call(85., 15.9, 16.1);
        itm.tick = Some(0.0001);
        quotes.push(itm);
    }
    let mut expiry = ExpiryQuotes::new(if mixed { 10. } else { 0.5 }, quotes);
    expiry.public_forward = Some(100.);
    let input = OptionChain::new(spec, 0.01, vec![expiry]);
    let chain = input.prepare()?;
    let mut cfg = AmericanFitConfig::default();
    cfg.spline.noise_floor_vp = 0.;
    let carry = ParitySolver::new(&cfg.carry_config()).estimate(&chain)?;
    let policy = QuoteSelection::OtmOnly;
    let selected = chain.selected_rows(&carry.f, policy);
    let selection = [ResolvedQuoteSelection::OtmOnly];
    let probe = Probe::fit(&chain, &carry, policy, &cfg.spline, &selection)?;
    let tol = cfg.spline.solver_tol;
    let steps = cfg.american.min_tree_steps;
    let surface = |s, c| Candidate::new(s, c, spec, selection.to_vec(), steps, tol);
    let mut solution = probe.solution();
    let fixed = if compact_support {
        // A convex spline with zero call value beyond 1.08 forwards.
        let mut qp = Qp::default();
        let basis = Basis::new(&mut qp, vec![0.92, 0.96, 1., 1.04, 1.08], 2., 2.);
        solution.slices[0].curve = basis.solve(&vec![0.; qp.num_vars()]);
        carry.d[0]
    } else if mixed {
        0.59
    } else {
        0.9855
    };
    let discount = |d| trial_carry(&carry, &chain, carry.s0, vec![100.], vec![d], vec![]);
    let current = surface(solution, if mixed { discount(0.6)? } else { carry.clone() });
    let reliability = chain
        .rows
        .iter()
        .map(|r| if r.kind == OptionKind::Put { 0.5 } else { 1. })
        .collect::<Vec<_>>();
    let bounds = [(fixed, fixed)];
    let mut step = futures_step(&probe, &cfg, &current, &bounds, &selected, &reliability);
    let mut qp = Qp::default();
    let tick = input.tick / carry.premium_scale(0);
    let basis = Basis::around(&mut qp, current.curve(0), tick, f64::EPSILON.sqrt() * tick);
    let spline_vars = qp.num_vars();
    let mut pending = vec![];
    step.build(&mut qp, slice::from_ref(&basis), &mut pending)?;
    if mixed {
        let trial = surface(probe.solution(), discount(fixed)?);
        return verify_mixed_tick_step(&step, &current, &trial, k, fine, fine_call);
    }
    if compact_support {
        let mut x = vec![0.; qp.num_vars()];
        x[spline_vars] = 0.01; // Forward shift in ticks, holding the spline fixed.
        let solution = spline_solution(vec![basis.solve(&x)], &probe.observations);
        let trial = surface(solution, step.decode(&x)?);
        let shift = trial.carry().f[0] - carry.f[0];
        approx::assert_abs_diff_eq!(shift, 0.01 * input.tick, epsilon = 1e-12);
        let quote = step.model.quotes[0]
            .iter()
            .find(|m| m.row.strike == 110.)
            .unwrap();
        let price = |s: &Candidate| {
            assert!(!exercise_iv_status(s.data.as_ref(), 0, 110.).1);
            listed_expiry(s.queries(), 0)
                .unwrap()
                .pricer()
                .price(OptionKind::Call, 110.)
        };
        let (a, b) = (price(&current)?, price(&trial)?);
        assert!(a > 0. && b > 0. && (b - a).abs() > 1e-9);
        approx::assert_abs_diff_eq!(quote.movement.eval(&x), b - a, epsilon = 1e-9);
        return Ok(());
    }
    assert!((fixed - carry.d[0]).abs() > 1e-4);
    for loss in pending {
        loss.expand(&mut qp);
    }
    let (x, _) = qp.solve(tol)?;
    let solution = spline_solution(vec![basis.solve(&x)], &probe.observations);
    let trial = surface(solution, step.decode(&x)?);
    verify_regularized_step(&chain, &carry, &reliability, &step, &current, &trial, fixed)
}

fn binomial_futures_expiries(times: [f64; 4], true_rate: f64) -> Vec<ExpiryQuotes> {
    // Independent binomial rollback for American upfront futures (zero futures drift).
    let binomial = |kind: OptionKind, k: f64, steps: usize| -> f64 {
        const DT: f64 = 1. / 400.;
        let up = (0.25 * DT.sqrt()).exp();
        let p = 1. / (1. + up);
        let disc = (-true_rate * DT).exp();
        let sign = if kind == OptionKind::Call { 1. } else { -1. };
        let mut values = vec![0.; steps + 2];
        for n in (0..=steps).rev() {
            let mut f = 100. * up.powi(-(n as i32));
            for i in 0..=n {
                let hold = disc * ((1. - p) * values[i] + p * values[i + 1]);
                values[i] = hold.max(sign * (f - k));
                f *= up * up;
            }
        }
        values[0]
    };
    [200usize, 300, 400, 500]
        .into_iter()
        .zip(times)
        .map(|(steps, t)| {
            let mut quotes = Vec::new();
            for k in (84..=116).step_by(4).map(f64::from) {
                let c = binomial(OptionKind::Call, k, steps);
                let p = binomial(OptionKind::Put, k, steps);
                quotes.push(if c > 0.015 {
                    Quote::call(k, c - 0.005, c + 0.005)
                } else {
                    Quote::ask_only(OptionKind::Call, k, c + 0.005)
                });
                quotes.push(if p > 0.015 {
                    Quote::put(k, p - 0.005, p + 0.005)
                } else {
                    Quote::ask_only(OptionKind::Put, k, p + 0.005)
                });
            }
            let mut e = ExpiryQuotes::new(t, quotes);
            e.delivery = Some("A".into());
            e
        })
        .collect()
}

fn assert_funding_qp_matches_predicted(
    step: &Step<'_>,
    x: &[f64],
    tick: f64,
    tol: f64,
    predicted_rate_change: f64,
) -> Result<()> {
    let linear = step.linearize()?;
    let mut fund_step = Step {
        calendar_limit: None,
        spot: None,
        predictor: PredictorPolicy::StandardOnly,
        tangents: None,
        cuts: CutStatus::default(),
        current: step.current,
        reliability: step.reliability,
        dynamic_weights: None,
        probe: step.probe,
        bounds: step.bounds,
        cfg: step.cfg,
        selected: step.selected,
        damping: 0.0,
        scaled: false,
        basis: step.basis,
        basis_active: false,
        funding_prior: None,
        dividend_prior: None,
        fixed_curve_shift: None,
        model: Variables::default(),
    };
    let mut fund_qp = Qp::default();
    for (j, &f) in step.current.carry().f.iter().enumerate() {
        let scale = tick / f;
        let dd = fund_step
            .model
            .free(&mut fund_qp, CarryVar::Discount(j), scale);
        fund_step.model.discounts.push(dd);
    }
    fund_step.add_funding(&mut fund_qp, &linear, None);
    let mut fund_at_zero = fund_qp.clone();
    let mut fund_at_x = fund_qp;
    for (dd_row, step_dd) in fund_step.model.discounts.iter().zip(&step.model.discounts) {
        let target = step_dd.eval(x);
        fund_at_zero.le(dd_row.clone(), Row::constant(0.0));
        fund_at_zero.le(Row::constant(0.0), dd_row.clone());
        fund_at_x.le(dd_row.clone(), Row::constant(target));
        fund_at_x.le(Row::constant(target), dd_row.clone());
    }
    if fund_step.model.active_basis {
        let db_row = fund_step.model.basis_move.clone();
        let target = step.model.basis_move.eval(x);
        fund_at_zero.le(db_row.clone(), Row::constant(0.0));
        fund_at_zero.le(Row::constant(0.0), db_row.clone());
        fund_at_x.le(db_row.clone(), Row::constant(target));
        fund_at_x.le(Row::constant(target), db_row);
    }
    let x0 = fund_at_zero.solve(tol)?.0;
    let x1 = fund_at_x.solve(tol)?.0;
    let qp_funding_delta = fund_at_x.eval_objective(&x1) - fund_at_zero.eval_objective(&x0);
    approx::assert_abs_diff_eq!(qp_funding_delta, predicted_rate_change, epsilon = 1e-9);
    Ok(())
}

fn assert_high_damping_shrinks_basis(
    step: &Step<'_>,
    tick: f64,
    tol: f64,
    init_basis: f64,
) -> Result<()> {
    let mut high_step = Step {
        calendar_limit: None,
        spot: None,
        predictor: PredictorPolicy::StandardOnly,
        tangents: None,
        cuts: CutStatus::default(),
        current: step.current,
        reliability: step.reliability,
        dynamic_weights: None,
        probe: step.probe,
        bounds: step.bounds,
        cfg: step.cfg,
        selected: step.selected,
        damping: 100.0,
        scaled: false,
        basis: init_basis,
        basis_active: false,
        funding_prior: None,
        dividend_prior: None,
        fixed_curve_shift: None,
        model: Variables::default(),
    };
    let mut high_qp = Qp::default();
    let high_bases = (0..4)
        .map(|j| {
            let scaled_tick = tick / step.current.carry().premium_scale(j);
            Basis::around(
                &mut high_qp,
                step.current.curve(j),
                scaled_tick,
                f64::EPSILON.sqrt() * scaled_tick,
            )
        })
        .collect::<Vec<_>>();
    let mut high_pending = vec![];
    high_step.build(&mut high_qp, &high_bases, &mut high_pending)?;
    for loss in high_pending {
        loss.expand(&mut high_qp);
    }
    let (x_high, _) = high_qp.solve(tol)?;
    high_step.decode(&x_high)?;
    assert!(
        (high_step.model.next_basis - init_basis).abs()
            < 0.5 * (step.model.next_basis - init_basis).abs(),
        "high damping failed to damp basis_move: low={} high={} init={init_basis}",
        step.model.next_basis,
        high_step.model.next_basis
    );
    assert!(high_step.model.gradient > 0.0);
    Ok(())
}

#[test]
fn rate_prior_predicted_and_verified_merit_match_huber_deadband() -> Result<()> {
    use crate::ExerciseStyle::American;
    use crate::PremiumStyle::Upfront;
    use crate::QuoteSelection;
    use crate::RatePoint;

    let spec = ContractSpec::linear_futures(American, Upfront);
    let times: [f64; 4] = [0.5, 0.75, 1.0, 1.25];
    let true_rate: f64 = 0.04;
    let expiries = binomial_futures_expiries(times, true_rate);

    // Check all four regimes:
    // 1. Inside deadband (zero penalty, no basis)
    // 2. Single-expiry +80bp offset (outside deadband, no shared basis)
    // 3. Uniform +200bp offset from basis = 0 (activates shared basis)
    // 4. Uniform +200bp offset starting from nonzero basis = -0.015
    let cases: Vec<(Vec<RatePoint>, f64, bool, bool)> = vec![
        (vec![RatePoint::new(0.5, 0.041)], 0.0, false, true),
        (
            vec![
                RatePoint::new(0.5, 0.04),
                RatePoint::new(0.75, 0.04),
                RatePoint::new(1.0, 0.04),
                RatePoint::new(1.25, 0.048),
            ],
            0.0,
            false,
            false,
        ),
        (vec![RatePoint::new(0.5, 0.060)], 0.0, true, false),
        (vec![RatePoint::new(0.5, 0.060)], -0.015, true, false),
    ];

    for (rate_curve, init_basis, expect_basis, expect_zero_cost) in cases {
        let mut input = OptionChain::new(spec, 0.01, expiries.clone());
        input.rate_curve = rate_curve;
        let chain = input.prepare()?;
        let mut cfg = AmericanFitConfig::default();
        cfg.spline.noise_floor_vp = 0.;
        let carry = ParitySolver::new(&cfg.carry_config()).estimate(&chain)?;
        let at_d = times.iter().map(|&t| (-true_rate * t).exp()).collect();
        let at_carry = trial_carry(&carry, &chain, carry.s0, vec![100.; 4], at_d, vec![])?;
        let policy = QuoteSelection::OtmOnly;
        let selected = chain.selected_rows(&at_carry.f, policy);
        let selection = vec![ResolvedQuoteSelection::OtmOnly; 4];
        let probe = Probe::fit(&chain, &at_carry, policy, &cfg.spline, &selection)?;
        let tol = cfg.spline.solver_tol;
        let steps = cfg.american.min_tree_steps;
        let make = |s, c| Candidate::new(s, c, spec, selection.clone(), steps, tol);
        let current = make(probe.solution(), at_carry.clone());
        let bounds = times.map(|t| cfg.discount_bounds(spec, t, false));
        let reliability = vec![1.; chain.rows.len()];
        let mut step = Step {
            calendar_limit: None,
            spot: None,
            predictor: PredictorPolicy::StandardOnly,
            tangents: None,
            cuts: CutStatus::default(),
            current: &current,
            reliability: &reliability,
            dynamic_weights: None,
            probe: &probe,
            bounds: &bounds,
            cfg: &cfg,
            selected: &selected,
            damping: 1e-4,
            scaled: false,
            basis: init_basis,
            basis_active: false,
            funding_prior: None,
            dividend_prior: None,
            fixed_curve_shift: None,
            model: Variables::default(),
        };
        let mut qp = Qp::default();
        let bases = (0..4)
            .map(|j| {
                let tick = input.tick / at_carry.premium_scale(j);
                Basis::around(&mut qp, current.curve(j), tick, f64::EPSILON.sqrt() * tick)
            })
            .collect::<Vec<_>>();
        let mut pending = vec![];
        step.build(&mut qp, &bases, &mut pending)?;
        for loss in pending {
            loss.expand(&mut qp);
        }
        assert_eq!(step.model.active_basis, expect_basis);
        let (x, _) = qp.solve(tol)?;
        let curves = bases.iter().map(|b| b.solve(&x)).collect();
        let next_carry = step.decode(&x)?;
        let trial = make(
            spline_solution(curves, &probe.observations),
            next_carry.clone(),
        );
        let predicted_rate_change = step.predicted_rate_change(&x);
        let exact_rate_change = step.exact_rate_change(&next_carry);
        if expect_zero_cost {
            assert_eq!(predicted_rate_change, 0.0);
            assert_eq!(exact_rate_change, 0.0);
        } else {
            assert!(
                predicted_rate_change.abs() > 1e-9,
                "expected non-zero funding change, got {predicted_rate_change}"
            );
        }
        if expect_basis {
            assert!(
                step.model.next_basis < -0.005,
                "next_basis={}",
                step.model.next_basis
            );
            // High trust-region damping must shrink the basis move and report
            // a positive KKT gradient without inspecting metric internals.
            assert_high_damping_shrinks_basis(&step, input.tick, tol, init_basis)?;
        }

        // Non-circular check on the full QP objective: pin every spline, carry,
        // and basis decision variable to 0 so slacks take their optimal baseline
        // values, and verify `qp(x) - qp(0) == step.model.predicted + damping`.
        // Moving `add_funding` before `qp.regularizer()` would double-count
        // funding in `step.model.predicted` and immediately fail this check.
        let mut qp_zero = qp.clone();
        let zero_vars = step
            .model
            .free_carry
            .iter()
            .map(|&(_, col, _)| col)
            .max()
            .map_or(0, |c| c + 1);
        for col in 0..zero_vars {
            let row = Row::var(col);
            qp_zero.le(row.clone(), Row::constant(0.0));
            qp_zero.le(Row::constant(0.0), row);
        }
        if step.model.active_basis {
            let db = step.model.basis_move.clone();
            qp_zero.le(db.clone(), Row::constant(0.0));
            qp_zero.le(Row::constant(0.0), db);
        }
        let x_zero = qp_zero.solve(tol)?.0;
        let damping_cost: f64 = step
            .model
            .metric
            .iter()
            .map(|(r, w)| step.damping * w * r.eval(&x).powi(2))
            .sum();
        let candidate = qp.eval_objective(&x);
        let baseline = qp_zero.eval_objective(&x_zero);
        // Both independent solves contribute their relative objective gap.
        let gap = tol.max(1e-9);
        approx::assert_abs_diff_eq!(
            candidate - baseline,
            step.model.predicted + damping_cost,
            epsilon = gap * (candidate.abs().max(1.) + baseline.abs().max(1.))
        );

        // Independently build a funding-only QP using add_funding and compare
        // Clarabel's optimal funding objective at (dd, db) vs at (0, 0) against
        // step.predicted_rate_change(&x) so any factor-of-2 or sign mismatch fails.
        assert_funding_qp_matches_predicted(&step, &x, input.tick, tol, predicted_rate_change)?;

        // Verify both step.model.predicted (from decode) and verified_change
        // (from verify) actually include the funding term on top of the
        // non-funding regularizer + quote/pair loss decomposition.
        let non_funding_predicted = step.model.regularizer.eval(&x)
            + step
                .model
                .quotes
                .iter()
                .flatten()
                .map(|m| m.change(m.value + m.movement.eval(&x)))
                .sum::<f64>()
            + step
                .model
                .pairs
                .iter()
                .flatten()
                .map(|p| p.change(p.value + p.movement.eval(&x)))
                .sum::<f64>();
        approx::assert_abs_diff_eq!(
            step.model.predicted,
            non_funding_predicted + predicted_rate_change,
            epsilon = 1e-12
        );

        let (verified_change, _) = step.verify(&trial, &mut TerminalPrices::default())?;
        let mut non_funding_verified = step.model.change;
        for (j, quotes) in step.model.quotes.iter().enumerate() {
            let pricer = listed_expiry(trial.queries(), j).unwrap().pricer();
            let mut repriced = Vec::with_capacity(quotes.len());
            for m in quotes {
                let price = pricer.price(m.row.kind, m.row.strike)?;
                repriced.push(price);
                non_funding_verified += m.change(price);
            }
            for p in &step.model.pairs[j] {
                non_funding_verified += p.change(repriced[p.call] - repriced[p.put]);
            }
        }
        approx::assert_abs_diff_eq!(
            verified_change,
            non_funding_verified + exact_rate_change,
            epsilon = 1e-10
        );
        approx::assert_abs_diff_eq!(exact_rate_change, predicted_rate_change, epsilon = 1e-5);

        // Once basis activates, latching basis_active = true with a frozen
        // FundingPrior keeps active_basis = true even if basis later crosses
        // 0.0 at a point where discounts agree with the curve (zero votes);
        // the paired negative control (basis_active = false) stays inactive.
        if expect_basis && init_basis == 0.0 {
            let frozen = step.funding_prior().unwrap().clone();
            let rate_curve = chain.rate_curve.as_ref().unwrap();
            let curve_d = times
                .iter()
                .map(|&t| {
                    let z = step.clamped_curve_rate(rate_curve, 0);
                    (-z * t).exp()
                })
                .collect();
            let agreed_carry =
                trial_carry(&carry, &chain, carry.s0, vec![101.; 4], curve_d, vec![])?;
            let agreed_surface = make(probe.solution(), agreed_carry);
            for basis_active in [false, true] {
                let mut latch_step = Step {
                    calendar_limit: None,
                    spot: None,
                    predictor: PredictorPolicy::StandardOnly,
                    tangents: None,
                    cuts: CutStatus::default(),
                    current: &agreed_surface,
                    reliability: &reliability,
                    dynamic_weights: None,
                    probe: &probe,
                    bounds: &bounds,
                    cfg: &cfg,
                    selected: &selected,
                    damping: 1e-4,
                    scaled: false,
                    basis: 0.0,
                    basis_active,
                    funding_prior: Some(&frozen),
                    dividend_prior: None,
                    fixed_curve_shift: None,
                    model: Variables::default(),
                };
                let mut latch_qp = Qp::default();
                let latch_bases = (0..4)
                    .map(|j| {
                        let tick = input.tick / agreed_surface.carry().premium_scale(j);
                        Basis::around(
                            &mut latch_qp,
                            agreed_surface.curve(j),
                            tick,
                            f64::EPSILON.sqrt() * tick,
                        )
                    })
                    .collect::<Vec<_>>();
                let mut latch_pending = vec![];
                latch_step.build(&mut latch_qp, &latch_bases, &mut latch_pending)?;
                assert_eq!(latch_step.model.active_basis, basis_active);
            }
        }
    }
    Ok(())
}

#[test]
fn single_expiry_funding_prior_freeze_preserves_potential_and_converges() -> Result<()> {
    use crate::ContractSpec;
    use crate::ExerciseStyle::American;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::PremiumStyle::Upfront;
    use crate::Quote;
    use crate::QuoteSelection;
    use crate::RatePoint;

    let spec = ContractSpec::linear_futures(American, Upfront);
    let t = 1.0;
    let true_rate = 0.04;
    let steps = 400usize;
    let binomial = |kind: OptionKind, k: f64| -> f64 {
        let dt = t / steps as f64;
        let up = (0.25 * dt.sqrt()).exp();
        let p = 1. / (1. + up);
        let disc = (-true_rate * dt).exp();
        let sign = if kind == OptionKind::Call { 1. } else { -1. };
        let mut values = vec![0.; steps + 2];
        for n in (0..=steps).rev() {
            let mut f = 100. * up.powi(-(n as i32));
            for i in 0..=n {
                let hold = disc * ((1. - p) * values[i] + p * values[i + 1]);
                values[i] = hold.max(sign * (f - k));
                f *= up * up;
            }
        }
        values[0]
    };

    // Single American expiry under a -200bp shifted curve (where basis
    // stays inactive on a single expiry).
    let tick = 0.01;
    let half = 0.02;
    let mut quotes = Vec::new();
    for k in [80., 88., 96., 100., 104., 112., 120.] {
        let c = binomial(OptionKind::Call, k);
        let p = binomial(OptionKind::Put, k);
        quotes.push(Quote::call(k, c - half, c + half));
        quotes.push(Quote::put(k, p - half, p + half));
    }
    let mut input = OptionChain::new(spec, tick, vec![ExpiryQuotes::new(t, quotes)]);
    input.rate_curve = vec![RatePoint::new(t, true_rate - 0.02)];

    // Part 1: Verify the behavioral Lyapunov conservation law across two
    // nearby states: unfrozen weights vary with `d` and tree Jacobians and
    // produce a nonzero 2-cycle potential sum
    // `L_A(B) - L_A(A) + L_B(A) - L_B(B)`, whereas reusing the frozen
    // FundingPrior restores exact conservation (`== 0`) and matches the QP
    // funding objective delta.
    let chain = input.prepare()?;
    let cfg = AmericanFitConfig {
        quote_selection: QuoteSelection::OtmOnly,
        ..Default::default()
    };
    let screened =
        ParitySolver::new(&cfg.carry_config()).screen_american(&chain, cfg.quote_selection)?;
    let book = &screened.working;
    let raw = &screened.carry;
    let selected = book.selected_rows(&raw.f, cfg.quote_selection);
    let selection = [ResolvedQuoteSelection::OtmOnly];
    let probe = Probe::fit(book, raw, cfg.quote_selection, &cfg.spline, &selection)?;
    let tol = cfg.spline.solver_tol;
    let tree_steps = cfg.american.min_tree_steps;
    let make = |s, c| Candidate::new(s, c, spec, selection.to_vec(), tree_steps, tol);
    let d0 = (-true_rate * t).exp();
    let carry_below = trial_carry(raw, book, raw.s0, vec![100.], vec![d0 - 2e-4], vec![])?;
    let carry_above = trial_carry(raw, book, raw.s0, vec![100.1], vec![d0 + 2e-4], vec![])?;
    let surface_below = make(probe.solution(), carry_below);
    let surface_above = make(probe.solution(), carry_above);
    let bounds = [cfg.discount_bounds(spec, t, false)];
    let reliability = vec![1.0; book.rows.len()];

    macro_rules! build_step {
        ($surface:expr, $prior:expr) => {{
            let mut step = Step {
                calendar_limit: None,
                spot: None,
                predictor: PredictorPolicy::StandardOnly,
                tangents: None,
                cuts: CutStatus::default(),
                current: $surface,
                reliability: &reliability,
                dynamic_weights: None,
                probe: &probe,
                bounds: &bounds,
                cfg: &cfg,
                selected: &selected,
                damping: 1e-4,
                scaled: false,
                basis: 0.0,
                basis_active: false,
                funding_prior: $prior,
                dividend_prior: None,
                fixed_curve_shift: None,
                model: Variables::default(),
            };
            let mut qp = Qp::default();
            let base_tick = tick / $surface.carry().premium_scale(0);
            let basis = Basis::around(
                &mut qp,
                $surface.curve(0),
                base_tick,
                f64::EPSILON.sqrt() * base_tick,
            );
            let mut pending = vec![];
            step.build(&mut qp, slice::from_ref(&basis), &mut pending)?;
            for loss in pending {
                loss.expand(&mut qp);
            }
            assert!(!step.model.active_basis);
            (step, qp)
        }};
    }

    let (step_below, _) = build_step!(&surface_below, None);
    let (step_above_unfrozen, _) = build_step!(&surface_above, None);
    let unfrozen_cycle = step_below.exact_rate_change(surface_above.carry())
        + step_above_unfrozen.exact_rate_change(surface_below.carry());
    assert!(
        unfrozen_cycle.abs() > 1e-6,
        "varying state without freezing must break potential conservation: \
         cycle={unfrozen_cycle}"
    );

    let frozen = step_below.funding_prior().unwrap().clone();
    let (mut step_above_frozen, qp_frozen) = build_step!(&surface_above, Some(&frozen));
    let frozen_cycle = step_below.exact_rate_change(surface_above.carry())
        + step_above_frozen.exact_rate_change(surface_below.carry());
    approx::assert_abs_diff_eq!(frozen_cycle, 0.0, epsilon = 1e-12);

    // Verify the solved QP funding objective delta matches predicted_rate_change
    // under the frozen FundingPrior.
    let (x, _) = qp_frozen.solve(tol)?;
    step_above_frozen.decode(&x)?;
    let predicted = step_above_frozen.predicted_rate_change(&x);
    let linear = step_above_frozen.linearize()?;
    let mut fund_step = Step {
        calendar_limit: None,
        spot: None,
        predictor: PredictorPolicy::StandardOnly,
        tangents: None,
        cuts: CutStatus::default(),
        current: &surface_above,
        reliability: &reliability,
        dynamic_weights: None,
        probe: &probe,
        bounds: &bounds,
        cfg: &cfg,
        selected: &selected,
        damping: 0.0,
        scaled: false,
        basis: 0.0,
        basis_active: false,
        funding_prior: Some(&frozen),
        dividend_prior: None,
        fixed_curve_shift: None,
        model: Variables::default(),
    };
    let mut fund_qp = Qp::default();
    let dd = fund_step.model.free(
        &mut fund_qp,
        CarryVar::Discount(0),
        tick / surface_above.carry().f[0],
    );
    fund_step.model.discounts.push(dd.clone());
    fund_step.add_funding(&mut fund_qp, &linear, None);
    let mut fund_at_zero = fund_qp.clone();
    let mut fund_at_x = fund_qp;
    let target = step_above_frozen.model.discounts[0].eval(&x);
    fund_at_zero.le(dd.clone(), Row::constant(0.0));
    fund_at_zero.le(Row::constant(0.0), dd.clone());
    fund_at_x.le(dd.clone(), Row::constant(target));
    fund_at_x.le(Row::constant(target), dd);
    let x0 = fund_at_zero.solve(tol)?.0;
    let x1 = fund_at_x.solve(tol)?.0;
    let qp_funding_delta = fund_at_x.eval_objective(&x1) - fund_at_zero.eval_objective(&x0);
    approx::assert_abs_diff_eq!(qp_funding_delta, predicted, epsilon = 1e-9);

    // Part 2: End-to-end direct fit converges cleanly well within max_iterations
    // and passes audit without 2-cycling.
    let AmericanFit {
        surface, passes, ..
    } = AmericanSolver::new(&cfg).fit(
        &chain,
        book,
        Pipeline::new(&FitConfig::default()).american_seed(&screened),
        &selection,
        None,
        CashPolicy::Joint,
    )?;
    assert!(
        passes <= 20,
        "single-expiry -200bp fit took {passes} iterations"
    );
    let surface = crate::Surface::from_test_fit(surface, cfg.american.min_tree_steps);
    let audit = crate::audit_surface(&surface, Some(&input), 1e-4, 0.)?;
    assert!(audit.passed, "{audit:?}");
    Ok(())
}
