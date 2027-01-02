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
use crate::ExerciseStyle::American;
use crate::ExpiryQuotes;
use crate::OptionChain;
use crate::OptionKind::Call;
use crate::OptionKind::Put;
use crate::PremiumStyle::Upfront;
use crate::Quote;
use crate::QuoteSelection;
use crate::RatePoint;
use crate::calibrate::american::AmericanFit;
use crate::calibrate::american::AmericanFitConfig;
use crate::calibrate::american::AmericanSolver;
use crate::calibrate::american::CalendarLimit;
use crate::calibrate::american::CashPolicy;
use crate::calibrate::american::CutStatus;
use crate::calibrate::american::Trial;
use crate::calibrate::american::Trust;
use crate::calibrate::probe::Probe;
use crate::calibrate::qp::PredictorPolicy;
use crate::engine::FitConfig;
use crate::engine::Pipeline;
use crate::parity::CarryConfig;
use crate::parity::ParitySolver;
use crate::query::expiry::listed_expiry;
use crate::support::error::SolverStatus;
use crate::support::testing::binomial_futures_expiry;
use crate::support::testing::pair;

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
    raw.bounded(
        None,
        Some(&SPOT_TIMES),
        monotone,
        &[DiscountBounds::from_pair(0.9, 1.); 3],
    )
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
    // Locked, tight and wide parity pairs, followed by a one-sided put.
    let quotes = [
        pair(95., 8., 3., 0.),
        pair(100., 5., 5., 0.05),
        pair(105., 3., 8., 0.10),
        [Quote::call(110., 1., 1.1), Quote::bid_only(Put, 110., 10.9)],
    ]
    .concat();
    let spec = ContractSpec::linear_spot(American);
    let input = OptionChain::new(spec, tick, vec![ExpiryQuotes::new(0.5, quotes)]);
    let chain = input.prepare()?;
    let leg = |strike, kind, noise, weight| PairLeg {
        row: chain
            .rows
            .iter()
            .find(|r| r.strike == strike && r.kind == kind)
            .unwrap(),
        noise,
        weight,
    };
    let terms = |k| PairTerms::from_legs(leg(k, Call, 0.3, 0.8), leg(k, Put, 0.4, 0.6)).unwrap();
    let locked = terms(95.);
    for value in [locked.lower, locked.upper, locked.mid] {
        approx::assert_abs_diff_eq!(value, 5., epsilon = 1e-15);
    }
    approx::assert_abs_diff_eq!(locked.half, 0., epsilon = 1e-15);
    approx::assert_abs_diff_eq!(locked.noise, 0.5, epsilon = 1e-15);
    // The weight saturates at two combined ticks and attenuates at four.
    let wide = (0.1 + 0.4 * 0.5_f64.powi(6)) * 0.6;
    for (k, expected) in [(95., 0.3), (100., 0.3), (105., wide)] {
        approx::assert_abs_diff_eq!(terms(k).weight, expected, epsilon = 1e-15);
    }
    for (a, b) in [
        (leg(100., Put, 0.3, 1.), leg(100., Call, 0.4, 1.)),
        (leg(100., Call, 0.3, 1.), leg(105., Put, 0.4, 1.)),
        (leg(110., Call, 0.3, 1.), leg(110., Put, 0.4, 1.)),
        (leg(100., Call, 0.3, 1.), leg(100., Put, 0.4, 0.)),
    ] {
        assert!(PairTerms::from_legs(a, b).is_none());
    }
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
    let books = SPOT_TIMES.map(|t| ExpiryQuotes::new(t, pair(100., 5., 5., 0.1).into()));
    let prev_input = OptionChain::new(ContractSpec::linear_spot(American), 0.01, books.into());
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
    let projected = bilinear.clone().bounded(
        Some(&at),
        Some(&SPOT_TIMES),
        true,
        &[DiscountBounds::from_pair(0.9, 1.); 3],
    )?;
    assert!((projected.forward[0] * projected.discount[0] - max_a).abs() < 1e-12);
    bilinear.forward[0] += 0.02 / bilinear.discount[0];
    assert!(
        bilinear
            .bounded(
                Some(&at),
                Some(&SPOT_TIMES),
                true,
                &[DiscountBounds::from_pair(0.9, 1.); 3],
            )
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
    let decode = |f, a, b, monotone| {
        futures(f, vec![a, b]).bounded(
            None,
            None,
            monotone,
            &[DiscountBounds::from_pair(0.9, 1.); 2],
        )
    };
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
    let decode = |f, d| {
        futures(f, vec![d]).bounded(None, None, false, &[DiscountBounds::from_pair(1e-6, 1.)])
    };
    assert!(decode(100., 0.94).is_ok());
    for bad in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(decode(bad, 0.94).is_err());
        assert!(decode(100., bad).is_err());
    }
}

#[test]
fn decoded_carry_snaps_to_propagated_bounds() -> Result<()> {
    for fixed in [0.98, 0.985] {
        let bounds = [
            DiscountBounds::from_pair(fixed, 1.),
            DiscountBounds::from_pair(fixed, fixed),
            DiscountBounds::from_pair(0.95, fixed),
        ];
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
    let bounded = raw.bounded(None, None, true, &[DiscountBounds::from_pair(0.9, 1.); 2])?;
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
    check_step(StepCase::MixedTicks(Call))?;
    check_step(StepCase::MixedTicks(Put))?;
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
    bounds: &'a [DiscountBounds],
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
    let spec = ContractSpec::linear_futures(American, Upfront);
    let books = [(0.25, 4.), (1., 8.)].map(|(t, mid)| {
        let quotes = pair(100., mid, mid, 0.01).into();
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
    let make = |s, c| Candidate::new(s, c, selection.to_vec(), steps, tol);
    let current = make(probe.solution(), base.clone());
    let bounds = [DiscountBounds::from_pair(0.9, 1.)];
    let mut step = futures_step(&probe, &cfg, &current, &bounds, &[false; 2], &[1.; 2]);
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
            Ok(trial.candidate.surface.carry().f[0])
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

fn calendar_probe<'a>(
    chain: &'a PreparedChain<'a>,
    carry: &'a Carry,
    cfg: &'a AmericanFitConfig,
) -> Result<(Probe<'a>, Candidate)> {
    let selection = [ResolvedQuoteSelection::All; 2];
    let probe = Probe::fit(chain, carry, QuoteSelection::All, &cfg.spline, &selection)?;
    let current = Candidate::new(
        probe.solution(),
        carry.clone(),
        selection.into(),
        cfg.american.min_tree_steps,
        cfg.spline.solver_tol,
    );
    Ok((probe, current))
}

const CALENDAR_BOUNDS: [DiscountBounds; 2] = [DiscountBounds::from_pair(0.9, 1.); 2];

fn calendar_step<'a>(
    probe: &'a Probe<'a>,
    cfg: &'a AmericanFitConfig,
    current: &'a Candidate,
) -> Step<'a> {
    futures_step(probe, cfg, current, &CALENDAR_BOUNDS, &[true; 4], &[1.; 4])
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
    let (probe, current) = calendar_probe(&chain, &base, &cfg)?;
    let mut step = calendar_step(&probe, &cfg, &current);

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
    let input = calendar_book();
    let chain = input.prepare()?;
    let cfg = AmericanFitConfig::default();
    let base = ParitySolver::new(&cfg.carry_config()).estimate(&chain)?;
    let carry = trial_carry(&base, &chain, base.s0, vec![100.; 2], vec![1.; 2], vec![])?;
    let (probe, current) = calendar_probe(&chain, &carry, &cfg)?;
    let mut step = calendar_step(&probe, &cfg, &current);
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
        .find(|(_, s)| s.carry().f[0] > 100.)
        .expect("shared forward perturbation");
    let forwards = &shifted.carry().f;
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

fn verify(step: &Step<'_>, trial: &Candidate) -> Result<(f64, f64)> {
    step.verify(trial, &mut TerminalPrices::default())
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
    let (call, shared) = delta(Call)?;
    let (put, premium) = delta(Put)?;
    // The call price dominates only when the call has the finer tick.
    assert!(call > shared && shared > put.max(premium).max(0.01 * (100. - strike)));
    let (_, movement) = verify(step, trial)?;
    let expected = if fine_call { call } else { shared };
    approx::assert_abs_diff_eq!(movement, expected / fine, epsilon = 1e-8);
    Ok(())
}

fn verify_regularized_step(step: &Step<'_>, trial: &Candidate, fixed: f64) -> Result<()> {
    let current = step.current;
    let carry = current.carry();
    let chain = step.probe.chain;
    let reliability = step.reliability;
    assert_eq!(trial.carry().d[0], fixed);
    let regularizer = step.model.change;
    let (change, movement) = verify(step, trial)?;
    assert!(step.model.predicted < 0. && change < 0.);
    let before = listed_expiry(current.queries(), 0).unwrap().pricer();
    let after = listed_expiry(trial.queries(), 0).unwrap().pricer();
    let (mut largest, mut loss_change) = (0_f64, 0.);
    for (r, weight) in chain.rows.iter().zip(reliability) {
        let mid = r.raw_spread().unwrap().midpoint().0;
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
        for kind in [Call, Put] {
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
    let spec = ContractSpec::linear_futures(American, Upfront);
    let mut quotes = vec![
        Quote::put(90., 1.4, 1.6),
        Quote::put(100., 5.5, 5.7),
        Quote::call(100., 5.5, 5.7),
        Quote::call(110., 1.9, 2.1),
    ];
    let compact_support = matches!(case, StepCase::CompactSupport);
    let mixed = matches!(case, StepCase::MixedTicks(_) | StepCase::ExcludedCall);
    let fine_call = matches!(case, StepCase::MixedTicks(Call));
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
    let surface = |s, c| Candidate::new(s, c, selection.to_vec(), steps, tol);
    let mut solution = probe.solution();
    let fixed = if compact_support {
        // A convex spline with zero call value beyond 1.08 forwards.
        let mut qp = Qp::default();
        let basis = Basis::new(&mut qp, vec![0.92, 0.96, 1., 1.04, 1.08], 2., 2.);
        solution[0].curve = basis.solve(&vec![0.; qp.num_vars()]);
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
        .map(|r| if r.kind == Put { 0.5 } else { 1. })
        .collect::<Vec<_>>();
    let bounds = [DiscountBounds::from_pair(fixed, fixed)];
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
                .price(Call, 110.)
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
    assert_regularizer(&step, &trial, &x, 1e-8)?;
    verify_regularized_step(&step, &trial, fixed)
}

fn binomial_futures_expiries(times: [f64; 4], rate: f64) -> Vec<ExpiryQuotes> {
    times
        .into_iter()
        .map(|t| {
            let strikes = (84..=116).step_by(4).map(f64::from);
            let mut e = binomial_futures_expiry(
                100.,
                rate,
                0.25,
                (t * 400.) as usize,
                1. / 400.,
                strikes,
                (0.005, 0.01),
            );
            e.delivery = Some("A".into());
            e
        })
        .collect()
}

fn fresh_step<'a>(step: &Step<'a>) -> Step<'a> {
    Step {
        spot: step.spot,
        damping: step.damping,
        scaled: step.scaled,
        basis: step.basis,
        funding_prior: step.funding_prior,
        ..futures_step(
            step.probe,
            step.cfg,
            step.current,
            step.bounds,
            step.selected,
            step.reliability,
        )
    }
}

fn build_program(step: &mut Step<'_>, tick: f64) -> Result<(Qp, Vec<Basis>)> {
    let mut qp = Qp::default();
    let bases = (0..step.current.n_expiries())
        .map(|j| {
            let h = tick / step.current.carry().premium_scale(j);
            Basis::around(&mut qp, step.current.curve(j), h, f64::EPSILON.sqrt() * h)
        })
        .collect::<Vec<_>>();
    let mut pending = vec![];
    step.build(&mut qp, &bases, &mut pending)?;
    for loss in pending {
        loss.expand(&mut qp);
    }
    Ok((qp, bases))
}

// Assemble the carry objective in isolation. With discounts fixed the
// prepaid movement is exact, including mandatory changes at zero step.
fn assert_regularizer(step: &Step<'_>, trial: &Candidate, x: &[f64], epsilon: f64) -> Result<()> {
    let mut reference = fresh_step(step);
    let mut qp = Qp::default();
    reference.prepare(&mut qp)?;
    let offset = step.model.reg_len - qp.num_vars();
    let at = DecodedCarry::from_curve(step.current.carry());
    let next = DecodedCarry::from_curve(trial.carry());
    let delta = qp.eval_objective(&x[offset..])
        + qp.regularizer()(&vec![0.; qp.num_vars()])
        + reference.model.shape_cost(&next)
        - reference.model.shape_cost(&at);
    approx::assert_abs_diff_eq!(delta, step.model.change, epsilon = epsilon);
    Ok(())
}

fn pin(qp: &mut Qp, row: &Row, value: f64) {
    qp.le(row.clone(), Row::constant(value));
    qp.le(Row::constant(value), row.clone());
}

fn pinned_delta<'a>(
    mut qp: Qp,
    moves: impl IntoIterator<Item = (&'a Row, f64)>,
    tol: f64,
) -> Result<f64> {
    let mut zero = qp.clone();
    for (row, value) in moves {
        pin(&mut zero, row, 0.);
        pin(&mut qp, row, value);
    }
    let x0 = zero.solve(tol)?.0;
    let x1 = qp.solve(tol)?.0;
    Ok(qp.eval_objective(&x1) - zero.eval_objective(&x0))
}

// Pin the spline, carry and active basis. Slacks still minimize the
// baseline loss, independently of the prediction made during decode.
fn assert_qp_delta_matches_predicted(
    step: &Step<'_>,
    qp: &Qp,
    x: &[f64],
    absolute: Option<f64>,
) -> Result<()> {
    let mut zero = qp.clone();
    let m = &step.model;
    let last = m.free_carry.iter().map(|&(_, col, _)| col).max().unwrap();
    for col in 0..=last {
        pin(&mut zero, &Row::var(col), 0.);
    }
    if m.active_basis {
        pin(&mut zero, &m.basis_move, 0.);
    }
    let tol = step.cfg.spline.solver_tol;
    let baseline = zero.eval_objective(&zero.solve(tol)?.0);
    let candidate = qp.eval_objective(x);
    let damping = m
        .metric
        .iter()
        .map(|(r, w)| step.damping * w * r.eval(x).powi(2))
        .sum::<f64>();
    let gap = tol.max(1e-9) * (candidate.abs().max(1.) + baseline.abs().max(1.));
    approx::assert_abs_diff_eq!(
        candidate - baseline,
        m.predicted + damping,
        epsilon = absolute.unwrap_or(gap)
    );
    Ok(())
}

fn assert_prior_conservation(outward: f64, recomputed: f64, frozen: f64) {
    assert!(
        (outward + recomputed).abs() > 1e-6,
        "expected a non-conservative cycle"
    );
    approx::assert_abs_diff_eq!(outward + frozen, 0., epsilon = 1e-12);
}

fn assert_funding_qp_matches_predicted(
    step: &Step<'_>,
    x: &[f64],
    tick: f64,
    tol: f64,
    predicted_rate_change: f64,
) -> Result<()> {
    let linear = step.linearize()?;
    let mut fund_step = fresh_step(step);
    fund_step.damping = 0.;
    let mut fund_qp = Qp::default();
    for (j, &f) in step.current.carry().f.iter().enumerate() {
        let scale = tick / f;
        let dd = fund_step
            .model
            .free(&mut fund_qp, CarryVar::Discount(j), scale);
        fund_step.model.discounts.push(dd);
    }
    fund_step.add_funding(&mut fund_qp, &linear, None);
    let model = &fund_step.model;
    let moves = model
        .discounts
        .iter()
        .zip(&step.model.discounts)
        .chain(
            model
                .active_basis
                .then_some((&model.basis_move, &step.model.basis_move)),
        )
        .map(|(row, movement)| (row, movement.eval(x)));
    let delta = pinned_delta(fund_qp, moves, tol)?;
    approx::assert_abs_diff_eq!(delta, predicted_rate_change, epsilon = 1e-9);
    Ok(())
}

fn assert_high_damping_shrinks_basis(
    step: &Step<'_>,
    tick: f64,
    tol: f64,
    init_basis: f64,
) -> Result<()> {
    let mut high_step = fresh_step(step);
    high_step.damping = 100.;
    let (high_qp, _) = build_program(&mut high_step, tick)?;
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
    let spec = ContractSpec::linear_futures(American, Upfront);
    let times: [f64; 4] = [0.5, 0.75, 1.0, 1.25];
    let true_rate: f64 = 0.04;
    let expiries = binomial_futures_expiries(times, true_rate);

    // Inside the deadband, a single dislocation, then two starting bases.
    let flat = |rate| vec![RatePoint::new(times[0], rate)];
    let mut back = times.map(|t| RatePoint::new(t, true_rate));
    back[3] = RatePoint::new(times[3], 0.048);
    let cases = [
        (flat(0.041), 0., false, true),
        (back.into(), 0., false, false),
        (flat(0.060), 0., true, false),
        (flat(0.060), -0.015, true, false),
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
        let make = |s, c| Candidate::new(s, c, selection.clone(), steps, tol);
        let current = make(probe.solution(), at_carry.clone());
        let bounds = times
            .iter()
            .map(|&t| cfg.discount_bounds(spec, t, false))
            .collect::<Result<Vec<_>>>()?;
        let reliability = vec![1.; chain.rows.len()];
        let new_step = |surface| {
            let mut step = futures_step(&probe, &cfg, surface, &bounds, &selected, &reliability);
            step.damping = 1e-4;
            step
        };
        let mut step = new_step(&current);
        step.basis = init_basis;
        let (qp, bases) = build_program(&mut step, input.tick)?;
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

        assert_qp_delta_matches_predicted(&step, &qp, &x, None)?;
        assert_funding_qp_matches_predicted(&step, &x, input.tick, tol, predicted_rate_change)?;

        // Separate the rate term from quotes, parity and the ordinary regularizer.
        let model = &step.model;
        let quote_loss = model
            .quotes
            .iter()
            .flatten()
            .map(|m| m.change(m.value + m.movement.eval(&x)))
            .sum::<f64>();
        let pair_loss = model
            .pairs
            .iter()
            .flatten()
            .map(|m| m.change(m.value + m.movement.eval(&x)))
            .sum::<f64>();
        let other = model.regularizer.eval(&x) + quote_loss + pair_loss;
        approx::assert_abs_diff_eq!(
            model.predicted,
            other + predicted_rate_change,
            epsilon = 1e-12
        );

        let (verified_change, _) = verify(&step, &trial)?;
        let mut non_funding_verified = model.change;
        for (j, quotes) in model.quotes.iter().enumerate() {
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

        // Only the latched basis stays active when the curve gets zero votes.
        if expect_basis && init_basis == 0.0 {
            let frozen = step.funding_prior().unwrap().clone();
            let rate_curve = chain.rate_curve.as_ref().unwrap();
            let z = step.clamped_curve_rate(rate_curve, 0);
            let curve_d = times.map(|t| (-z * t).exp()).into();
            let agreed_carry =
                trial_carry(&carry, &chain, carry.s0, vec![101.; 4], curve_d, vec![])?;
            let agreed_surface = make(probe.solution(), agreed_carry);
            for basis_active in [false, true] {
                let mut latch_step = new_step(&agreed_surface);
                latch_step.basis_active = basis_active;
                latch_step.funding_prior = Some(&frozen);
                build_program(&mut latch_step, input.tick)?;
                assert_eq!(latch_step.model.active_basis, basis_active);
            }
        }
    }
    Ok(())
}

#[test]
fn single_expiry_funding_prior_freeze_preserves_potential_and_converges() -> Result<()> {
    let spec = ContractSpec::linear_futures(American, Upfront);
    let t = 1.0;
    let true_rate = 0.04;
    let tick = 0.01;
    let strikes = [80., 88., 96., 100., 104., 112., 120.];
    let expiry = binomial_futures_expiry(100., true_rate, 0.25, 400, t / 400., strikes, (0.02, 0.));
    let mut input = OptionChain::new(spec, tick, vec![expiry]);
    input.rate_curve = vec![RatePoint::new(t, true_rate - 0.02)];

    // A single expiry leaves the shared basis inactive even with a -200bp shift.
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
    let make = |s, c| Candidate::new(s, c, selection.to_vec(), tree_steps, tol);
    let d0 = (-true_rate * t).exp();
    let carry_below = trial_carry(raw, book, raw.s0, vec![100.], vec![d0 - 2e-4], vec![])?;
    let carry_above = trial_carry(raw, book, raw.s0, vec![100.1], vec![d0 + 2e-4], vec![])?;
    let surface_below = make(probe.solution(), carry_below);
    let surface_above = make(probe.solution(), carry_above);
    let bounds = [cfg.discount_bounds(spec, t, false)?];
    let reliability = vec![1.0; book.rows.len()];

    let build = |surface, prior| -> Result<_> {
        let mut step = futures_step(&probe, &cfg, surface, &bounds, &selected, &reliability);
        step.damping = 1e-4;
        step.funding_prior = prior;
        let (qp, _) = build_program(&mut step, tick)?;
        assert!(!step.model.active_basis);
        Ok((step, qp))
    };
    let (below, _) = build(&surface_below, None)?;
    let (above, _) = build(&surface_above, None)?;
    let prior = below.funding_prior().unwrap();
    let (mut frozen, qp) = build(&surface_above, Some(prior))?;
    assert_prior_conservation(
        below.exact_rate_change(surface_above.carry()),
        above.exact_rate_change(surface_below.carry()),
        frozen.exact_rate_change(surface_below.carry()),
    );

    let (x, _) = qp.solve(tol)?;
    frozen.decode(&x)?;
    assert_funding_qp_matches_predicted(&frozen, &x, tick, tol, frozen.predicted_rate_change(&x))?;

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
