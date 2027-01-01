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

use std::cell::OnceCell;
use std::collections::HashSet;
use std::sync::LazyLock;

use approx::assert_abs_diff_eq;

use crate::ContractSpec;
use crate::DeclaredDividend;
use crate::ErrorKind;
use crate::ErrorKind::SolverFailure;
use crate::ExerciseStyle::American;
use crate::ExpiryQuotes;
use crate::OptionChain;
use crate::OptionKind::Call;
use crate::OptionKind::Put;
use crate::Quote;
use crate::QuoteSelection;
use crate::calibrate::american::AmericanFitConfig;
use crate::calibrate::american::CashPolicy;
use crate::calibrate::american::CutStatus;
use crate::calibrate::american::DividendMode;
use crate::calibrate::american::DividendMode::Debias;
use crate::calibrate::american::DividendMode::Select;
use crate::calibrate::american::SpotMode;
use crate::calibrate::american::SpotPhase;
use crate::calibrate::american::Step;
use crate::calibrate::american::Trial;
use crate::calibrate::american::seed::SpotAnchor;
use crate::calibrate::american::seed::spot_seed;
use crate::calibrate::american::step::CarryVar;
use crate::calibrate::american::step::DecodedCarry;
use crate::calibrate::american::step::Tangents;
use crate::calibrate::american::step::Variables;
use crate::calibrate::american::step::expiry_discount_information;
use crate::calibrate::american::step::perturb;
use crate::calibrate::american::trial_carry;
use crate::calibrate::american::weights::precision;
use crate::calibrate::basis::Basis;
use crate::calibrate::candidate::Candidate;
use crate::calibrate::probe::Probe;
use crate::calibrate::probe::spline_solution;
use crate::calibrate::qp::PredictorPolicy;
use crate::calibrate::qp::Qp;
use crate::calibrate::qp::Row;
use crate::calibrate::quotes::expand_outside;
use crate::engine::FitConfig;
use crate::engine::Pipeline;
use crate::ir::carry::Carry;
use crate::ir::carry::carry_caps;
use crate::ir::chain::PreparedChain;
use crate::ir::chain::RATE_DEADBAND;
use crate::ir::contract::ResolvedQuoteSelection;
use crate::ir::prices::NormalizedCall;
use crate::ir::spline::SplineSolution;
use crate::parity::ParitySolver;
use crate::pricing::american::TerminalPrices;
use crate::pricing::black::black_price;
use crate::pricing::calendar::CalendarPricers;
use crate::pricing::calendar::check_american_calendar;
use crate::query::audit::audit_surface_ref;
use crate::query::expiry::listed_expiries;
use crate::query::expiry::listed_expiry;
use crate::support::error::Result;
use crate::support::error::SolverStatus;

static CONFIG: LazyLock<AmericanFitConfig> = LazyLock::new(AmericanFitConfig::default);
const SPEC: ContractSpec = ContractSpec::linear_spot(American);
const TIMES: [f64; 3] = [0.25, 0.5, 0.75];
const STRIKES: [f64; 9] = [80., 85., 90., 95., 100., 105., 110., 115., 120.];
const ROWS: usize = TIMES.len() * STRIKES.len() * 2;
const TICK: f64 = 0.01;
const ACTIVE: DividendMode<'static> = Select {
    allowed: &[false, true, true],
    smoothed: &[false, true, true],
    continuous: true,
};
const SUPPORT: DividendMode<'static> = Debias(&[None, Some(2.5), None]);
const BOUNDS: [(f64, f64); 3] = [(0.9, 1.); 3];

fn make(solution: SplineSolution, carry: Carry) -> Candidate {
    let steps = CONFIG.american.min_tree_steps;
    let tol = CONFIG.spline.solver_tol;
    let selection = vec![ResolvedQuoteSelection::All; carry.maturities().len()];
    Candidate::new(solution, carry, SPEC, selection, steps, tol)
}

fn fit<'a>(
    c: &'a PreparedChain<'a>,
    at: &'a Carry,
    cfg: &'a AmericanFitConfig,
) -> Result<Probe<'a>> {
    let pilot = QuoteSelection::All;
    let selection = vec![ResolvedQuoteSelection::All; c.expiries.len()];
    Probe::fit(c, at, pilot, &cfg.spline, &selection)
}

// Fit Black smiles, then reprice the book with the American cash event.
fn fixture() -> Result<(OptionChain, Candidate)> {
    fixture_with_cash(TIMES, 2.5)
}

fn fixture_with_cash<const N: usize>(
    times: [f64; N],
    cash: f64,
) -> Result<(OptionChain, Candidate)> {
    let d = times.map(|t| (-0.05 * t).exp());
    let mut f = d.map(|discount| (100. - cash) / discount);
    f[0] = 100. / d[0];
    let mut payments = vec![0.; N];
    payments[1] = cash;
    let mut expiries = vec![];
    for (j, t) in times.into_iter().enumerate() {
        let mut quotes = vec![];
        for k in STRIKES {
            let price = |kind| black_price(kind, f[j], k, t, 0.24, d[j]);
            let (c, p) = (price(Call), price(Put));
            quotes.push(Quote::call(k, c - 0.005, c + 0.005));
            quotes.push(Quote::put(k, p - 0.005, p + 0.005));
        }
        expiries.push(ExpiryQuotes::new(t, quotes));
    }
    let mut input = OptionChain::new(SPEC, TICK, expiries);
    input.spot_ref = Some(100.);
    let chain = input.prepare()?;
    let base = ParitySolver::new(&CONFIG.carry_config()).estimate(&chain)?;
    let carry = trial_carry(&base, &chain, 100., f.to_vec(), d.to_vec(), payments)?;
    let reference = make(fit(&chain, &carry, &CONFIG)?.solution(), carry);
    for (expiry, slice) in input
        .expiries
        .iter_mut()
        .zip(listed_expiries(reference.queries()))
    {
        let pricer = slice.pricer();
        for q in &mut expiry.quotes {
            let price = pricer.price(q.kind, q.strike)?;
            (q.bid, q.ask) = (Some(price - 0.005), Some(price + 0.005));
        }
    }
    Ok((input, reference))
}

fn spot_step<'a>(probe: &'a Probe<'a>, current: &'a Candidate, mode: DividendMode<'a>) -> Step<'a> {
    Step {
        calendar_limit: None,
        spot: Some(SpotMode {
            anchor: SpotAnchor::Anchored,
            mode,
            plateau: false,
            phase: SpotPhase::First,
        }),
        predictor: PredictorPolicy::StandardOnly,
        tangents: None,
        cuts: CutStatus::default(),
        current,
        probe,
        bounds: &BOUNDS,
        selected: &[true; ROWS],
        cfg: &CONFIG,
        reliability: &[1.; ROWS],
        dynamic_weights: None,
        damping: 1e-5,
        scaled: true,
        basis: 0.0,
        basis_active: false,
        funding_prior: None,
        dividend_prior: None,
        fixed_curve_shift: None,
        model: Variables::default(),
    }
}

fn build(step: &mut Step<'_>) -> Result<(Qp, [Basis; 3])> {
    let mut qp = Qp::default();
    let bases = [0, 1, 2].map(|j| {
        let tick = TICK / step.current.carry().a[j];
        let curve = step.current.curve(j);
        Basis::around(&mut qp, curve, tick, f64::EPSILON.sqrt() * tick)
    });
    let mut pending = vec![];
    step.build(&mut qp, &bases, &mut pending)?;
    pending.into_iter().for_each(|loss| loss.expand(&mut qp));
    Ok((qp, bases))
}

// Move only cash and discount in the middle window. With fixed forwards
// the prepaid-forward linearization is exact in both directions.
fn middle_move(mut step: Step<'_>, dh: f64, dd: f64) -> Result<(Carry, f64)> {
    let (qp, _) = build(&mut step)?;
    let mut x = vec![0.; qp.num_vars()];
    for &(var, column, scale) in &step.model.free_carry {
        x[column] = match var {
            CarryVar::Payment(1) => dh / scale,
            CarryVar::Discount(1) => dd / scale,
            _ => 0.,
        };
    }
    Ok((step.decode(&x)?, step.model.change))
}

#[test]
fn retry_rebuilds_calendar_moves_and_quote_loss_independent_of_book_order() -> crate::Result<()> {
    let (mut input, current) = fixture()?;
    let at = current.carry();
    let run = |input: &OptionChain, retry: bool| -> Result<_> {
        let chain = input.prepare()?;
        let probe = fit(&chain, at, &CONFIG)?;
        let tangents = Tangents::new(&current);
        if retry {
            // Price once with the carry-only layout and different weights.
            // Neither the column numbers nor the loss can survive this change.
            let mut first = spot_step(&probe, &current, SUPPORT);
            first.tangents = Some(&tangents);
            first.reliability = &[0.25; ROWS];
            first.prepare(&mut Qp::default())?;
        }
        let mut step = spot_step(&probe, &current, SUPPORT);
        step.tangents = retry.then_some(&tangents);
        let (qp, _) = build(&mut step)?;
        let &(_, col, scale) = step
            .model
            .free_carry
            .iter()
            .find(|(var, _, _)| matches!(var, CarryVar::Forward(2)))
            .unwrap();
        let mut x = vec![0.; qp.num_vars()];
        let h = TICK * 0.001;
        x[col] = h / scale;
        let shifted = |df| -> Result<_> {
            let mut raw = DecodedCarry::from_curve(at);
            raw.forward[2] += df;
            Ok(current.clone().with_carry(raw.trial(at, &chain)?))
        };
        let (up, down) = (shifted(h)?, shifted(-h)?);
        for kind in [Call, Put] {
            let gap = |s: &Candidate| -> Result<f64> {
                Ok(listed_expiry(s.queries(), 0).unwrap().price(kind, 95.)?
                    - listed_expiry(s.queries(), 2).unwrap().price(kind, 95.)?)
            };
            let expected = (gap(&up)? - gap(&down)?) / (2. * h);
            let movement = step.calendar_move(0, 2, kind, 95.).unwrap();
            let slope = (movement.eval(&x) - movement.constant_term()) / h;
            assert_abs_diff_eq!(slope, expected, epsilon = 1e-5);
        }
        let (loss, _) = step.verify(&up, &mut TerminalPrices::default())?;
        Ok(loss)
    };
    let fresh = run(&input, false)?;
    assert!(fresh > 0., "forward displacement produced loss {fresh}");
    assert_eq!(run(&input, true)?, fresh);
    for expiry in &mut input.expiries {
        expiry.quotes.reverse();
    }
    assert_eq!(run(&input, true)?, fresh);
    Ok(())
}

#[test]
fn common_discount_matches_a_parallel_rate_shift_at_fixed_prepaid() -> Result<()> {
    let (input, reference) = fixture()?;
    let chain = input.prepare()?;
    let at = reference.carry();
    let probe = fit(&chain, at, &CONFIG)?;
    let quotes = spot_step(&probe, &reference, SUPPORT).prepare(&mut Qp::default())?;
    let shifted = |rate: f64| -> Result<_> {
        let mut raw = DecodedCarry::from_curve(at);
        for (i, &t) in at.times.iter().enumerate() {
            raw.discount[i] *= (-rate * t).exp();
            raw.forward[i] = at.a[i] / raw.discount[i];
        }
        Ok(reference.clone().with_carry(raw.trial(at, &chain)?))
    };
    let h = 1e-6;
    let (up, down) = (shifted(h)?, shifted(-h)?);
    for (j, kind, strike) in [(1, Call, 90.), (2, Put, 110.), (2, Call, 100.)] {
        let q = quotes[j]
            .iter()
            .find(|q| q.row.kind == kind && q.row.strike == strike)
            .unwrap();
        let price = |s: &Candidate| {
            listed_expiry(s.queries(), j)
                .unwrap()
                .pricer()
                .price(kind, strike)
        };
        let rate_slope = (price(&up)? - price(&down)?) / (2. * h);
        assert_abs_diff_eq!(
            -at.times[j] * at.d[j] * q.common_dd,
            rate_slope,
            epsilon = 1e-5
        );
    }
    Ok(())
}

#[test]
fn spot_discount_information_projects_out_the_terminal_forward() -> Result<()> {
    let (input, reference) = fixture()?;
    let chain = input.prepare()?;
    let at = reference.carry();
    let probe = fit(&chain, at, &CONFIG)?;
    let mut quotes = spot_step(&probe, &reference, SUPPORT).prepare(&mut Qp::default())?;
    let rows = &mut quotes[2];
    let (local, common) = expiry_discount_information(rows, 0.);
    assert!(local > 0. && common > 0., "information {local}, {common}");
    for q in rows.iter_mut() {
        let shift = at.f[2] / at.d[2] * q.df;
        q.local_dd -= shift;
        q.common_dd -= shift;
    }
    let (a, b) = expiry_discount_information(rows, 0.);
    approx::assert_relative_eq!(a, local, max_relative = 1e-12);
    approx::assert_relative_eq!(b, common, max_relative = 1e-12);
    Ok(())
}

#[test]
fn earlier_put_exercise_identifies_funding_without_a_terminal_discount() -> Result<()> {
    let (input, reference) = fixture_with_cash(TIMES, 0.)?;
    let chain = input.prepare()?;
    let mut raw = DecodedCarry::from_curve(reference.carry());
    // The deep puts are exercised at the prepaid trough, before the
    // terminal discount can affect the payoff.
    raw.forward[0] = 85.;
    let carry = raw.trial(reference.carry(), &chain)?;
    let current = reference
        .with_carry(carry)
        .shift_clock(0, NormalizedCall::new(0.01));
    let at = current.carry();
    let probe = fit(&chain, at, &CONFIG)?;
    let mut quotes = spot_step(&probe, &current, ACTIVE).prepare(&mut Qp::default())?;
    let rows = &mut quotes[1];
    rows.retain(|q| q.row.strike >= 115.);
    assert_eq!(rows.len(), 4);
    let (local, common) = expiry_discount_information(rows, 0.);
    let scale = (at.times[1] * at.d[1] * RATE_DEADBAND).powi(2);
    assert!(
        common * scale > 1. && local * scale < 1.,
        "information {local}, {common}"
    );
    for strike in [115., 120.] {
        let put = rows
            .iter()
            .find(|q| q.row.kind == Put && q.row.strike == strike)
            .unwrap();
        let exercise = at.d[0] * (strike - at.f[0]);
        assert_abs_diff_eq!(put.value, exercise, epsilon = TICK);
        let expected = at.times[0] * strike * at.d[0] / (at.times[1] * at.d[1]);
        assert_abs_diff_eq!(put.common_dd, expected, epsilon = TICK);
    }
    Ok(())
}

#[test]
fn short_bend_boost_attenuates_symmetrically_on_funding_and_yield() -> Result<()> {
    let (mut input, reference) = fixture_with_cash([0.25, 0.26, 0.27, 0.28, 0.5, 0.75], 0.)?;
    input.rate_curve = vec![crate::RatePoint::new(1., 0.05)];
    let chain = input.prepare()?;
    let probe = fit(&chain, reference.carry(), &CONFIG)?;
    let select = Select {
        allowed: &[false; 6],
        smoothed: &[false; 6],
        continuous: true,
    };
    let prec = precision(&chain, 2);
    assert!(prec > 0.);
    for mode in [select, Debias(&[None; 6])] {
        let mut step = spot_step(&probe, &reference, mode);
        step.bounds = &[(0.9, 1.); 6];
        step.selected = &[true; 2 * ROWS];
        step.reliability = &[1.; 2 * ROWS];
        step.variables(&mut Qp::default())?;
        let short = &step.model.shapes[1];
        let long = &step.model.shapes[4];
        // Both curves retain the precision-attenuated short-interval boost on
        // top of their respective base weights (1/(1+prec) vs 1), avoiding an
        // asymmetric stiffness jump while keeping continuous yield above 1.
        assert!(short.yield_bend.weight > long.yield_bend.weight);
        assert!(short.yield_bend.weight > 1.);
        assert!(short.yield_bend.weight <= 1. + 4. / (1. + prec));
        assert_abs_diff_eq!(
            short.yield_bend.weight - short.funding.weight,
            1. - 1. / (1. + prec),
            epsilon = 1e-12
        );
    }
    Ok(())
}

#[test]
fn selection_has_zero_round_trip_cost_across_cash_publication() -> Result<()> {
    let (input, reference) = fixture()?;
    let listed = input.prepare()?;
    let screened = ParitySolver::new(&CONFIG.carry_config())
        .screen_american(&listed, CONFIG.quote_selection)?;
    let chain = &screened.working;
    let seed = spot_seed(
        chain,
        Pipeline::new(&FitConfig::default()).american_seed(&screened),
        &CONFIG,
        &BOUNDS,
        CashPolicy::Joint,
    )?;
    let probe = fit(chain, &seed.base, &CONFIG)?;
    let mut cashless = DecodedCarry::from_curve(reference.carry());
    cashless.payments[1] = 0.;
    let a = reference
        .clone()
        .with_carry(cashless.trial(reference.carry(), chain)?);
    let (b, up) = middle_move(spot_step(&probe, &a, seed.select()), 0.051, -0.01)?;
    assert_abs_diff_eq!(b.dividend_pv_steps().unwrap()[1], 0.051, epsilon = 1e-12);
    let b = reference.with_carry(b);
    let (back, down) = middle_move(spot_step(&probe, &b, seed.select()), -0.051, 0.01)?;
    assert_eq!(back.dividend_pv_steps().unwrap()[1], 0.);
    assert_abs_diff_eq!(up + down, 0., epsilon = 1e-10);
    Ok(())
}

#[test]
fn declared_cash_alone_unlocks_payment_without_changing_discount_curvature_cost() -> Result<()> {
    let (mut input, reference) = fixture_with_cash(TIMES, 0.)?;
    let measure = |input: &OptionChain| -> Result<_> {
        let listed = input.prepare()?;
        let screened = ParitySolver::new(&CONFIG.carry_config())
            .screen_american(&listed, CONFIG.quote_selection)?;
        let chain = &screened.working;
        let seed = spot_seed(
            chain,
            Pipeline::new(&FitConfig::default()).american_seed(&screened),
            &CONFIG,
            &BOUNDS,
            CashPolicy::Joint,
        )?;
        let probe = fit(chain, &seed.base, &CONFIG)?;
        let step = || spot_step(&probe, &reference, seed.select());
        let (moved, _) = middle_move(step(), 0.06, 0.)?;
        let (_, cost) = middle_move(step(), 0., -0.01)?;
        Ok((moved.dividend_pv_steps().unwrap()[1], cost))
    };
    let (closed, baseline) = measure(&input)?;
    input.declared_dividends = vec![DeclaredDividend::cash(0.375, 0.02)];
    let (open, with_hint) = measure(&input)?;
    assert_eq!(closed, 0.);
    assert_abs_diff_eq!(open, 0.06, epsilon = 1e-12);
    assert_abs_diff_eq!(with_hint, baseline, epsilon = 1e-12);
    Ok(())
}

#[test]
fn debias_prices_solver_roundoff_below_the_floor_but_rejects_a_real_breach() -> Result<()> {
    let (input, reference) = fixture()?;
    let chain = input.prepare()?;
    let probe = fit(&chain, reference.carry(), &CONFIG)?;
    let move_to = |pv| middle_move(spot_step(&probe, &reference, SUPPORT), pv - 2.5, 0.);
    let (trial, _) = move_to(0.05 - 1e-11)?;
    let [event] = trial.dividends().unwrap() else {
        panic!("roundoff removed an active payment");
    };
    assert_abs_diff_eq!(event.present_value, 0.05 - 1e-11, epsilon = 1e-14);
    assert!(move_to(0.049).is_err_and(|e| e.kind() == SolverFailure));
    Ok(())
}

#[test]
fn debias_removes_stale_cash_without_shrinking_the_supported_event() -> Result<()> {
    let (input, reference) = fixture()?;
    let (chain, mut cfg) = (input.prepare()?, AmericanFitConfig::default());
    cfg.spline.noise_floor_vp = 0.;
    let target = reference.carry();
    let bounds = target.d.iter().map(|&d| (d, d)).collect::<Vec<_>>();
    let with_cash = |pv, stale| {
        let (f, d) = (target.f.clone(), target.d.clone());
        trial_carry(target, &chain, 100., f, d, vec![0., pv, stale])
    };
    let current = reference.clone().with_carry(with_cash(2.45, 1.5)?);
    let run = |current: &Candidate, fixed_prior: Option<f64>, stale, mode| -> Result<_> {
        let base = with_cash(fixed_prior.unwrap_or_default(), stale)?;
        let probe = fit(&chain, &base, &cfg)?;
        let mut step = spot_step(&probe, current, mode);
        step.bounds = if fixed_prior.is_some() {
            &bounds
        } else {
            &BOUNDS
        };
        let (qp, bases) = build(&mut step)?;
        let (x, _) = qp.solve(cfg.spline.solver_tol)?;
        let carry = step.decode(&x)?;
        if fixed_prior.is_none() {
            return Ok((carry, step.model.change, None));
        }
        let curves = bases.iter().map(|b| b.solve(&x)).collect();
        let trial = make(spline_solution(curves, &probe.observations), carry);
        let (change, _) = step.verify(&trial, &mut TerminalPrices::default())?;
        assert!(
            step.model.predicted < 0.,
            "prediction {}",
            step.model.predicted
        );
        let loss = |s: &Candidate| -> Result<f64> {
            let mut sum = 0.;
            let huber = |r: f64| {
                let a = r.abs();
                if a <= 1. { 0.5 * a * a } else { a - 0.5 }
            };
            let noise = TICK.hypot(0.005);
            for (e, slice) in input.expiries.iter().zip(listed_expiries(s.queries())) {
                let pricer = slice.pricer();
                for q in &e.quotes {
                    let mid = q.bid.unwrap().midpoint(q.ask.unwrap());
                    let p = pricer.price(q.kind, q.strike)?;
                    sum += huber((p - mid) / noise);
                }
            }
            Ok(sum)
        };
        // Fixed discounts make the prepaid linearization exact.
        let cost = |c: &Carry| {
            let h = c.dividend_pv_steps().unwrap();
            let mut value = 0.1 * ((c.s0 - 100.) / TICK).powi(2);
            let delta = (h[1] - 2.5) / TICK;
            value += match mode {
                Select { .. } => 0.002 * h[1] / TICK + 0.0005 * delta * delta,
                Debias(_) => 5e-6 * delta * delta,
            };
            let (mut prev, mut slope) = (c.s0, 0.);
            for (j, t) in TIMES.into_iter().enumerate() {
                value += 1e-6 * ((c.f[j] - base.f[j]) / TICK).powi(2);
                let a = c.a[j] + h[..=j].iter().sum::<f64>();
                value += ((a - c.s0) / 100.).powi(2) / t;
                let next = (a - prev) / 25.;
                if j > 0 {
                    value += 25. * (next - slope).powi(2);
                }
                (prev, slope) = (a, next);
            }
            value
        };
        let reg = cost(trial.carry()) - cost(current.carry());
        assert_abs_diff_eq!(reg, step.model.change, epsilon = 1e-9);
        // Removing stale support is mandatory even if the first feasible
        // step reprices worse. Check the exact loss accounting in both cases.
        let improvement = loss(current)? - loss(&trial)?;
        assert_abs_diff_eq!(change, reg - improvement, epsilon = 1e-7);
        Ok((
            trial.carry().clone(),
            step.model.change,
            Some((change, improvement)),
        ))
    };
    // Free discounts with no adjacent support to mask a stale smoothing weight.
    let free = |stale| -> Result<_> {
        let (c, reg, _) = run(&current, None, stale, Debias(&[None; 3]))?;
        Ok((c.d, c.f, c.s0, reg))
    };
    assert_eq!(free(1.5)?, free(0.)?);
    // Deliberately disagree with the active support.
    let (a, reg, _) = run(&current, Some(1.75), 1.5, SUPPORT)?;
    let (b, clean_reg, _) = run(&current, Some(1.75), 0., SUPPORT)?;
    assert_eq!((a.s0, &a.f, &a.d, reg), (b.s0, &b.f, &b.d, clean_reg));
    let pv = a.dividend_pv_steps().unwrap();
    assert_eq!(pv, b.dividend_pv_steps().unwrap());
    assert_eq!(pv[2], 0.);
    let mode = Select {
        allowed: &[false, true, false],
        smoothed: &[false, true, false],
        continuous: true,
    };
    // Isolate shrinkage from the mandatory removal of the stale payment.
    let clean = reference.clone().with_carry(with_cash(2.45, 0.)?);
    let improve = |mode| -> Result<_> {
        let (carry, _, losses) = run(&clean, Some(2.5), 0., mode)?;
        let (change, improvement) = losses.unwrap();
        assert!(
            change < 0. && improvement > 0.,
            "change {change}, improvement {improvement}"
        );
        Ok(carry)
    };
    // Reprice and relinearize after the initial correction: truncation
    // error in a single tangent step can exceed the shrinkage itself.
    let refine = |mode| -> Result<_> {
        let first = reference.clone().with_carry(improve(mode)?);
        Ok(run(&first, Some(2.5), 0., mode)?.0)
    };
    let debias = refine(SUPPORT)?;
    let sparse = refine(mode)?;
    assert_eq!(sparse.raw_dividend_pv_steps().unwrap()[2], 0.);
    let selected = sparse.dividend_pv_steps().unwrap()[1];
    let polished = debias.dividend_pv_steps().unwrap()[1];
    assert!(
        (polished - 2.5).abs() < (selected - 2.5).abs(),
        "{polished} {selected}"
    );
    Ok(())
}

fn gaps(surface: &Candidate, strikes: &[f64]) -> Result<Vec<f64>> {
    let prices = (0..surface.n_expiries()).map(|j| CalendarPricers::new(surface.pricing(), j));
    let tol = CalendarPricers::DEFAULT_TOLERANCE;
    let tolerance = CalendarPricers::tolerance(surface.carry().s0, TICK, tol);
    let mut result = vec![];
    for pair in prices.collect::<Result<Vec<_>>>()?.windows(2) {
        for (kind, k) in strikes.iter().flat_map(|&k| [(Call, k), (Put, k)]) {
            let price = |i: usize| pair[i].refined(kind, k, None);
            let gap = price(0)?.value() - price(1)?.value();
            if gap > tolerance {
                result.push(gap);
            }
        }
    }
    Ok(result)
}

fn inverted_middle(reference: &Candidate, chain: &PreparedChain<'_>) -> Result<Candidate> {
    let base = reference.carry();
    let mut raw = DecodedCarry::from_curve(base);
    // Equal normalized smiles leave no cushion when the middle forward drops.
    raw.forward[1] -= 4.;
    let mut solution = reference.clone().into_solution();
    for slice in &mut solution.slices {
        slice.curve = reference.curve(1).clone();
    }
    Ok(make(solution, raw.trial(base, chain)?))
}

#[test]
fn adjacent_pairs_price_each_candidate_like_an_independent_audit_and_scorer() -> crate::Result<()> {
    // Four adjacent pairs allow the comparisons to run in parallel.
    const MATURITIES: [f64; 5] = [0.25, 0.5, 0.75, 1., 1.25];
    const QUOTES: usize = MATURITIES.len() * STRIKES.len() * 2;
    let (input, reference) = fixture_with_cash(MATURITIES, 2.5)?;
    // Published scoring uses the refined exercise policy of the calendar trees.
    let (chain, base) = (input.prepare()?, reference.carry());
    let probe = fit(&chain, base, &CONFIG)?;
    let mode = Debias(&[None, Some(2.5), None, None, None]);
    let step = Step {
        bounds: &[(0.9, 1.); MATURITIES.len()],
        selected: &[true; QUOTES],
        reliability: &[1.; QUOTES],
        ..spot_step(&probe, &reference, mode)
    };
    // Neighboring pairs request the same middle contracts. First check an
    // inverted trial, then return to the original accepted prices.
    let trial = inverted_middle(&reference, &chain)?;
    for (surface, passes) in [(&trial, false), (&reference, true)] {
        let mut check = probe.check_calendar(surface, &step)?;
        let published = surface.published();
        let audit = crate::audit_surface(&published, Some(&input), 1e-6, 1e-3)?;
        let calendar = audit.american_calendar.as_ref().unwrap();
        assert_eq!(calendar.passed, Some(passes), "{calendar:?}");
        assert_eq!(
            calendar.comparisons,
            (MATURITIES.len() - 1) * STRIKES.len() * 2
        );
        assert_eq!(check.violations.is_empty(), passes);

        // The audit alone reports the maximum. Compare every cut with a
        // serial scan in delivery order, without reusing any cached prices.
        let pricers = (0..surface.n_expiries())
            .map(|j| CalendarPricers::new(surface.pricing(), j))
            .collect::<Result<Vec<_>>>()?;
        let mut expected = Vec::new();
        for &pair in surface.carry().calendar.pairs() {
            for strike in STRIKES {
                for kind in [Call, Put] {
                    let prices = pricers[pair.earlier()].compare(
                        &pricers[pair.later()],
                        kind,
                        strike,
                        check.tolerance,
                        0.,
                        None,
                    )?;
                    if let Some((near, far)) =
                        prices.filter(|(a, b)| a.value() - b.value() > check.tolerance)
                    {
                        expected.push((
                            pair,
                            strike,
                            kind,
                            near.value().to_bits(),
                            far.value().to_bits(),
                        ));
                    }
                }
            }
        }
        let actual = check
            .violations
            .iter()
            .map(|v| {
                (
                    v.pair,
                    v.strike,
                    v.kind,
                    v.near.value().to_bits(),
                    v.far.value().to_bits(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
        for expiry in listed_expiries(published.view()) {
            let pricer = expiry.pricer().with_min_tree_steps(75)?;
            for k in STRIKES {
                for kind in [Call, Put] {
                    let price = pricer.scoring_price(kind, k, Some(&check.cache))?;
                    assert_eq!(price.value(), pricer.price(kind, k)?);
                }
            }
        }
        let cached = audit_surface_ref(
            published.view(),
            Some(&chain),
            1e-6,
            1e-3,
            Some(&mut check.cache),
        )?;
        assert_eq!(
            serde_json::to_string(&cached).unwrap(),
            serde_json::to_string(&audit).unwrap()
        );
    }
    Ok(())
}

#[test]
fn coupled_calendar_repairs_broad_inversions() -> Result<()> {
    let (input, reference) = fixture()?;
    let (chain, base) = (input.prepare()?, reference.carry());
    let current = inverted_middle(&reference, &chain)?;
    let run = |budget, phase| -> Result<Candidate> {
        let mut cfg = AmericanFitConfig::default();
        cfg.spline.max_cal_refinements = budget;
        let probe = fit(&chain, base, &cfg)?;
        let mut step = spot_step(&probe, &current, SUPPORT);
        step.damping = 0.8;
        step.spot.as_mut().unwrap().phase = phase;
        let (trial, _, mut cache) =
            probe.program(None, &mut vec![], &make, Some(&mut step), None)?;
        if budget > 0 {
            let cached = step.verify(&trial, &mut cache)?;
            assert_eq!(cached, step.verify(&trial, &mut TerminalPrices::default())?);
        }
        Ok(trial)
    };
    let violations = gaps(&run(0, SpotPhase::First)?, &STRIKES)?;
    assert!(violations.len() > 2 * TIMES.len(), "{violations:?}");
    for phase in [SpotPhase::First, SpotPhase::Certified] {
        assert!(gaps(&run(16, phase)?, &STRIKES)?.is_empty());
    }
    Ok(())
}

#[test]
fn shrinking_put_inversion_moves_carry_only_on_repeat() -> Result<()> {
    let (mut input, reference) = fixture()?;
    // Only 110 is shared. The missing put forces a smile-only first cut.
    for q in &mut input.expiries[1].quotes {
        if q.strike != 110. || q.kind == Put {
            q.strike += 0.5;
        }
    }
    let chain = input.prepare()?;
    let mut solution = reference.clone().into_solution();
    solution.slices[0].curve = reference.curve(1).clone();
    let mut raw = DecodedCarry::from_curve(reference.carry());
    raw.forward[0] -= 4.;
    let current = make(solution, raw.trial(reference.carry(), &chain)?);
    let probe = fit(&chain, current.carry(), &CONFIG)?;
    let mut step = spot_step(&probe, &current, SUPPORT);
    let (qp, bases) = build(&mut step)?;
    let mut history = HashSet::new();
    let mut previous = f64::INFINITY;
    for round in 0..3 {
        let mut x = vec![0.; qp.num_vars()];
        for &(var, column, scale) in &step.model.free_carry {
            if matches!(var, CarryVar::Forward(0)) {
                x[column] = f64::from(round) * TICK / 10. / scale;
            }
        }
        let trial = current.clone().with_carry(step.decode(&x)?);
        let inversions = gaps(&trial, &[110.])?;
        let [gap] = inversions[..] else {
            panic!("{inversions:?}")
        };
        assert!(gap < previous, "{previous} -> {gap}");
        previous = gap;

        // Project onto this round's cut alone. A smile-only cut cannot
        // change the optimal forward, whereas the coupled tangent can.
        let mut cuts = Qp::default();
        for &target in &x {
            let delta = cuts.var() - Row::constant(target);
            cuts.penalty(delta, 1.);
        }
        let (count, _) =
            probe.fixed_strike_cuts(&mut cuts, &bases, &trial, (&step, &x), &mut history)?;
        assert_eq!(count, 1);
        let (projected, _) = cuts.solve(CONFIG.spline.solver_tol)?;
        let forward = step.decode(&projected)?.f[0];
        let change = forward - trial.carry().f[0];
        if round == 0 {
            assert_abs_diff_eq!(change, 0., epsilon = 1e-9);
        } else {
            assert!(change > 1e-9, "round {round}, forward change {change}");
        }
    }
    Ok(())
}

#[test]
fn fixed_strike_cuts_clears_uncertified_put_inversions_within_budget() -> Result<()> {
    // Start from an uncertified pilot where expiry 0 is inflated relative to
    // expiry 1 on ITM puts while moving down toward the true quotes on step 1
    // (origin >= 0 in Branch 2). Pure-smile clearance must certify within a
    // modest refinement budget instead of oscillating via premature carry cuts.
    let (mut input, reference) = fixture()?;
    // Keep only calls at K >= 110 on expiry 0 so `calendar_move` is absent for
    // those puts and fixed-strike certification exercises Branch 2 directly.
    input.expiries[0]
        .quotes
        .retain(|q| !(q.kind == Put && q.strike >= 110.));
    let chain = input.prepare()?;
    let base = reference.carry();
    let mut solution = reference.clone().into_solution();
    // Inflate expiry 0 to expiry 1's curve and shift expiry 0 forward down so
    // the initial iterate has put calendar inversions at K = 110, 115, 120.
    solution.slices[0].curve = reference.curve(1).clone();
    let mut raw = DecodedCarry::from_curve(base);
    raw.forward[0] -= 0.4;
    let current = make(solution, raw.trial(base, &chain)?);
    assert!(
        !gaps(&current, &[110., 115., 120.])?.is_empty(),
        "expected uncertified starting iterate with ITM put inversions"
    );

    let run = |budget: usize| -> Result<Candidate> {
        let mut cfg = AmericanFitConfig::default();
        cfg.spline.max_cal_refinements = budget;
        let probe = fit(&chain, base, &cfg)?;
        let selected = vec![true; chain.rows.len()];
        let reliability = vec![1.; chain.rows.len()];
        let mut step = spot_step(&probe, &current, SUPPORT);
        step.selected = &selected;
        step.reliability = &reliability;
        step.damping = 0.5;
        step.spot.as_mut().unwrap().phase = SpotPhase::Certified;
        let (trial, _, _) = probe.program(None, &mut vec![], &make, Some(&mut step), None)?;
        Ok(trial)
    };
    assert!(
        !gaps(&run(0)?, &[110., 115., 120.])?.is_empty(),
        "expected unconstrained step 1 to retain ITM put inversions so Branch 2 runs"
    );
    assert!(gaps(&run(8)?, &STRIKES)?.is_empty());
    Ok(())
}

#[test]
fn raw_cash_survives_zero_steps_crosses_threshold_and_can_be_pruned() -> Result<()> {
    let (input, reference) = fixture()?;
    let (chain, base) = (input.prepare()?, reference.carry());
    let mut raw = DecodedCarry::from_curve(base);
    raw.payments[2] = 0.049;
    let surface =
        |c: DecodedCarry| -> Result<_> { Ok(reference.clone().with_carry(c.trial(base, &chain)?)) };
    let current = surface(raw.clone())?;
    let probe = fit(&chain, current.carry(), &CONFIG)?;
    for (mode, increment, expected, published, movement) in [
        (ACTIVE, 0., 0.049, 0., 0.),
        (ACTIVE, 0.002, 0.051, 0.051, 0.051),
        (SUPPORT, 0., 0., 0., 0.049),
    ] {
        let mut step = spot_step(&probe, &current, mode);
        step.selected = &[false; ROWS];
        let (qp, _) = build(&mut step)?;
        let mut x = vec![0.; qp.num_vars()];
        for &(var, col, scale) in &step.model.free_carry {
            if matches!(var, CarryVar::Payment(2)) {
                x[col] = increment / scale;
            }
        }
        let carry = step.decode(&x)?;
        let cash = carry.raw_dividend_pv_steps().unwrap()[2];
        let priced = carry.dividend_pv_steps().unwrap()[2];
        assert_abs_diff_eq!(cash, expected, epsilon = 1e-15);
        assert_abs_diff_eq!(priced, published, epsilon = 1e-15);
        let trial = current.clone().with_carry(carry);
        let (_, ticks) = step.verify(&trial, &mut TerminalPrices::default())?;
        assert_abs_diff_eq!(ticks, movement / TICK, epsilon = 1e-12);
        if increment == 0. {
            assert_eq!(step.model.gradient, 0.);
        }
    }
    let probe = fit(&chain, base, &CONFIG)?;
    let mut step = spot_step(&probe, &current, SUPPORT);
    step.selected = &[false; ROWS];
    build(&mut step)?;
    let check = |edit: fn(&mut DecodedCarry), expected: f64| -> Result<()> {
        let mut trial = raw.clone();
        edit(&mut trial);
        let (_, ticks) = step.verify(&surface(trial)?, &mut TerminalPrices::default())?;
        assert_abs_diff_eq!(ticks, expected / TICK, epsilon = 1e-9);
        Ok(())
    };
    let parity = STRIKES.map(|k| (k - base.f[1]).abs());
    check(|c| c.spot += 0.2, 0.2)?;
    check(|c| c.forward[1] += 0.4, 0.4)?;
    let max_parity = parity.into_iter().fold(0., f64::max);
    check(|c| c.discount[1] -= 0.002, 0.002 * max_parity)?;
    check(|c| c.payments[2] = 0.041, 0.008)?;
    check(|c| c.payments[2] = 0.051, 0.051)
}

#[test]
fn calendar_differences_freeze_publication_at_the_threshold() -> Result<()> {
    let (input, reference) = fixture()?;
    let (chain, base) = (input.prepare()?, reference.carry());
    let probe = fit(&chain, base, &CONFIG)?;
    let mut step = spot_step(&probe, &reference, ACTIVE);
    step.selected = &[false; ROWS];
    let (qp, bases) = build(&mut step)?;
    let mut raw = DecodedCarry::from_curve(base);
    raw.payments = vec![0., 0.05, 0.0499];
    let trial = reference.clone().with_carry(raw.trial(base, &chain)?);
    let mut columns = Vec::new();
    step.calendar_columns(&trial, &bases, |direction, surface| {
        columns.push((direction, surface.clone()));
    })?;
    let zero = vec![0.; qp.num_vars()];
    let mut x = zero.clone();
    for &(var, col, _) in &step.model.free_carry {
        if matches!(var, CarryVar::Payment(2)) {
            x[col] = 1.;
        }
    }
    for (direction, shifted) in &columns {
        assert_eq!(direction.eval(&x), direction.eval(&zero));
        assert_eq!(shifted.carry().dividend_pv_steps().unwrap()[2], 0.);
    }
    let payment = |s: &Candidate| s.carry().dividend_pv_steps().unwrap()[1];
    let spot = columns.iter().find(|(_, s)| s.carry().s0 > 100.).unwrap();
    assert_eq!(payment(&spot.1), 0.05);
    assert!(columns.iter().any(|(_, s)| payment(s) > 0.05));
    for h in [1e-20, -1e-20, 0.001] {
        let (next, inverse) = perturb(100., h).unwrap();
        assert_eq!(inverse, (next - 100.).recip());
        assert_eq!(inverse.signum(), h.signum());
    }
    assert!(perturb(1., -1.).is_none());
    assert!(perturb(f64::MAX, 1.).is_none());
    Ok(())
}

#[test]
fn verified_moves_include_unselected_premium_and_finer_tick_price() -> Result<()> {
    for fine_right in [Call, Put] {
        let (mut input, reference) = fixture()?;
        let (k, fine) = (90., 0.0001);
        for q in &mut input.expiries[1].quotes {
            if q.strike == k && q.kind == fine_right {
                q.tick = Some(fine);
            }
        }
        let chain = input.prepare()?;
        let probe = fit(&chain, reference.carry(), &CONFIG)?;
        let measure = |trial: &Candidate, selected_strike: Option<f64>| -> Result<f64> {
            let mut selected = [false; ROWS];
            for i in chain.expiries[1].rows.clone() {
                let r = &chain.rows[i];
                selected[i] = Some(r.strike) == selected_strike && r.kind == Put;
            }
            let mut step = spot_step(&probe, &reference, SUPPORT);
            step.selected = &selected;
            build(&mut step)?;
            let (change, ticks) = step.verify(trial, &mut TerminalPrices::default())?;
            if selected_strike.is_none() {
                assert_eq!(change, 0.);
            }
            Ok(ticks * fine)
        };
        let before = listed_expiry(reference.queries(), 1).unwrap().pricer();
        let atm = NormalizedCall::new(reference.curve(0).call(1.) * 0.8);
        let clock = reference.clone().shift_clock(0, atm);
        let after = listed_expiry(clock.queries(), 1).unwrap().pricer();
        let premium = |kind| -> Result<f64> {
            let old = before.early_exercise_premium(kind, k)?;
            Ok((after.early_exercise_premium(kind, k)? - old).abs())
        };
        let opposite = premium(Call)?;
        assert!(opposite > premium(Put)?);

        let mut sol = reference.clone().into_solution();
        sol.slices[1].curve = reference.curve(2).clone();
        let smile = make(sol, reference.carry().clone());
        let after = listed_expiry(smile.queries(), 1).unwrap().pricer();
        let change =
            |kind| -> Result<f64> { Ok((after.price(kind, k)? - before.price(kind, k)?).abs()) };
        let (call, put) = (change(Call)?, change(Put)?);
        assert!((call - put).abs() > TICK, "{call} {put}");
        for selected in [Some(k), Some(100.), None] {
            assert_abs_diff_eq!(measure(&clock, selected)?, opposite, epsilon = 1e-10);
            assert_abs_diff_eq!(measure(&smile, selected)?, call.max(put), epsilon = 1e-10);
        }
    }
    Ok(())
}

#[test]
fn spot_build_rejects_misaligned_windows_and_invalid_priors() -> Result<()> {
    let (input, reference) = fixture()?;
    let chain = input.prepare()?;
    let probe = fit(&chain, reference.carry(), &CONFIG)?;
    let rejects = |limits: &[(f64, f64)], mode: DividendMode<'_>| {
        let mut step = spot_step(&probe, &reference, mode);
        step.bounds = limits;
        assert!(build(&mut step).is_err_and(|e| e.kind() == ErrorKind::InvalidInput));
    };
    rejects(&BOUNDS[..2], SUPPORT);
    rejects(
        &BOUNDS,
        Select {
            allowed: &[true; 2],
            smoothed: &[true; 2],
            continuous: false,
        },
    );
    rejects(&BOUNDS, Debias(&[None; 2]));
    for bad in [-1., f64::NAN, f64::INFINITY] {
        rejects(&BOUNDS, Debias(&[None, Some(bad), None]));
    }
    Ok(())
}

#[test]
fn coupled_calendar_handles_missing_slopes() -> Result<()> {
    let (mut input, _) = fixture()?;
    // The short dividend window moves exercise into the last tree interval.
    // Only the last two expiries share a strike, too small for a Black bump.
    let k = 1e-16;
    input.expiries[1].maturity = 0.25001;
    for (j, expiry) in input.expiries.iter_mut().enumerate() {
        for q in &mut expiry.quotes {
            q.strike += j as f64 * 0.1;
        }
        if j > 0 {
            expiry.quotes.push(Quote::ask_only(Call, k, 110.));
        }
    }
    let chain = input.prepare()?;
    let base = ParitySolver::new(&CONFIG.carry_config()).estimate(&chain)?;
    let carry = trial_carry(
        &base,
        &chain,
        100.,
        vec![100., 90. / 0.96, 90. / 0.95],
        vec![1., 0.96, 0.95],
        vec![0., 10., 0.],
    )?;
    let probe = fit(&chain, &carry, &CONFIG)?;
    let current = make(probe.solution(), carry.clone());
    let violations = gaps(&current, &[k])?;
    assert_eq!(violations.len(), 1);
    for j in 1..current.n_expiries() {
        let pricer = CalendarPricers::new(current.pricing(), j)?;
        let price = pricer.refined(Call, k, None)?;
        assert_eq!(pricer.slope(Call, k, price, violations[0])?, None);
    }
    // Keep the unconstrained step close enough to retain the inversion.
    let mut step = spot_step(&probe, &current, Debias(&[None, Some(10.), None]));
    step.selected = &[false; ROWS + 2];
    step.damping = 1e4;
    let (trial, _, _) = probe.program(None, &mut vec![], &make, Some(&mut step), None)?;
    assert!(gaps(&trial, &[k])?.is_empty());
    Ok(())
}

#[test]
fn dividend_prior_freezes_potential_and_matches_qp_objective() -> Result<()> {
    let (mut input, reference) = fixture()?;
    input.declared_dividends = vec![DeclaredDividend::cash(0.45, 2.5)];
    let chain = input.prepare()?;
    let mut cfg = AmericanFitConfig::default();
    cfg.spline.noise_floor_vp = 0.;
    let target = reference.carry();
    let carry_at = |pv, d1| {
        let mut d = target.d.clone();
        d[1] = d1;
        trial_carry(target, &chain, 100., target.f.clone(), d, vec![0., pv, 0.])
    };
    let carry_a = carry_at(2.0, target.d[1])?;
    let carry_b = carry_at(2.6, target.d[1] - 0.01)?;
    let surface_a = reference.clone().with_carry(carry_a.clone());
    let surface_b = reference.clone().with_carry(carry_b.clone());
    let probe = fit(&chain, &carry_a, &cfg)?;
    let mode = Select {
        allowed: &[false, true, false],
        smoothed: &[false, true, false],
        continuous: false,
    };

    // 1. Full QP objective delta must match step.model.predicted + damping_cost
    // (detects double-counting in qp.regularizer() or sign/factor-of-2 mismatches).
    let mut step_a = spot_step(&probe, &surface_a, mode);
    step_a.damping = 1e-4;
    let (qp, _) = build(&mut step_a)?;
    let (x, _) = qp.solve(cfg.spline.solver_tol)?;
    let next_carry = step_a.decode(&x)?;
    let predicted_div = step_a.predicted_dividend_change(&x);
    let exact_div = step_a.exact_dividend_change(&next_carry);
    assert!(
        predicted_div.abs() > 1e-8,
        "expected non-zero dividend prior change, got {predicted_div}"
    );
    assert_abs_diff_eq!(predicted_div, exact_div, epsilon = 1e-12);

    let mut qp_zero = qp.clone();
    let zero_vars = step_a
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
    let x_zero = qp_zero.solve(cfg.spline.solver_tol)?.0;
    let damping_cost: f64 = step_a
        .model
        .metric
        .iter()
        .map(|(r, w)| step_a.damping * w * r.eval(&x).powi(2))
        .sum();
    let full_qp_delta = qp.eval_objective(&x) - qp_zero.eval_objective(&x_zero);
    assert_abs_diff_eq!(
        full_qp_delta,
        step_a.model.predicted + damping_cost,
        epsilon = 1e-6
    );

    // 2. Standalone add_dividend_prior QP delta matches predicted_dividend_change
    // both in the linear tail (`|r0| > 1`) and when starting inside the unexpanded
    // Huber quadratic core (`|r0| < 1`) and stepping across `|r| = 1`.
    let linear = step_a.linearize()?;
    let mut div_step = spot_step(&probe, &surface_a, mode);
    let mut div_qp = Qp::default();
    for j in 0..TIMES.len() {
        let dh = if j == 1 {
            div_step.model.free(&mut div_qp, CarryVar::Payment(j), TICK)
        } else {
            Row::default()
        };
        div_step.model.payments.push(dh);
    }
    div_step.add_dividend_prior(&mut div_qp, &linear, None);
    let mut div_at_zero = div_qp.clone();
    let mut div_at_x = div_qp;
    let dh_row = div_step.model.payments[1].clone();
    let target_dh = step_a.model.payments[1].eval(&x);
    div_at_zero.le(dh_row.clone(), Row::constant(0.0));
    div_at_zero.le(Row::constant(0.0), dh_row.clone());
    div_at_x.le(dh_row.clone(), Row::constant(target_dh));
    div_at_x.le(Row::constant(target_dh), dh_row);
    // Resolve both constrained reference objectives more tightly than
    // the tolerance on their difference.
    let x0 = div_at_zero.solve(1e-12)?.0;
    let x1 = div_at_x.solve(1e-12)?.0;
    let qp_div_delta = div_at_x.eval_objective(&x1) - div_at_zero.eval_objective(&x0);
    assert_abs_diff_eq!(qp_div_delta, predicted_div, epsilon = 1e-10);

    // Quadratic-core check: start inside `|r0| < 1` so `add_dividend_prior` queues
    // an unexpanded `PendingLoss::Quadratic`, then verify both an in-core move
    // (`|r1| < 1`) and a crossing move (`|r1| > 1` after `expand_outside`).
    let frozen_core = step_a.dividend_prior().unwrap().clone();
    let w_core = frozen_core.windows[0];
    let core_carry = carry_at(w_core.target_pv - 0.3 * w_core.scale, target.d[1])?;
    let core_surface = reference.clone().with_carry(core_carry);
    for dh_move in [0.4 * w_core.scale, 2.0 * w_core.scale] {
        let mut core_step = spot_step(&probe, &core_surface, mode);
        core_step.dividend_prior = Some(&frozen_core);
        let mut core_qp = Qp::default();
        for j in 0..TIMES.len() {
            let dh = if j == 1 {
                core_step
                    .model
                    .free(&mut core_qp, CarryVar::Payment(j), TICK)
            } else {
                Row::default()
            };
            core_step.model.payments.push(dh);
        }
        let mut core_pending = vec![];
        core_step.add_dividend_prior(&mut core_qp, &linear, Some(&mut core_pending));
        assert_eq!(core_pending.len(), 1);
        let dh_row = core_step.model.payments[1].clone();
        let mut core_zero = core_qp.clone();
        core_zero.le(dh_row.clone(), Row::constant(0.0));
        core_zero.le(Row::constant(0.0), dh_row.clone());
        let x_core_zero = core_zero.solve(cfg.spline.solver_tol)?.0;

        let mut core_moved = core_qp;
        core_moved.le(dh_row.clone(), Row::constant(dh_move));
        core_moved.le(Row::constant(dh_move), dh_row);
        let mut x_core = core_moved.solve(cfg.spline.solver_tol)?.0;
        let expanded = expand_outside(
            &mut core_moved,
            &mut core_pending,
            &x_core,
            0,
            core_step.loss_guard(),
        );
        if expanded > 0 {
            x_core = core_moved.solve(cfg.spline.solver_tol)?.0;
        }
        assert_eq!(expanded > 0, dh_move > w_core.scale);
        let qp_core_delta =
            core_moved.eval_objective(&x_core) - core_zero.eval_objective(&x_core_zero);
        let pred_core = core_step.predicted_dividend_change(&x_core);
        assert_abs_diff_eq!(qp_core_delta, pred_core, epsilon = 1e-10);
    }

    // 3. Freezing DividendPrior restores exact 2-cycle potential conservation
    // across discount changes, whereas recomputing it breaks conservation.
    let frozen = step_a.dividend_prior().unwrap().clone();
    let mut step_b_unfrozen = spot_step(&probe, &surface_b, mode);
    build(&mut step_b_unfrozen)?;
    let unfrozen_cycle = step_a.exact_dividend_change(surface_b.carry())
        + step_b_unfrozen.exact_dividend_change(surface_a.carry());
    assert!(
        unfrozen_cycle.abs() > 1e-6,
        "unfrozen dividend prior must break conservation when discounts shift: {unfrozen_cycle}"
    );

    let mut step_b_frozen = spot_step(&probe, &surface_b, mode);
    step_b_frozen.dividend_prior = Some(&frozen);
    build(&mut step_b_frozen)?;
    let frozen_cycle = step_a.exact_dividend_change(surface_b.carry())
        + step_b_frozen.exact_dividend_change(surface_a.carry());
    assert_abs_diff_eq!(frozen_cycle, 0.0, epsilon = 1e-12);
    Ok(())
}

#[test]
fn spot_extrapolation_measures_prepaid_and_dividend_slack_in_ticks() -> Result<()> {
    let (input, reference) = fixture()?;
    let chain = input.prepare()?;
    let base = reference.carry();
    let probe = fit(&chain, base, &CONFIG)?;
    let tol = CONFIG.spline.solver_tol;
    let room = 4. * tol * TICK;
    let mut raw = DecodedCarry::from_curve(base);
    raw.forward[0] = (raw.spot * carry_caps(TIMES[0]).0 - room) / raw.discount[0];
    raw.payments[1] = room;
    let current = reference.clone().with_carry(raw.trial(base, &chain)?);
    let mut step = spot_step(&probe, &current, ACTIVE);
    let mut qp = Qp::default();
    step.variables(&mut qp)?;

    // Each direction consumes half the available room. Doubling it is
    // feasible, tripling it exceeds the allowance by one solver tolerance.
    let mut forward = vec![0.; qp.num_vars()];
    let mut dividend = forward.clone();
    for &(var, col, scale) in &step.model.free_carry {
        match var {
            CarryVar::Forward(0) => forward[col] = room / (2. * base.d[0] * scale),
            CarryVar::Payment(1) => dividend[col] = -room / (2. * scale),
            _ => {}
        }
    }
    for (name, direction) in [("prepaid", forward), ("dividend", dividend)] {
        let limit = qp.max_extrapolation(&direction, tol);
        assert!((2.0..3.0).contains(&limit), "{name} limit={limit}");
    }
    Ok(())
}

#[test]
fn acceleration_rejects_only_the_candidate_with_a_listed_inversion() -> Result<()> {
    let (input, reference) = fixture()?;
    let base = reference.carry();
    // Equal normalized smiles leave the front call calendar sensitive to
    // F0. The last two expiries always share K=100. Only the second book
    // also lists the vulnerable K=110 on the first two expiries.
    let mut solution = reference.clone().into_solution();
    solution.slices[0].curve = reference.curve(1).clone();
    let target = make(solution, base.clone());
    for shared in [false, true] {
        let mut input = input.clone();
        for q in &mut input.expiries[0].quotes {
            if q.strike == 100. {
                q.strike += 0.5;
            }
        }
        for q in &mut input.expiries[1].quotes {
            if q.strike != 100. && !(shared && q.strike == 110.) {
                q.strike += 0.25;
            }
        }
        for (expiry, slice) in input
            .expiries
            .iter_mut()
            .zip(listed_expiries(target.queries()))
        {
            let pricer = slice.pricer();
            for q in &mut expiry.quotes {
                let v = pricer.price(q.kind, q.strike)?;
                q.bid = Some(v - TICK / 2.);
                q.ask = Some(v + TICK / 2.);
            }
        }
        let chain = input.prepare()?;
        let probe = fit(&chain, base, &CONFIG)?;
        let mut raw = DecodedCarry::from_curve(base);
        raw.forward[0] -= 0.75;
        let current = target.clone().with_carry(raw.trial(base, &chain)?);
        let mut step = spot_step(&probe, &current, SUPPORT);
        step.reliability = &[1e-5; ROWS];
        let (qp, _) = build(&mut step)?;
        // Isolate a quarter-unit forward move along the frozen model.
        let mut x = vec![0.; qp.num_vars()];
        for &(var, col, scale) in &step.model.free_carry {
            if matches!(var, CarryVar::Forward(0)) {
                x[col] = 0.25 / scale;
            }
        }
        step.record_extrapolation(&qp, &x, CONFIG.spline.solver_tol);
        let ordinary = current.clone().with_carry(step.decode(&x)?);
        assert!(gaps(&ordinary, &[110.])?.is_empty());
        let check = probe.check_calendar(&ordinary, &step)?;
        assert!(check.violations.is_empty());
        let mut trial =
            Trial::verify(&step, (ordinary.clone(), SolverStatus::Solved, check.cache))?;
        // The predicted improvement cannot exceed the initial linear
        // decrease of a convex QP, even on an aligned outer step.
        let slope = step.model.slope;
        step.model.slope = trial.change * 0.5;
        trial.accelerate(&step, &|_, _| panic!("inconsistent QP slope"), Some(2.));
        step.model.slope = slope;
        let before = trial.change;
        let proposed = OnceCell::new();
        // The target is three quarter-unit steps away. Supply that aligned
        // outer step so the calendar check sees the extrapolated candidate.
        trial.accelerate(
            &step,
            &|s, c| {
                let candidate = make(s, c);
                assert!(proposed.set(candidate.clone()).is_ok());
                candidate
            },
            Some(3.),
        );
        let candidate = proposed.get().expect("expected a secant step");
        assert!(!gaps(candidate, &[110.])?.is_empty());
        let accepted = &trial.candidate.surface;
        if shared {
            assert_eq!(accepted.carry().f, ordinary.carry().f);
            assert_eq!(trial.change, before);
        } else {
            assert_eq!(accepted.carry().f, candidate.carry().f);
            assert!(trial.change < before, "{} >= {before}", trial.change);
        }
        let cached = check_american_calendar(
            accepted.pricing(),
            Some(&chain),
            step.calendar_tolerance(accepted.carry()),
            Some(&mut trial.candidate.cache),
        )?;
        assert_eq!(cached.passed, Some(true), "{cached:?}");
        let audit = crate::audit_surface(&accepted.published(), Some(&input), 1e-4, 0.)?;
        assert!(audit.passed, "{audit:?}");
    }
    Ok(())
}

#[test]
fn unquoted_atm_motion_is_damped_with_unmoved_wings() -> Result<()> {
    let (mut input, reference) = fixture()?;
    input.expiries[0]
        .quotes
        .retain(|q| q.strike == 80. || q.strike == 120.);
    let chain = input.prepare()?;
    let carry = reference.carry();
    let probe = fit(&chain, carry, &CONFIG)?;
    let unit = TICK / carry.a[0];
    let atm = reference.curve(0).call(1.);

    // A linear load of one tick on the unquoted center has an analytic
    // response when only the first expiry's wings enter the quote metric.
    let front: Vec<_> = (0..chain.rows.len())
        .map(|i| chain.expiries[0].rows.contains(&i))
        .collect();
    let solve = |damping| -> Result<_> {
        let mut step = spot_step(&probe, &reference, SUPPORT);
        step.selected = &front;
        step.damping = damping;
        let (mut qp, bases) = build(&mut step)?;
        let ticks = (bases[0].call(1.) - Row::constant(atm)) * unit.recip();
        qp.cost(&ticks, -1.);
        let (x, _) = qp.solve(CONFIG.spline.solver_tol)?;
        let moved = bases[0].solve(&x);
        for k in [80., 120.] {
            let ratio = k / carry.f[0];
            assert_abs_diff_eq!(
                moved.call(ratio),
                reference.curve(0).call(ratio),
                epsilon = 1e-9
            );
        }
        Ok((moved.call(1.) - atm) / unit)
    };
    for damping in [1e4, 1e5] {
        let ticks = solve(damping)?;
        assert_abs_diff_eq!(2. * damping * 0.001 * ticks, 1., epsilon = 1e-4);
    }
    Ok(())
}
