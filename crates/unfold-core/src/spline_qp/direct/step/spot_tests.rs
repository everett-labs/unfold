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

use super::*;
use crate::ExerciseStyle::American;
use crate::OptionKind::*;
use crate::black::black_price;
use crate::carry::estimate_carry;
use crate::*;

static CONFIG: std::sync::LazyLock<FitConfig> = std::sync::LazyLock::new(FitConfig::default);
const SPEC: ContractSpec = ContractSpec::linear_spot(American);
const TIMES: [f64; 3] = [0.25, 0.5, 0.75];
const STRIKES: [f64; 9] = [80., 85., 90., 95., 100., 105., 110., 115., 120.];
const SELECTION: [ResolvedQuoteSelection; 3] = [ResolvedQuoteSelection::All; 3];
const ROWS: usize = TIMES.len() * STRIKES.len() * 2;
const TICK: f64 = 0.01;
const ACTIVE: DividendMode<'static> = Select {
    allowed: &[false, true, true],
    continuous: true,
};
const SUPPORT: DividendMode<'static> = Debias(&[None, Some(2.5), None]);
const BOUNDS: [(f64, f64); 3] = [(0.9, 1.); 3];

fn make(solution: SplineSolution, carry: CarryCurve) -> Surface {
    let steps = CONFIG.american.min_tree_steps;
    let tol = CONFIG.spline.solver_tol;
    Surface::new(solution, carry, SPEC, SELECTION.to_vec(), steps, tol)
}

fn fit<'a>(c: &'a PreparedChain<'a>, at: &'a CarryCurve, cfg: &'a FitConfig) -> Result<Probe<'a>> {
    let pilot = Direct(QuoteSelection::All);
    Probe::fit(c, at, pilot, &cfg.spline, &SELECTION)
}

// Fit Black smiles, then reprice the book with the American cash event.
fn fixture() -> Result<(OptionChain, Surface)> {
    let d = TIMES.map(|t| (-0.05 * t).exp());
    let f = [100. / d[0], 97.5 / d[1], 97.5 / d[2]];
    let mut expiries = vec![];
    for (j, t) in TIMES.into_iter().enumerate() {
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
    let base = estimate_carry(&chain, None, &CONFIG.carry)?;
    let carry = base.trial(&chain, 100., f.to_vec(), d.to_vec(), vec![0., 2.5, 0.])?;
    let reference = make(fit(&chain, &carry, &CONFIG)?.solution(), carry);
    for (expiry, slice) in input.expiries.iter_mut().zip(reference.expiries()) {
        let pricer = slice.pricer();
        for q in &mut expiry.quotes {
            let price = pricer.price(q.kind, q.strike)?;
            (q.bid, q.ask) = (Some(price - 0.005), Some(price + 0.005));
        }
    }
    Ok((input, reference))
}

fn spot_step<'a>(probe: &'a Probe<'a>, current: &'a Surface, mode: DividendMode<'a>) -> Step<'a> {
    Step {
        spot: Some(SpotMode {
            mode,
            plateau: false,
            refresh: true,
        }),
        current,
        probe,
        bounds: &BOUNDS,
        selected: &[true; ROWS],
        carry: &CONFIG.carry,
        reliability: &[1.; ROWS],
        dynamic_weights: None,
        damping: 1e-5,
        scaled: true,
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

#[test]
fn debias_removes_stale_cash_without_shrinking_the_supported_event() -> Result<()> {
    let (input, reference) = fixture()?;
    let (chain, mut cfg) = (input.prepare()?, FitConfig::default());
    cfg.spline.noise_floor_vp = 0.;
    let target = reference.carry();
    let bounds = target.d.iter().map(|&d| (d, d)).collect::<Vec<_>>();
    let with_cash = |pv, stale| {
        let (f, d) = (target.f.clone(), target.d.clone());
        target.trial(&chain, 100., f, d, vec![0., pv, stale])
    };
    let current = reference.clone().with_carry(with_cash(2.45, 1.5)?);
    let run = |fixed_prior: Option<f64>, stale, mode| -> Result<_> {
        let base = with_cash(fixed_prior.unwrap_or_default(), stale)?;
        let probe = fit(&chain, &base, &cfg)?;
        let mut step = spot_step(&probe, &current, mode);
        step.bounds = if fixed_prior.is_some() {
            &bounds
        } else {
            &BOUNDS
        };
        let (qp, bases) = build(&mut step)?;
        let (x, _) = qp.solve(cfg.spline.solver_tol)?;
        let carry = step.decode(&x)?;
        if fixed_prior.is_none() {
            return Ok((carry, step.model.change, 0.));
        }
        let curves = bases.iter().map(|b| b.solve(&x)).collect();
        let trial = make(SplineSolution::new(curves, &probe.observations), carry);
        let (change, _) = step.verify(&trial, &mut TerminalPrices::default())?;
        assert!(step.model.predicted < 0. && change < 0.);
        let loss = |s: &Surface| -> Result<f64> {
            let mut sum = 0.;
            let huber = |r: f64| {
                let a = r.abs();
                if a <= 1. { 0.5 * a * a } else { a - 0.5 }
            };
            let noise = TICK.hypot(0.005);
            for (e, slice) in input.expiries.iter().zip(s.expiries()) {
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
        let cost = |c: &CarryCurve| {
            let h = c.dividend_pv_steps().unwrap();
            let mut value = 0.1 * ((c.s0 - 100.) / TICK).powi(2);
            let delta = (h[1] - 2.5) / TICK;
            value += match mode {
                Select { .. } => 0.002 * h[1] / TICK + 0.05 * delta * delta,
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
        let error = loss(&trial)?;
        assert_abs_diff_eq!(change, error - loss(&current)? + reg, epsilon = 1e-7);
        Ok((trial.carry().clone(), step.model.change, error))
    };
    // Free discounts with no adjacent support to mask a stale smoothing weight.
    let free = |stale| -> Result<_> {
        let (c, reg, _) = run(None, stale, Debias(&[None; 3]))?;
        Ok((c.d, c.f, c.s0, reg))
    };
    assert_eq!(free(1.5)?, free(0.)?);
    // Deliberately disagree with the active support.
    let (a, reg, error) = run(Some(1.75), 1.5, SUPPORT)?;
    let (b, clean_reg, _) = run(Some(1.75), 0., SUPPORT)?;
    assert_eq!((a.s0, &a.f, &a.d, reg), (b.s0, &b.f, &b.d, clean_reg));
    let pv = a.dividend_pv_steps().unwrap();
    assert_eq!(pv, b.dividend_pv_steps().unwrap());
    assert_eq!(pv[2], 0.);
    let mode = Select {
        allowed: &[false, true, false],
        continuous: true,
    };
    let (sparse, _, sparse_error) = run(Some(2.5), 0., mode)?;
    assert_eq!(sparse.raw_dividend_pv_steps().unwrap()[2], 0.);
    let selected = sparse.dividend_pv_steps().unwrap()[1];
    assert!((pv[1] - 2.5).abs() < 2.5 - selected, "{pv:?} {selected}");
    assert!(error < sparse_error, "{error} {sparse_error}");
    Ok(())
}

fn gaps(surface: &Surface, strikes: &[f64]) -> Result<Vec<f64>> {
    let prices = surface.expiries().map(CalendarPricers::new);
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

#[test]
fn coupled_calendar_repairs_broad_inversions() -> Result<()> {
    let (input, reference) = fixture()?;
    let (chain, base) = (input.prepare()?, reference.carry());
    let mut raw = DecodedCarry::from_curve(base);
    // Equal normalized smiles leave no cushion when the middle forward drops.
    raw.forward[1] -= 4.;
    let mut solution = reference.clone().into_solution();
    solution.curves.fill(reference.curve(1).clone());
    let current = make(solution, raw.trial(base, &chain)?);
    let run = |budget, refresh: Option<bool>| -> Result<Surface> {
        let mut cfg = FitConfig::default();
        cfg.spline.max_cal_refinements = budget;
        let probe = fit(&chain, base, &cfg)?;
        let mut step = spot_step(&probe, &current, SUPPORT);
        step.damping = 0.8;
        step.spot.as_mut().unwrap().refresh = refresh.unwrap_or(true);
        let active = refresh.is_some().then_some(&mut step);
        let (trial, _, mut cache) = probe.program(None, None, &mut vec![], &make, active)?;
        if refresh.is_some() && budget > 0 {
            let cached = step.verify(&trial, &mut cache)?;
            assert_eq!(cached, step.verify(&trial, &mut TerminalPrices::default())?);
        }
        Ok(trial)
    };
    let violations = gaps(&run(0, Some(true))?, &STRIKES)?;
    assert!(violations.len() > 2 * TIMES.len(), "{violations:?}");
    for refresh in [true, false] {
        assert!(gaps(&run(16, Some(refresh))?, &STRIKES)?.is_empty());
    }
    let fixed = run(16, None)?;
    assert_eq!(fixed.carry().f, base.f);
    assert_eq!(fixed.carry().d, base.d);
    assert!(gaps(&fixed, &STRIKES)?.is_empty());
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
    let columns = step.calendar_columns(&trial, &bases)?;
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
    let payment = |s: &Surface| s.carry().dividend_pv_steps().unwrap()[1];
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
        let measure = |trial: &Surface, selected_strike: Option<f64>| -> Result<f64> {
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
        let before = reference.expiry(1).unwrap().pricer();
        let atm = NormalizedCall::new(reference.curve(0).call(1.) * 0.8);
        let clock = reference.clone().shift_clock(0, atm);
        let after = clock.expiry(1).unwrap().pricer();
        let premium = |kind| -> Result<f64> {
            let old = before.early_exercise_premium(kind, k)?;
            Ok((after.early_exercise_premium(kind, k)? - old).abs())
        };
        let opposite = premium(Call)?;
        assert!(opposite > premium(Put)?);

        let mut sol = reference.clone().into_solution();
        sol.curves[1] = reference.curve(2).clone();
        let smile = make(sol, reference.carry().clone());
        let after = smile.expiry(1).unwrap().pricer();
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
    let base = estimate_carry(&chain, None, &CONFIG.carry)?;
    let carry = base.trial(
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
    for slice in current.expiries().skip(1) {
        let pricer = CalendarPricers::new(slice)?;
        let price = pricer.refined(Call, k, None)?;
        assert_eq!(pricer.slope(Call, k, price, violations[0])?, None);
    }
    let fixed = probe.program(None, None, &mut vec![], &make, None);
    assert!(fixed.is_err_and(|e| e.kind() == SolverFailure));

    // Keep the unconstrained step close enough to retain the inversion.
    let mut step = spot_step(&probe, &current, Debias(&[None, Some(10.), None]));
    step.selected = &[false; ROWS + 2];
    step.damping = 1e4;
    let (trial, _, _) = probe.program(None, None, &mut vec![], &make, Some(&mut step))?;
    assert!(gaps(&trial, &[k])?.is_empty());
    Ok(())
}
