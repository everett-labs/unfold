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

use super::*;
use crate::calibrate::SplineConfig;
use crate::calibrate::american::tests::spot::cash_error;
use crate::calibrate::american::tests::spot::chain_at_rate;
use crate::calibrate::american::tests::spot::check_prices;
use crate::engine::FitConfig;
use crate::engine::Pipeline;
use crate::parity::ParitySolver;
use crate::pricing::american::TerminalPrices;
use crate::pricing::black::black_price;
use crate::query::expiry::listed_expiry;
use crate::support::error::SolverStatus;

#[test]
fn step_comparison_distinguishes_reversals_and_aligned_progress_above_noise() {
    // A sign flip in a small coordinate cannot outweigh progress in the rest of the metric.
    let tol = SplineConfig::default().solver_tol;
    let compare = |x, y| compare_steps(&[(1., 1.), (2., 1.)], &[(x, 1.), (y, 1.)], tol);
    assert_eq!(compare(-1., 2.), Some((false, None)));
    assert_eq!(compare(1., -2.), Some((true, None)));
    assert_eq!(compare(tol, 0.), None);
    assert_eq!(compare(0.5, 1.), Some((false, Some(2.))));
    assert_eq!(compare(1., 2.), Some((false, Some(1.45))));
    assert_eq!(compare(1.07, 2.14), Some((false, Some(1.45))));
    assert_eq!(compare(1.08, 2.16), Some((false, None)));
    assert_eq!(compare(1.7, 1.36), Some((false, None)));
    assert_eq!(compare_steps(&[(1., 1.)], &[(-1., 2.)], tol), None);
}

#[test]
fn kink_stationarity_requires_cancellation_in_the_full_metric() {
    let limit = 0.1;
    let (old, new) = (5e6, 2e6);
    let direction = |x, y, damping| [(x / (2. * damping), 1.), (y / (2. * damping), 1.)];
    let check = |x, y, limit| {
        kink_stationary(
            &direction(-200., y, old),
            old,
            &direction(x, y, new),
            new,
            limit,
        )
    };
    assert!(!check(200., 50., limit));
    assert!(check(200., 0., limit));
    assert!(!check(-200., 0., limit));
    // Different damping must leave the common gradient component intact.
    assert!(!check(200., 50., 49.99));
    assert!(check(200., 50., 50.01));

    let previous = direction(-200., 0., old);
    let mut next = direction(200., 0., new);
    assert!(!kink_stationary(&previous, old, &next[..1], new, limit));
    next[1].1 = 2.;
    assert!(!kink_stationary(&previous, old, &next, new, limit));
}

#[test]
fn financing_retry_reserves_later_cash_and_only_recovers_publishable_amounts() {
    let times = [0.1, 0.3, 0.31, 0.5];
    let cap = carry_caps(times[2]).1 * 100.;
    // The later payment must survive even though its implied drop is small.
    for (later, expected) in [(0.4, cap - 0.4), (cap - 0.049, 0.), (cap - 0.051, 0.051)] {
        let pv = recover_cash(
            &[0., 0., later, 0.],
            &[None, Some(3.), Some(later), None],
            &times,
            100.,
            &[100., 85., 84.95, 83.],
            &[1.; 4],
            0.1,
        );
        approx::assert_abs_diff_eq!(pv[1], expected, epsilon = 1e-12);
        assert_eq!(pv[2], later);
        assert_eq!(pv[3], 0.);
    }
}

#[test]
fn failed_calendar_refinements_leave_no_cuts_for_damped_retries() -> Result<()> {
    // Invert the term structure so a single refinement cannot clear
    // all the moving calendar extrema.
    let times = [0.25, 0.5];
    let mut input = chain_at_rate(&times, 0., &[], 0.);
    input.expiries.swap(0, 1);
    for (expiry, t) in input.expiries.iter_mut().zip(times) {
        expiry.maturity = t;
    }
    let config = FitConfig::default();
    let pipeline = Pipeline::new(&config);
    let mut cfg = pipeline.american_config();
    cfg.spline.max_cal_refinements = 1;
    cfg.american.max_iterations = 2;
    let listed = input.prepare()?;
    let screened =
        ParitySolver::new(&cfg.carry_config()).screen_american(&listed, cfg.quote_selection)?;
    let chain = &screened.working;
    let bounds = times.map(|t| cfg.discount_bounds(chain.spec, t, false));
    let seed = spot_seed(
        chain,
        pipeline.american_seed(&screened),
        &cfg,
        &bounds,
        CashPolicy::Joint,
    )?;
    let selection = [ResolvedQuoteSelection::All; 2];
    let mode = seed.select();
    let certify = |config: &AmericanFitConfig, proposed: &mut Vec<CalendarCut>| -> Result<()> {
        let driver = Driver::new(chain, config, &selection, &seed, &bounds, None)?;
        let trust = Trust::new(false);
        let mut step = driver.step(
            mode,
            SpotPhase::First,
            PredictorPolicy::Enabled,
            &driver.pilot,
            &trust,
            0.,
        );
        let make = |s, c| driver.surface(s, c);
        driver
            .probe
            .program(None, proposed, &make, Some(&mut step), None)?;
        Ok(())
    };
    // The same first step discovers persistent cuts with enough budget.
    // An exhausted program must publish none of its provisional rows.
    let mut complete = cfg.clone();
    complete.spline.max_cal_refinements = SplineConfig::default().max_cal_refinements;
    let mut certified = vec![];
    certify(&complete, &mut certified)?;
    assert!(!certified.is_empty(), "expected a moving calendar peak");
    let mut proposed = vec![];
    let first = certify(&cfg, &mut proposed);
    assert!(first.is_err_and(|e| e.kind() == SolverFailure));
    assert!(proposed.is_empty(), "cuts leaked before certification");

    let driver = Driver::new(chain, &cfg, &selection, &seed, &bounds, None)?;
    let mut cuts = vec![];
    let mut spent = 0;
    let result = driver.stage(mode, Start::Pilot, false, &mut cuts, &mut spent);
    assert!(result.is_err_and(|e| e.kind() == SolverFailure));
    assert_eq!(spent, cfg.american.max_iterations);
    assert!(cuts.is_empty(), "leaked {} cuts after retry", cuts.len());
    Ok(())
}

#[test]
fn nested_loss_discounts_wide_spread_and_low_reliability_misses() -> Result<()> {
    let times = [0.25, 0.5, 0.75];
    let input = chain_at_rate(&times, 0., &[], 0.05);
    let config = FitConfig::default();
    let pipeline = Pipeline::new(&config);
    let cfg = pipeline.american_config();
    let bounds = times.map(|t| cfg.discount_bounds(input.spec, t, false));
    let selection = [ResolvedQuoteSelection::All; 3];
    let score =
        |input: &crate::OptionChain, surface: Option<&Candidate>, reliability: f64| -> Result<_> {
            let listed = input.prepare()?;
            let screened = ParitySolver::new(&cfg.carry_config())
                .screen_american(&listed, cfg.quote_selection)?;
            let chain = &screened.working;
            let seed = spot_seed(
                chain,
                pipeline.american_seed(&screened),
                &cfg,
                &bounds,
                CashPolicy::Joint,
            )?;
            let mut driver = Driver::new(chain, &cfg, &selection, &seed, &bounds, None)?;
            let i = chain.expiries[0]
                .rows
                .clone()
                .find(|&i| {
                    let r = &chain.rows[i];
                    r.strike == 100. && r.kind == OptionKind::Call
                })
                .unwrap();
            driver.reliability.fill(0.);
            driver.reliability[i] = reliability;
            let loss = driver.spread_loss(surface.unwrap_or(&driver.pilot))?;
            Ok((driver.pilot, loss))
        };
    let (reference, _) = score(&input, None, 1.)?;
    let price = listed_expiry(reference.queries(), 0)
        .unwrap()
        .pricer()
        .price(OptionKind::Call, 100.)?;
    let measure = |half: f64, reliability: f64| -> Result<f64> {
        let mut shifted = input.clone();
        let q = shifted.expiries[0]
            .quotes
            .iter_mut()
            .find(|q| q.strike == 100. && q.kind == OptionKind::Call)
            .unwrap();
        q.bid = Some(price + 0.03);
        q.ask = Some(price + 0.03 + 2. * half);
        Ok(score(&shifted, Some(&reference), reliability)?.1)
    };
    // The same three-tick miss must carry far less penalty on a wide spread
    // than on a tight spread, and must scale linearly with quote reliability.
    let wide = measure(0.04, 1.)?;
    let tight = measure(0.005, 1.)?;
    let half_rel = measure(0.005, 0.5)?;
    assert!(wide > 0. && wide < 0.5 * tight, "wide={wide} tight={tight}");
    approx::assert_abs_diff_eq!(half_rel, 0.5 * tight, epsilon = 1e-12);
    Ok(())
}

#[test]
fn short_term_prepaid_dividend_above_spot_uncertainty_survives_nested_pruning() -> Result<()> {
    // On <= 5-expiry chains regularize_term is disabled, so nested pruning must
    // not widen its eligibility threshold to 2 * selection_noise and delete a
    // genuine prepaid-only payment above the base spot uncertainty.
    let times = [0.10, 0.25, 0.50, 0.75];
    let cash = 0.45;
    let pv = cash * (-0.05 * 0.375_f64).exp();
    let mut input = chain_at_rate(&times, 0., &[(0.375, cash)], 0.05);
    for expiry in &mut input.expiries {
        for q in &mut expiry.quotes {
            if let (Some(b), Some(a)) = (q.bid, q.ask) {
                let mid = b.midpoint(a);
                q.bid = Some((mid - 0.12).max(input.tick));
                q.ask = Some(mid + 0.12);
            }
        }
    }
    let listed = input.prepare()?;
    let config = FitConfig::default();
    let pipeline = Pipeline::new(&config);
    let cfg = pipeline.american_config();
    let screened =
        ParitySolver::new(&cfg.carry_config()).screen_american(&listed, cfg.quote_selection)?;
    let chain = &screened.working;
    let raw = &screened.carry;
    let bounds = times.map(|t| cfg.discount_bounds(chain.spec, t, false));
    let mut seed = spot_seed(
        chain,
        pipeline.american_seed(&screened),
        &cfg,
        &bounds,
        CashPolicy::Joint,
    )?;
    assert!(
        2. * seed.selection_noise[2] > pv && pv > 0.001 * seed.base.s0,
        "expected pv={pv} inside (uncertainty, 2 * selection_noise]: {:?}",
        seed.selection_noise
    );
    let d: Vec<f64> = times.iter().map(|&t| (-0.05 * t).exp()).collect();
    let f: Vec<f64> = d
        .iter()
        .enumerate()
        .map(|(j, &dj)| (100. - if j >= 2 { pv } else { 0. }) / dj)
        .collect();
    seed.base = trial_carry(raw, chain, 100., f, d, vec![0., 0., pv, 0.])?;
    let selection = [ResolvedQuoteSelection::All; 4];
    let driver = Driver::new(chain, &cfg, &selection, &seed, &bounds, None)?;
    let selected = Accepted {
        surface: driver.pilot.clone(),
        cache: TerminalPrices::default(),
        status: SolverStatus::Solved,
        basis: 0.,
    };
    let mut cuts = vec![];
    let mut spent = 0;
    let fit = driver.polish(selected, &seed, false, &mut cuts, &mut spent)?;
    let divs = fit.surface.carry().dividends().unwrap();
    assert_eq!(divs.len(), 1, "{divs:?}");
    approx::assert_abs_diff_eq!(divs[0].present_value, pv, epsilon = 0.08);
    Ok(())
}

#[test]
fn nested_pruning_checks_tiny_undeclared_payment_even_without_selection_noise() -> Result<()> {
    // A candidate whose pilot seed had zero selection_noise can stabilize inside
    // (publication_floor, uncertainty] after debiasing; nested pruning must
    // still test removing it against the quote book.
    let times = [0.25, 0.5, 0.75];
    let mut input = chain_at_rate(&times, 0., &[], 0.05);
    let tiny = 0.08; // above publication_floor (0.05) and below uncertainty (0.10)
    input.spot_ref = Some(100. + tiny);
    let listed = input.prepare()?;
    let cfg = AmericanFitConfig::default();
    let screened =
        ParitySolver::new(&cfg.carry_config()).screen_american(&listed, cfg.quote_selection)?;
    let (chain, raw) = (&screened.working, &screened.carry);
    let bounds = times.map(|t| cfg.discount_bounds(chain.spec, t, false));
    let d: Vec<f64> = times.iter().map(|&t| (-0.05 * t).exp()).collect();
    let f: Vec<f64> = d.iter().map(|&dj| 100. / dj).collect();
    let seed = Seed {
        anchor: SpotAnchor::Anchored,
        base: trial_carry(raw, chain, 100. + tiny, f, d, vec![tiny, 0., 0.])?,
        plateau: false,
        plateau_expiries: vec![false; 3],
        allowed: vec![true, false, false],
        endogenous_allowed: vec![true, false, false],
        selection_noise: vec![0.; 3],
        continuous: false,
    };
    let selection = [ResolvedQuoteSelection::All; 3];
    let driver = Driver::new(chain, &cfg, &selection, &seed, &bounds, None)?;
    let selected = Accepted {
        surface: driver.pilot.clone(),
        cache: TerminalPrices::default(),
        status: SolverStatus::Solved,
        basis: 0.,
    };
    // Control: debias alone retains the tiny payment strictly above the
    // publication floor, so only nested pruning removes it.
    let support = [Some(tiny), None, None];
    let mut control_cuts = vec![];
    let mut control_spent = 0;
    let debiased = driver.stage(
        DividendMode::Debias(&support),
        Start::Prune(&selected),
        false,
        &mut control_cuts,
        &mut control_spent,
    )?;
    let debiased_pv = debiased.surface.carry().dividend_pv_steps().unwrap()[0];
    assert!(
        debiased_pv > publication_floor(debiased.surface.carry().s0),
        "expected debias alone to retain tiny payment above floor, got {debiased_pv}"
    );

    let mut cuts = vec![];
    let mut spent = 0;
    let fit = driver.polish(selected, &seed, false, &mut cuts, &mut spent)?;
    let divs = fit.surface.carry().dividends().unwrap();
    assert!(
        divs.is_empty(),
        "expected nested pruning to remove tiny payment: {divs:?}"
    );
    Ok(())
}

#[test]
fn cash_polish_recovers_the_jump_without_shrinkage() -> Result<()> {
    let times = [0.1, 0.3, 0.5, 0.8];
    let input = chain_at_rate(&times, 0., &[(0.2, 4.)], 0.05);
    let config = FitConfig::default();
    let pipeline = Pipeline::new(&config);
    let cfg = pipeline.american_config();
    let listed = input.prepare()?;
    let screened =
        ParitySolver::new(&cfg.carry_config()).screen_american(&listed, cfg.quote_selection)?;
    let chain = &screened.working;
    let bounds = times.map(|t| cfg.discount_bounds(chain.spec, t, false));
    let seed = spot_seed(
        chain,
        pipeline.american_seed(&screened),
        &cfg,
        &bounds,
        CashPolicy::Joint,
    )?;
    let selection = [ResolvedQuoteSelection::All; 4];
    let driver = Driver::new(chain, &cfg, &selection, &seed, &bounds, None)?;
    let mut cuts = vec![];
    let mut spent = 0;
    let mode = seed.select();
    let selected = driver.stage(mode, Start::Pilot, false, &mut cuts, &mut spent)?;
    let before = cash_error(&selected.surface.published());
    let full = driver.polish(selected, &seed, false, &mut cuts, &mut spent)?;
    let after = cash_error(&full.surface.published());
    assert!(after < 0.05 && after < before, "{before} -> {after}");
    check_prices(&input, &full.surface.published())
}

#[test]
fn one_binding_payment_cannot_end_a_refit_of_two_payments() -> Result<()> {
    let input = chain_at_rate(&[0.25, 0.5, 0.75], 0., &[], 0.);
    let listed = input.prepare()?;
    let default_cfg = AmericanFitConfig::default();
    let screened = ParitySolver::new(&default_cfg.carry_config())
        .screen_american(&listed, default_cfg.quote_selection)?;
    let (chain, raw) = (&screened.working, &screened.carry);
    let floor = 100. * MIN_PUBLISHED_DIVIDEND_RATIO;
    let carry = |last| {
        trial_carry(
            raw,
            chain,
            100.,
            vec![100.; 3],
            vec![1.; 3],
            vec![0., floor, last],
        )
    };
    let above = carry(2. * floor)?;
    let bound = carry(floor)?;
    let events = [None, Some(0.2), Some(0.2)];
    assert!(!support_at_floor(&events, &above, &bound));
    assert!(!support_at_floor(&events, &bound, &above));
    assert!(support_at_floor(&events, &bound, &bound));
    assert!(!support_at_floor(&[None; 3], &bound, &bound));
    Ok(())
}

#[test]
fn debias_recertifies_after_removing_a_spurious_payment() -> Result<()> {
    let times = [0.25, 0.5, 0.75];
    let input = chain_at_rate(&times, 0., &[], 0.);
    let listed = input.prepare()?;
    let mut cfg = AmericanFitConfig::default();
    let screened =
        ParitySolver::new(&cfg.carry_config()).screen_american(&listed, cfg.quote_selection)?;
    let (chain, raw) = (&screened.working, &screened.carry);
    let bounds = times.map(|t| cfg.discount_bounds(chain.spec, t, false));
    let selection = [ResolvedQuoteSelection::All; 3];
    // Start debiasing with stale support on a flat book. Weak selection
    // can already discard the payment, so supply it explicitly.
    let seed = Seed {
        anchor: SpotAnchor::Anchored,
        base: trial_carry(
            raw,
            chain,
            100.,
            vec![100.; 3],
            vec![1.; 3],
            vec![0., 0.2, 0.],
        )?,
        plateau: false,
        plateau_expiries: vec![false; 3],
        allowed: vec![false, true, false],
        endogenous_allowed: vec![false, true, false],
        selection_noise: vec![0.; 3],
        continuous: false,
    };
    let run = |cfg: &AmericanFitConfig, recertify: bool| -> Result<_> {
        let driver = Driver::new(chain, cfg, &selection, &seed, &bounds, None)?;
        let mut cuts = vec![];
        let mut spent = 0;
        let selected = Accepted {
            surface: driver.pilot.clone(),
            cache: TerminalPrices::default(),
            status: SolverStatus::Solved,
            basis: 0.,
        };
        let events = selected.surface.carry().dividends().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].latest, times[1]);
        let fit = if recertify {
            driver.polish(selected, &seed, false, &mut cuts, &mut spent)?
        } else {
            // Control: stop on the original support before pruning.
            let support = [None, Some(events[0].present_value), None];
            let mode = DividendMode::Debias(&support);
            let warm = Start::Fixed(&selected);
            driver.stage(mode, warm, false, &mut cuts, &mut spent)?
        };
        let carry = fit.surface.carry();
        assert_eq!(carry.raw_dividend_pv_steps(), carry.dividend_pv_steps());
        Ok((fit.surface, spent))
    };
    let (constrained, pruned) = run(&cfg, false)?;
    let carry = constrained.carry();
    let [event] = carry.dividends().unwrap() else {
        panic!("fixed support lost its payment");
    };
    approx::assert_abs_diff_eq!(
        event.present_value,
        MIN_PUBLISHED_DIVIDEND_RATIO * carry.s0,
        epsilon = DIVIDEND_FLOOR_TOL * carry.s0
    );
    let (surface, passes) = run(&cfg, true)?;
    let events = surface.carry().dividends().unwrap();
    assert!(events.is_empty(), "{events:?}");
    // The reduced model needs two feasible trials of its own.
    assert!(passes >= pruned + 2);
    let audit = crate::audit_surface(&surface.published(), Some(&input), 1e-4, 0.)?;
    assert!(audit.passed, "{audit:?}");
    cfg.american.max_iterations = passes - 1;
    assert!(run(&cfg, true).is_err_and(|e| e.kind() == SolverFailure));
    Ok(())
}

#[test]
fn wide_spread_chain_converges_promptly_under_scaled_restart() -> Result<()> {
    // A 200-tick wide book forced onto scaled coordinates (restart = true)
    // must keep noise-scaled trust damping and converge well within 15 passes.
    let times = [0.1, 0.25, 0.45, 0.7, 1.0, 1.35];
    let mut input = chain_at_rate(&times, 0.01, &[], 0.04);
    input.spot_ref = None;
    for expiry in &mut input.expiries {
        for q in &mut expiry.quotes {
            if let (Some(b), Some(a)) = (q.bid, q.ask) {
                let mid = b.midpoint(a);
                q.bid = Some((mid - 1.).max(0.01));
                q.ask = Some(mid + 1.);
            }
        }
    }
    let listed = input.prepare()?;
    let config = FitConfig::default();
    let pipeline = Pipeline::new(&config);
    let cfg = pipeline.american_config();
    let screened =
        ParitySolver::new(&cfg.carry_config()).screen_american(&listed, cfg.quote_selection)?;
    let chain = &screened.working;
    let bounds = times.map(|t| cfg.discount_bounds(chain.spec, t, false));
    let seed = spot_seed(
        chain,
        pipeline.american_seed(&screened),
        &cfg,
        &bounds,
        CashPolicy::Joint,
    )?;
    let selection = [ResolvedQuoteSelection::All; 6];
    let driver = Driver::new(chain, &cfg, &selection, &seed, &bounds, None)?;
    let mut cuts = vec![];
    let mut spent = 0;
    let mode = seed.select();
    let fit = driver.stage(mode, Start::Pilot, true, &mut cuts, &mut spent)?;
    assert!(
        spent <= 15,
        "scaled restart on 200-tick wide chain took {spent} iterations"
    );
    let audit = crate::audit_surface(&fit.surface.published(), Some(&input), 1e-4, 0.)?;
    assert!(audit.passed, "{audit:?}");
    Ok(())
}

#[test]
fn warm_probe_path_never_crashes_with_invalid_input_on_steep_wings() -> Result<()> {
    // Exercise the >1200-row warm-probe path on a steep short-vol multi-expiry
    // book and ensure any unpriceable warm candidate falls back cleanly.
    let times = [0.05, 0.1, 0.2, 0.35, 0.55, 0.8, 1.1];
    let expiries = times
        .iter()
        .map(|&t| {
            let d = (-0.04_f64 * t).exp();
            let f = 100. / d;
            let mut quotes = Vec::new();
            for i in 0..95 {
                let k = 60. + f64::from(i);
                for kind in [OptionKind::Call, OptionKind::Put] {
                    let v = black_price(kind, f, k, t, 0.12, d);
                    let quote = if kind == OptionKind::Call {
                        crate::Quote::call
                    } else {
                        crate::Quote::put
                    };
                    quotes.push(if v > 0.01 {
                        quote(k, v - 0.005, v + 0.005)
                    } else {
                        crate::Quote::ask_only(kind, k, v + 0.01)
                    });
                }
            }
            crate::ExpiryQuotes::new(t, quotes)
        })
        .collect::<Vec<_>>();
    let input = crate::OptionChain::new(
        crate::ContractSpec::linear_spot(crate::ExerciseStyle::American),
        0.01,
        expiries,
    );
    assert!(input.expiries.iter().map(|e| e.quotes.len()).sum::<usize>() > 1200);
    let fit = crate::unfold(&input)?;
    assert!(fit.audit.as_ref().unwrap().passed);
    Ok(())
}
