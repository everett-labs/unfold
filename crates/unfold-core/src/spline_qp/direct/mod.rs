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

//! Joint local model in listed premium units. Freeze the grid and the
//! local weights, never the exercise premium. Each trial is a full surface.

mod model;
mod seed;
mod step;
mod support;
mod variables;

use model::*;
use quotes::PendingLoss;
use seed::seed;
pub(super) use support::contrast;
pub(crate) use support::supported_book;
use support::*;
use variables::Variables;

use super::*;
use crate::american::TerminalTree;
use crate::american::TreeMarket;
use crate::carry::CarrySource;
use crate::engine::FitConfig;
use crate::statistics::median;

fn c(x: f64) -> Row {
    Row::constant(x)
}

fn huber(r: f64) -> f64 {
    if r.abs() < 1. {
        0.5 * r * r
    } else {
        r.abs() - 0.5
    }
}

type Regularizer = Box<dyn Fn(&[f64]) -> f64 + Sync>;

pub(super) struct Step<'a> {
    polish: bool,
    bridge_active: bool,
    pub(super) refresh_calendar: bool,
    pub(super) predict: bool,
    pub(super) exhausted: bool,
    pub(super) widespread: bool,
    pub(super) current: &'a Surface,
    chain: &'a PreparedChain<'a>,
    base: &'a CarryCurve,
    cfg: &'a FitConfig,
    vars: Variables,
    quotes: Vec<Vec<QuoteModel>>,
    reg: Option<Regularizer>,
    change: f64,
    predicted: f64,
    gradient: f64,
    smile_steps: Vec<Row>,
    moves: Vec<Vec<Row>>,
    contrast: &'a [Vec<f64>],
    plateau: bool,
    damping: f64,
    scaled: bool,
}

pub(crate) fn fit(
    chain: &PreparedChain<'_>,
    raw: &CarryCurve,
    cfg: &FitConfig,
    selection: &[ResolvedQuoteSelection],
    anchor: Option<&Surface>,
    cuts: &mut Vec<CalendarCut>,
    make: impl Fn(SplineSolution, CarryCurve) -> Surface,
) -> Result<(Surface, SolverStatus, TerminalPrices, usize)> {
    if chain.calendar.groups().len() == 1 {
        return block(chain, raw, cfg, selection, anchor, cuts, make);
    }
    // Separate optimization and stopping decisions. Preserve the original
    // calendar when returning the assembled curves to the global audit.
    let mut f = raw.f.clone();
    let mut d = raw.d.clone();
    let mut slices = vec![None; f.len()];
    let mut status = SolverStatus::Solved;
    let mut passes = 0;
    for g in chain.calendar.groups() {
        let indices = g.expiries();
        let local = chain.delivery_block(indices);
        let initial = crate::carry::estimate_carry(&local, None, &cfg.carry)?;
        let select = indices.iter().map(|&i| selection[i]).collect::<Vec<_>>();
        let build = |s, c| {
            Surface::new(
                s,
                c,
                local.spec,
                select.clone(),
                cfg.american.min_tree_steps,
                cfg.spline.solver_tol,
            )
        };
        let (result, st, _, n) = block(&local, &initial, cfg, &select, anchor, &mut vec![], build)?;
        passes = passes.max(n);
        if matches!(st, SolverStatus::AlmostSolved) {
            status = st
        }
        for (i, &j) in indices.iter().enumerate() {
            f[j] = result.carry().f[i];
            d[j] = result.carry().d[i];
        }
        let sol = result.into_solution();
        for (i, curve) in sol.curves.into_iter().enumerate() {
            slices[indices[i]] = Some((curve, sol.widths[i], sol.quoted_strike_ranges[i]));
        }
    }
    let mut out = SplineSolution {
        curves: vec![],
        widths: vec![],
        quoted_strike_ranges: vec![],
    };
    for (curve, width, range) in slices.into_iter().flatten() {
        out.curves.push(curve);
        out.widths.push(width);
        out.quoted_strike_ranges.push(range);
    }
    Ok((
        make(out, raw.trial(chain, raw.s0, f, d, vec![])?),
        status,
        TerminalPrices::default(),
        passes,
    ))
}

fn block(
    chain: &PreparedChain<'_>,
    raw: &CarryCurve,
    cfg: &FitConfig,
    selection: &[ResolvedQuoteSelection],
    anchor: Option<&Surface>,
    cuts: &mut Vec<CalendarCut>,
    make: impl Fn(SplineSolution, CarryCurve) -> Surface,
) -> Result<(Surface, SolverStatus, TerminalPrices, usize)> {
    let input = Block {
        chain,
        raw,
        cfg,
        selection,
        anchor,
        make,
    };
    let mut spent = 0;
    let saved = cuts.len();
    let first = attempt(&input, cuts, Start::Crossing, Objective::Book, &mut spent);
    // If a constrained local model becomes ill-conditioned, use the
    // remaining budget for a second start with the other seed and
    // curvature scaling. Retain the same convergence tolerances.
    if first
        .as_ref()
        .is_err_and(|e| e.kind() == crate::ErrorKind::SolverFailure)
        && spent > 0
        && cfg.american.max_iterations - spent >= 2
    {
        cuts.truncate(saved);
        return attempt(&input, cuts, Start::Restart, Objective::Book, &mut spent);
    }
    first
}

struct Block<'a, F> {
    chain: &'a PreparedChain<'a>,
    raw: &'a CarryCurve,
    cfg: &'a FitConfig,
    selection: &'a [ResolvedQuoteSelection],
    anchor: Option<&'a Surface>,
    make: F,
}

#[derive(Clone, Copy, PartialEq)]
enum Start {
    Crossing,
    Restart,
}

enum Objective {
    Book,
    Bridge,
}

struct Accepted {
    surface: Surface,
    status: SolverStatus,
    prices: TerminalPrices,
}

fn attempt(
    input: &Block<'_, impl Fn(SplineSolution, CarryCurve) -> Surface>,
    cuts: &mut Vec<CalendarCut>,
    start: Start,
    objective: Objective,
    spent: &mut usize,
) -> Result<(Surface, SolverStatus, TerminalPrices, usize)> {
    let Block {
        chain,
        raw,
        cfg,
        selection,
        anchor,
        ref make,
    } = *input;
    let restart = start == Start::Restart;
    let bridge_active = matches!(objective, Objective::Bridge);
    let mut base = seed(chain, raw, cfg)?;
    if restart && !cfg.carry.allow_negative_rates {
        // Revert to the independent market discount seed on restart.
        let mut f = base.f.clone();
        if base.dividends.is_some() {
            for (j, v) in f.iter_mut().enumerate() {
                *v = v.min(CarryCurve::caps(base.times[j]).0 * base.s0 / raw.d[j]);
            }
        }
        base = base.trial(
            chain,
            base.s0,
            f,
            raw.d.clone(),
            base.dividend_pv_steps().unwrap_or_default().to_vec(),
        )?;
    }
    let probe = Probe::fit(chain, &base, quotes::Pilot::Direct, &cfg.spline, selection)?;
    let mut pilot = make(probe.solution(), base.clone());
    let plateau = base.dividends.is_some() && !CarryCurve::plateaus(chain, &cfg.carry)?.is_empty();
    let mut damping = if restart { 0.001_f64 } else { 0.00001_f64 };
    let mut accepted: Option<Accepted> = None;
    // Repeated rejection can form a cycle if every successful step
    // immediately reopens the same radius. Remember a minimum damping
    // after the second rejection. Tighten it on stalled price moves
    // only when the gradient test already permits convergence.
    let mut scaled = restart;
    let mut previous_uphill = false;
    let mut floor = 0_f64;
    let mut rejected = 0;
    let mut best = f64::INFINITY;
    let mut checked = 0;
    let evidence = (0..chain.expiries.len())
        .map(|j| contrast(chain, j))
        .collect::<Vec<_>>();
    let original_cuts = cuts.len();
    let mut previous_move = f64::INFINITY;
    // A failed factorization or an unpriceable proposal is evidence
    // against reusing the predictor on this trajectory. Use the standard
    // QP from then on, including on an alternate start.
    // After structural bid rejection a censored, one-sided observation
    // can change the payment active set. Keep the standard solve for
    // the entire block in that case.
    let mut predict = !restart
        && !chain.calendar.pairs().is_empty()
        && !chain.rows.iter().any(|r| r.rejected_bid);
    let mut refresh_calendar = false;
    let mut polish = false;
    let mut post_base = None;
    let mut warm = false;
    let limit = cfg.american.max_iterations - *spent;
    for pass in 1..=limit {
        if !restart && scaled && damping > 1. / f64::EPSILON.sqrt() {
            break;
        }
        *spent += 1;
        let mut step = Step {
            predict,
            polish,
            bridge_active,
            refresh_calendar: accepted.is_none() || refresh_calendar,
            exhausted: false,
            widespread: false,
            current: accepted.as_ref().map_or(&pilot, |a| &a.surface),
            chain,
            base: post_base.as_ref().unwrap_or(&base),
            cfg,
            vars: Variables::default(),
            quotes: vec![],
            reg: None,
            change: 0.,
            predicted: 0.,
            gradient: 0.,
            smile_steps: vec![],
            moves: vec![],
            contrast: &evidence,
            plateau,
            damping,
            scaled,
        };

        // Reserve at least two certified steps. Warm probes never
        // participate in the stopping check or populate the audit cache.
        if accepted.is_none()
            && pass <= 2
            && limit >= 4
            && chain.rows.len() > 1200
            && !chain.calendar.pairs().is_empty()
        {
            if let Ok((s, c)) = step.warm(&probe) {
                // When the uncertified probe changes payment support,
                // use the standard formulation throughout selection.
                // Exercise updates can amplify tiny differences in the
                // first feasible step into a different cash schedule.
                let tick = chain.min_tick();
                if let Some((seed, trial)) = base.dividend_pv_steps().zip(c.dividend_pv_steps()) {
                    predict &= !seed
                        .iter()
                        .zip(trial)
                        .any(|(&a, &b)| (a > tick) != (b > tick));
                }
                warm = true;
                pilot = make(s, c);
                continue;
            }
            step.quotes.clear();
        }
        let saved_cuts = cuts.len();
        let (trial, status, mut cache) =
            match probe.program(anchor, None, cuts, make, Some(&mut step)) {
                Ok(proposal) => proposal,
                // Cheap warm probes need not be calendar feasible. If the
                // initial certification fails across many strikes discard
                // that tangent once. Local failures retain the warm state
                // and shrink the step instead. Both use the same budget.
                Err(_)
                    if pass < limit
                        && step.exhausted
                        && step.widespread
                        && warm
                        && accepted.is_none() =>
                {
                    predict = false;
                    warm = false;
                    cuts.truncate(original_cuts);
                    pilot = make(probe.solution(), base.clone());
                    continue;
                }
                Err(err)
                    if err.kind() == crate::ErrorKind::SolverFailure
                        && pass < limit
                        && damping < 1. =>
                {
                    predict = false;
                    refresh_calendar |= step.exhausted;
                    damping = (damping * 30.).max(0.001);
                    continue;
                }
                Err(err) => return Err(err),
            };
        refresh_calendar = false;
        let verification = step.verify(&trial, &cache);
        if verification.is_err() && predict && pass < limit {
            cuts.truncate(saved_cuts);
            predict = false;
            continue;
        }
        predict = step.predict;
        let (change, res, prices) = verification?;
        let predicted = step.predicted;
        let gradient = step.gradient;
        let unsupported = !bridge_active
            && step.quotes.iter().flatten().any(|m| {
                m.censored
                    && m.bridge
                        .is_some_and(|(mid, sigma)| (m.value - mid).abs() > sigma)
            });
        drop(step);
        // Repeated uphill model predictions can occur when the fixed-strike
        // calendar adds a restoring cut after the first solve. Increasing
        // a scalar damping alone can then stall against a high-weight
        // interval. Precondition the next QP with its quote curvature.
        if previous_uphill && predicted > 0. {
            scaled = true;
        }
        previous_uphill = predicted > 0.;
        // The independent pilot need not satisfy the calendar. First restore
        // feasibility, then compare true tree merit with frozen IRLS weights.
        if !change.is_finite() || !res.is_finite() {
            bail!(UnfoldError::solver_failure("nonfinite American trial"))
        }
        if accepted.is_none() || change <= 0. {
            // Changing robust weights can cause accepted local minima
            // to alternate despite a decreasing frozen-weight objective.
            // Raise the trust floor on a near-converged reversal.
            if rejected == 0
                && damping <= 1e-6
                && previous_move < 10. * cfg.american.tolerance_ticks
                && res > 2. * previous_move
            {
                floor = floor.max(damping * 2.).max(0.0001);
            }
            previous_move = res;
            cache.merge(prices);
            accepted = Some(Accepted {
                surface: trial,
                status,
                prices: cache,
            });
            if rejected >= 2 {
                if res > best * 0.9
                    && gradient < cfg.american.tolerance_ticks * (chain.rows.len() as f64).sqrt()
                {
                    floor = floor.max(damping * 2.);
                }
                best = best.min(res);
                // Expand more cautiously if less than a quarter of
                // the predicted decrease survived exact repricing.
                if predicted >= 0. || change > 0.25 * predicted {
                    damping *= 2.;
                }
            }
            damping = (damping * 0.4).max(1e-7).max(floor);
        } else {
            rejected += 1;
            if rejected >= 2 {
                floor = floor.max(damping * 2.);
            }
            damping = (damping * 30.).max(0.001);
        }
        checked += 1;
        // Two tests on the undamped local objective. A tiny rejected
        // step alone cannot certify the previous accepted iterate.
        // The second test limits the RMS stationarity defect induced by
        // damping in the trust metric, conditional on the QP KKT solve.
        let tol = cfg.american.tolerance_ticks;
        let stationary = predicted.abs() <= 0.5 * tol.powi(2) * chain.rows.len() as f64;
        if checked >= 2
            && res < tol
            && stationary
            && gradient < tol * (chain.rows.len() as f64).sqrt()
        {
            // First let the actual book identify the smile. Only
            // regularize an unsupported gap outside its interpolated
            // uncertainty. Re-solve and certify the new objective too.
            if unsupported && pass + 2 <= limit {
                // The objective changed. Rebuild from the same independent
                // pilot so stale IRLS weights and cuts from the first fit
                // cannot bias the new stationary point. The shared budget
                // includes both solves. This can activate at most once.
                cuts.truncate(original_cuts);
                return attempt(input, cuts, start, Objective::Bridge, spent);
            }
            let current = &accepted.as_ref().unwrap().surface;
            if !polish
                && !plateau
                && !cfg.carry.allow_negative_rates
                && pass + 3 <= limit
                && current.carry().dividend_pv_steps().is_some_and(|h| {
                    h.iter().enumerate().any(|(j, &v)| {
                        j > 0 && v > chain.min_tick() && supported_term(chain, &base)
                    })
                })
            {
                // Recheck consecutive candidates against the jointly fitted
                // forward slope. Early exercise can smear a single jump
                // across adjacent raw crossings. Keep only supported steps.
                let at = current.carry();
                let mut slopes =
                    at.f.windows(2)
                        .zip(at.times.windows(2))
                        .map(|(f, t)| (f[1] / f[0]).ln() / (t[1] - t[0]))
                        .collect::<Vec<_>>();
                let drift = median(&mut slopes);
                let mut h = at.dividend_pv_steps().unwrap().to_vec();
                for (j, payment) in h.iter_mut().enumerate().skip(1) {
                    let jump = at.d[j]
                        * (at.f[j - 1] * ((at.times[j] - at.times[j - 1]) * drift).exp() - at.f[j]);
                    if *payment > 0. && jump < 0.5 * *payment {
                        *payment = 0.;
                    }
                }
                if h != base.dividend_pv_steps().unwrap() {
                    post_base =
                        Some(base.trial(chain, base.s0, base.f.clone(), base.d.clone(), h)?);
                }
                // Rebuild every joint direction at the selected fit and
                // require fresh exact-price merit and stationarity checks.
                // Debias the selected schedule using the standard KKT solve.
                predict = false;
                polish = true;
                damping = 1e-5;
                floor = 0.;
                rejected = 0;
                checked = 0;
                previous_move = f64::INFINITY;
                best = f64::INFINITY;
                previous_uphill = false;
                refresh_calendar = true;
                continue;
            }
            let Accepted {
                surface,
                status,
                prices,
            } = accepted.unwrap();
            return Ok((surface, status, prices, *spent));
        }
    }
    bail!(UnfoldError::solver_failure(
        "American joint trust region did not converge"
    ))
}
