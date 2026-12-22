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

//! Joint American futures fit in listed premium units.
mod step;

use quotes::Pilot::Direct;

use super::*;
use crate::ErrorKind::SolverFailure;
use crate::carry::CarryConfig;
use crate::engine::FitConfig;

pub(super) struct Step<'a> {
    pub(super) current: &'a Surface,
    probe: &'a Probe<'a>,
    bounds: &'a [(f64, f64)],
    carry: &'a CarryConfig,
    damping: f64,
    scaled: bool,
    model: step::Variables<'a>,
}

struct Accepted {
    surface: Surface,
    status: SolverStatus,
    cache: TerminalPrices,
}

// A nonincreasing curve must satisfy every earlier upper and later lower bound.
fn propagate_bounds(bounds: &mut [(f64, f64)]) {
    for i in 1..bounds.len() {
        bounds[i].1 = bounds[i].1.min(bounds[i - 1].1);
    }
    for i in (1..bounds.len()).rev() {
        bounds[i - 1].0 = bounds[i - 1].0.max(bounds[i].0);
    }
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
    let mut bounds = Vec::with_capacity(chain.expiries.len());
    for e in &chain.expiries {
        let published = e.public_forward.is_some();
        bounds.push(cfg.carry.discount_bounds(chain.spec, e.maturity, published));
    }
    if !cfg.carry.allow_negative_rates {
        propagate_bounds(&mut bounds);
    }
    if chain.calendar.groups().len() == 1 {
        let probe = Probe::fit(chain, raw, Direct, &cfg.spline, selection)?;
        return block(probe, cfg, bounds, anchor, cuts, make);
    }
    // Separate optimization and stopping decisions. Preserve the original
    // calendar when returning the assembled curves to the global audit.
    let (mut f, mut d) = (raw.f.clone(), raw.d.clone());
    let mut slices = vec![None; f.len()];
    let (mut status, mut passes) = (SolverStatus::Solved, 0);
    for g in chain.calendar.groups() {
        let indices = g.expiries();
        let local = chain.delivery_block(indices);
        let initial = crate::carry::estimate_carry(&local, None, &cfg.carry)?;
        let select = indices.iter().map(|&i| selection[i]).collect::<Vec<_>>();
        let (steps, tol) = (cfg.american.min_tree_steps, cfg.spline.solver_tol);
        let build = |s, c| Surface::new(s, c, local.spec, select.clone(), steps, tol);
        let limits = indices.iter().map(|&j| bounds[j]).collect();
        let probe = Probe::fit(&local, &initial, Direct, &cfg.spline, &select)?;
        let (result, st, _, n) = block(probe, cfg, limits, anchor, &mut vec![], build)?;
        passes = passes.max(n);
        if st == SolverStatus::AlmostSolved {
            status = st;
        }
        for (i, &j) in indices.iter().enumerate() {
            f[j] = result.carry().f[i];
            d[j] = result.carry().d[i];
            bounds[j] = (d[j], d[j]);
        }
        if !cfg.carry.allow_negative_rates {
            propagate_bounds(&mut bounds);
        }
        let sol = result.into_solution();
        for (i, curve) in sol.curves.into_iter().enumerate() {
            slices[indices[i]] = Some((curve, sol.widths[i], sol.quoted_strike_ranges[i]));
        }
    }
    let mut out = SplineSolution::default();
    for slice in slices {
        let (curve, width, range) = slice.expect("every expiry belongs to a delivery");
        out.curves.push(curve);
        out.widths.push(width);
        out.quoted_strike_ranges.push(range);
    }
    let carry = raw.trial(chain, raw.s0, f, d, vec![])?;
    Ok((make(out, carry), status, TerminalPrices::default(), passes))
}

fn pin_discounts(
    bounds: &mut [(f64, f64)],
    fixed: impl Iterator<Item = (usize, f64)>,
    monotone: bool,
) {
    for (j, initial) in fixed {
        // Earlier deliveries may force a move to the nearest feasible endpoint.
        let (lo, hi) = bounds[j];
        let d = initial.clamp(lo, hi);
        bounds[j] = (d, d);
    }
    if monotone {
        propagate_bounds(bounds);
    }
}

fn block(
    probe: Probe<'_>,
    cfg: &FitConfig,
    mut bounds: Vec<(f64, f64)>,
    anchor: Option<&Surface>,
    cuts: &mut Vec<CalendarCut>,
    make: impl Fn(SplineSolution, CarryCurve) -> Surface,
) -> Result<(Surface, SolverStatus, TerminalPrices, usize)> {
    let chain = probe.chain;
    let fixed = chain.expiries.iter().enumerate().filter_map(|(j, e)| {
        (e.public_forward.is_some() && chain.pairs[j].is_empty()).then_some((j, probe.carry.d[j]))
    });
    pin_discounts(&mut bounds, fixed, !cfg.carry.allow_negative_rates);
    let pilot = make(probe.solution(), probe.carry.clone());
    let tol = cfg.american.tolerance_ticks;
    let n = probe.chain.rows.len() as f64;
    let budget = cfg.american.max_iterations;
    let saved = cuts.len();
    let mut spent = 0;
    let attempt = |restart, cuts: &mut Vec<CalendarCut>, spent: &mut usize| -> Result<Accepted> {
        let mut accepted: Option<Accepted> = None;
        let (mut damping, mut floor) = (if restart { 0.001 } else { 0.00001 }, 1e-7_f64);
        let (mut scaled, mut uphill) = (restart, false);
        let (mut checked, mut rejected) = (0, 0);
        let limit = budget - *spent;
        for pass in 1..=limit {
            if !restart && scaled && damping > 1. / f64::EPSILON.sqrt() {
                break;
            }
            *spent += 1;
            let current = accepted.as_ref().map_or(&pilot, |a| &a.surface);
            let mut step = Step {
                current,
                probe: &probe,
                bounds: &bounds,
                carry: &cfg.carry,
                damping,
                scaled,
                model: Default::default(),
            };
            let proposal = probe.program(anchor, None, cuts, &make, Some(&mut step));
            let (surface, status, mut cache) = match proposal {
                Err(e) if e.kind() == SolverFailure && pass < limit && damping < 1. => {
                    damping = (damping * 30.).max(0.001);
                    continue;
                }
                result => result?,
            };
            let (change, res) = step.verify(&surface, &mut cache)?;
            let (predicted, gradient) = (step.model.predicted, step.model.gradient);
            let metrics = [change, res, predicted, gradient];
            if !metrics.into_iter().all(f64::is_finite) {
                bail!(UnfoldError::solver_failure("nonfinite American trial"));
            }
            scaled |= uphill && predicted > 0.;
            uphill = predicted > 0.;
            // Only the first certified step may trade merit for calendar feasibility.
            if accepted.is_none() || change <= 0. {
                accepted = Some(Accepted {
                    surface,
                    status,
                    cache,
                });
                damping = (damping * 0.4).max(floor);
            } else {
                // Avoid reopening a repeatedly rejected trust region.
                rejected += 1;
                if rejected >= 2 {
                    floor = floor.max(damping * 2.);
                }
                damping = (damping * 30.).max(0.001);
            }
            checked += 1;
            let stationary = predicted.abs() <= 0.5 * tol.powi(2) * n;
            if checked >= 2 && res < tol && stationary && gradient < tol * n.sqrt() {
                return Ok(accepted.unwrap());
            }
        }
        bail!(UnfoldError::solver_failure("American SQP did not converge"))
    };
    // Discard cuts from a failed start but charge its solves to the same budget.
    let result = match attempt(false, cuts, &mut spent) {
        Err(e) if e.kind() == SolverFailure && budget - spent >= 2 => {
            cuts.truncate(saved);
            attempt(true, cuts, &mut spent)?
        }
        other => other?,
    };
    Ok((result.surface, result.status, result.cache, spent))
}
