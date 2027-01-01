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

//! Distribution probe, joint active-set QP program, and fixed-strike calendar checks.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashSet;
use std::collections::btree_map::Entry;

use exn::bail;

use crate::calibrate::SplineConfig;
use crate::calibrate::american::Step;
use crate::calibrate::basis::Basis;
use crate::calibrate::basis::WingGuide;
use crate::calibrate::calendar::Refinement;
use crate::calibrate::candidate::Candidate;
use crate::calibrate::config::GAP;
use crate::calibrate::config::LOGNORMAL;
use crate::calibrate::grid::DeliveryGrid;
use crate::calibrate::grid::coarse_body;
use crate::calibrate::qp::PredictorPolicy;
use crate::calibrate::qp::Qp;
use crate::calibrate::qp::Row;
use crate::calibrate::quotes::EuropeanCall;
use crate::calibrate::quotes::ExpiryObservations;
use crate::calibrate::quotes::GUARD;
use crate::calibrate::quotes::Smoothing;
use crate::calibrate::quotes::SparseSmoothing;
use crate::calibrate::quotes::expand_outside;
use crate::calibrate::quotes::observations;
use crate::calibrate::quotes::weights;
use crate::contract::OptionKind;
use crate::contract::QuoteSelection;
use crate::contract::ResolvedQuoteSelection;
use crate::ir::carry::Carry;
use crate::ir::chain::PreparedChain;
use crate::ir::chain::delivery::DeliveryGroupId;
use crate::ir::chain::delivery::DeliveryPair;
use crate::ir::spline::CallSpline;
use crate::ir::spline::ExpirySpline;
use crate::ir::spline::SplineSolution;
use crate::ir::surface::SurfaceRef;
use crate::pricing::american::TerminalPrices;
use crate::pricing::black::implied_s_from_time_value;
use crate::pricing::black::normalized_call_from_w;
use crate::pricing::black::normalized_vega_sigma;
use crate::pricing::calendar::CalendarPrice;
use crate::pricing::calendar::CalendarPricers;
use crate::pricing::calendar::violations;
use crate::pricing::clock::Anchor;
use crate::pricing::shape::SplineMeasurement;
use crate::support::error::Result;
use crate::support::error::ResultContextExt;
use crate::support::error::SolverStatus;
use crate::support::error::UnfoldError;
use crate::support::parallel::ScheduleOrder;
use crate::support::parallel::available_workers;
use crate::support::parallel::map_indices;
use crate::support::parallel::try_map_indices;

/// Expiries are independent until the joint solve. Schedule longer
/// maturities first and restore input order, including the first error.
pub(super) fn map_expiries<T: Send>(
    chain: &PreparedChain<'_>,
    f: impl Fn(usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let n = chain.expiries.len();
    try_map_indices(n, worker_count(chain, n), ScheduleOrder::Reverse, f)
}

pub(super) fn spline_solution(
    curves: Vec<CallSpline>,
    observations: &[ExpiryObservations],
) -> SplineSolution {
    debug_assert_eq!(curves.len(), observations.len());
    let slices = curves
        .into_iter()
        .zip(observations)
        .map(|(curve, expiry)| ExpirySpline {
            curve,
            width: expiry.width,
            quoted_strike_range: expiry.quoted_strike_range,
        })
        .collect();
    SplineSolution { slices }
}

pub(super) struct CalendarCut {
    pub(super) pair: DeliveryPair,
    pub(super) x: f64,
}

pub(super) struct Inversion {
    pub(super) pair: DeliveryPair,
    pub(super) kind: OptionKind,
    pub(super) strike: f64,
    pub(super) near: CalendarPrice,
    pub(super) far: CalendarPrice,
}

pub(super) struct CalendarCheck<'a> {
    pub(super) tolerance: f64,
    pub(super) pricers: Vec<CalendarPricers<'a>>,
    pub(super) violations: Vec<Inversion>,
    pub(super) cache: TerminalPrices,
}

pub(crate) struct Probe<'a> {
    calendar_batches: Vec<Vec<ListedComparison>>,
    prepared: Vec<PilotShape>,
    pilot_cuts: Vec<CalendarCut>,
    pub(super) chain: &'a PreparedChain<'a>,
    pub(super) carry: &'a Carry,
    pub(super) ticks: Vec<f64>,
    pub(super) cfg: &'a SplineConfig,
    pub(super) observations: Vec<ExpiryObservations>,
    curves: Vec<CallSpline>,
}

impl<'a> Probe<'a> {
    pub(crate) fn fit(
        chain: &'a PreparedChain<'a>,
        carry: &'a Carry,
        pilot: QuoteSelection,
        cfg: &'a SplineConfig,
        selection: &[ResolvedQuoteSelection],
    ) -> Result<Self> {
        let obs = observations(chain, carry, pilot, selection, cfg)?;
        // Validate every grid before probing, so a solver failure cannot
        // mask invalid intervals in a later delivery.
        let ticks = obs
            .iter()
            .map(|expiry| expiry.rows.iter().fold(f64::INFINITY, |t, q| t.min(q.tick)))
            .collect::<Vec<_>>();
        let mut grids = vec![None; obs.len()];
        for delivery in chain.calendar.groups() {
            for member in DeliveryGrid::build(chain, delivery.slice(&obs), &ticks, cfg, carry)? {
                let (index, grid, tick) = member?;
                grids[index] = Some((grid, tick));
            }
        }
        let fitted = map_expiries(chain, |j| {
            let Some((grid, tick)) = grids[j].as_ref() else {
                bail!(UnfoldError::solver_failure("missing delivery grid"));
            };
            let mut qp = Qp::default();
            let basis = Basis::new(&mut qp, grid.knots.clone(), grid.power, grid.rate);
            basis.regularize(&mut qp, &obs[j].local, 1., LOGNORMAL);
            let mut loss = vec![];
            for o in &obs[j].rows {
                let noise = o.probe_noise();
                let price = basis.call(o.x) * (carry.premium_scale(j) / noise);
                if let Some(b) = o.bid {
                    loss.push((Row::constant(b.value() / noise) - price.clone(), 1.));
                }
                if let Some(a) = o.ask {
                    loss.push((price.clone() - Row::constant(a.value() / noise), 1.));
                }
                if let Some((m, strength)) = o.midpoint {
                    let r = price - Row::constant(m.value() / noise);
                    loss.push((r.clone(), strength * 0.5));
                    loss.push((r * -1., strength * 0.5));
                }
            }
            let input_index = chain.expiries[j].input_index;
            // Without quote loss there are no Huber multipliers to eliminate.
            // Keep the shape constraints in the KKT system. Forming normal
            // equations from density differences alone loses the nearly
            // affine price directions on very narrow unquoted expiries.
            let solution = if loss.is_empty() {
                qp.solve(cfg.solver_tol).map(|(x, _)| x)
            } else {
                qp.probe(loss)
            };
            let x = solution
                .at_expiries([input_index])
                .with_context(|| format!("distribution probe failed at expiry {input_index}"))?;
            Ok((basis.solve(&x), *tick))
        })?;
        let (curves, ticks): (Vec<_>, Vec<_>) = fitted.into_iter().unzip();
        let prepared = obs
            .iter()
            .zip(&curves)
            .enumerate()
            .map(|(j, (expiry, pilot))| {
                // One-sided bounds do not establish smile support. Tenor coupling
                // uses both wings and the forward, density decay only the contiguous core.
                let strikes = expiry.smile_strikes();
                let core = expiry.smile_core(&strikes);
                let quoted = expiry
                    .rows
                    .iter()
                    .filter(|o| o.has_spread())
                    .map(|o| o.x.ln())
                    .fold((0_f64, 0_f64), |(lo, hi), x| (lo.min(x), hi.max(x)));
                let (quote_weights, smoothing) = weights(
                    &expiry.rows,
                    pilot,
                    carry.premium_scale(j),
                    expiry.width,
                    cfg.density_smooth * expiry.noise_multiplier,
                    SparseSmoothing::for_expiry(cfg, carry, j),
                );
                let wing_widths = (cfg.density_smooth > 0.).then(|| {
                    let w = expiry.width;
                    let xl = core.0.min(-1.5 * w * w).min(-w).exp();
                    let xr = core.1.max(w).exp();
                    let pl = (pilot.call(xl) - (1. - xl)).max(0.);
                    let cr = pilot.call(xr).max(0.);
                    let wl = implied_s_from_time_value(xl, pl);
                    let wr = implied_s_from_time_value(xr, cr);
                    let wl = if wl.is_finite() && wl > 0. {
                        wl.max(expiry.local.at(xl))
                    } else {
                        w
                    };
                    let wr = if wr.is_finite() && wr > 0. {
                        wr.max(expiry.local.right_at(xr))
                    } else {
                        w
                    };
                    let (p_tail, _) = pilot.tails();
                    // As the mesh saturates, the relative strike spacing
                    // controls the error of a linear density approximation.
                    // Its squared interpolation error is fourth order.
                    let count = strikes.len().max(1);
                    let coverage = ((pilot.breaks().len() - 1) as f64 / count as f64).min(1.);
                    WingGuide {
                        left: wl,
                        right: wr,
                        power: p_tail,
                        grade: coverage.powi(4),
                        coarse: coarse_body(w, &strikes),
                    }
                });
                PilotShape {
                    quoted,
                    core,
                    smoothing,
                    wings: wing_widths,
                    quote_weights,
                }
            })
            .collect();
        let mut pilot_cuts = Vec::new();
        for &pair in carry.calendar.pairs() {
            let (i, j) = (pair.earlier, pair.later);
            for (x, gap) in violations(&curves[i], &curves[j], GAP) {
                if !gap.is_finite() {
                    bail!(
                        UnfoldError::solver_failure("nonfinite pilot calendar extremum")
                            .with_expiry_indices([
                                chain.expiries[i].input_index,
                                chain.expiries[j].input_index
                            ])
                    );
                }
                pilot_cuts.push(CalendarCut { pair, x });
            }
        }
        let calendar_batches = if chain.spec.is_american() {
            let listed = chain
                .expiries
                .iter()
                .map(|expiry| {
                    chain.rows[expiry.rows.clone()]
                        .iter()
                        .map(|q| q.strike.to_bits())
                        .collect::<BTreeSet<_>>()
                })
                .collect::<Vec<_>>();
            // Spread adjacent strikes across batches but always price
            // one strike in the same batch across all delivery pairs.
            let pairs = carry.calendar.pairs();
            let mut jobs = BTreeMap::<_, Vec<_>>::new();
            for (pair_index, pair) in pairs.iter().enumerate() {
                for &strike_bits in listed[pair.earlier].intersection(&listed[pair.later]) {
                    jobs.entry(strike_bits).or_default().push(pair_index);
                }
            }
            let count = worker_count(chain, pairs.len()).min(jobs.len());
            let mut batches = vec![Vec::new(); count];
            for (rank, (strike_bits, indices)) in jobs.into_iter().enumerate() {
                batches[rank % count].extend(indices.into_iter().map(|pair_index| {
                    ListedComparison {
                        pair_index,
                        strike_bits,
                    }
                }));
            }
            for batch in &mut batches {
                batch.sort_unstable();
            }
            batches
        } else {
            Vec::new()
        };
        Ok(Self {
            calendar_batches,
            prepared,
            pilot_cuts,
            chain,
            carry,
            ticks,
            cfg,
            observations: obs,
            curves,
        })
    }

    pub(super) fn solution(&self) -> SplineSolution {
        spline_solution(self.curves.clone(), &self.observations)
    }

    pub(super) fn program(
        &self,
        anchor: Option<Anchor<'_>>,
        calendar_cuts: &mut Vec<CalendarCut>,
        surface: &impl Fn(SplineSolution, Carry) -> Candidate,
        mut step: Option<&mut Step<'_>>,
        standalone_smoothing: Option<Smoothing>,
    ) -> Result<(Candidate, SolverStatus, TerminalPrices)> {
        let probe = &self.curves;
        let obs = &self.observations;
        let carry = self.carry;
        let cfg = self.cfg;
        let targets = AnchorTarget::resolve(anchor, self.chain);
        let mut qp = Qp::default();
        let mut pending = vec![];
        let bases = probe
            .iter()
            .enumerate()
            .map(|(j, pilot)| {
                let tick = self.ticks[j] / carry.premium_scale(j);
                // The minimum put and call time values are at the two joins.
                // Leave roundoff room in tick coordinates so the American
                // repricer can invert even the outermost listed contracts.
                let margin = if self.chain.spec.is_american() {
                    f64::EPSILON.sqrt() * tick
                } else {
                    0.
                };
                let start = qp.num_vars();
                let center = step.as_ref().map_or(pilot, |s| s.current().curve(j));
                let basis = Basis::around(&mut qp, center, tick, margin);
                let shape = &self.prepared[j];
                let smoothing = standalone_smoothing
                    .filter(|_| j == 0)
                    .unwrap_or(shape.smoothing);
                basis.regularize(&mut qp, &obs[j].local, smoothing.curvature, LOGNORMAL);
                basis.density_smooth(
                    &mut qp,
                    &obs[j].local,
                    smoothing.slope,
                    shape.core,
                    shape.wings,
                );
                qp.tag_vars(start, self.input_index(j));
                if let Some(target) = targets[j] {
                    let weight = cfg.anchor_weight / pilot.breaks().len() as f64;
                    let variance = obs[j].width.powi(2);
                    let floor = 0.002 * normalized_vega_sigma(1., variance, carry.times[j]);
                    for &x in pilot.breaks() {
                        let scale = normalized_vega_sigma(x, variance, carry.times[j]).max(floor);
                        qp.penalty(
                            basis.call(x) - Row::constant(target.call(x)),
                            weight / scale.powi(2),
                        );
                    }
                }
                if step.is_some() {
                    return basis;
                }
                for (o, &weight) in obs[j].rows.iter().zip(&shape.quote_weights) {
                    o.loss(
                        &mut qp,
                        &mut pending,
                        basis.call(o.x) * carry.premium_scale(j),
                        EuropeanCall::from_normalized(
                            pilot.normalized_call(o.x),
                            carry.premium_scale(j),
                        ),
                        weight,
                    );
                }
                basis
            })
            .collect::<Vec<_>>();
        let pairs = carry.calendar.pairs();
        let calendar_scale = |i: usize| carry.premium_scale(i) / self.ticks[i];
        let compare = |qp: &mut Qp, pair: DeliveryPair, x| {
            let (i, j) = (pair.earlier, pair.later);
            let scale = calendar_scale(i);
            qp.le(bases[i].call(x) * scale, bases[j].call(x) * scale);
        };
        for &pair in pairs {
            let (i, j) = (pair.earlier, pair.later);
            // Compare time value *adjustments* at matching distances from
            // each forward. A flat smile at the reference has zero cost.
            let adjustment = |j: usize, z: f64| {
                let w = obs[j].width;
                let x = (z * w).exp();
                let reference = normalized_call_from_w(x, w * w);
                (bases[j].call(x) - Row::constant(reference)) * (1. / w)
            };
            let proximity = carry.times[i] / carry.times[j];
            for step in -4..=4 {
                let z = step as f64 / 2.;
                let a = adjustment(i, z);
                let b = adjustment(j, z);
                let gap = |j: usize| {
                    let (lo, hi) = self.prepared[j].quoted;
                    (lo / obs[j].width - z).max(z - hi / obs[j].width).max(0.)
                };
                // When neither expiry observes this part of the smile,
                // remove the common free displacement from the reference.
                let distance = gap(i).min(gap(j));
                let weight = 0.5 * cfg.tenor_smooth * proximity;
                let shared = if self.chain.spec.is_american() {
                    1. / (1. + distance.powi(2))
                } else {
                    1.
                };
                qp.penalty(a.clone() - b.clone(), weight * shared);
                if shared < 1. {
                    qp.penalty(a, weight * (1. - shared));
                    qp.penalty(b, weight * (1. - shared));
                }
            }
        }

        // Each normalized strike is valid on every grid. Rebuild its row
        // here, retaining first occurrence order across both sources.
        let guard = step.as_ref().map_or(GUARD, |s| s.loss_guard());
        let mut calendar = Refinement::new(step.as_ref().is_some_and(|s| s.refresh_calendar()));
        for cut in self.pilot_cuts.iter().chain(calendar_cuts.iter()) {
            if calendar.insert(cut) {
                compare(&mut qp, cut.pair, cut.x);
            }
        }
        if let Some(s) = step.as_mut() {
            s.build(&mut qp, &bases, &mut pending)?;
        }
        if cfg.max_cal_refinements == 0 {
            // No later active-set pass is available to expand these rows.
            for loss in pending.drain(..) {
                loss.expand(&mut qp);
            }
        }
        let mut discovered = Vec::new();
        let mut history = HashSet::new();
        let mut origin: Option<Vec<f64>> = None;
        for round in 0..=cfg.max_cal_refinements {
            let mut refreshed = false;
            let (solution, status, curves) = loop {
                if let Some(x) = &mut origin {
                    // Later cuts can introduce new quote slacks.
                    x.resize(qp.num_vars(), 0.);
                }
                let predictor = step
                    .as_deref()
                    .map_or(PredictorPolicy::StandardOnly, Step::predictor);
                let (solution, status, predictor) = qp
                    .solve_joint(cfg.solver_tol, origin.as_deref(), predictor)
                    .with_context(|| format!("joint distribution solve {round}"))?;
                let curves = bases.iter().map(|b| b.solve(&solution)).collect::<Vec<_>>();
                let invalid = curves
                    .iter()
                    .position(|c| !SplineMeasurement::valid_controls(c, cfg.solver_tol));
                if let Some(s) = step.as_mut() {
                    s.set_predictor(if invalid.is_some() {
                        PredictorPolicy::StandardOnly
                    } else {
                        predictor
                    });
                }
                let Some(j) = invalid else {
                    break (solution, status, curves);
                };
                // Small density residuals can accumulate across a wide wing.
                // Add the implied price bounds once. If the active set moves,
                // refresh their origin once at the newly binding controls.
                if origin.is_none() {
                    for basis in &bases {
                        basis.bound_controls(&mut qp);
                    }
                } else if refreshed {
                    bail!(
                        UnfoldError::solver_failure("unsafe spline premiums")
                            .with_expiry_indices([self.input_index(j)])
                    );
                } else {
                    refreshed = true;
                }
                origin = Some(solution);
            };
            let mut cont_cal = 0usize;
            let start = discovered.len();
            for &pair in pairs {
                let (i, j) = (pair.earlier, pair.later);
                let Some(separation) = calendar.separate(pair, &curves, round) else {
                    bail!(
                        UnfoldError::solver_failure("nonfinite calendar extremum")
                            .with_expiry_indices([self.input_index(i), self.input_index(j)])
                    );
                };
                cont_cal += separation.violations;
                if cfg.max_cal_refinements > 0 {
                    discovered.extend(separation.additions);
                }
            }
            let exp_cuts = expand_outside(&mut qp, &mut pending, &solution, cont_cal, guard);
            for cut in &discovered[start..] {
                compare(&mut qp, cut.pair, cut.x);
            }
            let cuts = exp_cuts + cont_cal;
            if cuts > 0 && cfg.max_cal_refinements > 0 {
                // An undamped linearized cut can throw the trial far outside
                // the local trust region. Bail early so the outer SQP loop
                // dampens instead of burning the remaining refinement rounds.
                if let Some(s) = step
                    .as_mut()
                    .filter(|s| s.damping() < 1. && round >= 2 && exp_cuts > 500 && cont_cal > 50)
                {
                    s.mark_cuts_exhausted();
                    s.mark_widespread_cuts();
                    bail!(UnfoldError::solver_failure(
                        "distribution step left local trust region"
                    ));
                }
                continue;
            }
            let next = match step.as_mut() {
                Some(s) => {
                    s.record_extrapolation(&qp, &solution, cfg.solver_tol);
                    s.decode(&solution)?
                }
                None => carry.clone(),
            };
            let candidate = surface(spline_solution(curves, obs), next);
            // Exercise depends on the final smile and ATM variance clock.
            // Reprice only after the quote and continuous-calendar cuts settle.
            let Some(active) = step.as_deref() else {
                return Ok((candidate, status, TerminalPrices::default()));
            };
            if !self.checks_fixed_strikes(&candidate) {
                return Ok((candidate, status, TerminalPrices::default()));
            }
            let iterate = (active, solution.as_slice());
            let (cuts, cache) =
                self.fixed_strike_cuts(&mut qp, &bases, &candidate, iterate, &mut history)?;
            if let Some(s) = step
                .as_mut()
                .filter(|_| cuts > 2 * self.chain.expiries.len())
            {
                s.mark_widespread_cuts();
            }
            if cuts == 0 {
                // Keep every observed peak. Extra samples only predict future
                // contacts when binding in the same tick units as the QP.
                // Carrying slack rows can perturb the next SQP direction.
                calendar_cuts.extend(calendar.seeds(discovered, |cut| {
                    let (i, j) = (cut.pair.earlier, cut.pair.later);
                    let gap = candidate.curve(i).call(cut.x) - candidate.curve(j).call(cut.x);
                    gap * calendar_scale(i) >= -cfg.solver_tol
                }));
                return Ok((candidate, status, cache));
            }
        }
        if let Some(s) = step {
            s.mark_cuts_exhausted();
        }
        bail!(UnfoldError::solver_failure(
            "distribution certification limit reached"
        ))
    }

    pub(super) fn checks_fixed_strikes(&self, candidate: &Candidate) -> bool {
        self.cfg.max_cal_refinements > 0 && !candidate.carry().calendar.pairs().is_empty()
    }

    // Verification owns all candidate trees. A speculative check cannot
    // add cuts, update repetition history or pollute another surface's cache.
    pub(super) fn check_calendar<'s>(
        &self,
        candidate: &'s Candidate,
        step: &Step<'_>,
    ) -> Result<CalendarCheck<'s>> {
        let carry = candidate.carry();
        // Match the audit, which covers every listed contract on both rights.
        let pairs = carry.calendar.pairs();
        let tolerance = step.calendar_tolerance(carry);
        let pricers = (0..candidate.n_expiries())
            .map(|j| {
                CalendarPricers::new(candidate.pricing(), j).at_expiries([self.input_index(j)])
            })
            .collect::<Result<Vec<_>>>()?;
        // The pair count already determined how much work can run in parallel.
        // Applying the threshold again to the batches would serialize large
        // calendars on machines with two or three workers.
        let n = self.calendar_batches.len();
        let checks = map_indices(n, n, ScheduleOrder::Reverse, |batch| {
            let mut cache = TerminalPrices::default();
            let mut issues = Vec::new();
            'listed: for &job in &self.calendar_batches[batch] {
                let pair = pairs[job.pair_index];
                let (i, j) = (pair.earlier, pair.later);
                let strike = f64::from_bits(job.strike_bits);
                for kind in [OptionKind::Call, OptionKind::Put] {
                    let result = pricers[i]
                        .compare(&pricers[j], kind, strike, tolerance, 0., Some(&mut cache))
                        .at_expiries([self.input_index(i), self.input_index(j)]);
                    match result {
                        Ok(Some((near, far))) if near.value() - far.value() > tolerance => {
                            issues.push((
                                job,
                                Ok(Inversion {
                                    pair,
                                    kind,
                                    strike,
                                    near,
                                    far,
                                }),
                            ));
                        }
                        Ok(_) => {}
                        Err(error) => {
                            issues.push((job, Err(error)));
                            break 'listed;
                        }
                    }
                }
            }
            (issues, cache)
        });
        let mut cache = TerminalPrices::default();
        let mut issues = Vec::new();
        for (part, prices) in checks {
            issues.extend(part);
            cache.merge(prices);
        }
        // Restore pair then strike order before propagating the first
        // error. Each strike belongs to one batch, so stable sorting
        // preserves the original call-before-put order.
        issues.sort_by_key(|(job, _)| *job);
        let violations = issues
            .into_iter()
            .map(|(_, issue)| issue)
            .collect::<Result<_>>()?;
        Ok(CalendarCheck {
            tolerance,
            pricers,
            violations,
            cache,
        })
    }

    fn fixed_strike_cuts(
        &self,
        qp: &mut Qp,
        bases: &[Basis],
        candidate: &Candidate,
        (step, solution): (&Step<'_>, &[f64]),
        history: &mut HashSet<FixedStrike>,
    ) -> Result<(usize, TerminalPrices)> {
        let carry = candidate.carry();
        let CalendarCheck {
            tolerance,
            pricers,
            violations,
            cache,
        } = self.check_calendar(candidate, step)?;
        let cuts = violations.len();
        let broad = step.refresh_calendar() && cuts > 2 * carry.calendar.pairs().len();
        let mut coupled = Vec::new();
        for Inversion {
            pair,
            kind,
            strike: k,
            near,
            far,
        } in violations
        {
            let (i, j) = (pair.earlier, pair.later);
            let tick = self.ticks[i].min(self.ticks[j]);
            let gap = near.value() - far.value();
            // A shrinking gap can still outlast the refinement budget.
            // Rebuild the coupled tangent on every repeat of this contract.
            let repeated = !history.insert(FixedStrike {
                earlier: i,
                later: j,
                kind,
                strike_bits: k.to_bits(),
            });
            let local = step.calendar_move(i, j, kind, k);
            // On a certified spot surface an unselected right has no quote
            // tangent. Independent forward moves can invert it even with
            // unchanged smiles, so include carry on the first cut.
            let refresh = broad
                || repeated
                || (local.is_none() && !self.chain.spec.is_futures() && !step.refresh_calendar());
            if let Some(row) = local.filter(|_| !refresh) {
                let movement = row.eval(solution);
                if movement > 0. {
                    let rhs = (movement - gap).max(0.) / tick;
                    qp.le(row * (1. / tick), Row::constant(rhs));
                    continue;
                }
            }
            // A change in the European price also changes the exercise
            // premium. Estimate that response over the gap to close.
            let slope = |index: usize, price| -> Result<_> {
                let expiry = [self.input_index(index)];
                pricers[index]
                    .slope(kind, k, price, gap)
                    .at_expiries(expiry)
            };
            let (a, b) = (slope(i, near)?, slope(j, far)?);
            let missing = a.is_none() || b.is_none();
            let (a, b) = (a.unwrap_or_default(), b.unwrap_or_default());
            if refresh || missing || (a == 0. && b == 0.) {
                let mut row = Row::default();
                if a != 0. {
                    row = bases[i].call(k / carry.f[i]) * (carry.a[i] * a);
                }
                if b != 0. {
                    row = row - bases[j].call(k / carry.f[j]) * (carry.a[j] * b);
                }
                coupled.push((Ok(row), pair, kind, k, near, far));
                continue;
            }
            let movement = |j: usize, slope: f64| {
                let x = k / carry.f[j];
                (bases[j].call(x) - Row::constant(candidate.curve(j).call(x)))
                    * (carry.a[j] * slope / tick)
            };
            let diff = movement(i, a) - movement(j, b);
            let origin = diff.constant_term();
            // Keep the accepted iterate (x = 0) feasible when the smile step
            // moved near - far up by less than the full gap, matching Branch 1.
            // When origin >= 0 (e.g. an uncertified initial pilot), keep the
            // pure-smile clearance cut and escalate on recurrence.
            let rhs = if origin < 0. {
                (-gap / tick).max(origin)
            } else {
                -gap / tick
            };
            qp.le(diff, Row::constant(rhs));
        }
        if !coupled.is_empty() {
            step.calendar_columns(candidate, bases, |direction, surface| {
                // Reuse each shifted pricer across strikes and delivery pairs.
                let mut shifted = BTreeMap::new();
                // Finish constructing every column before reporting pricing
                // failures. Earlier inversions can still fail on later columns
                // or have an empty tangent, so keep visiting that prefix.
                for (row, pair, kind, k, near, far) in &mut coupled {
                    let Ok(tangent) = row else { break };
                    let (i, j) = (pair.earlier, pair.later);
                    let tick = self.ticks[i].min(self.ticks[j]);
                    let mut leg = |expiry, price: CalendarPrice| -> Result<f64> {
                        let index = [self.input_index(expiry)];
                        let pricer = match shifted.entry(expiry) {
                            Entry::Occupied(e) => e.into_mut(),
                            Entry::Vacant(e) => e.insert(
                                CalendarPricers::new(surface.pricing(), expiry)
                                    .at_expiries(index)?,
                            ),
                        };
                        Ok(price.shifted(pricer, *kind, *k).at_expiries(index)?.value())
                    };
                    let gap = near.value() - far.value();
                    let moved = leg(i, *near).and_then(|a| leg(j, *far).map(|b| a - b));
                    let dg = match moved {
                        Ok(value) => value - gap,
                        Err(error) => {
                            *row = Err(error);
                            break;
                        }
                    };
                    if dg.abs() > tick * 1e-9 {
                        tangent.add_scaled(&direction, dg);
                    }
                }
            })?;
            for (row, pair, _, _, near, far) in coupled {
                let gap = near.value() - far.value();
                let (i, j) = (pair.earlier, pair.later);
                let tick = self.ticks[i].min(self.ticks[j]);
                let Some(cut) = coupled_cut(row?, solution, gap, tolerance, tick) else {
                    let msg = "empty or nonfinite fixed-strike tangent";
                    let pair = [self.input_index(i), self.input_index(j)];
                    bail!(UnfoldError::solver_failure(msg).with_expiry_indices(pair));
                };
                qp.le(cut, Row::default());
            }
        }
        Ok((cuts, cache))
    }

    fn input_index(&self, j: usize) -> usize {
        self.chain.expiries[j].input_index
    }
}

#[derive(PartialEq, Eq, Hash)]
struct FixedStrike {
    earlier: usize,
    later: usize,
    kind: OptionKind,
    strike_bits: u64,
}

// Remove the common premium before scaling so a small correction survives
// even when it is below the spacing of representable prices at that premium.
fn coupled_cut(row: Row, solution: &[f64], gap: f64, tolerance: f64, tick: f64) -> Option<Row> {
    let origin = row.constant_term();
    let movement = ((row - Row::constant(origin)) * (1. / tick)).canonical();
    // An iterate near the calendar limit may need a negative bound to
    // restore clearance. Keep the full correction across refinement rounds.
    let rhs = movement.eval(solution) - (gap - 0.25 * tolerance) / tick;
    (movement.has_terms() && rhs.is_finite()).then(|| movement - Row::constant(rhs))
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ListedComparison {
    pair_index: usize,
    strike_bits: u64,
}

struct PilotShape {
    quoted: (f64, f64),
    core: (f64, f64),
    smoothing: Smoothing,
    wings: Option<WingGuide>,
    quote_weights: Vec<f64>,
}

/// A fixed pair of previous slices and their ATM variance interpolation weight.
#[derive(Clone, Copy)]
struct AnchorTarget<'a> {
    surface: SurfaceRef<'a>,
    lo: usize,
    hi: usize,
    alpha: f64,
}

impl<'a> AnchorTarget<'a> {
    fn resolve(previous: Option<Anchor<'a>>, chain: &PreparedChain<'_>) -> Vec<Option<Self>> {
        let mut targets = vec![None; chain.expiries.len()];
        let Some(surface) = previous else {
            return targets;
        };
        let previous_calendar = &surface.data.carry.calendar;
        for group in chain.calendar.groups() {
            let first = &chain.expiries[group.first_expiry()];
            let Some(id) = previous_calendar.matching_group(surface.data.spec, first) else {
                continue;
            };
            for &j in group.expiries() {
                targets[j] = Some(Self::group_anchor(surface, id, chain.expiries[j].maturity));
            }
        }
        targets
    }

    /// Clamp to the matching group's endpoints and interpolate only in its own ATM variance.
    fn group_anchor(anchor: Anchor<'a>, id: DeliveryGroupId, t: f64) -> Self {
        let surface = anchor.data;
        let group = surface.carry.calendar.group(id).expiries();
        let times = surface.maturities();
        let hi = group.partition_point(|&j| times[j] < t);
        let lo = hi.saturating_sub(1);
        let hi = hi.min(group.len() - 1);
        let (left, right) = (group[lo], group[hi]);
        let nearest = if t - times[left] <= times[right] - t {
            left
        } else {
            right
        };
        let distance = (times[nearest] - t).abs();
        let exact = if surface.spec.is_futures() {
            distance <= 1e-12
        } else {
            distance < 1e-12
        };
        if lo == hi || exact {
            return Self {
                surface,
                lo: nearest,
                hi: nearest,
                alpha: 0.0,
            };
        }

        Self {
            surface,
            lo: left,
            hi: right,
            alpha: anchor.variance_weight(id, lo, hi, t),
        }
    }

    fn call(self, x: f64) -> f64 {
        let left = self.surface.curve(self.lo).call(x);
        if self.lo == self.hi {
            return left;
        }
        (1.0 - self.alpha) * left + self.alpha * self.surface.curve(self.hi).call(x)
    }
}

fn worker_count(chain: &PreparedChain<'_>, n: usize) -> usize {
    if n < 4 || !chain.spec.is_american() {
        return 1;
    }
    available_workers(n)
}

#[cfg(test)]
#[derive(Default)]
pub(super) struct CutProjection {
    history: HashSet<FixedStrike>,
}

#[cfg(test)]
impl CutProjection {
    pub(super) fn project(
        &mut self,
        probe: &Probe<'_>,
        bases: &[Basis],
        trial: &Candidate,
        step: &Step<'_>,
        x: &[f64],
    ) -> Result<Vec<f64>> {
        // Project onto this round's cut alone. A smile-only cut cannot
        // change the optimal forward, whereas the coupled tangent can.
        let mut cuts = Qp::default();
        for &target in x {
            let delta = cuts.var() - Row::constant(target);
            cuts.penalty(delta, 1.);
        }
        let (count, _) =
            probe.fixed_strike_cuts(&mut cuts, bases, trial, (step, x), &mut self.history)?;
        assert_eq!(count, 1);
        let (projected, _) = cuts.solve(probe.cfg.solver_tol)?;
        Ok(projected)
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;

    #[test]
    fn coupled_cut_retains_full_clearance_across_the_calendar_boundary() {
        // The gap rose from 0.99 to 1.01 times the limit. Reaching 0.25
        // requires moving 0.74 below the starting point in units of the limit.
        let tick = 0.25;
        let limit = 0.5 * tick;
        let cut = |row, trial| coupled_cut(row, &[trial], 1.01 * limit, limit, tick);
        let slope = Row::var(0) * limit;
        for base in [0., 1e16] {
            let excess = cut(Row::constant(base) + slope.clone(), 0.02).unwrap();
            assert_abs_diff_eq!(excess.eval(&[0.02]), 0.38, epsilon = 1e-12);
            assert_abs_diff_eq!(excess.eval(&[-0.74]), 0., epsilon = 1e-12);
        }
        // A repeat at zero projected movement still needs the full correction.
        let repeat = cut(slope.clone(), 0.).unwrap();
        assert_abs_diff_eq!(repeat.eval(&[0.]), 0.38, epsilon = 1e-12);
        assert!(cut(slope.clone() - slope.clone(), 0.02).is_none());
        assert!(cut(slope * f64::NAN, 0.02).is_none());
    }
}
