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

//! Fit a stiff single-expiry distribution, then jointly estimate smooth
//! densities with continuous calendar constraints on each delivery.

pub(crate) mod direct;
mod grid;
mod qp;
mod quotes;
mod spline;
mod surface;

use std::collections::BTreeSet;

use exn::bail;
use grid::DeliveryGrid;
use qp::Qp;
use qp::Row;
use quotes::ExpiryObservations;
use quotes::SparseSmoothing;
use quotes::expand_outside;
use quotes::weights;
use spline::Basis;
pub(crate) use spline::Curve;
pub(crate) use spline::stationary;
pub(crate) use spline::violations;
pub use surface::Surface;
pub(crate) use surface::snapshot::ExpirySnapshot;
pub use surface::snapshot::SurfaceSnapshot;

use crate::american::TerminalPrices;
use crate::black::normalized_call_from_w;
use crate::black::normalized_vega_sigma;
use crate::carry::CarryCurve;
use crate::chain::DeliveryPair;
use crate::chain::OptionKind;
use crate::chain::PreparedChain;
use crate::engine::ResolvedQuoteSelection;
use crate::engine::SolverStatus;
use crate::error::Result;
use crate::error::ResultContextExt;
use crate::error::UnfoldError;
use crate::expiry::CalendarPricers;
use crate::prices::ExercisePremiums;
use crate::validation::non_negative;
use crate::validation::positive;

const GAP: f64 = 1e-8;
const LOGNORMAL: f64 = 0.002;

/// Controls grid resolution, smoothing, quote uncertainty, tail behavior,
/// solver tolerances and anchoring to a previous fit.
#[derive(Debug, Clone)]
pub struct SplineConfig {
    /// Maximum intervals per expiry (default 48, minimum 8).
    pub max_intervals: usize,
    /// Base penalty for density slope and curvature (default 0.2).
    pub density_smooth: f64,
    /// Weight for smoothing differences in smile shape across related expiries
    /// relative to a flat-volatility Black-76 reference (default 2500).
    /// For American options, it also pulls poorly quoted wings toward the reference.
    pub tenor_smooth: f64,
    /// Quote uncertainty in volatility points, added in quadrature with
    /// the tick and half spread (default 0.05, or 0.0005 in volatility).
    pub noise_floor_vp: f64,
    /// Weight on normalized prices from a previous surface (default 0).
    /// Set a positive weight to use [anchoring](crate::Engine::fit_anchored).
    pub anchor_weight: f64,
    /// Positive feasibility tolerance (default 1e-10). Gap tolerances
    /// are the larger of this value and 1e-9.
    pub solver_tol: f64,
    /// Maximum additional solves per joint fit to refine the quote fit and
    /// enforce calendar constraints (default 16). Exhausting a positive limit
    /// returns [`ErrorKind::SolverFailure`](crate::ErrorKind::SolverFailure).
    /// Zero expands all quote penalties up front and skips iterative calendar
    /// refinement, including fixed-strike checks during American spot fitting.
    pub max_cal_refinements: usize,
    /// Left-tail put exponent, greater than one. Larger values make put prices
    /// decay faster as the strike approaches zero. `None` estimates the exponent
    /// per delivery.
    pub left_tail_alpha: Option<f64>,
    /// Positive right-tail call decay rate. Larger values make call prices
    /// decay faster as the strike increases. `None` estimates the rate per delivery.
    pub right_tail_lambda: Option<f64>,
}

impl Default for SplineConfig {
    fn default() -> Self {
        Self {
            max_intervals: 48,
            density_smooth: 0.2,
            tenor_smooth: 2500.,
            noise_floor_vp: 0.05,
            anchor_weight: 0.,
            solver_tol: 1e-10,
            max_cal_refinements: 16,
            left_tail_alpha: None,
            right_tail_lambda: None,
        }
    }
}

impl SplineConfig {
    /// Check grid resolution, penalty weights, solver tolerance and tail parameters.
    pub fn validate(&self) -> Result<()> {
        if self.max_intervals < 8
            || std::alloc::Layout::array::<[f64; 4]>(self.max_intervals).is_err()
        {
            bail!(UnfoldError::invalid_input(
                "spline.max_intervals must be at least 8 and fit in memory"
            ));
        }
        non_negative("spline.density_smooth", self.density_smooth)?;
        non_negative("spline.tenor_smooth", self.tenor_smooth)?;
        non_negative("spline.noise_floor_vp", self.noise_floor_vp)?;
        non_negative("spline.anchor_weight", self.anchor_weight)?;
        positive("spline.solver_tol", self.solver_tol)?;
        if self
            .left_tail_alpha
            .is_some_and(|p| !p.is_finite() || p <= 1.)
        {
            bail!(UnfoldError::invalid_input(
                "spline.left_tail_alpha must be finite and greater than one"
            ));
        }
        if let Some(rate) = self.right_tail_lambda {
            positive("spline.right_tail_lambda", rate)?;
        }
        Ok(())
    }
}

pub(crate) struct SplineSolution {
    curves: Vec<Curve>,
    widths: Vec<f64>,
    quoted_strike_ranges: Vec<Option<(f64, f64)>>,
}

impl SplineSolution {
    fn new(curves: Vec<Curve>, observations: &[ExpiryObservations]) -> Self {
        let (widths, quoted_strike_ranges) = observations
            .iter()
            .map(|expiry| (expiry.width, expiry.quoted_strike_range))
            .unzip();
        Self {
            curves,
            widths,
            quoted_strike_ranges,
        }
    }
}

pub(crate) struct CalendarCut {
    pair: DeliveryPair,
    x: f64,
}

pub(crate) struct Probe<'a> {
    chain: &'a PreparedChain<'a>,
    carry: &'a CarryCurve,
    ticks: Vec<f64>,
    cfg: &'a SplineConfig,
    observations: Vec<ExpiryObservations>,
    curves: Vec<Curve>,
}

impl<'a> Probe<'a> {
    pub(crate) fn fit<'p>(
        chain: &'a PreparedChain<'a>,
        carry: &'a CarryCurve,
        pilot: impl Into<quotes::Pilot<'p>>,
        cfg: &'a SplineConfig,
        selection: &[ResolvedQuoteSelection],
    ) -> Result<Self> {
        let obs = quotes::observations(chain, carry, pilot, selection, cfg)?;
        // Validate every grid before probing, so a solver failure cannot
        // mask invalid intervals in a later delivery.
        let ticks = obs
            .iter()
            .map(|expiry| expiry.rows.iter().fold(f64::INFINITY, |t, q| t.min(q.tick)))
            .collect::<Vec<_>>();
        let mut grids = vec![None; obs.len()];
        for delivery in chain.calendar.groups() {
            for member in
                DeliveryGrid::build(chain, delivery.slice(&obs), delivery.slice(&ticks), cfg)?
            {
                let (index, grid, tick) = member?;
                grids[index] = Some((grid, tick));
            }
        }
        let fitted = chain.map_expiries(|j| {
            let (grid, tick) = grids[j].as_ref().expect("every expiry has a delivery");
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
            let x = qp
                .probe(loss)
                .at_expiries([input_index])
                .with_context(|| format!("distribution probe failed at expiry {input_index}"))?;
            Ok((basis.solve(&x), *tick))
        })?;
        let (curves, ticks) = fitted.into_iter().unzip();
        Ok(Self {
            chain,
            carry,
            ticks,
            cfg,
            observations: obs,
            curves,
        })
    }

    fn input_index(&self, j: usize) -> usize {
        self.chain.expiries[j].input_index
    }

    pub(crate) fn atm_inversion_ticks(&self) -> f64 {
        self.carry
            .calendar
            .pairs()
            .iter()
            .map(|pair| {
                let (i, j) = (pair.earlier(), pair.later());
                let gap = self.curves[i].call(1.) - self.curves[j].call(1.);
                gap * self.carry.premium_scale(j) / self.ticks[j]
            })
            .fold(0., f64::max)
    }

    pub(crate) fn solution(&self) -> SplineSolution {
        SplineSolution::new(self.curves.clone(), &self.observations)
    }

    pub(crate) fn into_solution(self) -> SplineSolution {
        SplineSolution::new(self.curves, &self.observations)
    }

    pub(crate) fn solve(
        self,
        anchor: Option<&Surface>,
        previous: Option<&Surface>,
        calendar_cuts: &mut Vec<CalendarCut>,
        surface: impl Fn(SplineSolution, CarryCurve) -> Surface,
    ) -> Result<(Surface, SolverStatus, TerminalPrices)> {
        self.program(anchor, previous, calendar_cuts, &surface, None)
    }

    fn program(
        &self,
        anchor: Option<&Surface>,
        previous: Option<&Surface>,
        calendar_cuts: &mut Vec<CalendarCut>,
        surface: &impl Fn(SplineSolution, CarryCurve) -> Surface,
        mut step: Option<&mut direct::Step<'_>>,
    ) -> Result<(Surface, SolverStatus, TerminalPrices)> {
        let probe = &self.curves;
        let obs = &self.observations;
        let carry = self.carry;
        let cfg = self.cfg;
        let targets = surface::AnchorTarget::resolve(anchor, self.chain);
        let mut qp = Qp::default();
        let mut pending = vec![];
        // One-sided bounds constrain price but do not establish two-sided
        // smile support. Use the same range for density and tenor smoothing.
        let quoted = obs
            .iter()
            .map(|expiry| {
                // Include the forward even if only one wing is quoted.
                expiry
                    .rows
                    .iter()
                    .filter(|o| o.has_spread())
                    .map(|o| o.x.ln())
                    .fold((0_f64, 0_f64), |(lo, hi), x| (lo.min(x), hi.max(x)))
            })
            .collect::<Vec<_>>();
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
                let basis = Basis::around(
                    &mut qp,
                    step.as_ref().map_or(pilot, |s| s.current.curve(j)),
                    tick,
                    margin,
                );
                let sparse = if self.chain.spec.is_american() || cfg.density_smooth == 0. {
                    SparseSmoothing::Off
                } else if carry.calendar.group_of(j).expiries().len() > 1 {
                    SparseSmoothing::Coupled
                } else {
                    SparseSmoothing::Standalone
                };
                let (weights, roughness) = weights(
                    &obs[j].rows,
                    &probe[j],
                    carry.premium_scale(j),
                    obs[j].width,
                    cfg.density_smooth,
                    sparse,
                );
                basis.regularize(&mut qp, &obs[j].local, roughness, LOGNORMAL);
                basis.density_smooth(&mut qp, &obs[j].local, roughness, quoted[j]);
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
                for (o, weight) in obs[j].rows.iter().zip(weights) {
                    o.loss(
                        &mut qp,
                        &mut pending,
                        basis.call(o.x) * carry.premium_scale(j),
                        previous
                            .map_or(&probe[j], |s| s.curve(j))
                            .normalized_call(o.x)
                            .to_contract_call(carry.premium_scale(j)),
                        weight,
                    );
                }
                basis
            })
            .collect::<Vec<_>>();
        let pairs = carry.calendar.pairs();
        qp.coupled = step.as_ref().is_some_and(|s| s.predict);
        let compare = |qp: &mut Qp, pair: DeliveryPair, x| {
            let (i, j) = (pair.earlier(), pair.later());
            let scale = carry.premium_scale(i) / self.ticks[i];
            qp.le(bases[i].call(x) * scale, bases[j].call(x) * scale);
        };
        for &pair in pairs {
            let (i, j) = (pair.earlier(), pair.later());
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
                    let (lo, hi) = quoted[j];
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
            // Seed with the pilot's active cuts only. Each solve below
            // rechecks every knot, tail join and interior extremum.
            for (x, gap) in violations(&probe[i], &probe[j], GAP) {
                if !gap.is_finite() {
                    bail!(
                        UnfoldError::solver_failure("nonfinite pilot calendar extremum")
                            .with_expiry_indices([self.input_index(i), self.input_index(j)])
                    );
                }
                compare(&mut qp, pair, x);
            }
        }

        // Each normalized strike is a valid constraint on every grid.
        // Take only its coordinate, never coefficients or a prior verdict.
        for cut in calendar_cuts.iter() {
            compare(&mut qp, cut.pair, cut.x);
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
        let mut history = std::collections::BTreeMap::new();
        for round in 0..=cfg.max_cal_refinements {
            let (solution, status) = qp
                .solve(cfg.solver_tol)
                .or_else(|err| {
                    if let Some(s) = step.as_mut() {
                        s.predict = false;
                        if qp.coupled {
                            qp.coupled = false;
                            if let Ok(solution) = qp.solve(cfg.solver_tol) {
                                return Ok(solution);
                            }
                        }
                        qp.equilibrated(cfg.solver_tol)
                    } else {
                        Err(err)
                    }
                })
                .with_context(|| format!("joint distribution solve {round}"))?;
            let curves = bases.iter().map(|b| b.solve(&solution)).collect::<Vec<_>>();
            let mut cuts = expand_outside(&mut qp, &mut pending, &solution);
            for &pair in pairs {
                let (i, j) = (pair.earlier(), pair.later());
                for (x, gap) in violations(&curves[i], &curves[j], GAP) {
                    if !gap.is_finite() {
                        bail!(
                            UnfoldError::solver_failure("nonfinite calendar extremum")
                                .with_expiry_indices([self.input_index(i), self.input_index(j)])
                        );
                    }
                    compare(&mut qp, pair, x);
                    // Repeated moving extrema can spend a full solve per
                    // bisection. Bracket this peak at the local quadratic
                    // zero distance. All extra rows are valid pointwise
                    // inequalities and expire with this linearization.
                    // Bracket only around an accepted, certified surface.
                    // During feasibility restoration extra cuts can change
                    // which trial first fits the refinement budget.
                    if qp.coupled && round > 0 && step.as_ref().is_some_and(|s| !s.refresh_calendar)
                    {
                        let curvature = curves[j].density(x) - curves[i].density(x);
                        if curvature > 0. {
                            let radius = (2. * gap / curvature).sqrt().min(0.01 * x);
                            for t in [-1., -0.5, -0.25, 0.25, 0.5, 1.] {
                                compare(&mut qp, pair, x + t * radius);
                            }
                        }
                    }
                    calendar_cuts.push(CalendarCut { pair, x });
                    cuts += 1;
                }
            }
            if cuts > 0 && cfg.max_cal_refinements > 0 {
                continue;
            }
            let next = match step.as_mut() {
                Some(s) => s.decode(&solution)?,
                None => carry.clone(),
            };
            let candidate = surface(SplineSolution::new(curves, obs), next);
            // Exercise depends on the final smile and ATM variance clock.
            // Reprice only after the quote and continuous-calendar cuts settle.
            if cfg.max_cal_refinements == 0
                || !self.chain.spec.is_american()
                || self.chain.spec.is_futures()
                || self.chain.expiries.len() == 1
            {
                return Ok((candidate, status, TerminalPrices::default()));
            }
            let (cuts, cache) = self.fixed_strike_cuts(
                &mut qp,
                &bases,
                &candidate,
                step.as_deref(),
                &solution,
                &mut history,
            )?;
            if let Some(s) = step.as_mut() {
                s.widespread |= cuts > 2 * self.chain.expiries.len();
            }
            if cuts == 0 {
                return Ok((candidate, status, cache));
            }
        }
        if let Some(s) = step {
            s.exhausted = true;
        }
        bail!(UnfoldError::solver_failure(
            "distribution certification limit reached"
        ))
    }

    fn fixed_strike_cuts(
        &self,
        qp: &mut Qp,
        bases: &[Basis],
        candidate: &Surface,
        step: Option<&direct::Step<'_>>,
        solution: &[f64],
        history: &mut std::collections::BTreeMap<(usize, bool, u64), f64>,
    ) -> Result<(usize, TerminalPrices)> {
        let carry = candidate.carry();
        // Match the audit, which covers every listed contract on both rights.
        let tick = self.chain.min_tick();
        let tolerance =
            CalendarPricers::tolerance(carry.s0, tick, CalendarPricers::DEFAULT_TOLERANCE);
        let pricers = candidate
            .expiries()
            .enumerate()
            .map(|(j, expiry)| CalendarPricers::new(expiry).at_expiries([self.input_index(j)]))
            .collect::<Result<Vec<_>>>()?;
        let listed = self
            .chain
            .expiries
            .iter()
            .map(|expiry| {
                self.chain.rows[expiry.rows.clone()]
                    .iter()
                    .map(|q| q.strike.to_bits())
                    .collect::<BTreeSet<_>>()
            })
            .collect::<Vec<_>>();
        let checks = self.chain.map_expiries(|i| {
            let mut cache = TerminalPrices::default();
            let mut violations = Vec::new();
            let j = i + 1;
            if j == listed.len() {
                return Ok((violations, cache));
            }
            for &bits in listed[i].intersection(&listed[j]) {
                let k = f64::from_bits(bits);
                for kind in [OptionKind::Call, OptionKind::Put] {
                    let (near, far) = pricers[i]
                        .compare(&pricers[j], kind, k, tolerance, 0., Some(&mut cache))
                        .at_expiries([self.input_index(i), self.input_index(j)])?;
                    if near.value() - far.value() > tolerance {
                        violations.push((kind, k, near, far));
                    }
                }
            }
            Ok((violations, cache))
        })?;
        let mut cache = TerminalPrices::default();
        let mut cuts = 0;
        // More violations than one per right and tenor suggest a
        // common carry displacement. Rebuild the coupled Jacobian then,
        // or if the previous correction failed to reduce the observed gap.
        // Once a feasible iterate exists the previous tangent provides
        // a feasible backstop. Refresh only if the cut actually stalls.
        let broad = step.is_some_and(|s| s.refresh_calendar)
            && checks.iter().map(|v| v.0.len()).sum::<usize>() > 2 * checks.len();
        let mut columns = None;
        for (i, (violations, prices)) in checks.into_iter().enumerate() {
            cache.merge(prices);
            let j = i + 1;
            if violations.is_empty() {
                continue;
            }

            let tick = self.ticks[i].min(self.ticks[j]);
            for (kind, k, near, far) in violations {
                let gap = near.value() - far.value();
                let old = step
                    .and_then(|_| history.insert((i, kind == OptionKind::Put, k.to_bits()), gap));
                let stalled = old.is_some_and(|before| gap >= before);
                if let Some(row) = step
                    .and_then(|s| s.calendar_move(i, kind, k))
                    .filter(|_| !broad && !stalled)
                {
                    let movement = row.eval(solution);
                    if movement > 0. {
                        qp.le(
                            row * (1. / tick),
                            Row::constant((movement - gap).max(0.) / tick),
                        );
                        cuts += 1;
                        continue;
                    }
                }
                // A change in the European price also changes the exercise
                // premium. Estimate that response over the gap to close.
                let a = pricers[i]
                    .slope(kind, k, near, gap)
                    .at_expiries([self.input_index(i)])?;
                let b = pricers[j]
                    .slope(kind, k, far, gap)
                    .at_expiries([self.input_index(j)])?;
                if let Some(step) = step.filter(|_| broad || stalled) {
                    if columns.is_none() {
                        columns = Some(step.calendar_columns(candidate, bases)?);
                    }
                    let mut row = bases[i].call(k / carry.f[i]) * (carry.a[i] * a)
                        - bases[j].call(k / carry.f[j]) * (carry.a[j] * b);
                    for (direction, bumped) in columns.as_ref().unwrap() {
                        let leg = |j: usize| {
                            CalendarPricers::new(bumped.expiry(j).unwrap())?.refined(kind, k, None)
                        };
                        let dg = leg(i)?.value() - leg(j)?.value() - gap;
                        if dg.abs() > tick * 1e-9 {
                            row = row + direction.clone() * dg;
                        }
                    }
                    // Anchor the plane at the repriced trial. Aim inside
                    // the envelope and always recertify on the exact tree.
                    let rhs = row.eval(solution) - gap + 0.25 * tolerance;
                    qp.le(row * (1. / tick), Row::constant(rhs / tick));
                    cuts += 1;
                    continue;
                }
                if a == 0. && b == 0. {
                    bail!(
                        UnfoldError::solver_failure(
                            "fixed-strike prices are insensitive to the fitted curves"
                        )
                        .with_expiry_indices([self.input_index(i), self.input_index(j)])
                    );
                }
                let movement = |j: usize, slope: f64| {
                    let x = k / carry.f[j];
                    (bases[j].call(x) - Row::constant(candidate.curve(j).call(x)))
                        * (carry.a[j] * slope / tick)
                };
                qp.le(movement(i, a) + Row::constant(gap / tick), movement(j, b));
                cuts += 1;
            }
        }
        Ok((cuts, cache))
    }
}

#[cfg(test)]
pub(crate) mod tests;
