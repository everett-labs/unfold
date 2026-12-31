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

mod book;
mod seed;
mod spot;
mod step;

use exn::bail;

pub(super) use self::book::contrast;
pub(crate) use self::book::contrast_scores;
pub(crate) use self::book::prepare;
use self::seed::SpotAnchor;
pub(crate) use self::seed::supported_term;
use super::CalendarCut;
use super::Probe;
use super::SplineConfig;
use super::SplineSolution;
use super::Surface;
use super::qp::PredictorPolicy;
use super::quotes;
use crate::ErrorKind::SolverFailure;
use crate::american::TerminalPrices;
use crate::audit::audit_american_calendar;
use crate::carry::CarryConfig;
use crate::carry::CarryCurve;
use crate::chain::DeliveryGroup;
use crate::chain::DeliveryGroupId;
use crate::chain::PreparedChain;
use crate::engine::FitConfig;
use crate::engine::ResolvedQuoteSelection;
use crate::engine::SolverStatus;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::expiry::CalendarPricers;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum CashPolicy {
    #[default]
    Joint,
    NoPayments,
}

// Allow one part per million of spot for solver error at the publication floor.
// Keep payments in this band priced during debiasing, then prune them.
const DIVIDEND_FLOOR_TOL: f64 = 1e-6;

#[derive(Clone, Copy)]
enum DividendMode<'a> {
    Select {
        allowed: &'a [bool],
        smoothed: &'a [bool],
        continuous: bool,
    },
    Debias(&'a [Option<f64>]),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SpotPhase {
    First,
    ChangedSupport,
    Certified,
}

#[derive(Clone, Copy)]
struct SpotMode<'a> {
    anchor: SpotAnchor,
    mode: DividendMode<'a>,
    plateau: bool,
    phase: SpotPhase,
}

#[derive(Clone, Copy)]
struct DynamicWeights<'a> {
    contrast: &'a [Vec<book::Contrast>],
    plateau_expiries: &'a [bool],
}

// A delivery block must respect the full chain's audit even if its own
// strikes trade at a larger tick or its forward is much higher.
#[derive(Clone, Copy)]
struct CalendarLimit {
    tick: f64,
    scale: f64,
}

impl CalendarLimit {
    fn for_futures(
        chain: &PreparedChain<'_>,
        raw: &CarryCurve,
        cfg: &SplineConfig,
    ) -> Option<Self> {
        let groups = chain.calendar.groups();
        if groups.len() == 1 || chain.calendar.pairs().is_empty() || cfg.max_cal_refinements == 0 {
            return None;
        }
        // A lone comparable delivery needs only the global tick. Its fitted
        // forward sets the scale even when it rises above the seed.
        let comparable = groups.iter().filter(|g| g.expiries().len() > 1).count();
        Some(Self {
            tick: chain.min_tick(),
            scale: if comparable == 1 {
                f64::INFINITY
            } else {
                CalendarPricers::scale(raw)
            },
        })
    }

    fn including(self, carry: &CarryCurve) -> Self {
        Self {
            scale: self.scale.min(CalendarPricers::scale(carry)),
            ..self
        }
    }

    fn tolerance(self) -> f64 {
        CalendarPricers::tolerance(self.scale, self.tick, CalendarPricers::DEFAULT_TOLERANCE)
    }
}

pub(super) struct Step<'a> {
    calendar_limit: Option<CalendarLimit>,
    spot: Option<SpotMode<'a>>,
    pub(super) predictor: PredictorPolicy,
    tangents: Option<&'a step::Tangents>,
    pub(super) exhausted: bool,
    pub(super) widespread: bool,
    pub(super) current: &'a Surface,
    reliability: &'a [f64],
    dynamic_weights: Option<DynamicWeights<'a>>,
    probe: &'a Probe<'a>,
    bounds: &'a [(f64, f64)],
    carry: &'a CarryConfig,
    selected: &'a [bool],
    pub(super) damping: f64,
    scaled: bool,
    basis: f64,
    basis_active: bool,
    funding_prior: Option<&'a step::FundingPrior>,
    dividend_prior: Option<&'a step::DividendPrior>,
    fixed_curve_shift: Option<f64>,
    model: step::Variables<'a>,
}

// A nonincreasing curve must satisfy every earlier upper and later lower bound.
pub(super) fn propagate_bounds(bounds: &mut [(f64, f64)]) {
    for i in 1..bounds.len() {
        bounds[i].1 = bounds[i].1.min(bounds[i - 1].1);
    }
    for i in (1..bounds.len()).rev() {
        bounds[i - 1].0 = bounds[i - 1].0.max(bounds[i].0);
    }
}

struct Accepted {
    surface: Surface,
    status: SolverStatus,
    cache: TerminalPrices,
    basis: f64,
}

const RATE_INFO_THRESHOLD: f64 = 1.0;

#[expect(
    clippy::too_many_arguments,
    reason = "Listed and screened chains serve different roles in the fit"
)]
pub(crate) fn fit(
    listed: &PreparedChain<'_>,
    chain: &PreparedChain<'_>,
    raw: &CarryCurve,
    cfg: &FitConfig,
    selection: &[ResolvedQuoteSelection],
    anchor: Option<&Surface>,
    cash_policy: CashPolicy,
    cuts: &mut Vec<CalendarCut>,
) -> Result<(Surface, SolverStatus, TerminalPrices, usize)> {
    crate::american::validate_trace(cfg.american.min_tree_steps)?;
    let mut bounds = chain
        .expiries
        .iter()
        .map(|e| {
            cfg.carry
                .discount_bounds(chain.spec, e.maturity, e.public_forward.is_some())
        })
        .collect::<Vec<_>>();
    if !cfg.carry.allow_negative_rates {
        propagate_bounds(&mut bounds);
    }
    if !chain.spec.is_futures() {
        let (mut fit, passes) = spot::fit(
            chain,
            raw,
            cfg,
            selection,
            &bounds,
            anchor,
            cash_policy,
            cuts,
        )?;
        fit.surface.set_listed_ranges(listed);
        return Ok((fit.surface, fit.status, fit.cache, passes));
    }
    let groups = chain.calendar.groups();
    let calendar_limit = CalendarLimit::for_futures(chain, raw, &cfg.spline);
    if groups.len() == 1 {
        let fixed_curve_shift = chain
            .rate_curve
            .as_ref()
            .filter(|_| {
                !groups[0]
                    .expiries()
                    .iter()
                    .any(|&j| expiry_rate_info(chain, j, raw.d[j]) > RATE_INFO_THRESHOLD)
            })
            .map(|_| 0.0);
        let probe = Probe::fit(chain, raw, cfg.quote_selection, &cfg.spline, selection)?;
        let steps = cfg.american.min_tree_steps;
        let tol = cfg.spline.solver_tol;
        let make = |s, c| Surface::new(s, c, chain.spec, selection.to_vec(), steps, tol);
        let (mut fit, passes) = block(
            probe,
            cfg,
            bounds,
            fixed_curve_shift,
            calendar_limit,
            anchor,
            cuts,
            make,
        )?;
        fit.surface.set_listed_ranges(listed);
        return Ok((fit.surface, fit.status, fit.cache, passes));
    }

    fit_deliveries(
        listed,
        chain,
        raw,
        cfg,
        selection,
        anchor,
        &bounds,
        calendar_limit,
    )
}

struct SolvedDelivery {
    group: DeliveryGroupId,
    fit: Accepted,
    spent: usize,
    fixed_curve_shift: Option<f64>,
    certified_tolerance: Option<f64>,
}

struct SolvedDiscount {
    d: f64,
    lo: f64,
    hi: f64,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Delivery solves share the fit inputs but have separate discount and calendar limits"
)]
fn fit_deliveries(
    listed: &PreparedChain<'_>,
    chain: &PreparedChain<'_>,
    raw: &CarryCurve,
    cfg: &FitConfig,
    selection: &[ResolvedQuoteSelection],
    anchor: Option<&Surface>,
    initial_bounds: &[(f64, f64)],
    mut calendar_limit: Option<CalendarLimit>,
) -> Result<(Surface, SolverStatus, TerminalPrices, usize)> {
    let groups = chain.calendar.groups();
    let policy = cfg.quote_selection;
    let steps = cfg.american.min_tree_steps;
    let tol = cfg.spline.solver_tol;
    let make = |s, c| Surface::new(s, c, chain.spec, selection.to_vec(), steps, tol);
    let mut bounds = initial_bounds.to_vec();
    let mut deliveries = Vec::with_capacity(groups.len());
    let mut solve_group = |group: &DeliveryGroup,
                           fixed_curve_shift: Option<f64>,
                           spent: usize,
                           limit: &mut Option<CalendarLimit>|
     -> Result<(SolvedDelivery, Vec<SolvedDiscount>)> {
        let indices = group.expiries();
        let mut remaining = cfg.clone();
        remaining.american.max_iterations -= spent;
        if remaining.american.max_iterations < 2 {
            bail!(
                UnfoldError::solver_failure("insufficient updates for American SQP convergence")
                    .with_expiry_indices(group.input_indices(chain))
            );
        }
        if spent > 0 {
            // Free only this delivery. The other fitted discounts still
            // constrain it on both sides, including interleaved expiries.
            for &j in indices {
                bounds[j] = initial_bounds[j];
            }
            if !cfg.carry.allow_negative_rates {
                propagate_bounds(&mut bounds);
            }
        }
        let local = chain.delivery_block(group);
        let initial = raw.delivery_block(&local, indices);
        let select = indices.iter().map(|&j| selection[j]).collect::<Vec<_>>();
        let limits: Vec<(f64, f64)> = indices.iter().map(|&j| bounds[j]).collect();
        let probe = Probe::fit(&local, &initial, policy, &cfg.spline, &select)?;
        let build = |s, c| Surface::new(s, c, local.spec, select.clone(), steps, tol);
        let (fit, n) = block(
            probe,
            &remaining,
            limits.clone(),
            fixed_curve_shift,
            *limit,
            anchor,
            &mut vec![],
            build,
        )?;
        let carry = fit.surface.carry();
        let certified_tolerance = if indices.len() > 1 {
            *limit = limit.map(|current| current.including(carry));
            limit.map(CalendarLimit::tolerance)
        } else {
            None
        };
        let solved: Vec<SolvedDiscount> = carry
            .d
            .iter()
            .zip(limits)
            .map(|(&dj, (lo, hi))| SolvedDiscount { d: dj, lo, hi })
            .collect();
        for (&j, &d) in indices.iter().zip(&carry.d) {
            bounds[j] = (d, d);
        }
        if !cfg.carry.allow_negative_rates {
            propagate_bounds(&mut bounds);
        }
        Ok((
            SolvedDelivery {
                group: group.id(),
                fit,
                spent: spent + n,
                fixed_curve_shift,
                certified_tolerance,
            },
            solved,
        ))
    };
    let mut first_solve = |group: &DeliveryGroup, shift| -> Result<_> {
        let (delivery, discounts) = solve_group(group, shift, 0, &mut calendar_limit)?;
        deliveries.push(delivery);
        Ok(discounts)
    };
    if let Some(curve) = chain.rate_curve.as_ref() {
        let info: Vec<f64> = (0..chain.expiries.len())
            .map(|j| expiry_rate_info(chain, j, raw.d[j]))
            .collect();
        let (well_identified, under_identified): (Vec<_>, Vec<_>) =
            groups.iter().partition(|group| {
                group
                    .expiries()
                    .iter()
                    .any(|&j| info[j] > RATE_INFO_THRESHOLD)
            });
        // Pass 1: solve well-identified deliveries first so any parallel rate-curve
        // offset is measured from unbiased American-fitted discounts.
        let mut votes = [0usize; 2];
        let mut gaps = Vec::new();
        for group in well_identified {
            let indices = group.expiries();
            let solved = first_solve(group, None)?;
            for (&j, s) in indices.iter().zip(solved) {
                if info[j] <= RATE_INFO_THRESHOLD || s.d <= s.lo + 1e-7 || s.d >= s.hi - 1e-7 {
                    continue;
                }
                let t = chain.expiries[j].maturity;
                let published = chain.expiries[j].public_forward.is_some();
                let rate_bounds = cfg.carry.rate_bounds(chain.spec, published);
                let z = shifted_curve_rate(curve, t, rate_bounds, 0.0);
                let gap = -s.d.ln() / t - z;
                if gap.abs() > crate::chain::RATE_DEADBAND {
                    votes[usize::from(gap > 0.0)] += 1;
                    gaps.push(gap);
                }
            }
        }
        let chain_shift = if votes[0].max(votes[1]) >= 3 && votes[0].min(votes[1]) == 0 {
            crate::statistics::median(&mut gaps)
        } else {
            0.0
        };
        // Pass 2: anchor under-identified deliveries directly to the shifted curve
        // (including Some(0.0) when Pass 1 agreed with the external curve).
        for group in under_identified {
            first_solve(group, Some(chain_shift))?;
        }
    } else {
        for group in groups {
            first_solve(group, None)?;
        }
    }
    // A later solve can tighten an earlier delivery's tolerance. Check
    // its cached prices first and spend only its own budget on a violation.
    'certify: while let Some(limit) = calendar_limit {
        let tolerance = limit.tolerance();
        for delivery in &mut deliveries {
            if delivery
                .certified_tolerance
                .is_none_or(|prior| tolerance >= prior)
            {
                continue;
            }
            let group = chain.calendar.group(delivery.group);
            let local = listed.delivery_block(group);
            let check = audit_american_calendar(
                &delivery.fit.surface,
                Some(&local),
                tolerance,
                Some(&mut delivery.fit.cache),
            )?;
            if check.passed == Some(false) {
                let (updated, _) = solve_group(
                    group,
                    delivery.fixed_curve_shift,
                    delivery.spent,
                    &mut calendar_limit,
                )?;
                *delivery = updated;
                // The refitted forward may itself have tightened the limit.
                continue 'certify;
            }
            delivery.certified_tolerance = Some(tolerance);
        }
        break;
    }

    // Merge only final solutions and their matching terminal trees.
    let (mut f, mut d) = (raw.f.clone(), raw.d.clone());
    let mut cache = TerminalPrices::default();
    let mut slices = vec![None; f.len()];
    let (mut status, mut passes) = (SolverStatus::Solved, 0);
    for delivery in deliveries {
        let indices = chain.calendar.group(delivery.group).expiries();
        let fit = delivery.fit;
        passes = passes.max(delivery.spent);
        if fit.status == SolverStatus::AlmostSolved {
            status = fit.status;
        }
        let carry = fit.surface.carry();
        for (i, &j) in indices.iter().enumerate() {
            f[j] = carry.f[i];
            d[j] = carry.d[i];
        }
        cache.extend_delivery(indices, fit.cache);
        let sol = fit.surface.into_solution();
        for (&j, slice) in indices.iter().zip(sol.slices) {
            slices[j] = Some(slice);
        }
    }
    let carry = raw.trial(chain, raw.s0, f, d, vec![])?;
    let slices = slices
        .into_iter()
        .map(|s| s.expect("every expiry belongs to a delivery"))
        .collect();
    let mut surface = make(SplineSolution { slices }, carry);
    surface.set_listed_ranges(listed);
    Ok((surface, status, cache, passes))
}

// Measure an expiry's discount-rate Fisher information strictly from strike spans
// and spread widths (no C - P midpoints, avoiding American early-exercise bias).
fn expiry_rate_info(chain: &PreparedChain<'_>, j: usize, raw_d: f64) -> f64 {
    let t = chain.expiries[j].maturity;
    let mut s0 = 0.0;
    let mut sk = 0.0;
    let mut obs = Vec::new();
    for p in &chain.pairs[j] {
        let (c, put) = (&chain.rows[p.call], &chain.rows[p.put]);
        let (Some(sc), Some(sp)) = (c.raw_spread(), put.raw_spread()) else {
            continue;
        };
        let lower = sc.bid.value() - sp.ask.value();
        let upper = sc.ask.value() - sp.bid.value();
        if lower > upper {
            continue;
        }
        let noise = (c.tick + put.tick).hypot(0.5 * (upper - lower)).max(1e-12);
        let prec = 1.0 / (noise * noise);
        s0 += prec;
        sk += prec * p.strike;
        obs.push((p.strike, prec));
    }
    if obs.len() < 2 || s0 <= 0.0 {
        return 0.0;
    }
    let k_bar = sk / s0;
    let info_d: f64 = obs
        .iter()
        .map(|&(k, prec)| prec * (k - k_bar).powi(2))
        .sum();
    let dt = t * crate::chain::RATE_DEADBAND * raw_d;
    info_d * dt * dt
}

// Apply an optional parallel shift to a legal-bounds-clamped external zero rate.
// Clamping before shifting keeps Pass 1 shift measurement and Pass 2 / Step
// shifted targets consistent even when the external curve lies outside rate_bounds.
pub(super) fn shifted_curve_rate(
    curve: &crate::chain::PreparedRateCurve,
    t: f64,
    (min_r, max_r): (f64, f64),
    shift: f64,
) -> f64 {
    (curve.zero_rate(t).clamp(min_r, max_r) + shift).clamp(min_r, max_r)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Each block needs its own bounds, rate shift, calendar limit and surface builder"
)]
fn block(
    probe: Probe<'_>,
    cfg: &FitConfig,
    mut bounds: Vec<(f64, f64)>,
    fixed_curve_shift: Option<f64>,
    calendar_limit: Option<CalendarLimit>,
    anchor: Option<&Surface>,
    cuts: &mut Vec<CalendarCut>,
    make: impl Fn(SplineSolution, CarryCurve) -> Surface,
) -> Result<(Accepted, usize)> {
    let chain = probe.chain;
    // Without parity evidence, pin a published expiry's discount to its
    // initial estimate (or shifted rate curve in Pass 2) within the interval left
    // by earlier deliveries.
    for (j, e) in chain.expiries.iter().enumerate() {
        let paired = chain.pairs[j]
            .iter()
            .any(|p| chain.has_parity_pair(&chain.rows[p.call]));
        if e.public_forward.is_some() && !paired {
            let (lo, hi) = bounds[j];
            let target = match (chain.rate_curve.as_ref(), fixed_curve_shift) {
                (Some(curve), Some(shift)) => {
                    let rate_bounds = cfg.carry.rate_bounds(chain.spec, true);
                    let z = shifted_curve_rate(curve, e.maturity, rate_bounds, shift);
                    (-z * e.maturity).exp()
                }
                _ => probe.carry.d[j],
            };
            let fixed = target.clamp(lo, hi);
            bounds[j] = (fixed, fixed);
            if !cfg.carry.allow_negative_rates {
                propagate_bounds(&mut bounds);
            }
        }
    }
    let selected = quotes::selected_rows(chain, probe.carry, cfg.quote_selection);
    let pilot = make(probe.solution(), probe.carry.clone());
    let standalone_smoothing = (chain.expiries.len() == 1 && cfg.spline.density_smooth > 0.)
        .then(|| {
            book::standalone_smoothing(
                chain,
                &probe.observations[0],
                &cfg.spline,
                &pilot,
                &selected,
                false,
            )
        })
        .transpose()?;
    let reliability = book::reliability(chain, &cfg.spline, &pilot, &selected, &[])?;
    let tol = cfg.american.tolerance_ticks;
    let n = selected.iter().filter(|&&s| s).count() as f64;
    let budget = cfg.american.max_iterations;
    let saved = cuts.len();
    let mut spent = 0;
    let attempt = |restart, cuts: &mut Vec<CalendarCut>, spent: &mut usize| -> Result<Accepted> {
        let mut trust = Trust::new(restart);
        let mut predictor = initial_predictor(chain, restart);
        while *spent < budget {
            if !restart && trust.scaled && trust.damping > 1. / f64::EPSILON.sqrt() {
                break;
            }
            *spent += 1;
            let (current, basis, tangents) = trust.center(&pilot, 0.);
            let mut step = Step {
                calendar_limit,
                spot: None,
                predictor,
                tangents,
                exhausted: false,
                widespread: false,
                current,
                reliability: &reliability,
                dynamic_weights: None,
                probe: &probe,
                bounds: &bounds,
                carry: &cfg.carry,
                selected: &selected,
                damping: trust.damping,
                scaled: trust.scaled,
                basis,
                basis_active: trust.basis_active,
                funding_prior: trust.funding_prior.as_ref(),
                dividend_prior: trust.dividend_prior.as_ref(),
                fixed_curve_shift,
                model: Default::default(),
            };
            let saved_cuts = cuts.len();
            let proposal =
                probe.program(anchor, cuts, &make, Some(&mut step), standalone_smoothing);
            let mut trial = match proposal {
                Err(e) if e.kind() == SolverFailure && *spent < budget && trust.damping < 1. => {
                    cuts.truncate(saved_cuts);
                    predictor = PredictorPolicy::StandardOnly;
                    trust.dampen();
                    continue;
                }
                result => Trial::verify(&step, result?)?,
            };
            // A near-stationary step can raise the repriced loss slightly. It still
            // certifies convergence at the accepted surface even if we reject the step.
            let converged = trial.converged(tol, n);
            if trust.accepted.is_some() && !converged {
                trial.accelerate(&step, &make, None);
            }
            predictor = predictor.next_program(step.predictor, trust.accepts(&trial));
            trust.consider(trial, tol, n);
            if trust.checked >= 2 && converged {
                return Ok(trust.finish());
            }
        }
        bail!(UnfoldError::solver_failure("American SQP did not converge"))
    };
    // Restart from the pilot with tick scaling, retaining the shared pass budget.
    let result = match attempt(false, cuts, &mut spent) {
        Err(e) if e.kind() == SolverFailure && budget - spent >= 2 => {
            cuts.truncate(saved);
            attempt(true, cuts, &mut spent)?
        }
        other => other?,
    };
    Ok((result, spent))
}

struct Trial {
    candidate: Accepted,
    funding_prior: Option<step::FundingPrior>,
    dividend_prior: Option<step::DividendPrior>,
    active_basis: bool,
    change: f64,
    residual: f64,
    predicted: f64,
    gradient: f64,
    // Measured on the ordinary step, before any secant extrapolation.
    damping_limited: bool,
}

impl Trial {
    // A quadratic retains this share of its maximum reduction within
    // half a minimizer of the optimum.
    const AGREEMENT: f64 = 0.75;
    // Stay inside the 1.5 boundary so even an exact quadratic clears the strict agreement test.
    const OUTER_FACTOR: f64 = 1.45;

    fn verify(
        step: &Step<'_>,
        (surface, status, mut cache): (Surface, SolverStatus, TerminalPrices),
    ) -> Result<Self> {
        let (change, residual) = step.verify(&surface, &mut cache)?;
        let (predicted, gradient) = (step.model.predicted, step.model.gradient);
        if ![change, residual, predicted, gradient]
            .into_iter()
            .all(f64::is_finite)
        {
            bail!(UnfoldError::solver_failure("nonfinite American trial"));
        }
        Ok(Self {
            candidate: Accepted {
                surface,
                status,
                cache,
                basis: step.model.next_basis,
            },
            funding_prior: step.model.funding_prior.clone(),
            dividend_prior: step.model.dividend_prior.clone(),
            active_basis: step.model.active_basis,
            change,
            residual,
            predicted,
            gradient,
            damping_limited: predicted < 0.
                && change <= Self::AGREEMENT * predicted
                && step.model.damping_work > -0.5 * predicted,
        })
    }

    // Fit a line quadratic to the slope and repriced change. With
    // nonpositive curvature only the feasibility and step caps bound
    // the search. Always reprice before adopting a different step.
    fn accelerate(
        &mut self,
        step: &Step<'_>,
        make: &impl Fn(SplineSolution, CarryCurve) -> Surface,
        outer: Option<f64>,
    ) {
        let slope = step.model.slope;
        if step.damping > Trust::INITIAL
            || self.predicted >= 0.
            || self.change >= 0.
            || !slope.is_finite()
            || slope >= self.predicted
        {
            return;
        }
        let curvature = 1. - self.change / slope;
        let optimum = if curvature <= f64::EPSILON.sqrt() {
            4.
        } else {
            (0.5 / curvature).min(4.)
        };
        // The outer weights can keep moving even when the frozen QP is exact.
        let outer = outer.filter(|_| self.change <= Self::AGREEMENT * self.predicted);
        // A futures block can oscillate across a minimum while
        // decreasing the loss on every pass. Only shorten the step
        // if it improves on the feasible full step.
        let (alpha, limit) = if step.spot.is_none()
            && optimum < 1.
            && self.change > Self::AGREEMENT * self.predicted
        {
            (optimum, self.change)
        } else {
            let (target, limit) = match outer {
                Some(a) => (
                    a.min(Self::OUTER_FACTOR * optimum),
                    Self::AGREEMENT * self.change,
                ),
                None => {
                    let ratio = self.change / self.predicted;
                    if !(ratio > 1.15 || (self.damping_limited && ratio >= 0.85)) {
                        return;
                    }
                    (optimum, self.change)
                }
            };
            let alpha = target.min(4.).min(0.98 * step.model.max_extrapolation);
            if alpha <= 1.05 {
                return;
            }
            (alpha, limit)
        };
        if let Ok(Some(ext)) = step.extrapolate(&self.candidate.surface, alpha, make) {
            if ext.change.is_finite() && ext.residual.is_finite() && ext.change < limit {
                self.adopt(ext);
            }
        }
    }

    fn adopt(&mut self, ext: step::Extrapolated) {
        self.candidate.surface = ext.surface;
        self.candidate.basis = ext.basis;
        self.candidate.cache = ext.cache;
        self.change = ext.change;
        self.residual = ext.residual;
    }

    // A genuine stopping-policy switch can leave a nonzero one-sided
    // gradient at a minimum. Bisect a rejected direction until an interior
    // feasible point beats both endpoints under the same frozen weights.
    // Success means progress along this line only, never stationarity.
    fn bracket(
        &mut self,
        step: &Step<'_>,
        make: &impl Fn(SplineSolution, CarryCurve) -> Surface,
        tol: f64,
        n: f64,
    ) -> bool {
        // Bisection can make the improvement along any one direction
        // arbitrarily small. Keep the full QP's improvement check.
        let budget = 0.5 * tol.powi(2) * n;
        if !step.model.slope.is_finite()
            || !self.small_step(tol, n)
            || self.gradient < tol * n.sqrt()
            || self.predicted >= 0.
            || self.change <= 0.
        {
            return false;
        }
        let (mut alpha, mut right, mut distance) = (1., self.change, self.residual);
        loop {
            alpha *= 0.5;
            let Ok(Some(mid)) = step.extrapolate(&self.candidate.surface, alpha, make) else {
                break;
            };
            if !mid.change.is_finite() || !mid.residual.is_finite() {
                break;
            }
            if mid.change < 0. {
                if right - mid.change > budget
                    || alpha * step.model.slope.abs() > budget
                    || distance + mid.residual >= tol
                {
                    break;
                }
                self.adopt(mid);
                return true;
            }
            if mid.residual <= step.probe.cfg.solver_tol
                || alpha * self.residual <= step.probe.cfg.solver_tol
            {
                break;
            }
            right = mid.change;
            distance = mid.residual;
        }
        false
    }

    fn small_step(&self, tol: f64, n: f64) -> bool {
        self.residual < tol && self.predicted.abs() <= 0.5 * tol.powi(2) * n
    }

    fn converged(&self, tol: f64, n: f64) -> bool {
        self.residual < tol && self.stationary(tol, n)
    }

    fn stationary(&self, tol: f64, n: f64) -> bool {
        self.predicted.abs() <= 0.5 * tol.powi(2) * n && self.gradient < tol * n.sqrt()
    }
}

fn initial_predictor(chain: &PreparedChain<'_>, restart: bool) -> PredictorPolicy {
    if restart || chain.calendar.pairs().is_empty() {
        PredictorPolicy::StandardOnly
    } else {
        PredictorPolicy::Enabled
    }
}

// Replacing the accepted surface drops all of its tangents, including
// after a line search or extrapolation. Warm probes share no state.
struct Iterate {
    fit: Accepted,
    tangents: step::Tangents,
}

struct Trust {
    accepted: Option<Iterate>,
    funding_prior: Option<step::FundingPrior>,
    dividend_prior: Option<step::DividendPrior>,
    basis_active: bool,
    damping: f64,
    floor: f64,
    scaled: bool,
    uphill: bool,
    checked: usize,
    rejected: usize,
}

impl Trust {
    const INITIAL: f64 = 1e-5;
    const NORMAL_FLOOR: f64 = 1e-7;
    const NUMERICAL_FLOOR: f64 = 1e-12;

    fn new(restart: bool) -> Self {
        Self {
            accepted: None,
            funding_prior: None,
            dividend_prior: None,
            basis_active: false,
            damping: if restart { 0.001 } else { Self::INITIAL },
            floor: Self::NORMAL_FLOOR,
            scaled: restart,
            uphill: false,
            checked: 0,
            rejected: 0,
        }
    }

    fn center<'a>(
        &'a self,
        initial: &'a Surface,
        basis: f64,
    ) -> (&'a Surface, f64, Option<&'a step::Tangents>) {
        match &self.accepted {
            Some(a) => (&a.fit.surface, a.fit.basis, Some(&a.tangents)),
            None => (initial, basis, None),
        }
    }

    fn finish(self) -> Accepted {
        self.accepted.expect("first feasible trial is accepted").fit
    }

    fn restore_floor(&mut self) {
        self.floor = self.floor.max(Self::NORMAL_FLOOR);
        self.damping = self.damping.max(self.floor);
    }

    fn dampen(&mut self) {
        self.damping = (self.damping * 30.).max(0.001);
        self.restore_floor();
    }

    // After repeated rejections, retain the stability floor while the
    // model is stationary. Only repriced movement prevents convergence
    // then, and releasing the floor would enlarge that movement again.
    fn accepted_step(&mut self, limited: bool, stationary: bool) {
        let next = self.damping * 0.4;
        if limited && self.damping == self.floor && (self.rejected < 2 || !stationary) {
            self.floor = next.max(Self::NUMERICAL_FLOOR);
        }
        self.damping = next.max(self.floor);
    }

    // The pilot may violate calendar constraints. After the first feasible
    // step, require improvement under exact tree repricing.
    fn accepts(&self, trial: &Trial) -> bool {
        self.accepted.is_none() || trial.change <= 0.
    }

    fn consider(&mut self, trial: Trial, tol: f64, n: f64) {
        self.checked += 1;
        self.scaled |= self.uphill && trial.predicted > 0.;
        self.uphill = trial.predicted > 0.;
        if self.accepts(&trial) {
            self.accepted_step(trial.damping_limited, trial.stationary(tol, n));
            if self.funding_prior.is_none() {
                self.funding_prior = trial.funding_prior;
            }
            if self.dividend_prior.is_none() {
                self.dividend_prior = trial.dividend_prior;
            }
            self.basis_active |= trial.active_basis;
            self.accepted = Some(Iterate {
                tangents: step::Tangents::new(&trial.candidate.surface),
                fit: trial.candidate,
            });
        } else {
            self.rejected += 1;
            if self.rejected >= 2 {
                self.floor = self.floor.max(self.damping * 2.);
            }
            self.dampen();
        }
    }
}

#[cfg(test)]
mod tests;
