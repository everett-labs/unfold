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

mod seed;
mod spot;
mod step;
mod weights;

use exn::bail;
use unfold_math::BinaryScale;
use unfold_math::clamp_to;
use unfold_math::median;

use crate::book::Contrast;
use crate::calibrate::AmericanConfig;
use crate::calibrate::SplineConfig;
use crate::calibrate::american::seed::SpotAnchor;
use crate::calibrate::american::seed::supported_term;
use crate::calibrate::american::spot::fit as spot_fit;
use crate::calibrate::american::step::DividendPrior;
use crate::calibrate::american::step::Extrapolated;
use crate::calibrate::american::step::FundingPrior;
use crate::calibrate::american::step::Tangents;
use crate::calibrate::american::step::Variables;
use crate::calibrate::american::weights::reliability;
use crate::calibrate::american::weights::standalone_smoothing;
use crate::calibrate::candidate::Candidate;
use crate::calibrate::probe::CalendarCut;
use crate::calibrate::probe::Probe;
use crate::calibrate::qp::PredictorPolicy;
use crate::calibrate::quotes::Smoothing;
use crate::calibrate::quotes::listed_ranges;
use crate::contract::ContractSpec;
use crate::contract::QuoteSelection;
use crate::contract::ResolvedQuoteSelection;
use crate::ir::carry::Carry;
use crate::ir::carry::DividendSchedule;
use crate::ir::chain::DeliveryGroup;
use crate::ir::chain::DeliveryGroupId;
use crate::ir::chain::PreparedChain;
use crate::ir::chain::PreparedRateCurve;
use crate::ir::spline::ExpirySpline;
use crate::ir::surface::FittedSurface;
use crate::pricing::american::validate_trace;
use crate::pricing::calendar::CalendarPricers;
use crate::pricing::calendar::check_american_calendar;
use crate::pricing::carry::DiscountBounds;
use crate::pricing::carry::ExercisePlateau;
use crate::pricing::carry::ForwardCurve;
use crate::pricing::carry::LinearCarry;
use crate::pricing::carry::LinearUnderlying;
use crate::pricing::carry::Publication;
use crate::pricing::carry::RATE_DEADBAND;
use crate::pricing::carry::linear_curve;
use crate::pricing::carry::rate_bounds;
use crate::pricing::carry::rate_floor;
use crate::pricing::clock::Anchor;
use crate::pricing::pricer::TerminalPrices;
use crate::support::error::ErrorKind::SolverFailure;
use crate::support::error::Result;
use crate::support::error::ResultContextExt;
use crate::support::error::SolverStatus;
use crate::support::error::UnfoldError;

#[derive(Clone)]
pub(crate) struct AmericanFitConfig {
    pub(crate) quote_selection: QuoteSelection,
    pub(crate) allow_negative_rates: bool,
    pub(crate) max_rate: f64,
    pub(crate) american: AmericanConfig,
    pub(crate) spline: SplineConfig,
}

impl AmericanFitConfig {
    fn rate_bounds(&self, spec: ContractSpec, published: bool) -> (f64, f64) {
        rate_bounds(
            rate_floor(self.allow_negative_rates),
            self.max_rate,
            spec,
            published,
        )
    }

    fn discount_bounds(
        &self,
        spec: ContractSpec,
        t: f64,
        published: bool,
    ) -> Result<DiscountBounds> {
        DiscountBounds::try_new(self.rate_bounds(spec, published), t)
    }
}

/// Borrowed initial carry curve and exercise plateaus passed into direct American calibration.
pub(crate) struct AmericanSeed<'a> {
    pub(crate) carry: &'a Carry,
    pub(crate) plateaus: &'a [ExercisePlateau],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum CashPolicy {
    #[default]
    Joint,
    NoPayments,
}

pub(crate) struct AmericanFit {
    pub(crate) surface: FittedSurface,
    pub(crate) status: SolverStatus,
    pub(crate) cache: TerminalPrices,
    pub(crate) passes: usize,
}

pub(crate) struct AmericanSolver<'a> {
    cfg: &'a AmericanFitConfig,
}

impl<'a> AmericanSolver<'a> {
    pub(crate) fn new(cfg: &'a AmericanFitConfig) -> Self {
        Self { cfg }
    }

    pub(crate) fn fit(
        &self,
        listed: &PreparedChain<'_>,
        chain: &PreparedChain<'_>,
        seed: AmericanSeed<'_>,
        selection: &[ResolvedQuoteSelection],
        anchor: Option<Anchor<'_>>,
        cash_policy: CashPolicy,
    ) -> Result<AmericanFit> {
        let cfg = self.cfg;
        validate_trace(cfg.american.min_tree_steps)?;
        let raw = seed.carry;
        let mut bounds = chain
            .expiries
            .iter()
            .map(|e| {
                cfg.discount_bounds(chain.spec, e.maturity, e.public_forward.is_some())
                    .at_expiries([e.input_index])
            })
            .collect::<Result<Vec<_>>>()?;
        if !cfg.allow_negative_rates {
            propagate_bounds(&mut bounds)?;
        }

        if !chain.spec.is_futures() {
            let (fit, passes) =
                spot_fit(chain, seed, cfg, selection, &bounds, anchor, cash_policy)?;
            return Ok(fit.into_american_fit(listed, passes));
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
            let options = BlockOptions {
                fixed_curve_shift,
                calendar_limit,
                anchor,
            };
            let (fit, passes) =
                FuturesBlock::new(probe, cfg, selection, bounds, options)?.solve()?;
            return Ok(fit.into_american_fit(listed, passes));
        }

        let mut solver = DeliverySolver {
            listed,
            chain,
            raw,
            cfg,
            selection,
            anchor,
            initial_bounds: &bounds,
            bounds: bounds.clone(),
            calendar_limit,
            deliveries: Vec::with_capacity(groups.len()),
        };
        solver.solve_all()?;
        solver.recertify_calendar()?;
        solver.into_fit()
    }

    pub(crate) fn supported_term(chain: &PreparedChain<'_>, base: &Carry) -> bool {
        supported_term(chain, base)
    }
}

pub(super) struct Step<'a> {
    calendar_limit: Option<CalendarLimit>,
    spot: Option<SpotMode<'a>>,
    predictor: PredictorPolicy,
    tangents: Option<&'a Tangents>,
    cuts: CutStatus,
    current: &'a Candidate,
    reliability: &'a [f64],
    dynamic_weights: Option<DynamicWeights<'a>>,
    probe: &'a Probe<'a>,
    bounds: &'a [DiscountBounds],
    cfg: &'a AmericanFitConfig,
    selected: &'a [bool],
    damping: f64,
    scaled: bool,
    basis: f64,
    basis_active: bool,
    funding_prior: Option<&'a FundingPrior>,
    dividend_prior: Option<&'a DividendPrior>,
    fixed_curve_shift: Option<f64>,
    model: Variables<'a>,
}

impl Step<'_> {
    pub(super) fn current(&self) -> &Candidate {
        self.current
    }

    pub(super) fn predictor(&self) -> PredictorPolicy {
        self.predictor
    }

    pub(super) fn set_predictor(&mut self, predictor: PredictorPolicy) {
        self.predictor = predictor;
    }

    pub(super) fn damping(&self) -> f64 {
        self.damping
    }

    pub(super) fn mark_cuts_exhausted(&mut self) {
        self.cuts.exhausted = true;
    }

    pub(super) fn mark_widespread_cuts(&mut self) {
        self.cuts.widespread = true;
    }
}

// A nonincreasing curve must satisfy every earlier upper and later lower bound.
fn propagate_bounds(bounds: &mut [DiscountBounds]) -> Result<()> {
    DiscountBounds::propagate_monotone(bounds)
}

// Apply an optional parallel shift to a legal-bounds-clamped external zero rate.
// Clamping before shifting keeps Pass 1 shift measurement and Pass 2 / Step
// shifted targets consistent even when the external curve lies outside rate_bounds.
fn shifted_curve_rate(
    curve: &PreparedRateCurve,
    t: f64,
    (min_r, max_r): (f64, f64),
    shift: f64,
) -> f64 {
    clamp_to(
        clamp_to(curve.zero_rate(t), min_r, max_r) + shift,
        min_r,
        max_r,
    )
}

fn trial_carry(
    carry: &Carry,
    chain: &PreparedChain<'_>,
    spot: f64,
    f: Vec<f64>,
    d: Vec<f64>,
    steps: Vec<f64>,
) -> Result<Carry> {
    trial_curve(carry, chain, spot, f, d, steps, Publication::Threshold)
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
    contrast: &'a [Vec<Contrast>],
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
    fn for_futures(chain: &PreparedChain<'_>, raw: &Carry, cfg: &SplineConfig) -> Option<Self> {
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

    fn including(self, carry: &Carry) -> Self {
        Self {
            scale: self.scale.min(CalendarPricers::scale(carry)),
            ..self
        }
    }

    fn tolerance(self) -> f64 {
        CalendarPricers::tolerance(self.scale, self.tick, CalendarPricers::DEFAULT_TOLERANCE)
    }
}

#[derive(Clone, Copy, Default)]
struct CutStatus {
    exhausted: bool,
    widespread: bool,
}

struct Accepted {
    surface: Candidate,
    status: SolverStatus,
    cache: TerminalPrices,
    basis: f64,
}

impl Accepted {
    fn into_american_fit(mut self, listed: &PreparedChain<'_>, passes: usize) -> AmericanFit {
        let ranges = listed_ranges(
            self.surface.carry(),
            listed,
            &self.surface.data.quote_selection,
        );
        self.surface.set_listed_ranges(ranges);
        AmericanFit {
            surface: self.surface.data,
            status: self.status,
            cache: self.cache,
            passes,
        }
    }
}

const RATE_INFO_THRESHOLD: f64 = 1.0;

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

struct DeliverySolver<'a> {
    listed: &'a PreparedChain<'a>,
    chain: &'a PreparedChain<'a>,
    raw: &'a Carry,
    cfg: &'a AmericanFitConfig,
    selection: &'a [ResolvedQuoteSelection],
    anchor: Option<Anchor<'a>>,
    initial_bounds: &'a [DiscountBounds],
    bounds: Vec<DiscountBounds>,
    calendar_limit: Option<CalendarLimit>,
    deliveries: Vec<SolvedDelivery>,
}

impl DeliverySolver<'_> {
    fn solve_all(&mut self) -> Result<()> {
        let groups = self.chain.calendar.groups();
        let Some(curve) = self.chain.rate_curve.as_ref() else {
            for group in groups {
                self.solve_initial(group, None)?;
            }
            return Ok(());
        };
        let info: Vec<f64> = (0..self.chain.expiries.len())
            .map(|j| expiry_rate_info(self.chain, j, self.raw.d[j]))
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
        let chain_shift = self.solve_well_identified(curve, &info, &well_identified)?;
        // Pass 2: anchor under-identified deliveries directly to the shifted curve
        // (including Some(0.0) when Pass 1 agreed with the external curve).
        for group in under_identified {
            self.solve_initial(group, Some(chain_shift))?;
        }
        Ok(())
    }

    fn solve_well_identified(
        &mut self,
        curve: &PreparedRateCurve,
        info: &[f64],
        groups: &[&DeliveryGroup],
    ) -> Result<f64> {
        let mut votes = [0usize; 2];
        let mut gaps = Vec::new();
        for &group in groups {
            let indices = group.expiries();
            let solved = self.solve_initial(group, None)?;
            for (&j, s) in indices.iter().zip(solved) {
                if info[j] <= RATE_INFO_THRESHOLD || s.d <= s.lo + 1e-7 || s.d >= s.hi - 1e-7 {
                    continue;
                }
                let t = self.chain.expiries[j].maturity;
                let published = self.chain.expiries[j].public_forward.is_some();
                let rate_bounds = self.cfg.rate_bounds(self.chain.spec, published);
                let z = shifted_curve_rate(curve, t, rate_bounds, 0.0);
                let gap = -s.d.ln() / t - z;
                if gap.abs() > RATE_DEADBAND {
                    votes[usize::from(gap > 0.0)] += 1;
                    gaps.push(gap);
                }
            }
        }
        if votes[0].max(votes[1]) >= 3 && votes[0].min(votes[1]) == 0 {
            Ok(median(&mut gaps))
        } else {
            Ok(0.0)
        }
    }

    fn solve_initial(
        &mut self,
        group: &DeliveryGroup,
        fixed_curve_shift: Option<f64>,
    ) -> Result<Vec<SolvedDiscount>> {
        let (delivery, discounts) = self.solve_group(group, fixed_curve_shift, 0)?;
        self.deliveries.push(delivery);
        Ok(discounts)
    }

    fn refit_delivery(
        &mut self,
        group: &DeliveryGroup,
        fixed_curve_shift: Option<f64>,
        spent: usize,
    ) -> Result<SolvedDelivery> {
        let remaining = self.remaining_config(group, spent)?;
        // Free only this delivery. The other fitted discounts still
        // constrain it on both sides, including interleaved expiries.
        self.release_bounds(group.expiries())?;
        let (delivery, _) = self.solve_group_with(group, &remaining, fixed_curve_shift, spent)?;
        Ok(delivery)
    }

    fn solve_group(
        &mut self,
        group: &DeliveryGroup,
        fixed_curve_shift: Option<f64>,
        spent: usize,
    ) -> Result<(SolvedDelivery, Vec<SolvedDiscount>)> {
        let remaining = self.remaining_config(group, spent)?;
        self.solve_group_with(group, &remaining, fixed_curve_shift, spent)
    }

    fn remaining_config(&self, group: &DeliveryGroup, spent: usize) -> Result<AmericanFitConfig> {
        let mut remaining = self.cfg.clone();
        remaining.american.max_iterations -= spent;
        if remaining.american.max_iterations < 2 {
            bail!(
                UnfoldError::solver_failure("insufficient updates for American SQP convergence")
                    .with_expiry_indices(group.input_indices(self.chain))
            );
        }
        Ok(remaining)
    }

    fn solve_group_with(
        &mut self,
        group: &DeliveryGroup,
        remaining: &AmericanFitConfig,
        fixed_curve_shift: Option<f64>,
        spent: usize,
    ) -> Result<(SolvedDelivery, Vec<SolvedDiscount>)> {
        let indices = group.expiries();
        let local = self.chain.delivery_block(group.id());
        let initial = delivery_carry(self.raw, &local, indices)?;
        let select: Vec<_> = indices.iter().map(|&j| self.selection[j]).collect();
        let limits: Vec<DiscountBounds> = indices.iter().map(|&j| self.bounds[j]).collect();
        let probe = Probe::fit(
            &local,
            &initial,
            self.cfg.quote_selection,
            &self.cfg.spline,
            &select,
        )?;
        let options = BlockOptions {
            fixed_curve_shift,
            calendar_limit: self.calendar_limit,
            anchor: self.anchor,
        };
        let (fit, n) =
            FuturesBlock::new(probe, remaining, &select, limits.clone(), options)?.solve()?;
        let carry = fit.surface.carry();
        let certified_tolerance = if indices.len() > 1 {
            self.calendar_limit = self.calendar_limit.map(|current| current.including(carry));
            self.calendar_limit.map(CalendarLimit::tolerance)
        } else {
            None
        };
        let solved: Vec<SolvedDiscount> = carry
            .d
            .iter()
            .zip(limits)
            .map(|(&dj, b)| SolvedDiscount {
                d: dj,
                lo: b.lo(),
                hi: b.hi(),
            })
            .collect();
        self.pin_bounds(indices, &carry.d)?;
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
    }

    fn release_bounds(&mut self, indices: &[usize]) -> Result<()> {
        for &j in indices {
            self.bounds[j] = self.initial_bounds[j];
        }
        if !self.cfg.allow_negative_rates {
            propagate_bounds(&mut self.bounds)?;
        }
        Ok(())
    }

    fn pin_bounds(&mut self, indices: &[usize], discounts: &[f64]) -> Result<()> {
        for (&j, &d) in indices.iter().zip(discounts) {
            self.bounds[j] = DiscountBounds::point(d)?;
        }
        if !self.cfg.allow_negative_rates {
            propagate_bounds(&mut self.bounds)?;
        }
        Ok(())
    }

    // A later solve can tighten an earlier delivery's tolerance. Check
    // its cached prices first and spend only its own budget on a violation.
    fn recertify_calendar(&mut self) -> Result<()> {
        'certify: while let Some(limit) = self.calendar_limit {
            let tolerance = limit.tolerance();
            for idx in 0..self.deliveries.len() {
                let delivery = &mut self.deliveries[idx];
                if delivery
                    .certified_tolerance
                    .is_none_or(|prior| tolerance >= prior)
                {
                    continue;
                }
                let local = self.listed.delivery_block(delivery.group);
                let check = check_american_calendar(
                    delivery.fit.surface.pricing(),
                    Some(&local),
                    tolerance,
                    Some(&mut delivery.fit.cache),
                )?;
                if check.passed == Some(false) {
                    let group = self.chain.calendar.group(delivery.group);
                    let (fixed_curve_shift, spent) = (delivery.fixed_curve_shift, delivery.spent);
                    let updated = self.refit_delivery(group, fixed_curve_shift, spent)?;
                    self.deliveries[idx] = updated;
                    // The refitted forward may itself have tightened the limit.
                    continue 'certify;
                }
                delivery.certified_tolerance = Some(tolerance);
            }
            break;
        }
        Ok(())
    }

    // Merge only final solutions and their matching terminal trees.
    fn into_fit(self) -> Result<AmericanFit> {
        let (mut f, mut d) = (self.raw.f.clone(), self.raw.d.clone());
        let mut cache = TerminalPrices::default();
        let mut slices = vec![None; f.len()];
        let (mut status, mut passes) = (SolverStatus::Solved, 0);
        for delivery in self.deliveries {
            let indices = self.chain.calendar.group(delivery.group).expiries();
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
            for (&j, slice) in indices.iter().zip(sol) {
                slices[j] = Some(slice);
            }
        }
        let carry = trial_carry(self.raw, self.chain, self.raw.s0, f, d, vec![])?;
        let slices = slices
            .into_iter()
            .map(|s| {
                s.ok_or_else(|| {
                    exn::Exn::new(UnfoldError::solver_failure("missing delivery spline slice"))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut surface = Candidate::new(
            slices,
            carry,
            self.selection.to_vec(),
            self.cfg.american.min_tree_steps,
            self.cfg.spline.solver_tol,
        );
        let ranges = listed_ranges(surface.carry(), self.listed, &surface.data.quote_selection);
        surface.set_listed_ranges(ranges);
        Ok(AmericanFit {
            surface: surface.data,
            status,
            cache,
            passes,
        })
    }
}

// Measure an expiry's discount-rate Fisher information strictly from strike spans
// and spread widths (no C - P midpoints, avoiding American early-exercise bias).
fn expiry_rate_info(chain: &PreparedChain<'_>, j: usize, raw_d: f64) -> f64 {
    let t = chain.expiries[j].maturity;
    let mut valid = Vec::new();
    for p in &chain.pairs[j] {
        let (c, put) = (&chain.rows[p.call], &chain.rows[p.put]);
        let (Some(sc), Some(sp)) = (c.raw_spread(), put.raw_spread()) else {
            continue;
        };
        let lower = sc.bid.0 - sp.ask.0;
        let upper = sc.ask.0 - sp.bid.0;
        if lower <= upper {
            valid.push((p.strike, c.tick + put.tick, upper - lower));
        }
    }
    if valid.len() < 2 {
        return 0.0;
    }

    let unit = BinaryScale::from_max(valid.iter().map(|&(strike, ..)| strike));
    let mut s0 = 0.0;
    let mut sk = 0.0;
    let mut obs = Vec::with_capacity(valid.len());
    for (strike, ticks, width) in valid {
        let k = unit.normalize(strike);
        let noise = unit
            .normalize(ticks)
            .hypot(0.5 * unit.normalize(width))
            .max(1e-12);
        let prec = 1.0 / (noise * noise);
        s0 += prec;
        sk += prec * k;
        obs.push((k, prec));
    }

    if obs.len() < 2 || s0 <= 0.0 {
        return 0.0;
    }

    let k_bar = sk / s0;
    let info_d: f64 = obs
        .iter()
        .map(|&(k, prec)| prec * (k - k_bar).powi(2))
        .sum();
    let dt = t * RATE_DEADBAND * raw_d;
    info_d * dt * dt
}

#[derive(Clone, Copy)]
struct BlockOptions<'a> {
    fixed_curve_shift: Option<f64>,
    calendar_limit: Option<CalendarLimit>,
    anchor: Option<Anchor<'a>>,
}

struct FuturesBlock<'a> {
    probe: Probe<'a>,
    cfg: &'a AmericanFitConfig,
    selection: &'a [ResolvedQuoteSelection],
    bounds: Vec<DiscountBounds>,
    options: BlockOptions<'a>,
    selected: Vec<bool>,
    pilot: Candidate,
    standalone_smoothing: Option<Smoothing>,
    reliability: Vec<f64>,
}

impl<'a> FuturesBlock<'a> {
    fn new(
        probe: Probe<'a>,
        cfg: &'a AmericanFitConfig,
        selection: &'a [ResolvedQuoteSelection],
        mut bounds: Vec<DiscountBounds>,
        options: BlockOptions<'a>,
    ) -> Result<Self> {
        let chain = probe.chain;
        pin_unpaired_published_discounts(
            chain,
            &probe.carry.d,
            cfg,
            options.fixed_curve_shift,
            &mut bounds,
        )?;
        let selected = chain.selected_rows(&probe.carry.f, cfg.quote_selection);
        let pilot = Candidate::new(
            probe.solution(),
            probe.carry.clone(),
            selection.to_vec(),
            cfg.american.min_tree_steps,
            cfg.spline.solver_tol,
        );
        let standalone_smoothing = (chain.expiries.len() == 1 && cfg.spline.density_smooth > 0.)
            .then(|| {
                standalone_smoothing(
                    chain,
                    &probe.observations[0],
                    &cfg.spline,
                    &pilot,
                    &selected,
                    false,
                )
            })
            .transpose()?;
        let reliability = reliability(chain, &cfg.spline, &pilot, &selected, &[])?;
        Ok(Self {
            probe,
            cfg,
            selection,
            bounds,
            options,
            selected,
            pilot,
            standalone_smoothing,
            reliability,
        })
    }

    fn make_surface(&self, solution: Vec<ExpirySpline>, carry: Carry) -> Candidate {
        Candidate::new(
            solution,
            carry,
            self.selection.to_vec(),
            self.cfg.american.min_tree_steps,
            self.cfg.spline.solver_tol,
        )
    }

    fn step<'b>(&'b self, trust: &'b Trust, predictor: PredictorPolicy) -> Step<'b> {
        let (current, basis, tangents) = trust.center(&self.pilot, 0.);
        Step {
            calendar_limit: self.options.calendar_limit,
            spot: None,
            predictor,
            tangents,
            cuts: CutStatus::default(),
            current,
            reliability: &self.reliability,
            dynamic_weights: None,
            probe: &self.probe,
            bounds: &self.bounds,
            cfg: self.cfg,
            selected: &self.selected,
            damping: trust.damping,
            scaled: trust.scaled,
            basis,
            basis_active: trust.basis_active,
            funding_prior: trust.funding_prior.as_ref(),
            dividend_prior: trust.dividend_prior.as_ref(),
            fixed_curve_shift: self.options.fixed_curve_shift,
            model: Default::default(),
        }
    }

    fn attempt(
        &self,
        restart: bool,
        cuts: &mut Vec<CalendarCut>,
        spent: &mut usize,
    ) -> Result<Accepted> {
        let tol = self.cfg.american.tolerance_ticks;
        let n = self.selected.iter().filter(|&&s| s).count() as f64;
        let budget = self.cfg.american.max_iterations;
        let make = |s, c| self.make_surface(s, c);
        let mut trust = Trust::new(restart);
        let mut predictor = initial_predictor(self.probe.chain, restart);
        while *spent < budget {
            if !restart && trust.scaled && trust.damping > 1. / f64::EPSILON.sqrt() {
                break;
            }
            *spent += 1;
            let mut step = self.step(&trust, predictor);
            let saved_cuts = cuts.len();
            let proposal = self.probe.program(
                self.options.anchor,
                cuts,
                &make,
                Some(&mut step),
                self.standalone_smoothing,
            );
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
                return trust.finish();
            }
        }
        bail!(UnfoldError::solver_failure("American SQP did not converge"))
    }

    fn solve(&self) -> Result<(Accepted, usize)> {
        let mut cuts = Vec::new();
        let mut spent = 0;
        // Restart from the pilot with tick scaling, retaining the shared pass budget.
        let result = match self.attempt(false, &mut cuts, &mut spent) {
            Err(e)
                if e.kind() == SolverFailure && self.cfg.american.max_iterations - spent >= 2 =>
            {
                cuts.clear();
                self.attempt(true, &mut cuts, &mut spent)?
            }
            other => other?,
        };
        Ok((result, spent))
    }
}

// Without parity evidence, pin a published expiry's discount to its
// initial estimate (or shifted rate curve in Pass 2) within the interval left
// by earlier deliveries.
fn pin_unpaired_published_discounts(
    chain: &PreparedChain<'_>,
    initial_discounts: &[f64],
    cfg: &AmericanFitConfig,
    fixed_curve_shift: Option<f64>,
    bounds: &mut [DiscountBounds],
) -> Result<()> {
    for (j, e) in chain.expiries.iter().enumerate() {
        let paired = chain.pairs[j]
            .iter()
            .any(|p| chain.has_parity_pair(&chain.rows[p.call]));
        if e.public_forward.is_some() && !paired {
            let target = match (chain.rate_curve.as_ref(), fixed_curve_shift) {
                (Some(curve), Some(shift)) => {
                    let rate_bounds = cfg.rate_bounds(chain.spec, true);
                    let z = shifted_curve_rate(curve, e.maturity, rate_bounds, shift);
                    (-z * e.maturity).exp()
                }
                _ => initial_discounts[j],
            };
            let fixed = bounds[j].clamp(target);
            bounds[j] = DiscountBounds::point(fixed)?;
            if !cfg.allow_negative_rates {
                propagate_bounds(bounds)?;
            }
        }
    }
    Ok(())
}

struct Trial {
    candidate: Accepted,
    funding_prior: Option<FundingPrior>,
    dividend_prior: Option<DividendPrior>,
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
        (surface, status, mut cache): (Candidate, SolverStatus, TerminalPrices),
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
        make: &impl Fn(Vec<ExpirySpline>, Carry) -> Candidate,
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

    fn adopt(&mut self, ext: Extrapolated) {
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
        make: &impl Fn(Vec<ExpirySpline>, Carry) -> Candidate,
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
    tangents: Tangents,
}

#[derive(Clone, Copy)]
enum AcceptedStep {
    Unconstrained,
    Limited { stationary: bool },
}

struct Trust {
    accepted: Option<Iterate>,
    funding_prior: Option<FundingPrior>,
    dividend_prior: Option<DividendPrior>,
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
        initial: &'a Candidate,
        basis: f64,
    ) -> (&'a Candidate, f64, Option<&'a Tangents>) {
        match &self.accepted {
            Some(a) => (&a.fit.surface, a.fit.basis, Some(&a.tangents)),
            None => (initial, basis, None),
        }
    }

    fn finish(self) -> Result<Accepted> {
        self.accepted
            .map(|accepted| accepted.fit)
            .ok_or_else(|| exn::Exn::new(UnfoldError::solver_failure("no feasible trial accepted")))
    }

    fn restart_scaled(&mut self) {
        self.scaled = true;
        self.damping = 0.001;
        self.floor = Self::NORMAL_FLOOR;
        self.rejected = 0;
    }

    fn raise_floor(&mut self, floor: f64) {
        self.floor = self.floor.max(floor);
    }

    fn restore_floor(&mut self) {
        self.raise_floor(Self::NORMAL_FLOOR);
        self.damping = self.damping.max(self.floor);
    }

    fn dampen(&mut self) {
        self.damping = (self.damping * 30.).max(0.001);
        self.restore_floor();
    }

    // After repeated rejections, retain the stability floor while the
    // model is stationary. Only repriced movement prevents convergence
    // then, and releasing the floor would enlarge that movement again.
    fn accepted_step(&mut self, step: AcceptedStep) {
        let next = self.damping * 0.4;
        if matches!(
            step,
            AcceptedStep::Limited { stationary }
                if self.damping == self.floor && (self.rejected < 2 || !stationary)
        ) {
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
            let step = if trial.damping_limited {
                AcceptedStep::Limited {
                    stationary: trial.stationary(tol, n),
                }
            } else {
                AcceptedStep::Unconstrained
            };
            self.accepted_step(step);
            if self.funding_prior.is_none() {
                self.funding_prior = trial.funding_prior;
            }
            if self.dividend_prior.is_none() {
                self.dividend_prior = trial.dividend_prior;
            }
            self.basis_active |= trial.active_basis;
            self.accepted = Some(Iterate {
                tangents: Tangents::new(&trial.candidate.surface),
                fit: trial.candidate,
            });
        } else {
            self.rejected += 1;
            if self.rejected >= 2 {
                self.raise_floor(self.damping * 2.);
            }
            self.dampen();
        }
    }
}

fn delivery_carry(carry: &Carry, local: &PreparedChain<'_>, indices: &[usize]) -> Result<Carry> {
    let select = |values: &[f64]| indices.iter().map(|&j| values[j]).collect();
    ForwardCurve {
        spec: carry.spec,
        calendar: local.calendar.clone(),
        expiries: indices.iter().map(|&j| carry.expiries[j].clone()).collect(),
        times: select(&carry.times),
        forwards: select(&carry.f),
        sources: indices.iter().map(|&j| carry.sources[j]).collect(),
    }
    .linear(
        indices
            .iter()
            .map(|&j| carry.deliveries[j].clone())
            .collect(),
        select(&carry.d),
        select(&carry.a),
        LinearUnderlying::Futures,
    )
}

fn trial_published(
    carry: &Carry,
    chain: &PreparedChain<'_>,
    spot: f64,
    f: Vec<f64>,
    d: Vec<f64>,
    published_steps: Vec<f64>,
) -> Result<Carry> {
    trial_curve(
        carry,
        chain,
        spot,
        f,
        d,
        published_steps,
        Publication::Frozen,
    )
}

fn try_dividend_pv_steps(carry: &Carry) -> Result<&[f64]> {
    carry
        .dividend_pv_steps()
        .ok_or_else(|| exn::Exn::new(UnfoldError::invalid_input("missing spot dividend schedule")))
}

fn trial_curve(
    carry: &Carry,
    chain: &PreparedChain<'_>,
    spot: f64,
    f: Vec<f64>,
    d: Vec<f64>,
    steps: Vec<f64>,
    publication: Publication,
) -> Result<Carry> {
    let n = carry.times.len();
    if f.len() != n || d.len() != n || chain.expiries.len() != n {
        exn::bail!(UnfoldError::invalid_input(
            "trial carry expiry count mismatch"
        ));
    }
    let prepaid = f.iter().zip(&d).map(|(f, d)| f * d).collect();
    linear_curve(
        chain,
        carry.times.clone(),
        carry.expiries.clone(),
        LinearCarry {
            spot,
            prepaid,
            discounts: d,
            dividend_steps: steps,
        },
        f,
        carry.sources.clone(),
        publication,
    )
}

// Damping uses the continuous solver coordinates. Verification must
// also catch whole events entering or leaving the pricing schedule.
fn dividend_changes(schedule: &DividendSchedule, old: &DividendSchedule, j: usize) -> [f64; 2] {
    [
        schedule.cumulative[j] - old.cumulative[j],
        schedule.published[j] - old.published[j],
    ]
}

#[cfg(test)]
impl AmericanSolver<'_> {
    pub(crate) fn trial_carry(
        carry: &Carry,
        chain: &PreparedChain<'_>,
        spot: f64,
        f: Vec<f64>,
        d: Vec<f64>,
        steps: Vec<f64>,
    ) -> Result<Carry> {
        trial_carry(carry, chain, spot, f, d, steps)
    }
}

#[cfg(test)]
mod tests;
