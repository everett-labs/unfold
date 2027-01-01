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

use std::f64::consts::SQRT_2;

use exn::bail;

use crate::calibrate::american::Accepted;
use crate::calibrate::american::AmericanFitConfig;
use crate::calibrate::american::AmericanSeed;
use crate::calibrate::american::CashPolicy;
use crate::calibrate::american::CutStatus;
use crate::calibrate::american::DIVIDEND_FLOOR_TOL;
use crate::calibrate::american::DividendMode;
use crate::calibrate::american::DynamicWeights;
use crate::calibrate::american::SpotMode;
use crate::calibrate::american::SpotPhase;
use crate::calibrate::american::Step;
use crate::calibrate::american::Trial;
use crate::calibrate::american::Trust;
use crate::calibrate::american::initial_predictor;
use crate::calibrate::american::seed::Seed;
use crate::calibrate::american::seed::SpotAnchor;
use crate::calibrate::american::seed::clamp_feasible;
use crate::calibrate::american::seed::slopes as forward_slopes;
use crate::calibrate::american::seed::spot_seed;
use crate::calibrate::american::seed::supported_term;
use crate::calibrate::american::step::CASH_L1;
use crate::calibrate::american::step::huber;
use crate::calibrate::american::trial_carry;
use crate::calibrate::american::try_dividend_pv_steps;
use crate::calibrate::american::weights::effective_min_tick;
use crate::calibrate::american::weights::reliability as book_reliability;
use crate::calibrate::american::weights::reliable_min_tick;
use crate::calibrate::american::weights::standalone_smoothing as book_standalone_smoothing;
use crate::calibrate::candidate::Candidate;
use crate::calibrate::probe::CalendarCut;
use crate::calibrate::probe::Probe;
use crate::calibrate::qp::PredictorPolicy;
use crate::calibrate::qp::SolveMode;
use crate::calibrate::quotes::Smoothing;
use crate::ir::carry::Carry;
use crate::ir::carry::MIN_PUBLISHED_DIVIDEND_RATIO;
use crate::ir::carry::carry_caps;
use crate::ir::chain::PreparedChain;
use crate::ir::contract::OptionKind;
use crate::ir::contract::ResolvedQuoteSelection;
use crate::ir::spline::SplineSolution;
use crate::prepare::Contrast;
use crate::prepare::contrast as book_contrast;
use crate::prepare::parity as book_parity;
use crate::prepare::selected_rows;
use crate::pricing::american::Anchor;
use crate::pricing::calendar::ContractPricer;
use crate::support::error::ErrorKind::SolverFailure;
use crate::support::error::Result;
use crate::support::error::UnfoldError;
use crate::support::numerics::median;

pub(super) fn fit(
    chain: &PreparedChain<'_>,
    carry_seed: AmericanSeed<'_>,
    cfg: &AmericanFitConfig,
    selection: &[ResolvedQuoteSelection],
    bounds: &[(f64, f64)],
    anchor: Option<Anchor<'_>>,
    cash_policy: CashPolicy,
) -> Result<(Accepted, usize)> {
    let raw = carry_seed.carry;
    let mut seed = spot_seed(chain, carry_seed, cfg, bounds, cash_policy)?;
    let mut cuts = Vec::new();
    let mut spent = 0;
    let attempt = |seed: &Seed, restart, cuts: &mut Vec<CalendarCut>, spent: &mut usize| {
        let driver = Driver::new(chain, cfg, selection, seed, bounds, anchor)?;
        let selected = driver.stage(seed.select(), Start::Pilot, restart, cuts, spent)?;
        let has_selected_dividends = selected
            .surface
            .carry()
            .dividend_pv_steps()
            .is_some_and(|steps| steps.iter().any(|&v| v > 0.));
        if (seed.continuous && !has_selected_dividends)
            || (chain.expiries.len() > 5 && !supported_term(chain, &seed.base))
        {
            return Ok(selected);
        }
        driver.polish(selected, seed, restart, cuts, spent)
    };
    let result = match attempt(&seed, false, &mut cuts, &mut spent) {
        Err(e) if e.kind() == SolverFailure && cfg.american.max_iterations - spent >= 2 => {
            cuts.clear();
            let at = &seed.base;
            let mut d = raw.d.clone();
            let mut f = at.f.clone();
            clamp_feasible(
                at.s0,
                &mut f,
                &mut d,
                &at.times,
                bounds,
                !cfg.allow_negative_rates,
            );
            seed.base = trial_carry(raw, chain, at.s0, f, d, try_dividend_pv_steps(at)?.to_vec())?;
            attempt(&seed, true, &mut cuts, &mut spent)?
        }
        other => other?,
    };
    Ok((result, spent))
}

fn publication_floor(spot: f64) -> f64 {
    (MIN_PUBLISHED_DIVIDEND_RATIO + DIVIDEND_FLOOR_TOL) * spot
}

fn support_at_floor(support: &[Option<f64>], old: &Carry, new: &Carry) -> bool {
    let (Some(before), Some(after)) = (old.dividend_pv_steps(), new.dividend_pv_steps()) else {
        return false;
    };
    support.iter().any(Option::is_some)
        && support.iter().enumerate().all(|(j, event)| {
            event.is_none()
                || (before[j] <= publication_floor(old.s0) && after[j] <= publication_floor(new.s0))
        })
}

enum Start<'a> {
    Pilot,
    Prune(&'a Accepted),
    Fixed(&'a Accepted),
}

struct Driver<'a> {
    probe: Probe<'a>,
    pilot: Candidate,
    cfg: &'a AmericanFitConfig,
    selection: &'a [ResolvedQuoteSelection],
    bounds: &'a [(f64, f64)],
    anchor: Option<Anchor<'a>>,
    spot_anchor: SpotAnchor,
    selected: Vec<bool>,
    standalone_smoothing: Option<Smoothing>,
    reliability: Vec<f64>,
    tick: f64,
    contrast: Vec<Vec<Contrast>>,
    plateau: bool,
    plateau_expiries: &'a [bool],
}

impl<'a> Driver<'a> {
    fn new(
        chain: &'a PreparedChain<'a>,
        cfg: &'a AmericanFitConfig,
        selection: &'a [ResolvedQuoteSelection],
        seed: &'a Seed,
        bounds: &'a [(f64, f64)],
        anchor: Option<Anchor<'a>>,
    ) -> Result<Self> {
        let base = &seed.base;
        let probe = Probe::fit(chain, base, cfg.quote_selection, &cfg.spline, selection)?;
        let pilot = Candidate::new(
            probe.solution(),
            base.clone(),
            chain.spec,
            selection.to_vec(),
            cfg.american.min_tree_steps,
            cfg.spline.solver_tol,
        );
        let selected = selected_rows(chain, &base.f, cfg.quote_selection);
        let standalone_smoothing = (chain.expiries.len() == 1 && cfg.spline.density_smooth > 0.)
            .then(|| {
                book_standalone_smoothing(
                    chain,
                    &probe.observations[0],
                    &cfg.spline,
                    &pilot,
                    &selected,
                    seed.plateau_expiries[0],
                )
            })
            .transpose()?;
        let unanchored_long = chain.expiries.len() > 5
            && seed.anchor == SpotAnchor::Unanchored
            && selection
                .iter()
                .zip(&chain.expiries)
                .all(|(&s, e)| s == ResolvedQuoteSelection::All && e.public_forward.is_none());
        let (reliability, contrast) = if unanchored_long {
            let contrast = (0..chain.expiries.len())
                .map(|j| book_contrast(chain, j))
                .collect();
            (vec![1.; chain.rows.len()], contrast)
        } else {
            let reliability = book_reliability(
                chain,
                &cfg.spline,
                &pilot,
                &selected,
                &seed.plateau_expiries,
            )?;
            (reliability, vec![])
        };
        Ok(Self {
            probe,
            pilot,
            cfg,
            selection,
            bounds,
            anchor,
            spot_anchor: seed.anchor,
            tick: effective_min_tick(chain, &selected, &reliability),
            selected,
            standalone_smoothing,
            reliability,
            contrast,
            plateau: seed.plateau,
            plateau_expiries: &seed.plateau_expiries,
        })
    }

    fn parity_half_width(&self, j: usize) -> f64 {
        book_parity(self.probe.chain, j)
            .iter()
            .map(|p| p.width * 0.5)
            .reduce(f64::min)
            .unwrap_or(0.)
    }

    fn polish(
        &self,
        selected: Accepted,
        seed: &Seed,
        mut restart: bool,
        cuts: &mut Vec<CalendarCut>,
        spent: &mut usize,
    ) -> Result<Accepted> {
        let plateau = seed.plateau;
        let at = selected.surface.carry();
        let mut kept = try_dividend_pv_steps(at)?.to_vec();
        for pv in &mut kept {
            if *pv < at.s0 * MIN_PUBLISHED_DIVIDEND_RATIO {
                *pv = 0.;
            }
        }
        if kept.len() >= 4 && !self.cfg.allow_negative_rates && !plateau {
            // A prepaid drop can reflect a discount adjustment. On linked
            // terms require the payment itself to clear the full width of
            // the paired quotes. Selection noise is measured in half-widths.
            let long = kept.len() > 5;
            let prior = try_dividend_pv_steps(&seed.base)?;
            for (j, v) in kept.iter_mut().enumerate().skip(1) {
                let noise = seed.selection_noise[j];
                let indistinct = if long {
                    *v <= 2. * noise
                } else {
                    *v <= noise && at.a[j - 1] - at.a[j] <= noise
                };
                if prior[j] == 0.
                    && indistinct
                    && self.probe.chain.expiries[j].declared_dividend.is_none()
                {
                    *v = 0.;
                }
            }
            // A smooth inversion can itself look like a final payment.
            // Keep all windows in the drift fit if their forward differences
            // agree to within the noise of two independent price levels.
            // Selection noise is recorded only for candidates. Each other
            // window still has uncertainty from its two parity estimates.
            let floor = self.tick * SQRT_2;
            let all_windows = long
                .then(|| forward_drift(at, None))
                .flatten()
                .filter(|implied| {
                    let mut prev = self.parity_half_width(0);
                    (1..kept.len()).all(|j| {
                        let width = self.parity_half_width(j);
                        let noise = prev.hypot(width).max(seed.selection_noise[j]).max(floor);
                        prev = width;
                        implied(j).abs() <= noise
                    })
                });
            // Only the fit excluding payments can lack earlier observations.
            let skip_leading = long && all_windows.is_none();
            if let Some(implied) = all_windows.or_else(|| forward_drift(at, Some(&kept))) {
                for (j, v) in kept
                    .iter_mut()
                    .enumerate()
                    .skip(1)
                    .skip_while(|(_, v)| skip_leading && **v > 0.)
                {
                    // Selection can overstate a payment when yield is present.
                    // Keep a drop that still clears the same quote noise above.
                    let threshold = if long && self.probe.chain.rate_curve.is_some() {
                        (0.5 * *v).min(2. * seed.selection_noise[j].max(floor))
                    } else {
                        0.5 * *v
                    };
                    if *v > 0.
                        && self.probe.chain.expiries[j].declared_dividend.is_none()
                        && implied(j) < threshold
                    {
                        *v = 0.;
                    }
                }
            }
        }
        let mut support = kept
            .into_iter()
            .map(|v| (v > 0.).then_some(v))
            .collect::<Vec<_>>();
        let mut retry = (4..=5).contains(&support.len())
            && support.iter().flatten().count() > 1
            && support[0].is_none()
            && !plateau
            && !self.cfg.allow_negative_rates;
        let chain = self.probe.chain;
        let weak = |j: usize, pv: f64, spot: f64| {
            let mut floor = publication_floor(spot);
            if chain.expiries.len() > 5 && chain.expiries[j].declared_dividend.is_none() {
                floor = floor.max(seed.selection_noise[j]);
            }
            pv <= floor
        };
        let mut current = selected;
        let (mut fit, uncertainty) = loop {
            let mut fit = self.stage(
                DividendMode::Debias(&support),
                Start::Prune(&current),
                restart,
                cuts,
                spent,
            )?;
            let at = fit.surface.carry();
            let floor = publication_floor(at.s0);
            let cash = try_dividend_pv_steps(at)?;
            // A flat discount curve can absorb a jump. A rejected step at
            // the floor can leave the accepted payment just above it. Check
            // unresolved payments against clean financing before pruning.
            let uncertainty = (0.001 * at.s0).max(4. * self.tick);
            if retry
                && support
                    .iter()
                    .zip(cash)
                    .any(|(event, &v)| event.is_some() && v <= uncertainty)
            {
                retry = false;
                let mut slopes = forward_slopes(at)
                    .into_iter()
                    .zip(&support[1..])
                    .filter_map(|(s, v)| v.is_none().then_some(s))
                    .collect::<Vec<_>>();
                slopes.push((at.f[0] / at.s0).ln() / at.times[0]);
                let drift = median(&mut slopes).max(0.);
                let mut d = at
                    .times
                    .iter()
                    .map(|t| (-drift * t).exp())
                    .collect::<Vec<_>>();
                let mut f = at.f.clone();
                clamp_feasible(at.s0, &mut f, &mut d, &at.times, self.bounds, true);
                // Do not reserve cap space for payments about to be dropped.
                let cash = cash
                    .iter()
                    .map(|&v| if v <= floor { 0. } else { v })
                    .collect::<Vec<_>>();
                let pv = recover_cash(&cash, &support, &at.times, at.s0, &f, &d, uncertainty);
                if pv.iter().zip(&cash).any(|(&p, &v)| p > v) {
                    if self.cfg.american.max_iterations - *spent < 2 {
                        bail!(UnfoldError::solver_failure(
                            "American spot financing retry requires two passes"
                        ));
                    }
                    support = pv.iter().map(|&p| (p > 0.).then_some(p)).collect();
                    // Refit on scaled coordinates after resetting the discount curve.
                    restart = true;
                    let warm = trial_carry(at, self.probe.chain, at.s0, f, d, pv)?;
                    fit.surface = fit.surface.with_carry(warm);
                    fit.basis = 0.0;
                    current = fit;
                    continue;
                }
            }
            let mut changed = false;
            // Debias can shrink a tentative payment below the same quote
            // noise used to select it. Recheck the support before publishing.
            for (j, (event, &pv)) in support.iter_mut().zip(cash).enumerate() {
                if weak(j, pv, at.s0) && event.take().is_some() {
                    changed = true;
                }
            }
            if !changed {
                break (fit, uncertainty);
            }
            if self.cfg.american.max_iterations - *spent < 2 {
                bail!(UnfoldError::solver_failure(
                    "American spot debias support did not stabilize"
                ));
            }
            current = fit;
        };

        // A funding kink or curve mismatch can mask continuous yield in the
        // raw forwards. Refit each uncertain, undeclared window on the nested
        // support.
        if plateau || self.spot_anchor != SpotAnchor::Anchored {
            return Ok(fit);
        }
        let mut base_loss = None;
        for (j, expiry) in chain.expiries.iter().enumerate() {
            let h = try_dividend_pv_steps(fit.surface.carry())?[j];
            // On linked long terms, a candidate can survive selection above two
            // half-widths and then shrink below that window's paired-quote
            // width during debiasing. Any undeclared payment that finishes
            // within the window uncertainty is checked on the nested support.
            let window_uncertainty = if chain.expiries.len() > 5 && !self.cfg.allow_negative_rates {
                uncertainty.max(2. * seed.selection_noise[j])
            } else {
                uncertainty
            };
            if h > window_uncertainty || support[j].is_none() || expiry.declared_dividend.is_some()
            {
                continue;
            }
            if self.cfg.american.max_iterations - *spent < 2 {
                break;
            }
            let saved = cuts.len();
            let original = support[j].take();
            match self.stage(
                DividendMode::Debias(&support),
                Start::Fixed(&fit),
                restart,
                cuts,
                spent,
            ) {
                Ok(alt) => {
                    let tick = reliable_min_tick(
                        chain,
                        &self.selected,
                        &self.reliability,
                        expiry.rows.clone(),
                    )
                    .unwrap_or(self.tick);
                    // A nested refit tests exactly one removal. It cannot
                    // certify another payment that fell below the same floor.
                    let at = alt.surface.carry();
                    let cash = try_dividend_pv_steps(at)?;
                    let stable = support
                        .iter()
                        .enumerate()
                        .all(|(i, event)| event.is_none() || !weak(i, cash[i], at.s0));
                    if stable {
                        let alt_loss = self.spread_loss(&alt.surface)?;
                        let loss = match base_loss {
                            Some(loss) => loss,
                            None => self.spread_loss(&fit.surface)?,
                        };
                        // One free payment can fit one direction of quote
                        // noise. In the local quadratic model that saves half
                        // a unit of loss in expectation, on top of the L1
                        // cost waived during debiasing.
                        if alt_loss <= loss + huber(1.) + CASH_L1 * h / tick {
                            fit = alt;
                            base_loss = Some(alt_loss);
                            continue;
                        }
                        base_loss = Some(loss);
                    }
                }
                Err(e) if e.kind() != SolverFailure => return Err(e),
                Err(_) => {}
            }
            support[j] = original;
            cuts.truncate(saved);
        }
        Ok(fit)
    }

    fn spread_loss(&self, s: &Candidate) -> Result<f64> {
        let chain = self.probe.chain;
        let mut loss = 0.;
        for (j, rows) in chain.expiry_rows().enumerate() {
            let pricer = ContractPricer::try_new(s.pricing(), j)?;
            for i in rows.filter(|&i| self.selected[i] && self.reliability[i] > 0.) {
                let r = &chain.rows[i];
                let v = pricer.price(r.kind, r.strike)?;
                let miss = r.bid.map_or(0., |b| (b.value() - v).max(0.))
                    + r.ask.map_or(0., |a| (v - a.value()).max(0.));
                // Use the raw parity noise scale and the same pilot
                // reliability on both supports. A wide quote can miss
                // by many ticks while contributing little information.
                let half = r.raw_spread().map_or(0., |q| 0.5 * q.width());
                let noise = r.tick.hypot(half);
                loss += self.reliability[i] * huber(miss / noise);
            }
        }
        Ok(loss)
    }

    fn step<'b>(
        &'b self,
        mode: DividendMode<'b>,
        phase: SpotPhase,
        predictor: PredictorPolicy,
        initial: &'b Candidate,
        trust: &'b Trust,
        basis: f64,
    ) -> Step<'b> {
        let (current, basis, tangents) = trust.center(initial, basis);
        Step {
            calendar_limit: None,
            spot: Some(SpotMode {
                anchor: self.spot_anchor,
                mode,
                plateau: self.plateau,
                phase,
            }),
            predictor,
            tangents,
            cuts: CutStatus::default(),
            current,
            reliability: &self.reliability,
            dynamic_weights: (!self.contrast.is_empty()).then_some(DynamicWeights {
                contrast: &self.contrast,
                plateau_expiries: self.plateau_expiries,
            }),
            probe: &self.probe,
            bounds: self.bounds,
            cfg: self.cfg,
            selected: &self.selected,
            damping: trust.damping,
            scaled: trust.scaled,
            basis,
            basis_active: trust.basis_active,
            funding_prior: trust.funding_prior.as_ref(),
            dividend_prior: trust.dividend_prior.as_ref(),
            fixed_curve_shift: None,
            model: Default::default(),
        }
    }

    fn surface(&self, solution: SplineSolution, carry: Carry) -> Candidate {
        Candidate::new(
            solution,
            carry,
            self.probe.chain.spec,
            self.selection.to_vec(),
            self.cfg.american.min_tree_steps,
            self.cfg.spline.solver_tol,
        )
    }

    fn warm_probe(
        &self,
        mode: DividendMode<'_>,
        phase: SpotPhase,
        predictor: PredictorPolicy,
        current: &Candidate,
        trust: &Trust,
        basis: f64,
    ) -> Option<(Candidate, f64, bool)> {
        let mut step = self.step(mode, phase, predictor, current, trust, basis);
        let (s, c) = step.warm().ok()?;
        let next_basis = step.model.next_basis;
        let candidate = self.surface(s, c);
        if !priceable(&candidate, self.probe.chain) {
            return None;
        }
        let tick = self.tick;
        let changed = self
            .probe
            .carry
            .dividend_pv_steps()
            .zip(candidate.carry().dividend_pv_steps())
            .is_some_and(|(seed, trial)| {
                seed.iter()
                    .zip(trial)
                    .any(|(&a, &b)| (a > tick) != (b > tick))
            });
        Some((candidate, next_basis, changed))
    }

    fn update_trust(
        &self,
        start: &Start<'_>,
        trust: &mut Trust,
        history: &mut StepHistory,
        trial: Trial,
        direction: Vec<(f64, f64)>,
        summary: TrialSummary,
    ) -> StageStep {
        let tol = self.cfg.american.tolerance_ticks;
        let n = self.selected.iter().filter(|&&v| v).count() as f64;
        let large_chain = self.probe.chain.rows.len() > 1200;
        let scaled = trust.scaled;
        let damping = trust.damping;
        let opposite = matches!(summary.alignment, StepAlignment::Opposite);
        let accepted = summary.accepted;
        // Avoid expanding into a reversal near the tree's exercise boundary.
        let reversal = accepted
            && !summary.bracketed
            && damping <= 1e-6
            && opposite
            && summary.movement > 2. * history.prev_move;
        if reversal && trust.rejected == 0 && history.prev_move < 10. * tol {
            let floor = if large_chain { 0.0001 } else { 1e-6 };
            trust.floor = trust.floor.max(2. * damping).max(floor);
        }
        let mut dampen = reversal && history.prev_move >= 10. * tol;
        dampen |= accepted && !summary.bracketed && history.reversed && opposite;
        if accepted {
            history.prev_move = summary.movement;
            history.direction = direction;
            history.damping = summary.small_damping;
        }
        history.reversed = accepted && opposite;

        let after_rejections = accepted && trust.rejected >= 2;
        let stalled = after_rejections
            && large_chain
            && trial.residual > history.best * 0.9
            && trial.gradient < tol * n.sqrt();
        let cautious = after_rejections
            && (large_chain && trial.predicted >= 0. || trial.change > 0.25 * trial.predicted);
        if after_rejections {
            history.best = history.best.min(trial.residual);
        }
        let precondition = !self.contrast.is_empty()
            && !trust.scaled
            && trust.rejected >= 3
            && trial.residual < tol
            && trial.gradient >= tol * n.sqrt();
        if stalled {
            trust.floor = trust.floor.max(2. * damping);
        }
        trust.consider(trial, tol, n);
        if opposite {
            trust.restore_floor();
        }
        if dampen {
            trust.dampen();
        }
        if cautious {
            let factor = if large_chain { 0.8 } else { 0.9 };
            trust.damping = trust.damping.max(factor * damping);
        }
        if trust.checked >= 2 && summary.converged {
            return StageStep::Finish;
        }
        // Scalar damping can shrink steps below tolerance while high-weight
        // quotes still carry a large KKT gradient. If even that small step
        // was rejected on the pilot pass, restart in the scaled metric
        // before spending the remaining budget on the same exercise policy.
        if precondition {
            if !accepted && matches!(start, Start::Pilot) {
                return StageStep::Break;
            }
            trust.scaled = true;
            trust.damping = 0.001;
            trust.floor = Trust::NORMAL_FLOOR;
            trust.rejected = 0;
            history.prev_move = f64::INFINITY;
            history.best = f64::INFINITY;
        }
        if trust.scaled != scaled
            || (!accepted && matches!(summary.alignment, StepAlignment::Incomparable))
        {
            history.direction.clear();
            history.damping = None;
            history.reversed = false;
        }
        StageStep::Continue
    }

    fn stage(
        &self,
        mode: DividendMode<'_>,
        start: Start<'_>,
        restart: bool,
        cuts: &mut Vec<CalendarCut>,
        spent: &mut usize,
    ) -> Result<Accepted> {
        let cfg = self.cfg;
        let budget = cfg.american.max_iterations;
        let tol = cfg.american.tolerance_ticks;
        let n = self.selected.iter().filter(|&&v| v).count() as f64;
        let make = |s, c| self.surface(s, c);
        let initial = match start {
            Start::Pilot => None,
            Start::Fixed(fit) | Start::Prune(fit) => Some(fit),
        };
        let pruning = matches!(start, Start::Prune(_));
        let mut trust = Trust::new(restart && initial.is_none());
        trust.scaled = restart;
        // A warm start can carry cash outside the new support. Require a
        // feasible step on this support before accepting a certificate.
        let stage_cuts = cuts.len();
        let initial_basis = initial.map_or(0.0, |a| a.basis);
        let mut warm_surface: Option<Candidate> = None;
        let mut warm_basis = initial_basis;
        let mut warm_passes = 0usize;
        let start_surface = initial.map_or(&self.pilot, |a| &a.surface);
        let mut predictor = initial_predictor(self.probe.chain, restart);
        let mut phase = SpotPhase::First;
        let large_chain = self.probe.chain.rows.len() > 1200;
        let mut history = StepHistory::new();
        while *spent < budget {
            // A retry or rejection breaks the pair of consecutive iterates.
            let prev_damping = history.damping.take();
            if !restart && trust.scaled && trust.damping > 1. / f64::EPSILON.sqrt() {
                break;
            }
            *spent += 1;
            // Reserve at least two certified steps. Warm probes never
            // participate in the stopping check or populate the audit cache.
            if initial.is_none()
                && trust.accepted.is_none()
                && warm_passes < 2
                && budget - *spent >= 2
                && large_chain
                && !self.probe.chain.calendar.pairs().is_empty()
            {
                let current = warm_surface.as_ref().unwrap_or(start_surface);
                if let Some((candidate, next_basis, changed)) =
                    self.warm_probe(mode, phase, predictor, current, &trust, warm_basis)
                {
                    if changed {
                        phase = SpotPhase::ChangedSupport;
                        predictor = PredictorPolicy::StandardOnly;
                    }
                    warm_passes += 1;
                    warm_basis = next_basis;
                    warm_surface = Some(candidate);
                    continue;
                }
                predictor = PredictorPolicy::StandardOnly;
                warm_passes = 2;
                warm_basis = initial_basis;
                warm_surface = None;
                phase = SpotPhase::First;
            }
            let mut step = self.step(
                mode,
                phase,
                predictor,
                warm_surface.as_ref().unwrap_or(start_surface),
                &trust,
                warm_basis,
            );
            let saved_cuts = cuts.len();
            let proposal = self.probe.program(
                self.anchor,
                cuts,
                &make,
                Some(&mut step),
                self.standalone_smoothing,
            );
            let mut trial = match proposal {
                Err(_)
                    if *spent < budget
                        && step.cuts.exhausted
                        && step.cuts.widespread
                        && warm_surface.is_some()
                        && trust.accepted.is_none() =>
                {
                    predictor = PredictorPolicy::StandardOnly;
                    warm_passes = 2;
                    warm_basis = initial_basis;
                    warm_surface = None;
                    phase = SpotPhase::First;
                    cuts.truncate(stage_cuts);
                    continue;
                }
                Err(e) => {
                    cuts.truncate(saved_cuts);
                    if e.kind() == SolverFailure && *spent < budget && trust.damping < 1. {
                        predictor = PredictorPolicy::StandardOnly;
                        if step.cuts.exhausted && phase == SpotPhase::Certified {
                            phase = SpotPhase::First;
                        }
                        trust.dampen();
                        continue;
                    }
                    return Err(e);
                }
                Ok(proposal) => match Trial::verify(&step, proposal) {
                    Err(_) if predictor.mode() == SolveMode::Predictor && *spent < budget => {
                        cuts.truncate(saved_cuts);
                        predictor = PredictorPolicy::StandardOnly;
                        trust.restore_floor();
                        continue;
                    }
                    result => result?,
                },
            };
            phase = SpotPhase::Certified;
            // Both gradients belong to the full QP steps, even when only
            // an interior point was accepted. Check before shortening either.
            let small = trust.scaled && trust.accepted.is_some() && trial.small_step(tol, n);
            let converged = trial.converged(tol, n)
                || small
                    && prev_damping.is_some_and(|d| {
                        kink_stationary(
                            &history.direction,
                            d,
                            &step.model.direction,
                            step.damping,
                            tol * n.sqrt(),
                        )
                    });
            let bracketed = small && !converged && trial.bracket(&step, &make, tol, n);
            // Compare successive ordinary moves in the same coordinates.
            // An intentional extrapolation is not evidence of a reversal.
            let movement = trial.residual;
            let comparison = compare_steps(
                &history.direction,
                &step.model.direction,
                cfg.spline.solver_tol,
            );
            let (opposite, outer) = comparison.unwrap_or_default();
            if trust.accepted.is_some() && !converged && !bracketed && !opposite {
                trial.accelerate(
                    &step,
                    &make,
                    outer.filter(|_| step.dynamic_weights.is_some()),
                );
            }
            let accepted = trust.accepts(&trial);
            predictor = predictor.next_program(step.predictor, accepted);
            // Only return an unfinished fit when the entire support is
            // binding. Other payments can still move above the noise floor.
            // Polish must recertify the reduced support before publication.
            if accepted
                && trust.accepted.is_some()
                && pruning
                && pruned_support_at_floor(
                    mode,
                    step.current.carry(),
                    trial.candidate.surface.carry(),
                )
            {
                return Ok(trial.candidate);
            }
            let direction = step.model.direction;
            let summary = TrialSummary {
                movement,
                accepted,
                bracketed,
                converged,
                small_damping: small.then_some(trust.damping),
                alignment: match comparison {
                    None => StepAlignment::Incomparable,
                    Some((true, _)) => StepAlignment::Opposite,
                    Some((false, _)) => StepAlignment::Aligned,
                },
            };
            match self.update_trust(&start, &mut trust, &mut history, trial, direction, summary) {
                StageStep::Continue => {}
                StageStep::Finish => return trust.finish(),
                StageStep::Break => break,
            }
        }
        bail!(UnfoldError::solver_failure(
            "American spot SQP did not converge"
        ))
    }
}

enum StageStep {
    Continue,
    Finish,
    Break,
}

#[derive(Clone, Copy)]
enum StepAlignment {
    Aligned,
    Opposite,
    Incomparable,
}

struct TrialSummary {
    movement: f64,
    accepted: bool,
    bracketed: bool,
    converged: bool,
    small_damping: Option<f64>,
    alignment: StepAlignment,
}

struct StepHistory {
    best: f64,
    prev_move: f64,
    direction: Vec<(f64, f64)>,
    damping: Option<f64>,
    reversed: bool,
}

impl StepHistory {
    fn new() -> Self {
        Self {
            best: f64::INFINITY,
            prev_move: f64::INFINITY,
            direction: Vec::new(),
            damping: None,
            reversed: false,
        }
    }
}

fn pruned_support_at_floor(mode: DividendMode<'_>, old: &Carry, new: &Carry) -> bool {
    match mode {
        DividendMode::Debias(support) => support_at_floor(support, old, new),
        DividendMode::Select { .. } => false,
    }
}

// Both the reversal heuristic and the stationarity test require one metric.
fn step_products(previous: &[(f64, f64)], next: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    if previous.len() != next.len() {
        return None;
    }
    let (mut before, mut after, mut dot) = (0., 0., 0.);
    for (&(a, w), &(b, v)) in previous.iter().zip(next) {
        if w != v {
            return None;
        }
        before += w * a * a;
        after += w * b * b;
        dot += w * a * b;
    }
    Some((before, after, dot))
}

// Project zero onto the segment between opposing one-sided gradients.
// Evaluate the norm directly to avoid cancellation near a perfect reversal.
fn kink_stationary(
    previous: &[(f64, f64)],
    prev_damping: f64,
    next: &[(f64, f64)],
    damping: f64,
    limit: f64,
) -> bool {
    let Some((before, after, dot)) = step_products(previous, next) else {
        return false;
    };
    if dot >= 0. {
        return false;
    }
    // A negative dot product puts the projection strictly inside the segment.
    let a = 2. * prev_damping;
    let b = 2. * damping;
    let left = b * b * after - a * b * dot;
    let right = a * a * before - a * b * dot;
    let t = right / (left + right);
    let norm2 = previous
        .iter()
        .zip(next)
        .map(|(&(x, w), &(y, _))| w * ((1. - t) * a * x + t * b * y).powi(2))
        .sum::<f64>();
    norm2.sqrt() < limit
}

// Compare undilated fixed-point steps in one metric. Reversals past
// 120 degrees signal oscillation. For nearly collinear contractions,
// project p_next onto p_previous and sum the geometric tail. At nearly
// constant speed, use a bounded step instead of summing a divergent tail.
fn compare_steps(
    previous: &[(f64, f64)],
    next: &[(f64, f64)],
    tol: f64,
) -> Option<(bool, Option<f64>)> {
    let (before, after, dot) = step_products(previous, next)?;
    if before.min(after) <= tol * tol {
        return None;
    }
    let cosine = dot / (before * after).sqrt();
    let outer = if cosine > 0.92 && after <= 1.15 * before {
        Some(if after < before {
            before / (before - dot)
        } else {
            Trial::OUTER_FACTOR
        })
    } else {
        None
    };
    Some((cosine < -0.5, outer))
}

// For an affine zero rate the log forward growth over [s, t] is
// affine in s + t. Estimate that trend robustly from cash-free windows
// so a smooth inversion is not mistaken for an isolated payment.
// The returned function measures the implied payment in present-value units.
fn forward_drift<'a>(
    at: &'a Carry,
    payments: Option<&[f64]>,
) -> Option<impl Fn(usize) -> f64 + use<'a>> {
    let clean = forward_slopes(at)
        .into_iter()
        .enumerate()
        .filter(|(j, _)| payments.is_none_or(|pv| pv[j + 1] == 0.))
        .map(|(j, slope)| (at.times[j] + at.times[j + 1], slope))
        .collect::<Vec<_>>();
    let &(start, first) = clean.first()?;
    let end = clean.last()?.0;
    let (low, high) = clean.iter().fold((first, first), |(lo, hi), &(_, rate)| {
        (lo.min(rate), hi.max(rate))
    });
    let mut changes = Vec::new();
    if at.times.len() > 5 {
        for (i, &(t, slope)) in clean.iter().enumerate() {
            for &(s, old) in &clean[..i] {
                changes.push((slope - old) / (t - s));
            }
        }
    }
    let trend = if changes.is_empty() {
        0.
    } else {
        median(&mut changes)
    };
    // Missed payments depress growth in longer windows. Once candidates
    // are excluded, only a declining trend can explain a later drop.
    let trend = if payments.is_some() {
        trend.min(0.)
    } else {
        trend
    };
    let mut levels = clean
        .into_iter()
        .map(|(t, slope)| slope - trend * t)
        .collect::<Vec<_>>();
    let level = median(&mut levels);
    // The payment check can interpolate observed growth, but extrapolating
    // the trend past either end can erase a genuine cash drop.
    Some(move |j: usize| {
        let dt = at.times[j] - at.times[j - 1];
        let u = (at.times[j] + at.times[j - 1]).clamp(start, end);
        let drift = (level + trend * u).clamp(low, high);
        at.d[j] * (at.f[j - 1] * (dt * drift).exp() - at.f[j])
    })
}

fn priceable(surface: &Candidate, chain: &PreparedChain<'_>) -> bool {
    chain.expiry_rows().enumerate().all(|(j, mut rows)| {
        ContractPricer::try_new(surface.pricing(), j).is_ok_and(|pricer| {
            rows.all(|i| {
                let k = chain.rows[i].strike;
                pricer.european_price(OptionKind::Call, k).is_ok()
                    && pricer.european_price(OptionKind::Put, k).is_ok()
            })
        })
    })
}

fn recover_cash(
    cash: &[f64],
    support: &[Option<f64>],
    times: &[f64],
    spot: f64,
    f: &[f64],
    d: &[f64],
    uncertainty: f64,
) -> Vec<f64> {
    // Reserve room for later surviving events before rescuing earlier ones.
    let mut caps = times
        .iter()
        .map(|&t| carry_caps(t).1 * spot)
        .collect::<Vec<_>>();
    for j in (1..caps.len()).rev() {
        caps[j - 1] = caps[j - 1].min(caps[j] - cash[j]);
    }
    let mut pv = cash.to_vec();
    let mut total = pv[0];
    for j in 1..pv.len() {
        let implied = d[j - 1] * f[j - 1] - d[j] * f[j];
        if support[j].is_some() && cash[j] <= uncertainty && implied > cash[j] + uncertainty {
            let rescued = implied.min(caps[j] - total);
            if rescued > MIN_PUBLISHED_DIVIDEND_RATIO * spot && rescued > cash[j] {
                pv[j] = rescued;
            }
        }
        total += pv[j];
    }
    pv
}

#[cfg(test)]
mod tests;
