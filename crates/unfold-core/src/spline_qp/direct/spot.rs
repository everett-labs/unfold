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

use seed::Seed;

use super::*;
use crate::statistics::median;

#[expect(clippy::too_many_arguments)]
pub(super) fn fit(
    chain: &PreparedChain<'_>,
    raw: &CarryCurve,
    cfg: &FitConfig,
    selection: &[ResolvedQuoteSelection],
    bounds: &[(f64, f64)],
    anchor: Option<&Surface>,
    cash_policy: CashPolicy,
    cuts: &mut Vec<CalendarCut>,
) -> Result<(Accepted, usize)> {
    let mut seed = seed::spot_seed(chain, raw, cfg, bounds, cash_policy)?;
    let saved = cuts.len();
    let mut spent = 0;
    let attempt = |seed: &Seed, restart, cuts: &mut Vec<CalendarCut>, spent: &mut usize| {
        let driver = Driver::new(chain, cfg, selection, seed, bounds, anchor)?;
        let selected = driver.stage(seed.select(), seed.plateau, None, restart, cuts, spent)?;
        let has_selected_dividends = selected
            .surface
            .carry()
            .dividend_pv_steps()
            .is_some_and(|steps| steps.iter().any(|&v| v > 0.));
        if (seed.continuous && !has_selected_dividends)
            || (chain.expiries.len() > 5 && !seed::supported_term(chain, &seed.base))
        {
            return Ok(selected);
        }
        driver.polish(selected, seed, restart, cuts, spent)
    };
    let result = match attempt(&seed, false, cuts, &mut spent) {
        Err(e) if e.kind() == SolverFailure && cfg.american.max_iterations - spent >= 2 => {
            cuts.truncate(saved);
            let at = &seed.base;
            let mut d = raw.d.clone();
            let mut f = at.f.clone();
            seed::clamp_feasible(
                at.s0,
                &mut f,
                &mut d,
                &at.times,
                bounds,
                !cfg.carry.allow_negative_rates,
            );
            seed.base = raw.trial(chain, at.s0, f, d, at.dividend_pv_steps().unwrap().to_vec())?;
            attempt(&seed, true, cuts, &mut spent)?
        }
        other => other?,
    };
    Ok((result, spent))
}

struct Driver<'a> {
    probe: Probe<'a>,
    pilot: Surface,
    cfg: &'a FitConfig,
    selection: &'a [ResolvedQuoteSelection],
    bounds: &'a [(f64, f64)],
    anchor: Option<&'a Surface>,
    spot_anchor: SpotAnchor,
    selected: Vec<bool>,
    standalone_smoothing: Option<quotes::Smoothing>,
    reliability: Vec<f64>,
    tick: f64,
    contrast: Vec<Vec<book::Contrast>>,
    plateau_expiries: &'a [bool],
}

impl<'a> Driver<'a> {
    fn new(
        chain: &'a PreparedChain<'a>,
        cfg: &'a FitConfig,
        selection: &'a [ResolvedQuoteSelection],
        seed: &'a Seed,
        bounds: &'a [(f64, f64)],
        anchor: Option<&'a Surface>,
    ) -> Result<Self> {
        let base = &seed.base;
        let probe = Probe::fit(chain, base, cfg.quote_selection, &cfg.spline, selection)?;
        let pilot = Surface::new(
            probe.solution(),
            base.clone(),
            chain.spec,
            selection.to_vec(),
            cfg.american.min_tree_steps,
            cfg.spline.solver_tol,
        );
        let selected = quotes::selected_rows(chain, base, cfg.quote_selection);
        let standalone_smoothing = (chain.expiries.len() == 1 && cfg.spline.density_smooth > 0.)
            .then(|| {
                book::standalone_smoothing(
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
                .map(|j| book::contrast(chain, j))
                .collect();
            (vec![1.; chain.rows.len()], contrast)
        } else {
            let reliability = book::reliability(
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
            tick: book::effective_min_tick(chain, &selected, &reliability),
            selected,
            standalone_smoothing,
            reliability,
            contrast,
            plateau_expiries: &seed.plateau_expiries,
        })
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
        let mut kept = at.dividend_pv_steps().unwrap().to_vec();
        for pv in &mut kept {
            if *pv < at.s0 * MIN_PUBLISHED_DIVIDEND_RATIO {
                *pv = 0.;
            }
        }
        if kept.len() >= 4 && !self.cfg.carry.allow_negative_rates && !plateau {
            // A prepaid drop can reflect a discount adjustment. On linked
            // terms require the payment itself to clear the full width of
            // the paired quotes. Selection noise is measured in half-widths.
            let long = kept.len() > 5;
            let prior = seed.base.dividend_pv_steps().unwrap();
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
            let half_width = |j| {
                book::parity(self.probe.chain, j)
                    .iter()
                    .map(|p| p.width * 0.5)
                    .reduce(f64::min)
                    .unwrap_or(0.)
            };
            let floor = self.tick * std::f64::consts::SQRT_2;
            let all_windows = long
                .then(|| forward_drift(at, None))
                .flatten()
                .filter(|implied| {
                    let mut prev = half_width(0);
                    (1..kept.len()).all(|j| {
                        let width = half_width(j);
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
            && !self.cfg.carry.allow_negative_rates;
        let mut current = selected;
        loop {
            let mut fit = self.stage(
                DividendMode::Debias(&support),
                plateau,
                Some(current),
                restart,
                cuts,
                spent,
            )?;
            let at = fit.surface.carry();
            let floor = (MIN_PUBLISHED_DIVIDEND_RATIO + DIVIDEND_FLOOR_TOL) * at.s0;
            let cash = at.dividend_pv_steps().unwrap();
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
                let mut slopes = seed::slopes(at)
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
                seed::clamp_feasible(at.s0, &mut f, &mut d, &at.times, self.bounds, true);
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
                    let warm = at.trial(self.probe.chain, at.s0, f, d, pv)?;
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
                let floor =
                    if cash.len() > 5 && self.probe.chain.expiries[j].declared_dividend.is_none() {
                        floor.max(seed.selection_noise[j])
                    } else {
                        floor
                    };
                if pv <= floor && event.take().is_some() {
                    changed = true;
                }
            }
            if !changed {
                return Ok(fit);
            }
            if self.cfg.american.max_iterations - *spent < 2 {
                bail!(UnfoldError::solver_failure(
                    "American spot debias support did not stabilize"
                ));
            }
            current = fit;
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn step<'b>(
        &'b self,
        mode: DividendMode<'b>,
        plateau: bool,
        refresh: bool,
        predict: bool,
        current: &'b Surface,
        trust: &'b Trust,
        basis: f64,
    ) -> Step<'b> {
        Step {
            calendar_limit: None,
            spot: Some(SpotMode {
                anchor: self.spot_anchor,
                mode,
                plateau,
                refresh,
            }),
            predict,
            exhausted: false,
            widespread: false,
            current,
            reliability: &self.reliability,
            dynamic_weights: (!self.contrast.is_empty()).then_some(DynamicWeights {
                contrast: &self.contrast,
                plateau_expiries: self.plateau_expiries,
            }),
            probe: &self.probe,
            bounds: self.bounds,
            carry: &self.cfg.carry,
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

    fn surface(&self, solution: SplineSolution, carry: CarryCurve) -> Surface {
        Surface::new(
            solution,
            carry,
            self.probe.chain.spec,
            self.selection.to_vec(),
            self.cfg.american.min_tree_steps,
            self.cfg.spline.solver_tol,
        )
    }

    fn stage(
        &self,
        mode: DividendMode<'_>,
        plateau: bool,
        initial: Option<Accepted>,
        restart: bool,
        cuts: &mut Vec<CalendarCut>,
        spent: &mut usize,
    ) -> Result<Accepted> {
        let cfg = self.cfg;
        let budget = cfg.american.max_iterations;
        let tol = cfg.american.tolerance_ticks;
        let n = self.selected.iter().filter(|&&v| v).count() as f64;
        let make = |s, c| self.surface(s, c);
        let mut trust = Trust::new(restart && initial.is_none());
        trust.scaled = restart;
        // A warm start can carry cash outside the new support. Require a
        // feasible step on this support before accepting a certificate.
        let stage_cuts = cuts.len();
        let initial_basis = initial.as_ref().map_or(0.0, |a| a.basis);
        let mut warm_surface: Option<Surface> = None;
        let mut warm_basis = initial_basis;
        let mut warm_passes = 0usize;
        let start = initial.as_ref().map_or(&self.pilot, |a| &a.surface);
        let mut predict = !restart && !self.probe.chain.calendar.pairs().is_empty();
        let mut refresh = true;
        let mut prev_move = f64::INFINITY;
        let mut prev_discount_step = vec![0_f64; start.carry().d.len()];
        let mut reversed = false;
        let mut best = f64::INFINITY;
        while *spent < budget {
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
                && self.probe.chain.rows.len() > 1200
                && !self.probe.chain.calendar.pairs().is_empty()
            {
                let (warm_result, next_basis) = {
                    let current = warm_surface.as_ref().unwrap_or(start);
                    let mut step =
                        self.step(mode, plateau, refresh, predict, current, &trust, warm_basis);
                    let result = step.warm();
                    (result, step.model.next_basis)
                };
                if let Ok((s, c)) = warm_result {
                    let candidate = make(s, c);
                    if priceable(&candidate, self.probe.chain) {
                        let tick = self.tick;
                        if let Some((seed, trial)) = self
                            .probe
                            .carry
                            .dividend_pv_steps()
                            .zip(candidate.carry().dividend_pv_steps())
                        {
                            predict &= !seed
                                .iter()
                                .zip(trial)
                                .any(|(&a, &b)| (a > tick) != (b > tick));
                        }
                        warm_passes += 1;
                        warm_basis = next_basis;
                        warm_surface = Some(candidate);
                        continue;
                    }
                }
                warm_passes = 2;
                warm_basis = initial_basis;
                warm_surface = None;
            }
            let (current, basis) = match &trust.accepted {
                Some(a) => (&a.surface, a.basis),
                None => (warm_surface.as_ref().unwrap_or(start), warm_basis),
            };
            let mut step = self.step(mode, plateau, refresh, predict, current, &trust, basis);
            let saved_cuts = cuts.len();
            let proposal = self.probe.program(
                self.anchor,
                cuts,
                &make,
                Some(&mut step),
                self.standalone_smoothing,
            );
            let trial = match proposal {
                Err(_)
                    if *spent < budget
                        && step.exhausted
                        && step.widespread
                        && warm_surface.is_some()
                        && trust.accepted.is_none() =>
                {
                    predict = false;
                    warm_passes = 2;
                    warm_basis = initial_basis;
                    warm_surface = None;
                    cuts.truncate(stage_cuts);
                    continue;
                }
                Err(e) => {
                    cuts.truncate(saved_cuts);
                    if e.kind() == SolverFailure && *spent < budget && trust.damping < 1. {
                        predict = false;
                        refresh |= step.exhausted;
                        trust.dampen();
                        continue;
                    }
                    return Err(e);
                }
                Ok(proposal) => match Trial::verify(&step, proposal) {
                    Err(_) if predict && *spent < budget => {
                        cuts.truncate(saved_cuts);
                        predict = false;
                        continue;
                    }
                    result => result?,
                },
            };
            predict = step.predict;
            refresh = false;
            let converged = trial.converged(tol, n);
            let mut trial = trial;
            if trust.accepted.is_some() && !converged {
                trial.accelerate(&step, &make);
            }
            let accepted = trust.accepted.is_none() || trial.change <= 0.;
            let reversal = accepted && trust.damping <= 1e-6 && trial.residual > 2. * prev_move;
            // Avoid expanding into a reversal near the tree's exercise boundary.
            if reversal && trust.rejected == 0 && prev_move < 10. * tol {
                let floor = if self.probe.chain.rows.len() > 1200 {
                    0.0001
                } else {
                    1e-6
                };
                trust.floor = trust.floor.max(trust.damping * 2.).max(floor);
            }
            let mut dampen = reversal && prev_move >= 10. * tol;
            // Even a single discount factor can oscillate on improving steps.
            // Detect two successive reversals by comparing the net two-step
            // displacement to each individual step.
            if accepted && !converged {
                let (mut before, mut after, mut net) = (0_f64, 0_f64, 0_f64);
                let next = trial.candidate.surface.carry();
                for ((old, &x), &y) in prev_discount_step
                    .iter_mut()
                    .zip(&current.carry().d)
                    .zip(&next.d)
                {
                    let delta = y - x;
                    before += old.powi(2);
                    after += delta.powi(2);
                    net += (*old + delta).powi(2);
                    *old = delta;
                }
                // At a binding discount bound, solver noise can alternate signs.
                let shorter = before.min(after);
                let opposite = shorter > cfg.spline.solver_tol.powi(2) && net < shorter;
                dampen |= reversed && opposite;
                reversed = opposite;
            } else {
                reversed = false;
            }
            if accepted {
                prev_move = trial.residual;
            }
            let stalled = accepted
                && trust.rejected >= 2
                && self.probe.chain.rows.len() > 1200
                && trial.residual > best * 0.9
                && trial.gradient < tol * n.sqrt();
            let cautious = accepted
                && trust.rejected >= 2
                && (self.probe.chain.rows.len() > 1200 && trial.predicted >= 0.
                    || trial.change > 0.25 * trial.predicted);
            let damping = trust.damping;
            if accepted && trust.rejected >= 2 {
                best = best.min(trial.residual);
            }
            let precondition = !self.contrast.is_empty()
                && !trust.scaled
                && trust.rejected >= 3
                && trial.residual < tol
                && trial.gradient >= tol * n.sqrt();
            if stalled {
                trust.floor = trust.floor.max(damping * 2.);
            }
            trust.consider(trial);
            if dampen {
                trust.dampen();
            }
            if cautious {
                let factor = if self.probe.chain.rows.len() > 1200 {
                    0.8
                } else {
                    0.9
                };
                trust.damping = trust.damping.max(factor * damping);
            }
            if trust.checked >= 2 && converged {
                return Ok(trust.accepted.expect("first feasible trial is accepted"));
            }
            // Scalar damping can shrink steps below tolerance while high-weight
            // quotes still carry a large KKT gradient. Switch once to curvature
            // preconditioning in place instead of grinding damping to overflow.
            if precondition {
                trust.scaled = true;
                trust.damping = 0.001;
                trust.floor = 1e-7;
                trust.rejected = 0;
                best = f64::INFINITY;
            }
        }
        bail!(UnfoldError::solver_failure(
            "American spot SQP did not converge"
        ))
    }
}

// For an affine zero rate the log forward growth over [s, t] is
// affine in s + t. Estimate that trend robustly from cash-free windows
// so a smooth inversion is not mistaken for an isolated payment.
// The returned function measures the implied payment in present-value units.
fn forward_drift<'a>(
    at: &'a CarryCurve,
    payments: Option<&[f64]>,
) -> Option<impl Fn(usize) -> f64 + use<'a>> {
    let clean = seed::slopes(at)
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

fn priceable(surface: &Surface, chain: &PreparedChain<'_>) -> bool {
    chain.expiry_rows().enumerate().all(|(j, mut rows)| {
        let pricer = surface.expiry(j).unwrap().pricer();
        rows.all(|i| {
            let k = chain.rows[i].strike;
            pricer.european_price(OptionKind::Call, k).is_ok()
                && pricer.european_price(OptionKind::Put, k).is_ok()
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
        .map(|&t| CarryCurve::caps(t).1 * spot)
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
mod tests {
    use super::super::tests::spot;
    use super::*;

    #[test]
    fn financing_retry_reserves_later_cash_and_only_recovers_publishable_amounts() {
        let times = [0.1, 0.3, 0.31, 0.5];
        let cap = CarryCurve::caps(times[2]).1 * 100.;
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
        let mut input = spot::chain_at_rate(&times, 0., &[], 0.);
        input.expiries.swap(0, 1);
        for (expiry, t) in input.expiries.iter_mut().zip(times) {
            expiry.maturity = t;
        }
        let mut cfg = FitConfig::default();
        cfg.spline.max_cal_refinements = 1;
        cfg.american.max_iterations = 2;
        let listed = input.prepare()?;
        let (chain, raw) = prepare(&listed, &cfg)?;
        let bounds = times.map(|t| cfg.carry.discount_bounds(chain.spec, t, false));
        let seed = seed::spot_seed(&chain, &raw, &cfg, &bounds, CashPolicy::Joint)?;
        let selection = [ResolvedQuoteSelection::All; 2];
        let driver = Driver::new(&chain, &cfg, &selection, &seed, &bounds, None)?;
        let mode = seed.select();
        let trust = Trust::new(false);
        let mut step = driver.step(mode, seed.plateau, true, true, &driver.pilot, &trust, 0.);
        let make = |s, c| driver.surface(s, c);
        let mut proposed = vec![];
        let first = driver
            .probe
            .program(None, &mut proposed, &make, Some(&mut step), None);
        assert!(first.is_err_and(|e| e.kind() == SolverFailure));
        assert!(!proposed.is_empty(), "expected cuts before exhaustion");

        let mut cuts = vec![];
        let mut spent = 0;
        let result = driver.stage(mode, seed.plateau, None, false, &mut cuts, &mut spent);
        assert!(result.is_err_and(|e| e.kind() == SolverFailure));
        assert_eq!(spent, cfg.american.max_iterations);
        assert!(cuts.is_empty(), "leaked {} cuts after retry", cuts.len());
        Ok(())
    }

    #[test]
    fn cash_polish_recovers_the_jump_without_shrinkage() -> Result<()> {
        let times = [0.1, 0.3, 0.5, 0.8];
        let input = spot::chain_at_rate(&times, 0., &[(0.2, 4.)], 0.05);
        let cfg = FitConfig::default();
        let listed = input.prepare()?;
        let (chain, raw) = prepare(&listed, &cfg)?;
        let bounds = times.map(|t| cfg.carry.discount_bounds(chain.spec, t, false));
        let seed = seed::spot_seed(&chain, &raw, &cfg, &bounds, CashPolicy::Joint)?;
        let selection = [ResolvedQuoteSelection::All; 4];
        let driver = Driver::new(&chain, &cfg, &selection, &seed, &bounds, None)?;
        let mut cuts = vec![];
        let mut spent = 0;
        let mode = seed.select();
        let selected = driver.stage(mode, seed.plateau, None, false, &mut cuts, &mut spent)?;
        let before = spot::cash_error(&selected.surface);
        let full = driver.polish(selected, &seed, false, &mut cuts, &mut spent)?;
        let after = spot::cash_error(&full.surface);
        assert!(after < 0.05 && after < before, "{before} -> {after}");
        spot::check_prices(&input, &full.surface)
    }

    #[test]
    fn debias_recertifies_after_removing_a_spurious_payment() -> Result<()> {
        let times = [0.25, 0.5, 0.75];
        let input = spot::chain_at_rate(&times, 0., &[], 0.);
        let listed = input.prepare()?;
        let mut cfg = FitConfig::default();
        let (chain, raw) = prepare(&listed, &cfg)?;
        let bounds = times.map(|t| cfg.carry.discount_bounds(chain.spec, t, false));
        let selection = [ResolvedQuoteSelection::All; 3];
        // Seed a small payment on a flat book. Its prior influences selection,
        // but the quotes alone cannot support it during debiasing.
        let seed = Seed {
            anchor: SpotAnchor::Anchored,
            base: raw.trial(&chain, 100., vec![100.; 3], vec![1.; 3], vec![0., 0.2, 0.])?,
            plateau: false,
            plateau_expiries: vec![false; 3],
            allowed: vec![false, true, false],
            endogenous_allowed: vec![false, true, false],
            selection_noise: vec![0.; 3],
            continuous: false,
        };
        let run = |cfg: &FitConfig, recertify: bool| -> Result<_> {
            let driver = Driver::new(&chain, cfg, &selection, &seed, &bounds, None)?;
            let mut cuts = vec![];
            let mut spent = 0;
            let mode = seed.select();
            let selected = driver.stage(mode, seed.plateau, None, false, &mut cuts, &mut spent)?;
            let events = selected.surface.carry().dividends().unwrap();
            assert_eq!(events.len(), 1);
            assert_eq!(events[0].latest, times[1]);
            let fit = if recertify {
                driver.polish(selected, &seed, false, &mut cuts, &mut spent)?
            } else {
                // Control: stop on the original support before pruning.
                let support = [None, Some(events[0].present_value), None];
                driver.stage(
                    DividendMode::Debias(&support),
                    seed.plateau,
                    Some(selected),
                    false,
                    &mut cuts,
                    &mut spent,
                )?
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
        let audit = crate::audit_surface(&surface, Some(&input), 1e-4, 0.)?;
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
        let mut input = spot::chain_at_rate(&times, 0.01, &[], 0.04);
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
        let cfg = FitConfig::default();
        let (chain, raw) = prepare(&listed, &cfg)?;
        let bounds = times.map(|t| cfg.carry.discount_bounds(chain.spec, t, false));
        let seed = seed::spot_seed(&chain, &raw, &cfg, &bounds, CashPolicy::Joint)?;
        let selection = [ResolvedQuoteSelection::All; 6];
        let driver = Driver::new(&chain, &cfg, &selection, &seed, &bounds, None)?;
        let mut cuts = vec![];
        let mut spent = 0;
        let mode = seed.select();
        let fit = driver.stage(mode, seed.plateau, None, true, &mut cuts, &mut spent)?;
        assert!(
            spent <= 15,
            "scaled restart on 200-tick wide chain took {spent} iterations"
        );
        let audit = crate::audit_surface(&fit.surface, Some(&input), 1e-4, 0.)?;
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
                        let v = crate::black::black_price(kind, f, k, t, 0.12, d);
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
}
