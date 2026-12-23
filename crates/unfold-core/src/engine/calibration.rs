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

//! One calibration uses the same row ordering and optional external anchor
//! throughout. Only American contracts feed fitted premiums back into carry.

use std::collections::VecDeque;
use std::ops::ControlFlow;
use std::time::Instant;

use exn::bail;

use super::FitConfig;
use super::ResolvedQuoteSelection;
use super::SolverStatus;
use super::Timing;
use crate::american::TerminalPrices;
use crate::american::TerminalTree;
use crate::american::TreeMarket;
use crate::carry::CarryConfig;
use crate::carry::CarryCurve;
use crate::carry::CarryStep;
use crate::carry::ExerciseAdjustment;
use crate::carry::estimate_carry;
use crate::chain::OptionKind;
use crate::chain::PreparedChain;
use crate::error::ErrorKind;
use crate::error::Result;
use crate::error::ResultContextExt;
use crate::error::UnfoldError;
use crate::prices::ExercisePremium;
use crate::prices::ExercisePremiums;
use crate::spline_qp::CalendarCut;
use crate::spline_qp::Probe;
use crate::spline_qp::SplineSolution;
use crate::spline_qp::Surface;

pub(super) struct Calibration<'a> {
    pub chain: &'a PreparedChain<'a>,
    pub name: &'a str,
    pub config: &'a FitConfig,
    pub selection: Vec<ResolvedQuoteSelection>,
    pub anchor: Option<&'a Surface>,
    pub calendar_cuts: Vec<CalendarCut>,
    pub timing: &'a mut Timing,
}

pub(super) struct Calibrated {
    pub surface: Surface,
    pub cache: Option<TerminalPrices>,
    pub solver_status: SolverStatus,
    pub american_iterations: usize,
}

type Certification = ControlFlow<Calibrated, Verification>;

struct Snapshot {
    surface: Surface,
    premiums: Vec<ExercisePremium>,
}

fn ticks(change: f64, tick: f64) -> Result<f64> {
    let value = change.abs() / tick;
    if !value.is_finite() {
        bail!(UnfoldError::solver_failure("nonfinite American residual"));
    }
    Ok(value)
}

struct Verification {
    snapshot: Snapshot,
    trial: CarryCurve,
    premium_ticks: f64,
    carry_ticks: f64,
    cache: TerminalPrices,
}

impl Verification {
    fn converged(&self, tol: f64) -> bool {
        self.premium_ticks < tol && self.carry_ticks < tol
    }
}

impl<'a> Calibration<'a> {
    pub fn run(mut self) -> Result<Calibrated> {
        if self.chain.spec.is_american() && self.chain.spec.is_futures() {
            return self.direct();
        }
        let carry = self.carry(0, None)?;

        let initial = self.probe(&carry, None)?;
        if !self.chain.spec.is_american() {
            return self.certify(initial, 0, None);
        }
        let surface = self.surface_builder();
        let initial = surface(initial.into_solution(), carry);
        let (mut source, _) = self.reprice(initial)?;
        let mut trial = self.refit(&source, 1)?;
        let mut step = CarryStep::default();
        let config = &self.config.american;
        for pass in 1..=config.max_iterations {
            let current = step.advance(self.chain, source.surface.carry(), trial)?;
            let probe = self.probe(&current, Some(&source.premiums))?;
            let estimate = surface(probe.solution(), current.clone());
            let check = self.verify(estimate, &source.premiums, None, pass)?;
            if pass >= 2 {
                let correction = if check.converged(config.tolerance_ticks) {
                    Some(Correction::Frozen)
                } else if !self.chain.spec.is_futures()
                    && probe.atm_inversion_ticks() > check.premium_ticks.max(check.carry_ticks)
                {
                    // Independent probes cannot resolve a calendar inversion.
                    // Switch maps when it dominates both outstanding residuals.
                    Some(Correction::Coupled(CoupledStep::default()))
                } else {
                    None
                };
                if let Some(correction) = correction {
                    let candidate = self.certify(probe, pass, None)?;
                    return self.finish(candidate, source, correction);
                }
            }
            source = check.snapshot;
            trial = check.trial;
        }
        bail!(UnfoldError::solver_failure(
            "American probe iteration limit reached"
        ))
    }

    fn finish(
        &mut self,
        candidate: Calibrated,
        mut source: Snapshot,
        mut correction: Correction,
    ) -> Result<Calibrated> {
        // Batch cheap carry corrections, but refresh the smile after at most eight steps.
        const FROZEN_UPDATES: usize = 8;
        let config = &self.config.american;
        let tol = config.tolerance_ticks;
        let mut pass = candidate.american_iterations;
        let mut proposal: Option<Vec<ExercisePremium>> = None;
        let mut result = self.assess(candidate, &source, None)?;
        loop {
            let mut check = match result {
                ControlFlow::Break(fit) => return Ok(fit),
                ControlFlow::Continue(check) => check,
            };
            match &mut correction {
                Correction::Coupled(step) => {
                    pass += 1;
                    let strip = proposal.as_deref().unwrap_or(&source.premiums);
                    let (next, premiums) = self.coupled_update(step, check, strip)?;
                    source = next;
                    proposal = Some(premiums);
                }
                Correction::Frozen => {
                    // Normalized curves and their ATM variance clock stay fixed
                    // until the next joint solve. Only the carry schedule changes.
                    let mut step = CarryStep::default();
                    for _ in 0..FROZEN_UPDATES {
                        pass += 1;
                        if check.carry_ticks < tol {
                            break;
                        }
                        let Snapshot { surface, premiums } = check.snapshot;
                        let next = step.advance(self.chain, surface.carry(), check.trial)?;
                        check = self.verify(surface.with_carry(next), &premiums, None, pass)?;
                        if check.converged(tol) || pass == config.max_iterations {
                            break;
                        }
                    }
                    source = check.snapshot;
                }
            }
            result = self.solve_update(&source, proposal.as_deref(), pass)?;
        }
    }

    fn coupled_update(
        &mut self,
        step: &mut CoupledStep,
        check: Verification,
        strip: &[ExercisePremium],
    ) -> Result<(Snapshot, Vec<ExercisePremium>)> {
        let (carry, premiums) = step.advance(
            self.chain,
            &self.config.carry,
            (check.snapshot.surface.carry(), strip),
            (&check.trial, &check.snapshot.premiums),
        );
        let (source, _) = self.reprice(check.snapshot.surface.with_carry(carry))?;
        Ok((source, premiums))
    }

    fn solve_update(
        &mut self,
        source: &Snapshot,
        proposal: Option<&[ExercisePremium]>,
        pass: usize,
    ) -> Result<Certification> {
        let strip = proposal.unwrap_or(&source.premiums);
        let probe = self.probe(source.surface.carry(), Some(strip))?;
        let candidate = self.certify(probe, pass, Some(&source.surface))?;
        self.assess(candidate, source, proposal)
    }

    fn assess(
        &mut self,
        mut candidate: Calibrated,
        source: &Snapshot,
        proposal: Option<&[ExercisePremium]>,
    ) -> Result<Certification> {
        let pass = candidate.american_iterations;
        let mut check = self.verify(
            candidate.surface,
            &source.premiums,
            Some(&source.surface),
            pass,
        )?;
        // An accelerated solve must agree with both the source smile and
        // the premiums actually removed from its input quotes.
        if let Some(strip) = proposal {
            check.premium_ticks = check.premium_ticks.max(premium_residual(
                self.chain,
                strip,
                &check.snapshot.premiums,
                |_, _, _| Ok(None),
            )?);
        }
        let config = &self.config.american;
        if check.converged(config.tolerance_ticks) {
            candidate.surface = check.snapshot.surface;
            if let Some(calendar) = candidate.cache.take() {
                check.cache.merge(calendar);
            }
            candidate.cache = Some(check.cache);
            return Ok(ControlFlow::Break(candidate));
        }
        if pass == config.max_iterations {
            bail!(UnfoldError::solver_failure(format!(
                "American certification failed after {pass} updates (premium {:.3}, carry {:.3} ticks)",
                check.premium_ticks, check.carry_ticks
            )));
        }
        Ok(ControlFlow::Continue(check))
    }

    fn verify(
        &mut self,
        surface: Surface,
        stripped: &[ExercisePremium],
        source: Option<&Surface>,
        pass: usize,
    ) -> Result<Verification> {
        let (snapshot, cache) = self.reprice(surface)?;
        let trial = self.refit(&snapshot, pass)?;
        let old = snapshot.surface.carry();
        let start = Instant::now();
        let pricers = source.map(|s| {
            s.expiries()
                .zip(snapshot.surface.expiries())
                .map(|(a, b)| (a.pricer(), b.pricer()))
                .collect::<Vec<_>>()
        });
        let premium_ticks =
            premium_residual(self.chain, stripped, &snapshot.premiums, |j, kind, k| {
                let Some(ref pairs) = pricers else {
                    return Ok(None);
                };
                let (a, b) = &pairs[j];
                Ok(Some(
                    a.early_exercise_premium(kind, k)? - b.early_exercise_premium(kind, k)?,
                ))
            })?;
        self.timing.early_exercise += start.elapsed();
        let mut carry_ticks = 0_f64;
        for (j, range) in self.chain.expiry_rows().enumerate() {
            let index = self.chain.expiries[j].input_index;
            let changes = match (&trial.dividends, &old.dividends) {
                (Some(a), Some(b)) => {
                    let [raw, published] = a.changes(b, j);
                    [trial.s0 - old.s0, raw, published]
                }
                (None, None) => [trial.f[j] - old.f[j], 0., 0.],
                _ => bail!(UnfoldError::solver_failure("inconsistent carry schedules")),
            };
            for i in range {
                let row = &self.chain.rows[i];
                // Parity and the carry schedule are identical for both rights,
                // so visiting every listed row also tests the finer tick.
                let tick = row.tick;
                let parity = |c: &CarryCurve| c.d[j] * row.strike - c.a[j];
                carry_ticks = carry_ticks
                    .max(ticks(parity(&trial) - parity(old), tick).at_expiries([index])?);
                for change in changes {
                    carry_ticks = carry_ticks.max(ticks(change, tick).at_expiries([index])?);
                }
            }
        }
        Ok(Verification {
            snapshot,
            trial,
            premium_ticks,
            carry_ticks,
            cache,
        })
    }

    fn refit(&mut self, source: &Snapshot, pass: usize) -> Result<CarryCurve> {
        self.carry(
            pass,
            Some(ExerciseAdjustment {
                premiums: &source.premiums,
                carry: source.surface.carry(),
            }),
        )
    }

    fn direct(mut self) -> Result<Calibrated> {
        use crate::spline_qp::direct;
        let start = Instant::now();
        let (working, carry) = direct::prepare(self.chain, self.config)
            .with_context(|| format!("carry estimation failed for `{}` (pass 0)", self.name))?;
        self.timing.carry += start.elapsed();
        // Freeze the default at each delivery's initial forward. Another
        // delivery's OTM quotes cannot supply this one's smile.
        if self.config.quote_selection == super::QuoteSelection::ContractDefault
            && super::allows_delivery_fallback(self.chain.spec)
        {
            for group in working.calendar.groups() {
                let has_otm = group.expiries().iter().any(|&j| {
                    working.rows[working.expiries[j].rows.clone()]
                        .iter()
                        .any(|r| {
                            r.raw_spread().is_some()
                                && self.selection[j].includes(r.kind, r.strike / carry.f[j])
                        })
                });
                if !has_otm {
                    for &j in group.expiries() {
                        self.selection[j] = ResolvedQuoteSelection::All;
                    }
                }
            }
        }
        let start = Instant::now();
        let (surface, solver_status, cache, american_iterations) = direct::fit(
            self.chain,
            &working,
            &carry,
            self.config,
            &self.selection,
            self.anchor,
            &mut self.calendar_cuts,
        )
        .with_context(|| format!("direct American calibration failed for `{}`", self.name))?;
        self.timing.spline += start.elapsed();
        Ok(Calibrated {
            surface,
            solver_status,
            cache: Some(cache),
            american_iterations,
        })
    }

    fn carry(
        &mut self,
        pass: usize,
        adjustment: Option<ExerciseAdjustment<'_>>,
    ) -> Result<CarryCurve> {
        let start = Instant::now();
        let carry =
            estimate_carry(self.chain, adjustment, &self.config.carry).with_context(|| {
                format!("carry estimation failed for `{}` (pass {pass})", self.name)
            })?;
        self.timing.carry += start.elapsed();
        Ok(carry)
    }

    fn probe<'b>(
        &mut self,
        carry: &'b CarryCurve,
        stripped: Option<&[ExercisePremium]>,
    ) -> Result<Probe<'b>>
    where
        'a: 'b,
    {
        let start = Instant::now();
        let stage = stripped.map_or(ExercisePremiums::Unstripped, |p| {
            ExercisePremiums::Adjusted { premiums: p, carry }
        });
        let probe = Probe::fit(
            self.chain,
            carry,
            stage,
            &self.config.spline,
            &self.selection,
        )
        .with_context(|| format!("distribution probe failed for `{}`", self.name))?;
        self.timing.probe += start.elapsed();
        Ok(probe)
    }

    fn surface_builder(&self) -> impl Fn(SplineSolution, CarryCurve) -> Surface + use<> {
        let spec = self.chain.spec;
        let selection = self.selection.clone();
        let steps = self.config.american.min_tree_steps;
        let tolerance = self.config.spline.solver_tol;
        move |solution, carry| {
            Surface::new(solution, carry, spec, selection.clone(), steps, tolerance)
        }
    }

    fn certify(
        &mut self,
        probe: Probe<'_>,
        pass: usize,
        previous: Option<&Surface>,
    ) -> Result<Calibrated> {
        let start = Instant::now();
        let surface = self.surface_builder();
        let (surface, solver_status, cache) = probe
            .solve(self.anchor, previous, &mut self.calendar_cuts, surface)
            .with_context(|| format!("spline QP solve failed for `{}` (pass {pass})", self.name))?;
        self.timing.spline += start.elapsed();
        Ok(Calibrated {
            surface,
            solver_status,
            american_iterations: pass,
            cache: self.chain.spec.is_american().then_some(cache),
        })
    }

    fn reprice(&mut self, surface: Surface) -> Result<(Snapshot, TerminalPrices)> {
        let start = Instant::now();
        let market = TreeMarket::new(surface.carry(), &surface);
        let steps = surface.default_min_tree_steps;
        let batches = self.chain.map_expiries(|j| {
            let pricer = surface.expiry(j).unwrap().pricer();
            let mut entry = TerminalTree::new(market.for_expiry(j, steps));
            let rows = &self.chain.rows[self.chain.expiries[j].rows.clone()];
            let mut premiums = Vec::with_capacity(rows.len());
            for row in rows {
                premiums.push(
                    pricer
                        .effective_premium(row.kind, row.strike, &mut entry)
                        .at_expiries([self.chain.expiries[j].input_index])
                        .map_err(|e| {
                            let context =
                                e.context(ErrorKind::SolverFailure, "American repricing failed");
                            e.raise(context)
                        })?,
                );
            }
            Ok((premiums, entry))
        })?;
        let mut premiums = Vec::with_capacity(self.chain.rows.len());
        let cache = TerminalPrices::from_trees(
            steps,
            batches.into_iter().map(|(batch, tree)| {
                premiums.extend(batch);
                tree
            }),
        );
        self.timing.early_exercise += start.elapsed();
        Ok((Snapshot { surface, premiums }, cache))
    }
}

// Evaluate both rights at every listed tick. A paired strike only needs
// two array reads. Only final certification prices omitted contracts.
fn premium_residual(
    chain: &PreparedChain<'_>,
    stripped: &[ExercisePremium],
    repriced: &[ExercisePremium],
    missing: impl Fn(usize, OptionKind, f64) -> Result<Option<f64>>,
) -> Result<f64> {
    let mut maximum = 0_f64;
    for (j, range) in chain.expiry_rows().enumerate() {
        let index = chain.expiries[j].input_index;
        for i in range {
            let row = &chain.rows[i];
            let tick = row
                .opposite
                .map_or(row.tick, |other| row.tick.min(chain.rows[other].tick));
            maximum = maximum
                .max(ticks(repriced[i].value() - stripped[i].value(), tick).at_expiries([index])?);
            if row.opposite.is_none() {
                let other = match row.kind {
                    OptionKind::Call => OptionKind::Put,
                    OptionKind::Put => OptionKind::Call,
                };
                if let Some(delta) = missing(j, other, row.strike).at_expiries([index])? {
                    maximum = maximum.max(ticks(delta, tick).at_expiries([index])?);
                }
            }
        }
    }
    Ok(maximum)
}

enum Correction {
    Frozen,
    Coupled(CoupledStep),
}

// Anderson mixing for a calendar-constrained spot smile. A carry-only
// secant misses reversals transmitted through the stripped premiums.
#[derive(Default)]
struct CoupledStep {
    history: VecDeque<(Vec<f64>, Vec<f64>)>,
}

impl CoupledStep {
    fn advance(
        &mut self,
        chain: &PreparedChain<'_>,
        config: &CarryConfig,
        (curve, strip): (&CarryCurve, &[ExercisePremium]),
        (refit, repriced): (&CarryCurve, &[ExercisePremium]),
    ) -> (CarryCurve, Vec<ExercisePremium>) {
        let state = |curve: &CarryCurve, premiums: &[ExercisePremium]| {
            std::iter::once(curve.s0)
                .chain(curve.a.iter().copied())
                .chain(premiums.iter().map(|p| p.value()))
                .collect::<Vec<_>>()
        };
        let current = state(curve, strip);
        let trial = state(refit, repriced);
        let residual = difference(&trial, &current);
        let mut midpoint = current;
        add_scaled(&mut midpoint, &residual, 0.5);
        let mut next = midpoint.clone();

        // Modified Gram-Schmidt on residual differences. Apply the same
        // column operations to the price differences to avoid normal equations.
        let mut basis: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
        for (r, x) in self.history.iter().rev() {
            let mut q = difference(r, &residual);
            let mut z = difference(x, &midpoint);
            for (u, v) in &basis {
                let factor = -dot(u, &q);
                add_scaled(&mut q, u, factor);
                add_scaled(&mut z, v, factor);
            }
            let norm = length(&q);
            if norm <= f64::EPSILON.sqrt() * length(r) {
                continue;
            }
            for value in q.iter_mut().chain(&mut z) {
                *value /= norm;
            }
            add_scaled(&mut next, &z, -dot(&q, &residual));
            basis.push((q, z));
        }
        // Limit storage and orthogonalization to the four most recent directions.
        if self.history.len() == 4 {
            self.history.pop_front();
        }
        self.history.push_back((residual, midpoint));
        let (prices, premiums) = next.split_at(chain.expiries.len() + 1);
        if next.iter().all(|v| v.is_finite()) && premiums.iter().all(|&v| v >= 0.) {
            if let Some(carry) = refit.with_spot_prices(chain, prices[0], &prices[1..], config) {
                return (
                    carry,
                    premiums.iter().copied().map(ExercisePremium::new).collect(),
                );
            }
        }
        // Reject an infeasible extrapolation and restart from the raw solver step.
        self.history.clear();
        (refit.clone(), repriced.to_vec())
    }
}

fn difference(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

fn length(v: &[f64]) -> f64 {
    v.iter().copied().fold(0., f64::hypot)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn add_scaled(a: &mut [f64], b: &[f64], factor: f64) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += factor * y;
    }
}

#[cfg(test)]
fn test_calibration<'a>(
    chain: &'a PreparedChain<'a>,
    config: &'a FitConfig,
    timing: &'a mut Timing,
) -> Result<Calibration<'a>> {
    let selection = config.quote_selection.resolve(chain.spec)?;
    Ok(Calibration {
        chain,
        name: "calibration test",
        config,
        selection: vec![selection; chain.expiries.len()],
        anchor: None,
        calendar_cuts: Vec::new(),
        timing,
    })
}

#[test]
fn infeasible_coupled_extrapolation_restarts_from_the_raw_trial() -> Result<()> {
    let input = crate::spline_qp::tests::load_fixture("syn_american_discrete_div");
    let chain = input.prepare()?;
    let config = FitConfig::default();
    let fit = test_calibration(&chain, &config, &mut Timing::default())?.run()?;
    let carry = fit.surface.carry();
    let mut step = CoupledStep::default();
    // With carry fixed, the secant through 2 -> 3 and 5 -> 7 ticks
    // intersects the diagonal at an infeasible -1 tick.
    let advance = |step: &mut CoupledStep, x: [f64; 2], y: [f64; 2]| {
        let premiums = |values: [f64; 2]| {
            let mut premiums = vec![ExercisePremium::ZERO; chain.rows.len()];
            for (premium, value) in premiums.iter_mut().zip(values) {
                *premium = ExercisePremium::new(value * input.tick);
            }
            premiums
        };
        let (_, next) = step.advance(
            &chain,
            &CarryConfig::default(),
            (carry, &premiums(x)),
            (carry, &premiums(y)),
        );
        [next[0].value(), next[1].value()]
    };
    advance(&mut step, [2., 0.], [3., 0.]);
    assert_eq!(
        advance(&mut step, [5., 0.], [7., 0.]),
        [7. * input.tick, 0.]
    );
    // A new direction exposes stale history on the very first update after rejection.
    let restart = |step: &mut CoupledStep| advance(step, [2., 3.], [3., 4.]);
    assert_eq!(restart(&mut step), restart(&mut CoupledStep::default()));
    // Opposite residuals have their fixed point halfway between the two inputs.
    let next = advance(&mut step, [5., 6.], [4., 5.]);
    approx::assert_abs_diff_eq!(next[0], 3.5 * input.tick, epsilon = 1e-12);
    approx::assert_abs_diff_eq!(next[1], 4.5 * input.tick, epsilon = 1e-12);
    Ok(())
}

#[test]
fn coupled_certification_checks_the_strip_used_in_the_solve() -> Result<()> {
    let mut input = crate::spline_qp::tests::load_fixture("syn_american_discrete_div");
    // An unpaired deep ITM put isolates the strip check from the smile targets.
    let mut put = crate::Quote::ask_only(OptionKind::Put, 200., 110.);
    put.tick = Some(0.0001);
    input.expiries.last_mut().unwrap().quotes.push(put);
    let chain = input.prepare()?;
    let config = FitConfig::default();
    let fit = test_calibration(&chain, &config, &mut Timing::default())?.run()?;
    let mut timing = Timing::default();
    let mut calibration = test_calibration(&chain, &config, &mut timing)?;
    let (mut source, _) = calibration.reprice(fit.surface)?;
    let mut step = CoupledStep::default();
    let mut strip = source.premiums.clone();
    let mut check = calibration.verify(source.surface.clone(), &strip, None, 0)?;
    let mut pass = 0;
    let fit = loop {
        pass += 1;
        (source, strip) = calibration.coupled_update(&mut step, check, &strip)?;
        match calibration.solve_update(&source, Some(&strip), pass)? {
            ControlFlow::Break(fit) => break fit,
            ControlFlow::Continue(next) => check = next,
        }
    };
    let tol = config.american.tolerance_ticks;
    for (expiry, range) in fit.surface.expiries().zip(chain.expiry_rows()) {
        for j in range {
            let row = &chain.rows[j];
            let premium = expiry.price(row.kind, row.strike)?
                - expiry.european_price(row.kind, row.strike)?;
            assert!((premium - strip[j].value()).abs() < tol * row.tick);
        }
    }
    let i = chain
        .rows
        .iter()
        .position(|r| r.strike == 200. && r.kind == OptionKind::Put)
        .unwrap();
    let expiry = fit.surface.expiries().last().unwrap();
    let premium =
        expiry.price(OptionKind::Put, 200.)? - expiry.european_price(OptionKind::Put, 200.)?;
    for factor in [0.99, 1.01] {
        strip[i] = ExercisePremium::new(premium + factor * tol * chain.rows[i].tick);
        assert_eq!(
            calibration
                .solve_update(&source, Some(&strip), pass)?
                .is_break(),
            factor < 1.
        );
    }
    Ok(())
}

#[test]
fn carry_convergence_respects_an_unpaired_finer_tick() -> Result<()> {
    let mut input = crate::spline_qp::tests::load_fixture("syn_american_discrete_div");
    input.expiries.truncate(1);
    let strike = 200.;
    input.expiries[0]
        .quotes
        .push(crate::Quote::ask_only(OptionKind::Put, strike, 110.));
    let chain = input.prepare()?;
    let config = FitConfig::default();
    let surface = test_calibration(&chain, &config, &mut Timing::default())?
        .run()?
        .surface;
    let tol = config.american.tolerance_ticks;
    // Move prepaid inside the coarse budget, then hold the surface and strip fixed.
    let carry = surface.carry();
    let shifted = carry
        .with_spot_prices(
            &chain,
            carry.s0,
            &[carry.a[0] - 0.5 * tol * input.tick],
            &config.carry,
        )
        .unwrap();
    let surface = surface.with_carry(shifted);
    let verify = |tick| -> Result<Verification> {
        let mut book = input.clone();
        book.expiries[0].quotes.last_mut().unwrap().tick = tick;
        let chain = book.prepare()?;
        let mut timing = Timing::default();
        let mut calibration = test_calibration(&chain, &config, &mut timing)?;
        let (source, _) = calibration.reprice(surface.clone())?;
        calibration.verify(source.surface, &source.premiums, None, 0)
    };
    let coarse = verify(None)?;
    assert!(coarse.converged(tol));
    let parity = |c: &CarryCurve| strike * c.d[0] - c.a[0];
    let delta = (parity(&coarse.trial) - parity(surface.carry())).abs();
    assert!(delta > 0. && delta < 0.99 * tol * input.tick);
    for factor in [0.99, 1.01] {
        let fine = verify(Some(delta / (factor * tol)))?;
        assert_eq!(fine.converged(tol), factor < 1.);
    }
    Ok(())
}

#[test]
fn listed_premium_check_matches_both_rights_at_every_quote_tick() -> Result<()> {
    use OptionKind::Call;
    use OptionKind::Put;

    use crate::ContractSpec;
    use crate::ExerciseStyle::American;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::Quote;

    let mut quotes = vec![
        Quote::call(100., 4., 4.1),
        Quote::put(100., 4., 4.1),
        Quote::call(110., 1., 1.1),
        Quote::put(90., 1., 1.1),
        Quote::put(95., 2., 2.1),
    ];
    for _ in 0..2 {
        for (kind, strike) in [
            (Call, 100.),
            (Put, 100.),
            (Call, 90.),
            (Put, 110.),
            (Put, 95.),
        ] {
            // Make the opposite quote decisive at the paired strike.
            for q in &mut quotes {
                q.tick = Some(if q.strike == 100. && q.kind != kind {
                    0.005
                } else {
                    0.02
                });
            }
            let book = ExpiryQuotes::new(0.25, quotes.clone());
            let input = OptionChain::new(ContractSpec::linear_spot(American), 0.01, vec![book]);
            let chain = input.prepare()?;
            let delta = |right, k| {
                if (right, k) == (kind, strike) {
                    -0.125
                } else if k == 95. && right == Put {
                    0.015625
                } else {
                    0.
                }
            };
            let from = vec![ExercisePremium::new(0.25); quotes.len()];
            let to = chain
                .rows
                .iter()
                .map(|r| ExercisePremium::new(0.25 + delta(r.kind, r.strike)))
                .collect::<Vec<_>>();
            let actual =
                premium_residual(&chain, &from, &to, |_, right, k| Ok(Some(delta(right, k))))?;
            let mut expected = 0_f64;
            for q in &quotes {
                for right in [Call, Put] {
                    expected = expected.max(delta(right, q.strike).abs() / q.tick.unwrap());
                }
            }
            assert_eq!(actual, expected);
        }
        quotes.reverse();
    }
    Ok(())
}
