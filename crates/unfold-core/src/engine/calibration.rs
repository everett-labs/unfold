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

use std::time::Instant;

use super::FitConfig;
use super::ResolvedQuoteSelection;
use super::SolverStatus;
use super::Timing;
use crate::american::TreeMarket;
use crate::carry::CarryCurve;
use crate::carry::ExerciseAdjustment;
use crate::carry::estimate_carry;
use crate::chain::PreparedChain;
use crate::error::Result;
use crate::error::ResultContextExt;
use crate::prices::ExercisePremium;
use crate::prices::ExercisePremiums;
use crate::spline_qp::Probe;
use crate::spline_qp::Surface;

pub(super) struct Calibration<'a> {
    pub chain: &'a PreparedChain<'a>,
    pub name: &'a str,
    pub config: &'a FitConfig,
    pub selection: ResolvedQuoteSelection,
    pub anchor: Option<&'a Surface>,
    pub timing: &'a mut Timing,
}

pub(super) struct Calibrated {
    pub surface: Surface,
    pub solver_status: SolverStatus,
    pub american_iterations: usize,
}

enum Pass {
    Probe(Surface),
    Final(Calibrated),
}

impl Calibration<'_> {
    pub fn run(mut self) -> Result<Calibrated> {
        // European prices need no premium updates, so pass zero is final.
        let final_pass = !self.chain.spec.is_american();
        let carry = self.carry(0, None)?;
        let mut previous =
            match self.fit_surface(0, carry, ExercisePremiums::Unstripped, final_pass)? {
                Pass::Probe(surface) => surface,
                Pass::Final(fit) => return Ok(fit),
            };

        // Index premiums by unfiltered rows, including one-sided quotes.
        let mut premiums = vec![ExercisePremium::ZERO; self.chain.rows.len()];
        self.update_premiums(previous.carry(), &previous, &mut premiums);

        let config = &self.config.american;
        for pass in 1..=config.max_iterations {
            // Estimate new carry from the last premiums. The volatility smile
            // and variance clock still come from the previous surface.
            let adjustment = ExerciseAdjustment {
                premiums: &premiums,
                dividends: previous.carry().dividends(),
            };
            let carry = self.carry(pass, Some(adjustment))?;
            let change = self.update_premiums(&carry, &previous, &mut premiums);
            let converged = pass >= 2 && change < config.premium_tolerance;
            let final_pass = converged || pass == config.max_iterations;
            previous = match self.fit_surface(
                pass,
                carry,
                ExercisePremiums::Stripped(&premiums),
                final_pass,
            )? {
                Pass::Probe(surface) => surface,
                Pass::Final(fit) => return Ok(fit),
            };
        }
        unreachable!("the last American pass is always final")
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

    fn fit_surface(
        &mut self,
        pass: usize,
        carry: CarryCurve,
        premiums: ExercisePremiums<'_>,
        final_pass: bool,
    ) -> Result<Pass> {
        let start = Instant::now();
        let spline = &self.config.spline;
        let probe = Probe::fit(self.chain, &carry, premiums, spline, self.selection).with_context(
            || {
                format!(
                    "distribution probe failed for `{}` (pass {pass})",
                    self.name
                )
            },
        )?;
        // The exercise tree needs only a volatility estimate. Reserve the
        // joint solve, anchor and calendar certification for the returned fit.
        let surface = |solution, carry| {
            Surface::new(
                solution,
                carry,
                self.chain.spec,
                self.selection,
                self.config.american.min_tree_steps,
                spline.solver_tol,
            )
        };
        if !final_pass {
            let estimate = surface(probe.into_solution(), carry);
            self.timing.probe += start.elapsed();
            return Ok(Pass::Probe(estimate));
        }
        self.timing.probe += start.elapsed();
        let start = Instant::now();
        let (surface, solver_status) = probe
            .solve(self.anchor, surface)
            .with_context(|| format!("spline QP solve failed for `{}` (pass {pass})", self.name))?;
        self.timing.spline += start.elapsed();
        Ok(Pass::Final(Calibrated {
            surface,
            solver_status,
            american_iterations: pass,
        }))
    }

    /// Overwrite premiums in contract units and return the largest absolute change.
    fn update_premiums(
        &mut self,
        carry: &CarryCurve,
        previous: &Surface,
        premiums: &mut [ExercisePremium],
    ) -> f64 {
        let start = Instant::now();
        let min_steps = self.config.american.min_tree_steps;
        let market = TreeMarket::new(carry, previous);
        let mut max_change = 0.0_f64;
        for (j, rows) in self.chain.expiry_rows().enumerate() {
            let tree = market.for_expiry(j, min_steps);
            let reprice = |kind, k| tree.price(kind, k, previous.exercise_iv(j, k)).premium();
            for i in rows {
                let row = &self.chain.rows[i];
                let premium = reprice(row.kind, row.strike);
                max_change = max_change.max((premium.value() - premiums[i].value()).abs());
                premiums[i] = premium;
            }
        }
        self.timing.early_exercise += start.elapsed();
        max_change
    }
}
