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
use crate::american::american_eep_single;
use crate::american::spot_tree_steps;
use crate::carry::CarryCurve;
use crate::carry::estimate_carry;
use crate::chain::OptionKind;
use crate::chain::PreparedChain;
use crate::error::Result;
use crate::error::ResultContextExt;
use crate::market::CalibrationQuotes;
use crate::prior::fit_wing_prior;
use crate::spline_qp::Surface;
use crate::spline_qp::solve_spline_qp;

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

impl Calibration<'_> {
    pub fn run(mut self) -> Result<Calibrated> {
        // Pass zero treats the observed prices as European.
        let american = self.chain.spec.is_american();
        let carry = self.carry(0, None)?;
        let mut fit = self.fit_surface(0, carry, None, !american)?;
        if !american {
            return Ok(fit);
        }

        // Index premiums by unfiltered rows, including one-sided quotes.
        let mut premiums = vec![0.0; self.chain.rows.len()];
        self.update_premiums(fit.surface.carry(), &fit.surface, &mut premiums);

        let config = &self.config.american;
        for pass in 1..=config.max_iterations {
            // Estimate new carry from the last premiums. The volatility smile
            // and variance clock still come from the previous surface.
            let carry = self.carry(pass, Some(&premiums))?;
            let change = self.update_premiums(&carry, &fit.surface, &mut premiums);
            let converged = pass >= 2 && change < config.premium_tolerance;
            let final_pass = converged || pass == config.max_iterations;
            fit = self.fit_surface(pass, carry, Some(&premiums), final_pass)?;
            if final_pass {
                break;
            }
        }
        Ok(fit)
    }

    fn carry(&mut self, pass: usize, premiums: Option<&[f64]>) -> Result<CarryCurve> {
        let start = Instant::now();
        let carry =
            estimate_carry(self.chain, premiums, &self.config.carry).with_context(|| {
                format!("carry estimation failed for `{}` (pass {pass})", self.name)
            })?;
        self.timing.carry += start.elapsed();
        Ok(carry)
    }

    fn fit_surface(
        &mut self,
        pass: usize,
        carry: CarryCurve,
        premiums: Option<&[f64]>,
        final_pass: bool,
    ) -> Result<Calibrated> {
        let start = Instant::now();
        let quotes = CalibrationQuotes::new(self.chain, &carry, premiums);
        let prior = fit_wing_prior(&quotes, &self.config.prior).with_context(|| {
            format!(
                "wing prior calibration failed for `{}` (pass {pass})",
                self.name
            )
        })?;
        self.timing.prior += start.elapsed();

        // Only refine between-knot calendar constraints on the returned surface.
        let mut spline = self.config.spline.clone();
        if !final_pass {
            spline.max_cal_refinements = 0;
        }
        let start = Instant::now();
        let (solution, solver_status) =
            solve_spline_qp(&quotes, &prior, &spline, self.selection, self.anchor).with_context(
                || format!("spline QP solve failed for `{}` (pass {pass})", self.name),
            )?;
        let surface = Surface::new(
            solution,
            carry,
            prior,
            self.chain.spec,
            self.selection,
            self.config.american.min_tree_steps,
        );
        self.timing.spline += start.elapsed();
        Ok(Calibrated {
            surface,
            solver_status,
            american_iterations: pass,
        })
    }

    /// Overwrite premiums in contract units and return the largest absolute change.
    fn update_premiums(
        &mut self,
        carry: &CarryCurve,
        previous: &Surface,
        premiums: &mut [f64],
    ) -> f64 {
        let start = Instant::now();
        let min_steps = self.config.american.min_tree_steps;
        let futures = self.chain.spec.is_futures();
        let schedule = (!futures).then(|| carry.tree_schedule(&previous.t_knots_all));
        let mut max_change = 0.0_f64;
        for (j, rows) in self.chain.expiry_rows().enumerate() {
            let t = carry.times[j];
            let rate = carry.r[j];
            let (underlying, yield_rate, steps, dividends, clock) = if futures {
                (carry.f[j], rate, min_steps, Vec::new(), None)
            } else {
                let (yield_rate, dividends) = carry.tree_dividends(j);
                let clock = (j > 0).then(|| previous.atm_var_schedule(j));
                (
                    carry.s0,
                    yield_rate,
                    spot_tree_steps(min_steps, t),
                    dividends,
                    clock,
                )
            };
            for i in rows {
                let row = &self.chain.rows[i];
                let sigma = previous.iv_for_eep_scalar(j, row.strike);
                let (_, _, premium) = american_eep_single(
                    underlying,
                    row.strike,
                    t,
                    rate,
                    yield_rate,
                    sigma,
                    row.kind == OptionKind::Call,
                    steps,
                    &dividends,
                    Some(carry.f[j]),
                    schedule.as_ref(),
                    clock,
                );
                max_change = max_change.max((premium - premiums[i]).abs());
                premiums[i] = premium;
            }
        }
        self.timing.early_exercise += start.elapsed();
        max_change
    }
}
