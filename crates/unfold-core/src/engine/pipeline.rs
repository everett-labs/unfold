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

//! Fit European curves at fixed carry or jointly calibrate American prices and carry.

use std::time::Instant;

use crate::book::OptionChain;
use crate::calibrate::AmericanFit;
use crate::calibrate::AmericanFitConfig;
use crate::calibrate::AmericanSeed;
use crate::calibrate::AmericanSolver;
use crate::calibrate::CashPolicy;
use crate::calibrate::Probe;
use crate::engine::FitConfig;
use crate::engine::Timing;
use crate::engine::fit::Calibration;
use crate::engine::fit::fit;
use crate::ir::chain::PreparedChain;
use crate::ir::contract::QuoteSelection;
use crate::ir::contract::ResolvedQuoteSelection;
use crate::ir::surface::FittedSurface;
use crate::parity::ParitySolver;
use crate::parity::ScreenedCarry;
use crate::pricing::american::TerminalPrices;
use crate::pricing::clock::Anchor;
use crate::support::error::Result;
use crate::support::error::ResultContextExt;
use crate::support::error::SolverStatus;

pub(crate) struct Pipeline<'a> {
    cfg: &'a FitConfig,
}

impl<'a> Pipeline<'a> {
    pub(crate) fn new(cfg: &'a FitConfig) -> Self {
        Self { cfg }
    }

    pub(crate) fn fit(
        &self,
        input: &OptionChain,
        anchor: Option<Anchor<'_>>,
    ) -> Result<Calibration> {
        fit(input, self.cfg, anchor)
    }
}

pub(super) struct CalibrationRun<'a> {
    pub(super) chain: &'a PreparedChain<'a>,
    pub(super) name: &'a str,
    pub(super) config: &'a FitConfig,
    pub(super) selection: Vec<ResolvedQuoteSelection>,
    pub(super) anchor: Option<Anchor<'a>>,
    pub(super) cash_policy: CashPolicy,
    pub(super) timing: &'a mut Timing,
}

pub(super) struct Calibrated {
    pub(super) surface: FittedSurface,
    pub(super) cache: Option<TerminalPrices>,
    pub(super) solver_status: SolverStatus,
    pub(super) american_iterations: usize,
}

impl CalibrationRun<'_> {
    pub(super) fn run(self) -> Result<Calibrated> {
        if self.chain.spec.is_american() {
            self.american()
        } else {
            self.european()
        }
    }

    fn european(self) -> Result<Calibrated> {
        let start = Instant::now();
        let carry = ParitySolver::new(&self.config.carry)
            .estimate(self.chain)
            .with_context(|| format!("carry estimation failed for `{}`", self.name))?;
        self.timing.carry += start.elapsed();

        let start = Instant::now();
        let probe = Probe::fit(
            self.chain,
            &carry,
            self.config.quote_selection,
            &self.config.spline,
            &self.selection,
        )
        .with_context(|| format!("distribution probe failed for `{}`", self.name))?;
        self.timing.probe += start.elapsed();

        let start = Instant::now();
        let (surface, solver_status) = probe
            .solve(
                self.anchor,
                &self.selection,
                self.config.american.min_tree_steps,
            )
            .with_context(|| format!("spline QP solve failed for `{}`", self.name))?;
        self.timing.spline += start.elapsed();
        Ok(Calibrated {
            surface,
            solver_status,
            cache: None,
            american_iterations: 0,
        })
    }

    fn american(mut self) -> Result<Calibrated> {
        let american_cfg = american_config(self.config);
        let start = Instant::now();
        let screened = ParitySolver::new(&self.config.carry)
            .screen_american(self.chain, self.config.quote_selection)
            .with_context(|| format!("carry estimation failed for `{}`", self.name))?;
        self.timing.carry += start.elapsed();
        // Freeze the default at each delivery's initial forward. Another
        // delivery's OTM quotes cannot supply this one's smile.
        if self.config.quote_selection == QuoteSelection::ContractDefault
            && self.chain.spec.allows_delivery_fallback()
        {
            for group in screened.working.calendar.groups() {
                let has_otm = group.expiries().iter().any(|&j| {
                    screened.working.rows[screened.working.expiries[j].rows.clone()]
                        .iter()
                        .any(|r| {
                            r.raw_spread().is_some()
                                && self.selection[j]
                                    .includes(r.kind, r.strike / screened.carry.f[j])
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
        let AmericanFit {
            surface,
            status: solver_status,
            mut cache,
            passes: american_iterations,
        } = AmericanSolver::new(&american_cfg)
            .fit(
                self.chain,
                &screened.working,
                american_seed(&screened),
                &self.selection,
                self.anchor,
                self.cash_policy,
            )
            .with_context(|| format!("direct American calibration failed for `{}`", self.name))?;
        self.timing.spline += start.elapsed();
        // Published prices use the refined exercise grid.
        cache.retain_refined();
        Ok(Calibrated {
            surface,
            solver_status,
            cache: Some(cache),
            american_iterations,
        })
    }
}

fn american_config(cfg: &FitConfig) -> AmericanFitConfig {
    AmericanFitConfig {
        quote_selection: cfg.quote_selection,
        allow_negative_rates: cfg.carry.allow_negative_rates,
        max_rate: cfg.carry.max_rate,
        american: cfg.american.clone(),
        spline: cfg.spline.clone(),
    }
}

fn american_seed<'a>(screened: &'a ScreenedCarry<'_>) -> AmericanSeed<'a> {
    AmericanSeed {
        carry: &screened.carry,
        plateaus: &screened.plateaus,
    }
}

#[cfg(test)]
impl Pipeline<'_> {
    pub(crate) fn american_config(&self) -> AmericanFitConfig {
        american_config(self.cfg)
    }

    pub(crate) fn american_seed<'a>(&self, screened: &'a ScreenedCarry<'_>) -> AmericanSeed<'a> {
        american_seed(screened)
    }
}
