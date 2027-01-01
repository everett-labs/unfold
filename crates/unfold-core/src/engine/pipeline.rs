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

use crate::calibrate::american::CashPolicy;
use crate::calibrate::american::DirectConfig;
use crate::calibrate::american::DirectFit;
use crate::calibrate::american::DirectPlateau;
use crate::calibrate::american::DirectSeed;
use crate::calibrate::american::fit as direct_fit;
use crate::calibrate::european::Probe;
use crate::engine::FitConfig;
use crate::engine::Timing;
use crate::ir::chain::PreparedChain;
use crate::ir::contract::QuoteSelection;
use crate::ir::contract::ResolvedQuoteSelection;
use crate::parity::estimate_carry;
use crate::parity::screen::ScreenedCarry;
use crate::parity::screen::prepare as screen_carry;
use crate::pricing::american::TerminalPrices;
use crate::pricing::surface::Surface;
use crate::support::error::Result;
use crate::support::error::ResultContextExt;
use crate::support::error::SolverStatus;

impl From<&FitConfig> for DirectConfig {
    fn from(cfg: &FitConfig) -> Self {
        Self {
            quote_selection: cfg.quote_selection,
            allow_negative_rates: cfg.carry.allow_negative_rates,
            max_rate: cfg.carry.max_rate,
            american: cfg.american.clone(),
            spline: cfg.spline.clone(),
        }
    }
}

impl<'a> From<&'a ScreenedCarry<'_>> for DirectSeed<'a> {
    fn from(screened: &'a ScreenedCarry<'_>) -> Self {
        Self {
            carry: &screened.carry,
            plateaus: screened
                .plateaus
                .iter()
                .map(|p| DirectPlateau {
                    expiry: p.expiry,
                    discount: p.discount,
                    dividend_pv: p.dividend_pv,
                })
                .collect(),
        }
    }
}

pub(super) struct Calibration<'a> {
    pub chain: &'a PreparedChain<'a>,
    pub name: &'a str,
    pub config: &'a FitConfig,
    pub selection: Vec<ResolvedQuoteSelection>,
    pub anchor: Option<&'a Surface>,
    pub cash_policy: CashPolicy,
    pub timing: &'a mut Timing,
}

pub(super) struct Calibrated {
    pub surface: Surface,
    pub cache: Option<TerminalPrices>,
    pub solver_status: SolverStatus,
    pub american_iterations: usize,
}

impl Calibration<'_> {
    pub fn run(self) -> Result<Calibrated> {
        if self.chain.spec.is_american() {
            self.direct()
        } else {
            self.european()
        }
    }

    fn european(self) -> Result<Calibrated> {
        let start = Instant::now();
        let carry = estimate_carry(self.chain, &self.config.carry)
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
            .solve(self.anchor, |solution, carry| {
                Surface::new(
                    solution,
                    carry,
                    self.chain.spec,
                    self.selection.clone(),
                    self.config.american.min_tree_steps,
                    self.config.spline.solver_tol,
                )
            })
            .with_context(|| format!("spline QP solve failed for `{}`", self.name))?;
        self.timing.spline += start.elapsed();
        Ok(Calibrated {
            surface,
            solver_status,
            cache: None,
            american_iterations: 0,
        })
    }

    fn direct(mut self) -> Result<Calibrated> {
        let direct_cfg = DirectConfig::from(self.config);
        let start = Instant::now();
        let screened = screen_carry(self.chain, &self.config.carry, self.config.quote_selection)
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
        let DirectFit {
            mut surface,
            status: solver_status,
            mut cache,
            passes: american_iterations,
        } = direct_fit(
            self.chain,
            &screened.working,
            DirectSeed::from(&screened),
            &direct_cfg,
            &self.selection,
            self.anchor,
            self.cash_policy,
        )
        .with_context(|| format!("direct American calibration failed for `{}`", self.name))?;
        self.timing.spline += start.elapsed();
        // SQP evaluates prices and their tangents on the same uniform
        // variance grid. Retain only refined calendar trees and switch
        // published pricing to the refined exercise grid so audits, quote
        // scores and counterfactual checks match standalone prices,
        // including after snapshot export.
        surface.refine_exercise = true;
        cache.retain_refined();
        Ok(Calibrated {
            surface,
            solver_status,
            cache: Some(cache),
            american_iterations,
        })
    }
}
