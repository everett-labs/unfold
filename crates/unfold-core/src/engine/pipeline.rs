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

use std::time::Duration;
use std::time::Instant;

use serde::Deserialize;
use serde::Serialize;

use crate::book::OptionChain;
use crate::calibrate::AmericanFit;
use crate::calibrate::AmericanFitConfig;
use crate::calibrate::AmericanSeed;
use crate::calibrate::AmericanSolver;
use crate::calibrate::CashPolicy;
use crate::calibrate::Probe;
use crate::engine::config::FitConfig;
use crate::ir::chain::PreparedChain;
use crate::ir::contract::QuoteSelection;
use crate::ir::contract::ResolvedQuoteSelection;
use crate::ir::spline::DEFAULT_SHAPE_TOLERANCE;
use crate::ir::surface::FittedSurface;
use crate::parity::ParitySolver;
use crate::parity::ScreenedCarry;
use crate::pricing::american::TerminalPrices;
use crate::pricing::calendar::CalendarPricers;
use crate::pricing::clock::Anchor;
use crate::query::audit::audit_surface_ref;
use crate::query::cache::QueryCache;
use crate::query::cache::QuerySurface;
use crate::support::error::Result;
use crate::support::error::ResultContextExt;
use crate::support::error::SolverStatus;

/// Wall-clock time by stage across all fitting passes.
///
/// Rust fields use [`Duration`]. Serde encodes fractional milliseconds under
/// field names ending in `_ms`, such as `total_ms`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Timing {
    /// From input preparation through quote evaluation, including overhead between stages.
    #[serde(rename = "total_ms", with = "milliseconds")]
    pub total: Duration,
    /// Preparing the option chain and resolving quote selection.
    #[serde(rename = "prepare_ms", with = "milliseconds")]
    pub prepare: Duration,
    /// Estimating initial carry from parity, including American quote screening.
    #[serde(rename = "carry_ms", with = "milliseconds")]
    pub carry: Duration,
    /// Estimating widths, building grids and fitting preliminary European curves.
    /// Zero for American fits, which include this work in [`Self::spline`].
    #[serde(rename = "probe_ms", with = "milliseconds")]
    pub probe: Duration,
    /// Solving the spline and building the surface. For American options this
    /// includes spot dividend seeding, preliminary curves, tree
    /// pricing, carry updates and calendar checks.
    #[serde(rename = "spline_ms", with = "milliseconds")]
    pub spline: Duration,
    /// Reserved for separate early exercise updates. Always zero. American
    /// tree pricing during fitting is included in [`Self::spline`].
    #[serde(rename = "early_exercise_ms", with = "milliseconds")]
    pub early_exercise: Duration,
    /// Auditing the final surface. Zero when the audit is disabled.
    #[serde(rename = "audit_ms", with = "milliseconds")]
    pub audit: Duration,
    /// Repricing input quotes to compute [`QuoteFitMetrics`](crate::QuoteFitMetrics).
    #[serde(rename = "quote_fit_ms", with = "milliseconds")]
    pub quote_fit: Duration,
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

pub(super) fn american_config(cfg: &FitConfig) -> AmericanFitConfig {
    AmericanFitConfig {
        quote_selection: cfg.quote_selection,
        allow_negative_rates: cfg.carry.allow_negative_rates,
        max_rate: cfg.carry.max_rate,
        american: cfg.american.clone(),
        spline: cfg.spline.clone(),
    }
}

pub(super) fn american_seed<'a>(screened: &'a ScreenedCarry<'_>) -> AmericanSeed<'a> {
    AmericanSeed {
        carry: &screened.carry,
        plateaus: &screened.plateaus,
    }
}

pub(super) struct Counterfactual {
    data: FittedSurface,
    cache: QueryCache,
    steps: usize,
}

impl Counterfactual {
    pub(super) fn view(&self) -> QuerySurface<'_> {
        self.cache.view(self.data.as_ref(), self.steps)
    }
}

pub(super) fn solve_counterfactual(
    input: &OptionChain,
    cfg: &FitConfig,
    anchor: Option<Anchor<'_>>,
    cash_policy: CashPolicy,
) -> Option<Counterfactual> {
    let chain = input.prepare().ok()?;
    let name = input.label.as_deref().unwrap_or("option chain");
    let selection = cfg.quote_selection.resolve(chain.spec).ok()?;
    let mut timing = Timing::default();
    let Calibrated {
        mut cache, surface, ..
    } = CalibrationRun {
        chain: &chain,
        name,
        config: cfg,
        selection: vec![selection; chain.expiries.len()],
        anchor,
        cash_policy,
        timing: &mut timing,
    }
    .run()
    .ok()?;
    let query_cache = QueryCache::new(surface.as_ref());
    let view = query_cache.view(surface.as_ref(), cfg.american.min_tree_steps);
    let audit = audit_surface_ref(
        view,
        Some(&chain),
        DEFAULT_SHAPE_TOLERANCE,
        CalendarPricers::DEFAULT_TOLERANCE,
        cache.as_mut(),
    )
    .ok()?;
    audit.passed.then_some(Counterfactual {
        data: surface,
        cache: query_cache,
        steps: cfg.american.min_tree_steps,
    })
}

mod milliseconds {
    use std::time::Duration;

    use serde::Deserialize;
    use serde::Deserializer;
    use serde::Serializer;
    use serde::de::Error;

    pub(super) fn serialize<S: Serializer>(
        duration: &Duration,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_f64(duration.as_nanos() as f64 / 1_000_000.0)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Duration, D::Error> {
        let ms = f64::deserialize(deserializer)?;
        if !ms.is_finite() || ms < 0.0 {
            return Err(D::Error::custom(
                "expected finite, non-negative milliseconds",
            ));
        }
        Duration::try_from_secs_f64(ms / 1000.0).map_err(D::Error::custom)
    }
}
