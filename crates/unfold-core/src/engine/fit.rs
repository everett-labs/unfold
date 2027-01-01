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

use std::time::Instant;

use serde::Deserialize;
use serde::Serialize;

use crate::book::OptionChain;
use crate::calibrate::CashPolicy;
use crate::engine::confidence::CalibrationConfidence;
use crate::engine::confidence::assess;
use crate::engine::config::FitConfig;
use crate::engine::metrics::QuoteFitMetrics;
use crate::engine::metrics::Timing;
use crate::engine::pipeline::Calibrated;
use crate::engine::pipeline::CalibrationRun;
use crate::ir::spline::DEFAULT_SHAPE_TOLERANCE;
use crate::ir::surface::FittedSurface;
use crate::pricing::calendar::CalendarPricers;
use crate::pricing::clock::Anchor;
use crate::query::audit::AuditReport;
use crate::query::audit::audit_surface_ref;
use crate::query::cache::QueryCache;
use crate::support::error::Result;
use crate::support::error::SolverStatus;

/// Quote errors, timings and solver status for a completed [`Fit`](crate::Fit).
///
/// A completed fit can still fail the checks in [`Fit::audit`](crate::Fit::audit).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Diagnostics {
    /// Number of fitted maturities.
    pub n_expiries: usize,
    /// Input quotes before quote selection, including rows without both prices.
    pub n_quotes: usize,
    /// Repricing errors against selected spreads. Percentages allow `1e-4` ticks of slack.
    pub quote_fit: QuoteFitMetrics,
    /// Elapsed time by stage, summed across fitting passes.
    pub timing: Timing,
    /// Final spline status. American fits report [`SolverStatus::AlmostSolved`]
    /// if any delivery's accepted solve used relaxed tolerances.
    pub solver_status: SolverStatus,
    /// Joint updates after the preliminary fit, zero for European exercise.
    /// Includes retries, dividend debiasing and recertification. Futures report
    /// the maximum across deliveries.
    pub american_iterations: usize,
    /// Economic evidence and sensitivity diagnostics, separate from
    /// [`AuditReport`](crate::AuditReport).
    #[serde(default)]
    pub confidence: CalibrationConfidence,
}

pub(crate) struct Calibration {
    pub(crate) surface: FittedSurface,
    pub(crate) cache: QueryCache,
    pub(crate) audit: Option<AuditReport>,
    pub(crate) diagnostics: Diagnostics,
}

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
        let cfg = self.cfg;
        let start = Instant::now();
        let chain = &input.prepare()?;
        let name = input.label.as_deref().unwrap_or("option chain");
        let selection = cfg.quote_selection.resolve(chain.spec)?;
        let mut timing = Timing {
            prepare: start.elapsed(),
            ..Timing::default()
        };

        let Calibrated {
            mut cache,
            surface,
            solver_status,
            american_iterations,
        } = CalibrationRun {
            chain,
            name,
            config: cfg,
            selection: vec![selection; chain.expiries.len()],
            anchor,
            cash_policy: CashPolicy::Joint,
            timing: &mut timing,
        }
        .run()?;

        // prepare() validated this chain before fitting. Only standalone queries
        // need to validate a separate snapshot.
        let query_cache = QueryCache::new(surface.as_ref());
        let view = query_cache.view(surface.as_ref(), cfg.american.min_tree_steps);
        let audit = if cfg.run_audit {
            let t0 = Instant::now();
            let report = audit_surface_ref(
                view,
                Some(chain),
                DEFAULT_SHAPE_TOLERANCE,
                CalendarPricers::DEFAULT_TOLERANCE,
                cache.as_mut(),
            )?;
            timing.audit = t0.elapsed();
            Some(report)
        } else {
            None
        };
        let t0 = Instant::now();
        let quote_fit = QuoteFitMetrics::evaluate(view, chain, 1e-4, cache.as_ref())?;
        timing.quote_fit = t0.elapsed();
        let confidence = assess(input, chain, view, audit.as_ref(), cfg, anchor);
        timing.total = start.elapsed();

        let diagnostics = Diagnostics {
            n_expiries: view.n_expiries(),
            n_quotes: chain.rows.len(),
            quote_fit,
            timing,
            solver_status,
            american_iterations,
            confidence,
        };

        Ok(Calibration {
            cache: query_cache,
            surface,
            audit,
            diagnostics,
        })
    }
}

#[cfg(test)]
use crate::calibrate::AmericanFitConfig;
#[cfg(test)]
use crate::calibrate::AmericanSeed;
#[cfg(test)]
use crate::engine::pipeline::american_config;
#[cfg(test)]
use crate::engine::pipeline::american_seed;
#[cfg(test)]
use crate::parity::ScreenedCarry;

#[cfg(test)]
impl Pipeline<'_> {
    pub(crate) fn american_config(&self) -> AmericanFitConfig {
        american_config(self.cfg)
    }

    pub(crate) fn american_seed<'a>(&self, screened: &'a ScreenedCarry<'_>) -> AmericanSeed<'a> {
        american_seed(screened)
    }
}
