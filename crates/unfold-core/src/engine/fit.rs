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

use crate::book::OptionChain;
use crate::calibrate::CashPolicy;
use crate::engine::FitConfig;
use crate::engine::confidence::assess;
use crate::engine::metrics::Diagnostics;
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
use crate::query::cache::QuerySurface;
use crate::support::error::Result;

pub(crate) struct Calibration {
    pub(crate) surface: FittedSurface,
    pub(crate) cache: QueryCache,
    pub(crate) audit: Option<AuditReport>,
    pub(crate) diagnostics: Diagnostics,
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

pub(super) fn fit(
    input: &OptionChain,
    cfg: &FitConfig,
    anchor: Option<Anchor<'_>>,
) -> Result<Calibration> {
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
