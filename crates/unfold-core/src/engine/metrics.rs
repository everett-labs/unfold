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

//! Fit diagnostics, quote-fit scoring, and their serialized representation.

use std::time::Duration;

use exn::bail;
use serde::Deserialize;
use serde::Serialize;

use crate::engine::confidence::CalibrationConfidence;
use crate::ir::chain::PreparedChain;
use crate::ir::input::OptionChain;
use crate::pricing::american::TerminalPrices;
use crate::pricing::surface::Surface;
use crate::support::error::Result;
use crate::support::error::ResultContextExt;
use crate::support::error::SolverStatus;
use crate::support::error::UnfoldError;
use crate::support::error::non_negative;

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

/// Distances from fitted prices to the selected bid/ask intervals.
///
/// Each error is zero inside the spread and the distance to the nearest edge
/// outside it. Tick errors use the quote's tick size or the chain default.
/// The tolerance affects only the percentages, which range from 0 to 100.
/// [`score_quotes`](crate::score_quotes) requires at least one qualifying spread.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct QuoteFitMetrics {
    /// Quotes with both bid and ask at a fitted maturity that pass the surface's
    /// [`QuoteSelection`](crate::QuoteSelection).
    pub n_evaluated_quotes: usize,
    /// Percentage inside the spread, allowing the evaluation tolerance.
    pub inside_spread_pct: f64,
    /// Percentage inside or within one tick of the spread, plus tolerance.
    pub within_one_tick_pct: f64,
    /// Mean distance in ticks across all evaluated quotes.
    pub mean_outside_ticks: f64,
    /// Largest distance in ticks, respecting each quote's tick size.
    pub max_outside_ticks: f64,
    /// Largest distance in premium units.
    pub max_outside_price: f64,
}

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
    /// Repricing input quotes to compute [`QuoteFitMetrics`].
    #[serde(rename = "quote_fit_ms", with = "milliseconds")]
    pub quote_fit: Duration,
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

/// Measure how far fitted prices fall outside quoted spreads.
///
/// Use [`Diagnostics::quote_fit`] for the original fit. Call this function to
/// score another snapshot of the same contracts or change the tolerance.
/// Measure both snapshots' maturities from the same valuation time. A tolerance
/// of `1e-12` years absorbs rounding. Other maturities are skipped without interpolation.
/// Futures require matching delivery IDs. If both IDs are unset, the expiry
/// labels must also match, including when both labels are unset.
/// Only quotes with both a bid and an ask count, subject to [`Surface::quote_selection`].
/// Each quote uses its own tick or the chain default.
///
/// `tol_ticks` adds slack to the two percentages only. The fit uses `1e-4`.
///
/// # Errors
///
/// Returns [`InsufficientQuotes`](crate::ErrorKind::InsufficientQuotes) if no spreads
/// qualify. Rejects invalid chains, mismatched contract conventions, negative or
/// non-finite tolerances and pricing errors.
pub fn score_quotes(
    surface: &Surface,
    chain: &OptionChain,
    tol_ticks: f64,
) -> Result<QuoteFitMetrics> {
    non_negative("tol_ticks", tol_ticks)?;
    let prepared = chain.prepare_for(surface.spec())?;
    evaluate_validated(surface, &prepared, tol_ticks, None)
}

pub(super) fn evaluate_validated(
    surface: &Surface,
    chain: &PreparedChain<'_>,
    tol_ticks: f64,
    cache: Option<&TerminalPrices>,
) -> Result<QuoteFitMetrics> {
    let selection = surface.resolved_quote_selection();
    let mut errors = SpreadErrors::default();
    // Accumulate errors and report the first failed quote in caller order.
    let mut expiries: Vec<_> = chain.expiries.iter().collect();
    expiries.sort_unstable_by_key(|expiry| expiry.input_index);
    for expiry in expiries {
        let i = expiry.input_index;
        let Some((j, fitted)) = surface.matching_expiry(expiry) else {
            continue;
        };
        let pricer = fitted.pricer();
        for (q, quote) in chain.rows[expiry.rows.clone()].iter().enumerate() {
            if !selection[j].includes(quote.kind, quote.strike / fitted.forward()) {
                continue;
            }
            let Some(spread) = quote.raw_spread() else {
                continue;
            };
            let price = pricer
                .scoring_price(quote.kind, quote.strike, cache)
                .at_expiries([i])
                .with_context(|| format!("pricing expiries[{i}].quotes[{q}]"))?
                .value();
            let outside = (spread.bid.value() - price)
                .max(price - spread.ask.value())
                .max(0.0);
            errors.record(outside, quote.tick, tol_ticks);
        }
    }
    errors.metrics()
}

#[derive(Default)]
struct SpreadErrors {
    count: usize,
    inside: usize,
    within_one_tick: usize,
    total_ticks: f64,
    max_ticks: f64,
    max_price: f64,
}

impl SpreadErrors {
    fn record(&mut self, outside: f64, tick: f64, tolerance: f64) {
        let ticks = outside / tick;
        self.count += 1;
        self.inside += usize::from(ticks <= tolerance);
        self.within_one_tick += usize::from(ticks <= 1.0 + tolerance);
        self.total_ticks += ticks;
        self.max_ticks = self.max_ticks.max(ticks);
        self.max_price = self.max_price.max(outside);
    }

    fn metrics(self) -> Result<QuoteFitMetrics> {
        if self.count == 0 {
            bail!(UnfoldError::insufficient_quotes(
                "no matching bid/ask spreads to score"
            ));
        }
        let n = self.count as f64;
        let mean_outside_ticks = self.total_ticks / n;
        non_negative("mean quote error in ticks", mean_outside_ticks)?;
        Ok(QuoteFitMetrics {
            n_evaluated_quotes: self.count,
            inside_spread_pct: 100.0 * self.inside as f64 / n,
            within_one_tick_pct: 100.0 * self.within_one_tick as f64 / n,
            mean_outside_ticks,
            max_outside_ticks: self.max_ticks,
            max_outside_price: self.max_price,
        })
    }
}
