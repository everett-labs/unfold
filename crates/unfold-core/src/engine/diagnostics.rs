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

//! Fit diagnostics and their serialized representation.

use std::time::Duration;

use clarabel::solver::SolverStatus as ClarabelStatus;
use exn::bail;
use serde::Deserialize;
use serde::Serialize;

use crate::engine::CalibrationConfidence;
use crate::error::Result;
use crate::error::UnfoldError;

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

/// Convergence status of the final spline solve.
///
/// Both variants require a finite solution. Other outcomes return a fit error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum SolverStatus {
    /// Met the requested tolerances.
    Solved,
    /// Met the solver's relaxed tolerances.
    AlmostSolved,
}

impl SolverStatus {
    pub(crate) fn checked(
        stage: &str,
        status: ClarabelStatus,
        iterations: u32,
        solution: &[f64],
    ) -> Result<Self> {
        if solution.iter().all(|v| v.is_finite()) {
            match status {
                ClarabelStatus::Solved => return Ok(Self::Solved),
                ClarabelStatus::AlmostSolved => return Ok(Self::AlmostSolved),
                _ => {}
            }
        }
        bail!(UnfoldError::solver_failure(format!(
            "{stage} solver failed (status={status:?}, iterations={iterations})"
        )))
    }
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

    pub fn serialize<S: Serializer>(duration: &Duration, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_f64(duration.as_nanos() as f64 / 1_000_000.0)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Duration, D::Error> {
        let ms = f64::deserialize(deserializer)?;
        if !ms.is_finite() || ms < 0.0 {
            return Err(D::Error::custom(
                "expected finite, non-negative milliseconds",
            ));
        }
        Duration::try_from_secs_f64(ms / 1000.0).map_err(D::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solver_status_requires_convergence_and_finite_values() {
        let checked =
            |status, x: &[f64]| SolverStatus::checked("test", status, 1, x).map_err(|e| e.kind());
        let failure = Err(crate::ErrorKind::SolverFailure);
        for (status, expected) in [
            (ClarabelStatus::Solved, SolverStatus::Solved),
            (ClarabelStatus::AlmostSolved, SolverStatus::AlmostSolved),
        ] {
            assert_eq!(checked(status, &[0.0, -1.0, 2.0]), Ok(expected));
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert_eq!(checked(status, &[bad]), failure);
                assert_eq!(checked(status, &[0.0, bad, 2.0]), failure);
            }
        }
        for status in [
            ClarabelStatus::MaxIterations,
            ClarabelStatus::PrimalInfeasible,
            ClarabelStatus::NumericalError,
        ] {
            assert_eq!(checked(status, &[0.0]), failure);
        }
    }
}
