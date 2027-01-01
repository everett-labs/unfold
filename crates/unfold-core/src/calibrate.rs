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

//! Fit a stiff single-expiry distribution, then jointly estimate smooth
//! densities with continuous calendar constraints on each delivery.

pub(crate) mod american;
mod basis;
mod calendar;
pub(crate) mod european;
mod grid;
mod probe;
mod qp;
mod quotes;

use exn::bail;

use crate::support::error::Result;
use crate::support::error::UnfoldError;
use crate::support::error::non_negative;
use crate::support::error::positive;

const GAP: f64 = 1e-8;
const LOGNORMAL: f64 = 0.002;
const MAX_SPLINE_INTERVALS: usize = 4_096;

/// Controls grid resolution, smoothing, quote uncertainty, tail behavior,
/// solver tolerances and anchoring to a previous fit.
#[derive(Debug, Clone)]
pub struct SplineConfig {
    /// Maximum intervals per expiry in `8..=4096` (default `48`).
    pub max_intervals: usize,
    /// Base penalty for density slope and curvature (default 0.2).
    /// Sparse, uncertain observations can increase this penalty up to fivefold.
    pub density_smooth: f64,
    /// Weight for smoothing differences in smile shape across related expiries
    /// relative to a flat-volatility Black-76 reference (default 2500).
    /// For American options, it also pulls poorly quoted wings toward the reference.
    pub tenor_smooth: f64,
    /// Quote uncertainty in volatility points, added in quadrature with
    /// the tick and half spread (default 0.05, or 0.0005 in volatility).
    pub noise_floor_vp: f64,
    /// Weight on normalized prices from a previous surface (default 0).
    /// Set a positive weight to use [anchoring](crate::Engine::fit_anchored).
    pub anchor_weight: f64,
    /// Positive feasibility tolerance (default 1e-10). Gap tolerances
    /// are the larger of this value and 1e-9.
    pub solver_tol: f64,
    /// Maximum additional solves per joint fit to refine the quote fit and
    /// enforce calendar constraints (default 16). Exhausting a positive limit
    /// returns [`ErrorKind::SolverFailure`](crate::ErrorKind::SolverFailure).
    /// Zero expands all quote penalties up front and skips iterative calendar
    /// refinement, including American fixed-strike checks for spot and same-delivery futures.
    pub max_cal_refinements: usize,
    /// Left-tail put exponent, greater than one. Larger values make put prices
    /// decay faster as the strike approaches zero. `None` estimates it per expiry
    /// subject to a nonincreasing exponent within each delivery.
    pub left_tail_alpha: Option<f64>,
    /// Positive right-tail call decay rate. Larger values make call prices
    /// decay faster as the strike increases. `None` estimates it per expiry
    /// subject to a nonincreasing rate within each delivery.
    pub right_tail_lambda: Option<f64>,
}

impl Default for SplineConfig {
    fn default() -> Self {
        Self {
            max_intervals: 48,
            density_smooth: 0.2,
            tenor_smooth: 2500.,
            noise_floor_vp: 0.05,
            anchor_weight: 0.,
            solver_tol: 1e-10,
            max_cal_refinements: 16,
            left_tail_alpha: None,
            right_tail_lambda: None,
        }
    }
}

impl SplineConfig {
    /// Check grid resolution, penalty weights, solver tolerance and tail parameters.
    pub fn validate(&self) -> Result<()> {
        if !(8..=MAX_SPLINE_INTERVALS).contains(&self.max_intervals) {
            bail!(UnfoldError::invalid_input(format!(
                "spline.max_intervals must be in 8..={MAX_SPLINE_INTERVALS}, got {}",
                self.max_intervals
            )));
        }
        non_negative("spline.density_smooth", self.density_smooth)?;
        non_negative("spline.tenor_smooth", self.tenor_smooth)?;
        non_negative("spline.noise_floor_vp", self.noise_floor_vp)?;
        non_negative("spline.anchor_weight", self.anchor_weight)?;
        positive("spline.solver_tol", self.solver_tol)?;
        if self
            .left_tail_alpha
            .is_some_and(|p| !p.is_finite() || p <= 1.)
        {
            bail!(UnfoldError::invalid_input(
                "spline.left_tail_alpha must be finite and greater than one"
            ));
        }
        if let Some(rate) = self.right_tail_lambda {
            positive("spline.right_tail_lambda", rate)?;
        }
        Ok(())
    }
}
