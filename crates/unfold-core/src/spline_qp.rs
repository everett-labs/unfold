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

//! Joint fit of cubic call price splines with analytic tails.
//!
//! Follow `solve_spline_qp` from the common x = K/F grid to quote targets,
//! quadratic loss and linear constraints. The unknowns at each knot are the
//! normalized call c and its density f = c″. Both the solver and the audit
//! check the extrema of comparable expiry differences between knots.

mod constraints;
mod grid;
mod objective;
mod quotes;
mod surface;

use std::alloc::Layout;
use std::sync::OnceLock;

use constraints::Constraints;
use exn::bail;
use grid::build_common_x_grid;
pub(crate) use grid::find_subinterval_calendar_violations;
use objective::Objective;
use objective::SampledPrior;
use quotes::SplineQuote;
use quotes::quote_slacks;

use crate::carry::CarryCurve;
use crate::chain::ContractSpec;
use crate::engine::QuoteSelection;
use crate::engine::ResolvedQuoteSelection;
use crate::engine::SolverStatus;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::expiry::Cumulative;
use crate::interpolation::Pchip;
use crate::market::CalibrationQuotes;
use crate::prior::WingPrior;
use crate::validation::non_negative;
use crate::validation::positive;

/// Controls how closely the fitted surface follows quotes and how smoothly it varies.
///
/// All numeric settings must be finite and penalty weights must be non-negative.
/// The fit measures quote errors relative to the spread and tick size. It divides
/// price differences from the [prior](crate::config::PriorConfig) by vega to
/// approximate IV adjustments.
#[derive(Debug, Clone)]
pub struct SplineConfig {
    /// Target number of knots on the shared adaptive grid (default `76`, minimum `5`).
    pub n_grid: usize,
    /// Quadratic penalty for prices below bid or above ask (default `200`, floored at `1e-6`).
    pub quote_l2: f64,
    /// Linear penalty for prices below bid or above ask (default `160`).
    pub quote_l1: f64,
    /// Quadratic penalty for missing the midpoint of eligible OTM quotes (default `0.25`).
    pub quote_mid_l2: f64,
    /// Penalty for moving away from the prior's call prices (default `1`).
    pub prior_weight: f64,
    /// Penalty on the slope and curvature of IV adjustments across log-moneyness (default `12`).
    pub iv_smooth: f64,
    /// Penalty on differences in IV adjustments between comparable expiries (default `2`).
    pub tenor_smooth: f64,
    /// Penalty on the slope of the difference between fitted and prior densities (default `32`).
    pub density_smooth: f64,
    /// Penalty on the curvature of the difference between fitted and prior densities (default
    /// `2`).
    pub density_curv: f64,
    /// Penalty weight for moving away from the previous fitted surface.
    /// Larger values favor the previous surface. The scale matches [`Self::prior_weight`].
    ///
    /// Defaults to `0.0`. Set a positive weight and pass the previous surface to
    /// [`crate::Engine::fit_anchored`]. [`crate::Engine::fit`] ignores this weight.
    pub anchor_weight: f64,
    /// Positive floor for vega as a fraction of each expiry's ATM vega (default `0.002`).
    pub vega_floor_ratio: f64,
    /// Positive tolerance for feasibility and the duality gap (absolute and relative).
    /// Defaults to `1e-10`.
    pub solver_tol: f64,
    /// Maximum extra solves for calendar violations between knots (default `6`).
    /// Zero skips refinement but keeps calendar constraints at the knots.
    pub max_cal_refinements: usize,
    /// Exponent greater than one for the left put tail `(K/F)^alpha`.
    /// The default `None` estimates it from the prior with the largest reference variance.
    pub left_tail_alpha: Option<f64>,
    /// Positive decay rate for the right call tail `exp(-lambda * K/F)`.
    /// The default `None` estimates it from the prior with the largest reference variance.
    pub right_tail_lambda: Option<f64>,
    /// Non-negative multiplier on put–call parity errors when scaling quote errors (default `1`).
    /// Larger values reduce the influence of conflicting pairs. Zero disables this adjustment.
    pub parity_conflict_inflate: f64,
    /// Limiting weight multiplier for deep ITM quotes in `[0, 1]` (default `0.35`).
    /// One disables tapering.
    pub itm_taper: f64,
    /// Filter OTM outliers and adapt quote, IV and density penalties when quotes conflict
    /// (enabled by default).
    pub auto_conflict_robust: bool,
}

impl Default for SplineConfig {
    fn default() -> Self {
        Self {
            n_grid: 76,
            quote_l2: 200.0,
            quote_l1: 160.0,
            quote_mid_l2: 0.25,
            prior_weight: 1.0,
            iv_smooth: 12.0,
            tenor_smooth: 2.0,
            density_smooth: 32.0,
            density_curv: 2.0,
            anchor_weight: 0.0,
            vega_floor_ratio: 2e-3,
            solver_tol: 1e-10,
            max_cal_refinements: 6,
            left_tail_alpha: None,
            right_tail_lambda: None,
            parity_conflict_inflate: 1.0,
            itm_taper: 0.35,
            auto_conflict_robust: true,
        }
    }
}

impl SplineConfig {
    /// Check grid dimensions, penalty weights, scaling, solver tolerance and tail parameters.
    pub fn validate(&self) -> Result<()> {
        if self.n_grid < 5 {
            bail!(UnfoldError::invalid_input(format!(
                "spline.n_grid must be at least 5, got {}",
                self.n_grid
            )));
        }
        // Each grid point contributes a call value and a density to the solver vector.
        if Layout::array::<[f64; 2]>(self.n_grid).is_err() {
            bail!(UnfoldError::invalid_input(format!(
                "spline.n_grid is too large for the solver vector, got {}",
                self.n_grid
            )));
        }
        non_negative("spline.quote_l2", self.quote_l2)?;
        non_negative("spline.quote_l1", self.quote_l1)?;
        non_negative("spline.quote_mid_l2", self.quote_mid_l2)?;
        non_negative("spline.prior_weight", self.prior_weight)?;
        non_negative("spline.iv_smooth", self.iv_smooth)?;
        non_negative("spline.tenor_smooth", self.tenor_smooth)?;
        non_negative("spline.density_smooth", self.density_smooth)?;
        non_negative("spline.density_curv", self.density_curv)?;
        non_negative("spline.anchor_weight", self.anchor_weight)?;
        positive("spline.vega_floor_ratio", self.vega_floor_ratio)?;
        positive("spline.solver_tol", self.solver_tol)?;
        if let Some(alpha) = self.left_tail_alpha {
            if !alpha.is_finite() || alpha <= 1.0 {
                bail!(UnfoldError::invalid_input(format!(
                    "spline.left_tail_alpha must be finite and > 1.0, got {alpha}"
                )));
            }
        }
        if let Some(lambda) = self.right_tail_lambda {
            positive("spline.right_tail_lambda", lambda)?;
        }
        non_negative(
            "spline.parity_conflict_inflate",
            self.parity_conflict_inflate,
        )?;
        if !(0.0..=1.0).contains(&self.itm_taper) {
            bail!(UnfoldError::invalid_input(format!(
                "spline.itm_taper must be in [0, 1], got {}",
                self.itm_taper
            )));
        }
        Ok(())
    }
}

/// Normalized spline nodes and boundary conditions returned by the QP.
pub(crate) struct SplineSolution {
    x_grid: Vec<f64>,
    h: Vec<f64>,
    c_nodes: Vec<f64>,
    f_nodes: Vec<f64>,
    raw_min_density: f64,
    tails: TailParameters,
}

/// Fitted option prices and risk-neutral distributions across maturities.
///
/// Use [`Self::expiries`] to visit each maturity, [`Self::expiry_by_label`] to
/// find a named one, or [`Self::carry`] for the full forward curve.
///
/// Each expiry uses a cubic spline for normalized European call prices. At
/// either end the tail matches the price and slope. The fit penalizes any
/// jump in density at the join.
#[derive(Debug, Clone)]
pub struct Surface {
    carry: CarryCurve,
    // Preserve the fit's pricing convention when the surface outlives its engine.
    pub(crate) default_min_tree_steps: usize,
    x_grid: Vec<f64>,
    h: Vec<f64>,
    /// Row-major `n_expiries x n_grid` normalized call values `c_j(x_m)`.
    c_nodes: Vec<f64>,
    /// Row-major densities f = c'' on the same grid as the calls.
    f_nodes: Vec<f64>,
    /// Minimum density of the accepted solve before clipping for pricing.
    pub(crate) raw_min_density: f64,
    pub(crate) cumulative: Vec<OnceLock<Cumulative>>,
    left_slopes: Vec<f64>,
    right_slopes: Vec<f64>,
    prior: WingPrior,
    spec: ContractSpec,
    quote_selection: ResolvedQuoteSelection,
    left_tail_alpha: f64,
    right_tail_lambda: f64,
    /// Strictly increasing ATM variance knots for interpolation, with prior fallback.
    adjusted_atm_variances: Vec<f64>,
    /// Built on the first interior anchor query for each calendar group.
    anchor_clocks: Vec<OnceLock<Pchip>>,
    tail_delta_l: Vec<f64>,
    tail_delta_r: Vec<f64>,
    /// Cumulative variances used by the American tree, including zero at time zero.
    tree_variances: Vec<f64>,
    pub(crate) t_knots_all: Vec<f64>,
}

impl Surface {
    /// Number of distinct fitted maturities.
    #[inline]
    pub fn n_expiries(&self) -> usize {
        self.maturities().len()
    }

    #[inline]
    pub(crate) fn n_grid(&self) -> usize {
        self.x_grid.len()
    }

    /// Times to expiry in years, in the same order as [`Self::expiries`].
    /// Returns the same slice as [`CarryCurve::maturities`].
    #[inline]
    pub fn maturities(&self) -> &[f64] {
        self.carry.maturities()
    }

    /// Forward prices, rates and dividends in the same expiry order as [`Self::maturities`].
    #[inline]
    pub fn carry(&self) -> &CarryCurve {
        &self.carry
    }

    #[inline]
    pub(crate) fn x_grid(&self) -> &[f64] {
        &self.x_grid
    }

    #[inline]
    pub(crate) fn c_nodes(&self) -> &[f64] {
        &self.c_nodes
    }

    #[inline]
    pub(crate) fn f_nodes(&self) -> &[f64] {
        &self.f_nodes
    }

    #[inline]
    pub(crate) fn left_slopes(&self) -> &[f64] {
        &self.left_slopes
    }

    #[inline]
    pub(crate) fn right_slopes(&self) -> &[f64] {
        &self.right_slopes
    }

    /// Contract conventions used to fit and reprice the chain.
    #[inline]
    pub fn spec(&self) -> ContractSpec {
        self.spec
    }

    /// The [`QuoteSelection::All`] or [`QuoteSelection::OtmOnly`] used for this fit
    /// and subsequent quote evaluation.
    pub fn quote_selection(&self) -> QuoteSelection {
        match self.quote_selection {
            ResolvedQuoteSelection::All => QuoteSelection::All,
            ResolvedQuoteSelection::OtmOnly => QuoteSelection::OtmOnly,
        }
    }

    pub(crate) fn resolved_quote_selection(&self) -> ResolvedQuoteSelection {
        self.quote_selection
    }

    #[inline]
    pub(crate) fn left_tail_alpha(&self) -> f64 {
        self.left_tail_alpha
    }

    #[inline]
    pub(crate) fn right_tail_lambda(&self) -> f64 {
        self.right_tail_lambda
    }
}

/// QP columns for each expiry are [c at every knot, f at every knot], where f = c''.
/// Quote slacks follow the last expiry. The prior and output use separate row-major arrays.
#[derive(Clone, Copy)]
struct SplineGrid<'a> {
    x: &'a [f64],
    h: &'a [f64],
    n_expiries: usize,
    calendar_pairs: &'a [(usize, usize)],
}

#[derive(Clone, Copy)]
struct CallBasis {
    left: usize,
    weights: [f64; 4],
}

impl SplineGrid<'_> {
    fn call(self, expiry: usize, knot: usize) -> usize {
        2 * expiry * self.x.len() + knot
    }

    fn density(self, expiry: usize, knot: usize) -> usize {
        self.call(expiry, knot) + self.x.len()
    }

    fn first_slack(self) -> usize {
        2 * self.n_expiries * self.x.len()
    }

    /// Each expiry occupies one block of calls followed by densities. Ignore
    /// the trailing quote slacks and clip small negative density residuals
    /// before checking the calendar or integrating probability.
    /// Return the minimum density before clipping for this solve alone.
    fn unpack_nodes(self, solution: &[f64], calls: &mut [f64], densities: &mut [f64]) -> f64 {
        let mut raw_min = f64::INFINITY;
        let m = self.x.len();
        let blocks = solution[..self.first_slack()].chunks_exact(2 * m);
        let rows = calls.chunks_exact_mut(m).zip(densities.chunks_exact_mut(m));
        for (block, (call_row, density_row)) in blocks.zip(rows) {
            let (c, f) = block.split_at(m);
            call_row.copy_from_slice(c);
            for (density, &value) in density_row.iter_mut().zip(f) {
                raw_min = raw_min.min(value);
                *density = value.max(0.0);
            }
        }
        raw_min
    }

    fn contains(self, x: f64) -> bool {
        x >= self.x[0] && x <= self.x[self.x.len() - 1]
    }

    /// Cubic interpolation at x = K/F. The right endpoint belongs to the last interval.
    fn basis(self, x: f64) -> CallBasis {
        let left = grid::interval(self.x, x);
        let h = self.h[left];
        let t = (x - self.x[left]) / h;
        let u = 1.0 - t;
        let scale = h * h / 6.0;
        CallBasis {
            left,
            weights: [u, t, scale * (u * u * u - u), scale * (t * t * t - t)],
        }
    }

    fn call_terms(self, expiry: usize, basis: CallBasis) -> [(usize, f64); 4] {
        let i = basis.left;
        let [c0, c1, f0, f1] = basis.weights;
        [
            (self.call(expiry, i), c0),
            (self.call(expiry, i + 1), c1),
            (self.density(expiry, i), f0),
            (self.density(expiry, i + 1), f1),
        ]
    }
}

#[derive(Clone, Copy)]
struct TailParameters {
    alpha: f64,
    lambda: f64,
}

/// Fit all expiries jointly on a common grid of normalized strikes x = K/F.
pub(crate) fn solve_spline_qp(
    market: &CalibrationQuotes<'_>,
    prior: &WingPrior,
    cfg: &SplineConfig,
    quote_selection: ResolvedQuoteSelection,
    anchor: Option<&Surface>,
) -> Result<(SplineSolution, SolverStatus)> {
    let chain = market.chain;
    let carry = market.carry;
    let premiums = market.premiums;
    let spec = chain.spec;
    let n = carry.maturities().len();
    let penalties = quotes::effective_penalties(cfg, market, quote_selection);

    let x_grid = build_common_x_grid(chain, carry, prior, cfg.n_grid)?;
    let m = x_grid.len();
    let h: Vec<_> = x_grid.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let grid = SplineGrid {
        x: &x_grid,
        h: &h,
        n_expiries: n,
        calendar_pairs: &carry.calendar.pairs,
    };

    let sampled = SampledPrior::new(grid, carry.maturities(), prior, cfg.vega_floor_ratio);
    let tails = sampled.tails(grid, cfg)?;
    let quotes = quotes::collect_quotes(market, grid, &penalties, quote_selection);
    let n_slacks = quote_slacks(grid.first_slack(), &quotes).count();

    let targets = surface::AnchorTarget::resolve(anchor, chain);
    let (p, q) = Objective::build(
        grid, &sampled, &quotes, n_slacks, &penalties, &targets, tails,
    );
    let mut constraints = Constraints::new(grid, tails, n_slacks);
    if let Some(premiums) = premiums.filter(|_| spec.is_american() && !spec.is_futures() && n > 1) {
        constraints.american_calendars(grid, chain, carry, premiums);
    }
    constraints.quote_spreads(grid, &quotes);

    // Refine only the calendar inequalities. The objective and all earlier rows stay fixed.
    let mut c_nodes = vec![0.0_f64; n * m];
    let mut f_nodes = vec![0.0_f64; n * m];
    let mut refinements = 0;
    let (final_status, raw_min_density) = loop {
        let (solution, status) = constraints.solve(&p, &q, cfg.solver_tol)?;
        let raw_min = grid.unpack_nodes(&solution, &mut c_nodes, &mut f_nodes);

        if refinements == cfg.max_cal_refinements {
            break (status, raw_min);
        }
        let new_cuts = find_subinterval_calendar_violations(
            &x_grid,
            &c_nodes,
            &f_nodes,
            grid.calendar_pairs,
            1e-7,
        );
        if new_cuts.is_empty() {
            break (status, raw_min);
        }
        for (near, far, x) in new_cuts {
            constraints.calendar_cut(grid, near, far, x);
        }
        refinements += 1;
    };

    let spline = SplineSolution {
        x_grid,
        h,
        c_nodes,
        f_nodes,
        raw_min_density,
        tails,
    };
    Ok((spline, final_status))
}

#[cfg(test)]
mod golden;
#[cfg(test)]
mod tests;
