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

mod constraints;

use std::alloc::Layout;
use std::collections::HashMap;
use std::sync::OnceLock;

use constraints::Constraints;
use exn::bail;

use crate::black::implied_vol_from_normalized_call;
use crate::black::normalized_call_from_w;
use crate::black::normalized_vega_sigma;
use crate::carry::CarryCurve;
use crate::carry::detect_otm_static_outliers;
use crate::chain::ContractSpec;
use crate::chain::PreparedChain;
use crate::engine::QuoteSelection;
use crate::engine::ResolvedQuoteSelection;
use crate::engine::SolverStatus;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::expiry::Cumulative;
use crate::pchip::Pchip;
use crate::prior::WingPrior;
use crate::sparse::CooBuilder;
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
    /// Penalty on differences in IV adjustments between adjacent expiries (default `2`).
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
    /// The default `None` estimates it from the longest expiry's prior.
    pub left_tail_alpha: Option<f64>,
    /// Positive decay rate for the right call tail `exp(-lambda * K/F)`.
    /// The default `None` estimates it from the longest expiry's prior.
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

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = (p / 100.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn linspace(start: f64, end: f64, n: usize, endpoint: bool) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![start];
    }
    let denom = if endpoint { (n - 1) as f64 } else { n as f64 };
    (0..n)
        .map(|i| start + (end - start) * (i as f64) / denom)
        .collect()
}

/// Build adaptive common normalized strike grid covering active quotes + 0DTE ATM cluster.
pub(crate) fn build_common_x_grid(
    chain: &PreparedChain,
    carry: &CarryCurve,
    prior: &WingPrior,
    n_grid: usize,
) -> Result<Vec<f64>> {
    let mut ks_all = Vec::with_capacity(chain.rows.len());
    let mut ks_two = Vec::with_capacity(chain.rows.len());
    for row in &chain.rows {
        let lk = (row.k / carry.f[row.expiry]).ln();
        if lk.is_finite() {
            ks_all.push(lk);
            if row.bid_ask().is_some() {
                ks_two.push(lk);
            }
        }
    }
    if ks_two.is_empty() {
        ks_two = ks_all.clone();
    }
    ks_all.sort_by(|a, b| a.total_cmp(b));
    ks_two.sort_by(|a, b| a.total_cmp(b));

    let (Some(&k_min_listed), Some(&k_max_listed)) = (ks_all.first(), ks_all.last()) else {
        bail!(UnfoldError::insufficient_quotes(
            "no finite log-moneyness for the spline grid"
        ));
    };
    let min_s = prior
        .reference_total_variances
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(1e-12)
        .sqrt();
    let max_s = prior
        .reference_total_variances
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(1e-12)
        .sqrt();

    let k_min = (k_min_listed - 0.12).min(-0.45).min(-2.5 * max_s).max(-4.6);
    let k_max_cap = 2.0_f64.max((k_max_listed + 0.15).min(2.8));
    let k_max = (k_max_listed + 0.14)
        .max(0.45)
        .max(2.2 * max_s)
        .min(k_max_cap);

    let s0_band = (6.0 * min_s).clamp(0.012, 0.16);
    let k_atm = linspace(-s0_band, s0_band, 21, true);

    let k_lo_act = (k_min + 0.04).max((-0.32_f64).min(percentile_sorted(&ks_two, 2.0) - 0.05));
    let k_hi_act = (k_max - 0.04).min(0.32_f64.max(percentile_sorted(&ks_two, 98.0) + 0.08));

    let n_rem = n_grid.saturating_sub(12).max(44);
    let n_act = ((0.76 * n_rem as f64) as usize).max(32);
    let span_l = (k_lo_act - k_min).max(1e-3);
    let span_r = (k_max - k_hi_act).max(1e-3);
    let n_wings = n_rem.saturating_sub(n_act).max(8);
    let n_left = (((n_wings as f64) * span_l / (span_l + span_r)).round() as usize).max(4);
    let n_right = n_wings.saturating_sub(n_left).max(4);

    let mut k_all = Vec::with_capacity(n_left + n_act + k_atm.len() + n_right + 1);
    k_all.extend(linspace(k_min, k_lo_act, n_left, false));
    k_all.extend(linspace(k_lo_act, k_hi_act, n_act, false));
    k_all.extend(k_atm);
    k_all.extend(linspace(k_hi_act, k_max, n_right + 1, true));
    k_all.sort_by(|a, b| a.total_cmp(b));

    let min_gap =
        (1.5e-3_f64.max(0.25 * min_s)).min(0.35 * (k_max - k_min) / (n_grid.max(48) as f64));
    // Keep the first knot in each cluster, then restore the outermost right boundary.
    let end = k_all.last().copied();
    k_all.dedup_by(|next, prev| *next - *prev < min_gap);
    if let (Some(end), Some(tail)) = (end, k_all.last_mut()) {
        if end - *tail > 1e-6 {
            *tail = end;
        }
    }
    Ok(k_all.into_iter().map(f64::exp).collect())
}

/// Normalized spline nodes and boundary conditions returned by the QP.
pub(crate) struct SplineSolution {
    x_grid: Vec<f64>,
    c_nodes: Vec<f64>,
    f_nodes: Vec<f64>,
    left_tail_alpha: f64,
    right_tail_lambda: f64,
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
    /// Row-major `n_expiries x n_grid` non-negative risk-neutral density `f_j(x_m) = c_j''(x_m) >=
    /// 0`.
    f_nodes: Vec<f64>,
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
    atm_variance_clock: Option<Pchip>,
    tail_delta_l: Vec<f64>,
    tail_delta_r: Vec<f64>,
    /// Cumulative variances used by the American tree, including zero at time zero.
    tree_variances: Vec<f64>,
    pub(crate) t_knots_all: Vec<f64>,
}

impl Surface {
    pub(crate) fn new(
        spline: SplineSolution,
        carry: CarryCurve,
        prior: WingPrior,
        spec: ContractSpec,
        quote_selection: ResolvedQuoteSelection,
        default_min_tree_steps: usize,
    ) -> Self {
        let SplineSolution {
            x_grid,
            c_nodes,
            mut f_nodes,
            left_tail_alpha,
            right_tail_lambda,
        } = spline;
        let n = carry.maturities().len();
        let m = x_grid.len();
        assert!(m >= 2, "spline grid requires at least 2 knots");
        assert_eq!(c_nodes.len(), n * m);
        assert_eq!(f_nodes.len(), n * m);
        for v in &mut f_nodes {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        let h: Vec<f64> = (0..(m - 1)).map(|i| x_grid[i + 1] - x_grid[i]).collect();
        let h0 = h[0];
        let h_end = h[m - 2];

        let mut left_slopes = vec![0.0; n];
        let mut right_slopes = vec![0.0; n];
        for j in 0..n {
            let row = j * m;
            left_slopes[j] = (c_nodes[row + 1] - c_nodes[row]) / h0
                - (h0 / 3.0) * f_nodes[row]
                - (h0 / 6.0) * f_nodes[row + 1];
            right_slopes[j] = (c_nodes[row + m - 1] - c_nodes[row + m - 2]) / h_end
                + (h_end / 6.0) * f_nodes[row + m - 2]
                + (h_end / 3.0) * f_nodes[row + m - 1];
        }

        let mut surf = Self {
            carry,
            default_min_tree_steps,
            x_grid,
            h,
            c_nodes,
            f_nodes,
            cumulative: vec![OnceLock::new(); n],
            left_slopes,
            right_slopes,
            prior,
            spec,
            quote_selection,
            left_tail_alpha,
            right_tail_lambda,
            adjusted_atm_variances: vec![0.0; n],
            atm_variance_clock: None,
            tail_delta_l: vec![0.0; n],
            tail_delta_r: vec![0.0; n],
            tree_variances: vec![0.0; n + 1],
            t_knots_all: Vec::with_capacity(n + 1),
        };

        // The interpolation clock must increase even when the ATM inversion fails
        // or consecutive expiries have the same total variance. Public queries
        // derive variance directly from the strict IV at each expiry.
        for j in 0..n {
            let c_atm = surf.normalized_call_at_expiry(j, 1.0);
            let iv_atm = implied_vol_from_normalized_call(1.0, c_atm, surf.maturities()[j]);
            let variance = if iv_atm.is_finite() {
                iv_atm * iv_atm * surf.maturities()[j]
            } else {
                surf.prior.reference_total_variances[j]
            };
            surf.adjusted_atm_variances[j] = variance;
        }
        for j in 1..n {
            if surf.adjusted_atm_variances[j] <= surf.adjusted_atm_variances[j - 1] {
                surf.adjusted_atm_variances[j] = surf.adjusted_atm_variances[j - 1] + 1e-9;
            }
        }
        if n >= 2 {
            surf.atm_variance_clock = Some(Pchip::new(
                surf.maturities().to_vec(),
                surf.adjusted_atm_variances.clone(),
            ));
        }

        // Precompute level-matched deep-tail IV anchor offsets (delta_L, delta_R)
        let tv_anchor = 5.0e-5;
        for j in 0..n {
            let row = j * m;
            let fmax_j = surf.f_nodes[row..(row + m)]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max)
                .max(1e-12);

            // Right tail anchor (x >= 1)
            let mut idx_r_opt: Option<usize> = None;
            for i in 0..m {
                let x = surf.x_grid[i];
                let otm = if x >= 1.0 {
                    surf.c_nodes[row + i]
                } else {
                    surf.c_nodes[row + i] - (1.0 - x)
                };
                if x >= 1.0 && otm >= tv_anchor && surf.f_nodes[row + i] >= 1e-5 * fmax_j {
                    idx_r_opt = Some(i);
                }
            }
            if let Some(idx_r) = idx_r_opt {
                let x_r = if idx_r < m - 1 && surf.c_nodes[row + idx_r + 1] < tv_anchor {
                    let mut lo_x = surf.x_grid[idx_r];
                    let mut hi_x = surf.x_grid[idx_r + 1];
                    for _ in 0..8 {
                        let mid_x = 0.5 * (lo_x + hi_x);
                        if surf.normalized_call_at_expiry(j, mid_x) >= tv_anchor {
                            lo_x = mid_x;
                        } else {
                            hi_x = mid_x;
                        }
                    }
                    0.5 * (lo_x + hi_x)
                } else {
                    surf.x_grid[idx_r]
                };
                let c_r = surf.normalized_call_at_expiry(j, x_r);
                let iv_r = implied_vol_from_normalized_call(x_r, c_r, surf.maturities()[j]);
                let pr_r = surf.prior.iv(j, x_r.ln());
                if iv_r.is_finite() && pr_r.is_finite() {
                    surf.tail_delta_r[j] = (iv_r - pr_r).clamp(-0.50, 0.50);
                }
            }

            // Left tail anchor (x <= 1)
            let mut idx_l_opt: Option<usize> = None;
            for i in 0..m {
                let x = surf.x_grid[i];
                let otm = if x >= 1.0 {
                    surf.c_nodes[row + i]
                } else {
                    surf.c_nodes[row + i] - (1.0 - x)
                };
                if x <= 1.0 && otm >= tv_anchor && surf.f_nodes[row + i] >= 1e-5 * fmax_j {
                    idx_l_opt = Some(i);
                    break;
                }
            }
            if let Some(idx_l) = idx_l_opt {
                let x_l = if idx_l > 0
                    && (surf.c_nodes[row + idx_l - 1] - (1.0 - surf.x_grid[idx_l - 1])) < tv_anchor
                {
                    let mut lo_x = surf.x_grid[idx_l - 1];
                    let mut hi_x = surf.x_grid[idx_l];
                    for _ in 0..8 {
                        let mid_x = 0.5 * (lo_x + hi_x);
                        let p_mid = surf.normalized_call_at_expiry(j, mid_x) - (1.0 - mid_x);
                        if p_mid >= tv_anchor {
                            hi_x = mid_x;
                        } else {
                            lo_x = mid_x;
                        }
                    }
                    0.5 * (lo_x + hi_x)
                } else {
                    surf.x_grid[idx_l]
                };
                let c_l = surf.normalized_call_at_expiry(j, x_l);
                let iv_l = implied_vol_from_normalized_call(x_l, c_l, surf.maturities()[j]);
                let pr_l = surf.prior.iv(j, x_l.ln());
                if iv_l.is_finite() && pr_l.is_finite() {
                    surf.tail_delta_l[j] = (iv_l - pr_l).clamp(-0.50, 0.50);
                }
            }
        }

        // Precompute expiry-independent monotone ATM variance clock W_atm: length (n + 1).
        // Using the ATM total-variance curve avoids poisoning short-to-long American tree
        // steps with short-dated far-wing skew when evaluating long-dated ITM strikes.
        surf.t_knots_all.push(0.0);
        surf.t_knots_all.extend_from_slice(surf.carry.maturities());
        let mut v_samples: Vec<f64> = (0..n)
            .map(|j| surf.adjusted_atm_variances[j] / surf.maturities()[j].max(1e-8))
            .collect();
        v_samples.sort_by(|a, b| a.total_cmp(b));
        let v_ref = if v_samples.len() % 2 == 1 {
            v_samples[v_samples.len() / 2]
        } else {
            0.5 * (v_samples[v_samples.len() / 2 - 1] + v_samples[v_samples.len() / 2])
        }
        .max(1e-4);

        for j in 0..n {
            let dt_j = (surf.t_knots_all[j + 1] - surf.t_knots_all[j]).max(1e-9);
            let dw_min = 0.25 * v_ref * dt_j;
            let dw_max = 3.50 * v_ref * dt_j;
            let w_raw = surf.adjusted_atm_variances[j];
            let prev = surf.tree_variances[j];
            let dw = (w_raw - prev).clamp(dw_min, dw_max);
            surf.tree_variances[j + 1] = prev + dw;
        }

        surf
    }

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
    pub(crate) fn h(&self) -> &[f64] {
        &self.h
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

    /// Evaluate exact C2 normalized call price `c_j(x)` for ANY `x > 0` (including Robin tails).
    #[inline]
    pub(crate) fn normalized_call_at_expiry(&self, j: usize, x: f64) -> f64 {
        let m = self.x_grid.len();
        let row = j * m;
        let x0 = self.x_grid[0];
        let x_end = self.x_grid[m - 1];

        if x < x0 {
            let xl = x.max(0.0);
            let p0 = (self.c_nodes[row] - (1.0 - x0)).max(0.0);
            return (1.0 - xl) + p0 * (xl / x0).powf(self.left_tail_alpha);
        }
        if x > x_end {
            let c_end = self.c_nodes[row + m - 1].max(0.0);
            return c_end * (-self.right_tail_lambda * (x - x_end)).exp();
        }
        let idx = self
            .x_grid
            .partition_point(|&v| v <= x)
            .saturating_sub(1)
            .min(m - 2);
        let hm = self.h[idx];
        let t = (x - self.x_grid[idx]) / hm;
        let omt = 1.0 - t;
        omt * self.c_nodes[row + idx]
            + t * self.c_nodes[row + idx + 1]
            + (hm * hm / 6.0)
                * ((omt * omt * omt - omt) * self.f_nodes[row + idx]
                    + (t * t * t - t) * self.f_nodes[row + idx + 1])
    }

    /// Evaluate exact continuous risk-neutral density `f_j(x) = c_j''(x) >= 0` for ANY `x > 0`.
    #[inline]
    pub(crate) fn normalized_density(&self, j: usize, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        let m = self.x_grid.len();
        let row = j * m;
        let x0 = self.x_grid[0];
        let x_end = self.x_grid[m - 1];

        if x < x0 {
            let p0 = (self.c_nodes[row] - (1.0 - x0)).max(0.0);
            let a = self.left_tail_alpha;
            return p0 * a * (a - 1.0) * (x / x0).powf(a - 2.0) / (x0 * x0);
        }
        if x > x_end {
            let c_end = self.c_nodes[row + m - 1].max(0.0);
            let lam = self.right_tail_lambda;
            return c_end * lam * lam * (-lam * (x - x_end)).exp();
        }
        let idx = self
            .x_grid
            .partition_point(|&v| v <= x)
            .saturating_sub(1)
            .min(m - 2);
        let t = (x - self.x_grid[idx]) / self.h[idx];
        (1.0 - t) * self.f_nodes[row + idx] + t * self.f_nodes[row + idx + 1]
    }

    /// Interpolate the anchor at fixed `x = K / F` on its ATM variance clock.
    /// Rolling past a boundary uses the nearest fitted expiry. A single expiry
    /// supplies the anchor for every requested maturity.
    fn normalized_call_clamped(&self, x: f64, t: f64) -> f64 {
        let n = self.n_expiries();
        let Some(clock) = &self.atm_variance_clock else {
            return self.normalized_call_at_expiry(0, x);
        };
        let times = self.maturities();
        let t_clamped = t.clamp(times[0], times[n - 1]);
        let mut nearest = 0usize;
        let mut best_d = (times[0] - t_clamped).abs();
        for (j, &tj) in times.iter().enumerate().skip(1) {
            let d = (tj - t_clamped).abs();
            if d < best_d {
                best_d = d;
                nearest = j;
            }
        }
        if best_d < 1e-12 {
            return self.normalized_call_at_expiry(nearest, x);
        }
        let hi = times.partition_point(|&v| v < t_clamped).clamp(1, n - 1);
        let lo = hi - 1;
        let variances = &self.adjusted_atm_variances;
        let alpha = ((clock.eval(t_clamped) - variances[lo]) / (variances[hi] - variances[lo]))
            .clamp(0.0, 1.0);
        (1.0 - alpha) * self.normalized_call_at_expiry(lo, x)
            + alpha * self.normalized_call_at_expiry(hi, x)
    }

    #[inline]
    pub(crate) fn iv_at_ratio(&self, j: usize, x: f64) -> Option<f64> {
        let c = self.normalized_call_at_expiry(j, x);
        let iv_sp = implied_vol_from_normalized_call(x, c, self.maturities()[j]);
        (iv_sp.is_finite() && iv_sp > 1e-4).then_some(iv_sp)
    }

    /// Internal exact IV with prior fallback used only as the volatility input to the American EEP
    /// tree.
    #[inline]
    pub(crate) fn iv_for_eep_scalar(&self, j: usize, k: f64) -> f64 {
        let x = k / self.carry.f[j];
        self.iv_at_ratio(j, x)
            .unwrap_or_else(|| self.prior.iv(j, x.max(1e-12).ln()))
    }

    /// Tail-smoothed European implied volatility at expiry `j` and ratio `K / F`.
    ///
    /// Smoothly blends the spline-implied volatility into the shifted Stage-1 wing prior when
    /// normalized OTM time value falls below `6e-5`, guaranteeing a finite, smooth far-wing IV
    /// curve at the cost of diverging from [`crate::Expiry::european_price`] in the far wings.
    #[inline]
    pub(crate) fn smoothed_iv_at_ratio(&self, j: usize, x: f64) -> f64 {
        let c = self.normalized_call_at_expiry(j, x);
        let otm_tv = if x >= 1.0 { c } else { c - (1.0 - x) };
        let iv_sp = implied_vol_from_normalized_call(x, c, self.maturities()[j]);
        let iv_pr = self.prior.iv(j, x.ln());
        let delta = if x >= 1.0 {
            self.tail_delta_r[j]
        } else {
            self.tail_delta_l[j]
        };
        let iv_tail = (iv_pr + delta).max(1e-4);

        let log_lo = 1.8e-5_f64.ln();
        let log_hi = 6.0e-5_f64.ln();
        let u = ((otm_tv.max(1e-16).ln() - log_lo) / (log_hi - log_lo)).clamp(0.0, 1.0);
        let blend = u * u * (3.0 - 2.0 * u);
        let iv_sp_safe = if iv_sp.is_finite() { iv_sp } else { iv_tail };
        blend * iv_sp_safe + (1.0 - blend) * iv_tail
    }

    /// Expiry-consistent ATM variance clock `(T[0..=j+1], W_atm[0..=j+1])` up to expiry `j`.
    #[inline]
    pub(crate) fn atm_var_schedule(&self, j: usize) -> (&[f64], &[f64]) {
        (
            &self.t_knots_all[..(j + 2)],
            &self.tree_variances[..(j + 2)],
        )
    }
}

/// Exact analytic check of cubic polynomial `d(t) = c_{j+1}(x) - c_j(x)` on every grid interval.
pub(crate) fn find_subinterval_calendar_violations(
    x_grid: &[f64],
    c_nodes: &[f64],
    f_nodes: &[f64],
    n: usize,
    tol: f64,
) -> Vec<(usize, f64)> {
    let m = x_grid.len();
    let mut cuts = Vec::new();
    for j in 0..n.saturating_sub(1) {
        let r0 = j * m;
        let r1 = (j + 1) * m;
        for i in 0..(m - 1) {
            let hi = x_grid[i + 1] - x_grid[i];
            let hh6 = hi * hi / 6.0;
            let dc0 = c_nodes[r1 + i] - c_nodes[r0 + i];
            let dc1 = c_nodes[r1 + i + 1] - c_nodes[r0 + i + 1];
            let df0 = f_nodes[r1 + i] - f_nodes[r0 + i];
            let df1 = f_nodes[r1 + i + 1] - f_nodes[r0 + i + 1];

            let a2 = hh6 * 3.0 * (df1 - df0);
            let a1 = hh6 * 6.0 * df0;
            let a0 = (dc1 - dc0) + hh6 * (-2.0 * df0 - df1);
            let disc = a1 * a1 - 4.0 * a2 * a0;
            if disc < 0.0 {
                continue;
            }
            let mut roots = [f64::NAN; 2];
            let mut n_roots = 0;
            if a2.abs() < 1e-14 {
                if a1.abs() > 1e-14 {
                    roots[0] = -a0 / a1;
                    n_roots = 1;
                }
            } else {
                let sq = disc.sqrt();
                roots[0] = (-a1 - sq) / (2.0 * a2);
                roots[1] = (-a1 + sq) / (2.0 * a2);
                n_roots = 2;
            }
            for &t in &roots[..n_roots] {
                if t > 1e-6 && t < 1.0 - 1e-6 {
                    let omt = 1.0 - t;
                    let val = omt * dc0
                        + t * dc1
                        + hh6 * ((omt * omt * omt - omt) * df0 + (t * t * t - t) * df1);
                    if val < -tol {
                        cuts.push((j, x_grid[i] + t * hi));
                    }
                }
            }
        }
    }
    cuts
}

/// QP columns for each expiry are [c at every knot, f at every knot], where f = c''.
/// Quote slacks follow the last expiry. The prior and output use separate row-major arrays.
#[derive(Clone, Copy)]
struct SplineGrid<'a> {
    x: &'a [f64],
    h: &'a [f64],
    n_expiries: usize,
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

    fn contains(self, x: f64) -> bool {
        x >= self.x[0] && x <= self.x[self.x.len() - 1]
    }

    /// Cubic interpolation at x = K/F. The right endpoint belongs to the last interval.
    fn basis(self, x: f64) -> CallBasis {
        let left = self
            .x
            .partition_point(|&knot| knot <= x)
            .saturating_sub(1)
            .min(self.x.len() - 2);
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

impl TailParameters {
    /// Match the longest-maturity prior's endpoint slopes to p(x) ∝ x^α and c(x) ∝ exp(-λx).
    fn from_prior(cfg: &SplineConfig, grid: SplineGrid<'_>, calls: &[f64]) -> Self {
        let x0 = grid.x[0];
        let last = calls.len() - 1;
        let alpha = cfg.left_tail_alpha.unwrap_or_else(|| {
            let put = (calls[0] - (1.0 - x0)).max(1e-12);
            let call_slope = (calls[1] - calls[0]) / grid.h[0];
            let put_slope = (1.0 + call_slope).max(1e-12);
            (x0 * put_slope / put).clamp(2.0, 35.0)
        });
        let lambda = cfg.right_tail_lambda.unwrap_or_else(|| {
            let call = calls[last].max(1e-12);
            let slope = (calls[last] - calls[last - 1]) / grid.h[last - 1];
            (-slope / call).clamp(2.0, 35.0)
        });
        Self { alpha, lambda }
    }
}

/// Bid and ask are European-equivalent prices in normalized call units.
struct SplineQuote {
    expiry: usize,
    basis: CallBasis,
    bid: Option<f64>,
    ask: Option<f64>,
    scale: f64,
    weight: f64,
    midpoint: Option<f64>,
}

struct QuoteBound<'a> {
    quote: &'a SplineQuote,
    sign: f64,
    price: f64,
}

/// One nonnegative slack per quoted side, ordered asks then bids in both P and A.
fn quote_slacks(
    first: usize,
    quotes: &[SplineQuote],
) -> impl Iterator<Item = (usize, QuoteBound<'_>)> {
    let asks = quotes.iter().filter_map(|quote| {
        Some(QuoteBound {
            quote,
            sign: 1.0,
            price: quote.ask?,
        })
    });
    let bids = quotes.iter().filter_map(|quote| {
        Some(QuoteBound {
            quote,
            sign: -1.0,
            price: quote.bid?,
        })
    });
    (first..).zip(asks.chain(bids))
}

/// Fit all expiries jointly on a common grid of normalized strikes x = K/F.
pub(crate) fn solve_spline_qp(
    chain: &PreparedChain,
    carry: &CarryCurve,
    prior: &WingPrior,
    cfg: &SplineConfig,
    quote_selection: ResolvedQuoteSelection,
    premiums: Option<&[f64]>,
    anchor: Option<&Surface>,
) -> Result<(SplineSolution, SolverStatus)> {
    let spec = chain.spec;
    let is_inverse = spec.is_inverse();
    let is_otm_only = quote_selection == ResolvedQuoteSelection::OtmOnly;

    let n = carry.maturities().len();

    let (otm_outliers, max_mono_viol_ticks, otm_outlier_frac) = if cfg.auto_conflict_robust {
        detect_otm_static_outliers(chain, carry)
    } else {
        (Default::default(), 0.0, 0.0)
    };

    // Smooth C1 conflict-severity ramp in ticks (ZERO hard-threshold cliff!)
    let mut par_conf = 0.0_f64;
    if !is_otm_only && !carry.parity_conflict_ticks.is_empty() {
        let mut finite_c: Vec<f64> = carry
            .parity_conflict_ticks
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        finite_c.sort_by(|a, b| a.total_cmp(b));
        if let Some(&maximum) = finite_c.last() {
            par_conf = if finite_c.len() <= 8 {
                maximum
            } else {
                percentile_sorted(&finite_c, 85.0)
            };
        }
    }
    let u_frac = ((otm_outlier_frac - 0.007) / (0.011 - 0.007)).clamp(0.0, 1.0);
    let mono_conf_global = max_mono_viol_ticks * (u_frac * u_frac * (3.0 - 2.0 * u_frac));
    let conf_raw = if cfg.auto_conflict_robust {
        par_conf.max(mono_conf_global)
    } else {
        0.0
    };
    let u_c = ((conf_raw - 0.35) / (1.80 - 0.35)).clamp(0.0, 1.0);
    let alpha_c = u_c * u_c * (3.0 - 2.0 * u_c);

    let eff_quote_l2 =
        ((1.0 - alpha_c) * cfg.quote_l2.max(1e-6).ln() + alpha_c * 2.0_f64.ln()).exp();
    let eff_quote_l1 = (1.0 - alpha_c) * cfg.quote_l1 + alpha_c * 15.0;
    let eff_quote_mid_l2 = (1.0 - alpha_c) * cfg.quote_mid_l2;
    let eff_iv_smooth = (1.0 - alpha_c) * cfg.iv_smooth + alpha_c * 20.0;
    let eff_density_smooth = (1.0 - alpha_c) * cfg.density_smooth + alpha_c * 60.0;
    let eff_density_curv = (1.0 - alpha_c) * cfg.density_curv + alpha_c * 55.0;

    let x_grid = build_common_x_grid(chain, carry, prior, cfg.n_grid)?;
    let m = x_grid.len();
    let h: Vec<f64> = (0..(m - 1)).map(|i| x_grid[i + 1] - x_grid[i]).collect();
    let grid = SplineGrid {
        x: &x_grid,
        h: &h,
        n_expiries: n,
    };
    let k_grid: Vec<f64> = x_grid.iter().map(|&x| x.ln()).collect();
    let dk: Vec<f64> = (0..(m - 1)).map(|i| k_grid[i + 1] - k_grid[i]).collect();

    // Prior call prices, prior densities, and Vega scales on (n, m)
    let mut c_prior = vec![0.0_f64; n * m];
    let mut f_prior = vec![0.0_f64; n * m];
    let mut vega_eff = vec![0.0_f64; n * m];
    for j in 0..n {
        let row = j * m;
        let tj = carry.times[j];
        let v_atm = normalized_vega_sigma(1.0, prior.reference_total_variances[j], tj).max(1e-6);
        let v_floor = cfg.vega_floor_ratio * v_atm;
        for i in 0..m {
            let w_ji = prior.total_variance(j, k_grid[i]);
            c_prior[row + i] = normalized_call_from_w(x_grid[i], w_ji);
            vega_eff[row + i] = normalized_vega_sigma(x_grid[i], w_ji, tj).max(v_floor);
        }
        let mut dc_dx = vec![0.0_f64; m - 1];
        for i in 0..(m - 1) {
            dc_dx[i] = (c_prior[row + i + 1] - c_prior[row + i]) / h[i];
        }
        for i in 1..(m - 1) {
            f_prior[row + i] = ((dc_dx[i] - dc_dx[i - 1]) / (0.5 * (h[i - 1] + h[i]))).max(0.0);
        }
        f_prior[row] = f_prior[row + 1];
        f_prior[row + m - 1] = f_prior[row + m - 2];
    }

    let c_prev = anchor.map(|previous| {
        let mut cp = vec![0.0_f64; n * m];
        for j in 0..n {
            for i in 0..m {
                cp[j * m + i] = previous.normalized_call_clamped(x_grid[i], carry.times[j]);
            }
        }
        cp
    });

    // Per-(expiry, K) raw C/P parity residual for conflict-aware noise inflation
    let mut parity_conflict_norm: HashMap<(usize, u64), f64> = HashMap::new();
    if !is_otm_only {
        for &(j, call, put) in &chain.pairs {
            let (cbid, cask) = chain.paired_bid_ask(call);
            let (pbid, pask) = chain.paired_bid_ask(put);
            let ec = premiums.map_or(0.0, |v| v[call]);
            let ep = premiums.map_or(0.0, |v| v[put]);
            let cb = (cbid - ec).max(0.0);
            let ca = (cask - ec).max(0.0);
            let pb = (pbid - ep).max(0.0);
            let pa = (pask - ep).max(0.0);
            let par_val = carry.a[j] - carry.d[j] * chain.rows[call].k;
            let lo_par = cb - pa;
            let hi_par = ca - pb;
            let err = (lo_par - par_val).max(par_val - hi_par).max(0.0);
            if err > 0.0 {
                parity_conflict_norm.insert((j, chain.rows[call].k.to_bits()), err / carry.a[j]);
            }
        }
    }

    let mut quotes = Vec::with_capacity(chain.rows.len());
    for (i, row) in chain.rows.iter().enumerate() {
        let j = row.expiry;
        let fj = carry.f[j];
        let aj = if is_inverse { 1.0 } else { carry.a[j] };
        let x = row.k / fj;
        if !grid.contains(x) {
            continue;
        }
        if otm_outliers.contains(&i) {
            continue;
        }
        if !quote_selection.includes(row.is_call, x) {
            continue;
        }
        if !is_otm_only && spec.is_american() {
            if row.is_call && x < 0.97 {
                continue;
            }
            if !row.is_call && x > 1.03 {
                continue;
            }
        }

        let eep = premiums.map_or(0.0, |v| v[i]);
        let bid_e = row.bid.map_or(0.0, |v| (v - eep).max(0.0));
        let ask_e = row.ask.map_or(0.0, |v| (v - eep).max(bid_e));

        let (b_call, a_call) = if row.is_call {
            (bid_e / aj, ask_e / aj)
        } else {
            let shift = 1.0 - x;
            (bid_e / aj + shift, ask_e / aj + shift)
        };

        let tick_norm = row.tick / aj;
        let (scale, weight) = if let Some((bid, ask)) = row.bid_ask() {
            let base_scale = (0.5 * (a_call - b_call).max(tick_norm)).max(tick_norm);
            let par_err = parity_conflict_norm
                .get(&(j, row.k.to_bits()))
                .copied()
                .unwrap_or(0.0);
            let sc = base_scale.hypot(cfg.parity_conflict_inflate * par_err);
            let mut w = 1.0;
            let is_itm = if !is_otm_only {
                let itm = (row.is_call && x < 0.98) || (!row.is_call && x > 1.02);
                if itm {
                    let lk = x.ln();
                    w *= cfg.itm_taper + (1.0 - cfg.itm_taper) * (-2.5 * lk * lk).exp();
                }
                itm
            } else {
                false
            };
            // Only downweight genuinely wide/noisy low-priced quotes; keep tight 1-2 tick
            // liquid spreads (e.g. 0DTE 1-tick/2-tick spreads) at full weight.
            let spread_ticks = (ask - bid) / row.tick.max(1e-12);
            if !is_inverse && !is_itm && bid <= row.tick + 1e-12 && ask >= 5.0 * row.tick {
                w *= 0.20;
            } else if !is_inverse && ask > 2.5 * bid + 10.0 * row.tick && spread_ticks > 20.0 {
                w *= 0.35;
            }
            (sc, w)
        } else {
            (tick_norm.max(1e-5), 0.45)
        };

        let is_otm_row = (row.is_call && x >= 1.0 - 1e-12) || (!row.is_call && x < 1.0 - 1e-12);
        let mid_ok = is_otm_row
            && row.bid_ask().is_some_and(|(bid, ask)| {
                (bid >= row.tick - 1e-12 && (ask - bid) <= 2.5 * row.tick)
                    || (bid >= 2.0 * row.tick - 1e-12 && ask <= 4.0 * bid + 4.0 * row.tick)
            });

        quotes.push(SplineQuote {
            expiry: j,
            basis: grid.basis(x),
            bid: row.bid.map(|_| b_call),
            ask: row.ask.map(|_| a_call),
            scale,
            weight,
            midpoint: mid_ok.then_some(0.5 * (b_call + a_call)),
        });
    }

    let first_slack = 2 * n * m;
    let n_slacks = quote_slacks(first_slack, &quotes).count();
    let n_var = first_slack + n_slacks;

    // --- OBJECTIVE P (upper tri), q ---
    let mut p_coo = CooBuilder::with_capacity(n_var, n_var, 20 * n * m + 12 * quotes.len());
    let mut q_vec = vec![0.0_f64; n_var];

    // (A) Quote slacks
    for (col, bound) in quote_slacks(first_slack, &quotes) {
        let quote = bound.quote;
        p_coo.push(
            col,
            col,
            eff_quote_l2 * quote.weight / (quote.scale * quote.scale),
        );
        q_vec[col] += eff_quote_l1 * quote.weight / quote.scale;
    }

    // (A2) Gentle spread-normalized OTM mid-quote centering
    if eff_quote_mid_l2 > 0.0 {
        for quote in &quotes {
            let Some(midpoint) = quote.midpoint else {
                continue;
            };
            let scale = (0.5 * eff_quote_mid_l2 * quote.weight).sqrt() / quote.scale;
            let terms = grid
                .call_terms(quote.expiry, quote.basis)
                .map(|(col, w)| (col, scale * w));
            p_coo.add_quad(&terms, 1.0);
            let rhs_scale = -2.0 * scale * midpoint;
            for &(col, coef) in &terms {
                q_vec[col] += coef * rhs_scale;
            }
        }
    }

    // (B) Vega-normalized prior fidelity (+ optional temporal anchor)
    let grid_norm = 1.0 / m as f64;
    for j in 0..n {
        for i in 0..m {
            let idx = j * m + i;
            let inv_v = 1.0 / vega_eff[idx];
            let wp = cfg.prior_weight * grid_norm * inv_v * inv_v;
            let col = grid.call(j, i);
            p_coo.push(col, col, 2.0 * wp);
            q_vec[col] += -2.0 * wp * c_prior[idx];
            if let Some(cp) = &c_prev {
                let wt = cfg.anchor_weight * grid_norm * inv_v * inv_v;
                p_coo.push(col, col, 2.0 * wt);
                q_vec[col] += -2.0 * wt * cp[idx];
            }
        }
    }

    // (C) IV adjustment smoothness: H1 slope damping D1(u) + H2 curvature D2(u) in k
    if eff_iv_smooth > 0.0 && m >= 3 {
        // Gentle H1 slope damping prevents linear extrapolation of u(k) into unquoted wings
        for j in 0..n {
            for i in 0..(m - 1) {
                let d0 = dk[i];
                let s1 = (0.12 * eff_iv_smooth * 1e-2 / d0).sqrt();
                let a0 = -s1 / vega_eff[j * m + i];
                let a1 = s1 / vega_eff[j * m + i + 1];
                let rhs = -(a0 * c_prior[j * m + i] + a1 * c_prior[j * m + i + 1]);
                let terms = [(grid.call(j, i), a0), (grid.call(j, i + 1), a1)];
                p_coo.add_quad(&terms, 1.0);
                q_vec[grid.call(j, i)] += 2.0 * a0 * rhs;
                q_vec[grid.call(j, i + 1)] += 2.0 * a1 * rhs;
            }
        }
        for j in 0..n {
            for i in 0..(m - 2) {
                let d0 = dk[i];
                let d1 = dk[i + 1];
                let dm = 0.5 * (d0 + d1);
                let s_wt = (eff_iv_smooth * dm * 1e-2).sqrt();
                let c0 = (s_wt / (d0 * dm)) / vega_eff[j * m + i];
                let c1 = (-s_wt * (1.0 / d0 + 1.0 / d1) / dm) / vega_eff[j * m + i + 1];
                let c2 = (s_wt / (d1 * dm)) / vega_eff[j * m + i + 2];
                let rhs = -(c0 * c_prior[j * m + i]
                    + c1 * c_prior[j * m + i + 1]
                    + c2 * c_prior[j * m + i + 2]);
                let terms = [
                    (grid.call(j, i), c0),
                    (grid.call(j, i + 1), c1),
                    (grid.call(j, i + 2), c2),
                ];
                p_coo.add_quad(&terms, 1.0);
                for &(col, coef) in &terms {
                    q_vec[col] += 2.0 * coef * rhs;
                }
            }
        }
    }

    // (D) Cross-tenor smoothness of IV adjustment
    if cfg.tenor_smooth > 0.0 && n > 1 {
        for j in 0..(n - 1) {
            let dlogt = (carry.times[j + 1] / carry.times[j]).ln().abs().max(0.15);
            let s_cal = (cfg.tenor_smooth * grid_norm / dlogt).sqrt();
            for i in 0..m {
                let a0 = -s_cal / vega_eff[j * m + i];
                let a1 = s_cal / vega_eff[(j + 1) * m + i];
                let rhs = -(a0 * c_prior[j * m + i] + a1 * c_prior[(j + 1) * m + i]);
                let terms = [(grid.call(j, i), a0), (grid.call(j + 1, i), a1)];
                p_coo.add_quad(&terms, 1.0);
                q_vec[grid.call(j, i)] += 2.0 * a0 * rhs;
                q_vec[grid.call(j + 1, i)] += 2.0 * a1 * rhs;
            }
        }
    }

    // (E) Scale-invariant H1 density smoothness
    if eff_density_smooth > 0.0 {
        for j in 0..n {
            let th32 = prior.reference_total_variances[j].max(1e-8).powf(1.5);
            for i in 0..(m - 1) {
                let sf = (eff_density_smooth * th32 / h[i]).sqrt();
                let df_pr = f_prior[j * m + i + 1] - f_prior[j * m + i];
                let rhs = -sf * df_pr;
                let terms = [(grid.density(j, i), -sf), (grid.density(j, i + 1), sf)];
                p_coo.add_quad(&terms, 1.0);
                q_vec[grid.density(j, i)] += 2.0 * (-sf) * rhs;
                q_vec[grid.density(j, i + 1)] += 2.0 * sf * rhs;
            }
        }
    }

    // (E2) Scale-invariant H2 density curvature smoothness
    if eff_density_curv > 0.0 && m >= 3 {
        for j in 0..n {
            let th52 = prior.reference_total_variances[j].max(1e-8).powf(2.5);
            for i in 0..(m - 2) {
                let h0_d = h[i];
                let h1_d = h[i + 1];
                let hm_d = 0.5 * (h0_d + h1_d);
                let s_d2 = (eff_density_curv * th52 * hm_d).sqrt();
                let c0 = s_d2 / (h0_d * hm_d);
                let c1 = -s_d2 * (1.0 / h0_d + 1.0 / h1_d) / hm_d;
                let c2 = s_d2 / (h1_d * hm_d);
                let rhs = -(c0 * f_prior[j * m + i]
                    + c1 * f_prior[j * m + i + 1]
                    + c2 * f_prior[j * m + i + 2]);
                let terms = [
                    (grid.density(j, i), c0),
                    (grid.density(j, i + 1), c1),
                    (grid.density(j, i + 2), c2),
                ];
                p_coo.add_quad(&terms, 1.0);
                for &(col, coef) in &terms {
                    q_vec[col] += 2.0 * coef * rhs;
                }
            }
        }
    }

    // (E3) Gentle L2 density anchor to f_prior (prevents unquoted far-wing Gibbs lobes)
    for j in 0..n {
        let th32 = prior.reference_total_variances[j].max(1e-8).powf(1.5);
        for i in 0..m {
            let hm = if i == 0 {
                0.5 * h[0]
            } else if i == m - 1 {
                0.5 * h[m - 2]
            } else {
                0.5 * (h[i - 1] + h[i])
            };
            let wf = 4.0 * th32 * hm;
            let col = grid.density(j, i);
            p_coo.push(col, col, 2.0 * wf);
            q_vec[col] += -2.0 * wf * f_prior[j * m + i];
        }
    }

    for j in 0..n {
        for i in 0..m {
            p_coo.push(grid.density(j, i), grid.density(j, i), 2e-8);
        }
    }

    // (F) Penalize density jumps where the spline meets the analytic tails.
    let tails = TailParameters::from_prior(cfg, grid, &c_prior[(n - 1) * m..]);
    let x0 = x_grid[0];
    let kl_coef = tails.alpha * (tails.alpha - 1.0) / (x0 * x0);
    let kr_coef = tails.lambda * tails.lambda;
    for j in 0..n {
        let th32 = prior.reference_total_variances[j].max(1e-8).powf(1.5);
        let w_end = (60.0 * th32).sqrt();
        // Left: f_0 - kl_coef * (c_0 - (1 - x0)) = 0
        let rhs_l = w_end * kl_coef * (1.0 - x0);
        let terms_l = [
            (grid.density(j, 0), w_end),
            (grid.call(j, 0), -w_end * kl_coef),
        ];
        p_coo.add_quad(&terms_l, 1.0);
        q_vec[grid.density(j, 0)] += 2.0 * w_end * rhs_l;
        q_vec[grid.call(j, 0)] += 2.0 * (-w_end * kl_coef) * rhs_l;
        // Right: f_{m-1} - kr_coef * c_{m-1} = 0
        let terms_r = [
            (grid.density(j, m - 1), w_end),
            (grid.call(j, m - 1), -w_end * kr_coef),
        ];
        p_coo.add_quad(&terms_r, 1.0);
    }

    let p_csc = p_coo.into_csc();

    let mut constraints = Constraints::new(grid, tails, n_slacks);
    if let Some(premiums) = premiums.filter(|_| spec.is_american() && !spec.is_futures() && n > 1) {
        constraints.american_calendars(grid, chain, carry, premiums);
    }
    constraints.quote_spreads(grid, &quotes, first_slack);

    // Refine only the calendar inequalities. The objective and all earlier rows stay fixed.
    let mut c_nodes = vec![0.0_f64; n * m];
    let mut f_nodes = vec![0.0_f64; n * m];
    let mut refinements = 0;
    let final_status = loop {
        let (solution, status) = constraints.solve(&p_csc, &q_vec, cfg.solver_tol)?;
        for j in 0..n {
            for i in 0..m {
                c_nodes[j * m + i] = solution[grid.call(j, i)];
                f_nodes[j * m + i] = solution[grid.density(j, i)].max(0.0);
            }
        }

        if refinements == cfg.max_cal_refinements {
            break status;
        }
        let new_cuts = find_subinterval_calendar_violations(&x_grid, &c_nodes, &f_nodes, n, 1e-7);
        if new_cuts.is_empty() {
            break status;
        }
        for (j, x) in new_cuts {
            constraints.calendar_cut(grid, j, x);
        }
        refinements += 1;
    };

    let spline = SplineSolution {
        x_grid,
        c_nodes,
        f_nodes,
        left_tail_alpha: tails.alpha,
        right_tail_lambda: tails.lambda,
    };
    Ok((spline, final_status))
}

#[cfg(test)]
mod golden;
#[cfg(test)]
mod tests;
