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

//! Sparse C2 Arbitrage-Free Cubic Spline Convex QP Volatility Surface with exact Robin tails.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;

use clarabel::solver::DefaultSettingsBuilder;
use clarabel::solver::DefaultSolver;
use clarabel::solver::IPSolver;
use clarabel::solver::SupportedConeT;
use exn::ResultExt;

use crate::american::CarryScheduleRef;
use crate::american::american_eep_single;
use crate::black::implied_vol_from_normalized_call;
use crate::black::interp_clamped;
use crate::black::normalized_call_from_w;
use crate::black::normalized_vega_sigma;
use crate::carry::CarryCurve;
use crate::carry::detect_otm_static_outliers;
use crate::carry::ensure_solver_ok;
use crate::chain::ContractSpec;
use crate::chain::OptionChain;
use crate::chain::QuoteRow;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::pchip::Pchip;
use crate::prior::WingPrior;
use crate::sparse::CooBuilder;

/// Configuration for Stage-2 Sparse C2 Cubic Spline Convex QP.
#[derive(Debug, Clone)]
pub struct SplineQPConfig {
    pub n_grid: usize,
    pub quote_l2: f64,
    pub quote_l1: f64,
    pub quote_mid_l2: f64,
    pub prior_weight: f64,
    pub iv_smooth: f64,
    pub tenor_smooth: f64,
    pub density_smooth: f64,
    pub density_curv: f64,
    pub time_anchor: f64,
    pub vega_floor_ratio: f64,
    pub solver_tol: f64,
    pub max_cal_refinements: usize,
    pub left_tail_alpha: Option<f64>,
    pub right_tail_lambda: Option<f64>,
    pub parity_conflict_inflate: f64,
    pub itm_taper: f64,
    pub auto_conflict_robust: bool,
}

impl Default for SplineQPConfig {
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
            time_anchor: 0.0,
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
pub fn build_common_x_grid(
    chain: &OptionChain,
    carry: &CarryCurve,
    prior: &WingPrior,
    n_grid: usize,
) -> Vec<f64> {
    let exp_to_idx: HashMap<&str, usize> = carry
        .expiries
        .iter()
        .enumerate()
        .map(|(i, e)| (e.as_str(), i))
        .collect();

    let mut ks_all = Vec::with_capacity(chain.rows.len());
    let mut ks_two = Vec::with_capacity(chain.rows.len());
    for row in &chain.rows {
        if let Some(&j) = exp_to_idx.get(row.expiry.as_str()) {
            let lk = (row.k / carry.f[j]).ln();
            if lk.is_finite() {
                ks_all.push(lk);
                if row.is_two_sided() {
                    ks_two.push(lk);
                }
            }
        }
    }
    if ks_two.is_empty() {
        ks_two = ks_all.clone();
    }
    ks_all.sort_by(|a, b| a.total_cmp(b));
    ks_two.sort_by(|a, b| a.total_cmp(b));

    let k_min_listed = ks_all[0];
    let k_max_listed = *ks_all.last().unwrap();
    let min_s = prior
        .theta
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(1e-12)
        .sqrt();
    let max_s = prior
        .theta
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
    let mut kept = vec![k_all[0]];
    for &kv in &k_all[1..] {
        if kv - *kept.last().unwrap() >= min_gap {
            kept.push(kv);
        }
    }
    let last_all = *k_all.last().unwrap();
    if last_all - *kept.last().unwrap() > 1e-6 {
        *kept.last_mut().unwrap() = last_all;
    }
    kept.into_iter().map(f64::exp).collect()
}

/// Arbitrage-free C2 cubic spline volatility & risk-neutral density surface with exact Robin tails.
#[derive(Debug, Clone)]
pub struct SplineSurface {
    expiries: Vec<String>,
    times: Vec<f64>,
    carry: CarryCurve,
    x_grid: Vec<f64>,
    h: Vec<f64>,
    /// Row-major `n_expiries x n_grid` normalized call values `c_j(x_m)`.
    c_nodes: Vec<f64>,
    /// Row-major `n_expiries x n_grid` non-negative risk-neutral density `f_j(x_m) = c_j''(x_m) >=
    /// 0`.
    f_nodes: Vec<f64>,
    s0: Vec<f64>,
    s_end: Vec<f64>,
    prior: WingPrior,
    spec: ContractSpec,
    left_tail_alpha: f64,
    right_tail_lambda: f64,
    theta_atm: Vec<f64>,
    theta_clock: Option<Pchip>,
    tail_delta_l: Vec<f64>,
    tail_delta_r: Vec<f64>,
    /// Precomputed expiry-independent variance clock `W_grid` of shape `(n_expiries + 1) x
    /// n_grid`.
    w_grid: Vec<f64>,
    t_knots_all: Vec<f64>,
}

impl SplineSurface {
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn new(
        expiries: Vec<String>,
        times: Vec<f64>,
        carry: CarryCurve,
        x_grid: Vec<f64>,
        c_nodes: Vec<f64>,
        mut f_nodes: Vec<f64>,
        prior: WingPrior,
        spec: ContractSpec,
        left_tail_alpha: f64,
        right_tail_lambda: f64,
    ) -> Self {
        let n = expiries.len();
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

        let mut s0 = vec![0.0; n];
        let mut s_end = vec![0.0; n];
        for j in 0..n {
            let row = j * m;
            s0[j] = (c_nodes[row + 1] - c_nodes[row]) / h0
                - (h0 / 3.0) * f_nodes[row]
                - (h0 / 6.0) * f_nodes[row + 1];
            s_end[j] = (c_nodes[row + m - 1] - c_nodes[row + m - 2]) / h_end
                + (h_end / 6.0) * f_nodes[row + m - 2]
                + (h_end / 3.0) * f_nodes[row + m - 1];
        }

        let mut surf = Self {
            expiries,
            times: times.clone(),
            carry,
            x_grid,
            h,
            c_nodes,
            f_nodes,
            s0,
            s_end,
            prior,
            spec,
            left_tail_alpha,
            right_tail_lambda,
            theta_atm: vec![0.0; n],
            theta_clock: None,
            tail_delta_l: vec![0.0; n],
            tail_delta_r: vec![0.0; n],
            w_grid: vec![0.0; (n + 1) * m],
            t_knots_all: Vec::with_capacity(n + 1),
        };

        // Precompute ATM total variance clock
        for j in 0..n {
            let c_atm = surf.normalized_call_slice_scalar(j, 1.0);
            let iv_atm = implied_vol_from_normalized_call(1.0, c_atm, surf.times[j]);
            let th = if iv_atm.is_finite() {
                iv_atm * iv_atm * surf.times[j]
            } else {
                surf.prior.theta[j]
            };
            surf.theta_atm[j] = th;
        }
        for j in 1..n {
            if surf.theta_atm[j] <= surf.theta_atm[j - 1] {
                surf.theta_atm[j] = surf.theta_atm[j - 1] + 1e-9;
            }
        }
        if n >= 2 {
            surf.theta_clock = Some(Pchip::new(surf.times.clone(), surf.theta_atm.clone()));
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
                        if surf.normalized_call_slice_scalar(j, mid_x) >= tv_anchor {
                            lo_x = mid_x;
                        } else {
                            hi_x = mid_x;
                        }
                    }
                    0.5 * (lo_x + hi_x)
                } else {
                    surf.x_grid[idx_r]
                };
                let c_r = surf.normalized_call_slice_scalar(j, x_r);
                let iv_r = implied_vol_from_normalized_call(x_r, c_r, surf.times[j]);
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
                        let p_mid = surf.normalized_call_slice_scalar(j, mid_x) - (1.0 - mid_x);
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
                let c_l = surf.normalized_call_slice_scalar(j, x_l);
                let iv_l = implied_vol_from_normalized_call(x_l, c_l, surf.times[j]);
                let pr_l = surf.prior.iv(j, x_l.ln());
                if iv_l.is_finite() && pr_l.is_finite() {
                    surf.tail_delta_l[j] = (iv_l - pr_l).clamp(-0.50, 0.50);
                }
            }
        }

        // Precompute expiry-independent monotone variance clock W_grid: (n + 1) x m
        surf.t_knots_all.push(0.0);
        surf.t_knots_all.extend_from_slice(&surf.times);
        let mut v_samples: Vec<f64> = (0..n)
            .map(|j| surf.theta_atm[j] / surf.times[j].max(1e-8))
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
            let fj = surf.carry.f[j];
            let tj = surf.times[j];
            for i in 0..m {
                let iv_ji = surf.iv_smoothed_slice_scalar(j, fj * surf.x_grid[i]);
                let w_raw = iv_ji * iv_ji * tj;
                let prev = surf.w_grid[j * m + i];
                let dw = (w_raw - prev).clamp(dw_min, dw_max);
                surf.w_grid[(j + 1) * m + i] = prev + dw;
            }
        }

        surf
    }

    #[inline]
    pub fn n_expiries(&self) -> usize {
        self.expiries.len()
    }

    #[inline]
    pub fn n_grid(&self) -> usize {
        self.x_grid.len()
    }

    #[inline]
    pub fn expiries(&self) -> &[String] {
        &self.expiries
    }

    #[inline]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    #[inline]
    pub fn carry(&self) -> &CarryCurve {
        &self.carry
    }

    #[inline]
    pub fn x_grid(&self) -> &[f64] {
        &self.x_grid
    }

    #[inline]
    pub(crate) fn h(&self) -> &[f64] {
        &self.h
    }

    #[inline]
    pub fn c_nodes(&self) -> &[f64] {
        &self.c_nodes
    }

    #[inline]
    pub fn f_nodes(&self) -> &[f64] {
        &self.f_nodes
    }

    #[inline]
    pub fn s0(&self) -> &[f64] {
        &self.s0
    }

    #[inline]
    pub fn s_end(&self) -> &[f64] {
        &self.s_end
    }

    #[inline]
    pub fn prior(&self) -> &WingPrior {
        &self.prior
    }

    #[inline]
    pub fn spec(&self) -> ContractSpec {
        self.spec
    }

    #[inline]
    pub fn left_tail_alpha(&self) -> f64 {
        self.left_tail_alpha
    }

    #[inline]
    pub fn right_tail_lambda(&self) -> f64 {
        self.right_tail_lambda
    }

    #[inline]
    pub fn theta_atm(&self) -> &[f64] {
        &self.theta_atm
    }

    /// Evaluate exact C2 normalized call price `c_j(x)` for ANY `x > 0` (including Robin tails).
    #[inline]
    pub fn normalized_call_slice_scalar(&self, j: usize, x: f64) -> f64 {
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
    pub fn density_slice_scalar(&self, j: usize, x: f64) -> f64 {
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

    /// Evaluate strike-space risk-neutral density `p_j(K) = f_j(K / F_j) / F_j` for `K > 0`.
    #[inline]
    pub fn density_at_strike_scalar(&self, j: usize, k: f64) -> f64 {
        let fj = self.carry.f[j];
        if k <= 0.0 || !fj.is_finite() || fj <= 0.0 {
            return 0.0;
        }
        self.density_slice_scalar(j, k / fj) / fj
    }

    /// Arbitrage-free normalized call price at arbitrary `x > 0` and `T in [T_0, T_{N-1}]`.
    pub fn normalized_call(&self, x: f64, t: f64) -> f64 {
        let n = self.n_expiries();
        if n == 1 {
            return self.normalized_call_slice_scalar(0, x);
        }
        let t_clamped = t.clamp(self.times[0], self.times[n - 1]);
        let mut nearest = 0usize;
        let mut best_d = (self.times[0] - t_clamped).abs();
        for (j, &tj) in self.times.iter().enumerate().skip(1) {
            let d = (tj - t_clamped).abs();
            if d < best_d {
                best_d = d;
                nearest = j;
            }
        }
        if best_d < 1e-12 {
            return self.normalized_call_slice_scalar(nearest, x);
        }
        let hi = self
            .times
            .partition_point(|&v| v < t_clamped)
            .clamp(1, n - 1);
        let lo = hi - 1;
        let th_t = self.theta_clock.as_ref().unwrap().eval(t_clamped);
        let alpha = ((th_t - self.theta_atm[lo]) / (self.theta_atm[hi] - self.theta_atm[lo]))
            .clamp(0.0, 1.0);
        (1.0 - alpha) * self.normalized_call_slice_scalar(lo, x)
            + alpha * self.normalized_call_slice_scalar(hi, x)
    }

    /// Strict European implied volatility inverted directly from the fitted spline price
    /// `c_j(K/F)`.
    ///
    /// Returns `None` if `K <= 0`, the spline has negligible/zero time value in the extreme wings,
    /// or Black-76 inversion fails. Unlike [`Self::iv_smoothed_slice_scalar`], this never blends
    /// with or silently falls back to the Stage-1 wing prior, so `Some(iv)` is always consistent
    /// with [`Self::european_price_slice_scalar`].
    #[inline]
    pub fn iv_slice_scalar(&self, j: usize, k: f64) -> Option<f64> {
        if !k.is_finite() || k <= 0.0 {
            return None;
        }
        let x = k / self.carry.f[j];
        let c = self.normalized_call_slice_scalar(j, x);
        let iv_sp = implied_vol_from_normalized_call(x, c, self.times[j]);
        (iv_sp.is_finite() && iv_sp > 1e-4).then_some(iv_sp)
    }

    /// Internal exact IV with prior fallback used only as the volatility input to the American EEP
    /// tree.
    #[inline]
    pub(crate) fn iv_for_eep_scalar(&self, j: usize, k: f64) -> f64 {
        self.iv_slice_scalar(j, k)
            .unwrap_or_else(|| self.prior.iv(j, (k / self.carry.f[j]).max(1e-12).ln()))
    }

    /// C1 tail-smoothed European implied volatility at expiry `j` and strike `K`.
    ///
    /// Smoothly blends the spline-implied volatility into the shifted Stage-1 wing prior when
    /// normalized OTM time value falls below `6e-5`, guaranteeing a finite, smooth far-wing IV
    /// curve at the cost of diverging from [`Self::european_price_slice_scalar`] in the far wings.
    #[inline]
    pub fn iv_smoothed_slice_scalar(&self, j: usize, k: f64) -> f64 {
        let x = k / self.carry.f[j];
        let c = self.normalized_call_slice_scalar(j, x);
        let otm_tv = if x >= 1.0 { c } else { c - (1.0 - x) };
        let iv_sp = implied_vol_from_normalized_call(x, c, self.times[j]);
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

    /// European option price at expiry `j`, strike `K`, call/put flag.
    #[inline]
    pub fn european_price_slice_scalar(&self, j: usize, k: f64, is_call: bool) -> f64 {
        let x = k / self.carry.f[j];
        let c = self.normalized_call_slice_scalar(j, x);
        let norm = if is_call { c } else { c + x - 1.0 };
        let scale = if self.spec.is_inverse() {
            1.0
        } else {
            self.carry.a[j]
        };
        scale * norm
    }

    /// Build expiry-consistent strike variance clock `W[0..=j+1]` for one strike `K`.
    pub fn strike_var_schedule_one(&self, j: usize, k: f64) -> (&[f64], Vec<f64>) {
        let m = self.x_grid.len();
        let x0 = self.x_grid[0];
        let x_end = self.x_grid[m - 1];
        let mut w = vec![0.0_f64; j + 2];
        for idx_k in 0..=j {
            let xk = (k / self.carry.f[idx_k]).clamp(x0, x_end);
            let row = (idx_k + 1) * m;
            let wk = interp_clamped(xk, &self.x_grid, &self.w_grid[row..(row + m)]);
            w[idx_k + 1] = wk.max(w[idx_k] + 1e-10);
        }
        (&self.t_knots_all[..(j + 2)], w)
    }

    /// American option price at expiry `j`, strike `K` (falls back to European for European specs).
    pub fn american_price_slice_scalar(
        &self,
        j: usize,
        k: f64,
        is_call: bool,
        n_steps: usize,
    ) -> f64 {
        let v_euro = self.european_price_slice_scalar(j, k, is_call);
        if !self.spec.is_american() {
            return v_euro;
        }
        let sigma = self.iv_for_eep_scalar(j, k);
        let t_j = self.times[j];
        if self.spec.is_futures() {
            let f_j = self.carry.f[j];
            let r_j = self.carry.r[j];
            let (_, _, eep) = american_eep_single(
                f_j,
                k,
                t_j,
                r_j,
                r_j,
                sigma,
                is_call,
                n_steps,
                &[],
                Some(f_j),
                None,
                None,
            );
            let intr = if is_call {
                (f_j - k).max(0.0)
            } else {
                (k - f_j).max(0.0)
            };
            return (v_euro + eep).max(intr);
        }

        let divs = self.carry.discrete_dividends_up_to(j, 2e-4);
        let q_use = if !divs.is_empty() && self.carry.q_cont.len() > j {
            self.carry.q_cont[j]
        } else {
            self.carry.q[j]
        };
        let eff_steps = if t_j > 1.0 {
            n_steps.max((75.0 * t_j).round().min(150.0) as usize)
        } else {
            n_steps
        };
        let (tk, dk, atk) = self.carry.term_schedule();
        let cs = CarryScheduleRef::new(&tk, &dk, &atk);
        let (_, _, eep) = if j > 0 {
            let (vt, vw) = self.strike_var_schedule_one(j, k);
            american_eep_single(
                self.carry.s0,
                k,
                t_j,
                self.carry.r[j],
                q_use,
                sigma,
                is_call,
                eff_steps,
                &divs,
                Some(self.carry.f[j]),
                Some(&cs),
                Some((vt, &vw)),
            )
        } else {
            american_eep_single(
                self.carry.s0,
                k,
                t_j,
                self.carry.r[j],
                q_use,
                sigma,
                is_call,
                eff_steps,
                &divs,
                Some(self.carry.f[j]),
                Some(&cs),
                None,
            )
        };
        let intr = if is_call {
            (self.carry.s0 - k).max(0.0)
        } else {
            (k - self.carry.s0).max(0.0)
        };
        (v_euro + eep).max(intr)
    }

    /// Batch helper for pricing `(strike, is_call)` pairs at expiry `j` (shares CarryScheduleRef).
    pub fn american_price_slice_batch(
        &self,
        j: usize,
        contracts: &[(f64, bool)],
        n_steps: usize,
    ) -> Vec<f64> {
        if !self.spec.is_american() {
            return contracts
                .iter()
                .map(|&(k, ic)| self.european_price_slice_scalar(j, k, ic))
                .collect();
        }
        let t_j = self.times[j];
        if self.spec.is_futures() {
            let f_j = self.carry.f[j];
            let r_j = self.carry.r[j];
            return contracts
                .iter()
                .map(|&(k, ic)| {
                    let v_euro = self.european_price_slice_scalar(j, k, ic);
                    let sig = self.iv_for_eep_scalar(j, k);
                    let (_, _, eep) = american_eep_single(
                        f_j,
                        k,
                        t_j,
                        r_j,
                        r_j,
                        sig,
                        ic,
                        n_steps,
                        &[],
                        Some(f_j),
                        None,
                        None,
                    );
                    let intr = if ic {
                        (f_j - k).max(0.0)
                    } else {
                        (k - f_j).max(0.0)
                    };
                    (v_euro + eep).max(intr)
                })
                .collect();
        }

        let divs = self.carry.discrete_dividends_up_to(j, 2e-4);
        let q_use = if !divs.is_empty() && self.carry.q_cont.len() > j {
            self.carry.q_cont[j]
        } else {
            self.carry.q[j]
        };
        let eff_steps = if t_j > 1.0 {
            n_steps.max((75.0 * t_j).round().min(150.0) as usize)
        } else {
            n_steps
        };
        let (tk, dk, atk) = self.carry.term_schedule();
        let cs = CarryScheduleRef::new(&tk, &dk, &atk);

        contracts
            .iter()
            .map(|&(k, ic)| {
                let v_euro = self.european_price_slice_scalar(j, k, ic);
                let sig = self.iv_for_eep_scalar(j, k);
                let (_, _, eep) = if j > 0 {
                    let (vt, vw) = self.strike_var_schedule_one(j, k);
                    american_eep_single(
                        self.carry.s0,
                        k,
                        t_j,
                        self.carry.r[j],
                        q_use,
                        sig,
                        ic,
                        eff_steps,
                        &divs,
                        Some(self.carry.f[j]),
                        Some(&cs),
                        Some((vt, &vw)),
                    )
                } else {
                    american_eep_single(
                        self.carry.s0,
                        k,
                        t_j,
                        self.carry.r[j],
                        q_use,
                        sig,
                        ic,
                        eff_steps,
                        &divs,
                        Some(self.carry.f[j]),
                        Some(&cs),
                        None,
                    )
                };
                let intr = if ic {
                    (self.carry.s0 - k).max(0.0)
                } else {
                    (k - self.carry.s0).max(0.0)
                };
                (v_euro + eep).max(intr)
            })
            .collect()
    }
}

/// Exact analytic check of cubic polynomial `d(t) = c_{j+1}(x) - c_j(x)` on every grid interval.
pub fn find_subinterval_calendar_violations(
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

/// Solve the joint multi-maturity Sparse C2 Cubic Spline Convex QP via Clarabel.
pub fn solve_spline_qp(
    chain: &OptionChain,
    carry: &CarryCurve,
    prior: &WingPrior,
    cfg: &SplineQPConfig,
    eep_by_id: Option<&HashMap<String, f64>>,
    prev_surface: Option<&SplineSurface>,
) -> Result<(SplineSurface, String)> {
    let spec = chain.spec;
    let is_inverse = spec.is_inverse();
    let is_otm_only = spec.is_otm_only();

    let n = carry.expiries.len();
    let exp_to_idx: HashMap<&str, usize> = carry
        .expiries
        .iter()
        .enumerate()
        .map(|(i, e)| (e.as_str(), i))
        .collect();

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
        if !finite_c.is_empty() {
            finite_c.sort_by(|a, b| a.total_cmp(b));
            par_conf = if finite_c.len() <= 8 {
                *finite_c.last().unwrap()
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

    let x_grid = build_common_x_grid(chain, carry, prior, cfg.n_grid);
    let m = x_grid.len();
    let h: Vec<f64> = (0..(m - 1)).map(|i| x_grid[i + 1] - x_grid[i]).collect();
    let k_grid: Vec<f64> = x_grid.iter().map(|&x| x.ln()).collect();
    let dk: Vec<f64> = (0..(m - 1)).map(|i| k_grid[i + 1] - k_grid[i]).collect();

    // Prior call prices, prior densities, and Vega scales on (n, m)
    let mut c_prior = vec![0.0_f64; n * m];
    let mut f_prior = vec![0.0_f64; n * m];
    let mut vega_eff = vec![0.0_f64; n * m];
    for j in 0..n {
        let row = j * m;
        let tj = carry.times[j];
        let v_atm = normalized_vega_sigma(1.0, prior.theta[j], tj).max(1e-6);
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

    let c_prev: Option<Vec<f64>> = if let (Some(ps), true) = (prev_surface, cfg.time_anchor > 0.0) {
        let mut cp = vec![0.0_f64; n * m];
        for j in 0..n {
            let tj = carry.times[j].clamp(ps.times[0], *ps.times.last().unwrap());
            for i in 0..m {
                cp[j * m + i] = ps.normalized_call(x_grid[i], tj);
            }
        }
        Some(cp)
    } else {
        None
    };

    // Per-(expiry, K) raw C/P parity residual for conflict-aware noise inflation
    let mut parity_conflict_norm: HashMap<(usize, u64), f64> = HashMap::new();
    if !is_otm_only {
        type QuotePairMap<'a> = HashMap<(usize, u64), (Option<&'a QuoteRow>, Option<&'a QuoteRow>)>;
        let mut cp_pairs: QuotePairMap<'_> = HashMap::new();
        for row in &chain.rows {
            if row.is_two_sided() {
                if let Some(&j) = exp_to_idx.get(row.expiry.as_str()) {
                    let e = cp_pairs.entry((j, row.k.to_bits())).or_insert((None, None));
                    if row.is_call {
                        e.0 = Some(row);
                    } else {
                        e.1 = Some(row);
                    }
                }
            }
        }
        for ((j, k_bits), (c_opt, p_opt)) in cp_pairs {
            if let (Some(cr), Some(pr)) = (c_opt, p_opt) {
                let ec = eep_by_id
                    .and_then(|map| map.get(&cr.contract_id).copied())
                    .unwrap_or(0.0);
                let ep = eep_by_id
                    .and_then(|map| map.get(&pr.contract_id).copied())
                    .unwrap_or(0.0);
                let cb = (cr.bid - ec).max(0.0);
                let ca = (cr.ask - ec).max(0.0);
                let pb = (pr.bid - ep).max(0.0);
                let pa = (pr.ask - ep).max(0.0);
                let par_val = carry.a[j] - carry.d[j] * cr.k;
                let lo_par = cb - pa;
                let hi_par = ca - pb;
                let err = (lo_par - par_val).max(par_val - hi_par).max(0.0);
                if err > 0.0 {
                    parity_conflict_norm.insert((j, k_bits), err / carry.a[j]);
                }
            }
        }
    }

    // Collect quote rows for QP
    struct QItem {
        j: usize,
        seg: usize,
        w0: f64,
        w1: f64,
        w2: f64,
        w3: f64,
        has_bid: bool,
        b_call: f64,
        has_ask: bool,
        a_call: f64,
        scale: f64,
        wt: f64,
        mid_ok: bool,
    }

    let mut q_items: Vec<QItem> = Vec::with_capacity(chain.rows.len());
    for row in &chain.rows {
        if !(row.has_bid() || row.has_ask()) {
            continue;
        }
        let Some(&j) = exp_to_idx.get(row.expiry.as_str()) else {
            continue;
        };
        let fj = carry.f[j];
        let aj = if is_inverse { 1.0 } else { carry.a[j] };
        let x = row.k / fj;
        if x < x_grid[0] || x > x_grid[m - 1] {
            continue;
        }
        if otm_outliers.contains(&row.contract_id) {
            continue;
        }
        if is_otm_only {
            if row.is_call && x < 1.0 - 1e-12 {
                continue;
            }
            if !row.is_call && x >= 1.0 - 1e-12 {
                continue;
            }
        } else if spec.is_american() {
            if row.is_call && x < 0.97 {
                continue;
            }
            if !row.is_call && x > 1.03 {
                continue;
            }
        }

        let eep = eep_by_id
            .and_then(|map| map.get(&row.contract_id).copied())
            .unwrap_or(0.0);
        let bid_e = if row.has_bid() {
            (row.bid - eep).max(0.0)
        } else {
            0.0
        };
        let ask_e = if row.has_ask() {
            (row.ask - eep).max(bid_e)
        } else {
            0.0
        };

        let seg = x_grid
            .partition_point(|&v| v <= x)
            .saturating_sub(1)
            .min(m - 2);
        let hs = h[seg];
        let t = (x - x_grid[seg]) / hs;
        let omt = 1.0 - t;
        let hh6 = hs * hs / 6.0;

        let (b_call, a_call) = if row.is_call {
            (bid_e / aj, ask_e / aj)
        } else {
            let shift = 1.0 - x;
            (bid_e / aj + shift, ask_e / aj + shift)
        };

        let tick_norm = row.tick / aj;
        let (q_scale, mut wt) = if row.is_two_sided() {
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
            let spread_ticks = (row.ask - row.bid) / row.tick.max(1e-12);
            if !is_inverse && !is_itm && row.bid <= row.tick + 1e-12 && row.ask >= 5.0 * row.tick {
                w *= 0.20;
            } else if !is_inverse
                && row.ask > 2.5 * row.bid + 10.0 * row.tick
                && spread_ticks > 20.0
            {
                w *= 0.35;
            }
            (sc, w)
        } else {
            (tick_norm.max(1e-5), 0.45)
        };
        let _ = &mut wt;

        let is_otm_row = (row.is_call && x >= 1.0 - 1e-12) || (!row.is_call && x < 1.0 - 1e-12);
        let mid_ok = row.is_two_sided()
            && is_otm_row
            && ((row.bid >= row.tick - 1e-12 && (row.ask - row.bid) <= 2.5 * row.tick)
                || (row.bid >= 2.0 * row.tick - 1e-12
                    && row.ask <= 4.0 * row.bid + 4.0 * row.tick));

        q_items.push(QItem {
            j,
            seg,
            w0: omt,
            w1: t,
            w2: hh6 * (omt * omt * omt - omt),
            w3: hh6 * (t * t * t - t),
            has_bid: row.has_bid(),
            b_call,
            has_ask: row.has_ask(),
            a_call,
            scale: q_scale,
            wt,
            mid_ok,
        });
    }

    let n_spline = 2 * n * m;
    let ask_idx: Vec<usize> = q_items
        .iter()
        .enumerate()
        .filter_map(|(i, q)| q.has_ask.then_some(i))
        .collect();
    let bid_idx: Vec<usize> = q_items
        .iter()
        .enumerate()
        .filter_map(|(i, q)| q.has_bid.then_some(i))
        .collect();
    let n_ask = ask_idx.len();
    let n_bid = bid_idx.len();
    let n_var = n_spline + n_ask + n_bid;

    let ic = |j: usize, k: usize| 2 * j * m + k;
    let if_ = |j: usize, k: usize| 2 * j * m + m + k;

    // --- OBJECTIVE P (upper tri), q ---
    let mut p_coo = CooBuilder::with_capacity(n_var, n_var, 20 * n * m + 12 * q_items.len());
    let mut q_vec = vec![0.0_f64; n_var];

    // (A) Quote slacks
    for (ai, &qi) in ask_idx.iter().enumerate() {
        let col = n_spline + ai;
        let it = &q_items[qi];
        p_coo.push(col, col, eff_quote_l2 * it.wt / (it.scale * it.scale));
        q_vec[col] += eff_quote_l1 * it.wt / it.scale;
    }
    for (bi, &qi) in bid_idx.iter().enumerate() {
        let col = n_spline + n_ask + bi;
        let it = &q_items[qi];
        p_coo.push(col, col, eff_quote_l2 * it.wt / (it.scale * it.scale));
        q_vec[col] += eff_quote_l1 * it.wt / it.scale;
    }

    // (A2) Gentle spread-normalized OTM mid-quote centering
    if eff_quote_mid_l2 > 0.0 {
        for it in &q_items {
            if !it.mid_ok {
                continue;
            }
            let s_mid = (0.5 * eff_quote_mid_l2 * it.wt).sqrt() / it.scale;
            let c_mid_tgt = 0.5 * (it.b_call + it.a_call);
            let terms = [
                (ic(it.j, it.seg), s_mid * it.w0),
                (ic(it.j, it.seg + 1), s_mid * it.w1),
                (if_(it.j, it.seg), s_mid * it.w2),
                (if_(it.j, it.seg + 1), s_mid * it.w3),
            ];
            p_coo.add_quad(&terms, 1.0);
            let rhs_scale = -2.0 * s_mid * c_mid_tgt;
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
            let col = ic(j, i);
            p_coo.push(col, col, 2.0 * wp);
            q_vec[col] += -2.0 * wp * c_prior[idx];
            if let Some(cp) = &c_prev {
                let wt = cfg.time_anchor * grid_norm * inv_v * inv_v;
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
                let terms = [(ic(j, i), a0), (ic(j, i + 1), a1)];
                p_coo.add_quad(&terms, 1.0);
                q_vec[ic(j, i)] += 2.0 * a0 * rhs;
                q_vec[ic(j, i + 1)] += 2.0 * a1 * rhs;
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
                let terms = [(ic(j, i), c0), (ic(j, i + 1), c1), (ic(j, i + 2), c2)];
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
                let terms = [(ic(j, i), a0), (ic(j + 1, i), a1)];
                p_coo.add_quad(&terms, 1.0);
                q_vec[ic(j, i)] += 2.0 * a0 * rhs;
                q_vec[ic(j + 1, i)] += 2.0 * a1 * rhs;
            }
        }
    }

    // (E) Scale-invariant H1 density smoothness
    if eff_density_smooth > 0.0 {
        for j in 0..n {
            let th32 = prior.theta[j].max(1e-8).powf(1.5);
            for i in 0..(m - 1) {
                let sf = (eff_density_smooth * th32 / h[i]).sqrt();
                let df_pr = f_prior[j * m + i + 1] - f_prior[j * m + i];
                let rhs = -sf * df_pr;
                let terms = [(if_(j, i), -sf), (if_(j, i + 1), sf)];
                p_coo.add_quad(&terms, 1.0);
                q_vec[if_(j, i)] += 2.0 * (-sf) * rhs;
                q_vec[if_(j, i + 1)] += 2.0 * sf * rhs;
            }
        }
    }

    // (E2) Scale-invariant H2 density curvature smoothness
    if eff_density_curv > 0.0 && m >= 3 {
        for j in 0..n {
            let th52 = prior.theta[j].max(1e-8).powf(2.5);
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
                let terms = [(if_(j, i), c0), (if_(j, i + 1), c1), (if_(j, i + 2), c2)];
                p_coo.add_quad(&terms, 1.0);
                for &(col, coef) in &terms {
                    q_vec[col] += 2.0 * coef * rhs;
                }
            }
        }
    }

    // (E3) Gentle L2 density anchor to f_prior (prevents unquoted far-wing Gibbs lobes)
    for j in 0..n {
        let th32 = prior.theta[j].max(1e-8).powf(1.5);
        for i in 0..m {
            let hm = if i == 0 {
                0.5 * h[0]
            } else if i == m - 1 {
                0.5 * h[m - 2]
            } else {
                0.5 * (h[i - 1] + h[i])
            };
            let wf = 4.0 * th32 * hm;
            let col = if_(j, i);
            p_coo.push(col, col, 2.0 * wf);
            q_vec[col] += -2.0 * wf * f_prior[j * m + i];
        }
    }

    for j in 0..n {
        for i in 0..m {
            p_coo.push(if_(j, i), if_(j, i), 2e-8);
        }
    }

    // (F) Soft C2 continuity at left/right Robin boundaries (suppresses endpoint IV hooks)
    let x0_b = x_grid[0];
    let h0_b = h[0];
    let h_end_b = h[m - 2];
    let last_row_b = (n - 1) * m;
    let a_l_est = cfg.left_tail_alpha.unwrap_or_else(|| {
        let p0_pr = (c_prior[last_row_b] - (1.0 - x0_b)).max(1e-12);
        let s0_pr = (c_prior[last_row_b + 1] - c_prior[last_row_b]) / h0_b;
        let dp0_pr = (1.0 + s0_pr).max(1e-12);
        (x0_b * dp0_pr / p0_pr).clamp(2.0, 35.0)
    });
    let lam_r_est = cfg.right_tail_lambda.unwrap_or_else(|| {
        let c_end_pr = c_prior[last_row_b + m - 1].max(1e-12);
        let s_end_pr = (c_prior[last_row_b + m - 1] - c_prior[last_row_b + m - 2]) / h_end_b;
        (-s_end_pr / c_end_pr).clamp(2.0, 35.0)
    });
    let kl_coef = a_l_est * (a_l_est - 1.0) / (x0_b * x0_b);
    let kr_coef = lam_r_est * lam_r_est;
    for j in 0..n {
        let th32 = prior.theta[j].max(1e-8).powf(1.5);
        let w_end = (60.0 * th32).sqrt();
        // Left: f_0 - kl_coef * (c_0 - (1 - x0)) = 0
        let rhs_l = w_end * kl_coef * (1.0 - x0_b);
        let terms_l = [(if_(j, 0), w_end), (ic(j, 0), -w_end * kl_coef)];
        p_coo.add_quad(&terms_l, 1.0);
        q_vec[if_(j, 0)] += 2.0 * w_end * rhs_l;
        q_vec[ic(j, 0)] += 2.0 * (-w_end * kl_coef) * rhs_l;
        // Right: f_{m-1} - kr_coef * c_{m-1} = 0
        let terms_r = [(if_(j, m - 1), w_end), (ic(j, m - 1), -w_end * kr_coef)];
        p_coo.add_quad(&terms_r, 1.0);
    }

    let p_csc = p_coo.into_csc();

    // --- EQUALITY CONSTRAINTS ---
    let mut eq_triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(6 * n * m + 8 * n);
    let mut eq_b: Vec<f64> = Vec::with_capacity(n * m);
    let mut n_eq = 0usize;

    // 1. C2 cubic spline continuity
    for j in 0..n {
        for i in 0..(m - 2) {
            let h0_i = h[i];
            let h1_i = h[i + 1];
            let sc = (h0_i * h1_i).sqrt();
            eq_triplets.push((n_eq, ic(j, i), sc / h0_i));
            eq_triplets.push((n_eq, ic(j, i + 1), -sc * (1.0 / h0_i + 1.0 / h1_i)));
            eq_triplets.push((n_eq, ic(j, i + 2), sc / h1_i));
            eq_triplets.push((n_eq, if_(j, i), -sc * h0_i / 6.0));
            eq_triplets.push((n_eq, if_(j, i + 1), -sc * (h0_i + h1_i) / 3.0));
            eq_triplets.push((n_eq, if_(j, i + 2), -sc * h1_i / 6.0));
            eq_b.push(0.0);
            n_eq += 1;
        }
    }

    // Auto-calibrate Robin tail exponents from longest-maturity prior
    let x0 = x_grid[0];
    let x_end = x_grid[m - 1];
    let h0 = h[0];
    let h_end = h[m - 2];
    let last_row = (n - 1) * m;

    let a_l = cfg.left_tail_alpha.unwrap_or_else(|| {
        let p0_pr = (c_prior[last_row] - (1.0 - x0)).max(1e-12);
        let s0_pr = (c_prior[last_row + 1] - c_prior[last_row]) / h0;
        let dp0_pr = (1.0 + s0_pr).max(1e-12);
        (x0 * dp0_pr / p0_pr).clamp(2.0, 35.0)
    });

    let lam_r = cfg.right_tail_lambda.unwrap_or_else(|| {
        let c_end_pr = c_prior[last_row + m - 1].max(1e-12);
        let s_end_pr = (c_prior[last_row + m - 1] - c_prior[last_row + m - 2]) / h_end;
        (-s_end_pr / c_end_pr).clamp(2.0, 35.0)
    });

    // 2. Left & Right Robin boundary equalities
    for j in 0..n {
        eq_triplets.push((n_eq, ic(j, 0), a_l + x0 / h0));
        eq_triplets.push((n_eq, ic(j, 1), -x0 / h0));
        eq_triplets.push((n_eq, if_(j, 0), x0 * h0 / 3.0));
        eq_triplets.push((n_eq, if_(j, 1), x0 * h0 / 6.0));
        eq_b.push(a_l * (1.0 - x0) + x0);
        n_eq += 1;
    }
    for j in 0..n {
        eq_triplets.push((n_eq, ic(j, m - 2), -1.0 / h_end));
        eq_triplets.push((n_eq, ic(j, m - 1), 1.0 / h_end + lam_r));
        eq_triplets.push((n_eq, if_(j, m - 2), h_end / 6.0));
        eq_triplets.push((n_eq, if_(j, m - 1), h_end / 3.0));
        eq_b.push(0.0);
        n_eq += 1;
    }

    // --- BASE INEQUALITY CONSTRAINTS (A_in x <= b_in) ---
    let mut in_triplets: Vec<(usize, usize, f64)> =
        Vec::with_capacity(4 * n * m + 6 * (n_ask + n_bid));
    let mut in_b: Vec<f64> = Vec::with_capacity(2 * n * m + 2 * (n_ask + n_bid));
    let mut n_in_base = 0usize;

    // (1) Butterfly: -f_{j,k} <= 0
    for j in 0..n {
        for i in 0..m {
            in_triplets.push((n_in_base, if_(j, i), -1.0));
            in_b.push(0.0);
            n_in_base += 1;
        }
    }

    // (2) Robin endpoint bounds
    for j in 0..n {
        in_triplets.push((n_in_base, ic(j, 0), -1.0));
        in_b.push(x0 - 1.0);
        n_in_base += 1;
    }
    for j in 0..n {
        in_triplets.push((n_in_base, ic(j, 0), 1.0));
        in_b.push((1.0 - x0) + x0 / a_l);
        n_in_base += 1;
    }
    for j in 0..n {
        in_triplets.push((n_in_base, ic(j, m - 1), -1.0));
        in_b.push(0.0);
        n_in_base += 1;
    }

    // (3) Nodal calendar: c_{j,k} - c_{j+1,k} <= 0
    for j in 0..n.saturating_sub(1) {
        for i in 0..m {
            in_triplets.push((n_in_base, ic(j, i), 1.0));
            in_triplets.push((n_in_base, ic(j + 1, i), -1.0));
            in_b.push(0.0);
            n_in_base += 1;
        }
    }

    // (3b) Exact linear American fixed-K calendar constraints across all common listed strikes
    if let Some(eep_map) = eep_by_id.filter(|_| spec.is_american() && !spec.is_futures() && n > 1) {
        let mut by_exp_kt: BTreeMap<(usize, u64, bool), &str> = BTreeMap::new();
        let mut keys_by_exp: Vec<BTreeSet<(u64, bool)>> = vec![BTreeSet::new(); n];
        for row in &chain.rows {
            if let Some(&j) = exp_to_idx.get(row.expiry.as_str()) {
                let kb = row.k.to_bits();
                by_exp_kt.insert((j, kb, row.is_call), row.contract_id.as_str());
                keys_by_exp[j].insert((kb, row.is_call));
            }
        }
        for j in 0..(n - 1) {
            let aj = carry.a[j];
            let aj1 = carry.a[j + 1];
            let fj = carry.f[j];
            let fj1 = carry.f[j + 1];
            let inv_a = 1.0 / aj;
            for &(kb, is_c) in keys_by_exp[j].intersection(&keys_by_exp[j + 1]) {
                let k_val = f64::from_bits(kb);
                let xj = k_val / fj;
                let xj1 = k_val / fj1;
                if !(xj >= x0 && xj <= x_end && xj1 >= x0 && xj1 <= x_end) {
                    continue;
                }
                // Deep-ITM American puts are exercised near-immediately (dEEP/dP_eu ≈ -1),
                // so freezing EEP from the previous iteration creates a spurious one-way upward
                // ratchet on the paired OTM call C_{j+1}(K). Mirror the q_items ITM exclusion.
                if !is_c && xj1 > 1.03 {
                    continue;
                }
                let ej = eep_map
                    .get(by_exp_kt[&(j, kb, is_c)])
                    .copied()
                    .unwrap_or(0.0);
                let ej1 = eep_map
                    .get(by_exp_kt[&(j + 1, kb, is_c)])
                    .copied()
                    .unwrap_or(0.0);

                let s0_i = x_grid
                    .partition_point(|&v| v <= xj)
                    .saturating_sub(1)
                    .min(m - 2);
                let hs0 = h[s0_i];
                let t0 = (xj - x_grid[s0_i]) / hs0;
                let omt0 = 1.0 - t0;
                let u2 = (hs0 * hs0 / 6.0) * (omt0 * omt0 * omt0 - omt0);
                let u3 = (hs0 * hs0 / 6.0) * (t0 * t0 * t0 - t0);

                let s1_i = x_grid
                    .partition_point(|&v| v <= xj1)
                    .saturating_sub(1)
                    .min(m - 2);
                let hs1 = h[s1_i];
                let t1 = (xj1 - x_grid[s1_i]) / hs1;
                let omt1 = 1.0 - t1;
                let v2 = (hs1 * hs1 / 6.0) * (omt1 * omt1 * omt1 - omt1);
                let v3 = (hs1 * hs1 / 6.0) * (t1 * t1 * t1 - t1);

                let rhs = (ej1 - ej)
                    + if is_c {
                        0.0
                    } else {
                        aj1 * (xj1 - 1.0) - aj * (xj - 1.0)
                    };
                let ratio = aj1 * inv_a;
                in_triplets.push((n_in_base, ic(j, s0_i), omt0));
                in_triplets.push((n_in_base, ic(j, s0_i + 1), t0));
                in_triplets.push((n_in_base, if_(j, s0_i), u2));
                in_triplets.push((n_in_base, if_(j, s0_i + 1), u3));
                in_triplets.push((n_in_base, ic(j + 1, s1_i), -ratio * omt1));
                in_triplets.push((n_in_base, ic(j + 1, s1_i + 1), -ratio * t1));
                in_triplets.push((n_in_base, if_(j + 1, s1_i), -ratio * v2));
                in_triplets.push((n_in_base, if_(j + 1, s1_i + 1), -ratio * v3));
                in_b.push(rhs * inv_a);
                n_in_base += 1;
            }
        }
    }

    // (4) Quote ask & bid constraints + slack >= 0
    for (ai, &qi) in ask_idx.iter().enumerate() {
        let it = &q_items[qi];
        let col_p = n_spline + ai;
        in_triplets.push((n_in_base, ic(it.j, it.seg), it.w0));
        in_triplets.push((n_in_base, ic(it.j, it.seg + 1), it.w1));
        in_triplets.push((n_in_base, if_(it.j, it.seg), it.w2));
        in_triplets.push((n_in_base, if_(it.j, it.seg + 1), it.w3));
        in_triplets.push((n_in_base, col_p, -1.0));
        in_b.push(it.a_call);
        n_in_base += 1;

        in_triplets.push((n_in_base, col_p, -1.0));
        in_b.push(0.0);
        n_in_base += 1;
    }

    for (bi, &qi) in bid_idx.iter().enumerate() {
        let it = &q_items[qi];
        let col_n = n_spline + n_ask + bi;
        in_triplets.push((n_in_base, ic(it.j, it.seg), -it.w0));
        in_triplets.push((n_in_base, ic(it.j, it.seg + 1), -it.w1));
        in_triplets.push((n_in_base, if_(it.j, it.seg), -it.w2));
        in_triplets.push((n_in_base, if_(it.j, it.seg + 1), -it.w3));
        in_triplets.push((n_in_base, col_n, -1.0));
        in_b.push(-it.b_call);
        n_in_base += 1;

        in_triplets.push((n_in_base, col_n, -1.0));
        in_b.push(0.0);
        n_in_base += 1;
    }

    // Analytic sub-interval calendar cutting loop
    let mut extra_cuts: Vec<(usize, f64)> = Vec::new();
    let mut c_nodes = vec![0.0_f64; n * m];
    let mut f_nodes = vec![0.0_f64; n * m];
    let mut status_str = String::from("unknown");

    for ref_it in 0..=cfg.max_cal_refinements {
        let n_in = n_in_base + extra_cuts.len();
        let n_rows_tot = n_eq + n_in;

        let mut a_coo = CooBuilder::with_capacity(
            n_rows_tot,
            n_var,
            eq_triplets.len() + in_triplets.len() + 8 * extra_cuts.len(),
        );
        for &(r, c, v) in &eq_triplets {
            a_coo.push(r, c, v);
        }
        for &(r, c, v) in &in_triplets {
            a_coo.push(r + n_eq, c, v);
        }
        let mut b_vec = Vec::with_capacity(n_rows_tot);
        b_vec.extend_from_slice(&eq_b);
        b_vec.extend_from_slice(&in_b);

        for (ci, &(j, x_cut)) in extra_cuts.iter().enumerate() {
            let row = n_eq + n_in_base + ci;
            let seg = x_grid
                .partition_point(|&v| v <= x_cut)
                .saturating_sub(1)
                .min(m - 2);
            let hs = h[seg];
            let t = (x_cut - x_grid[seg]) / hs;
            let omt = 1.0 - t;
            let w2 = (hs * hs / 6.0) * (omt * omt * omt - omt);
            let w3 = (hs * hs / 6.0) * (t * t * t - t);
            a_coo.push(row, ic(j, seg), omt);
            a_coo.push(row, ic(j, seg + 1), t);
            a_coo.push(row, if_(j, seg), w2);
            a_coo.push(row, if_(j, seg + 1), w3);
            a_coo.push(row, ic(j + 1, seg), -omt);
            a_coo.push(row, ic(j + 1, seg + 1), -t);
            a_coo.push(row, if_(j + 1, seg), -w2);
            a_coo.push(row, if_(j + 1, seg + 1), -w3);
            b_vec.push(0.0);
        }

        let a_csc = a_coo.into_csc();
        let cones = [
            SupportedConeT::ZeroConeT(n_eq),
            SupportedConeT::NonnegativeConeT(n_in),
        ];
        let settings = DefaultSettingsBuilder::default()
            .verbose(false)
            .tol_gap_abs(cfg.solver_tol)
            .tol_gap_rel(cfg.solver_tol)
            .tol_feas(cfg.solver_tol)
            .build()
            .unwrap();

        let mut solver = DefaultSolver::new(&p_csc, &q_vec, &a_csc, &b_vec, &cones, settings)
            .or_raise(|| UnfoldError::solver_failure("spline QP solver initialization failed"))?;
        solver.solve();
        ensure_solver_ok(
            "spline QP",
            solver.solution.status,
            solver.solution.iterations,
            &solver.solution.x,
        )?;
        let x_sol = &solver.solution.x;
        status_str = format!("{:?}", solver.solution.status);

        for j in 0..n {
            for i in 0..m {
                c_nodes[j * m + i] = x_sol[ic(j, i)];
                f_nodes[j * m + i] = x_sol[if_(j, i)].max(0.0);
            }
        }

        if ref_it == cfg.max_cal_refinements {
            break;
        }
        let new_cuts = find_subinterval_calendar_violations(&x_grid, &c_nodes, &f_nodes, n, 1e-7);
        if new_cuts.is_empty() {
            break;
        }
        extra_cuts.extend(new_cuts);
    }

    let surface = SplineSurface::new(
        carry.expiries.clone(),
        carry.times.clone(),
        carry.clone(),
        x_grid,
        c_nodes,
        f_nodes,
        prior.clone(),
        spec,
        a_l,
        lam_r,
    );
    Ok((surface, status_str))
}
