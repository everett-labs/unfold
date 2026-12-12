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

//! Time-consistent Broadie-Detemple (BBS) Binomial American option pricer & EEP stripper.
//!
//! Features:
//! - Escrowed discrete dividends with exact intra-step ex-dividend stopping (tau_k^- Calls, tau_k^+
//!   Puts)
//! - Time-consistent forward term structure `(t_knots, D_knots, A_tilde_knots)`
//! - Optional ATM variance clock shared across strikes for a given expiry
//! - C^inf smoothly blended control variate (zero discontinuity at immediate-exercise boundary)

use std::alloc::Layout;

use exn::bail;

use crate::black::black_price;
use crate::black::norm_cdf;
use crate::chain::OptionKind;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::interpolation::interp_clamped;
use crate::validation::non_negative;

/// Early exercise premium estimation for American contracts.
///
/// [`Expiry::price`](crate::Expiry::price) uses the same minimum tree size as
/// the fit. To reprice with a different minimum, use
/// [`Pricer::with_min_tree_steps`](crate::Pricer::with_min_tree_steps).
#[derive(Debug, Clone)]
pub struct AmericanConfig {
    /// Maximum additional fitting passes after the initial fit (default `3`, minimum `1`).
    pub max_iterations: usize,
    /// From the second additional pass, stop when the largest absolute premium
    /// change falls below this value in price units (default `0.001`).
    /// Zero disables early stopping.
    pub premium_tolerance: f64,
    /// Minimum binomial tree size (default `75`, minimum `2`).
    /// Long-dated spot contracts may use more steps.
    pub min_tree_steps: usize,
}

impl Default for AmericanConfig {
    fn default() -> Self {
        Self {
            max_iterations: 3,
            premium_tolerance: 1e-3,
            min_tree_steps: 75,
        }
    }
}

impl AmericanConfig {
    /// Check the iteration limit, premium tolerance and tree size.
    pub fn validate(&self) -> Result<()> {
        if self.max_iterations == 0 {
            bail!(UnfoldError::invalid_input(
                "american.max_iterations must be at least 1",
            ));
        }
        if self.max_iterations == usize::MAX {
            bail!(UnfoldError::invalid_input(format!(
                "american.max_iterations must leave room for the initial fit, got {}",
                self.max_iterations
            )));
        }
        validate_tree_steps(self.min_tree_steps)?;
        non_negative("american.premium_tolerance", self.premium_tolerance)
    }
}

pub(crate) fn validate_tree_steps(steps: usize) -> Result<()> {
    if steps < 2 {
        bail!(UnfoldError::invalid_input(format!(
            "american.min_tree_steps must be at least 2, got {steps}"
        )));
    }
    if Layout::array::<f64>(steps.saturating_add(1)).is_err() {
        bail!(UnfoldError::invalid_input(format!(
            "american.min_tree_steps is too large for the time grid, got {steps}"
        )));
    }
    Ok(())
}

pub(crate) fn spot_tree_steps(min_steps: usize, maturity: f64) -> usize {
    if maturity > 1.0 {
        min_steps.max((75.0 * maturity).round().min(150.0) as usize)
    } else {
        min_steps
    }
}

#[inline]
fn bs_step(s: f64, k: f64, dt: f64, r: f64, q: f64, sig: f64, is_call: bool) -> f64 {
    let sqrt_dt = dt.sqrt();
    let disc_r = (-r * dt).exp();
    let disc_q = (-q * dt).exp();
    let sd = sig * sqrt_dt;
    let d1 = ((s / k).ln() + (r - q + 0.5 * sig * sig) * dt) / sd;
    let d2 = d1 - sd;
    if is_call {
        s * disc_q * norm_cdf(d1) - k * disc_r * norm_cdf(d2)
    } else {
        k * disc_r * norm_cdf(-d2) - s * disc_q * norm_cdf(-d1)
    }
}

/// Optional term-structure carry schedule `(t_knots, D_knots, A_tilde_knots)`.
pub(crate) struct CarryScheduleRef<'a> {
    t_knots: &'a [f64],
    log_d: Vec<f64>,
    log_at: Vec<f64>,
}

impl<'a> CarryScheduleRef<'a> {
    pub(crate) fn new(t_knots: &'a [f64], d_knots: &[f64], at_knots: &[f64]) -> Self {
        Self {
            t_knots,
            log_d: d_knots.iter().map(|&v| v.max(1e-12).ln()).collect(),
            log_at: at_knots.iter().map(|&v| v.max(1e-12).ln()).collect(),
        }
    }

    #[inline]
    fn interp_d(&self, t: f64) -> f64 {
        interp_clamped(t, self.t_knots, &self.log_d).exp()
    }

    #[inline]
    fn interp_at(&self, t: f64) -> f64 {
        interp_clamped(t, self.t_knots, &self.log_at).exp()
    }
}

/// Compute `(V_american, V_european_black, EEP)` for a single option using time-consistent BBS
/// tree.
#[expect(clippy::too_many_arguments)]
pub(crate) fn american_eep_single(
    s0: f64,
    k: f64,
    t: f64,
    r: f64,
    q: f64,
    sigma: f64,
    is_call: bool,
    n_steps: usize,
    div_schedule: &[(f64, f64)],
    f_target: Option<f64>,
    carry_sched: Option<&CarryScheduleRef<'_>>,
    var_sched: Option<(&[f64], &[f64])>, // (times, cumulative ATM variances)
) -> (f64, f64, f64) {
    let use_ts = carry_sched.is_some() && t > 1e-10;
    let divs_raw: Vec<(f64, f64)> = div_schedule
        .iter()
        .copied()
        .filter(|&(tau, dk)| tau > 0.0 && tau < t && dk > 0.0)
        .collect();

    let (d_disc, pv0_raw) = if let Some(cs) = carry_sched.filter(|_| use_ts) {
        let d_t = cs.interp_d(t);
        let pv = divs_raw
            .iter()
            .map(|&(tau, dk)| dk * cs.interp_d(tau))
            .sum::<f64>();
        (d_t, pv)
    } else {
        let d_t = (-r * t).exp();
        let pv = divs_raw
            .iter()
            .map(|&(tau, dk)| dk * (-r * tau).exp())
            .sum::<f64>();
        (d_t, pv)
    };

    let (divs, pv0, s_star0, f_fwd, q_tree) = if pv0_raw > 0.0 && pv0_raw < 0.8 * s0 {
        let s_st = s0 - pv0_raw;
        let f_v = f_target
            .filter(|&v| v > 0.0)
            .unwrap_or_else(|| s_st * ((r - q) * t).exp());
        let qt = r - (f_v / s_st).max(1e-12).ln() / t.max(1e-8);
        (divs_raw, pv0_raw, s_st, f_v, qt)
    } else {
        let f_v = f_target
            .filter(|&v| v > 0.0)
            .unwrap_or_else(|| s0 * ((r - q) * t).exp());
        (Vec::new(), 0.0, s0, f_v, q)
    };

    let kind = if is_call {
        OptionKind::Call
    } else {
        OptionKind::Put
    };
    let v_euro_bs = black_price(kind, f_fwd, k, t, sigma, d_disc);
    let intr_now = if is_call {
        (s0 - k).max(0.0)
    } else {
        (k - s0).max(0.0)
    };

    if t <= 1e-10 {
        let v_amer = v_euro_bs.max(intr_now);
        return (v_amer, v_euro_bs, (v_amer - v_euro_bs).max(0.0));
    }

    let sig = sigma.clamp(1e-3, 5.0);
    let dt_unif = t / n_steps as f64;
    let sqrt_dt_unif = dt_unif.sqrt();
    let n1 = n_steps - 1;

    // Build calendar grid t_grid[0..=n_steps]
    let mut t_grid = vec![0.0_f64; n_steps + 1];
    if let Some((vt_k, vw_k)) = var_sched.filter(|(vt, _)| vt.len() >= 2) {
        let w_end = *vw_k.last().unwrap_or(&0.0);
        if w_end > 1e-12 {
            for (i, slot) in t_grid.iter_mut().enumerate().take(n_steps + 1) {
                let wi = (i as f64 / n_steps as f64) * w_end;
                *slot = interp_clamped(wi, vw_k, vt_k);
            }
            t_grid[0] = 0.0;
            t_grid[n_steps] = t;
        } else {
            for (i, slot) in t_grid.iter_mut().enumerate().take(n_steps + 1) {
                *slot = (i as f64) * dt_unif;
            }
        }
    } else {
        for (i, slot) in t_grid.iter_mut().enumerate().take(n_steps + 1) {
            *slot = (i as f64) * dt_unif;
        }
    }

    let mut dt_arr = vec![0.0_f64; n_steps];
    for i in 0..n_steps {
        dt_arr[i] = (t_grid[i + 1] - t_grid[i]).max(1e-9 * t);
    }

    let mut disc_arr = vec![0.0_f64; n_steps];
    let mut growth_arr = vec![0.0_f64; n_steps];
    let mut d_arr = vec![1.0_f64; n_steps + 1];
    let mut e_star = vec![s_star0; n_steps + 1];
    let mut max_abs_log_g = 0.0_f64;

    if let Some(cs) = carry_sched.filter(|_| use_ts) {
        for i in 0..=n_steps {
            let ti = t_grid[i];
            d_arr[i] = cs.interp_d(ti);
            let ati = cs.interp_at(ti);
            e_star[i] = ((ati - pv0) / d_arr[i].max(1e-12)).max(1e-6 * s0);
        }
        e_star[0] = s_star0;
        let e_end = e_star[n_steps];
        if f_fwd > 0.0 && e_end > 0.0 {
            let ratio = f_fwd / e_end;
            for i in 1..=n_steps {
                e_star[i] *= ratio.powf(t_grid[i] / t);
            }
        }
        for i in 0..n_steps {
            disc_arr[i] = (d_arr[i + 1] / d_arr[i].max(1e-12)).clamp(1e-6, 1.05);
            growth_arr[i] = (e_star[i + 1] / e_star[i].max(1e-12)).clamp(0.5, 2.0);
            max_abs_log_g = max_abs_log_g.max(growth_arr[i].ln().abs());
        }
    } else {
        for i in 0..n_steps {
            disc_arr[i] = (-r * dt_arr[i]).exp();
            growth_arr[i] = ((r - q_tree) * dt_arr[i]).exp();
            max_abs_log_g = max_abs_log_g.max(((r - q_tree) * dt_arr[i]).abs());
        }
    }

    let dt_last = dt_arr[n1];
    let (r_last, q_last) = if use_ts {
        let rl = -disc_arr[n1].ln() / dt_last;
        let ql = rl - growth_arr[n1].ln() / dt_last;
        (rl, ql)
    } else {
        (r, q_tree)
    };

    let min_log_u = (1.25 * max_abs_log_g + 1e-4).max(1e-4);
    let log_u = (sig * sqrt_dt_unif).max(min_log_u);
    let u = log_u.exp();
    let d = 1.0 / u;
    let inv_u = d;
    let denom_ud = u - d;

    // Precompute dividend PV at each lattice step + exact intra-step ex-div stopping events
    let t_n1 = t_grid[n1];
    let mut pv_at_step: Vec<f64> = Vec::new();
    let mut intra_div_events: Vec<Vec<(f64, f64, f64, f64)>> = Vec::new();

    if !divs.is_empty() {
        let divs_tree: Vec<(f64, f64)> = divs
            .iter()
            .map(|&(tau, dk)| (tau.min((t_n1 - 1e-9).max(0.5 * t_n1)), dk))
            .collect();
        pv_at_step = vec![0.0_f64; n1 + 1];
        for step_i in 0..=n1 {
            let ti = t_grid[step_i];
            let pv = if let Some(cs) = carry_sched.filter(|_| use_ts) {
                let di = d_arr[step_i].max(1e-12);
                divs_tree
                    .iter()
                    .filter(|&&(tau, _)| tau > ti + 1e-12)
                    .map(|&(tau, dk)| dk * cs.interp_d(tau) / di)
                    .sum()
            } else {
                divs_tree
                    .iter()
                    .filter(|&&(tau, _)| tau > ti + 1e-12)
                    .map(|&(tau, dk)| dk * (-r * (tau - ti)).exp())
                    .sum()
            };
            pv_at_step[step_i] = pv;
        }
        intra_div_events = vec![Vec::new(); n1];
        for &(tau, dk) in &divs_tree {
            let step_i = t_grid[..n1]
                .partition_point(|&v| v <= tau)
                .saturating_sub(1)
                .min(n1 - 1);
            let ti = t_grid[step_i];
            if tau > ti + 1e-12 {
                let (disc_sub, g_sub, pv_after) = if let Some(cs) = carry_sched.filter(|_| use_ts) {
                    let d_i = d_arr[step_i].max(1e-12);
                    let d_tau = cs.interp_d(tau).max(1e-12);
                    let disc_to = (d_tau / d_i).clamp(1e-6, 1.05);
                    let at_tau = cs.interp_at(tau);
                    let mut e_tau = ((at_tau - pv0) / d_tau).max(1e-6 * s0);
                    let e_t_raw =
                        ((cs.interp_at(t) - pv0) / cs.interp_d(t).max(1e-12)).max(1e-6 * s0);
                    if f_fwd > 0.0 {
                        e_tau *= (f_fwd / e_t_raw).powf(tau / t);
                    }
                    let g_to = (e_tau / e_star[step_i].max(1e-12)).clamp(0.5, 2.0);
                    let pva: f64 = divs_tree
                        .iter()
                        .filter(|&&(t2, _)| t2 > tau + 1e-12)
                        .map(|&(t2, dk2)| dk2 * cs.interp_d(t2) / d_tau)
                        .sum();
                    (disc_to, g_to, pva)
                } else {
                    let dt_sub = tau - ti;
                    let disc_to = (-r * dt_sub).exp();
                    let g_to = ((r - q_tree) * dt_sub).exp();
                    let pva: f64 = divs_tree
                        .iter()
                        .filter(|&&(t2, _)| t2 > tau + 1e-12)
                        .map(|&(t2, dk2)| dk2 * (-r * (t2 - tau)).exp())
                        .sum();
                    (disc_to, g_to, pva)
                };
                let pv_before = pv_after + dk;
                intra_div_events[step_i].push((disc_sub, g_sub, pv_before, pv_after));
            }
        }
    }

    // Initialize at penultimate step N-1 with exact Black-Scholes continuation on S*
    let sig_last = sig * (dt_unif / dt_last).sqrt();
    let has_divs = !pv_at_step.is_empty();
    let pv_n1 = if has_divs { pv_at_step[n1] } else { 0.0 };

    let mut s_nodes = vec![0.0_f64; n1 + 1];
    let mut v_euro = vec![0.0_f64; n1 + 1];
    let mut v_amer = vec![0.0_f64; n1 + 1];

    for j in 0..=n1 {
        let sj = s_star0 * ((2.0 * j as f64 - n1 as f64) * log_u).exp();
        s_nodes[j] = sj;
        let vc = bs_step(sj, k, dt_last, r_last, q_last, sig_last, is_call);
        let s_cum = sj + pv_n1;
        let intr = if is_call {
            (s_cum - k).max(0.0)
        } else {
            (k - s_cum).max(0.0)
        };
        v_euro[j] = vc;
        v_amer[j] = vc.max(intr);
    }

    // Backward induction (zero allocations inside loop!)
    for step_i in (0..n1).rev() {
        let p_i = ((growth_arr[step_i] - d) / denom_ud).clamp(1e-6, 1.0 - 1e-6);
        let dp_i = disc_arr[step_i] * p_i;
        let dq_i = disc_arr[step_i] * (1.0 - p_i);
        let pv_i = if has_divs { pv_at_step[step_i] } else { 0.0 };
        let events = if has_divs {
            &intra_div_events[step_i][..]
        } else {
            &[]
        };

        for j in 0..=step_i {
            let ve = dp_i * v_euro[j + 1] + dq_i * v_euro[j];
            let mut va = dp_i * v_amer[j + 1] + dq_i * v_amer[j];
            let sj = s_nodes[j + 1] * inv_u;
            s_nodes[j] = sj;
            let s_cum = sj + pv_i;
            let intr = if is_call {
                (s_cum - k).max(0.0)
            } else {
                (k - s_cum).max(0.0)
            };
            if intr > va {
                va = intr;
            }
            for &(disc_sub, g_sub, pv_bef, pv_aft) in events {
                let s_sub = sj * g_sub;
                let ex_sub = disc_sub
                    * if is_call {
                        (s_sub + pv_bef - k).max(0.0)
                    } else {
                        (k - (s_sub + pv_aft)).max(0.0)
                    };
                if ex_sub > va {
                    va = ex_sub;
                }
            }
            v_euro[j] = ve;
            v_amer[j] = va;
        }
    }

    // Smoothly blended Broadie-Detemple BBS Control Variate
    let eep_tree = (v_amer[0] - v_euro[0]).max(0.0);
    let cont_excess = (v_amer[0] - intr_now).max(0.0);
    let denom = cont_excess + eep_tree;
    let cv_w = if denom > 1e-14 {
        cont_excess / denom
    } else {
        1.0
    };
    let v_amer_cv = v_amer[0] + cv_w * (v_euro_bs - v_euro[0]);
    let v_amer_out = v_amer_cv.max(intr_now.max(v_euro_bs));
    let eep_out = (v_amer_out - v_euro_bs).max(0.0);
    (v_amer_out, v_euro_bs, eep_out)
}

#[cfg(test)]
mod tests;
