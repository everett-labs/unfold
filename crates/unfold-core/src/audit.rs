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

//! Independent full-domain continuous arbitrage & density auditor.

use std::collections::BTreeSet;

use serde::Deserialize;
use serde::Serialize;

use crate::chain::OptionChain;
use crate::chain::OptionSide;
use crate::spline_qp::SplineSurface;
use crate::spline_qp::find_subinterval_calendar_violations;

/// Independent full-domain continuous arbitrage & density audit report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditReport {
    pub passed: bool,
    pub min_density: f64,
    pub max_butterfly_violation: f64,
    pub min_slope: f64,
    pub max_slope: f64,
    pub max_calendar_violation: f64,
    pub max_american_calendar_violation: f64,
    pub max_mass_error: f64,
    pub max_mean_error: f64,
    pub american_worst: Option<AmericanCalendarWorst>,
}

/// Worst fixed-strike American calendar inversion observed during audit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AmericanCalendarWorst {
    pub expiry_lo_index: usize,
    pub expiry_hi_index: usize,
    pub expiry_lo: Option<String>,
    pub expiry_hi: Option<String>,
    pub strike: f64,
    pub side: OptionSide,
    pub price_lo: f64,
    pub price_hi: f64,
    pub inversion: f64,
}

/// Independently verify continuous static no-arbitrage, unit density mass/mean, and American
/// calendar.
pub fn audit_surface(
    surface: &SplineSurface,
    chain: Option<&OptionChain>,
    tol: f64,
    american_tol: f64,
) -> AuditReport {
    let n = surface.n_expiries();
    let m = surface.n_grid();
    let x_grid = surface.x_grid();
    let h = surface.h();
    let c_nodes = surface.c_nodes();
    let f_nodes = surface.f_nodes();
    let s0 = surface.s0();
    let s_end = surface.s_end();

    let all_finite = c_nodes.iter().all(|v| v.is_finite()) && f_nodes.iter().all(|v| v.is_finite());

    // 1. Exact continuous butterfly check: f_j(x) is piecewise linear on [x0, x_end]
    let min_density = f_nodes.iter().copied().fold(f64::INFINITY, f64::min);
    let max_butterfly_viol = (-min_density).max(0.0);

    // 2. Slope bounds everywhere (monotone increasing c' => extrema at endpoints)
    let min_slope = s0.iter().copied().fold(f64::INFINITY, f64::min);
    let max_slope = s_end.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let slope_ok = min_slope.is_finite()
        && max_slope.is_finite()
        && (min_slope >= -1.0 - tol)
        && (max_slope <= tol);

    // 3. Calendar no-arbitrage: knots + exact analytic sub-interval extrema + both Robin tails
    let mut max_cal_viol = 0.0_f64;
    if n > 1 {
        for j in 0..(n - 1) {
            for i in 0..m {
                let d = c_nodes[(j + 1) * m + i] - c_nodes[j * m + i];
                if -d > max_cal_viol {
                    max_cal_viol = -d;
                }
            }
        }
        let cuts = find_subinterval_calendar_violations(x_grid, c_nodes, f_nodes, n, 0.0);
        for (j, x_star) in cuts {
            let val = surface.normalized_call_slice_scalar(j + 1, x_star)
                - surface.normalized_call_slice_scalar(j, x_star);
            if -val > max_cal_viol {
                max_cal_viol = -val;
            }
        }
        let mut tail_x = Vec::with_capacity(15);
        for k in 0..10 {
            let u = 0.05 + 0.90 * (k as f64) / 9.0;
            tail_x.push(u * x_grid[0]);
        }
        for &mult in &[1.05, 1.25, 1.5, 2.0, 3.0] {
            tail_x.push(x_grid[m - 1] * mult);
        }
        for j in 0..(n - 1) {
            for &xt in &tail_x {
                let d = surface.normalized_call_slice_scalar(j + 1, xt)
                    - surface.normalized_call_slice_scalar(j, xt);
                if -d > max_cal_viol {
                    max_cal_viol = -d;
                }
            }
        }
    }

    // 4. Exact density mass and mean integration over (0, infinity)
    let x0 = x_grid[0];
    let x_end = x_grid[m - 1];
    let mut max_mass_err = 0.0_f64;
    let mut max_mean_err = 0.0_f64;
    for j in 0..n {
        let row = j * m;
        let mut mass_int = 0.0;
        let mut mean_int = 0.0;
        for i in 0..(m - 1) {
            let f0 = f_nodes[row + i];
            let f1 = f_nodes[row + i + 1];
            let hi = h[i];
            let xm = x_grid[i];
            let xp = x_grid[i + 1];
            mass_int += 0.5 * hi * (f0 + f1);
            mean_int += (hi / 6.0) * ((2.0 * xm + xp) * f0 + (xm + 2.0 * xp) * f1);
        }
        let s0_j = s0[j];
        let s_end_j = s_end[j];
        let mass_left = (1.0 + s0_j).max(0.0);
        let mean_left = (1.0 - c_nodes[row] + x0 * s0_j).max(0.0);
        let mass_right = (-s_end_j).max(0.0);
        let mean_right = (c_nodes[row + m - 1] - x_end * s_end_j).max(0.0);

        let tot_mass = mass_left + mass_int + mass_right;
        let tot_mean = mean_left + mean_int + mean_right;
        max_mass_err = max_mass_err.max((tot_mass - 1.0).abs());
        max_mean_err = max_mean_err.max((tot_mean - 1.0).abs());
    }

    // 5. American fixed-K calendar check across all common listed strikes
    let mut max_amer_cal_viol = 0.0_f64;
    let mut amer_worst: Option<AmericanCalendarWorst> = None;
    let is_spot_amer = surface.spec().is_american() && !surface.spec().is_futures();

    let s0_ref = surface.carry().s0;
    let tick_tol = chain.map_or(0.0, |ch| (0.75 * ch.tick).min(1e-4 * s0_ref));
    let eff_amer_tol = american_tol.max(2e-5 * s0_ref).max(tick_tol);

    if let Some(ch) = chain.filter(|_| is_spot_amer && n > 1) {
        let expiries = surface.expiries();
        let mut strikes_by_exp: Vec<BTreeSet<u64>> = vec![BTreeSet::new(); n];
        for e in &ch.expiries {
            if let Ok(j) = surface
                .times()
                .binary_search_by(|t| t.total_cmp(&e.maturity))
            {
                strikes_by_exp[j].extend(e.quotes.iter().map(|q| q.strike.to_bits()));
            }
        }
        for j in 0..(n - 1) {
            let common: Vec<f64> = strikes_by_exp[j]
                .intersection(&strikes_by_exp[j + 1])
                .map(|&b| f64::from_bits(b))
                .collect();
            if common.is_empty() {
                continue;
            }
            for &is_call in &[true, false] {
                let contracts: Vec<(f64, bool)> = common.iter().map(|&k| (k, is_call)).collect();
                let p_lo = surface.american_price_slice_batch(j, &contracts, 75);
                let p_hi = surface.american_price_slice_batch(j + 1, &contracts, 75);
                for i in 0..common.len() {
                    let mut lo_v = p_lo[i];
                    let mut hi_v = p_hi[i];
                    let mut inv = lo_v - hi_v;
                    // Re-check any candidate inversion above the noise floor that could set the
                    // reported maximum using even/odd averaged 200/201-step trees, eliminating
                    // O(1/N) binomial sawtooth discretization artifacts.
                    if inv > max_amer_cal_viol.max(0.1 * eff_amer_tol) {
                        let k = common[i];
                        lo_v = 0.5
                            * (surface.american_price_slice_scalar(j, k, is_call, 200)
                                + surface.american_price_slice_scalar(j, k, is_call, 201));
                        hi_v = 0.5
                            * (surface.american_price_slice_scalar(j + 1, k, is_call, 200)
                                + surface.american_price_slice_scalar(j + 1, k, is_call, 201));
                        inv = lo_v - hi_v;
                    }
                    if inv > max_amer_cal_viol {
                        max_amer_cal_viol = inv;
                        amer_worst = Some(AmericanCalendarWorst {
                            expiry_lo_index: j,
                            expiry_hi_index: j + 1,
                            expiry_lo: expiries[j].clone(),
                            expiry_hi: expiries[j + 1].clone(),
                            strike: common[i],
                            side: if is_call {
                                OptionSide::Call
                            } else {
                                OptionSide::Put
                            },
                            price_lo: lo_v,
                            price_hi: hi_v,
                            inversion: inv,
                        });
                    }
                }
            }
        }
    }

    let passed = all_finite
        && max_butterfly_viol <= tol
        && slope_ok
        && max_cal_viol <= tol
        && max_mass_err <= 1e-4
        && max_mean_err <= 1e-4
        && (!is_spot_amer || max_amer_cal_viol <= eff_amer_tol);

    AuditReport {
        passed,
        min_density,
        max_butterfly_violation: max_butterfly_viol,
        min_slope,
        max_slope,
        max_calendar_violation: max_cal_viol,
        max_american_calendar_violation: max_amer_cal_viol,
        max_mass_error: max_mass_err,
        max_mean_error: max_mean_err,
        american_worst: amer_worst,
    }
}
