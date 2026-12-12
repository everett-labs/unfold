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

//! Fast, well-identified Stage-1 dimensionless z-space IV-Wing prior with smile-vertex shift.

use exn::bail;

use crate::black::implied_s_from_normalized_call;
use crate::black::interp_clamped;
use crate::carry::CarryCurve;
use crate::carry::detect_otm_static_outliers;
use crate::chain::PreparedChain;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::pchip::Pchip;
use crate::validation::non_negative;
use crate::validation::positive;

/// Controls the smile used by the spline fit and [smoothed IV](crate::Expiry::iv_smoothed).
///
/// Each expiry has a reference IV estimated near the forward. The smile models
/// IV as a multiple of that reference. It measures log-moneyness `ln(K/F)` in
/// units of `reference IV × sqrt(T)` and centers it on the estimated smile vertex.
/// All parameters must be finite and non-negative.
#[derive(Debug, Clone)]
pub struct PriorConfig {
    /// Positive soft limit on standardized distance from the vertex (default `8`).
    pub z_cut: f64,
    /// Positive exponent controlling how sharply the distance approaches [its limit](Self::z_cut)
    /// (default `4`). Larger values give a sharper transition.
    pub clamp_power: f64,
    /// Width of the rounded vertex in standardized units (default `0.85`).
    /// Zero gives the symmetric wing term a sharp corner.
    pub kappa: f64,
    /// Penalty on differences in shape coefficients between adjacent expiries (default `12`).
    /// Zero disables pooling of these coefficients.
    pub tenor_pool: f64,
    /// Penalty pulling the slope coefficient toward zero and the symmetric wing coefficient
    /// toward `0.15` (default weight `0.05`).
    pub ridge_shape: f64,
    /// Penalty pulling the wing asymmetry coefficient toward zero (default `0.15`).
    pub ridge_asym: f64,
    /// Smooth floor on prior IV as a fraction of reference IV (default `0.35`).
    pub min_iv_ratio: f64,
}

impl Default for PriorConfig {
    fn default() -> Self {
        Self {
            z_cut: 8.0,
            clamp_power: 4.0,
            kappa: 0.85,
            tenor_pool: 12.0,
            ridge_shape: 0.05,
            ridge_asym: 0.15,
            min_iv_ratio: 0.35,
        }
    }
}

impl PriorConfig {
    /// Check the clamp parameters, wing shape, pooling and regularization weights.
    pub fn validate(&self) -> Result<()> {
        positive("prior.z_cut", self.z_cut)?;
        positive("prior.clamp_power", self.clamp_power)?;
        non_negative("prior.kappa", self.kappa)?;
        non_negative("prior.tenor_pool", self.tenor_pool)?;
        non_negative("prior.ridge_shape", self.ridge_shape)?;
        non_negative("prior.ridge_asym", self.ridge_asym)?;
        non_negative("prior.min_iv_ratio", self.min_iv_ratio)
    }
}

#[inline]
fn smooth_clamp(z: f64, z_cut: f64, p: f64) -> f64 {
    let u = z.abs() / z_cut;
    if u > 10.0 {
        z.signum() * z_cut / (1.0 + u.powf(-p)).powf(1.0 / p)
    } else {
        z / (1.0 + u.powf(p)).powf(1.0 / p)
    }
}

/// Fitted Stage-1 dimensionless wing prior across all expiries.
#[derive(Debug, Clone)]
pub(crate) struct WingPrior {
    times: Vec<f64>,
    /// Variance scale for each smile before fitting its shape in log-moneyness.
    pub(crate) reference_total_variances: Vec<f64>,
    coeffs: Vec<[f64; 4]>,
    pub(crate) z_shift: Vec<f64>,
    config: PriorConfig,
}

impl WingPrior {
    #[inline]
    fn basis(&self, z: f64, z0: f64) -> [f64; 4] {
        let zt = smooth_clamp(z - z0, self.config.z_cut, self.config.clamp_power);
        let kap = self.config.kappa;
        let hyp = (zt * zt + kap * kap).sqrt() - kap;
        let asym = hyp * (0.5 * zt).tanh();
        [1.0, zt, hyp, asym]
    }

    #[inline]
    fn iv_ratio(&self, j: usize, k: f64) -> f64 {
        let variance = self.reference_total_variances[j].max(1e-12);
        let z = k / variance.sqrt();
        let b = self.basis(z, self.z_shift[j]);
        let c = self.coeffs[j];
        let raw_ratio = b[0] * c[0] + b[1] * c[1] + b[2] * c[2] + b[3] * c[3];
        let fl = self.config.min_iv_ratio;
        let diff = 12.0 * (raw_ratio - fl);
        if diff > 35.0 {
            raw_ratio
        } else {
            fl + (diff.clamp(-40.0, 35.0).exp()).ln_1p() / 12.0
        }
    }

    #[inline]
    pub(crate) fn total_variance(&self, j: usize, k: f64) -> f64 {
        let r = self.iv_ratio(j, k);
        self.reference_total_variances[j] * r * r
    }

    #[inline]
    pub(crate) fn iv(&self, j: usize, k: f64) -> f64 {
        (self.reference_total_variances[j] / self.times[j]).sqrt() * self.iv_ratio(j, k)
    }
}

/// Pool-Adjacent-Violators (PAVA) enforcing non-decreasing sequence.
fn isotonic_increasing(y: &[f64], w: &[f64]) -> Vec<f64> {
    let mut blocks: Vec<(f64, f64, usize)> = Vec::with_capacity(y.len());
    for (&yi, &wi) in y.iter().zip(w.iter()) {
        blocks.push((yi * wi, wi, 1));
        while blocks.len() >= 2 {
            let l = blocks.len();
            let avg_prev = blocks[l - 2].0 / blocks[l - 2].1;
            let avg_cur = blocks[l - 1].0 / blocks[l - 1].1;
            if avg_prev > avg_cur {
                // SAFETY: the loop requires two blocks, so popping one leaves its predecessor.
                let b2 = blocks.pop().expect("current block exists");
                let b1 = blocks.last_mut().expect("previous block exists");
                b1.0 += b2.0;
                b1.1 += b2.1;
                b1.2 += b2.2;
            } else {
                break;
            }
        }
    }
    let mut out = Vec::with_capacity(y.len());
    for (swy, sw, cnt) in blocks {
        let v = swy / sw;
        for _ in 0..cnt {
            out.push(v);
        }
    }
    out
}

/// Dense Cholesky SPD linear solver `H x = g` (row-major `n x n` SPD matrix).
fn solve_spd_cholesky(h: &[f64], g: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = h[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + j] = sum.max(1e-14).sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    // Forward substitution: L y = g
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut sum = g[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    // Back substitution: L^T x = y
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    x
}

fn median_vec(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Fit pooled 4-parameter dimensionless IV-Wing prior purely from bid/ask quotes.
pub(crate) fn fit_wing_prior(
    chain: &PreparedChain,
    carry: &CarryCurve,
    premiums: Option<&[f64]>,
    cfg: &PriorConfig,
) -> Result<WingPrior> {
    let n = carry.expiries.len();
    let is_inverse = chain.spec.is_inverse();

    // Exclude model-free static OTM arbitrage outliers (fat-finger / stale inverted quotes)
    let (static_outliers, _, _) = detect_otm_static_outliers(chain, carry);

    // Per-expiry observations: (k_log, s_lo, s_mid, s_hi, rel_spread, wt)
    type PriorObs = (f64, f64, f64, f64, f64, f64);
    let mut by_exp: Vec<Vec<PriorObs>> = vec![Vec::new(); n];
    let mut total_obs = 0usize;

    for (i, row) in chain.rows.iter().enumerate() {
        let Some((bid, ask)) = row.bid_ask() else {
            continue;
        };
        if static_outliers.contains(&i) {
            continue;
        }
        let j = row.expiry;
        let x = row.k / carry.f[j];
        if row.is_call && x < 0.98 {
            continue;
        }
        if !row.is_call && x > 1.02 {
            continue;
        }
        let aj = if is_inverse { 1.0 } else { carry.a[j] };
        let eep = premiums.map_or(0.0, |v| v[i]);
        let bid_e = (bid - eep).max(0.0);
        let ask_e = (ask - eep).max(bid_e);
        let mid_e = 0.5 * (bid_e + ask_e);

        let (cb, cm, ca) = if row.is_call {
            (bid_e / aj, mid_e / aj, ask_e / aj)
        } else {
            let shift = 1.0 - x;
            (bid_e / aj + shift, mid_e / aj + shift, ask_e / aj + shift)
        };

        let s_mid = implied_s_from_normalized_call(x, cm);
        if !(s_mid.is_finite() && s_mid > 1e-6) {
            continue;
        }
        let s_lo_raw = implied_s_from_normalized_call(x, cb);
        let s_hi_raw = implied_s_from_normalized_call(x, ca);
        let s_lo = if s_lo_raw.is_finite() {
            s_lo_raw
        } else {
            (0.5 * s_mid).max(1e-5)
        };
        let s_hi = if s_hi_raw.is_finite() {
            s_hi_raw
        } else {
            1.5 * s_mid
        };
        let rel_sp = ((s_hi - s_lo) / s_mid.max(1e-6)).max(0.01);
        let wt = 1.0 / (rel_sp * rel_sp + 0.05 * 0.05);
        by_exp[j].push((x.ln(), s_lo, s_mid, s_hi, rel_sp, wt));
        total_obs += 1;
    }

    if total_obs == 0 {
        bail!(UnfoldError::insufficient_quotes(
            "no valid quoted implied volatilities available to construct prior",
        ));
    }

    // Step 1: Estimate ATM total variance per expiry
    let mut raw_variances = vec![f64::NAN; n];
    let mut variance_weights = vec![0.0_f64; n];

    for j in 0..n {
        let obs = &by_exp[j];
        if obs.is_empty() {
            continue;
        }
        let k_scale = (median_vec(obs.iter().map(|o| o.2).collect()) * 1.2).max(0.04);
        let mut sw = 0.0;
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sxx = 0.0;
        let mut sxy = 0.0;
        let mut n_pos = 0usize;
        for &(k, _, sm, _, _, wt) in obs {
            let w_val = sm * sm;
            let kern = (-0.5 * (k / k_scale).powi(2)).exp() * wt;
            if kern > 1e-12 {
                n_pos += 1;
            }
            sw += kern;
            sx += kern * k;
            sy += kern * w_val;
            sxx += kern * k * k;
            sxy += kern * k * w_val;
        }
        if n_pos >= 2 {
            let det = sw * sxx - sx * sx;
            if det > 1e-18 {
                let est = (sxx * sy - sx * sxy) / det;
                if est > 0.0 {
                    raw_variances[j] = est;
                    variance_weights[j] = sw;
                }
            }
        }
        if !raw_variances[j].is_finite() {
            // SAFETY: empty observation sets were skipped at the start of this iteration.
            let nearest = obs
                .iter()
                .min_by(|a, b| a.0.abs().total_cmp(&b.0.abs()))
                .expect("this expiry has observations");
            raw_variances[j] = nearest.2 * nearest.2;
            variance_weights[j] = 1.0;
        }
    }

    let valid_idx: Vec<usize> = (0..n).filter(|&j| raw_variances[j].is_finite()).collect();
    let reference_total_variances: Vec<f64> = if valid_idx.len() == 1 {
        let j0 = valid_idx[0];
        let iv0 = (raw_variances[j0] / carry.times[j0]).sqrt();
        carry.times.iter().map(|&t| iv0 * iv0 * t).collect()
    } else {
        let obs_t: Vec<f64> = valid_idx.iter().map(|&i| carry.times[i]).collect();
        let obs_y: Vec<f64> = valid_idx.iter().map(|&i| raw_variances[i]).collect();
        let obs_w: Vec<f64> = valid_idx
            .iter()
            .map(|&i| variance_weights[i].max(1.0))
            .collect();
        let mut obs_th = isotonic_increasing(&obs_y, &obs_w);
        for i in 1..obs_th.len() {
            if obs_th[i] <= obs_th[i - 1] {
                obs_th[i] = obs_th[i - 1] * (1.0 + 1e-4);
            }
        }
        let mut tx = Vec::with_capacity(obs_t.len() + 1);
        let mut ty = Vec::with_capacity(obs_th.len() + 1);
        tx.push(0.0);
        ty.push(0.0);
        tx.extend_from_slice(&obs_t);
        ty.extend_from_slice(&obs_th);
        let pchip = Pchip::new(tx, ty);
        let mut th: Vec<f64> = carry
            .times
            .iter()
            .map(|&t| pchip.eval(t).max(1e-8 * t))
            .collect();
        for j in 1..n {
            if th[j] <= th[j - 1] {
                th[j] = th[j - 1] * (1.0 + 1e-4);
            }
        }
        th
    };

    // Step 1b: Estimate horizontal smile-vertex shift z_shift[j] (4-pass smoothed across tenors)
    let mut z_shift_raw = vec![f64::NAN; n];
    for j in 0..n {
        let obs = &by_exp[j];
        if obs.len() >= 5 {
            let s_atm = reference_total_variances[j].sqrt();
            let mut liq: Vec<(f64, f64)> = obs
                .iter()
                .filter_map(|&(k, _, sm, _, rsp, _)| {
                    let z = k / s_atm;
                    if rsp < 0.25 && z.abs() <= 2.5 {
                        Some((z, sm / s_atm))
                    } else {
                        None
                    }
                })
                .collect();
            if liq.len() >= 4 {
                liq.sort_by(|a, b| a.1.total_cmp(&b.1));
                let k_top = liq.len().min(3);
                let mean_z = liq[..k_top].iter().map(|p| p.0).sum::<f64>() / k_top as f64;
                z_shift_raw[j] = mean_z.clamp(-1.0, 1.8);
            }
        }
    }

    let valid_z: Vec<usize> = (0..n).filter(|&j| z_shift_raw[j].is_finite()).collect();
    let mut z_shift = if valid_z.is_empty() {
        vec![0.0; n]
    } else if valid_z.len() == 1 {
        vec![z_shift_raw[valid_z[0]]; n]
    } else {
        let lt_v: Vec<f64> = valid_z.iter().map(|&i| carry.times[i].ln()).collect();
        let zv: Vec<f64> = valid_z.iter().map(|&i| z_shift_raw[i]).collect();
        let mut zs: Vec<f64> = carry
            .times
            .iter()
            .map(|&t| interp_clamped(t.ln(), &lt_v, &zv))
            .collect();
        for _ in 0..4 {
            let prev = zs.clone();
            for j in 1..n.saturating_sub(1) {
                zs[j] = 0.25 * prev[j - 1] + 0.50 * prev[j] + 0.25 * prev[j + 1];
            }
        }
        zs
    };
    let _ = &mut z_shift;

    // Step 2: Fit pooled 4-param linear model in IV ratio y = s / sqrt(reference variance)
    let eval_basis = |z: f64, z0: f64| -> [f64; 4] {
        let zt = smooth_clamp(z - z0, cfg.z_cut, cfg.clamp_power);
        let kap = cfg.kappa;
        let hyp = (zt * zt + kap * kap).sqrt() - kap;
        let asym = hyp * (0.5 * zt).tanh();
        [1.0, zt, hyp, asym]
    };

    // Per-expiry design rows: (basis[4], y_mid, y_lo, y_hi, base_w)
    type DesignRow = ([f64; 4], f64, f64, f64, f64);
    let mut design: Vec<Vec<DesignRow>> = vec![Vec::new(); n];
    for j in 0..n {
        let obs = &by_exp[j];
        if obs.is_empty() {
            continue;
        }
        let s_atm = reference_total_variances[j].sqrt();
        let w_med = median_vec(obs.iter().map(|o| o.5).collect()).max(1.0);
        for &(k, slo, smid, shi, _, wt) in obs {
            let b = eval_basis(k / s_atm, z_shift[j]);
            design[j].push((b, smid / s_atm, slo / s_atm, shi / s_atm, wt / w_med));
        }
    }

    let dim = 4 * n;
    let mut h_reg = vec![0.0_f64; dim * dim];
    let mut g_reg = vec![0.0_f64; dim];

    for (j, rows) in design.iter().enumerate() {
        let off = 4 * j;
        let w_c0 = if rows.is_empty() { 5.0 } else { 0.05 };
        h_reg[(off) * dim + off] += w_c0;
        g_reg[off] += w_c0;
        h_reg[(off + 1) * dim + (off + 1)] += cfg.ridge_shape;
        h_reg[(off + 2) * dim + (off + 2)] += cfg.ridge_shape;
        g_reg[off + 2] += cfg.ridge_shape * 0.15;
        h_reg[(off + 3) * dim + (off + 3)] += cfg.ridge_asym;
    }

    for j in 0..n.saturating_sub(1) {
        let dlogt = (carry.times[j + 1] / carry.times[j]).ln().abs().max(0.15);
        let w_pool = cfg.tenor_pool / dlogt;
        let o1 = 4 * j;
        let o2 = 4 * (j + 1);
        for p in 1..=3 {
            h_reg[(o1 + p) * dim + (o1 + p)] += w_pool;
            h_reg[(o2 + p) * dim + (o2 + p)] += w_pool;
            h_reg[(o1 + p) * dim + (o2 + p)] -= w_pool;
            h_reg[(o2 + p) * dim + (o1 + p)] -= w_pool;
        }
    }

    let mut coeffs: Vec<[f64; 4]> = vec![[1.0, 0.0, 0.15, 0.0]; n];
    for it in 0..4 {
        let mut h = h_reg.clone();
        let mut g = g_reg.clone();
        for j in 0..n {
            if design[j].is_empty() {
                continue;
            }
            let off = 4 * j;
            let cj = coeffs[j];
            for &(b, y, ylo, yhi, base_w) in &design[j] {
                let (eff_w, target) = if it == 0 {
                    (base_w, y)
                } else {
                    let pred = b[0] * cj[0] + b[1] * cj[1] + b[2] * cj[2] + b[3] * cj[3];
                    let out_hi = pred > yhi;
                    let out_lo = pred < ylo;
                    let tgt = if out_hi {
                        yhi
                    } else if out_lo {
                        ylo
                    } else {
                        y
                    };
                    let resid = (pred - tgt).abs();
                    let huber = if resid > 0.08 {
                        0.08 / resid.max(1e-8)
                    } else {
                        1.0
                    };
                    let in_tube = if out_hi || out_lo { 2.0 } else { 0.15 };
                    (base_w * in_tube * huber, tgt)
                };
                for r in 0..4 {
                    let wbr = eff_w * b[r];
                    g[off + r] += wbr * target;
                    for c in 0..4 {
                        h[(off + r) * dim + (off + c)] += wbr * b[c];
                    }
                }
            }
        }
        let sol = solve_spd_cholesky(&h, &g, dim);
        for j in 0..n {
            let c2 = sol[4 * j + 2].max(0.02);
            let c3 = sol[4 * j + 3].clamp(-0.85 * c2, 0.85 * c2);
            coeffs[j] = [sol[4 * j], sol[4 * j + 1], c2, c3];
        }
    }

    Ok(WingPrior {
        times: carry.times.clone(),
        reference_total_variances,
        coeffs,
        z_shift,
        config: cfg.clone(),
    })
}
