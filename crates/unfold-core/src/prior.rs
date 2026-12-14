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

//! Fit a smile in units of the at-the-money standard deviation.
//! For expiry T, write k = ln(K/F), s = σ√T and z = k / √w₀(T).
//! The regression predicts s / √w₀(T) from the distance to the smile vertex.

mod reference;
mod regression;

use exn::bail;

use crate::black::implied_s_from_normalized_call;
use crate::chain::DeliveryGroup;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::market::CalibrationQuotes;
use crate::prices::EuropeanPrice;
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
    /// Penalty on shape differences between comparable consecutive expiries (default `12`).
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

    /// Level, slope, symmetric wings and asymmetry, in coefficient order.
    #[inline]
    fn basis(&self, z: f64, vertex: f64) -> [f64; 4] {
        let u = smooth_clamp(z - vertex, self.z_cut, self.clamp_power);
        let wing = (u * u + self.kappa * self.kappa).sqrt() - self.kappa;
        [1.0, u, wing, wing * (0.5 * u).tanh()]
    }
}

#[inline]
fn dot(basis: [f64; 4], coefficients: [f64; 4]) -> f64 {
    let [level, slope, wing, asymmetry] = coefficients;
    basis[0] * level + basis[1] * slope + basis[2] * wing + basis[3] * asymmetry
}

#[inline]
fn smooth_clamp(z: f64, z_cut: f64, p: f64) -> f64 {
    let u = z.abs() / z_cut;
    // Use the reciprocal form in the tails to avoid raising a large u to p.
    if u > 10.0 {
        z.signum() * z_cut / (1.0 + u.powf(-p)).powf(1.0 / p)
    } else {
        z / (1.0 + u.powf(p)).powf(1.0 / p)
    }
}

/// Reference variances, standardized vertices and fitted smile coefficients.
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
    fn iv_ratio(&self, j: usize, k: f64) -> f64 {
        let variance = self.reference_total_variances[j].max(1e-12);
        let z = k / variance.sqrt();
        let basis = self.config.basis(z, self.z_shift[j]);
        let ratio = dot(basis, self.coeffs[j]);

        // Softplus rounds the floor. Far above it the correction is negligible.
        let floor = self.config.min_iv_ratio;
        let excess = 12.0 * (ratio - floor);
        if excess > 35.0 {
            ratio
        } else {
            floor + excess.clamp(-40.0, 35.0).exp().ln_1p() / 12.0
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

pub(crate) fn fit_wing_prior(
    quotes: &CalibrationQuotes<'_>,
    cfg: &PriorConfig,
) -> Result<WingPrior> {
    let observations = observations_by_expiry(quotes)?;
    let n = observations.len();
    let mut prior = WingPrior {
        times: quotes.carry.times.clone(),
        reference_total_variances: vec![0.0; n],
        coeffs: vec![[0.0; 4]; n],
        z_shift: vec![0.0; n],
        config: cfg.clone(),
    };
    for group in quotes.chain.calendar.groups() {
        prior.fit_group(group, &observations);
    }
    Ok(prior)
}

impl WingPrior {
    /// Fit in delivery order, then scatter back to the chain's maturity order.
    fn fit_group(&mut self, group: &DeliveryGroup, observations: &[Vec<Observation>]) {
        let expiries = group.expiries();
        let times: Vec<_> = expiries.iter().map(|&j| self.times[j]).collect();
        let slices: Vec<_> = expiries
            .iter()
            .map(|&j| observations[j].as_slice())
            .collect();
        let variances = reference::variances(&times, &slices);
        let vertices = reference::vertices(&times, &slices, &variances);
        let coeffs = regression::fit(&times, &slices, &variances, &vertices, &self.config);

        for (i, &j) in expiries.iter().enumerate() {
            self.reference_total_variances[j] = variances[i];
            self.z_shift[j] = vertices[i];
            self.coeffs[j] = coeffs[i];
        }
    }
}

/// All three s values are implied standard deviations. Invert the price
/// midpoint separately because the Black price is nonlinear in s.
struct Observation {
    k: f64,
    s_bid: f64,
    s_mid: f64,
    s_ask: f64,
    relative_spread: f64,
    weight: f64,
}

fn observations_by_expiry(quotes: &CalibrationQuotes<'_>) -> Result<Vec<Vec<Observation>>> {
    let observations: Vec<Vec<_>> = quotes
        .chain
        .expiry_rows()
        .map(|rows| rows.filter_map(|i| observation(quotes, i)).collect())
        .collect();
    for group in quotes.chain.calendar.groups() {
        if group.expiries().iter().all(|&j| observations[j].is_empty()) {
            let message = "no valid quoted implied volatilities available to construct prior";
            if quotes.chain.spec.is_futures() {
                bail!(UnfoldError::insufficient_quotes(format!(
                    "{}: {message}",
                    group.display_name()
                )));
            }
            bail!(UnfoldError::insufficient_quotes(message));
        }
    }
    Ok(observations)
}

fn observation(quotes: &CalibrationQuotes<'_>, i: usize) -> Option<Observation> {
    let row = &quotes.chain.rows[i];
    let spread = row.raw_spread()?;
    let x = row.strike / quotes.carry.f[row.expiry];
    if quotes.outliers.rows.contains(&i) || row.kind.is_itm_beyond(x, 0.02) {
        return None;
    }
    let prices = spread.strip_exercise(quotes.premiums.at(i));
    let scale = quotes.carry.premium_scale(row.expiry);
    let implied_s = |price: EuropeanPrice| {
        implied_s_from_normalized_call(x, price.to_normalized_call(row.kind, scale, x).value())
    };

    let s_mid = implied_s(prices.midpoint());
    if !s_mid.is_finite() || s_mid <= 1e-6 {
        return None;
    }
    // At a price bound only the midpoint may have a usable inverse.
    let mut s_bid = implied_s(prices.bid);
    let mut s_ask = implied_s(prices.ask);
    if !s_bid.is_finite() {
        s_bid = (0.5 * s_mid).max(1e-5);
    }
    if !s_ask.is_finite() {
        s_ask = 1.5 * s_mid;
    }
    let relative_spread = ((s_ask - s_bid) / s_mid).max(0.01);
    Some(Observation {
        k: x.ln(),
        s_bid,
        s_mid,
        s_ask,
        relative_spread,
        weight: 1.0 / (relative_spread * relative_spread + 0.05 * 0.05),
    })
}
