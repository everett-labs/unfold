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

//! Pooled weighted least squares for the four coefficients of each expiry.
//! Fit midpoints once, then update targets and robust weights three times.

use super::Observation;
use super::PriorConfig;
use super::dot;
use crate::statistics::median;

const INITIAL: [f64; 4] = [1.0, 0.0, 0.15, 0.0];

pub(super) fn fit(
    times: &[f64],
    slices: &[&[Observation]],
    variances: &[f64],
    vertices: &[f64],
    cfg: &PriorConfig,
) -> Vec<[f64; 4]> {
    let design: Vec<_> = slices
        .iter()
        .enumerate()
        .map(|(j, quotes)| design_rows(quotes, variances[j].sqrt(), vertices[j], cfg))
        .collect();
    let penalties = NormalEquations::penalties(times, &design, cfg);
    let mut coefficients = vec![INITIAL; times.len()];
    for pass in 0..4 {
        let mut system = penalties.clone();
        for (j, rows) in design.iter().enumerate() {
            for row in rows {
                let (target, weight) = if pass == 0 {
                    (row.mid, row.weight)
                } else {
                    row.reweight(dot(row.basis, coefficients[j]))
                };
                system.add_observation(j, row.basis, target, weight);
            }
        }

        let solution = system.solve();
        for (coeff, fitted) in coefficients.iter_mut().zip(solution.chunks_exact(4)) {
            // Keep the symmetric term positive and dominant on both wings.
            let wing = fitted[2].max(0.02);
            let asymmetry = fitted[3].clamp(-0.85 * wing, 0.85 * wing);
            *coeff = [fitted[0], fitted[1], wing, asymmetry];
        }
    }
    coefficients
}

/// The bid, midpoint and ask are now IV ratios, in the same units as the model.
struct DesignRow {
    basis: [f64; 4],
    bid: f64,
    mid: f64,
    ask: f64,
    weight: f64,
}

fn design_rows(
    quotes: &[Observation],
    s_atm: f64,
    vertex: f64,
    cfg: &PriorConfig,
) -> Vec<DesignRow> {
    let mut weights: Vec<_> = quotes.iter().map(|q| q.weight).collect();
    let scale = median(&mut weights).max(1.0);
    quotes
        .iter()
        .map(|q| DesignRow {
            basis: cfg.basis(q.k / s_atm, vertex),
            bid: q.s_bid / s_atm,
            mid: q.s_mid / s_atm,
            ask: q.s_ask / s_atm,
            weight: q.weight / scale,
        })
        .collect()
}

impl DesignRow {
    /// Pull hard toward a breached bound and gently toward the midpoint
    /// inside the spread. A Huber weight caps the influence of large misses.
    fn reweight(&self, predicted: f64) -> (f64, f64) {
        let (target, strength) = if predicted > self.ask {
            (self.ask, 2.0)
        } else if predicted < self.bid {
            (self.bid, 2.0)
        } else {
            (self.mid, 0.15)
        };
        let residual = (predicted - target).abs();
        let huber = if residual > 0.08 {
            0.08 / residual
        } else {
            1.0
        };
        (target, self.weight * strength * huber)
    }
}

/// Dense row-major H and right-hand side g in H c = g.
/// Each expiry owns four consecutive entries of c.
#[derive(Clone)]
struct NormalEquations {
    h: Vec<f64>,
    g: Vec<f64>,
}

impl NormalEquations {
    fn penalties(times: &[f64], design: &[Vec<DesignRow>], cfg: &PriorConfig) -> Self {
        let n = 4 * times.len();
        let mut h = vec![0.0; n * n];
        let mut g = vec![0.0; n];

        // Anchor the level more strongly when an expiry has no observations.
        for (j, rows) in design.iter().enumerate() {
            let level = if rows.is_empty() { 5.0 } else { 0.05 };
            let ridge = [level, cfg.ridge_shape, cfg.ridge_shape, cfg.ridge_asym];
            for (p, weight) in ridge.into_iter().enumerate() {
                let i = 4 * j + p;
                h[i * n + i] += weight;
                g[i] += weight * INITIAL[p];
            }
        }

        // Penalize (c_right - c_left)² for the three shape coefficients.
        for (j, pair) in times.windows(2).enumerate() {
            let log_gap = (pair[1] / pair[0]).ln().abs().max(0.15);
            let weight = cfg.tenor_pool / log_gap;
            for p in 1..4 {
                let left = 4 * j + p;
                let right = left + 4;
                h[left * n + left] += weight;
                h[right * n + right] += weight;
                h[left * n + right] -= weight;
                h[right * n + left] -= weight;
            }
        }
        Self { h, g }
    }

    /// One weighted residual contributes w b bᵀ to H and w b y to g.
    fn add_observation(&mut self, expiry: usize, basis: [f64; 4], target: f64, weight: f64) {
        let n = self.g.len();
        let start = 4 * expiry;
        for (r, b) in basis.iter().enumerate() {
            let row = start + r;
            let weighted = weight * b;
            self.g[row] += weighted * target;
            for (c, value) in basis.iter().enumerate() {
                self.h[row * n + start + c] += weighted * value;
            }
        }
    }

    fn solve(self) -> Vec<f64> {
        // Factor H = L Lᵀ in place. Only the lower triangle is read.
        let Self { h: mut l, g: mut x } = self;
        let n = x.len();
        for i in 0..n {
            for j in 0..=i {
                let mut sum = l[i * n + j];
                for k in 0..j {
                    sum -= l[i * n + k] * l[j * n + k];
                }
                l[i * n + j] = if i == j {
                    sum.max(1e-14).sqrt()
                } else {
                    sum / l[j * n + j]
                };
            }
        }
        // Solve L y = g and then Lᵀ c = y, reusing the right-hand side.
        for i in 0..n {
            let mut sum = x[i];
            for k in 0..i {
                sum -= l[i * n + k] * x[k];
            }
            x[i] = sum / l[i * n + i];
        }
        for i in (0..n).rev() {
            let mut sum = x[i];
            for k in (i + 1)..n {
                sum -= l[k * n + i] * x[k];
            }
            x[i] = sum / l[i * n + i];
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::DesignRow;

    #[test]
    fn reweighting_changes_target_only_outside_the_spread() {
        let row = DesignRow {
            basis: [1.0, 0.0, 0.0, 0.0],
            bid: 0.95,
            mid: 1.0,
            ask: 1.05,
            weight: 2.0,
        };
        assert_eq!(row.reweight(1.05), (1.0, 0.3));
        assert_eq!(row.reweight(0.94), (0.95, 4.0));
        let (target, weight) = row.reweight(1.21);
        assert_eq!(target, 1.05);
        assert_abs_diff_eq!(weight, 2.0, epsilon = 1e-12);
    }
}
