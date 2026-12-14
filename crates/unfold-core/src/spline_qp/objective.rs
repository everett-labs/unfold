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

//! Least-squares terms for the joint call and density fit.
//!
//! Write x = K/F, k = ln x and f = d²c/dx². We smooth the IV adjustment
//! u ≈ (c - c_prior) / vega in k, but smooth f - f_prior in x. Interchanging
//! these grids would give the wrong widths in the wings.

use clarabel::algebra::CscMatrix;

use super::SplineConfig;
use super::SplineGrid;
use super::SplineQuote;
use super::TailParameters;
use super::quote_slacks;
use super::surface::AnchorTarget;
use crate::black::normalized_call_from_w;
use crate::black::normalized_vega_sigma;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::prior::WingPrior;
use crate::sparse::CooBuilder;

#[derive(Clone, Copy)]
struct Node {
    call: f64,
    density: f64,
    vega: f64,
}

struct PriorSlice {
    maturity: f64,
    variance: f64,
    nodes: Vec<Node>,
}

pub(super) struct SampledPrior {
    slices: Vec<PriorSlice>,
    dk: Vec<f64>,
}

impl SampledPrior {
    pub(super) fn new(
        grid: SplineGrid<'_>,
        times: &[f64],
        prior: &WingPrior,
        vega_floor_ratio: f64,
    ) -> Self {
        let k: Vec<_> = grid.x.iter().map(|x| x.ln()).collect();
        let dk = k.windows(2).map(|pair| pair[1] - pair[0]).collect();
        let mut slices = Vec::with_capacity(times.len());
        for (j, &maturity) in times.iter().enumerate() {
            let variance = prior.reference_total_variances[j];
            let atm_vega = normalized_vega_sigma(1.0, variance, maturity).max(1e-6);
            let floor = vega_floor_ratio * atm_vega;
            let mut nodes = Vec::with_capacity(k.len());
            for (&x, &log_x) in grid.x.iter().zip(&k) {
                let w = prior.total_variance(j, log_x);
                nodes.push(Node {
                    call: normalized_call_from_w(x, w),
                    vega: normalized_vega_sigma(x, w, maturity).max(floor),
                    density: 0.0,
                });
            }

            // Estimate c'' by differencing adjacent secant slopes. At each
            // endpoint extend the nearest interior density.
            let last = nodes.len() - 1;
            let mut slope = (nodes[1].call - nodes[0].call) / grid.h[0];
            for i in 1..last {
                let next = (nodes[i + 1].call - nodes[i].call) / grid.h[i];
                let width = 0.5 * (grid.h[i - 1] + grid.h[i]);
                nodes[i].density = ((next - slope) / width).max(0.0);
                slope = next;
            }
            nodes[0].density = nodes[1].density;
            nodes[last].density = nodes[last - 1].density;
            slices.push(PriorSlice {
                maturity,
                variance,
                nodes,
            });
        }
        Self { slices, dk }
    }

    /// Match the widest prior's endpoint slopes to p(x) ∝ x^α and c(x) ∝ exp(-λx).
    pub(super) fn tails(&self, grid: SplineGrid<'_>, cfg: &SplineConfig) -> Result<TailParameters> {
        let nodes = &self
            .slices
            .iter()
            .max_by(|a, b| a.variance.total_cmp(&b.variance))
            .ok_or_else(|| UnfoldError::insufficient_quotes("no prior slices for spline tails"))?
            .nodes;
        let x0 = grid.x[0];
        let last = nodes.len() - 1;
        let alpha = cfg.left_tail_alpha.unwrap_or_else(|| {
            let put = (nodes[0].call - (1.0 - x0)).max(1e-12);
            let call_slope = (nodes[1].call - nodes[0].call) / grid.h[0];
            let put_slope = (1.0 + call_slope).max(1e-12);
            (x0 * put_slope / put).clamp(2.0, 35.0)
        });
        let lambda = cfg.right_tail_lambda.unwrap_or_else(|| {
            let call = nodes[last].call.max(1e-12);
            let slope = (nodes[last].call - nodes[last - 1].call) / grid.h[last - 1];
            (-slope / call).clamp(2.0, 35.0)
        });
        Ok(TailParameters { alpha, lambda })
    }
}

/// Coefficients of the second difference on a nonuniform grid, including the
/// square root of the penalty weight.
fn curvature(left: f64, right: f64, scale: f64) -> [f64; 3] {
    let width = 0.5 * (left + right);
    [
        scale / (left * width),
        -scale * (1.0 / left + 1.0 / right) / width,
        scale / (right * width),
    ]
}

/// Clarabel minimizes ½ zᵀPz + qᵀz. Only store the upper triangle of P.
pub(super) struct Objective<'a> {
    grid: SplineGrid<'a>,
    penalties: &'a [SplineConfig],
    p: CooBuilder,
    q: Vec<f64>,
}

impl<'a> Objective<'a> {
    pub(super) fn build(
        grid: SplineGrid<'a>,
        prior: &SampledPrior,
        quotes: &[SplineQuote],
        n_slacks: usize,
        penalties: &'a [SplineConfig],
        targets: &[Option<AnchorTarget<'_>>],
        tails: TailParameters,
    ) -> (CscMatrix<f64>, Vec<f64>) {
        let n_vars = grid.first_slack() + n_slacks;
        let capacity = 20 * grid.n_expiries * grid.x.len() + 12 * quotes.len();
        let mut loss = Self {
            grid,
            penalties,
            p: CooBuilder::with_capacity(n_vars, n_vars, capacity),
            q: vec![0.0; n_vars],
        };
        loss.quote_errors(quotes);
        loss.call_targets(prior, targets);
        loss.iv_by_strike(prior);
        loss.iv_by_expiry(prior);
        loss.density_smoothness(prior);
        loss.density_targets(prior);
        loss.tail_joins(prior, tails);
        (loss.p.into_csc(), loss.q)
    }

    /// (Σ aᵢ zᵢ - target)², omitting the constant term.
    fn residual(&mut self, terms: &[(usize, f64)], target: f64) {
        self.p.add_quad(terms, 1.0);
        for &(col, a) in terms {
            self.q[col] += -2.0 * a * target;
        }
    }

    fn weighted_target(&mut self, col: usize, weight: f64, target: f64) {
        self.p.push(col, col, 2.0 * weight);
        self.q[col] += -2.0 * weight * target;
    }

    fn quote_errors(&mut self, quotes: &[SplineQuote]) {
        for (col, bound) in quote_slacks(self.grid.first_slack(), quotes) {
            let quote = bound.quote;
            let cfg = &self.penalties[quote.expiry];
            self.p.push(
                col,
                col,
                cfg.quote_l2 * quote.weight / (quote.scale * quote.scale),
            );
            self.q[col] += cfg.quote_l1 * quote.weight / quote.scale;
        }
        for quote in quotes {
            let cfg = &self.penalties[quote.expiry];
            if cfg.quote_mid_l2 == 0.0 {
                continue;
            }
            let Some(midpoint) = quote.midpoint else {
                continue;
            };
            let scale = (0.5 * cfg.quote_mid_l2 * quote.weight).sqrt() / quote.scale;
            let terms = self
                .grid
                .call_terms(quote.expiry, quote.basis)
                .map(|(col, w)| (col, scale * w));
            self.p.add_quad(&terms, 1.0);
            let linear = -2.0 * scale * midpoint.value();
            for (col, coefficient) in terms {
                self.q[col] += coefficient * linear;
            }
        }
    }

    fn call_targets(&mut self, prior: &SampledPrior, targets: &[Option<AnchorTarget<'_>>]) {
        let grid = self.grid;
        let grid_weight = 1.0 / grid.x.len() as f64;
        for (j, slice) in prior.slices.iter().enumerate() {
            let cfg = &self.penalties[j];
            for (i, node) in slice.nodes.iter().enumerate() {
                let col = grid.call(j, i);
                let inv_vega = 1.0 / node.vega;
                let weight = |w: f64| w * grid_weight * inv_vega * inv_vega;
                self.weighted_target(col, weight(cfg.prior_weight), node.call);
                if let Some(target) = targets[j] {
                    self.weighted_target(col, weight(cfg.anchor_weight), target.call(grid.x[i]));
                }
            }
        }
    }

    fn iv_by_strike(&mut self, prior: &SampledPrior) {
        let grid = self.grid;
        // Keep first and second differences in separate passes here and for density.
        // Changing triplet order can change rounding when duplicate entries are summed.
        let penalties = self.penalties;
        let active = prior
            .slices
            .iter()
            .enumerate()
            .filter(|(j, _)| penalties[*j].iv_smooth > 0.0);
        // The first difference also penalizes a linear drift into unquoted wings.
        for (j, slice) in active.clone() {
            let weight = penalties[j].iv_smooth;
            for (i, &dk) in prior.dk.iter().enumerate() {
                let scale = (0.12 * weight * 1e-2 / dk).sqrt();
                let left = slice.nodes[i];
                let right = slice.nodes[i + 1];
                let a = -scale / left.vega;
                let b = scale / right.vega;
                self.residual(
                    &[(grid.call(j, i), a), (grid.call(j, i + 1), b)],
                    a * left.call + b * right.call,
                );
            }
        }
        for (j, slice) in active {
            let weight = penalties[j].iv_smooth;
            for (i, gaps) in prior.dk.windows(2).enumerate() {
                let width = 0.5 * (gaps[0] + gaps[1]);
                let scale = (weight * width * 1e-2).sqrt();
                let [a, b, c] = curvature(gaps[0], gaps[1], scale);
                let nodes = &slice.nodes[i..];
                let a = a / nodes[0].vega;
                let b = b / nodes[1].vega;
                let c = c / nodes[2].vega;
                let target = a * nodes[0].call + b * nodes[1].call + c * nodes[2].call;
                self.residual(
                    &[
                        (grid.call(j, i), a),
                        (grid.call(j, i + 1), b),
                        (grid.call(j, i + 2), c),
                    ],
                    target,
                );
            }
        }
    }

    fn iv_by_expiry(&mut self, prior: &SampledPrior) {
        let grid = self.grid;
        let grid_weight = 1.0 / grid.x.len() as f64;
        for &(j, k) in grid.calendar_pairs {
            let weight = self.penalties[j].tenor_smooth;
            if weight == 0.0 {
                continue;
            }
            let (left, right) = (&prior.slices[j], &prior.slices[k]);
            let dlog_t = (right.maturity / left.maturity).ln().abs().max(0.15);
            let scale = (weight * grid_weight / dlog_t).sqrt();
            for (i, (near, far)) in left.nodes.iter().zip(&right.nodes).enumerate() {
                let a = -scale / near.vega;
                let b = scale / far.vega;
                self.residual(
                    &[(grid.call(j, i), a), (grid.call(k, i), b)],
                    a * near.call + b * far.call,
                );
            }
        }
    }

    // θ = reference total variance. The powers of θ compensate for the
    // change in density scale as the distribution widens with maturity.
    fn density_smoothness(&mut self, prior: &SampledPrior) {
        let grid = self.grid;
        for (j, slice) in prior.slices.iter().enumerate() {
            let cfg = &self.penalties[j];
            if cfg.density_smooth > 0.0 {
                let theta_3_2 = slice.variance.max(1e-8).powf(1.5);
                for (i, &dx) in grid.h.iter().enumerate() {
                    let scale = (cfg.density_smooth * theta_3_2 / dx).sqrt();
                    let change = slice.nodes[i + 1].density - slice.nodes[i].density;
                    self.residual(
                        &[
                            (grid.density(j, i), -scale),
                            (grid.density(j, i + 1), scale),
                        ],
                        scale * change,
                    );
                }
            }
        }
        for (j, slice) in prior.slices.iter().enumerate() {
            let cfg = &self.penalties[j];
            if cfg.density_curv > 0.0 {
                let theta_5_2 = slice.variance.max(1e-8).powf(2.5);
                for (i, gaps) in grid.h.windows(2).enumerate() {
                    let width = 0.5 * (gaps[0] + gaps[1]);
                    let scale = (cfg.density_curv * theta_5_2 * width).sqrt();
                    let [a, b, c] = curvature(gaps[0], gaps[1], scale);
                    let nodes = &slice.nodes[i..];
                    let target = a * nodes[0].density + b * nodes[1].density + c * nodes[2].density;
                    self.residual(
                        &[
                            (grid.density(j, i), a),
                            (grid.density(j, i + 1), b),
                            (grid.density(j, i + 2), c),
                        ],
                        target,
                    );
                }
            }
        }
    }

    fn density_targets(&mut self, prior: &SampledPrior) {
        let grid = self.grid;
        let last = grid.x.len() - 1;
        for (j, slice) in prior.slices.iter().enumerate() {
            let theta_3_2 = slice.variance.max(1e-8).powf(1.5);
            for (i, node) in slice.nodes.iter().enumerate() {
                let width = if i == 0 {
                    0.5 * grid.h[0]
                } else if i == last {
                    0.5 * grid.h[last - 1]
                } else {
                    0.5 * (grid.h[i - 1] + grid.h[i])
                };
                self.weighted_target(grid.density(j, i), 4.0 * theta_3_2 * width, node.density);
            }
        }
        for j in 0..grid.n_expiries {
            for i in 0..grid.x.len() {
                let col = grid.density(j, i);
                self.p.push(col, col, 2e-8);
            }
        }
    }

    // The constraints match tail values and slopes. Here we penalize jumps in
    // density, using p'' = α(α-1) p/x² on the left and c'' = λ² c on the right.
    fn tail_joins(&mut self, prior: &SampledPrior, tails: TailParameters) {
        let grid = self.grid;
        let x0 = grid.x[0];
        let last = grid.x.len() - 1;
        let left = tails.alpha * (tails.alpha - 1.0) / (x0 * x0);
        let right = tails.lambda * tails.lambda;
        for (j, slice) in prior.slices.iter().enumerate() {
            let theta_3_2 = slice.variance.max(1e-8).powf(1.5);
            let scale = (60.0 * theta_3_2).sqrt();
            self.residual(
                &[
                    (grid.density(j, 0), scale),
                    (grid.call(j, 0), -scale * left),
                ],
                -scale * left * (1.0 - x0),
            );
            self.p.add_quad(
                &[
                    (grid.density(j, last), scale),
                    (grid.call(j, last), -scale * right),
                ],
                1.0,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::curvature;

    #[test]
    fn second_difference_recovers_curvature_on_unequal_intervals() {
        // f(x) = 2 + 3x + 5x² has f'' = 10 everywhere.
        let x = [0.75, 1.0, 1.5];
        let [a, b, c] = curvature(x[1] - x[0], x[2] - x[1], 1.0);
        let [left, mid, right] = x.map(|x| 2.0 + 3.0 * x + 5.0 * x * x);
        assert_abs_diff_eq!(a * left + b * mid + c * right, 10.0, epsilon = 1e-12);
    }
}
