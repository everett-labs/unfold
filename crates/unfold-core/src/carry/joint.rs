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

//! Fit all linear expiries jointly. Prices, strikes and cumulative dividend
//! present values are divided by one common price scale. Discounts are unitless.
//! A = D F is the prepaid forward and H is cumulative dividend PV.

use clarabel::algebra::CscMatrix;

use super::CarryConfig;
use super::futures_discount_prior;
use super::parity::ParityData;
use super::solver::Constraints;
use super::solver::Program;
use crate::chain::ContractSpec;
use crate::chain::PreparedChain;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::sparse::CooBuilder;

/// Fitted quantities in contract units, before deriving forwards and yields.
pub(super) struct Estimates {
    pub prepaid: Vec<f64>,
    pub spot: f64,
    pub discounts: Vec<f64>,
    pub dividend_steps: Vec<f64>,
}

pub(super) fn fit(
    data: &ParityData,
    times: &[f64],
    chain: &PreparedChain,
    cfg: &CarryConfig,
) -> Result<Estimates> {
    let spec = chain.spec;
    let pairs = scaled_pairs(data, chain.tick);
    let objective = Objective::build(&pairs, data, times, spec);
    let columns = objective.columns;
    let base = || constraints(columns, &pairs, data, times, spec, cfg);
    let solution = if spec.is_futures() && !chain.calendar.pairs.is_empty() {
        solve_shared_forwards(objective, base, data, times, chain)?
    } else {
        let qp = Program::new(objective.p.into_csc(), base());
        let penalty = if spec.is_futures() { 100.0 } else { 0.25 };
        fit_dividends(&qp, objective.q, columns, penalty)?
    };
    Ok(columns.estimates(&solution, data.price_scale))
}

fn solve_shared_forwards(
    objective: Objective,
    base: impl Fn() -> Constraints,
    data: &ParityData,
    times: &[f64],
    chain: &PreparedChain<'_>,
) -> Result<Vec<f64>> {
    let cols = objective.columns;
    let p = objective.p.into_csc();
    let mut state = SharedForwardState::new(data, times, chain);
    for _ in 0..10 {
        let solution = state.solve_step(cols, &p, &objective.q, base())?;
        // Daily margining fixes D = 1, making the first solve exact.
        if chain.spec.is_futures_style_margin() || state.update(cols, &solution) {
            return Ok(solution);
        }
    }
    exn::bail!(UnfoldError::solver_failure(
        "shared futures forwards did not converge"
    ))
}

struct SharedForwardState<'a> {
    groups: &'a [Vec<usize>],
    forwards: Vec<f64>,
    discounts: Vec<f64>,
}

impl<'a> SharedForwardState<'a> {
    fn new(data: &ParityData, times: &[f64], chain: &'a PreparedChain<'_>) -> Self {
        let groups = &chain.calendar.groups;
        Self {
            groups,
            forwards: groups
                .iter()
                .map(|group| data.slices[group[0]].reference.price() / data.price_scale)
                .collect(),
            discounts: times
                .iter()
                .map(|&t| futures_discount_prior(chain.spec, t))
                .collect(),
        }
    }

    /// Equate linearized increments (A - F₀ D) / D₀ within each delivery.
    fn solve_step(
        &self,
        cols: Columns,
        p: &CscMatrix<f64>,
        q: &[f64],
        mut rows: Constraints,
    ) -> Result<Vec<f64>> {
        for (group, &f) in self.groups.iter().zip(&self.forwards) {
            let j = group[0];
            for &k in &group[1..] {
                let ratio = self.discounts[j] / self.discounts[k];
                rows.push_equality(
                    [
                        (cols.prepaid(j), 1.0),
                        (cols.discount(j), -f),
                        (cols.prepaid(k), -ratio),
                        (cols.discount(k), ratio * f),
                    ],
                    0.0,
                );
            }
        }
        fit_dividends(&Program::new(p.clone(), rows), q.to_vec(), cols, 100.0)
    }

    /// Equal forwards alone do not imply a stationary linearization.
    fn update(&mut self, cols: Columns, solution: &[f64]) -> bool {
        let forward = |j: usize| solution[cols.prepaid(j)] / solution[cols.discount(j)];
        let mut converged = true;
        for (group, f) in self.groups.iter().zip(&mut self.forwards) {
            if group.len() == 1 {
                continue;
            }
            let new_f = forward(group[0]);
            converged &= (new_f - *f).abs() <= 1e-7 * new_f;
            *f = new_f;
            for &j in group {
                let new_d = solution[cols.discount(j)];
                converged &= (forward(j) - new_f).abs() <= 1e-9 * new_f;
                // Clarabel's 1e-10 gap tolerance with quadratic weight 5000
                // leaves about 1e-8 of discount jitter.
                converged &= (new_d - self.discounts[j]).abs() <= 1e-6;
                self.discounts[j] = new_d;
            }
        }
        converged
    }
}

struct ScaledPair {
    expiry: usize,
    strike: f64,
    lower: f64,
    upper: f64,
    width: f64,
    weight: f64,
}

fn scaled_pairs(data: &ParityData, tick: f64) -> Vec<ScaledPair> {
    let scale = data.price_scale;
    let mut pairs = Vec::with_capacity(data.slices.iter().map(|s| s.pairs.len()).sum());
    for (j, slice) in data.slices.iter().enumerate() {
        // Cap the aggregate weight of a densely quoted expiry at 12 pairs.
        let expiry_weight = (12.0 / slice.pairs.len().max(1) as f64).min(1.0);
        for pair in &slice.pairs {
            let distance = (pair.strike.max(1e-8) / slice.reference.price()).ln().abs();
            let spread = pair.upper - pair.lower;
            pairs.push(ScaledPair {
                expiry: j,
                strike: pair.strike / scale,
                lower: pair.lower / scale,
                upper: pair.upper / scale,
                width: (spread.max(2.0 * tick) / scale).max(2.0 * tick / scale),
                weight: (-0.5 * distance * distance).exp() * expiry_weight,
            });
        }
    }
    pairs
}

/// Solver vector [A₀…Aₙ₋₁, S₀, D₀…Dₙ₋₁, H₀…Hₙ₋₁, upper slacks, lower slacks].
#[derive(Clone, Copy)]
struct Columns {
    expiries: usize,
    pairs: usize,
}

impl Columns {
    fn prepaid(self, j: usize) -> usize {
        j
    }

    fn spot(self) -> usize {
        self.expiries
    }

    fn discount(self, j: usize) -> usize {
        self.expiries + 1 + j
    }

    fn dividends(self, j: usize) -> usize {
        2 * self.expiries + 1 + j
    }

    fn above(self, pair: usize) -> usize {
        3 * self.expiries + 1 + pair
    }

    fn below(self, pair: usize) -> usize {
        self.above(pair) + self.pairs
    }

    fn count(self) -> usize {
        3 * self.expiries + 1 + 2 * self.pairs
    }

    /// Convert cumulative H to nonnegative steps after rescaling. The L1
    /// reweighting uses scale = 1. Output thresholds use contract units.
    fn steps(self, solution: &[f64], scale: f64) -> Vec<f64> {
        let mut previous = 0.0;
        (0..self.expiries)
            .map(|j| {
                let cumulative = (solution[self.dividends(j)] * scale).max(0.0);
                let step = (cumulative - previous).max(0.0);
                previous = cumulative;
                step
            })
            .collect()
    }

    fn estimates(self, solution: &[f64], scale: f64) -> Estimates {
        let spot = solution[self.spot()] * scale;
        let mut dividend_steps = self.steps(solution, scale);
        for step in &mut dividend_steps {
            *step = if *step >= 5e-4 * spot { *step } else { 0.0 };
        }
        Estimates {
            prepaid: (0..self.expiries)
                .map(|j| solution[self.prepaid(j)] * scale)
                .collect(),
            discounts: (0..self.expiries)
                .map(|j| solution[self.discount(j)])
                .collect(),
            spot,
            dividend_steps,
        }
    }
}

struct Objective {
    columns: Columns,
    p: CooBuilder,
    q: Vec<f64>,
}

impl Objective {
    fn build(pairs: &[ScaledPair], data: &ParityData, times: &[f64], spec: ContractSpec) -> Self {
        let columns = Columns {
            expiries: times.len(),
            pairs: pairs.len(),
        };
        let n = columns.count();
        let mut objective = Self {
            columns,
            p: CooBuilder::with_capacity(n, n, 8 * columns.pairs + 40 * columns.expiries),
            q: vec![0.0; n],
        };
        objective.parity_loss(pairs);
        objective.curve_anchors(data, times, spec);
        objective.curvature(times, spec);
        objective
    }

    /// L1 and L2 loss outside each spread and a weak pull to its midpoint.
    fn parity_loss(&mut self, pairs: &[ScaledPair]) {
        let cols = self.columns;
        for (i, pair) in pairs.iter().enumerate() {
            let l1 = pair.weight / pair.width;
            let l2 = 0.25 * pair.weight / (pair.width * pair.width);
            for slack in [cols.above(i), cols.below(i)] {
                self.q[slack] += l1;
                self.p.add_quad(&[(slack, 1.0)], l2);
            }
            let a = cols.prepaid(pair.expiry);
            let d = cols.discount(pair.expiry);
            let midpoint = 0.5 * (pair.lower + pair.upper);
            let weight = 2e-3 * pair.weight / (pair.width * pair.width);
            self.p.add_quad(&[(a, 1.0), (d, -pair.strike)], weight);
            self.q[a] += -2.0 * weight * midpoint;
            self.q[d] += 2.0 * weight * pair.strike * midpoint;
        }
    }

    fn curve_anchors(&mut self, data: &ParityData, times: &[f64], spec: ContractSpec) {
        let cols = self.columns;
        let spot = cols.spot();
        // Small L2 penalty on increments of H, independent of the L1 penalty.
        self.p.add_quad(&[(cols.dividends(0), 1.0)], 1e-3);
        for j in 1..times.len() {
            self.p.add_quad(
                &[(cols.dividends(j), 1.0), (cols.dividends(j - 1), -1.0)],
                1e-3,
            );
        }
        for (j, &time) in times.iter().enumerate() {
            let t = time.max(1.0 / 365.0);
            let a = cols.prepaid(j);
            let d = cols.discount(j);
            let (discount, weight) = if spec.is_futures() {
                if let Some(anchor) = data.slices[j].forward_anchor() {
                    // Penalize (A - D F) / F independently of the common solver scale.
                    let forward = anchor.price / data.price_scale;
                    let weight = anchor.weight * (data.price_scale / anchor.price).powi(2);
                    self.p.add_quad(&[(a, 1.0), (d, -forward)], weight);
                }
                (futures_discount_prior(spec, t), 5.0)
            } else {
                // With no residual continuous yield, A + H = S₀.
                self.p.add_quad(
                    &[(a, 1.0), (cols.dividends(j), 1.0), (spot, -1.0)],
                    1.0 / t.max(0.05),
                );
                ((-0.03 * t).exp(), 1e-3)
            };
            self.p.add_quad(&[(d, 1.0)], weight);
            self.q[d] += -2.0 * weight * discount;
        }
        if spec.is_futures() {
            self.p.add_quad(&[(spot, 1.0)], 1e-3);
            self.q[spot] += -2.0 * 1e-3;
        }
    }

    /// Penalize changes in slope across adjacent tenors. At time zero,
    /// D(0) = 1 is a constant and A(0) + H(0) = S₀ is a fitted variable.
    fn curvature(&mut self, times: &[f64], spec: ContractSpec) {
        let cols = self.columns;
        for j in 0..times.len() - 1 {
            let previous = if j == 0 { 0.0 } else { times[j - 1] };
            let left = (times[j] - previous).max(1.0 / 365.0);
            let right = (times[j + 1] - times[j]).max(1.0 / 365.0);
            let weight = 25.0 * 0.5 * (left + right);
            let a = 1.0 / left;
            let c = 1.0 / right;
            let b = -(a + c);

            if j == 0 {
                self.p
                    .add_quad(&[(cols.discount(0), b), (cols.discount(1), c)], weight);
                self.q[cols.discount(0)] += 2.0 * weight * b * a;
                self.q[cols.discount(1)] += 2.0 * weight * c * a;
            } else {
                self.p.add_quad(
                    &[
                        (cols.discount(j - 1), a),
                        (cols.discount(j), b),
                        (cols.discount(j + 1), c),
                    ],
                    weight,
                );
            }
            if spec.is_futures() {
                continue;
            }

            let [a0, h0, a1, h1] = [
                (cols.prepaid(j), b),
                (cols.dividends(j), b),
                (cols.prepaid(j + 1), c),
                (cols.dividends(j + 1), c),
            ];
            if j == 0 {
                self.p.add_quad(&[(cols.spot(), a), a0, h0, a1, h1], weight);
            } else {
                self.p.add_quad(
                    &[
                        (cols.prepaid(j - 1), a),
                        (cols.dividends(j - 1), a),
                        a0,
                        h0,
                        a1,
                        h1,
                    ],
                    weight,
                );
            }
        }
    }
}

fn constraints(
    cols: Columns,
    pairs: &[ScaledPair],
    data: &ParityData,
    times: &[f64],
    spec: ContractSpec,
    cfg: &CarryConfig,
) -> Constraints {
    let n = times.len();
    let m = pairs.len();
    let mut rows = Constraints::with_capacity(cols.count(), 4 * m + 7 * n + 2, 8 * m + 16 * n);
    for (i, pair) in pairs.iter().enumerate() {
        let a = cols.prepaid(pair.expiry);
        let d = cols.discount(pair.expiry);
        let above = cols.above(i);
        let below = cols.below(i);
        // lower - below ≤ A - K D ≤ upper + above
        rows.push_inequality([(a, 1.0), (d, -pair.strike), (above, -1.0)], pair.upper);
        rows.push_inequality([(a, -1.0), (d, pair.strike), (below, -1.0)], -pair.lower);
        rows.push_inequality([(above, -1.0)], 0.0);
        rows.push_inequality([(below, -1.0)], 0.0);
    }

    let spot = cols.spot();
    for (j, &t) in times.iter().enumerate() {
        let a = cols.prepaid(j);
        let d = cols.discount(j);
        let h = cols.dividends(j);
        let (lower, upper) = data.slices[j].discount_bounds;
        rows.push_inequality([(d, -1.0)], -lower);
        rows.push_inequality([(d, 1.0)], upper);
        // A cheaper delivery must not inherit a floor from the global price scale.
        let floor = if spec.is_futures() {
            0.1 * data.slices[j].reference.price() / data.price_scale
        } else {
            0.1
        };
        rows.push_inequality([(a, -1.0)], -floor);

        // H starts at zero and cannot decrease or exceed the dividend cap.
        if j == 0 {
            rows.push_inequality([(h, -1.0)], 0.0);
        } else {
            rows.push_inequality([(cols.dividends(j - 1), 1.0), (h, -1.0)], 0.0);
        }
        let cap = (0.05 + 0.20 * t).min(0.25);
        rows.push_inequality([(h, 1.0), (spot, -cap)], 0.0);
        if !cfg.allow_negative_rates {
            if j > 0 {
                rows.push_inequality([(d, 1.0), (cols.discount(j - 1), -1.0)], 0.0);
            }
            if !spec.is_futures() {
                rows.push_inequality([(a, 1.0), (spot, -(0.02 * t).exp())], 0.0);
            }
        }
    }
    rows.push_inequality([(spot, -1.0)], -0.1);
    rows
}

fn fit_dividends(qp: &Program, mut q: Vec<f64>, cols: Columns, penalty: f64) -> Result<Vec<f64>> {
    // With equal weights, Σ wⱼ (Hⱼ - Hⱼ₋₁) telescopes to w H_last.
    let last = cols.dividends(cols.expiries - 1);
    q[last] += penalty;
    let first = qp.solve("carry QP", &q)?;
    let steps = cols.steps(&first, 1.0);
    if steps.iter().copied().fold(0.0_f64, f64::max) < 2e-4 {
        return Ok(first);
    }

    // One reweighted L1 pass favors sparse payments. In cumulative coordinates
    // the coefficient of Hⱼ is wⱼ - wⱼ₊₁, with zero weight after the last expiry.
    let epsilon = 2e-3;
    let weight = |step: f64| penalty * (2.5 * epsilon / (step + epsilon));
    for (j, pair) in steps.windows(2).enumerate() {
        q[cols.dividends(j)] = weight(pair[0]) - weight(pair[1]);
    }
    q[last] = weight(steps[cols.expiries - 1]);
    qp.solve("carry QP", &q)
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;
    use crate::ExerciseStyle::European;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::PremiumStyle::Upfront;
    use crate::Quote;
    use crate::carry::parity;

    #[test]
    fn shared_upfront_forward_is_stationary() -> crate::Result<()> {
        let expiry = |t, call| {
            let quotes = vec![Quote::call(100.0, call, call), Quote::put(100.0, 1.0, 1.0)];
            let mut e = ExpiryQuotes::new(t, quotes);
            e.delivery = Some("A".into());
            e
        };
        let spec = ContractSpec::linear_futures(European, Upfront);
        let input = OptionChain::new(spec, 0.01, vec![expiry(0.02, 1.0), expiry(0.04, 1.2)]);
        let chain = input.prepare()?;
        let cfg = CarryConfig::default();
        let data = parity::collect(&chain, None, &cfg)?;
        let times = &[0.02, 0.04];
        let fitted = fit(&data, times, &chain, &cfg)?;

        // Solve once more with the equality linearized at the fitted F and D.
        let pairs = scaled_pairs(&data, chain.tick);
        let objective = Objective::build(&pairs, &data, times, spec);
        let cols = objective.columns;
        let rows = constraints(cols, &pairs, &data, times, spec, &cfg);
        let state = SharedForwardState {
            groups: &chain.calendar.groups,
            forwards: vec![fitted.prepaid[0] / fitted.discounts[0] / data.price_scale],
            discounts: fitted.discounts,
        };
        let next = state.solve_step(cols, &objective.p.into_csc(), &objective.q, rows)?;
        for (j, &discount) in state.discounts.iter().enumerate() {
            let new_d = next[cols.discount(j)];
            let new_f = next[cols.prepaid(j)] * data.price_scale / new_d;
            assert_abs_diff_eq!(new_f, fitted.prepaid[j] / discount, epsilon = 1e-8);
            assert_abs_diff_eq!(new_d, discount, epsilon = 1e-8);
        }
        Ok(())
    }
}
