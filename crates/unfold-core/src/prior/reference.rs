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

//! Estimate the scale and location of each smile before pooling wing shapes.

use super::Observation;
use crate::interpolation::Pchip;
use crate::interpolation::interp_clamped;
use crate::statistics::median;

/// Fit w₀(T) on observed expiries, then fill gaps on the full maturity grid.
pub(super) fn variances(times: &[f64], slices: &[&[Observation]]) -> Vec<f64> {
    let mut knots = vec![0.0];
    let mut values = vec![0.0];
    let mut weights = Vec::new();
    for (&time, quotes) in times.iter().zip(slices) {
        if let Some((variance, weight)) = variance_at_forward(quotes) {
            knots.push(time);
            values.push(variance);
            weights.push(weight.max(1.0));
        }
    }
    if weights.len() == 1 {
        // Only one observed expiry: extend at constant annualized volatility.
        let iv = (values[1] / knots[1]).sqrt();
        return times.iter().map(|&t| iv * iv * t).collect();
    }

    // The origin is fixed. Pool only observed knots, then enforce positive
    // increments again on the full grid, including extrapolated expiries.
    pool_decreases(&mut values[1..], &weights);
    separate_ties(&mut values[1..]);
    let curve = Pchip::new(knots, values);
    let mut variances: Vec<_> = times.iter().map(|&t| curve.eval(t).max(1e-8 * t)).collect();
    separate_ties(&mut variances);
    variances
}

/// Intercept of the local regression s² ≈ a + b k, and its total weight.
/// The kernel is centered on k = 0 and spans roughly one standard deviation.
fn variance_at_forward(quotes: &[Observation]) -> Option<(f64, f64)> {
    if quotes.is_empty() {
        return None;
    }
    let mut midpoints: Vec<_> = quotes.iter().map(|q| q.s_mid).collect();
    let bandwidth = (median(&mut midpoints) * 1.2).max(0.04);
    let (mut sw, mut sk, mut sv, mut skk, mut skv) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut support = 0;
    for quote in quotes {
        let k = quote.k;
        let variance = quote.s_mid * quote.s_mid;
        let weight = (-0.5 * (k / bandwidth).powi(2)).exp() * quote.weight;
        if weight > 1e-12 {
            support += 1;
        }
        sw += weight;
        sk += weight * k;
        sv += weight * variance;
        skk += weight * k * k;
        skv += weight * k * variance;
    }
    let det = sw * skk - sk * sk;
    if support >= 2 && det > 1e-18 {
        let intercept = (skk * sv - sk * skv) / det;
        if intercept.is_finite() && intercept > 0.0 {
            return Some((intercept, sw));
        }
    }
    let nearest = quotes
        .iter()
        .min_by(|a, b| a.k.abs().total_cmp(&b.k.abs()))?;
    Some((nearest.s_mid * nearest.s_mid, 1.0))
}

/// Weighted isotonic regression by pooling adjacent violators. A block
/// represents consecutive maturities assigned the same fitted variance.
fn pool_decreases(values: &mut [f64], weights: &[f64]) {
    struct Block {
        sum: f64,
        weight: f64,
        count: usize,
    }

    let mut blocks: Vec<Block> = Vec::with_capacity(values.len());
    for (&variance, &weight) in values.iter().zip(weights) {
        let mut current = Block {
            sum: variance * weight,
            weight,
            count: 1,
        };
        while let Some(left) = blocks.last() {
            if left.sum / left.weight > current.sum / current.weight {
                current.sum += left.sum;
                current.weight += left.weight;
                current.count += left.count;
                blocks.pop();
            } else {
                break;
            }
        }
        blocks.push(current);
    }

    let mut start = 0;
    for block in blocks {
        let end = start + block.count;
        values[start..end].fill(block.sum / block.weight);
        start = end;
    }
}

fn separate_ties(values: &mut [f64]) {
    for j in 1..values.len() {
        if values[j] <= values[j - 1] {
            values[j] = values[j - 1] * (1.0 + 1e-4);
        }
    }
}

/// Interpolate the standardized vertex in log time and smooth the interior.
/// Keep the endpoints fixed and use the previous pass for both neighbors.
pub(super) fn vertices(times: &[f64], slices: &[&[Observation]], variances: &[f64]) -> Vec<f64> {
    let mut log_times = Vec::new();
    let mut shifts = Vec::new();
    for (j, quotes) in slices.iter().enumerate() {
        if let Some(z) = vertex(quotes, variances[j].sqrt()) {
            log_times.push(times[j].ln());
            shifts.push(z);
        }
    }
    match shifts.as_slice() {
        [] => return vec![0.0; times.len()],
        [only] => return vec![*only; times.len()],
        _ => {}
    }
    let mut curve: Vec<_> = times
        .iter()
        .map(|t| interp_clamped(t.ln(), &log_times, &shifts))
        .collect();
    let mut next = curve.clone();
    for _ in 0..4 {
        for (z, neighbors) in next[1..].iter_mut().zip(curve.windows(3)) {
            *z = 0.25 * neighbors[0] + 0.50 * neighbors[1] + 0.25 * neighbors[2];
        }
        std::mem::swap(&mut curve, &mut next);
    }
    curve
}

/// Average the z coordinates of the three lowest liquid IVs near the forward.
fn vertex(quotes: &[Observation], s_atm: f64) -> Option<f64> {
    if quotes.len() < 5 {
        return None;
    }
    let mut liquid: Vec<_> = quotes
        .iter()
        .filter_map(|q| {
            let z = q.k / s_atm;
            (q.relative_spread < 0.25 && z.abs() <= 2.5).then_some((z, q.s_mid / s_atm))
        })
        .collect();
    if liquid.len() < 4 {
        return None;
    }
    liquid.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mean_z = liquid[..3].iter().map(|&(z, _)| z).sum::<f64>() / 3.0;
    Some(mean_z.clamp(-1.0, 1.8))
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;

    #[test]
    fn a_decrease_can_merge_more_than_two_adjacent_blocks() {
        let mut values = [1.0, 4.0, 5.0, 2.0, 6.0];
        pool_decreases(&mut values, &[1.0, 1.0, 1.0, 3.0, 1.0]);
        assert_eq!(values, [1.0, 3.0, 3.0, 3.0, 6.0]);
    }

    #[test]
    fn one_quote_extends_at_constant_iv_and_zero_shift() {
        let quote = Observation {
            k: 0.02,
            s_bid: 0.24,
            s_mid: 0.25,
            s_ask: 0.26,
            relative_spread: 0.08,
            weight: 1.0,
        };
        let slices: [&[Observation]; 3] = [&[], &[quote], &[]];
        let times = [0.25, 1.0, 2.0];
        let w = variances(&times, &slices);
        assert_eq!(w, [0.015625, 0.0625, 0.125]);
        assert_eq!(vertices(&times, &slices, &w), [0.0; 3]);
    }

    fn quote(z: f64, s_mid: f64, relative_spread: f64) -> Observation {
        let half_spread = s_mid * relative_spread / 2.0;
        Observation {
            k: z * 0.25,
            s_bid: s_mid - half_spread,
            s_mid,
            s_ask: s_mid + half_spread,
            relative_spread,
            weight: 1.0,
        }
    }

    // The three lowest quotes average to the requested shift.
    fn smile(shift: f64) -> [Observation; 5] {
        [-0.5, -0.25, 0.0625, 0.1875, 0.5]
            .map(|offset: f64| quote(shift + offset, 0.25 + offset.abs() * 0.04, 0.08))
    }

    #[test]
    fn only_liquid_smiles_set_the_vertex() {
        let sparse = smile(-0.5);
        // Exclude the two cheapest quotes. The next three have z = 2.5, 0, -1.
        let liquid = [
            quote(-2.51, 0.20, 0.08),
            quote(-1.0, 0.25, 0.08),
            quote(0.0, 0.24, 0.08),
            quote(0.5, 0.30, 0.08),
            quote(1.0, 0.125, 0.25),
            quote(2.5, 0.22, 0.249),
        ];
        let slices: [&[Observation]; 3] = [&sparse[..4], &liquid, &liquid[..5]];
        assert_eq!(
            vertices(&[0.25, 0.5, 1.0], &slices, &[0.25_f64.powi(2); 3]),
            [0.5; 3]
        );
    }

    #[test]
    fn vertices_smooth_in_log_time_between_clamped_endpoints() {
        let slices: [&[Observation]; 4] = [&smile(-2.0), &[], &[], &smile(2.0)];
        let z = vertices(&[1.0, 2.0, 8.0, 16.0], &slices, &[0.25_f64.powi(2); 4]);
        assert_eq!((z[0], z[3]), (-1.0, 1.8));
        // The interior starts at 1/4 and 3/4 in log time. Simultaneous
        // smoothing moves both points inward by the same amount.
        let quarter = (z[3] - z[0]) / 4.0;
        assert!(z[0] + quarter < z[1] && z[1] < z[2] && z[2] < z[3] - quarter);
        assert_abs_diff_eq!(z[1] + z[2], z[0] + z[3], epsilon = 1e-12);

        let shifted = vertices(&[1.0, 4.0, 8.0, 16.0], &slices, &[0.25_f64.powi(2); 4]);
        assert!(shifted[1] > z[1]);
    }
}
