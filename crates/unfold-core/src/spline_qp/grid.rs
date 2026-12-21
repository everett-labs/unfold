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

//! Expiry-local resolution, with one pair of joins and tail laws per delivery.
use exn::bail;

use super::SplineConfig;
use super::quotes::ExpiryObservations;
use super::quotes::Observation;
use crate::chain::DeliverySlice;
use crate::chain::PreparedChain;
use crate::error::Result;
use crate::error::ResultContextExt;
use crate::error::UnfoldError;
use crate::statistics::median;

pub(super) struct DeliveryGrid {
    left: f64,
    right: f64,
    power: f64,
    rate: f64,
}

#[derive(Clone)]
pub(super) struct Grid {
    pub knots: Vec<f64>,
    pub power: f64,
    pub rate: f64,
}

impl DeliveryGrid {
    pub(super) fn build<'a>(
        chain: &'a PreparedChain<'_>,
        group: DeliverySlice<'a, ExpiryObservations>,
        ticks: DeliverySlice<'a, f64>,
        cfg: &SplineConfig,
    ) -> Result<impl Iterator<Item = Result<(usize, Grid, f64)>> + use<'a>> {
        assert!(std::ptr::eq(group.group(), ticks.group()));
        // The widest of the robust near-forward widths anchors both wings.
        // Retain the core's wing margins, but never truncate a selected strike.
        let w = group
            .iter()
            .map(|(_, expiry)| expiry.width)
            .fold(0., f64::max);
        let mut left = -(2.5 * w).clamp(0.45, 4.6);
        let mut right = (2.2 * w).clamp(0.45, 2.);
        for (index, expiry) in group.iter() {
            for q in &expiry.rows {
                let k = q.x.ln();
                if !k.is_finite() {
                    let input_index = chain.expiries[index].input_index;
                    bail!(
                        UnfoldError::invalid_input(format!(
                            "invalid log strike at expiry {input_index}"
                        ))
                        .with_expiry_indices([input_index])
                    );
                }
                left = left.min(k - 0.12);
                right = right.max(k + 0.14);
            }
        }
        // Estimate the power-law slope directly from log premiums.
        // A fixed ATM volatility can make a deep put nearly worthless,
        // forcing its actual price into a density spike at the join.
        // For a common tail use the longest expiry of this delivery.
        let (_, last) = group.last();
        let power = cfg.left_tail_alpha.unwrap_or_else(|| {
            put_power(&last.rows)
                .unwrap_or_else(|| tail_elasticity(-left, w))
                .clamp(2., 35.)
        });
        let rate = cfg.right_tail_lambda.unwrap_or_else(|| {
            let join = right.exp();
            let reference = ((tail_elasticity(right, w) - 1.) / join).clamp(2., 35.);
            // The exponential call tail has log-strike elasticity lambda * join.
            // Relax the reference only for a slower observed wing, retaining
            // at least one e-fold of decay per join-sized strike increment.
            call_elasticity(&last.rows, w).map_or(reference, |e| reference.min(e.max(1.) / join))
        });
        if !power.is_finite() || !rate.is_finite() {
            bail!(
                UnfoldError::invalid_input("unresolved tail slopes")
                    .with_expiry_indices(group.group().input_indices(chain))
            );
        }
        let delivery = Self {
            left,
            right,
            power,
            rate,
        };
        // Width estimation guarantees a usable midpoint in every delivery.
        // Empty maturities borrow only their own delivery's finest tick.
        let finest_tick = ticks
            .iter()
            .map(|(_, &tick)| tick)
            .fold(f64::INFINITY, f64::min);
        let max_intervals = cfg.max_intervals;
        Ok(group
            .iter()
            .zip(ticks.iter())
            .map(move |((index, expiry), (_, &tick))| {
                let input_index = chain.expiries[index].input_index;
                let grid = delivery
                    .grid(input_index, expiry, max_intervals)
                    .at_expiries([input_index])?;
                let tick = if expiry.rows.is_empty() {
                    finest_tick
                } else {
                    tick
                };
                Ok((index, grid, tick))
            }))
    }

    fn grid(
        &self,
        input_index: usize,
        expiry: &ExpiryObservations,
        max_intervals: usize,
    ) -> Result<Grid> {
        let quotes = &expiry.rows;
        let paired = Observation::has_spread;
        let two_sided = quotes.iter().any(paired);
        let mut active: Vec<_> = quotes
            .iter()
            .filter(|q| !two_sided || paired(q))
            .map(|q| q.x.ln())
            .collect();
        // Observations are already ordered by normalized strike.
        active.dedup();
        let knots = breakpoints(self.left, self.right, expiry.width, &active, max_intervals);
        if knots[0] <= 0.
            || !knots.last().unwrap().is_finite()
            || !knots.windows(2).all(|p| p[0] < p[1])
        {
            bail!(UnfoldError::invalid_input(format!(
                "unresolved spline intervals at expiry {input_index}"
            )));
        }
        Ok(Grid {
            knots,
            power: self.power,
            rate: self.rate,
        })
    }
}

const OUTER_STRIKES: usize = 8;

fn put_power(quotes: &[Observation]) -> Option<f64> {
    let mut prices = quotes
        .iter()
        .filter_map(|q| Some((q.x.ln(), q.otm_put?.value().ln())))
        .filter(|(_, y)| y.is_finite())
        .collect::<Vec<_>>();
    prices.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    prices.dedup_by(|a, b| a.0 == b.0);
    prices.truncate(OUTER_STRIKES);
    median_log_slope(&prices)
}

fn call_elasticity(quotes: &[Observation], width: f64) -> Option<f64> {
    // Rows are in ascending strike order. Require the entire outer sample
    // to lie beyond the body so that ATM curvature cannot set the tail.
    let calls = quotes
        .iter()
        .rev()
        .filter_map(|q| Some((q.x.ln(), q.otm_call?.value().ln())))
        .filter(|(_, y)| y.is_finite());
    let mut prices = Vec::with_capacity(OUTER_STRIKES);
    for (x, y) in calls {
        if x <= width {
            return None;
        }
        if prices.last().is_none_or(|&(prev, _)| prev != x) {
            prices.push((x, y));
        }
        if prices.len() == OUTER_STRIKES {
            break;
        }
    }
    // Flat or rising calls give no evidence of decay. Reject them before
    // the elasticity floor can turn them into the slowest allowed tail.
    median_log_slope(&prices)
        .filter(|&slope| slope < 0.)
        .map(|slope| -slope)
}

// With five or more distinct strikes, a single bad price affects
// fewer than half the pairwise slopes in the Theil-Sen estimate.
fn median_log_slope(prices: &[(f64, f64)]) -> Option<f64> {
    if prices.len() < 5 {
        return None;
    }
    let mut slopes = vec![];
    for (i, &(x, y)) in prices.iter().enumerate() {
        for &(u, v) in &prices[i + 1..] {
            slopes.push((v - y) / (u - x));
        }
    }
    Some(median(&mut slopes))
}

// As in the production grid, match relative endpoint slopes. Use exact Black
// slopes for a flat lognormal reference. By put-call symmetry the right call's
// absolute elasticity at +k is the left put's elasticity at -k minus one.
fn tail_elasticity(k: f64, width: f64) -> f64 {
    let z = k / width - width / 2.;
    // Mills ratio N(-z)/n(z) cancels the common tiny normal density. At
    // z > 26 the leading asymptote is enough even for far OTM short expiries.
    if z > 26. {
        return 1. + z / width;
    }
    let mills = |u: f64| (u * u / 2.).exp() * libm::erfc(u * std::f64::consts::FRAC_1_SQRT_2);
    let m = mills(z);
    m / (m - mills(z + width))
}

fn breakpoints(
    left: f64,
    right: f64,
    width: f64,
    strikes: &[f64],
    max_intervals: usize,
) -> Vec<f64> {
    // Invert a mixture of three cumulative counts. A continuous kernel
    // around each distinct strike (one quarter width) keeps adjacent quotes
    // from generating coincident knots. The central component still resolves
    // a short expiry when its group spans many multiples of its own width.
    // Beyond two cells per distinct strike additional free controls
    // mostly resolve roundoff in the roughness penalty on sparse books.
    // Keep a base mesh for the unquoted body and the two analytic joins.
    let intervals = (16 + 2 * strikes.len()).min(max_intervals);
    let smooth = |z: f64| z / (1. + z * z).sqrt();

    let count = |k: f64| {
        let wing = (k - left) / (right - left);
        let center = smooth(k / width);
        let quoted = strikes
            .iter()
            .map(|s| smooth(4. * (k - s) / width))
            .sum::<f64>();
        // Eight units of central mass also define a grid when no quote survives.
        let detail = (quoted + 8. * center) / (strikes.len() + 8) as f64;
        // Allocate a fifth to coverage, a third near the forward and
        // the rest according to local strike concentration.
        10. * wing + 8. * center + 11. * detail
    };
    let start = count(left);
    let step = (count(right) - start) / intervals as f64;
    let mut knots = vec![left.exp()];
    for i in 1..intervals {
        let target = start + i as f64 * step;
        let (mut lo, mut hi) = (left, right);
        for _ in 0..32 {
            let mid = (lo + hi) / 2.;
            if count(mid) < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        knots.push(((lo + hi) / 2.).exp());
    }
    knots.push(right.exp());
    knots
}
