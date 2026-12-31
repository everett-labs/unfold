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

//! Expiry-local grids with nested joins and ordered tail decay within each delivery.
use std::f64::consts::FRAC_1_SQRT_2;

use exn::bail;

use crate::black::black_price;
use crate::black::erfcx;
use crate::black::implied_s_from_time_value;
use crate::carry::CarryCurve;
use crate::carry::log_price_ratio;
use crate::chain::DeliverySlice;
use crate::chain::PreparedChain;
use crate::error::Result;
use crate::error::ResultContextExt;
use crate::error::UnfoldError;
use crate::spline_qp::SplineConfig;
use crate::spline_qp::quotes::ExpiryObservations;
use crate::spline_qp::quotes::LOG_STRIKE_TOLERANCE;
use crate::spline_qp::quotes::Observation;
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
        ticks: &'a [f64],
        cfg: &SplineConfig,
        carry: &CarryCurve,
    ) -> Result<impl Iterator<Item = Result<(usize, Grid, f64)>> + use<'a>> {
        // Extend the body only outward with maturity. A later wide expiry
        // must not spend an earlier expiry's knot budget on empty wings.
        let mut members: Vec<Self> = Vec::with_capacity(group.len());
        let mut joins = (0., 0.);
        for (index, expiry) in group.iter() {
            let input_index = chain.expiries[index].input_index;
            joins = nested_joins(joins, expiry, input_index).at_expiries([input_index])?;
            // An empty expiry can have gentler tails at its extrapolated width.
            // Cap each slope at the preceding one so the empty expiry cannot
            // steepen earlier tails during the backward pass.
            let mut member = Self::estimate(joins, expiry, cfg).at_expiries([input_index])?;
            if expiry.rows.is_empty() {
                if let Some(prev) = members.last() {
                    member.power = member.power.min(prev.power);
                    member.rate = member.rate.min(prev.rate);
                }
            }
            members.push(member);
        }
        // Beyond both joins a faster-decaying later tail would eventually
        // cross the earlier one. Raise only the earlier slopes as needed.
        for i in (1..members.len()).rev() {
            members[i - 1].power = members[i - 1].power.max(members[i].power);
            members[i - 1].rate = members[i - 1].rate.max(members[i].rate);
        }

        // Width estimation guarantees a usable midpoint in every delivery.
        // Empty maturities borrow only their own delivery's finest tick.
        let finest_tick = group
            .iter()
            .map(|(index, _)| ticks[index])
            .fold(f64::INFINITY, f64::min);
        let max_intervals = cfg.max_intervals;
        let shared_tree = carry.shares_futures_tree(group.group());
        Ok(group
            .iter()
            .zip(members)
            .map(move |((index, expiry), member)| {
                let input_index = chain.expiries[index].input_index;
                let grid = member
                    .grid(input_index, expiry, max_intervals, shared_tree)
                    .at_expiries([input_index])?;
                let tick = if expiry.rows.is_empty() {
                    finest_tick
                } else {
                    ticks[index]
                };
                Ok((index, grid, tick))
            }))
    }

    fn estimate(
        (left, right): (f64, f64),
        expiry: &ExpiryObservations,
        cfg: &SplineConfig,
    ) -> Result<Self> {
        // A fixed ATM volatility can make a deep put nearly worthless,
        // forcing its actual price into a density spike at the join.
        let w = expiry.width;
        let power = cfg
            .left_tail_alpha
            .unwrap_or_else(|| put_power(expiry, -left).clamp(2., 35.));
        let rate = cfg.right_tail_lambda.unwrap_or_else(|| {
            let join = right.exp();
            let reference = ((tail_elasticity(right, w) - 1.) / join).clamp(2., 35.);
            // The exponential call tail has log-strike elasticity lambda * join.
            // Both the quoted slope and farther bids can limit decay.
            [
                call_elasticity(&expiry.rows, w, expiry.premium_scale).map(|e| e / join),
                bid_decay_bound(&expiry.rows, w),
            ]
            .into_iter()
            .flatten()
            .fold(reference, f64::min)
        });
        if !(power.is_finite() && power > 1. && rate.is_finite() && rate > 0.) {
            bail!(UnfoldError::invalid_input("unresolved tail slopes"));
        }
        Ok(Self {
            left,
            right,
            power,
            rate,
        })
    }

    fn grid(
        &self,
        input_index: usize,
        expiry: &ExpiryObservations,
        max_intervals: usize,
        shared_tree: bool,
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
        let smile = expiry.smile_strikes();
        let knots = breakpoints(
            self.left,
            self.right,
            expiry.width,
            &active,
            max_intervals,
            coarse_body(expiry.width, &smile),
        );
        let knots = if shared_tree {
            resolve_smile(knots, &smile, max_intervals)
        } else {
            knots
        };
        let spans_atm = matches!(
            (knots.first(), knots.last()),
            (Some(&first), Some(&last)) if first > 0. && first < 1. && 1. < last && last.is_finite()
        );
        if knots.len() < 5 || !spans_atm || !knots.windows(2).all(|p| p[0] < p[1]) {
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

// A shared futures tree couples early exercise to the smile at preceding
// maturities. Give sparse two-sided strikes a local control so a price
// update need not move the whole unquoted wing.
fn resolve_smile(knots: Vec<f64>, strikes: &[f64], limit: usize) -> Vec<f64> {
    // Each strike can add at most one interval.
    if strikes.is_empty() || knots.windows(2).len() + strikes.len() > limit {
        return knots;
    }
    // Only refine isolated strikes, leaving the join cells unchanged.
    // Adjacent quotes are already covered by the grid's strike kernel.
    let cells = strikes
        .iter()
        .map(|s| {
            let x = s.exp();
            (knots.partition_point(|&k| k <= x), x)
        })
        .collect::<Vec<_>>();
    let mut refined = Vec::with_capacity(knots.len() + cells.len());
    let mut start = 0;
    for (j, &(i, strike)) in cells.iter().enumerate() {
        if i <= 1
            || i + 1 >= knots.len()
            || (j > 0 && cells[j - 1].0 + 1 >= i)
            || cells.get(j + 1).is_some_and(|next| next.0 <= i + 1)
        {
            continue;
        }
        // Keep the close pair centred as a quote crosses a knot. Reserve
        // a quarter of the smaller neighbouring span to avoid sliver cells.
        let nearest = if strike < knots[i - 1].midpoint(knots[i]) {
            i - 1
        } else {
            i
        };
        let mid = strike.midpoint(knots[nearest]);
        let gap = (mid - knots[nearest - 1]).min(knots[nearest + 1] - mid) / 4.;
        let span = (strike - knots[nearest]).abs().max(gap);
        refined.extend_from_slice(&knots[start..nearest]);
        // Rounding can collapse the pair or put it on a neighbour. Two
        // isolated strikes can also replace consecutive knots, so compare
        // with the actual preceding endpoint before spending an interval.
        let (lo, hi) = (mid - span / 2., mid + span / 2.);
        if refined.last().is_some_and(|&prev| prev < lo) && lo < hi && hi < knots[nearest + 1] {
            refined.extend([lo, hi]);
        } else {
            refined.push(knots[nearest]);
        }
        start = nearest + 1;
    }
    refined.extend_from_slice(&knots[start..]);
    refined
}

fn nested_joins(
    (earlier_left, earlier_right): (f64, f64),
    expiry: &ExpiryObservations,
    input_index: usize,
) -> Result<(f64, f64)> {
    let w = expiry.width;
    let mut left = -(2.5 * w).max(1.5 * w * w).clamp(0.45, 4.6);
    let mut right = (2.2 * w).clamp(0.45, 2.);
    for q in &expiry.rows {
        let k = q.x.ln();
        if !k.is_finite() {
            bail!(UnfoldError::invalid_input(format!(
                "invalid log strike at expiry {input_index}"
            )));
        }
        left = left.min(k - 0.12);
        right = right.max(k + 0.14);
    }
    let left = left.min(earlier_left);
    let right = right.max(earlier_right);
    // A finite strike can overflow after the wing margin. Validate the
    // joins before using the right endpoint to convert call elasticity.
    if !(left.exp() > 0. && right.exp().is_finite()) {
        bail!(UnfoldError::invalid_input(format!(
            "unrepresentable tail join at expiry {input_index}"
        )));
    }
    Ok((left, right))
}

const OUTER_STRIKES: usize = 8;

fn put_power(expiry: &ExpiryObservations, distance: f64) -> f64 {
    // Observations arrive in strike order. Numerically indistinguishable
    // strikes cannot support independent secants or implied widths.
    let mut puts = Vec::with_capacity(OUTER_STRIKES);
    for q in &expiry.rows {
        let Some(put) = q.otm_put else { continue };
        let p = put.midpoint().value();
        let k = q.x.ln();
        if p.is_finite()
            && p > 0.
            && puts
                .last()
                .is_none_or(|&(prev, _, _)| k - prev > LOG_STRIKE_TOLERANCE)
        {
            puts.push((k, q.x, put));
        }
        if puts.len() == OUTER_STRIKES {
            break;
        }
    }
    let prices = puts
        .iter()
        .map(|&(k, _, put)| {
            (
                k,
                log_price_ratio(put.midpoint().value(), expiry.premium_scale),
            )
        })
        .collect::<Vec<_>>();
    let Some(power) = median_log_slope(&prices) else {
        // Too few puts for a robust slope. Broaden the flat reference only
        // when at least two distinct strikes support the wider smile.
        let mut widths = puts
            .iter()
            .map(|&(_, x, put)| {
                implied_s_from_time_value(x, put.midpoint().value() / expiry.premium_scale)
            })
            .filter(|w| w.is_finite() && *w > expiry.width)
            .collect::<Vec<_>>();
        widths.sort_unstable_by(|a, b| b.total_cmp(a));
        let width = widths.get(1).copied().unwrap_or(expiry.width);
        let reference = tail_elasticity(distance, width);
        let [(k, x, outer), (_, y, inner), ..] = puts.as_slice() else {
            return reference;
        };
        // A secant across flat-volatility prices is naturally shallower
        // than the derivative farther out at the join. Keep the reference
        // if the spreads admit a price ratio at least as steep as Black's.
        let flat = |strike| {
            black_price(
                crate::OptionKind::Put,
                1.,
                strike,
                1.,
                width,
                expiry.premium_scale,
            )
        };
        let flat_outer = flat(*x);
        // Overlapping spreads do not establish a rise. Convex puts
        // through zero also require P/K to increase with strike.
        let (a, b) = (prices[0], prices[1]);
        let secant = (b.1 - a.1) / (b.0 - a.0);
        if secant <= 1.
            || outer.ask.value() >= inner.bid.value()
            || (flat_outer > 0. && outer.bid.value() / inner.ask.value() <= flat_outer / flat(*y))
        {
            return reference;
        }
        // The outer strike can be on a curved wing even if the third
        // strike already belongs to the body.
        let mut bound = secant;
        if prices.len() >= 3 && *k < -expiry.width {
            let edge = outer_log_slope(&prices[..3]);
            if edge > 1. {
                bound = bound.min(edge);
            }
        }
        return reference.min(bound);
    };
    // Measure the edge where the data end. Require a full secant
    // outside the central width before extrapolating the wing.
    if prices.len() >= 7 && prices[1].0 < -expiry.width {
        return power.min(outer_log_slope(&prices[..7]));
    }
    // The body can be much steeper than the edge. With three outer puts,
    // at least one pair survives a single bad quote. The steepest secant
    // bounds every such pair (longer secants average adjacent slopes).
    if prices.len() >= 3 && prices[2].0 < -expiry.width {
        let steepest = prices[..3]
            .windows(2)
            .map(|p| (p[1].1 - p[0].1) / (p[1].0 - p[0].0))
            .fold(f64::NEG_INFINITY, f64::max);
        return power.min(steepest);
    }
    power
}

// Fit a quadratic in log price vs log strike to each triple, evaluating
// its derivative at the outermost strike. Seven is the smallest sample
// where a bad quote affects fewer than half the triples (15 of 35).
fn outer_log_slope(prices: &[(f64, f64)]) -> f64 {
    let edge = prices[0].0;
    let mut slopes = Vec::with_capacity(35);
    for (i, &(x, y)) in prices.iter().enumerate() {
        for (j, &(u, v)) in prices.iter().enumerate().skip(i + 1) {
            let outer = (v - y) / (u - x);
            for &(a, b) in &prices[j + 1..] {
                // A quadratic's secants are derivatives at their midpoints.
                let inner = (b - v) / (a - u);
                slopes.push(outer + (inner - outer) * ((edge - x) + (edge - u)) / (a - x));
            }
        }
    }
    median(&mut slopes)
}

// Beyond the last informative spread, bid-only calls can rule out a
// fast exponential extrapolation without providing midpoint estimates.
// Require two distinct bids to support a slower rate so a single stale
// quote cannot stretch the tail.
fn bid_decay_bound(quotes: &[Observation], width: f64) -> Option<f64> {
    let index = quotes.iter().rposition(|q| q.otm_call.is_some())?;
    let anchor = &quotes[index];
    let start = anchor.x.ln();
    if start <= width {
        return None;
    }
    let ask = anchor.otm_call?.ask.value();
    let mut first = f64::INFINITY;
    let mut second = f64::INFINITY;
    let mut last = start;
    for q in &quotes[index + 1..] {
        let Some(bid) = q.call_bid_only else { continue };
        let k = q.x.ln();
        let drop = log_price_ratio(ask, bid.value());
        // As for two-sided calls, exclude signals flatter than inverse strike.
        if k - last > LOG_STRIKE_TOLERANCE && drop > k - start {
            let rate = drop / (q.x - anchor.x);
            second = second.min(first.max(rate));
            first = first.min(rate);
            last = k;
        }
    }
    second.is_finite().then_some(second)
}

fn call_elasticity(quotes: &[Observation], width: f64, premium_scale: f64) -> Option<f64> {
    const MAX_SAMPLE: usize = 32;

    let mut wing = Vec::new();
    for q in quotes.iter().rev() {
        let Some(call) = q.otm_call else { continue };
        let k = q.x.ln();
        if k <= width {
            break;
        }
        let y = log_price_ratio(call.midpoint().value(), premium_scale);
        if y.is_finite()
            && wing
                .last()
                .is_none_or(|&(prev, _, _)| prev - k > LOG_STRIKE_TOLERANCE)
        {
            wing.push((k, y, call));
        }
    }

    // Keep the local estimate on decaying wings. A tick floor can obscure
    // the decline, so widen until the inner bid clears either outer ask.
    // One inflated ask should not force the window into the body.
    let mut n = OUTER_STRIKES.min(wing.len());
    loop {
        if n <= OUTER_STRIKES
            || n == wing.len()
            || wing[n - 1].2.bid.value() > wing[0].2.ask.value().min(wing[1].2.ask.value())
        {
            // Bound the number of pairwise slopes, retaining both endpoints.
            let count = n.min(MAX_SAMPLE);
            let prices = (0..count)
                .map(|i| {
                    let j = if n <= MAX_SAMPLE {
                        i
                    } else {
                        i * (n - 1) / (MAX_SAMPLE - 1)
                    };
                    (wing[j].0, wing[j].1)
                })
                .collect::<Vec<_>>();
            // A fall faster than inverse strike gives integrable calls.
            let slope = median_log_slope(&prices)?;
            if slope < -1. {
                return Some(-slope);
            }
        }
        if n == wing.len() {
            return None;
        }
        n = (2 * n).min(wing.len());
    }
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
pub(super) fn tail_elasticity(k: f64, width: f64) -> f64 {
    debug_assert!(k > 0. && width > 0.);
    let z = k / width - width / 2.;
    // Mills ratio N(-z)/n(z) cancels the common tiny normal density. At
    // z > 26 the leading asymptote is enough even for far OTM short expiries.
    if z > 26. {
        return 1. + z / width;
    }
    // At very large extrapolated widths the first Mills ratio can overflow.
    // For z < -26 the second is negligible and the quotient rounds to one.
    if z < -26. {
        return 1.;
    }
    // Even with |z| <= 26, the exponential can overflow at z + width.
    let mills = |u: f64| {
        let x = u * FRAC_1_SQRT_2;
        if x >= 0. {
            erfcx(x)
        } else {
            (u * u / 2.).exp() * libm::erfc(x)
        }
    };
    let m = mills(z);
    m / (m - mills(z + width))
}

fn breakpoints(
    left: f64,
    right: f64,
    width: f64,
    strikes: &[f64],
    max_intervals: usize,
    coarse: bool,
) -> Vec<f64> {
    // Invert a mixture of three cumulative counts. A continuous kernel
    // around each distinct strike (one quarter width) keeps adjacent quotes
    // from generating coincident knots. The central component still resolves
    // a short expiry when its group spans many multiples of its own width.
    // Beyond two cells per distinct strike additional free controls
    // mostly resolve roundoff in the roughness penalty on sparse books.
    // Keep a base mesh for the unquoted body and the two analytic joins.
    // With a disconnected wing the strike kernel spends knots on
    // isolated quotes. A two-width central kernel resolves the shoulders
    // while keeping the same share for coverage of the delivery.
    let intervals = if coarse {
        max_intervals
    } else {
        (16 + 2 * strikes.len()).min(max_intervals)
    };
    let smooth = |z: f64| z / (1. + z * z).sqrt();

    let count = |k: f64| {
        let wing = (k - left) / (right - left);
        if coarse {
            return 10. * wing + 19. * smooth(k / (2. * width));
        }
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

// Require at least one sample per width across the six-width body.
// A gap as wide as that whole body disconnects a wing, and a central
// interval of half a width or more undersamples one-width features.
pub(super) fn coarse_body(w: f64, strikes: &[f64]) -> bool {
    strikes.windows(2).any(|p| p[1] - p[0] > 6. * w)
        && strikes.iter().filter(|&&k| k.abs() < 3. * w).count() >= 6
        && strikes.iter().filter(|&&k| k.abs() <= w).count() <= 4
        && strikes
            .windows(2)
            .any(|p| p[0] <= 0. && p[1] >= 0. && p[1] - p[0] >= 0.5 * w)
}

#[cfg(test)]
mod tests;
