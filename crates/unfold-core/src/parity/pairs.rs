// Copyright 2027 Everett Labs Developers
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

//! Prepare the linear carry fit in contract units. A two-sided pair gives
//! C_bid - P_ask ≤ A - D K ≤ C_ask - P_bid. The joint fit scales these
//! intervals only after filtering and estimating the reference forwards.

use std::collections::HashMap;

use exn::bail;

use crate::contract::ContractSpec;
use crate::contract::OptionKind;
use crate::ir::chain::DeliverySlice;
use crate::ir::chain::PreparedChain;
use crate::ir::chain::RawPrice;
use crate::ir::chain::RawSpread;
use crate::ir::chain::Row;
use crate::ir::chain::StrikePair;
use crate::parity::config::CarryConfig;
use crate::support::error::Result;
use crate::support::error::ResultContextExt;
use crate::support::error::UnfoldError;
use crate::support::numerics::median;
use crate::support::numerics::percentile_sorted;
use crate::support::numerics::smoothstep;

pub(super) fn active_pairs(pairs: &[Interval]) -> impl Iterator<Item = &Interval> + Clone {
    pairs.iter().filter(|p| p.is_active())
}

/// Representative per-leg tick for comparisons across active strikes.
pub(super) fn slice_tick(pairs: &[Interval]) -> f64 {
    sample_median(active_pairs(pairs).map(|p| 0.5 * p.pair_tick))
}

/// Reference discount for the published forward screen and the futures QP prior.
pub(super) fn futures_discount_prior(spec: ContractSpec, t: f64) -> f64 {
    if spec.is_futures_style_margin() {
        1.0
    } else {
        (-0.02 * t).exp()
    }
}

pub(super) fn collect_with(
    chain: &PreparedChain<'_>,
    cfg: &CarryConfig,
    paired_only: bool,
) -> Result<ParityData> {
    let screens: Vec<_> = chain
        .expiries
        .iter()
        .enumerate()
        .map(|(j, expiry)| {
            let bounds =
                cfg.discount_bounds(chain.spec, expiry.maturity, expiry.public_forward.is_some());
            DiscountScreen::new(chain, j, bounds)
        })
        .collect();
    let references = initial_references(chain, &screens)?;
    // Without another expiry there is no independent observation of
    // spot. Use a supplied spot exactly at the exercise boundary.
    let spot_prior = chain
        .spot_ref
        .filter(|_| chain.spec.is_american() && !chain.spec.is_futures());
    let fixed_spot = spot_prior.filter(|_| chain.expiries.len() == 1);
    let mut slices = Vec::with_capacity(chain.expiries.len());
    let mut estimates = Vec::with_capacity(chain.expiries.len());

    for (j, expiry) in chain.expiries.iter().enumerate() {
        let reference = references[j];
        let screen = &screens[j];
        let published = expiry.public_forward.map(|price| ForwardAnchor {
            price,
            weight: futures_weight(price, reference.price(), screen),
        });
        let (slice, forward) = ParitySlice::from_screen(chain, screen, reference, published);
        let active = active_pairs(&slice.pairs);
        let near = |d| near_forward(active.clone().filter_map(|p| p.observed(d)));
        let alternate =
            (slice.overlap_discount != screen.discount).then_some(slice.overlap_discount);
        let estimate = forward
            .or_else(|| near(screen.discount))
            .or_else(|| published.filter(ForwardAnchor::is_active).map(|a| a.price))
            .or_else(|| alternate.and_then(near))
            .or_else(|| edge_reference(active, screen.max_discount, chain.spot_ref));
        estimates.push(estimate);
        slices.push(slice);
    }

    let spot_scale = if chain.spec.is_futures() {
        // Rebuild each delivery after screening. The raw seed may
        // have come from a rejected quote.
        let mut references = futures_references(chain, &estimates)?;
        for group in chain.calendar.groups() {
            let ForwardReference::SpotFallback(spot) = references[group.first_expiry()] else {
                continue;
            };
            if group
                .expiries()
                .iter()
                .any(|&j| slices[j].has_observation())
            {
                for &j in group.expiries() {
                    references[j] = ForwardReference::SpotAnchor(spot);
                }
            }
        }
        for (j, (slice, reference)) in slices.iter_mut().zip(references).enumerate() {
            if let ForwardReference::SpotFallback(_) = reference {
                // An expiry with only impossible pairs needs a real anchor
                // from its delivery, even though no pairs survived.
                let all_impossible = screens[j].pairs.is_empty() && screens[j].impossible;
                if all_impossible {
                    let group = chain.calendar.group_of(j);
                    bail!(
                        UnfoldError::insufficient_quotes(format!(
                            "{}: no active pair supports a positive forward",
                            group.display_name()
                        ))
                        .with_expiry_indices([chain.expiries[j].input_index])
                    );
                }
            }
            slice.reference = reference;
        }
        // Futures have no spot or dividends. Leave those auxiliary
        // columns in solver units.
        1.0
    } else {
        let mut anchors: Vec<_> = estimates.iter().flatten().copied().collect();
        if let Some(spot) = spot_prior.filter(|_| anchors.is_empty()) {
            for slice in slices.iter_mut().filter(|s| s.has_observation()) {
                anchors.push(spot);
                slice.reference = ForwardReference::SpotAnchor(spot);
            }
        }
        for (slice, estimate) in slices.iter_mut().zip(estimates) {
            if let (ForwardReference::Spot { forward, .. }, Some(price)) =
                (&mut slice.reference, estimate)
            {
                *forward = price;
            }
        }
        price_scale(&mut anchors)?
    };
    Ok(ParityData {
        exercise_bounds: exercise_bounds(chain, &slices),
        exercise_windows: exercise_windows(chain, &slices, paired_only),
        slices,
        spot_scale,
        fixed_spot,
    })
}

/// All feasible differences between two same-stage spreads, in contract units.
#[derive(Clone, Copy)]
pub(super) struct PriceDifference {
    pub(super) bid: f64,
    pub(super) ask: f64,
}

impl PriceDifference {
    pub(super) fn between(left: RawSpread, right: RawSpread) -> Self {
        let (bid, ask) = left.difference_bounds(right);
        Self { bid, ask }
    }

    pub(super) fn width(self) -> f64 {
        self.ask - self.bid
    }
}

pub(super) struct ParityData {
    pub(super) slices: Vec<ParitySlice>,
    pub(super) spot_scale: f64,
    pub(super) fixed_spot: Option<f64>,
    pub(super) exercise_bounds: Vec<(f64, f64, f64)>,
    pub(super) exercise_windows: Vec<ExerciseWindow>,
}

impl ParityData {
    pub(super) fn prepaid_scale(&self, j: usize) -> f64 {
        match self.slices[j].reference {
            ForwardReference::Spot { .. } => self.spot_scale,
            ForwardReference::Observed { delivery_scale, .. } => delivery_scale,
            ForwardReference::SpotAnchor(spot) | ForwardReference::SpotFallback(spot) => spot,
        }
    }
}

pub(super) struct ParitySlice {
    pub(super) pairs: Vec<Interval>,
    precision_cap: f64,
    cap_support: f64,
    pub(super) discount_bounds: (f64, f64),
    overlap_discount: f64,
    pub(super) reference: ForwardReference,
    pub(super) published: Option<ForwardAnchor>,
}

impl ParitySlice {
    /// Limit a finer pair’s precision only to the extent other strikes agree.
    pub(super) fn width_floor(&self, pair_tick: f64) -> f64 {
        pair_tick + self.cap_support * (self.precision_cap - pair_tick).max(0.0)
    }

    pub(super) fn has_overlap(&self) -> bool {
        let (lower, upper) = prepaid_bounds(&self.pairs, self.overlap_discount);
        lower <= upper
    }

    /// A generic rate prior should not pull a clean publication out of
    /// its spreads. At fixed F each non-ATM pair brackets D = (C-P)/(F-K).
    pub(super) fn discount_prior(&self, prior: f64) -> f64 {
        let Some(anchor) = self.published.filter(ForwardAnchor::is_active) else {
            return prior;
        };
        let (mut lower, mut upper) = self.discount_bounds;
        for p in active_pairs(&self.pairs) {
            let (a, b) = implied_discounts(
                anchor.price - p.strike,
                p,
                self.discount_bounds,
                self.width_floor(p.pair_tick),
                p.reliability,
            );
            lower = lower.max(a);
            upper = upper.min(b);
        }
        let projected = project_discount(prior, lower, upper);
        prior + (anchor.weight / FULL_WEIGHT) * (projected - prior)
    }

    pub(super) fn forward_anchor(&self) -> Option<ForwardAnchor> {
        match self.reference {
            ForwardReference::Spot { .. } => None,
            ForwardReference::Observed { .. } => self.published.filter(ForwardAnchor::is_active),
            ForwardReference::SpotAnchor(price) | ForwardReference::SpotFallback(price) => {
                Some(ForwardAnchor {
                    price,
                    weight: FULL_WEIGHT,
                })
            }
        }
    }

    fn has_observation(&self) -> bool {
        active_pairs(&self.pairs).next().is_some() || self.published.is_some_and(|a| a.is_active())
    }
}

pub(super) const FULL_WEIGHT: f64 = 5000.0;

#[derive(Clone, Copy)]
pub(super) struct ForwardAnchor {
    pub(super) price: f64,
    pub(super) weight: f64,
}

impl ForwardAnchor {
    fn is_active(&self) -> bool {
        self.weight > 0.0
    }
}

#[derive(Clone, Copy)]
pub(super) struct Interval {
    pub(super) pair_tick: f64,
    pub(super) strike: f64,
    pub(super) lower: Option<f64>,
    pub(super) upper: Option<f64>,
    pub(super) midpoint: Option<f64>,
    pub(super) spread: f64,
    pub(super) uncertainty: f64,
    pub(super) risk: f64,
    pub(super) time_value: f64,
    pub(super) reliability: f64,
}

impl Interval {
    fn is_active(&self) -> bool {
        self.reliability > 0.0
    }

    // Unbounded ends participate in intersections but never generate sweep edges.
    fn lo(&self) -> f64 {
        self.lower.unwrap_or(f64::NEG_INFINITY)
    }

    fn hi(&self) -> f64 {
        self.upper.unwrap_or(f64::INFINITY)
    }

    fn prepaid(&self, discount: f64) -> Option<f64> {
        self.midpoint.map(|m| m + discount * self.strike)
    }

    fn observed(&self, d: f64) -> Option<(f64, f64)> {
        Some((self.strike, self.midpoint? / d))
    }
}

impl ParitySlice {
    /// A dividend shifts all prepaid prices together. Only disagreement
    /// within the same expiry can reduce a pair's influence.
    fn from_screen(
        chain: &PreparedChain<'_>,
        screen: &DiscountScreen,
        reference: ForwardReference,
        published: Option<ForwardAnchor>,
    ) -> (Self, Option<f64>) {
        Self {
            pairs: select_pairs(chain, reference, published, screen),
            precision_cap: 0.0,
            cap_support: 0.0,
            discount_bounds: screen.bounds,
            overlap_discount: screen.discount,
            reference,
            published,
        }
        .screen(screen.uncertainty)
    }

    fn screen(mut self, uncertainty: f64) -> (Self, Option<f64>) {
        let pairs = &self.pairs;
        // A one-sided quote constrains feasibility and is checked against the
        // winning region, but has no centre and cannot vote for a parity line.
        let voters: Vec<_> = (0..pairs.len())
            .filter(|&i| pairs[i].midpoint.is_some())
            .collect();
        let n = voters.len();
        // Any two of three points can define a line and accuse the third.
        if n <= 3 {
            return (self, None);
        }
        let tick = sample_median(voters.iter().map(|&i| 0.5 * pairs[i].pair_tick));
        let discount = self.overlap_discount;
        let (lower, upper) = prepaid_bounds(pairs, discount);
        let (separation, gaps, support) = if lower <= upper {
            (lower - upper, Vec::new(), 1.0)
        } else {
            let (candidate, gaps, support) =
                consensus_gaps(pairs, &voters, discount, self.discount_bounds, tick);
            self.overlap_discount = candidate;
            let (a, b) = prepaid_bounds(pairs, candidate);
            ((lower - upper).min(a - b), gaps, support)
        };
        if gaps.is_empty() {
            let forward = self.estimate(discount, separation, tick, None);
            return (self, forward);
        }
        // Record which quotes define the screening line. Dropping distant
        // outliers need not move its centre if those quotes both survive.
        let mut ranked: Vec<(usize, f64)> = voters
            .iter()
            .filter_map(|&i| Some((i, pairs[i].prepaid(discount)?)))
            .collect();
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
        let m = ranked.len();
        let [(i_lo, a), (i_hi, b)] = [ranked[(m - 1) / 2], ranked[m / 2]];
        let middle = [i_lo, i_hi];
        let prepaid = a.midpoint(b);
        let mut widths: Vec<_> = voters.iter().map(|&i| pairs[i].spread).collect();
        let typical = median(&mut widths).max(2.0 * tick);
        self.precision_cap = (0.5 * percentile_sorted(&widths, 25.0)).max(2.0 * tick);
        self.cap_support = support;

        let (distances, resolution) =
            self.screening_distances(&voters, gaps, discount, prepaid, typical, tick);
        let centre = pairs[voters[(n - 1) / 2]]
            .strike
            .midpoint(pairs[voters[n / 2]].strike);
        for (i, distance) in distances.into_iter().enumerate() {
            let p = &self.pairs[i];
            let distance = distance.min(separation);
            let allowance = uncertainty * (p.strike - centre).abs();
            // Only a potential outlier needs to consult other strikes.
            if distance <= allowance {
                continue;
            }
            let group = p.prepaid(discount).map_or(0., |value| {
                group_support(&self.pairs, value, discount, centre, typical, tick)
            });
            let excess = distance - group * 2.0 * typical - allowance;
            self.pairs[i].reliability = 1.0 - support * smoothstep(excess, 0.0, resolution);
        }
        let pilot = middle
            .into_iter()
            .all(|i| self.pairs[i].is_active())
            .then_some(prepaid);
        let forward = self.estimate(discount, separation, tick, pilot);
        (self, forward)
    }

    fn estimate(
        &self,
        discount: f64,
        separation: f64,
        tick: f64,
        pilot: Option<f64>,
    ) -> Option<f64> {
        let mut active = active_pairs(&self.pairs)
            .filter(|p| p.midpoint.is_some())
            .peekable();
        active.peek()?;
        let near = if matches!(self.reference, ForwardReference::Spot { .. }) && separation < tick {
            near_forward(active.clone().filter_map(|p| p.observed(1.)))
        } else {
            None
        };
        if separation <= 0.0 && near.is_some() {
            return near;
        }
        let prepaid =
            pilot.unwrap_or_else(|| sample_median(active.filter_map(|p| p.prepaid(discount))));
        let price = prepaid / discount;
        (price.is_finite() && price > 0.0).then(|| {
            near.map_or(price, |local| {
                local + smoothstep(separation, 0.0, tick) * (price - local)
            })
        })
    }

    /// A tilted line can just graze wide spreads. For those pairs, blend
    /// in the distance to the median line if a strict majority supports it.
    fn screening_distances(
        &self,
        voters: &[usize],
        mut gaps: Vec<f64>,
        discount: f64,
        prepaid: f64,
        typical: f64,
        tick: f64,
    ) -> (Vec<f64>, f64) {
        let pairs = &self.pairs;
        let n = voters.len();
        let margin = |p: &Interval| {
            let mid = prepaid - discount * p.strike;
            (mid - p.lo()).min(p.hi() - mid)
        };
        let mut margins: Vec<_> = voters.iter().map(|&i| margin(&pairs[i])).collect();
        let (_, inside, _) = margins.select_nth_unstable_by((n - 1) / 2, f64::total_cmp);
        let confidence = smoothstep(*inside, 0.0, 2.0 * tick);
        let deviation = sample_median(
            pairs
                .iter()
                .filter_map(|p| Some((p.prepaid(discount)? - prepaid).abs())),
        );
        let resolution = (0.5 * deviation).max(2.0 * tick);

        // Limit extra disagreement to the slope change across the grid.
        // At fixed D a member of the winning overlap keeps full weight.
        let tilt = (self.overlap_discount - discount).abs()
            * (pairs[voters[n - 1]].strike - pairs[voters[0]].strike);
        for (gap, p) in gaps.iter_mut().zip(pairs) {
            let broad = smoothstep(p.spread, 0.5 * typical, typical);
            let central_gap = (-margin(p) - deviation).min(tilt.max(*gap));
            *gap += confidence * broad * (central_gap - *gap);
        }
        (gaps, resolution)
    }
}

// A deep call exercised just before a payment and a deep put exercised
// just after it can both stop gaining value with maturity. When the
// opposite rights have only offers, ordinary parity sees only one edge.
pub(super) struct ExerciseWindow {
    pub(super) spot: f64,
    pub(super) expiry: usize,
    pub(super) call: ExerciseWing,
    pub(super) put: ExerciseWing,
    pub(super) confidence: f64,
}

pub(super) struct ExerciseWing {
    pub(super) strike: f64,
    pub(super) interval: RawSpread,
    pub(super) mid: RawPrice,
    pub(super) noise: f64,
    support: f64,
}

#[derive(Clone, Copy)]
pub(super) enum ForwardReference {
    Spot {
        forward: f64,
    },
    /// Parity or a publication from this futures delivery.
    Observed {
        forward: f64,
        delivery_scale: f64,
    },
    /// A spot prior resolves the unbounded side of a one-sided book.
    SpotAnchor(f64),
    /// No usable observation anywhere in this delivery.
    SpotFallback(f64),
}

impl ForwardReference {
    pub(super) fn price(self) -> f64 {
        match self {
            Self::Spot { forward, .. }
            | Self::Observed { forward, .. }
            | Self::SpotAnchor(forward)
            | Self::SpotFallback(forward) => forward,
        }
    }
}

/// At fixed F, varying D across its legal range moves C-P by |F-K| (hi-lo).
/// Fade the constraint back to the full range when this falls below the
/// resolution of the pair, including for point quotes near the money.
fn implied_discounts(
    distance: f64,
    spread: &Interval,
    (lo, hi): (f64, f64),
    width_floor: f64,
    reliability: f64,
) -> (f64, f64) {
    let leverage = distance.abs() * (hi - lo);
    let weight = reliability * smoothstep(leverage, 0.0, spread.spread.max(width_floor));
    if weight == 0.0 {
        return (lo, hi);
    }

    let a = project_discount(spread.lo() / distance, lo, hi);
    let b = project_discount(spread.hi() / distance, lo, hi);
    (lo + weight * (a.min(b) - lo), hi + weight * (a.max(b) - hi))
}

/// At a fixed discount all active intervals must share some A >= 0.
fn prepaid_bounds(pairs: &[Interval], discount: f64) -> (f64, f64) {
    let (mut lower, mut upper) = (0.0_f64, f64::INFINITY);
    for p in active_pairs(pairs) {
        let offset = discount * p.strike;
        lower = lower.max(p.lo() + offset);
        upper = upper.min(p.hi() + offset);
    }

    (lower, upper)
}

// Ordering the endpoints even after they cross keeps the projection continuous.
fn project_discount(discount: f64, lower: f64, upper: f64) -> f64 {
    discount.clamp(lower.min(upper), lower.max(upper))
}

/// If there is no exact majority, find the least widening that brings
/// one together. One tick on either side closes a two-tick separation.
fn consensus_gaps(
    pairs: &[Interval],
    voters: &[usize],
    d: f64,
    bounds: (f64, f64),
    tick: f64,
) -> (f64, Vec<f64>, f64) {
    let sweep = |padding| overlap_gaps(pairs, voters, d, bounds, padding);
    let (padding, winner) = if let Some(exact) = sweep(0.0) {
        (0.0, exact)
    } else {
        let Some(mut nearest) = sweep(tick) else {
            return (d, Vec::new(), 0.0);
        };
        // Bisect in ticks so the tolerance cannot underflow on a tiny tick.
        let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
        while hi - lo > 1e-9 {
            let mid = hi.midpoint(lo);
            if let Some(overlap) = sweep(mid * tick) {
                hi = mid;
                nearest = overlap;
            } else {
                lo = mid;
            }
        }
        (hi * tick, nearest)
    };
    let (discount, mut gaps, depth) = winner;
    // A tiny quote change can switch the winner between distant regions.
    // Cap exclusion by the extra separation needed to match the winning
    // count. Widening both ends closes twice the padding in price units.
    if !gaps.is_empty() {
        let rivals = majority_padding(pairs, voters, discount, depth);
        for (gap, needed) in gaps.iter_mut().zip(rivals) {
            if *gap > 0.0 {
                *gap = gap.min(2.0 * (needed - padding));
            }
        }
    }

    (discount, gaps, 1.0 - smoothstep(padding, 0.0, tick))
}

/// At the chosen discount, how much widening would let each pair join
/// an equally large majority? For each possible largest lower bound, take its
/// highest attainable common upper bound, then include the pair itself.
fn majority_padding(pairs: &[Interval], voters: &[usize], discount: f64, depth: usize) -> Vec<f64> {
    let bands: Vec<_> = pairs
        .iter()
        .map(|p| {
            let offset = discount * p.strike;
            (p.lo() + offset, p.hi() + offset)
        })
        .collect();
    let mut padding = vec![f64::INFINITY; pairs.len()];
    let mut upper = Vec::with_capacity(voters.len());
    let rank = depth - 1;
    for &(edge, _) in &bands {
        upper.clear();
        upper.extend(voters.iter().filter_map(|&i| {
            let (lo, hi) = bands[i];
            (lo <= edge).then_some(hi)
        }));
        if upper.len() <= rank {
            continue;
        }
        let (_, limit, _) = upper.select_nth_unstable_by(rank, |x, y| y.total_cmp(x));
        for (needed, &(lo, hi)) in padding.iter_mut().zip(&bands) {
            if lo <= edge {
                let common = hi.min(*limit);
                // Close the gap symmetrically and keep A nonnegative.
                *needed = needed.min((0.5 * (edge - common)).max(-common));
            }
        }
    }

    padding
}

/// A feasible region has vertices on A = 0 or an edge A = b + D K.
/// Every other quote covers a single interval of D on that edge.
/// Sweep those intervals in O(n² log n), counting entries before exits
/// so touching quotes still agree.
fn overlap_gaps(
    pairs: &[Interval],
    voters: &[usize],
    d: f64,
    bounds: (f64, f64),
    padding: f64,
) -> Option<(f64, Vec<f64>, usize)> {
    // Form A bounds exactly as prepaid_bounds does. Sweeping changes in D
    // avoids dividing tiny differences between coincident point quotes.
    let (lo, hi) = (bounds.0 - d, bounds.1 - d);
    let mut overlap: f64 = 0.0;
    let bands: Vec<_> = pairs
        .iter()
        .map(|p| {
            let offset = d * p.strike;
            (
                p.strike,
                p.lo() + offset - padding,
                p.hi() + offset + padding,
            )
        })
        .collect();
    let mut winners = Vec::new();
    let mut events = Vec::with_capacity(2 * voters.len());
    let majority = voters.len() / 2 + 1;
    let mut best = 0;
    let mut gaps = Vec::new();
    let edges = voters.iter().flat_map(|&i| {
        let (k, l, h) = bands[i];
        [(k, l), (k, h)]
    });
    for (strike, b) in edges.filter(|(_, b)| b.is_finite()).chain([(0.0, 0.0)]) {
        events.clear();
        let start = if strike == 0.0 {
            lo
        } else {
            lo.max(-b / strike)
        };
        for &i in voters {
            let (k, lower, upper) = bands[i];
            let dk = strike - k;
            let (from, to) = if dk == 0.0 {
                (start, hi)
            } else {
                let a = (lower - b) / dk;
                let c = (upper - b) / dk;
                (start.max(a.min(c)), hi.min(a.max(c)))
            };
            if from <= to {
                events.push((from, false));
                events.push((to, true));
            }
        }
        if events.len() < 2 * best.max(majority) {
            continue;
        }
        // At the screening discount, +0 and -0 denote the same point.
        events.sort_unstable_by(
            |(a, x), (b, y)| {
                if a == b { x.cmp(y) } else { a.total_cmp(b) }
            },
        );
        let mut depth = 0;
        let mut peak = best.max(majority);
        winners.clear();
        let mut start = lo;
        for &(d, exit) in &events {
            if !exit {
                start = d;
                depth += 1;
                continue;
            }
            // Only a run ending here can attain the maximum depth.
            if depth > peak {
                winners.clear();
                peak = depth;
            }
            if depth == peak {
                winners.push((start, d));
            }
            depth -= 1;
        }
        if winners.is_empty() {
            continue;
        }
        // Choose the nearest point from disjoint tied regions, never
        // interpolating through a region with too little support.
        let nearest = |d: f64| {
            let j = winners.partition_point(|&(_, end)| end < d);
            let Some(&(right, _)) = winners.get(j) else {
                return winners[j - 1].1;
            };
            if j > 0 && d - winners[j - 1].1 < right - d {
                winners[j - 1].1
            } else {
                right.max(d)
            }
        };
        let trial = nearest(0.0);
        if peak == pairs.len() {
            return Some((d + trial, Vec::new(), peak));
        }
        if peak > best || trial.abs() < overlap.abs() {
            overlap = trial;
        }
        if peak > best {
            gaps = vec![f64::INFINITY; pairs.len()];
            best = peak;
        }
        for (gap, &(k, lower, upper)) in gaps.iter_mut().zip(&bands) {
            let dk = strike - k;
            let value = if dk == 0.0 {
                b
            } else {
                b + dk * nearest((0.5 * (lower + upper) - b) / dk)
            };
            *gap = gap.min((lower - value).max(value - upper));
        }
    }

    (best > 0).then_some((d + overlap, gaps, best))
}

/// Two strikes alone can define a spurious line. A common shift needs
/// at least three agreeing strikes spanning both sides of the centre.
fn group_support(
    pairs: &[Interval],
    prepaid: f64,
    discount: f64,
    centre: f64,
    typical: f64,
    tick: f64,
) -> f64 {
    let (mut left, mut right, mut votes) = (0.0_f64, 0.0_f64, 0.0_f64);
    for p in pairs {
        let Some(value) = p.prepaid(discount) else {
            continue;
        };
        let vote = 1.0 - smoothstep((prepaid - value).abs(), 0.0, 2.0 * tick);
        let offset = discount * (p.strike - centre);
        left = left.max(vote * smoothstep(-offset, 0.0, typical));
        right = right.max(vote * smoothstep(offset, 0.0, typical));
        votes += vote;
    }

    left.min(right).min(smoothstep(votes, 2.0, 3.0))
}

fn exercise_windows(
    chain: &PreparedChain<'_>,
    slices: &[ParitySlice],
    paired_only: bool,
) -> Vec<ExerciseWindow> {
    if chain.expiries.len() < 3 || !chain.spec.is_american() || chain.spec.is_futures() {
        return Vec::new();
    }

    let Some(spot) = chain.spot_ref else {
        return Vec::new();
    };
    let books: Vec<_> = chain
        .expiry_rows()
        .map(|range| {
            chain.rows[range]
                .iter()
                .filter(|r| r.kind.intrinsic(spot, r.strike) > 0. && r.raw_spread().is_some())
                .filter(|r| !paired_only || chain.has_parity_pair(r))
                .map(|r| (r.strike.to_bits(), r))
                .collect::<HashMap<_, _>>()
        })
        .collect();
    let mut windows = Vec::new();
    for (i, books) in books.windows(3).enumerate() {
        let expiry = i + 1;
        let slice = &slices[expiry];
        let (lo, hi) = slice.discount_bounds;
        let wing = |kind, discount| exercise_wing(chain, i, books, slices, spot, kind, discount);
        // C = S - D Kc and P = D Kp - S + PV at the payment date.
        let Some(call) = wing(OptionKind::Call, None) else {
            continue;
        };
        let discount = (spot - call.mid.0) / call.strike;
        if discount < lo || discount > hi {
            continue;
        }
        let Some(put) = wing(OptionKind::Put, Some(discount)) else {
            continue;
        };
        let pv = put.mid.0 + spot - discount * put.strike;
        let confidence = call.support * put.support;
        if discount > 0. && pv > 0. && confidence > 0. {
            windows.push(ExerciseWindow {
                spot,
                expiry,
                call,
                put,
                confidence,
            });
        }
    }

    windows
}

// Overlapping spreads agree. Only a gap beyond the executable interval
// counts against a vertical or the persistence of an exercise price.
fn agreement(gap: PriceDifference, expected: f64, tick: f64) -> f64 {
    let outside = (gap.bid - expected).max(expected - gap.ask);
    1. - smoothstep(outside, 0., tick)
}

// Check whether `row` has a zero-bid opposite quote. When `row.opposite` is
// absent (`None`), rule out a random feed gap whenever any listed opposite-right
// quote on `expiry` proves positive opposite value at `row.strike` by strike
// monotonicity (`step == 0`) or vertical spread bound.
fn allows_exercise(chain: &PreparedChain<'_>, expiry: usize, row: &Row, max_d: f64) -> bool {
    if let Some(i) = row.opposite {
        return chain.rows[i].bid.is_none();
    }
    let rows = &chain.rows[chain.expiries[expiry].rows.clone()];
    !rows.iter().any(|q| {
        q.kind != row.kind
            && q.bid.is_some_and(|b| {
                let step = q.kind.intrinsic(row.strike, q.strike);
                step == 0.0 || b.0 > max_d * step + 2.0 * q.tick
            })
    })
}

// Match the ITM right itself. Require either a listed zero-bid opposite quote
// or an omitted OTM wing uncontradicted by any live opposite-right bid.
fn exercise_wing(
    chain: &PreparedChain<'_>,
    start_expiry: usize,
    books: &[HashMap<u64, &Row>],
    slices: &[ParitySlice],
    spot: f64,
    kind: OptionKind,
    call_discount: Option<f64>,
) -> Option<ExerciseWing> {
    let mid_expiry = start_expiry + 1;
    let later_expiry = start_expiry + 2;
    let slice = &slices[mid_expiry];
    let mid_max_d = slice.discount_bounds.1.max(1.0);
    let later_max_d = slices[later_expiry].discount_bounds.1.max(1.0);
    let candidates = books[1]
        .values()
        .filter_map(|&row| {
            if row.kind != kind || !allows_exercise(chain, mid_expiry, row, mid_max_d) {
                return None;
            }
            let spread = row.raw_spread()?;
            let depth = kind.intrinsic(spot, row.strike);
            let uncertainty = (0.5 * spread.width()).hypot(row.tick);
            let strength = smoothstep(spread.bid.0 - depth, 0., uncertainty);
            (strength > 0.).then_some(WingQuote {
                row,
                spread,
                depth,
                strength,
            })
        })
        .collect::<Vec<_>>();
    let innermost = candidates.iter().map(|q| q.depth).reduce(f64::min)?;
    let onsets = candidates.iter().filter_map(|q| {
        let key = q.row.strike.to_bits();
        let before = books[0].get(&key)?;
        let later = books[2].get(&key)?;
        if q.depth <= innermost || !allows_exercise(chain, later_expiry, later, later_max_d) {
            return None;
        }
        let previous = before.raw_spread()?;
        let uncertainty = (0.5 * previous.width())
            .hypot(before.tick)
            .hypot((0.5 * q.spread.width()).hypot(q.row.tick));
        let rise = q.spread.midpoint().0 - previous.midpoint().0;
        let evidence = q.strength * smoothstep(rise, 0., uncertainty);
        Some((q, later, evidence))
    });
    // Compare widths in ticks so roundoff cannot break ties between equally
    // precise strikes. Prefer the deepest of those with an inner witness.
    let score = |q: &WingQuote, evidence: f64| {
        let ticks = (q.spread.width() / q.row.tick).round();
        evidence / (ticks.hypot(1.) * q.row.tick)
    };
    let (selected, later, evidence) = onsets.clone().max_by(|&(a, _, x), &(b, _, y)| {
        score(a, x)
            .total_cmp(&score(b, y))
            .then(a.depth.total_cmp(&b.depth))
    })?;
    let WingQuote {
        row, spread, depth, ..
    } = *selected;
    let tick = later.tick.hypot(row.tick);
    let later = later.raw_spread()?;
    let persistence = agreement(PriceDifference::between(spread, later), 0., tick);
    let bid = spread.bid.0.max(later.bid.0);
    let ask = spread.ask.0.min(later.ask.0);
    let midpoint = spread.midpoint();
    let (interval, mid) = if bid <= ask {
        let overlap = RawSpread {
            bid: RawPrice(bid),
            ask: RawPrice(ask),
        };
        (overlap, RawPrice(midpoint.0.clamp(bid, ask)))
    } else {
        (spread, midpoint)
    };
    let discount = call_discount.unwrap_or((spot - mid.0) / row.strike);
    let vertical = |q: &WingQuote| {
        agreement(
            PriceDifference::between(spread, q.spread),
            discount * (depth - q.depth),
            row.tick.hypot(q.row.tick),
        )
    };
    let inner = candidates
        .iter()
        .filter(|q| q.depth < depth)
        .max_by(|a, b| {
            a.strength
                .total_cmp(&b.strength)
                .then(a.depth.total_cmp(&b.depth))
        })?;
    // A wide outer listing may be imprecise yet still exclude this vertical.
    let outer = onsets
        .filter(|(q, _, _)| q.depth > depth)
        .map(|(q, _, weight)| 1. - weight * (1. - vertical(q)))
        .fold(1., f64::min);
    let reliability = slice
        .pairs
        .iter()
        .find(|p| p.strike == row.strike)
        .map_or(1., |p| p.reliability);
    Some(ExerciseWing {
        strike: row.strike,
        interval,
        mid,
        noise: spread.width().hypot(row.tick),
        support: evidence * persistence * reliability * inner.strength * vertical(inner) * outer,
    })
}

// Without an adjacent expiry or a spot observation, prepaid alone
// cannot identify spot. Paired asks give independent exercise bounds.
// Use complete raw books only. A bid crossing the fitted exercise floor
// changes continuation evidence, never the ask for immediate exercise.
fn exercise_bounds(chain: &PreparedChain<'_>, slices: &[ParitySlice]) -> Vec<(f64, f64, f64)> {
    if !chain.spec.is_american()
        || chain.spec.is_futures()
        || chain.spot_ref.is_some()
        || chain.expiries.len() != 1
    {
        return Vec::new();
    }

    let slice = &slices[0];
    let strikes = &chain.pairs[0];
    active_pairs(&slice.pairs)
        .filter_map(|p| {
            let index = strikes
                .binary_search_by(|pair| pair.strike.total_cmp(&p.strike))
                .ok()?;
            let pair = strikes[index];
            let call = chain.rows[pair.call].raw_spread()?;
            let put = chain.rows[pair.put].raw_spread()?;
            Some((p.strike - put.ask.0, p.strike + call.ask.0, p.reliability))
        })
        .collect()
}

struct WingQuote<'a> {
    row: &'a Row,
    spread: RawSpread,
    depth: f64,
    strength: f64,
}

fn sample_median(values: impl Iterator<Item = f64>) -> f64 {
    median(&mut values.collect::<Vec<_>>())
}

/// Choose the strike with the smallest undiscounted call-put gap.
fn near_forward(pairs: impl Iterator<Item = (f64, f64)>) -> Option<f64> {
    pairs
        .map(|(k, gap)| (k + gap, gap.abs()))
        .filter(|(f, _)| f.is_finite() && *f > 0.0)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(f, _)| f)
}

/// An executable edge can set the price scale without creating a midpoint
/// penalty. Prefer the tightest upper edge, then the strongest positive lower.
fn edge_reference<'a>(
    pairs: impl Iterator<Item = &'a Interval> + Clone,
    max_discount: f64,
    spot: Option<f64>,
) -> Option<f64> {
    let edge = |p: &Interval, gap: Option<f64>| {
        let price = p.strike + gap? / max_discount;
        (price.is_finite() && price > 0.).then_some(price)
    };
    let has_lower = pairs.clone().any(|p| p.lower.is_some());
    let upper = pairs
        .clone()
        .filter_map(|p| edge(p, p.upper))
        .min_by(f64::total_cmp);
    let lower = pairs
        .filter_map(|p| edge(p, p.lower))
        .max_by(f64::total_cmp);
    match (has_lower, upper, spot) {
        // A half-line does not locate a forward. Use the spot as a
        // soft prior if the delivery has no better reference.
        (false, _, Some(_)) | (_, None, Some(_)) => None,
        _ => upper.or(lower),
    }
}

struct DiscountScreen {
    impossible: bool,
    bounds: (f64, f64),
    discount: f64,
    max_discount: f64,
    uncertainty: f64,
    pairs: Vec<(StrikePair, Interval)>,
}

impl DiscountScreen {
    fn new(chain: &PreparedChain<'_>, j: usize, bounds: (f64, f64)) -> Self {
        let american = chain.spec.is_american() && !chain.spec.is_futures_style_margin();
        let uncertainty = if american { bounds.1 - bounds.0 } else { 0. };
        let max_discount = bounds.1;
        let t = chain.expiries[j].maturity;
        let mut impossible = false;
        let pairs =
            chain.pairs[j]
                .iter()
                .filter_map(|&pair| {
                    let call = &chain.rows[pair.call];
                    let put = &chain.rows[pair.put];
                    let k = pair.strike;
                    let lower = call.bid.zip(put.ask).map(|(c, p)| c.0 - p.0);
                    let upper = call.ask.zip(put.bid).map(|(c, p)| c.0 - p.0);
                    if lower.is_none() && upper.is_none() {
                        return None;
                    }
                    // Compare before cancellation at the zero-forward boundary.
                    if call.ask.zip(put.bid).is_some_and(|(c, p)| {
                        max_discount.mul_add(k, c.0) - p.0 <= f64::EPSILON * p.0
                    }) {
                        impossible = true;
                        return None;
                    }
                    let call = call.raw_spread();
                    let put = put.raw_spread();
                    let mid = call.zip(put).map(|(c, p)| (c.midpoint().0, p.midpoint().0));
                    let spread = if american {
                        call.map_or(0., |s| s.width()) + put.map_or(0., |s| s.width())
                    } else {
                        let (Some(lo), Some(hi)) = (lower, upper) else {
                            return None;
                        };
                        hi - lo
                    };
                    Some((
                        pair,
                        Interval {
                            strike: k,
                            pair_tick: chain.pair_tick(pair),
                            lower,
                            upper,
                            midpoint: mid.map(|(c, p)| c - p),
                            spread,
                            uncertainty,
                            risk: if american { 0.012 * k * t.min(1.) } else { 0. },
                            time_value: mid.map_or(0., |(c, p)| c.min(p)),
                            reliability: 1.,
                        },
                    ))
                })
                .collect::<Vec<_>>();
        let points = pairs
            .iter()
            .filter_map(|(_, p)| Some((p.strike, p.midpoint?)))
            .collect::<Vec<_>>();
        let slopes = points
            .iter()
            .zip(&points[points.len().div_ceil(2)..])
            .map(|(&(a, x), &(b, y))| (x - y) / (b - a));
        let slope = (points.len() >= 2).then(|| sample_median(slopes));
        let discount = slope
            .unwrap_or_else(|| {
                chain
                    .rate_curve
                    .as_ref()
                    .map_or_else(|| futures_discount_prior(chain.spec, t), |c| c.discount(t))
            })
            .clamp(bounds.0, bounds.1);
        Self {
            impossible,
            bounds,
            discount,
            max_discount,
            uncertainty,
            pairs,
        }
    }
}

fn initial_references(
    chain: &PreparedChain<'_>,
    screens: &[DiscountScreen],
) -> Result<Vec<ForwardReference>> {
    let mut estimates = Vec::with_capacity(chain.expiries.len());
    for (j, screen) in screens.iter().enumerate() {
        let observed = screen
            .pairs
            .iter()
            .filter_map(|(_, p)| p.observed(screen.discount));
        // Do not let a fabricated zero gap choose the screen's centre.
        let estimate = if observed.clone().count() > 3 {
            let price = sample_median(observed.clone().map(|(k, gap)| k + gap));
            (price.is_finite() && price > 0.0).then_some(price)
        } else {
            None
        };
        let estimate = estimate
            .or_else(|| near_forward(observed))
            .or(chain.expiries[j].public_forward)
            // This only seeds the screen. One positive spread edge is
            // enough until the outliers have been identified.
            .or_else(|| {
                edge_reference(
                    screen.pairs.iter().map(|(_, p)| p),
                    screen.max_discount,
                    chain.spot_ref,
                )
            });
        estimates.push(estimate);
    }

    if chain.spec.is_futures() {
        return futures_references(chain, &estimates);
    }

    let mut observed: Vec<_> = estimates.iter().flatten().copied().collect();
    if observed.is_empty() && chain.spot_ref.is_none() {
        bail!(UnfoldError::insufficient_quotes(
            "no two-sided C/P pairs or public_forward available to estimate carry",
        ));
    }

    let spot = chain.spot_ref.unwrap_or_else(|| median(&mut observed));
    Ok(estimates
        .into_iter()
        .map(|f| ForwardReference::Spot {
            forward: f.unwrap_or(spot),
        })
        .collect())
}

fn futures_references(
    chain: &PreparedChain<'_>,
    estimates: &[Option<f64>],
) -> Result<Vec<ForwardReference>> {
    let mut references = vec![None; estimates.len()];
    for group in chain.calendar.groups() {
        for (j, reference) in delivery_references(group.slice(estimates), chain.spot_ref)
            .at_expiries(group.input_indices(chain))?
        {
            references[j] = Some(reference);
        }
    }

    references
        .into_iter()
        .map(|slot| {
            slot.ok_or_else(|| {
                exn::Exn::new(UnfoldError::solver_failure(
                    "missing delivery forward reference",
                ))
            })
        })
        .collect()
}

fn price_scale(anchors: &mut [f64]) -> Result<f64> {
    let scale = median(anchors);
    if !scale.is_finite() || scale <= 0.0 {
        bail!(UnfoldError::insufficient_quotes(
            "no valid positive forward anchor available to estimate carry",
        ));
    }

    Ok(scale)
}

/// Resolve gaps only from observations on this delivery, then from spot.
fn delivery_references(
    members: DeliverySlice<'_, Option<f64>>,
    spot: Option<f64>,
) -> Result<impl Iterator<Item = (usize, ForwardReference)>> {
    let mut observed: Vec<_> = members.iter().filter_map(|(_, price)| *price).collect();
    // Only direct observations vote for the unit, before filling any gaps.
    let fallback = if !observed.is_empty() {
        let delivery_scale = price_scale(&mut observed)?;
        ForwardReference::Observed {
            forward: delivery_scale,
            delivery_scale,
        }
    } else if let Some(spot) = spot {
        ForwardReference::SpotFallback(spot)
    } else {
        bail!(UnfoldError::insufficient_quotes(format!(
            "{}: need a positive parity forward, public_forward or spot_ref",
            members.group.display_name()
        )));
    };
    Ok(members.iter().map(move |(j, price)| {
        let reference = price.map_or(fallback, |forward| ForwardReference::Observed {
            forward,
            delivery_scale: fallback.price(),
        });
        (j, reference)
    }))
}

/// At a daily price limit a published future can diverge from near-ATM
/// parity. Check two-sided consensus and corroborated bounds separately.
fn futures_weight(published: f64, rough: f64, screen: &DiscountScreen) -> f64 {
    let mut pairs = Vec::new();
    for (_, pair) in &screen.pairs {
        if (pair.strike / rough).ln().abs() > 0.12 {
            continue;
        }
        pairs.push((published - pair.strike, pair, pair.pair_tick));
    }

    if pairs.len() < 2 {
        return FULL_WEIGHT;
    }

    let two_sided = pairs
        .iter()
        .filter(|(_, p, _)| p.midpoint.is_some())
        .count();
    let discrepancy_at = |discount: f64| {
        // A single outlier on either side cannot veto a publication.
        let mut centres = Vec::with_capacity(two_sided);
        let mut lower = [0_f64; 2];
        let mut upper = [0_f64; 2];
        for &(distance, p, _) in &pairs {
            let value = discount * distance;
            let lo = p.lo() - value;
            let hi = value - p.hi();
            if p.midpoint.is_some() {
                centres.push(lo.max(hi).max(0.));
                // Once a median is available, complete pairs vote only there.
                if two_sided >= 2 {
                    continue;
                }
            }
            for (top, error) in [(&mut lower, lo), (&mut upper, hi)] {
                top[1] = top[1].max(top[0].min(error));
                top[0] = top[0].max(error);
            }
        }
        let centre = if two_sided >= 2 {
            median(&mut centres)
        } else {
            0.
        };
        centre.max(lower[1]).max(upper[1]) / published
    };
    let mut discrepancy = discrepancy_at(screen.discount);
    // A bad endpoint can tilt the preliminary slope. Give each pair one
    // vote over the legal range and check all pairs at one common discount.
    if discrepancy > 0.012 && screen.bounds.0 != screen.bounds.1 {
        let votes = pairs.iter().map(|&(distance, interval, pair_tick)| {
            let (lo, hi) = implied_discounts(distance, interval, screen.bounds, pair_tick, 1.0);
            project_discount(screen.discount, lo, hi)
        });
        discrepancy = discrepancy.min(discrepancy_at(sample_median(votes)));
    }

    if discrepancy <= 0.012 {
        FULL_WEIGHT
    } else if discrepancy >= 0.030 {
        0.0
    } else {
        let u = (discrepancy - 0.012) / (0.030 - 0.012);
        FULL_WEIGHT * (1.0 - u).powi(3)
    }
}

fn select_pairs(
    chain: &PreparedChain<'_>,
    reference: ForwardReference,
    published: Option<ForwardAnchor>,
    screen: &DiscountScreen,
) -> Vec<Interval> {
    if published.is_none() {
        return screen.pairs.iter().map(|p| p.1).collect();
    }

    let forward = published
        .filter(|a| a.weight >= 100.)
        .map_or(reference.price(), |a| a.price);
    if chain.spec.is_american() && !chain.spec.is_futures_style_margin() {
        // The publication screen depends only on the raw book. Losing a
        // continuation bid cannot change the eligibility of other strikes.
        let eligible = |p: StrikePair| usable_future(chain, p, forward, 1.);
        let liquid = screen.pairs.iter().any(|&(p, _)| {
            eligible(p)
                && chain.rows[p.call].raw_spread().is_some()
                && chain.rows[p.put].raw_spread().is_some()
        });
        return screen
            .pairs
            .iter()
            .filter(|(p, _)| eligible(*p) || (!liquid && published.is_some_and(|a| a.is_active())))
            .map(|p| p.1)
            .collect();
    }

    let mut selected = screen
        .pairs
        .iter()
        .filter(|(pair, _)| {
            usable_future(
                chain,
                *pair,
                forward,
                if chain.spec.is_american() {
                    1.
                } else {
                    screen.bounds.0
                },
            )
        })
        .map(|p| p.1)
        .collect::<Vec<_>>();
    if selected.is_empty() && published.is_some_and(|a| a.is_active()) {
        selected.extend(screen.pairs.iter().map(|p| p.1));
        selected.sort_by(|a, b| {
            (a.strike - forward)
                .abs()
                .total_cmp(&(b.strike - forward).abs())
        });
        selected.truncate(5);
        selected.sort_by(|a, b| a.strike.total_cmp(&b.strike));
    }

    selected
}

fn usable_future(
    chain: &PreparedChain<'_>,
    pair: StrikePair,
    forward: f64,
    floor_factor: f64,
) -> bool {
    let usable = |i: usize| {
        let row = &chain.rows[i];
        let intrinsic = row.kind.intrinsic(forward, row.strike);
        row.ask
            .is_none_or(|ask| ask.0 >= floor_factor * intrinsic - 2. * row.tick)
            && row.raw_spread().is_none_or(|s| s.width() <= 0.04 * forward)
    };
    (pair.strike / forward).ln().abs() <= 0.08 && usable(pair.call) && usable(pair.put)
}

#[cfg(test)]
pub(super) fn collect(chain: &PreparedChain<'_>, cfg: &CarryConfig) -> Result<ParityData> {
    collect_with(chain, cfg, false)
}

#[cfg(test)]
mod tests {
    use approx::abs_diff_eq;

    use crate::CarrySource;
    use crate::ContractSpec;
    use crate::ErrorKind;
    use crate::ExerciseStyle::American;
    use crate::ExerciseStyle::European;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::PremiumStyle::FuturesStyle;
    use crate::PremiumStyle::Upfront;
    use crate::Quote;
    use crate::parity::ParitySolver;
    use crate::parity::config::CarryConfig;
    use crate::parity::estimate::plateaus;
    use crate::parity::pairs::allows_exercise;
    use crate::parity::pairs::near_forward;

    #[test]
    fn a_missing_opposite_with_a_live_vertical_bound_rules_out_exercise() -> crate::Result<()> {
        for (strike, bid, eligible) in [(89., 0.5, false), (91., 1.5, false), (91., 0.5, true)] {
            let data = OptionChain::new(
                ContractSpec::linear_spot(American),
                0.01,
                vec![ExpiryQuotes::new(
                    0.5,
                    vec![
                        Quote::call(90., 10., 10.1),
                        Quote::put(strike, bid, bid + 0.01),
                    ],
                )],
            );
            let book = data.prepare()?;
            assert_eq!(allows_exercise(&book, 0, &book.rows[0], 1.), eligible);
        }
        Ok(())
    }

    #[test]
    fn nonpositive_rough_forwards_do_not_hide_parity() -> crate::Result<()> {
        let pairs = [(10.0, -10.0), (120.0, -20.0)];
        assert_eq!(near_forward(pairs.into_iter()), Some(100.0));

        // D = 1.5 makes both K + C - P estimates negative despite F = 100.
        let quotes = vec![
            Quote::call(350.0, 1.0, 1.0),
            Quote::put(350.0, 376.0, 376.0),
            Quote::call(400.0, 1.0, 1.0),
            Quote::put(400.0, 451.0, 451.0),
        ];
        let spec = ContractSpec::linear_futures(European, Upfront);
        let mut early = ExpiryQuotes::new(5.0, vec![Quote::call(100.0, 1.0, 1.0)]);
        let mut late = ExpiryQuotes::new(10.0, quotes);
        early.delivery = Some("A".into());
        late.delivery = early.delivery.clone();
        let mut chain = OptionChain::new(spec, 0.01, vec![early, late]);
        chain.spot_ref = Some(105.0);
        let cfg = CarryConfig {
            allow_negative_rates: true,
            ..CarryConfig::default()
        };
        let carry = ParitySolver::new(&cfg).estimate(&chain.prepare()?)?;
        for (&f, source) in carry.f.iter().zip(&carry.sources) {
            assert!(abs_diff_eq!(f, 100.0, epsilon = 1e-6), "{carry:?}");
            assert!(matches!(source, CarrySource::JointFit { .. }));
        }
        Ok(())
    }

    #[test]
    fn screened_pairs_cannot_rescue_a_disabled_publication() -> crate::Result<()> {
        // Both strikes imply F = 100, inside the 12% publication screen but outside 8% parity.
        let quotes = vec![
            Quote::call(90.0, 10.99, 11.01),
            Quote::put(90.0, 0.99, 1.01),
            Quote::call(110.0, 0.99, 1.01),
            Quote::put(110.0, 10.99, 11.01),
        ];
        let mut expiry = ExpiryQuotes::new(0.25, quotes);
        expiry.public_forward = Some(120.0);
        let spec = ContractSpec::linear_futures(European, FuturesStyle);
        let mut chain = OptionChain::new(spec, 0.01, vec![expiry]);
        let cfg = CarryConfig::default();
        let result = ParitySolver::new(&cfg).estimate(&chain.prepare()?);
        assert!(matches!(result, Err(e) if e.kind() == ErrorKind::InsufficientQuotes));
        chain.spot_ref = Some(101.0);
        let carry = ParitySolver::new(&cfg).estimate(&chain.prepare()?)?;
        assert_eq!(carry.sources, [CarrySource::SpotReference]);
        assert_eq!(carry.f, [101.0]);
        Ok(())
    }

    #[test]
    fn missing_opposite_quotes_do_not_fabricate_exercise_dividends() -> crate::Result<()> {
        let spot = 100.0;
        let rate = 0.04;
        let vol = 0.30;
        let times = [0.10, 0.25, 0.50, 0.75];
        let expiries: Vec<_> = times
            .into_iter()
            .map(|t| {
                let steps = 160usize;
                let dt = t / steps as f64;
                let up = (vol * dt.sqrt()).exp();
                let disc = (-rate * dt).exp();
                let p = ((rate * dt).exp() - up.recip()) / (up - up.recip());
                let crr = |sign: f64, k: f64| {
                    let mut vals = vec![0.0; steps + 2];
                    for i in (0..=steps).rev() {
                        let mut s = spot * up.powi(-(i as i32));
                        for j in 0..=i {
                            let hold = disc * ((1.0 - p) * vals[j] + p * vals[j + 1]);
                            vals[j] = hold.max(sign * (s - k));
                            s *= up * up;
                        }
                    }
                    vals[0]
                };
                let mut quotes = Vec::new();
                for k in (76..=124).step_by(4).map(f64::from) {
                    let c = crr(1.0, k);
                    let put = crr(-1.0, k);
                    // Drop opposite OTM legs on interior ITM strikes while outer OTM
                    // strikes (76, 80 and 120, 124) retain live positive bids.
                    if ![112.0, 116.0].contains(&k) {
                        quotes.push(Quote::call(k, (c - 0.02).max(0.01), c + 0.02));
                    }
                    if ![84.0, 88.0].contains(&k) {
                        quotes.push(Quote::put(k, (put - 0.02).max(0.01), put + 0.02));
                    }
                }
                ExpiryQuotes::new(t, quotes)
            })
            .collect();
        let mut chain = OptionChain::new(
            ContractSpec::linear_spot(crate::ExerciseStyle::American),
            0.01,
            expiries,
        );
        chain.spot_ref = Some(spot);
        let prepared = chain.prepare()?;
        let cfg = CarryConfig::default();
        assert!(
            plateaus(&prepared, &cfg, false)?.is_empty(),
            "dropped opposite quotes with live outer OTM bids must not fabricate an exercise window"
        );
        let fit = crate::unfold(&chain)?;
        assert!(fit.audit.as_ref().unwrap().passed, "{:?}", fit.audit);
        assert!(
            fit.surface.carry().dividends().unwrap().is_empty(),
            "fabricated dividends: {:?}",
            fit.surface.carry().dividends()
        );
        Ok(())
    }

    #[test]
    fn genuine_dividend_with_positive_rate_is_not_suppressed_by_exercise_guard() -> crate::Result<()>
    {
        let spot = 100.0;
        let rate = 0.05;
        let vol = 0.18;
        let div_time = 0.10;
        let div_cash = 2.00;
        let times = [0.05, 0.50, 0.75];
        let expiries: Vec<_> = times
            .into_iter()
            .map(|t| {
                let steps = 200usize;
                let dt = t / steps as f64;
                let up = (vol * dt.sqrt()).exp();
                let disc = (-rate * dt).exp();
                let p = ((rate * dt).exp() - up.recip()) / (up - up.recip());
                let pv_at = |tau: f64| {
                    if div_time > tau && div_time < t {
                        div_cash * (-rate * (div_time - tau)).exp()
                    } else {
                        0.0
                    }
                };
                let tree_s0 = spot - pv_at(0.0);
                let crr = |sign: f64, k: f64| {
                    let mut vals = vec![0.0; steps + 2];
                    for i in (0..=steps).rev() {
                        let pv = pv_at(i as f64 * dt);
                        let mut node = tree_s0 * up.powi(-(i as i32));
                        for j in 0..=i {
                            let s = node + pv;
                            let hold = if i == steps {
                                0.0
                            } else {
                                disc * ((1.0 - p) * vals[j] + p * vals[j + 1])
                            };
                            vals[j] = hold.max(sign * (s - k));
                            node *= up * up;
                        }
                    }
                    vals[0]
                };
                let mut quotes = Vec::new();
                for k in (50..=170).step_by(5).map(f64::from) {
                    let c = crr(1.0, k);
                    let put = crr(-1.0, k);
                    if c > 0.02 {
                        quotes.push(Quote::call(k, c - 0.01, c + 0.01));
                    } else {
                        quotes.push(Quote::ask_only(
                            crate::OptionKind::Call,
                            k,
                            (c + 0.01).max(0.01),
                        ));
                    }
                    if put > 0.02 {
                        quotes.push(Quote::put(k, put - 0.01, put + 0.01));
                    } else {
                        quotes.push(Quote::ask_only(
                            crate::OptionKind::Put,
                            k,
                            (put + 0.01).max(0.01),
                        ));
                    }
                }
                ExpiryQuotes::new(t, quotes)
            })
            .collect();
        let mut chain = OptionChain::new(
            ContractSpec::linear_spot(crate::ExerciseStyle::American),
            0.01,
            expiries,
        );
        chain.spot_ref = Some(spot);
        let prepared = chain.prepare()?;
        let cfg = CarryConfig::default();
        let plateaus = plateaus(&prepared, &cfg, false)?;
        assert!(
            !plateaus.is_empty(),
            "genuine $2.00 dividend window with r=5% was wrongly suppressed"
        );
        let fit = crate::unfold(&chain)?;
        assert!(fit.audit.as_ref().unwrap().passed, "{:?}", fit.audit);
        let divs = fit.surface.carry().dividends().unwrap();
        assert_eq!(divs.len(), 1, "expected 1 recovered dividend: {divs:?}");
        assert!(
            abs_diff_eq!(divs[0].estimated_cash, div_cash, epsilon = 0.25),
            "dividend cash understated or distorted: {divs:?}"
        );
        Ok(())
    }
}
