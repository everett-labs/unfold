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

//! Prepare the linear carry fit in contract units. A two-sided pair gives
//! C_bid - P_ask ≤ A - D K ≤ C_ask - P_bid. The joint fit scales these
//! intervals only after filtering and estimating the reference forwards.

use std::borrow::Cow;

use exn::bail;

use super::CarryConfig;
use super::futures_discount_prior;
use crate::chain::PreparedChain;
use crate::chain::StrikePair;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::interpolation::smoothstep;
use crate::prices::ExercisePremium;
use crate::prices::ExercisePremiums;
use crate::prices::PriceDifference;
use crate::statistics::median;
use crate::statistics::percentile_sorted;

pub(super) struct ParityData {
    pub slices: Vec<ParitySlice>,
    pub price_scale: f64,
}

pub(super) struct ParitySlice {
    pub pairs: Vec<Interval>,
    precision_cap: f64,
    cap_support: f64,
    pub discount_bounds: (f64, f64),
    overlap_discount: f64,
    pub reference: ForwardReference,
    pub published: Option<ForwardAnchor>,
}

impl ParitySlice {
    /// Limit a finer pair’s precision only to the extent other strikes agree.
    pub fn width_floor(&self, pair_tick: f64) -> f64 {
        pair_tick + self.cap_support * (self.precision_cap - pair_tick).max(0.0)
    }

    pub fn has_overlap(&self) -> bool {
        let (lower, upper) = prepaid_bounds(&self.pairs, self.overlap_discount);
        lower <= upper
    }

    fn has_observation(&self) -> bool {
        active_pairs(&self.pairs).next().is_some() || self.published.is_some_and(|a| a.is_active())
    }

    /// A generic rate prior should not pull a clean publication out of
    /// its spreads. At fixed F each non-ATM pair brackets D = (C-P)/(F-K).
    pub fn discount_prior(&self, prior: f64) -> f64 {
        let Some(anchor) = self.published.filter(ForwardAnchor::is_active) else {
            return prior;
        };
        let (mut lower, mut upper) = self.discount_bounds;
        for p in active_pairs(&self.pairs) {
            let (a, b) = implied_discounts(
                anchor.price - p.strike,
                PriceDifference {
                    bid: p.lower,
                    ask: p.upper,
                },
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

    pub fn forward_anchor(&self) -> Option<ForwardAnchor> {
        match self.reference {
            ForwardReference::Spot { .. } => None,
            ForwardReference::Observed(_) => self.published.filter(ForwardAnchor::is_active),
            ForwardReference::SpotFallback(price) => Some(ForwardAnchor {
                price,
                weight: FULL_WEIGHT,
            }),
        }
    }
}

const FULL_WEIGHT: f64 = 5000.0;

/// At fixed F, varying D across its legal range moves C-P by |F-K| (hi-lo).
/// Fade the constraint back to the full range when this falls below the
/// resolution of the pair, including for point quotes near the money.
fn implied_discounts(
    distance: f64,
    spread: PriceDifference,
    (lo, hi): (f64, f64),
    width_floor: f64,
    reliability: f64,
) -> (f64, f64) {
    let leverage = distance.abs() * (hi - lo);
    let weight = reliability * smoothstep(leverage, 0.0, spread.width().max(width_floor));
    if weight == 0.0 {
        return (lo, hi);
    }
    let a = project_discount(spread.bid / distance, lo, hi);
    let b = project_discount(spread.ask / distance, lo, hi);
    (lo + weight * (a.min(b) - lo), hi + weight * (a.max(b) - hi))
}

#[derive(Clone, Copy)]
pub(super) struct ForwardAnchor {
    pub price: f64,
    pub weight: f64,
}

impl ForwardAnchor {
    fn is_active(&self) -> bool {
        self.weight > 0.0
    }
}

#[derive(Clone, Copy)]
pub(super) struct Interval {
    pub call: usize,
    pub pair_tick: f64,
    pub strike: f64,
    pub lower: f64,
    pub upper: f64,
    mid_difference: f64,
    pub reliability: f64,
}

impl Interval {
    fn is_active(&self) -> bool {
        self.reliability > 0.0
    }

    fn prepaid(&self, discount: f64) -> f64 {
        self.mid_difference + discount * self.strike
    }
}

pub(super) fn active_pairs(pairs: &[Interval]) -> impl Iterator<Item = &Interval> + Clone {
    pairs.iter().filter(|p| p.is_active())
}

/// Representative per-leg tick for comparisons across active strikes.
pub(super) fn slice_tick(pairs: &[Interval]) -> f64 {
    sample_median(active_pairs(pairs).map(|p| 0.5 * p.pair_tick))
}

/// At a fixed discount all active intervals must share some A >= 0.
fn prepaid_bounds(pairs: &[Interval], discount: f64) -> (f64, f64) {
    let (mut lower, mut upper) = (0.0_f64, f64::INFINITY);
    for p in active_pairs(pairs) {
        let offset = discount * p.strike;
        lower = lower.max(p.lower + offset);
        upper = upper.min(p.upper + offset);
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
    d: f64,
    bounds: (f64, f64),
    tick: f64,
) -> (f64, Vec<f64>, f64) {
    let sweep = |padding| overlap_gaps(pairs, d, bounds, padding);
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
        let rivals = majority_padding(pairs, discount, depth);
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
fn majority_padding(pairs: &[Interval], discount: f64, depth: usize) -> Vec<f64> {
    let bands: Vec<_> = pairs
        .iter()
        .map(|p| {
            let offset = discount * p.strike;
            (p.lower + offset, p.upper + offset)
        })
        .collect();
    let mut padding = vec![f64::INFINITY; pairs.len()];
    let mut upper = Vec::with_capacity(pairs.len());
    let rank = depth - 1;
    for &(edge, _) in &bands {
        upper.clear();
        upper.extend(
            bands
                .iter()
                .filter_map(|&(lo, hi)| (lo <= edge).then_some(hi)),
        );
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
                p.lower + offset - padding,
                p.upper + offset + padding,
            )
        })
        .collect();
    let mut winners = Vec::new();
    let mut events = Vec::with_capacity(2 * pairs.len());
    let majority = pairs.len() / 2 + 1;
    let mut best = 0;
    let mut gaps = Vec::new();
    let edges = bands.iter().flat_map(|&(k, l, h)| [(k, l), (k, h)]);
    for (strike, b) in edges.chain([(0.0, 0.0)]) {
        events.clear();
        let start = if strike == 0.0 {
            lo
        } else {
            lo.max(-b / strike)
        };
        for &(k, lower, upper) in &bands {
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

impl ParitySlice {
    /// A dividend shifts all prepaid prices together. Only disagreement
    /// within the same expiry can reduce a pair's influence.
    fn screen(mut self, uncertainty: f64) -> (Self, Option<f64>) {
        let pairs = &self.pairs;
        let n = pairs.len();
        // Any two of three points can define a line and accuse the third.
        if n <= 3 {
            return (self, None);
        }
        let tick = slice_tick(pairs);
        let discount = self.overlap_discount;
        let (lower, upper) = prepaid_bounds(pairs, discount);
        let (separation, gaps, support) = if lower <= upper {
            (lower - upper, Vec::new(), 1.0)
        } else {
            let (candidate, gaps, support) =
                consensus_gaps(pairs, discount, self.discount_bounds, tick);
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
        let mut ranked: Vec<_> = (0..n).collect();
        ranked.sort_by(|&i, &j| {
            pairs[i]
                .prepaid(discount)
                .total_cmp(&pairs[j].prepaid(discount))
        });
        let middle = [ranked[(n - 1) / 2], ranked[n / 2]];
        let [a, b] = middle.map(|i| pairs[i].prepaid(discount));
        let prepaid = a.midpoint(b);
        let mut widths: Vec<_> = pairs.iter().map(|p| p.upper - p.lower).collect();
        let typical = median(&mut widths).max(2.0 * tick);
        self.precision_cap = (0.5 * percentile_sorted(&widths, 25.0)).max(2.0 * tick);
        self.cap_support = support;

        let (distances, resolution) =
            self.screening_distances(gaps, discount, prepaid, typical, tick);
        let centre = 0.5 * (pairs[(n - 1) / 2].strike + pairs[n / 2].strike);
        for (i, distance) in distances.into_iter().enumerate() {
            let p = &self.pairs[i];
            let distance = distance.min(separation);
            let allowance = uncertainty * (p.strike - centre).abs();
            // Only a potential outlier needs to consult other strikes.
            if distance <= allowance {
                continue;
            }
            let group = group_support(
                &self.pairs,
                p.prepaid(discount),
                discount,
                centre,
                typical,
                tick,
            );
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
        let mut active = active_pairs(&self.pairs).peekable();
        active.peek()?;
        let near = if matches!(self.reference, ForwardReference::Spot { .. }) && separation < tick {
            near_forward(active.clone().map(|p| (p.strike, p.mid_difference)))
        } else {
            None
        };
        if separation <= 0.0 && near.is_some() {
            return near;
        }
        let prepaid = pilot.unwrap_or_else(|| sample_median(active.map(|p| p.prepaid(discount))));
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
        mut gaps: Vec<f64>,
        discount: f64,
        prepaid: f64,
        typical: f64,
        tick: f64,
    ) -> (Vec<f64>, f64) {
        let pairs = &self.pairs;
        let n = pairs.len();
        let margin = |p: &Interval| {
            let mid = prepaid - discount * p.strike;
            (mid - p.lower).min(p.upper - mid)
        };
        let mut margins: Vec<_> = pairs.iter().map(margin).collect();
        let (_, inside, _) = margins.select_nth_unstable_by((n - 1) / 2, f64::total_cmp);
        let confidence = smoothstep(*inside, 0.0, 2.0 * tick);
        let deviation = sample_median(pairs.iter().map(|p| (p.prepaid(discount) - prepaid).abs()));
        let resolution = (0.5 * deviation).max(2.0 * tick);

        // Limit extra disagreement to the slope change across the grid.
        // At fixed D a member of the winning overlap keeps full weight.
        let tilt =
            (self.overlap_discount - discount).abs() * (pairs[n - 1].strike - pairs[0].strike);
        for (gap, p) in gaps.iter_mut().zip(pairs) {
            let broad = smoothstep(p.upper - p.lower, 0.5 * typical, typical);
            let central_gap = (-margin(p) - deviation).min(tilt.max(*gap));
            *gap += confidence * broad * (central_gap - *gap);
        }
        (gaps, resolution)
    }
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
        let vote = 1.0 - smoothstep((prepaid - p.prepaid(discount)).abs(), 0.0, 2.0 * tick);
        let offset = discount * (p.strike - centre);
        left = left.max(vote * smoothstep(-offset, 0.0, typical));
        right = right.max(vote * smoothstep(offset, 0.0, typical));
        votes += vote;
    }
    left.min(right).min(smoothstep(votes, 2.0, 3.0))
}

pub(super) fn collect(
    chain: &PreparedChain<'_>,
    premiums: ExercisePremiums<'_>,
    cfg: &CarryConfig,
) -> Result<ParityData> {
    let screens: Vec<_> = chain
        .expiries
        .iter()
        .enumerate()
        .map(|(j, expiry)| {
            let bounds =
                cfg.discount_bounds(chain.spec, expiry.maturity, expiry.public_forward.is_some());
            DiscountScreen::new(chain, j, premiums, bounds)
        })
        .collect();
    let references = initial_references(chain, &screens)?;
    let mut slices = Vec::with_capacity(chain.expiries.len());
    let mut estimates = Vec::with_capacity(chain.expiries.len());

    for (j, expiry) in chain.expiries.iter().enumerate() {
        let reference = references[j];
        let screen = &screens[j];
        let published = expiry.public_forward.map(|price| ForwardAnchor {
            price,
            weight: futures_weight(chain, price, reference.price(), screen),
        });
        let (slice, forward) = ParitySlice {
            pairs: select_pairs(chain, j, premiums, reference, published, screen),
            precision_cap: 0.0,
            cap_support: 0.0,
            discount_bounds: screen.bounds,
            overlap_discount: screen.discount,
            reference,
            published,
        }
        .screen(screen.uncertainty);
        let active = active_pairs(&slice.pairs);
        let near = |d| near_forward(active.clone().map(|p| (p.strike, p.mid_difference / d)));
        let alternate =
            (slice.overlap_discount != screen.discount).then_some(slice.overlap_discount);
        let estimate = forward
            .or_else(|| near(screen.discount))
            .or_else(|| published.filter(ForwardAnchor::is_active).map(|a| a.price))
            .or_else(|| alternate.and_then(near))
            .or_else(|| tightest_forward(active.map(|p| (p.strike, p.upper)), screen.max_discount));
        estimates.push(estimate);
        slices.push(slice);
    }

    // Only direct estimates and explicit fallbacks contribute to the scale.
    // Borrow missing references from the delivery again after screening:
    // the raw seed may have come from a rejected quote.
    let mut anchors: Vec<_> = estimates.iter().flatten().copied().collect();
    if chain.spec.is_futures() {
        let references = futures_references(chain, estimates)?;
        for (j, (slice, reference)) in slices.iter_mut().zip(references).enumerate() {
            if let ForwardReference::SpotFallback(spot) = reference {
                // An expiry with only impossible pairs needs a real anchor
                // from its delivery, even though no pairs survived.
                let all_impossible = screens[j].pairs.is_empty() && !chain.pairs[j].is_empty();
                if slice.has_observation() || all_impossible {
                    bail!(UnfoldError::insufficient_quotes(format!(
                        "{}: no active pair supports a positive forward",
                        chain.calendar.group_of(j).display_name()
                    )));
                }
                anchors.push(spot);
            }
            slice.reference = reference;
        }
    } else {
        for (slice, estimate) in slices.iter_mut().zip(estimates) {
            if let (ForwardReference::Spot { forward, .. }, Some(price)) =
                (&mut slice.reference, estimate)
            {
                *forward = price;
            }
        }
    }
    if anchors.is_empty() {
        bail!(UnfoldError::insufficient_quotes(
            "no valid positive forward anchor available to estimate carry",
        ));
    }
    let price_scale = median(&mut anchors);
    if !price_scale.is_finite() || price_scale <= 0.0 {
        bail!(UnfoldError::insufficient_quotes(
            "carry scale estimate is non-positive or non-finite",
        ));
    }
    Ok(ParityData {
        slices,
        price_scale,
    })
}

#[derive(Clone, Copy)]
pub(super) enum ForwardReference {
    /// The American spot screen also needs the underlying's spot price.
    Spot { spot: f64, forward: f64 },
    /// Parity or a publication from this futures delivery.
    Observed(f64),
    /// No usable observation anywhere in this delivery.
    SpotFallback(f64),
}

impl ForwardReference {
    pub fn price(self) -> f64 {
        match self {
            Self::Spot { forward, .. } | Self::Observed(forward) | Self::SpotFallback(forward) => {
                forward
            }
        }
    }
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

/// When midpoints fail, a negative difference gives its highest possible
/// forward at the largest discount. Use the tightest positive spread edge.
fn tightest_forward(pairs: impl Iterator<Item = (f64, f64)>, max_discount: f64) -> Option<f64> {
    pairs
        .map(|(strike, upper)| strike + upper / max_discount)
        .filter(|f| f.is_finite() && *f > 0.0)
        .min_by(f64::total_cmp)
}

struct DiscountScreen<'a> {
    bounds: (f64, f64),
    discount: f64,
    max_discount: f64,
    uncertainty: f64,
    pairs: Cow<'a, [StrikePair]>,
}

impl<'a> DiscountScreen<'a> {
    fn new(
        chain: &'a PreparedChain<'_>,
        j: usize,
        premiums: ExercisePremiums<'_>,
        bounds: (f64, f64),
    ) -> Self {
        // Raw American puts may exercise immediately at face value. Until
        // premiums are removed, allow the full range for extrapolation.
        let (max_discount, uncertainty) = if chain.spec.is_american() && !premiums.is_stripped() {
            (bounds.1.max(1.0), bounds.1 - bounds.0)
        } else {
            (bounds.1, 0.0)
        };
        // Even the most favorable spread edge must allow F > 0. Exclude
        // impossible pairs before they can tilt the slope or move the centre.
        let feasible = |pair: &StrikePair| {
            let call = chain.european_spread(pair.call, premiums);
            let put = chain.european_spread(pair.put, premiums);
            // Compare prices before cancellation. Decimal quotes on the
            // zero boundary can still round a representable step apart.
            let cap = max_discount.mul_add(pair.strike, call.ask.value());
            cap - put.bid.value() > f64::EPSILON * put.bid.value()
        };
        let mut pairs = Cow::Borrowed(chain.pairs[j].as_slice());
        if !pairs.iter().all(feasible) {
            pairs.to_mut().retain(feasible);
        }
        let discount = screening_discount(chain, j, &pairs, bounds);
        Self {
            bounds,
            discount,
            max_discount,
            uncertainty,
            pairs,
        }
    }
}

/// Estimate a slope before screening, without repeating the quadratic fit.
/// Pair opposite halves of the sorted chain for long baselines and at most
/// one vote per strike. Keep the contractual bounds even on noisy inputs.
fn screening_discount(
    chain: &PreparedChain<'_>,
    j: usize,
    pairs: &[StrikePair],
    (lo, hi): (f64, f64),
) -> f64 {
    if lo == hi {
        return lo;
    }
    if pairs.len() < 2 {
        return futures_discount_prior(chain.spec, chain.expiries[j].maturity).clamp(lo, hi);
    }
    let gap = |p: &StrikePair| {
        chain.raw_spread(p.call).midpoint().value() - chain.raw_spread(p.put).midpoint().value()
    };
    let slopes = pairs
        .iter()
        .zip(&pairs[pairs.len().div_ceil(2)..])
        .map(|(left, right)| (gap(left) - gap(right)) / (right.strike - left.strike));
    sample_median(slopes).clamp(lo, hi)
}

fn initial_references(
    chain: &PreparedChain<'_>,
    screens: &[DiscountScreen<'_>],
) -> Result<Vec<ForwardReference>> {
    let mut estimates = Vec::with_capacity(chain.expiries.len());
    for (j, screen) in screens.iter().enumerate() {
        let raw = screen
            .pairs
            .iter()
            .map(|p| (p.strike, chain.raw_spread(p.call), chain.raw_spread(p.put)));
        let observed = raw.clone().map(|(k, call, put)| {
            (
                k,
                (call.midpoint().value() - put.midpoint().value()) / screen.discount,
            )
        });
        // Do not let a fabricated zero gap choose the screen's centre.
        let estimate = if screen.pairs.len() > 3 {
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
                let edges = raw.map(|(k, call, put)| (k, call.minus(put).ask));
                tightest_forward(edges, screen.max_discount)
            });
        estimates.push(estimate);
    }
    if chain.spec.is_futures() {
        return futures_references(chain, estimates);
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
            spot,
            forward: f.unwrap_or(spot),
        })
        .collect())
}

fn futures_references(
    chain: &PreparedChain<'_>,
    mut estimates: Vec<Option<f64>>,
) -> Result<Vec<ForwardReference>> {
    // Fill gaps from the same delivery before considering the supplied spot.
    for group in chain.calendar.groups() {
        let mut observed: Vec<_> = group
            .expiries()
            .iter()
            .filter_map(|&j| estimates[j])
            .collect();
        if !observed.is_empty() {
            let price = median(&mut observed);
            for &j in group.expiries() {
                estimates[j].get_or_insert(price);
            }
        }
    }
    estimates
        .into_iter()
        .enumerate()
        .map(|(j, estimate)| match (estimate, chain.spot_ref) {
            (Some(price), _) => Ok(ForwardReference::Observed(price)),
            (None, Some(spot)) => Ok(ForwardReference::SpotFallback(spot)),
            (None, None) => bail!(UnfoldError::insufficient_quotes(format!(
                "{}: need a positive parity forward, public_forward or spot_ref",
                chain.calendar.group_of(j).display_name()
            ))),
        })
        .collect()
}

/// At a daily price limit a published future can diverge from near-ATM
/// parity. Taper its influence as the median relative discrepancy grows.
fn futures_weight(
    chain: &PreparedChain<'_>,
    published: f64,
    rough: f64,
    screen: &DiscountScreen<'_>,
) -> f64 {
    let mut pairs = Vec::new();
    for pair in screen.pairs.iter() {
        if (pair.strike.max(1e-8) / rough.max(1e-8)).ln().abs() > 0.12 {
            continue;
        }
        let interval = chain
            .raw_spread(pair.call)
            .minus(chain.raw_spread(pair.put));
        pairs.push((published - pair.strike, interval, chain.pair_tick(*pair)));
    }
    if pairs.len() < 2 {
        return FULL_WEIGHT;
    }
    let discrepancy_at = |discount: f64| {
        let errors = pairs.iter().map(|&(distance, interval, _)| {
            let value = discount * distance;
            (interval.bid - value).max(value - interval.ask).max(0.0)
        });
        sample_median(errors) / published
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
    j: usize,
    premiums: ExercisePremiums<'_>,
    reference: ForwardReference,
    published: Option<ForwardAnchor>,
    screen: &DiscountScreen<'_>,
) -> Vec<Interval> {
    let expiry = chain.expiries[j];
    let forward = match published {
        Some(anchor) if anchor.weight >= 100.0 => anchor.price,
        _ => reference.price(),
    };
    // Raw American asks must cover immediate exercise. European futures
    // need only cover discounted intrinsic at the lowest feasible discount.
    let floor_factor = if chain.spec.is_american() {
        1.0
    } else {
        screen.bounds.0
    };
    let american_spot = match reference {
        ForwardReference::Spot { spot, .. } if chain.spec.is_american() => Some(spot),
        _ => None,
    };
    let interval = |pair: StrikePair| {
        let call = chain.european_spread(pair.call, premiums);
        let put = chain.european_spread(pair.put, premiums);
        let difference = call.minus(put);
        Interval {
            call: pair.call,
            pair_tick: chain.pair_tick(pair),
            strike: pair.strike,
            lower: difference.bid,
            upper: difference.ask,
            mid_difference: call.midpoint().value() - put.midpoint().value(),
            reliability: 1.0,
        }
    };

    let mut selected = Vec::with_capacity(screen.pairs.len());
    for &pair in screen.pairs.iter() {
        if published.is_some() && !usable_future(chain, pair, forward, floor_factor) {
            continue;
        }
        if american_spot.is_some_and(|spot| {
            !usable_american_spot(
                chain,
                pair,
                spot,
                expiry.maturity,
                premiums.is_stripped().then(|| premiums.at(pair.put)),
            )
        }) {
            continue;
        }
        selected.push(interval(pair));
    }

    // Keep up to five nearest pairs unless the publication was disabled.
    // In that case rejected pairs cannot stand in for a delivery anchor.
    if selected.is_empty()
        && !screen.pairs.is_empty()
        && published.as_ref().is_none_or(ForwardAnchor::is_active)
    {
        let mut ranked = screen.pairs.to_vec();
        ranked.sort_by(|a, b| {
            (a.strike - forward)
                .abs()
                .total_cmp(&(b.strike - forward).abs())
        });
        selected.extend(ranked.into_iter().take(5).map(interval));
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
    let usable = |row, intrinsic: f64| {
        let spread = chain.raw_spread(row);
        spread.ask.value() >= floor_factor * intrinsic.max(0.0) - 2.0 * chain.rows[row].tick
            && spread.width() <= 0.04 * forward
    };
    (pair.strike.max(1e-8) / forward).ln().abs() <= 0.08
        && usable(pair.call, forward - pair.strike)
        && usable(pair.put, pair.strike - forward)
}

fn usable_american_spot(
    chain: &PreparedChain<'_>,
    pair: StrikePair,
    spot: f64,
    maturity: f64,
    put_premium: Option<ExercisePremium>,
) -> bool {
    let strike = pair.strike;
    let call = chain.raw_spread(pair.call);
    let put = chain.raw_spread(pair.put);
    let width = call.width().max(put.width());
    if !usable_american_range(strike, spot, width, put_premium.is_some()) {
        return false;
    }
    let (time_value, premium, tick) = if strike > spot * 1.02 {
        (
            put.midpoint().value() - (strike - spot),
            put_premium.filter(|_| strike > spot * 1.05),
            chain.rows[pair.put].tick,
        )
    } else if strike < spot * 0.98 {
        (
            call.midpoint().value() - (spot - strike),
            None,
            chain.rows[pair.call].tick,
        )
    } else {
        return true;
    };
    informative_time_value(time_value, premium, spot, tick, maturity)
}

pub(crate) fn usable_american_range(strike: f64, spot: f64, width: f64, adjusted: bool) -> bool {
    // Until the first premium estimate, use a narrower upper strike range.
    let log_strike = (strike.max(1e-8) / spot).ln();
    let upper = if adjusted { 0.45 } else { 0.30 };
    (-0.75..=upper).contains(&log_strike) && width <= 0.12 * spot
}

// Exercise-dominated prices convey little information about European value.
pub(crate) fn informative_time_value(
    time_value: f64,
    premium: Option<ExercisePremium>,
    spot: f64,
    tick: f64,
    maturity: f64,
) -> bool {
    let floor = (0.012 * spot * maturity.min(1.0)).max(2.0 * tick);
    time_value >= floor
        && premium.is_none_or(|p| p.value() <= 0.65 * time_value || p.value() <= 5.0 * tick)
}

#[cfg(test)]
mod tests {
    use approx::abs_diff_eq;

    use super::CarryConfig;
    use super::DiscountScreen;
    use super::ForwardReference;
    use super::near_forward;
    use super::select_pairs;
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
    use crate::carry::estimate_carry;
    use crate::prices::ExercisePremium;
    use crate::prices::ExercisePremiums;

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
        let carry = estimate_carry(&chain.prepare()?, None, &cfg)?;
        for (&f, source) in carry.forwards().iter().zip(carry.sources()) {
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
        let result = estimate_carry(&chain.prepare()?, None, &cfg);
        assert!(matches!(result, Err(e) if e.kind() == ErrorKind::InsufficientQuotes));
        chain.spot_ref = Some(101.0);
        let carry = estimate_carry(&chain.prepare()?, None, &cfg)?;
        assert_eq!(carry.sources(), &[CarrySource::SpotReference]);
        assert_eq!(carry.forwards(), &[101.0]);
        Ok(())
    }

    #[test]
    fn fallback_pairs_still_remove_both_exercise_premiums() -> crate::Result<()> {
        // The only strike lies outside the American spot screen. Put comes
        // first in the input, so its premium is in the first slot as well.
        let quotes = vec![
            Quote::put(200.0, 102.0, 102.5),
            Quote::call(200.0, 1.0, 1.5),
        ];
        let chain = OptionChain::new(
            ContractSpec::linear_spot(American),
            0.01,
            vec![ExpiryQuotes::new(0.5, quotes)],
        );
        let prepared = chain.prepare()?;
        let reference = ForwardReference::Spot {
            spot: 100.0,
            forward: 100.0,
        };
        let values = [1.0, 0.25].map(ExercisePremium::new);
        let premiums = ExercisePremiums::Stripped(&values);
        let screen = DiscountScreen::new(&prepared, 0, premiums, (1.0, 1.0));
        let pairs = select_pairs(&prepared, 0, premiums, reference, None, &screen);
        assert_eq!(pairs.len(), 1);
        assert_eq!((pairs[0].lower, pairs[0].upper), (-100.75, -99.75));
        assert_eq!(pairs[0].mid_difference, -100.25);
        Ok(())
    }
}
