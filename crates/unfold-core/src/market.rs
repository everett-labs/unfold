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

//! Quote checks shared by the wing prior and the spline in one fitting pass.
//! Check monotonicity on observed prices and convexity on European equivalents.

use std::collections::HashMap;
use std::collections::HashSet;

use crate::carry::CarryCurve;
use crate::chain::OptionKind;
use crate::chain::PreparedChain;
use crate::prices::EuropeanPrice;
use crate::prices::ExercisePremiums;

/// Carry and premiums change between American passes. Row indices always refer
/// to the unfiltered chain, including single-sided quotes.
pub(crate) struct CalibrationQuotes<'a> {
    pub chain: &'a PreparedChain<'a>,
    pub carry: &'a CarryCurve,
    pub premiums: ExercisePremiums<'a>,
    pub outliers: Outliers,
}

impl<'a> CalibrationQuotes<'a> {
    pub fn new(
        chain: &'a PreparedChain<'a>,
        carry: &'a CarryCurve,
        premiums: ExercisePremiums<'a>,
    ) -> Self {
        Self {
            chain,
            carry,
            premiums,
            outliers: Outliers::detect(chain, carry, premiums),
        }
    }
}

#[derive(Default)]
pub(crate) struct Outliers {
    pub rows: HashSet<usize>,
    /// In maturity order, independent of delivery groups.
    pub expiries: Vec<ExpiryConflicts>,
}

/// Same-kind shortfalls beyond the one-tick allowance.
pub(crate) struct ExpiryConflicts {
    /// Largest bid excess on the final screened grid.
    pub residual_excess_ticks: f64,
    /// One entry per exclusion, measured in that quote's ticks at removal.
    pub excluded_excess_ticks: Vec<f64>,
    /// Two-sided OTM quotes remaining on the grid.
    pub retained_quotes: usize,
}

/// Screening bounds may combine several quotes or have an unbounded side.
#[derive(Clone, Copy)]
pub(crate) struct NormalizedBounds {
    pub bid: f64,
    pub ask: f64,
}

/// On each side, check monotonicity in contract units. Across the forward,
/// compare puts and calls as normalized calls so one chord can span both sides.
#[derive(Clone, Copy)]
struct CallSpread {
    row: usize,
    kind: OptionKind,
    x: f64,
    prices: NormalizedBounds,
    paired_bid: Option<f64>,
    paired_ask: Option<f64>,
    tick: f64,
}

impl CallSpread {
    fn new(
        chain: &PreparedChain<'_>,
        i: usize,
        x: f64,
        scale: f64,
        premiums: ExercisePremiums<'_>,
        paired: Option<usize>,
    ) -> Self {
        let row = &chain.rows[i];
        let spread = chain.european_spread(i, premiums);
        let (paired_bid, paired_ask) = if let (Some(other), ExercisePremiums::Stripped(_)) =
            (paired, premiums)
        {
            let kind = chain.rows[other].kind;
            let normalize = |price: EuropeanPrice| price.to_normalized_call(kind, scale, x).value();
            (
                chain.european_bid(other, premiums).map(normalize),
                chain.european_ask(other, premiums).map(normalize),
            )
        } else {
            (None, None)
        };
        let call = spread.to_normalized_call(row.kind, scale, x);
        Self {
            row: i,
            kind: row.kind,
            x,
            prices: NormalizedBounds {
                bid: call.bid.value(),
                ask: call.ask.value(),
            },
            paired_bid,
            paired_ask,
            tick: row.tick / scale,
        }
    }

    // A shifted forward can move the parity conversion away from the observed
    // quote of the kind being tested. Widen each bound independently so a
    // missing bid cannot discard a supporting ask, or vice versa.
    fn bounds_for(self, kind: OptionKind) -> NormalizedBounds {
        let mut prices = self.prices;
        if kind != self.kind {
            if let Some(bid) = self.paired_bid {
                prices.bid = prices.bid.min(bid);
            }
            if let Some(ask) = self.paired_ask {
                prices.ask = prices.ask.max(ask);
            }
        }
        prices
    }
}

impl Outliers {
    fn detect(
        chain: &PreparedChain<'_>,
        carry: &CarryCurve,
        premiums: ExercisePremiums<'_>,
    ) -> Self {
        let mut checks = Self::default();
        for (j, rows) in chain.expiry_rows().enumerate() {
            let (excluded, stats) = Self::check_expiry(chain, carry, premiums, j, rows);
            checks.rows.extend(excluded);
            checks.expiries.push(stats);
        }
        checks
    }

    fn check_expiry(
        chain: &PreparedChain<'_>,
        carry: &CarryCurve,
        premiums: ExercisePremiums<'_>,
        j: usize,
        rows: std::ops::Range<usize>,
    ) -> (Vec<usize>, ExpiryConflicts) {
        let mut spreads = Vec::new();
        let scale = carry.premium_scale(j);
        // Rows retain input order. Unlike carry pairs, mixed bounds can use
        // either side of an opposite-kind quote at the same strike.
        let mut by_contract = HashMap::new();
        if chain.spec.is_american() && premiums.is_stripped() {
            by_contract.reserve(rows.len());
            for i in rows.clone() {
                let row = &chain.rows[i];
                by_contract.insert((row.strike.to_bits(), row.kind), i);
            }
        }
        for i in rows {
            let row = &chain.rows[i];
            if row.raw_spread().is_none() {
                continue;
            }
            let x = row.strike / carry.f[j];
            if !row.kind.is_otm(x) {
                continue;
            }
            let opposite = match row.kind {
                OptionKind::Call => OptionKind::Put,
                OptionKind::Put => OptionKind::Call,
            };
            let paired = by_contract.get(&(row.strike.to_bits(), opposite)).copied();
            spreads.push(CallSpread::new(chain, i, x, scale, premiums, paired));
        }
        spreads.sort_by(|a, b| {
            chain.rows[a.row]
                .strike
                .total_cmp(&chain.rows[b.row].strike)
        });
        Screen {
            chain,
            quotes: spreads,
            // Parity cannot connect raw American quotes on the initial pass.
            skip_mixed: chain.spec.is_american() && !premiums.is_stripped(),
        }
        .exclusions()
    }
}

struct Screen<'a> {
    chain: &'a PreparedChain<'a>,
    quotes: Vec<CallSpread>,
    skip_mixed: bool,
}

// Resolve the boundary in price units before division magnifies roundoff.
// Keep the original tick count for genuine violations and their penalties.
fn shortfall_ticks(shortfall: f64, tick: f64, roundoff: f64) -> f64 {
    let tick = tick.max(1e-12);
    if shortfall > tick && shortfall <= tick + roundoff {
        1.0
    } else {
        shortfall / tick
    }
}

fn exceeds_one_tick(ticks: f64) -> bool {
    ticks > 1.0
}

// Strike errors enter with the same weights as prices, scaled by the
// slope. Extrapolation gives the far quote a negative weight.
fn line_roundoff(x: f64, (xa, a): (f64, f64), (xb, b): (f64, f64), weight: f64) -> f64 {
    let slope = ((b - a) / (xb - xa)).abs();
    let scale = |x: f64, price: f64| 1.0 + x + price.abs() + slope * x;
    f64::EPSILON * ((1.0 - weight) * scale(xa, a) + weight.abs() * scale(xb, b) + slope * x)
}

// Parity uses 1 - x. Even when the converted quote is tiny, roundoff
// depends on the original normalized prices and strike.
pub(crate) fn exceeds_normalized_tick(bid: f64, ask: f64, tick: f64, x: f64) -> bool {
    let roundoff = f64::EPSILON * (1.0 + x + bid.abs() + ask.abs());
    bid - ask > tick + roundoff
}

// A bid is tested against one ask for monotonicity or two for convexity.
// Each shortfall is expressed in the corresponding quote's own ticks.
#[derive(Clone, Copy)]
struct Check<const N: usize> {
    bid: usize,
    bid_ticks: f64,
    asks: [(usize, f64); N],
}

impl<const N: usize> Check<N> {
    fn violated(self) -> bool {
        exceeds_one_tick(self.bid_ticks) || self.asks.iter().any(|&(_, t)| exceeds_one_tick(t))
    }

    fn record(self, witnesses: &mut [Witnesses]) {
        witnesses[self.bid].bids += 1;
        for (i, _) in self.asks {
            witnesses[i].asks += 1;
        }
    }

    fn culprit(&self, evidence: &[Evidence]) -> Option<(usize, f64)> {
        // With a bid inside one tick, extrapolation can magnify the same
        // discrepancy. A smoother curve alone cannot implicate an ask.
        let compare = if exceeds_one_tick(self.bid_ticks) {
            Evidence::compare
        } else {
            Evidence::compare_counts
        };
        let stronger = |i: usize, j: usize| compare(&evidence[i], &evidence[j]).is_gt();
        let unique_ask = self.asks.into_iter().find(|&(i, ticks)| {
            ticks > 0.0
                && stronger(i, self.bid)
                && self
                    .asks
                    .iter()
                    .all(|&(j, t)| j == i || t <= 0.0 || stronger(i, j))
        });
        let (index, ticks) = unique_ask.unwrap_or((self.bid, self.bid_ticks));
        (exceeds_one_tick(ticks) && evidence[index].resolved_conflicts > 0)
            .then_some((index, ticks))
    }

    // Mixed chords can implicate a quote but never raise the penalty.
    fn same_kind_excess(&self, quotes: &[CallSpread], ticks: f64) -> f64 {
        let kind = quotes[self.bid].kind;
        if self.asks.iter().all(|&(i, _)| quotes[i].kind == kind) {
            (ticks - 1.0).max(0.0)
        } else {
            0.0
        }
    }

    // A positive shortfall implies a nonzero gap.
    fn extrapolation_roundoff(&self, quotes: &[CallSpread], i: usize) -> f64 {
        let Some(&(j, _)) = self.asks.iter().find(|&&(j, _)| j != i) else {
            return 0.0; // A monotonicity check has no extrapolation.
        };
        let [end, mid, far] = [i, self.bid, j].map(|k| quotes[k]);
        let gap = (mid.x - far.x).abs();
        let r = (mid.x - end.x).abs() / gap;
        let bid = mid.bounds_for(end.kind).bid;
        let ask = far.bounds_for(end.kind).ask;
        line_roundoff(end.x, (mid.x, bid), (far.x, ask), -r)
    }

    fn nomination(&self, evidence: &[Evidence], quotes: &[CallSpread]) -> Option<(usize, f64)> {
        // Removing a high bid can expose an adjacent bad bid, leaving the count
        // unchanged. Break ties only if an opposite ask also falls short of
        // the bound required to clear each competing ask's violation.
        let q = quotes[self.bid];
        let resolved = evidence[self.bid].resolved_conflicts;
        let high = resolved >= 0
            && exceeds_one_tick(self.bid_ticks)
            && q.paired_ask
                .is_some_and(|ask| exceeds_normalized_tick(q.prices.bid, ask, q.tick, q.x))
            && self.asks.iter().all(|&(i, ticks)| {
                let q = quotes[i];
                let required = q.prices.ask + ticks * q.tick;
                resolved >= evidence[i].resolved_conflicts
                    && (ticks <= 0.0
                        || q.paired_ask.is_some_and(|ask| {
                            let lower = required - self.extrapolation_roundoff(quotes, i);
                            exceeds_normalized_tick(lower, ask, q.tick, q.x)
                        }))
            });
        let (index, ticks) = if high {
            (self.bid, self.bid_ticks)
        } else {
            self.culprit(evidence)?
        };
        Some((index, self.same_kind_excess(quotes, ticks)))
    }
}

#[derive(Clone, Copy, Default)]
struct Witnesses {
    bids: i32,
    asks: i32,
    curvature: f64,
}

struct Evidence {
    resolved_conflicts: i32,
    directional_witnesses: i32,
    curvature_drop: f64,
}

impl Evidence {
    fn compare_counts(&self, other: &Self) -> std::cmp::Ordering {
        self.resolved_conflicts
            .cmp(&other.resolved_conflicts)
            .then(self.directional_witnesses.cmp(&other.directional_witnesses))
    }

    fn compare(&self, other: &Self) -> std::cmp::Ordering {
        self.compare_counts(other)
            .then(self.curvature_drop.total_cmp(&other.curvature_drop))
    }
}

enum Inspection {
    Exclude { index: usize, excess_ticks: f64 },
    Done { residual_excess_ticks: f64 },
}

impl Screen<'_> {
    // Reassess overlapping conflicts after each exclusion. Only the final
    // grid can tell us which conflicts survived screening.
    fn exclusions(mut self) -> (Vec<usize>, ExpiryConflicts) {
        let mut excluded = Vec::new();
        let mut excluded_excess_ticks = Vec::new();
        let residual_excess_ticks = loop {
            match self.inspect() {
                Inspection::Exclude {
                    index,
                    excess_ticks,
                } => {
                    excluded.push(self.quotes.remove(index).row);
                    excluded_excess_ticks.push(excess_ticks);
                }
                Inspection::Done {
                    residual_excess_ticks,
                } => break residual_excess_ticks,
            }
        };
        let stats = ExpiryConflicts {
            residual_excess_ticks,
            excluded_excess_ticks,
            retained_quotes: self.quotes.len(),
        };
        (excluded, stats)
    }

    fn inspect(&self) -> Inspection {
        let mut before = vec![Witnesses::default(); self.quotes.len()];
        let mut crossings = Vec::new();
        let mut chords = Vec::new();
        for pair in self.outward_pairs() {
            if pair.violated() {
                pair.record(&mut before);
                crossings.push(pair);
            }
        }
        for i in 1..self.quotes.len().saturating_sub(1) {
            let (chord, curvature) = self.chord(i - 1, i, i + 1);
            for row in &mut before[i - 1..=i + 1] {
                row.curvature += curvature;
            }
            if chord.violated() {
                chord.record(&mut before);
                chords.push(chord);
            }
        }

        if crossings.is_empty() && chords.is_empty() {
            return Inspection::Done {
                residual_excess_ticks: 0.0,
            };
        }
        let evidence: Vec<_> = before
            .into_iter()
            .enumerate()
            .map(|(i, witnesses)| self.evidence(i, witnesses))
            .collect();
        let pairs = crossings
            .iter()
            .filter_map(|p| p.nomination(&evidence, &self.quotes));
        let triples = chords
            .iter()
            .filter_map(|c| c.nomination(&evidence, &self.quotes));
        let nominations: Vec<_> = pairs.chain(triples).collect();
        // Break global ties by raw strike only after each conflict has
        // independently identified a suspect.
        let worst = nominations
            .iter()
            .map(|&(i, _)| i)
            .max_by(|&i, &j| evidence[i].compare(&evidence[j]).then(i.cmp(&j)));
        if let Some(index) = worst {
            // Only checks that nominated this row can set its severity.
            let excess_ticks = nominations
                .into_iter()
                .filter_map(|(i, excess)| (i == index).then_some(excess))
                .fold(0.0, f64::max);
            return Inspection::Exclude {
                index,
                excess_ticks,
            };
        }
        let pairs = crossings
            .iter()
            .map(|p| p.same_kind_excess(&self.quotes, p.bid_ticks));
        let triples = chords
            .iter()
            .map(|c| c.same_kind_excess(&self.quotes, c.bid_ticks));
        Inspection::Done {
            residual_excess_ticks: pairs.chain(triples).fold(0.0, f64::max),
        }
    }

    // An earlier ask need not be the lowest to cross in its own tick.
    fn outward_pairs(&self) -> impl Iterator<Item = Check<1>> {
        let seam = self.quotes.partition_point(|s| s.kind == OptionKind::Put);
        let puts = (0..seam).flat_map(|inner| (0..inner).map(move |outer| (inner, outer)));
        let calls = (seam..self.quotes.len())
            .flat_map(move |outer| (seam..outer).map(move |inner| (inner, outer)));
        puts.chain(calls).map(|(inner, outer)| {
            let row = |i: usize| self.quotes[i].row;
            let bid = self.chain.raw_spread(row(outer)).bid.value();
            let ask = self.chain.raw_spread(row(inner)).ask.value();
            let roundoff = f64::EPSILON * (bid.abs() + ask.abs());
            let ticks = |i| shortfall_ticks(bid - ask, self.chain.rows[row(i)].tick, roundoff);
            Check {
                bid: outer,
                bid_ticks: ticks(outer),
                asks: [(inner, ticks(inner))],
            }
        })
    }

    // The same inequality can mean a high middle bid or a low ask at either
    // end. Solve for each price in its own tick and parity bounds.
    fn chord(&self, l: usize, m: usize, r: usize) -> (Check<2>, f64) {
        let [left, mid, right] = [l, m, r].map(|i| self.quotes[i]);
        let check = |left_low, mid_high, right_low| Check {
            bid: m,
            bid_ticks: mid_high,
            asks: [(l, left_low), (r, right_low)],
        };
        let span = right.x - left.x;
        if span <= 1e-12 || (self.skip_mixed && left.kind != right.kind) {
            return (check(0.0, 0.0, 0.0), 0.0);
        }
        let left_bounds = left.bounds_for(mid.kind);
        let right_bounds = right.bounds_for(mid.kind);
        let weight = (mid.x - left.x) / span;
        let interpolated_ask = (1.0 - weight) * left_bounds.ask + weight * right_bounds.ask;
        let roundoff = line_roundoff(
            mid.x,
            (left.x, left_bounds.ask),
            (right.x, right_bounds.ask),
            weight,
        );
        let mid_high = shortfall_ticks(mid.prices.bid - interpolated_ask, mid.tick, roundoff);
        let left_low = self.ask_shortfall(l, mid, right);
        let right_low = self.ask_shortfall(r, mid, left);

        // The minimum change of slope consistent with the spreads is zero
        // whenever a straight line passes through all three intervals.
        let curvature = if mid.x - left.x <= 1e-12 || right.x - mid.x <= 1e-12 {
            0.0
        } else {
            let bend = |lo: f64, centre: f64, hi: f64| {
                (hi - centre) / (right.x - mid.x) - (centre - lo) / (mid.x - left.x)
            };
            let up = bend(left_bounds.bid, mid.prices.ask, right_bounds.bid);
            let down = -bend(left_bounds.ask, mid.prices.bid, right_bounds.ask);
            up.max(down).max(0.0).powi(2) / span
        };
        (check(left_low, mid_high, right_low), curvature)
    }

    fn ask_shortfall(&self, i: usize, mid: CallSpread, far: CallSpread) -> f64 {
        let end = self.quotes[i];
        let gap = (mid.x - far.x).abs();
        // Parity alone cannot disqualify the only quote of its kind.
        let edge = i == 0 || i + 1 == self.quotes.len();
        if gap <= 1e-12 || (edge && end.kind != mid.kind) {
            return 0.0;
        }
        let bid = mid.bounds_for(end.kind).bid;
        let ask = far.bounds_for(end.kind).ask;
        let r = (mid.x - end.x).abs() / gap;
        let lower = bid + r * (bid - ask);
        let roundoff = line_roundoff(end.x, (mid.x, bid), (far.x, ask), -r);
        shortfall_ticks(lower - end.prices.ask, end.tick, roundoff)
    }

    // Deleting i removes every incident crossing and chord. No pair is
    // created, and only the two chords bridging the gap can be new.
    fn evidence(&self, i: usize, before: Witnesses) -> Evidence {
        let mut resolved_conflicts = before.bids + before.asks;
        let mut curvature_drop = before.curvature;
        let n = self.quotes.len();
        let left = (i >= 2 && i + 1 < n).then(|| self.chord(i - 2, i - 1, i + 1));
        let right = (i >= 1 && i + 2 < n).then(|| self.chord(i - 1, i + 1, i + 2));
        for (chord, curvature) in [left, right].into_iter().flatten() {
            resolved_conflicts -= i32::from(chord.violated());
            curvature_drop -= curvature;
        }
        Evidence {
            resolved_conflicts,
            directional_witnesses: before.bids.max(before.asks),
            curvature_drop,
        }
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::CalibrationQuotes;
    use super::Outliers;
    use crate::ContractSpec;
    use crate::ExerciseStyle;
    use crate::ExerciseStyle::American;
    use crate::ExerciseStyle::European;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::OptionKind::Call;
    use crate::OptionKind::Put;
    use crate::PremiumStyle::FuturesStyle;
    use crate::Quote;
    use crate::carry::estimate_carry;
    use crate::prices::ExercisePremium;
    use crate::prices::ExercisePremiums;
    use crate::prices::ExercisePremiums::Stripped;
    use crate::prices::ExercisePremiums::Unstripped;

    const ZERO: ExercisePremium = ExercisePremium::ZERO;

    fn screen(
        exercise: ExerciseStyle,
        quotes: &[Quote],
        premiums: ExercisePremiums<'_>,
    ) -> Outliers {
        let mut expiry = ExpiryQuotes::new(1.0, quotes.to_vec());
        expiry.public_forward = Some(100.0);
        let spec = ContractSpec::linear_futures(exercise, FuturesStyle);
        let input = OptionChain::new(spec, 0.01, vec![expiry]);
        let chain = input.prepare().unwrap();
        // Pin the pricing units independently of the solver and the injected premiums.
        let mut carry = estimate_carry(&chain, None, &Default::default()).unwrap();
        carry.f[0] = 100.0;
        carry.d[0] = 1.0;
        carry.a[0] = 100.0;
        CalibrationQuotes::new(&chain, &carry, premiums).outliers
    }

    #[test]
    fn mixed_chord_uses_each_rows_exercise_premium() {
        let mut quotes = [
            Quote::put(99.0, 2.59, 2.61),
            Quote::call(100.0, 3.19, 3.21),
            Quote::call(101.0, 2.59, 2.61),
        ];
        let zero = Stripped(&[ZERO; 3]);
        let values = [0.0, 0.20, 0.20].map(ExercisePremium::new);
        let adjusted = Stripped(&values);
        assert_eq!(screen(European, &quotes, Unstripped).rows, [1].into());
        assert_eq!(screen(European, &quotes, zero).rows, [1].into());
        assert_eq!(screen(American, &quotes, zero).rows, [1].into());
        assert!(screen(American, &quotes, Unstripped).rows.is_empty());
        assert!(screen(American, &quotes, adjusted).rows.is_empty());

        quotes[1] = Quote::call(100.0, 3.29, 3.31);
        assert_eq!(screen(American, &quotes, adjusted).rows, [1].into());
    }

    #[test]
    fn mixed_lower_bound_waits_for_premiums_and_uses_the_tested_tick() {
        let mut quotes = [
            Quote::put(97.0, 1.72, 1.73),
            Quote::put(98.0, 2.16, 2.18),
            Quote::put(99.0, 2.60, 2.61),
            Quote::call(100.0, 2.99, 3.012),
            Quote::call(101.0, 2.59, 2.60),
        ];
        assert!(screen(European, &quotes, Unstripped).rows.is_empty());
        quotes[3].tick = Some(0.005);
        // Without P97 all three suspects resolve the same single conflict.
        assert!(screen(European, &quotes[1..], Unstripped).rows.is_empty());
        assert!(screen(American, &quotes, Unstripped).rows.is_empty());
        assert_eq!(screen(European, &quotes, Unstripped).rows, [3].into());
        assert_eq!(
            screen(American, &quotes, Stripped(&[ZERO; 5])).rows,
            [3].into()
        );
        let premiums = [0.0, 0.0, 0.01, 0.0, 0.0].map(ExercisePremium::new);
        let adjusted = screen(American, &quotes, Stripped(&premiums));
        assert!(adjusted.rows.is_empty());
    }

    #[test]
    fn mixed_lower_bound_from_higher_strikes_also_waits_for_premiums() {
        let mut quotes = vec![
            Quote::put(98.0, 2.09, 2.10),
            Quote::put(99.0, 2.49, 2.512),
            Quote::call(100.0, 3.10, 3.11),
            Quote::call(101.0, 2.66, 2.68),
            Quote::call(102.0, 2.22, 2.23),
        ];
        assert!(screen(European, &quotes, Unstripped).rows.is_empty());
        quotes[1].tick = Some(0.005);
        assert!(
            screen(American, &quotes[..4], Stripped(&[ZERO; 4]))
                .rows
                .is_empty()
        );
        assert!(screen(American, &quotes, Unstripped).rows.is_empty());
        assert_eq!(
            screen(American, &quotes, Stripped(&[ZERO; 5])).rows,
            [1].into()
        );
        let premiums = [0.0, 0.0, 0.01, 0.0, 0.0].map(ExercisePremium::new);
        let adjusted = screen(American, &quotes, Stripped(&premiums));
        assert!(adjusted.rows.is_empty());

        // A bid-only P100 can also relax the lower bound on P99, but only
        // after subtracting P100's own premium.
        quotes.push(Quote::bid_only(Put, 100.0, 3.10));
        assert_eq!(
            screen(American, &quotes, Stripped(&[ZERO; 6])).rows,
            [1].into()
        );
        let premiums = [0.0, 0.0, 0.0, 0.0, 0.0, 0.10].map(ExercisePremium::new);
        let adjusted = screen(American, &quotes, Stripped(&premiums));
        assert!(adjusted.rows.is_empty());
    }

    #[test]
    fn innermost_put_keeps_its_same_kind_lower_bound_on_pass_zero() {
        let mut quotes = [
            Quote::put(96.0, 1.06, 1.07),
            Quote::put(97.0, 1.59, 1.60),
            Quote::put(98.0, 2.10, 2.11),
            Quote::put(99.0, 2.58, 2.59),
            Quote::call(100.0, 3.09, 3.10),
        ];
        quotes[3].tick = Some(0.005);
        // Without P96 the only same-kind chord is ambiguous. With P96
        // removing either P97 or P98 still leaves a violated put chord.
        assert!(screen(American, &quotes[1..], Unstripped).rows.is_empty());
        assert_eq!(screen(American, &quotes, Unstripped).rows, [3].into());
    }

    #[test]
    fn monotonicity_uses_raw_prices_and_original_row_indices() {
        let quotes = [
            Quote::ask_only(Put, 99.0, 2.61),
            Quote::call(101.0, 3.19, 3.21),
            Quote::bid_only(Call, 100.5, 2.95),
            Quote::call(100.0, 2.99, 3.01),
        ];
        let premiums = [0.0, 0.40, 0.0, 0.0].map(ExercisePremium::new);
        let checks = screen(American, &quotes, Stripped(&premiums));
        assert_eq!(checks.rows, [1].into());
        // Neither one-sided row contributes support after the exclusion.
        let stats = &checks.expiries[0];
        assert_eq!(stats.retained_quotes, 1);
        assert_eq!(stats.excluded_excess_ticks.len(), 1);
        let raw_excess = (3.19 - 3.01) / 0.01 - 1.0;
        assert_abs_diff_eq!(stats.excluded_excess_ticks[0], raw_excess, epsilon = 1e-10);
    }

    #[test]
    fn same_kind_convexity_uses_unfiltered_premium_indices() {
        let quotes = [
            Quote::call(102.0, 2.59, 2.61),
            Quote::ask_only(Call, 100.5, 3.40),
            Quote::call(101.0, 3.19, 3.21),
            Quote::call(100.0, 3.59, 3.61),
        ];
        assert_eq!(screen(American, &quotes, Unstripped).rows, [2].into());
        let premiums = [0.0, 0.0, 0.10, 0.0].map(ExercisePremium::new);
        let adjusted = screen(American, &quotes, Stripped(&premiums));
        assert!(adjusted.rows.is_empty());
    }

    #[test]
    fn a_stale_opposite_ask_cannot_overrule_the_only_removal_that_clears_the_grid() {
        let mut quotes = [
            Quote::call(101.0, 3.69, 3.71),
            Quote::call(102.0, 3.59, 3.61),
            Quote::call(103.0, 3.24, 3.26),
            Quote::call(104.0, 2.94, 2.96),
            Quote::bid_only(Put, 101.0, 4.65),
            Quote::ask_only(Put, 102.0, 5.55),
            Quote::bid_only(Put, 103.0, 6.24),
        ];
        // Removing C102 merely moves the violated chord to C103.
        assert_eq!(
            screen(American, &quotes, Stripped(&[ZERO; 7])).rows,
            [0].into()
        );
        // Even two opposite asks corroborating the endpoints cannot change that.
        quotes[4] = Quote::put(101.0, 4.65, 4.71);
        quotes[6] = Quote::put(103.0, 6.24, 6.26);
        assert_eq!(
            screen(American, &quotes, Stripped(&[ZERO; 7])).rows,
            [0].into()
        );
    }

    #[test]
    fn tied_removals_need_confirming_asks() {
        let mut quotes = [
            Quote::call(101.0, 2.52, 2.54),
            Quote::call(102.0, 2.35, 2.37),
            Quote::call(103.0, 2.09, 2.11),
            Quote::call(104.0, 2.04, 2.06),
            Quote::bid_only(Put, 101.0, 3.52),
            Quote::ask_only(Put, 102.0, 4.30),
            Quote::bid_only(Put, 103.0, 5.09),
        ];
        // Removing either C102 or C103 restores convexity. Bid-only puts
        // cannot confirm the competing asks, but tight put spreads can.
        let adjusted = Stripped(&[ZERO; 7]);
        assert_eq!(screen(American, &quotes, adjusted).rows, [2].into());
        quotes[4] = Quote::put(101.0, 3.52, 3.54);
        quotes[6] = Quote::put(103.0, 5.09, 5.11);
        assert_eq!(screen(American, &quotes, adjusted).rows, [1].into());

        // A coarse tick keeps C103 inside its allowance. To break the tie,
        // the opposite ask must be more than a tick below the required 2.16.
        quotes[2].tick = Some(0.10);
        quotes[6] = Quote::bid_only(Put, 103.0, 5.09);
        assert!(screen(American, &quotes, adjusted).rows.is_empty());
        quotes[6] = Quote::ask_only(Put, 103.0, 5.06);
        assert!(screen(American, &quotes, adjusted).rows.is_empty());
        quotes[6] = Quote::ask_only(Put, 103.0, 5.05);
        assert_eq!(screen(American, &quotes, adjusted).rows, [1].into());
        // The opposite ask at the suspect bid must also clear its own tick.
        quotes[5] = Quote::ask_only(Put, 102.0, 4.34);
        assert!(screen(American, &quotes, adjusted).rows.is_empty());
    }

    #[test]
    fn confirming_asks_require_a_bid_more_than_one_tick_above_the_chord() {
        let mut quotes = [
            Quote::call(101.0, 3.00, 3.05),
            Quote::call(102.0, 2.66, 2.68),
            Quote::call(103.0, 2.20, 2.25),
            Quote::call(104.0, 2.11, 2.13),
            Quote::ask_only(Put, 101.0, 4.00),
            Quote::ask_only(Put, 102.0, 4.62),
            Quote::ask_only(Put, 103.0, 5.20),
        ];
        quotes[0].tick = Some(0.05);
        quotes[2].tick = Some(0.05);
        let adjusted = Stripped(&[ZERO; 7]);
        // The ask chord is 2.65. Both endpoints stay within their coarser ticks.
        assert!(screen(American, &quotes, adjusted).rows.is_empty());
        quotes[1].bid = Some(2.67);
        assert_eq!(screen(American, &quotes, adjusted).rows, [1].into());
    }

    #[test]
    fn uneven_strike_spacing_preserves_the_confirming_ask_boundary() {
        // A 0.20 drop extrapolated over four or ten steps requires 2.30
        // or 1.10. Each opposite ask is exactly one coarse tick below that.
        for ([l, m, r, outer], [low, last], [left, mid, ask], tick) in [
            (
                [101.50, 101.75, 102.75, 103.75],
                [2.20, 2.15],
                [4.80, 4.80, 4.95],
                0.10,
            ),
            (
                [101.44, 101.65, 103.75, 105.85],
                [0.92, 0.87],
                [4.74, 4.70, 4.65],
                0.20,
            ),
        ] {
            let mut quotes = [
                Quote::call(l, 3.28, 3.30),
                Quote::call(m, 3.10, 3.12),
                Quote::call(r, low, low + 0.02),
                Quote::call(outer, last, last + 0.02),
                Quote::ask_only(Put, l, left),
                Quote::ask_only(Put, m, mid),
                Quote::ask_only(Put, r, ask),
            ];
            quotes[2].tick = Some(tick);
            let adjusted = Stripped(&[ZERO; 7]);
            assert!(screen(American, &quotes, adjusted).rows.is_empty());
            quotes[6] = Quote::ask_only(Put, r, ask - 0.01);
            assert_eq!(screen(American, &quotes, adjusted).rows, [1].into());
        }
    }

    #[test]
    fn conflicting_parity_alone_cannot_disqualify_a_supported_call() {
        let mut quotes = [
            Quote::put(99.0, 2.59, 2.61),
            Quote::bid_only(Call, 99.0, 3.79),
            Quote::call(100.0, 3.19, 3.21),
            Quote::call(101.0, 2.59, 2.61),
        ];
        let values = [0.20, 0.0, 0.0, 0.0].map(ExercisePremium::new);
        let premiums = Stripped(&values);
        assert_eq!(screen(American, &quotes, premiums).rows, [2].into());
        quotes[1] = Quote::ask_only(Call, 99.0, 3.81);
        assert!(screen(American, &quotes, premiums).rows.is_empty());
        quotes[1] = Quote::call(99.0, 3.79, 3.81);
        assert!(screen(American, &quotes, premiums).rows.is_empty());
        quotes[2] = Quote::call(100.0, 3.29, 3.31);
        assert_eq!(screen(American, &quotes, premiums).rows, [2].into());
    }

    #[test]
    fn a_higher_ask_can_cross_in_its_own_finer_tick() {
        let mut quotes = [
            Quote::call(100.0, 1.95, 2.00),
            Quote::call(101.0, 2.00, 2.01),
            Quote::call(102.0, 2.03, 2.08),
            Quote::call(103.0, 2.03, 2.08),
        ];
        for i in [0, 2, 3] {
            quotes[i].tick = Some(0.05);
        }
        // One crossing alone cannot distinguish the fine ask from a bid
        // within its own tick. The second outer bid corroborates the ask.
        assert!(screen(European, &quotes[..3], Unstripped).rows.is_empty());
        assert_eq!(screen(European, &quotes, Unstripped).rows, [1].into());
        quotes.reverse();
        assert_eq!(screen(European, &quotes, Unstripped).rows, [2].into());
    }

    #[test]
    fn strike_order_survives_rounding_to_the_same_moneyness() {
        let k = 104.0_f64;
        let next = f64::from_bits(k.to_bits() + 1);
        assert_eq!(k / 100.0, next / 100.0);
        let mut quotes = [Quote::call(k, 2.00, 2.01), Quote::call(next, 2.03, 2.04)];
        assert_eq!(screen(European, &quotes, Unstripped).rows, [1].into());
        quotes.reverse();
        assert_eq!(screen(European, &quotes, Unstripped).rows, [0].into());
    }

    #[test]
    fn raw_crossings_identify_either_side_without_using_adjusted_prices() {
        // All European equivalents coincide. Only the raw quotes can expose
        // the crossed market, including at the ends of a one-sided chain.
        for (target, direction) in [(0, -1.0), (2, -1.0), (2, 1.0), (4, 1.0)] {
            for shift in [0.019, 0.021] {
                let mut prices = [2.0; 5];
                prices[target] += direction * shift;
                let premiums = prices.map(|p| ExercisePremium::new(p - 1.0));
                let quotes = std::array::from_fn::<_, 5, _>(|i| {
                    Quote::call(100.0 + i as f64, prices[i], prices[i] + 0.01)
                });
                let checks = screen(American, &quotes, Stripped(&premiums));
                let expected = (shift > 0.020).then_some(target);
                assert_eq!(checks.rows, expected.into_iter().collect(), "{prices:?}");
            }
        }
    }

    // The normalized call midpoints form a straight line through the seam.
    fn line() -> [Quote; 11] {
        std::array::from_fn(|i| {
            let offset = i as f64 - 5.0;
            let bid = 10.0 - 0.5 * offset.abs();
            let quote = if offset < 0.0 {
                Quote::put
            } else {
                Quote::call
            };
            quote(100.0 + offset, bid, bid + 0.01)
        })
    }

    fn shift(quote: &mut Quote, amount: f64) {
        quote.bid = quote.bid.map(|p| p + amount);
        quote.ask = quote.ask.map(|p| p + amount);
    }

    #[test]
    fn convexity_applies_the_tick_to_the_offending_quote_on_either_side_of_the_seam() {
        // One spread of slack for interpolation, two for extrapolation,
        // then the target's half-cent tick in both directions.
        for target in [2, 4, 5, 8] {
            for (inside, outside) in [(0.014, 0.016), (-0.024, -0.026)] {
                let mut quotes = line();
                quotes[target].tick = Some(0.005);
                shift(&mut quotes[target], inside);
                assert!(screen(European, &quotes, Unstripped).rows.is_empty());
                shift(&mut quotes[target], outside - inside);
                assert_eq!(screen(European, &quotes, Unstripped).rows, [target].into());
            }
        }
    }

    #[test]
    fn separated_outliers_cannot_frame_their_shared_neighbour() {
        for changes in [[0.2, 0.2], [-0.2, 0.2], [0.2, -0.2], [-0.2, -0.2]] {
            let mut quotes = line();
            shift(&mut quotes[3], changes[0]);
            shift(&mut quotes[5], changes[1]);
            assert_eq!(
                screen(European, &quotes, Unstripped).rows,
                [3, 5].into(),
                "{changes:?}"
            );
        }
    }

    #[test]
    fn a_chord_across_the_forward_flags_only_the_quote() {
        let quotes = [
            Quote::put(90.0, 0.5, 1.0),
            Quote::call(100.0, 8.0, 9.0),
            Quote::call(110.0, 0.9, 1.0),
        ];
        let checks = screen(European, &quotes, Unstripped);
        assert_eq!(checks.rows, [1].into());
        let stats = &checks.expiries[0];
        assert_eq!(stats.excluded_excess_ticks, [0.0]);
        assert_eq!(stats.residual_excess_ticks, 0.0);
    }

    #[test]
    fn a_bad_bid_must_not_invalidate_an_adjacent_ask() {
        let quotes = [
            Quote::call(100.0, 10.0, 10.1),
            Quote::call(110.0, 9.0, 9.1),
            Quote::call(120.0, 3.0, 3.1),
            Quote::call(130.0, 1.5, 1.6),
        ];
        let checks = screen(European, &quotes, Unstripped);
        assert_eq!(checks.rows, [1].into());
        let stats = &checks.expiries[0];
        let excess_at_110 = (9.0 - (10.1 + 3.1) / 2.0) / 0.01 - 1.0;
        assert_eq!(stats.excluded_excess_ticks.len(), 1);
        assert_abs_diff_eq!(
            stats.excluded_excess_ticks[0],
            excess_at_110,
            epsilon = 1e-10
        );
        assert_eq!(stats.residual_excess_ticks, 0.0);
    }
}
