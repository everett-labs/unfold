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
use crate::chain::Spread;

/// Carry and premiums change between American passes. Row indices always refer
/// to the unfiltered chain, including single-sided quotes.
pub(crate) struct CalibrationQuotes<'a> {
    pub chain: &'a PreparedChain<'a>,
    pub carry: &'a CarryCurve,
    pub premiums: Option<&'a [f64]>,
    pub outliers: Outliers,
}

impl<'a> CalibrationQuotes<'a> {
    pub fn new(
        chain: &'a PreparedChain<'a>,
        carry: &'a CarryCurve,
        premiums: Option<&'a [f64]>,
    ) -> Self {
        Self {
            chain,
            carry,
            premiums,
            outliers: Outliers::detect(chain, carry, premiums),
        }
    }

    pub fn premium(&self, row: usize) -> f64 {
        self.premiums.map_or(0.0, |values| values[row])
    }
}

#[derive(Default)]
pub(crate) struct Outliers {
    pub rows: HashSet<usize>,
    /// In the same order as the delivery calendar's groups.
    pub groups: Vec<ConflictStats>,
}

pub(crate) struct ConflictStats {
    pub max_violation_ticks: f64,
    pub fraction: f64,
}

/// On each side, check monotonicity in contract units. Across the forward,
/// compare puts and calls as normalized calls so one chord can span both sides.
#[derive(Clone, Copy)]
struct CallSpread {
    row: usize,
    kind: OptionKind,
    x: f64,
    prices: Spread,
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
        premiums: Option<&[f64]>,
        paired: Option<usize>,
    ) -> Self {
        let row = &chain.rows[i];
        let spread = chain.european_spread(i, premiums);
        let (paired_bid, paired_ask) = if let (Some(other), Some(premiums)) = (paired, premiums) {
            let quote = &chain.rows[other];
            let normalize = |price: f64| {
                quote
                    .kind
                    .normalized_call((price - premiums[other]).max(0.0), scale, x)
            };
            (quote.bid.map(normalize), quote.ask.map(normalize))
        } else {
            (None, None)
        };
        Self {
            row: i,
            kind: row.kind,
            x,
            prices: Spread {
                bid: row.kind.normalized_call(spread.bid, scale, x),
                ask: row.kind.normalized_call(spread.ask, scale, x),
            },
            paired_bid,
            paired_ask,
            tick: row.tick / scale,
        }
    }

    // A shifted forward can move the parity conversion away from the observed
    // quote of the kind being tested. Widen each bound independently so a
    // missing bid cannot discard a supporting ask, or vice versa.
    fn bounds_for(self, kind: OptionKind) -> Spread {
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
    fn detect(chain: &PreparedChain<'_>, carry: &CarryCurve, premiums: Option<&[f64]>) -> Self {
        let mut checks = Self::default();
        let ranges: Vec<_> = chain.expiry_rows().collect();
        for group in &chain.calendar.groups {
            let before = checks.rows.len();
            let mut count = 0;
            let mut max_violation_ticks = 0.0_f64;
            for &j in group {
                let (n, ticks) = checks.check_expiry(chain, carry, premiums, j, ranges[j].clone());
                count += n;
                max_violation_ticks = max_violation_ticks.max(ticks);
            }
            checks.groups.push(ConflictStats {
                max_violation_ticks,
                fraction: (checks.rows.len() - before) as f64 / count.max(1) as f64,
            });
        }
        checks
    }

    fn check_expiry(
        &mut self,
        chain: &PreparedChain<'_>,
        carry: &CarryCurve,
        premiums: Option<&[f64]>,
        j: usize,
        rows: std::ops::Range<usize>,
    ) -> (usize, f64) {
        let mut spreads = Vec::new();
        let scale = carry.premium_scale(j);
        // Rows retain input order. Unlike carry pairs, mixed bounds can use
        // either side of an opposite-kind quote at the same strike.
        let mut by_contract = HashMap::new();
        if chain.spec.is_american() && premiums.is_some() {
            by_contract.reserve(rows.len());
            for i in rows.clone() {
                let row = &chain.rows[i];
                by_contract.insert((row.strike.to_bits(), row.kind), i);
            }
        }
        for i in rows {
            let row = &chain.rows[i];
            if row.spread().is_none() {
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
        spreads.sort_by(|a, b| a.x.total_cmp(&b.x));
        let count = spreads.len();
        let (excluded, ticks) = Screen {
            chain,
            quotes: spreads,
            // Parity cannot connect raw American quotes on the initial pass.
            skip_mixed: chain.spec.is_american() && premiums.is_none(),
        }
        .exclusions();
        self.rows.extend(excluded);
        (count, ticks)
    }
}

struct Screen<'a> {
    chain: &'a PreparedChain<'a>,
    quotes: Vec<CallSpread>,
    skip_mixed: bool,
}

#[derive(Default)]
struct ChordCheck {
    left_low: f64,
    mid_high: f64,
    right_low: f64,
    curvature: f64,
}

#[derive(Default)]
struct WindowConflicts {
    total: i32,
    bid_witnesses: i32,
    curvature: f64,
}

struct Evidence {
    resolved_conflicts: i32,
    directional_witnesses: i32,
    curvature_drop: f64,
}

impl Evidence {
    fn compare(&self, other: &Self) -> std::cmp::Ordering {
        self.resolved_conflicts
            .cmp(&other.resolved_conflicts)
            .then(self.directional_witnesses.cmp(&other.directional_witnesses))
            .then(self.curvature_drop.total_cmp(&other.curvature_drop))
    }
}

impl Screen<'_> {
    // Measure severity once on the observed grid. Reassess overlapping
    // conflicts after each exclusion, without treating a suspect as evidence.
    fn exclusions(mut self) -> (Vec<usize>, f64) {
        let mut excluded = Vec::new();
        let (ticks, mut suspect) = self.inspect();
        while let Some(i) = suspect {
            excluded.push(self.quotes.remove(i).row);
            suspect = self.inspect().1;
        }
        (excluded, ticks)
    }

    fn inspect(&self) -> (f64, Option<usize>) {
        let mut suspects = Vec::new();
        let mut max_ticks = 0.0_f64;
        let seam = self.quotes.partition_point(|s| s.kind == OptionKind::Put);
        let puts = self.outward_pairs((0..seam).rev());
        let calls = self.outward_pairs(seam..self.quotes.len());
        for (inner, outer) in puts.chain(calls) {
            let [low, high] = self.crossing(inner, outer);
            max_ticks = max_ticks.max(high);
            suspects.extend(self.culprit(outer, [(inner, low), (outer, high)]));
        }
        for i in 1..self.quotes.len().saturating_sub(1) {
            let chord = self.chord(i - 1, i, i + 1);
            // A mixed chord can exclude a row but never raises the delivery penalty.
            if self.quotes[i - 1].kind == self.quotes[i + 1].kind {
                max_ticks = max_ticks.max(chord.mid_high);
            }
            let candidates = [
                (i - 1, chord.left_low),
                (i, chord.mid_high),
                (i + 1, chord.right_low),
            ];
            suspects.extend(self.culprit(i, candidates));
        }
        let worst = suspects.into_iter().max_by(|a, b| a.1.compare(&b.1));
        (max_ticks, worst.map(|(i, _)| i))
    }

    // Moving away from the forward, a bid cannot exceed any earlier ask.
    fn outward_pairs(
        &self,
        order: impl Iterator<Item = usize>,
    ) -> impl Iterator<Item = (usize, usize)> {
        let mut lowest = None;
        order.filter_map(move |i| {
            let previous = lowest;
            if previous.is_none_or(|j| self.raw(i).ask < self.raw(j).ask) {
                lowest = Some(i);
            }
            previous.map(|j| (j, i))
        })
    }

    fn raw(&self, i: usize) -> Spread {
        self.chain.spread(self.quotes[i].row)
    }

    fn crossing(&self, inner: usize, outer: usize) -> [f64; 2] {
        let excess = self.raw(outer).bid - self.raw(inner).ask;
        [inner, outer].map(|i| excess / self.chain.rows[self.quotes[i].row].tick.max(1e-12))
    }

    // The same inequality can mean a high middle bid or a low ask at either
    // end. Solve for each price in its own tick and parity bounds.
    fn chord(&self, left_index: usize, mid_index: usize, right_index: usize) -> ChordCheck {
        let [left, mid, right] = [left_index, mid_index, right_index].map(|i| self.quotes[i]);
        let span = right.x - left.x;
        if span <= 1e-12 || (self.skip_mixed && left.kind != right.kind) {
            return ChordCheck::default();
        }
        let left_bounds = left.bounds_for(mid.kind);
        let right_bounds = right.bounds_for(mid.kind);
        let weight = (mid.x - left.x) / span;
        let interpolated_ask = (1.0 - weight) * left_bounds.ask + weight * right_bounds.ask;
        let mid_high = (mid.prices.bid - interpolated_ask) / mid.tick.max(1e-12);
        let endpoint_low = |i: usize, far: CallSpread| {
            let end = self.quotes[i];
            let gap = (mid.x - far.x).abs();
            // Parity alone cannot disqualify the only quote of its kind.
            let edge = i == 0 || i + 1 == self.quotes.len();
            if gap <= 1e-12 || (edge && end.kind != mid.kind) {
                return 0.0;
            }
            let bid = mid.bounds_for(end.kind).bid;
            let lower = bid + (mid.x - end.x).abs() / gap * (bid - far.bounds_for(end.kind).ask);
            (lower - end.prices.ask) / end.tick.max(1e-12)
        };
        let left_low = endpoint_low(left_index, right);
        let right_low = endpoint_low(right_index, left);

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
        ChordCheck {
            left_low,
            mid_high,
            right_low,
            curvature,
        }
    }

    // Attribute before applying the tested quote's tick. A bid less than one
    // tick above the chord can look like a two-tick shortfall at an endpoint.
    fn culprit<const N: usize>(
        &self,
        bid_index: usize,
        candidates: [(usize, f64); N],
    ) -> Option<(usize, Evidence)> {
        struct Candidate {
            index: usize,
            evidence: Evidence,
            over_tick: bool,
            direct_bid: bool,
        }

        if !candidates.iter().any(|&(_, ticks)| ticks > 1.0) {
            return None;
        }
        let best = candidates
            .into_iter()
            .filter(|&(_, ticks)| ticks > 0.0)
            .map(|(index, ticks)| Candidate {
                index,
                evidence: self.evidence(index),
                over_tick: ticks > 1.0,
                direct_bid: index == bid_index,
            })
            .max_by(|left, right| {
                // With equal evidence and tick status, prefer the direct bid,
                // then the right endpoint over the left.
                left.evidence
                    .compare(&right.evidence)
                    .then(left.over_tick.cmp(&right.over_tick))
                    .then(left.direct_bid.cmp(&right.direct_bid))
                    .then(left.index.cmp(&right.index))
            })?;
        best.over_tick.then_some((best.index, best.evidence))
    }

    // Only the two nearest strikes on either side can enter a changed chord.
    // Prefer the deletion resolving more conflicts, then the most witnesses
    // pointing in one direction. A clean neighbour can be accused of being
    // both high and low. Use the drop in squared curvature to break ties.
    fn evidence(&self, i: usize) -> Evidence {
        let start = i.saturating_sub(2);
        let end = (i + 3).min(self.quotes.len());
        let mut window: Vec<_> = (start..end).collect();
        let before = self.cost(i, &window);
        window.remove(i - start);
        let after = self.cost(i, &window);
        let ask_witnesses = before.total - before.bid_witnesses;
        Evidence {
            resolved_conflicts: before.total - after.total,
            directional_witnesses: before.bid_witnesses.max(ask_witnesses),
            curvature_drop: before.curvature - after.curvature,
        }
    }

    fn cost(&self, i: usize, window: &[usize]) -> WindowConflicts {
        let mut conflicts = WindowConflicts::default();
        let has_candidate = window.contains(&i);
        let mut record = |bid: usize| {
            conflicts.total += 1;
            if has_candidate && bid == i {
                conflicts.bid_witnesses += 1;
            }
        };
        for pair in window.windows(2) {
            let (left, right) = (pair[0], pair[1]);
            // Only pairs touching i disappear. The only new pair bridges the gap.
            if right < i || left > i {
                continue;
            }
            let (inner, outer) = match (self.quotes[left].kind, self.quotes[right].kind) {
                (OptionKind::Call, OptionKind::Call) => (left, right),
                (OptionKind::Put, OptionKind::Put) => (right, left),
                _ => continue,
            };
            if self.crossing(inner, outer).iter().any(|&t| t > 1.0) {
                record(outer);
            }
        }
        for triple in window.windows(3) {
            let chord = self.chord(triple[0], triple[1], triple[2]);
            conflicts.curvature += chord.curvature;
            if chord.left_low > 1.0 || chord.mid_high > 1.0 || chord.right_low > 1.0 {
                record(triple[1]);
            }
        }
        conflicts
    }
}

#[cfg(test)]
mod tests {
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

    fn screen(exercise: ExerciseStyle, quotes: &[Quote], premiums: Option<&[f64]>) -> Outliers {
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
        let zero = Some([0.0; 3].as_slice());
        let adjusted = Some([0.0, 0.20, 0.20].as_slice());
        assert_eq!(screen(European, &quotes, None).rows, [1].into());
        assert_eq!(screen(European, &quotes, zero).rows, [1].into());
        assert_eq!(screen(American, &quotes, zero).rows, [1].into());
        assert!(screen(American, &quotes, None).rows.is_empty());
        assert!(screen(American, &quotes, adjusted).rows.is_empty());

        quotes[1] = Quote::call(100.0, 3.29, 3.31);
        assert_eq!(screen(American, &quotes, adjusted).rows, [1].into());
    }

    #[test]
    fn mixed_lower_bound_waits_for_premiums_and_uses_the_tested_tick() {
        let mut quotes = [
            Quote::put(98.0, 2.16, 2.18),
            Quote::put(99.0, 2.60, 2.61),
            Quote::call(100.0, 2.99, 3.01),
            Quote::call(101.0, 2.59, 2.60),
        ];
        quotes[2].tick = Some(0.005);
        assert!(screen(American, &quotes, None).rows.is_empty());
        assert_eq!(screen(European, &quotes, None).rows, [2].into());
        assert_eq!(screen(American, &quotes, Some(&[0.0; 4])).rows, [2].into());
        let adjusted = screen(American, &quotes, Some(&[0.0, 0.10, 0.0, 0.0]));
        assert!(adjusted.rows.is_empty());
    }

    #[test]
    fn mixed_lower_bound_from_higher_strikes_also_waits_for_premiums() {
        let mut quotes = vec![
            Quote::put(98.0, 2.09, 2.10),
            Quote::put(99.0, 2.49, 2.51),
            Quote::call(100.0, 3.10, 3.11),
            Quote::call(101.0, 2.66, 2.68),
        ];
        quotes[1].tick = Some(0.005);
        assert!(screen(American, &quotes, None).rows.is_empty());
        assert_eq!(screen(American, &quotes, Some(&[0.0; 4])).rows, [1].into());
        let adjusted = screen(American, &quotes, Some(&[0.0, 0.0, 0.10, 0.0]));
        assert!(adjusted.rows.is_empty());

        // A bid-only P100 can also relax the lower bound on P99, but only
        // after subtracting P100's own premium.
        quotes.push(Quote::bid_only(Put, 100.0, 3.10));
        assert_eq!(screen(American, &quotes, Some(&[0.0; 5])).rows, [1].into());
        let adjusted = screen(American, &quotes, Some(&[0.0, 0.0, 0.0, 0.0, 0.10]));
        assert!(adjusted.rows.is_empty());
    }

    #[test]
    fn innermost_put_keeps_its_same_kind_lower_bound_on_pass_zero() {
        let mut quotes = [
            Quote::put(97.0, 1.59, 1.60),
            Quote::put(98.0, 2.10, 2.11),
            Quote::put(99.0, 2.58, 2.59),
            Quote::call(100.0, 3.09, 3.10),
        ];
        quotes[2].tick = Some(0.005);
        assert_eq!(screen(American, &quotes, None).rows, [2].into());
    }

    #[test]
    fn monotonicity_uses_raw_prices_and_original_row_indices() {
        let quotes = [
            Quote::ask_only(Put, 99.0, 2.61),
            Quote::call(101.0, 3.19, 3.21),
            Quote::bid_only(Call, 100.5, 2.95),
            Quote::call(100.0, 2.99, 3.01),
        ];
        let checks = screen(American, &quotes, Some(&[0.0, 0.40, 0.0, 0.0]));
        assert_eq!(checks.rows, [1].into());
        assert_eq!(checks.groups[0].fraction, 0.5);
    }

    #[test]
    fn same_kind_convexity_uses_unfiltered_premium_indices() {
        let quotes = [
            Quote::call(102.0, 2.59, 2.61),
            Quote::ask_only(Call, 100.5, 3.40),
            Quote::call(101.0, 3.19, 3.21),
            Quote::call(100.0, 3.59, 3.61),
        ];
        assert_eq!(screen(American, &quotes, None).rows, [2].into());
        let adjusted = screen(American, &quotes, Some(&[0.0, 0.0, 0.10, 0.0]));
        assert!(adjusted.rows.is_empty());
    }

    #[test]
    fn conflicting_parity_alone_cannot_disqualify_a_supported_call() {
        let mut quotes = [
            Quote::put(99.0, 2.59, 2.61),
            Quote::bid_only(Call, 99.0, 3.79),
            Quote::call(100.0, 3.19, 3.21),
            Quote::call(101.0, 2.59, 2.61),
        ];
        let premiums = Some([0.20, 0.0, 0.0, 0.0].as_slice());
        assert_eq!(screen(American, &quotes, premiums).rows, [2].into());
        quotes[1] = Quote::ask_only(Call, 99.0, 3.81);
        assert!(screen(American, &quotes, premiums).rows.is_empty());
        quotes[1] = Quote::call(99.0, 3.79, 3.81);
        assert!(screen(American, &quotes, premiums).rows.is_empty());
        quotes[2] = Quote::call(100.0, 3.29, 3.31);
        assert_eq!(screen(American, &quotes, premiums).rows, [2].into());
    }

    #[test]
    fn raw_crossings_identify_either_side_without_using_adjusted_prices() {
        // All European equivalents coincide. Only the raw quotes can expose
        // the crossed market, including at the ends of a one-sided chain.
        for (target, direction) in [(0, -1.0), (2, -1.0), (2, 1.0), (4, 1.0)] {
            for shift in [0.019, 0.021] {
                let mut prices = [2.0; 5];
                prices[target] += direction * shift;
                let premiums = prices.map(|p| p - 1.0);
                let quotes = std::array::from_fn::<_, 5, _>(|i| {
                    Quote::call(100.0 + i as f64, prices[i], prices[i] + 0.01)
                });
                let checks = screen(American, &quotes, Some(&premiums));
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
        // One spread of slack for interpolation, two for extrapolation.
        for target in [2, 4, 5, 8] {
            for (inside, outside) in [(0.019, 0.021), (-0.029, -0.031)] {
                let mut quotes = line();
                shift(&mut quotes[target], inside);
                assert!(screen(European, &quotes, None).rows.is_empty());
                shift(&mut quotes[target], outside - inside);
                assert_eq!(screen(European, &quotes, None).rows, [target].into());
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
                screen(European, &quotes, None).rows,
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
        let checks = screen(European, &quotes, None);
        assert_eq!(checks.rows, [1].into());
        assert_eq!(checks.groups[0].max_violation_ticks, 0.0);
    }

    #[test]
    fn a_bad_bid_must_not_invalidate_an_adjacent_ask() {
        let quotes = [
            Quote::call(100.0, 10.0, 10.1),
            Quote::call(110.0, 9.0, 9.1),
            Quote::call(120.0, 3.0, 3.1),
            Quote::call(130.0, 1.5, 1.6),
        ];
        let checks = screen(European, &quotes, None);
        assert_eq!(checks.rows, [1].into());
        assert!(checks.groups[0].max_violation_ticks > 20.0);
    }
}
