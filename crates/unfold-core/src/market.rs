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
//! Check raw prices within each kind and European-equivalent chords across the forward.

use std::collections::HashMap;
use std::collections::HashSet;

use crate::carry::CarryCurve;
use crate::chain::OptionKind;
use crate::chain::PreparedChain;
use crate::chain::Row;
use crate::chain::Spread;

// Allow for roundoff when an interpolated chord misses by exactly one tick.
const HULL_VIOLATION_TICKS: f64 = 1.0 + 1e-9;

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

// Andrew's lower chain in increasing strike order. Raw calls and puts are
// each convex in strike, including before any American premium adjustment.
fn lower_ask_hull(rows: &[Row], sorted: &[usize]) -> Vec<(f64, f64)> {
    // Chain validation rejects duplicate contracts within an expiry.
    debug_assert!(sorted.is_sorted_by(|&i, &j| rows[i].strike < rows[j].strike));
    let mut hull = Vec::new();
    for &i in sorted {
        let Some(ask) = rows[i].ask else { continue };
        let strike = rows[i].strike;
        // Keep only strictly increasing slopes.
        while let [.., (x0, y0), (x1, y1)] = hull[..] {
            if (y1 - y0) * (strike - x1) < (ask - y1) * (x1 - x0) {
                break;
            }
            hull.pop();
        }
        hull.push((strike, ask));
    }
    hull
}

fn check_ask_hull(rows: &[Row], sorted: &[usize], high_bids: &mut HashSet<usize>) -> f64 {
    let hull = lower_ask_hull(rows, sorted);
    let [(first, _), .., (last, _)] = hull[..] else {
        return 0.0;
    };
    let mut max_ticks = 0.0_f64;
    let mut right = 1;
    for &i in sorted {
        let row = &rows[i];
        let Some(bid) = row.bid else { continue };
        if row.strike <= first || row.strike >= last {
            continue;
        }
        while hull[right].0 < row.strike {
            right += 1;
        }
        let (x0, y0) = hull[right - 1];
        let (x1, y1) = hull[right];
        let t = (row.strike - x0) / (x1 - x0);
        let envelope = (1.0 - t) * y0 + t * y1;
        let excess_ticks = (bid - envelope) / row.tick.max(1e-12);
        max_ticks = max_ticks.max(excess_ticks);
        if excess_ticks > HULL_VIOLATION_TICKS {
            high_bids.insert(i);
        }
    }
    max_ticks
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
        let mut calls = Vec::new();
        let mut puts = Vec::new();
        let mut spreads = Vec::new();
        let mut bid_count = 0;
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
            let x = row.strike / carry.f[j];
            if !row.kind.is_otm(x) {
                continue;
            }
            match row.kind {
                OptionKind::Call => calls.push(i),
                OptionKind::Put => puts.push(i),
            }
            // Bid-only rows can now be flagged. Ask-only rows supply bounds.
            bid_count += usize::from(row.bid.is_some());
            if row.spread().is_none() {
                continue;
            }
            let opposite = match row.kind {
                OptionKind::Call => OptionKind::Put,
                OptionKind::Put => OptionKind::Call,
            };
            let paired = by_contract.get(&(row.strike.to_bits(), opposite)).copied();
            spreads.push(CallSpread::new(chain, i, x, scale, premiums, paired));
        }
        let mut high_bids = HashSet::new();
        let mut ticks = 0.0_f64;
        for side in [&mut calls, &mut puts] {
            side.sort_by(|&a, &b| chain.rows[a].strike.total_cmp(&chain.rows[b].strike));
            ticks = ticks.max(check_ask_hull(&chain.rows, side, &mut high_bids));
        }
        puts.reverse();
        spreads.sort_by(|a, b| a.x.total_cmp(&b.x));
        // Put-call parity cannot connect raw American quotes on the initial pass.
        let skip_mixed = chain.spec.is_american() && premiums.is_none();
        ticks = ticks
            .max(self.monotonicity(&chain.rows, &calls))
            .max(self.monotonicity(&chain.rows, &puts))
            .max(self.convexity(&spreads, skip_mixed, high_bids));
        (bid_count, ticks)
    }

    // Moving away from the forward, a bid cannot exceed any earlier ask.
    fn monotonicity(&mut self, rows: &[Row], outward: &[usize]) -> f64 {
        let mut max_ticks = 0.0_f64;
        let mut lowest_ask = f64::INFINITY;
        for &i in outward {
            let Some(Spread { bid, ask }) = rows[i].spread() else {
                continue;
            };
            let excess_ticks = (bid - lowest_ask) / rows[i].tick.max(1e-12);
            max_ticks = max_ticks.max(excess_ticks);
            if excess_ticks > 1.0 {
                self.rows.insert(i);
            }
            lowest_ask = lowest_ask.min(ask);
        }
        max_ticks
    }

    fn convexity(
        &mut self,
        spreads: &[CallSpread],
        skip_mixed: bool,
        mut high_bids: HashSet<usize>,
    ) -> f64 {
        let mut max_ticks = 0.0_f64;
        // A convex call lies below the chord through its neighbours' asks.
        for triple in spreads.windows(3) {
            let (left, mid, right) = (triple[0], triple[1], triple[2]);
            let same_kind = left.kind == mid.kind && mid.kind == right.kind;
            if skip_mixed && !same_kind {
                continue;
            }
            let span = right.x - left.x;
            if span <= 1e-12 {
                continue;
            }
            let t = (mid.x - left.x) / span;
            let chord =
                (1.0 - t) * left.bounds_for(mid.kind).ask + t * right.bounds_for(mid.kind).ask;
            let excess_ticks = (mid.prices.bid - chord) / mid.tick.max(1e-12);
            // A chord across the put/call seam can flag a quote but does not
            // increase the delivery's smoothness penalty.
            if same_kind {
                max_ticks = max_ticks.max(excess_ticks);
            }
            if excess_ticks > 1.0 {
                high_bids.insert(mid.row);
            }
        }
        self.rows.extend(&high_bids);

        // Extrapolate the two nearest reliable points on either side to get
        // lower bounds. Keep the full ordering so the innermost put and call
        // can still be tested against two neighbours of their own kind.
        for i in 1..spreads.len().saturating_sub(1) {
            let mid = spreads[i];
            if high_bids.contains(&mid.row) {
                continue;
            }
            let too_low = |near: CallSpread, far: CallSpread| {
                if skip_mixed && (mid.kind != near.kind || near.kind != far.kind) {
                    return false;
                }
                if high_bids.contains(&near.row) || high_bids.contains(&far.row) {
                    return false;
                }
                let lo = near.x.min(far.x);
                let hi = near.x.max(far.x);
                if hi <= lo + 1e-12 {
                    return false;
                }
                let gap = hi - lo;
                let distance = (mid.x - near.x).abs();
                let bid = near.bounds_for(mid.kind).bid;
                let lower = bid + (distance / gap) * (bid - far.bounds_for(mid.kind).ask);
                (lower - mid.prices.ask) / mid.tick.max(1e-12) > 1.0
            };
            if (i >= 2 && too_low(spreads[i - 1], spreads[i - 2]))
                || (i + 2 < spreads.len() && too_low(spreads[i + 1], spreads[i + 2]))
            {
                self.rows.insert(mid.row);
            }
        }
        max_ticks
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::CalibrationQuotes;
    use super::CallSpread;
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
    use crate::chain::Spread;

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
            Quote::ask_only(Call, 100.5, 3.00),
            Quote::call(100.0, 3.19, 3.21),
            Quote::call(101.0, 2.59, 2.61),
        ];
        let zero = Some([0.0; 4].as_slice());
        let adjusted = Some([0.0, 0.0, 0.20, 0.20].as_slice());
        assert_eq!(screen(European, &quotes, None).rows, [2].into());
        assert_eq!(screen(European, &quotes, zero).rows, [2].into());
        assert_eq!(screen(American, &quotes, zero).rows, [2].into());
        assert!(screen(American, &quotes, None).rows.is_empty());
        assert!(screen(American, &quotes, adjusted).rows.is_empty());

        quotes[2] = Quote::call(100.0, 3.29, 3.31);
        assert_eq!(screen(American, &quotes, adjusted).rows, [2].into());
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
    }

    // Single-kind OTM quotes. Try every pair of asks that brackets each bid.
    fn all_ask_chords(quotes: &[Quote]) -> (HashSet<usize>, f64) {
        let asks = quotes.iter().filter_map(|q| Some((q.strike, q.ask?)));
        let mut rows = HashSet::new();
        let mut max_ticks = 0.0_f64;
        for (i, mid) in quotes.iter().enumerate() {
            let Some(bid) = mid.bid else { continue };
            for (x, a) in asks.clone().filter(|&(x, _)| x < mid.strike) {
                for (y, b) in asks.clone().filter(|&(y, _)| mid.strike < y) {
                    let chord = a + (b - a) * (mid.strike - x) / (y - x);
                    let ticks = (bid - chord) / mid.tick.unwrap_or(0.01);
                    max_ticks = max_ticks.max(ticks);
                    if ticks > 1.0 + 1e-9 {
                        rows.insert(i);
                    }
                }
            }
        }
        (rows, max_ticks)
    }

    #[test]
    fn ask_hull_matches_all_chords_in_any_row_order() {
        // Both outer bids exceed the extrapolated lines. Only the 102–105 chord
        // catches 103, whose bid would wrongly reject 104 if used as an anchor.
        let mut calls = [
            Quote::bid_only(Call, 101.0, 5.10),
            Quote::call(102.0, 4.24, 4.25),
            Quote::call(103.0, 3.60, 3.65),
            Quote::call(104.0, 2.74, 2.90),
            Quote::call(105.0, 1.99, 2.00),
            Quote::bid_only(Call, 106.0, 1.55),
            Quote::ask_only(Call, 107.0, 1.00),
            Quote::bid_only(Call, 108.0, 0.95),
            Quote::ask_only(Call, 109.0, 0.75),
            Quote::bid_only(Call, 110.0, 0.60),
            Quote::ask_only(Call, 111.0, 0.50),
            Quote::bid_only(Call, 112.0, 0.45),
        ];
        calls[2].tick = Some(0.04);
        let mut puts = calls.clone();
        puts.reverse();
        for q in &mut puts {
            q.kind = Put;
            q.strike = 200.0 - q.strike;
        }
        let original = std::array::from_fn(|i| i);
        let shuffled = [5, 0, 9, 3, 11, 7, 2, 10, 4, 8, 1, 6];
        for quotes in [calls, puts] {
            let (rows, max_ticks) = all_ask_chords(&quotes);
            for order in [original, shuffled] {
                let input = order.map(|i| quotes[i].clone());
                let checks = screen(American, &input, None);
                // Map both runs back to the original contracts for comparison.
                let flagged: HashSet<_> = checks.rows.iter().map(|&i| order[i]).collect();
                assert_eq!(flagged, rows);
                assert!((checks.groups[0].max_violation_ticks - max_ticks).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn spanning_chord_allows_exactly_one_tick_of_raw_bid_excess() {
        // The 101–105 chord is 3.50 at 102. In f64, 3.54 - 3.50 rounds above 0.04.
        let mut quotes = [
            Quote::call(101.0, 3.99, 4.00),
            Quote::call(102.0, 3.54, 3.60),
            Quote::ask_only(Call, 103.0, 3.25),
            Quote::ask_only(Call, 105.0, 2.00),
        ];
        quotes[1].tick = Some(0.04);
        let premiums = Some([0.0, 0.20, 0.0, 0.0].as_slice());
        assert!(screen(American, &quotes, premiums).rows.is_empty());
        quotes[1].bid = Some(3.54 + 1e-8);
        assert_eq!(screen(American, &quotes, premiums).rows, [1].into());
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

    fn spread(row: usize, x: f64, bid: f64, ask: f64) -> CallSpread {
        CallSpread {
            row,
            kind: if x < 1.0 { Put } else { Call },
            x,
            prices: Spread { bid, ask },
            paired_bid: None,
            paired_ask: None,
            tick: 0.001,
        }
    }

    #[test]
    fn a_chord_across_the_forward_flags_only_the_quote() {
        let mut checks = Outliers::default();
        let max_ticks = checks.convexity(
            &[
                spread(5, 0.9, 0.100, 0.110),
                spread(1, 1.0, 0.080, 0.090),
                spread(4, 1.1, 0.009, 0.010),
            ],
            false,
            Default::default(),
        );
        assert_eq!(checks.rows, [1].into());
        assert_eq!(max_ticks, 0.0);
    }

    #[test]
    fn a_bad_bid_must_not_invalidate_an_adjacent_ask() {
        let mut checks = Outliers::default();
        let max_ticks = checks.convexity(
            &[
                spread(0, 1.0, 0.100, 0.101),
                spread(1, 1.1, 0.090, 0.091),
                spread(2, 1.2, 0.030, 0.031),
                spread(3, 1.3, 0.015, 0.016),
            ],
            false,
            Default::default(),
        );
        assert_eq!(checks.rows, [1].into());
        assert!(max_ticks > 20.0);
    }
}
