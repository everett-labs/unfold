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
//! Detect static conflicts on the original spreads, before removing exercise premiums.

use std::collections::HashSet;

use crate::carry::CarryCurve;
use crate::chain::OptionKind;
use crate::chain::PreparedChain;
use crate::chain::Row;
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
            outliers: Outliers::detect(chain, carry),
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
    x: f64,
    bid: f64,
    ask: f64,
    tick: f64,
}

impl Outliers {
    fn detect(chain: &PreparedChain<'_>, carry: &CarryCurve) -> Self {
        let mut checks = Self::default();
        let ranges: Vec<_> = chain.expiry_rows().collect();
        for group in &chain.calendar.groups {
            let before = checks.rows.len();
            let mut count = 0;
            let mut max_violation_ticks = 0.0_f64;
            for &j in group {
                let (n, ticks) = checks.check_expiry(chain, carry, j, ranges[j].clone());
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
        j: usize,
        rows: std::ops::Range<usize>,
    ) -> (usize, f64) {
        let mut calls = Vec::new();
        let mut puts = Vec::new();
        let mut spreads = Vec::new();
        let scale = carry.premium_scale(j);
        for i in rows {
            let row = &chain.rows[i];
            let Some(Spread { bid, ask }) = row.spread() else {
                continue;
            };
            let x = row.strike / carry.f[j];
            if !row.kind.is_otm(x) {
                continue;
            }
            match row.kind {
                OptionKind::Call => calls.push(i),
                OptionKind::Put => puts.push(i),
            }
            spreads.push(CallSpread {
                row: i,
                x,
                bid: row.kind.normalized_call(bid, scale, x),
                ask: row.kind.normalized_call(ask, scale, x),
                tick: row.tick / scale,
            });
        }
        calls.sort_by(|&a, &b| chain.rows[a].strike.total_cmp(&chain.rows[b].strike));
        puts.sort_by(|&a, &b| chain.rows[b].strike.total_cmp(&chain.rows[a].strike));
        spreads.sort_by(|a, b| a.x.total_cmp(&b.x));
        let ticks = self
            .monotonicity(&chain.rows, &calls)
            .max(self.monotonicity(&chain.rows, &puts))
            .max(self.convexity(&spreads));
        (spreads.len(), ticks)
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

    fn convexity(&mut self, spreads: &[CallSpread]) -> f64 {
        let mut max_ticks = 0.0_f64;
        // A convex call lies below the chord through its neighbours' asks.
        let mut high_bids = HashSet::new();
        for triple in spreads.windows(3) {
            let (left, mid, right) = (triple[0], triple[1], triple[2]);
            let span = right.x - left.x;
            if span <= 1e-12 {
                continue;
            }
            let t = (mid.x - left.x) / span;
            let chord = (1.0 - t) * left.ask + t * right.ask;
            let excess_ticks = (mid.bid - chord) / mid.tick.max(1e-12);
            // A chord across the put/call seam can flag a quote but does not
            // increase the delivery's smoothness penalty.
            if OptionKind::Put.is_otm(right.x) || OptionKind::Call.is_otm(left.x) {
                max_ticks = max_ticks.max(excess_ticks);
            }
            if excess_ticks > 1.0 {
                self.rows.insert(mid.row);
                high_bids.insert(mid.row);
            }
        }

        // Extrapolate the two nearest reliable points on either side to get
        // lower bounds. As in the upper check, only test interior quotes.
        for i in 1..spreads.len().saturating_sub(1) {
            let mid = spreads[i];
            if high_bids.contains(&mid.row) {
                continue;
            }
            let too_low = |near: CallSpread, far: CallSpread| {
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
                let lower = near.bid + (distance / gap) * (near.bid - far.ask);
                (lower - mid.ask) / mid.tick.max(1e-12) > 1.0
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
    use super::CallSpread;
    use super::Outliers;

    fn spread(row: usize, x: f64, bid: f64, ask: f64) -> CallSpread {
        CallSpread {
            row,
            x,
            bid,
            ask,
            tick: 0.001,
        }
    }

    #[test]
    fn a_chord_across_the_forward_flags_only_the_quote() {
        let mut checks = Outliers::default();
        let max_ticks = checks.convexity(&[
            spread(5, 0.9, 0.100, 0.110),
            spread(1, 1.0, 0.080, 0.090),
            spread(4, 1.1, 0.009, 0.010),
        ]);
        assert_eq!(checks.rows, [1].into());
        assert_eq!(max_ticks, 0.0);
    }

    #[test]
    fn a_bad_bid_must_not_invalidate_an_adjacent_ask() {
        let mut checks = Outliers::default();
        let max_ticks = checks.convexity(&[
            spread(0, 1.0, 0.100, 0.101),
            spread(1, 1.1, 0.090, 0.091),
            spread(2, 1.2, 0.030, 0.031),
            spread(3, 1.3, 0.015, 0.016),
        ]);
        assert_eq!(checks.rows, [1].into());
        assert!(max_ticks > 20.0);
    }
}
