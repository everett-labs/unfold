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

//! Normalized quotes, rates, dividends and delivery calendars.

use std::collections::BTreeMap;
use std::ops::Range;

use crate::contract::ContractSpec;
use crate::contract::OptionKind;
use crate::contract::QuoteSelection;
use crate::contract::UnderlyingKind;

/// Dense numerical inputs shared by all calibration passes. Labels never index rows.
#[derive(Debug, Clone)]
pub(crate) struct PreparedChain<'a> {
    pub(crate) calendar: DeliveryCalendar,
    pub(crate) expiries: Vec<PreparedExpiry<'a>>,
    pub(crate) rows: Vec<Row>,
    /// Matched call/put rows in strike order within each expiry.
    pub(crate) pairs: Vec<Vec<StrikePair>>,
    pub(crate) spec: ContractSpec,
    pub(crate) spot_ref: Option<f64>,
    pub(crate) rate_curve: Option<PreparedRateCurve>,
}

impl PreparedChain<'_> {
    /// Maximum number of distinct expiries accepted in a single option chain.
    pub(crate) const MAX_EXPIRIES: usize = 256;

    /// Extract a standalone subchain for one delivery group, preserving input indices.
    pub(crate) fn delivery_block(&self, group: DeliveryGroupId) -> Self {
        let members = self.calendar.group(group).expiries();
        let row_count = members.iter().map(|&j| self.expiries[j].rows.len()).sum();
        let mut rows = Vec::with_capacity(row_count);
        let mut pairs = Vec::with_capacity(members.len());
        let mut expiries = Vec::with_capacity(members.len());

        for &j in members {
            let expiry = &self.expiries[j];
            let start = rows.len();
            let remap = |i| start + (i - expiry.rows.start);

            let slice = &self.rows[expiry.rows.start..expiry.rows.end];
            let remapped_rows = slice.iter().map(|&row| Row {
                opposite: row.opposite.map(remap),
                ..row
            });
            rows.extend(remapped_rows);

            let remapped_pairs = self.pairs[j].iter().map(|&pair| StrikePair {
                strike: pair.strike,
                call: remap(pair.call),
                put: remap(pair.put),
            });
            pairs.push(remapped_pairs.collect());
            expiries.push(PreparedExpiry {
                rows: start..rows.len(),
                ..*expiry
            });
        }

        Self {
            calendar: DeliveryCalendar::new(self.spec, &expiries),
            expiries,
            rows,
            pairs,
            spec: self.spec,
            spot_ref: self.spot_ref,
            rate_curve: self.rate_curve.clone(),
        }
    }

    /// Contiguous row ranges in maturity order, before any stage filters quotes.
    pub(crate) fn expiry_rows(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.expiries
            .iter()
            .map(|expiry| expiry.rows.start..expiry.rows.end)
    }

    pub(crate) fn has_parity_pair(&self, row: &Row) -> bool {
        row.opposite.is_some_and(|i| {
            let other = &self.rows[i];
            if self.spec.is_futures_style_margin() {
                row.raw_spread().is_some() && other.raw_spread().is_some()
            } else {
                (row.bid.is_some() && other.ask.is_some())
                    || (row.ask.is_some() && other.bid.is_some())
            }
        })
    }

    /// Keep both legs of executable carry pairs even for an OTM-only fit.
    pub(crate) fn is_selected(&self, row: &Row, forward: f64, selection: QuoteSelection) -> bool {
        (row.bid.is_some() || row.ask.is_some())
            && (selection != QuoteSelection::OtmOnly
                || row.kind.is_otm(row.strike / forward)
                || self.has_parity_pair(row))
    }

    pub(crate) fn selected_rows(&self, forwards: &[f64], selection: QuoteSelection) -> Vec<bool> {
        debug_assert_eq!(forwards.len(), self.expiries.len());

        let mut selected = Vec::with_capacity(self.rows.len());
        for (expiry, &forward) in self.expiries.iter().zip(forwards) {
            let slice = &self.rows[expiry.rows.start..expiry.rows.end];
            let flags = slice
                .iter()
                .map(|row| self.is_selected(row, forward, selection));
            selected.extend(flags);
        }
        selected
    }

    pub(crate) fn min_tick(&self) -> f64 {
        self.rows
            .iter()
            .fold(f64::INFINITY, |min, row| min.min(row.tick))
    }

    /// Widening both legs by one tick widens their difference by this amount.
    pub(crate) fn pair_tick(&self, pair: StrikePair) -> f64 {
        self.rows[pair.call].tick + self.rows[pair.put].tick
    }
}

/// Expiry metadata and its contiguous range of quote rows.
#[derive(Debug, Clone)]
pub(crate) struct PreparedExpiry<'a> {
    pub(crate) maturity: f64,
    pub(crate) label: Option<&'a str>,
    pub(crate) delivery: Option<&'a str>,
    pub(crate) public_forward: Option<f64>,
    pub(crate) declared_dividend: Option<PreparedDividend>,
    pub(crate) rows: Range<usize>,
    pub(crate) input_index: usize,
}

impl PreparedExpiry<'_> {
    /// Duplicate detection and snapshot matching must use the same tolerance.
    pub(crate) fn same_maturity(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12
    }

    pub(super) fn matches_maturity(&self, years: f64) -> bool {
        Self::same_maturity(self.maturity, years)
    }
}

/// Listed option at one strike with its available bid and ask.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Row {
    pub(crate) strike: f64,
    pub(crate) kind: OptionKind,
    pub(crate) bid: Option<RawPrice>,
    pub(crate) ask: Option<RawPrice>,
    pub(crate) tick: f64,
    /// Other listed American right, including contracts with only one side.
    pub(crate) opposite: Option<usize>,
}

impl Row {
    pub(crate) fn raw_spread(&self) -> Option<RawSpread> {
        Some(RawSpread {
            bid: self.bid?,
            ask: self.ask?,
        })
    }
}

/// Two-sided quote in the original premium units.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RawSpread {
    pub(crate) bid: RawPrice,
    pub(crate) ask: RawPrice,
}

impl RawSpread {
    pub(crate) fn width(self) -> f64 {
        self.ask.0 - self.bid.0
    }

    pub(crate) fn midpoint(self) -> RawPrice {
        RawPrice(self.bid.0.midpoint(self.ask.0))
    }

    pub(crate) fn difference_bounds(self, other: Self) -> (f64, f64) {
        (self.bid.0 - other.ask.0, self.ask.0 - other.bid.0)
    }
}

/// Option premium in the original quote units.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RawPrice(pub(crate) f64);

/// Matched call and put indices into the chain row array.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StrikePair {
    pub(crate) strike: f64,
    pub(crate) call: usize,
    pub(crate) put: usize,
}

/// External zero-rate curve with validated nodes in maturity order.
#[derive(Debug, Clone)]
pub(crate) struct PreparedRateCurve {
    nodes: Vec<RateNode>,
}

impl PreparedRateCurve {
    pub(crate) fn from_nodes(nodes: Vec<RateNode>) -> Self {
        debug_assert!(!nodes.is_empty());
        debug_assert!(nodes.iter().all(|node| node.maturity.is_finite()));
        debug_assert!(nodes.windows(2).all(|w| w[0].maturity < w[1].maturity));

        Self { nodes }
    }

    pub(crate) fn log_discount(&self, maturity: f64) -> f64 {
        match self.lookup(maturity) {
            RateLookup::Flat(rate) => -rate * maturity,
            RateLookup::LogDiscount(value) => value,
        }
    }

    pub(crate) fn zero_rate(&self, maturity: f64) -> f64 {
        match self.lookup(maturity) {
            RateLookup::Flat(rate) => rate,
            RateLookup::LogDiscount(value) => -value / maturity,
        }
    }

    pub(crate) fn discount(&self, maturity: f64) -> f64 {
        self.log_discount(maturity).exp()
    }

    /// Interpolate log discounts between nodes and hold zero rates flat beyond the endpoints.
    fn lookup(&self, maturity: f64) -> RateLookup {
        let i = self.nodes.partition_point(|n| n.maturity < maturity);
        if i == 0 {
            return RateLookup::Flat(self.nodes[0].zero_rate);
        }
        if i == self.nodes.len() {
            return RateLookup::Flat(self.nodes[i - 1].zero_rate);
        }
        let (l, r) = (self.nodes[i - 1], self.nodes[i]);
        let weight = (maturity - l.maturity) / (r.maturity - l.maturity);
        if weight == 1.0 {
            return RateLookup::LogDiscount(r.log_discount);
        }
        let value = weight.mul_add(r.log_discount - l.log_discount, l.log_discount);
        RateLookup::LogDiscount(if l.log_discount <= r.log_discount {
            value.min(r.log_discount)
        } else {
            value.max(r.log_discount)
        })
    }
}

/// Zero rate and log discount factor at one curve maturity.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RateNode {
    pub(crate) maturity: f64,
    pub(crate) zero_rate: f64,
    pub(crate) log_discount: f64,
}

/// Validated declared dividend mapped to its enclosing expiry window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PreparedDividend {
    pub(crate) ex_time: f64,
    pub(crate) weight: f64,
    pub(crate) amount: Option<f64>,
}

/// Expiry metadata needed to group deliveries in maturity order.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CalendarEntry<'a> {
    pub(crate) input_index: usize,
    pub(crate) maturity: f64,
    pub(crate) label: Option<&'a str>,
    pub(crate) delivery: Option<&'a str>,
}

/// Delivery groups and calendar pairs for a chain in maturity order.
#[derive(Debug, Clone)]
pub(crate) struct DeliveryCalendar {
    groups: Vec<DeliveryGroup>,
    expiry_group: Vec<DeliveryGroupId>,
    pairs: Vec<DeliveryPair>,
    skipped_pairs: usize,
}

impl DeliveryCalendar {
    pub(crate) fn new(spec: ContractSpec, expiries: &[PreparedExpiry<'_>]) -> Self {
        let entries = expiries.iter().map(|expiry| CalendarEntry {
            input_index: expiry.input_index,
            maturity: expiry.maturity,
            label: expiry.label,
            delivery: expiry.delivery,
        });
        Self::from_entries(spec, entries)
    }

    pub(crate) fn from_entries<'a>(
        spec: ContractSpec,
        entries: impl ExactSizeIterator<Item = CalendarEntry<'a>>,
    ) -> Self {
        let calendar = match spec.underlying() {
            UnderlyingKind::Spot => Self::spot(entries.len()),
            UnderlyingKind::Futures => Self::futures(entries),
        };

        let group_sizes = calendar.groups.iter().map(|group| group.expiries.len());
        debug_assert!(!calendar.expiry_group.is_empty());
        debug_assert_eq!(group_sizes.sum::<usize>(), calendar.expiry_group.len());

        calendar
    }

    pub(crate) fn n_expiries(&self) -> usize {
        self.expiry_group.len()
    }

    pub(crate) fn groups(&self) -> &[DeliveryGroup] {
        &self.groups
    }

    pub(crate) fn group(&self, id: DeliveryGroupId) -> &DeliveryGroup {
        &self.groups[id.index()]
    }

    pub(crate) fn group_of(&self, j: usize) -> &DeliveryGroup {
        self.group(self.expiry_group[j])
    }

    pub(crate) fn pairs(&self) -> &[DeliveryPair] {
        &self.pairs
    }

    pub(crate) fn skipped_pairs(&self) -> usize {
        self.skipped_pairs
    }

    pub(crate) fn matching_group(
        &self,
        spec: ContractSpec,
        expiry: &PreparedExpiry<'_>,
    ) -> Option<DeliveryGroupId> {
        self.groups
            .iter()
            .find(|group| group.key().matches_anchor(spec, expiry))
            .map(DeliveryGroup::id)
    }

    fn spot(n: usize) -> Self {
        let id = DeliveryGroupId(0);
        let group = DeliveryGroup {
            id,
            key: DeliveryKey::Spot,
            expiries: (0..n).collect(),
        };
        let pairs = group.calendar_pairs().collect();

        Self {
            groups: if n == 0 { Vec::new() } else { vec![group] },
            expiry_group: vec![id; n],
            pairs,
            skipped_pairs: 0,
        }
    }

    fn futures<'a>(entries: impl ExactSizeIterator<Item = CalendarEntry<'a>>) -> Self {
        let mut groups: Vec<DeliveryGroup> = Vec::new();
        let mut expiry_group = Vec::with_capacity(entries.len());
        let mut named: BTreeMap<&str, DeliveryGroupId> = BTreeMap::new();

        for (j, entry) in entries.enumerate() {
            let id = DeliveryGroupId(groups.len());
            let key = match entry.delivery {
                Some(name) => {
                    if let Some(&existing) = named.get(name) {
                        groups[existing.index()].expiries.push(j);
                        expiry_group.push(existing);
                        continue;
                    }
                    named.insert(name, id);
                    DeliveryKey::Named(name.to_owned())
                }
                None => DeliveryKey::Unnamed {
                    input_index: entry.input_index,
                    label: entry.label.map(str::to_owned),
                    maturity: entry.maturity,
                },
            };
            groups.push(DeliveryGroup {
                id,
                key,
                expiries: vec![j],
            });
            expiry_group.push(id);
        }

        let mut pairs: Vec<_> = groups
            .iter()
            .flat_map(DeliveryGroup::calendar_pairs)
            .collect();
        pairs.sort_unstable();

        // A comparison spanning another delivery does not cover either adjacent transition.
        let adjacent = pairs
            .iter()
            .filter(|pair| pair.later == pair.earlier + 1)
            .count();
        let skipped_pairs = expiry_group.len().saturating_sub(1 + adjacent);

        Self {
            groups,
            expiry_group,
            pairs,
            skipped_pairs,
        }
    }
}

/// Nonempty set of expiries for one delivery in increasing maturity order.
#[derive(Debug, Clone)]
pub(crate) struct DeliveryGroup {
    id: DeliveryGroupId,
    key: DeliveryKey,
    expiries: Vec<usize>,
}

impl DeliveryGroup {
    pub(crate) fn id(&self) -> DeliveryGroupId {
        self.id
    }

    pub(crate) fn expiries(&self) -> &[usize] {
        &self.expiries
    }

    pub(crate) fn shares_futures_tree(&self, spec: ContractSpec) -> bool {
        spec.is_american()
            && spec.is_futures()
            && !spec.is_futures_style_margin()
            && self.expiries.len() > 1
    }

    /// Spot shares one chain-wide group, so it cannot isolate a delivery failure.
    pub(crate) fn input_indices(&self, chain: &PreparedChain<'_>) -> impl Iterator<Item = usize> {
        let members = match self.key {
            DeliveryKey::Spot => &[][..],
            _ => self.expiries(),
        };
        members.iter().map(|&j| chain.expiries[j].input_index)
    }

    pub(crate) fn first_expiry(&self) -> usize {
        self.expiries[0]
    }

    pub(crate) fn last_expiry(&self) -> usize {
        self.expiries[self.expiries.len() - 1]
    }

    pub(crate) fn tail_expiries(&self) -> &[usize] {
        &self.expiries[1..]
    }

    pub(crate) fn slice<'a, T>(&'a self, all: &'a [T]) -> DeliverySlice<'a, T> {
        debug_assert!(self.last_expiry() < all.len());

        DeliverySlice { group: self, all }
    }

    pub(crate) fn display_name(&self) -> String {
        match self.key() {
            DeliveryKey::Spot => "spot".to_owned(),
            DeliveryKey::Named(id) => format!("delivery {id:?}"),
            DeliveryKey::Unnamed {
                input_index,
                maturity,
                ..
            } => {
                format!("expiry {input_index} (maturity {maturity})")
            }
        }
    }

    pub(super) fn key(&self) -> &DeliveryKey {
        &self.key
    }

    fn calendar_pairs(&self) -> impl Iterator<Item = DeliveryPair> + '_ {
        self.expiries.windows(2).map(|pair| DeliveryPair {
            earlier: pair[0],
            later: pair[1],
        })
    }
}

/// A nonempty view of expiry data in one delivery, retaining chain indices.
#[derive(Debug)]
pub(crate) struct DeliverySlice<'a, T> {
    pub(crate) group: &'a DeliveryGroup,
    all: &'a [T],
}

impl<'a, T> DeliverySlice<'a, T> {
    pub(crate) fn len(&self) -> usize {
        self.group.expiries.len()
    }

    pub(crate) fn at(&self, local: usize) -> (usize, &'a T) {
        let index = self.group.expiries[local];
        (index, &self.all[index])
    }

    pub(crate) fn last(&self) -> (usize, &'a T) {
        self.at(self.len() - 1)
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (usize, &'a T)> + 'a + use<'a, T> {
        let all = self.all;
        self.group.expiries.iter().map(move |&j| (j, &all[j]))
    }
}

/// Consecutive expiries in one delivery, in maturity order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct DeliveryPair {
    pub(crate) earlier: usize,
    pub(crate) later: usize,
}

/// Index of a delivery group within its calendar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DeliveryGroupId(usize);

impl DeliveryGroupId {
    pub(crate) fn index(self) -> usize {
        self.0
    }
}

/// Contract identity for spot, named futures and independent futures.
#[derive(Debug, Clone)]
pub(super) enum DeliveryKey {
    Spot,
    Named(String),
    Unnamed {
        input_index: usize,
        label: Option<String>,
        maturity: f64,
    },
}

impl DeliveryKey {
    /// Scoring and anchoring identify the same contracts, but match time differently.
    pub(super) fn matches_contract(&self, spec: ContractSpec, expiry: &PreparedExpiry<'_>) -> bool {
        match (self, spec.underlying(), expiry.delivery) {
            (Self::Spot, UnderlyingKind::Spot, _) => true,
            (Self::Named(id), UnderlyingKind::Futures, Some(other)) => id == other,
            (Self::Unnamed { label, .. }, UnderlyingKind::Futures, None) => {
                label.as_deref() == expiry.label
            }
            _ => false,
        }
    }

    /// Only an independent future with no label needs its original maturity to roll.
    fn matches_anchor(&self, spec: ContractSpec, expiry: &PreparedExpiry<'_>) -> bool {
        self.matches_contract(spec, expiry)
            && match self {
                Self::Unnamed {
                    label: None,
                    maturity,
                    ..
                } => expiry.matches_maturity(*maturity),
                _ => true,
            }
    }
}

/// Flat zero rate or interpolated log discount, preserving rates at zero maturity.
#[derive(Debug)]
enum RateLookup {
    Flat(f64),
    LogDiscount(f64),
}

#[cfg(test)]
impl PreparedChain<'_> {
    /// Check indices after preparation, delivery compaction or quote screening.
    pub(crate) fn assert_consistent(&self) {
        assert_eq!(self.pairs.len(), self.expiries.len());
        let mut end = 0;
        for (j, rows) in self.expiry_rows().enumerate() {
            assert_eq!(rows.start, end, "expiry {j}");
            assert!(!rows.is_empty(), "expiry {j} has no rows");
            end = rows.end;
            for i in rows.clone() {
                let row = &self.rows[i];
                if let Some(other) = row.opposite {
                    assert!(rows.contains(&other), "row {i} links outside expiry {j}");
                    let opposite = &self.rows[other];
                    assert_eq!(opposite.opposite, Some(i));
                    assert_eq!(opposite.strike, row.strike);
                    assert_ne!(opposite.kind, row.kind);
                }
            }
            for pair in &self.pairs[j] {
                for (i, kind) in [(pair.call, OptionKind::Call), (pair.put, OptionKind::Put)] {
                    assert!(rows.contains(&i), "pair row {i} outside expiry {j}");
                    assert_eq!(self.rows[i].kind, kind);
                    assert_eq!(self.rows[i].strike, pair.strike);
                }
                assert_eq!(self.rows[pair.call].opposite, Some(pair.put));
            }
        }
        assert_eq!(end, self.rows.len());

        let mut coverage = vec![0; self.expiries.len()];
        for group in self.calendar.groups() {
            for &j in group.expiries() {
                assert_eq!(self.calendar.group_of(j).id(), group.id());
                coverage[j] += 1;
            }
        }
        assert_eq!(coverage, vec![1; self.expiries.len()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_midpoint_stays_finite_when_the_sum_overflows() {
        let spread = RawSpread {
            bid: RawPrice(1e308),
            ask: RawPrice(1e308),
        };
        assert_eq!(spread.midpoint().0, 1e308);
    }
}
