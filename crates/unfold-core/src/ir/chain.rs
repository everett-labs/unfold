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

pub(crate) mod delivery;

use std::ops::Range;

use crate::ir::chain::delivery::DeliveryCalendar;
use crate::ir::chain::delivery::DeliveryGroup;
use crate::ir::contract::ContractSpec;
use crate::ir::contract::OptionKind;
use crate::ir::contract::QuoteSelection;
use crate::ir::prices::RawPrice;
use crate::ir::prices::RawSpread;

#[derive(Debug, Clone, Copy)]
pub(crate) struct RateNode {
    pub(crate) maturity: f64,
    pub(crate) zero_rate: f64,
    pub(crate) log_discount: f64,
}

/// Validated, maturity-sorted external risk-free zero-rate curve.
///
/// Interpolates log-linearly in discount factors between adjacent nodes and
/// extrapolates flat zero rates before the first node and after the last node.
#[derive(Debug, Clone)]
pub(crate) struct PreparedRateCurve {
    nodes: Vec<RateNode>,
}

impl PreparedRateCurve {
    pub(crate) fn from_nodes(nodes: Vec<RateNode>) -> Self {
        Self { nodes }
    }

    pub(crate) fn log_discount(&self, maturity: f64) -> f64 {
        let i = self.nodes.partition_point(|n| n.maturity < maturity);
        if i == 0 {
            return -self.nodes[0].zero_rate * maturity;
        }
        if i == self.nodes.len() {
            return -self.nodes[i - 1].zero_rate * maturity;
        }
        let (l, r) = (self.nodes[i - 1], self.nodes[i]);
        let weight = (maturity - l.maturity) / (r.maturity - l.maturity);
        if weight == 1.0 {
            return r.log_discount;
        }
        let value = weight.mul_add(r.log_discount - l.log_discount, l.log_discount);
        if l.log_discount <= r.log_discount {
            value.min(r.log_discount)
        } else {
            value.max(r.log_discount)
        }
    }

    pub(crate) fn zero_rate(&self, maturity: f64) -> f64 {
        let i = self.nodes.partition_point(|n| n.maturity < maturity);
        if i == 0 {
            return self.nodes[0].zero_rate;
        }
        if i == self.nodes.len() {
            return self.nodes[i - 1].zero_rate;
        }
        -self.log_discount(maturity) / maturity
    }

    pub(crate) fn discount(&self, maturity: f64) -> f64 {
        self.log_discount(maturity).exp()
    }
}

/// Validated declared dividend mapped to its enclosing expiry window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PreparedDividend {
    pub(crate) ex_time: f64,
    pub(crate) weight: f64,
    pub(crate) amount: Option<f64>,
}

#[derive(Clone)]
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
    pub(super) fn matches_maturity(&self, years: f64) -> bool {
        same_maturity(self.maturity, years)
    }
}

/// Dense numerical inputs shared by all calibration passes. Labels never index rows.
#[derive(Clone)]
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
    // Check whether `row` has a zero-bid opposite quote. When `row.opposite` is
    // absent (`None`), rule out a random feed gap whenever any listed opposite-right
    // quote on `expiry` proves positive opposite value at `row.strike` by strike
    // monotonicity (`step == 0`) or vertical spread bound.
    pub(crate) fn allows_exercise(&self, expiry: usize, row: &Row, max_d: f64) -> bool {
        if let Some(i) = row.opposite {
            return self.rows[i].bid.is_none();
        }
        let rows = &self.rows[self.expiries[expiry].rows.clone()];
        !rows.iter().any(|q| {
            q.kind != row.kind
                && q.bid.is_some_and(|b| {
                    let step = q.kind.intrinsic(row.strike, q.strike);
                    step == 0.0 || b.value() > max_d * step + 2.0 * q.tick
                })
        })
    }

    /// Compact a delivery's row indices without losing original error indices.
    pub(crate) fn delivery_block(&self, group: &DeliveryGroup) -> Self {
        let mut rows = vec![];
        let mut pairs = vec![];
        let mut expiries = vec![];
        for &j in group.expiries() {
            let e = &self.expiries[j];
            let start = rows.len();
            let index = |i| start + (i - e.rows.start);
            rows.extend(self.rows[e.rows.clone()].iter().map(|r| Row {
                opposite: r.opposite.map(index),
                ..*r
            }));
            pairs.push(
                self.pairs[j]
                    .iter()
                    .map(|p| StrikePair {
                        strike: p.strike,
                        call: index(p.call),
                        put: index(p.put),
                    })
                    .collect(),
            );
            expiries.push(PreparedExpiry {
                rows: start..rows.len(),
                ..*e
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
        self.expiries.iter().map(|expiry| expiry.rows.clone())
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

    // Keep both legs of executable carry pairs even for an OTM-only fit.
    pub(crate) fn is_selected(&self, row: &Row, forward: f64, selection: QuoteSelection) -> bool {
        (row.bid.is_some() || row.ask.is_some())
            && (selection != QuoteSelection::OtmOnly
                || row.kind.is_otm(row.strike / forward)
                || self.has_parity_pair(row))
    }

    pub(crate) fn selected_rows(&self, forwards: &[f64], selection: QuoteSelection) -> Vec<bool> {
        self.expiry_rows()
            .enumerate()
            .flat_map(|(j, rows)| {
                self.rows[rows]
                    .iter()
                    .map(move |r| self.is_selected(r, forwards[j], selection))
            })
            .collect()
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

/// Indices into the unfiltered row and exercise-premium arrays.
#[derive(Clone, Copy)]
pub(crate) struct StrikePair {
    pub(crate) strike: f64,
    pub(crate) call: usize,
    pub(crate) put: usize,
}

#[derive(Clone, Copy)]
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

/// Maximum number of distinct expiries accepted in a single option chain.
pub(crate) const MAX_EXPIRIES: usize = 256;

/// Built-in annualized rate deadband and Huber scale (25 bp) for external rate curves.
pub(crate) const RATE_DEADBAND: f64 = 0.0025;

/// Minimum allowed ex-dividend time in years, matching the tree cash-flow filter.
pub(crate) const MIN_DIVIDEND_EX_TIME: f64 = 1e-9;

// Duplicate detection and snapshot matching must use the same tolerance.
pub(crate) fn same_maturity(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12
}
