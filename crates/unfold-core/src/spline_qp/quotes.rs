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

//! Price targets and their scales. Local disagreement with put-call parity
//! widens an individual error scale. Widespread conflicts also change the loss.

use super::CallBasis;
use super::SplineConfig;
use super::SplineGrid;
use crate::chain::Row;
use crate::engine::ResolvedQuoteSelection;
use crate::market::CalibrationQuotes;
use crate::statistics::percentile_sorted;

/// Smooth transition with zero slope at both ends.
fn smoothstep(value: f64, low: f64, high: f64) -> f64 {
    let u = ((value - low) / (high - low)).clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

fn parity_severity_ticks(conflicts: &[f64]) -> f64 {
    let mut ticks: Vec<_> = conflicts
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    ticks.sort_by(f64::total_cmp);
    if ticks.len() <= 8 {
        ticks.last().copied().unwrap_or(0.0)
    } else {
        percentile_sorted(&ticks, 85.0)
    }
}

pub(super) fn effective_penalties(
    cfg: &SplineConfig,
    market: &CalibrationQuotes<'_>,
    selection: ResolvedQuoteSelection,
) -> SplineConfig {
    let severity = if cfg.auto_conflict_robust {
        let parity = match selection {
            ResolvedQuoteSelection::All => {
                parity_severity_ticks(&market.carry.parity_conflict_ticks)
            }
            ResolvedQuoteSelection::OtmOnly => 0.0,
        };
        let outliers = &market.outliers;
        let prevalence = smoothstep(outliers.fraction, 0.007, 0.011);
        parity.max(outliers.max_violation_ticks * prevalence)
    } else {
        0.0
    };

    let alpha = smoothstep(severity, 0.35, 1.80);
    let blend = |normal: f64, robust: f64| (1.0 - alpha) * normal + alpha * robust;
    SplineConfig {
        // The L2 penalty spans orders of magnitude, so interpolate in log space.
        quote_l2: blend(cfg.quote_l2.max(1e-6).ln(), 2.0_f64.ln()).exp(),
        quote_l1: blend(cfg.quote_l1, 15.0),
        quote_mid_l2: (1.0 - alpha) * cfg.quote_mid_l2,
        iv_smooth: blend(cfg.iv_smooth, 20.0),
        density_smooth: blend(cfg.density_smooth, 60.0),
        density_curv: blend(cfg.density_curv, 55.0),
        ..cfg.clone()
    }
}

/// Distance from A - D K to the European-equivalent C - P spread, in units of A.
/// Both legs of the pair receive the same adjustment, indexed by original row.
fn parity_errors(market: &CalibrationQuotes<'_>) -> Vec<f64> {
    let chain = market.chain;
    let carry = market.carry;
    let mut errors = vec![0.0; chain.rows.len()];
    let spread = |index| {
        let (bid, ask) = chain.paired_bid_ask(index);
        let premium = market.premium(index);
        ((bid - premium).max(0.0), (ask - premium).max(0.0))
    };
    for (j, pairs) in chain.pairs.iter().enumerate() {
        for pair in pairs {
            let (call, put) = (pair.call, pair.put);
            let (call_bid, call_ask) = spread(call);
            let (put_bid, put_ask) = spread(put);
            let parity = carry.a[j] - carry.d[j] * pair.strike;
            let lower = call_bid - put_ask;
            let upper = call_ask - put_bid;
            let error = (lower - parity).max(parity - upper).max(0.0);
            if error > 0.0 {
                errors[call] = error / carry.a[j];
                errors[put] = errors[call];
            }
        }
    }
    errors
}

/// Bid and ask are European-equivalent prices in normalized call units.
pub(super) struct SplineQuote {
    pub expiry: usize,
    pub basis: CallBasis,
    pub bid: Option<f64>,
    pub ask: Option<f64>,
    pub scale: f64,
    pub weight: f64,
    pub midpoint: Option<f64>,
}

pub(super) fn collect_quotes(
    market: &CalibrationQuotes<'_>,
    grid: SplineGrid<'_>,
    cfg: &SplineConfig,
    selection: ResolvedQuoteSelection,
) -> Vec<SplineQuote> {
    let spec = market.chain.spec;
    let errors = (selection == ResolvedQuoteSelection::All).then(|| parity_errors(market));
    let mut quotes = Vec::with_capacity(market.chain.rows.len());
    for (i, row) in market.chain.rows.iter().enumerate() {
        let x = row.strike / market.carry.f[row.expiry];
        if !grid.contains(x) || !selection.includes(row.kind, x) {
            continue;
        }
        if cfg.auto_conflict_robust && market.outliers.rows.contains(&i) {
            continue;
        }
        if spec.is_american() && row.kind.is_itm_beyond(x, 0.03) {
            continue;
        }

        let premium = market.premium(i);
        let units = market.carry.premium_scale(row.expiry);
        let normalize = |price| row.kind.normalized_call(price, units, x);
        let bid = row.bid.map(|v| (v - premium).max(0.0));
        let ask = row.ask.map(|v| (v - premium).max(bid.unwrap_or(0.0)));
        let tick = row.tick / units;
        let mut quote = SplineQuote {
            expiry: row.expiry,
            basis: grid.basis(x),
            bid: bid.map(normalize),
            ask: ask.map(normalize),
            scale: tick.max(1e-5),
            weight: 0.45,
            midpoint: None,
        };
        // Only a two-sided spread can supply a noise scale and a midpoint target.
        if let (Some((bid, ask)), Some(call_bid), Some(call_ask)) =
            (row.bid_ask(), quote.bid, quote.ask)
        {
            let half_spread = 0.5 * (call_ask - call_bid).max(tick);
            let error = errors.as_ref().map_or(0.0, |v| v[i]);
            quote.scale = half_spread
                .max(tick)
                .hypot(cfg.parity_conflict_inflate * error);
            quote.weight = spread_weight(row, bid, ask, x, cfg.itm_taper, spec.is_inverse());
            if row.kind.is_otm(x) && reliable_midpoint(bid, ask, row.tick) {
                quote.midpoint = Some(0.5 * (call_bid + call_ask));
            }
        }
        quotes.push(quote);
    }
    quotes
}

fn spread_weight(row: &Row, bid: f64, ask: f64, x: f64, itm_taper: f64, inverse: bool) -> f64 {
    let itm = row.kind.is_itm_beyond(x, 0.02);
    let mut weight = 1.0;
    if itm {
        let k = x.ln();
        weight = itm_taper + (1.0 - itm_taper) * (-2.5 * k * k).exp();
    }
    // A one-tick bid can be liquid near expiry. Only taper it for a wide spread.
    let tick = row.tick;
    let spread_ticks = (ask - bid) / tick.max(1e-12);
    if !inverse && !itm && bid <= tick + 1e-12 && ask >= 5.0 * tick {
        weight *= 0.20;
    } else if !inverse && ask > 2.5 * bid + 10.0 * tick && spread_ticks > 20.0 {
        weight *= 0.35;
    }
    weight
}

fn reliable_midpoint(bid: f64, ask: f64, tick: f64) -> bool {
    (bid >= tick - 1e-12 && ask - bid <= 2.5 * tick)
        || (bid >= 2.0 * tick - 1e-12 && ask <= 4.0 * bid + 4.0 * tick)
}

pub(super) struct QuoteBound<'a> {
    pub quote: &'a SplineQuote,
    pub sign: f64,
    pub price: f64,
}

/// One nonnegative slack per quoted side, ordered asks then bids in both P and A.
pub(super) fn quote_slacks(
    first: usize,
    quotes: &[SplineQuote],
) -> impl Iterator<Item = (usize, QuoteBound<'_>)> {
    let asks = quotes.iter().filter_map(|quote| {
        Some(QuoteBound {
            quote,
            sign: 1.0,
            price: quote.ask?,
        })
    });
    let bids = quotes.iter().filter_map(|quote| {
        Some(QuoteBound {
            quote,
            sign: -1.0,
            price: quote.bid?,
        })
    });
    (first..).zip(asks.chain(bids))
}
