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
use crate::chain::Spread;
use crate::engine::ResolvedQuoteSelection;
use crate::interpolation::smoothstep;
use crate::market::CalibrationQuotes;
use crate::market::ExpiryConflicts;
use crate::statistics::percentile_sorted;

fn parity_severity_ticks(conflicts: impl Iterator<Item = f64>) -> f64 {
    let mut ticks: Vec<_> = conflicts.filter(|v| v.is_finite()).collect();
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
) -> Vec<SplineConfig> {
    if !cfg.auto_conflict_robust {
        return vec![blend_penalties(cfg, 0.0); market.chain.expiries.len()];
    }
    let mut penalties = vec![cfg.clone(); market.chain.expiries.len()];
    for group in &market.chain.calendar.groups {
        let parity = match selection {
            ResolvedQuoteSelection::All => {
                parity_severity_ticks(group.iter().map(|&j| market.carry.parity_conflict_ticks[j]))
            }
            ResolvedQuoteSelection::OtmOnly => 0.0,
        };
        let parity_alpha = smoothstep(parity, 0.35, 1.80);
        for &j in group {
            let stats = &market.outliers.expiries[j];
            let residual_alpha = smoothstep(stats.residual_excess_ticks, 0.0, 1.80);
            let alpha = parity_alpha
                .max(residual_alpha)
                .max(lost_support_alpha(stats));
            penalties[j] = blend_penalties(cfg, alpha);
        }
    }
    penalties
}

// A single isolated exclusion is already handled by the screen. Measure
// additional lost support against the quotes still anchoring this expiry.
fn lost_support_alpha(stats: &ExpiryConflicts) -> f64 {
    if stats.retained_quotes == 0 || stats.excluded_excess_ticks.len() <= 1 {
        return 0.0;
    }
    let (total, largest) = stats
        .excluded_excess_ticks
        .iter()
        .map(|&excess| smoothstep(excess, 0.0, 1.80))
        .fold((0.0, 0.0_f64), |(sum, max), x| (sum + x, max.max(x)));
    ((total - largest) / stats.retained_quotes as f64).min(1.0)
}

fn blend_penalties(cfg: &SplineConfig, alpha: f64) -> SplineConfig {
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
    for (j, pairs) in chain.pairs.iter().enumerate() {
        for pair in pairs {
            let call = chain.european_spread(pair.call, market.premiums);
            let put = chain.european_spread(pair.put, market.premiums);
            let difference = call.minus(put);
            let parity = carry.a[j] - carry.d[j] * pair.strike;
            let error = (difference.bid - parity)
                .max(parity - difference.ask)
                .max(0.0);
            if error > 0.0 {
                errors[pair.call] = error / carry.a[j];
                errors[pair.put] = errors[pair.call];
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
    penalties: &[SplineConfig],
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
        let cfg = &penalties[row.expiry];
        if cfg.auto_conflict_robust && market.outliers.rows.contains(&i) {
            continue;
        }
        if spec.is_american() && row.kind.is_itm_beyond(x, 0.03) {
            continue;
        }

        let premium = market.premium(i);
        let units = market.carry.premium_scale(row.expiry);
        let normalize = |price| row.kind.normalized_call(price, units, x);
        let tick = row.tick / units;
        let mut quote = SplineQuote {
            expiry: row.expiry,
            basis: grid.basis(x),
            bid: None,
            ask: None,
            scale: tick.max(1e-5),
            weight: 0.45,
            midpoint: None,
        };
        if let Some(observed) = row.spread() {
            // Measure liquidity on the observed contract, but penalize errors
            // in European-equivalent normalized call units.
            let european = observed.without_premium(premium);
            let call = Spread {
                bid: normalize(european.bid),
                ask: normalize(european.ask),
            };
            quote.bid = Some(call.bid);
            quote.ask = Some(call.ask);
            let half_spread = 0.5 * call.width().max(tick);
            let error = errors.as_ref().map_or(0.0, |v| v[i]);
            quote.scale = half_spread
                .max(tick)
                .hypot(cfg.parity_conflict_inflate * error);
            quote.weight = spread_weight(row, observed, x, cfg.itm_taper, spec.is_inverse());
            if row.kind.is_otm(x) && reliable_midpoint(observed, row.tick) {
                quote.midpoint = Some(call.midpoint());
            }
        } else {
            let adjusted = |price: f64| normalize((price - premium).max(0.0));
            quote.bid = row.bid.map(adjusted);
            quote.ask = row.ask.map(adjusted);
        }
        quotes.push(quote);
    }
    quotes
}

fn spread_weight(row: &Row, observed: Spread, x: f64, itm_taper: f64, inverse: bool) -> f64 {
    let Spread { bid, ask } = observed;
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

fn reliable_midpoint(Spread { bid, ask }: Spread, tick: f64) -> bool {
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
