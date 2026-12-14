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

use std::cell::LazyCell;

use super::CallBasis;
use super::SplineConfig;
use super::SplineGrid;
use crate::carry::informative_time_value;
use crate::carry::usable_american_range;
use crate::chain::DeliveryGroup;
use crate::chain::OptionKind;
use crate::chain::Row;
use crate::engine::ResolvedQuoteSelection;
use crate::interpolation::smoothstep;
use crate::market::CalibrationQuotes;
use crate::market::ExpiryConflicts;
use crate::market::NormalizedBounds;
use crate::market::exceeds_normalized_tick;
use crate::prices::EuropeanPrice;
use crate::prices::ExercisePremiums;
use crate::prices::NormalizedCall;
use crate::prices::NormalizedCallSpread;
use crate::prices::RawSpread;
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
    for group in market.chain.calendar.groups() {
        for (j, penalty) in delivery_penalties(group, cfg, market, selection) {
            penalties[j] = penalty;
        }
    }
    penalties
}

fn delivery_penalties(
    group: &DeliveryGroup,
    cfg: &SplineConfig,
    market: &CalibrationQuotes<'_>,
    selection: ResolvedQuoteSelection,
) -> impl Iterator<Item = (usize, SplineConfig)> {
    let parity = match selection {
        ResolvedQuoteSelection::All => parity_severity_ticks(
            group
                .expiries()
                .iter()
                .map(|&j| market.carry.parity_conflict_ticks[j]),
        ),
        ResolvedQuoteSelection::OtmOnly => 0.0,
    };
    let parity_alpha = smoothstep(parity, 0.35, 1.80);
    group.expiries().iter().map(move |&j| {
        let stats = &market.outliers.expiries[j];
        let residual_alpha = smoothstep(stats.residual_excess_ticks, 0.0, 1.80);
        let alpha = parity_alpha
            .max(residual_alpha)
            .max(lost_support_alpha(stats));
        (j, blend_penalties(cfg, alpha))
    })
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
/// None means that no two-sided opposite survives the screen.
fn parity_errors(market: &CalibrationQuotes<'_>, penalties: &[SplineConfig]) -> Vec<Option<f64>> {
    let chain = market.chain;
    let carry = market.carry;
    let mut errors = vec![None; chain.rows.len()];
    for (j, pairs) in chain.pairs.iter().enumerate() {
        let robust = penalties[j].auto_conflict_robust;
        for pair in pairs {
            if robust
                && (market.outliers.rows.contains(&pair.call)
                    || market.outliers.rows.contains(&pair.put))
            {
                continue;
            }
            let call = chain.european_spread(pair.call, market.premiums);
            let put = chain.european_spread(pair.put, market.premiums);
            let difference = call.minus(put);
            let parity = carry.a[j] - carry.d[j] * pair.strike;
            let error = (difference.bid - parity)
                .max(parity - difference.ask)
                .max(0.0)
                / carry.a[j];
            // Only a screened OTM quote can benefit from independent evidence
            // against its opposite. Otherwise apply the same error to both legs.
            let (otm, itm) = if OptionKind::Call.is_otm(pair.strike / carry.f[j]) {
                (pair.call, pair.put)
            } else {
                (pair.put, pair.call)
            };
            let reliability = carry.parity_reliability[pair.call].filter(|_| robust);
            errors[itm] = Some(error);
            errors[otm] = Some(error * reliability.unwrap_or(1.0));
        }
    }
    errors
}

/// Bid and ask are European-equivalent prices in normalized call units.
pub(super) struct SplineQuote {
    pub expiry: usize,
    pub basis: CallBasis,
    pub bid: Option<NormalizedCall>,
    pub ask: Option<NormalizedCall>,
    pub scale: f64,
    pub weight: f64,
    pub midpoint: Option<NormalizedCall>,
}

/// Tightest monotonicity bounds from surviving OTM quotes. A substitute
/// never vouches for another substitute. All prices are in units of A.
struct OtmBounds {
    x: f64,
    call: NormalizedBounds,
    put: NormalizedBounds,
}

impl OtmBounds {
    fn collect(
        market: &CalibrationQuotes<'_>,
        grid: SplineGrid<'_>,
        penalties: &[SplineConfig],
    ) -> Vec<Vec<Self>> {
        let mut bounds = Vec::with_capacity(market.chain.expiries.len());
        for (j, rows) in market.chain.expiry_rows().enumerate() {
            let mut sides = Vec::new();
            let units = market.carry.premium_scale(j);
            for i in rows {
                let row = &market.chain.rows[i];
                let x = row.strike / market.carry.f[j];
                if !row.kind.is_otm(x)
                    || !grid.contains(x)
                    || (penalties[j].auto_conflict_robust && market.outliers.rows.contains(&i))
                {
                    continue;
                }
                let call =
                    |price: EuropeanPrice| price.to_normalized_call(row.kind, units, x).value();
                let bid = market
                    .chain
                    .european_bid(i, market.premiums)
                    .map_or(f64::NEG_INFINITY, call);
                let ask = market
                    .chain
                    .european_ask(i, market.premiums)
                    .map_or(f64::INFINITY, call);
                sides.push(Self {
                    x,
                    call: NormalizedBounds { bid, ask },
                    put: NormalizedBounds {
                        bid: bid - (1.0 - x),
                        ask: ask - (1.0 - x),
                    },
                });
            }
            // Calls decrease and puts increase. A wide intervening spread
            // must not hide a tighter bound farther from the target strike.
            sides.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
            for i in 1..sides.len() {
                sides[i].call.ask = sides[i].call.ask.min(sides[i - 1].call.ask);
                sides[i].put.bid = sides[i].put.bid.max(sides[i - 1].put.bid);
            }
            for i in (1..sides.len()).rev() {
                sides[i - 1].call.bid = sides[i - 1].call.bid.max(sides[i].call.bid);
                sides[i - 1].put.ask = sides[i - 1].put.ask.min(sides[i].put.ask);
            }
            bounds.push(sides);
        }
        bounds
    }

    fn permits(bounds: &[Self], x: f64, call: NormalizedCallSpread, tick: f64) -> bool {
        let bid = call.bid.value();
        let ask = call.ask.value();
        let left = bounds.partition_point(|q| q.x <= x);
        let right = bounds.partition_point(|q| q.x < x);
        let parity = 1.0 - x;
        let within_tick = |bid, ask| !exceeds_normalized_tick(bid, ask, tick, x);
        bounds[..left]
            .last()
            .is_none_or(|q| within_tick(bid, q.call.ask) && within_tick(q.put.bid, ask - parity))
            && bounds.get(right).is_none_or(|q| {
                within_tick(q.call.bid, ask) && within_tick(bid - parity, q.put.ask)
            })
    }
}

// Outside the near-ATM band only replace missing OTM support. Unlike a
// parity pair, a lone ITM quote must establish time value at its bid.
fn usable_american_substitute(market: &CalibrationQuotes<'_>, i: usize) -> bool {
    let row = &market.chain.rows[i];
    let (ExercisePremiums::Stripped(premiums), Some(spread)) = (market.premiums, row.raw_spread())
    else {
        return false;
    };
    let j = row.expiry;
    let f = market.carry.f[j];
    let spot = market.carry.spot().unwrap_or(f);
    let bid = spread.bid.value();
    let time_value = bid - row.kind.intrinsic(spot, row.strike);
    let floor = market.carry.d[j] * row.kind.intrinsic(f, row.strike);
    let maturity = market.chain.expiries[j].maturity;
    bid - premiums[i].value() > floor
        && usable_american_range(row.strike, spot, spread.width(), true)
        && informative_time_value(time_value, Some(premiums[i]), spot, row.tick, maturity)
}

pub(super) fn collect_quotes(
    market: &CalibrationQuotes<'_>,
    grid: SplineGrid<'_>,
    penalties: &[SplineConfig],
    selection: ResolvedQuoteSelection,
) -> Vec<SplineQuote> {
    let spec = market.chain.spec;
    let errors =
        (selection == ResolvedQuoteSelection::All).then(|| parity_errors(market, penalties));
    let bounds = LazyCell::new(|| OtmBounds::collect(market, grid, penalties));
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
        let error = errors.as_ref().and_then(|v| v[i]);
        let substitute = spec.is_american() && row.kind.is_itm_beyond(x, 0.03);
        if substitute && (error.is_some() || !usable_american_substitute(market, i)) {
            continue;
        }

        let units = market.carry.premium_scale(row.expiry);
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
        if let Some(observed) = row.raw_spread() {
            // Measure liquidity on the observed contract, but penalize errors
            // in European-equivalent normalized call units.
            let call = observed
                .strip_exercise(market.premiums.at(i))
                .to_normalized_call(row.kind, units, x);
            if substitute && !OtmBounds::permits(&bounds[row.expiry], x, call, tick) {
                continue;
            }
            quote.bid = Some(call.bid);
            quote.ask = Some(call.ask);
            let half_spread = 0.5 * call.width().max(tick);
            quote.scale = half_spread
                .max(tick)
                .hypot(cfg.parity_conflict_inflate * error.unwrap_or(0.0));
            quote.weight = spread_weight(row, observed, x, cfg.itm_taper, spec.is_inverse());
            if row.kind.is_otm(x) && reliable_midpoint(observed, row.tick) {
                quote.midpoint = Some(call.midpoint());
            }
        } else {
            let normalize = |price: EuropeanPrice| price.to_normalized_call(row.kind, units, x);
            quote.bid = market.chain.european_bid(i, market.premiums).map(normalize);
            quote.ask = market.chain.european_ask(i, market.premiums).map(normalize);
        }
        quotes.push(quote);
    }
    quotes
}

fn spread_weight(row: &Row, observed: RawSpread, x: f64, itm_taper: f64, inverse: bool) -> f64 {
    let bid = observed.bid.value();
    let ask = observed.ask.value();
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

fn reliable_midpoint(observed: RawSpread, tick: f64) -> bool {
    let bid = observed.bid.value();
    let ask = observed.ask.value();
    (bid >= tick - 1e-12 && ask - bid <= 2.5 * tick)
        || (bid >= 2.0 * tick - 1e-12 && ask <= 4.0 * bid + 4.0 * tick)
}

pub(super) struct QuoteBound<'a> {
    pub quote: &'a SplineQuote,
    pub sign: f64,
    pub price: NormalizedCall,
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

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::CalibrationQuotes;
    use super::OtmBounds;
    use super::ResolvedQuoteSelection;
    use super::SplineGrid;
    use super::collect_quotes;
    use crate::ContractSpec;
    use crate::ExerciseStyle::American;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::OptionKind::Call;
    use crate::OptionKind::Put;
    use crate::PremiumStyle::Upfront;
    use crate::Quote;
    use crate::carry::estimate_carry;
    use crate::market::NormalizedBounds;
    use crate::prices::ExercisePremium;
    use crate::prices::ExercisePremiums;
    use crate::prices::RawPrice;
    use crate::prices::RawSpread;

    #[test]
    fn a_lone_american_substitute_can_cross_an_otm_quote_by_exactly_one_tick() {
        // With a forward of 100 and zero rates, the substitute costs ten
        // more than its OTM equivalent. Keep the solver out of that boundary.
        let spread = |bid| NormalizedBounds {
            bid: bid / 100.0,
            ask: (bid + 0.01) / 100.0,
        };
        let bound = |strike, call, put| OtmBounds {
            x: strike / 100.0,
            call: spread(call),
            put: spread(put),
        };
        let calls = [bound(105.0, 3.0, 8.0), bound(115.0, 1.0, 16.0)];
        let puts = [bound(85.0, 16.0, 1.0), bound(95.0, 8.0, 3.0)];
        for (kind, strike, bounds) in [(Put, 110.0, calls), (Call, 90.0, puts)] {
            let x = strike / 100.0;
            let permits = |bid, ask| {
                let call = RawSpread {
                    bid: RawPrice::new(bid),
                    ask: RawPrice::new(ask),
                }
                .strip_exercise(ExercisePremium::ZERO)
                .to_normalized_call(kind, 100.0, x);
                OtmBounds::permits(&bounds, x, call, 0.01 / 100.0)
            };
            assert!(permits(10.98, 10.99));
            assert!(!permits(10.97, 10.98));
            assert!(permits(13.02, 13.03));
            assert!(!permits(13.03, 13.04));
        }
    }

    #[test]
    fn a_lone_american_put_needs_time_value_independent_of_its_exercise_premium() {
        // Hold the exercise premium fixed independently of the tree.
        let bids = |bid, premium, paired| {
            let mut quotes = vec![Quote::call(101.0, 3.0, 3.1), Quote::put(110.0, bid, 11.10)];
            if paired {
                quotes.push(Quote::call(110.0, 0.50, 0.60));
            }
            let expiry = ExpiryQuotes {
                public_forward: Some(100.0),
                ..ExpiryQuotes::new(0.25, quotes)
            };
            let spec = ContractSpec::linear_futures(American, Upfront);
            let input = OptionChain::new(spec, 0.01, vec![expiry]);
            let chain = input.prepare().unwrap();
            let premiums = [0.0, premium, 0.0].map(ExercisePremium::new);
            let adjusted = ExercisePremiums::Stripped(&premiums[..chain.rows.len()]);
            let carry = estimate_carry(&chain, None, &Default::default()).unwrap();
            let market = CalibrationQuotes::new(&chain, &carry, adjusted);
            let grid = SplineGrid {
                x: &[0.8, 1.2],
                h: &[0.4],
                n_expiries: 1,
                calendar_pairs: &[],
            };
            let selected = collect_quotes(
                &market,
                grid,
                &[Default::default()],
                ResolvedQuoteSelection::All,
            );
            let units = carry.prepaid_forwards().unwrap()[0];
            assert_abs_diff_eq!(
                selected[0].bid.unwrap().value() * units,
                3.0,
                epsilon = input.tick
            );
            let parity = carry.discount_factors().unwrap()[0] * (110.0 - carry.forwards()[0]);
            selected[1..]
                .iter()
                .map(|q| {
                    let call = q.bid.unwrap().value() * units;
                    if paired { call } else { call + parity }
                })
                .collect::<Vec<_>>()
        };
        // A high ask cannot rescue a bid near intrinsic. A full dollar above
        // intrinsic is useful only if exercise accounts for little of it.
        assert!(bids(10.10, 0.0, false).is_empty());
        assert!(bids(11.00, 0.90, false).is_empty());
        assert_abs_diff_eq!(
            bids(11.00, 0.20, false).as_slice(),
            &[10.80][..],
            epsilon = 0.01
        );
        // With C110 available, keep its own bid and drop the substitute.
        assert_abs_diff_eq!(
            bids(11.00, 0.20, true).as_slice(),
            &[0.50][..],
            epsilon = 0.01
        );
    }
}
