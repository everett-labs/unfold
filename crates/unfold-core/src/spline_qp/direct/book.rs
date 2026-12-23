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

use std::borrow::Cow;

use super::*;
use crate::chain::Row;
use crate::statistics::median;

pub(crate) fn prepare<'a>(
    chain: &'a PreparedChain<'a>,
    cfg: &FitConfig,
) -> Result<(Cow<'a, PreparedChain<'a>>, CarryCurve)> {
    if chain.spec.is_futures_style_margin() {
        return Ok((
            Cow::Borrowed(chain),
            CarryCurve::direct_seed(chain, &cfg.carry, None)?,
        ));
    }
    // Before the forward is known, only pairs are unconditionally eligible
    // under explicit OTM selection. Unpaired asks must not bias that seed.
    let otm = cfg.quote_selection == crate::QuoteSelection::OtmOnly;
    let mut book = screened(chain.clone(), cfg, |_, r| !otm || r.opposite.is_some());
    let mut carry = CarryCurve::direct_seed(&book, &cfg.carry, None)?;
    // Each broken pair can exclude an ask that shielded another bid.
    if otm && book.rows.iter().any(|r| r.opposite.is_none()) {
        let count = |book: &PreparedChain<'_>| book.pairs.iter().map(Vec::len).collect::<Vec<_>>();
        let mut pairs = count(&book);
        loop {
            let selected = quotes::selected_rows(&book, &carry, cfg.quote_selection);
            book = screened(book, cfg, |i, _| selected[i]);
            let remaining = count(&book);
            if remaining == pairs {
                break;
            }
            carry = CarryCurve::direct_seed(&book, &cfg.carry, Some((&carry, &pairs)))?;
            pairs = remaining;
        }
    }
    Ok((Cow::Owned(book), carry))
}

fn screened<'a>(
    mut book: PreparedChain<'a>,
    cfg: &FitConfig,
    eligible: impl Fn(usize, &Row) -> bool,
) -> PreparedChain<'a> {
    for (j, e) in book.expiries.iter().enumerate() {
        let max_d = cfg
            .carry
            .discount_bounds(book.spec, e.maturity, e.public_forward.is_some())
            .1
            .max(1.);
        let rows = e
            .rows
            .clone()
            .filter(|&i| eligible(i, &book.rows[i]))
            .collect::<Vec<_>>();
        for &i in &rows {
            if impossible_bid(&book.rows[i], rows.iter().map(|&k| &book.rows[k]), max_d) {
                book.rows[i].bid = None;
                if let Some(other) = book.rows[i].opposite.take() {
                    book.rows[other].opposite = None;
                }
            }
        }
        book.pairs[j].retain(|p| book.rows[p.call].opposite.is_some());
    }
    book
}

// A single cheap ask cannot establish the vertical bound. The chord
// independently needs an ask on each side of the strike.
fn impossible_bid<'a>(r: &Row, others: impl Iterator<Item = &'a Row>, max_d: f64) -> bool {
    let Some(spread) = r.raw_spread() else {
        return false;
    };
    let mut first = f64::INFINITY;
    let mut second = f64::INFINITY;
    let mut left = None;
    let mut right = None;
    for q in others {
        let Some(ask) = q.ask.map(|p| p.value()) else {
            continue;
        };
        if q.kind != r.kind || q.strike == r.strike {
            continue;
        }
        let bound = ask + max_d * r.kind.intrinsic(q.strike, r.strike);
        second = second.min(first.max(bound));
        first = first.min(bound);
        if q.strike < r.strike {
            if left.is_none_or(|(k, _)| q.strike > k) {
                left = Some((q.strike, ask));
            }
        } else if right.is_none_or(|(k, _)| q.strike < k) {
            right = Some((q.strike, ask));
        }
    }
    let chord = left.zip(right).map_or(f64::INFINITY, |((a, p), (b, q))| {
        p + (q - p) * ((r.strike - a) / (b - a))
    });
    spread.bid.value() > second.min(chord) + 4. * r.tick + spread.width()
}

// Freeze reliability at the pilot. A trial cannot make a troublesome
// quote cheaper by moving the forward or the smile away from it.
pub(super) fn reliability(
    probe: &Probe<'_>,
    pilot: &Surface,
    selected: &[bool],
) -> Result<Vec<f64>> {
    let chain = probe.chain;
    let mut weights = vec![0.; chain.rows.len()];
    let mut prices = vec![None; chain.rows.len()];
    for (j, rows) in chain.expiry_rows().enumerate() {
        let (f, d, t) = (probe.carry.f[j], probe.carry.d[j], probe.carry.times[j]);
        let pricer = pilot.expiry(j).unwrap().pricer();
        let mut indices = rows.filter(|&i| selected[i]).collect::<Vec<_>>();
        indices.sort_unstable_by_key(|&i| {
            let r = &chain.rows[i];
            (r.strike.to_bits(), r.kind == OptionKind::Put)
        });
        let mut errors = Vec::with_capacity(indices.len());
        let mut groups = vec![];
        for group in indices.chunk_by(|&a, &b| chain.rows[a].strike == chain.rows[b].strike) {
            let k = chain.rows[group[0]].strike;
            let sigma = pilot.exercise_iv_status(j, k).0;
            let vega = normalized_vega_sigma(k / f, sigma * sigma * t, t) * probe.carry.a[j];
            let floor = probe.cfg.noise_floor_vp * 0.01 * vega;
            let start = errors.len();
            for &i in group {
                let r = &chain.rows[i];
                let value = pricer.price(r.kind, k)?;
                let miss = r.bid.map_or(0., |b| (b.value() - value).max(0.))
                    + r.ask.map_or(0., |a| (value - a.value()).max(0.));
                let half = r.raw_spread().map_or(0., |s| s.width() / 2.);
                let noise = r.tick.hypot(half).hypot(floor);
                prices[i] = Some(PilotPrice { value, miss });
                errors.push(miss / noise);
                weights[i] = opposite_weight(r, &indices, chain, f, d, noise);
            }
            let mean = errors[start..].iter().sum::<f64>() / group.len() as f64;
            groups.push((k, start..errors.len(), mean));
        }
        for (&i, w) in indices.iter().zip(quotes::local_weights(&groups, &errors)) {
            weights[i] *= w;
        }
        downweight_parity_outliers(chain, j, &prices, &mut weights);
    }
    Ok(weights)
}

#[derive(Clone, Copy)]
struct PilotPrice {
    value: f64,
    miss: f64,
}

fn downweight_parity_outliers(
    chain: &PreparedChain<'_>,
    j: usize,
    prices: &[Option<PilotPrice>],
    weights: &mut [f64],
) {
    let pairs = chain.pairs[j]
        .iter()
        .filter_map(|p| {
            let mid = |i: usize| Some(chain.rows[i].raw_spread()?.midpoint().value());
            let call = prices[p.call]?;
            let put = prices[p.put]?;
            let residual = (mid(p.call)? - mid(p.put)?) - (call.value - put.value);
            Some((p, residual, [call.miss, put.miss]))
        })
        .collect::<Vec<_>>();
    if pairs.len() < 5 {
        return;
    }
    for (i, &(p, residual, misses)) in pairs.iter().enumerate() {
        let mut levels = quotes::nearest_four(&pairs, i, |(p, ..)| p.strike)
            .into_iter()
            .map(|q| q.1)
            .collect::<Vec<_>>();
        let center = median(&mut levels);
        let gap = (residual - center).abs();
        for v in &mut levels {
            *v = (*v - center).abs();
        }
        let mad = median(&mut levels);
        for (leg, miss) in [p.call, p.put].into_iter().zip(misses) {
            let r = &chain.rows[leg];
            let scale = mad.hypot(2. * r.tick).hypot(0.0003 * p.strike);
            if gap > 3. * scale {
                weights[leg] /= 1. + (miss.min(gap) / scale).powi(2);
            }
        }
    }
}

fn opposite_weight(
    r: &Row,
    indices: &[usize],
    chain: &PreparedChain<'_>,
    f: f64,
    d: f64,
    noise: f64,
) -> f64 {
    let intrinsic = r.kind.intrinsic(f, r.strike);
    let Some(spread) = r
        .raw_spread()
        .filter(|_| intrinsic > 0. && r.opposite.is_none())
    else {
        return 1.;
    };
    let v = spread.midpoint().value() - intrinsic;
    let worst = indices
        .iter()
        .filter_map(|&i| {
            let q = &chain.rows[i];
            let s = q.raw_spread().filter(|_| q.kind != r.kind)?;
            let dk = match r.kind {
                OptionKind::Call => q.strike - r.strike,
                OptionKind::Put => r.strike - q.strike,
            };
            let diff = s.midpoint().value() - v;
            let gap = (diff - dk.max(0.)).max(dk.min(0.) - diff).max(0.);
            let scale = noise.hypot(s.width() / 2.) + f * (1. - d).abs();
            Some(gap / scale)
        })
        .fold(0., f64::max);
    1. / (1. + worst.powi(2))
}

#[cfg(test)]
#[test]
fn bid_screen_requires_two_asks_and_strict_excess_over_the_buffer() -> Result<()> {
    use crate::ContractSpec;
    use crate::ExerciseStyle::American;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::OptionKind::Call;
    use crate::PremiumStyle::Upfront;
    use crate::Quote;

    let spec = ContractSpec::linear_futures(American, Upfront);
    let rejected = |bid, asks: &[(f64, f64)], max_d| -> Result<bool> {
        let mut quotes = vec![Quote::call(100., bid, bid + 0.25)];
        quotes.extend(asks.iter().map(|&(k, a)| Quote::ask_only(Call, k, a)));
        let mut expiry = ExpiryQuotes::new(0.25, quotes);
        expiry.public_forward = Some(100.);
        let input = OptionChain::new(spec, 0.125, vec![expiry]);
        let chain = input.prepare()?;
        Ok(impossible_bid(&chain.rows[0], chain.rows.iter(), max_d))
    };
    // Four ticks and the quoted width allow 0.75 above either bound.
    let chord = [(98., 6.), (102., 4.)];
    assert!(!rejected(5.75, &chord, 1.25)?);
    assert!(rejected(5.875, &chord, 1.25)?);
    let vertical = [(98., 5.), (96., 6.)];
    assert!(!rejected(6.75, &vertical, 1.25)?);
    assert!(rejected(6.875, &vertical, 1.25)?);
    assert!(!rejected(6.875, &vertical[..1], 1.25)?);
    let discounted = [(102., 4.), (104., 2.)];
    assert!(rejected(7.75, &discounted, 1.)?);
    assert!(!rejected(7.75, &discounted, 1.25)?);
    assert!(rejected(7.875, &discounted, 1.25)?);
    Ok(())
}

#[cfg(test)]
#[test]
fn parity_preserves_clean_american_pairs_at_irregular_strikes() -> Result<()> {
    use crate::ContractSpec;
    use crate::ExerciseStyle::American;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::PremiumStyle::Upfront;
    use crate::Quote;

    let spec = ContractSpec::linear_futures(American, Upfront);
    let value = |kind: OptionKind, k: f64| {
        let continuation = 0.95 * (kind.intrinsic(85., k) + kind.intrinsic(115., k)) / 2.;
        kind.intrinsic(100., k).max(continuation)
    };
    // The call exercises early at 80 and continues at 88. Equal misses preserve
    // the pilot spread at both strikes. At 102 only the call is rich.
    let quotes = [80., 88., 99., 100., 101., 102.]
        .into_iter()
        .flat_map(|k| {
            let shared = if k <= 88. { 0.25 } else { 0. };
            let extra = if k == 102. { 0.25 } else { 0. };
            let call = value(OptionKind::Call, k) + shared + extra;
            let put = value(OptionKind::Put, k) + shared;
            [
                Quote::call(k, call - 0.01, call + 0.01),
                Quote::put(k, put - 0.01, put + 0.01),
            ]
        })
        .collect::<Vec<_>>();
    let mut expiry = ExpiryQuotes::new(1., quotes);
    expiry.public_forward = Some(100.);
    let input = OptionChain::new(spec, 0.01, vec![expiry]);
    let chain = input.prepare()?;
    let prices = chain
        .rows
        .iter()
        .map(|r| {
            let value = value(r.kind, r.strike);
            let miss = (r.bid.unwrap().value() - value).max(0.);
            Some(PilotPrice { value, miss })
        })
        .collect::<Vec<_>>();
    let mut weights = vec![1.; chain.rows.len()];
    downweight_parity_outliers(&chain, 0, &prices, &mut weights);
    let rich = chain
        .rows
        .iter()
        .position(|r| r.strike == 102. && r.kind == OptionKind::Call)
        .unwrap();
    let rich_weight = weights.remove(rich);
    assert!(rich_weight < 0.1);
    assert_eq!(weights, [1.; 11]);
    Ok(())
}
