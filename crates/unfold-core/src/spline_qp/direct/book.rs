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
        let carry = CarryCurve::direct_seed(chain, &cfg.carry, false, None)?;
        return Ok((Cow::Borrowed(chain), carry));
    }
    // Before the forward is known, only pairs are unconditionally eligible
    // under explicit OTM selection. Unpaired asks must not bias that seed.
    let otm = cfg.quote_selection == crate::QuoteSelection::OtmOnly;
    let eligible = |i: usize| !otm || chain.has_parity_pair(&chain.rows[i]);
    let mut book = screened(chain.clone(), &cfg.carry, eligible);
    let mut carry = CarryCurve::direct_seed(&book, &cfg.carry, otm, None)?;
    // Each broken pair can exclude an ask that shielded another bid.
    if otm && book.rows.iter().any(|r| !book.has_parity_pair(r)) {
        let count = |book: &PreparedChain<'_>| book.pairs.iter().map(Vec::len).collect::<Vec<_>>();
        let mut pairs = count(&book);
        loop {
            let selected = quotes::selected_rows(&book, &carry, cfg.quote_selection);
            book = screened(book, &cfg.carry, |i| selected[i]);
            let remaining = count(&book);
            if remaining == pairs {
                break;
            }
            carry = CarryCurve::direct_seed(&book, &cfg.carry, otm, Some((&carry, &pairs)))?;
            pairs = remaining;
        }
    }
    Ok((Cow::Owned(book), carry))
}

fn screened<'a>(
    mut book: PreparedChain<'a>,
    cfg: &CarryConfig,
    eligible: impl Fn(usize) -> bool,
) -> PreparedChain<'a> {
    for (j, e) in book.expiries.iter().enumerate() {
        let (_, max_d) = cfg.discount_bounds(book.spec, e.maturity, e.public_forward.is_some());
        let rows = e.rows.clone().filter(|&i| eligible(i)).collect::<Vec<_>>();
        // A cheap ask can break both neighboring chords. A parity shortfall
        // implicates the call ask, a surplus the put ask. Keep the other side.
        let witnesses = if book.spec.is_futures() {
            Cow::Borrowed(rows.as_slice())
        } else {
            let scores = contrast(&book, j);
            Cow::Owned(
                rows.iter()
                    .copied()
                    .filter(|&k| scores[k - e.rows.start].excess >= 0.)
                    .collect::<Vec<_>>(),
            )
        };
        let drop: Vec<usize> = rows
            .iter()
            .copied()
            .filter(|&i| {
                let paired = !book.spec.is_futures() && book.has_parity_pair(&book.rows[i]);
                let bid = book.rows[i].bid.map_or(0., |b| b.value());
                let others = witnesses
                    .iter()
                    .filter(|&&k| {
                        !paired
                            || book.has_parity_pair(&book.rows[k])
                            || book.rows[k].ask.is_some_and(|a| a.value() < bid)
                    })
                    .map(|&k| &book.rows[k]);
                impossible_bid(&book.rows[i], others, max_d.max(1.))
            })
            .collect();
        for i in drop {
            book.rows[i].bid = None;
            if let Some(other) = book.rows[i].opposite.take() {
                book.rows[other].opposite = None;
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
    let [mut first, mut second] = [f64::INFINITY; 2];
    let (mut left, mut right) = (None, None);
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

#[derive(Clone, Copy)]
pub(super) struct Parity {
    pub pair: crate::chain::StrikePair,
    pub y: f64,
    pub width: f64,
    pub tick: f64,
}

pub(super) fn parity(chain: &PreparedChain<'_>, j: usize) -> Vec<Parity> {
    chain.pairs[j]
        .iter()
        .filter_map(|&pair| {
            let c = chain.rows[pair.call].raw_spread()?;
            let p = chain.rows[pair.put].raw_spread()?;
            Some(Parity {
                pair,
                y: pair.strike + c.midpoint().value() - p.midpoint().value(),
                width: c.width().hypot(p.width()),
                tick: chain.pair_tick(pair),
            })
        })
        .collect()
}

// Siegel's repeated median gives each strike one vote, even when two
// adjacent bad pairs contaminate many of the pairwise slopes.
pub(super) fn line(points: &[Parity], k: f64) -> (f64, f64, f64) {
    let mut slopes = Vec::with_capacity(points.len());
    let mut values = Vec::with_capacity(points.len());
    for a in points {
        values.clear();
        for b in points {
            if a.pair.strike != b.pair.strike {
                values.push((a.y - b.y) / (a.pair.strike - b.pair.strike));
            }
        }
        slopes.push(median(&mut values));
    }
    let slope = median(&mut slopes);
    values.clear();
    values.extend(points.iter().map(|p| p.y - slope * (p.pair.strike - k)));
    let centre = median(&mut values);
    for v in &mut values {
        *v = (*v - centre).abs();
    }
    (centre, slope, median(&mut values))
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(in crate::spline_qp) struct Contrast {
    pub score: f64,
    pub excess: f64,
}

pub(in crate::spline_qp) fn contrast(chain: &PreparedChain<'_>, j: usize) -> Vec<Contrast> {
    let range = &chain.expiries[j].rows;
    let mut scores = vec![Contrast::default(); range.len()];
    let all = parity(chain, j);
    let tight = all
        .iter()
        .copied()
        .filter(|p| p.width <= (0.002 * p.pair.strike).max(4. * p.tick))
        .collect::<Vec<_>>();
    // A repeated median needs five independent neighbors. With fewer
    // precise pairs allow wider references, accounting for their uncertainty.
    let precise = tight.len() >= 6;
    let pairs = if precise { tight } else { all };
    if pairs.len() >= 6 {
        for (l, p) in pairs.iter().enumerate() {
            let k = p.pair.strike;
            let nearby = pairs[l.saturating_sub(5)..(l + 6).min(pairs.len())]
                .iter()
                .copied()
                .filter(|a| a.pair.strike != k)
                .collect::<Vec<_>>();
            let (centre, _, scatter) = line(&nearby, k);
            let uncertainty = if precise {
                0.
            } else {
                median(&mut nearby.iter().map(|p| p.width).collect::<Vec<_>>())
            };
            let scale = (3. * scatter)
                .hypot(uncertainty)
                .hypot(p.width)
                .hypot(2. * p.tick)
                .hypot(0.0005 * k);
            let gap = p.y - centre;
            let excess = (gap.abs() - scale).max(0.).copysign(gap);
            let score = excess.abs() / scale;
            scores[p.pair.call - range.start] = Contrast { score, excess };
            scores[p.pair.put - range.start] = Contrast {
                score,
                excess: -excess,
            };
        }
    }
    scores
}

#[derive(Clone, Copy)]
struct Leg {
    index: usize,
    miss: f64,
    half_width: f64,
    noise: f64,
}

impl Leg {
    fn contrast_weight(self, other: Self, score: f64, depth: f64) -> f64 {
        if depth >= 0.05 {
            return 1. / (1. + score.powi(4));
        }
        let own = 1. + self.miss / self.noise;
        let fraction = own / (own + other.miss / other.noise);
        if score > 3. && fraction < 0.25 {
            return 1.;
        }
        1. / (1. + (score * fraction).powi(4))
    }
}

// Remove the local Theil–Sen discount tilt before downweighting parity outliers.
fn apply_tight_parity_weights(
    pairs: &[(f64, f64, [Leg; 2])],
    tick_of: impl Fn(usize) -> f64,
    weights: &mut [f64],
) {
    if pairs.len() < 5 {
        return;
    }
    for (i, &(k, residual, legs)) in pairs.iter().enumerate() {
        let nearby = quotes::nearest_four(pairs, i, |p| p.0);
        let mut slopes = Vec::with_capacity(6);
        for (j, a) in nearby.iter().enumerate() {
            for b in &nearby[..j] {
                slopes.push((a.1 - b.1) / (a.0 - b.0));
            }
        }
        let slope = median(&mut slopes);
        let mut levels = nearby
            .iter()
            .map(|p| p.1 - slope * (p.0 - k))
            .collect::<Vec<_>>();
        let center = median(&mut levels);
        let gap = (residual - center).abs();
        for v in &mut levels {
            *v = (*v - center).abs();
        }
        let mad = median(&mut levels);
        let total = legs[0].miss + legs[1].miss;
        let half_width = legs[0].half_width.max(legs[1].half_width);
        for leg in legs {
            let tick = tick_of(leg.index);
            let scale = mad.hypot(2. * tick).hypot(0.0003 * k);
            if gap > 3. * scale {
                // Share the parity gap in proportion to each leg's miss.
                // The wider spread limits how much a small miss can
                // explain when the opposite midpoint is uncertain.
                let share = leg.miss / total.hypot(half_width).hypot(tick);
                weights[leg.index] /= 1. + (share * gap / scale).powi(2);
            }
        }
    }
}

// Recompute robust quote weights at the current iterate for unanchored
// long-term books where wide-spread edge transfer interacts with pilot carry
// offsets, keeping them frozen across that step's QP solve and verification.
pub(super) fn dynamic_expiry_weights(
    chain: &PreparedChain<'_>,
    j: usize,
    current: &Surface,
    plateau: bool,
    scores: &[Contrast],
    priced: &[(usize, f64, f64)],
    support: (&CarryCurve, f64),
) -> Vec<(f64, f64, f64)> {
    let at = current.carry();
    let (f, d) = (at.f[j], at.d[j]);
    let (base, unresolved) = support;
    let start_row = chain.expiries[j].rows.start;
    let indices = priced.iter().map(|&(i, _, _)| i).collect::<Vec<_>>();
    let mut weights = vec![1.; priced.len()];
    let mut center_scales = vec![1.; priced.len()];
    let mut insets = vec![0.; priced.len()];
    let mut errors = Vec::with_capacity(priced.len());
    let mut pairs = Vec::new();
    let mut all_pairs = Vec::new();
    let mut contrast_pairs = Vec::new();
    let mut pos = 0;
    while pos < priced.len() {
        let k = chain.rows[priced[pos].0].strike;
        let end = pos + priced[pos..].partition_point(|&(i, _, _)| chain.rows[i].strike == k);
        let mut legs = [None; 2];
        for (leg, (u, &(i, value, noise))) in legs.iter_mut().zip((pos..end).zip(&priced[pos..end]))
        {
            let r = &chain.rows[i];
            let miss = r.bid.map_or(0., |b| (b.value() - value).max(0.))
                + r.ask.map_or(0., |a| (value - a.value()).max(0.));
            let spread = r.raw_spread();
            let half = spread.map_or(0., |s| s.width() / 2.);
            *leg = spread.map(|s| {
                (
                    s.midpoint().value(),
                    value,
                    Leg {
                        index: u,
                        miss,
                        half_width: half,
                        noise,
                    },
                )
            });
            errors.push((miss, noise));
        }
        // A validated strike has at most one call and one put, sorted call first.
        if let [Some((c, cur_c, call)), Some((p, cur_p, put))] = legs {
            let call_row = priced[call.index].0;
            let put_row = priced[put.index].0;
            let score = scores[call_row - start_row].score;
            if score > 0. {
                contrast_pairs.push((k, score, call, put));
            }
            let pair_tick = chain.rows[call_row].tick + chain.rows[put_row].tick;
            let tight =
                2. * call.half_width.hypot(put.half_width) <= (0.002 * k).max(4. * pair_tick);
            if tight {
                pairs.push((k, (c - p) - (cur_c - cur_p), [call, put]));
            }
            all_pairs.push((k, k + c - p, [call, put], tight));
        }
        pos = end;
    }
    // Compare residuals within each option right separately so a systematic
    // carry offset on one side does not shrink the neighbor scale for the other.
    for kind in [OptionKind::Call, OptionKind::Put] {
        let mut kind_indices = Vec::new();
        let mut kind_errors = Vec::new();
        for (u, &(i, _, _)) in priced.iter().enumerate() {
            if chain.rows[i].kind == kind {
                kind_indices.push(u);
                kind_errors.push(errors[u]);
            }
        }
        if kind_indices.is_empty() {
            continue;
        }
        let safe = kind_errors
            .iter()
            .all(|&(m, n)| m.abs() <= (f64::MAX / 16.) * n.min(1.));
        if safe {
            let ratios = kind_errors
                .iter()
                .map(|&(m, n)| (m / n).abs())
                .collect::<Vec<_>>();
            for (l, (&u, &e)) in kind_indices.iter().zip(&ratios).enumerate() {
                let mut near = ratios[l.saturating_sub(3)..(l + 4).min(ratios.len())]
                    .iter()
                    .enumerate()
                    .filter(|&(offset, _)| l.saturating_sub(3) + offset != l)
                    .map(|(_, &v)| v)
                    .collect::<Vec<_>>();
                if near.len() >= 2 {
                    let scale = 2.5_f64.hypot(1.5 * median(&mut near));
                    weights[u] *= 1. / (1. + (e / scale).powi(2));
                }
            }
        } else {
            let kind_groups = kind_indices
                .iter()
                .enumerate()
                .map(|(idx, &u)| (chain.rows[priced[u].0].strike, idx..idx + 1))
                .collect::<Vec<_>>();
            let local = quotes::local_weights(&kind_groups, &kind_errors, |i| kind_errors[i].1);
            for (&u, w) in kind_indices.iter().zip(local) {
                weights[u] *= w;
            }
        }
    }
    apply_tight_parity_weights(&pairs, |u| chain.rows[priced[u].0].tick, &mut weights);
    if all_pairs.len() >= 5 {
        for (l, &(k, p, legs, tight)) in all_pairs.iter().enumerate() {
            if tight && pairs.len() >= 5 {
                continue;
            }
            let near = &all_pairs[l.saturating_sub(4)..(l + 5).min(all_pairs.len())];
            let mut offsets = near
                .iter()
                .enumerate()
                .filter(|&(offset, _)| l.saturating_sub(4) + offset != l)
                .map(|(_, q)| q.1)
                .collect::<Vec<_>>();
            let centre = median(&mut offsets);
            let mad = median(
                &mut offsets
                    .iter()
                    .map(|v| (v - centre).abs())
                    .collect::<Vec<_>>(),
            );
            let gap = (p - centre).abs();
            for leg in legs {
                let r = &chain.rows[priced[leg.index].0];
                let scale = mad.hypot(2. * r.tick).hypot(0.0003 * k);
                if gap > 3. * scale {
                    let miss = leg.miss.min(gap);
                    weights[leg.index] /= 1. + (miss / (3. * scale)).powi(4);
                }
            }
        }
    }
    for (k, score, call, put) in contrast_pairs {
        weights[call.index] *= call.contrast_weight(put, score, (f - k).max(0.) / f);
        weights[put.index] *= put.contrast_weight(call, score, (k - f).max(0.) / f);
    }
    for (u, &(i, _, noise)) in priced.iter().enumerate() {
        let r = &chain.rows[i];
        weights[u] *= opposite_weight(r, &indices, chain, f, d, noise);
        if !chain.spec.is_futures_style_margin()
            && !plateau
            && r.opposite.is_none()
            && r.kind.is_itm_beyond(r.strike / f, 0.03)
        {
            weights[u] = 0.;
        }
    }
    for (u, &(i, _, _)) in priced.iter().enumerate() {
        let r = &chain.rows[i];
        let Some(spread) = r.raw_spread() else {
            continue;
        };
        let level = spread.midpoint().value() / r.tick;
        let l2 = level * level;
        if l2.is_finite() {
            let support = step::pilot_support(r.tick, base);
            let denom = l2 + support * unresolved;
            if denom > 0. {
                weights[u] *= l2 / denom;
            }
        }
        let conf = weights[u].min(1.);
        let width = spread.width();
        let excess = (width / (2. * r.tick) - 1.).clamp(0., 16.);
        let gain = 1. + 6. * excess * conf.powi(2);
        insets[u] = (width * 0.08).max(r.tick.min(width * 0.22));
        center_scales[u] = 1. / (gain * gain);
        weights[u] *= gain;
    }
    // Integrate evidence from a subdivided one-sided vertical in strike space.
    let live = chain.pairs[j]
        .iter()
        .filter(|p| {
            chain.rows[p.call].raw_spread().is_some() && chain.rows[p.put].raw_spread().is_some()
        })
        .map(|p| p.strike)
        .collect::<Vec<_>>();
    if live.len() >= 3 {
        let unit = median(&mut live.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>());
        if unit > 0. {
            for kind in [OptionKind::Call, OptionKind::Put] {
                let mut last = None::<f64>;
                for (u, &(i, _, _)) in priced.iter().enumerate() {
                    let r = &chain.rows[i];
                    if r.kind != kind || r.raw_spread().is_none() {
                        continue;
                    }
                    if let Some(prev) = last {
                        if r.opposite
                            .is_some_and(|o| chain.rows[o].raw_spread().is_none())
                        {
                            weights[u] *= ((r.strike - prev) / unit).min(1.);
                        }
                    }
                    last = Some(r.strike);
                }
            }
        }
    }
    weights
        .into_iter()
        .zip(center_scales)
        .zip(insets)
        .map(|((w, c), ins)| (w, c, ins))
        .collect()
}

// Freeze reliability at the pilot for futures and anchored/short spot books.
// A trial cannot make a troublesome quote cheaper by moving the smile away from it.
pub(super) fn reliability(
    chain: &PreparedChain<'_>,
    cfg: &SplineConfig,
    pilot: &Surface,
    selected: &[bool],
    plateau_expiries: &[bool],
) -> Result<Vec<f64>> {
    let carry = pilot.carry();
    let mut weights = vec![0.; chain.rows.len()];
    for (j, rows) in chain.expiry_rows().enumerate() {
        let (f, d, t) = (carry.f[j], carry.d[j], carry.times[j]);
        let selection = pilot.resolved_quote_selection()[j];
        let pricer = pilot.expiry(j).unwrap().pricer();
        let scores = contrast(chain, j);
        let start_row = rows.start;
        let mut indices = rows.filter(|&i| selected[i]).collect::<Vec<_>>();
        indices.sort_unstable_by_key(|&i| {
            let r = &chain.rows[i];
            (r.strike.to_bits(), r.kind == OptionKind::Put)
        });
        let mut errors = Vec::with_capacity(indices.len());
        let mut groups = vec![];
        let mut pairs = vec![];
        for group in indices.chunk_by(|&a, &b| chain.rows[a].strike == chain.rows[b].strike) {
            let k = chain.rows[group[0]].strike;
            let sigma = pilot.exercise_iv_status(j, k).0;
            let vega = normalized_vega_sigma(k / f, sigma * sigma * t, t) * carry.a[j];
            let floor = cfg.noise_floor_vp * 0.01 * vega;
            let start = errors.len();
            let mut legs = [None; 2];
            for (leg, &i) in legs.iter_mut().zip(group) {
                let r = &chain.rows[i];
                let value = pricer.price(r.kind, k)?;
                let miss = r.bid.map_or(0., |b| (b.value() - value).max(0.))
                    + r.ask.map_or(0., |a| (value - a.value()).max(0.));
                let spread = r.raw_spread();
                let half = spread.map_or(0., |s| s.width() / 2.);
                let noise = r.tick.hypot(half).hypot(floor);
                *leg = spread.map(|s| {
                    (
                        s.midpoint().value(),
                        value,
                        Leg {
                            index: i,
                            miss,
                            half_width: half,
                            noise,
                        },
                    )
                });
                errors.push((miss, noise));
                weights[i] = opposite_weight(r, &indices, chain, f, d, noise);
                if !chain.spec.is_futures_style_margin()
                    && !plateau_expiries.get(j).copied().unwrap_or(false)
                    && r.opposite.is_none()
                    && r.kind.is_itm_beyond(k / f, 0.03)
                {
                    weights[i] = 0.;
                } else if (!selection.includes(r.kind, k / f)
                    || (!chain.spec.is_futures()
                        && chain.expiries.len() <= 5
                        && !r.kind.is_otm(k / f)))
                    && r.opposite
                        .is_some_and(|o| chain.rows[o].raw_spread().is_some())
                {
                    let depth = r.kind.intrinsic(f, k);
                    let leverage = depth / (value - depth).abs().max(noise);
                    weights[i] /= 1. + (leverage / 10.).powi(2);
                } else if let Some(o) = r.opposite.map(|o| &chain.rows[o]) {
                    if !selection.includes(o.kind, o.strike / f) {
                        if let (Some(a), Some(b)) = (r.raw_spread(), o.raw_spread()) {
                            let gap =
                                (b.width() - a.width()).max(0.) / (a.width() + b.width() + r.tick);
                            weights[i] += weights[i] * 3. * gap.powi(2) * (r.tick / noise).powi(2);
                        }
                    }
                }
            }
            groups.push((k, start..errors.len()));
            // A validated strike has at most one call and one put, sorted call first.
            if let [Some((c, pilot_c, call)), Some((p, pilot_p, put))] = legs {
                let score = scores[call.index - start_row].score;
                if score > 0. {
                    weights[call.index] *= call.contrast_weight(put, score, (f - k).max(0.) / f);
                    weights[put.index] *= put.contrast_weight(call, score, (k - f).max(0.) / f);
                }
                let tick = chain.rows[call.index].tick + chain.rows[put.index].tick;
                if 2. * call.half_width.hypot(put.half_width) <= (0.02 * k).max(4. * tick) {
                    pairs.push((k, (c - p) - (pilot_c - pilot_p), [call, put]));
                }
            }
        }
        let local = quotes::local_weights(&groups, &errors, |i| errors[i].1);
        for (&i, w) in indices.iter().zip(local) {
            weights[i] *= w;
        }
        apply_tight_parity_weights(&pairs, |i| chain.rows[i].tick, &mut weights);
    }
    Ok(weights)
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
        .filter(|_| intrinsic > 0. && !chain.has_parity_pair(r))
    else {
        return 1.;
    };
    let v = spread.midpoint().value() - intrinsic;
    let worst = indices
        .iter()
        .filter_map(|&i| {
            let q = &chain.rows[i];
            let s = q.raw_spread().filter(|_| q.kind != r.kind)?;
            let diff = s.midpoint().value() - v;
            let upper = r.kind.intrinsic(q.strike, r.strike);
            let lower = -r.kind.intrinsic(r.strike, q.strike);
            let gap = (diff - upper).max(lower - diff).max(0.);
            let scale = noise.hypot(s.width() / 2.) + f * (1. - d).abs();
            Some(gap / scale)
        })
        .fold(0., f64::max);
    1. / (1. + worst.powi(2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ContractSpec;
    use crate::ExerciseStyle::American;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::OptionKind::Call;
    use crate::OptionKind::Put;
    use crate::PremiumStyle::FuturesStyle;
    use crate::PremiumStyle::Upfront;
    use crate::Quote;
    use crate::QuoteSelection::OtmOnly;

    fn input(style: crate::PremiumStyle, tick: f64, quotes: Vec<Quote>) -> OptionChain {
        let mut expiry = ExpiryQuotes::new(1., quotes);
        expiry.public_forward = Some(100.);
        let spec = ContractSpec::linear_futures(American, style);
        OptionChain::new(spec, tick, vec![expiry])
    }

    #[test]
    fn contrast_needs_six_pairs_and_finds_adjacent_outliers_in_either_order() -> Result<()> {
        let mut quotes = vec![];
        for k in [95., 97., 99., 101., 103., 105.] {
            let c = 108. - k + if k == 99. || k == 101. { 0.5 } else { 0. };
            quotes.extend([
                Quote::call(k, c - 0.01, c + 0.01),
                Quote::put(k, 7.99, 8.01),
            ]);
        }
        for n in [5, 6] {
            let mut data = OptionChain::new(
                ContractSpec::linear_spot(American),
                0.01,
                vec![ExpiryQuotes::new(0.5, quotes[..2 * n].to_vec())],
            );
            let scores = contrast(&data.prepare()?, 0);
            let rows = &mut data.expiries[0].quotes;
            assert_eq!(scores.len(), rows.len());
            for (q, &score) in rows.iter().zip(&scores) {
                assert_eq!(
                    score.score > 0.,
                    n == 6 && (q.strike == 99. || q.strike == 101.),
                    "{scores:?}"
                );
            }
            rows.reverse();
            assert!(contrast(&data.prepare()?, 0).iter().rev().eq(&scores));
        }
        Ok(())
    }

    #[test]
    fn screen_only_drops_bids_strictly_above_two_buffered_bounds() -> Result<()> {
        let rejected = |bid, asks: &[(f64, f64)], negative| -> Result<bool> {
            let call = Quote::call(100., bid, bid + 0.25);
            let mut quotes = vec![call, Quote::put(100., 5., 5.25)];
            quotes.extend(asks.iter().map(|&(k, a)| Quote::ask_only(Call, k, a)));
            let data = input(Upfront, 0.125, quotes);
            let chain = data.prepare()?;
            let mut cfg = FitConfig::default();
            cfg.carry.allow_negative_rates = negative;
            let (book, _) = prepare(&chain, &cfg)?;
            assert_eq!(chain.rows[0].bid.unwrap().value(), bid);
            let prices = |r: &Row| (r.bid.map(|p| p.value()), r.ask.map(|p| p.value()));
            assert_eq!(prices(&book.rows[0]).1, Some(bid + 0.25));
            assert_eq!(book.rows.len(), chain.rows.len());
            for (row, original) in book.rows[1..].iter().zip(&chain.rows[1..]) {
                assert_eq!(prices(row), prices(original));
            }
            Ok(book.rows[0].bid.is_none())
        };
        // Four ticks and the quoted width allow 0.75 above either bound.
        let chord = [(98., 6.), (102., 4.)];
        assert!(!rejected(5.75, &chord, false)?);
        assert!(rejected(5.875, &chord, false)?);
        let vertical = [(98., 5.), (96., 6.)];
        assert!(!rejected(6.75, &vertical, false)?);
        assert!(rejected(6.875, &vertical, false)?);
        assert!(!rejected(6.875, &vertical[..1], false)?);
        // Both asks imply 12 at unit discount. The 1y upper bound permits 12.51.
        let steep = [(110., 2.), (111., 1.)];
        assert!(!rejected(13.25, &steep, true)?);
        assert!(rejected(13.375, &steep, true)?);
        assert!(rejected(13.25, &steep, false)?);
        Ok(())
    }

    #[test]
    fn only_a_tradable_pair_admits_the_itm_ask_for_otm_screening() -> Result<()> {
        let cfg = FitConfig {
            quote_selection: OtmOnly,
            ..FitConfig::default()
        };
        for (put, survives) in [
            (Quote::ask_only(Put, 99., 3.), true),
            (Quote::bid_only(Put, 99., 3.), false),
        ] {
            let quotes = vec![
                Quote::ask_only(Call, 99., 4.),
                put,
                Quote::call(101., 5., 5.1),
                Quote::ask_only(Call, 103., 4.),
            ];
            let data = input(Upfront, 0.01, quotes.clone());
            let chain = data.prepare()?;
            let (book, _) = prepare(&chain, &cfg)?;
            assert_eq!(book.rows[2].bid.is_some(), survives);
            let margined = input(FuturesStyle, 0.01, quotes);
            let chain = margined.prepare()?;
            let unscreened = crate::carry::estimate_carry(&chain, None, &cfg.carry)?;
            let (book, carry) = prepare(&chain, &cfg)?;
            assert_eq!(book.rows[2].bid.unwrap().value(), 5.);
            assert_eq!(carry.interpolate(1.)?, unscreened.interpolate(1.)?);
        }
        Ok(())
    }

    #[test]
    fn spot_screening_is_invariant_to_quote_order() -> Result<()> {
        // Put(98) has an impossible bid and shares strike 98 with Call(98).
        // Call(100) fails its chord against (Call(98), Call(102)) only while
        // Call(98) still reads as paired. Screening must evaluate every row
        // against the unmutated book so quote order cannot change the outcome.
        let mut quotes = vec![
            Quote::put(96., 1., 1.02),
            Quote::put(98., 10., 10.02),
            Quote::call(98., 4., 4.02),
            Quote::put(100., 3., 3.02),
            Quote::call(100., 3.60, 3.62),
            Quote::call(102., 2., 2.02),
            Quote::put(102., 4., 4.02),
        ];
        let cfg = FitConfig::default();
        let run = |quotes: Vec<Quote>| -> Result<Vec<_>> {
            let mut data = OptionChain::new(
                ContractSpec::linear_spot(American),
                0.01,
                vec![ExpiryQuotes::new(0.5, quotes)],
            );
            data.spot_ref = Some(100.);
            let chain = data.prepare()?;
            let (book, _) = prepare(&chain, &cfg)?;
            let mut rows: Vec<_> = book
                .rows
                .iter()
                .map(|r| {
                    (
                        r.kind,
                        r.strike,
                        r.bid.map(|p| p.value()),
                        r.ask.map(|p| p.value()),
                    )
                })
                .collect();
            rows.sort_by(|a, b| {
                a.1.total_cmp(&b.1)
                    .then_with(|| (a.0 == Put).cmp(&(b.0 == Put)))
            });
            Ok(rows)
        };
        let forward = run(quotes.clone())?;
        quotes.reverse();
        let reversed = run(quotes)?;
        assert_eq!(forward, reversed);
        for &(kind, strike, bid, _) in &forward {
            let dropped = (kind == Put && strike == 98.) || (kind == Call && strike == 100.);
            assert_eq!(bid.is_none(), dropped, "{kind:?} {strike}: {forward:?}");
        }
        Ok(())
    }

    fn pilot() -> Result<Surface> {
        let quotes = vec![Quote::call(100., 3.95, 4.05)];
        Ok(crate::unfold(&input(Upfront, 0.01, quotes))?.surface)
    }

    fn weights(pilot: &Surface, tick: f64, quotes: Vec<Quote>) -> Result<Vec<f64>> {
        let data = input(Upfront, tick, quotes);
        let chain = data.prepare()?;
        let cfg = SplineConfig {
            noise_floor_vp: 0.,
            ..SplineConfig::default()
        };
        reliability(&chain, &cfg, pilot, &vec![true; chain.rows.len()], &[])
    }

    #[test]
    fn unpaired_itm_quotes_need_a_conflicting_opposite_vertical() -> Result<()> {
        let pilot = pilot()?;
        let pricer = pilot.expiry(0).unwrap().pricer();
        for (kind, k) in [(Call, 99.), (Put, 101.)] {
            let p = pricer.price(kind, k)?;
            type Spread = fn(f64, f64, f64) -> Quote;
            let (itm, opposite): (Spread, Spread) = match kind {
                Call => (Quote::call, Quote::put),
                Put => (Quote::put, Quote::call),
            };
            let target = itm(k, p - 0.01, p + 0.01);
            assert_eq!(weights(&pilot, 0.01, vec![target.clone()])?, [1.]);
            let weight = |mid: f64| -> Result<f64> {
                let other = opposite(100., mid - 0.01, mid + 0.01);
                Ok(weights(&pilot, 0.01, vec![target.clone(), other])?[0])
            };
            assert_eq!(weight(p - 0.5)?, 1.);
            assert!(weight(p + 10.)? < 0.1);
        }
        Ok(())
    }

    #[test]
    fn adjacent_misses_retain_relative_weight_even_when_tick_ratios_overflow() -> Result<()> {
        let pilot = pilot()?;
        let pricer = pilot.expiry(0).unwrap().pricer();
        let bid =
            |k| -> Result<Quote> { Ok(Quote::bid_only(Call, k, pricer.price(Call, k)? + 1.)) };
        let quotes = vec![bid(101.)?, bid(102.)?, bid(103.)?];
        for (tick, expected) in [(1e-308, 9. / 13.), (1e-310, 9. / 13.), (1., 8.5 / 9.5)] {
            let w = weights(&pilot, tick, quotes.clone())?;
            assert_eq!(w.len(), 3);
            assert!(w.iter().all(|&value| (value - expected).abs() < 1e-12));
        }
        Ok(())
    }

    #[test]
    fn parity_only_penalizes_the_rich_leg_outside_three_scales() -> Result<()> {
        let quotes = vec![Quote::call(100., 3.95, 4.05)];
        let cfg = FitConfig {
            quote_selection: crate::QuoteSelection::All,
            ..FitConfig::default()
        };
        let pilot = crate::unfold_with(&input(Upfront, 0.01, quotes), &cfg)?.surface;
        let pricer = pilot.expiry(0).unwrap().pricer();
        let pairs = |extra| -> Result<Vec<Quote>> {
            let mut quotes = vec![];
            for k in [100., 80., 88., 99., 101.] {
                let shared = if k <= 88. { 0.10 } else { 0. };
                let c = pricer.price(Call, k)? + shared + if k == 100. { extra } else { 0. };
                let p = pricer.price(Put, k)? + shared;
                quotes.push(Quote::call(k, c - 0.05, c + 0.05));
                quotes.push(Quote::put(k, p - 0.05, p + 0.05));
            }
            Ok(quotes)
        };
        // At strike 100, three scales are about 0.1082 with a one-cent tick.
        let inside = weights(&pilot, 0.01, pairs(0.107)?)?;
        let mut quotes = pairs(0.109)?;
        let outside = weights(&pilot, 0.01, quotes.clone())?;
        assert!(inside[0] > 0.8 && outside[0] < 0.3);
        assert_eq!(outside[1], 1.);
        assert!(outside[2..].iter().all(|&w| w > 0.8));
        assert!(weights(&pilot, 0.01, quotes[..8].to_vec())?[0] > 0.8);
        quotes.reverse();
        let shuffled = weights(&pilot, 0.01, quotes)?;
        assert!(shuffled.iter().rev().eq(&outside));

        // A wide call spread contains the pilot. Its midpoint must not
        // turn a one-tick put miss into a large parity penalty.
        let c = pricer.price(Call, 100.)?;
        let p = pricer.price(Put, 100.)?;
        let mut quotes = vec![
            Quote::call(100., c - 0.01, c + 0.41),
            Quote::put(100., p + 0.01, p + 0.03),
        ];
        for k in [96., 98., 102., 104.] {
            let c = pricer.price(Call, k)?;
            let p = pricer.price(Put, k)?;
            quotes.push(Quote::call(k, c - 0.01, c + 0.01));
            quotes.push(Quote::put(k, p - 0.01, p + 0.01));
        }
        let wide = weights(&pilot, 0.01, quotes)?;
        assert_eq!(wide[0], 1.);
        assert!(wide[1] > 0.8, "{wide:?}");
        Ok(())
    }

    #[test]
    fn dynamic_weights_apply_opposite_before_wide_gain_and_preserve_local_downweight() -> Result<()>
    {
        let pilot = pilot()?;
        let pricer = pilot.expiry(0).unwrap().pricer();
        let carry = pilot.carry();
        // 1. Conflicting unpaired ITM call (opposite_weight << 1) must be
        // attenuated before transfer_wide rather than amplified by 97x first.
        let c99 = pricer.price(Call, 99.)?;
        let p100 = pricer.price(Put, 100.)?;
        let data = input(
            Upfront,
            0.01,
            vec![
                Quote::call(99., c99 - 0.5, c99 + 0.5),
                Quote::put(100., p100 + 9.5, p100 + 10.5),
            ],
        );
        let chain = data.prepare()?;
        let scores = contrast(&chain, 0);
        let priced = vec![(0, c99, 0.5), (1, p100, 0.5)];
        let w = dynamic_expiry_weights(&chain, 0, &pilot, false, &scores, &priced, (carry, 0.));
        // Without opposite_weight before transfer_wide, conf = 1 -> gain = 97
        // -> weight ~ 7.2 and center_scale ~ 1e-4.
        assert!(
            w[0].0 < 0.2 && w[0].1 > 0.2,
            "expected opposite conflict attenuated before wide transfer, got {:?}",
            w[0]
        );

        // 2. Contrast with fraction < 0.25 must multiply (by 1.0), never clobbering
        // prior local-residual downweighting on a locally outlying put.
        let mut quotes = vec![];
        for k in [94., 96., 98., 100., 102., 104., 106.] {
            let c = pricer.price(Call, k)? + if k == 100. { 2.0 } else { 0. };
            let p = pricer.price(Put, k)? + if k == 100. { 0.15 } else { 0. };
            quotes.push(Quote::call(k, c - 0.01, c + 0.01));
            quotes.push(Quote::put(k, p - 0.01, p + 0.01));
        }
        let data = input(Upfront, 0.01, quotes);
        let chain = data.prepare()?;
        let scores = contrast(&chain, 0);
        assert!(scores[6].score > 3., "expected high contrast score");
        let priced = (0..chain.rows.len())
            .map(|i| {
                let r = &chain.rows[i];
                let v = pricer.price(r.kind, r.strike).unwrap();
                (i, v, 0.01_f64.hypot(0.01))
            })
            .collect::<Vec<_>>();
        let w = dynamic_expiry_weights(&chain, 0, &pilot, false, &scores, &priced, (carry, 0.));
        // Put at K=100 has local miss ~0.14 / 0.014 = 10 -> local weight ~ 0.06 << 1.
        assert!(w[7].0 < 0.2, "contrast clobbered local weight: {:?}", w[7]);

        // 3. Subnormal tick must never produce NaN in level^2 / (level^2 + support).
        let tiny_input = input(
            Upfront,
            1e-310,
            vec![Quote::call(100., c99 - 0.01, c99 + 0.01)],
        );
        let tiny = tiny_input.prepare()?;
        let scores = contrast(&tiny, 0);
        let w = dynamic_expiry_weights(
            &tiny,
            0,
            &pilot,
            false,
            &scores,
            &[(0, c99, 0.01)],
            (carry, 1.),
        );
        assert!(w[0].0.is_finite() && w[0].1.is_finite() && w[0].2.is_finite());
        Ok(())
    }
}
