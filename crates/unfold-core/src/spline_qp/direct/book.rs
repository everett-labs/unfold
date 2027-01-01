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
use std::ops::Range;

use crate::black::normalized_vega_sigma;
use crate::black::total_variance;
use crate::carry::CarryConfig;
use crate::carry::CarryCurve;
use crate::chain::OptionKind;
use crate::chain::PreparedChain;
use crate::chain::QuoteSelection;
use crate::chain::Row;
use crate::chain::StrikePair;
use crate::prices::EuropeanCall;
use crate::prices::RawPrice;
use crate::spline_qp::LOGNORMAL;
use crate::spline_qp::SplineConfig;
use crate::spline_qp::Surface;
use crate::spline_qp::direct::DirectConfig;
use crate::spline_qp::qp::Qp;
use crate::spline_qp::qp::Row as QpRow;
use crate::spline_qp::quotes::ExpiryObservations;
use crate::spline_qp::quotes::Smoothing;
use crate::spline_qp::quotes::SmoothingSample;
use crate::spline_qp::quotes::SparseSmoothing;
use crate::spline_qp::quotes::local_weights;
use crate::spline_qp::quotes::nearest_four;
use crate::spline_qp::quotes::selected_rows;
use crate::spline_qp::quotes::weights_from_samples;
use crate::spline_qp::spline::Basis;
use crate::support::error::Result;
use crate::support::numerics::median;

// Allow for small timing differences between feeds when two ticks are tiny relative to spot.
const EXERCISE_REFUTATION_REL_TOL: f64 = 2e-4;

// Effective precision before the first tree is available. A pair
// contributes continuously, including fractional information from wide books.
pub(super) fn precision(chain: &PreparedChain<'_>, j: usize) -> f64 {
    chain.pairs[j]
        .iter()
        .filter_map(|p| {
            let (c, y) = (&chain.rows[p.call], &chain.rows[p.put]);
            let width = c.raw_spread()?.width() + y.raw_spread()?.width();
            Some(1. / (1. + (width / (c.tick + y.tick)).powi(2)))
        })
        .sum()
}

pub(super) fn pilot_support(unit: f64, base: &CarryCurve) -> f64 {
    (2. - base.s0 * 1e-4 / unit).clamp(0., 1.)
}

pub(super) fn selected_min_tick(chain: &PreparedChain<'_>, selected: &[bool]) -> f64 {
    (0..chain.rows.len())
        .filter(|&i| selected[i])
        .map(|i| chain.rows[i].tick)
        .reduce(f64::min)
        .unwrap_or_else(|| chain.min_tick())
}

pub(super) fn reliable_min_tick(
    chain: &PreparedChain<'_>,
    selected: &[bool],
    reliability: &[f64],
    rows: Range<usize>,
) -> Option<f64> {
    rows.filter(|&i| selected[i] && reliability[i] > 0.)
        .map(|i| chain.rows[i].tick)
        .reduce(f64::min)
}

pub(super) fn effective_min_tick(
    chain: &PreparedChain<'_>,
    selected: &[bool],
    reliability: &[f64],
) -> f64 {
    reliable_min_tick(chain, selected, reliability, 0..chain.rows.len())
        .unwrap_or_else(|| selected_min_tick(chain, selected))
}

// A single bad strike can recur across expiries. Require independent
// immediate-exercise violations in the same direction.
fn exercise_refutes(chain: &PreparedChain<'_>, spot: f64) -> bool {
    [OptionKind::Call, OptionKind::Put].into_iter().any(|kind| {
        let mut breaches = chain.rows.iter().filter(|r| {
            r.kind == kind
                && r.raw_spread().is_some_and(|q| {
                    let tolerance = (2. * r.tick).max(EXERCISE_REFUTATION_REL_TOL * spot);
                    kind.intrinsic(spot, r.strike) > q.ask.value() + tolerance
                })
        });
        breaches
            .next()
            .is_some_and(|first| breaches.any(|r| r.strike != first.strike))
    })
}

pub(crate) fn prepare<'a>(
    chain: &'a PreparedChain<'a>,
    cfg: &DirectConfig,
) -> Result<(Cow<'a, PreparedChain<'a>>, CarryCurve)> {
    if chain.spec.is_futures_style_margin() {
        let carry = CarryCurve::direct_seed(chain, &cfg.carry, false, None)?;
        return Ok((Cow::Borrowed(chain), carry));
    }
    // Before the forward is known, only pairs are unconditionally eligible
    // under explicit OTM selection. Unpaired asks must not bias that seed.
    let otm = cfg.quote_selection == QuoteSelection::OtmOnly;
    let eligible = |i: usize| !otm || chain.has_parity_pair(&chain.rows[i]);
    let mut book = screened(chain.clone(), &cfg.carry, eligible);
    if book.spec.is_american() && !book.spec.is_futures() && book.expiries.len() > 1 {
        book.spot_ref = book.spot_ref.filter(|&s| {
            // Unpaired ITM quotes can refute spot even when excluded from parity.
            if otm {
                !exercise_refutes(&screened(chain.clone(), &cfg.carry, |_| true), s)
            } else {
                !exercise_refutes(&book, s)
            }
        });
    }
    let mut carry = CarryCurve::direct_seed(&book, &cfg.carry, otm, None)?;
    // Each broken pair can exclude an ask that shielded another bid.
    if otm && book.rows.iter().any(|r| !book.has_parity_pair(r)) {
        let count = |book: &PreparedChain<'_>| book.pairs.iter().map(Vec::len).collect::<Vec<_>>();
        let mut pairs = count(&book);
        loop {
            let selected = selected_rows(&book, &carry, cfg.quote_selection);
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
        let slope_bound = max_d.max(1.);
        let rows = e.rows.clone().filter(|&i| eligible(i)).collect::<Vec<_>>();
        let futures = book.spec.is_futures();
        let scores = (!futures).then(|| contrast(&book, j));
        let excess = |k: usize| scores.as_ref().map_or(0., |v| v[k - e.rows.start].excess);
        let paired = |book: &PreparedChain<'_>, i: usize| {
            !futures
                && book.rows[i].raw_spread().is_some()
                && book.rows[i]
                    .opposite
                    .is_some_and(|o| book.rows[o].raw_spread().is_some())
        };
        let break_pair = |rows: &mut [Row], idx: usize| {
            if let Some(other) = rows[idx].opposite.take() {
                rows[other].opposite = None;
            }
        };

        // Remove impossible one-sided asks before they can break neighboring bid
        // chords. Positive parity excess implicates a rich bid.
        let bid_witnesses: Vec<_> = rows
            .iter()
            .copied()
            .filter(|&k| book.rows[k].raw_spread().is_some() && excess(k) <= 0.)
            .collect();
        let drop_asks: Vec<usize> = rows
            .iter()
            .copied()
            .filter(|&i| {
                let r = &book.rows[i];
                if r.raw_spread().is_some() {
                    return false;
                }
                impossible_ask(r, bid_witnesses.iter().map(|&k| &book.rows[k]), slope_bound)
            })
            .collect();

        for i in drop_asks {
            book.rows[i].ask = None;
            break_pair(&mut book.rows, i);
        }
        // Negative excess implicates a cheap ask. Against a complete
        // pair, let unpaired witnesses establish only monotonicity.
        let witnesses: Vec<_> = rows
            .iter()
            .copied()
            .filter(|&k| book.rows[k].ask.is_some() && excess(k) >= 0.)
            .collect();
        let drop_bids: Vec<usize> = rows
            .iter()
            .copied()
            .filter(|&i| {
                let r = &book.rows[i];
                let protect = paired(&book, i);
                let bid = r.bid.map_or(0., |b| b.value());
                let others = witnesses
                    .iter()
                    .filter(|&&k| {
                        let wk = &book.rows[k];
                        !protect
                            || paired(&book, k)
                            || wk.ask.is_some_and(|a| {
                                r.kind.intrinsic(wk.strike, r.strike) == 0. && a.value() < bid
                            })
                    })
                    .map(|&k| &book.rows[k]);
                impossible_bid(r, others, slope_bound)
            })
            .collect();

        for i in drop_bids {
            book.rows[i].bid = None;
            break_pair(&mut book.rows, i);
        }
        book.pairs[j].retain(|p| book.rows[p.call].opposite.is_some());
    }
    book
}

// Symmetric counterpart to `impossible_bid`: a single rich bid cannot establish
// a lower bound; require two independent neighboring bids whose vertical lower
// bounds `bid(K') - max_d * intrinsic(K, K')` both strictly exceed `ask`.
fn impossible_ask<'a>(r: &Row, others: impl Iterator<Item = &'a Row>, max_d: f64) -> bool {
    let Some(ask) = r.ask.map(|p| p.value()) else {
        return false;
    };
    let width = r.raw_spread().map_or(0., |s| s.width());
    let slack = 4. * r.tick + width;
    others
        .filter(|q| {
            q.kind == r.kind
                && q.strike != r.strike
                && q.bid.is_some_and(|bid| {
                    ask + slack < bid.value() - max_d * r.kind.intrinsic(r.strike, q.strike)
                })
        })
        .nth(1)
        .is_some()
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
    pub pair: StrikePair,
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

pub(crate) fn contrast_scores(chain: &PreparedChain<'_>, expiry_index: usize) -> Vec<f64> {
    contrast(chain, expiry_index)
        .into_iter()
        .map(|item| item.score)
        .collect()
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
        let nearby = nearest_four(pairs, i, |p| p.0);
        let n = nearby.len();
        let mut slopes = Vec::with_capacity(n * (n - 1) / 2);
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

struct DynamicBook {
    errors: Vec<(f64, f64)>,
    pairs: Vec<(f64, f64, [Leg; 2])>,
    all_pairs: Vec<(f64, f64, [Leg; 2], bool)>,
    contrast_pairs: Vec<(f64, f64, Leg, Leg)>,
}

fn collect_dynamic_book(
    chain: &PreparedChain<'_>,
    start_row: usize,
    scores: &[Contrast],
    priced: &[(usize, f64, f64)],
) -> DynamicBook {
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
    DynamicBook {
        errors,
        pairs,
        all_pairs,
        contrast_pairs,
    }
}

// Compare residuals within each option right separately so a systematic
// carry offset on one side does not shrink the neighbor scale for the other.
fn apply_side_residual_weights(
    chain: &PreparedChain<'_>,
    priced: &[(usize, f64, f64)],
    errors: &[(f64, f64)],
    weights: &mut [f64],
) {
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
            let local = local_weights(&kind_groups, &kind_errors, |i| kind_errors[i].1);
            for (&u, w) in kind_indices.iter().zip(local) {
                weights[u] *= w;
            }
        }
    }
}

fn apply_broad_parity_weights(
    chain: &PreparedChain<'_>,
    priced: &[(usize, f64, f64)],
    all_pairs: &[(f64, f64, [Leg; 2], bool)],
    tight_count: usize,
    weights: &mut [f64],
) {
    if all_pairs.len() < 5 {
        return;
    }
    for (l, &(k, p, legs, tight)) in all_pairs.iter().enumerate() {
        if tight && tight_count >= 5 {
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

// Integrate evidence from a subdivided one-sided vertical in strike space.
fn apply_vertical_spacing_weights(
    chain: &PreparedChain<'_>,
    j: usize,
    priced: &[(usize, f64, f64)],
    weights: &mut [f64],
) {
    let live = chain.pairs[j]
        .iter()
        .filter(|p| {
            chain.rows[p.call].raw_spread().is_some() && chain.rows[p.put].raw_spread().is_some()
        })
        .map(|p| p.strike)
        .collect::<Vec<_>>();
    if live.len() < 3 {
        return;
    }
    let unit = median(&mut live.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>());
    if unit <= 0. {
        return;
    }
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
    let book = collect_dynamic_book(chain, start_row, scores, priced);
    apply_side_residual_weights(chain, priced, &book.errors, &mut weights);
    apply_tight_parity_weights(&book.pairs, |u| chain.rows[priced[u].0].tick, &mut weights);
    apply_broad_parity_weights(
        chain,
        priced,
        &book.all_pairs,
        book.pairs.len(),
        &mut weights,
    );
    for (k, score, call, put) in book.contrast_pairs {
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
            let support = pilot_support(r.tick, base);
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
        // An OTM quote measures time value directly. For the influence
        // of its Huber loss use the standard deviation of a uniform
        // interval, instead of counting the half spread as one sigma.
        // Preserve the tick and vega variances and the robust breakpoint.
        if r.kind.is_otm(r.strike / f) {
            let share = (width / (2. * priced[u].2)).powi(2);
            weights[u] /= (1. - (2. / 3.) * share).sqrt();
        }
    }
    apply_vertical_spacing_weights(chain, j, priced, &mut weights);
    weights
        .into_iter()
        .zip(center_scales)
        .zip(insets)
        .map(|((w, c), ins)| (w, c, ins))
        .collect()
}

// A convex price through the bid needs one supporting slope below
// every same-right ask. Intersect those half-lines with the vertical
// spread limits. One bad ask can implicate several good bids, so this
// certificate alone must never discard a quote.
fn crossed_bid<'a>(r: &Row, others: impl Iterator<Item = &'a Row>, max_d: f64) -> bool {
    let Some(spread) = r.raw_spread() else {
        return false;
    };
    let (mut lo, mut hi) = match r.kind {
        OptionKind::Call => (-max_d, 0.),
        OptionKind::Put => (0., max_d),
    };
    for q in others {
        if q.kind != r.kind || q.strike == r.strike {
            continue;
        }
        if let Some(a) = q.ask {
            let slope = (a.value() - spread.bid.value()) / (q.strike - r.strike);
            if q.strike < r.strike {
                lo = lo.max(slope);
            } else {
                hi = hi.min(slope);
            }
            if lo > hi + 1e-12 * max_d {
                return true;
            }
        }
    }
    false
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
        let pricer = pilot.try_expiry(j)?.pricer();
        // On a funded spot term with no pairs, discarding every deep ITM
        // quote would leave a whole wing without any price observations.
        let funded_wing = !chain.spec.is_futures()
            && chain.expiries.len() > 5
            && chain.rate_curve.is_some()
            && chain.pairs[j].is_empty();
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
            let vega = normalized_vega_sigma(k / f, total_variance(sigma, t), t) * carry.a[j];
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
                // Unpaired futures wings lack a parity cross-check.
                // Require the independent pilot to miss the bid as well.
                // Keep all raw bounds, and freeze the Cauchy weight here.
                if chain.spec.is_futures()
                    && !chain.has_parity_pair(r)
                    && r.kind.is_otm(k / f)
                    && r.bid.is_some_and(|b| b.value() > value)
                    && crossed_bid(r, indices.iter().map(|&u| &chain.rows[u]), d.max(1.))
                {
                    weights[i] /= 1. + (miss / r.tick.hypot(half)).powi(2);
                }
                if !chain.spec.is_futures_style_margin()
                    && !plateau_expiries.get(j).copied().unwrap_or(false)
                    && !funded_wing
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
        let local = local_weights(&groups, &errors, |i| errors[i].1);
        for (&i, w) in indices.iter().zip(local) {
            weights[i] *= w;
        }
        apply_tight_parity_weights(&pairs, |i| chain.rows[i].tick, &mut weights);
    }
    Ok(weights)
}

struct Stripped {
    x: f64,
    bid: Option<EuropeanCall>,
    ask: Option<EuropeanCall>,
    midpoint: Option<EuropeanCall>,
    noise: f64,
    has_spread: bool,
    tick: f64,
}

// Compute standalone sparse smoothing from an EEP-stripped stiff probe over the
// exact screened American book (`reliability`'s rules), so early-exercise
// premia cannot trigger false standalone releases while valid lone ITM
// substitutes are seen without polluting `Probe::fit`, `DeliveryGrid`, or
// `smile_core`.
pub(super) fn standalone_smoothing(
    chain: &PreparedChain<'_>,
    obs: &ExpiryObservations,
    cfg: &SplineConfig,
    pilot: &Surface,
    selected: &[bool],
    plateau: bool,
) -> Result<Smoothing> {
    let carry = pilot.carry();
    let (f, d, t) = (carry.f[0], carry.d[0], carry.times[0]);
    let scale = carry.premium_scale(0);
    let pricer = pilot.try_expiry(0)?.pricer();
    let mut indices = chain.expiries[0]
        .rows
        .clone()
        .filter(|&i| selected[i])
        .collect::<Vec<_>>();
    indices.sort_unstable_by_key(|&i| {
        let r = &chain.rows[i];
        (r.strike.to_bits(), r.kind == OptionKind::Put)
    });
    let skip_unpaired_deep_itm = !chain.spec.is_futures_style_margin() && !plateau;
    let mut stripped = Vec::with_capacity(indices.len());
    for &i in &indices {
        let r = &chain.rows[i];
        let k = r.strike;
        let x = k / f;
        if skip_unpaired_deep_itm && r.opposite.is_none() && r.kind.is_itm_beyond(x, 0.03) {
            continue;
        }
        let spread = r.raw_spread();
        if spread.is_none() && !r.kind.is_otm(x) {
            continue;
        }
        let sigma = pilot.exercise_iv_status(0, k).0;
        let vega = normalized_vega_sigma(x, total_variance(sigma, t), t) * scale;
        let floor = cfg.noise_floor_vp * 0.01 * vega;
        let half = spread.map_or(0., |s| s.width() / 2.);
        let base_noise = r.tick.hypot(half).hypot(floor);
        let value = pricer.price(r.kind, k)?;
        let eep = value - pricer.european_price(r.kind, k)?;
        let mut screen = opposite_weight(r, &indices, chain, f, d, base_noise);
        if chain.spec.is_futures()
            && !chain.has_parity_pair(r)
            && r.kind.is_otm(x)
            && r.bid.is_some_and(|b| b.value() > value)
            && crossed_bid(r, indices.iter().map(|&u| &chain.rows[u]), d.max(1.))
        {
            let miss = r.bid.map_or(0., |b| (b.value() - value).max(0.));
            screen /= 1. + (miss / r.tick.hypot(half)).powi(2);
        }
        if !(screen.is_finite() && screen > 0.) {
            continue;
        }
        let noise = base_noise / screen.sqrt();
        let to_call = |p: RawPrice| {
            r.kind
                .pilot_call(RawPrice::new(p.value() - eep), scale, x)
                .to_contract_call(scale)
        };
        stripped.push(Stripped {
            x,
            bid: r.bid.map(to_call),
            ask: r.ask.map(to_call),
            midpoint: spread.map(|s| to_call(s.midpoint())),
            noise,
            has_spread: spread.is_some(),
            tick: r.tick,
        });
    }
    let mut qp = Qp::default();
    let basis = Basis::probe_like(&mut qp, pilot.curve(0));
    basis.regularize(&mut qp, &obs.local, 1., LOGNORMAL);
    let mut loss = Vec::new();
    for q in &stripped {
        let price = basis.call(q.x) * (scale / q.noise);
        if let Some(b) = q.bid {
            loss.push((QpRow::constant(b.value() / q.noise) - price.clone(), 1.));
        }
        if let Some(a) = q.ask {
            loss.push((price.clone() - QpRow::constant(a.value() / q.noise), 1.));
        }
        if let Some(m) = q.midpoint {
            let r = price - QpRow::constant(m.value() / q.noise);
            loss.push((r.clone(), 0.5));
            loss.push((r * -1., 0.5));
        }
    }
    let curve = qp
        .probe(loss)
        .map(|sol| basis.solve(&sol))
        .unwrap_or_else(|_| pilot.curve(0).clone());
    let samples = stripped
        .iter()
        .map(|q| {
            let call = curve.normalized_call(q.x).to_contract_call(scale);
            let residual = q.ask.map_or(0., |a| (call.value() - a.value()).max(0.))
                - q.bid.map_or(0., |b| (b.value() - call.value()).max(0.));
            SmoothingSample {
                x: q.x,
                residual,
                noise: q.noise,
                probe_noise: q.noise,
                has_spread: q.has_spread,
                tick: q.tick,
            }
        })
        .collect::<Vec<_>>();
    Ok(weights_from_samples(
        &samples,
        &curve,
        scale,
        obs.width,
        cfg.density_smooth * obs.noise_multiplier,
        SparseSmoothing::Standalone,
    )
    .1)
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
mod tests;
