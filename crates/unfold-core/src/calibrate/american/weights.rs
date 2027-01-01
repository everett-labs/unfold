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

use std::ops::Range;

use unfold_math::median;
use unfold_pricing::normalized_vega_sigma;
use unfold_pricing::total_variance;

use crate::book::Contrast;
use crate::calibrate::SplineConfig;
use crate::calibrate::basis::Basis;
use crate::calibrate::candidate::Candidate;
use crate::calibrate::config::LOGNORMAL;
use crate::calibrate::qp::Qp;
use crate::calibrate::qp::Row as QpRow;
use crate::calibrate::quotes::EuropeanCall;
use crate::calibrate::quotes::ExpiryObservations;
use crate::calibrate::quotes::Smoothing;
use crate::calibrate::quotes::SmoothingSample;
use crate::calibrate::quotes::SparseSmoothing;
use crate::calibrate::quotes::local_weights;
use crate::calibrate::quotes::nearest_four;
use crate::calibrate::quotes::pilot_call;
use crate::calibrate::quotes::weights_from_samples;
use crate::contract::OptionKind;
use crate::ir::carry::Carry;
use crate::ir::chain::PreparedChain;
use crate::ir::chain::RawPrice;
use crate::ir::chain::Row;
use crate::pricing::clock::exercise_iv_status;
use crate::pricing::pricer::ContractPricer;
use crate::support::error::Result;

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

pub(super) fn pilot_support(unit: f64, base: &Carry) -> f64 {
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

// Recompute robust quote weights at the current iterate for unanchored
// long-term books where wide-spread edge transfer interacts with pilot carry
// offsets, keeping them frozen across that step's QP solve and verification.
pub(super) fn dynamic_expiry_weights(
    chain: &PreparedChain<'_>,
    j: usize,
    current: &Candidate,
    plateau: bool,
    scores: &[Contrast],
    priced: &[(usize, f64, f64)],
    support: (&Carry, f64),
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
        let level = spread.midpoint().0 / r.tick;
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

// Freeze reliability at the pilot for futures and anchored/short spot books.
// A trial cannot make a troublesome quote cheaper by moving the smile away from it.
pub(super) fn reliability(
    chain: &PreparedChain<'_>,
    cfg: &SplineConfig,
    pilot: &Candidate,
    selected: &[bool],
    plateau_expiries: &[bool],
) -> Result<Vec<f64>> {
    let carry = pilot.carry();
    let surface = pilot.pricing();
    let mut weights = vec![0.; chain.rows.len()];
    for (j, rows) in chain.expiry_rows().enumerate() {
        let (f, d, t) = (carry.f[j], carry.d[j], carry.times[j]);
        let selection = pilot.data.quote_selection[j];
        let pricer = ContractPricer::try_new(surface, j)?;
        // On a funded spot term with no pairs, discarding every deep ITM
        // quote would leave a whole wing without any price observations.
        let funded_wing = !chain.spec.is_futures()
            && chain.expiries.len() > 5
            && chain.rate_curve.is_some()
            && chain.pairs[j].is_empty();
        let scores = Contrast::for_expiry(chain, j);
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
            let sigma = exercise_iv_status(*surface, j, k).0;
            let vega = normalized_vega_sigma(k / f, total_variance(sigma, t), t) * carry.a[j];
            let floor = cfg.noise_floor_vp * 0.01 * vega;
            let start = errors.len();
            let mut legs = [None; 2];
            for (leg, &i) in legs.iter_mut().zip(group) {
                let r = &chain.rows[i];
                let (value, _) = pricer.price_legs_with_iv(r.kind, k, sigma)?;
                let miss = r.bid.map_or(0., |b| (b.0 - value).max(0.))
                    + r.ask.map_or(0., |a| (value - a.0).max(0.));
                let spread = r.raw_spread();
                let half = spread.map_or(0., |s| s.width() / 2.);
                let noise = r.tick.hypot(half).hypot(floor);
                *leg = spread.map(|s| {
                    (
                        s.midpoint().0,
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
                    && r.bid.is_some_and(|b| b.0 > value)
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

// Compute standalone sparse smoothing from an EEP-stripped stiff probe over the
// exact screened American book (`reliability`'s rules), so early-exercise
// premia cannot trigger false standalone releases while valid lone ITM
// substitutes are seen without polluting `Probe::fit`, `DeliveryGrid`, or
// `smile_core`.
pub(super) fn standalone_smoothing(
    chain: &PreparedChain<'_>,
    obs: &ExpiryObservations,
    cfg: &SplineConfig,
    pilot: &Candidate,
    selected: &[bool],
    plateau: bool,
) -> Result<Smoothing> {
    let carry = pilot.carry();
    let (f, d, t) = (carry.f[0], carry.d[0], carry.times[0]);
    let scale = carry.premium_scale(0);
    let surface = pilot.pricing();
    let pricer = ContractPricer::try_new(surface, 0)?;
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
        let sigma = exercise_iv_status(*surface, 0, k).0;
        let vega = normalized_vega_sigma(x, total_variance(sigma, t), t) * scale;
        let floor = cfg.noise_floor_vp * 0.01 * vega;
        let half = spread.map_or(0., |s| s.width() / 2.);
        let base_noise = r.tick.hypot(half).hypot(floor);
        let (value, european) = pricer.price_legs_with_iv(r.kind, k, sigma)?;
        let eep = value - european;
        let mut screen = opposite_weight(r, &indices, chain, f, d, base_noise);
        if chain.spec.is_futures()
            && !chain.has_parity_pair(r)
            && r.kind.is_otm(x)
            && r.bid.is_some_and(|b| b.0 > value)
            && crossed_bid(r, indices.iter().map(|&u| &chain.rows[u]), d.max(1.))
        {
            let miss = r.bid.map_or(0., |b| (b.0 - value).max(0.));
            screen /= 1. + (miss / r.tick.hypot(half)).powi(2);
        }
        if !(screen.is_finite() && screen > 0.) {
            continue;
        }
        let noise = base_noise / screen.sqrt();
        let to_call = |p: RawPrice| {
            EuropeanCall::from_normalized(pilot_call(r.kind, RawPrice(p.0 - eep), scale, x), scale)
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
            let call = EuropeanCall::from_normalized(curve.call(q.x), scale);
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

struct ParityPair {
    strike: f64,
    parity_level: f64,
    legs: [Leg; 2],
    tight: bool,
}

struct DynamicBook {
    errors: Vec<(f64, f64)>,
    pairs: Vec<(f64, f64, [Leg; 2])>,
    all_pairs: Vec<ParityPair>,
    contrast_pairs: Vec<(f64, f64, Leg, Leg)>,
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

// Remove the local Theil–Sen discount tilt before downweighting parity outliers.
fn apply_tight_parity_weights(
    pairs: &[(f64, f64, [Leg; 2])],
    tick_of: impl Fn(usize) -> f64,
    weights: &mut [f64],
) {
    if pairs.len() < 5 {
        return;
    }
    // Four neighbors give six slopes. Ties at the cutoff can grow both buffers.
    let mut slopes = Vec::with_capacity(6);
    let mut levels = Vec::with_capacity(4);
    for (i, &(k, residual, legs)) in pairs.iter().enumerate() {
        let nearby = nearest_four(pairs, i, |p| p.0);
        slopes.clear();
        for (j, a) in nearby.iter().enumerate() {
            for b in &nearby[..j] {
                slopes.push((a.1 - b.1) / (a.0 - b.0));
            }
        }
        let slope = median(&mut slopes);
        levels.clear();
        levels.extend(nearby.iter().map(|p| p.1 - slope * (p.0 - k)));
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
            let miss = r.bid.map_or(0., |b| (b.0 - value).max(0.))
                + r.ask.map_or(0., |a| (value - a.0).max(0.));
            let spread = r.raw_spread();
            let half = spread.map_or(0., |s| s.width() / 2.);
            *leg = spread.map(|s| {
                (
                    s.midpoint().0,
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
            all_pairs.push(ParityPair {
                strike: k,
                parity_level: k + c - p,
                legs: [call, put],
                tight,
            });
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
    let mut near = Vec::with_capacity(6);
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
                near.clear();
                near.extend_from_slice(&ratios[l.saturating_sub(3)..l]);
                near.extend_from_slice(&ratios[l + 1..(l + 4).min(ratios.len())]);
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
    all_pairs: &[ParityPair],
    tight_count: usize,
    weights: &mut [f64],
) {
    if all_pairs.len() < 5 {
        return;
    }
    let mut offsets = Vec::new();
    for (l, pair) in all_pairs.iter().enumerate() {
        if pair.tight && tight_count >= 5 {
            continue;
        }
        let near = &all_pairs[l.saturating_sub(4)..(l + 5).min(all_pairs.len())];
        offsets.clear();
        offsets.extend(
            near.iter()
                .enumerate()
                .filter(|&(offset, _)| l.saturating_sub(4) + offset != l)
                .map(|(_, q)| q.parity_level),
        );
        let centre = median(&mut offsets);
        for v in &mut offsets {
            *v = (*v - centre).abs();
        }
        let mad = median(&mut offsets);
        let gap = (pair.parity_level - centre).abs();
        for leg in pair.legs {
            let r = &chain.rows[priced[leg.index].0];
            let scale = mad.hypot(2. * r.tick).hypot(0.0003 * pair.strike);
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
            let slope = (a.0 - spread.bid.0) / (q.strike - r.strike);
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
    let v = spread.midpoint().0 - intrinsic;
    let worst = indices
        .iter()
        .filter_map(|&i| {
            let q = &chain.rows[i];
            let s = q.raw_spread().filter(|_| q.kind != r.kind)?;
            let diff = s.midpoint().0 - v;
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
    use crate::PremiumStyle::Upfront;
    use crate::Quote;
    use crate::query::expiry::listed_expiry;

    fn input(style: crate::PremiumStyle, tick: f64, quotes: Vec<Quote>) -> OptionChain {
        let mut expiry = ExpiryQuotes::new(1., quotes);
        expiry.public_forward = Some(100.);
        let spec = ContractSpec::linear_futures(American, style);
        OptionChain::new(spec, tick, vec![expiry])
    }

    fn pilot() -> Result<Candidate> {
        let quotes = vec![Quote::call(100., 3.95, 4.05)];
        let (data, steps) = crate::unfold(&input(Upfront, 0.01, quotes))?
            .surface
            .into_test_fit();
        Ok(Candidate::from_fit(data, steps))
    }

    fn weights(pilot: &Candidate, tick: f64, quotes: Vec<Quote>) -> Result<Vec<f64>> {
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
        let pricer = listed_expiry(pilot.queries(), 0).unwrap().pricer();
        for (kind, k) in [(Call, 99.), (Put, 101.)] {
            type Spread = fn(f64, f64, f64) -> Quote;

            let p = pricer.price(kind, k)?;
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
        let pricer = listed_expiry(pilot.queries(), 0).unwrap().pricer();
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
        let cfg = crate::FitConfig {
            quote_selection: crate::QuoteSelection::All,
            ..crate::FitConfig::default()
        };
        let (data, steps) = crate::unfold_with(&input(Upfront, 0.01, quotes), &cfg)?
            .surface
            .into_test_fit();
        let pilot = Candidate::from_fit(data, steps);
        let pricer = listed_expiry(pilot.queries(), 0).unwrap().pricer();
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
        let pricer = listed_expiry(pilot.queries(), 0).unwrap().pricer();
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
        let scores = Contrast::for_expiry(&chain, 0);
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
        let scores = Contrast::for_expiry(&chain, 0);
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
        let scores = Contrast::for_expiry(&tiny, 0);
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

    #[test]
    fn supporting_slopes_distinguish_touches_from_crosses() -> Result<()> {
        let crossed = |bid, quotes: &[(f64, f64)]| -> Result<bool> {
            let mut rows = vec![Quote::put(95., bid, bid + 1.)];
            rows.extend(quotes.iter().map(|&(k, a)| Quote::ask_only(Put, k, a)));
            let data = input(Upfront, 0.01, rows);
            let chain = data.prepare()?;
            Ok(crossed_bid(&chain.rows[0], chain.rows.iter(), 1.))
        };
        // Non-adjacent witnesses, including equality at the chord.
        let asks = [(90., 1.), (94., 10.), (100., 5.)];
        assert!(!crossed(3., &asks)?);
        assert!(crossed(3.01, &asks)?);
        assert!(crossed(2., &[(100., 1.)])?);
        assert!(!crossed(2., &[(90., 1.)])?);
        Ok(())
    }
}
