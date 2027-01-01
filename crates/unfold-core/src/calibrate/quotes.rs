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

//! Resolve quote selection, early exercise and price units before fitting.
//! A single ordered set of observations drives both stages of the solve.

use std::cmp::Ordering;
use std::f64::consts::PI;
use std::iter;
use std::ops::Range;

use exn::bail;

use crate::book::Contrast;
use crate::calibrate::SplineConfig;
use crate::calibrate::qp::Qp;
use crate::calibrate::qp::Row;
use crate::contract::OptionKind;
use crate::contract::QuoteSelection;
use crate::contract::ResolvedQuoteSelection;
use crate::ir::carry::Carry;
use crate::ir::chain::PreparedChain;
use crate::ir::chain::Row as ChainRow;
use crate::ir::chain::delivery::DeliverySlice;
use crate::ir::prices::NormalizedCall;
use crate::ir::prices::RawPrice;
use crate::ir::prices::RawSpread;
use crate::ir::spline::CallSpline;
use crate::ir::spline::ExpirySpline;
use crate::pricing::american::exercise_floor_for_expiry;
use crate::pricing::black::implied_s_from_time_value;
use crate::pricing::black::normalized_vega_sigma;
use crate::support::error::Result;
use crate::support::error::UnfoldError;
use crate::support::numerics::central_half;
use crate::support::numerics::median;
use crate::support::numerics::smoothstep;

/// The preliminary curve uses raw prices as European proxies.
/// Convert puts by put-call parity c - p = 1 - x.
pub(super) fn pilot_call(kind: OptionKind, price: RawPrice, scale: f64, x: f64) -> NormalizedCall {
    NormalizedCall::new(match kind {
        OptionKind::Call => price.value() / scale,
        OptionKind::Put => price.value() / scale + (1.0 - x),
    })
}

/// European-equivalent call premium in contract units.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
pub(super) struct EuropeanCall(f64);

impl EuropeanCall {
    pub(super) fn from_normalized(call: NormalizedCall, scale: f64) -> Self {
        Self(call.value() * scale)
    }

    pub(super) fn value(self) -> f64 {
        self.0
    }
}

pub(super) struct Observation {
    pub(super) x: f64,
    pub(super) tick: f64,
    pub(super) otm_put: Option<RawSpread>,
    pub(super) otm_call: Option<RawSpread>,
    pub(super) call_bid_only: Option<RawPrice>,
    raw_bid: bool,
    smile_spread: bool,
    smile_ask_only: bool,
    pub(super) bid: Option<EuropeanCall>,
    pub(super) ask: Option<EuropeanCall>,
    pub(super) noise: f64,
    conflict: f64,
    parity_weight: f64,
    pub(super) midpoint: Option<(EuropeanCall, f64)>,
}

pub(super) struct ExpiryObservations {
    pub(super) premium_scale: f64,
    pub(super) noise_multiplier: f64,
    pub(super) quoted_strike_range: Option<(f64, f64)>,
    pub(super) width: f64,
    pub(super) local: LocalWidth,
    pub(super) rows: Vec<Observation>,
}

// Use the same strike resolution for local grid detail and independent wing prices.
pub(super) const LOG_STRIKE_TOLERANCE: f64 = 1e-12;

impl ExpiryObservations {
    pub(super) fn smile_strikes(&self) -> Vec<f64> {
        let mut two_sided: Vec<f64> = self
            .rows
            .iter()
            .filter(|o| o.has_smile_spread())
            .map(|o| o.x.ln())
            .collect();
        two_sided.dedup_by(|a, b| (*a - *b).abs() <= LOG_STRIKE_TOLERANCE);
        two_sided
    }

    /// Contiguous two-sided smile core around the forward in log-strike units.
    /// Stops at wide unquoted jumps or multi-strike ask-only deserts in the wings
    /// so isolated far-wing stale quotes cannot disable outer-wing decay.
    pub(super) fn smile_core(&self, two_sided: &[f64]) -> (f64, f64) {
        let w = self.width;

        if two_sided.is_empty() {
            return (0., 0.);
        }
        let mut ask_only: Vec<f64> = self
            .rows
            .iter()
            .filter(|o| o.smile_ask_only)
            .map(|o| o.x.ln())
            .filter(|k| {
                let i = two_sided.partition_point(|t| *k - *t > LOG_STRIKE_TOLERANCE);
                two_sided
                    .get(i)
                    .is_none_or(|t| *t - *k > LOG_STRIKE_TOLERANCE)
            })
            .collect();
        ask_only.dedup_by(|a, b| (*a - *b).abs() <= LOG_STRIKE_TOLERANCE);
        let base_step = if two_sided.len() >= 2 {
            let mut diffs: Vec<f64> = two_sided.windows(2).map(|p| p[1] - p[0]).collect();
            median(&mut diffs).max(0.25 * w)
        } else {
            w
        };
        let walk = |pts: &mut dyn Iterator<Item = f64>| -> f64 {
            let mut bound = 0.0_f64;
            let mut step = base_step;
            for k in pts {
                let gap = (k - bound).abs();
                let (lo, hi) = if bound < k { (bound, k) } else { (k, bound) };
                let start = ask_only.partition_point(|&a| a <= lo + LOG_STRIKE_TOLERANCE);
                let desert = gap > (0.5 * w).max(2.5 * step)
                    && ask_only
                        .get(start + 1)
                        .is_some_and(|&a| a < hi - LOG_STRIKE_TOLERANCE);
                let max_gap = (3.5 * w).max(6. * step);
                if k.abs() > 1.5 * w && (gap > max_gap || desert) {
                    break;
                }
                if bound != 0.0 || gap <= max_gap {
                    step = gap.max(0.25 * w);
                }
                bound = k;
            }
            bound
        };
        let lo = walk(&mut two_sided.iter().copied().filter(|&k| k < 0.).rev());
        let hi = walk(&mut two_sided.iter().copied().filter(|&k| k > 0.));
        (lo, hi)
    }
}

pub(super) struct LocalWidth {
    pub(super) atm: f64,
    bounds: Vec<(f64, f64)>,
    right_bounds: Vec<(f64, f64)>,
}

impl LocalWidth {
    // For a secant s(k) through (0, atm) and (k, s), the derivative
    // of k/s(k) is atm/s². Its reciprocal measures local spacing in
    // log-strike without taking noisy differences of neighboring widths.
    pub(super) fn length(&self, width: f64) -> f64 {
        (width * (width / self.atm)).max(f64::EPSILON.sqrt() * self.atm)
    }

    pub(super) fn at(&self, x: f64) -> f64 {
        // Both distance and total width are in log-strike units. Require
        // two independent bounds, each relaxing by one width per width
        // of distance. Their second order statistic stays continuous even
        // where the supporting pair changes. Pin the forward to ATM.
        let k = x.ln();
        if k >= 0. {
            return self.atm;
        }
        let (mut first, mut second) = (self.atm, self.atm);
        for &(strike, width) in &self.bounds {
            let bound = width + (strike - k).abs();
            second = second.min(first.max(bound));
            first = first.min(bound);
        }
        second
            .max(self.atm - k.abs())
            .max(f64::EPSILON.sqrt() * self.atm)
    }

    pub(super) fn right_at(&self, x: f64) -> f64 {
        let k = x.ln();
        if k <= 0. {
            return self.atm;
        }
        let (mut first, mut second) = (self.atm, self.atm);
        for &(strike, width) in &self.right_bounds {
            let bound = width + (strike - k).abs();
            second = second.min(first.max(bound));
            first = first.min(bound);
        }
        second
            .max(self.atm - k.abs())
            .max(f64::EPSILON.sqrt() * self.atm)
    }

    fn from_samples(atm: f64, rows: &[Sample]) -> Self {
        // Rows are sorted by strike. Count even duplicate quotes only once.
        let mut bounds = Vec::new();
        let mut right_bounds = Vec::new();
        for group in rows.chunk_by(|a, b| a.quote.x == b.quote.x) {
            let x = group[0].quote.x;
            let Some(w) = group
                .iter()
                .filter_map(|s| {
                    let w = implied_s_from_time_value(x, s.wing_price?);
                    (w.is_finite() && w < atm).then_some(w)
                })
                .reduce(f64::max)
            else {
                continue;
            };
            // A quote crossing the forward must cease influencing
            // the whole wing before it leaves the OTM sample.
            let k = x.ln();
            let entry = (k, w.max(atm - k.abs()));
            if k < 0. {
                bounds.push(entry);
            } else if k > 0. {
                right_bounds.push(entry);
            }
        }
        Self {
            atm,
            bounds,
            right_bounds,
        }
    }

    #[cfg(test)]
    pub(super) fn flat(atm: f64) -> Self {
        Self {
            atm,
            bounds: Vec::new(),
            right_bounds: Vec::new(),
        }
    }
}

pub(super) fn listed_ranges(
    carry: &Carry,
    chain: &PreparedChain<'_>,
    selection: &[ResolvedQuoteSelection],
) -> Vec<Option<(f64, f64)>> {
    chain
        .expiry_rows()
        .enumerate()
        .map(|(j, rows)| {
            let f = carry.f[j];
            chain.rows[rows]
                .iter()
                .filter(|r| r.raw_spread().is_some() && selection[j].includes(r.kind, r.strike / f))
                .map(|r| (r.strike, r.strike))
                .reduce(|(lo, hi), (a, b)| (lo.min(a), hi.max(b)))
        })
        .collect()
}

pub(super) fn observations(
    chain: &PreparedChain<'_>,
    carry: &Carry,
    pilot: QuoteSelection,
    selection: &[ResolvedQuoteSelection],
    cfg: &SplineConfig,
) -> Result<Vec<ExpiryObservations>> {
    let american = chain.spec.is_american();
    let daily = american && chain.spec.is_futures_style_margin();
    let upfront_american = american && !daily;
    let samples = chain
        .expiries
        .iter()
        .enumerate()
        .map(|(j, expiry)| {
            let contrast =
                (american && !chain.spec.is_futures()).then(|| Contrast::for_expiry(chain, j));
            let scale = carry.premium_scale(j);
            let floor = daily.then(|| exercise_floor_for_expiry(carry, j));
            let mut samples = expiry
                .rows
                .clone()
                .filter_map(|i| {
                    let row = &chain.rows[i];
                    let x = row.strike / carry.f[j];
                    // Keep the contract default's OTM pilot and delivery fallback.
                    let selected = if american && pilot != QuoteSelection::ContractDefault {
                        chain.is_selected(row, carry.f[j], pilot)
                    } else {
                        selection[j].includes(row.kind, x)
                    };
                    if !selected {
                        return None;
                    }
                    // An unpaired deep ITM price can be dominated by exercise.
                    let paired = if pilot == QuoteSelection::OtmOnly {
                        row.opposite
                            .is_some_and(|o| chain.rows[o].raw_spread().is_some())
                    } else {
                        chain.has_parity_pair(row)
                    };
                    if upfront_american && !paired && row.kind.is_itm_beyond(x, 0.03) {
                        return None;
                    }
                    let exercise = floor.as_ref().map(|f| f(row.kind, row.strike));
                    let evidence = ContinuationEvidence::new(row, exercise);
                    let target = |price: RawPrice| {
                        EuropeanCall::from_normalized(pilot_call(row.kind, price, scale, x), scale)
                    };
                    let bid = evidence.bid.map(target);
                    let ask = evidence.ask.map(target);
                    if bid.is_none() && ask.is_none() {
                        return None;
                    }
                    let mid = evidence.spread.map(|s| s.midpoint());
                    // Exclude extreme placeholder asks (e.g. 1-tick bid with 30x ask)
                    // from Theil-Sen tail-power estimation while retaining normal deep-OTM LEAPS
                    // quotes.
                    let tail_informative = evidence
                        .spread
                        .is_some_and(|s| s.width() <= 16. * s.bid.value().max(row.tick));
                    let midpoint = evidence.midpoint.map(|(m, w)| (target(m), w));
                    let time_value = mid.map(|m| m.value() / scale - row.kind.intrinsic(1., x));
                    let noise = if upfront_american {
                        // Allow for exercise value in the raw pilot.
                        let depth = row.kind.intrinsic(1., x) * scale;
                        let noise = evidence.noise.hypot(0.08 * depth);
                        contrast.as_ref().map_or(noise, |scores| {
                            noise * (1. + scores[i - expiry.rows.start].score.powi(2))
                        })
                    } else {
                        evidence.noise
                    };
                    // A provisional price with a separate model allowance
                    // is weaker evidence for executable parity.
                    let parity_weight = midpoint.map_or(0., |(_, confidence)| {
                        if noise > 0. && evidence.noise.is_finite() {
                            confidence * (evidence.noise / noise).powi(2)
                        } else {
                            0.
                        }
                    });
                    Some(Sample {
                        strike: row.strike,
                        quote: Observation {
                            x,
                            tick: row.tick,
                            // Keep the put itself. Recovering a deep put from the
                            // normalized call can erase its entire premium.
                            otm_put: evidence.spread.filter(|_| {
                                tail_informative
                                    && row.kind == OptionKind::Put
                                    && x < 1.
                                    && bid.is_some()
                            }),
                            // A parity-converted ITM put is not a quoted right-wing call.
                            otm_call: evidence.spread.filter(|_| {
                                tail_informative
                                    && row.kind == OptionKind::Call
                                    && x > 1.
                                    && bid.is_some_and(|b| b.value() > 0.)
                            }),
                            call_bid_only: evidence.bid.filter(|_| {
                                row.kind == OptionKind::Call && x > 1. && ask.is_none()
                            }),
                            raw_bid: evidence.raw_bid,
                            smile_spread: evidence.raw_bid
                                && ask.is_some()
                                && (row.kind.is_otm(x)
                                    || bid.is_some_and(|b| b.value() > (1. - x).max(0.) * scale)),
                            smile_ask_only: !evidence.raw_bid
                                && (!american || row.kind.is_otm(x))
                                && ask.is_some_and(|a| a.value() > (1. - x).max(0.) * scale),
                            bid,
                            ask,
                            midpoint,
                            noise,
                            parity_weight,
                            conflict: 0.,
                        },
                        time_value,
                        // A raw American ask bounds the European continuation
                        // independently of the current exercise estimate.
                        wing_price: row
                            .ask
                            .filter(|_| {
                                cfg.density_smooth > 0.
                                    && ((row.kind == OptionKind::Put && x < 1.)
                                        || (row.kind == OptionKind::Call && x > 1.))
                            })
                            .map(|ask| {
                                let upper = ask.value();
                                if chain.spec.is_american() {
                                    return upper / scale;
                                }
                                // Fade the midpoint into the ask as the bid disappears.
                                let bid = row.bid.map_or(0., RawPrice::value);
                                let trust = bid / upper;
                                (upper - 0.5 * trust * (upper - bid)) / scale
                            }),
                    })
                })
                .collect::<Vec<_>>();
            samples.sort_unstable_by(|a, b| {
                let (a, b) = (&a.quote, &b.quote);
                a.x.total_cmp(&b.x)
                    .then_with(|| a.bid.partial_cmp(&b.bid).unwrap_or(Ordering::Equal))
                    .then_with(|| a.ask.partial_cmp(&b.ask).unwrap_or(Ordering::Equal))
                    .then_with(|| a.noise.total_cmp(&b.noise))
                    .then_with(|| {
                        a.midpoint
                            .partial_cmp(&b.midpoint)
                            .unwrap_or(Ordering::Equal)
                    })
            });
            ExpirySamples {
                atm: atm_width(&samples),
                time: carry.times[j],
                rows: samples,
            }
        })
        .collect::<Vec<_>>();
    let mut widths = vec![0.; samples.len()];
    for delivery in chain.calendar.groups() {
        let local = delivery.slice(&samples);
        for ((j, _), width) in local.iter().zip(delivery_widths(chain, &local)?) {
            widths[j] = width;
        }
    }

    // Report missing evidence in any delivery before checking extrapolation.
    let invalid = widths
        .iter()
        .zip(&chain.expiries)
        .filter_map(|(&w, expiry)| (!ExpirySpline::valid_width(w)).then_some(expiry.input_index))
        .collect::<Vec<_>>();
    if !invalid.is_empty() {
        bail!(UnfoldError::invalid_input("invalid spline width").with_expiry_indices(invalid));
    }

    let observations = samples
        .into_iter()
        .zip(widths)
        .enumerate()
        .map(|(j, (samples, width))| {
            // Keep listed strikes in price units even if the carry is updated later.
            let quoted_strike_range = samples
                .rows
                .iter()
                .filter(|s| s.quote.has_spread())
                .map(|s| (s.strike, s.strike))
                .reduce(|(lo, hi), (a, b)| (lo.min(a), hi.max(b)));
            let local = LocalWidth::from_samples(width, &samples.rows);
            let mut rows = samples
                .rows
                .into_iter()
                .map(|s| {
                    let mut q = s.quote;
                    let vega = carry.premium_scale(j)
                        * normalized_vega_sigma(q.x, width.powi(2), samples.time);
                    q.noise = q.noise.hypot((cfg.noise_floor_vp / 100.) * vega);
                    q
                })
                .collect::<Vec<_>>();
            if daily {
                // Disjoint put and call intervals have no common European
                // price. At least one leg must miss by half their gap.
                // Keep the full probe allowance even for one-sided bounds.
                for pair in rows.chunk_by_mut(|a, b| a.x == b.x) {
                    if let [a, b] = pair {
                        let gap = half_gap(a, b);
                        a.conflict = gap;
                        b.conflict = gap;
                    }
                }
            }
            let (noise_multiplier, share) = samples
                .atm
                .filter(|&(w, _)| ExpirySpline::valid_width(w))
                .map_or((1., 0.), |(w, _)| {
                    observation_uncertainty(&rows, w, carry.premium_scale(j))
                });
            if share > 0. {
                // Only a directly contradictory pair loses precision in the QP.
                // Split the unavoidable miss symmetrically. Any existing probe
                // allowance covers the same gap, so retain only its residual variance.
                for pair in rows.chunk_by_mut(|a, b| a.x == b.x) {
                    let gap = pair_gap(pair);
                    if gap > 0. {
                        for o in pair {
                            o.noise = o.noise.hypot(share * gap);
                            if o.conflict > 0. {
                                let used = share * (gap / o.conflict);
                                o.conflict *= (1. - used * used).max(0.).sqrt();
                            }
                        }
                    }
                }
            }
            ExpiryObservations {
                premium_scale: carry.premium_scale(j),
                noise_multiplier,
                local,
                width,
                rows,
                quoted_strike_range,
            }
        })
        .collect();
    Ok(observations)
}

impl Observation {
    // Exercise changes executable bounds, not the listed strike grid.
    pub(super) fn has_spread(&self) -> bool {
        self.raw_bid && self.ask.is_some()
    }

    pub(super) fn probe_noise(&self) -> f64 {
        self.noise.hypot(self.conflict)
    }

    pub(super) fn loss(
        &self,
        qp: &mut Qp,
        pending: &mut Vec<PendingLoss>,
        model: Row,
        probe: EuropeanCall,
        weight: f64,
    ) {
        let error = |target: EuropeanCall| {
            (model.clone() - Row::constant(target.value())) * (1. / self.noise)
        };
        // As a midpoint loses information, transfer that share of its
        // loss to the remaining executable bounds. In particular the
        // ask's weight is independent of whether the bid crosses exercise.
        let confidence = self.midpoint.map_or(0., |(_, w)| w);
        if let Some((mid, strength)) = self.midpoint {
            let row = error(mid);
            let weight = weight * strength;
            qp.penalty(row.clone(), weight / 2.);
            if (probe.value() - mid.value()).abs() <= self.noise {
                pending.push(PendingLoss::Quadratic { row, weight });
            } else {
                qp.expand(&row, weight);
            }
        }
        if confidence == 1. {
            return;
        }
        let weight = weight * (1. - confidence);
        for (price, sign) in [(self.bid, -1.), (self.ask, 1.)] {
            let Some(limit) = price else {
                continue;
            };
            let row = error(limit) * sign;
            if (probe.value() - limit.value()) * sign <= 0. {
                pending.push(PendingLoss::Inactive { row, weight });
            } else {
                qp.hinge(row, weight);
            }
        }
    }

    fn has_smile_spread(&self) -> bool {
        self.smile_spread
    }

    fn residual(&self, call: EuropeanCall) -> f64 {
        self.ask.map_or(0., |a| (call.value() - a.value()).max(0.))
            - self.bid.map_or(0., |b| (b.value() - call.value()).max(0.))
    }
}

// A Huber loss equals its quadratic extension in the central band.
// An inactive one-sided loss is identically zero on the safe side. Add
// the extra degrees of freedom only where a candidate actually leaves it.
// If all remaining rows agree in value and gradient at the solution, the
// convex first-order conditions also hold for the unrestricted problem.
pub(super) enum PendingLoss {
    Quadratic { row: Row, weight: f64 },
    Inactive { row: Row, weight: f64 },
}

// A prediction only adds exact epigraphs. It never changes a loss or
// accepts an unexpanded row beyond its breakpoint.
pub(super) const GUARD: f64 = 0.05;

impl PendingLoss {
    pub(super) fn expand(self, qp: &mut Qp) {
        match self {
            Self::Quadratic { row, weight } => qp.expand(&row, weight),
            Self::Inactive { row, weight } => qp.hinge(row, weight),
        }
    }
}

// Count only crossings for trust-region exhaustion. Promote nearby losses
// in their original order if another solve is already necessary.
pub(super) fn expand_outside(
    qp: &mut Qp,
    pending: &mut Vec<PendingLoss>,
    x: &[f64],
    cont_cal: usize,
    guard: f64,
) -> usize {
    let distance = |loss: &PendingLoss| match loss {
        PendingLoss::Quadratic { row, .. } => row.eval(x).abs() - 1.,
        PendingLoss::Inactive { row, .. } => row.eval(x),
    };
    if cont_cal == 0 && !pending.iter().any(|loss| distance(loss) > 0.) {
        return 0;
    }

    let mut mandatory = 0;
    pending.retain(|loss| {
        let d = distance(loss);
        if d > -guard {
            mandatory += usize::from(d > 0.);
            match loss {
                PendingLoss::Quadratic { row, weight } => qp.expand(row, *weight),
                PendingLoss::Inactive { row, weight } => qp.hinge(row.clone(), *weight),
            }
            false
        } else {
            true
        }
    });
    mandatory
}

pub(super) enum SparseSmoothing {
    Off,
    Standalone,
    Coupled,
}

impl SparseSmoothing {
    pub(super) fn for_expiry(cfg: &SplineConfig, carry: &Carry, expiry: usize) -> Self {
        if cfg.density_smooth == 0. {
            Self::Off
        } else if carry.calendar.group_of(expiry).expiries().len() > 1 {
            Self::Coupled
        } else {
            Self::Standalone
        }
    }
}

// Sort exactly and return the prefix length including ties. Apply a price-relative
// tolerance only at the cutoff so changing units cannot select just one wing.
pub(super) fn sort_nearest<T>(
    items: &mut [T],
    limit: usize,
    scale: f64,
    distance: impl Fn(&T) -> f64,
    strike: impl Fn(&T) -> f64,
) -> usize {
    const TIE_TOL: f64 = 1e-12;
    items.sort_by(|a, b| {
        distance(a)
            .total_cmp(&distance(b))
            .then_with(|| strike(a).total_cmp(&strike(b)))
    });
    if limit == 0 || items.len() <= limit {
        return limit.min(items.len());
    }

    let cutoff = distance(&items[limit - 1]);
    let tol = TIE_TOL * cutoff.max(scale);
    items.partition_point(|p| distance(p) <= cutoff + tol)
}

pub(super) fn nearest_four<T>(groups: &[T], i: usize, strike: impl Fn(&T) -> f64) -> Vec<&T> {
    let x = strike(&groups[i]);
    let mut nearby = groups[i.saturating_sub(4)..(i + 5).min(groups.len())]
        .iter()
        .filter(|g| strike(g) != x)
        .collect::<Vec<_>>();
    let count = sort_nearest(
        &mut nearby,
        4,
        x.abs(),
        |g| (strike(g) - x).abs(),
        |g| strike(g),
    );
    nearby.truncate(count);
    nearby
}

pub(super) fn local_weights(
    groups: &[(f64, Range<usize>)],
    errors: &[(f64, f64)],
    probe_noise: impl Fn(usize) -> f64,
) -> Vec<f64> {
    let magnitude = |i: usize| {
        let (miss, noise) = errors[i];
        let probe = probe_noise(i);
        let ratio = noise / probe;
        if ratio.is_normal() {
            (miss / noise).abs() * ratio
        } else {
            miss.abs() / probe
        }
    };
    let means = groups
        .iter()
        .map(|(x, r)| {
            let mean = safe_ratios(&errors[r.clone()]).then(|| strike_mean(r, magnitude));
            (*x, r, mean)
        })
        .collect::<Vec<_>>();
    let mut result = Vec::with_capacity(errors.len());
    for (i, &(_, range, own)) in means.iter().enumerate() {
        let nearby = nearest_four(&means, i, |g| g.0);
        let count = nearby.len().max(1) as f64;
        let sum = nearby.iter().map(|p| p.2).sum::<Option<f64>>();
        if let Some(sum) = own.and(sum) {
            let scale = 2.5_f64.hypot(1.5 * (sum / count));
            result.extend(
                errors[range.clone()]
                    .iter()
                    .map(|(m, n)| reliability(m / n, scale)),
            );
            continue;
        }
        for j in range.clone() {
            let indices = iter::once(j).chain(nearby.iter().flat_map(|g| g.1.clone()));
            let pair = |i: usize| {
                if i == j {
                    errors[i]
                } else {
                    (errors[i].0, probe_noise(i))
                }
            };
            let (unit, error) = rescale(pair, indices);
            let mean = nearby
                .iter()
                .map(|g| strike_mean(g.1, |i| error(i).abs()))
                .sum::<f64>()
                / count;
            result.push(reliability(error(j), (2.5 * unit).hypot(1.5 * mean)));
        }
    }

    result
}

#[derive(Clone, Copy)]
pub(super) struct Smoothing {
    pub(super) curvature: f64,
    pub(super) slope: f64,
}

pub(super) struct SmoothingSample {
    pub(super) x: f64,
    pub(super) residual: f64,
    pub(super) noise: f64,
    pub(super) probe_noise: f64,
    pub(super) has_spread: bool,
    pub(super) tick: f64,
}

pub(super) fn weights(
    rows: &[Observation],
    probe: &CallSpline,
    price_scale: f64,
    w: f64,
    density_smooth: f64,
    sparse: SparseSmoothing,
) -> (Vec<f64>, Smoothing) {
    let samples = rows
        .iter()
        .map(|o| SmoothingSample {
            x: o.x,
            residual: o.residual(EuropeanCall::from_normalized(
                probe.normalized_call(o.x),
                price_scale,
            )),
            noise: o.noise,
            probe_noise: o.probe_noise(),
            has_spread: o.has_spread(),
            tick: o.tick,
        })
        .collect::<Vec<_>>();
    weights_from_samples(&samples, probe, price_scale, w, density_smooth, sparse)
}

pub(super) fn weights_from_samples(
    rows: &[SmoothingSample],
    probe: &CallSpline,
    price_scale: f64,
    w: f64,
    density_smooth: f64,
    sparse: SparseSmoothing,
) -> (Vec<f64>, Smoothing) {
    if rows.is_empty() {
        let r = 0.0001 + density_smooth;
        return (
            vec![],
            Smoothing {
                curvature: r,
                slope: r,
            },
        );
    }

    let residuals = rows
        .iter()
        .map(|o| (o.residual, o.noise))
        .collect::<Vec<_>>();
    let mut groups = Vec::new();
    let mut start = 0;
    while start < rows.len() {
        let x = rows[start].x;
        let end = start + rows[start..].partition_point(|o| o.x == x);
        groups.push((x, start..end));
        start = end;
    }

    let result = local_weights(&groups, &residuals, |i| rows[i].probe_noise);
    // Only same-direction misses at *distinct* adjacent strikes can
    // support releasing curvature. Opposing parity errors cancel.
    let signed = groups
        .iter()
        .map(|(_, r)| {
            if safe_ratios(&residuals[r.clone()]) {
                let v = strike_mean(r, |i| residuals[i].0 / residuals[i].1);
                return v / v.hypot(1.);
            }
            let (unit, error) = rescale(|i| residuals[i], r.clone());
            let v = strike_mean(r, error);
            if v == 0. { 0. } else { v / v.hypot(unit) }
        })
        .collect::<Vec<_>>();
    let coherent = signed
        .windows(2)
        .map(|p| (p[0] * p[1]).max(0.))
        .sum::<f64>()
        / groups.len() as f64;

    // A run of pricing errors alone says nothing about multimodality.
    // Require independent support from both shoulders of the stiff fit.
    let shoulder = |sign: f64| {
        probe
            .breaks()
            .iter()
            .copied()
            .filter(|x| (0. ..=1.5).contains(&(sign * x.ln() / w)))
            .map(|x| probe.density(x))
            .fold(0., f64::max)
    };
    let dip = w * (shoulder(-1.).min(shoulder(1.)) - probe.density(1.)).max(0.);
    let evidence = 16. * coherent * dip / 0.25;
    // Count each strike once, using the same reliability as its price loss.
    // A rejected leg must not increase smoothing on the remaining quotes.
    let signal = 0.005 * price_scale * w;
    let mut support = 0.;
    let mut liquid = 0.;
    let mut central = 0.;
    let mut anchors = 0.;
    let mut left_anchor = 0.;
    let mut left_moment = 0.;
    let mut gap_exposure = 0_f64;
    let mut probe_miss = 0_f64;
    for (x, range) in &groups {
        let mut trust = 0_f64;
        let mut quality = 0_f64;
        let mut anchor = 0_f64;
        let mut miss_sum = 0_f64;
        let mut resolved_sum = 0_f64;
        for i in range.clone() {
            let o = &rows[i];
            if o.has_spread {
                trust = trust.max(result[i]);
                let precision = result[i] / (1. + (o.noise / signal).powi(2));
                quality = quality.max(precision);
                if matches!(sparse, SparseSmoothing::Standalone) {
                    // The quadratic loss already discounts probe misses.
                    // Count a strike by its post-weight uncertainty, and require
                    // the contract tick itself to resolve the smile signal scale
                    // before collapsing standalone smoothing on sparse books.
                    let effective_noise = o.noise / result[i].sqrt();
                    let retained = 1. - smoothstep(effective_noise / signal, 2.5, 3.);
                    let tick_resolved = 1. - smoothstep(o.tick / signal, 0.5, 0.8);
                    let resolved = retained * tick_resolved;
                    anchor = anchor.max(resolved);
                    // Fixed-scale redescending discrepancy: e / (1 + (e / 2.5)^2)
                    // peaks at moderate probe misses and vanishes as 1/e for large
                    // outliers even when neighbor conflicts inflate local scale.
                    if resolved > 0. {
                        resolved_sum += resolved;
                        if safe_ratios(&[residuals[i]]) {
                            let (miss, noise) = residuals[i];
                            let e = miss / noise;
                            miss_sum += resolved * e / (1. + (e / 2.5).powi(2));
                        }
                    }
                }
            }
        }
        let z = x.ln() / w;
        if anchor > 0. {
            anchors += anchor;
            probe_miss = probe_miss.max(anchor * (miss_sum / resolved_sum).abs());
            // A weak strike only partially replaces the previous anchor.
            // Weight the bounded gap penalty so a distant outlier cannot
            // overwhelm the contribution of two reliable endpoints.
            if left_anchor > 0. {
                let gap = z - left_moment / left_anchor;
                gap_exposure = gap_exposure.max(left_anchor * anchor * smoothstep(gap, 1., 2.));
            }
            left_moment = anchor * z + (1. - anchor) * left_moment;
            left_anchor = anchor + (1. - anchor) * left_anchor;
        }
        let body = (-0.5 * (z / 2.).powi(2)).exp();
        support += trust * body;
        liquid += quality * body;
        central += quality * (-0.5 * z.powi(2)).exp();
    }

    // Estimate strike spacing from the area of the two-width kernel.
    // Resolving a feature one width wide needs two samples per width.
    // Density curvature is the fourth price derivative, so its squared
    // penalty scales with the eighth power of inverse spacing. Wide
    // spreads provide less reason to relax that penalty on sparse books.
    let kernel_area = 2. * (2. * PI).sqrt();
    let resolution = if liquid > 0. {
        let spacing = kernel_area / support;
        1. / (1. + (2. * spacing).powi(8) * (liquid / support))
    } else {
        1.
    };
    let release = 1. + evidence.powi(4);
    let roughness = 0.0001 + density_smooth * (1. + central / 3.) / release;
    let baseline = resolution * roughness;
    // Calendar constraints link prices even between listed strikes.
    let (curvature_exposure, slope_exposure) = match sparse {
        SparseSmoothing::Off => {
            return (
                result,
                Smoothing {
                    curvature: baseline,
                    slope: baseline,
                },
            );
        }
        SparseSmoothing::Standalone => {
            let curvature_signal = smoothstep(probe_miss, 0.1, 0.25);
            let exposure =
                1. - smoothstep(anchors, 2., 3.) * (1. - gap_exposure) * curvature_signal;
            // Release slope smoothing once resolved anchors show consistent probe
            // disagreement (at least the ~0.43 equilibrium pull of two flanking
            // strikes balancing a Huber-saturated center quote).
            let slope = 1. - (1. - exposure) * smoothstep(probe_miss, 0.22, 0.42);
            (exposure, slope)
        }
        SparseSmoothing::Coupled => (1., 1.),
    };
    // Measure coverage in reliable strikes within the same kernel as the spacing estimate.
    // Distant or imprecise quotes contribute little even when the probe lies inside their spreads.
    // The same evidence from both shoulders still releases curvature for a genuine event.
    let shortfall = 1. - smoothstep(liquid, 0., 2. * kernel_area);
    let restored = (1. - resolution) * shortfall * density_smooth / release;
    (
        result,
        Smoothing {
            curvature: baseline + curvature_exposure * restored,
            slope: baseline + slope_exposure * restored,
        },
    )
}

/// A covered bid gives no lower bound on continuation. Keep the original
/// spread for precision and let its midpoint fade independently of the bid.
struct ContinuationEvidence {
    raw_bid: bool,
    bid: Option<RawPrice>,
    ask: Option<RawPrice>,
    spread: Option<RawSpread>,
    midpoint: Option<(RawPrice, f64)>,
    noise: f64,
}

impl ContinuationEvidence {
    fn new(row: &ChainRow, floor: Option<f64>) -> Self {
        let spread = row.raw_spread();
        let half = spread.map_or(0., |s| s.width() / 2.);
        let midpoint = spread.and_then(|s| {
            let mid = s.midpoint();
            let confidence = floor.map_or(1., |f| {
                let signal = (mid.value() - f).max(0.);
                (signal / signal.hypot(row.tick.max(half))).powi(2)
            });
            (confidence.is_finite() && confidence > 0.).then_some((mid, confidence))
        });
        Self {
            raw_bid: row.bid.is_some(),
            bid: row.bid.filter(|b| floor.is_none_or(|f| b.value() > f)),
            ask: row
                .ask
                .map(|a| floor.map_or(a, |f| RawPrice::new(a.value().max(f)))),
            spread,
            midpoint,
            noise: row.tick.hypot(half),
        }
    }
}

// Keep time value separate until inversion: adding intrinsic to a tiny
// OTM put and subtracting it later can leave a false zero.
struct Sample {
    strike: f64,
    quote: Observation,
    time_value: Option<f64>,
    wing_price: Option<f64>,
}

struct ExpirySamples {
    atm: Option<(f64, f64)>,
    time: f64,
    rows: Vec<Sample>,
}

fn half_gap(a: &Observation, b: &Observation) -> f64 {
    let gap = |ask: Option<EuropeanCall>, bid: Option<EuropeanCall>| {
        ask.zip(bid)
            .map_or(0., |(a, b)| (b.value() - a.value()).max(0.))
    };
    gap(a.ask, b.bid).max(gap(b.ask, a.bid)) / 2.
}

fn two_sided(o: &Observation) -> bool {
    o.bid.is_some() && o.ask.is_some()
}

fn pair_gap(group: &[Observation]) -> f64 {
    match group {
        [a, b] if two_sided(a) && two_sided(b) => {
            half_gap(a, b) * a.parity_weight.min(b.parity_weight)
        }
        _ => 0.,
    }
}

// Use the local width before pooling variance across expiries. All price
// differences, including the curvature signal, are in contract units.
fn observation_uncertainty(rows: &[Observation], w: f64, scale: f64) -> (f64, f64) {
    if !ExpirySpline::valid_width(w) || !scale.is_finite() || scale <= 0. {
        return (1., 0.);
    }

    let area = (2. * PI).sqrt();
    let signal = 0.5 * 0.1_f64.powi(2) * scale * w / area;
    if !signal.is_finite() || signal <= 0. {
        return (1., 0.);
    }

    let mut mass = 0.;
    let mut coverage = 0.;
    let mut excess = 0.;
    let mut support = 0.;
    let mut pairs = 0.;
    let groups = rows
        .chunk_by(|a, b| a.x == b.x)
        .filter(|g| g.iter().any(two_sided))
        .map(|group| {
            let z = group[0].x.ln() / w;
            let k = (-0.5 * z * z).exp();
            mass += k;
            coverage += (-0.5 * (z / 3.).powi(2)).exp();
            let gap = pair_gap(group);
            // Require conflicts to exceed the precision already allowed
            // for these legs. Bound the influence of any single stale pair.
            if gap > 0. {
                let noise = group.iter().map(|o| o.noise).fold(0., f64::max);
                let tick = group.iter().map(|o| o.tick).fold(0., f64::max);
                pairs += (gap / gap.hypot(tick)).powi(2);
                support += k * (gap / gap.hypot(noise)).powi(2);
                excess += k * gap.min(4. * signal);
            }
            (group, z, k, gap)
        })
        .collect::<Vec<_>>();
    // Fade the *increment* after scoring, so a coverage change cannot
    // be amplified by the steep activation of the curvature penalty.
    let fade = 1. - smoothstep(coverage / (3. * area), 2.5, 3.25);
    if fade == 0. || mass == 0. || groups.len() < 2 {
        return (1., 0.);
    }

    let mass = mass.max(1.);
    // A couple of isolated dislocations do not establish slice noise.
    let trust = smoothstep(support / mass, 1. / 16., 3. / 16.) * smoothstep(pairs, 2., 3.);
    let floor = excess / mass;
    let mut score = 0.;
    for (j, &(group, z, k, gap)) in groups.iter().enumerate() {
        // Half the geometric neighbor spacing, floored at 0.1 widths.
        // `groups.len() >= 2` is guaranteed above.
        let left = if j > 0 {
            z - groups[j - 1].1
        } else {
            groups[1].1 - z
        };
        let right = groups.get(j + 1).map_or(left, |g| g.1 - z);
        let s = signal * (left * right / 0.04).max(1.);
        if !s.is_finite() {
            continue;
        }
        // A single leg could carry the entire disjoint interval.
        // The clipped mean also accounts for hidden disagreement where
        // a wide opposite leg masks the gap.
        let asynchronous = 2. * trust * gap.max(floor);
        let risk = group
            .iter()
            .filter_map(|o| {
                let spread = (o.ask?.value() - o.bid?.value() - o.tick).max(0.) / 2.;
                let u = spread.hypot(asynchronous);
                Some((u / u.hypot(s)).powi(2) * (s / s.hypot(2. * o.tick)).powi(2))
            })
            .fold(1., f64::min);
        score += k * risk;
    }

    (
        1. + 4. * fade * smoothstep(score / mass, 0.25, 1. / 3.),
        fade * trust,
    )
}

fn atm_width(samples: &[Sample]) -> Option<(f64, f64)> {
    let mut near = samples
        .iter()
        .filter_map(|s| {
            Some((
                s.quote.x,
                s.time_value?,
                s.quote.midpoint.map_or(0., |(_, w)| w),
                s.quote.has_smile_spread(),
            ))
        })
        .collect::<Vec<_>>();
    near.sort_unstable_by(|a, b| {
        a.0.ln()
            .abs()
            .total_cmp(&b.0.ln().abs())
            .then_with(|| a.0.total_cmp(&b.0))
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.2.total_cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    // Select eight distinct strikes before testing confidence. When a bid
    // crosses exercise, its midpoint cannot bring a new strike into the
    // sample. Search farther only if this whole neighborhood has no price.
    let mut strikes = near.chunk_by(|a, b| a.0 == b.0);
    let usable = |&(x, tv, weight, smile): &(f64, f64, f64, bool)| {
        let w = implied_s_from_time_value(x, tv);
        (weight > 0. && w.is_finite() && w > 0.).then_some((w, weight, smile))
    };
    let mut points = strikes
        .by_ref()
        .take(8)
        .flatten()
        .filter_map(usable)
        .collect::<Vec<_>>();
    if points.is_empty() {
        points = strikes
            .map(|strike| strike.iter().filter_map(usable).collect::<Vec<_>>())
            .find(|s| !s.is_empty())?;
    }

    // A single median order statistic can jump when the closest strikes
    // change. Average the central half for both unit and fractional weights.
    let all = central_half(points.iter().map(|&(w, weight, _)| (w, weight)).collect())?;
    // Within the ATM neighborhood, prefer quotes whose bid proves positive time
    // value over wide ITM spreads straddling intrinsic, without letting a
    // distant wing quote inflate the neighborhood width.
    let smile_points: Vec<(f64, f64)> = points
        .into_iter()
        .filter(|&(_, _, smile)| smile)
        .map(|(w, weight, _)| (w, weight))
        .collect();
    if let Some(smile) = central_half(smile_points) {
        if smile.0 < all.0 {
            return Some(smile);
        }
    }

    Some(all)
}

// Pool decreasing total variances independently for each delivery.
// Interpolate missing maturities in variance and extend the closest
// observed annualized volatility outside the observed range.
fn delivery_widths(
    chain: &PreparedChain<'_>,
    local: &DeliverySlice<'_, ExpirySamples>,
) -> Result<Vec<f64>> {
    let mut widths = vec![0.; local.len()];
    let mut pools: Vec<(usize, f64, f64)> = Vec::new();
    let mut observed = Vec::new();
    for (j, (_, samples)) in local.iter().enumerate() {
        let Some((w, weight)) = samples.atm else {
            continue;
        };
        observed.push(j);
        pools.push((1, weight * w * w, weight));
        while pools.len() > 1 {
            let n = pools.len();
            let (a, av, aw) = pools[n - 2];
            let (b, bv, bw) = pools[n - 1];
            if av / aw <= bv / bw {
                break;
            }
            pools.truncate(n - 2);
            pools.push((a + b, av + bv, aw + bw));
        }
    }

    if observed.is_empty() {
        bail!(
            UnfoldError::insufficient_quotes(format!(
                "no usable midpoint for {}",
                local.group.display_name()
            ))
            .with_expiry_indices(local.group.input_indices(chain))
        );
    }

    let mut known = observed.iter();
    for (n, variance, weight) in pools {
        for &j in known.by_ref().take(n) {
            widths[j] = (variance / weight).sqrt();
        }
    }

    let time = |i| local.get(i).1.time;
    for (j, (_, samples)) in local.iter().enumerate() {
        let t = samples.time;
        let (left, right) = observed.split_at(observed.partition_point(|&k| k < j));
        widths[j] = match (left.last(), right.first()) {
            (_, Some(&b)) if b == j => widths[j],
            (Some(&a), Some(&b)) => {
                let u = (t - time(a)) / (time(b) - time(a));
                ((1. - u) * widths[a].powi(2) + u * widths[b].powi(2)).sqrt()
            }
            (Some(&i), None) | (None, Some(&i)) => widths[i] * (t / time(i)).sqrt(),
            (None, None) => unreachable!("at least one observed maturity"),
        };
    }

    Ok(widths)
}

// Only on overflow, divide the entire neighborhood by the same power
// of two. Divide mantissas separately so even subnormal ticks are safe.
fn rescale(
    errors: impl Fn(usize) -> (f64, f64) + Copy,
    indices: impl Iterator<Item = usize>,
) -> (f64, impl Fn(usize) -> f64) {
    let parts = move |i: usize| {
        let (miss, noise) = errors(i);
        let (m, a) = libm::frexp(miss);
        let (n, b) = libm::frexp(noise);
        (m / n, a - b)
    };
    let peak = indices
        .map(parts)
        .filter(|p| p.0 != 0.)
        .map(|p| p.1)
        .fold(0, i32::max);
    (libm::scalbn(1., -peak), move |i| {
        let (m, e) = parts(i);
        libm::scalbn(m, e - peak)
    })
}

fn strike_mean(r: &Range<usize>, error: impl Fn(usize) -> f64) -> f64 {
    r.clone().map(error).sum::<f64>() / r.len() as f64
}

// Leave room for two legs per strike, up to eight neighbors including ties, and the scale factor.
fn safe_ratios(errors: &[(f64, f64)]) -> bool {
    errors
        .iter()
        .all(|&(m, n)| m.abs() <= (f64::MAX / 16.) * n.min(1.))
}

fn reliability(error: f64, scale: f64) -> f64 {
    if error.abs() / f64::MAX.sqrt() >= scale {
        (scale / error).powi(2)
    } else {
        1. / (1. + (error / scale).powi(2))
    }
}

#[cfg(test)]
mod tests;
