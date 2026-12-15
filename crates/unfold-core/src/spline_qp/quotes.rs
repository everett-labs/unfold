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

//! Resolve quote selection, early exercise and price units before fitting.
//! A single ordered set of observations drives both stages of the solve.

use exn::bail;

use super::Curve;
use super::SplineConfig;
use super::qp::Qp;
use super::qp::Row;
use crate::black::implied_s_from_time_value;
use crate::black::normalized_vega_sigma;
use crate::carry::CarryCurve;
use crate::chain::OptionKind;
use crate::chain::PreparedChain;
use crate::engine::ResolvedQuoteSelection;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::prices::ExercisePremiums;
use crate::prices::RawPrice;

pub(super) struct Observation {
    pub x: f64,
    pub tick: f64,
    pub otm_put: Option<f64>,
    pub bid: Option<f64>,
    pub ask: Option<f64>,
    pub noise: f64,
    conflict: f64,
    pub midpoint: Option<(f64, f64)>,
}

// Keep time value separate until inversion: adding intrinsic to a tiny
// OTM put and subtracting it later can leave a false zero.
struct Sample {
    quote: Observation,
    time_value: Option<f64>,
}

pub(super) fn observations(
    chain: &PreparedChain<'_>,
    carry: &CarryCurve,
    premiums: ExercisePremiums<'_>,
    selection: ResolvedQuoteSelection,
    cfg: &SplineConfig,
) -> Result<(Vec<Vec<Observation>>, Vec<f64>)> {
    let upfront_american = chain.spec.is_american() && !chain.spec.is_futures_style_margin();
    let stripped = chain.spec.is_american() && premiums.is_stripped();
    let samples = chain
        .expiry_rows()
        .enumerate()
        .map(|(j, range)| {
            let scale = carry.premium_scale(j);
            let spot = if chain.spec.is_futures() {
                carry.f[j]
            } else {
                carry.s0
            };
            let mut samples = range
                .filter_map(|i| {
                    let row = &chain.rows[i];
                    let x = row.strike / carry.f[j];
                    if !selection.includes(row.kind, x) {
                        return None;
                    }
                    // Stripping a premium cannot recover continuation from
                    // an exercise-dominated price. Daily margin has no discount.
                    if upfront_american && row.kind.is_itm_beyond(x, 0.03) {
                        return None;
                    }
                    let floor = stripped.then(|| row.kind.intrinsic(spot, row.strike));
                    let spread = row.raw_spread();
                    let half = spread.map_or(0., |s| s.width() / 2.);
                    let premium = premiums.at(i);
                    let target = |price: RawPrice| {
                        price
                            .strip_exercise(premium)
                            .to_normalized_call(row.kind, scale, x)
                            .value()
                            * scale
                    };
                    let bid = row
                        .bid
                        .filter(|b| floor.is_none_or(|f| b.value() > f))
                        .map(target);
                    let ask = row
                        .ask
                        .map(|a| target(floor.map_or(a, |f| RawPrice::new(a.value().max(f)))));
                    if bid.is_none() && ask.is_none() {
                        return None;
                    }
                    let mid = spread.map(|s| s.midpoint());
                    let midpoint = mid.and_then(|m| {
                        let confidence = floor.map_or(1., |f| {
                            let signal = (m.value() - f).max(0.);
                            (signal / signal.hypot(row.tick.max(half))).powi(2)
                        });
                        (confidence > 0.).then_some((target(m), confidence))
                    });
                    let time_value = mid.map(|m| {
                        m.strip_exercise(premium).value() / scale - row.kind.intrinsic(1., x)
                    });
                    Some(Sample {
                        quote: Observation {
                            x,
                            tick: row.tick,
                            // Keep the put itself. Recovering a deep put from the
                            // normalized call can erase its entire premium.
                            otm_put: mid
                                .filter(|_| row.kind == OptionKind::Put && x < 1. && bid.is_some())
                                .map(|m| m.value()),
                            bid,
                            ask,
                            midpoint,
                            noise: row.tick.hypot(half),
                            conflict: 0.,
                        },
                        time_value,
                    })
                })
                .collect::<Vec<_>>();
            samples.sort_unstable_by(|a, b| {
                let (a, b) = (&a.quote, &b.quote);
                a.x.total_cmp(&b.x)
                    .then_with(|| {
                        a.bid
                            .partial_cmp(&b.bid)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .then_with(|| {
                        a.ask
                            .partial_cmp(&b.ask)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .then_with(|| a.noise.total_cmp(&b.noise))
                    .then_with(|| {
                        a.midpoint
                            .partial_cmp(&b.midpoint)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
            });
            samples
        })
        .collect::<Vec<_>>();
    let widths = widths(chain, carry, &samples)?;
    let rows = samples
        .into_iter()
        .enumerate()
        .map(|(j, samples)| {
            let mut rows = samples
                .into_iter()
                .map(|s| {
                    let mut q = s.quote;
                    let vega = carry.premium_scale(j)
                        * normalized_vega_sigma(q.x, widths[j].powi(2), carry.times[j]);
                    q.noise = q.noise.hypot((cfg.noise_floor_vp / 100.) * vega);
                    q
                })
                .collect::<Vec<_>>();
            if stripped {
                // Disjoint put and call intervals have no common European
                // price. At least one leg must miss by half their gap.
                // Account for this uncertainty only in the probe and its
                // neighborhood evidence. Retain each quote's own precision
                // when scoring the individual miss and fitting its price.
                for pair in rows.chunk_by_mut(|a, b| a.x == b.x) {
                    let [a, b] = pair else {
                        continue;
                    };
                    let gap = |ask: Option<f64>, bid: Option<f64>| {
                        ask.zip(bid).map_or(0., |(a, b)| (b - a).max(0.))
                    };
                    let half_gap = gap(a.ask, b.bid).max(gap(b.ask, a.bid)) / 2.;
                    a.conflict = half_gap;
                    b.conflict = half_gap;
                }
            }
            rows
        })
        .collect();
    Ok((rows, widths))
}

fn atm_width(samples: &[Sample]) -> Option<(f64, f64)> {
    let mut near = samples
        .iter()
        .filter_map(|s| {
            Some((
                s.quote.x,
                s.time_value?,
                s.quote.midpoint.map_or(0., |(_, w)| w),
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
    });
    // Select eight distinct strikes before testing confidence. When a bid
    // crosses exercise, its midpoint cannot bring a new strike into the
    // sample. Search farther only if this whole neighborhood has no price.
    let mut strikes = near.chunk_by(|a, b| a.0 == b.0);
    let usable = |&(x, tv, weight): &(f64, f64, f64)| {
        let w = implied_s_from_time_value(x, tv);
        (weight > 0. && w.is_finite() && w > 0.).then_some((w, weight))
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
    points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let total = points.iter().map(|p| p.1).sum::<f64>();
    if total <= 0. {
        return None;
    }
    let mut sum = 0.;
    let mut value = 0.;
    for (w, weight) in points {
        let next = sum + weight;
        let overlap = next.min(0.75 * total) - sum.max(0.25 * total);
        if overlap > 0. {
            value += w * overlap;
        }
        sum = next;
    }
    Some((value / (0.5 * total), total))
}

// Pool decreasing total variances independently for each delivery.
// Interpolate missing maturities in variance and extend the closest
// observed annualized volatility outside the observed range.
fn widths(
    chain: &PreparedChain<'_>,
    carry: &CarryCurve,
    samples: &[Vec<Sample>],
) -> Result<Vec<f64>> {
    let mut widths = vec![0.; carry.times.len()];
    for delivery in chain.calendar.groups() {
        let group = delivery.expiries();
        let mut pools: Vec<(usize, f64, f64)> = Vec::new();
        let mut observed = Vec::new();
        for &j in group {
            let Some((w, weight)) = atm_width(&samples[j]) else {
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
            bail!(UnfoldError::insufficient_quotes(format!(
                "no usable midpoint for {}",
                delivery.display_name()
            )));
        }
        let mut known = observed.iter();
        for (n, variance, weight) in pools {
            for &j in known.by_ref().take(n) {
                widths[j] = (variance / weight).sqrt();
            }
        }
        for &j in group {
            let (left, right) = observed.split_at(observed.partition_point(|&k| k < j));
            let t = carry.times[j];
            widths[j] = match (left.last(), right.first()) {
                (_, Some(&b)) if b == j => widths[j],
                (Some(&a), Some(&b)) => {
                    let u = (t - carry.times[a]) / (carry.times[b] - carry.times[a]);
                    ((1. - u) * widths[a].powi(2) + u * widths[b].powi(2)).sqrt()
                }
                (Some(&i), None) | (None, Some(&i)) => widths[i] * (t / carry.times[i]).sqrt(),
                (None, None) => unreachable!("at least one observed maturity"),
            };
        }
    }
    if widths
        .iter()
        .any(|&w| !(w > 0. && (4. * w).exp().is_finite()))
    {
        bail!(UnfoldError::invalid_input("invalid spline width"));
    }
    Ok(widths)
}

impl Observation {
    pub fn probe_noise(&self) -> f64 {
        self.noise.hypot(self.conflict)
    }

    fn residual(&self, call: f64) -> f64 {
        self.ask.map_or(0., |a| (call - a).max(0.)) - self.bid.map_or(0., |b| (b - call).max(0.))
    }
    pub(super) fn loss(
        &self,
        qp: &mut Qp,
        pending: &mut Vec<PendingLoss>,
        model: Row,
        probe: f64,
        weight: f64,
    ) {
        let error = |target: f64| (model.clone() - Row::constant(target)) * (1. / self.noise);
        // As a midpoint loses information, transfer that share of its
        // loss to the remaining executable bounds. In particular the
        // ask's weight is independent of whether the bid crosses exercise.
        let confidence = self.midpoint.map_or(0., |(_, w)| w);
        if let Some((mid, strength)) = self.midpoint {
            let row = error(mid);
            let weight = weight * strength;
            qp.penalty(row.clone(), weight / 2.);
            if (probe - mid).abs() <= self.noise {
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
            if (probe - limit) * sign <= 0. {
                pending.push(PendingLoss::Inactive { row, weight });
            } else {
                qp.hinge(row, weight);
            }
        }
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

impl PendingLoss {
    pub(super) fn expand(self, qp: &mut Qp) {
        match self {
            Self::Quadratic { row, weight } => qp.expand(&row, weight),
            Self::Inactive { row, weight } => qp.hinge(row, weight),
        }
    }
}

pub(super) fn expand_outside(qp: &mut Qp, pending: &mut Vec<PendingLoss>, x: &[f64]) -> usize {
    let before = pending.len();
    pending.retain(|q| {
        match q {
            PendingLoss::Quadratic { row, weight } if row.eval(x).abs() > 1. => {
                qp.expand(row, *weight)
            }
            PendingLoss::Inactive { row, weight } if row.eval(x) > 0. => {
                qp.hinge(row.clone(), *weight)
            }
            _ => return true,
        }
        false
    });
    before - pending.len()
}

pub(super) fn weights(
    rows: &[Observation],
    probe: &Curve,
    price_scale: f64,
    w: f64,
    density_smooth: f64,
) -> (Vec<f64>, f64) {
    if rows.is_empty() {
        return (vec![], 0.0001 + density_smooth);
    }
    let residuals = rows
        .iter()
        .map(|o| o.residual(price_scale * probe.call(o.x)) / o.noise)
        .collect::<Vec<_>>();
    let mut groups = Vec::new();
    let mut start = 0;
    while start < rows.len() {
        let x = rows[start].x;
        let end = start + rows[start..].partition_point(|o| o.x == x);
        let magnitude = residuals[start..end]
            .iter()
            .zip(&rows[start..end])
            .map(|(e, o)| e.abs() * (o.noise / o.probe_noise()))
            .sum::<f64>()
            / (end - start) as f64;
        groups.push((x, start..end, magnitude));
        start = end;
    }
    let mut result = Vec::with_capacity(rows.len());

    for (i, (x, range, _)) in groups.iter().enumerate() {
        let lo = i.saturating_sub(4);
        let hi = (i + 5).min(groups.len());
        let mut nearby = groups[lo..hi]
            .iter()
            .filter(|(k, _, _)| k != x)
            .collect::<Vec<_>>();
        nearby.sort_unstable_by(|a, b| (a.0 - x).abs().total_cmp(&(b.0 - x).abs()));
        nearby.truncate(4);
        let mean = nearby.iter().map(|p| p.2).sum::<f64>() / nearby.len().max(1) as f64;

        let scale = 2.5_f64.hypot(1.5 * mean);
        result.extend(
            residuals[range.clone()]
                .iter()
                .map(|e| 1. / (1. + (e / scale).powi(2))),
        );
    }
    // Only same-direction misses at *distinct* adjacent strikes can
    // support releasing curvature. Opposing parity errors cancel.
    let signed = groups
        .iter()
        .map(|(_, r, _)| {
            let v = residuals[r.clone()].iter().sum::<f64>() / r.len() as f64;
            v / v.hypot(1.)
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
    for (x, range, _) in &groups {
        let mut trust = 0_f64;
        let mut quality = 0_f64;
        for i in range.clone() {
            let o = &rows[i];
            if o.bid.is_some() && o.ask.is_some() {
                trust = trust.max(result[i]);
                quality = quality.max(result[i] / (1. + (o.noise / signal).powi(2)));
            }
        }
        let z = x.ln() / w;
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
    let resolution = if liquid > 0. {
        let spacing = 2. * (2. * std::f64::consts::PI).sqrt() / support;
        1. / (1. + (2. * spacing).powi(8) * (liquid / support))
    } else {
        1.
    };
    let roughness = 0.0001 + density_smooth * (1. + central / 3.) / (1. + evidence.powi(4));
    (result, resolution * roughness)
}
