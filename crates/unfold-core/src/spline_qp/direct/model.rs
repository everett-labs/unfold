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

use super::*;

pub(super) struct QuoteModel {
    pub(super) bridge: Option<(f64, f64)>,
    pub(super) censored: bool,
    pub(super) center: f64,
    pub(super) inset: f64,
    pub(super) i: usize,
    pub(super) value: f64,
    pub(super) slope: f64,
    pub(super) df: f64,
    pub(super) dd: f64,
    pub(super) carry: Row,
    pub(super) noise: f64,
    pub(super) weight: f64,
}

pub(super) fn residual(row: &crate::chain::Row, v: f64) -> f64 {
    row.bid.map_or(0., |b| (b.value() - v).max(0.))
        - row.ask.map_or(0., |a| (v - a.value()).max(0.))
}

// Use midpoint information on tight books and transfer influence
// to executable bounds as the quoted interval becomes imprecise.
fn midpoint_weight(row: &crate::chain::Row, confirmed: bool) -> f64 {
    row.raw_spread().map_or(0., |q| {
        let width = q.width() / row.tick;
        let narrow = (12. / width).min(1.).powi(2);
        // A near-zero premium can have several ticks of spread and
        // little midpoint information. Never rescale the executable error.
        let rel = q.width() / q.midpoint().value().max(row.tick);
        let floor = if confirmed { 0.9 } else { 0.4 };
        (floor + (1. - floor) * narrow)
            * (0.25
                + 0.75 / (1. + (rel / (0.5 + (q.width() / (row.strike * 0.001)).powi(2))).powi(4)))
    })
}
pub(super) fn merit(row: &crate::chain::Row, v: f64, noise: f64, w: f64, inset: f64) -> f64 {
    (1. - w)
        * huber(
            (row.bid.map_or(0., |b| (b.value() + inset - v).max(0.))
                + row.ask.map_or(0., |a| (v + inset - a.value()).max(0.)))
                / noise,
        )
        + row
            .raw_spread()
            .map_or(0., |q| w * huber((v - q.midpoint().value()) / noise))
}

// The paired Jacobian is a difference of the same two price rows.
// Keep the exercise contribution even if one right is at its floor.
pub(super) struct Pair {
    pub(super) u: usize,
    pub(super) mid: f64,
    pub(super) half: f64,
    pub(super) noise: f64,
    pub(super) weight: f64,
}
impl Pair {
    // The two hinges have disjoint support. A weak centering term
    // resolves ties in the interior of an executable interval.
    pub(super) const CENTER: f64 = 0.002;
    pub(super) fn loss(&self, diff: f64) -> f64 {
        let offset = diff - self.mid;
        self.weight
            * (huber((offset.abs() - self.half).max(0.) / self.noise)
                + Self::CENTER * huber(offset / self.noise))
    }
    pub(super) fn bounds(&self) -> [(f64, f64); 2] {
        [(self.mid - self.half, -1.), (self.mid + self.half, 1.)]
    }
}

pub(super) fn paired<'a>(
    chain: &'a PreparedChain<'_>,
    q: &'a [QuoteModel],
) -> impl Iterator<Item = Pair> + 'a {
    q.windows(2).enumerate().filter_map(move |(u, w)| {
        let a = &chain.rows[w[0].i];
        let b = &chain.rows[w[1].i];
        if a.opposite != Some(w[1].i) {
            return None;
        }
        let lower = a.bid?.value() - b.ask?.value();
        let upper = a.ask?.value() - b.bid?.value();
        if lower > upper {
            return None;
        }
        let mid = lower.midpoint(upper);
        let noise = w[0].noise.hypot(w[1].noise);
        // Give tightly resolved intervals extra influence, always
        // limited by the less reliable leg.
        Some(Pair {
            u,
            mid,
            half: (upper - lower) * 0.5,
            noise,
            weight: (0.1 + 0.4 * (2. * (a.tick + b.tick) / (upper - lower)).min(1.).powi(6))
                * w[0].weight.min(w[1].weight),
        })
    })
}

// Eliminate a free smile move at each strike by projecting the two
// listed Jacobians perpendicular to their common European response.
// The remaining normal matrix acts on forward and discount only.
#[derive(Default, Clone, Copy)]
struct Normal {
    ff: f64,
    fd: f64,
    dd: f64,
}
fn projected(q: &[QuoteModel], p: &Pair) -> (f64, f64) {
    let (a, b) = (&q[p.u], &q[p.u + 1]);
    let noise = (b.slope * a.noise)
        .hypot(a.slope * b.noise)
        .max(p.half * (a.slope + b.slope) * 0.5)
        .max(1e-12);
    let w = a.weight.min(b.weight).clamp(0., 1.).sqrt() / noise;
    (
        (a.df * b.slope - b.df * a.slope) * w,
        (a.dd * b.slope - b.dd * a.slope) * w,
    )
}
fn normal(chain: &PreparedChain<'_>, q: &[QuoteModel]) -> Normal {
    let mut n = Normal::default();
    for p in paired(chain, q) {
        let (x, y) = projected(q, &p);
        n.ff += x * x;
        n.fd += x * y;
        n.dd += y * y;
    }
    n
}

// Group deletion in the reduced local least-squares system. The
// leverage h/(1-h) multiplies the squared standardized residual in
// leave-one-out prediction. A local contrast is required too, so an
// isolated but internally consistent wing keeps its information.
fn limit_influence(chain: &PreparedChain<'_>, j: usize, q: &mut [QuoteModel], contrast: &[f64]) {
    let n = normal(chain, q);
    let det = n.ff * n.dd - n.fd * n.fd;
    if det <= 1e-12 * n.ff * n.dd {
        return;
    }
    for pair in paired(chain, q).collect::<Vec<_>>() {
        let u = pair.u;
        let score = contrast[q[u].i - chain.expiries[j].rows.start];
        if score <= 1. {
            continue;
        }
        let (x, y) = projected(q, &pair);
        let h = ((n.dd * x * x - 2. * n.fd * x * y + n.ff * y * y) / det).clamp(0., 1. - 1e-8);
        let miss =
            ((q[u].value - q[u + 1].value - pair.mid).abs() - pair.half).max(0.) / pair.noise;
        let influence = h / (1. - h) * miss.min(score).powi(2);
        let w = 1. / (1. + influence / 4.);
        for m in &mut q[u..=u + 1] {
            m.weight *= w;
        }
    }
}

impl Step<'_> {
    // All strikes use one grid, including its local schedule sensitivities.
    pub(super) fn models(&self, j: usize) -> Result<Vec<QuoteModel>> {
        let chain = self.chain;
        let at = self.current.carry();
        let steps = self.current.default_min_tree_steps;
        let tick = local_tick(chain, j);
        let f = at.f[j];
        let t = at.times[j];
        let market = TreeMarket::new(at, self.current);
        let tangent = market.tangent_for_expiry(j, steps);
        let vars = &self.vars;
        let curve = self.current.curve(j);
        let pricer = self.current.expiry(j).unwrap().pricer();
        let mut result = Vec::new();
        for i in chain.expiries[j].rows.clone() {
            let r = &chain.rows[i];
            let k = r.strike;
            let x = k / f;

            let sigma = self.current.exercise_iv(j, k);
            let eu = pricer.european_price(r.kind, k)?;
            let price = tangent.price(r.kind, k, sigma, eu);
            let g = price.gradient;
            let value = price.price;
            let bound = price.floor_active;
            let vega = normalized_vega_sigma(x, sigma * sigma * t, t) * at.a[j];
            let ratio = if vega > 1e-10 * f {
                g.volatility / vega
            } else {
                0.
            };
            let slope = if bound {
                0.
            } else {
                (1. + ratio).clamp(0., 2.)
            };
            let put = if r.kind == OptionKind::Put { 1. } else { 0. };
            let delta = at.d[j] * (curve.call(x) - x * curve.slope(x) - put);
            let v = (sigma * t.sqrt()).max(1e-12);
            let black_delta = at.d[j] * (crate::black::norm_cdf(-x.ln() / v + v / 2.) - put);
            let df = if bound {
                g.forward
            } else {
                delta + g.forward + ratio * (delta - black_delta)
            };
            let dd = if bound {
                g.discount
            } else {
                eu / at.d[j] + g.discount
            };
            let carry = vars.forward[j].clone() * df
                + vars.discount[j].clone() * dd
                + vars.spot.clone() * g.spot
                + vars.payment[j].clone() * g.payment_pv;
            let half = r.raw_spread().map_or(0., |s| s.width() / 2.);
            let noise = r
                .tick
                .hypot(half)
                .hypot(self.cfg.spline.noise_floor_vp * 0.01 * vega);
            result.push(QuoteModel {
                bridge: None,
                censored: false,
                inset: 0.,
                center: midpoint_weight(
                    r,
                    !self.plateau
                        || r.opposite
                            .is_some_and(|i| chain.rows[i].raw_spread().is_some()),
                ),
                i,
                value,
                slope,
                df,
                dd,
                carry,
                noise,
                weight: 1.,
            });
        }
        result.sort_by(|a, b| {
            let (a, b) = (&chain.rows[a.i], &chain.rows[b.i]);
            a.strike
                .total_cmp(&b.strike)
                .then((a.kind == OptionKind::Put).cmp(&(b.kind == OptionKind::Put)))
        });
        for kind in [OptionKind::Call, OptionKind::Put] {
            let errors = result
                .iter()
                .enumerate()
                .filter(|(_, m)| chain.rows[m.i].kind == kind)
                .map(|(u, m)| (u, residual(&chain.rows[m.i], m.value) / m.noise))
                .collect::<Vec<_>>();
            for (l, &(u, e)) in errors.iter().enumerate() {
                let mut near = errors[l.saturating_sub(3)..(l + 4).min(errors.len())]
                    .iter()
                    .filter(|(v, _)| *v != u)
                    .map(|(_, x)| x.abs())
                    .collect::<Vec<_>>();
                if near.len() >= 2 {
                    let scale = 2.5_f64.hypot(1.5 * median(&mut near));
                    result[u].weight = 1. / (1. + (e / scale).powi(2));
                }
            }
        }
        // Compare paired price differences with the adjacent strikes.
        // A rich call and a cheap put imply the same deviation. Assign
        // influence using the two individual tree misses, in contract units.
        let pairs = result
            .windows(2)
            .enumerate()
            .filter_map(|(u, w)| {
                let a = &chain.rows[w[0].i];
                let b = &chain.rows[w[1].i];
                if a.strike != b.strike {
                    return None;
                }
                let d = a.raw_spread()?.midpoint().value() - b.raw_spread()?.midpoint().value();
                Some((u, a.strike, a.strike + d))
            })
            .collect::<Vec<_>>();
        if pairs.len() >= 5 {
            for (l, &(u, k, p)) in pairs.iter().enumerate() {
                let near = &pairs[l.saturating_sub(4)..(l + 5).min(pairs.len())];
                let mut offsets = near
                    .iter()
                    .filter(|q| q.0 != u)
                    .map(|q| q.2)
                    .collect::<Vec<_>>();
                let centre = median(&mut offsets);
                let mad = median(
                    &mut offsets
                        .iter()
                        .map(|v| (v - centre).abs())
                        .collect::<Vec<_>>(),
                );
                let scale = mad.hypot(2. * tick).hypot(0.0003 * k);
                let gap = (p - centre).abs();
                if gap > 3. * scale {
                    for m in &mut result[u..=u + 1] {
                        let miss = residual(&chain.rows[m.i], m.value).abs().min(gap);
                        m.weight /= 1. + (miss / (3. * scale)).powi(4);
                    }
                }
            }
        }
        // Suppress paired discrepancies even when both rights have
        // already influenced the pilot, using pre-fit raw evidence.
        let errors = result
            .iter()
            .map(|m| residual(&chain.rows[m.i], m.value).abs() / m.noise)
            .collect::<Vec<_>>();
        for (ix, m) in result.iter_mut().enumerate() {
            let r = &chain.rows[m.i];
            // Prefer the selected right where continuation is small.
            if !self.current.resolved_quote_selection()[j].includes(r.kind, r.strike / f)
                && r.opposite
                    .is_some_and(|i| chain.rows[i].raw_spread().is_some())
            {
                let depth = r.kind.intrinsic(f, r.strike);
                let leverage = depth / (m.value - depth).abs().max(m.noise);
                m.weight /= 1. + (leverage / 10.).powi(2);
            }
            // A liquid selected right should dominate an uncertain
            // conversion from its opposite when the spreads diverge.
            if let Some(o) = r.opposite.map(|i| &chain.rows[i]) {
                if !self.current.resolved_quote_selection()[j].includes(o.kind, o.strike / f) {
                    if let (Some(a), Some(b)) = (r.raw_spread(), o.raw_spread()) {
                        let gap =
                            (b.width() - a.width()).max(0.) / (a.width() + b.width() + r.tick);
                        m.weight += m.weight * 3. * gap.powi(2) * (r.tick / m.noise).powi(2);
                    }
                }
            }
            let score = self.contrast[j][m.i - chain.expiries[j].rows.start];
            // Preserve the unaffected leg when an anomalous pair has
            // one well-supported price and one extreme tree residual.
            let opposite = if r.kind == OptionKind::Call {
                ix + 1
            } else {
                ix.saturating_sub(1)
            };
            let fraction =
                if score > 3. && r.opposite.is_some() && r.kind.intrinsic(f, r.strike) < 0.05 * f {
                    let other = errors[opposite];
                    (1. + errors[ix]) / (1. + errors[ix] + other)
                } else {
                    1.
                };
            if score > 3. && fraction < 0.25 {
                m.weight = 1.;
            } else {
                m.weight /= 1. + (score * fraction).powi(4);
            }
        }
        // When both rights are selected, conflicting wide midpoints can
        // displace the entire inferred underlying. Reserve a small buffer
        // inside the market for rounding. Once a half-spread exceeds a
        // tick, shift influence from the midpoint to the buffered edges.
        // Bound the leverage and fade the increment for suspect strikes.
        if unanchored_term(chain, j)
            && self.current.resolved_quote_selection()[j] == ResolvedQuoteSelection::All
        {
            let unresolved = if self
                .base
                .dividend_pv_steps()
                .is_some_and(|v| v.iter().any(|&x| x > 0.))
            {
                2.
            } else {
                (2. - 2. * (0..at.f.len()).map(|i| precision(chain, i)).sum::<f64>()).clamp(0., 1.)
            };
            for m in &mut result {
                let r = &chain.rows[m.i];
                let Some(spread) = r.raw_spread() else {
                    continue;
                };
                // Quantization matters for low premium wings. Count one
                // tick of noise per uncertain leg of the prepaid crossing.
                let level = spread.midpoint().value() / r.tick;
                m.weight *=
                    level.powi(2) / (level.powi(2) + pilot_support(r.tick, self.base) * unresolved);
                let confidence = m.weight.min(1.);
                let width = spread.width();
                let excess = (width / (2. * r.tick) - 1.).clamp(0., 16.);
                let gain = 1. + 6. * excess * confidence.powi(2);
                m.inset = (width * 0.08).max(r.tick.min(width * 0.22));
                m.center /= gain * gain;
                m.weight *= gain;
            }
        }
        // Integrate evidence from a subdivided one-sided vertical in
        // strike space. The spacing of the paired book sets the unit.
        let live = chain.pairs[j]
            .iter()
            .filter(|p| {
                chain.rows[p.call].raw_spread().is_some()
                    && chain.rows[p.put].raw_spread().is_some()
            })
            .map(|p| p.strike)
            .collect::<Vec<_>>();
        if live.len() >= 3 {
            let unit = median(&mut live.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>());
            for kind in [OptionKind::Call, OptionKind::Put] {
                let mut last = None;
                for m in result.iter_mut().filter(|m| {
                    chain.rows[m.i].kind == kind && chain.rows[m.i].raw_spread().is_some()
                }) {
                    let r = &chain.rows[m.i];
                    if let Some(k) = last {
                        if r.opposite
                            .is_some_and(|i| chain.rows[i].raw_spread().is_none())
                        {
                            m.weight *= f64::min((r.strike - k) / unit, 1.);
                        }
                    }
                    last = Some(r.strike);
                }
            }
        }
        // A single synthetic opposite must agree with observed verticals.
        // Test time-value bounds after transporting intrinsic to the other right.
        let mut verticals = chain.rows[chain.expiries[j].rows.clone()]
            .iter()
            .collect::<Vec<_>>();
        verticals.sort_by(|a, b| a.strike.total_cmp(&b.strike));
        for m in &mut result {
            let r = &chain.rows[m.i];
            if r.kind.intrinsic(f, r.strike) > 0. && r.opposite.is_none() {
                let Some(spread) = r.raw_spread() else {
                    continue;
                };
                let v = spread.midpoint().value() - r.kind.intrinsic(f, r.strike);
                for other in &verticals {
                    if other.kind == r.kind {
                        continue;
                    }
                    let Some(q) = other.raw_spread() else {
                        continue;
                    };
                    let dk = if other.kind == OptionKind::Call {
                        r.strike - other.strike
                    } else {
                        other.strike - r.strike
                    };
                    let diff = q.midpoint().value() - v;
                    let gap = (diff - dk.max(0.)).max(dk.min(0.) - diff).max(0.);
                    let scale = m.noise.hypot(q.width() / 2.) + f * (1. - at.d[j]).abs();
                    m.weight /= 1. + (gap / scale).powi(2);
                }
            }
        }
        for m in &mut result {
            let r = &chain.rows[m.i];
            if !chain.spec.is_futures_style_margin()
                && r.opposite.is_none()
                && r.kind.is_itm_beyond(r.strike / self.base.f[j], 0.03)
            {
                m.weight = 0.;
            }
        }
        // A removed rich bid can leave an isolated hole in a tight
        // vertical. Use a local log-price bridge as a soft smile penalty
        // only if the remaining offer is well outside the convex chord.
        for m in &mut result {
            let r = &chain.rows[m.i];
            if !r.rejected_bid {
                continue;
            }
            let Some(ask) = r.ask else { continue };
            let mut neighbors = [None, None];
            for t in &verticals {
                if t.kind != r.kind || t.strike == r.strike {
                    continue;
                }
                let Some(a) = t.ask else { continue };
                let b = t.bid.map_or(0., |b| b.value());
                let entry = &mut neighbors[usize::from(t.strike > r.strike)];
                let d = (t.strike - r.strike).abs();
                if entry.is_none_or(|(distance, _, _)| d < distance) {
                    *entry = Some((d, b.midpoint(a.value()), a.value()));
                }
            }
            if let [Some((l, a, u)), Some((h, b, v))] = neighbors {
                let t = l / (l + h);
                let chord = u * (1. - t) + v * t;
                if ask.value() > chord + 4. * r.tick && a.min(b) > 0. {
                    let mid = (a.ln() * (1. - t) + b.ln() * t).exp();
                    // A chord between dislocated or unresolved neighbors
                    // cannot identify a missing premium. Require a vertical
                    // with the correct sign and at least one endpoint
                    // resolved within the structural rejection tolerance.
                    let drop = if r.kind == OptionKind::Call {
                        a - b
                    } else {
                        b - a
                    };
                    if drop <= (u - a) + (v - b)
                        || drop > l + h
                        || (u - a).min(v - b) > 4. * r.tick
                        || r.kind.intrinsic(self.base.f[j], r.strike) > 0.
                    {
                        continue;
                    }
                    let sigma = r.tick.max((u - a).min(v - b));
                    // With just an upper endpoint, wait for a fit to
                    // the remaining book before supplying a smile prior.
                    m.censored = 2. * a == u || 2. * b == v;
                    m.bridge = Some((mid, sigma));
                }
            }
        }
        limit_influence(chain, j, &mut result, &self.contrast[j]);
        Ok(result)
    }
}
