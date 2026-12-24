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

use book::Parity;

use super::*;
use crate::statistics::median;

pub(super) struct Seed {
    pub base: CarryCurve,
    pub plateau: bool,
    pub plateau_expiries: Vec<bool>,
    pub allowed: Vec<bool>,
    pub continuous: bool,
}

fn elapsed(times: &[f64], j: usize) -> f64 {
    (times[j] - j.checked_sub(1).map_or(0., |i| times[i])).max(1e-9)
}

pub(super) fn supported_term(chain: &PreparedChain<'_>, base: &CarryCurve) -> bool {
    let n = base.f.len();
    base.dividends.is_some()
        && n >= 4
        && (0..n).all(|j| {
            let f = base.f[j];
            [-1., 1.].into_iter().all(|side| {
                chain.pairs[j]
                    .iter()
                    .filter(|p| {
                        let Some((a, b)) = chain.rows[p.call]
                            .raw_spread()
                            .zip(chain.rows[p.put].raw_spread())
                        else {
                            return false;
                        };
                        side * (p.strike - f) > 0.
                            && (p.strike - f).abs() < 0.15 * f
                            && a.width() + b.width() <= 0.0025 * f
                    })
                    .take(4)
                    .count()
                    == 4
            })
        })
}

pub(super) fn slopes(at: &CarryCurve) -> Vec<f64> {
    (1..at.f.len())
        .map(|j| (at.f[j] / at.f[j - 1]).ln() / elapsed(&at.times, j))
        .collect()
}

fn crossing(points: &[Parity], fallback: f64, zero_cross: bool) -> Option<(f64, Option<f64>)> {
    let mut candidates = points
        .iter()
        .filter(|p| p.width <= (0.02 * fallback).max(4. * p.tick))
        .copied()
        .collect::<Vec<_>>();
    if candidates.len() < 3 {
        if !zero_cross || points.len() < 3 {
            return None;
        }
        candidates = points.to_vec();
    }
    candidates.sort_by(|a, b| {
        if zero_cross {
            (a.pair.strike - fallback)
                .abs()
                .total_cmp(&(b.pair.strike - fallback).abs())
        } else {
            (a.y - a.pair.strike)
                .abs()
                .total_cmp(&(b.y - b.pair.strike).abs())
        }
    });
    let near = &candidates[..candidates.len().min(9)];
    let (line_centre, raw_slope, _) = book::line(near, fallback);
    let f = if zero_cross {
        let slope = raw_slope.clamp(-0.3, 0.3);
        let mut implied = near
            .iter()
            .map(|p| (p.y - slope * p.pair.strike) / (1. - slope))
            .collect::<Vec<_>>();
        let centre = median(&mut implied);
        let mut clean = near
            .iter()
            .copied()
            .filter(|p| {
                (p.y - centre - slope * (p.pair.strike - centre)).abs()
                    < 0.002 * centre.abs() + 3. * p.tick + p.width
            })
            .collect::<Vec<_>>();
        clean.sort_by(|a, b| a.pair.strike.total_cmp(&b.pair.strike));
        if near.len() > 3 {
            clean
                .windows(2)
                .find_map(|w| {
                    let (a, b) = (w[0], w[1]);
                    let (x, y) = (a.y - a.pair.strike, b.y - b.pair.strike);
                    if x >= 0. && y < 0. {
                        Some(a.pair.strike + x * (b.pair.strike - a.pair.strike) / (x - y))
                    } else {
                        None
                    }
                })
                .unwrap_or(centre)
        } else {
            centre
        }
    } else {
        fallback + (line_centre - fallback) / (1. - raw_slope)
    };
    let bracketed = if zero_cross {
        candidates.iter().any(|p| p.pair.strike <= f)
            && candidates.iter().any(|p| p.pair.strike >= f)
    } else {
        supported(&candidates, f)
    };
    if !(f.is_finite() && f > 0. && raw_slope.abs() < 0.5 && bracketed) {
        return None;
    }
    // Cross-strike slope amplifies spread noise by 1 / strike_span; only emit
    // a local discount rate when the near-ATM spread width is small relative
    // to its strike span.
    let (lo_k, hi_k) = near
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
            (lo.min(p.pair.strike), hi.max(p.pair.strike))
        });
    let mut widths = near.iter().map(|p| p.width).collect::<Vec<_>>();
    let tight = hi_k > lo_k && median(&mut widths) <= 0.05 * (hi_k - lo_k);
    Some((f, tight.then_some(1. - raw_slope)))
}

// Local forward growth includes dividend jumps. Use a median and allow
// the long-end cross-strike slope to corroborate faster growth.
fn crossing_rate(
    chain: &PreparedChain<'_>,
    raw: &CarryCurve,
    cfg: &CarryConfig,
    books: &[Vec<Parity>],
    f: &[f64],
    support: &[bool],
    rates: &mut [f64],
) -> f64 {
    let n = f.len();
    if n > 5 && !cfg.allow_negative_rates {
        let cross = (0..n)
            .map(|j| {
                books[j]
                    .windows(2)
                    .find_map(|w| {
                        let (k1, d1) = (w[0].pair.strike, w[0].y - w[0].pair.strike);
                        let (k2, d2) = (w[1].pair.strike, w[1].y - w[1].pair.strike);
                        if d1 >= 0. && d2 < 0. {
                            Some(k1 + d1 * (k2 - k1) / (d1 - d2))
                        } else {
                            None
                        }
                    })
                    .unwrap_or(f[j])
            })
            .collect::<Vec<_>>();
        let mut growth = (1..n)
            .filter_map(|j| {
                let dt = raw.times[j] - raw.times[j - 1];
                if dt > 0. {
                    Some((cross[j] / cross[j - 1]).ln() / dt)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        let mut rate = if growth.is_empty() {
            0.
        } else {
            median(&mut growth).clamp(0., cfg.max_rate)
        };
        let high = growth
            .get(growth.len().saturating_sub(2))
            .copied()
            .unwrap_or(0.);
        if rate < 1e-9 {
            rate = 0.;
        }
        if let Some(j) = (0..n).rev().find(|&j| {
            chain.pairs[j]
                .iter()
                .filter(|p| {
                    chain.rows[p.call].raw_spread().is_some()
                        && chain.rows[p.put].raw_spread().is_some()
                })
                .count()
                >= 7
        }) {
            let mut pairs = chain.pairs[j]
                .iter()
                .filter_map(|p| {
                    let y = chain.rows[p.call].raw_spread()?.midpoint().value()
                        - chain.rows[p.put].raw_spread()?.midpoint().value();
                    Some((p.strike, y))
                })
                .collect::<Vec<_>>();
            pairs.sort_by(|a, b| a.1.abs().total_cmp(&b.1.abs()));
            pairs.truncate(15);
            let mut slopes = vec![];
            for a in &pairs {
                for b in &pairs {
                    if a.0 > b.0 {
                        slopes.push((b.1 - a.1) / (a.0 - b.0));
                    }
                }
            }
            if slopes.len() > 20 {
                let implied = -median(&mut slopes).max(0.01).ln() / raw.times[j];
                if implied > rate && implied < cfg.max_rate {
                    rate = if high > implied && high < 1.5 * implied {
                        high
                    } else {
                        implied
                    };
                }
            }
        }
        return rate;
    }
    if rates.is_empty() {
        return f64::NAN;
    }
    let rate = median(rates);
    let mut growth = Vec::new();
    for (j, &forward) in f.iter().enumerate() {
        if !support[j] {
            continue;
        }
        let prev = match j {
            0 => chain.spot_ref,
            _ => support[j - 1].then(|| f[j - 1]),
        };
        if let Some(prev) = prev {
            growth.push((forward / prev).ln() / elapsed(&raw.times, j));
        }
    }
    if growth.is_empty() {
        return rate;
    }
    let drift = median(&mut growth);
    if cfg.allow_negative_rates {
        rate.max(drift.min(0.))
    } else {
        rate.max(drift.max(0.))
    }
}

fn reliable(p: &Parity, f: f64) -> bool {
    (p.pair.strike - f).abs() <= 0.08 * f && p.width <= (0.02 * f).max(4. * p.tick)
}

fn supported(points: &[Parity], f: f64) -> bool {
    let mut near = points.iter().filter(|p| reliable(p, f));
    near.clone().any(|p| p.pair.strike < f) && near.any(|p| p.pair.strike > f)
}

fn smooth(at: &CarryCurve, tick: f64) -> bool {
    let n = at.f.len();
    let drift = (at.f[n - 1] / at.s0).ln() / at.times[n - 1].max(1e-9);
    n >= 3
        && at
            .times
            .iter()
            .zip(&at.f)
            .all(|(&t, &f)| (at.s0 * (drift * t).exp() - f).abs() <= (0.003 * at.s0).max(4. * tick))
}

// A front cash event needs early exercise evidence. A forward below spot
// alone is also consistent with a continuous yield.
fn front_window_anchored(
    chain: &PreparedChain<'_>,
    points: &[Parity],
    spot: f64,
    front: f64,
) -> bool {
    points
        .iter()
        .filter(|p| {
            let k = p.pair.strike;
            let c = &chain.rows[p.pair.call];
            let spread = c.raw_spread().unwrap();
            k < 0.97 * front
                && spread.width() <= 0.01 * spot
                && spread.bid.value() + k > front
                && (spread.midpoint().value() + k - spot).abs()
                    <= 0.5 * spread.width() + 2. * c.tick
        })
        .take(2)
        .count()
        == 2
}

// Without a spot reference, infer a front cash window directly from opposite
// deep-ITM exercise plateaus: call K + C_bid versus put K - P_bid.
fn front_window_unanchored(
    chain: &PreparedChain<'_>,
    forward: f64,
    financing: f64,
) -> Option<(f64, f64)> {
    let tick = chain.rows[chain.expiries[0].rows.clone()]
        .iter()
        .map(|r| r.tick)
        .fold(f64::INFINITY, f64::min);
    let edge = |kind: OptionKind| -> Option<(f64, f64)> {
        let book = chain.rows[chain.expiries[0].rows.clone()]
            .iter()
            .filter_map(|r| {
                if r.kind != kind || kind.intrinsic(forward, r.strike) < 0.03 * forward {
                    return None;
                }
                let q = r.raw_spread()?;
                let sign = if kind == OptionKind::Call { 1. } else { -1. };
                Some((
                    r.strike + sign * q.bid.value(),
                    r.strike + sign * q.midpoint().value(),
                ))
            })
            .collect::<Vec<_>>();
        if book.len() < 5 {
            return None;
        }
        let bid = median(&mut book.iter().map(|x| x.0).collect::<Vec<_>>());
        let mid = median(&mut book.iter().map(|x| x.1).collect::<Vec<_>>());
        let mad = median(&mut book.iter().map(|x| (x.1 - mid).abs()).collect::<Vec<_>>());
        (mad <= (mid - bid).abs() + tick).then_some((bid, mid))
    };
    if let (Some((lower, s)), Some((upper, p))) = (edge(OptionKind::Call), edge(OptionKind::Put)) {
        let gap = lower - upper;
        if gap > (financing * s).max(tick)
            && p > 0.
            && s - p > 0.0005 * s
            && (p - forward).abs() < s - p
        {
            return Some((s, p));
        }
    }
    None
}

fn huber(x: f64) -> f64 {
    let a = x.abs();
    if a <= 1. { 0.5 * a * a } else { a - 0.5 }
}

// Compare parity at the same strike across time. The front interval
// supplies the reference slope when there are only two expiries.
fn cash_evidence(books: &[Vec<Parity>], at: &CarryCurve, j: usize) -> bool {
    let dt = elapsed(&at.times, j);
    let mut drops = vec![];
    for p in books[j].iter().filter(|p| reliable(p, at.f[j])) {
        let k = p.pair.strike;
        let matched = |i: usize| {
            let b = &books[i];
            b.binary_search_by(|a| a.pair.strike.total_cmp(&k))
                .ok()
                .map(|l| b[l])
        };
        let Some(prev) = matched(j - 1).filter(|a| reliable(a, at.f[j - 1])) else {
            continue;
        };
        let mut rates = (1..books.len())
            .filter(|&i| i != j)
            .filter_map(|i| {
                let a = matched(i - 1).filter(|q| reliable(q, at.f[i - 1]))?;
                let b = matched(i).filter(|q| reliable(q, at.f[i]))?;
                Some((b.y - a.y) / elapsed(&at.times, i))
            })
            .collect::<Vec<_>>();
        if rates.is_empty() {
            rates.push((at.f[0] - at.s0) / at.times[0].max(1e-9));
        }
        // With two reference intervals, another cash drop can depress the lower slope.
        rates.sort_by(f64::total_cmp);
        let drop = prev.y + dt * rates[rates.len() / 2] - p.y;
        let scale = p
            .width
            .hypot(prev.width)
            .hypot(p.tick + prev.tick)
            .max(0.001 * at.s0);
        drops.push((drop, scale));
    }
    corroborated(drops)
}

fn corroborated(mut drops: Vec<(f64, f64)>) -> bool {
    if drops.len() < 3 {
        return false;
    }
    let jump = median(&mut drops.iter().map(|p| p.0).collect::<Vec<_>>());
    if jump <= 0. {
        return false;
    }
    let gain = |(v, w): (f64, f64), h: f64| huber(v / w) - huber((v - h) / w);
    let strongest = (0..drops.len())
        .max_by(|&a, &b| gain(drops[a], jump).total_cmp(&gain(drops[b], jump)))
        .unwrap();
    drops.swap_remove(strongest);
    let h = median(&mut drops.iter().map(|p| p.0).collect::<Vec<_>>());
    h > 0.
        && drops.iter().filter(|&&p| gain(p, h) > 0.).count() >= 2
        && drops.iter().map(|&p| gain(p, h)).sum::<f64>() > 0.5
}

#[cfg(test)]
#[test]
fn mixed_spreads_require_corroboration_without_the_largest_gain() {
    // The wide strike has the largest standardized drop (1.6), but gains
    // only 0.48 at the median jump. The second tight strike gains 0.70.
    let tight = (0.11, 0.10);
    let strongest = (0.12, 0.10);
    let wide = (0.40, 0.25);
    // Deleting the wide strike would leave two gains above 0.5 at 0.115.
    for (v, w) in [tight, strongest] {
        assert!(huber(v / w) - huber((v - 0.115) / w) > 0.5);
    }
    assert!(!corroborated(vec![tight, strongest, wide]));
    assert!(corroborated(vec![tight, strongest, wide, (0.13, 0.10)]));
}

fn crossings(
    chain: &PreparedChain<'_>,
    raw: &CarryCurve,
    cfg: &CarryConfig,
    books: &[Vec<Parity>],
) -> Result<(CarryCurve, Vec<bool>)> {
    let n = raw.f.len();
    let mut f = raw.f.clone();
    let mut rates = vec![];
    for (j, points) in books.iter().enumerate() {
        if let Some((forward, discount)) = crossing(points, f[j], n > 5) {
            f[j] = forward;
            if let Some(d) = discount {
                rates.push(-d.ln() / raw.times[j].max(1e-9));
            }
        }
    }
    let support = books
        .iter()
        .zip(&f)
        .map(|(b, &f)| supported(b, f))
        .collect::<Vec<_>>();
    let rate = crossing_rate(chain, raw, cfg, books, &f, &support, &mut rates);
    let d = raw
        .times
        .iter()
        .enumerate()
        .map(|(j, &t)| {
            let (lo, hi) = cfg.discount_bounds(chain.spec, t, false);
            if rate.is_finite() {
                (-rate * t).exp().clamp(lo, hi)
            } else {
                raw.d[j]
            }
        })
        .collect::<Vec<_>>();
    let front = f[0] * d[0];
    let t0 = raw.times[0];
    let (ac0, _) = CarryCurve::caps(t0);
    let slack = (0.002 * front).max(4. * chain.min_tick());
    let up = (cfg.max_rate * t0).exp().max(ac0);
    let spot = chain
        .spot_ref
        .filter(|&s| {
            n == 1
                || !support[0]
                || (s - front > (4. * chain.min_tick()).max(0.003 * s)
                    && front_window_anchored(chain, &books[0], s, front))
                || (front <= s * up + slack && s <= front * (0.5 * t0).exp() + slack)
        })
        .unwrap_or(if n > 1 && support[0] { front } else { raw.s0 });
    let pilot = raw.trial(chain, spot, f, d, vec![0.; raw.f.len()])?;
    Ok((pilot, support))
}

// Bounds have already been propagated across maturities. Reduce the
// forward, never the discount, to satisfy the prepaid cap.
pub(super) fn clamp_feasible(
    spot: f64,
    f: &mut [f64],
    d: &mut [f64],
    times: &[f64],
    bounds: &[(f64, f64)],
    monotone: bool,
) {
    let mut prev = f64::INFINITY;
    for (j, value) in d.iter_mut().enumerate() {
        let (lo, hi) = bounds[j];
        *value = value.clamp(lo, hi.min(prev));
        if monotone {
            prev = *value;
            f[j] = f[j].min(CarryCurve::caps(times[j]).0 * spot / *value);
        }
    }
}

pub(super) fn spot_seed(
    chain: &PreparedChain<'_>,
    raw: &CarryCurve,
    fit_cfg: &FitConfig,
    bounds: &[(f64, f64)],
) -> Result<Seed> {
    let cfg = &fit_cfg.carry;
    let n = raw.f.len();
    let tick = chain.min_tick();
    let books = (0..n).map(|j| book::parity(chain, j)).collect::<Vec<_>>();
    let (mut pilot, support) = crossings(chain, raw, cfg, &books)?;
    let dense = !cfg.allow_negative_rates && n >= 4 && support.iter().all(|&s| s);
    let mut spot = pilot.s0;
    let front = pilot.a[0];
    let paired_only = fit_cfg.quote_selection == crate::QuoteSelection::OtmOnly;
    let windows = CarryCurve::plateaus(chain, cfg, paired_only)?;
    let mut plateau_expiries = vec![false; n];
    for &(j, _, _) in &windows {
        plateau_expiries[j - 1..=(j + 1).min(n - 1)].fill(true);
    }
    let plateau = plateau_expiries.iter().any(|&p| p);
    let mut h = vec![0_f64; n];
    let mut allowed = vec![false; n];
    let mut later = (1..n)
        .filter(|&k| support[k - 1] && support[k])
        .map(|k| (pilot.a[k] / pilot.a[k - 1]).ln() / elapsed(&pilot.times, k))
        .collect::<Vec<_>>();
    later.sort_by(f64::total_cmp);
    let yield_rate = later.get(later.len() / 2).copied().unwrap_or(0.).min(0.);
    if chain.spot_ref.is_some() {
        let front_excess = spot * (yield_rate * pilot.times[0]).exp() - front;
        if front_excess > (4. * tick).max(0.003 * spot)
            && front_window_anchored(chain, &books[0], spot, front)
        {
            h[0] = spot - front;
            allowed[0] = true;
        }
    } else if n > 1 && support[0] && !cfg.allow_negative_rates {
        if let Some((before, after)) =
            front_window_unanchored(chain, pilot.f[0], cfg.max_rate * pilot.times[0])
        {
            let front_excess = before * (yield_rate * pilot.times[0]).exp() - after;
            if front_excess > (4. * tick).max(0.0005 * before) {
                spot = before;
                h[0] = before - after;
                pilot.f[0] = after / pilot.d[0];
                pilot.a[0] = after;
                allowed[0] = true;
            }
        }
    }
    let is_smooth = !plateau && smooth(&pilot, tick);
    let mut trend = slopes(&pilot);
    let drift = if trend.is_empty() {
        0.
    } else {
        median(&mut trend)
    };
    let separate = dense && h[0] == 0.;
    let growth = if separate { drift.max(0.) } else { 0. };
    let uncertainty = (0.001 * spot).max(4. * tick);
    if !is_smooth {
        for j in 1..n {
            let dt = elapsed(&pilot.times, j);
            let drop = pilot.d[j] * (pilot.f[j - 1] * (growth * dt).exp() - pilot.f[j]);
            let supported_drop = support[j - 1] && support[j] && drop > 4. * tick;
            if supported_drop && cash_evidence(&books, &pilot, j) {
                allowed[j] = true;
                if drop > uncertainty {
                    h[j] = drop;
                }
            }
        }
    }
    // Once multiple drops are independently supported, use the remaining
    // intervals to restore financing to their sizes without adding events.
    if separate && !plateau && drift < 0. && h.iter().filter(|&&v| v > 0.).count() > 1 {
        let mut clean = slopes(&pilot)
            .into_iter()
            .zip(&h[1..])
            .filter_map(|(s, &v)| (v == 0.).then_some(s))
            .collect::<Vec<_>>();
        if !clean.is_empty() {
            let growth = median(&mut clean).max(0.);
            for (j, v) in h.iter_mut().enumerate().skip(1) {
                if *v > 0. {
                    let dt = elapsed(&pilot.times, j);
                    *v = pilot.d[j] * (pilot.f[j - 1] * (growth * dt).exp() - pilot.f[j]);
                }
            }
        }
    }
    let mut f = pilot.f;
    let mut d = pilot.d;
    // With several drops, the median growth can miss even the front
    // financing rate. Preserve a supported, cash-free front crossing.
    if !plateau
        && !cfg.allow_negative_rates
        && support[0]
        && h[0] == 0.
        && h.iter().any(|&v| v > 0.)
    {
        let rate = (f[0] / spot).ln() / pilot.times[0];
        for (v, &t) in d.iter_mut().zip(&pilot.times) {
            *v = v.min((-rate * t).exp());
        }
    }
    // Exercise wings can lack opposite bids, so paired parity cannot veto them.
    // Use each implied rate up to its window, extending the last to maturity.
    let mut start = 0;
    let mut windows = windows.into_iter().peekable();
    while let Some((j, discount, pv)) = windows.next() {
        let t_mid = pilot.times[j].midpoint(pilot.times[j - 1]);
        let mut rate = -discount.ln() / t_mid;
        if !cfg.allow_negative_rates {
            rate = rate.clamp(0., cfg.max_rate);
        }
        let end = if windows.peek().is_some() { j + 1 } else { n };
        for (v, &t) in d[start..end].iter_mut().zip(&pilot.times[start..end]) {
            *v = (-rate * t).exp();
        }
        start = end;
        h[j] = h[j].max(pv);
        allowed[j] = true;
    }
    clamp_feasible(
        spot,
        &mut f,
        &mut d,
        &pilot.times,
        bounds,
        !cfg.allow_negative_rates,
    );
    let mut total = 0.;
    for (v, &t) in h.iter_mut().zip(&pilot.times) {
        *v = v.min((CarryCurve::caps(t).1 * spot - total).max(0.));
        total += *v;
    }
    let base = raw.trial(chain, spot, f, d, h)?;
    let cash = base.dividend_pv_steps().unwrap();
    let has_cash = cash.iter().any(|&v| v > 0.);
    for (a, &pv) in allowed.iter_mut().zip(cash) {
        *a = pv > 0. || (!dense && *a);
    }
    // Only discrete selection pins prepaid plus cumulative cash to spot.
    let continuous = !allowed.iter().any(|&a| a) || (dense && !has_cash);
    if continuous {
        allowed.fill(false);
    }
    Ok(Seed {
        base,
        plateau,
        plateau_expiries,
        allowed,
        continuous,
    })
}

#[cfg(test)]
#[test]
fn forward_cap_never_pushes_discounts_below_their_bounds() {
    let times = [0.1, 0.3, 0.5];
    let bounds = [(0.99, 1.), (0.97, 1.), (0.95, 1.)];
    let mut f = [140.; 3];
    let mut d = [0.9, 1.1, 0.8];
    clamp_feasible(100., &mut f, &mut d, &times, &bounds, true);
    assert_eq!(d, [0.99, 0.99, 0.95]);
    for j in 0..3 {
        assert_eq!(f[j], CarryCurve::caps(times[j]).0 * 100. / d[j]);
    }

    let mut f = [140.; 3];
    let mut d = [0.9, 1.1, 0.8];
    clamp_feasible(100., &mut f, &mut d, &times, &bounds, false);
    assert_eq!(d, [0.99, 1., 0.95]);
    assert_eq!(f, [140.; 3]);
}
