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

pub(super) fn slopes(at: &CarryCurve) -> Vec<f64> {
    (1..at.f.len())
        .map(|j| (at.f[j] / at.f[j - 1]).ln() / elapsed(&at.times, j))
        .collect()
}

fn crossing(points: &[Parity], fallback: f64) -> Option<(f64, f64)> {
    let mut tight_points = points
        .iter()
        .filter(|p| p.width <= (0.002 * fallback).max(4. * p.tick))
        .copied()
        .collect::<Vec<_>>();
    if tight_points.len() < 3 {
        return None;
    }
    tight_points.sort_by(|a, b| {
        (a.y - a.pair.strike)
            .abs()
            .total_cmp(&(b.y - b.pair.strike).abs())
    });
    let near = &tight_points[..tight_points.len().min(9)];
    let (centre, slope, _) = book::line(near, fallback);
    let f = fallback + (centre - fallback) / (1. - slope);
    (f.is_finite() && f > 0. && slope.abs() < 0.5 && supported(&tight_points, f))
        .then_some((f, 1. - slope))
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
        let j = n - 1;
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
        return rate;
    }
    if rates.is_empty() {
        return f64::NAN;
    }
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
    let rate = median(rates);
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

fn tight(p: &Parity, f: f64) -> bool {
    (p.pair.strike - f).abs() <= 0.08 * f && p.width <= (0.002 * f).max(4. * p.tick)
}

fn supported(points: &[Parity], f: f64) -> bool {
    let mut near = points.iter().filter(|p| tight(p, f));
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
fn front_window(chain: &PreparedChain<'_>, points: &[Parity], spot: f64, front: f64) -> bool {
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

fn huber(x: f64) -> f64 {
    let a = x.abs();
    if a <= 1. { 0.5 * a * a } else { a - 0.5 }
}

// When too few strikes coincide, compare the levels where calls and puts
// cross. A broad local line screens isolated errors before the narrow fit.
fn local_crossing(points: &[Parity], f: f64) -> Option<(f64, f64)> {
    let mut near = points
        .iter()
        .copied()
        .filter(|p| p.width / 2. <= (0.002 * f).max(4. * p.tick))
        .collect::<Vec<_>>();
    near.sort_by(|a, b| {
        (a.pair.strike - f)
            .abs()
            .total_cmp(&(b.pair.strike - f).abs())
    });
    near.truncate(9);
    if near.len() < 3 {
        return None;
    }
    let (centre, slope, scatter) = book::line(&near, f);
    near.retain(|p| {
        let dx = p.pair.strike - f;
        (p.y - centre - slope * dx).abs() <= p.width.hypot(2. * p.tick).hypot(3. * scatter)
    });
    let mut sides = [0; 2];
    near.retain(|p| {
        let n = &mut sides[usize::from(p.pair.strike > f)];
        *n += 1;
        *n <= 2
    });
    if sides.contains(&0) || near.len() < 3 || !supported(points, f) {
        return None;
    }
    let (centre, slope, scatter) = book::line(&near, f);
    let price = f + (centre - f) / (1. - slope);
    let error = median(
        &mut near
            .iter()
            .map(|p| (p.width / 12_f64.sqrt()).hypot(p.tick))
            .collect::<Vec<_>>(),
    )
    .hypot(scatter)
        / (near.len() as f64).sqrt();
    (slope.abs() < 0.5 && price.is_finite() && price > 0.).then_some((price, error))
}

fn crossing_drop(books: &[Vec<Parity>], at: &CarryCurve, j: usize) -> bool {
    let Some(next) = books.get(j + 1) else {
        return false;
    };
    let Some((a, x)) = local_crossing(&books[j - 1], at.f[j - 1]) else {
        return false;
    };
    let Some((b, y)) = local_crossing(&books[j], at.f[j]) else {
        return false;
    };
    let Some((c, z)) = local_crossing(next, at.f[j + 1]) else {
        return false;
    };
    let ratio = elapsed(&at.times, j) / elapsed(&at.times, j + 1);
    let drop = a - b + (c - b) * ratio;
    let noise = x.hypot(y * (1. + ratio)).hypot(z * ratio);
    a > b && drop > 3. * noise
}

// Compare parity at the same strike across time. The front interval
// supplies the reference slope when there are only two expiries.
fn cash_evidence(books: &[Vec<Parity>], at: &CarryCurve, support: &[bool], j: usize) -> bool {
    let dt = elapsed(&at.times, j);
    let mut drops = vec![];
    for p in books[j].iter().filter(|p| tight(p, at.f[j])) {
        let k = p.pair.strike;
        let matched = |i: usize| {
            let b = &books[i];
            b.binary_search_by(|a| a.pair.strike.total_cmp(&k))
                .ok()
                .map(|l| b[l])
        };
        let Some(prev) = matched(j - 1).filter(|a| tight(a, at.f[j - 1])) else {
            continue;
        };
        let mut rates = (1..books.len())
            .filter(|&i| i != j)
            .filter_map(|i| {
                let a = matched(i - 1).filter(|q| tight(q, at.f[i - 1]))?;
                let b = matched(i).filter(|q| tight(q, at.f[i]))?;
                Some((b.y - a.y) / elapsed(&at.times, i))
            })
            .collect::<Vec<_>>();
        if rates.is_empty() {
            if !support[0] {
                continue;
            }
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
    if drops.len() < 3 {
        return crossing_drop(books, at, j);
    }
    corroborated(drops)
}

fn corroborated(mut drops: Vec<(f64, f64)>) -> bool {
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
        if let Some((forward, discount)) = crossing(points, f[j]) {
            f[j] = forward;
            rates.push(-discount.ln() / raw.times[j].max(1e-9));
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
                    && front_window(chain, &books[0], s, front))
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
    let (pilot, support) = crossings(chain, raw, cfg, &books)?;
    let dense = !cfg.allow_negative_rates && n >= 4 && support.iter().all(|&s| s);
    let spot = pilot.s0;
    let front = pilot.a[0];
    let paired_only = fit_cfg.quote_selection == crate::QuoteSelection::OtmOnly;
    let windows = CarryCurve::plateaus(chain, cfg, paired_only)?;
    let mut plateau_expiries = vec![false; n];
    for &(j, _, _) in &windows {
        plateau_expiries[j - 1..=(j + 1).min(n - 1)].fill(true);
    }
    let plateau = plateau_expiries.iter().any(|&p| p);
    let is_smooth = !plateau && smooth(&pilot, tick);
    let mut h = vec![0_f64; n];
    if spot - front > (4. * tick).max(0.003 * spot)
        && front_window(chain, &books[0], spot, front)
        && !is_smooth
    {
        h[0] = spot - front;
    }
    let mut trend = slopes(&pilot);
    let drift = if trend.is_empty() {
        0.
    } else {
        median(&mut trend)
    };
    let mut allowed = vec![false; n];
    let separate = dense && h[0] == 0.;
    let growth = if separate { drift.max(0.) } else { 0. };
    let uncertainty = (0.001 * spot).max(4. * tick);
    if !is_smooth {
        for j in 1..n {
            let dt = elapsed(&pilot.times, j);
            let drop = pilot.d[j] * (pilot.f[j - 1] * (growth * dt).exp() - pilot.f[j]);
            let supported_drop = support[j - 1] && support[j] && drop > 4. * tick;
            if supported_drop && cash_evidence(&books, &pilot, &support, j) {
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
        && n <= 5
        && support[0]
        && h[0] == 0.
        && h.iter().any(|&v| v > 0.)
    {
        let rate = ((f[0] / spot).ln() / pilot.times[0]).clamp(0., cfg.max_rate);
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
