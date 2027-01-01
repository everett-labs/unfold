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

use crate::book::Parity;
use crate::calibrate::american::AmericanFitConfig;
use crate::calibrate::american::AmericanSeed;
use crate::calibrate::american::CashPolicy;
use crate::calibrate::american::DividendMode;
use crate::calibrate::american::trial_carry;
use crate::calibrate::american::try_dividend_pv_steps;
use crate::calibrate::american::weights::precision;
use crate::calibrate::american::weights::selected_min_tick;
use crate::calibrate::quotes::sort_nearest;
use crate::contract::OptionKind;
use crate::ir::carry::Carry;
use crate::ir::carry::carry_caps;
use crate::ir::carry::log_discount_between;
use crate::ir::chain::PreparedChain;
use crate::pricing::american::ExerciseTree;
use crate::pricing::black::implied_s_from_time_value;
use crate::support::error::Result;
use crate::support::numerics::median;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SpotAnchor {
    Fixed,
    Anchored,
    Unanchored,
}

pub(super) struct Seed {
    pub(super) anchor: SpotAnchor,
    pub(super) base: Carry,
    pub(super) plateau: bool,
    pub(super) plateau_expiries: Vec<bool>,
    pub(super) allowed: Vec<bool>,
    endogenous_allowed: Vec<bool>,
    pub(super) selection_noise: Vec<f64>,
    pub(super) continuous: bool,
}

impl Seed {
    pub(super) fn select(&self) -> DividendMode<'_> {
        DividendMode::Select {
            allowed: &self.allowed,
            smoothed: &self.endogenous_allowed,
            continuous: self.continuous,
        }
    }
}

pub(super) fn supported_term(chain: &PreparedChain<'_>, base: &Carry) -> bool {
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

pub(super) fn slopes(at: &Carry) -> Vec<f64> {
    (1..at.f.len())
        .map(|j| (at.f[j] / at.f[j - 1]).ln() / elapsed(&at.times, j))
        .collect()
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
            f[j] = f[j].min(carry_caps(times[j]).0 * spot / *value);
        }
    }
}

pub(super) fn spot_seed(
    chain: &PreparedChain<'_>,
    seed: AmericanSeed<'_>,
    cfg: &AmericanFitConfig,
    bounds: &[(f64, f64)],
    cash_policy: CashPolicy,
) -> Result<Seed> {
    let raw = seed.carry;
    let n = raw.f.len();
    let selected = chain.selected_rows(&raw.f, cfg.quote_selection);
    let tick = selected_min_tick(chain, &selected);
    let books = (0..n)
        .map(|j| Parity::collect(chain, j))
        .collect::<Vec<_>>();
    let (pilot, support, anchor) = crossings(chain, raw, cfg, &books, tick)?;
    if cash_policy == CashPolicy::NoPayments {
        let mut forwards = pilot.f;
        let mut discounts = pilot.d;
        clamp_feasible(
            pilot.s0,
            &mut forwards,
            &mut discounts,
            &pilot.times,
            bounds,
            !cfg.allow_negative_rates,
        );
        return Ok(Seed {
            anchor,
            base: trial_carry(raw, chain, pilot.s0, forwards, discounts, vec![0.0; n])?,
            plateau: false,
            plateau_expiries: vec![false; n],
            allowed: vec![false; n],
            endogenous_allowed: vec![false; n],
            selection_noise: vec![0.; n],
            continuous: true,
        });
    }
    let mut spot = pilot.s0;
    let front = pilot.a[0];
    let windows = if anchor == SpotAnchor::Unanchored {
        &[][..]
    } else {
        seed.plateaus
    };
    let mut plateau_expiries = vec![false; n];
    for plateau in windows {
        let j = plateau.expiry;
        plateau_expiries[j - 1..=(j + 1).min(n - 1)].fill(true);
    }
    let plateau = plateau_expiries.iter().any(|&p| p);
    let pair_uncertainty = (0..n)
        .map(|j| {
            let f = pilot.f[j];
            let mut near = books[j].iter().collect::<Vec<_>>();
            let count = sort_nearest(
                &mut near,
                5,
                f,
                |p| (p.pair.strike - f).abs(),
                |p| p.pair.strike,
            );
            if near.len() < 3 {
                return f64::INFINITY;
            }
            let mut widths = near[..count].iter().map(|p| p.width).collect::<Vec<_>>();
            0.5 * median(&mut widths)
        })
        .collect::<Vec<_>>();
    let base_uncertainty = (0.0005 * spot).max(4. * tick);
    let InteriorDrops {
        mut h,
        mut allowed,
        selection_noise,
    } = DropScan {
        chain,
        books: &books,
        pilot: &pilot,
        support: &support,
        pair_uncertainty: &pair_uncertainty,
        anchor,
        base_uncertainty,
        cfg,
    }
    .detect();
    let mut f = pilot.f;
    let mut d = pilot.d;
    let mut later = (1..n)
        .filter(|&k| support[k - 1] && support[k])
        .map(|k| (pilot.a[k] / pilot.a[k - 1]).ln() / elapsed(&pilot.times, k))
        .collect::<Vec<_>>();
    later.sort_by(f64::total_cmp);
    let yield_rate = later.get(later.len() / 2).copied().unwrap_or(0.).min(0.);
    if anchor != SpotAnchor::Unanchored {
        let front_excess = spot * (yield_rate * pilot.times[0]).exp() - front;
        // Multi-expiry books estimate continuous yield from later windows and
        // verify small payments via nested pruning; keep the stricter floor on
        // single-expiry books where neither guard is available.
        let front_floor = if n > 1 { 0.001 } else { 0.003 };
        if front_excess > (4. * tick).max(front_floor * spot)
            && front_window_anchored(chain, &books[0], spot, front, d[0])
        {
            h[0] = spot - front;
            allowed[0] = true;
        }
    } else if support[0]
        && ((n > 1 && !cfg.allow_negative_rates)
            || (n == 1 && chain.expiries[0].declared_dividend.is_some()))
    {
        // A declared ex-date identifies the window even at a single expiry.
        // Both exercise plateaus must still support the spot and cash amount.
        if let Some((before, after)) = front_window_unanchored(chain, cfg, f[0], &selected) {
            let front_excess = before * (yield_rate * pilot.times[0]).exp() - after;
            if front_excess > (4. * tick).max(0.0005 * before) {
                spot = before;
                h[0] = before - after;
                // Call exercise can bias the parity slope toward negative rates.
                // Start at nonnegative financing and keep the configured fit bounds.
                d[0] = d[0].min(1.);
                f[0] = after / d[0];
                allowed[0] = true;
            }
        }
    }
    if !plateau {
        match zero_rate_drift(&f, &d, &pilot.times, &support, &h, anchor, cfg) {
            Some(ZeroRateDrift::Reanchor(growth)) => {
                for (v, &t) in d.iter_mut().zip(&pilot.times) {
                    *v = (-growth * t).exp();
                }
                spot = f[0] * d[0];
            }
            Some(ZeroRateDrift::Rescale(growth)) => {
                for (j, v) in h.iter_mut().enumerate().skip(1) {
                    if *v > 0. {
                        let dt = elapsed(&pilot.times, j);
                        *v = d[j] * (f[j - 1] * (growth * dt).exp() - f[j]);
                    }
                }
            }
            None => {}
        }
    }
    // Exercise wings can lack opposite bids, so paired parity cannot veto them.
    // Use each implied rate up to its window, extending the last to maturity.
    let mut start = 0;
    let mut windows = windows.iter().copied().peekable();
    while let Some(window) = windows.next() {
        let (j, discount, pv) = (window.expiry, window.discount, window.dividend_pv);
        let t_ex = chain.expiries[j].declared_dividend.map_or_else(
            || pilot.times[j].midpoint(pilot.times[j - 1]),
            |d| d.ex_time,
        );
        let mut rate = -discount.ln() / t_ex;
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
    let base_h = h.clone();
    let a_now = |k: usize| d[k] * f[k];
    let front_now = a_now(0);
    let min_growth = -cfg.max_rate.max(0.5);
    let mut clean_a_slopes: Vec<f64> = (1..n)
        .filter(|&k| {
            support[k - 1]
                && support[k]
                && base_h[k] == 0.
                && !is_declared_cash(chain, k)
                && elapsed(&pilot.times, k) >= MIN_GROWTH_SPAN
        })
        .map(|k| (a_now(k) / a_now(k - 1)).ln() / elapsed(&pilot.times, k))
        .collect();
    let clean_yield_rate = if clean_a_slopes.is_empty() {
        yield_rate.clamp(min_growth, 0.)
    } else {
        median(&mut clean_a_slopes).clamp(min_growth, 0.)
    };
    let mut total = 0.;
    for (v, &t) in h.iter_mut().zip(&pilot.times) {
        *v = v.min((carry_caps(t).1 * spot - total).max(0.));
        total += *v;
    }
    let base = trial_carry(raw, chain, spot, f, d, h)?;
    let cash = try_dividend_pv_steps(&base)?;
    for (a, &pv) in allowed.iter_mut().zip(cash) {
        *a |= pv > 0.;
    }
    // Keep `seed.base` and `continuous` 100% market-derived so an uncorroborated
    // external cash declaration never poisons `book::reliability` or activates
    // the strong zero-yield `A + H = S_0` pin. Enable `allowed[j]` for declared
    // cash windows unless tight quotes clearly refute a drop there.
    let endogenous_allowed = allowed.clone();
    let continuous = !endogenous_allowed.iter().any(|&a| a);
    let refutation = DeclaredRefutation {
        chain,
        books: &books,
        base: &base,
        base_h: &base_h,
        support: &support,
        endogenous_allowed: &endogenous_allowed,
        pair_uncertainty: &pair_uncertainty,
        anchor,
        base_uncertainty,
        clean_yield_rate,
        min_growth,
        max_rate: cfg.max_rate,
        spot,
        front_now,
    };
    refutation.reopen_allowed(&mut allowed);
    Ok(Seed {
        anchor,
        base,
        plateau,
        plateau_expiries,
        allowed,
        endogenous_allowed,
        selection_noise,
        continuous,
    })
}

fn elapsed(times: &[f64], j: usize) -> f64 {
    (times[j] - j.checked_sub(1).map_or(0., |i| times[i])).max(1e-9)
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
    let count = sort_nearest(
        &mut candidates,
        9,
        fallback,
        |p| {
            let centre = if zero_cross { fallback } else { p.y };
            (p.pair.strike - centre).abs()
        },
        |p| p.pair.strike,
    );
    let near = &candidates[..count];
    let (line_centre, raw_slope, _) = Parity::line(near, fallback);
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
#[expect(
    clippy::too_many_arguments,
    reason = "The rate estimate combines parity books, forward support and an optional reference"
)]
fn crossing_rate(
    chain: &PreparedChain<'_>,
    raw: &Carry,
    cfg: &AmericanFitConfig,
    books: &[Vec<Parity>],
    f: &[f64],
    support: &[bool],
    rates: &mut [f64],
    reference: Option<f64>,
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
            let count = sort_nearest(&mut pairs, 15, f[j], |p| p.1.abs(), |p| p.0);
            pairs.truncate(count);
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
            0 => reference,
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

// A front cash event needs early exercise evidence. A forward below spot
// alone is also consistent with a continuous yield.
fn front_window_anchored(
    chain: &PreparedChain<'_>,
    points: &[Parity],
    spot: f64,
    front: f64,
    d0: f64,
) -> bool {
    points
        .iter()
        .filter(|p| {
            let k = p.pair.strike;
            let c = &chain.rows[p.pair.call];
            let put = &chain.rows[p.pair.put];
            let (Some(spread), Some(put_spread)) = (c.raw_spread(), put.raw_spread()) else {
                return false;
            };
            k < 0.97 * front
                && spread.width() <= 0.01 * spot
                && spread.bid.value() - put_spread.ask.value() + d0 * k > front + 4. * c.tick
                && (spread.midpoint().value() + k - spot).abs()
                    <= 0.5 * spread.width() + 2. * c.tick
        })
        .take(2)
        .count()
        == 2
}

// Continuous yield can also separate the wings. With nonpositive rates the
// put has no exercise premium and K - P_ask is a conservative forward proxy.
// Use the largest allowed discount to invert the put bid, then zero funding
// at that same drift to avoid overstating the value of waiting on the call.
fn rejects_smooth_carry(
    chain: &PreparedChain<'_>,
    cfg: &AmericanFitConfig,
    spot: f64,
    forward: f64,
) -> bool {
    if forward <= 0. {
        return false;
    }
    let t = chain.expiries[0].maturity;
    let max_discount = cfg.discount_bounds(chain.spec, t, false).1;
    let tree = ExerciseTree::continuous_spot(spot, forward, t, 0., cfg.american.min_tree_steps);
    chain.pairs[0].iter().any(|pair| {
        let k = pair.strike;
        if k > forward {
            return false;
        }
        let call = &chain.rows[pair.call];
        let put = &chain.rows[pair.put];
        let Some((c, p)) = call.raw_spread().zip(put.raw_spread()) else {
            return false;
        };
        let time_value = p.bid.value() / (max_discount * forward);
        let sigma = implied_s_from_time_value(k / forward, time_value) / t.sqrt();
        // The call must be cheaper than smooth continuation even across
        // the executable spread and three ticks of combined quote noise.
        sigma.is_finite()
            && tree.price(OptionKind::Call, k, sigma).american
                > c.ask.value() + 3. * call.tick.hypot(put.tick)
    })
}

struct Level {
    strike: f64,
    bid: f64,
    mid: f64,
    ask: f64,
}

// Without a spot reference, infer a front cash window directly from opposite
// deep-ITM exercise plateaus: call K + C_bid versus put K - P_bid.
fn front_window_unanchored(
    chain: &PreparedChain<'_>,
    cfg: &AmericanFitConfig,
    forward: f64,
    selected: &[bool],
) -> Option<(f64, f64)> {
    const MIN_QUOTES: usize = 5;
    let single = chain.expiries.len() == 1;
    let rows = chain.expiries[0].rows.clone().filter(|&i| selected[i]);
    let tick = rows.clone().map(|i| chain.rows[i].tick).reduce(f64::min)?;
    let plateau = |book: &[Level]| {
        let bid = median(&mut book.iter().map(|x| x.bid).collect::<Vec<_>>());
        let mid = median(&mut book.iter().map(|x| x.mid).collect::<Vec<_>>());
        let mad = median(&mut book.iter().map(|x| (x.mid - mid).abs()).collect::<Vec<_>>());
        // Without another expiry, widening the spread must never make a
        // sloping time-value wing look flatter against intrinsic.
        let tolerance = if single {
            tick
        } else {
            (mid - bid).abs() + tick
        };
        (mad <= tolerance).then(|| {
            let ask = median(&mut book.iter().map(|x| x.ask).collect::<Vec<_>>());
            (bid, mid, ask)
        })
    };
    let edge = |kind: OptionKind| {
        let mut book = rows
            .clone()
            .filter_map(|i| {
                let r = &chain.rows[i];
                if r.kind != kind || kind.intrinsic(forward, r.strike) < 0.03 * forward {
                    return None;
                }
                let q = r.raw_spread()?;
                let sign = if kind == OptionKind::Call { 1. } else { -1. };
                Some(Level {
                    strike: r.strike,
                    bid: r.strike + sign * q.bid.value(),
                    mid: r.strike + sign * q.midpoint().value(),
                    ask: r.strike + sign * q.ask.value(),
                })
            })
            .collect::<Vec<_>>();
        if book.len() < MIN_QUOTES {
            return None;
        }
        plateau(&book).or_else(|| {
            // Near zero rates, put time value can mask the post-payment level
            // except at the deepest strikes. Keep the same scatter test.
            if !single || kind != OptionKind::Put {
                return None;
            }
            book.sort_by(|a, b| b.strike.total_cmp(&a.strike));
            plateau(&book[..MIN_QUOTES])
        })
    };
    let (lower, s, call_ask_level) = edge(OptionKind::Call)?;
    let (upper, p, put_ask_level) = edge(OptionKind::Put)?;
    let financing = cfg.max_rate * chain.expiries[0].maturity * s;
    let gap = lower - upper;
    if gap <= financing.max(tick) || p <= 0. || s - p <= 0.0005 * s || (p - forward).abs() >= s - p
    {
        return None;
    }
    if single {
        let spread_noise = 0.5 * (call_ask_level - lower).hypot(upper - put_ask_level);
        if gap <= 3. * spread_noise || !rejects_smooth_carry(chain, cfg, lower, put_ask_level) {
            return None;
        }
    }
    Some((s, p))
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
        .filter(|p| p.width <= (0.02 * f).max(4. * p.tick))
        .collect::<Vec<_>>();
    let count = sort_nearest(
        &mut near,
        9,
        f,
        |p| (p.pair.strike - f).abs(),
        |p| p.pair.strike,
    );
    near.truncate(count);
    if near.len() < 3 {
        return None;
    }
    let (centre, slope, scatter) = Parity::line(&near, f);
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
    let (centre, slope, scatter) = Parity::line(&near, f);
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

fn crossing_drop(books: &[Vec<Parity>], at: &Carry, j: usize) -> bool {
    let Some(next) = books.get(j + 1) else {
        return false;
    };
    let Some((fa, x)) = local_crossing(&books[j - 1], at.f[j - 1]) else {
        return false;
    };
    let Some((fb, y)) = local_crossing(&books[j], at.f[j]) else {
        return false;
    };
    let Some((fc, z)) = local_crossing(next, at.f[j + 1]) else {
        return false;
    };
    let (a, b, c) = (at.d[j - 1] * fa, at.d[j] * fb, at.d[j + 1] * fc);
    let (x, y, z) = (at.d[j - 1] * x, at.d[j] * y, at.d[j + 1] * z);
    let ratio = elapsed(&at.times, j) / elapsed(&at.times, j + 1);
    let drop = a - b + (c - b) * ratio;
    let noise = x.hypot(y * (1. + ratio)).hypot(z * ratio);
    a > b && drop > 3. * noise
}

// Compare prepaid parity at the same strike across time. Reliable
// intervals at the same strike supply the reference yield slope so
// strike-dependent exercise bias cancels; when none exist, use the
// front interval only if the front expiry itself is well supported.
fn cash_evidence(
    chain: &PreparedChain<'_>,
    books: &[Vec<Parity>],
    at: &Carry,
    support: &[bool],
    j: usize,
) -> Option<f64> {
    let dt = elapsed(&at.times, j);
    let level = |k: usize, p: &Parity| {
        let c = chain.rows[p.pair.call].raw_spread()?;
        let put = chain.rows[p.pair.put].raw_spread()?;
        Some((
            at.d[k] * p.pair.strike + c.midpoint().value() - put.midpoint().value(),
            (c.width() + put.width()) * 0.5,
        ))
    };
    let mut drops = vec![];
    let mut right_drops = vec![];
    for p in &books[j - 1] {
        let strike = p.pair.strike;
        if (strike - at.f[j - 1]).abs() > 0.08 * at.f[j - 1] {
            continue;
        }
        let Some((a, u)) = level(j - 1, p) else {
            continue;
        };
        if a <= 0. {
            continue;
        }
        let matched = |i: usize| {
            let b = &books[i];
            b.binary_search_by(|q| q.pair.strike.total_cmp(&strike))
                .ok()
                .and_then(|l| level(i, &b[l]))
        };
        let mut rates = (1..at.f.len())
            .filter(|&i| i != j && support[i - 1] && support[i])
            .filter_map(|i| {
                let (x, _) = matched(i - 1)?;
                let (y, _) = matched(i)?;
                (x > 0. && y > 0.).then(|| (y / x).ln() / elapsed(&at.times, i))
            })
            .collect::<Vec<_>>();
        if rates.is_empty() {
            if !support[0] {
                continue;
            }
            rates.push((at.a[0] / at.s0).ln() / at.times[0].max(1e-9));
        }
        // With two reference intervals, another cash drop can depress the lower slope.
        rates.sort_by(f64::total_cmp);
        let log_slope = rates[rates.len() / 2].min(0.);
        let mut diffs = vec![];
        let mut widths = vec![];
        for (k, &supported) in support
            .iter()
            .enumerate()
            .take((j + 3).min(at.f.len()))
            .skip(j)
        {
            if k > j && (at.times[k] - at.times[j - 1] > 0.05 || !supported) {
                break;
            }
            if let Some((b_level, v)) = matched(k) {
                let span = (at.times[k] - at.times[j - 1]).max(dt);
                diffs.push(a * (span * log_slope).exp() - b_level);
                widths.push(u.hypot(v).max(p.tick).max(0.0005 * at.s0));
            }
        }
        if !diffs.is_empty() {
            let diff = median(&mut diffs);
            let width = median(&mut widths);
            if strike >= at.f[j] {
                right_drops.push((diff, width));
            }
            drops.push((diff, width));
        }
    }
    if drops.len() < 3 {
        return crossing_drop(books, at, j).then_some(at.a[j - 1] - at.a[j]);
    }
    // Call early-exercise decay after a preceding dividend affects only ITM
    // calls (K < F), whereas a genuine cash payment shifts both wings.
    if right_drops.len() >= 2 {
        let right_jump = median(&mut right_drops.iter().map(|p| p.0).collect::<Vec<_>>());
        if right_jump <= 0. {
            return None;
        }
    }
    let jump = median(&mut drops.iter().map(|p| p.0).collect::<Vec<_>>());
    corroborated(drops).then_some(jump)
}

fn corroborated(mut drops: Vec<(f64, f64)>) -> bool {
    let jump = median(&mut drops.iter().map(|p| p.0).collect::<Vec<_>>());
    if jump <= 0. {
        return false;
    }
    let gain = |(v, w): (f64, f64), h: f64| huber(v / w) - huber((v - h) / w);
    let Some(strongest) =
        (0..drops.len()).max_by(|&a, &b| gain(drops[a], jump).total_cmp(&gain(drops[b], jump)))
    else {
        return false;
    };
    drops.swap_remove(strongest);
    let h = median(&mut drops.iter().map(|p| p.0).collect::<Vec<_>>());
    h > 0.
        && drops.iter().filter(|&&p| gain(p, h) > 0.).count() >= 2
        && drops.iter().map(|&p| gain(p, h)).sum::<f64>() > 0.5
}

fn crossings(
    chain: &PreparedChain<'_>,
    raw: &Carry,
    cfg: &AmericanFitConfig,
    books: &[Vec<Parity>],
    tick: f64,
) -> Result<(Carry, Vec<bool>, SpotAnchor)> {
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
    let mut rate_for =
        |reference| crossing_rate(chain, raw, cfg, books, &f, &support, &mut rates, reference);
    let mut rate = rate_for(chain.spot_ref);
    let discount = |j: usize, rate: f64| {
        let t = raw.times[j];
        let (lo, hi) = cfg.discount_bounds(chain.spec, t, false);
        if rate.is_finite() {
            (-rate * t).exp().clamp(lo, hi)
        } else {
            raw.d[j]
        }
    };
    let d0 = discount(0, rate);
    let front = f[0] * d0;
    let t0 = raw.times[0];
    let (ac0, _) = carry_caps(t0);
    let slack = (0.002 * front).max(4. * tick);
    let up = (cfg.max_rate * t0).exp().max(ac0);
    let plausible = |s: f64| {
        !support[0]
            || (s - front > (4. * tick).max(0.001 * s)
                && front_window_anchored(chain, &books[0], s, front, d0))
            || (front <= s * up + slack && s <= front * (0.5 * t0).exp() + slack)
    };
    let (anchor, reference) = match chain.spot_ref {
        Some(s) if n == 1 => (SpotAnchor::Fixed, Some(s)),
        Some(s) if plausible(s) => (SpotAnchor::Anchored, Some(s)),
        _ => (SpotAnchor::Unanchored, None),
    };
    // A rejected reference must not contribute to front-expiry growth.
    if reference != chain.spot_ref {
        rate = rate_for(reference);
    }
    let curve_seed = chain.rate_curve.as_ref().filter(|_| {
        anchor == SpotAnchor::Unanchored
            && (0..n).filter(|&j| precision(chain, j) >= 2.0).count() * 2 < n
    });
    let mut d = raw
        .times
        .iter()
        .enumerate()
        .map(|(j, &t)| {
            if let Some(curve) = curve_seed {
                let (lo, hi) = cfg.discount_bounds(chain.spec, t, false);
                curve.discount(t).clamp(lo, hi)
            } else {
                discount(j, rate)
            }
        })
        .collect::<Vec<_>>();
    if curve_seed.is_some() && !cfg.allow_negative_rates {
        for j in 1..d.len() {
            d[j] = d[j].min(d[j - 1]);
        }
    }
    let spot = reference.unwrap_or(if n > 1 && support[0] {
        f[0] * d[0]
    } else {
        raw.s0
    });
    let pilot = trial_carry(raw, chain, spot, f, d, vec![0.; raw.f.len()])?;
    Ok((pilot, support, anchor))
}

const MIN_GROWTH_SPAN: f64 = 1. / 365.;

fn is_declared_cash(chain: &PreparedChain<'_>, k: usize) -> bool {
    chain.expiries[k]
        .declared_dividend
        .and_then(|decl| decl.amount)
        .is_some()
}

fn has_two_wings(chain: &PreparedChain<'_>, j: usize, spot: f64) -> bool {
    [OptionKind::Call, OptionKind::Put].into_iter().all(|kind| {
        chain.rows[chain.expiries[j].rows.clone()]
            .iter()
            .filter(|r| {
                r.kind == kind
                    && kind.intrinsic(spot, r.strike) > 0.
                    && r.raw_spread().is_some()
                    && r.opposite.is_none_or(|i| chain.rows[i].bid.is_none())
            })
            .count()
            >= 2
    }) && chain.rows[chain.expiries[j].rows.clone()].iter().any(|r| {
        r.kind.intrinsic(spot, r.strike) > 0.
            && chain.rows[chain.expiries[j + 1].rows.clone()]
                .iter()
                .any(|q| q.kind == r.kind && q.strike == r.strike)
    })
}

struct InteriorDrops {
    h: Vec<f64>,
    allowed: Vec<bool>,
    selection_noise: Vec<f64>,
}

struct DropScan<'a> {
    chain: &'a PreparedChain<'a>,
    books: &'a [Vec<Parity>],
    pilot: &'a Carry,
    support: &'a [bool],
    pair_uncertainty: &'a [f64],
    anchor: SpotAnchor,
    base_uncertainty: f64,
    cfg: &'a AmericanFitConfig,
}

impl DropScan<'_> {
    fn detect(&self) -> InteriorDrops {
        let chain = self.chain;
        let books = self.books;
        let pilot = self.pilot;
        let support = self.support;
        let pair_uncertainty = self.pair_uncertainty;
        let n = pilot.f.len();
        let spot = pilot.s0;
        let mut h = vec![0_f64; n];
        let mut allowed = vec![false; n];
        let mut selection_noise = vec![0.; n];
        for j in 1..n {
            let pair_noise = pair_uncertainty[j].hypot(pair_uncertainty[j - 1]);
            let two_wings = n <= 5
                && self.anchor != SpotAnchor::Unanchored
                && pair_noise > 0.001 * spot
                && j + 1 < n
                && has_two_wings(chain, j, spot);
            let drop = pilot.a[j - 1] - pilot.a[j];
            let floor = self.base_uncertainty.max(pair_noise).max(0.10 * h[j - 1]);
            let supported_drop = !two_wings && support[j - 1] && support[j] && drop > floor;
            if supported_drop {
                if let Some(excess) = cash_evidence(chain, books, pilot, support, j) {
                    if excess > floor {
                        allowed[j] = true;
                        // Only give a strong nonzero prior when the raw forward itself drops;
                        // prepaid-only drops (H < r*F*dt) enter selection with zero prior
                        // so sparse selection can separate true payments from exercise decay.
                        let raw_drop = pilot.d[j] * (pilot.f[j - 1] - pilot.f[j]);
                        if raw_drop > floor {
                            h[j] = drop.min(excess.max(0.));
                        } else if !is_declared_cash(chain, j) {
                            selection_noise[j] = pair_noise;
                        }
                    }
                }
            }
        }
        if n >= 4 && !self.cfg.allow_negative_rates {
            for j in 1..n - 2 {
                if h[j] > 0.
                    || h[j - 1] > 0.
                    || !support[j - 1]
                    || !support[j + 1]
                    || !support[j + 2]
                {
                    continue;
                }
                if pilot.times[j + 2] - pilot.times[j - 1] > 0.05 {
                    continue;
                }
                let post = pilot.a[j + 1].midpoint(pilot.a[j + 2]);
                let drop = pilot.a[j - 1] - post;
                let floor = self.base_uncertainty.max(
                    pair_uncertainty[j - 1]
                        .hypot(pair_uncertainty[j + 1].min(pair_uncertainty[j + 2])),
                );
                if drop > floor
                    && pilot.a[j - 1] > pilot.a[j]
                    && pilot.a[j - 1] > pilot.a[j + 1]
                    && cash_evidence(chain, books, pilot, support, j)
                        .is_some_and(|excess| excess > floor)
                {
                    allowed[j] = true;
                    h[j] = drop.min(0.04 * spot);
                }
            }
        }
        InteriorDrops {
            h,
            allowed,
            selection_noise,
        }
    }
}

struct DeclaredRefutation<'a> {
    chain: &'a PreparedChain<'a>,
    books: &'a [Vec<Parity>],
    base: &'a Carry,
    base_h: &'a [f64],
    support: &'a [bool],
    endogenous_allowed: &'a [bool],
    pair_uncertainty: &'a [f64],
    anchor: SpotAnchor,
    base_uncertainty: f64,
    clean_yield_rate: f64,
    min_growth: f64,
    max_rate: f64,
    spot: f64,
    front_now: f64,
}

impl DeclaredRefutation<'_> {
    fn reopen_allowed(&self, allowed: &mut [bool]) {
        let n = self.base.f.len();
        for (j, expiry) in self.chain.expiries.iter().enumerate() {
            let Some(decl) = expiry.declared_dividend else {
                continue;
            };
            let Some(cash_amount) = decl.amount else {
                continue;
            };
            // With neither spot nor another expiry, the declaration cannot
            // independently reopen a window that lacked exercise evidence.
            if allowed[j] || (n == 1 && self.anchor == SpotAnchor::Unanchored) {
                continue;
            }
            let left_d = j.checked_sub(1).map_or(1.0, |i| self.base.d[i]);
            let d_ex = log_discount_between(left_d, self.base.d[j], decl.weight).exp();
            let pv_cap = carry_caps(self.base.times[j]).1 * self.base.s0;
            let raw_pv = cash_amount * d_ex;
            let pv_decl = if raw_pv.is_finite() {
                raw_pv.min(pv_cap)
            } else {
                pv_cap
            };
            if !self.is_refuted(j, pv_decl) {
                allowed[j] = true;
            }
        }
    }

    fn is_refuted(&self, j: usize, pv_decl: f64) -> bool {
        if j == 0 {
            if !self.support[0] || self.pair_uncertainty[0] >= 0.5 * pv_decl {
                return false;
            }
            return if self.anchor != SpotAnchor::Unanchored {
                let front_excess =
                    self.spot * (self.clean_yield_rate * self.base.times[0]).exp() - self.front_now;
                front_excess <= self.base_uncertainty.max(self.pair_uncertainty[0])
            } else {
                self.base_h[0] <= 0.0
            };
        }
        let pair_noise = self.pair_uncertainty[j].hypot(self.pair_uncertainty[j - 1]);
        if !self.support[j - 1] || !self.support[j] || pair_noise >= 0.5 * pv_decl {
            return false;
        }
        let observed_drop = self.observed_interior_drop(j);
        let floor = self
            .base_uncertainty
            .max(pair_noise)
            .max(0.10 * self.base_h[j - 1]);
        let prev_has_div = self.base_h[j - 1] > 0.0 || self.endogenous_allowed[j - 1];
        observed_drop <= floor || (prev_has_div && self.right_wing_shows_no_drop(j, floor))
    }

    fn observed_interior_drop(&self, j: usize) -> f64 {
        let n = self.base.f.len();
        let f_growth =
            |k: usize| (self.base.f[k] / self.base.f[k - 1]).ln() / elapsed(&self.base.times, k);
        let is_clean_interval = |k: usize| {
            self.support[k - 1]
                && self.support[k]
                && self.base_h[k] == 0.
                && !is_declared_cash(self.chain, k)
                && elapsed(&self.base.times, k) >= MIN_GROWTH_SPAN
        };
        let mut ref_growths: Vec<f64> = (1..n)
            .filter(|&k| k != j && k != j + 1 && is_clean_interval(k))
            .map(f_growth)
            .collect();
        if self.anchor != SpotAnchor::Unanchored
            && self.base.times[0] >= MIN_GROWTH_SPAN
            && self.support[0]
            && self.base_h[0] == 0.
            && !is_declared_cash(self.chain, 0)
        {
            ref_growths.push((self.base.f[0] / self.base.s0).ln() / self.base.times[0]);
        }
        if ref_growths.is_empty() {
            ref_growths = (1..n)
                .filter(|&k| k != j && is_clean_interval(k))
                .map(f_growth)
                .collect();
        }
        if ref_growths.is_empty() {
            return self.base.a[j - 1] - self.base.a[j];
        }
        let g = median(&mut ref_growths).clamp(self.min_growth, self.max_rate);
        let d1 = self.base.d[j]
            * (self.base.f[j - 1] * (g * elapsed(&self.base.times, j)).exp() - self.base.f[j]);
        let d2 = if j + 1 < n
            && self.support[j + 1]
            && self.base_h[j + 1] == 0.
            && !self.endogenous_allowed[j + 1]
            && self.chain.expiries[j + 1].declared_dividend.is_none()
        {
            let span = self.base.times[j + 1] - self.base.times[j - 1];
            self.base.d[j + 1] * (self.base.f[j - 1] * (g * span).exp() - self.base.f[j + 1])
        } else {
            f64::NEG_INFINITY
        };
        d1.max(d2)
    }

    // After a preceding dividend, call early-exercise decay can depress
    // ITM call parity across (j - 1, j). Check matched right-wing strikes
    // (K >= F_j, where calls are OTM); only refute when at least 2 matched
    // right-wing strikes actively show no drop above `floor`.
    fn right_wing_shows_no_drop(&self, j: usize, floor: f64) -> bool {
        let dt = elapsed(&self.base.times, j);
        let level = |idx: usize, p: &Parity| {
            let c = self.chain.rows[p.pair.call].raw_spread()?;
            let put = self.chain.rows[p.pair.put].raw_spread()?;
            Some(self.base.d[idx] * p.pair.strike + c.midpoint().value() - put.midpoint().value())
        };
        let mut right_drops: Vec<f64> = self.books[j - 1]
            .iter()
            .filter(|p| {
                p.pair.strike >= self.base.f[j]
                    && (p.pair.strike - self.base.f[j - 1]).abs() <= 0.15 * self.base.f[j - 1]
            })
            .filter_map(|p| {
                let a = level(j - 1, p)?;
                let b_idx = self.books[j]
                    .binary_search_by(|q| q.pair.strike.total_cmp(&p.pair.strike))
                    .ok()?;
                let b = level(j, &self.books[j][b_idx])?;
                Some(a * (self.clean_yield_rate * dt).exp() - b)
            })
            .collect();
        right_drops.len() >= 2 && median(&mut right_drops) <= floor
    }
}

enum ZeroRateDrift {
    Reanchor(f64),
    Rescale(f64),
}

// At the zero-rate boundary a jump can consume all of the median
// growth. Estimate drift on supported cash-free windows only.
fn zero_rate_drift(
    f: &[f64],
    d: &[f64],
    times: &[f64],
    support: &[bool],
    h: &[f64],
    anchor: SpotAnchor,
    cfg: &AmericanFitConfig,
) -> Option<ZeroRateDrift> {
    if cfg.allow_negative_rates
        || h[0] != 0.
        || !d.iter().all(|&v| v >= 1. - 1e-9)
        || !h.iter().any(|&v| v > 0.)
    {
        return None;
    }
    let mut clean = (1..f.len())
        .filter(|&j| support[j - 1] && support[j] && h[j] == 0.)
        .map(|j| (f[j] / f[j - 1]).ln() / elapsed(times, j))
        .collect::<Vec<_>>();
    if clean.is_empty() {
        return None;
    }
    let growth = median(&mut clean);
    // Without a spot reference the front crossing identifies the
    // initial prepaid level. Seed both unknowns from the same drift.
    if anchor == SpotAnchor::Unanchored && support[0] && (0. ..=cfg.max_rate).contains(&growth) {
        Some(ZeroRateDrift::Reanchor(growth))
    } else {
        Some(ZeroRateDrift::Rescale(growth.clamp(0., cfg.max_rate)))
    }
}

#[cfg(test)]
impl Seed {
    pub(super) fn anchored_with_payment(base: Carry, expiry: usize) -> Self {
        let n = base.times.len();
        let mut allowed = vec![false; n];
        allowed[expiry] = true;
        Self {
            anchor: SpotAnchor::Anchored,
            base,
            plateau: false,
            plateau_expiries: vec![false; n],
            endogenous_allowed: allowed.clone(),
            allowed,
            selection_noise: vec![0.; n],
            continuous: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeclaredDividend;
    use crate::RatePoint;
    use crate::calibrate::american::AmericanSolver;
    use crate::calibrate::american::tests::spot::chain_at_rate;
    use crate::contract::ResolvedQuoteSelection;
    use crate::engine::FitConfig;
    use crate::engine::Pipeline;
    use crate::parity::ParitySolver;
    use crate::unfold;

    #[test]
    fn ninth_pair_keeps_both_wings_across_price_units() {
        let grid = [106., 105., 104., 103., 102., 101., 99., 98., 97., 96., 95.];
        for scale in [1., 10., 0.01, 1. + 1e-15] {
            let f = 100. * scale;
            let mut strikes = grid.map(|k| k * scale);
            let count = sort_nearest(&mut strikes, 9, f, |k| (k - f).abs(), |&k| k);
            assert_eq!(count, 10);
            assert_eq!(strikes[count], 106. * scale);
        }
    }

    fn joint_seed(input: &crate::OptionChain) -> Result<Seed> {
        let config = FitConfig::default();
        let pipeline = Pipeline::new(&config);
        let cfg = pipeline.american_config();
        let listed = input.prepare()?;
        let screened =
            ParitySolver::new(&cfg.carry_config()).screen_american(&listed, cfg.quote_selection)?;
        let bounds = screened
            .carry
            .times
            .iter()
            .map(|&t| cfg.discount_bounds(screened.working.spec, t, false))
            .collect::<Vec<_>>();
        spot_seed(
            &screened.working,
            pipeline.american_seed(&screened),
            &cfg,
            &bounds,
            CashPolicy::Joint,
        )
    }

    #[test]
    fn narrow_book_uses_the_rate_curve_when_crossings_reject_spot() -> Result<()> {
        let times = [0.04, 0.1];
        let mut input = chain_at_rate(&times, 0., &[], 0.04);
        for e in &mut input.expiries {
            e.quotes.retain(|q| matches!(q.strike, 100. | 102.));
        }
        input.rate_curve = vec![RatePoint::new(0.1, 0.07)];
        assert_eq!(joint_seed(&input)?.anchor, SpotAnchor::Anchored);
        // Only the 100 call breaches. The crossing still rules out this spot.
        input.spot_ref = Some(102.5);
        let listed = input.prepare()?;
        let default_cfg = AmericanFitConfig::default();
        assert_eq!(
            ParitySolver::new(&default_cfg.carry_config())
                .screen_american(&listed, default_cfg.quote_selection)?
                .working
                .spot_ref,
            input.spot_ref
        );
        let seed = joint_seed(&input)?;
        assert_eq!(seed.anchor, SpotAnchor::Unanchored);
        assert_eq!(seed.base.d, times.map(|t| (-0.07 * t).exp()));
        input.expiries.truncate(1);
        assert_eq!(joint_seed(&input)?.anchor, SpotAnchor::Fixed);
        Ok(())
    }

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

    #[test]
    fn forward_cap_never_pushes_discounts_below_their_bounds() {
        let times = [0.1, 0.3, 0.5];
        let bounds = [(0.99, 1.), (0.97, 1.), (0.95, 1.)];
        let mut f = [140.; 3];
        let mut d = [0.9, 1.1, 0.8];
        clamp_feasible(100., &mut f, &mut d, &times, &bounds, true);
        assert_eq!(d, [0.99, 0.99, 0.95]);
        for j in 0..3 {
            assert_eq!(f[j], carry_caps(times[j]).0 * 100. / d[j]);
        }

        let mut f = [140.; 3];
        let mut d = [0.9, 1.1, 0.8];
        clamp_feasible(100., &mut f, &mut d, &times, &bounds, false);
        assert_eq!(d, [0.99, 1., 0.95]);
        assert_eq!(f, [140.; 3]);
    }

    #[test]
    fn uncorroborated_cash_declaration_on_borrow_term_keeps_continuous_seed() -> Result<()> {
        let times = [0.25, 0.50, 0.75];
        let mut input = chain_at_rate(&times, 0.025, &[], 0.04);
        input.spot_ref = None;
        for expiry in &mut input.expiries {
            for q in &mut expiry.quotes {
                if let (Some(b), Some(a)) = (q.bid, q.ask) {
                    let mid = b.midpoint(a);
                    q.bid = (mid > 0.085).then_some(mid - 0.08);
                    q.ask = Some(mid + 0.08);
                }
            }
        }
        input.declared_dividends = vec![DeclaredDividend::cash(0.28, 0.25)];
        let seed = joint_seed(&input)?;
        // `seed.base` and `seed.continuous` remain 100% market-derived even when
        // an uncorroborated cash declaration unlocks `allowed[1]`.
        assert!(seed.allowed[1], "declared window must remain allowed");
        assert!(
            seed.continuous,
            "uncorroborated declaration on continuous-borrow term must keep continuous = true"
        );
        assert_eq!(seed.base.dividend_pv_steps().unwrap(), &[0.; 3]);
        let fit = unfold(&input)?;
        let audit = fit.audit.as_ref().unwrap();
        assert!(audit.passed, "{audit:?}");
        Ok(())
    }

    #[test]
    fn zero_dte_and_stale_spot_ref_do_not_poison_declared_cash_ref_growths() -> Result<()> {
        let times = [0.0025, 0.25, 0.50];
        // A small shift survives screening, but annualizing it over less than
        // a day would make the decoy look like a real payment.
        let mut decoy = chain_at_rate(&times, 0.0, &[], 0.04);
        decoy.expiries[0]
            .quotes
            .retain(|q| (98.0..=102.0).contains(&q.strike));
        decoy.declared_dividends = vec![DeclaredDividend::cash(0.10, 1.0)];
        for (s, anchor) in [(50., SpotAnchor::Unanchored), (99.9, SpotAnchor::Anchored)] {
            decoy.spot_ref = Some(s);
            let seed = joint_seed(&decoy)?;
            assert_eq!(seed.anchor, anchor);
            assert!(!seed.allowed[1], "0DTE spot {s} unlocked a decoy window");
        }

        // Disjoint strikes keep the real dividend dependent on its declaration.
        let mut real = chain_at_rate(&times, 0.0, &[(0.35, 1.5)], 0.04);
        real.spot_ref = Some(500.0);
        real.expiries[1]
            .quotes
            .retain(|q| (q.strike.round() as i64) % 4 == 0);
        real.expiries[2]
            .quotes
            .retain(|q| (q.strike.round() as i64) % 4 == 2);
        real.declared_dividends = vec![DeclaredDividend::cash(0.35, 1.5)];
        let real_seed = joint_seed(&real)?;
        assert_eq!(real_seed.base.dividend_pv_steps().unwrap()[2], 0.0);
        assert!(
            real_seed.allowed[2],
            "stale high spot_ref on 0DTE front must not falsely refute real declared dividend"
        );
        let fit = unfold(&real)?;
        let audit = fit.audit.as_ref().unwrap();
        assert!(audit.passed, "{audit:?}");
        Ok(())
    }

    #[test]
    fn disjoint_strikes_on_last_expiry_after_preceding_dividend_keeps_allowed() -> Result<()> {
        let times = [0.25, 0.50, 0.75];
        let mut input = chain_at_rate(&times, 0.0, &[(0.35, 2.0), (0.62, 1.5)], 0.04);
        // Make expiry 1 (strikes mod 4 == 0) and expiry 2 (strikes mod 4 == 2)
        // completely disjoint so `j == n - 1` has 0 matched strikes with `j - 1`;
        // `eep_decay_only` must not lock out window 2.
        input.expiries[1]
            .quotes
            .retain(|q| (q.strike.round() as i64) % 4 == 0);
        input.expiries[2]
            .quotes
            .retain(|q| (q.strike.round() as i64) % 4 == 2);
        input.declared_dividends = vec![
            DeclaredDividend::cash(0.35, 2.0),
            DeclaredDividend::cash(0.62, 1.5),
        ];
        let seed = joint_seed(&input)?;
        assert!(seed.allowed[1], "preceding dividend window must be allowed");
        assert!(
            seed.allowed[2],
            "disjoint strikes on last expiry must not falsely trigger eep_decay_only"
        );
        Ok(())
    }

    #[test]
    fn no_payments_policy_clears_plateau_and_converges_without_dividends() -> Result<()> {
        let books = [(0.25, -0.5), (0.5, 0.0), (0.75, 0.0)].map(|(maturity, extra)| {
            let mut quotes = vec![
                crate::Quote::call(100.0, 4.0, 5.0),
                crate::Quote::put(100.0, 4.0, 5.0),
            ];
            for (strike, mid) in [(80.0, 20.8 + extra), (90.0, 10.9 + extra)] {
                quotes.push(crate::Quote::call(strike, mid - 0.01, mid + 0.01));
                quotes.push(crate::Quote::put(200.0 - strike, mid - 0.01, mid + 0.01));
            }
            crate::ExpiryQuotes::new(maturity, quotes)
        });
        let mut input = crate::OptionChain::new(
            crate::ContractSpec::linear_spot(crate::ExerciseStyle::American),
            0.01,
            books.into(),
        );
        input.spot_ref = Some(100.0);

        let config = FitConfig::default();
        let pipeline = Pipeline::new(&config);
        let cfg = pipeline.american_config();
        let listed = input.prepare()?;
        let screened =
            ParitySolver::new(&cfg.carry_config()).screen_american(&listed, cfg.quote_selection)?;
        let bounds = screened
            .carry
            .times
            .iter()
            .map(|&t| cfg.discount_bounds(screened.working.spec, t, false))
            .collect::<Vec<_>>();

        // Control: Joint policy detects the early-exercise plateau and opens a cash window.
        let joint_seed = spot_seed(
            &screened.working,
            pipeline.american_seed(&screened),
            &cfg,
            &bounds,
            CashPolicy::Joint,
        )?;
        assert!(joint_seed.plateau, "control chain must trigger plateau");
        assert!(
            joint_seed.allowed.iter().any(|&flag| flag),
            "control chain must open a discrete cash window"
        );

        // NoPayments policy must suppress plateau, disallow all cash windows, stay continuous,
        // and produce an audit-passing surface with zero dividends.
        let smooth_seed = spot_seed(
            &screened.working,
            pipeline.american_seed(&screened),
            &cfg,
            &bounds,
            CashPolicy::NoPayments,
        )?;
        assert!(!smooth_seed.plateau);
        assert!(smooth_seed.plateau_expiries.iter().all(|&flag| !flag));
        assert!(smooth_seed.allowed.iter().all(|&flag| !flag));
        assert!(smooth_seed.continuous);
        assert_eq!(smooth_seed.base.dividend_pv_steps().unwrap(), &[0.; 3]);

        let selection = vec![ResolvedQuoteSelection::All; screened.working.expiries.len()];
        let solved = AmericanSolver::new(&cfg).fit(
            &listed,
            &screened.working,
            pipeline.american_seed(&screened),
            &selection,
            None,
            CashPolicy::NoPayments,
        )?;
        let surface = crate::Surface::from_test_fit(solved.surface, cfg.american.min_tree_steps);
        assert!(surface.carry().dividends().unwrap().is_empty());
        let audit = crate::audit_surface(&surface, Some(&input), 1e-4, 0.0)?;
        assert!(audit.passed, "{audit:?}");
        Ok(())
    }
}
