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

// Estimate a starting slope without assuming an annual interest rate.
// Local forward growth includes dividend jumps. Use a median and allow
// the long-end cross-strike slope to corroborate faster growth. A single
// high adjacent growth observation cannot set this estimate.
fn crossing_rate(chain: &PreparedChain<'_>, base: &CarryCurve, cfg: &FitConfig, f: &[f64]) -> f64 {
    let n = f.len();
    let d = &base.d;
    let mut rates = d
        .iter()
        .zip(&base.times)
        .map(|(v, t)| -v.ln() / t)
        .collect::<Vec<_>>();
    let mut growth = f
        .windows(2)
        .zip(base.times.windows(2))
        .map(|(p, t)| (p[1] / p[0]).ln() / (t[1] - t[0]))
        .collect::<Vec<_>>();

    let mut rate = if n > 5 {
        median(&mut growth).clamp(0., cfg.carry.max_rate)
    } else {
        median(&mut rates).max(0.)
    };
    if rate < 1e-9 {
        rate = 0.;
    }
    // A robust estimate of the discount visible at the crossing,
    // using only near-ATM strikes of the longest tenor.
    if n > 5 {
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
            let implied = -median(&mut slopes).max(0.01).ln() / base.times[j];
            if implied > rate && implied < cfg.carry.max_rate {
                let high = growth[growth.len() - 2];
                rate = if high > implied && high < 1.5 * implied {
                    high.min(cfg.carry.max_rate)
                } else {
                    implied
                };
            }
        }
    }

    rate
}

// Before the first expiry there is no preceding crossing. Estimate the
// immediate call exercise level and the post-payment put exercise level
// from opposite strike plateaus. Require a gap even at executable bids,
// after allowing for financing. These are starting values only.
fn front_window(chain: &PreparedChain<'_>, forward: f64, financing: f64) -> Option<(f64, f64)> {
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
                    r.strike + sign * r.bid?.value(),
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
        (mad <= (mid - bid).abs() + local_tick(chain, 0)).then_some((bid, mid))
    };
    if let (Some((lower, s)), Some((upper, p))) = (edge(OptionKind::Call), edge(OptionKind::Put)) {
        let gap = lower - upper;
        if gap > (financing * s).max(local_tick(chain, 0))
            && p > 0.
            && s - p > 0.0005 * s
            && (p - forward).abs() < s - p
        {
            return Some((s, p));
        }
    }
    None
}

fn valid_level(value: f64) -> bool {
    value.is_finite() && value > 0.
}

pub(super) fn seed(
    chain: &PreparedChain<'_>,
    base: &CarryCurve,
    cfg: &FitConfig,
) -> Result<CarryCurve> {
    if base.dividends.is_none() {
        // Seed the published delivery curve independently of how
        // neighbouring deliveries are interleaved. Retain raw parity
        // estimates when the publication lacks consensus.
        let mut f = base.f.clone();
        let d = base.d.clone();
        for g in chain.calendar.groups() {
            let prices = g
                .expiries()
                .iter()
                .filter_map(|&j| {
                    let CarrySource::JointFit {
                        public_forward_weight: Some(w),
                        ..
                    } = base.sources()[j]
                    else {
                        return None;
                    };
                    chain.expiries[j].public_forward.filter(|_| w > 0.)
                })
                .collect::<Vec<_>>();
            if let Some(&price) = prices.first() {
                if valid_level(price)
                    && prices.iter().all(|v| *v == price)
                    && g.expiries()
                        .iter()
                        .all(|&j| (f[j] - price).abs() <= local_tick(chain, j))
                {
                    for &j in g.expiries() {
                        f[j] = price;
                    }
                }
            }
        }
        return base.trial(chain, base.s0, f, d, vec![]);
    }
    let n = base.f.len();
    let mut f = base.f.clone();
    let mut d = base.d.clone();
    let mut h = vec![0.; n];
    let mut spot = chain.spot_ref.unwrap_or(base.s0);
    let mut support = vec![false; n];
    let mut uncertainty = vec![0.; n];
    if n == 1 && chain.spot_ref.is_some() && chain.pairs[0].len() == 1 {
        h[0] = base.dividend_pv_steps().unwrap()[0];
    }
    for j in 0..n {
        let mut centres = chain.pairs[j]
            .iter()
            .filter_map(|p| {
                let a = &chain.rows[p.call];
                let b = &chain.rows[p.put];
                let diff = a.raw_spread()?.midpoint().value() - b.raw_spread()?.midpoint().value();
                Some((
                    (a.strike - base.f[j]).abs(),
                    a.strike + diff,
                    a.strike,
                    a.raw_spread()?.width() + b.raw_spread()?.width(),
                ))
            })
            .collect::<Vec<_>>();
        centres.sort_by(|a, b| a.0.total_cmp(&b.0));
        if centres.len() >= 3 {
            centres.truncate(9);
            // Repeated median local regression resists adjacent poisoned strikes.
            let mut slopes = centres
                .iter()
                .map(|a| {
                    median(
                        &mut centres
                            .iter()
                            .filter(|b| b.2 != a.2)
                            .map(|b| (b.1 - a.1) / (b.2 - a.2))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>();
            let slope = median(&mut slopes).clamp(-0.3, 0.3);
            let centre = median(
                &mut centres
                    .iter()
                    .map(|p| (p.1 - slope * p.2) / (1. - slope))
                    .collect::<Vec<_>>(),
            );
            if !valid_level(centre) {
                continue;
            }
            let mut crossing = centre;
            let mut clean = centres
                .iter()
                .filter(|p| {
                    (p.1 - centre - slope * (p.2 - centre)).abs()
                        < 0.002 * centre + 3. * local_tick(chain, j)
                })
                .collect::<Vec<_>>();
            clean.sort_by(|a, b| a.2.total_cmp(&b.2));
            if centres.len() > 3 {
                crossing = clean
                    .windows(2)
                    .find_map(|w| {
                        let (a, b) = (w[0], w[1]);
                        let (x, y) = (a.1 - a.2, b.1 - b.2);
                        if x >= 0. && y < 0. {
                            Some(a.2 + x * (b.2 - a.2) / (x - y))
                        } else {
                            None
                        }
                    })
                    .unwrap_or(centre);
                // For an isolated missing centre use the local quadratic
                // interpolant, so a convex parity curve need not be replaced
                // by a long chord over the rejected strike.
                clean.sort_by(|a, b| a.0.total_cmp(&b.0));
                if clean.len() >= 4
                    && centres
                        .iter()
                        .any(|p| p.0 < clean[0].0 && (p.1 - centre).abs() > 0.005 * centre)
                {
                    let z = crossing;
                    let nodes = &clean[..3];
                    let estimate = nodes
                        .iter()
                        .map(|p| {
                            p.1 * nodes
                                .iter()
                                .filter(|q| q.2 != p.2)
                                .map(|q| (z - q.2) / (p.2 - q.2))
                                .product::<f64>()
                        })
                        .sum::<f64>();
                    if (estimate - z).abs() < local_tick(chain, j) {
                        crossing = estimate;
                    }
                }
            }
            if valid_level(crossing) {
                f[j] = crossing;
                support[j] = true;
                uncertainty[j] =
                    0.5 * median(&mut centres.iter().take(5).map(|p| p.3).collect::<Vec<_>>());
            }
        }
    }
    // Use the term slope of the raw book for a common initial rate.
    if n > 1 && !cfg.carry.allow_negative_rates {
        let rate = crossing_rate(chain, base, cfg, &f);
        for (discount, &time) in d.iter_mut().zip(&base.times) {
            *discount = (-rate * time).exp();
        }
    }
    let crossings = f.clone();
    // In a negative-rate market a gradual decline of the crossing is
    // ordinary financing. Look for discontinuities relative to that trend.
    let mut drift_floor = 0.;
    if n >= 3 && cfg.carry.allow_negative_rates {
        let mut changes = f
            .windows(2)
            .zip(base.times.windows(2))
            .filter_map(|(p, t)| {
                let dt = t[1] - t[0];
                (dt > 0.).then(|| (p[1] / p[0]).ln() / dt)
            })
            .collect::<Vec<_>>();
        if changes.len() >= 2 {
            drift_floor = median(&mut changes).min(0.);
            if drift_floor < 0. {
                for (j, &t) in base.times.iter().enumerate() {
                    let (lo, hi) = cfg.carry.discount_bounds(chain.spec, t, false);
                    d[j] = (-drift_floor * t).exp().clamp(lo, hi);
                }
            }
        }
    }
    // A reference that disagrees with the whole front book by more
    // than its executable uncertainty plus admissible carry can be stale.
    let reference_gap = (spot - f[0]).abs();
    if support[0]
        && n > 1
        && (chain.spot_ref.is_none()
            || reference_gap > uncertainty[0] + spot * cfg.carry.max_rate * base.times[0])
    {
        let implied = f[0] * d[0];
        if valid_level(implied) {
            spot = implied;
        }
    }
    crate::validation::positive("seed spot", spot)?;
    let max_drift = 0.08 * spot;
    // A downward shift in the crossing despite positive drift is
    // independent of an isolated ITM wing. Require live paired centres.
    for j in 1..n {
        let dt = base.times[j] - base.times[j - 1];
        let two_wings = [OptionKind::Call, OptionKind::Put].into_iter().all(|kind| {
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
        });
        if !(two_wings
            && chain.spot_ref.is_some()
            && j + 1 < n
            && chain.rows[chain.expiries[j].rows.clone()].iter().any(|r| {
                r.kind.intrinsic(spot, r.strike) > 0.
                    && chain.rows[chain.expiries[j + 1].rows.clone()]
                        .iter()
                        .any(|q| q.kind == r.kind && q.strike == r.strike)
            }))
            && support[j]
            && support[j - 1]
            && f[j - 1] * (drift_floor * dt).exp() - f[j]
                > (0.0005 * spot).max(uncertainty[j].hypot(uncertainty[j - 1]))
        {
            let drift = if j + 1 < n {
                (f[j + 1] - f[j]) / (base.times[j + 1] - base.times[j])
            } else {
                0.
            };
            h[j] = ((f[j - 1] - f[j] + dt * drift.clamp(0., max_drift)) * d[j]).min(0.04 * spot);
        }
    }
    if n >= 4 && chain.spot_ref.is_none() && !cfg.carry.allow_negative_rates {
        for j in 1..n - 2 {
            if !support[j - 1] || !support[j] || !support[j + 1] || !support[j + 2] {
                continue;
            }
            let span = base.times[j + 2] - base.times[j - 1];
            if span > 0.05 || h[j - 1] > 0. {
                continue;
            }
            // Confirm a persistent step independently of the first
            // affected expiry. Interpolate the post-step crossing from
            // later expiries when the first book has little precision.
            let post = f[j + 1].midpoint(f[j + 2]);
            let drop = (f[j - 1] - post) * d[j];
            let u = uncertainty[j - 1].hypot(uncertainty[j + 1].min(uncertainty[j + 2]));
            if drop > u.max(0.0005 * spot) && f[j - 1] > f[j] && f[j - 1] > f[j + 1] {
                h[j] = drop.min(0.04 * spot);
                let precision = precision(chain, j);
                let refined = (precision * f[j] + post) / (1. + precision);
                if valid_level(refined) {
                    f[j] = refined;
                }
            }
        }
    }
    if n > 1 && support[0] && !cfg.carry.allow_negative_rates {
        if let Some((before, after)) = front_window(chain, f[0], cfg.carry.max_rate * base.times[0])
        {
            let forward = after / d[0];
            if valid_level(before) && valid_level(forward) {
                spot = before;
                h[0] = before - after;
                f[0] = forward;
            }
        }
    }
    // A front exercise plateau gives an independent post-payment
    // level. Reject a second near-term cash step when it only reverses
    // an isolated spike in the previous crossing.
    if h[0] > 0. && chain.spot_ref.is_none() {
        for j in 2..n {
            if base.times[j] - base.times[j - 2] <= 0.05
                && f[j - 2] - f[j] <= uncertainty[j].hypot(uncertainty[j - 2])
            {
                h[j] = 0.;
            }
        }
    }
    for (j, discount, pv) in CarryCurve::plateaus(chain, &cfg.carry)? {
        let rate = (-discount.ln() / base.times[j].midpoint(base.times[j - 1]))
            .clamp(0., cfg.carry.max_rate);
        for (i, t) in base.times.iter().enumerate() {
            d[i] = (-rate * t).exp();
        }
        h[j] = pv;
    }
    let mut total = 0.;
    for j in 0..n {
        let (a_cap, h_cap) = CarryCurve::caps(base.times[j]);
        h[j] = h[j].min((h_cap * spot - total).max(0.));
        total += h[j];
        if !cfg.carry.allow_negative_rates {
            f[j] = f[j].min(a_cap * spot / d[j]);
        }
    }
    if n >= 3 && chain.spot_ref.is_none() {
        let pilot = base.trial(chain, spot, f.clone(), d.clone(), h.clone())?;
        for (j, payment) in h.iter_mut().enumerate().skip(1) {
            if *payment > 0. && !cash_evidence(chain, &pilot, j) {
                *payment = 0.;
            }
        }
    }
    if supported_term(chain, base)
        && !cfg.carry.allow_negative_rates
        && h[0] == 0.
        && cfg.carry.max_rate > 0.
    {
        // Penalize deviations from smooth drift in units of observed
        // crossing dispersion. Apply the cumulative cap to the new seed too.
        let mut total = 0.;
        let rates = (1..n)
            .map(|j| (crossings[j] / crossings[j - 1]).ln() / (base.times[j] - base.times[j - 1]))
            .collect::<Vec<_>>();
        let slope = median(&mut rates.clone());
        let scatter = median(&mut rates.iter().map(|r| (r - slope).abs()).collect::<Vec<_>>());
        for j in 1..n {
            let dt = base.times[j] - base.times[j - 1];
            let drop = (crossings[j - 1] * (dt * slope).exp() - crossings[j]) * d[j];
            let floor = uncertainty[j]
                .hypot(uncertainty[j - 1])
                .max(4. * local_tick(chain, j));
            h[j] = if drop > floor.max(3. * scatter * dt * spot) {
                drop.min((spot * CarryCurve::caps(base.times[j]).1 - total).max(0.))
            } else {
                0.
            };
            total += h[j];
        }
    }
    base.trial(chain, spot, f, d, h)
}

#[test]
fn corroborated_growth_respects_the_configured_rate_limit() -> crate::Result<()> {
    use crate::ContractSpec;
    use crate::ExerciseStyle::American;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::Quote;

    let mut cfg = FitConfig::default();
    cfg.american.solver = crate::AmericanSolver::Direct;
    cfg.carry.max_rate = 0.15;
    // The long-end slope implies 12%, above the median growth of 4%.
    // The second-highest growth can lift the seed only up to the rate limit.
    for (high, expected) in [(0.14, 0.14), (0.16, 0.15)] {
        let mut forward = 100.;
        let expiries = [0., 0.02, 0.03, 0.04, high, 0.18]
            .into_iter()
            .enumerate()
            .map(|(i, growth)| {
                let t = (i + 1) as f64 / 10.;
                forward *= f64::exp(growth / 10.);
                let discount = (-0.12 * t).exp();
                let quotes = (-3..=3)
                    .flat_map(|offset| {
                        let k = forward + f64::from(offset);
                        let gap = 0.5 * discount * f64::from(offset);
                        [
                            Quote::call(k, 4.99 - gap, 5.01 - gap),
                            Quote::put(k, 4.99 + gap, 5.01 + gap),
                        ]
                    })
                    .collect();
                ExpiryQuotes::new(t, quotes)
            })
            .collect();
        let input = OptionChain::new(ContractSpec::linear_spot(American), 0.01, expiries);
        let chain = input.prepare()?;
        let base = crate::carry::estimate_carry(&chain, None, &cfg.carry)?;
        let carry = seed(&chain, &base, &cfg)?;
        for &rate in carry.zero_rates().unwrap() {
            approx::assert_abs_diff_eq!(rate, expected, epsilon = 1e-10);
        }
    }
    Ok(())
}
