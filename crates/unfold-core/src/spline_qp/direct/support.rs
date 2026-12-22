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

// A bid above several same-right vertical upper bounds cannot provide
// reliable carry evidence. Retain its ask and every original audit row.
pub(crate) fn supported_book<'a>(chain: &PreparedChain<'a>) -> Option<PreparedChain<'a>> {
    let mut suspect = Vec::new();
    if chain.spot_ref.is_some() {
        return None;
    }
    for group in chain.calendar.groups() {
        if group.expiries().len() < 2 {
            continue;
        }
        for &j in group.expiries() {
            suspect.extend(suspect_bids(chain, j));
        }
    }
    if suspect.is_empty() {
        return None;
    }
    let mut copy = chain.delivery_block(&(0..chain.expiries.len()).collect::<Vec<_>>());
    for i in suspect {
        copy.rows[i].bid = None;
        copy.rows[i].rejected_bid = true;
        if let Some(o) = copy.rows[i].opposite {
            copy.rows[o].opposite = None;
            copy.rows[i].opposite = None;
        }
    }
    for pairs in &mut copy.pairs {
        pairs.retain(|p| copy.rows[p.call].opposite.is_some());
    }
    Some(copy)
}

fn suspect_bids(chain: &PreparedChain<'_>, j: usize) -> impl Iterator<Item = usize> {
    let e = &chain.expiries[j];
    e.rows.clone().filter(move |&i| {
        let r = &chain.rows[i];
        let Some(s) = r.raw_spread() else {
            return false;
        };
        let mut upper = [f64::INFINITY; 2];
        let mut left = None;
        let mut right = None;
        for q in &chain.rows[e.rows.clone()] {
            if q.kind != r.kind || q.strike == r.strike {
                continue;
            }
            let Some(a) = q.ask else { continue };
            let dk = q.strike - r.strike;
            let v = a.value() + (if q.kind == OptionKind::Call { dk } else { -dk }).max(0.);
            if v < upper[0] {
                upper = [v, upper[0]]
            } else {
                upper[1] = upper[1].min(v)
            }
            let side = if dk < 0. { &mut left } else { &mut right };
            if side.is_none_or(|(d, _): (f64, f64)| d > dk.abs()) {
                *side = Some((dk.abs(), a.value()));
            }
        }
        let chord = if let (Some((a, x)), Some((b, y))) = (left, right) {
            (x * b + y * a) / (a + b)
        } else {
            f64::INFINITY
        };
        let tol = 4. * r.tick + s.width();
        s.bid.value() > upper[1].min(chord) + tol
    })
}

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
pub(super) fn local_tick(chain: &PreparedChain<'_>, j: usize) -> f64 {
    chain.rows[chain.expiries[j].rows.clone()]
        .iter()
        .map(|r| r.tick)
        .fold(f64::INFINITY, f64::min)
}

// Local linear contrast of K+C-P. Exercise may bend the trend,
// so estimate both its slope and scatter without the target strike.
pub(in crate::spline_qp) fn contrast(chain: &PreparedChain<'_>, j: usize) -> Vec<f64> {
    let range = chain.expiries[j].rows.clone();
    let mut scores = vec![0.; range.len()];
    let pairs = chain.pairs[j]
        .iter()
        .filter_map(|p| {
            let a = chain.rows[p.call].raw_spread()?;
            let b = chain.rows[p.put].raw_spread()?;
            Some((
                p,
                p.strike + a.midpoint().value() - b.midpoint().value(),
                a.width().hypot(b.width()),
            ))
        })
        .collect::<Vec<_>>();
    if pairs.len() < 6 {
        return scores;
    }
    for (l, &(p, y, w)) in pairs.iter().enumerate() {
        let near = pairs[l.saturating_sub(5)..(l + 6).min(pairs.len())]
            .iter()
            .filter(|q| q.0.strike != p.strike)
            .collect::<Vec<_>>();
        let slope = median(
            &mut near
                .iter()
                .map(|a| {
                    median(
                        &mut near
                            .iter()
                            .filter(|b| a.0.strike != b.0.strike)
                            .map(|b| (a.1 - b.1) / (a.0.strike - b.0.strike))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>(),
        );
        let mut preds = near
            .iter()
            .map(|q| q.1 + slope * (p.strike - q.0.strike))
            .collect::<Vec<_>>();
        let centre = median(&mut preds);
        let scatter = median(&mut preds.iter().map(|v| (v - centre).abs()).collect::<Vec<_>>());
        let scale = (3. * scatter)
            .hypot(w)
            .hypot(2. * chain.pair_tick(*p))
            .hypot(0.0005 * p.strike);
        let score = ((y - centre).abs() / scale - 1.).max(0.);
        for i in [p.call, p.put] {
            scores[i - range.start] = score;
        }
    }
    scores
}

// With a well-observed crossing on both sides of every tenor, separate
// smooth carry from sparse level changes using the median log slope.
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

// Corroborate a new window with near-ATM raw pairs in both books.
// Re-evaluate at the current discounts after every accepted step.
pub(super) fn prior_event(at: &CarryCurve, j: usize) -> bool {
    at.dividend_pv_steps()
        .is_some_and(|h| h[j] > 0. || j > 0 && h[j - 1] > 0.)
}
pub(super) fn supported_drop(chain: &PreparedChain<'_>, at: &CarryCurve, j: usize) -> bool {
    if j == 0 || at.dividends.is_none() {
        return false;
    }
    // A rejected early exercise plateau is not independent evidence for
    // cash. Require multiple complete near-forward verticals on both wings.
    for i in [j - 1, j] {
        for side in [-1., 1.] {
            if chain.pairs[i]
                .iter()
                .filter(|p| {
                    let x = (p.strike / at.f[i] - 1.) * side;
                    x > 0.
                        && x < 0.08
                        && chain.rows[p.call].raw_spread().is_some()
                        && chain.rows[p.put].raw_spread().is_some()
                })
                .count()
                < 4
            {
                return false;
            }
        }
    }
    let estimate = |i: usize| {
        let mut a = chain.pairs[i]
            .iter()
            .filter_map(|p| {
                let c = chain.rows[p.call].raw_spread()?;
                let put = chain.rows[p.put].raw_spread()?;
                Some((
                    (p.strike - at.f[i]).abs(),
                    p.strike * at.d[i] + c.midpoint().value() - put.midpoint().value(),
                    (c.width() + put.width()) / 2.,
                ))
            })
            .collect::<Vec<_>>();
        a.sort_by(|a, b| a.0.total_cmp(&b.0));
        a.truncate(7);
        if a.len() < 6 || !a.iter().any(|q| q.0 < 0.015 * at.f[i]) {
            return None;
        }
        let pv = median(&mut a.iter().map(|q| q.1).collect::<Vec<_>>());
        let uncertainty = median(&mut a.iter().map(|q| (q.1 - pv).abs() + q.2).collect::<Vec<_>>());
        Some((pv, uncertainty))
    };
    if let (Some((a, u)), Some((b, v))) = (estimate(j - 1), estimate(j)) {
        a - b > (u + v).max(0.0005 * at.s0) && at.a[j - 1] - at.a[j] > u.hypot(v)
    } else {
        false
    }
}
// On very broad books an interval can contain nearly every admissible
// discount. Estimate the common slope from separated strikes. The
// median limits the influence of a single displaced quoted midpoint.
pub(super) fn broad_slope(chain: &PreparedChain<'_>, j: usize, scale: f64) -> Option<(f64, f64)> {
    let mut slopes = vec![];
    let pairs = chain.pairs[j]
        .iter()
        .filter_map(|p| {
            let call = chain.rows[p.call].raw_spread()?;
            let put = chain.rows[p.put].raw_spread()?;
            Some((
                p.strike,
                call.midpoint().value() - put.midpoint().value(),
                call.width() + put.width(),
            ))
        })
        .collect::<Vec<_>>();
    let mut widths = pairs.iter().map(|p| p.2 / scale).collect::<Vec<_>>();
    let uncertainty = if pairs.len() > 4 {
        median(&mut widths)
    } else {
        0.
    };
    if uncertainty > 0.01 {
        for p in &pairs {
            for q in &pairs {
                if q.0 - p.0 > scale * 0.1 {
                    slopes.push((p.1 - q.1) / (q.0 - p.0));
                }
            }
        }
    }

    (slopes.len() > 5).then(|| (median(&mut slopes), uncertainty))
}

// Use the long-book term estimator's support requirement. With no
// independent price observation, executable intervals across maturities
// have to identify the underlying as well as the smile.
pub(super) fn unanchored_term(chain: &PreparedChain<'_>, j: usize) -> bool {
    chain.expiries.len() > 5
        && chain.spot_ref.is_none()
        && chain.expiries[j].public_forward.is_none()
}

// The crossing pilot is resolved only to one basis point. Give its
// incremental regularizer full weight while this fits within a tick,
// taper over one tick, and leave finer markets to the executable rows.
// In particular, a tiny tick must not imply a precise rate estimate.
pub(super) fn pilot_support(unit: f64, base: &CarryCurve) -> f64 {
    (2. - base.s0 * 1e-4 / unit).clamp(0., 1.)
}

// Compare the two neighbouring executable parity books under smooth
// financing and a single cash jump. Match strikes so that exercise bias
// common to both maturities cancels to first order. Each strike votes once.
pub(super) fn cash_evidence(chain: &PreparedChain<'_>, at: &CarryCurve, j: usize) -> bool {
    if j == 0 {
        return true;
    }
    let dt = at.times[j] - at.times[j - 1];
    let mut slopes = (1..at.f.len())
        .filter(|&k| k != j)
        .map(|k| (at.a[k] / at.a[k - 1]).ln() / (at.times[k] - at.times[k - 1]))
        .collect::<Vec<_>>();
    let growth = if slopes.is_empty() {
        1.
    } else {
        (dt * median(&mut slopes).min(0.)).exp()
    };
    let level = |k: usize, p: &crate::chain::StrikePair| {
        let a = chain.rows[p.call].raw_spread()?;
        let b = chain.rows[p.put].raw_spread()?;
        Some((
            at.d[k] * p.strike + a.midpoint().value() - b.midpoint().value(),
            (a.width() + b.width()) * 0.5,
        ))
    };
    let mut obs = vec![];
    // Collapse repeated post-window observations at the same
    // strike before testing deletion. Do not count them as extra votes.
    for p in &chain.pairs[j - 1] {
        if (p.strike - at.f[j - 1]).abs() > 0.08 * at.f[j - 1] {
            continue;
        }
        let Some((a, u)) = level(j - 1, p) else {
            continue;
        };
        let mut diffs = vec![];
        let mut widths = vec![];
        for k in j..(j + 3).min(at.f.len()) {
            if k > j && at.times[k] - at.times[j - 1] > 0.05 {
                break;
            }
            let Some(q) = chain.pairs[k].iter().find(|q| q.strike == p.strike) else {
                continue;
            };
            if let Some((b, v)) = level(k, q) {
                diffs.push(growth.powf((at.times[k] - at.times[j - 1]) / dt) * a - b);
                widths.push(u.hypot(v).max(chain.pair_tick(*p)));
            }
        }
        if !diffs.is_empty() {
            obs.push((median(&mut diffs), median(&mut widths)));
        }
    }
    if obs.len() < 3 {
        return false;
    }
    let jump = median(&mut obs.iter().map(|r| r.0).collect::<Vec<_>>());
    if jump <= 0. {
        return false;
    }
    let gain = |(x, u): (f64, f64), h: f64| huber(x / u) - huber((x - h) / u);
    let strongest = obs
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| gain(**a, jump).total_cmp(&gain(**b, jump)))
        .unwrap()
        .0;
    obs.swap_remove(strongest);
    let h = median(&mut obs.iter().map(|r| r.0).collect::<Vec<_>>());
    h > 0.
        && obs.iter().filter(|&&p| gain(p, h) > 0.).count() >= 2
        && obs.iter().map(|&p| gain(p, h)).sum::<f64>() > 0.5
}
