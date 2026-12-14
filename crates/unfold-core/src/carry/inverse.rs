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

//! Inverse premiums satisfy C - P = 1 - K/F. In θ = 1/F each two-sided
//! pair gives a linear interval, and no discount factor needs to be fitted.

use exn::bail;

use super::CarryCurve;
use super::CarrySource;
use crate::chain::PreparedChain;
use crate::chain::StrikePair;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::interpolation::interp_clamped;
use crate::statistics::median;

pub(super) fn estimate(
    chain: &PreparedChain<'_>,
    expiries: Vec<Option<String>>,
    times: Vec<f64>,
) -> Result<CarryCurve> {
    let n = times.len();
    let mut forwards = vec![f64::NAN; n];
    let mut conflicts = vec![0.0; n];
    let mut sources = vec![CarrySource::SpotReference; n];

    for (j, expiry) in chain.expiries.iter().enumerate() {
        if let Some(forward) = expiry.public_forward {
            forwards[j] = forward;
            sources[j] = CarrySource::PublicForward;
            continue;
        }
        let bounds: Vec<_> = chain.pairs[j]
            .iter()
            .filter_map(|&pair| Bound::from_pair(chain, pair))
            .collect();
        if !bounds.is_empty() {
            let (theta, conflict_ticks) = fit_reciprocal(bounds);
            forwards[j] = 1.0 / theta.max(1e-12);
            conflicts[j] = conflict_ticks;
            sources[j] = CarrySource::InverseParity;
        }
    }
    fill_missing(&times, &mut forwards, &mut sources, chain.spot_ref)?;

    // D = 1 is the pricing convention. The public curve leaves unidentifiable
    // rates and discounts absent.
    let s0 = chain.spot_ref.unwrap_or(forwards[0]);
    let yields: Vec<_> = forwards
        .iter()
        .zip(&times)
        .map(|(&forward, &t)| -(forward / s0).max(1e-12).ln() / t.max(1e-8))
        .collect();
    Ok(CarryCurve {
        deliveries: vec![None; n],
        calendar: chain.calendar.clone(),
        expiries,
        times,
        d: vec![1.0; n],
        a: forwards.clone(),
        f: forwards,
        r: vec![0.0; n],
        q: yields.clone(),
        q_cont: yields,
        s0,
        parity_conflict_ticks: conflicts,
        parity_reliability: Vec::new(),
        dividends: None,
        spec: chain.spec,
        spot: chain.spot_ref,
        sources,
    })
}

#[derive(Clone, Copy)]
struct Bound {
    strike: f64,
    pair_tick: f64,
    lower: f64,
    upper: f64,
    midpoint: f64,
    weight: f64,
}

impl Bound {
    fn from_pair(chain: &PreparedChain<'_>, pair: StrikePair) -> Option<Self> {
        let call = chain.raw_spread(pair.call);
        let put = chain.raw_spread(pair.put);
        let difference = call.minus(put);
        let lower = ((1.0 - difference.ask) / pair.strike).max(1e-12);
        let upper = (1.0 - difference.bid) / pair.strike;
        if upper <= 0.0 {
            return None;
        }

        let pair_tick = chain.pair_tick(pair);
        let width = difference.width().max(pair_tick);
        let gap = (call.midpoint().value() - put.midpoint().value()).abs();
        Some(Self {
            strike: pair.strike,
            pair_tick,
            lower,
            upper,
            midpoint: 0.5 * (lower + upper),
            weight: (-4.0 * gap * gap).exp() / width,
        })
    }

    fn distance(&self, theta: f64) -> f64 {
        (self.lower - theta).max(theta - self.upper).max(0.0)
    }
}

/// Return 1/F and the largest required relaxation per leg in ticks.
fn fit_reciprocal(mut bounds: Vec<Bound>) -> (f64, f64) {
    let mut midpoints: Vec<_> = bounds.iter().map(|b| b.midpoint).collect();
    let initial = median(&mut midpoints);
    let forward = 1.0 / initial.max(1e-12);
    let near = |b: &Bound| (b.strike / forward).ln().abs() <= 0.45;
    if bounds.iter().filter(|b| near(b)).take(2).count() == 2 {
        bounds.retain(near);
    }
    let mut weights: Vec<_> = bounds.iter().map(|b| b.weight).collect();
    let cap = (median(&mut weights) * 1.5).max(1e-12);
    for b in &mut bounds {
        b.weight = b.weight.min(cap);
    }

    let lower = bounds
        .iter()
        .map(|b| b.lower)
        .fold(f64::NEG_INFINITY, f64::max);
    let upper = bounds.iter().map(|b| b.upper).fold(f64::INFINITY, f64::min);
    if lower <= upper {
        let weight: f64 = bounds.iter().map(|b| b.weight).sum();
        let weighted_sum: f64 = bounds.iter().map(|b| b.midpoint * b.weight).sum();
        return ((weighted_sum / weight.max(1e-12)).clamp(lower, upper), 0.0);
    }

    let theta = least_conflict(&bounds, initial);
    let worst = bounds
        .iter()
        .map(|b| b.strike * b.distance(theta) / b.pair_tick.max(1e-12))
        .fold(0.0_f64, f64::max);
    (theta, worst)
}

fn least_conflict(bounds: &[Bound], initial: f64) -> f64 {
    // A piecewise linear loss has a minimizer at one of its breakpoints.
    // Test in ascending order to keep the lower θ on a tie.
    let mut candidates = Vec::with_capacity(bounds.len() * 3);
    for b in bounds {
        candidates.extend([b.lower, b.upper, b.midpoint]);
    }
    candidates.sort_by(f64::total_cmp);
    candidates.dedup();

    let mut best = initial;
    let mut best_loss = f64::INFINITY;
    for theta in candidates {
        let mut loss = 0.0;
        for b in bounds {
            // Multiplication by K converts a reciprocal-forward error to a premium.
            let deviation = (b.midpoint - theta).abs();
            loss += b.weight * b.strike * (b.distance(theta) + 0.15 * deviation);
        }
        if loss < best_loss {
            best = theta;
            best_loss = loss;
        }
    }
    best
}

fn fill_missing(
    times: &[f64],
    forwards: &mut [f64],
    sources: &mut [CarrySource],
    spot: Option<f64>,
) -> Result<()> {
    let (known_times, log_forwards): (Vec<_>, Vec<_>) = times
        .iter()
        .zip(forwards.iter())
        .filter(|&(_, &f)| f.is_finite() && f > 0.0)
        .map(|(&t, &f)| (t, f.ln()))
        .unzip();
    if known_times.is_empty() {
        let Some(spot) = spot else {
            bail!(UnfoldError::insufficient_quotes(
                "no two-sided C/P pairs or public_forward available for inverse carry",
            ));
        };
        forwards.fill(spot);
        return Ok(());
    }

    let first = known_times[0];
    let last = known_times[known_times.len() - 1];
    for (j, forward) in forwards.iter_mut().enumerate() {
        if !forward.is_finite() {
            *forward = interp_clamped(times[j], &known_times, &log_forwards).exp();
            sources[j] = if times[j] < first || times[j] > last {
                CarrySource::FlatExtrapolation
            } else {
                CarrySource::Interpolated
            };
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Bound;
    use super::fit_reciprocal;

    fn interval(lower: f64, upper: f64) -> Bound {
        Bound {
            strike: 1.0,
            pair_tick: 0.125,
            lower,
            upper,
            midpoint: 0.5 * (lower + upper),
            weight: 1.0,
        }
    }

    #[test]
    fn overlapping_pairs_project_the_midpoint_into_the_intersection() {
        let bounds = vec![interval(0.5, 1.25), interval(1.125, 1.25)];
        assert_eq!(fit_reciprocal(bounds), (1.125, 0.0));
    }

    #[test]
    fn conflicting_pairs_split_the_price_error_between_both_legs() {
        let low = interval(1.0, 1.0);
        let high = interval(1.25, 1.25);

        let (theta, conflict_ticks) = fit_reciprocal(vec![low, high]);
        assert!((1.0..=1.25).contains(&theta));
        assert_eq!(conflict_ticks, (theta - 1.0).max(1.25 - theta) / 0.125);

        // Strike or weight alone selects the middle point. Their product
        // gives high a strict majority (1.25 * 1.25 > 0.75 * 0.5 + 1.125 * 1.0).
        let low = Bound {
            strike: 0.75,
            weight: 0.5,
            ..low
        };
        let middle = Bound {
            strike: 1.125,
            pair_tick: 0.0625,
            ..interval(1.125, 1.125)
        };
        let high = Bound {
            strike: 1.25,
            weight: 1.25,
            ..high
        };
        let (theta, conflict_ticks) = fit_reciprocal(vec![low, middle, high]);
        assert_eq!(theta, 1.25);
        // Low misses by more in price but needs only 1.5 ticks per leg.
        // Middle needs 2.25, so it sets the conflict.
        assert_eq!(conflict_ticks, 2.25);
    }
}
