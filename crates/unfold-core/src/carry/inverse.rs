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

use crate::carry::CarryCurve;
use crate::carry::CarryInputs;
use crate::carry::CarrySource;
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
    let mut sources = vec![CarrySource::SpotReference; n];

    for (j, expiry) in chain.expiries.iter().enumerate() {
        if let Some(forward) = expiry.public_forward {
            forwards[j] = forward;
            sources[j] = CarrySource::PublicForward;
            continue;
        }
        let mut strikes: Vec<_> = chain.pairs[j].iter().map(|pair| pair.strike).collect();
        if !strikes.is_empty() {
            let scale = median(&mut strikes);
            let bounds: Vec<_> = chain.pairs[j]
                .iter()
                .filter_map(|&pair| Bound::from_pair(chain, pair, scale))
                .collect();
            if !bounds.is_empty() {
                let scaled_theta = fit_reciprocal(bounds);
                let forward = scale / scaled_theta;
                if scaled_theta > 0.0 && forward.is_finite() && forward > 0.0 {
                    forwards[j] = forward;
                    sources[j] = CarrySource::InverseParity;
                }
            }
        }
    }
    fill_missing(&times, &mut forwards, &mut sources, chain.spot_ref)?;

    CarryInputs {
        spec: chain.spec,
        calendar: chain.calendar.clone(),
        expiries,
        times,
        forwards,
        sources,
    }
    .inverse(chain.spot_ref)
    .checked(chain)
}

#[derive(Clone, Copy)]
struct Bound {
    ratio: f64,
    lower: f64,
    upper: f64,
    midpoint: f64,
    weight: f64,
}

impl Bound {
    fn from_pair(chain: &PreparedChain<'_>, pair: StrikePair, scale: f64) -> Option<Self> {
        let ratio = pair.strike / scale;
        if !(ratio > 0.0 && ratio.is_finite()) {
            return None;
        }
        let call = chain.rows[pair.call].raw_spread()?;
        let put = chain.rows[pair.put].raw_spread()?;
        let difference = call.minus(put);
        let lower = ((1.0 - difference.ask) / ratio).max(0.0);
        let upper = (1.0 - difference.bid) / ratio;
        if !(upper > 0.0 && upper.is_finite() && lower.is_finite()) {
            return None;
        }

        let pair_tick = chain.pair_tick(pair);
        let width = difference.width().max(pair_tick);
        let gap = (call.midpoint().value() - put.midpoint().value()).abs();
        let weight = (-4.0 * gap * gap).exp() / width;
        if !(weight > 0.0 && weight.is_finite()) {
            return None;
        }
        Some(Self {
            ratio,
            lower,
            upper,
            midpoint: lower.midpoint(upper),
            weight,
        })
    }

    fn distance(&self, theta: f64) -> f64 {
        (self.lower - theta).max(theta - self.upper).max(0.0)
    }
}

fn fit_reciprocal(mut bounds: Vec<Bound>) -> f64 {
    let mut midpoints: Vec<_> = bounds.iter().map(|b| b.midpoint).collect();
    let initial = median(&mut midpoints);
    if initial > 0.0 {
        let near = |b: &Bound| (b.ratio * initial).ln().abs() <= 0.45;
        if bounds.iter().filter(|b| near(b)).take(2).count() == 2 {
            bounds.retain(near);
        }
    }
    let mut weights: Vec<_> = bounds.iter().map(|b| b.weight).collect();
    let cap = (median(&mut weights) * 1.5).max(f64::MIN_POSITIVE);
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
        if weight > 0.0 && (weighted_sum / weight).is_finite() {
            return (weighted_sum / weight).clamp(lower, upper);
        }
        return lower.midpoint(upper);
    }

    least_conflict(&bounds, initial)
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
            // Multiplication by K / scale converts a scaled reciprocal error to a premium.
            let deviation = (b.midpoint - theta).abs();
            loss += b.weight * b.ratio * (b.distance(theta) + 0.15 * deviation);
        }
        if loss < best_loss {
            best = theta;
            best_loss = loss;
        }
    }
    best
}

pub(super) fn fill_missing(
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
        sources.fill(CarrySource::SpotReference);
        return Ok(());
    }

    let first = known_times[0];
    let last = known_times[known_times.len() - 1];
    for (j, forward) in forwards.iter_mut().enumerate() {
        if !(forward.is_finite() && *forward > 0.0) {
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
    use approx::assert_abs_diff_eq;

    use super::*;

    fn interval(lower: f64, upper: f64) -> Bound {
        Bound {
            ratio: 1.0,
            lower,
            upper,
            midpoint: 0.5 * (lower + upper),
            weight: 1.0,
        }
    }

    #[test]
    fn overlapping_pairs_project_the_midpoint_into_the_intersection() {
        let bounds = vec![interval(0.5, 1.25), interval(1.125, 1.25)];
        assert_eq!(fit_reciprocal(bounds), 1.125);
    }

    #[test]
    fn conflicting_pairs_weight_price_errors_by_strike_and_liquidity() {
        // Strike or weight alone selects the middle point. Their product
        // gives high a strict majority (1.25 * 1.25 > 0.75 * 0.5 + 1.125 * 1.0).
        let low = Bound {
            ratio: 0.75,
            weight: 0.5,
            ..interval(1.0, 1.0)
        };
        let middle = Bound {
            ratio: 1.125,
            ..interval(1.125, 1.125)
        };
        let high = Bound {
            ratio: 1.25,
            weight: 1.25,
            ..interval(1.25, 1.25)
        };
        assert_eq!(fit_reciprocal(vec![low, middle, high]), 1.25);
    }

    #[test]
    fn fill_missing_replaces_zero_and_nonfinite_forwards() -> crate::Result<()> {
        let mut forwards = [100.0, 0.0, f64::NAN];
        let mut sources = [
            CarrySource::PublicForward,
            CarrySource::InverseParity,
            CarrySource::SpotReference,
        ];
        fill_missing(&[0.5, 1.0, 1.5], &mut forwards, &mut sources, None)?;
        for actual in forwards {
            assert_abs_diff_eq!(actual, 100.0, epsilon = 1e-12);
        }
        assert_eq!(
            sources,
            [
                CarrySource::PublicForward,
                CarrySource::FlatExtrapolation,
                CarrySource::FlatExtrapolation,
            ]
        );
        Ok(())
    }
}
