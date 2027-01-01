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

//! Inverse premiums satisfy C - P = 1 - K/F. In θ = 1/F each two-sided
//! pair gives a linear interval, and no discount factor needs to be fitted.

use unfold_math::median;

use crate::ir::carry::Carry;
use crate::ir::carry::CarrySource;
use crate::ir::chain::PreparedChain;
use crate::ir::chain::StrikePair;
use crate::parity::pairs::PriceDifference;
use crate::pricing::carry::ForwardCurve;
use crate::pricing::carry::fill_missing_forwards;
use crate::support::error::Result;

pub(super) fn estimate(
    chain: &PreparedChain<'_>,
    expiries: Vec<Option<String>>,
    times: Vec<f64>,
) -> Result<Carry> {
    let n = times.len();
    let mut forwards = vec![f64::NAN; n];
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
        if bounds.is_empty() {
            continue;
        }

        let theta = fit_reciprocal(bounds);
        if theta.is_finite() && theta > 0.0 {
            forwards[j] = 1.0 / theta.max(1e-12);
            sources[j] = CarrySource::InverseParity;
        }
    }
    fill_missing_forwards(&times, &mut forwards, &mut sources, chain.spot_ref)?;

    Ok(ForwardCurve {
        spec: chain.spec,
        calendar: chain.calendar.clone(),
        expiries,
        times,
        forwards,
        sources,
    }
    .inverse(chain.spot_ref))
}

#[derive(Clone, Copy)]
struct Bound {
    strike: f64,
    lower: f64,
    upper: f64,
    midpoint: f64,
    weight: f64,
}

impl Bound {
    fn from_pair(chain: &PreparedChain<'_>, pair: StrikePair) -> Option<Self> {
        let call = chain.rows[pair.call].raw_spread()?;
        let put = chain.rows[pair.put].raw_spread()?;
        let difference = PriceDifference::between(call, put);
        let lower = ((1.0 - difference.ask) / pair.strike).max(1e-12);
        let upper = (1.0 - difference.bid) / pair.strike;
        if !lower.is_finite() || !upper.is_finite() || upper <= 0.0 {
            return None;
        }

        let pair_tick = chain.pair_tick(pair);
        let width = difference.width().max(pair_tick);
        let gap = (call.midpoint().0 - put.midpoint().0).abs();
        Some(Self {
            strike: pair.strike,
            lower,
            upper,
            midpoint: lower.midpoint(upper),
            weight: (-4.0 * gap * gap).exp() / width,
        })
    }

    fn distance(&self, theta: f64) -> f64 {
        (self.lower - theta).max(theta - self.upper).max(0.0)
    }
}

fn fit_reciprocal(mut bounds: Vec<Bound>) -> f64 {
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
        return (weighted_sum / weight.max(1e-12)).clamp(lower, upper);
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

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;
    use crate::ContractSpec;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::Quote;

    fn interval(lower: f64, upper: f64) -> Bound {
        Bound {
            strike: 1.0,
            lower,
            upper,
            midpoint: lower.midpoint(upper),
            weight: 1.0,
        }
    }

    #[test]
    fn inverse_parity_survives_overflow_of_the_bound_sum() -> Result<()> {
        // Equal premiums imply F = K. These spreads put 1/F midway between
        // 0.5/K and 1.5/K, both finite even though their sum overflows.
        let strike = f64::MIN_POSITIVE / 2.0;
        let quotes = vec![
            Quote::call(strike, 0.125, 0.625),
            Quote::put(strike, 0.125, 0.625),
        ];
        let expiry = ExpiryQuotes::new(1.0, quotes);
        let input = OptionChain::new(ContractSpec::inverse_spot(), 0.01, vec![expiry]);
        let chain = input.prepare()?;
        let bound = Bound::from_pair(&chain, chain.pairs[0][0]).unwrap();
        assert_eq!(fit_reciprocal(vec![bound]), 1.0 / strike);

        let carry = estimate(&chain, vec![None], vec![1.])?;
        assert_eq!(carry.f, [strike]);
        assert_eq!(carry.sources, [CarrySource::InverseParity]);
        Ok(())
    }

    #[test]
    fn infinite_reciprocal_uses_the_nearest_public_forward() -> Result<()> {
        // Both reciprocal bounds overflow even though the strike is positive.
        let strike = f64::MIN_POSITIVE / 16.0;
        let quotes = vec![
            Quote::call(strike, 0.125, 0.625),
            Quote::put(strike, 0.125, 0.625),
        ];
        let mut anchor = ExpiryQuotes::new(1.0, vec![Quote::call(100., 0.1, 0.2)]);
        anchor.public_forward = Some(100.0);
        let expiries = vec![anchor, ExpiryQuotes::new(2.0, quotes)];
        let input = OptionChain::new(ContractSpec::inverse_spot(), 0.01, expiries);
        let chain = input.prepare()?;
        let carry = estimate(&chain, vec![None; 2], vec![1., 2.])?;

        assert_abs_diff_eq!(carry.f[1], 100.0, epsilon = 1e-12);
        assert_eq!(carry.sources[1], CarrySource::FlatExtrapolation);
        assert!(carry.q[1].is_finite());
        Ok(())
    }

    #[test]
    fn overflowing_reciprocal_bounds_preserve_same_expiry_atm_pair() -> Result<()> {
        // The upper bound overflows at the first strike, both bounds at the second.
        for strike in [f64::MIN_POSITIVE / 4.0, f64::MIN_POSITIVE / 16.0] {
            let quotes = vec![
                Quote::call(strike, 0.125, 0.625),
                Quote::put(strike, 0.125, 0.625),
                Quote::call(100.0, 0.1, 0.2),
                Quote::put(100.0, 0.1, 0.2),
            ];
            let expiry = ExpiryQuotes::new(1.0, quotes);
            let input = OptionChain::new(ContractSpec::inverse_spot(), 0.01, vec![expiry]);
            let chain = input.prepare()?;
            let carry = estimate(&chain, vec![None], vec![1.])?;

            assert_eq!(carry.sources, [CarrySource::InverseParity]);
            assert_abs_diff_eq!(carry.f[0], 100.0, epsilon = 1e-12);
        }
        Ok(())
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
            strike: 0.75,
            weight: 0.5,
            ..interval(1.0, 1.0)
        };
        let middle = Bound {
            strike: 1.125,
            ..interval(1.125, 1.125)
        };
        let high = Bound {
            strike: 1.25,
            weight: 1.25,
            ..interval(1.25, 1.25)
        };
        assert_eq!(fit_reciprocal(vec![low, middle, high]), 1.25);
    }
}
