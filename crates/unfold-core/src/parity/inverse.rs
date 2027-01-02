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

//! Inverse premiums satisfy C - P = 1 - K/F. Each expiry is normalized by an
//! exact power-of-two strike scale `2^e` so `k' = K / 2^e` and `u = 2^e / F`
//! stay dimensionless and scale-invariant across arbitrary price magnitudes.

use unfold_math::BinaryScale;
use unfold_math::clamp_to;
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
        let (strike_scale, width_scale) = expiry_scales(chain, j);
        let bounds: Vec<_> = chain.pairs[j]
            .iter()
            .filter_map(|&pair| Bound::from_pair(chain, pair, strike_scale, width_scale))
            .collect();
        if bounds.is_empty() {
            continue;
        }

        let u = fit_reciprocal(bounds);
        if u.is_finite() && u > 0.0 {
            let forward = strike_scale.div_by(1.0, u);
            if forward.is_finite() && forward > 0.0 {
                forwards[j] = forward;
                sources[j] = CarrySource::InverseParity;
            }
        }
    }
    fill_missing_forwards(&times, &mut forwards, &mut sources, chain.spot_ref)?;

    ForwardCurve {
        spec: chain.spec,
        calendar: chain.calendar.clone(),
        expiries,
        times,
        forwards,
        sources,
    }
    .inverse(chain.spot_ref)
}

fn expiry_scales(chain: &PreparedChain<'_>, j: usize) -> (BinaryScale, BinaryScale) {
    let mut strikes = Vec::new();
    let mut widths = Vec::new();
    for &pair in &chain.pairs[j] {
        let (Some(call), Some(put)) = (
            chain.rows[pair.call].raw_spread(),
            chain.rows[pair.put].raw_spread(),
        ) else {
            continue;
        };
        let difference = PriceDifference::between(call, put);
        if difference.bid >= 1.0 {
            continue;
        }
        strikes.push(pair.strike);
        widths.push(difference.width().max(chain.pair_tick(pair)));
    }
    if strikes.is_empty() {
        return (BinaryScale::ONE, BinaryScale::ONE);
    }
    (
        BinaryScale::from_positive(median(&mut strikes)),
        BinaryScale::from_positive(median(&mut widths)),
    )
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
    fn from_pair(
        chain: &PreparedChain<'_>,
        pair: StrikePair,
        strike_scale: BinaryScale,
        width_scale: BinaryScale,
    ) -> Option<Self> {
        let strike = strike_scale.normalize(pair.strike);
        if !strike.is_finite() || strike <= 0.0 {
            return None;
        }
        let call = chain.rows[pair.call].raw_spread()?;
        let put = chain.rows[pair.put].raw_spread()?;
        let difference = PriceDifference::between(call, put);
        let upper = (1.0 - difference.bid) / strike;
        if !upper.is_finite() || upper <= 0.0 {
            return None;
        }
        let lower = ((1.0 - difference.ask) / strike).max(0.0);
        if !lower.is_finite() {
            return None;
        }
        let midpoint = lower.midpoint(upper);
        if !midpoint.is_finite() || midpoint <= 0.0 {
            return None;
        }

        let pair_tick = chain.pair_tick(pair);
        let width = width_scale.normalize(difference.width().max(pair_tick));
        let gap = (call.midpoint().0 - put.midpoint().0).abs();
        let decay = (-4.0 * gap * gap).exp();
        let weight = if decay == 0.0 {
            0.0
        } else if width > 0.0 {
            decay / width
        } else {
            f64::INFINITY
        };
        Some(Self {
            strike,
            lower,
            upper,
            midpoint,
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
    let log_initial = initial.ln();
    let near = |b: &Bound| (b.strike.ln() + log_initial).abs() <= 0.45;
    if bounds.iter().filter(|b| near(b)).take(2).count() == 2 {
        bounds.retain(near);
    }
    let mut weights: Vec<_> = bounds.iter().map(|b| b.weight).collect();
    let med = median(&mut weights);
    if med.is_finite() && med > 0.0 {
        let w_scale = BinaryScale::from_positive(med);
        let cap = w_scale.normalize(med) * 1.5;
        for b in &mut bounds {
            b.weight = w_scale.normalize(b.weight).min(cap);
        }
    } else if bounds.iter().any(|b| !b.weight.is_finite()) {
        for b in &mut bounds {
            b.weight = if b.weight.is_finite() { 0.0 } else { 1.0 };
        }
    } else {
        let w_scale = BinaryScale::from_max(bounds.iter().map(|b| b.weight));
        for b in &mut bounds {
            b.weight = w_scale.normalize(b.weight);
        }
    }

    let lower = bounds
        .iter()
        .map(|b| b.lower)
        .fold(f64::NEG_INFINITY, f64::max);
    let upper = bounds.iter().map(|b| b.upper).fold(f64::INFINITY, f64::min);
    if lower <= upper {
        let weight: f64 = bounds.iter().map(|b| b.weight).sum();
        let weighted_sum: f64 = bounds.iter().map(|b| b.midpoint * b.weight).sum();
        let estimate =
            if weight.is_finite() && weight > 0.0 && weighted_sum.is_finite() && weighted_sum > 0.0
            {
                weighted_sum / weight
            } else {
                initial
            };
        return clamp_to(estimate, lower, upper);
    }

    least_conflict(&bounds, initial)
}

fn least_conflict(bounds: &[Bound], initial: f64) -> f64 {
    // A piecewise linear loss has a minimizer at one of its breakpoints.
    // Test in ascending order to keep the lower u on a tie, skipping u = 0.
    let mut candidates = Vec::with_capacity(bounds.len() * 3);
    for b in bounds {
        candidates.extend([b.lower, b.upper, b.midpoint]);
    }
    candidates.retain(|&u| u.is_finite() && u > 0.0);
    candidates.sort_by(f64::total_cmp);
    candidates.dedup();

    let mut best = initial;
    let mut best_loss = f64::INFINITY;
    for theta in candidates {
        let mut loss = 0.0;
        for b in bounds {
            if b.weight == 0.0 {
                continue;
            }
            // Multiplication by normalized K converts a reciprocal-forward error to a premium.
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
    fn inverse_parity_survives_extreme_subnormal_strikes() -> Result<()> {
        // Equal premiums imply F = K. Power-of-two strike normalization keeps
        // reciprocal bounds O(1) even for subnormal strikes where 1/K overflows.
        for strike in [f64::MIN_POSITIVE / 2.0, f64::MIN_POSITIVE / 16.0] {
            let quotes = vec![
                Quote::call(strike, 0.125, 0.625),
                Quote::put(strike, 0.125, 0.625),
            ];
            let expiry = ExpiryQuotes::new(1.0, quotes);
            let input = OptionChain::new(ContractSpec::inverse_spot(), 0.01, vec![expiry]);
            let chain = input.prepare()?;
            let (strike_scale, width_scale) = expiry_scales(&chain, 0);
            let bound =
                Bound::from_pair(&chain, chain.pairs[0][0], strike_scale, width_scale).unwrap();
            let u = fit_reciprocal(vec![bound]);
            assert_eq!(strike_scale.denormalize(1.0 / u), strike);

            let carry = estimate(&chain, vec![None], vec![1.])?;
            assert_eq!(carry.f, [strike]);
            assert_eq!(carry.sources, [CarrySource::InverseParity]);
        }
        Ok(())
    }

    #[test]
    fn inverse_parity_is_scale_invariant_beyond_one_trillion() -> Result<()> {
        // Regression for hardcoded 1e-12 clamps that clipped F > 1e12 to 1e12
        // and broke extreme tiny ticks via 1 / width overflow.
        for (scale, tick) in [
            (1e-15, 1e-4),
            (100.0, 1e-4),
            (1e15, 1e-4),
            (1e50, 1e-4),
            (1e15, 1e-320),
        ] {
            let mut quotes = Vec::new();
            for ratio in [0.9_f64, 1.0, 1.1] {
                let k = ratio * scale;
                let call = (1.0 - ratio).max(0.0) + 0.08;
                let put = (ratio - 1.0).max(0.0) + 0.08;
                quotes.push(Quote::call(k, call - 0.002, call + 0.002));
                quotes.push(Quote::put(k, put - 0.002, put + 0.002));
            }
            let expiry = ExpiryQuotes::new(0.5, quotes);
            let input = OptionChain::new(ContractSpec::inverse_spot(), tick, vec![expiry]);
            let carry = estimate(&input.prepare()?, vec![None], vec![0.5])?;
            assert_eq!(carry.sources, [CarrySource::InverseParity]);
            assert!(
                (carry.f[0] - scale).abs() <= 1e-12 * scale,
                "scale={scale:e} tick={tick:e} got f={:e}",
                carry.f[0]
            );
        }
        Ok(())
    }

    #[test]
    fn unrepresentable_inverse_forward_falls_back_to_public_forward() -> Result<()> {
        // Case 1: implied forward K / (1 - (C - P)) = 2.5 * f64::MAX overflows f64.
        // Case 2: C_bid - P_ask >= 1 implies non-positive reciprocal forward.
        let cases = [
            vec![
                Quote::call(f64::MAX / 2.0, 0.9, 0.9),
                Quote::put(f64::MAX / 2.0, 0.1, 0.1),
            ],
            vec![Quote::call(100.0, 1.1, 1.2), Quote::put(100.0, 0.01, 0.05)],
        ];
        for quotes in cases {
            let mut anchor = ExpiryQuotes::new(1.0, vec![Quote::call(100., 0.1, 0.2)]);
            anchor.public_forward = Some(100.0);
            let expiries = vec![anchor, ExpiryQuotes::new(2.0, quotes)];
            let input = OptionChain::new(ContractSpec::inverse_spot(), 0.01, expiries);
            let chain = input.prepare()?;
            let carry = estimate(&chain, vec![None; 2], vec![1., 2.])?;

            assert_abs_diff_eq!(carry.f[1], 100.0, epsilon = 1e-12);
            assert_eq!(carry.sources[1], CarrySource::FlatExtrapolation);
            assert!(carry.q[1].is_finite());
        }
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

    #[test]
    fn extreme_weights_and_invalid_large_strikes_stay_well_behaved() -> Result<()> {
        // Huge finite weights where `median * 1.5` overflows must still preserve relative weights.
        let huge = 1.2e308;
        let low = Bound {
            strike: 0.75,
            weight: 0.5 * huge,
            ..interval(1.0, 1.0)
        };
        let middle = Bound {
            strike: 1.125,
            weight: huge,
            ..interval(1.125, 1.125)
        };
        let high = Bound {
            strike: 1.25,
            weight: 1.25 * huge,
            ..interval(1.25, 1.25)
        };
        assert_eq!(fit_reciprocal(vec![low, middle, high]), 1.25);

        // Two zero weights + one infinite weight (median = 0) must select the
        // infinite-weight pair.
        let zero_a = Bound {
            weight: 0.0,
            ..interval(0.5, 0.5)
        };
        let zero_b = Bound {
            weight: 0.0,
            ..interval(0.75, 0.75)
        };
        let inf_pair = Bound {
            weight: f64::INFINITY,
            ..interval(1.25, 1.25)
        };
        assert_eq!(fit_reciprocal(vec![zero_a, zero_b, inf_pair]), 1.25);

        // Odd count (5) with three zero weights (median = 0.0) and huge finite positive weights
        // whose raw `weight * strike = 1.875e308 > f64::MAX` must normalize in the `else` branch.
        let zero_1 = Bound {
            weight: 0.0,
            ..interval(0.85, 0.85)
        };
        let zero_2 = Bound {
            weight: 0.0,
            ..interval(0.90, 0.90)
        };
        let zero_3 = Bound {
            weight: 0.0,
            ..interval(0.95, 0.95)
        };
        let huge_a = Bound {
            strike: 0.75,
            weight: 1.0e308,
            ..interval(1.0, 1.0)
        };
        let huge_b = Bound {
            strike: 1.25,
            weight: 1.5e308,
            ..interval(1.25, 1.25)
        };
        assert_eq!(
            fit_reciprocal(vec![zero_1, zero_2, zero_3, huge_a, huge_b]),
            1.25
        );

        // A single infinite-weight outlier must be capped to 1.5 * median, not zero out a finite
        // majority.
        let majority = [
            Bound {
                weight: 1.0,
                ..interval(1.0, 1.0)
            },
            Bound {
                weight: 1.0,
                ..interval(1.0, 1.0)
            },
            Bound {
                weight: 1.0,
                ..interval(1.0, 1.0)
            },
            Bound {
                weight: 1.0,
                ..interval(1.0, 1.0)
            },
            Bound {
                weight: f64::INFINITY,
                ..interval(1.25, 1.25)
            },
        ];
        assert_eq!(fit_reciprocal(majority.to_vec()), 1.0);

        // Invalid C - P >= 1 pairs at 1e200 must not bias expiry_scales and underflow valid 1e-200
        // pairs.
        let quotes = vec![
            Quote::call(1e-200, 0.1, 0.2),
            Quote::put(1e-200, 0.1, 0.2),
            Quote::call(1.01e-200, 0.1, 0.2),
            Quote::put(1.01e-200, 0.1, 0.2),
            Quote::call(1e200, 1.2, 1.3),
            Quote::put(1e200, 0.01, 0.05),
            Quote::call(2e200, 1.2, 1.3),
            Quote::put(2e200, 0.01, 0.05),
            Quote::call(3e200, 1.2, 1.3),
            Quote::put(3e200, 0.01, 0.05),
        ];
        let input = OptionChain::new(
            ContractSpec::inverse_spot(),
            0.01,
            vec![ExpiryQuotes::new(0.5, quotes)],
        );
        let carry = estimate(&input.prepare()?, vec![None], vec![0.5])?;
        assert_eq!(carry.sources, [CarrySource::InverseParity]);
        assert!((0.99e-200..=1.02e-200).contains(&carry.f[0]), "{carry:?}");
        Ok(())
    }
}
