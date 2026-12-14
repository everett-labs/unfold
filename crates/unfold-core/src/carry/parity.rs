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

//! Prepare the linear carry fit in contract units. A two-sided pair gives
//! C_bid - P_ask ≤ A - D K ≤ C_ask - P_bid. The joint fit scales these
//! intervals only after filtering and estimating the reference forwards.

use exn::bail;

use super::CarryConfig;
use super::futures_discount_prior;
use crate::chain::PreparedChain;
use crate::chain::Spread;
use crate::chain::StrikePair;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::statistics::median;

pub(super) struct ParityData {
    pub slices: Vec<ParitySlice>,
    pub price_scale: f64,
}

pub(super) struct ParitySlice {
    pub pairs: Vec<Interval>,
    pub discount_bounds: (f64, f64),
    pub reference: ForwardReference,
    pub published: Option<ForwardAnchor>,
}

impl ParitySlice {
    fn has_observation(&self) -> bool {
        !self.pairs.is_empty() || self.published.is_some_and(|a| a.is_active())
    }

    pub fn forward_anchor(&self) -> Option<ForwardAnchor> {
        match self.reference {
            ForwardReference::Spot { .. } => None,
            ForwardReference::Observed(_) => self.published.filter(ForwardAnchor::is_active),
            ForwardReference::SpotFallback(price) => Some(ForwardAnchor {
                price,
                weight: FULL_WEIGHT,
            }),
        }
    }
}

const FULL_WEIGHT: f64 = 5000.0;

#[derive(Clone, Copy)]
pub(super) struct ForwardAnchor {
    pub price: f64,
    pub weight: f64,
}

impl ForwardAnchor {
    fn is_active(&self) -> bool {
        self.weight > 0.0
    }
}

pub(super) struct Interval {
    pub strike: f64,
    pub lower: f64,
    pub upper: f64,
    mid_difference: f64,
}

pub(super) fn collect(
    chain: &PreparedChain<'_>,
    premiums: Option<&[f64]>,
    cfg: &CarryConfig,
) -> Result<ParityData> {
    let references = initial_references(chain)?;
    let mut slices = Vec::with_capacity(chain.expiries.len());
    let mut anchors = Vec::with_capacity(chain.expiries.len());

    for (j, expiry) in chain.expiries.iter().enumerate() {
        let mut reference = references[j];
        let published = expiry.public_forward.map(|price| ForwardAnchor {
            price,
            weight: futures_weight(chain, j, price, reference.price()),
        });
        let discount_bounds = cfg.discount_bounds(chain.spec, expiry.maturity, published.is_some());
        let pairs = select_pairs(chain, j, premiums, reference, published, discount_bounds.0);

        // Only direct estimates and explicit fallbacks contribute to the price scale.
        let estimate = near_forward(pairs.iter().map(|p| (p.strike, p.mid_difference)))
            .or_else(|| published.filter(ForwardAnchor::is_active).map(|a| a.price));
        match &mut reference {
            ForwardReference::SpotFallback(_) => {}
            ForwardReference::Spot { forward, .. } | ForwardReference::Observed(forward) => {
                if let Some(price) = estimate {
                    *forward = price;
                    anchors.push(price);
                }
            }
        }
        slices.push(ParitySlice {
            pairs,
            discount_bounds,
            reference,
            published,
        });
    }

    // Decide fallback for the whole delivery only after screening.
    if chain.spec.is_futures() {
        for group in &chain.calendar.groups {
            let observed = group.iter().any(|&j| slices[j].has_observation());
            let initial = slices[group[0]].reference;
            if observed && matches!(initial, ForwardReference::Observed(_)) {
                continue;
            }
            let Some(spot) = chain.spot_ref else {
                bail!(UnfoldError::insufficient_quotes(format!(
                    "{}: no active forward anchor after parity screening",
                    chain.group_name(group[0])
                )));
            };
            // When D > 1, valid pairs can have K + C - P ≤ 0. Use spot only for scale.
            let reference = if observed {
                ForwardReference::Observed(spot)
            } else {
                ForwardReference::SpotFallback(spot)
            };
            for &j in group {
                slices[j].reference = reference;
                anchors.push(spot);
            }
        }
    }
    if anchors.is_empty() {
        bail!(UnfoldError::insufficient_quotes(
            "no valid positive forward anchor available to estimate carry",
        ));
    }
    let price_scale = median(&mut anchors);
    if !price_scale.is_finite() || price_scale <= 0.0 {
        bail!(UnfoldError::insufficient_quotes(
            "carry scale estimate is non-positive or non-finite",
        ));
    }
    Ok(ParityData {
        slices,
        price_scale,
    })
}

#[derive(Clone, Copy)]
pub(super) enum ForwardReference {
    /// The American spot screen also needs the underlying's spot price.
    Spot { spot: f64, forward: f64 },
    /// Parity or a publication from this futures delivery.
    Observed(f64),
    /// No usable observation anywhere in this delivery.
    SpotFallback(f64),
}

impl ForwardReference {
    pub fn price(self) -> f64 {
        match self {
            Self::Spot { forward, .. } | Self::Observed(forward) | Self::SpotFallback(forward) => {
                forward
            }
        }
    }
}

/// Approximate D ≈ 1 at the strike with the smallest call-put gap.
fn near_forward(pairs: impl Iterator<Item = (f64, f64)>) -> Option<f64> {
    pairs
        .map(|(strike, gap)| (strike + gap, gap))
        .filter(|&(f, _)| f.is_finite() && f > 0.0)
        .min_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map(|(f, _)| f)
}

fn initial_references(chain: &PreparedChain<'_>) -> Result<Vec<ForwardReference>> {
    let mut estimates = Vec::with_capacity(chain.expiries.len());
    for (j, pairs) in chain.pairs.iter().enumerate() {
        let estimate = near_forward(pairs.iter().map(|pair| {
            let gap = chain.spread(pair.call).midpoint() - chain.spread(pair.put).midpoint();
            (pair.strike, gap)
        }));
        estimates.push(estimate.or(chain.expiries[j].public_forward));
    }
    if chain.spec.is_futures() {
        return futures_references(chain, estimates);
    }
    let mut observed: Vec<_> = estimates.iter().flatten().copied().collect();
    if observed.is_empty() && chain.spot_ref.is_none() {
        bail!(UnfoldError::insufficient_quotes(
            "no two-sided C/P pairs or public_forward available to estimate carry",
        ));
    }
    let spot = chain.spot_ref.unwrap_or_else(|| median(&mut observed));
    Ok(estimates
        .into_iter()
        .map(|f| ForwardReference::Spot {
            spot,
            forward: f.unwrap_or(spot),
        })
        .collect())
}

fn futures_references(
    chain: &PreparedChain<'_>,
    mut estimates: Vec<Option<f64>>,
) -> Result<Vec<ForwardReference>> {
    // Fill gaps from the same delivery before considering the supplied spot.
    for group in &chain.calendar.groups {
        let mut observed: Vec<_> = group.iter().filter_map(|&j| estimates[j]).collect();
        if !observed.is_empty() {
            let price = median(&mut observed);
            for &j in group {
                estimates[j].get_or_insert(price);
            }
        }
    }
    estimates
        .into_iter()
        .enumerate()
        .map(|(j, estimate)| match (estimate, chain.spot_ref) {
            (Some(price), _) => Ok(ForwardReference::Observed(price)),
            (None, Some(spot)) => Ok(ForwardReference::SpotFallback(spot)),
            (None, None) => bail!(UnfoldError::insufficient_quotes(format!(
                "{}: need a positive parity forward, public_forward or spot_ref",
                chain.group_name(j)
            ))),
        })
        .collect()
}

/// At a daily price limit a published future can diverge from near-ATM
/// parity. Taper its influence as the median relative discrepancy grows.
fn futures_weight(chain: &PreparedChain<'_>, j: usize, published: f64, rough: f64) -> f64 {
    let discount = futures_discount_prior(chain.spec, chain.expiries[j].maturity);
    let mut errors = Vec::new();
    for pair in &chain.pairs[j] {
        if (pair.strike.max(1e-8) / rough.max(1e-8)).ln().abs() > 0.12 {
            continue;
        }
        let interval = chain.spread(pair.call).minus(chain.spread(pair.put));
        let value = discount * (published - pair.strike);
        let error = (interval.bid - value).max(value - interval.ask).max(0.0);
        errors.push(error / published.max(1e-8));
    }
    if errors.len() < 2 {
        return FULL_WEIGHT;
    }
    let discrepancy = median(&mut errors);
    if discrepancy <= 0.012 {
        FULL_WEIGHT
    } else if discrepancy >= 0.030 {
        0.0
    } else {
        let u = (discrepancy - 0.012) / (0.030 - 0.012);
        FULL_WEIGHT * (1.0 - u).powi(3)
    }
}

fn select_pairs(
    chain: &PreparedChain<'_>,
    j: usize,
    premiums: Option<&[f64]>,
    reference: ForwardReference,
    published: Option<ForwardAnchor>,
    d_lo: f64,
) -> Vec<Interval> {
    let expiry = chain.expiries[j];
    let forward = match published {
        Some(anchor) if anchor.weight >= 100.0 => anchor.price,
        _ => reference.price(),
    };
    // Raw American asks must cover immediate exercise. European futures
    // need only cover discounted intrinsic at the lowest feasible discount.
    let floor_factor = if chain.spec.is_american() { 1.0 } else { d_lo };
    let american_spot = match reference {
        ForwardReference::Spot { spot, .. } if chain.spec.is_american() => Some(spot),
        _ => None,
    };
    let interval = |pair: StrikePair| {
        let call = chain.european_spread(pair.call, premiums);
        let put = chain.european_spread(pair.put, premiums);
        let difference = call.minus(put);
        Interval {
            strike: pair.strike,
            lower: difference.bid,
            upper: difference.ask,
            mid_difference: call.midpoint() - put.midpoint(),
        }
    };

    let mut selected = Vec::with_capacity(chain.pairs[j].len());
    for &pair in &chain.pairs[j] {
        let call = chain.spread(pair.call);
        let put = chain.spread(pair.put);
        if published.is_some()
            && !usable_future(pair.strike, call, put, forward, chain.tick, floor_factor)
        {
            continue;
        }
        if american_spot.is_some_and(|spot| {
            !usable_american_spot(
                pair.strike,
                call,
                put,
                spot,
                chain.tick,
                expiry.maturity,
                premiums.map(|v| v[pair.put]),
            )
        }) {
            continue;
        }
        selected.push(interval(pair));
    }

    // Keep up to five nearest pairs unless the publication was disabled.
    // In that case rejected pairs cannot stand in for a delivery anchor.
    if selected.is_empty()
        && !chain.pairs[j].is_empty()
        && published.as_ref().is_none_or(ForwardAnchor::is_active)
    {
        let mut ranked = chain.pairs[j].clone();
        ranked.sort_by(|a, b| {
            (a.strike - forward)
                .abs()
                .total_cmp(&(b.strike - forward).abs())
        });
        selected.extend(ranked.into_iter().take(5).map(interval));
    }
    selected
}

fn usable_future(
    strike: f64,
    call: Spread,
    put: Spread,
    forward: f64,
    tick: f64,
    floor_factor: f64,
) -> bool {
    (strike.max(1e-8) / forward).ln().abs() <= 0.08
        && call.ask >= floor_factor * (forward - strike).max(0.0) - 2.0 * tick
        && put.ask >= floor_factor * (strike - forward).max(0.0) - 2.0 * tick
        && call.width() <= 0.04 * forward
        && put.width() <= 0.04 * forward
}

fn usable_american_spot(
    strike: f64,
    call: Spread,
    put: Spread,
    spot: f64,
    tick: f64,
    maturity: f64,
    put_premium: Option<f64>,
) -> bool {
    // Until the first premium estimate, use a narrower upper strike range.
    let log_strike = (strike.max(1e-8) / spot).ln();
    let upper = if put_premium.is_some() { 0.45 } else { 0.30 };
    if log_strike < -0.75 || log_strike > upper {
        return false;
    }
    let floor = (0.012 * spot * maturity.min(1.0)).max(2.0 * tick);
    if strike > spot * 1.02 && put.midpoint() - (strike - spot) < floor {
        return false;
    }
    if strike < spot * 0.98 && call.midpoint() - (spot - strike) < floor {
        return false;
    }
    if call.width() > 0.12 * spot || put.width() > 0.12 * spot {
        return false;
    }

    // Deep ITM puts dominated by immediate exercise convey little information
    // about the European parity interval.
    if let Some(premium) = put_premium.filter(|_| strike > spot * 1.05) {
        let time_value = (put.midpoint() - (strike - spot).max(0.0)).max(0.0);
        if premium > 0.65 * time_value.max(tick) && premium > 5.0 * tick {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use approx::abs_diff_eq;

    use super::CarryConfig;
    use super::ForwardReference;
    use super::near_forward;
    use super::select_pairs;
    use crate::CarrySource;
    use crate::ContractSpec;
    use crate::ErrorKind;
    use crate::ExerciseStyle::American;
    use crate::ExerciseStyle::European;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::PremiumStyle::FuturesStyle;
    use crate::PremiumStyle::Upfront;
    use crate::Quote;
    use crate::carry::estimate_carry;

    #[test]
    fn nonpositive_rough_forwards_do_not_hide_parity() -> crate::Result<()> {
        let pairs = [(10.0, -10.0), (120.0, -20.0)];
        assert_eq!(near_forward(pairs.into_iter()), Some(100.0));

        // D = 1.5 makes both K + C - P estimates negative despite F = 100.
        let quotes = vec![
            Quote::call(350.0, 1.0, 1.0),
            Quote::put(350.0, 376.0, 376.0),
            Quote::call(400.0, 1.0, 1.0),
            Quote::put(400.0, 451.0, 451.0),
        ];
        let spec = ContractSpec::linear_futures(European, Upfront);
        let mut early = ExpiryQuotes::new(5.0, vec![Quote::call(100.0, 1.0, 1.0)]);
        let mut late = ExpiryQuotes::new(10.0, quotes);
        early.delivery = Some("A".into());
        late.delivery = early.delivery.clone();
        let mut chain = OptionChain::new(spec, 0.01, vec![early, late]);
        chain.spot_ref = Some(105.0);
        let cfg = CarryConfig {
            allow_negative_rates: true,
            ..CarryConfig::default()
        };
        let carry = estimate_carry(&chain.prepare()?, None, &cfg)?;
        for (&f, source) in carry.forwards().iter().zip(carry.sources()) {
            assert!(abs_diff_eq!(f, 100.0, epsilon = 1e-6), "{carry:?}");
            assert!(matches!(source, CarrySource::JointFit { .. }));
        }
        Ok(())
    }

    #[test]
    fn screened_pairs_cannot_rescue_a_disabled_publication() -> crate::Result<()> {
        // Both strikes imply F = 100, inside the 12% publication screen but outside 8% parity.
        let quotes = vec![
            Quote::call(90.0, 10.99, 11.01),
            Quote::put(90.0, 0.99, 1.01),
            Quote::call(110.0, 0.99, 1.01),
            Quote::put(110.0, 10.99, 11.01),
        ];
        let mut expiry = ExpiryQuotes::new(0.25, quotes);
        expiry.public_forward = Some(120.0);
        let spec = ContractSpec::linear_futures(European, FuturesStyle);
        let mut chain = OptionChain::new(spec, 0.01, vec![expiry]);
        let cfg = CarryConfig::default();
        let result = estimate_carry(&chain.prepare()?, None, &cfg);
        assert!(matches!(result, Err(e) if e.kind() == ErrorKind::InsufficientQuotes));
        chain.spot_ref = Some(101.0);
        let carry = estimate_carry(&chain.prepare()?, None, &cfg)?;
        assert_eq!(carry.sources(), &[CarrySource::SpotReference]);
        assert_eq!(carry.forwards(), &[101.0]);
        Ok(())
    }

    #[test]
    fn fallback_pairs_still_remove_both_exercise_premiums() -> crate::Result<()> {
        // The only strike lies outside the American spot screen. Put comes
        // first in the input, so its premium is in the first slot as well.
        let quotes = vec![
            Quote::put(200.0, 102.0, 102.5),
            Quote::call(200.0, 1.0, 1.5),
        ];
        let chain = OptionChain::new(
            ContractSpec::linear_spot(American),
            0.01,
            vec![ExpiryQuotes::new(0.5, quotes)],
        );
        let prepared = chain.prepare()?;
        let reference = ForwardReference::Spot {
            spot: 100.0,
            forward: 100.0,
        };
        let pairs = select_pairs(&prepared, 0, Some(&[1.0, 0.25]), reference, None, 1.0);
        assert_eq!(pairs.len(), 1);
        assert_eq!((pairs[0].lower, pairs[0].upper), (-100.75, -99.75));
        assert_eq!(pairs[0].mid_difference, -100.25);
        Ok(())
    }
}
