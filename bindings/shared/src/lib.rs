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

//! Shared conversions for the local bindings. No interpreter or Wasm runtime required.

#![cfg_attr(
    not(test),
    deny(
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::unwrap_used
    )
)]

mod carry;
mod config;
mod error;
mod evaluate;

pub use carry::CarryCurve;
pub use carry::CarryPoint;
pub use carry::CarrySource;
pub use carry::DividendPolicy;
pub use carry::ImpliedDividend;
pub use carry::OwnedCarryQuery;
pub use config::AMERICAN_TOL;
pub use config::Config;
pub use config::SHAPE_TOL;
pub use config::TOL_TICKS;
pub use error::Failure;
pub use evaluate::DEFAULT_FIELDS;
pub use evaluate::EVALUATION_FIELDS;
pub use evaluate::evaluate;
pub use evaluate::validate_evaluation;
pub use evaluate::validate_fields;
pub use unfold_core::VarianceBreakdown;

/// Parse a binding delta-basis name into the core convention.
pub fn delta_basis(name: &str) -> Result<unfold_core::DeltaBasis, &'static str> {
    match name {
        "forward" => Ok(unfold_core::DeltaBasis::Forward),
        "discounted_forward" => Ok(unfold_core::DeltaBasis::DiscountedForward),
        "spot" => Ok(unfold_core::DeltaBasis::Spot),
        _ => Err("basis must be 'forward', 'discounted_forward' or 'spot'"),
    }
}

/// Canonical binding name for a core delta basis.
pub fn delta_basis_name(basis: unfold_core::DeltaBasis) -> &'static str {
    match basis {
        unfold_core::DeltaBasis::Forward => "forward",
        unfold_core::DeltaBasis::DiscountedForward => "discounted_forward",
        unfold_core::DeltaBasis::Spot => "spot",
    }
}

/// Annualized variance and the derived measures exposed as binding fields.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct ModelFreeVariance {
    pub variance: f64,
    pub vol: f64,
    pub quoted_vol: Option<f64>,
    pub tail_share: Option<f64>,
    pub breakdown: Option<VarianceBreakdown>,
}

impl From<unfold_core::ModelFreeVariance> for ModelFreeVariance {
    fn from(value: unfold_core::ModelFreeVariance) -> Self {
        Self {
            variance: value.variance,
            vol: value.vol(),
            quoted_vol: value.quoted_vol(),
            tail_share: value.tail_share(),
            breakdown: value.breakdown,
        }
    }
}

/// A mixed surface preserves the per-delivery contract default.
pub fn quote_selection(surface: &unfold_core::Surface) -> &'static str {
    use unfold_core::QuoteSelection;
    match surface.quote_selection() {
        QuoteSelection::All => "all",
        QuoteSelection::OtmOnly => "otm_only",
        QuoteSelection::ContractDefault => "contract_default",
    }
}

/// Coordinate changes on a borrowed distribution survive across binding calls.
#[derive(Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Coordinate {
    Price,
    Normalized,
    LogReturns,
}

/// Each end can come from a different view after successive conditions.
#[derive(Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct Restriction {
    low: Option<Endpoint>,
    high: Option<Endpoint>,
}

#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
struct Endpoint {
    coordinate: Coordinate,
    value: f64,
}

impl Endpoint {
    fn display(self, coordinate: Coordinate, forward: f64) -> f64 {
        if self.coordinate == coordinate {
            return self.value;
        }
        let ratio = match self.coordinate {
            Coordinate::Price => self.value / forward,
            Coordinate::Normalized => self.value,
            Coordinate::LogReturns => self.value.exp(),
        };
        match coordinate {
            Coordinate::Price => ratio * forward,
            Coordinate::Normalized => ratio,
            Coordinate::LogReturns => ratio.ln(),
        }
    }
}

impl Coordinate {
    fn view(self, base: unfold_core::Distribution<'_>) -> unfold_core::Distribution<'_> {
        match self {
            Self::Price => base,
            Self::Normalized => base.normalized(),
            Self::LogReturns => base.log_returns(),
        }
    }

    pub fn distribution(
        self,
        expiry: unfold_core::Expiry<'_>,
        restriction: Option<Restriction>,
    ) -> unfold_core::Result<unfold_core::Distribution<'_>> {
        self.distribution_of(expiry.distribution(), expiry.forward(), restriction)
    }

    pub fn distribution_of(
        self,
        price: unfold_core::Distribution<'_>,
        forward: f64,
        restriction: Option<Restriction>,
    ) -> unfold_core::Result<unfold_core::Distribution<'_>> {
        let Some(r) = restriction else {
            return Ok(self.view(price));
        };
        if r.low.is_none() && r.high.is_none() {
            return self.view(price).condition(..);
        }
        if self == Self::Price {
            let price_value = |end: Endpoint| end.display(self, forward);
            return price.condition(bounds(r.low.map(price_value), r.high.map(price_value)));
        }
        // Apply each endpoint in its original units before selecting the output view.
        let mut view = price;
        // Apply ratios last so distinct ratios with the same logarithm stay distinct.
        for coordinate in [Self::Price, Self::LogReturns, Self::Normalized] {
            let select = |end: Endpoint| (end.coordinate == coordinate).then_some(end.value);
            let low = r.low.and_then(select);
            let high = r.high.and_then(select);
            if low.is_some() || high.is_some() {
                view = coordinate.view(view).condition(bounds(low, high))?;
            }
        }
        Ok(self.view(view))
    }

    pub fn condition(
        self,
        expiry: unfold_core::Expiry<'_>,
        previous: Option<Restriction>,
        low: Option<f64>,
        high: Option<f64>,
    ) -> unfold_core::Result<Restriction> {
        self.condition_of(expiry.distribution(), expiry.forward(), previous, low, high)
    }

    pub fn condition_of(
        self,
        price: unfold_core::Distribution<'_>,
        forward: f64,
        previous: Option<Restriction>,
        low: Option<f64>,
        high: Option<f64>,
    ) -> unfold_core::Result<Restriction> {
        // Validate before intersection so a redundant bound cannot hide NaN,
        // infinity, or an unrepresentable coordinate conversion.
        self.distribution_of(price, forward, previous)?
            .condition(bounds(low, high))?;
        let previous = previous.unwrap_or_default();
        let intersect =
            |old: Option<Endpoint>, new: Option<f64>, tighter: fn(f64, f64) -> bool| match new {
                Some(value) if old.is_none_or(|end| tighter(value, end.display(self, forward))) => {
                    Some(Endpoint {
                        coordinate: self,
                        value,
                    })
                }
                _ => old,
            };
        Ok(Restriction {
            low: intersect(
                previous.low,
                low.filter(|&x| self == Self::LogReturns || x > 0.),
                |x, y| x > y,
            ),
            high: intersect(previous.high, high, |x, y| x < y),
        })
    }
}

/// Convert optional strike prices to inclusive range bounds.
pub fn strike_bounds(
    low: Option<f64>,
    high: Option<f64>,
) -> (std::ops::Bound<f64>, std::ops::Bound<f64>) {
    bounds(low, high)
}

/// Binding endpoints are inclusive when supplied.
fn bounds(low: Option<f64>, high: Option<f64>) -> (std::ops::Bound<f64>, std::ops::Bound<f64>) {
    use std::ops::Bound::Included;
    use std::ops::Bound::Unbounded;
    (
        low.map_or(Unbounded, Included),
        high.map_or(Unbounded, Included),
    )
}

#[cfg(test)]
mod tests {
    use std::ops::Bound::Included;
    use std::ops::Bound::Unbounded;

    use unfold_core::ContractSpec;
    use unfold_core::DeltaBasis;
    use unfold_core::ExerciseStyle::European;
    use unfold_core::ExpiryQuotes;
    use unfold_core::OptionChain;
    use unfold_core::PremiumStyle::FuturesStyle;
    use unfold_core::Quote;
    use unfold_core::unfold;

    use super::Coordinate::LogReturns;
    use super::Coordinate::Normalized;
    use super::ModelFreeVariance;
    use super::VarianceBreakdown;
    use super::delta_basis;
    use super::delta_basis_name;
    use super::strike_bounds;

    #[test]
    fn delta_bases_round_trip_only_canonical_names() {
        for (name, basis) in [
            ("forward", DeltaBasis::Forward),
            ("discounted_forward", DeltaBasis::DiscountedForward),
            ("spot", DeltaBasis::Spot),
        ] {
            assert_eq!(delta_basis(name), Ok(basis));
            assert_eq!(delta_basis_name(basis), name);
        }
        for name in ["unknown", "FORWARD", ""] {
            assert!(delta_basis(name).is_err(), "{name:?}");
        }
    }

    #[test]
    fn optional_strike_bounds_are_inclusive() {
        assert_eq!(strike_bounds(None, None), (Unbounded, Unbounded));
        assert_eq!(strike_bounds(Some(0.), None), (Included(0.), Unbounded));
        assert_eq!(strike_bounds(None, Some(3.)), (Unbounded, Included(3.)));
        assert_eq!(
            strike_bounds(Some(1.), Some(2.)),
            (Included(1.), Included(2.))
        );
    }

    #[test]
    fn variance_fields_preserve_optional_measures() {
        let breakdown = Some(VarianceBreakdown {
            quoted: 0.0625,
            left_tail: 0.125,
            right_tail: 0.0625,
        });
        let convert = |variance, breakdown| {
            ModelFreeVariance::from(unfold_core::ModelFreeVariance {
                variance,
                breakdown,
            })
        };
        assert_eq!(
            convert(0.25, breakdown),
            ModelFreeVariance {
                variance: 0.25,
                vol: 0.5,
                quoted_vol: Some(0.25),
                tail_share: Some(0.75),
                breakdown,
            }
        );
        let full = convert(0.25, None);
        assert_eq!(full.vol, 0.5);
        assert_eq!(full.breakdown, None);
        assert_eq!(full.quoted_vol, None);
        assert_eq!(full.tail_share, None);
        let zero = convert(
            0.,
            Some(VarianceBreakdown {
                quoted: 0.,
                left_tail: 0.,
                right_tail: 0.,
            }),
        );
        assert_eq!(zero.quoted_vol, Some(0.));
        assert_eq!(zero.tail_share, None);
    }

    #[test]
    fn mixed_bounds_survive_rebuilding_the_view() -> unfold_core::Result<()> {
        let mut book = ExpiryQuotes::new(0.25, vec![Quote::call(100., 3.9, 4.1)]);
        book.public_forward = Some(100.);
        let spec = ContractSpec::linear_futures(European, FuturesStyle);
        let fit = unfold(&OptionChain::new(spec, 0.01, vec![book]))?;
        let expiry = fit.surface.expiry(0).unwrap();
        let log = LogReturns.condition(expiry, None, Some(0.1), None)?;
        let mixed = Normalized.condition(expiry, Some(log), Some(1.), Some(1.3))?;
        let view = LogReturns.distribution(expiry, Some(mixed))?;
        assert!(view.density(0.1) > 0.);
        assert_eq!(view.density(f64::from_bits(0.1_f64.to_bits() - 1)), 0.);
        assert_eq!(view.normalized().prob_above(1.3), 0.);
        Ok(())
    }
}
