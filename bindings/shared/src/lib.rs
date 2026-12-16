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
pub use evaluate::validate_fields;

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
#[derive(Clone, Copy, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Coordinate {
    Price,
    Normalized,
    LogReturns,
}

/// Price bounds stay in their original units until a ratio or log view
/// tightens them. Log bounds are stored as ratios to avoid repeated exp/ln.
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub enum Restriction {
    Price(Option<f64>, Option<f64>),
    Normalized(Option<f64>, Option<f64>),
}

impl Restriction {
    fn endpoints(self, coordinate: Coordinate, forward: f64) -> (Option<f64>, Option<f64>) {
        match (self, coordinate) {
            (Self::Price(a, b), Coordinate::Price) => (a, b),
            (Self::Price(a, b), _) => (a.map(|x| x / forward), b.map(|x| x / forward)),
            (Self::Normalized(a, b), Coordinate::Price) => {
                (a.map(|x| x * forward), b.map(|x| x * forward))
            }
            (Self::Normalized(a, b), _) => (a, b),
        }
    }
}

impl Coordinate {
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
        let base = match self {
            Self::Price => price,
            Self::Normalized | Self::LogReturns => price.normalized(),
        };
        let view = match restriction {
            None => base,
            Some(r) => {
                let (lo, hi) = r.endpoints(self, forward);
                base.condition(bounds(lo, hi))?
            }
        };
        Ok(match self {
            Self::LogReturns => view.log_returns(),
            _ => view,
        })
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
        let (start, end) = previous
            .map(|r| r.endpoints(self, forward))
            .unwrap_or_default();
        // Match core's exact endpoint projection before applying exp.
        let endpoint = |value: f64| match self {
            Self::LogReturns => [start, end]
                .into_iter()
                .flatten()
                .find(|x| x.ln() == value)
                .unwrap_or_else(|| value.exp()),
            _ => value,
        };
        let lo = start
            .into_iter()
            .chain(low.map(endpoint))
            .filter(|x| *x > 0.)
            .reduce(f64::max);
        let hi = end.into_iter().chain(high.map(endpoint)).reduce(f64::min);
        Ok(match self {
            Self::Price => Restriction::Price(lo, hi),
            Self::Normalized | Self::LogReturns => Restriction::Normalized(lo, hi),
        })
    }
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
