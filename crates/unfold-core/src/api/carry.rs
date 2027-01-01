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

use std::fmt;

use crate::ir::carry::Carry;
use crate::ir::carry::CarrySource;
use crate::ir::carry::ImpliedDividend;
use crate::query::carry::CarryPoint;
use crate::query::carry::CarryQuery;
use crate::query::carry::interpolate;
use crate::query::carry::interpolate_with;
use crate::support::error::Result;

/// Forward prices, discount factors and yields across fitted expiries.
///
/// Each column follows the ascending order
/// of [`maturities`](Self::maturities). For example, `forwards()[i]` and `sources()[i]`
/// describe the same expiry. A column is `None` when the contract cannot identify it.
/// Expiries on the same futures delivery share a forward. All deliveries
/// share the currency discount curve.
/// Use [`Self::interpolate`] for carry between listed maturities.
#[derive(Clone)]
pub struct CarryCurve {
    pub(super) data: Carry,
}

impl fmt::Debug for CarryCurve {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CarryCurve")
            .field("spec", &self.data.spec)
            .field("expiries", &self.data.expiries)
            .field("deliveries", &self.data.deliveries())
            .field("calendar", &self.data.calendar)
            .field("times", &self.data.times)
            .field("d", &self.data.d)
            .field("a", &self.data.a)
            .field("f", &self.data.f)
            .field("r", &self.data.r)
            .field("q", &self.data.q)
            .field("s0", &self.data.s0)
            .field("spot", &self.data.spot())
            .field("dividends", &self.data.dividends)
            .field("q_cont", &self.data.q_cont)
            .field("sources", &self.data.sources())
            .finish()
    }
}

impl CarryCurve {
    /// Expiry labels supplied with the quotes, ordered by maturity.
    pub fn labels(&self) -> &[Option<String>] {
        self.data.labels()
    }

    /// Futures delivery identifiers in maturity order. Each missing identifier
    /// denotes an independent expiry for futures. Spot entries are all `None`.
    pub fn deliveries(&self) -> &[Option<String>] {
        self.data.deliveries()
    }

    /// Times to expiry in years.
    pub fn maturities(&self) -> &[f64] {
        self.data.maturities()
    }

    /// Fitted spot for linear spot options, the supplied spot reference for
    /// inverse options, and `None` for futures.
    pub fn spot(&self) -> Option<f64> {
        self.data.spot()
    }

    /// Forward prices F(T).
    pub fn forwards(&self) -> &[f64] {
        self.data.forwards()
    }

    /// Discount factors D(T) for upfront linear contracts.
    pub fn discount_factors(&self) -> Option<&[f64]> {
        self.data.discount_factors()
    }

    /// Prepaid forwards A(T) = D(T) F(T) for upfront linear contracts.
    pub fn prepaid_forwards(&self) -> Option<&[f64]> {
        self.data.prepaid_forwards()
    }

    /// Continuously compounded zero rates -ln(D(T)) / T for upfront linear contracts.
    pub fn zero_rates(&self) -> Option<&[f64]> {
        self.data.zero_rates()
    }

    /// Total implied yields -ln(A(T) / S₀) / T, including discrete dividends.
    /// Only available for linear spot options.
    pub fn implied_yields(&self) -> Option<&[f64]> {
        self.data.implied_yields()
    }

    /// Implied discrete dividends in chronological order. Linear spot options
    /// return an empty slice if no dividends were detected. Futures and inverse
    /// options return `None`. Windows without dividends are omitted, so event
    /// indices do not correspond to [`maturities()`](Self::maturities).
    pub fn dividends(&self) -> Option<&[ImpliedDividend]> {
        self.data.dividends()
    }

    /// Origin of each forward, including any missing-data fallback.
    pub fn sources(&self) -> &[CarrySource] {
        self.data.sources()
    }

    /// Interpolate with smooth dividends and no explicit delivery.
    pub fn interpolate(&self, maturity: f64) -> Result<CarryPoint> {
        interpolate(&self.data, maturity)
    }

    /// Interpolate log-linearly up to the last fitted maturity. Spot curves
    /// extend back to time zero (exclusive) only when a spot price is available.
    /// Futures queries stay within one delivery's listed range. With multiple
    /// deliveries, specify a name unless querying an unnamed expiry exactly.
    /// Pass `curve.maturities()[j]` directly for an exact listed-node match.
    pub fn interpolate_with(&self, maturity: f64, query: CarryQuery<'_>) -> Result<CarryPoint> {
        interpolate_with(&self.data, maturity, query)
    }
}
