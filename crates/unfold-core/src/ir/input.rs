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

//! External option chain inputs and their wire representation.

use std::result;

use serde::Deserialize;
use serde::Deserializer;
use serde::Serialize;
use serde::Serializer;
use serde::ser::Error;

use crate::ir::contract::ContractSpec;
use crate::ir::contract::OptionKind;

/// Maximum number of distinct expiries accepted in a single option chain.
pub(crate) const MAX_EXPIRIES: usize = 256;

/// Built-in annualized rate deadband and Huber scale (25 bp) for external rate curves.
pub(crate) const RATE_DEADBAND: f64 = 0.0025;

/// Minimum allowed ex-dividend time in years, matching the tree cash-flow filter.
pub(crate) const MIN_DIVIDEND_EX_TIME: f64 = 1e-9;

// serde_json would encode NaN and infinity as null, indistinguishable from a missing quote.
pub(crate) fn serialize_finite<T, S>(value: &T, serializer: S) -> result::Result<S::Ok, S::Error>
where
    T: Copy + Into<Option<f64>> + Serialize,
    S: Serializer,
{
    if (*value).into().is_some_and(|x| !x.is_finite()) {
        return Err(S::Error::custom("non-finite floating-point value"));
    }

    value.serialize(serializer)
}

// Duplicate detection and snapshot matching must use the same tolerance.
pub(crate) fn same_maturity(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12
}

fn deserialize_null_default<'de, D, T>(deserializer: D) -> result::Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// One tenor point on an external risk-free zero-rate curve.
///
/// Rates are annualized and continuously compounded as decimals (for example,
/// `0.045` for 4.5%), so the implied discount factor is `exp(-zero_rate * maturity)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RatePoint {
    /// Positive, finite time to maturity in years (same units as [`ExpiryQuotes::maturity`]).
    #[serde(serialize_with = "serialize_finite")]
    pub maturity: f64,
    /// Finite annualized continuously compounded zero rate as a decimal.
    #[serde(serialize_with = "serialize_finite")]
    pub zero_rate: f64,
}

impl RatePoint {
    /// Construct a rate curve point from a maturity in years and annualized continuous zero rate.
    pub const fn new(maturity: f64, zero_rate: f64) -> Self {
        Self {
            maturity,
            zero_rate,
        }
    }

    /// Construct a rate curve point from a maturity in years and discount factor `D(T) = exp(-r
    /// T)`.
    ///
    /// Invalid values are caught consistently by [`OptionChain::validate`].
    pub fn from_discount(maturity: f64, discount_factor: f64) -> Self {
        Self {
            maturity,
            zero_rate: -discount_factor.ln() / maturity,
        }
    }
}

/// One declared discrete cash dividend on a linear American spot option chain.
///
/// Supply `ex_time` in years from the snapshot (same units as [`ExpiryQuotes::maturity`]).
/// Use [`Self::date_only`] to pin only the ex-dividend date while inferring the cash amount
/// from option quotes, or [`Self::cash`] to additionally supply a soft cash-amount prior.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeclaredDividend {
    /// Finite ex-dividend time in years, strictly between `1e-9` and the last listed expiry.
    #[serde(serialize_with = "serialize_finite")]
    pub ex_time: f64,
    /// Optional declared cash dividend per share in strike units.
    ///
    /// Leave `None` (the default) to supply only the exact ex-dividend date without
    /// an amount target. When supplied, acts as a soft present-value prior in the
    /// American solver rather than a hard constraint.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub amount: Option<f64>,
}

impl DeclaredDividend {
    /// Declare an ex-dividend time without constraining its cash amount.
    pub const fn date_only(ex_time: f64) -> Self {
        Self {
            ex_time,
            amount: None,
        }
    }

    /// Declare an ex-dividend time together with a cash dividend per share in strike units.
    pub const fn cash(ex_time: f64, amount: f64) -> Self {
        Self {
            ex_time,
            amount: Some(amount),
        }
    }
}

/// Bid and ask premiums for one call or put at a single strike.
///
/// Supply at least one price. All prices must be finite and positive, with
/// bid at or below ask. [`SettlementKind`](crate::SettlementKind) determines the premium units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Quote {
    /// Positive, finite strike in the same units as the forward.
    #[serde(serialize_with = "serialize_finite")]
    pub strike: f64,
    /// Call or put at this strike.
    pub kind: OptionKind,
    /// Bid premium, or `None` for an ask-only quote.
    #[serde(serialize_with = "serialize_finite")]
    pub bid: Option<f64>,
    /// Ask premium, or `None` for a bid-only quote.
    #[serde(serialize_with = "serialize_finite")]
    pub ask: Option<f64>,
    /// Positive, finite premium increment overriding [`OptionChain::tick`].
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub tick: Option<f64>,
    /// Optional display identifier. Repeated labels are fine.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

impl Quote {
    /// Quote both bid and ask for a call.
    pub fn call(strike: f64, bid: f64, ask: f64) -> Self {
        Self::new(OptionKind::Call, strike, Some(bid), Some(ask))
    }

    /// Quote both bid and ask for a put.
    pub fn put(strike: f64, bid: f64, ask: f64) -> Self {
        Self::new(OptionKind::Put, strike, Some(bid), Some(ask))
    }

    /// Quote a bid when the ask is unavailable.
    pub fn bid_only(kind: OptionKind, strike: f64, bid: f64) -> Self {
        Self::new(kind, strike, Some(bid), None)
    }

    /// Quote an ask when the bid is unavailable.
    pub fn ask_only(kind: OptionKind, strike: f64, ask: f64) -> Self {
        Self::new(kind, strike, None, Some(ask))
    }

    /// Whether this contract has both prices. Use [`OptionChain::validate`] to check their values.
    pub fn has_bid_and_ask(&self) -> bool {
        self.bid.is_some() && self.ask.is_some()
    }

    fn new(kind: OptionKind, strike: f64, bid: Option<f64>, ask: Option<f64>) -> Self {
        Self {
            strike,
            kind,
            bid,
            ask,
            tick: None,
            label: None,
        }
    }
}

/// Call and put quotes sharing one time to expiry.
///
/// Futures expiries are independent by default. Set the same [delivery](Self::delivery)
/// on expiries written on the same futures contract, even if other deliveries intervene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpiryQuotes {
    /// Positive, finite time to expiry in years, e.g. `90.0 / 365.0` for 90 days.
    #[serde(serialize_with = "serialize_finite")]
    pub maturity: f64,
    /// Optional key for looking up a fitted expiry with `expiry_by_label`.
    /// Must be nonblank and unique within the chain.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Nonblank, case-sensitive futures contract identifier. Leave unset for spot
    /// and inverse contracts. Unlike a label, a delivery may repeat.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delivery: Option<String>,
    /// Positive, finite forward in strike units. Used directly for inverse
    /// contracts and as a weighted input for futures. Leave unset for linear spot.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub public_forward: Option<f64>,
    /// At least one quote, with at most one call and one put per strike.
    pub quotes: Vec<Quote>,
}

impl ExpiryQuotes {
    /// Collect quotes for one maturity in years, leaving the label, delivery and forward unset.
    pub fn new(maturity: f64, quotes: Vec<Quote>) -> Self {
        Self {
            maturity,
            label: None,
            delivery: None,
            public_forward: None,
            quotes,
        }
    }
}

/// A snapshot of option quotes grouped by expiry for [`unfold`](crate::unfold).
///
/// Supply expiries in any order. Validation reports indices in input order.
/// The fitted surface orders expiries by increasing maturity.
/// Serialization rejects non-finite numbers so they cannot become missing
/// values in JSON. Use [`Self::validate`] to check the full snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptionChain {
    /// Contract conventions shared by every quote.
    pub spec: ContractSpec,
    /// Positive, finite premium increment used when [`Quote::tick`] is absent.
    #[serde(serialize_with = "serialize_finite")]
    pub tick: f64,
    /// Optional positive, finite spot in strike units. It guides carry estimation
    /// and can provide a fallback forward for futures and inverse contracts. For a
    /// single American spot expiry, it fixes the spot used for immediate exercise.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub spot_ref: Option<f64>,
    /// Identifies the instrument in error messages.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Optional external risk-free zero-rate curve (annualized, continuously compounded).
    ///
    /// Leave empty (the default) for reference-free calibration. Points may be supplied
    /// in any order with distinct positive maturities separated by more than `1e-12` years.
    /// Only upfront linear contracts accept a non-empty curve.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "deserialize_null_default"
    )]
    pub rate_curve: Vec<RatePoint>,
    /// Optional declared discrete cash dividends for linear American spot chains.
    ///
    /// Leave empty (the default) to place inferred dividends at expiry window midpoints.
    /// Events may be supplied in any order, with at most one event strictly inside each
    /// expiry window and none at or beyond the last listed expiry. Only linear American
    /// spot contracts accept a non-empty list.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "deserialize_null_default"
    )]
    pub declared_dividends: Vec<DeclaredDividend>,
    /// One to 256 expiries with distinct maturities, separated by more than `1e-12` years.
    pub expiries: Vec<ExpiryQuotes>,
}

impl OptionChain {
    /// Assemble a snapshot. [`unfold`](crate::unfold) validates it before fitting.
    pub fn new(spec: ContractSpec, tick: f64, expiries: Vec<ExpiryQuotes>) -> Self {
        Self {
            spec,
            tick,
            spot_ref: None,
            label: None,
            rate_curve: Vec::new(),
            declared_dividends: Vec::new(),
            expiries,
        }
    }
}
