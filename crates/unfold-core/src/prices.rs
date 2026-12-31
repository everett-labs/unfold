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

//! Contract prices and normalized call coordinates for calibration.

use crate::chain::OptionKind;

#[derive(Clone, Copy)]
pub(crate) struct ExercisePremium(f64);

impl ExercisePremium {
    pub fn new(value: f64) -> Self {
        Self(value)
    }

    pub fn value(self) -> f64 {
        self.0
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RawPrice(f64);

impl RawPrice {
    pub fn new(value: f64) -> Self {
        Self(value)
    }

    pub fn value(self) -> f64 {
        self.0
    }

    /// The preliminary curve uses raw prices as European proxies.
    /// Convert puts by put-call parity c - p = 1 - x.
    pub fn pilot_call(self, kind: OptionKind, scale: f64, x: f64) -> NormalizedCall {
        NormalizedCall(match kind {
            OptionKind::Call => self.0 / scale,
            OptionKind::Put => self.0 / scale + (1.0 - x),
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RawSpread {
    pub bid: RawPrice,
    pub ask: RawPrice,
}

impl RawSpread {
    pub fn width(self) -> f64 {
        self.ask.value() - self.bid.value()
    }

    pub fn midpoint(self) -> RawPrice {
        RawPrice(0.5 * (self.bid.value() + self.ask.value()))
    }

    pub fn minus(self, other: Self) -> PriceDifference {
        PriceDifference {
            bid: self.bid.value() - other.ask.value(),
            ask: self.ask.value() - other.bid.value(),
        }
    }
}

/// All feasible differences between two same-stage spreads, in contract units.
#[derive(Clone, Copy)]
pub(crate) struct PriceDifference {
    pub bid: f64,
    pub ask: f64,
}

impl PriceDifference {
    pub fn width(self) -> f64 {
        self.ask - self.bid
    }
}

#[derive(Clone, Copy)]
pub(crate) struct NormalizedCall(f64);

impl NormalizedCall {
    pub fn new(value: f64) -> Self {
        Self(value)
    }

    pub fn to_contract_call(self, scale: f64) -> EuropeanCall {
        EuropeanCall(self.0 * scale)
    }

    pub fn value(self) -> f64 {
        self.0
    }
}

/// European-equivalent call premium in contract units.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
pub(crate) struct EuropeanCall(f64);

impl EuropeanCall {
    pub fn value(self) -> f64 {
        self.0
    }
}

/// Premium under the fitted exercise style, in the same units as the quote.
#[derive(Clone, Copy)]
pub(crate) struct ContractPrice(f64);

impl ContractPrice {
    pub fn new(value: f64) -> Self {
        Self(value)
    }

    pub fn value(self) -> f64 {
        self.0
    }
}
