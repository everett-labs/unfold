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

//! Calibration prices in order of conversion. Raw and European prices are in
//! contract units. Only European prices can enter normalized call coordinates.

use crate::american::ExerciseFloor;
use crate::carry::CarryCurve;
use crate::chain::OptionKind;
use crate::chain::Row;

#[derive(Clone, Copy)]
pub(crate) struct ExercisePremium(f64);

impl ExercisePremium {
    pub const ZERO: Self = Self(0.0);

    pub fn new(value: f64) -> Self {
        Self(value)
    }

    pub fn value(self) -> f64 {
        self.0
    }
}

/// An initial pass and a fitted pass with zero premiums use different screens.
/// Stripped premiums are indexed by the original, unfiltered rows.
#[derive(Clone, Copy)]
pub(crate) enum ExercisePremiums<'a> {
    Unstripped,
    Adjusted {
        premiums: &'a [ExercisePremium],
        carry: &'a CarryCurve,
    },
}

impl ExercisePremiums<'_> {
    pub fn floor(self, j: usize) -> Option<ExerciseFloor> {
        match self {
            Self::Unstripped => None,
            Self::Adjusted { carry, .. } => Some(ExerciseFloor::new(carry, j)),
        }
    }
    pub fn at(self, row: usize) -> ExercisePremium {
        match self {
            Self::Unstripped => ExercisePremium::ZERO,
            Self::Adjusted { premiums, .. } => premiums[row],
        }
    }
}

/// A covered bid gives no lower bound on continuation. Keep the original
/// spread for precision and let its midpoint fade independently of the bid.
pub(crate) struct ContinuationEvidence {
    pub raw_bid: bool,
    pub bid: Option<RawPrice>,
    pub ask: Option<RawPrice>,
    pub spread: Option<RawSpread>,
    pub midpoint: Option<(RawPrice, f64)>,
    pub noise: f64,
}

impl ContinuationEvidence {
    pub fn new(row: &Row, floor: Option<&ExerciseFloor>) -> Self {
        let floor = floor.map(|f| f.value(row.kind, row.strike));
        let spread = row.raw_spread();
        let half = spread.map_or(0., |s| s.width() / 2.);
        let midpoint = spread.and_then(|s| {
            let mid = s.midpoint();
            let confidence = floor.map_or(1., |f| {
                let signal = (mid.value() - f).max(0.);
                (signal / signal.hypot(row.tick.max(half))).powi(2)
            });
            (confidence.is_finite() && confidence > 0.).then_some((mid, confidence))
        });
        Self {
            raw_bid: row.bid.is_some(),
            bid: row.bid.filter(|b| floor.is_none_or(|f| b.value() > f)),
            ask: row
                .ask
                .map(|a| floor.map_or(a, |f| RawPrice::new(a.value().max(f)))),
            spread,
            midpoint,
            noise: row.tick.hypot(half),
        }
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

    pub fn strip_exercise(self, premium: ExercisePremium) -> EuropeanPrice {
        EuropeanPrice((self.0 - premium.value()).max(0.0))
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

#[derive(Clone, Copy)]
pub(crate) struct EuropeanPrice(f64);

impl EuropeanPrice {
    pub fn value(self) -> f64 {
        self.0
    }

    /// Convert puts by put-call parity c - p = 1 - x.
    pub fn to_normalized_call(self, kind: OptionKind, scale: f64, x: f64) -> NormalizedCall {
        NormalizedCall(match kind {
            OptionKind::Call => self.0 / scale,
            OptionKind::Put => self.0 / scale + (1.0 - x),
        })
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
