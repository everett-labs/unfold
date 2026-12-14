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

use crate::chain::OptionKind;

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
    Stripped(&'a [ExercisePremium]),
}

impl ExercisePremiums<'_> {
    pub fn is_stripped(self) -> bool {
        matches!(self, Self::Stripped(_))
    }

    pub fn at(self, row: usize) -> ExercisePremium {
        match self {
            Self::Unstripped => ExercisePremium::ZERO,
            Self::Stripped(values) => values[row],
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
    pub fn strip_exercise(self, premium: ExercisePremium) -> EuropeanSpread {
        let bid = self.bid.strip_exercise(premium);
        let ask = EuropeanPrice((self.ask.value() - premium.value()).max(bid.value()));
        EuropeanSpread { bid, ask }
    }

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

#[derive(Clone, Copy)]
pub(crate) struct EuropeanSpread {
    pub bid: EuropeanPrice,
    pub ask: EuropeanPrice,
}

impl EuropeanSpread {
    pub fn midpoint(self) -> EuropeanPrice {
        EuropeanPrice(0.5 * (self.bid.value() + self.ask.value()))
    }

    pub fn minus(self, other: Self) -> PriceDifference {
        PriceDifference {
            bid: self.bid.value() - other.ask.value(),
            ask: self.ask.value() - other.bid.value(),
        }
    }

    pub fn to_normalized_call(self, kind: OptionKind, scale: f64, x: f64) -> NormalizedCallSpread {
        NormalizedCallSpread {
            bid: self.bid.to_normalized_call(kind, scale, x),
            ask: self.ask.to_normalized_call(kind, scale, x),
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
    pub fn value(self) -> f64 {
        self.0
    }
}

#[derive(Clone, Copy)]
pub(crate) struct NormalizedCallSpread {
    pub bid: NormalizedCall,
    pub ask: NormalizedCall,
}

impl NormalizedCallSpread {
    pub fn width(self) -> f64 {
        self.ask.value() - self.bid.value()
    }

    pub fn midpoint(self) -> NormalizedCall {
        NormalizedCall(0.5 * (self.bid.value() + self.ask.value()))
    }
}
