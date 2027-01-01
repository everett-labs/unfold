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

//! Contract specifications, option rights, and quote-selection rules.

use std::result;

use serde::Deserialize;
use serde::Deserializer;
use serde::Serialize;
use serde::de::Error as DeError;

use crate::ir::prices::NormalizedCall;
use crate::ir::prices::RawPrice;
use crate::support::error::Result;
use crate::support::error::UnfoldError;

/// When the holder may exercise an option.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExerciseStyle {
    /// Only at expiry.
    European,
    /// At or before expiry.
    American,
}

/// Basis for Delta queries, Black Greeks, and sticky-moneyness surface Greeks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeltaBasis {
    /// Undiscounted Black-76 forward basis (multiplier 1) for all contracts.
    #[default]
    Forward,
    /// D(T) for upfront linear, one for futures-style margin. Unavailable for inverse.
    DiscountedForward,
    /// Continuous-yield spot delta with multiplier A(T) / S0, only for linear spot.
    Spot,
}

/// Whether the chain shares a spot price or uses separate futures prices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnderlyingKind {
    /// All expiries share a single spot price.
    Spot,
    /// Each delivery has its own futures price.
    Futures,
}

/// Units for option premiums and payoffs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SettlementKind {
    /// Linear settlement in quote currency (USD, CNY, USDC, ...).
    Linear,
    /// Coin-margined inverse settlement in underlying units (Deribit / OKX BTC & ETH).
    Inverse,
}

/// How premiums are paid and discounted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PremiumStyle {
    /// Standard upfront premium discounted by D(T) = exp(-r T).
    Upfront,
    /// Daily mark-to-market margining with a discount factor of one.
    FuturesStyle,
}

/// Exercise, underlying, settlement and premium conventions shared by an entire chain.
///
/// Choose [`Self::linear_spot`], [`Self::linear_futures`] or [`Self::inverse_spot`].
/// Use [`Self::try_new`] when all four conventions come from input data.
/// Deserialization checks the same rules.
///
/// ```compile_fail,E0616
/// use unfold_core::{ContractSpec, ExerciseStyle};
///
/// let mut spec = ContractSpec::inverse_spot();
/// spec.exercise = ExerciseStyle::American;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ContractSpec {
    exercise: ExerciseStyle,
    underlying: UnderlyingKind,
    settlement: SettlementKind,
    premium_style: PremiumStyle,
}

impl<'de> Deserialize<'de> for ContractSpec {
    fn deserialize<D: Deserializer<'de>>(d: D) -> result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "ContractSpec", deny_unknown_fields)]
        struct Fields {
            exercise: ExerciseStyle,
            underlying: UnderlyingKind,
            settlement: SettlementKind,
            #[serde(default = "default_premium_style")]
            premium_style: PremiumStyle,
        }

        fn default_premium_style() -> PremiumStyle {
            PremiumStyle::Upfront
        }

        let fields = Fields::deserialize(d)?;
        Self::try_new(
            fields.exercise,
            fields.underlying,
            fields.settlement,
            fields.premium_style,
        )
        .map_err(|err| DeError::custom(err.message()))
    }
}

impl Default for ContractSpec {
    fn default() -> Self {
        Self::linear_spot(ExerciseStyle::European)
    }
}

impl ContractSpec {
    /// Linear settlement on spot with the premium paid upfront.
    pub const fn linear_spot(exercise: ExerciseStyle) -> Self {
        Self {
            exercise,
            underlying: UnderlyingKind::Spot,
            settlement: SettlementKind::Linear,
            premium_style: PremiumStyle::Upfront,
        }
    }

    /// Linear settlement on futures with upfront or daily-margined premiums.
    pub const fn linear_futures(exercise: ExerciseStyle, premium_style: PremiumStyle) -> Self {
        Self {
            exercise,
            underlying: UnderlyingKind::Futures,
            settlement: SettlementKind::Linear,
            premium_style,
        }
    }

    /// Inverse settlement on spot with European exercise and the premium paid upfront.
    pub const fn inverse_spot() -> Self {
        Self {
            exercise: ExerciseStyle::European,
            underlying: UnderlyingKind::Spot,
            settlement: SettlementKind::Inverse,
            premium_style: PremiumStyle::Upfront,
        }
    }

    /// Build a specification from four conventions.
    ///
    /// # Errors
    ///
    /// Returns an error for any combination marked **No** below.
    ///
    /// | Exercise   | Underlying | Settlement | `Upfront` | `FuturesStyle` |
    /// |------------|------------|------------|:---------:|:--------------:|
    /// | `European` | `Spot`     | `Linear`   |    Yes    |       No       |
    /// | `American` | `Spot`     | `Linear`   |    Yes    |       No       |
    /// | `European` | `Spot`     | `Inverse`  |    Yes    |       No       |
    /// | `American` | `Spot`     | `Inverse`  |    No     |       No       |
    /// | `European` | `Futures`  | `Linear`   |    Yes    |      Yes       |
    /// | `American` | `Futures`  | `Linear`   |    Yes    |      Yes       |
    /// | `European` | `Futures`  | `Inverse`  |    No     |       No       |
    /// | `American` | `Futures`  | `Inverse`  |    No     |       No       |
    pub fn try_new(
        exercise: ExerciseStyle,
        underlying: UnderlyingKind,
        settlement: SettlementKind,
        premium_style: PremiumStyle,
    ) -> Result<Self> {
        use ExerciseStyle::American;
        use ExerciseStyle::European;
        use PremiumStyle::FuturesStyle;
        use PremiumStyle::Upfront;
        use SettlementKind::Inverse;
        use SettlementKind::Linear;
        use UnderlyingKind::Futures;
        use UnderlyingKind::Spot;

        let reason = match (exercise, underlying, settlement, premium_style) {
            (_, Spot, Linear, Upfront) => return Ok(Self::linear_spot(exercise)),
            (_, Futures, Linear, _) => return Ok(Self::linear_futures(exercise, premium_style)),
            (European, Spot, Inverse, Upfront) => return Ok(Self::inverse_spot()),
            (_, Spot, _, FuturesStyle) => "futures-style margining requires futures",
            (_, Futures, Inverse, _) => "inverse settlement requires a spot underlying",
            (American, Spot, Inverse, Upfront) => {
                "inverse settlement with American exercise is not supported"
            }
        };
        exn::bail!(UnfoldError::invalid_input(reason))
    }

    /// When the holder may exercise.
    pub fn exercise(self) -> ExerciseStyle {
        self.exercise
    }

    /// Whether options are written on spot or futures.
    pub fn underlying(self) -> UnderlyingKind {
        self.underlying
    }

    /// Units for premiums and payoffs.
    pub fn settlement(self) -> SettlementKind {
        self.settlement
    }

    /// Whether premiums are paid upfront or margined daily.
    pub fn premium_style(self) -> PremiumStyle {
        self.premium_style
    }

    /// Whether the holder can exercise early.
    #[inline]
    pub fn is_american(self) -> bool {
        self.exercise == ExerciseStyle::American
    }

    /// Whether the option is written on a futures contract, regardless of [`Self::premium_style`].
    #[inline]
    pub fn is_futures(self) -> bool {
        self.underlying == UnderlyingKind::Futures
    }

    /// Whether the premium is quoted in units of the underlying.
    #[inline]
    pub fn is_inverse(self) -> bool {
        self.settlement == SettlementKind::Inverse
    }

    /// Whether daily margining fixes the discount factor at one.
    #[inline]
    pub fn is_futures_style_margin(self) -> bool {
        self.premium_style == PremiumStyle::FuturesStyle
    }

    /// Whether a delivery with no two-sided OTM quotes may fall back to `All`.
    #[inline]
    pub(crate) fn allows_delivery_fallback(self) -> bool {
        self.is_american() && self.is_futures() && !self.is_futures_style_margin()
    }
}

/// Whether the contract is a call or a put.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptionKind {
    /// Right to buy at the strike.
    Call,
    /// Right to sell at the strike.
    Put,
}

impl OptionKind {
    #[inline]
    pub(crate) fn intrinsic(self, underlying: f64, strike: f64) -> f64 {
        match self {
            Self::Call => (underlying - strike).max(0.0),
            Self::Put => (strike - underlying).max(0.0),
        }
    }

    // At the forward, use the call. Keep the same tolerance for fitting and scoring.
    pub(crate) fn is_otm(self, x: f64) -> bool {
        match self {
            Self::Call => x >= 1.0 - 1e-12,
            Self::Put => x < 1.0 - 1e-12,
        }
    }

    /// ITM by more than a fraction of the forward, measured in x = K/F.
    pub(crate) fn is_itm_beyond(self, x: f64, margin: f64) -> bool {
        match self {
            Self::Call => x < 1.0 - margin,
            Self::Put => x > 1.0 + margin,
        }
    }

    /// The preliminary curve uses raw prices as European proxies.
    /// Convert puts by put-call parity c - p = 1 - x.
    pub(crate) fn pilot_call(self, price: RawPrice, scale: f64, x: f64) -> NormalizedCall {
        NormalizedCall::new(match self {
            Self::Call => price.value() / scale,
            Self::Put => price.value() / scale + (1.0 - x),
        })
    }
}

/// Which quotes to use for surface calibration and quote-fit metrics.
///
/// Carry estimation still uses available call/put pairs.
///
/// | Contract | `ContractDefault` | `All` | `OtmOnly` |
/// | --- | --- | --- | --- |
/// | Linear spot | `All` | Allowed | Allowed |
/// | Linear futures | `OtmOnly` | Allowed | Allowed |
/// | Inverse spot | `OtmOnly` | Rejected | Allowed |
///
/// For American options, the table gives the default rule for reporting and
/// scoring. An upfront futures delivery switches to `All` if no two-sided OTM
/// quote survives screening at its initial forward.
///
/// With `ContractDefault`, the preliminary American fit follows the same rule
/// and skips unpaired upfront quotes more than 3% in the money. The joint fit
/// considers all listed quotes, subject to the usual quality filters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum QuoteSelection {
    /// Choose from the chain's [`ContractSpec`] on each fit.
    #[default]
    ContractDefault,
    /// Consider both ITM and OTM quotes, subject to the usual quality filters.
    All,
    /// Use calls at or above the forward and puts below the forward.
    ///
    /// For American options, the joint fit retains both legs of executable
    /// parity pairs and all OTM quotes, excluding unpaired ITM quotes based
    /// on the initial forward. Scoring and reported strike ranges use only
    /// quotes that are OTM at the fitted forward.
    OtmOnly,
}

impl QuoteSelection {
    pub(crate) fn resolve(self, spec: ContractSpec) -> Result<ResolvedQuoteSelection> {
        Ok(match self {
            Self::ContractDefault if spec.is_futures() || spec.is_inverse() => {
                ResolvedQuoteSelection::OtmOnly
            }
            Self::All if spec.is_inverse() => exn::bail!(UnfoldError::invalid_input(
                "QuoteSelection::All is invalid for inverse settlement. Use ContractDefault or OtmOnly."
            )),
            Self::ContractDefault | Self::All => ResolvedQuoteSelection::All,
            Self::OtmOnly => ResolvedQuoteSelection::OtmOnly,
        })
    }
}

/// Only concrete selections reach the solver and the fitted surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ResolvedQuoteSelection {
    All,
    OtmOnly,
}

impl ResolvedQuoteSelection {
    pub(crate) fn includes(self, kind: OptionKind, moneyness: f64) -> bool {
        self == Self::All || kind.is_otm(moneyness)
    }
}
