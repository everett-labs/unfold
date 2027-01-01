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

//! Option chain snapshots, contract specifications, and bid/ask quote rows.

pub(crate) mod contrast;
mod delivery;

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::collections::HashSet;
use std::ops::Range;
use std::result;

use serde::Deserialize;
use serde::Deserializer;
use serde::Serialize;
use serde::Serializer;
use serde::de::Error as DeError;
use serde::ser::Error;

use crate::prices::NormalizedCall;
use crate::prices::RawPrice;
use crate::prices::RawSpread;
use crate::support::error::Result;
use crate::support::error::ResultContextExt;
use crate::support::error::UnfoldError;
use crate::support::parallel::ScheduleOrder;
use crate::support::parallel::available_workers;
use crate::support::parallel::try_map_indices;

pub(crate) use crate::chain::delivery::DeliveryCalendar;
pub(crate) use crate::chain::delivery::DeliveryGroup;
pub(crate) use crate::chain::delivery::DeliveryGroupId;
pub(crate) use crate::chain::delivery::DeliveryPair;
pub(crate) use crate::chain::delivery::DeliverySlice;

/// Maximum number of distinct expiries accepted in a single option chain.
pub(crate) const MAX_EXPIRIES: usize = 256;

/// Built-in annualized rate deadband and Huber scale (25 bp) for external rate curves.
pub(crate) const RATE_DEADBAND: f64 = 0.0025;

/// When the holder may exercise an option.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExerciseStyle {
    /// Only at expiry.
    European,
    /// At or before expiry.
    American,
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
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

#[derive(Debug, Clone, Copy)]
struct RateNode {
    maturity: f64,
    zero_rate: f64,
    log_discount: f64,
}

/// Validated, maturity-sorted external risk-free zero-rate curve.
///
/// Interpolates log-linearly in discount factors between adjacent nodes and
/// extrapolates flat zero rates before the first node and after the last node.
#[derive(Debug, Clone)]
pub(crate) struct PreparedRateCurve {
    nodes: Vec<RateNode>,
}

impl PreparedRateCurve {
    fn from_points(spec: ContractSpec, points: &[RatePoint]) -> Result<Option<Self>> {
        if points.is_empty() {
            return Ok(None);
        }
        if spec.is_futures_style_margin() || spec.is_inverse() {
            exn::bail!(UnfoldError::invalid_input(
                "rate_curve requires an upfront linear contract"
            ));
        }
        let mut sorted = Vec::with_capacity(points.len());
        for (i, point) in points.iter().enumerate() {
            if !positive(point.maturity) || !point.zero_rate.is_finite() {
                exn::bail!(UnfoldError::invalid_input(format!(
                    "rate_curve[{i}]: maturity must be finite and positive and zero_rate must be finite"
                )));
            }
            let log_discount = -point.zero_rate * point.maturity;
            if !log_discount.is_finite() || !positive(log_discount.exp()) {
                exn::bail!(UnfoldError::invalid_input(format!(
                    "rate_curve[{i}]: implied discount factor must be finite and positive"
                )));
            }
            sorted.push((
                i,
                RateNode {
                    maturity: point.maturity,
                    zero_rate: point.zero_rate,
                    log_discount,
                },
            ));
        }
        sorted.sort_by(|(_, a), (_, b)| a.maturity.total_cmp(&b.maturity));
        for pair in sorted.windows(2) {
            let (i, a) = pair[0];
            let (j, b) = pair[1];
            if same_maturity(a.maturity, b.maturity) {
                exn::bail!(UnfoldError::invalid_input(format!(
                    "rate_curve[{i}] and rate_curve[{j}] have indistinguishable maturities"
                )));
            }
        }
        Ok(Some(Self {
            nodes: sorted.into_iter().map(|(_, node)| node).collect(),
        }))
    }

    pub(crate) fn log_discount(&self, maturity: f64) -> f64 {
        let i = self.nodes.partition_point(|n| n.maturity < maturity);
        if i == 0 {
            return -self.nodes[0].zero_rate * maturity;
        }
        if i == self.nodes.len() {
            return -self.nodes[i - 1].zero_rate * maturity;
        }
        let (l, r) = (self.nodes[i - 1], self.nodes[i]);
        let weight = (maturity - l.maturity) / (r.maturity - l.maturity);
        if weight == 1.0 {
            return r.log_discount;
        }
        let value = weight.mul_add(r.log_discount - l.log_discount, l.log_discount);
        if l.log_discount <= r.log_discount {
            value.min(r.log_discount)
        } else {
            value.max(r.log_discount)
        }
    }

    pub(crate) fn zero_rate(&self, maturity: f64) -> f64 {
        let i = self.nodes.partition_point(|n| n.maturity < maturity);
        if i == 0 {
            return self.nodes[0].zero_rate;
        }
        if i == self.nodes.len() {
            return self.nodes[i - 1].zero_rate;
        }
        -self.log_discount(maturity) / maturity
    }

    pub(crate) fn discount(&self, maturity: f64) -> f64 {
        self.log_discount(maturity).exp()
    }
}

/// Minimum allowed ex-dividend time in years, matching the tree cash-flow filter.
pub(crate) const MIN_DIVIDEND_EX_TIME: f64 = 1e-9;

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

/// Validated declared dividend mapped to its enclosing expiry window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PreparedDividend {
    pub ex_time: f64,
    pub weight: f64,
    pub amount: Option<f64>,
}

fn prepare_declared_dividends(
    spec: ContractSpec,
    sorted: &[(usize, &ExpiryQuotes)],
    dividends: &[DeclaredDividend],
) -> Result<Vec<Option<PreparedDividend>>> {
    if dividends.is_empty() {
        return Ok(vec![None; sorted.len()]);
    }
    let mut slots: Vec<Option<(usize, PreparedDividend)>> = vec![None; sorted.len()];
    if !(spec.is_american() && !spec.is_futures() && !spec.is_inverse()) {
        exn::bail!(UnfoldError::invalid_input(
            "declared_dividends requires a linear American spot contract"
        ));
    }
    let Some((_, last)) = sorted.last() else {
        exn::bail!(UnfoldError::invalid_input("chain has no expiries"));
    };
    let last_t = last.maturity;
    for (i, div) in dividends.iter().enumerate() {
        if !div.ex_time.is_finite() || div.ex_time <= MIN_DIVIDEND_EX_TIME {
            exn::bail!(UnfoldError::invalid_input(format!(
                "declared_dividends[{i}]: ex_time must be finite and greater than {MIN_DIVIDEND_EX_TIME:e}"
            )));
        }
        if div.amount.is_some_and(|v| !positive(v)) {
            exn::bail!(UnfoldError::invalid_input(format!(
                "declared_dividends[{i}]: amount must be finite and positive"
            )));
        }
        if div.ex_time > last_t || same_maturity(div.ex_time, last_t) {
            exn::bail!(UnfoldError::invalid_input(format!(
                "declared_dividends[{i}]: ex_time must be strictly before the last expiry"
            )));
        }
        let j = sorted.partition_point(|(_, e)| e.maturity < div.ex_time);
        let end = sorted[j].1.maturity;
        let start = j.checked_sub(1).map_or(0.0, |k| sorted[k].1.maturity);
        if same_maturity(div.ex_time, end) || (j > 0 && same_maturity(div.ex_time, start)) {
            exn::bail!(UnfoldError::invalid_input(format!(
                "declared_dividends[{i}]: ex_time is indistinguishable from a listed expiry"
            )));
        }
        let weight = (div.ex_time - start) / (end - start);
        if !(weight > 0.0 && weight < 1.0) {
            exn::bail!(UnfoldError::invalid_input(format!(
                "declared_dividends[{i}]: ex_time is indistinguishable from an expiry window boundary"
            )));
        }
        if let Some((prev_i, _)) = slots[j] {
            exn::bail!(UnfoldError::invalid_input(format!(
                "declared_dividends[{prev_i}] and declared_dividends[{i}] fall in the same expiry window"
            )));
        }
        slots[j] = Some((
            i,
            PreparedDividend {
                ex_time: div.ex_time,
                weight,
                amount: div.amount,
            },
        ));
    }
    Ok(slots.into_iter().map(|s| s.map(|(_, d)| d)).collect())
}

/// Bid and ask premiums for one call or put at a single strike.
///
/// Supply at least one price. All prices must be finite and positive, with
/// bid at or below ask. [`SettlementKind`] determines the premium units.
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
    /// Optional key for [`Surface::expiry_by_label`](crate::Surface::expiry_by_label).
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

    fn validate_terms(&self, j: usize, spec: ContractSpec) -> Result<()> {
        if !positive(self.maturity) || self.public_forward.is_some_and(|v| !positive(v)) {
            exn::bail!(UnfoldError::invalid_input(format!(
                "expiries[{j}]: maturity and any supplied forward must be finite and positive"
            )));
        }
        if let Some(id) = &self.delivery {
            if !spec.is_futures() || id.trim().is_empty() {
                exn::bail!(UnfoldError::invalid_input(format!(
                    "expiries[{j}]: delivery requires a futures contract and a nonblank identifier"
                )));
            }
        }
        if self.public_forward.is_some() && !(spec.is_futures() || spec.is_inverse()) {
            exn::bail!(UnfoldError::invalid_input(format!(
                "expiries[{j}]: public_forward requires futures or inverse settlement"
            )));
        }
        Ok(())
    }

    fn validate_quotes(&self, j: usize) -> Result<()> {
        if self.quotes.is_empty() {
            exn::bail!(UnfoldError::invalid_input(format!(
                "expiries[{j}]: no quotes"
            )));
        }
        let mut contracts = HashSet::with_capacity(self.quotes.len());
        for (i, quote) in self.quotes.iter().enumerate() {
            let invalid = |reason: &str| {
                UnfoldError::invalid_input(format!(
                    "expiries[{j}].quotes[{i}] ({:?}, strike {}): {reason}",
                    quote.kind, quote.strike
                ))
            };
            if !positive(quote.strike) || quote.tick.is_some_and(|v| !positive(v)) {
                exn::bail!(invalid("strike and tick must be finite and positive"));
            }
            if quote.bid.is_none() && quote.ask.is_none() {
                exn::bail!(invalid("missing both bid and ask"));
            }
            if quote.bid.is_some_and(|v| !positive(v)) || quote.ask.is_some_and(|v| !positive(v)) {
                exn::bail!(invalid("supplied bid and ask must be finite and positive"));
            }
            if matches!((quote.bid, quote.ask), (Some(bid), Some(ask)) if bid > ask) {
                exn::bail!(invalid("bid exceeds ask"));
            }
            if !contracts.insert((quote.strike.to_bits(), quote.kind)) {
                exn::bail!(invalid("duplicate contract"));
            }
        }
        Ok(())
    }
}

// Duplicate detection and snapshot matching must use the same tolerance.
pub(crate) fn same_maturity(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12
}

/// A snapshot of option quotes grouped by expiry for [`unfold`](crate::unfold).
///
/// Supply expiries in any order. Validation reports indices in input order.
/// The fitted [`Surface`](crate::Surface) orders expiries by increasing maturity.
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

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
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

    /// Check structure, contract uniqueness and quote validity. A valid snapshot
    /// may still lack enough bid/ask pairs for a fit.
    pub fn validate(&self) -> Result<()> {
        let sorted = self.validated_expiries()?;
        PreparedRateCurve::from_points(self.spec, &self.rate_curve)?;
        prepare_declared_dividends(self.spec, &sorted, &self.declared_dividends)?;
        Ok(())
    }

    /// Validate a separate snapshot before comparing it to a fitted surface.
    pub(crate) fn prepare_for(&self, spec: ContractSpec) -> Result<PreparedChain<'_>> {
        if self.spec != spec {
            exn::bail!(UnfoldError::invalid_input(
                "the chain and surface must have the same ContractSpec"
            ));
        }
        self.prepare()
    }

    fn validated_expiries(&self) -> Result<Vec<(usize, &ExpiryQuotes)>> {
        if self.expiries.is_empty() {
            exn::bail!(UnfoldError::insufficient_quotes("empty option chain"));
        }
        if self.expiries.len() > MAX_EXPIRIES {
            exn::bail!(UnfoldError::invalid_input(format!(
                "too many expiries (maximum {MAX_EXPIRIES})"
            )));
        }
        if !positive(self.tick) || self.spot_ref.is_some_and(|v| !positive(v)) {
            exn::bail!(UnfoldError::invalid_input(
                "tick and any supplied spot_ref must be finite and positive"
            ));
        }

        // Validate in input order. Carry the original indices through sorting
        // so even duplicate maturities point back to the caller's snapshot.
        let mut labels = HashMap::new();
        let mut sorted = Vec::with_capacity(self.expiries.len());
        for (j, expiry) in self.expiries.iter().enumerate() {
            expiry.validate_terms(j, self.spec).at_expiries([j])?;
            if let Some(label) = &expiry.label {
                let first = labels.insert(label, j);
                if label.trim().is_empty() || first.is_some() {
                    exn::bail!(
                        UnfoldError::invalid_input(format!(
                            "expiries[{j}]: empty or repeated expiry label {label:?}"
                        ))
                        .with_expiry_indices(first.into_iter().chain([j]))
                    );
                }
            }
            expiry.validate_quotes(j).at_expiries([j])?;
            sorted.push((j, expiry));
        }
        sorted.sort_by(|(_, a), (_, b)| a.maturity.total_cmp(&b.maturity));
        for pair in sorted.windows(2) {
            let (i, a) = pair[0];
            let (j, b) = pair[1];
            if same_maturity(a.maturity, b.maturity) {
                exn::bail!(
                    UnfoldError::invalid_input(format!(
                        "expiries[{i}] and expiries[{j}] have indistinguishable maturities"
                    ))
                    .with_expiry_indices([i, j])
                );
            }
        }
        Ok(sorted)
    }

    pub(crate) fn prepare(&self) -> Result<PreparedChain<'_>> {
        let sorted = self.validated_expiries()?;
        let rate_curve = PreparedRateCurve::from_points(self.spec, &self.rate_curve)?;
        let declared_dividends =
            prepare_declared_dividends(self.spec, &sorted, &self.declared_dividends)?;
        let mut rows = Vec::with_capacity(sorted.iter().map(|(_, e)| e.quotes.len()).sum());
        let mut pairs = Vec::with_capacity(sorted.len());
        let mut expiries = Vec::with_capacity(sorted.len());
        for ((input_index, expiry), declared_dividend) in sorted.into_iter().zip(declared_dividends)
        {
            let start = rows.len();
            // Positive finite strikes sort in the same order as their unsigned bits.
            let mut by_strike = BTreeMap::new();
            for quote in &expiry.quotes {
                if quote.has_bid_and_ask() || self.spec.is_american() {
                    let (call, put) = by_strike
                        .entry(quote.strike.to_bits())
                        .or_insert((None, None));
                    match quote.kind {
                        OptionKind::Call => *call = Some(rows.len()),
                        OptionKind::Put => *put = Some(rows.len()),
                    }
                }
                rows.push(Row {
                    strike: quote.strike,
                    kind: quote.kind,
                    bid: quote.bid.map(RawPrice::new),
                    ask: quote.ask.map(RawPrice::new),
                    tick: quote.tick.unwrap_or(self.tick),
                    opposite: None,
                });
            }
            let complete = by_strike.into_iter().filter_map(|(strike, (call, put))| {
                let (call, put) = (call?, put?);
                rows[call].opposite = Some(put);
                rows[put].opposite = Some(call);
                if self.spec.is_futures_style_margin()
                    && (rows[call].raw_spread().is_none() || rows[put].raw_spread().is_none())
                {
                    return None;
                }
                Some(StrikePair {
                    strike: f64::from_bits(strike),
                    call,
                    put,
                })
            });
            pairs.push(complete.collect());
            expiries.push(PreparedExpiry {
                maturity: expiry.maturity,
                label: expiry.label.as_deref(),
                delivery: expiry.delivery.as_deref(),
                public_forward: expiry.public_forward,
                declared_dividend,
                rows: start..rows.len(),
                input_index,
            });
        }
        Ok(PreparedChain {
            calendar: DeliveryCalendar::new(self.spec, &expiries),
            expiries,
            rows,
            pairs,
            spec: self.spec,
            spot_ref: self.spot_ref,
            rate_curve,
        })
    }
}

#[derive(Clone)]
pub(crate) struct PreparedExpiry<'a> {
    pub maturity: f64,
    pub label: Option<&'a str>,
    pub delivery: Option<&'a str>,
    pub public_forward: Option<f64>,
    pub declared_dividend: Option<PreparedDividend>,
    pub rows: Range<usize>,
    pub input_index: usize,
}

impl PreparedExpiry<'_> {
    pub(crate) fn matches_maturity(&self, years: f64) -> bool {
        same_maturity(self.maturity, years)
    }
}

/// Dense numerical inputs shared by all calibration passes. Labels never index rows.
#[derive(Clone)]
pub(crate) struct PreparedChain<'a> {
    pub calendar: DeliveryCalendar,
    pub expiries: Vec<PreparedExpiry<'a>>,
    pub rows: Vec<Row>,
    /// Matched call/put rows in strike order within each expiry.
    pub pairs: Vec<Vec<StrikePair>>,
    pub spec: ContractSpec,
    pub spot_ref: Option<f64>,
    pub rate_curve: Option<PreparedRateCurve>,
}

impl PreparedChain<'_> {
    // Check whether `row` has a zero-bid opposite quote. When `row.opposite` is
    // absent (`None`), rule out a random feed gap whenever any listed opposite-right
    // quote on `expiry` proves positive opposite value at `row.strike` by strike
    // monotonicity (`step == 0`) or vertical spread bound.
    pub(crate) fn allows_exercise(&self, expiry: usize, row: &Row, max_d: f64) -> bool {
        if let Some(i) = row.opposite {
            return self.rows[i].bid.is_none();
        }
        let rows = &self.rows[self.expiries[expiry].rows.clone()];
        !rows.iter().any(|q| {
            q.kind != row.kind
                && q.bid.is_some_and(|b| {
                    let step = q.kind.intrinsic(row.strike, q.strike);
                    step == 0.0 || b.value() > max_d * step + 2.0 * q.tick
                })
        })
    }

    /// Compact a delivery's row indices without losing original error indices.
    pub(crate) fn delivery_block(&self, group: &DeliveryGroup) -> Self {
        let mut rows = vec![];
        let mut pairs = vec![];
        let mut expiries = vec![];
        for &j in group.expiries() {
            let e = &self.expiries[j];
            let start = rows.len();
            let index = |i| start + (i - e.rows.start);
            rows.extend(self.rows[e.rows.clone()].iter().map(|r| Row {
                opposite: r.opposite.map(index),
                ..*r
            }));
            pairs.push(
                self.pairs[j]
                    .iter()
                    .map(|p| StrikePair {
                        strike: p.strike,
                        call: index(p.call),
                        put: index(p.put),
                    })
                    .collect(),
            );
            expiries.push(PreparedExpiry {
                rows: start..rows.len(),
                ..*e
            });
        }
        Self {
            calendar: DeliveryCalendar::new(self.spec, &expiries),
            expiries,
            rows,
            pairs,
            spec: self.spec,
            spot_ref: self.spot_ref,
            rate_curve: self.rate_curve.clone(),
        }
    }

    /// Expiries are independent until the joint solve. Schedule longer
    /// maturities first and restore input order, including the first error.
    pub(crate) fn map_expiries<T: Send>(
        &self,
        f: impl Fn(usize) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        let n = self.expiries.len();
        try_map_indices(n, self.worker_count(n), ScheduleOrder::Reverse, f)
    }

    pub(crate) fn worker_count(&self, n: usize) -> usize {
        if n < 4 || !self.spec.is_american() {
            return 1;
        }
        available_workers(n)
    }

    /// Contiguous row ranges in maturity order, before any stage filters quotes.
    pub(crate) fn expiry_rows(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.expiries.iter().map(|expiry| expiry.rows.clone())
    }

    pub(crate) fn has_parity_pair(&self, row: &Row) -> bool {
        row.opposite.is_some_and(|i| {
            let other = &self.rows[i];
            if self.spec.is_futures_style_margin() {
                row.raw_spread().is_some() && other.raw_spread().is_some()
            } else {
                (row.bid.is_some() && other.ask.is_some())
                    || (row.ask.is_some() && other.bid.is_some())
            }
        })
    }

    pub(crate) fn min_tick(&self) -> f64 {
        self.rows
            .iter()
            .fold(f64::INFINITY, |min, row| min.min(row.tick))
    }

    /// Widening both legs by one tick widens their difference by this amount.
    pub(crate) fn pair_tick(&self, pair: StrikePair) -> f64 {
        self.rows[pair.call].tick + self.rows[pair.put].tick
    }
}

/// Indices into the unfiltered row and exercise-premium arrays.
#[derive(Clone, Copy)]
pub(crate) struct StrikePair {
    pub strike: f64,
    pub call: usize,
    pub put: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct Row {
    pub strike: f64,
    pub kind: OptionKind,
    pub bid: Option<RawPrice>,
    pub ask: Option<RawPrice>,
    pub tick: f64,
    /// Other listed American right, including contracts with only one side.
    pub opposite: Option<usize>,
}

impl Row {
    pub fn raw_spread(&self) -> Option<RawSpread> {
        Some(RawSpread {
            bid: self.bid?,
            ask: self.ask?,
        })
    }
}

// Keep both legs of executable carry pairs even for an OTM-only fit.
pub(crate) fn is_selected(
    chain: &PreparedChain<'_>,
    row: &Row,
    forward: f64,
    selection: QuoteSelection,
) -> bool {
    (row.bid.is_some() || row.ask.is_some())
        && (selection != QuoteSelection::OtmOnly
            || row.kind.is_otm(row.strike / forward)
            || chain.has_parity_pair(row))
}

pub(crate) fn selected_rows(
    chain: &PreparedChain<'_>,
    forwards: &[f64],
    selection: QuoteSelection,
) -> Vec<bool> {
    chain
        .expiry_rows()
        .enumerate()
        .flat_map(|(j, rows)| {
            chain.rows[rows]
                .iter()
                .map(move |r| is_selected(chain, r, forwards[j], selection))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delivery_blocks_preserve_quote_identity_after_maturity_sort() -> Result<()> {
        let spec = ContractSpec::linear_futures(ExerciseStyle::American, PremiumStyle::Upfront);
        let books = [(0.4, "B"), (0.1, "A"), (0.3, "A"), (0.2, "B")].map(|(t, id)| {
            let k = 100. + 10. * t;
            let mut e = ExpiryQuotes::new(t, vec![Quote::put(k, 2., 3.), Quote::call(k, 3., 4.)]);
            e.quotes.push(Quote::call(k + 5., 1., 2.));
            e.delivery = Some(id.into());
            e.public_forward = Some(k + 1.);
            e
        });
        let input = OptionChain::new(spec, 0.01, books.into());
        let chain = input.prepare()?;
        let groups = chain.calendar.groups();
        assert_eq!(groups.len(), 2);
        for (group, indices) in groups.iter().zip([[1, 2], [3, 0]]) {
            let block = chain.delivery_block(group);
            assert_eq!(block.rows.len(), 6);
            assert_eq!(block.calendar.groups().len(), 1);
            assert_eq!(block.calendar.group_of(0).expiries(), &[0, 1]);
            let [pair]: [_; 1] = block.calendar.pairs().try_into().unwrap();
            assert_eq!((pair.earlier(), pair.later()), (0, 1));
            for (j, index) in indices.into_iter().enumerate() {
                let book = &input.expiries[index];
                let e = &block.expiries[j];
                assert_eq!((e.input_index, e.maturity), (index, book.maturity));
                assert_eq!(e.delivery, book.delivery.as_deref());
                assert_eq!(e.public_forward, book.public_forward);
                let (put, call, unmatched) = (3 * j, 3 * j + 1, 3 * j + 2);
                assert_eq!(e.rows, put..unmatched + 1);
                for (i, other) in [(put, Some(call)), (call, Some(put)), (unmatched, None)] {
                    let r = &block.rows[i];
                    let q = &book.quotes[i - put];
                    assert_eq!((r.kind, r.strike), (q.kind, q.strike));
                    assert_eq!(r.opposite, other);
                }
                let [pair]: [_; 1] = block.pairs[j].as_slice().try_into().unwrap();
                assert_eq!(pair.strike, book.quotes[0].strike);
                assert_eq!((pair.call, pair.put), (call, put));
            }
        }
        Ok(())
    }

    #[test]
    fn prepared_rate_curve_interpolates_log_linearly_and_extrapolates_flat() -> Result<()> {
        let spec = ContractSpec::linear_spot(ExerciseStyle::European);
        let points = [
            RatePoint::new(1.0, 0.05),
            RatePoint::from_discount(0.25, (-0.03_f64 * 0.25).exp()),
            RatePoint::new(0.5, 0.04),
        ];
        let curve = PreparedRateCurve::from_points(spec, &points)?.unwrap();
        // Flat zero-rate extrapolation before the first node and after the last node.
        assert!((curve.zero_rate(0.1) - 0.03).abs() < 1e-14);
        assert!((curve.discount(0.1) - (-0.03_f64 * 0.1).exp()).abs() < 1e-14);
        assert!((curve.zero_rate(2.0) - 0.05).abs() < 1e-14);
        assert!((curve.discount(2.0) - (-0.05_f64 * 2.0).exp()).abs() < 1e-14);
        // Exact node values.
        assert!((curve.zero_rate(0.25) - 0.03).abs() < 1e-14);
        assert!((curve.zero_rate(0.5) - 0.04).abs() < 1e-14);
        assert!((curve.zero_rate(1.0) - 0.05).abs() < 1e-14);
        // Log-linear discount interpolation halfway between 0.5 and 1.0.
        let expected_log_d = 0.5 * (-0.04 * 0.5) + 0.5 * (-0.05 * 1.0);
        assert!((curve.log_discount(0.75) - expected_log_d).abs() < 1e-14);
        assert!((curve.zero_rate(0.75) - (-expected_log_d / 0.75)).abs() < 1e-14);
        assert!((curve.discount(0.75) - expected_log_d.exp()).abs() < 1e-14);
        Ok(())
    }

    #[test]
    fn a_missing_opposite_with_a_live_vertical_bound_rules_out_exercise() -> Result<()> {
        for (strike, bid, eligible) in [(89., 0.5, false), (91., 1.5, false), (91., 0.5, true)] {
            let data = OptionChain::new(
                ContractSpec::linear_spot(ExerciseStyle::American),
                0.01,
                vec![ExpiryQuotes::new(
                    0.5,
                    vec![
                        Quote::call(90., 10., 10.1),
                        Quote::put(strike, bid, bid + 0.01),
                    ],
                )],
            );
            let book = data.prepare()?;
            assert_eq!(book.allows_exercise(0, &book.rows[0], 1.), eligible);
        }
        Ok(())
    }
}
