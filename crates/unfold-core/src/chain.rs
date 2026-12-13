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

use std::collections::BTreeMap;
use std::collections::HashSet;

use serde::Deserialize;
use serde::Deserializer;
use serde::Serialize;
use serde::Serializer;
use serde::ser::Error;

use crate::error::Result;
use crate::error::UnfoldError;

/// Maximum number of distinct expiries accepted in a single option chain.
const MAX_EXPIRIES: usize = 256;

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
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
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
        .map_err(|err| serde::de::Error::custom(err.message()))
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

    /// Convert a European premium to c(x) with put-call parity c - p = 1 - x.
    pub(crate) fn normalized_call(self, premium: f64, scale: f64, x: f64) -> f64 {
        match self {
            Self::Call => premium / scale,
            Self::Put => premium / scale + (1.0 - x),
        }
    }
}

// serde_json would encode NaN and infinity as null, indistinguishable from a missing quote.
fn serialize_finite<T, S>(value: &T, serializer: S) -> std::result::Result<S::Ok, S::Error>
where
    T: Copy + Into<Option<f64>> + Serialize,
    S: Serializer,
{
    if (*value).into().is_some_and(|x| !x.is_finite()) {
        return Err(S::Error::custom("non-finite option chain value"));
    }
    value.serialize(serializer)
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

    // Use the same tolerance for duplicate detection and scoring a separate snapshot.
    pub(crate) fn matches_maturity(&self, years: f64) -> bool {
        (self.maturity - years).abs() <= 1e-12
    }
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
    /// Optional positive, finite spot in strike units. Guides carry estimation
    /// and serves as a fallback when no forward can be inferred.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub spot_ref: Option<f64>,
    /// Instrument name for diagnostics.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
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
            expiries,
        }
    }

    /// Check structure, contract uniqueness and quote validity. A valid snapshot
    /// may still lack enough bid/ask pairs for a fit.
    pub fn validate(&self) -> Result<()> {
        self.validated_expiries().map(|_| ())
    }

    /// Validate a separate snapshot before comparing it to a fitted surface.
    pub(crate) fn validate_for(&self, spec: ContractSpec) -> Result<()> {
        if self.spec != spec {
            exn::bail!(UnfoldError::invalid_input(
                "the chain and surface must have the same ContractSpec"
            ));
        }
        self.validate()
    }

    fn validated_expiries(&self) -> Result<Vec<&ExpiryQuotes>> {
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
        let mut labels = HashSet::new();
        let mut sorted = Vec::with_capacity(self.expiries.len());
        for (j, expiry) in self.expiries.iter().enumerate() {
            expiry.validate_terms(j, self.spec)?;
            if let Some(label) = &expiry.label {
                if label.trim().is_empty() || !labels.insert(label) {
                    exn::bail!(UnfoldError::invalid_input(format!(
                        "expiries[{j}]: empty or repeated expiry label {label:?}"
                    )));
                }
            }
            expiry.validate_quotes(j)?;
            sorted.push((j, expiry));
        }
        sorted.sort_by(|(_, a), (_, b)| a.maturity.total_cmp(&b.maturity));
        for pair in sorted.windows(2) {
            let (i, a) = pair[0];
            let (j, b) = pair[1];
            if a.matches_maturity(b.maturity) {
                exn::bail!(UnfoldError::invalid_input(format!(
                    "expiries[{i}] and expiries[{j}] have indistinguishable maturities"
                )));
            }
        }
        Ok(sorted.into_iter().map(|(_, e)| e).collect())
    }

    pub(crate) fn prepare(&self) -> Result<PreparedChain<'_>> {
        let expiries = self.validated_expiries()?;
        let mut rows = Vec::with_capacity(expiries.iter().map(|e| e.quotes.len()).sum());
        let mut pairs = Vec::with_capacity(expiries.len());
        for (j, expiry) in expiries.iter().enumerate() {
            // Positive finite strikes sort in the same order as their unsigned bits.
            let mut by_strike = BTreeMap::new();
            for quote in &expiry.quotes {
                if quote.has_bid_and_ask() {
                    let (call, put) = by_strike
                        .entry(quote.strike.to_bits())
                        .or_insert((None, None));
                    match quote.kind {
                        OptionKind::Call => *call = Some(rows.len()),
                        OptionKind::Put => *put = Some(rows.len()),
                    }
                }
                rows.push(Row {
                    expiry: j,
                    strike: quote.strike,
                    kind: quote.kind,
                    bid: quote.bid,
                    ask: quote.ask,
                    tick: quote.tick.unwrap_or(self.tick),
                });
            }
            let complete = by_strike.into_iter().filter_map(|(strike, (call, put))| {
                Some(StrikePair {
                    strike: f64::from_bits(strike),
                    call: call?,
                    put: put?,
                })
            });
            pairs.push(complete.collect());
        }
        Ok(PreparedChain {
            calendar: DeliveryCalendar::new(self.spec, &expiries),
            expiries,
            rows,
            pairs,
            spec: self.spec,
            tick: self.tick,
            spot_ref: self.spot_ref,
        })
    }
}

/// Partition the maturity-sorted chain once for carry, prior, spline and audit.
#[derive(Debug, Clone)]
pub(crate) struct DeliveryCalendar {
    pub groups: Vec<Vec<usize>>,
    pub pairs: Vec<(usize, usize)>,
    pub skipped_pairs: usize,
}

impl DeliveryCalendar {
    fn new(spec: ContractSpec, expiries: &[&ExpiryQuotes]) -> Self {
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut named = BTreeMap::new();
        for (j, expiry) in expiries.iter().enumerate() {
            let index = if !spec.is_futures() {
                0
            } else if let Some(id) = expiry.delivery.as_deref() {
                *named.entry(id).or_insert(groups.len())
            } else {
                groups.len()
            };
            if index == groups.len() {
                groups.push(Vec::new());
            }
            groups[index].push(j);
        }
        let mut pairs: Vec<_> = groups
            .iter()
            .flat_map(|group| group.windows(2).map(|p| (p[0], p[1])))
            .collect();
        pairs.sort_unstable();
        // A comparison spanning another delivery does not cover either adjacent transition.
        let adjacent = pairs.iter().filter(|&&(j, k)| k == j + 1).count();
        let skipped_pairs = expiries.len() - 1 - adjacent;
        Self {
            groups,
            pairs,
            skipped_pairs,
        }
    }
}

/// Dense numerical inputs shared by all calibration passes. Labels never index rows.
pub(crate) struct PreparedChain<'a> {
    pub calendar: DeliveryCalendar,
    pub expiries: Vec<&'a ExpiryQuotes>,
    pub rows: Vec<Row>,
    /// Two-sided call/put pairs in strike order within each expiry.
    pub pairs: Vec<Vec<StrikePair>>,
    pub spec: ContractSpec,
    pub tick: f64,
    pub spot_ref: Option<f64>,
}

impl PreparedChain<'_> {
    /// Identify a group by its first expiry in maturity order.
    pub(crate) fn group_name(&self, j: usize) -> String {
        let expiry = self.expiries[j];
        match &expiry.delivery {
            Some(id) => format!("delivery {id:?}"),
            None => format!("expiry {j} (maturity {})", expiry.maturity),
        }
    }

    /// Contiguous row ranges in maturity order, before any stage filters quotes.
    pub(crate) fn expiry_rows(&self) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        self.expiries.iter().scan(0, |start, expiry| {
            let end = *start + expiry.quotes.len();
            let rows = *start..end;
            *start = end;
            Some(rows)
        })
    }

    /// Only rows with a two-sided quote can appear in a StrikePair.
    pub(crate) fn spread(&self, row: usize) -> Spread {
        self.rows[row]
            .spread()
            .expect("paired quote has both prices")
    }

    pub(crate) fn european_spread(&self, row: usize, premiums: Option<&[f64]>) -> Spread {
        let premium = premiums.map_or(0.0, |values| values[row]);
        self.spread(row).without_premium(premium)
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
pub(crate) struct Spread {
    pub bid: f64,
    pub ask: f64,
}

impl Spread {
    pub fn without_premium(self, premium: f64) -> Self {
        let bid = (self.bid - premium).max(0.0);
        let ask = (self.ask - premium).max(bid);
        Self { bid, ask }
    }

    pub fn width(self) -> f64 {
        self.ask - self.bid
    }

    /// All feasible differences between a price in each spread.
    pub fn minus(self, other: Self) -> Self {
        Self {
            bid: self.bid - other.ask,
            ask: self.ask - other.bid,
        }
    }

    pub fn midpoint(self) -> f64 {
        0.5 * (self.bid + self.ask)
    }
}

pub(crate) struct Row {
    pub expiry: usize,
    pub strike: f64,
    pub kind: OptionKind,
    pub bid: Option<f64>,
    pub ask: Option<f64>,
    pub tick: f64,
}

impl Row {
    pub fn spread(&self) -> Option<Spread> {
        Some(Spread {
            bid: self.bid?,
            ask: self.ask?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calendar_pairs_follow_maturity_across_multiple_interleaved_groups() {
        let expiries: Vec<_> = [
            Some("B"),
            Some("A"),
            None,
            Some("A"),
            Some("B"),
            Some("A"),
            None,
            None,
        ]
        .into_iter()
        .enumerate()
        .map(|(j, id)| {
            let mut expiry = ExpiryQuotes::new(j as f64 + 1.0, Vec::new());
            expiry.delivery = id.map(str::to_owned);
            expiry
        })
        .collect();
        let spec = ContractSpec::linear_futures(ExerciseStyle::European, PremiumStyle::Upfront);
        let calendar = DeliveryCalendar::new(spec, &expiries.iter().collect::<Vec<_>>());
        assert_eq!(calendar.pairs, [(0, 4), (1, 3), (3, 5)]);
        assert_eq!(calendar.skipped_pairs, 7);
    }
}
