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

use crate::error::Result;
use crate::error::UnfoldError;

/// Maximum number of distinct expiries accepted in a single option chain.
const MAX_EXPIRIES: usize = 256;

/// Option exercise style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExerciseStyle {
    European,
    American,
}

/// Underlying forward structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnderlyingKind {
    /// Shared spot S0 with smooth carry + discrete ex-dividends across expiries.
    Spot,
    /// Independent futures price F_j per delivery month / expiry (CME, DCE, VIX, etc.).
    Futures,
}

/// Option payoff & premium settlement currency convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SettlementKind {
    /// Linear settlement in quote currency (USD, CNY, USDC, ...).
    Linear,
    /// Coin-margined inverse settlement in underlying units (Deribit / OKX BTC & ETH).
    Inverse,
}

/// Option premium payment / margining convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PremiumStyle {
    /// Standard upfront premium discounted by D(T) = exp(-r T).
    Upfront,
    /// Futures-style daily mark-to-market margining (ICE / Eurex: D(T) = 1 identically).
    FuturesStyle,
}

/// A supported combination of exercise, underlying, settlement and premium conventions.
///
/// Use a preset or [`Self::try_new`]. Deserialization checks the same rules.
/// To change conventions, replace the whole specification.
///
/// ```compile_fail,E0616
/// use unfold_core::{ContractSpec, ExerciseStyle};
///
/// let mut spec = ContractSpec::crypto_inverse();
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
        Self::eu_index()
    }
}

impl ContractSpec {
    /// Build a custom specification. Futures-style margining requires a futures
    /// underlying. Inverse settlement requires European exercise on spot.
    ///
    /// Supported [`PremiumStyle`] values by contract type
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
        if premium_style == PremiumStyle::FuturesStyle && underlying != UnderlyingKind::Futures {
            exn::bail!(UnfoldError::invalid_input(
                "futures-style margining requires futures"
            ));
        }
        if settlement == SettlementKind::Inverse && underlying != UnderlyingKind::Spot {
            exn::bail!(UnfoldError::invalid_input(
                "inverse settlement requires a spot underlying"
            ));
        }
        if settlement == SettlementKind::Inverse && exercise == ExerciseStyle::American {
            exn::bail!(UnfoldError::invalid_input(
                "inverse settlement with American exercise is not supported",
            ));
        }
        Ok(Self {
            exercise,
            underlying,
            settlement,
            premium_style,
        })
    }

    pub fn exercise(self) -> ExerciseStyle {
        self.exercise
    }

    pub fn underlying(self) -> UnderlyingKind {
        self.underlying
    }

    pub fn settlement(self) -> SettlementKind {
        self.settlement
    }

    pub fn premium_style(self) -> PremiumStyle {
        self.premium_style
    }

    #[inline]
    pub fn is_american(self) -> bool {
        self.exercise == ExerciseStyle::American
    }

    #[inline]
    pub fn is_futures(self) -> bool {
        self.underlying == UnderlyingKind::Futures
    }

    #[inline]
    pub fn is_inverse(self) -> bool {
        self.settlement == SettlementKind::Inverse
    }

    #[inline]
    pub fn is_futures_style_margin(self) -> bool {
        self.premium_style == PremiumStyle::FuturesStyle
    }

    pub fn us_equity() -> Self {
        Self {
            exercise: ExerciseStyle::American,
            underlying: UnderlyingKind::Spot,
            settlement: SettlementKind::Linear,
            premium_style: PremiumStyle::Upfront,
        }
    }

    pub fn eu_index() -> Self {
        Self {
            exercise: ExerciseStyle::European,
            underlying: UnderlyingKind::Spot,
            settlement: SettlementKind::Linear,
            premium_style: PremiumStyle::Upfront,
        }
    }

    pub fn cn_etf() -> Self {
        Self::eu_index()
    }

    pub fn cn_index() -> Self {
        Self::futures_european()
    }

    pub fn vol_index() -> Self {
        Self::futures_european()
    }

    pub fn crypto_inverse() -> Self {
        Self {
            exercise: ExerciseStyle::European,
            underlying: UnderlyingKind::Spot,
            settlement: SettlementKind::Inverse,
            premium_style: PremiumStyle::Upfront,
        }
    }

    pub fn crypto_linear() -> Self {
        Self::futures_european()
    }

    pub fn futures_american() -> Self {
        Self {
            exercise: ExerciseStyle::American,
            underlying: UnderlyingKind::Futures,
            settlement: SettlementKind::Linear,
            premium_style: PremiumStyle::Upfront,
        }
    }

    pub fn futures_european() -> Self {
        Self {
            exercise: ExerciseStyle::European,
            underlying: UnderlyingKind::Futures,
            settlement: SettlementKind::Linear,
            premium_style: PremiumStyle::Upfront,
        }
    }

    pub fn futures_style_margin() -> Self {
        Self {
            exercise: ExerciseStyle::European,
            underlying: UnderlyingKind::Futures,
            settlement: SettlementKind::Linear,
            premium_style: PremiumStyle::FuturesStyle,
        }
    }
}

/// Whether the contract is a call or a put.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptionKind {
    Call,
    Put,
}

/// Prices for one contract. Use `None` for a missing bid or ask. Supplied prices must
/// be finite and positive, with bid at or below ask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Quote {
    pub strike: f64,
    pub kind: OptionKind,
    pub bid: Option<f64>,
    pub ask: Option<f64>,
    /// Override the chain tick for this quote.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tick: Option<f64>,
    /// Optional display identifier. Repeated labels are fine.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

impl Quote {
    fn new(strike: f64, kind: OptionKind, bid: Option<f64>, ask: Option<f64>) -> Self {
        Self {
            strike,
            kind,
            bid,
            ask,
            tick: None,
            label: None,
        }
    }

    pub fn call(strike: f64, bid: f64, ask: f64) -> Self {
        Self::new(strike, OptionKind::Call, Some(bid), Some(ask))
    }

    pub fn put(strike: f64, bid: f64, ask: f64) -> Self {
        Self::new(strike, OptionKind::Put, Some(bid), Some(ask))
    }

    pub fn bid_only(strike: f64, kind: OptionKind, bid: f64) -> Self {
        Self::new(strike, kind, Some(bid), None)
    }

    pub fn ask_only(strike: f64, kind: OptionKind, ask: f64) -> Self {
        Self::new(strike, kind, None, Some(ask))
    }

    /// Whether this contract has both prices. Use [`OptionChain::validate`] to check their values.
    pub fn has_bid_and_ask(&self) -> bool {
        self.bid.is_some() && self.ask.is_some()
    }
}

/// All contracts expiring together. Labels are optional and unique within a chain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpiryQuotes {
    /// Time to expiration in years.
    pub maturity: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Published forward for futures or inverse contracts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub public_forward: Option<f64>,
    pub quotes: Vec<Quote>,
}

impl ExpiryQuotes {
    pub fn new(maturity: f64, quotes: Vec<Quote>) -> Self {
        Self {
            maturity,
            label: None,
            public_forward: None,
            quotes,
        }
    }
}

/// A snapshot of option quotes. Expiries may arrive in any order. Fitted surfaces
/// use ascending maturity indices. Validation reports indices in the original input.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptionChain {
    pub spec: ContractSpec,
    /// Default price increment, in premium units.
    pub tick: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spot_ref: Option<f64>,
    /// Instrument name for diagnostics.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub expiries: Vec<ExpiryQuotes>,
}

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

impl OptionChain {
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

        let mut labels = HashSet::new();
        let mut sorted = Vec::with_capacity(self.expiries.len());
        for (j, expiry) in self.expiries.iter().enumerate() {
            if !positive(expiry.maturity) || expiry.public_forward.is_some_and(|v| !positive(v)) {
                exn::bail!(UnfoldError::invalid_input(format!(
                    "expiries[{j}]: maturity and any supplied forward must be finite and positive"
                )));
            }
            if expiry.public_forward.is_some()
                && !(self.spec.is_futures() || self.spec.is_inverse())
            {
                exn::bail!(UnfoldError::invalid_input(format!(
                    "expiries[{j}]: public_forward requires futures or inverse settlement"
                )));
            }
            if let Some(label) = &expiry.label {
                if label.trim().is_empty() || !labels.insert(label) {
                    exn::bail!(UnfoldError::invalid_input(format!(
                        "expiries[{j}]: empty or repeated expiry label {label:?}"
                    )));
                }
            }
            if expiry.quotes.is_empty() {
                exn::bail!(UnfoldError::invalid_input(format!(
                    "expiries[{j}]: no quotes"
                )));
            }
            let mut contracts = HashSet::with_capacity(expiry.quotes.len());
            for (i, q) in expiry.quotes.iter().enumerate() {
                let invalid = |reason: &str| {
                    UnfoldError::invalid_input(format!(
                        "expiries[{j}].quotes[{i}] ({:?}, strike {}): {reason}",
                        q.kind, q.strike
                    ))
                };
                if !positive(q.strike) || q.tick.is_some_and(|v| !positive(v)) {
                    exn::bail!(invalid("strike and tick must be finite and positive"));
                }
                if q.bid.is_none() && q.ask.is_none() {
                    exn::bail!(invalid("missing both bid and ask"));
                }
                if q.bid.is_some_and(|v| !positive(v)) || q.ask.is_some_and(|v| !positive(v)) {
                    exn::bail!(invalid("supplied bid and ask must be finite and positive"));
                }
                if matches!((q.bid, q.ask), (Some(b), Some(a)) if b > a) {
                    exn::bail!(invalid("bid exceeds ask"));
                }
                if !contracts.insert((q.strike.to_bits(), q.kind)) {
                    exn::bail!(invalid("duplicate contract"));
                }
            }
            sorted.push((j, expiry));
        }
        sorted.sort_by(|a, b| a.1.maturity.total_cmp(&b.1.maturity));
        for pair in sorted.windows(2) {
            let (i, a) = pair[0];
            let (j, b) = pair[1];
            if b.maturity - a.maturity <= 1e-12 {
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
        let mut pairs = Vec::new();
        for (j, e) in expiries.iter().enumerate() {
            // Positive finite strikes sort in the same order as their unsigned bits.
            let mut by_strike = BTreeMap::new();
            for q in &e.quotes {
                if q.has_bid_and_ask() {
                    let pair = by_strike.entry(q.strike.to_bits()).or_insert((None, None));
                    match q.kind {
                        OptionKind::Call => pair.0 = Some(rows.len()),
                        OptionKind::Put => pair.1 = Some(rows.len()),
                    }
                }
                rows.push(Row {
                    expiry: j,
                    k: q.strike,
                    is_call: q.kind == OptionKind::Call,
                    bid: q.bid,
                    ask: q.ask,
                    tick: q.tick.unwrap_or(self.tick),
                });
            }
            pairs.extend(
                by_strike
                    .into_values()
                    .filter_map(|(c, p)| Some((j, c?, p?))),
            );
        }
        Ok(PreparedChain {
            expiries,
            rows,
            pairs,
            spec: self.spec,
            tick: self.tick,
            spot_ref: self.spot_ref,
        })
    }
}

/// Dense numerical inputs shared by all calibration passes. Labels never index rows.
pub(crate) struct PreparedChain<'a> {
    pub expiries: Vec<&'a ExpiryQuotes>,
    pub rows: Vec<Row>,
    /// (expiry, call row, put row) for each paired two-sided strike.
    pub pairs: Vec<(usize, usize, usize)>,
    pub spec: ContractSpec,
    pub tick: f64,
    pub spot_ref: Option<f64>,
}

pub(crate) struct Row {
    pub expiry: usize,
    pub k: f64,
    pub is_call: bool,
    pub bid: Option<f64>,
    pub ask: Option<f64>,
    pub tick: f64,
}

impl Row {
    pub fn bid_ask(&self) -> Option<(f64, f64)> {
        Some((self.bid?, self.ask?))
    }
}
