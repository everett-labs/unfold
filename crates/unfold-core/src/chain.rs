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
use std::collections::HashMap;

use serde::Deserialize;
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

/// Which quote sides participate in smile calibration and quote-fit evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuoteSide {
    /// Use both ITM and OTM quotes (standard clean equity/ETF chains).
    Both,
    /// Use OTM quotes only (drops stale deep-ITM zombie orders on inverse, futures, and CN index).
    Otm,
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

/// Explicit 5-dimensional orthogonal contract specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractSpec {
    pub exercise: ExerciseStyle,
    pub underlying: UnderlyingKind,
    pub settlement: SettlementKind,
    pub quote_side: QuoteSide,
    #[serde(default = "default_premium_style")]
    pub premium_style: PremiumStyle,
}

fn default_premium_style() -> PremiumStyle {
    PremiumStyle::Upfront
}

impl Default for ContractSpec {
    fn default() -> Self {
        Self::eu_index()
    }
}

impl ContractSpec {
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
    pub fn is_otm_only(self) -> bool {
        self.quote_side == QuoteSide::Otm
    }

    #[inline]
    pub fn is_futures_style_margin(self) -> bool {
        self.premium_style == PremiumStyle::FuturesStyle
    }

    /// Validate that the combination of contract dimensions is supported.
    pub fn validate(self) -> Result<()> {
        if self.is_inverse() && self.is_american() {
            exn::bail!(UnfoldError::invalid_input(
                "inverse settlement with American exercise is not supported",
            ));
        }
        if self.is_inverse() && !self.is_otm_only() {
            exn::bail!(UnfoldError::invalid_input(
                "inverse settlement requires QuoteSide::Otm",
            ));
        }
        Ok(())
    }

    pub fn us_equity() -> Self {
        Self {
            exercise: ExerciseStyle::American,
            underlying: UnderlyingKind::Spot,
            settlement: SettlementKind::Linear,
            quote_side: QuoteSide::Both,
            premium_style: PremiumStyle::Upfront,
        }
    }

    pub fn eu_index() -> Self {
        Self {
            exercise: ExerciseStyle::European,
            underlying: UnderlyingKind::Spot,
            settlement: SettlementKind::Linear,
            quote_side: QuoteSide::Both,
            premium_style: PremiumStyle::Upfront,
        }
    }

    pub fn cn_etf() -> Self {
        Self::eu_index()
    }

    pub fn cn_index() -> Self {
        Self {
            exercise: ExerciseStyle::European,
            underlying: UnderlyingKind::Futures,
            settlement: SettlementKind::Linear,
            quote_side: QuoteSide::Otm,
            premium_style: PremiumStyle::Upfront,
        }
    }

    pub fn vol_index() -> Self {
        Self {
            exercise: ExerciseStyle::European,
            underlying: UnderlyingKind::Futures,
            settlement: SettlementKind::Linear,
            quote_side: QuoteSide::Otm,
            premium_style: PremiumStyle::Upfront,
        }
    }

    pub fn crypto_inverse() -> Self {
        Self {
            exercise: ExerciseStyle::European,
            underlying: UnderlyingKind::Spot,
            settlement: SettlementKind::Inverse,
            quote_side: QuoteSide::Otm,
            premium_style: PremiumStyle::Upfront,
        }
    }

    pub fn crypto_linear() -> Self {
        Self {
            exercise: ExerciseStyle::European,
            underlying: UnderlyingKind::Futures,
            settlement: SettlementKind::Linear,
            quote_side: QuoteSide::Otm,
            premium_style: PremiumStyle::Upfront,
        }
    }

    pub fn futures_american() -> Self {
        Self {
            exercise: ExerciseStyle::American,
            underlying: UnderlyingKind::Futures,
            settlement: SettlementKind::Linear,
            quote_side: QuoteSide::Otm,
            premium_style: PremiumStyle::Upfront,
        }
    }

    pub fn futures_european() -> Self {
        Self {
            exercise: ExerciseStyle::European,
            underlying: UnderlyingKind::Futures,
            settlement: SettlementKind::Linear,
            quote_side: QuoteSide::Otm,
            premium_style: PremiumStyle::Upfront,
        }
    }

    pub fn futures_style_margin() -> Self {
        Self {
            exercise: ExerciseStyle::European,
            underlying: UnderlyingKind::Futures,
            settlement: SettlementKind::Linear,
            quote_side: QuoteSide::Otm,
            premium_style: PremiumStyle::FuturesStyle,
        }
    }
}

/// Single option contract bid/ask quote.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuoteRow {
    /// Display identifier for diagnostics. May be empty or repeated across quotes.
    #[serde(alias = "id")]
    pub contract_id: String,
    pub expiry: String,
    #[serde(rename = "T")]
    pub t: f64,
    #[serde(rename = "K")]
    pub k: f64,
    pub is_call: bool,
    pub bid: f64,
    pub ask: f64,
    pub tick: f64,
    #[serde(default)]
    pub bid_size: f64,
    #[serde(default)]
    pub ask_size: f64,
    #[serde(default)]
    pub public_forward: Option<f64>,
}

impl QuoteRow {
    #[inline]
    pub fn has_bid(&self) -> bool {
        self.bid.is_finite() && self.bid > 0.0
    }

    #[inline]
    pub fn has_ask(&self) -> bool {
        self.ask.is_finite() && self.ask > 0.0
    }

    #[inline]
    pub fn is_two_sided(&self) -> bool {
        self.has_bid() && self.has_ask() && self.ask >= self.bid
    }
}

/// Complete option chain snapshot across all listed expiries and strikes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptionChain {
    pub underlying: String,
    pub snapshot_utc: String,
    pub currency: String,
    pub tick: f64,
    pub spec: ContractSpec,
    #[serde(default)]
    pub spot_ref: Option<f64>,
    #[serde(alias = "quotes")]
    pub rows: Vec<QuoteRow>,
}

impl OptionChain {
    /// Validate chain metadata, quote finiteness, expiry uniqueness, and contract specification.
    pub fn validate(&self) -> Result<()> {
        self.spec.validate()?;

        if self.rows.is_empty() {
            exn::bail!(UnfoldError::insufficient_quotes("empty option chain"));
        }
        if !self.tick.is_finite() || self.tick <= 0.0 {
            exn::bail!(UnfoldError::invalid_input(format!(
                "chain tick must be finite and positive, got {}",
                self.tick
            )));
        }
        if self.spot_ref.is_some_and(|s| !s.is_finite() || s <= 0.0) {
            exn::bail!(UnfoldError::invalid_input(format!(
                "spot_ref must be finite and positive, got {:?}",
                self.spot_ref
            )));
        }

        let mut exp_time: BTreeMap<&str, f64> = BTreeMap::new();
        let mut seen_contracts: HashMap<(&str, u64, bool), &str> =
            HashMap::with_capacity(self.rows.len());
        for (idx, row) in self.rows.iter().enumerate() {
            if !row.t.is_finite() || row.t <= 0.0 {
                exn::bail!(UnfoldError::invalid_input(format!(
                    "row {idx} (`{}`) has non-positive or non-finite maturity T={}",
                    row.contract_id, row.t
                )));
            }
            if !row.k.is_finite() || row.k <= 0.0 {
                exn::bail!(UnfoldError::invalid_input(format!(
                    "row {idx} (`{}`) has non-positive or non-finite strike K={}",
                    row.contract_id, row.k
                )));
            }
            if !row.tick.is_finite() || row.tick <= 0.0 {
                exn::bail!(UnfoldError::invalid_input(format!(
                    "row {idx} (`{}`) has non-positive or non-finite tick={}",
                    row.contract_id, row.tick
                )));
            }
            if row.bid.is_infinite() || row.ask.is_infinite() {
                exn::bail!(UnfoldError::invalid_input(format!(
                    "row {idx} (`{}`) has infinite bid/ask",
                    row.contract_id
                )));
            }
            if row
                .public_forward
                .is_some_and(|pf| !pf.is_finite() || pf <= 0.0)
            {
                exn::bail!(UnfoldError::invalid_input(format!(
                    "row {idx} (`{}`) has non-positive or non-finite public_forward={:?}",
                    row.contract_id, row.public_forward
                )));
            }
            if let Some(&prev_t) = exp_time.get(row.expiry.as_str()) {
                if (prev_t - row.t).abs() > 1e-12 {
                    exn::bail!(UnfoldError::invalid_input(format!(
                        "expiry `{}` has conflicting maturities ({prev_t} vs {})",
                        row.expiry, row.t
                    )));
                }
            } else {
                exp_time.insert(row.expiry.as_str(), row.t);
            }
            let key = (row.expiry.as_str(), row.k.to_bits(), row.is_call);
            if let Some(&prev_id) = seen_contracts.get(&key) {
                let side = if row.is_call { "call" } else { "put" };
                exn::bail!(UnfoldError::invalid_input(format!(
                    "duplicate {side} contract at expiry `{}` K={}: `{}` collides with `{prev_id}`",
                    row.expiry, row.k, row.contract_id
                )));
            }
            seen_contracts.insert(key, row.contract_id.as_str());
        }

        if exp_time.len() > MAX_EXPIRIES {
            exn::bail!(UnfoldError::invalid_input(format!(
                "too many expiries ({} > {MAX_EXPIRIES})",
                exp_time.len()
            )));
        }

        let mut by_t: Vec<(&str, f64)> = exp_time.into_iter().collect();
        by_t.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(b.0)));
        for w in by_t.windows(2) {
            if (w[1].1 - w[0].1).abs() <= 1e-12 {
                exn::bail!(UnfoldError::invalid_input(format!(
                    "distinct expiries `{}` and `{}` share identical maturity T={}",
                    w[0].0, w[1].0, w[0].1
                )));
            }
        }

        Ok(())
    }

    /// Pair two-sided calls and puts by expiry and strike. Keep original row indices
    /// through grouping so each leg retains its own early-exercise premium.
    pub(crate) fn paired_rows(
        &self,
        exp_to_idx: &HashMap<&str, usize>,
    ) -> impl Iterator<Item = (usize, usize, usize)> {
        let mut pairs = BTreeMap::new();
        for (i, row) in self.rows.iter().enumerate() {
            if row.is_two_sided() {
                let j = exp_to_idx[row.expiry.as_str()];
                let pair = pairs.entry((j, row.k.to_bits())).or_insert((None, None));
                if row.is_call {
                    pair.0 = Some(i);
                } else {
                    pair.1 = Some(i);
                }
            }
        }
        pairs
            .into_iter()
            .filter_map(|((j, _), (call, put))| Some((j, call?, put?)))
    }

    /// Return sorted unique `(expiry_label, T)` pairs ordered by ascending maturity `T`.
    pub fn sorted_expiries(&self) -> Vec<(String, f64)> {
        let mut seen: BTreeMap<String, f64> = BTreeMap::new();
        for r in &self.rows {
            seen.insert(r.expiry.clone(), r.t);
        }
        let mut out: Vec<(String, f64)> = seen.into_iter().collect();
        out.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        out
    }
}
