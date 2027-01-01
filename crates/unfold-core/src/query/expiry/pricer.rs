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

//! Contract pricing at one fitted expiry.

use std::fmt;

use crate::ir::contract::OptionKind;
use crate::ir::prices::ContractPrice;
use crate::pricing::american::TerminalPrices;
use crate::pricing::calendar::ContractPricer;
use crate::pricing::calendar::PriceInput;
use crate::query::expiry::Coordinate;
use crate::query::expiry::Expiry;
use crate::query::expiry::Ratio;
use crate::support::error::Result;
use crate::support::error::ResultContextExt;
use crate::support::error::non_negative;
use crate::support::error::positive;

/// A reusable pricer for one [`Expiry`]. The first American price request
/// prepares the exercise grid for all strikes in this view.
///
/// | View | Strike input | Premium output |
/// | --- | --- | --- |
/// | [`Expiry::pricer`] | `K` | Contract units |
/// | [`normalized()`](Self::normalized) | `K / F` | Normalized |
/// | [`log_moneyness()`](Self::log_moneyness) | `ln(K / F)` | Normalized |
///
/// Prices accept zero in strike and ratio coordinates. A negative log-moneyness
/// is valid and zero means at the forward. All inputs must be finite and their
/// conversions must fit in `f64`. Changing views preserves the tree settings.
///
/// ```
/// # fn example(expiry: unfold_core::Expiry<'_>) -> unfold_core::Result<()> {
/// use unfold_core::OptionKind::Call;
/// use unfold_core::OptionKind::Put;
///
/// let pricer = expiry.pricer().with_min_tree_steps(300)?;
/// let prices = pricer.prices(&[(Call, 95.0), (Put, 105.0)])?;
/// let premium = pricer.early_exercise_premium(Put, 105.0)?;
///
/// let normalized = pricer.normalized();
/// let atm = normalized.european_price(Call, 1.0)?;
/// let x = 105.0 / expiry.forward();
/// let put = normalized.price(Put, x)?;
/// let log_put = pricer.log_moneyness().price(Put, x.ln())?;
/// # Ok(())
/// # }
/// ```
pub struct Pricer<'a> {
    expiry: Expiry<'a>,
    coordinate: Coordinate,
    inner: ContractPricer<'a>,
}

impl Expiry<'_> {
    pub(super) fn normalized_price(self, kind: OptionKind, Ratio(x): Ratio) -> f64 {
        ContractPricer::normalized_price_at_ratio(self.surface, self.index, kind, x)
    }
}

impl<'a> Pricer<'a> {
    pub(super) fn new(expiry: Expiry<'a>) -> Self {
        Self {
            expiry,
            coordinate: Coordinate::Price,
            inner: ContractPricer::new(expiry.surface, expiry.index),
        }
    }

    fn with_coordinate(&self, coordinate: Coordinate) -> Self {
        Self {
            expiry: self.expiry,
            coordinate,
            inner: self.inner.clone_settings(),
        }
    }

    /// Accept `K / F` and return normalized premiums. Linear premiums are divided
    /// by the fitted `D * F`, with `D` constrained to one for futures-style margin.
    /// Inverse premiums are already normalized.
    pub fn normalized(&self) -> Self {
        self.with_coordinate(Coordinate::Normalized)
    }

    /// Accept `ln(K / F)` and return the same normalized premiums as
    /// [`normalized()`](Self::normalized). The forward strike is at zero, as in
    /// [`Distribution::log_returns`](crate::Distribution::log_returns).
    pub fn log_moneyness(&self) -> Self {
        self.with_coordinate(Coordinate::LogMoneyness)
    }

    /// Override the minimum tree size for this pricer only. Accepts `2..=4096` steps.
    /// Long-dated American spot options may use more steps. European prices are unaffected.
    pub fn with_min_tree_steps(mut self, steps: usize) -> Result<Self> {
        self.inner = self.inner.with_min_tree_steps(steps)?;
        Ok(self)
    }

    /// Price under the fitted exercise style, in the active view's units.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidInput`](crate::ErrorKind::InvalidInput) for an invalid
    /// strike in the current view or an unrepresentable conversion or price.
    pub fn price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        Ok(self
            .inner
            .price_legs(kind, self.price_input(strike)?, None)?
            .0)
    }

    #[cfg(test)]
    pub(crate) fn audit_price(
        &self,
        kind: OptionKind,
        strike: f64,
        cache: Option<&mut TerminalPrices>,
    ) -> Result<ContractPrice> {
        self.inner.audit_price(kind, strike, cache)
    }

    pub(crate) fn scoring_price(
        &self,
        kind: OptionKind,
        strike: f64,
        cache: Option<&TerminalPrices>,
    ) -> Result<ContractPrice> {
        self.inner.scoring_price(kind, strike, cache)
    }

    /// Price (kind, strike coordinate) pairs in input order, including repeats.
    /// Stops on the first pricing error and reports its zero-based index in
    /// `contracts`. For partial results, call [`Self::price`] for each pair.
    pub fn prices(&self, contracts: &[(OptionKind, f64)]) -> Result<Vec<f64>> {
        contracts
            .iter()
            .enumerate()
            .map(|(i, &(kind, strike))| {
                self.price(kind, strike)
                    .with_context(|| format!("contracts[{i}] ({kind:?}, strike {strike})"))
            })
            .collect()
    }

    fn price_input(&self, strike: f64) -> Result<PriceInput> {
        match self.coordinate {
            Coordinate::Price => Ok(PriceInput::ContractStrike(strike)),
            Coordinate::Normalized => {
                non_negative("K / F", strike)?;
                Ok(PriceInput::NormalizedRatio(strike))
            }
            Coordinate::LogMoneyness => {
                let x = strike.exp();
                positive("exp(log_moneyness)", x)?;
                Ok(PriceInput::NormalizedRatio(x))
            }
        }
    }

    /// Price assuming European exercise, independent of the tree size.
    /// Uses the same strike checks as [`Self::price`].
    pub fn european_price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        match self.price_input(strike)? {
            PriceInput::ContractStrike(k) => self.inner.european_price(kind, k),
            PriceInput::NormalizedRatio(x) => self.inner.european_at_ratio(kind, x, true),
        }
    }

    /// The contract price less its European equivalent, including any intrinsic-value floor.
    /// Zero for European contracts after [strike validation](Self::price).
    pub fn early_exercise_premium(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        let input = self.price_input(strike)?;
        if !self.expiry.surface.spec().is_american() {
            if let PriceInput::ContractStrike(k) = input {
                self.inner.validate_contract_strike(k)?;
            }
            return Ok(0.0);
        }
        let (price, european) = self.inner.price_legs(kind, input, None)?;
        Ok(price - european)
    }
}

impl fmt::Debug for Pricer<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pricer")
            .field("expiry", &self.expiry)
            .field("coordinate", &self.coordinate)
            .field("min_tree_steps", &self.inner.min_tree_steps())
            .finish_non_exhaustive()
    }
}
