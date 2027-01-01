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
use crate::query::expiry::ExpiryView;
use crate::query::expiry::Ratio;
use crate::support::error::Result;
use crate::support::error::ResultContextExt;
use crate::support::error::non_negative;
use crate::support::error::positive;

pub(crate) struct PricerView<'a> {
    expiry: ExpiryView<'a>,
    coordinate: Coordinate,
    inner: ContractPricer<'a>,
}

impl ExpiryView<'_> {
    pub(super) fn normalized_price(self, kind: OptionKind, Ratio(x): Ratio) -> f64 {
        ContractPricer::normalized_price_at_ratio(self.surface.data, self.index, kind, x)
    }
}

impl<'a> PricerView<'a> {
    pub(super) fn new(expiry: ExpiryView<'a>) -> Self {
        Self {
            expiry,
            coordinate: Coordinate::Price,
            inner: ContractPricer::new(expiry.surface.pricing, expiry.index),
        }
    }

    pub(crate) fn normalized(&self) -> Self {
        self.with_coordinate(Coordinate::Normalized)
    }

    pub(crate) fn log_moneyness(&self) -> Self {
        self.with_coordinate(Coordinate::LogMoneyness)
    }

    pub(crate) fn with_min_tree_steps(mut self, steps: usize) -> Result<Self> {
        self.inner = self.inner.with_min_tree_steps(steps)?;
        Ok(self)
    }

    pub(crate) fn price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        Ok(self
            .inner
            .price_legs(kind, self.price_input(strike)?, None)?
            .0)
    }

    pub(crate) fn scoring_price(
        &self,
        kind: OptionKind,
        strike: f64,
        cache: Option<&TerminalPrices>,
    ) -> Result<ContractPrice> {
        self.inner.scoring_price(kind, strike, cache)
    }

    pub(crate) fn prices(&self, contracts: &[(OptionKind, f64)]) -> Result<Vec<f64>> {
        contracts
            .iter()
            .enumerate()
            .map(|(i, &(kind, strike))| {
                self.price(kind, strike)
                    .with_context(|| format!("contracts[{i}] ({kind:?}, strike {strike})"))
            })
            .collect()
    }

    pub(crate) fn european_price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        match self.price_input(strike)? {
            PriceInput::ContractStrike(k) => self.inner.european_price(kind, k),
            PriceInput::NormalizedRatio(x) => self.inner.european_at_ratio(kind, x, true),
        }
    }

    pub(crate) fn early_exercise_premium(&self, kind: OptionKind, strike: f64) -> Result<f64> {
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

    fn with_coordinate(&self, coordinate: Coordinate) -> Self {
        Self {
            expiry: self.expiry,
            coordinate,
            inner: self.inner.clone_settings(),
        }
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

    #[cfg(test)]
    pub(crate) fn audit_price(
        &self,
        kind: OptionKind,
        strike: f64,
        cache: Option<&mut TerminalPrices>,
    ) -> Result<ContractPrice> {
        self.inner.audit_price(kind, strike, cache)
    }
}

impl fmt::Debug for PricerView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pricer")
            .field("expiry", &self.expiry)
            .field("coordinate", &self.coordinate)
            .field("min_tree_steps", &self.inner.min_tree_steps())
            .finish_non_exhaustive()
    }
}
