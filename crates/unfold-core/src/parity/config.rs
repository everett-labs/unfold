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

use crate::contract::ContractSpec;
use crate::pricing::carry::DiscountBounds;
use crate::pricing::carry::rate_bounds;
use crate::pricing::carry::rate_floor;
use crate::support::error::Result;
use crate::support::error::positive;

/// Bounds on fitted zero rates for linear contracts with upfront premiums.
/// American futures enforce these bounds across deliveries in maturity order.
#[derive(Debug, Clone)]
pub struct CarryConfig {
    /// Allow rates down to −5% and discount factors that rise with maturity.
    /// Defaults to `false`, which requires nonnegative rates.
    pub allow_negative_rates: bool,
    /// Annualized, continuously compounded rate cap. Defaults to `0.15` (15%).
    /// For futures with a published forward, the fit uses the lower of this cap and 6%.
    pub max_rate: f64,
}

impl Default for CarryConfig {
    fn default() -> Self {
        Self {
            allow_negative_rates: false,
            max_rate: 0.15,
        }
    }
}

impl CarryConfig {
    /// Check that [`Self::max_rate`] is finite and strictly positive.
    pub fn validate(&self) -> Result<()> {
        positive("carry.max_rate", self.max_rate)
    }

    /// Legal annualized zero-rate interval `(min_rate, max_rate)` for this contract.
    pub(crate) fn rate_bounds(&self, spec: ContractSpec, published: bool) -> (f64, f64) {
        rate_bounds(
            rate_floor(self.allow_negative_rates),
            self.max_rate,
            spec,
            published,
        )
    }

    /// Use one discount interval for the raw quote screen and both carry programs.
    pub(crate) fn discount_bounds(
        &self,
        spec: ContractSpec,
        t: f64,
        published: bool,
    ) -> Result<DiscountBounds> {
        DiscountBounds::try_new(self.rate_bounds(spec, published), t)
    }
}
