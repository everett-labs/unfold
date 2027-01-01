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

use crate::calibrate::SplineConfig;
use crate::ir::contract::QuoteSelection;
use crate::parity::CarryConfig;
use crate::pricing::american::AmericanConfig;
use crate::support::error::Result;

/// Settings shared by [`unfold_with`](crate::unfold_with) and [`Engine`](crate::Engine).
///
/// To use at least 300 tree steps for every American option in a chain,
/// change one field on the default configuration.
///
/// ```
/// # fn example(chain: unfold_core::OptionChain) -> unfold_core::Result<()> {
/// use unfold_core::FitConfig;
/// use unfold_core::unfold_with;
///
/// let mut config = FitConfig::default();
/// config.american.min_tree_steps = 300;
/// let fit = unfold_with(&chain, &config)?;
/// # Ok(())
/// # }
/// ```
///
/// To change the tree size only when repricing, use
/// [`Pricer::with_min_tree_steps`](crate::Pricer::with_min_tree_steps).
#[derive(Debug, Clone)]
pub struct FitConfig {
    /// Quotes used for fitting and scoring. Defaults to [`QuoteSelection::ContractDefault`].
    pub quote_selection: QuoteSelection,
    /// Interest rate bounds for estimating forwards and discount factors.
    pub carry: CarryConfig,
    /// Tree size and stopping criteria for joint American calibration.
    pub american: AmericanConfig,
    /// Grid resolution, quote penalties, smoothing, tail behavior, solver
    /// tolerances and anchoring to a previous fit.
    pub spline: SplineConfig,
    /// Run [`audit_surface`](crate::audit_surface) after fitting. Defaults to `true`. Quote errors
    /// are measured even when the audit is disabled.
    pub run_audit: bool,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            quote_selection: QuoteSelection::default(),
            carry: CarryConfig::default(),
            american: AmericanConfig::default(),
            spline: SplineConfig::default(),
            run_audit: true,
        }
    }
}

impl FitConfig {
    /// Check the carry, exercise and spline settings. Compatibility with the chain's
    /// [`ContractSpec`](crate::ContractSpec) is checked when fitting.
    pub fn validate(&self) -> Result<()> {
        self.american.validate()?;
        self.carry.validate()?;
        self.spline.validate()
    }
}
