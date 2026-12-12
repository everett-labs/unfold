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

//! Contract pricing at one fitted expiry.

use std::fmt;
use std::sync::OnceLock;

use super::Expiry;
use crate::american::CarryScheduleRef;
use crate::american::american_eep_single;
use crate::american::spot_tree_steps;
use crate::american::validate_tree_steps;
use crate::chain::OptionKind;
use crate::error::Result;

/// A reusable pricer for one [`Expiry`]. Spot dividend and carry schedules are
/// prepared on the first American price request and reused across strikes.
///
/// ```
/// # fn example(expiry: unfold_core::Expiry<'_>) -> unfold_core::Result<()> {
/// use unfold_core::OptionKind::Call;
/// use unfold_core::OptionKind::Put;
///
/// let pricer = expiry.pricer().with_min_tree_steps(300)?;
/// let prices = pricer.prices(&[(Call, 95.0), (Put, 105.0)]);
/// let premium = pricer.early_exercise_premium(Put, 105.0);
/// # Ok(())
/// # }
/// ```
pub struct Pricer<'a> {
    expiry: Expiry<'a>,
    min_tree_steps: usize,
    spot: OnceLock<SpotTree<'a>>,
}

struct SpotTree<'a> {
    yield_rate: f64,
    dividends: Vec<(f64, f64)>,
    carry: CarryScheduleRef<'a>,
}

impl<'a> Pricer<'a> {
    pub(super) fn new(expiry: Expiry<'a>) -> Self {
        Self {
            expiry,
            min_tree_steps: expiry.surface.default_min_tree_steps,
            spot: OnceLock::new(),
        }
    }

    fn spot_tree(&self) -> &SpotTree<'a> {
        self.spot.get_or_init(|| {
            let surface = self.expiry.surface;
            let (yield_rate, dividends) = surface.carry().tree_dividends(self.expiry.index);
            SpotTree {
                yield_rate,
                dividends,
                carry: surface.carry().tree_schedule(&surface.t_knots_all),
            }
        })
    }

    /// Override the minimum tree size for this pricer only. The minimum is two.
    /// Long-dated American spot options may use more steps. European prices are unaffected.
    pub fn with_min_tree_steps(mut self, steps: usize) -> Result<Self> {
        validate_tree_steps(steps)?;
        self.min_tree_steps = steps;
        Ok(self)
    }

    /// Price under the fitted contract's exercise and settlement conventions.
    pub fn price(&self, kind: OptionKind, strike: f64) -> f64 {
        self.price_with_steps(kind, strike, self.min_tree_steps)
    }

    /// Price (kind, strike) pairs in input order, including repeated contracts.
    pub fn prices(&self, contracts: &[(OptionKind, f64)]) -> Vec<f64> {
        contracts
            .iter()
            .map(|&(kind, strike)| self.price(kind, strike))
            .collect()
    }

    /// Price assuming European exercise, independent of the tree size.
    pub fn european_price(&self, kind: OptionKind, strike: f64) -> f64 {
        let x = strike / self.expiry.forward();
        let call = self
            .expiry
            .surface
            .normalized_call_slice_scalar(self.expiry.index, x);
        let normalized = match kind {
            OptionKind::Call => call,
            OptionKind::Put => call + x - 1.0,
        };
        let scale = if self.expiry.surface.spec().is_inverse() {
            1.0
        } else {
            self.expiry.surface.carry().a[self.expiry.index]
        };
        scale * normalized
    }

    /// The contract price less its European equivalent, including any intrinsic-value floor.
    /// Always zero for European contracts.
    pub fn early_exercise_premium(&self, kind: OptionKind, strike: f64) -> f64 {
        if !self.expiry.surface.spec().is_american() {
            return 0.0;
        }
        let european = self.european_price(kind, strike);
        self.american_price(kind, strike, european, self.min_tree_steps) - european
    }

    pub(crate) fn price_with_steps(&self, kind: OptionKind, strike: f64, steps: usize) -> f64 {
        let european = self.european_price(kind, strike);
        if self.expiry.surface.spec().is_american() {
            self.american_price(kind, strike, european, steps)
        } else {
            european
        }
    }

    fn american_price(&self, kind: OptionKind, strike: f64, european: f64, steps: usize) -> f64 {
        let surface = self.expiry.surface;
        let j = self.expiry.index;
        let t = self.expiry.maturity();
        let forward = self.expiry.forward();
        let rate = surface.carry().r[j];
        let is_call = kind == OptionKind::Call;
        let sigma = surface.iv_for_eep_scalar(j, strike);
        let (underlying, yield_rate, steps, dividends, carry, variance) =
            if surface.spec().is_futures() {
                (forward, rate, steps, &[][..], None, None)
            } else {
                let spot = self.spot_tree();
                (
                    surface.carry().s0,
                    spot.yield_rate,
                    spot_tree_steps(steps, t),
                    spot.dividends.as_slice(),
                    Some(&spot.carry),
                    (j > 0).then(|| surface.atm_var_schedule(j)),
                )
            };
        let (_, _, premium) = american_eep_single(
            underlying,
            strike,
            t,
            rate,
            yield_rate,
            sigma,
            is_call,
            steps,
            dividends,
            Some(forward),
            carry,
            variance,
        );
        let intrinsic = if is_call {
            underlying - strike
        } else {
            strike - underlying
        };
        (european + premium).max(intrinsic.max(0.0))
    }
}

impl fmt::Debug for Pricer<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pricer")
            .field("expiry", &self.expiry)
            .field("min_tree_steps", &self.min_tree_steps)
            .finish_non_exhaustive()
    }
}
