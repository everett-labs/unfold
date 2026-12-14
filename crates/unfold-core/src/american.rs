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

//! Estimate the early exercise premium with a binomial Black–Scholes tree.
//! The time grid, carry and cash dividends are shared by all strikes at an
//! expiry. Roll back a European control alongside each American option.

mod grid;
mod rollback;

use std::alloc::Layout;
use std::collections::BTreeMap;

use exn::bail;

use crate::carry::CarryCurve;
use crate::carry::CashDividend;
use crate::carry::TreeSchedule;
use crate::chain::OptionKind;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::spline_qp::Surface;
use crate::validation::non_negative;

/// Early exercise premium estimation for American contracts.
///
/// [`Expiry::price`](crate::Expiry::price) uses the same minimum tree size as
/// the fit. To reprice with a different minimum, use
/// [`Pricer::with_min_tree_steps`](crate::Pricer::with_min_tree_steps).
#[derive(Debug, Clone)]
pub struct AmericanConfig {
    /// Maximum additional fitting passes after the initial fit (default `3`, minimum `1`).
    pub max_iterations: usize,
    /// From the second additional pass, stop when the largest absolute premium
    /// change falls below this value in price units (default `0.001`).
    /// Zero disables early stopping.
    pub premium_tolerance: f64,
    /// Minimum binomial tree size (default `75`, minimum `2`).
    /// Long-dated spot contracts may use more steps.
    pub min_tree_steps: usize,
}

impl Default for AmericanConfig {
    fn default() -> Self {
        Self {
            max_iterations: 3,
            premium_tolerance: 1e-3,
            min_tree_steps: 75,
        }
    }
}

impl AmericanConfig {
    /// Check the iteration limit, premium tolerance and tree size.
    pub fn validate(&self) -> Result<()> {
        if self.max_iterations == 0 {
            bail!(UnfoldError::invalid_input(
                "american.max_iterations must be at least 1",
            ));
        }
        if self.max_iterations == usize::MAX {
            bail!(UnfoldError::invalid_input(format!(
                "american.max_iterations must leave room for the initial fit, got {}",
                self.max_iterations
            )));
        }
        validate_tree_steps(self.min_tree_steps)?;
        non_negative("american.premium_tolerance", self.premium_tolerance)
    }
}

pub(crate) fn validate_tree_steps(steps: usize) -> Result<()> {
    if steps < 2 {
        bail!(UnfoldError::invalid_input(format!(
            "american.min_tree_steps must be at least 2, got {steps}"
        )));
    }
    if Layout::array::<f64>(steps.saturating_add(1)).is_err() {
        bail!(UnfoldError::invalid_input(format!(
            "american.min_tree_steps is too large for the time grid, got {steps}"
        )));
    }
    Ok(())
}

fn spot_tree_steps(min_steps: usize, maturity: f64) -> usize {
    if maturity > 1.0 {
        min_steps.max((75.0 * maturity).round().min(150.0) as usize)
    } else {
        min_steps
    }
}

/// Current carry and the surface supplying volatility can come from different
/// passes. All strikes and maturities in one pass share the same carry schedule.
pub(crate) struct TreeMarket<'a> {
    carry: &'a CarryCurve,
    volatility: &'a Surface,
    spot_schedule: Option<TreeSchedule<'a>>,
}

impl<'a> TreeMarket<'a> {
    pub fn new(carry: &'a CarryCurve, volatility: &'a Surface) -> Self {
        let spot_schedule =
            (!volatility.spec().is_futures()).then(|| carry.tree_schedule(&volatility.t_knots_all));
        Self {
            carry,
            volatility,
            spot_schedule,
        }
    }

    pub fn for_expiry(&self, j: usize, min_steps: usize) -> ExerciseTree {
        let carry = self.carry;
        let maturity = carry.times[j];
        let rate = carry.r[j];
        let forward = carry.f[j];
        let inputs = if let Some(schedule) = &self.spot_schedule {
            let (yield_rate, dividends) = carry.tree_dividends(j);
            TreeInputs {
                underlying: carry.s0,
                forward,
                maturity,
                rate,
                yield_rate,
                dividends,
                schedule: Some(schedule),
                variance_clock: (j > 0).then(|| self.volatility.atm_var_schedule(j)),
                steps: spot_tree_steps(min_steps, maturity),
            }
        } else {
            // A futures price has zero drift under this pricing convention.
            TreeInputs {
                underlying: forward,
                forward,
                maturity,
                rate,
                yield_rate: rate,
                dividends: Vec::new(),
                schedule: None,
                variance_clock: None,
                steps: min_steps,
            }
        };
        let earlier = if self.spot_schedule.is_some() {
            carry.f[..j]
                .iter()
                .copied()
                .zip(carry.d[..j].iter().copied())
                .collect()
        } else {
            Vec::new()
        };
        ExerciseTree {
            earlier,
            ..inputs.prepare()
        }
    }
}

/// Contract-unit prices on one surface, keyed by expiry and tree resolution.
pub(crate) struct TerminalPrices<'a> {
    market: TreeMarket<'a>,
    trees: BTreeMap<(usize, usize), TerminalTree>,
}

impl<'a> TerminalPrices<'a> {
    pub fn new(surface: &'a Surface) -> Self {
        Self {
            market: TreeMarket::new(surface.carry(), surface),
            trees: BTreeMap::new(),
        }
    }

    pub fn for_audit(&mut self, j: usize, min_steps: usize) -> &mut TerminalTree {
        self.trees
            .entry((j, min_steps))
            .or_insert_with(|| TerminalTree {
                tree: self.market.for_expiry(j, min_steps),
                prices: BTreeMap::new(),
            })
    }

    // Each validated quote occurs once. No need to retain scoring-only trees or prices.
    pub fn for_scoring(&self, j: usize, min_steps: usize) -> Option<&TerminalTree> {
        self.trees.get(&(j, min_steps))
    }
}

pub(crate) struct TerminalTree {
    pub tree: ExerciseTree,
    prices: BTreeMap<(u64, bool), f64>,
}

impl TerminalTree {
    pub fn get(&self, kind: OptionKind, strike: f64) -> Option<f64> {
        self.prices
            .get(&(strike.to_bits(), kind == OptionKind::Call))
            .copied()
    }

    pub fn insert(&mut self, kind: OptionKind, strike: f64, price: f64) {
        self.prices
            .insert((strike.to_bits(), kind == OptionKind::Call), price);
    }
}

struct TreeInputs<'a> {
    underlying: f64,
    forward: f64,
    maturity: f64,
    rate: f64,
    yield_rate: f64,
    dividends: Vec<CashDividend>,
    schedule: Option<&'a TreeSchedule<'a>>,
    variance_clock: Option<(&'a [f64], &'a [f64])>,
    steps: usize,
}

/// Strike-independent data for one expiry and one choice of tree size.
pub(crate) struct ExerciseTree {
    pub underlying: f64,
    forward: f64,
    maturity: f64,
    discount: f64,
    lattice: Option<grid::Lattice>,
    earlier: Vec<(f64, f64)>,
}

#[cfg(test)]
mod tests;
