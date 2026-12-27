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
mod tangent;

use std::alloc::Layout;
use std::collections::BTreeMap;

use exn::bail;

use crate::carry::CarryCurve;
use crate::carry::CashDividend;
use crate::carry::TreeSchedule;
use crate::chain::OptionKind;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::prices::ContractPrice;
use crate::spline_qp::Surface;
use crate::validation::positive;

/// Joint calibration and tree pricing for American contracts.
///
/// [`Expiry::price`](crate::Expiry::price) uses the same minimum tree size as
/// the fit. To reprice with a different minimum, use
/// [`Pricer::with_min_tree_steps`](crate::Pricer::with_min_tree_steps).
#[derive(Debug, Clone)]
pub struct AmericanConfig {
    /// Maximum joint updates per delivery after the initial fit (default `40`).
    /// Retries, dividend debiasing and recertification share this budget.
    /// Must be positive and less than `usize::MAX`. Convergence requires at
    /// least two updates. Exhaustion returns a solver failure.
    pub max_iterations: usize,
    /// Strictly positive tolerance in each quote's ticks (default `0.1`).
    /// Spot and futures fits check repriced quote movements and stationarity
    /// of the joint fit. Spot also checks carry and both exercise premiums
    /// at every listed strike.
    pub tolerance_ticks: f64,
    /// Minimum binomial tree size (default `75`, minimum `2`).
    /// Long-dated spot contracts may use more steps. After joint calibration,
    /// reported prices, quote scores and audits use a locally refined exercise
    /// grid to reduce discretization error near the exercise boundary.
    pub min_tree_steps: usize,
}

impl Default for AmericanConfig {
    fn default() -> Self {
        Self {
            max_iterations: 40,
            tolerance_ticks: 0.1,
            min_tree_steps: 75,
        }
    }
}

impl AmericanConfig {
    /// Check the iteration limit, convergence tolerance and tree size.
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
        positive("american.tolerance_ticks", self.tolerance_ticks)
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

    fn variance_clock(&self, j: usize) -> Option<(&[f64], &[f64])> {
        (self.spot_schedule.is_some() && j > 0).then(|| self.volatility.atm_var_schedule(j))
    }

    // Calibration uses the same grid here and in tangent_for_expiry.
    pub fn for_expiry(&self, j: usize, min_steps: usize) -> ExerciseTree {
        ExerciseTree::from_carry(
            self.carry,
            j,
            self.spot_schedule.as_ref(),
            self.variance_clock(j),
            min_steps,
        )
    }

    pub(crate) fn pricing_tree(
        surface: &Surface,
        j: usize,
        min_steps: usize,
        refine: bool,
    ) -> ExerciseTree {
        let market = TreeMarket::new(surface.carry(), surface);
        if !refine {
            return market.for_expiry(j, min_steps);
        }
        ExerciseTree::build(
            market.carry,
            j,
            market.spot_schedule.as_ref(),
            market.variance_clock(j),
            min_steps,
            true,
        )
    }

    pub(crate) fn tangent_for_expiry(&self, j: usize, min_steps: usize) -> tangent::Tangent {
        tangent::Tangent::from_carry(self.carry, j, self.variance_clock(j), min_steps)
    }
}

impl ExerciseTree {
    pub(crate) fn continuous_spot(
        spot: f64,
        forward: f64,
        maturity: f64,
        rate: f64,
        steps: usize,
    ) -> Self {
        TreeInputs {
            underlying: spot,
            forward,
            maturity,
            rate,
            yield_rate: rate - (forward / spot).ln() / maturity,
            dividends: Vec::new(),
            schedule: None,
            variance_clock: None,
            steps: spot_tree_steps(steps, maturity),
        }
        .prepare()
    }

    fn from_carry(
        carry: &CarryCurve,
        j: usize,
        schedule: Option<&TreeSchedule<'_>>,
        variance_clock: Option<(&[f64], &[f64])>,
        min_steps: usize,
    ) -> Self {
        Self::build(carry, j, schedule, variance_clock, min_steps, false)
    }

    fn build(
        carry: &CarryCurve,
        j: usize,
        schedule: Option<&TreeSchedule<'_>>,
        variance_clock: Option<(&[f64], &[f64])>,
        min_steps: usize,
        refine: bool,
    ) -> Self {
        let maturity = carry.times[j];
        let rate = carry.r[j];
        let forward = carry.f[j];
        let inputs = if let Some(schedule) = schedule {
            let (yield_rate, dividends) = carry.tree_dividends(j);
            TreeInputs {
                underlying: carry.s0,
                forward,
                maturity,
                rate,
                yield_rate,
                dividends,
                schedule: Some(schedule),
                variance_clock,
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
        ExerciseTree {
            floor: ExerciseFloor::new(carry, j),
            ..if refine {
                inputs.prepare_refined()
            } else {
                inputs.prepare()
            }
        }
    }
}

/// Contract-unit prices on one surface, keyed by expiry, tree resolution and refinement.
#[derive(Default)]
pub(crate) struct TerminalPrices {
    trees: BTreeMap<(usize, usize, bool), TerminalTree>,
}

impl TerminalPrices {
    // Futures trees depend only on their own expiry. Delivery blocks are disjoint.
    pub fn extend_delivery(&mut self, indices: &[usize], block: Self) {
        self.trees.extend(
            block
                .trees
                .into_iter()
                .map(|((i, steps, refine), tree)| ((indices[i], steps, refine), tree)),
        );
    }

    pub fn retain_refined(&mut self) {
        self.trees.retain(|&(_, _, refine), _| refine);
    }

    pub fn merge(&mut self, other: Self) {
        for (key, tree) in other.trees {
            match self.trees.entry(key) {
                std::collections::btree_map::Entry::Vacant(v) => {
                    v.insert(tree);
                }
                std::collections::btree_map::Entry::Occupied(mut e) => {
                    e.get_mut().prices.extend(tree.prices)
                }
            }
        }
    }

    pub fn for_audit(
        &mut self,
        surface: &Surface,
        j: usize,
        min_steps: usize,
        refine: bool,
    ) -> &mut TerminalTree {
        self.trees.entry((j, min_steps, refine)).or_insert_with(|| {
            TerminalTree::new(TreeMarket::pricing_tree(surface, j, min_steps, refine))
        })
    }

    // Each validated quote occurs once. No need to retain scoring-only trees or prices.
    pub fn for_scoring(&self, j: usize, min_steps: usize, refine: bool) -> Option<&TerminalTree> {
        self.trees.get(&(j, min_steps, refine))
    }
}

pub(crate) struct TerminalTree {
    pub tree: ExerciseTree,
    prices: BTreeMap<(u64, bool), ContractPrice>,
}

impl TerminalTree {
    pub fn new(tree: ExerciseTree) -> Self {
        Self {
            tree,
            prices: BTreeMap::new(),
        }
    }

    pub fn get(&self, kind: OptionKind, strike: f64) -> Option<ContractPrice> {
        self.prices
            .get(&(strike.to_bits(), kind == OptionKind::Call))
            .copied()
    }

    pub fn insert(&mut self, kind: OptionKind, strike: f64, price: ContractPrice) {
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
    pub floor: ExerciseFloor,
    forward: f64,
    maturity: f64,
    discount: f64,
    lattice: Option<grid::Lattice>,
}

/// Exercise today or at any earlier listed maturity, independent of volatility.
pub(crate) struct ExerciseFloor {
    underlying: f64,
    earlier: Vec<(f64, f64)>,
}

impl ExerciseFloor {
    pub fn immediate(underlying: f64) -> Self {
        Self {
            underlying,
            earlier: Vec::new(),
        }
    }
    pub fn new(carry: &CarryCurve, j: usize) -> Self {
        if carry.spot().is_none() {
            return Self::immediate(carry.f[j]);
        }
        Self {
            underlying: carry.s0,
            earlier: carry.f[..j]
                .iter()
                .copied()
                .zip(carry.d[..j].iter().copied())
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests;
