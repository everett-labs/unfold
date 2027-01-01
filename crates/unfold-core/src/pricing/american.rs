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

//! Estimate the early exercise premium with a binomial Black–Scholes tree.
//! The time grid, carry and cash dividends are shared by all strikes at an
//! expiry. Roll back a European control alongside each American option.

mod grid;
mod rollback;
mod tangent;

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::sync::Arc;

use exn::bail;

use crate::ir::carry::CarryCurve;
use crate::ir::carry::DividendSchedule;
use crate::ir::carry::ImpliedDividend;
use crate::ir::chain::DeliveryGroup;
use crate::ir::contract::OptionKind;
use crate::ir::input::MIN_DIVIDEND_EX_TIME;
use crate::ir::prices::ContractPrice;
use crate::pricing::american::grid::Lattice;
use crate::pricing::american::tangent::Tangent;
use crate::pricing::american::tangent::trace_fits;
use crate::pricing::surface::Surface;
use crate::support::error::Result;
use crate::support::error::UnfoldError;
use crate::support::error::positive;
use crate::support::numerics::interp_clamped;
use crate::support::numerics::interp_clamped_by;
use crate::support::numerics::log_ratio;
use crate::support::numerics::monotone_lerp;

#[derive(Debug, PartialEq)]
pub(crate) struct CashDividend<T = f64> {
    pub time: f64,
    pub amount: T,
}

pub(crate) fn cash_events_before(
    events: &[ImpliedDividend],
    maturity: f64,
) -> impl Iterator<Item = &ImpliedDividend> {
    events
        .iter()
        .take_while(move |event| event.estimated_time < maturity)
        .filter(|event| event.estimated_time > MIN_DIVIDEND_EX_TIME)
}

pub(crate) struct TreeSchedule<'a> {
    times: &'a [f64],
    spot: f64,
    max_prepaid: f64,
    log_discounts: Vec<f64>,
    log_prepaid: Vec<f64>,
}

impl<'a> TreeSchedule<'a> {
    pub(crate) fn times(&self) -> &'a [f64] {
        self.times
    }

    pub(crate) fn discount(&self, time: f64) -> f64 {
        interp_clamped_by(time, self.times, &self.log_discounts, monotone_lerp).exp()
    }

    pub(crate) fn prepaid_with_dividends(&self, time: f64) -> f64 {
        let log_ratio = interp_clamped(time, self.times, &self.log_prepaid);
        let ratio = log_ratio.exp();
        let price = if ratio.is_finite() {
            self.spot * ratio
        } else {
            // Even the largest finite price divided by the smallest positive
            // spot fits in three factors when multiplied from spot.
            let factor = (log_ratio / 3.).exp();
            self.spot * factor * factor * factor
        };
        // Log-linear interpolation cannot exceed the largest knot, but
        // rounding the reconstructed price near f64::MAX can overflow.
        if price > self.max_prepaid {
            self.max_prepaid
        } else {
            price
        }
    }
}

impl DividendSchedule {
    fn cash_flows_before(&self, maturity: f64) -> Vec<CashDividend> {
        cash_events_before(&self.events, maturity)
            .map(|event| CashDividend {
                time: event.estimated_time,
                amount: event.estimated_cash,
            })
            .collect()
    }
}

impl CarryCurve {
    /// Yield and cash flows for the American tree. Once a discrete payment is
    /// included, use only the residual continuous yield to avoid double counting.
    pub(crate) fn tree_dividends(&self, j: usize) -> (f64, Vec<CashDividend>) {
        let Some(schedule) = self.dividends.as_ref() else {
            return (self.q[j], Vec::new());
        };
        let cash_flows = schedule.cash_flows_before(self.times[j]);
        let yield_rate = if cash_flows.is_empty() {
            self.q[j]
        } else {
            self.q_cont[j]
        };
        (yield_rate, cash_flows)
    }

    /// A delivery block must see the same discount path before and after merging.
    pub(crate) fn futures_discount_schedule<'a>(
        &self,
        group: &DeliveryGroup,
        times: &'a [f64],
    ) -> TreeSchedule<'a> {
        debug_assert_eq!(times.len(), group.expiries().len() + 1);
        debug_assert_eq!(times[0], 0.0);
        let mut log_discounts = Vec::with_capacity(times.len());
        log_discounts.push(0.0);
        for (k, &j) in group.expiries().iter().enumerate() {
            debug_assert_eq!(times[k + 1], self.times[j]);
            log_discounts.push(self.d[j].ln());
        }
        TreeSchedule {
            times,
            spot: 1.0,
            max_prepaid: 1.0,
            log_discounts,
            log_prepaid: Vec::new(),
        }
    }

    /// A knot below the tree floor has no sensitivity to its prepaid input.
    pub(crate) fn unfloored_prepaid(&self, j: usize) -> Option<f64> {
        let prepaid = self.prepaid_with_published_dividends(j);
        (prepaid / self.s0 >= MIN_PREPAID_RATIO).then_some(prepaid)
    }

    /// Include t = 0 and add back the inferred dividend steps before log
    /// interpolation. The tree will escrow its own pre-expiry cash flows.
    pub(crate) fn tree_schedule<'a>(&self, times: &'a [f64]) -> TreeSchedule<'a> {
        debug_assert_eq!(&times[1..], self.maturities());
        let mut log_discounts = Vec::with_capacity(times.len());
        let mut log_prepaid = Vec::with_capacity(times.len());
        let mut max_prepaid = self.s0;
        log_discounts.push(0.0);
        log_prepaid.push(0.0);
        for j in 0..self.times.len() {
            log_discounts.push(self.d[j].ln());
            let prepaid = self.prepaid_with_published_dividends(j);
            max_prepaid = max_prepaid.max(prepaid);
            log_prepaid.push(log_ratio(prepaid, self.s0).max(MIN_PREPAID_RATIO.ln()));
        }
        TreeSchedule {
            times,
            spot: self.s0,
            max_prepaid,
            log_discounts,
            log_prepaid,
        }
    }
}

/// Bound the quadratic work of tree rollback and storage of the adjoint trace.
pub(crate) const MAX_TREE_STEPS: usize = 4_096;

const MIN_PREPAID_RATIO: f64 = 1e-12;

/// Joint calibration and tree pricing for American contracts.
///
/// [`Expiry::price`](crate::Expiry::price) uses the same minimum tree size as
/// the fit. To reprice with a different minimum, use
/// [`Pricer::with_min_tree_steps`](crate::Pricer::with_min_tree_steps).
#[derive(Debug, Clone)]
pub struct AmericanConfig {
    /// Maximum joint updates per delivery after the initial fit (default `60`).
    /// Retries, dividend debiasing and recertification share this budget.
    /// Must be positive and less than `usize::MAX`. Convergence requires at
    /// least two updates. Exhaustion returns a solver failure.
    pub max_iterations: usize,
    /// Strictly positive tolerance in each quote's ticks (default `0.1`).
    /// Spot and futures fits check repriced quote movements and stationarity
    /// of the joint fit. Spot also checks carry and both exercise premiums
    /// at every listed strike.
    pub tolerance_ticks: f64,
    /// Minimum binomial tree size in `2..=4096` steps (default `75`).
    /// Long-dated spot contracts may use more steps. After joint calibration,
    /// reported prices, quote scores and audits use a locally refined exercise
    /// grid to reduce discretization error near the exercise boundary.
    pub min_tree_steps: usize,
}

impl Default for AmericanConfig {
    fn default() -> Self {
        Self {
            max_iterations: 60,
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
    if !(2..=MAX_TREE_STEPS).contains(&steps) {
        bail!(UnfoldError::invalid_input(format!(
            "american.min_tree_steps must be in 2..={MAX_TREE_STEPS}, got {steps}"
        )));
    }

    Ok(())
}

// European surfaces can carry this setting through a snapshot without
// ever allocating a tree. Check the triangular layout before calibration.
pub(crate) fn validate_trace(steps: usize) -> Result<()> {
    if !trace_fits(steps) {
        bail!(UnfoldError::invalid_input(format!(
            "american.min_tree_steps is too large for the adjoint trace, got {steps}"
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

/// Carry and volatility can come from different passes. All strikes and
/// maturities on one delivery share its schedule.
pub(crate) struct TreeMarket<'a> {
    carry: &'a CarryCurve,
    volatility: &'a Surface,
    schedules: Vec<DeliverySchedule<'a>>,
}

impl<'a> TreeMarket<'a> {
    pub(crate) fn new(carry: &'a CarryCurve, volatility: &'a Surface) -> Self {
        let schedules = carry
            .calendar
            .groups()
            .iter()
            .map(|group| {
                DeliverySchedule::new(carry, group, volatility.delivery_tree_times(group.id()))
            })
            .collect();
        Self {
            carry,
            volatility,
            schedules,
        }
    }

    // Calibration uses the same grid here and in tangent_for_expiry.
    pub(crate) fn for_expiry(&self, j: usize, min_steps: usize) -> ExerciseTree {
        ExerciseTree::from_carry(
            self.carry,
            j,
            self.schedule(j),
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
        let carry = surface.carry();
        let group = carry.calendar.group_of(j);
        let schedule = DeliverySchedule::new(carry, group, surface.delivery_tree_times(group.id()));
        ExerciseTree::build(
            carry,
            j,
            &schedule,
            surface.atm_var_schedule(j),
            min_steps,
            refine,
        )
    }

    pub(crate) fn tangent_for_expiry(&self, j: usize, min_steps: usize) -> Tangent {
        let tree = self.for_expiry(j, min_steps);
        Tangent::from_carry(self.carry, j, self.schedule(j), tree)
    }

    fn schedule(&self, j: usize) -> &DeliverySchedule<'_> {
        &self.schedules[self.carry.calendar.group_of(j).id().index()]
    }

    fn variance_clock(&self, j: usize) -> Option<(&[f64], &[f64])> {
        self.volatility.atm_var_schedule(j)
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
            drift: DriftModel::ContinuousSpot,
            variance_clock: None,
            steps: spot_tree_steps(steps, maturity),
        }
        .prepare()
    }

    fn from_carry(
        carry: &CarryCurve,
        j: usize,
        schedule: &DeliverySchedule<'_>,
        variance_clock: Option<(&[f64], &[f64])>,
        min_steps: usize,
    ) -> Self {
        Self::build(carry, j, schedule, variance_clock, min_steps, false)
    }

    fn build(
        carry: &CarryCurve,
        j: usize,
        schedule: &DeliverySchedule<'_>,
        variance_clock: Option<(&[f64], &[f64])>,
        min_steps: usize,
        refine: bool,
    ) -> Self {
        let maturity = carry.times[j];
        let rate = carry.r[j];
        let forward = carry.f[j];
        let inputs = match schedule {
            DeliverySchedule::Spot(curve) => {
                let (yield_rate, dividends) = carry.tree_dividends(j);
                TreeInputs {
                    underlying: carry.s0,
                    forward,
                    maturity,
                    rate,
                    yield_rate,
                    dividends,
                    drift: DriftModel::Spot(curve),
                    variance_clock,
                    steps: spot_tree_steps(min_steps, maturity),
                }
            }
            DeliverySchedule::Futures(curve) => TreeInputs {
                underlying: forward,
                forward,
                maturity,
                rate,
                yield_rate: rate,
                dividends: Vec::new(),
                drift: DriftModel::Futures {
                    discount_schedule: curve.as_ref(),
                },
                variance_clock,
                steps: min_steps,
            },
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
    // Futures trees depend only on their delivery block, even after interleaving.
    pub(crate) fn extend_delivery(&mut self, indices: &[usize], block: Self) {
        self.trees.extend(
            block
                .trees
                .into_iter()
                .map(|((i, steps, refine), tree)| ((indices[i], steps, refine), tree)),
        );
    }

    pub(crate) fn retain_refined(&mut self) {
        self.trees.retain(|&(_, _, refine), _| refine);
    }

    pub(crate) fn merge(&mut self, other: Self) {
        for (key, tree) in other.trees {
            match self.trees.entry(key) {
                Entry::Vacant(v) => {
                    v.insert(tree);
                }
                Entry::Occupied(mut e) => e.get_mut().prices.extend(tree.prices),
            }
        }
    }

    pub(crate) fn for_audit(
        &mut self,
        j: usize,
        min_steps: usize,
        refine: bool,
        tree: impl FnOnce() -> Arc<ExerciseTree>,
    ) -> &mut TerminalTree {
        self.trees
            .entry((j, min_steps, refine))
            .or_insert_with(|| TerminalTree::new(tree()))
    }

    // Each validated quote occurs once. No need to retain scoring-only trees or prices.
    pub(crate) fn for_scoring(
        &self,
        j: usize,
        min_steps: usize,
        refine: bool,
    ) -> Option<&TerminalTree> {
        self.trees.get(&(j, min_steps, refine))
    }
}

pub(crate) struct TerminalTree {
    pub tree: Arc<ExerciseTree>,
    prices: BTreeMap<(u64, bool), ContractPrice>,
}

impl TerminalTree {
    pub(crate) fn new(tree: Arc<ExerciseTree>) -> Self {
        Self {
            tree,
            prices: BTreeMap::new(),
        }
    }

    pub(crate) fn get(&self, kind: OptionKind, strike: f64) -> Option<ContractPrice> {
        self.prices
            .get(&(strike.to_bits(), kind == OptionKind::Call))
            .copied()
    }

    pub(crate) fn insert(&mut self, kind: OptionKind, strike: f64, price: ContractPrice) {
        self.prices
            .insert((strike.to_bits(), kind == OptionKind::Call), price);
    }
}

/// Strike-independent data for one expiry and one choice of tree size.
pub(crate) struct ExerciseTree {
    pub floor: ExerciseFloor,
    forward: f64,
    maturity: f64,
    discount: f64,
    // Time accumulated on the target expiry's variance clock at each earlier futures expiry.
    earlier_variance_times: Vec<f64>,
    lattice: Option<Lattice>,
}

/// Exercise today or at any earlier listed maturity, independent of volatility.
pub(crate) struct ExerciseFloor {
    underlying: f64,
    earlier: Vec<(f64, f64)>,
}

impl ExerciseFloor {
    pub(crate) fn immediate(underlying: f64) -> Self {
        Self {
            underlying,
            earlier: Vec::new(),
        }
    }

    pub(crate) fn new(carry: &CarryCurve, j: usize) -> Self {
        if carry.is_futures() {
            let group = carry.calendar.group_of(j);
            if !carry.shares_futures_tree(group) {
                return Self::immediate(carry.f[j]);
            }
            return Self {
                underlying: carry.f[j],
                earlier: group
                    .expiries()
                    .iter()
                    .take_while(|&&i| i < j)
                    .map(|&i| (carry.f[i], carry.d[i]))
                    .collect(),
            };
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

enum DeliverySchedule<'a> {
    Spot(TreeSchedule<'a>),
    Futures(Option<TreeSchedule<'a>>),
}

impl<'a> DeliverySchedule<'a> {
    fn new(carry: &CarryCurve, group: &DeliveryGroup, times: &'a [f64]) -> Self {
        if carry.is_futures() {
            Self::Futures(
                carry
                    .shares_futures_tree(group)
                    .then(|| carry.futures_discount_schedule(group, times)),
            )
        } else {
            Self::Spot(carry.tree_schedule(times))
        }
    }
}

#[derive(Clone, Copy)]
enum DriftModel<'a> {
    Spot(&'a TreeSchedule<'a>),
    // Standalone continuous-yield pricing has no fitted carry curve.
    ContinuousSpot,
    Futures {
        discount_schedule: Option<&'a TreeSchedule<'a>>,
    },
}

struct TreeInputs<'a> {
    underlying: f64,
    forward: f64,
    maturity: f64,
    rate: f64,
    yield_rate: f64,
    dividends: Vec<CashDividend>,
    drift: DriftModel<'a>,
    variance_clock: Option<(&'a [f64], &'a [f64])>,
    steps: usize,
}

#[cfg(test)]
impl<'a> TreeSchedule<'a> {
    pub(crate) fn zero_yield_for_test(
        times: &'a [f64],
        log_discounts: Vec<f64>,
        spot: f64,
    ) -> Self {
        Self {
            times,
            spot,
            max_prepaid: spot,
            log_discounts,
            log_prepaid: vec![0.; times.len()],
        }
    }
}

#[cfg(test)]
mod tests;
