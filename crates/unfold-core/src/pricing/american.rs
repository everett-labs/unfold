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

//! Translate fitted carry, delivery groups and volatility clocks into exercise trees.

use exn::bail;
use unfold_math::log_ratio;
use unfold_pricing::american::CashDividend;
use unfold_pricing::american::DriftModel;
use unfold_pricing::american::ExerciseFloor;
use unfold_pricing::american::ExerciseTree;
use unfold_pricing::american::TreeInputs;
use unfold_pricing::american::TreeSchedule;
use unfold_pricing::american::spot_tree_steps;
use unfold_pricing::american::tangent::DividendSpec;
use unfold_pricing::american::tangent::SpotKnot;
use unfold_pricing::american::tangent::Tangent as KernelTangent;
use unfold_pricing::american::tangent::TangentPrice;
use unfold_pricing::american::tangent::trace_fits;

use crate::contract::OptionKind;
use crate::ir::carry::Carry;
use crate::ir::carry::DividendSchedule;
use crate::ir::carry::ImpliedDividend;
use crate::ir::chain::DeliveryGroup;
use crate::pricing::clock::ExerciseGridMode;
use crate::pricing::clock::PricingSurface;
use crate::support::error::Result;
use crate::support::error::UnfoldError;

/// Minimum allowed ex-dividend time in years, matching the tree cash-flow filter.
pub(crate) const MIN_DIVIDEND_EX_TIME: f64 = 1e-9;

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

/// Carry and volatility can come from different passes. All strikes and
/// maturities on one delivery share its schedule.
pub(crate) struct TreeMarket<'a> {
    carry: &'a Carry,
    volatility: PricingSurface<'a>,
    schedules: Vec<DeliverySchedule<'a>>,
}

impl<'a> TreeMarket<'a> {
    pub(crate) fn new(carry: &'a Carry, volatility: PricingSurface<'a>) -> Self {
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

    pub(super) fn pricing_tree(surface: PricingSurface<'_>, j: usize) -> ExerciseTree {
        let carry = surface.carry;
        let group = carry.calendar.group_of(j);
        let schedule = DeliverySchedule::new(carry, group, surface.delivery_tree_times(group.id()));
        build_tree(
            carry,
            j,
            &schedule,
            surface.atm_var_schedule(j),
            surface.min_tree_steps,
            surface.mode,
        )
    }

    pub(crate) fn tangent_for_expiry(&self, j: usize, min_steps: usize) -> Tangent {
        let tree = self.for_expiry(j, min_steps);
        Tangent::from_carry(self.carry, j, self.schedule(j), tree)
    }

    // Calibration uses the same grid here and in tangent_for_expiry.
    fn for_expiry(&self, j: usize, min_steps: usize) -> ExerciseTree {
        from_carry(
            self.carry,
            j,
            self.schedule(j),
            self.volatility.atm_var_schedule(j),
            min_steps,
        )
    }

    fn schedule(&self, j: usize) -> &DeliverySchedule<'_> {
        &self.schedules[self.carry.calendar.group_of(j).id().index()]
    }
}

/// Reuse the same exercise dates across quotes without building a lattice.
pub(crate) fn exercise_floor_for_expiry(
    carry: &Carry,
    j: usize,
) -> impl Fn(OptionKind, f64) -> f64 {
    let floor = exercise_floor(carry, j);
    move |kind, strike| floor.value(kind.pricing(), strike)
}

/// Map kernel pricing failures to the solver's error category.
pub(crate) struct Tangent(KernelTangent);

impl Tangent {
    pub(crate) fn price(
        &self,
        kind: OptionKind,
        strike: f64,
        sigma: f64,
        european: f64,
    ) -> Result<TangentPrice> {
        let Ok(price) = self.0.price(kind.pricing(), strike, sigma, european) else {
            bail!(UnfoldError::solver_failure(
                "American adjoint trace too large"
            ));
        };
        if !tangent_price_is_finite(&price) {
            bail!(UnfoldError::solver_failure(
                "American tangent pricing produced a non-finite value"
            ));
        }
        Ok(price)
    }

    /// Early exercise premium on this tangent's tree, preserving the exercise floor
    /// without masking a failed tree rollback.
    pub(crate) fn early_exercise_premium(
        &self,
        kind: OptionKind,
        strike: f64,
        sigma: f64,
        european: f64,
    ) -> Result<f64> {
        let right = kind.pricing();
        let american = european + self.0.tree.exercise_premium(right, strike, sigma);
        let floor = self.0.tree.exercise_floor(right, strike);
        let premium = american.max(floor) - european;
        if !american.is_finite() || !floor.is_finite() || !premium.is_finite() {
            bail!(UnfoldError::solver_failure(
                "American exercise premium produced a non-finite value"
            ));
        }
        Ok(premium)
    }

    fn from_carry(
        carry: &Carry,
        expiry: usize,
        schedule: &DeliverySchedule<'_>,
        tree: ExerciseTree,
    ) -> Self {
        match schedule {
            DeliverySchedule::Spot(schedule) => {
                let published = carry.dividend_pv_steps().unwrap_or(&[]);
                // A rounded grid endpoint can reach the next knot.
                let knots = (0..(expiry + 2).min(carry.times.len()))
                    .map(|k| SpotKnot {
                        discount: carry.d[k],
                        forward: carry.f[k],
                        unfloored_prepaid: unfloored_prepaid(carry, k),
                        published: published.get(k).is_some_and(|&pv| pv > 0.),
                    })
                    .collect();
                let events = carry.dividends().unwrap_or_default();
                let dividends =
                    cash_events_before(events, carry.times[expiry]).map(|event| DividendSpec {
                        time: event.estimated_time,
                        cash: event.estimated_cash,
                        latest: event.latest,
                    });
                Self(KernelTangent::spot(
                    tree, expiry, schedule, knots, dividends,
                ))
            }
            DeliverySchedule::Futures(curve) => Self(KernelTangent::futures(
                tree,
                curve.as_ref(),
                carry.d[expiry],
            )),
        }
    }
}

fn from_carry(
    carry: &Carry,
    j: usize,
    schedule: &DeliverySchedule<'_>,
    variance_clock: Option<(&[f64], &[f64])>,
    min_steps: usize,
) -> ExerciseTree {
    build_tree(
        carry,
        j,
        schedule,
        variance_clock,
        min_steps,
        ExerciseGridMode::Uniform,
    )
}

fn build_tree(
    carry: &Carry,
    j: usize,
    schedule: &DeliverySchedule<'_>,
    variance_clock: Option<(&[f64], &[f64])>,
    min_steps: usize,
    mode: ExerciseGridMode,
) -> ExerciseTree {
    let maturity = carry.times[j];
    let rate = carry.r[j];
    let forward = carry.f[j];
    let inputs = match schedule {
        DeliverySchedule::Spot(curve) => {
            let (yield_rate, dividends) = tree_dividends(carry, j);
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
    let floor = exercise_floor(carry, j);
    let tree = if mode == ExerciseGridMode::Refined {
        inputs.prepare_refined()
    } else {
        inputs.prepare()
    };
    tree.with_floor(floor)
}

fn exercise_floor(carry: &Carry, j: usize) -> ExerciseFloor {
    if carry.spec.is_futures() {
        let group = carry.calendar.group_of(j);
        if !group.shares_futures_tree(carry.spec) {
            return ExerciseFloor::immediate(carry.f[j]);
        }
        return ExerciseFloor {
            underlying: carry.f[j],
            earlier: group
                .expiries()
                .iter()
                .take_while(|&&i| i < j)
                .map(|&i| (carry.f[i], carry.d[i]))
                .collect(),
        };
    }
    ExerciseFloor {
        underlying: carry.s0,
        earlier: carry.f[..j]
            .iter()
            .copied()
            .zip(carry.d[..j].iter().copied())
            .collect(),
    }
}

/// Yield and cash flows for the American tree. Once a discrete payment is
/// included, use only the residual continuous yield to avoid double counting.
fn tree_dividends(carry: &Carry, j: usize) -> (f64, Vec<CashDividend>) {
    let Some(schedule) = carry.dividends.as_ref() else {
        return (carry.q[j], Vec::new());
    };
    let cash_flows = cash_flows_before(schedule, carry.times[j]);
    let yield_rate = if cash_flows.is_empty() {
        carry.q[j]
    } else {
        carry.q_cont[j]
    };
    (yield_rate, cash_flows)
}

/// Include t = 0 and add back the inferred dividend steps before log
/// interpolation. The tree will escrow its own pre-expiry cash flows.
fn tree_schedule<'a>(carry: &Carry, times: &'a [f64]) -> TreeSchedule<'a> {
    debug_assert_eq!(&times[1..], &carry.times);

    let mut log_discounts = Vec::with_capacity(times.len());
    let mut log_prepaid = Vec::with_capacity(times.len());
    let mut max_prepaid = carry.s0;
    log_discounts.push(0.0);
    log_prepaid.push(0.0);
    for j in 0..carry.times.len() {
        log_discounts.push(carry.d[j].ln());
        let prepaid = carry.prepaid_with_published_dividends(j);
        max_prepaid = max_prepaid.max(prepaid);
        log_prepaid.push(log_ratio(prepaid, carry.s0).max(MIN_PREPAID_RATIO.ln()));
    }
    TreeSchedule {
        times,
        spot: carry.s0,
        max_prepaid,
        log_discounts,
        log_prepaid,
    }
}

fn cash_events_before(
    events: &[ImpliedDividend],
    maturity: f64,
) -> impl Iterator<Item = &ImpliedDividend> {
    events
        .iter()
        .take_while(move |event| event.estimated_time < maturity)
        .filter(|event| event.estimated_time > MIN_DIVIDEND_EX_TIME)
}

/// A delivery block must see the same discount path before and after merging.
fn futures_discount_schedule<'a>(
    carry: &Carry,
    group: &DeliveryGroup,
    times: &'a [f64],
) -> TreeSchedule<'a> {
    debug_assert_eq!(times.len(), group.expiries().len() + 1);
    debug_assert_eq!(times[0], 0.0);

    let mut log_discounts = Vec::with_capacity(times.len());
    log_discounts.push(0.0);
    for (k, &j) in group.expiries().iter().enumerate() {
        debug_assert_eq!(times[k + 1], carry.times[j]);

        log_discounts.push(carry.d[j].ln());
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
fn unfloored_prepaid(carry: &Carry, j: usize) -> Option<f64> {
    let prepaid = carry.prepaid_with_published_dividends(j);
    (prepaid / carry.s0 >= MIN_PREPAID_RATIO).then_some(prepaid)
}

/// Bound the quadratic work of tree rollback and storage of the adjoint trace.
const MAX_TREE_STEPS: usize = 4_096;

fn cash_flows_before(schedule: &DividendSchedule, maturity: f64) -> Vec<CashDividend> {
    cash_events_before(&schedule.events, maturity)
        .map(|event| CashDividend {
            time: event.estimated_time,
            amount: event.estimated_cash,
        })
        .collect()
}

const MIN_PREPAID_RATIO: f64 = 1e-12;

enum DeliverySchedule<'a> {
    Spot(TreeSchedule<'a>),
    Futures(Option<TreeSchedule<'a>>),
}

impl<'a> DeliverySchedule<'a> {
    fn new(carry: &Carry, group: &DeliveryGroup, times: &'a [f64]) -> Self {
        if carry.spec.is_futures() {
            Self::Futures(
                group
                    .shares_futures_tree(carry.spec)
                    .then(|| futures_discount_schedule(carry, group, times)),
            )
        } else {
            Self::Spot(tree_schedule(carry, times))
        }
    }
}

fn tangent_price_is_finite(price: &TangentPrice) -> bool {
    let g = price.gradient;
    price.price.is_finite()
        && g.spot.is_finite()
        && g.forward.is_finite()
        && g.discount.is_finite()
        && g.payment_pv.is_finite()
        && g.volatility.is_finite()
        && price.earlier_discounts.iter().all(|x| x.is_finite())
        && price.earlier_forwards.iter().all(|x| x.is_finite())
        && price.earlier_payments.iter().all(|x| x.is_finite())
}

#[cfg(test)]
impl Tangent {
    // Expose the underlying tree only to tests that compare tangent and scalar rollbacks.
    pub(crate) fn tree(&self) -> &ExerciseTree {
        &self.0.tree
    }
}

#[cfg(test)]
mod tests;
