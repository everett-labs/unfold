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

use unfold_math::interp_clamped;
use unfold_math::interp_clamped_by;
use unfold_math::log_ratio;
use unfold_math::monotone_lerp;

use crate::OptionKind;
use crate::american::grid::Lattice;
use crate::american::grid::prepare;
use crate::american::rollback::price;
use crate::black::black_price;

pub use crate::american::rollback::TreePrices;
pub use crate::american::tangent::DividendSpec;
pub use crate::american::tangent::ExerciseGradient;
pub use crate::american::tangent::SpotKnot;
pub use crate::american::tangent::Tangent;
pub use crate::american::tangent::TangentPrice;
pub use crate::american::tangent::TraceUnavailable;
pub use crate::american::tangent::trace_fits;

/// Strike-independent data for one expiry and one choice of tree size.
pub struct ExerciseTree {
    floor: ExerciseFloor,
    pub forward: f64,
    pub maturity: f64,
    pub discount: f64,
    // Time accumulated on the target expiry's variance clock at each earlier futures expiry.
    earlier_variance_times: Vec<f64>,
    lattice: Option<Lattice>,
}

impl ExerciseTree {
    pub fn continuous_spot(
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
            yield_rate: rate - log_ratio(forward, spot) / maturity,
            dividends: Vec::new(),
            drift: DriftModel::ContinuousSpot,
            variance_clock: None,
            steps: spot_tree_steps(steps, maturity),
        }
        .prepare()
    }

    /// Include earlier listed exercise dates in addition to immediate exercise.
    pub fn with_floor(self, floor: ExerciseFloor) -> Self {
        Self { floor, ..self }
    }

    pub fn exercise_floor(&self, kind: OptionKind, strike: f64) -> f64 {
        self.floor.value(kind, strike)
    }

    pub fn price(&self, kind: OptionKind, strike: f64, sigma: f64) -> TreePrices {
        price(self, kind, strike, sigma)
    }

    pub fn exercise_premium(&self, kind: OptionKind, strike: f64, sigma: f64) -> f64 {
        self.price(kind, strike, sigma).premium().value()
    }

    // Stopping on one listed date is admissible even when grid spacing or a
    // step discount bound hides the peak. Use the same variance clock as the tree.
    fn earlier_exercises(
        &self,
        kind: OptionKind,
        strike: f64,
        sigma: f64,
    ) -> impl Iterator<Item = (f64, f64)> {
        self.earlier_variance_times
            .iter()
            .zip(&self.floor.earlier)
            .map(move |(&t, &(f, d))| (t, black_price(kind, f, strike, t, sigma, d)))
    }
}

/// Exercise today or at any earlier listed maturity, independent of volatility.
pub struct ExerciseFloor {
    pub underlying: f64,
    pub earlier: Vec<(f64, f64)>,
}

impl ExerciseFloor {
    pub fn immediate(underlying: f64) -> Self {
        Self {
            underlying,
            earlier: Vec::new(),
        }
    }

    // A variance-spaced tree can skip an earlier maturity where carry
    // changes direction. Exercising only on that date is admissible.
    // Convexity bounds its discounted payoff from below even without
    // knowing the distribution at that date.
    pub fn value(&self, kind: OptionKind, strike: f64) -> f64 {
        self.maximum(kind, strike).0
    }

    fn maximum(&self, kind: OptionKind, strike: f64) -> (f64, Option<usize>) {
        let mut value = kind.intrinsic(self.underlying, strike);
        let mut source = None;
        for (i, &(forward, discount)) in self.earlier.iter().enumerate() {
            let exercise = discount * kind.intrinsic(forward, strike);
            if exercise > value {
                value = exercise;
                source = Some(i);
            }
        }
        (value, source)
    }
}

#[derive(Clone, Copy)]
pub struct ExercisePremium(f64);

impl ExercisePremium {
    pub fn value(self) -> f64 {
        self.0
    }
}

/// Discrete cash payment at its ex-dividend time in years.
#[derive(Debug, PartialEq)]
pub struct CashDividend<T = f64> {
    pub time: f64,
    pub amount: T,
}

/// Log-linear interpolation knots including time zero. Spot schedules also
/// carry log prepaid ratios relative to spot and the maximum prepaid value.
pub struct TreeSchedule<'a> {
    pub times: &'a [f64],
    pub spot: f64,
    pub max_prepaid: f64,
    pub log_discounts: Vec<f64>,
    pub log_prepaid: Vec<f64>,
}

impl TreeSchedule<'_> {
    pub fn discount(&self, time: f64) -> f64 {
        interp_clamped_by(time, self.times, &self.log_discounts, monotone_lerp).exp()
    }

    pub fn prepaid_with_dividends(&self, time: f64) -> f64 {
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

pub fn spot_tree_steps(min_steps: usize, maturity: f64) -> usize {
    if maturity > 1.0 {
        min_steps.max((75.0 * maturity).round().min(150.0) as usize)
    } else {
        min_steps
    }
}

/// Source of per-step discounts and underlying growth.
#[derive(Clone, Copy)]
pub enum DriftModel<'a> {
    Spot(&'a TreeSchedule<'a>),
    // Standalone continuous-yield pricing has no fitted carry curve.
    ContinuousSpot,
    Futures {
        discount_schedule: Option<&'a TreeSchedule<'a>>,
    },
}

/// Tree parameters for one maturity. Supply at least two steps. A variance
/// clock pairs calendar times with cumulative variances, both starting at zero.
pub struct TreeInputs<'a> {
    pub underlying: f64,
    pub forward: f64,
    pub maturity: f64,
    pub rate: f64,
    pub yield_rate: f64,
    pub dividends: Vec<CashDividend>,
    pub drift: DriftModel<'a>,
    pub variance_clock: Option<(&'a [f64], &'a [f64])>,
    pub steps: usize,
}

impl TreeInputs<'_> {
    pub fn prepare(self) -> ExerciseTree {
        prepare(self, false)
    }

    pub fn prepare_refined(self) -> ExerciseTree {
        prepare(self, true)
    }
}

#[cfg(test)]
impl<'a> TreeSchedule<'a> {
    fn zero_yield_for_test(times: &'a [f64], log_discounts: Vec<f64>, spot: f64) -> Self {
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
