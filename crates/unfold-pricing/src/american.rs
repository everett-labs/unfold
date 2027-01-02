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
pub mod rollback;
pub mod tangent;

use unfold_math::interp_clamped;
use unfold_math::interp_clamped_by;
use unfold_math::log_ratio;
use unfold_math::monotone_lerp;

use crate::OptionKind;
use crate::american::grid::Lattice;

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

    pub fn exercise_premium(&self, kind: OptionKind, strike: f64, sigma: f64) -> f64 {
        self.price(kind, strike, sigma).premium().value()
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
mod tests {
    use approx::abs_diff_eq;
    use approx::assert_abs_diff_eq;

    use crate::OptionKind;
    use crate::american::CashDividend;
    use crate::american::DriftModel;
    use crate::american::ExerciseTree;
    use crate::american::TreeInputs;
    use crate::american::TreeSchedule;
    use crate::black::black_price;

    const TREE_SPOT: f64 = 100.0;

    #[test]
    fn escrow_and_exercise_use_the_same_cash_flows() {
        let tree = dividend_tree(&[(0.25, 2.0), (0.60, 3.0)], 0.05, None);
        let discount = |t: f64| (-0.05 * t).exp();
        let escrow = 100.0 - 2.0 * discount(0.25) - 3.0 * discount(0.60);

        // The deep call exercises before the first drop, the put after the last.
        let call = tree.price(OptionKind::Call, 60.0, 0.01).american;
        let put = tree.price(OptionKind::Put, 130.0, 0.01).american;
        assert_abs_diff_eq!(call, 100.0 - 60.0 * discount(0.25), epsilon = 1e-8);
        assert_abs_diff_eq!(put, 130.0 * discount(0.60) - escrow, epsilon = 1e-8);
    }

    #[test]
    fn equal_variance_steps_need_not_take_equal_calendar_time() {
        let times = [0.0, 0.25, 1.0];
        let variances = [0.0, 0.02, 0.04];
        let put = |tree: ExerciseTree| tree.price(OptionKind::Put, 100.0, 0.2);
        let uniform = put(dividend_tree(&[], 0.05, None));
        let early = put(dividend_tree(&[], 0.05, Some((&times, &variances))));
        assert!(early.premium().value() > uniform.premium().value() + 0.01);

        // Move the half-variance date to midyear, carrying the discount curve
        // with it. Even the shorter final interval must spend one step's variance.
        let stretched = [0.0, 0.5, 1.0];
        let log_discounts = times.iter().map(|t| -0.05 * t).collect();
        let schedule = TreeSchedule::zero_yield_for_test(&stretched, log_discounts, TREE_SPOT);
        let rescaled = put(spot_tree(&[], &schedule, Some((&stretched, &variances)), 4));
        assert_abs_diff_eq!(early.american, rescaled.american, epsilon = 1e-10);
    }

    fn dividend_tree(
        payments: &[(f64, f64)],
        rate: f64,
        variance_clock: Option<(&[f64], &[f64])>,
    ) -> ExerciseTree {
        let times = variance_clock.map_or(&[0.0, 1.0][..], |(times, _)| times);
        let log_discounts = times.iter().map(|t| -rate * t).collect();
        let schedule = TreeSchedule::zero_yield_for_test(times, log_discounts, TREE_SPOT);
        spot_tree(payments, &schedule, variance_clock, 4)
    }

    fn spot_tree(
        payments: &[(f64, f64)],
        schedule: &TreeSchedule<'_>,
        variance_clock: Option<(&[f64], &[f64])>,
        steps: usize,
    ) -> ExerciseTree {
        let pv: f64 = payments
            .iter()
            .map(|&(t, cash)| cash * schedule.discount(t))
            .sum();
        let discount = schedule.discount(1.0);
        TreeInputs {
            underlying: TREE_SPOT,
            forward: (TREE_SPOT - pv) / discount,
            maturity: 1.0,
            rate: -discount.ln(),
            yield_rate: 0.0,
            dividends: payments
                .iter()
                .map(|&(time, amount)| CashDividend { time, amount })
                .collect(),
            drift: DriftModel::Spot(schedule),
            variance_clock,
            steps,
        }
        .prepare()
    }

    #[test]
    fn node_exercise_captures_the_entire_drop_on_both_clocks() {
        let clock = Some((&[0.0, 0.25, 1.0][..], &[0.0, 0.02, 0.04][..]));
        // Include the node that starts analytic continuation.
        for (clock, time) in [(None, 0.25), (None, 0.75), (clock, 0.125), (clock, 0.625)] {
            for offset in [-5e-13, 0.0, 5e-13] {
                let tree = dividend_tree(&[(time + offset, 20.0)], 0.1, clock);

                // At low volatility both strikes exercise in every state at the
                // jump. The call receives the dividend, the put delivers ex-cash.
                let discount = (-0.1 * time).exp();
                let call = tree.price(OptionKind::Call, 60.0, 0.01).american;
                let put = tree.price(OptionKind::Put, 130.0, 0.01).american;
                assert!(
                    abs_diff_eq!(call, 100.0 - 60.0 * discount, epsilon = 1e-8),
                    "{time}: {call}"
                );
                assert!(
                    abs_diff_eq!(put, 150.0 * discount - 100.0, epsilon = 1e-8),
                    "{time}: {put}"
                );
            }
        }
    }

    #[test]
    fn coincident_dividends_price_as_one_payment() {
        for (a, b) in [(0.25 - 5e-13, 0.25 + 5e-13), (0.41, 0.41)] {
            for rate in [0.0, 0.05] {
                let split = dividend_tree(&[(a, 8.0), (b, 12.0), (0.6, 2.0)], rate, None);
                let combined = dividend_tree(&[(a, 20.0), (0.6, 2.0)], rate, None);
                for kind in [OptionKind::Call, OptionKind::Put] {
                    for strike in [80.0, 100.0, 110.0] {
                        let price = |tree: &ExerciseTree| tree.price(kind, strike, 0.3).american;
                        assert!(
                            abs_diff_eq!(price(&split), price(&combined), epsilon = 1e-10),
                            "t={a}, r={rate}, {kind:?} K={strike}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn late_dividend_prices_respect_parity_and_converge() {
        let payments = [(0.8, 8.0), (0.9, 12.0)];
        let rate = 0.1;
        let schedule = TreeSchedule::zero_yield_for_test(&[0.0, 1.0], vec![0.0, -rate], TREE_SPOT);
        let trees = [4, 200, 400].map(|steps| spot_tree(&payments, &schedule, None, steps));
        let discount = |t: f64| (-rate * t).exp();
        let escrow = TREE_SPOT - 8.0 * discount(0.8) - 12.0 * discount(0.9);
        let forward = escrow / discount(1.0);

        // At low volatility the deep call captures both dividends and the put
        // exercises after the last drop. Escrow uses the original payment dates.
        let expected_call = TREE_SPOT - 60.0 * discount(0.8);
        let expected_put = 130.0 * discount(0.9) - escrow;
        let [(call, put), fine, finer] = trees.each_ref().map(|tree| {
            let call = tree.price(OptionKind::Call, 60.0, 0.01).american;
            let put = tree.price(OptionKind::Put, 130.0, 0.01).american;
            (call, put)
        });
        for (call, put) in [fine, finer] {
            assert_abs_diff_eq!(call, expected_call, epsilon = 1e-8);
            assert_abs_diff_eq!(put, expected_put, epsilon = 1e-8);
        }

        // Allow errors in either direction up to the simple interest on the
        // strike between the start of the last quarter and the exercise date.
        let budget = |strike: f64, time: f64| strike * rate * (time - 0.75);
        assert_abs_diff_eq!(call, expected_call, epsilon = budget(60.0, 0.8));
        assert_abs_diff_eq!(put, expected_put, epsilon = budget(130.0, 0.9));

        // Both deep puts exercise just after the last drop. Their spread gives
        // the exercise discount even if the tree moves that date. At expiry the
        // supplied forward alone would reproduce the correct escrow.
        let higher_put = trees[0].price(OptionKind::Put, 150.0, 0.01).american;
        let exercise_discount = (higher_put - put) / (150.0 - 130.0);
        assert!(
            exercise_discount - discount(1.0) > 1e-8,
            "{exercise_discount}"
        );
        let implied_escrow = 130.0 * exercise_discount - put;
        assert_abs_diff_eq!(implied_escrow, escrow, epsilon = 1e-8);

        for strike in [90.0, 110.0] {
            let [coarse, fine, finer] = trees.each_ref().map(|tree| {
                let price = |kind| {
                    let p = tree.price(kind, strike, 0.3);
                    let european = black_price(kind, forward, strike, 1.0, 0.3, discount(1.0));
                    assert!(p.american + 1e-10 >= european);
                    assert!(p.american >= kind.intrinsic(TREE_SPOT, strike));
                    (p.american, p.american - p.premium().value())
                };
                let (call, european_call) = price(OptionKind::Call);
                let (put, european_put) = price(OptionKind::Put);
                let parity = escrow - strike * discount(1.0);
                assert_abs_diff_eq!(european_call - european_put, parity, epsilon = 1e-10);
                [call, put]
            });
            let tolerance = budget(strike, 0.9);
            assert!(
                abs_diff_eq!(coarse, fine, epsilon = tolerance),
                "K={strike}: coarse={coarse:?}, fine={fine:?}"
            );
            assert!(
                abs_diff_eq!(fine, finer, epsilon = 0.02),
                "K={strike}: fine={fine:?}, finer={finer:?}"
            );
        }
    }

    #[test]
    fn distinct_off_grid_dates_remain_separate_around_a_node() {
        let day = 1.0 / 365.0;
        let schedule = TreeSchedule::zero_yield_for_test(&[0.0, 1.0], vec![0.0, -0.05], TREE_SPOT);
        let tree = |payments: &[(f64, f64)]| spot_tree(payments, &schedule, None, 100);
        let split = tree(&[(0.25 - day, 4.0), (0.25 + day, 4.0)]);
        let combined = tree(&[(0.25, 8.0)]);
        // Splitting the payment advances call exercise and delays put exercise
        // by one day. Bound the lost interest by discounting to maturity and today.
        for (kind, strike) in [(OptionKind::Call, 60.0), (OptionKind::Put, 130.0)] {
            let price = |tree: &ExerciseTree| tree.price(kind, strike, 0.01).american;
            let loss = price(&combined) - price(&split);
            let interest = strike * 0.05 * day;
            assert!((interest * (-0.05_f64).exp()..interest).contains(&loss));
        }
    }

    #[test]
    fn ordinary_off_grid_exercise_uses_partial_step_carry() {
        let tree = dividend_tree(&[(0.4, 20.0)], 0.1, None);
        let call = tree.price(OptionKind::Call, 60.0, 0.01).american;
        let put = tree.price(OptionKind::Put, 130.0, 0.01).american;
        let discount = (-0.04_f64).exp();
        assert_abs_diff_eq!(call, 100.0 - 60.0 * discount, epsilon = 1e-8);
        assert_abs_diff_eq!(put, 150.0 * discount - 100.0, epsilon = 1e-8);

        let plain = dividend_tree(&[], 0.1, None);
        assert!(plain.price(OptionKind::Call, 100.0, 0.2).premium().value() < 1e-10);
    }

    #[test]
    fn tree_discounts_stay_finite_and_nonincreasing_on_flat_and_falling_spans() {
        let high = f64::MAX.ln();
        let lower = f64::from_bits(high.to_bits() - 1);
        let tree = TreeSchedule::zero_yield_for_test(
            &[0., 1., 101., 1101.],
            vec![0., high, high, lower],
            1.,
        );
        let peak = tree.discount(1.);
        assert!(peak.is_finite());
        for time in 2..=101 {
            assert_eq!(tree.discount(f64::from(time)), peak);
        }
        for time in 101..1101 {
            let start = tree.discount(f64::from(time));
            let end = tree.discount(f64::from(time + 1));
            assert!(end > 0. && end / start <= 1.);
        }
        assert_eq!(tree.discount(1101.), lower.exp());
    }
}
