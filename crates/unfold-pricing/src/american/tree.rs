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

//! Prepare one expiry and correct the rolled-back prices with a European control.

use unfold_math::log_ratio;

use crate::OptionKind;
use crate::american::grid::Carry;
use crate::american::grid::CashDividend;
use crate::american::grid::DriftModel;
use crate::american::grid::Grid;
use crate::american::grid::Resolution;
use crate::american::grid::VarianceClock;
use crate::american::grid::finite_max;
use crate::american::grid::payoff;
use crate::american::lattice::MAX_VOL;
use crate::american::lattice::MIN_VOL;
use crate::american::lattice::rollback;
use crate::black::black_price;

/// Strike-independent data for one expiry and one choice of tree size.
pub struct ExerciseTree {
    pub(super) floor: ExerciseFloor,
    pub(super) forward: f64,
    pub(super) maturity: f64,
    pub(super) discount: f64,
    // Time accumulated on the target expiry's variance clock at each earlier futures expiry.
    earlier_variance_times: Vec<f64>,
    pub(super) grid: Option<Grid>,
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
            min_steps: steps,
        }
        .prepare()
    }

    /// Include earlier listed exercise dates in addition to immediate exercise.
    pub fn with_floor(self, floor: ExerciseFloor) -> Self {
        Self { floor, ..self }
    }

    pub fn forward(&self) -> f64 {
        self.forward
    }

    pub fn maturity(&self) -> f64 {
        self.maturity
    }

    pub fn discount(&self) -> f64 {
        self.discount
    }

    pub fn exercise_floor(&self, kind: OptionKind, strike: f64) -> f64 {
        self.floor.value(kind, strike)
    }

    pub fn price(&self, kind: OptionKind, strike: f64, sigma: f64) -> TreePrices {
        let european = black_price(
            kind,
            self.forward,
            strike,
            self.maturity,
            sigma,
            self.discount,
        );
        let intrinsic = payoff(kind, self.floor.underlying, strike);
        let american = self.grid.as_ref().map_or_else(
            || finite_max(european, intrinsic),
            |grid| {
                let root = rollback(grid, kind, strike, sigma.clamp(MIN_VOL, MAX_VOL));
                TreePrices::new(root.american, root.european).corrected(european, intrinsic, strike)
            },
        );
        let american = self
            .earlier_exercises(kind, strike, sigma)
            .fold(american, |value, (_, exercise)| finite_max(value, exercise));
        let american = finite_max(american, self.exercise_floor(kind, strike));
        TreePrices::new(american, european)
    }

    pub fn exercise_premium(&self, kind: OptionKind, strike: f64, sigma: f64) -> f64 {
        self.price(kind, strike, sigma).premium()
    }

    // Stopping on one listed date is admissible even when grid spacing or a
    // step discount bound hides the peak. Use the same variance clock as the tree.
    pub(super) fn earlier_exercises(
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
    /// Minimum number of steps before refinement. For maturities over one year,
    /// spot trees use at least `(75.0 * maturity).round().min(150.0)` steps.
    /// Futures trees use `min_steps` directly. Values below two skip the lattice.
    pub min_steps: usize,
}

impl TreeInputs<'_> {
    pub fn prepare(self) -> ExerciseTree {
        self.build(Resolution::Uniform)
    }

    pub fn prepare_refined(self) -> ExerciseTree {
        self.build(Resolution::Refined)
    }

    fn build(self, requested: Resolution) -> ExerciseTree {
        let mut carry = Carry {
            underlying: self.underlying,
            forward: self.forward,
            maturity: self.maturity,
            rate: self.rate,
            yield_rate: self.yield_rate,
            dividends: self.dividends,
            drift: self.drift,
        };
        let t = self.maturity;
        let discount = if t <= 1e-10 {
            (-self.rate * t).exp()
        } else {
            carry.discount(t)
        };
        let (escrowed_spot, pv) = carry.apply_dividends();
        let clock = VarianceClock::usable(self.variance_clock);
        let earlier_variance_times = carry.earlier_variance_times(clock);
        ExerciseTree {
            earlier_variance_times,
            floor: ExerciseFloor::immediate(self.underlying),
            forward: carry.forward,
            maturity: t,
            discount,
            grid: (self.min_steps >= 2 && t > 1e-10)
                .then(|| carry.build_grid(escrowed_spot, pv, self.min_steps, requested, clock)),
        }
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

    pub(super) fn maximum(&self, kind: OptionKind, strike: f64) -> (f64, Option<usize>) {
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

pub struct TreePrices {
    american: f64,
    european: f64,
}

impl TreePrices {
    pub fn american(&self) -> f64 {
        self.american
    }

    pub fn premium(&self) -> f64 {
        finite_max(self.american - self.european, 0.0)
    }

    fn new(american: f64, european: f64) -> Self {
        Self { american, european }
    }

    /// Correct the lattice's European pricing error. Taper the correction
    /// as immediate exercise becomes optimal.
    fn corrected(&self, black: f64, intrinsic: f64, strike: f64) -> f64 {
        let weight = match Taper::new(strike, self.american, self.european, intrinsic) {
            Taper::Weighted { excess, sum } => excess / sum,
            Taper::Full => 1.0,
            Taper::Invalid => return f64::NAN,
        };
        let corrected = self.american + weight * (black - self.european);
        finite_max(corrected, finite_max(intrinsic, black))
    }
}

pub(super) enum Taper {
    Weighted { excess: f64, sum: f64 },
    Full,
    Invalid,
}

impl Taper {
    pub(super) fn new(strike: f64, american: f64, european: f64, intrinsic: f64) -> Self {
        // Scale the denominator's roundoff threshold with the contract,
        // including the strike for small payoffs.
        const TAPER_TOL: f64 = 1e-14;
        let excess = finite_max(american - intrinsic, 0.0);
        let sum = excess + finite_max(american - european, 0.0);
        if !sum.is_finite() || !strike.is_finite() {
            Self::Invalid
        } else if sum > TAPER_TOL * strike.max(american).max(intrinsic) {
            Self::Weighted { excess, sum }
        } else {
            Self::Full
        }
    }
}

#[cfg(test)]
mod tests;
