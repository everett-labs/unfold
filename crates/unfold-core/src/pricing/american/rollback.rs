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

//! Broadie–Detemple binomial Black–Scholes rollback. The final interval is
//! analytic. Earlier intervals compare continuation with available exercise.

use crate::ir::contract::OptionKind;
use crate::pricing::american::ExerciseFloor;
use crate::pricing::american::ExercisePremium;
use crate::pricing::american::ExerciseTree;
use crate::pricing::american::grid::ExerciseEvent;
use crate::pricing::american::grid::FINE;
use crate::pricing::american::grid::Lattice;
use crate::pricing::american::grid::Step;
use crate::pricing::american::grid::TerminalKnot;
use crate::pricing::black::MIN_VARIANCE;
use crate::pricing::black::black_price;
use crate::support::numerics::norm_cdf;

pub(super) const MIN_VOL: f64 = 1e-3;
pub(super) const MAX_VOL: f64 = 5.0;
pub(super) const MIN_PROB: f64 = 1e-6;

// The taper denominator adds two price differences. Scale its roundoff
// threshold with the contract, including the strike for small payoffs.
pub(super) fn taper_threshold(strike: f64, american: f64, intrinsic: f64) -> f64 {
    const TAPER_TOL: f64 = 1e-14;
    TAPER_TOL * strike.max(american).max(intrinsic)
}

pub(crate) struct TreePrices {
    pub(crate) american: f64,
    european: f64,
}

impl TreePrices {
    pub(crate) fn premium(&self) -> ExercisePremium {
        ExercisePremium((self.american - self.european).max(0.0))
    }

    /// Correct the lattice's European pricing error. Taper the correction
    /// as immediate exercise becomes optimal.
    fn corrected(&self, black: f64, intrinsic: f64, strike: f64) -> f64 {
        let continuation_excess = (self.american - intrinsic).max(0.0);
        let sum = continuation_excess + self.premium().value();
        let weight = if sum > taper_threshold(strike, self.american, intrinsic) {
            continuation_excess / sum
        } else {
            1.0
        };
        let corrected = self.american + weight * (black - self.european);
        corrected.max(intrinsic.max(black))
    }
}

impl ExerciseTree {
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

    pub(crate) fn price(&self, kind: OptionKind, strike: f64, sigma: f64) -> TreePrices {
        let european = black_price(
            kind,
            self.forward,
            strike,
            self.maturity,
            sigma,
            self.discount,
        );
        let intrinsic = kind.intrinsic(self.floor.underlying, strike);
        let american = match &self.lattice {
            Some(lattice) => lattice
                .rollback(kind, strike, sigma.clamp(MIN_VOL, MAX_VOL))
                .corrected(european, intrinsic, strike),
            None => european.max(intrinsic),
        };
        let american = self
            .earlier_exercises(kind, strike, sigma)
            .fold(american, |value, (_, exercise)| value.max(exercise))
            .max(self.floor.value(kind, strike));
        TreePrices { american, european }
    }
}

impl ExerciseFloor {
    // A variance-spaced tree can skip an earlier maturity where carry
    // changes direction. Exercising only on that date is admissible.
    // Convexity bounds its discounted payoff from below even without
    // knowing the distribution at that date.
    pub(crate) fn value(&self, kind: OptionKind, strike: f64) -> f64 {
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

impl Step {
    fn exercise_cash(&self, kind: OptionKind) -> f64 {
        match kind {
            OptionKind::Call => self.remaining_pv + self.node_dividend,
            OptionKind::Put => self.remaining_pv,
        }
    }
}

impl ExerciseEvent {
    fn exercise_cash(&self, kind: OptionKind) -> f64 {
        match kind {
            OptionKind::Call => self.pv_before,
            OptionKind::Put => self.pv_after,
        }
    }
}

impl TerminalKnot {
    pub(super) fn value(&self, kind: OptionKind, strike: f64, spot: f64, s: f64) -> f64 {
        let payoff = if s * s <= MIN_VARIANCE {
            kind.intrinsic(spot, strike)
        } else {
            black_price(kind, spot, strike, 1.0, s, 1.0)
        };
        self.discount * payoff
    }
}

impl Lattice {
    /// Black–Scholes over the last calendar interval, with volatility
    /// rescaled to spend exactly one step's variance.
    #[inline]
    pub(super) fn last_continuation(
        &self,
        kind: OptionKind,
        strike: f64,
        spot: f64,
        sigma: f64,
    ) -> f64 {
        let dt = self.last_dt;
        let r = self.last_rate;
        let q = self.last_yield;
        let discount = (-r * dt).exp();
        let yield_discount = (-q * dt).exp();
        let s = sigma * dt.sqrt();
        let d1 = ((spot / strike).ln() + (r - q) * dt) / s + 0.5 * s;
        let d2 = d1 - s;
        match kind {
            OptionKind::Call => {
                spot * yield_discount * norm_cdf(d1) - strike * discount * norm_cdf(d2)
            }
            OptionKind::Put => {
                strike * discount * norm_cdf(-d2) - spot * yield_discount * norm_cdf(-d1)
            }
        }
    }

    // Exercising at a listed expiry is available only to the American leg.
    fn with_terminal_exercise(
        &self,
        kind: OptionKind,
        strike: f64,
        spot: f64,
        sigma: f64,
        continuation: f64,
    ) -> f64 {
        self.last_knots.iter().fold(continuation, |value, knot| {
            let s = sigma * (knot.var_fraction * self.variance_dt).sqrt();
            value.max(knot.value(kind, strike, spot, s))
        })
    }

    fn rollback(&self, kind: OptionKind, strike: f64, sigma: f64) -> TreePrices {
        if self.fine_steps > 0 {
            return self.refined(kind, strike, sigma);
        }
        let log_up = (sigma * self.variance_dt.sqrt()).max(self.min_log_jump);
        let up = log_up.exp();
        let down = 1.0 / up;
        let n = self.steps.len();
        let last = n - 1;
        let last_vol = sigma * (self.variance_dt / self.last_dt).sqrt();
        let mut spots = vec![0.0; n];
        let mut european = vec![0.0; n];
        let mut american = vec![0.0; n];

        // At N−1 there are N nodes. j counts upward moves, so the spot
        // excluding escrow is S*₀ uʲ d^(N−1−j) with d = 1/u.
        let cash = self.steps[last].exercise_cash(kind);
        for j in 0..n {
            let spot = self.escrowed_spot * ((2.0 * j as f64 - last as f64) * log_up).exp();
            let continuation = self.last_continuation(kind, strike, spot, last_vol);
            let exercise = kind.intrinsic(spot + cash, strike);
            spots[j] = spot;
            european[j] = continuation;
            american[j] = self
                .with_terminal_exercise(kind, strike, spot, sigma, continuation)
                .max(exercise);
        }

        // Visit nodes from low to high so both children are still available
        // when their parent overwrites the lower child.
        for (i, step) in self.steps[..last].iter().enumerate().rev() {
            let p = ((step.growth - down) / (up - down)).clamp(MIN_PROB, 1.0 - MIN_PROB);
            let discounted_up = step.discount * p;
            let discounted_down = step.discount * (1.0 - p);
            let cash = step.exercise_cash(kind);
            // Split the regular rollback from the sparse ex-date sweep.
            // With no inner event iterator the sibling updates vectorize.
            for j in 0..=i {
                let spot = spots[j + 1] * down;
                spots[j] = spot;
                european[j] = discounted_up * european[j + 1] + discounted_down * european[j];
                let value = discounted_up * american[j + 1] + discounted_down * american[j];
                let exercise = kind.intrinsic(spot + cash, strike);
                american[j] = if exercise > value { exercise } else { value };
            }
            for event in &step.events {
                let cash = event.exercise_cash(kind);
                for j in 0..=i {
                    let at_event = spots[j] * event.growth + cash;
                    let exercise = event.discount * kind.intrinsic(at_event, strike);
                    if exercise > american[j] {
                        american[j] = exercise;
                    }
                }
            }
        }
        TreePrices {
            american: american[0],
            european: european[0],
        }
    }

    // Resolve the first exercise decisions on a finer grid. At the
    // join 4J fine moves span 2J coarse moves, plus two cubic guards.
    fn refined(&self, kind: OptionKind, strike: f64, sigma: f64) -> TreePrices {
        let jump = (sigma * self.variance_dt.sqrt()).max(self.min_log_jump);
        let mut up = jump.exp();
        let mut down = 1.0 / up;
        let last = self.steps.len() - 1;
        let join = self.fine_steps;
        let mut width = last - join + join / 2 + 3;
        let mut spots = vec![0.0; width];
        let mut european = vec![0.0; width];
        let mut american = vec![0.0; width];
        let mut gaps = vec![0.0; width];
        let cash = self.steps[last].exercise_cash(kind);
        let last_vol = sigma * (self.variance_dt / self.last_dt).sqrt();
        for j in 0..width {
            let moves = 2.0 * j as f64 - (width - 1) as f64;
            spots[j] = self.escrowed_spot * (moves * jump).exp();
            european[j] = self.last_continuation(kind, strike, spots[j], last_vol);
            american[j] = self.with_terminal_exercise(kind, strike, spots[j], sigma, european[j]);
            gaps[j] = kind.intrinsic(spots[j] + cash, strike) - american[j];
        }
        exercise(&mut american, &gaps);
        for (i, step) in self.steps[..last].iter().enumerate().rev() {
            if i + 1 == join {
                debug_assert_eq!(width, join / 2 + 3);
                refine(&mut american, up);
                refine(&mut european, up);
                width = join + 1;
                up = (0.5 * jump).exp();
                down = 1.0 / up;
                let join_step = &self.steps[join];
                let cash = join_step.exercise_cash(kind);
                for (j, s) in spots[..width].iter_mut().enumerate() {
                    *s = self.escrowed_spot * ((j as f64 - join as f64 / 2.0) * jump).exp();
                    // The cubic stencil has negative outer weights. Restore
                    // all admissible alternatives at inserted midpoints, including
                    // any off-grid events attached to the join interval.
                    if j % 2 == 1 {
                        let mut floor = european[j].max(kind.intrinsic(*s + cash, strike));
                        for event in &join_step.events {
                            let at_event = *s * event.growth + event.exercise_cash(kind);
                            floor = floor.max(event.discount * kind.intrinsic(at_event, strike));
                        }
                        american[j] = american[j].max(floor);
                    }
                }
            }
            width -= 1;
            let p = ((step.growth - down) / (up - down)).clamp(MIN_PROB, 1.0 - MIN_PROB);
            let du = step.discount * p;
            let dd = step.discount * (1.0 - p);
            let cash = step.exercise_cash(kind);
            for j in 0..width {
                spots[j] = spots[j + 1] * down;
                european[j] = du * european[j + 1] + dd * european[j];
                american[j] = du * american[j + 1] + dd * american[j];
                gaps[j] = kind.intrinsic(spots[j] + cash, strike) - american[j];
            }
            exercise(&mut american[..width], &gaps[..width]);
            for event in &step.events {
                let cash = event.exercise_cash(kind);
                for j in 0..width {
                    let at_event = spots[j] * event.growth + cash;
                    gaps[j] = event.discount * kind.intrinsic(at_event, strike) - american[j];
                }
                exercise(&mut american[..width], &gaps[..width]);
            }
        }
        TreePrices {
            american: american[0],
            european: european[0],
        }
    }
}

// Average max(g,0) for a linear exercise gap g with a symmetric
// triangular kernel. Half the harmonic mean of opposing gaps gives
// the half-cell change for a centred crossing and limits steep slopes.
// Without a bracket (including at the root) keep the exact decision.
fn exercise(values: &mut [f64], gaps: &[f64]) {
    for j in 0..values.len() {
        let g = gaps[j];
        values[j] += g.max(0.0);
        if j == 0 || j + 1 == values.len() || gaps[j - 1] * gaps[j + 1] >= 0.0 {
            continue;
        }
        let a = gaps[j - 1].abs();
        let b = gaps[j + 1].abs();
        let width = a.min(b) / (1.0 + a.min(b) / a.max(b));
        let overlap = width - g.abs();
        if overlap > 0.0 {
            values[j] += overlap * (overlap / width).powi(2) / 6.0;
        }
    }
}

// The fine nodes at the join are spaced by r in spot, the coarse nodes by
// r². Cubic Lagrange interpolation in spot reproduces affine payoffs. Limit
// the midpoint by monotonicity and the convex secant, using a guard on each
// end so even the outermost intervals have a full stencil.
fn refine(v: &mut [f64], r: f64) {
    let r2 = r * r;
    let d = (r + 1.0).powi(3) * (r2 + 1.0);
    let w = (r2 + r + 1.0).powi(2) / d;
    let z = 1.0 / (d * (r2 - r + 1.0));
    let mut fine = [0.0; FINE + 1];
    for j in 0..=FINE / 2 {
        fine[2 * j] = v[j + 1];
        if j < FINE / 2 {
            let l = v[j + 1];
            let h = v[j + 2];
            let raw = w * (r2 * l + h / r) - z * (r.powi(8) * v[j] + v[j + 3] / r);
            let hi = (r * l + h) / (r + 1.0);
            fine[2 * j + 1] = raw.max(l.min(h)).min(hi);
        }
    }

    v[..=FINE].copy_from_slice(&fine);
}

#[cfg(test)]
mod tests;
