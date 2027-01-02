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

use unfold_math::norm_cdf;

use crate::OptionKind;
use crate::black::MIN_VARIANCE;
use crate::black::delta_and_density;
use crate::black::normalized_price;

pub struct TreePrices {
    american: f64,
    european: f64,
}

impl TreePrices {
    const INVALID: Self = Self {
        american: f64::NAN,
        european: f64::NAN,
    };

    pub fn american(&self) -> f64 {
        self.american
    }

    pub fn premium(&self) -> f64 {
        finite_max(self.american - self.european, 0.0)
    }

    pub(super) fn new(american: f64, european: f64) -> Self {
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Resolution {
    Uniform,
    Refined,
}

impl Resolution {
    pub(super) fn resolve(self, steps: usize) -> Self {
        // The front patch must fit the effective grid budget.
        match self {
            Self::Refined if steps < FINE => Self::Uniform,
            _ => self,
        }
    }
}

pub(super) struct Lattice {
    pub(super) resolution: Resolution,
    pub(super) escrowed_spot: f64,
    pub(super) escrow_pv: f64,
    pub(super) variance_dt: f64,
    pub(super) min_log_jump: f64,
    pub(super) steps: Vec<Step>,
    pub(super) end_time: f64,
    pub(super) last_dt: f64,
    pub(super) last_rate: f64,
    pub(super) last_yield: f64,
    pub(super) last_knots: Vec<TerminalKnot>,
}

impl Lattice {
    pub(super) fn price(
        &self,
        kind: OptionKind,
        strike: f64,
        sigma: f64,
        european: f64,
        intrinsic: f64,
    ) -> f64 {
        self.rollback(kind, strike, sigma.clamp(MIN_VOL, MAX_VOL))
            .corrected(european, intrinsic, strike)
    }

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
        // Both signs of zero have the same payoff. Dividing by -0.0
        // would send a negative infinity into the logarithm.
        if strike == 0.0 {
            return match kind {
                OptionKind::Call => spot * yield_discount,
                OptionKind::Put => 0.0,
            };
        }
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

    fn rollback(&self, kind: OptionKind, strike: f64, sigma: f64) -> TreePrices {
        if self.resolution == Resolution::Refined {
            return self.refined(kind, strike, sigma);
        }
        let log_up = finite_max(sigma * self.variance_dt.sqrt(), self.min_log_jump);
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
            if !spot.is_finite() {
                return TreePrices::INVALID;
            }
            let continuation = self.last_continuation(kind, strike, spot, last_vol);
            let exercise = payoff(kind, spot + cash, strike);
            spots[j] = spot;
            european[j] = continuation;
            american[j] = finite_max(
                self.with_terminal_exercise(kind, strike, spot, sigma, continuation),
                exercise,
            );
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
                let exercise = payoff(kind, spot + cash, strike);
                american[j] = finite_max(value, exercise);
            }
            for event in &step.events {
                let cash = event.exercise_cash(kind);
                for j in 0..=i {
                    let at_event = spots[j] * event.growth + cash;
                    let exercise = event.discount * payoff(kind, at_event, strike);
                    american[j] = finite_max(american[j], exercise);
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
        let jump = finite_max(sigma * self.variance_dt.sqrt(), self.min_log_jump);
        let mut up = jump.exp();
        let mut down = 1.0 / up;
        let last = self.steps.len() - 1;
        let join = FINE;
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
            if !spots[j].is_finite() {
                return TreePrices::INVALID;
            }
            european[j] = self.last_continuation(kind, strike, spots[j], last_vol);
            american[j] = self.with_terminal_exercise(kind, strike, spots[j], sigma, european[j]);
            gaps[j] = payoff(kind, spots[j] + cash, strike) - american[j];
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
                        let mut floor = finite_max(european[j], payoff(kind, *s + cash, strike));
                        for event in &join_step.events {
                            let at_event = *s * event.growth + event.exercise_cash(kind);
                            floor =
                                finite_max(floor, event.discount * payoff(kind, at_event, strike));
                        }
                        american[j] = finite_max(american[j], floor);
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
                gaps[j] = payoff(kind, spots[j] + cash, strike) - american[j];
            }
            exercise(&mut american[..width], &gaps[..width]);
            for event in &step.events {
                let cash = event.exercise_cash(kind);
                for j in 0..width {
                    let at_event = spots[j] * event.growth + cash;
                    gaps[j] = event.discount * payoff(kind, at_event, strike) - american[j];
                }
                exercise(&mut american[..width], &gaps[..width]);
            }
        }
        TreePrices {
            american: american[0],
            european: european[0],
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
            finite_max(value, knot.value(kind, strike, spot, s))
        })
    }
}

/// Discount and expected growth over a single calendar interval.
pub(super) struct Step {
    pub(super) time: f64,
    pub(super) dt: f64,
    pub(super) discount: f64,
    pub(super) growth: f64,
    /// Cash still escrowed immediately after this node.
    pub(super) remaining_pv: f64,
    /// Cash paid at this node, available only before the drop.
    pub(super) node_dividend: f64,
    pub(super) events: Vec<ExerciseEvent>,
}

impl Step {
    fn exercise_cash(&self, kind: OptionKind) -> f64 {
        match kind {
            OptionKind::Call => self.remaining_pv + self.node_dividend,
            OptionKind::Put => self.remaining_pv,
        }
    }
}

/// Exercise at an off-grid date (ex-dividend or carry knot) between nodes.
/// Discount and growth run only from the preceding node to the event.
pub(super) struct ExerciseEvent {
    pub(super) time: f64,
    pub(super) discount: f64,
    pub(super) growth: f64,
    pub(super) pv_before: f64,
    pub(super) pv_after: f64,
}

impl ExerciseEvent {
    fn exercise_cash(&self, kind: OptionKind) -> f64 {
        match kind {
            OptionKind::Call => self.pv_before,
            OptionKind::Put => self.pv_after,
        }
    }
}

/// An earlier futures expiry inside the analytic final interval.
pub(super) struct TerminalKnot {
    pub(super) time: f64,
    pub(super) discount: f64,
    pub(super) var_fraction: f64,
}

impl TerminalKnot {
    pub(super) fn value(&self, kind: OptionKind, strike: f64, spot: f64, s: f64) -> f64 {
        let payoff = if s * s <= MIN_VARIANCE {
            payoff(kind, spot, strike)
        } else {
            spot * normalized_price(kind, strike / spot, s * s)
        };
        self.discount * payoff
    }

    /// Discounted sensitivities to the forward and standard deviation.
    pub(super) fn slopes(&self, kind: OptionKind, strike: f64, spot: f64, s: f64) -> (f64, f64) {
        if s * s <= MIN_VARIANCE {
            let sign = kind.sign();
            let signed = sign * (spot - strike);
            let delta = if !signed.is_finite() {
                f64::NAN
            } else if signed > 0.0 {
                sign
            } else {
                0.0
            };
            return (self.discount * delta, 0.0);
        }
        let (delta, density) = delta_and_density(kind, strike / spot, s);
        (self.discount * delta, spot * self.discount * density)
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

// A nonfinite alternative invalidates the decision, even when it would lose.
// f64::max alone would silently select the other operand for a NaN.
pub(super) fn finite_max(a: f64, b: f64) -> f64 {
    if a.is_finite() && b.is_finite() {
        a.max(b)
    } else {
        f64::NAN
    }
}

pub(super) fn payoff(kind: OptionKind, underlying: f64, strike: f64) -> f64 {
    let signed = match kind {
        OptionKind::Call => underlying - strike,
        OptionKind::Put => strike - underlying,
    };
    finite_max(signed, 0.0)
}

// Four quarter-steps have the variance of one coarse step with half
// its log jump. Keep the analytic final interval on the coarse mesh.
pub(super) const FRONT: usize = 8;
pub(super) const FINE: usize = 4 * FRONT;
pub(super) const MIN_VOL: f64 = 1e-3;
pub(super) const MAX_VOL: f64 = 5.0;
pub(super) const MIN_PROB: f64 = 1e-6;

// Average max(g,0) for a linear exercise gap g with a symmetric
// triangular kernel. Half the harmonic mean of opposing gaps gives
// the half-cell change for a centred crossing and limits steep slopes.
// Without a bracket (including at the root) keep the exact decision.
fn exercise(values: &mut [f64], gaps: &[f64]) {
    for j in 0..values.len() {
        let g = gaps[j];
        values[j] += finite_max(g, 0.0);
        if j == 0 || j + 1 == values.len() {
            continue;
        }
        let left = gaps[j - 1];
        let right = gaps[j + 1];
        let crosses = (left > 0.0 && right < 0.0) || (left < 0.0 && right > 0.0);
        if !crosses || !left.is_finite() || !right.is_finite() {
            continue;
        }
        let a = left.abs();
        let b = right.abs();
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
            fine[2 * j + 1] = if raw.is_finite() && hi.is_finite() {
                raw.max(l.min(h)).min(hi)
            } else {
                f64::NAN
            };
        }
    }

    v[..=FINE].copy_from_slice(&fine);
}

#[cfg(test)]
mod tests;
