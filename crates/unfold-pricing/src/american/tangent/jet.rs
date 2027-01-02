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

//! First-order arithmetic on values and their exercise gradients.

use std::ops::Add;
use std::ops::Div;
use std::ops::Mul;
use std::ops::Sub;

use unfold_math::clamp_to;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ExerciseGradient {
    pub spot: f64,
    pub forward: f64,
    pub discount: f64,
    /// Present value of the published payment in this expiry window.
    pub payment_pv: f64,
    pub volatility: f64,
}

impl ExerciseGradient {
    fn map(self, f: impl Fn(f64) -> f64) -> Self {
        self.zip(self, |x, _| f(x))
    }

    fn zip(self, rhs: Self, f: impl Fn(f64, f64) -> f64) -> Self {
        Self {
            spot: f(self.spot, rhs.spot),
            forward: f(self.forward, rhs.forward),
            discount: f(self.discount, rhs.discount),
            payment_pv: f(self.payment_pv, rhs.payment_pv),
            volatility: f(self.volatility, rhs.volatility),
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Jet {
    pub(super) value: f64,
    pub(super) grad: ExerciseGradient,
}

impl Jet {
    pub(super) fn invalid() -> Self {
        Self::new(f64::NAN, ExerciseGradient::default().map(|_| f64::NAN))
    }

    pub(super) fn constant(value: f64) -> Self {
        Self::new(value, ExerciseGradient::default())
    }

    pub(super) fn spot(value: f64) -> Self {
        let mut jet = Self::constant(value);
        jet.grad.spot = 1.0;
        jet
    }

    pub(super) fn forward(value: f64) -> Self {
        let mut jet = Self::constant(value);
        jet.grad.forward = 1.0;
        jet
    }

    // Keep the other derivatives zero even if the discount slope overflows.
    pub(super) fn with_discount(value: f64, slope: f64) -> Self {
        let mut jet = Self::constant(value);
        jet.grad.discount = slope;
        jet
    }

    pub(super) fn payment_pv(value: f64) -> Self {
        let mut jet = Self::constant(value);
        jet.grad.payment_pv = 1.0;
        jet
    }

    pub(super) fn volatility(value: f64) -> Self {
        let mut jet = Self::constant(value);
        jet.grad.volatility = 1.0;
        jet
    }

    pub(super) fn map(self, value: f64, slope: f64) -> Self {
        Self::new(value, self.grad.map(|x| x * slope))
    }

    pub(super) fn scale(self, factor: f64) -> Self {
        self.map(self.value * factor, factor)
    }

    pub(super) fn exp(self) -> Self {
        let value = self.value.exp();
        self.map(value, value)
    }

    pub(super) fn powf(self, exponent: f64) -> Self {
        let value = self.value.powf(exponent);
        self.map(value, exponent * value / self.value)
    }

    pub(super) fn abs_ln(self) -> Self {
        let log = self.value.ln();
        self.map(log.abs(), log.signum() / self.value)
    }

    pub(super) fn max(self, rhs: Self) -> Self {
        if !self.value.is_finite() || !rhs.value.is_finite() {
            Self::invalid()
        } else if rhs.value > self.value {
            rhs
        } else {
            self
        }
    }

    pub(super) fn clamp(self, low: f64, high: f64) -> Self {
        if (low..=high).contains(&self.value) {
            self
        } else {
            Self::constant(clamp_to(self.value, low, high))
        }
    }

    // Match the scalar price exactly, but keep the continuation gradient
    // on roundoff ties. Include the strike to scale near-zero payoffs.
    pub(super) fn try_exercise(&mut self, exercise: Self, strike: f64) -> bool {
        const EXERCISE_TIE_TOL: f64 = 1e-12;
        // Neither an exercise floor nor the Black fallback can repair a failed tree.
        if !self.value.is_finite() || !exercise.value.is_finite() {
            *self = Self::invalid();
            return false;
        }
        let scale = strike.max(self.value).max(exercise.value);
        let exercised = exercise.value > self.value + EXERCISE_TIE_TOL * scale;
        self.value = self.value.max(exercise.value);
        if exercised {
            self.grad = exercise.grad;
        }
        exercised
    }

    pub(super) fn payoff(self, sign: f64, strike: f64) -> Self {
        Self::default().max(self.map(sign * (self.value - strike), sign))
    }

    fn new(value: f64, grad: ExerciseGradient) -> Self {
        Self { value, grad }
    }
}

impl Add for Jet {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        let grad = self.grad.zip(rhs.grad, |x, y| x + y);
        Self::new(self.value + rhs.value, grad)
    }
}

impl Sub for Jet {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        let grad = self.grad.zip(rhs.grad, |x, y| x - y);
        Self::new(self.value - rhs.value, grad)
    }
}

#[expect(clippy::suspicious_arithmetic_impl, reason = "Product rule")]
impl Mul for Jet {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        let grad = self
            .grad
            .zip(rhs.grad, |x, y| self.value * y + rhs.value * x);
        Self::new(self.value * rhs.value, grad)
    }
}

#[expect(clippy::suspicious_arithmetic_impl, reason = "Quotient rule")]
impl Div for Jet {
    type Output = Self;

    fn div(self, rhs: Self) -> Self {
        let value = self.value / rhs.value;
        let grad = self.grad.zip(rhs.grad, |x, y| (x - value * y) / rhs.value);
        Self { value, grad }
    }
}
