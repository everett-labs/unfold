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

//! Futures premium derivatives on a fixed calendar grid. Exercise ties follow continuation.

use std::ops;

use super::rollback::*;
use super::*;
use crate::black;
use crate::chain::OptionKind;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct ExerciseGradient {
    pub forward: f64,
    pub discount: f64,
    pub volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TangentPrice {
    pub price: f64,
    /// Derivative of the premium, or of the binding exercise floor.
    pub gradient: ExerciseGradient,
    pub floor_active: bool,
}

impl ExerciseGradient {
    fn map(self, f: impl Fn(f64) -> f64) -> Self {
        self.zip(self, |x, _| f(x))
    }

    fn zip(self, rhs: Self, f: impl Fn(f64, f64) -> f64) -> Self {
        Self {
            forward: f(self.forward, rhs.forward),
            discount: f(self.discount, rhs.discount),
            volatility: f(self.volatility, rhs.volatility),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Jet {
    value: f64,
    grad: ExerciseGradient,
}

impl Jet {
    fn new(value: f64, grad: ExerciseGradient) -> Self {
        Self { value, grad }
    }
    fn constant(value: f64) -> Self {
        Self::new(value, ExerciseGradient::default())
    }
    fn map(self, value: f64, slope: f64) -> Self {
        Self::new(value, self.grad.map(|x| x * slope))
    }
    fn max(self, rhs: Self) -> Self {
        if rhs.value > self.value { rhs } else { self }
    }
    fn clamp(self, low: f64, high: f64) -> Self {
        if (low..=high).contains(&self.value) {
            self
        } else {
            Self::constant(self.value.clamp(low, high))
        }
    }
    fn payoff(self, sign: f64, strike: f64) -> Self {
        Self::default().max(self.map(sign * (self.value - strike), sign))
    }
}
impl ops::Add for Jet {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        let grad = self.grad.zip(rhs.grad, |x, y| x + y);
        Self::new(self.value + rhs.value, grad)
    }
}
impl ops::Sub for Jet {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        let grad = self.grad.zip(rhs.grad, |x, y| x - y);
        Self::new(self.value - rhs.value, grad)
    }
}
#[expect(clippy::suspicious_arithmetic_impl, reason = "Product rule")]
impl ops::Mul for Jet {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let (a, b) = (self.value, rhs.value);
        let grad = self.grad.zip(rhs.grad, |x, y| a * y + b * x);
        Self::new(a * b, grad)
    }
}
#[expect(clippy::suspicious_arithmetic_impl, reason = "Quotient rule")]
impl ops::Div for Jet {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        let value = self.value / rhs.value;
        let grad = self.grad.zip(rhs.grad, |x, y| (x - value * y) / rhs.value);
        Self { value, grad }
    }
}

pub(crate) struct Tangent(ExerciseTree);

impl ExerciseTree {
    fn reference(&self, kind: OptionKind, k: f64, sigma: f64, sign: f64, slope: f64) -> Jet {
        let (f, d, t) = (self.forward, self.discount, self.maturity);
        let (w, x) = (sigma * sigma * t, k / f);
        let mut price = Jet::constant(black::black_price(kind, f, k, t, sigma, d));
        price.grad.discount = black::black_price(kind, f, k, t, sigma, 1.0);
        if w <= black::MIN_VARIANCE || x <= 0.0 {
            price.grad.forward = d * slope;
        } else {
            let (delta, density) = black::black_slopes(sign, x, w.sqrt());
            price.grad.forward = d * delta;
            price.grad.volatility = d * f * t.sqrt() * density * sigma.signum();
        }
        price
    }
}

impl Tangent {
    pub(crate) fn for_futures(carry: &CarryCurve, expiry: usize, steps: usize) -> Self {
        debug_assert!(carry.is_futures());
        Self(ExerciseTree::from_carry(carry, expiry, None, steps))
    }

    pub(crate) fn tree(&self) -> &ExerciseTree {
        &self.0
    }

    /// The supplied European value is independent of the tree's Black control.
    pub(crate) fn price(&self, kind: OptionKind, k: f64, sigma: f64, euro: f64) -> TangentPrice {
        let sign = if kind == OptionKind::Call { 1.0 } else { -1.0 };
        let tree = self.tree();
        let mut underlying = Jet::constant(tree.forward);
        underlying.grad.forward = 1.0;
        let intrinsic = underlying.payoff(sign, k);
        // Use the symmetric ATM slope for the taper and the intrinsic Black fallback.
        let mut immediate = intrinsic;
        if tree.forward == k {
            immediate.grad.forward = 0.5 * sign;
        }
        let reference = tree.reference(kind, k, sigma, sign, immediate.grad.forward);
        let mut american = reference.max(intrinsic);
        if let Some(grid) = &tree.lattice {
            let mut vol = Jet::constant(sigma);
            vol.grad.volatility = 1.0;
            let (_, am, eu) =
                self.rollback(grid, kind, underlying, sign, k, vol.clamp(MIN_VOL, MAX_VOL));
            let extra = (am - immediate).max(Jet::default());
            let sum = extra + (am - eu).max(Jet::default());
            let one = Jet::constant(1.);
            let taper = sum.value > TAPER_TOL;
            let weight = if taper { extra / sum } else { one };
            american = american.max(am + weight * (reference - eu));
        } else if tree.forward == k && reference.value == 0.0 && tree.discount < 1.0 {
            // With no lattice, the ITM side exercises and the OTM side pays zero.
            american = immediate;
        }
        let premium = american - reference;
        let total = euro + premium.value;
        let floor_active = intrinsic.value > total;
        let chosen = if floor_active { intrinsic } else { premium };
        TangentPrice {
            price: total.max(intrinsic.value),
            gradient: chosen.grad,
            floor_active,
        }
    }

    fn rollback(
        &self,
        grid: &grid::Lattice,
        kind: OptionKind,
        underlying: Jet,
        sign: f64,
        strike: f64,
        sigma: Jet,
    ) -> (Jet, Jet, Jet) {
        let discount = |step: &grid::Step| {
            let mut d = Jet::constant(step.discount);
            d.grad.discount = d.value * (step.dt / self.tree().maturity) / self.tree().discount;
            d
        };
        let scale = grid.variance_dt.sqrt();
        let raw = sigma.map(sigma.value * scale, scale);
        let jump = raw.max(Jet::constant(grid.min_log_jump));
        let u = jump.value.exp();
        let up = jump.map(u, u);
        let one = Jet::constant(1.);
        let down = one / up;
        let last = grid.steps.len() - 1;
        let d = discount(&grid.steps[last]);
        let vol = sigma.value * (grid.variance_dt / grid.last_dt).sqrt();
        let continuation = |spot: Jet| {
            let value = grid.last_continuation(kind, strike, spot.value, vol);
            let (delta, density) =
                black::black_slopes(sign, strike / spot.value, vol * grid.last_dt.sqrt());
            spot.map(value, d.value * delta)
                + d.map(0.0, value / d.value)
                + sigma.map(0.0, spot.value * d.value * density * scale)
        };
        let mut nodes = Vec::with_capacity(last + 1);
        for j in 0..=last {
            let moves = 2.0 * j as f64 - last as f64;
            let ratio = (moves * jump.value).exp();
            let spot = underlying * jump.map(ratio, moves * ratio);
            let european = continuation(spot);
            nodes.push((spot, european.max(spot.payoff(sign, strike)), european));
        }
        // Futures have unit growth on every interval.
        let p = ((one - down) / (up - down)).clamp(MIN_PROB, 1.0 - MIN_PROB);
        for i in (0..last).rev() {
            let d = discount(&grid.steps[i]);
            let (a, b) = (d * p, d * (one - p));

            for j in 0..=i {
                let (_, low_a, low_e) = nodes[j];
                let (high, high_a, high_e) = nodes[j + 1];
                let spot = high * down;
                let american = (a * high_a + b * low_a).max(spot.payoff(sign, strike));
                nodes[j] = (spot, american, a * high_e + b * low_e);
            }
        }
        nodes[0]
    }
}
