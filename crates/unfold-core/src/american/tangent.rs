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

//! Dividend-free premium derivatives on a fixed calendar grid. Exercise ties follow continuation.

use std::ops;

use super::ExerciseTree;
use super::grid;
use super::rollback;
use crate::black;
use crate::carry::CarryCurve;
use crate::carry::TreeSchedule;
use crate::chain::OptionKind;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct ExerciseGradient {
    pub spot: f64,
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
            spot: f(self.spot, rhs.spot),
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

    fn spot(value: f64) -> Self {
        let mut jet = Self::constant(value);
        jet.grad.spot = 1.0;
        jet
    }

    fn forward(value: f64) -> Self {
        let mut jet = Self::constant(value);
        jet.grad.forward = 1.0;
        jet
    }

    // Keep the other derivatives zero even if the discount slope overflows.
    fn with_discount(value: f64, slope: f64) -> Self {
        let mut jet = Self::constant(value);
        jet.grad.discount = slope;
        jet
    }

    fn volatility(value: f64) -> Self {
        let mut jet = Self::constant(value);
        jet.grad.volatility = 1.0;
        jet
    }

    fn map(self, value: f64, slope: f64) -> Self {
        Self::new(value, self.grad.map(|x| x * slope))
    }

    fn scale(self, factor: f64) -> Self {
        self.map(self.value * factor, factor)
    }

    fn exp(self) -> Self {
        let value = self.value.exp();
        self.map(value, value)
    }

    fn powf(self, exponent: f64) -> Self {
        let value = self.value.powf(exponent);
        self.map(value, exponent * value / self.value)
    }

    fn abs_ln(self) -> Self {
        let log = self.value.ln();
        self.map(log.abs(), log.signum() / self.value)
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
        let grad = self
            .grad
            .zip(rhs.grad, |x, y| self.value * y + rhs.value * x);
        Self::new(self.value * rhs.value, grad)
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

impl ExerciseTree {
    fn reference(&self, kind: OptionKind, strike: f64, sigma: f64, sign: f64) -> Jet {
        let forward = self.forward;
        let discount = self.discount;
        let maturity = self.maturity;
        let variance = sigma * sigma * maturity;
        let moneyness = strike / forward;
        let mut price = Jet::constant(black::black_price(
            kind, forward, strike, maturity, sigma, discount,
        ));
        price.grad.discount = black::black_price(kind, forward, strike, maturity, sigma, 1.0);
        if variance <= black::MIN_VARIANCE || moneyness <= 0.0 {
            if forward == strike {
                price.grad.forward = discount * 0.5 * sign;
            } else if sign * (forward - strike) > 0.0 {
                price.grad.forward = discount * sign;
            }
        } else {
            let (delta, density) = black::black_slopes(sign, moneyness, variance.sqrt());
            price.grad.forward = discount * delta;
            price.grad.volatility = discount * forward * maturity.sqrt() * density * sigma.signum();
        }
        price
    }
}

pub(crate) struct Tangent {
    tree: ExerciseTree,
    underlying: Underlying,
    lattice: Option<TangentLattice>,
}

enum Underlying {
    Spot,
    Futures,
}

impl Tangent {
    pub(crate) fn from_carry(
        carry: &CarryCurve,
        expiry: usize,
        variance_clock: Option<(&[f64], &[f64])>,
        steps: usize,
    ) -> Self {
        debug_assert!(
            carry.is_futures() || carry.dividends().is_some_and(|events| events.is_empty())
        );
        let times = (!carry.is_futures()).then(|| [&[0.0][..], &carry.times].concat());
        let schedule = times.as_ref().map(|times| carry.tree_schedule(times));
        let tree =
            ExerciseTree::from_carry(carry, expiry, schedule.as_ref(), variance_clock, steps);
        let grid = tree.lattice.as_ref();
        let (underlying, lattice) = match schedule {
            Some(schedule) => {
                let spot = SpotSchedule {
                    carry,
                    expiry,
                    schedule,
                    spot: Jet::spot(tree.floor.underlying),
                };
                (
                    Underlying::Spot,
                    grid.map(|grid| TangentLattice::spot(grid, &spot)),
                )
            }
            None => (
                Underlying::Futures,
                grid.map(|grid| TangentLattice::futures(grid, &tree)),
            ),
        };
        Self {
            tree,
            underlying,
            lattice,
        }
    }

    pub(crate) fn tree(&self) -> &ExerciseTree {
        &self.tree
    }

    /// The supplied European value is independent of the tree's Black control.
    pub(crate) fn price(
        &self,
        kind: OptionKind,
        strike: f64,
        sigma: f64,
        european: f64,
    ) -> TangentPrice {
        let sign = if kind == OptionKind::Call { 1.0 } else { -1.0 };
        let tree = self.tree();
        let underlying = match self.underlying {
            Underlying::Spot => Jet::spot(tree.floor.underlying),
            Underlying::Futures => Jet::forward(tree.floor.underlying),
        };
        let intrinsic = underlying.payoff(sign, strike);
        let floor = intrinsic.max(Jet::constant(tree.floor.value(kind, strike)));

        // The taper kinks at spot, while the Black fallback kinks at the forward.
        let immediate = if underlying.value == strike {
            underlying.map(0.0, 0.5 * sign)
        } else {
            intrinsic
        };
        let reference = tree.reference(kind, strike, sigma, sign);
        let fallback = reference.max(intrinsic);
        let lattice = self.lattice.as_ref().zip(tree.lattice.as_ref());
        let american = if let Some((lattice, grid)) = lattice {
            let volatility = Jet::volatility(sigma).clamp(rollback::MIN_VOL, rollback::MAX_VOL);
            let root = lattice.rollback(grid, kind, underlying, sign, strike, volatility);
            let continuation_excess = (root.american - immediate).max(Jet::default());
            let sum = continuation_excess + (root.american - root.european).max(Jet::default());
            let weight = if sum.value > rollback::TAPER_TOL {
                continuation_excess / sum
            } else {
                Jet::constant(1.0)
            };
            fallback.max(root.american + weight * (reference - root.european))
        } else if underlying.value == strike && reference.value == 0.0 {
            // Spot and forward bump independently. Futures share one coordinate.
            match self.underlying {
                Underlying::Spot => reference + immediate,
                Underlying::Futures if tree.discount < 1.0 => immediate,
                Underlying::Futures => fallback,
            }
        } else {
            fallback
        };

        let premium = american.max(floor) - reference;
        let total = european + premium.value;
        let floor_active = floor.value > total;
        let chosen = if floor_active { floor } else { premium };
        TangentPrice {
            price: total.max(floor.value),
            gradient: chosen.grad,
            floor_active,
        }
    }
}

struct TangentLattice {
    min_log_jump: Jet,
    steps: Vec<TangentStep>,
}

struct TangentStep {
    discount: Jet,
    growth: Jet,
}

#[derive(Clone, Copy)]
struct Node {
    spot: Jet,
    american: Jet,
    european: Jet,
}

impl TangentLattice {
    fn futures(grid: &grid::Lattice, tree: &ExerciseTree) -> Self {
        let mut steps = Vec::with_capacity(grid.steps.len());
        let growth = Jet::constant(1.0);
        for step in &grid.steps {
            let slope = step.discount * (step.dt / tree.maturity) / tree.discount;
            let discount = Jet::with_discount(step.discount, slope);
            steps.push(TangentStep { discount, growth });
        }
        Self {
            steps,
            min_log_jump: Jet::constant(grid.min_log_jump),
        }
    }

    fn spot(grid: &grid::Lattice, schedule: &SpotSchedule<'_>) -> Self {
        // Apply the scalar path's terminal correction at the actual grid endpoint.
        let terminal_discount = schedule.discount(grid.end_time);
        let terminal_forward = schedule.raw_forward(grid.end_time, terminal_discount);
        let terminal_ratio = Jet::forward(schedule.carry.f[schedule.expiry]) / terminal_forward;

        let minimum = Jet::constant(grid::MIN_SCALE);
        let mut start_discount = schedule.discount(0.0);
        let mut start_forward = schedule.spot;
        let mut max_log = Jet::default();
        let mut steps = Vec::with_capacity(grid.steps.len());
        let interior = grid.steps[1..].iter().map(|step| step.time);
        for time in interior.chain([grid.end_time]) {
            let end_discount = schedule.discount(time);
            let end_forward = schedule.forward(time, end_discount, terminal_ratio);
            let discount = (end_discount / start_discount.max(minimum))
                .clamp(grid::MIN_STEP_DISCOUNT, grid::MAX_STEP_DISCOUNT);
            let growth = (end_forward / start_forward.max(minimum))
                .clamp(grid::MIN_STEP_GROWTH, grid::MAX_STEP_GROWTH);
            max_log = max_log.max(growth.abs_ln());
            steps.push(TangentStep { discount, growth });
            start_discount = end_discount;
            start_forward = end_forward;
        }
        Self {
            steps,
            min_log_jump: max_log.map(grid.min_log_jump, grid::JUMP_DRIFT_MARGIN),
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
    ) -> Node {
        let scale = grid.variance_dt.sqrt();
        let jump = sigma.scale(scale).max(self.min_log_jump);
        let up = jump.exp();
        let one = Jet::constant(1.0);
        let down = one / up;

        let last = grid.steps.len() - 1;
        let terminal = &self.steps[last];
        let discount = terminal.discount;
        let volatility = sigma.value * (grid.variance_dt / grid.last_dt).sqrt();
        let mut nodes = Vec::with_capacity(last + 1);
        for index in 0..=last {
            let moves = 2.0 * index as f64 - last as f64;
            let ratio = (moves * jump.value).exp();
            let spot = underlying * jump.map(ratio, moves * ratio);

            let value = grid.last_continuation(kind, strike, spot.value, volatility);
            let forward = spot * terminal.growth;
            let (delta, density) = black::black_slopes(
                sign,
                strike / forward.value,
                volatility * grid.last_dt.sqrt(),
            );
            let european = forward.map(value, discount.value * delta)
                + discount.map(0.0, value / discount.value)
                + sigma.map(0.0, forward.value * discount.value * density * scale);
            let american = european.max(spot.payoff(sign, strike));
            nodes.push(Node {
                spot,
                american,
                european,
            });
        }

        for (level, step) in self.steps[..last].iter().enumerate().rev() {
            let probability = ((step.growth - down) / (up - down))
                .clamp(rollback::MIN_PROB, 1.0 - rollback::MIN_PROB);
            let up_weight = step.discount * probability;
            let down_weight = step.discount * (one - probability);
            for index in 0..=level {
                let low = nodes[index];
                let high = nodes[index + 1];
                let spot = high.spot * down;
                let continuation = up_weight * high.american + down_weight * low.american;
                let american = continuation.max(spot.payoff(sign, strike));
                let european = up_weight * high.european + down_weight * low.european;
                nodes[index] = Node {
                    spot,
                    american,
                    european,
                };
            }
        }
        nodes[0]
    }
}

struct SpotSchedule<'a> {
    carry: &'a CarryCurve,
    expiry: usize,
    schedule: TreeSchedule<'a>,
    spot: Jet,
}

impl SpotSchedule<'_> {
    fn knot_weight(&self, time: f64) -> f64 {
        let times = &self.carry.times;
        let maturity = times[self.expiry];
        if time <= maturity {
            let previous = times[..self.expiry].last().copied().unwrap_or(0.0);
            ((time - previous) / (maturity - previous)).clamp(0.0, 1.0)
        } else if let Some(&next) = times.get(self.expiry + 1) {
            // The grid endpoint can round into the next interpolation span.
            ((next - time) / (next - maturity)).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }

    fn discount(&self, time: f64) -> Jet {
        let discount = self.schedule.discount(time);
        let expiry_discount = self.carry.d[self.expiry];
        let slope = discount * self.knot_weight(time) / expiry_discount;
        Jet::with_discount(discount, slope)
    }

    fn raw_forward(&self, time: f64, discount: Jet) -> Jet {
        let mut prepaid = Jet::constant(self.schedule.prepaid_with_dividends(time));
        let prepaid_end = self.carry.a[self.expiry];
        if prepaid_end >= grid::MIN_SCALE {
            let scale = prepaid.value * self.knot_weight(time) / prepaid_end;
            prepaid.grad.forward = scale * self.carry.d[self.expiry];
            prepaid.grad.discount = scale * self.carry.f[self.expiry];
        }
        if self.spot.value >= grid::MIN_SCALE {
            let weight = (1.0 - time / self.carry.times[0]).max(0.0);
            prepaid.grad.spot = prepaid.value * weight / self.spot.value;
        }
        (prepaid / discount.max(Jet::constant(grid::MIN_SCALE)))
            .max(self.spot * Jet::constant(grid::MIN_ESCROW_RATIO))
    }

    fn forward(&self, time: f64, discount: Jet, terminal_ratio: Jet) -> Jet {
        let exponent = time / self.carry.times[self.expiry];
        self.raw_forward(time, discount) * terminal_ratio.powf(exponent)
    }
}
