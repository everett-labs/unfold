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

//! Fixed-clock premium derivatives. Exercise ties follow continuation.

mod adjoint;

use std::ops;

use crate::OptionKind;
use crate::american::CashDividend;
use crate::american::ExerciseTree;
use crate::american::TreeSchedule;
use crate::american::grid::JUMP_DRIFT_MARGIN;
use crate::american::grid::Lattice;
use crate::american::grid::MAX_STEP_DISCOUNT;
use crate::american::grid::MAX_STEP_GROWTH;
use crate::american::grid::MIN_ESCROW_RATIO;
use crate::american::grid::MIN_SCALE;
use crate::american::grid::MIN_STEP_DISCOUNT;
use crate::american::grid::MIN_STEP_GROWTH;
use crate::american::grid::TerminalKnot;
use crate::american::grid::effective_drop;
use crate::american::grid::group_dividends;
use crate::american::rollback::MAX_VOL;
use crate::american::rollback::MIN_PROB;
use crate::american::rollback::MIN_VOL;
use crate::american::rollback::Taper;
use crate::american::tangent::adjoint::Original;
use crate::american::tangent::adjoint::Point;
use crate::american::tangent::adjoint::Span;
use crate::american::tangent::adjoint::SpotAdjoint;
use crate::american::tangent::adjoint::Trace;
use crate::black::MIN_VARIANCE;
use crate::black::black_price;
use crate::black::black_slopes;
use crate::black::total_variance;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ExerciseGradient {
    pub spot: f64,
    pub forward: f64,
    pub discount: f64,
    /// Present value of the published payment in this expiry window.
    pub payment_pv: f64,
    pub volatility: f64,
}

#[derive(Debug, PartialEq)]
pub struct TangentPrice {
    pub price: f64,
    /// Derivative of the premium, or of the binding exercise floor.
    pub gradient: ExerciseGradient,
    /// Earlier knots in delivery order. Empty columns are identically zero.
    pub earlier_discounts: Vec<f64>,
    pub earlier_forwards: Vec<f64>,
    pub earlier_payments: Vec<f64>,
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
            payment_pv: f(self.payment_pv, rhs.payment_pv),
            volatility: f(self.volatility, rhs.volatility),
        }
    }
}

pub struct Tangent {
    pub tree: ExerciseTree,
    underlying: Underlying,
    lattice: Option<TangentLattice>,
}

impl ExerciseTree {
    fn reference(&self, kind: OptionKind, strike: f64, sigma: f64, sign: f64) -> Jet {
        self.black_tangent(kind, strike, sigma, sign, self.maturity, self.discount)
    }

    fn black_tangent(
        &self,
        kind: OptionKind,
        strike: f64,
        sigma: f64,
        sign: f64,
        maturity: f64,
        discount: f64,
    ) -> Jet {
        let forward = self.forward;
        let variance = total_variance(sigma, maturity);
        let moneyness = strike / forward;
        let mut price = Jet::constant(black_price(
            kind, forward, strike, maturity, sigma, discount,
        ));
        price.grad.discount = black_price(kind, forward, strike, maturity, sigma, 1.0);
        if variance <= MIN_VARIANCE || moneyness <= 0.0 {
            if forward == strike {
                price.grad.forward = discount * 0.5 * sign;
            } else if sign * (forward - strike) > 0.0 {
                price.grad.forward = discount * sign;
            }
        } else {
            let (delta, density) = black_slopes(sign, moneyness, variance.sqrt());
            price.grad.forward = discount * delta;
            price.grad.volatility = discount * forward * maturity.sqrt() * density * sigma.signum();
        }
        price
    }
}

/// The triangular exercise trace cannot be represented or allocated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceUnavailable;

/// A spot curve knot excluding the origin. Floored prepaid knots have no
/// sensitivity to their prepaid input.
pub struct SpotKnot {
    pub discount: f64,
    pub forward: f64,
    pub unfloored_prepaid: Option<f64>,
    pub published: bool,
}

/// Original ex-date and cash amount, with the expiry ending the payment window.
pub struct DividendSpec {
    pub time: f64,
    pub cash: f64,
    pub latest: f64,
}

pub fn trace_fits(steps: usize) -> bool {
    Trace::capacity(steps).is_some()
}

impl Tangent {
    /// Differentiate a uniform spot tree on its fixed variance clock. Supply
    /// knots through the next expiry if present, and the tree's original
    /// pre-expiry dividends in chronological order.
    pub fn spot(
        tree: ExerciseTree,
        expiry: usize,
        schedule: &TreeSchedule<'_>,
        knots: Vec<SpotKnot>,
        dividends: impl Iterator<Item = DividendSpec>,
    ) -> Self {
        let spot = SpotSchedule {
            has_published_payment: knots.get(expiry).is_some_and(|knot| knot.published),
            escrow: Jet::default(),
            knots,
            expiry,
            schedule,
            spot: Jet::spot(tree.floor.underlying),
        };
        let lattice = tree
            .lattice
            .as_ref()
            .map(|grid| TangentLattice::spot(grid, spot, dividends));
        Self {
            tree,
            underlying: Underlying::Spot,
            lattice,
        }
    }

    /// Differentiate a uniform futures tree, optionally sharing one discount
    /// schedule across the maturities of the same delivery.
    pub fn futures(
        tree: ExerciseTree,
        curve: Option<&TreeSchedule<'_>>,
        expiry_discount: f64,
    ) -> Self {
        let lattice = tree.lattice.as_ref().map(|grid| match curve {
            Some(schedule) => {
                TangentLattice::futures_scheduled(grid, &tree, schedule, expiry_discount)
            }
            None => TangentLattice::futures(grid, &tree),
        });
        Self {
            tree,
            underlying: Underlying::Futures,
            lattice,
        }
    }

    /// The supplied European value is independent of the tree's Black control.
    pub fn price(
        &self,
        kind: OptionKind,
        strike: f64,
        sigma: f64,
        european: f64,
    ) -> Result<TangentPrice, TraceUnavailable> {
        let sign = if kind == OptionKind::Call { 1.0 } else { -1.0 };
        let tree = &self.tree;
        let underlying = match self.underlying {
            Underlying::Spot => Jet::spot(tree.floor.underlying),
            Underlying::Futures => Jet::forward(tree.floor.underlying),
        };
        let intrinsic = underlying.payoff(sign, strike);
        let mut floor_source = None;
        let floor = match self.underlying {
            Underlying::Spot => {
                let (value, source) = tree.floor.maximum(kind, strike);
                floor_source = source;
                intrinsic.max(Jet::constant(value))
            }
            Underlying::Futures => {
                // All earlier dates share the forward. Keep the first maximizing date.
                let mut max_d = 1.0;
                for (i, &(_, d)) in tree.floor.earlier.iter().enumerate() {
                    if d > max_d {
                        max_d = d;
                        floor_source = Some(i);
                    }
                }
                intrinsic.scale(max_d)
            }
        };

        // The taper kinks at spot, while the Black fallback kinks at the forward.
        let immediate = if underlying.value == strike {
            underlying.map(0.0, 0.5 * sign)
        } else {
            intrinsic
        };
        let reference = tree.reference(kind, strike, sigma, sign);
        let mut fallback = reference;
        fallback.try_exercise(intrinsic, strike);
        let lattice = self.lattice.as_ref().zip(tree.lattice.as_ref());
        let mut earlier = Earlier::default();
        let mut american = if let Some((lattice, grid)) = lattice {
            let volatility = Jet::volatility(sigma).clamp(MIN_VOL, MAX_VOL);
            let (root, slopes, trace) = lattice.rollback(grid, kind, sign, strike, volatility)?;
            let taper = Taper::new(
                strike,
                root.american.value,
                root.european.value,
                immediate.value,
            );
            let corrected = |american: Jet, european: Jet, immediate: Jet, reference: Jet| {
                let weight = match taper {
                    Taper::Weighted { .. } => {
                        let excess = (american - immediate).max(Jet::default());
                        let sum = excess + (american - european).max(Jet::default());
                        excess / sum
                    }
                    Taper::Full => Jet::constant(1.0),
                    Taper::Invalid => return Jet::invalid(),
                };
                american + weight * (reference - european)
            };
            let value = corrected(root.american, root.european, immediate, reference);
            if fallback.try_exercise(value, strike) {
                if let Some((schedule, trace)) = lattice.spot_adjoint.as_ref().zip(trace) {
                    if trace.exercised() {
                        // Seed both root values through the same taper, including its kinks.
                        let seed = corrected(
                            Jet::forward(root.american.value),
                            Jet::with_discount(root.european.value, 1.0),
                            Jet::constant(immediate.value),
                            Jet::constant(reference.value),
                        )
                        .grad;
                        earlier = schedule.backward(
                            lattice,
                            trace,
                            kind,
                            strike,
                            seed.forward,
                            seed.discount,
                        );
                    }
                } else {
                    earlier.discounts = slopes
                        .into_iter()
                        .zip(&lattice.earlier)
                        .map(|(slope, path)| {
                            corrected(
                                Jet::with_discount(root.american.value, slope),
                                Jet::with_discount(
                                    root.european.value,
                                    root.european.value * path.control,
                                ),
                                Jet::constant(immediate.value),
                                Jet::constant(reference.value),
                            )
                            .grad
                            .discount
                        })
                        .collect();
                }
            }
            fallback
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

        for (i, (time, exercise)) in tree.earlier_exercises(kind, strike, sigma).enumerate() {
            if american.try_exercise(Jet::constant(exercise), strike) {
                let discount = tree.floor.earlier[i].1;
                american = tree.black_tangent(kind, strike, sigma, sign, time, discount);
                earlier.discounts.clear();
                earlier.discounts.resize(tree.floor.earlier.len(), 0.);
                earlier.discounts[i] = american.grad.discount;
                american.grad.discount = 0.;
            }
        }
        let exercise_floor = american.try_exercise(floor, strike);
        let mut total = Jet::constant(european) + (american - reference);
        let floor_active = total.try_exercise(floor, strike);
        if floor_active || exercise_floor {
            earlier = Earlier::default();
            if let Some(i) = floor_source {
                let (forward, discount) = tree.floor.earlier[i];
                let n = tree.floor.earlier.len();
                earlier.discounts.resize(n, 0.);
                earlier.discounts[i] = kind.intrinsic(forward, strike);
                if matches!(self.underlying, Underlying::Spot) {
                    earlier.forwards.resize(n, 0.);
                    earlier.forwards[i] = discount * sign;
                }
            }
        }
        Ok(TangentPrice {
            earlier_discounts: earlier.discounts,
            earlier_forwards: earlier.forwards,
            earlier_payments: earlier.payments,
            price: total.value,
            gradient: total.grad,
            floor_active,
        })
    }
}

impl TerminalKnot {
    /// Discounted sensitivities to the forward and standard deviation.
    pub(super) fn slopes(&self, sign: f64, strike: f64, spot: f64, s: f64) -> (f64, f64) {
        if s * s <= MIN_VARIANCE {
            let payoff = Jet::forward(spot).payoff(sign, strike);
            return (self.discount * payoff.grad.forward, 0.0);
        }
        let (delta, density) = black_slopes(sign, strike / spot, s);
        (self.discount * delta, spot * self.discount * density)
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

    fn invalid() -> Self {
        Self::new(f64::NAN, ExerciseGradient::default().map(|_| f64::NAN))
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

    fn payment_pv(value: f64) -> Self {
        let mut jet = Self::constant(value);
        jet.grad.payment_pv = 1.0;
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
        if !self.value.is_finite() || !rhs.value.is_finite() {
            Self::invalid()
        } else if rhs.value > self.value {
            rhs
        } else {
            self
        }
    }

    // Match the scalar price exactly, but keep the continuation gradient
    // on roundoff ties. Include the strike to scale near-zero payoffs.
    fn try_exercise(&mut self, exercise: Self, strike: f64) -> bool {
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

enum Underlying {
    Spot,
    Futures,
}

#[derive(Default)]
struct Earlier {
    discounts: Vec<f64>,
    forwards: Vec<f64>,
    payments: Vec<f64>,
}

struct TangentLattice {
    spot_adjoint: Option<SpotAdjoint>,
    escrowed_spot: Jet,
    min_log_jump: Jet,
    steps: Vec<TangentStep>,
    earlier: Vec<DiscountPath>,
}

/// Log-discount slopes for one independent earlier delivery knot.
/// Separate from Jet so its size stays fixed for every tree.
struct DiscountPath {
    steps: Vec<f64>,
    knots: Vec<f64>,
    control: f64,
}

struct TangentStep {
    node: Factors,
    events: Vec<Factors>,
}

struct Payment {
    originals: Vec<Original>,
    time: f64,
    amount: Jet,
    pv: Jet,
}

#[derive(Default)]
struct Factors {
    discount: Jet,
    growth: Jet,
    before: Jet,
    after: Jet,
}

impl Factors {
    fn interval(start_d: Jet, start_f: Jet, end_d: Jet, end_f: Jet, forward_floor: Jet) -> Self {
        Self {
            discount: (end_d / start_d.max(Jet::constant(MIN_SCALE)))
                .clamp(MIN_STEP_DISCOUNT, MAX_STEP_DISCOUNT),
            growth: (end_f / start_f.max(forward_floor)).clamp(MIN_STEP_GROWTH, MAX_STEP_GROWTH),
            ..Self::default()
        }
    }

    fn cash_at(mut self, time: f64, at: Jet, payments: &[Payment], drop_here: bool) -> Self {
        let discount = at.max(Jet::constant(MIN_SCALE));
        let mut remaining = Jet::default();
        let mut paid = Jet::default();
        for payment in payments {
            if payment.time > time {
                remaining = remaining + payment.pv / discount;
            } else if drop_here && payment.time == time {
                paid = payment.amount;
            }
        }
        self.before = remaining + paid;
        self.after = remaining;
        self
    }

    fn cash(&self, kind: OptionKind) -> Jet {
        match kind {
            OptionKind::Call => self.before,
            OptionKind::Put => self.after,
        }
    }
}

#[derive(Clone, Copy)]
struct Node {
    spot: Jet,
    american: Jet,
    european: Jet,
}

impl TangentLattice {
    fn futures(grid: &Lattice, tree: &ExerciseTree) -> Self {
        let mut steps = Vec::with_capacity(grid.steps.len());
        let growth = Jet::constant(1.0);
        for step in &grid.steps {
            let slope = step.discount * (step.dt / tree.maturity) / tree.discount;
            let discount = Jet::with_discount(step.discount, slope);
            let node = Factors {
                discount,
                growth,
                ..Factors::default()
            };
            let events = Vec::new();
            steps.push(TangentStep { node, events });
        }
        Self {
            spot_adjoint: None,
            escrowed_spot: Jet::forward(tree.floor.underlying),
            steps,
            min_log_jump: Jet::constant(grid.min_log_jump),
            earlier: Vec::new(),
        }
    }

    fn futures_scheduled(
        grid: &Lattice,
        tree: &ExerciseTree,
        schedule: &TreeSchedule<'_>,
        expiry_discount: f64,
    ) -> Self {
        let times = &schedule.times[1..];
        let local = times.partition_point(|&t| t < tree.maturity);
        let n = grid.steps.len();
        let discounted = |time| (time, schedule.discount(time));
        let dates: Vec<_> = grid
            .steps
            .iter()
            .map(|step| step.time)
            .chain([grid.end_time])
            .map(discounted)
            .collect();
        let last_knots: Vec<_> = grid
            .last_knots
            .iter()
            .map(|knot| discounted(knot.time))
            .collect();
        let interval = |start: Jet, end: Jet| {
            (end / start.max(Jet::constant(MIN_SCALE))).clamp(MIN_STEP_DISCOUNT, MAX_STEP_DISCOUNT)
        };
        let at = |(time, value), i, d| {
            Jet::with_discount(value, value * (knot_weight(times, i, time) / d))
        };
        let steps = dates
            .windows(2)
            .map(|pair| TangentStep {
                node: Factors {
                    discount: interval(
                        at(pair[0], local, expiry_discount),
                        at(pair[1], local, expiry_discount),
                    ),
                    growth: Jet::constant(1.0),
                    ..Factors::default()
                },
                events: Vec::new(),
            })
            .collect();
        let slope = |start, end| {
            let factor = interval(start, end);
            factor.grad.discount / factor.value
        };
        let earlier = tree
            .floor
            .earlier
            .iter()
            .enumerate()
            .map(|(i, &(_, d))| {
                let nodes: Vec<_> = dates.iter().map(|&date| at(date, i, d)).collect();
                let steps: Vec<_> = nodes
                    .windows(2)
                    .map(|pair| slope(pair[0], pair[1]))
                    .collect();
                let knots = last_knots
                    .iter()
                    .map(|&date| slope(nodes[n - 1], at(date, i, d)))
                    .collect();
                DiscountPath {
                    control: steps.iter().sum(),
                    steps,
                    knots,
                }
            })
            .collect();
        Self {
            spot_adjoint: None,
            escrowed_spot: Jet::forward(tree.floor.underlying),
            steps,
            earlier,
            min_log_jump: Jet::constant(grid.min_log_jump),
        }
    }

    fn spot(
        grid: &Lattice,
        schedule: SpotSchedule<'_>,
        dividends: impl Iterator<Item = DividendSpec>,
    ) -> Self {
        let (payments, has_escrowed_payment) = schedule.payments(grid, dividends);
        let escrow = if has_escrowed_payment {
            Jet::payment_pv(grid.escrow_pv)
        } else {
            Jet::constant(grid.escrow_pv)
        };
        let escrowed_spot = schedule.spot - escrow;
        let schedule = SpotSchedule { escrow, ..schedule };
        // The rounded grid endpoint and the maturity can differ by one ulp.
        let node_ratio = schedule.ratio(grid.end_time);
        let event_ratio = schedule.ratio(schedule.schedule.times[schedule.expiry + 1]);
        let forward_floor = schedule.forward_floor();
        let mut start_discount = schedule.discount(0.0);
        let mut start_forward = escrowed_spot;
        let mut max_log = Jet::default();
        let mut max_log_step = None;
        let mut points = Vec::new();
        let mut steps = Vec::with_capacity(grid.steps.len());
        let interior = grid.steps[1..].iter().map(|step| step.time);
        for (step, time) in grid.steps.iter().zip(interior.chain([grid.end_time])) {
            let end_discount = schedule.discount(time);
            let end_forward = schedule.forward(time, end_discount, node_ratio);
            let factors = Factors::interval(
                start_discount,
                start_forward,
                end_discount,
                end_forward,
                forward_floor,
            );
            let drift = factors.growth.abs_ln();
            if drift.value > max_log.value {
                max_log = drift;
                max_log_step = Some(steps.len());
            }
            let paid = step.node_dividend > 0.0;
            let mut node = factors.cash_at(step.time, start_discount, &payments, paid);
            node.after.value = step.remaining_pv;
            node.before.value = step.remaining_pv + step.node_dividend;

            if schedule.expiry > 0 {
                points.push(Point::new(
                    &schedule,
                    step.time,
                    start_discount,
                    start_forward,
                    step.remaining_pv,
                    false,
                ));
            }
            let mut events = Vec::with_capacity(step.events.len());
            for event in &step.events {
                let time = event.time;
                let discount = schedule.discount(time);
                let at = discount.max(Jet::constant(MIN_SCALE));
                let forward = schedule.forward(time, at, event_ratio);
                if schedule.expiry > 0 {
                    points.push(Point::new(
                        &schedule,
                        time,
                        discount,
                        forward,
                        event.pv_after,
                        true,
                    ));
                }
                let factors =
                    Factors::interval(start_discount, start_forward, at, forward, forward_floor);
                let mut drop = factors.cash_at(time, at, &payments, true);
                drop.before.value = event.pv_before;
                drop.after.value = event.pv_after;
                events.push(drop);
            }
            steps.push(TangentStep { node, events });
            start_discount = end_discount;
            start_forward = end_forward;
        }
        let spot_adjoint = (schedule.expiry > 0).then(|| {
            points.push(Point::new(
                &schedule,
                grid.end_time,
                start_discount,
                start_forward,
                0.,
                false,
            ));
            SpotAdjoint::new(schedule, &steps, points, payments, max_log_step)
        });
        Self {
            spot_adjoint,
            escrowed_spot,
            steps,
            earlier: Vec::new(),
            min_log_jump: max_log.map(grid.min_log_jump, JUMP_DRIFT_MARGIN),
        }
    }

    fn rollback(
        &self,
        grid: &Lattice,
        kind: OptionKind,
        sign: f64,
        strike: f64,
        sigma: Jet,
    ) -> Result<(Node, Vec<f64>, Option<Trace>), TraceUnavailable> {
        let scale = grid.variance_dt.sqrt();
        let jump = sigma.scale(scale).max(self.min_log_jump);
        let up = jump.exp();
        let one = Jet::constant(1.0);
        let down = one / up;

        let last = grid.steps.len() - 1;
        let terminal = &self.steps[last].node;
        let cash = terminal.cash(kind);
        let discount = terminal.discount;
        let volatility = sigma.value * (grid.variance_dt / grid.last_dt).sqrt();
        let mut trace = self
            .spot_adjoint
            .as_ref()
            .map(|_| {
                Trace::new(
                    last,
                    up.value,
                    down.value,
                    self.min_log_jump.value > sigma.value * scale,
                )
            })
            .transpose()?;
        let mut nodes = Vec::with_capacity(last + 1);
        let n = self.earlier.len();
        let mut slopes = vec![0.; (last + 1) * n];
        for index in 0..=last {
            let moves = 2.0 * index as f64 - last as f64;
            let ratio = (moves * jump.value).exp();
            let spot = self.escrowed_spot * jump.map(ratio, moves * ratio);

            if !spot.value.is_finite() {
                let invalid = Node {
                    spot,
                    american: Jet::invalid(),
                    european: Jet::invalid(),
                };
                return Ok((invalid, Vec::new(), None));
            }
            let value = grid.last_continuation(kind, strike, spot.value, volatility);
            let forward = spot * terminal.growth;
            let (delta, density) = black_slopes(
                sign,
                strike / forward.value,
                volatility * grid.last_dt.sqrt(),
            );
            let european = forward.map(value, discount.value * delta)
                + discount.map(0.0, value / discount.value)
                + sigma.map(0.0, forward.value * discount.value * density * scale);
            let mut continuation = european;
            let mut chosen = None;
            for (k, knot) in grid.last_knots.iter().enumerate() {
                let scale = (knot.var_fraction * grid.variance_dt).sqrt();
                let s = sigma.value * scale;
                let value = knot.value(kind, strike, spot.value, s);
                let (delta, vega) = knot.slopes(sign, strike, spot.value, s);
                let exercise = spot.map(value, delta) + sigma.map(0.0, vega * scale);
                if continuation.try_exercise(exercise, strike) {
                    chosen = Some(k);
                }
            }
            let mut american = continuation;
            let exercised = american.try_exercise((spot + cash).payoff(sign, strike), strike);
            if !exercised {
                for (i, path) in self.earlier.iter().enumerate() {
                    slopes[index * n + i] = match chosen {
                        Some(k) => continuation.value * path.knots[k],
                        None => continuation.value * path.steps[last],
                    };
                }
            }
            let node = Node {
                spot,
                american,
                european,
            };
            if let Some(trace) = &mut trace {
                trace.record(node, exercised);
                trace.terminal_delta.push(delta);
            }
            nodes.push(node);
        }

        for (level, step) in self.steps[..last].iter().enumerate().rev() {
            let cash = step.node.cash(kind);
            let offset = trace.as_ref().map_or(0, Trace::len);
            let probability =
                ((step.node.growth - down) / (up - down)).clamp(MIN_PROB, 1.0 - MIN_PROB);
            let up_weight = step.node.discount * probability;
            let down_weight = step.node.discount * (one - probability);
            for index in 0..=level {
                let low = nodes[index];
                let high = nodes[index + 1];
                let spot = high.spot * down;
                let continuation = up_weight * high.american + down_weight * low.american;
                let mut american = continuation;
                let exercised = american.try_exercise((spot + cash).payoff(sign, strike), strike);
                let european = up_weight * high.european + down_weight * low.european;
                for (i, path) in self.earlier.iter().enumerate() {
                    let slot = index * n + i;
                    slopes[slot] = if exercised {
                        0.
                    } else {
                        up_weight.value * slopes[slot + n]
                            + down_weight.value * slopes[slot]
                            + continuation.value * path.steps[level]
                    };
                }
                nodes[index] = Node {
                    spot,
                    american,
                    european,
                };
                if let Some(trace) = &mut trace {
                    trace.record(nodes[index], exercised);
                }
            }
            for (e, event) in step.events.iter().enumerate() {
                let cash = event.cash(kind);
                for (index, node) in nodes[..=level].iter_mut().enumerate() {
                    let at_event = node.spot * event.growth + cash;
                    let exercise = event.discount * at_event.payoff(sign, strike);
                    let exercised = node.american.try_exercise(exercise, strike);
                    if let Some(trace) = &mut trace {
                        trace.event(offset + index, node.american.value, exercised, e);
                    }
                }
            }
        }
        slopes.truncate(n);
        Ok((nodes[0], slopes, trace))
    }
}

fn knot_weight(times: &[f64], expiry: usize, time: f64) -> f64 {
    let maturity = times[expiry];
    if time <= maturity {
        let previous = times[..expiry].last().copied().unwrap_or(0.0);
        ((time - previous) / (maturity - previous)).clamp(0.0, 1.0)
    } else if let Some(&next) = times.get(expiry + 1) {
        // The grid endpoint can round into the next interpolation span.
        ((next - time) / (next - maturity)).clamp(0.0, 1.0)
    } else {
        1.0
    }
}

struct SpotSchedule<'a> {
    knots: Vec<SpotKnot>,
    expiry: usize,
    schedule: &'a TreeSchedule<'a>,
    spot: Jet,
    has_published_payment: bool,
    escrow: Jet,
}

impl SpotSchedule<'_> {
    fn forward_floor(&self) -> Jet {
        // A binding denominator floor still moves with spot.
        self.spot.scale(MIN_SCALE)
    }

    fn payments(
        &self,
        grid: &Lattice,
        dividends: impl Iterator<Item = DividendSpec>,
    ) -> (Vec<Payment>, bool) {
        if grid.escrow_pv == 0.0 {
            return (Vec::new(), false);
        }
        let maturity = self.schedule.times[self.expiry + 1];
        let mut has_escrowed_payment = false;
        let mut raw_payments = Vec::new();
        for event in dividends {
            let time = event.time;
            let original = self.discount(time);
            let mut amount = Jet::constant(event.cash);
            amount.grad.discount = -amount.value * (original.grad.discount / original.value);
            if event.latest == maturity {
                has_escrowed_payment = true;
                amount.grad.payment_pv = 1.0 / original.value;
            }
            let originals = if self.expiry > 0 {
                vec![Original::new(self, &event, original.value)]
            } else {
                Vec::new()
            };
            raw_payments.push(CashDividend {
                time: effective_drop(&grid.steps, time),
                amount: (amount, originals),
            });
        }
        // Cash amounts use original dates, exercise uses the grouped dates.
        group_dividends(&mut raw_payments, |a, b| {
            a.0 = a.0 + b.0;
            a.1.append(&mut b.1);
        });
        let payments = raw_payments
            .into_iter()
            .map(|payment| {
                let (amount, originals) = payment.amount;
                Payment {
                    originals,
                    time: payment.time,
                    amount,
                    pv: amount * self.discount(payment.time),
                }
            })
            .collect();
        (payments, has_escrowed_payment)
    }

    fn discount(&self, time: f64) -> Jet {
        let discount = self.schedule.discount(time);
        let expiry_discount = self.knots[self.expiry].discount;
        let slope =
            discount * knot_weight(&self.schedule.times[1..], self.expiry, time) / expiry_discount;
        Jet::with_discount(discount, slope)
    }

    fn raw_forward(&self, time: f64, discount: Jet) -> Jet {
        let mut prepaid = Jet::constant(self.schedule.prepaid_with_dividends(time));
        let expiry_knot = self.expiry + 1;
        for (k, weight) in Span::new(self, time).weights() {
            // The origin and any floored knots move proportionally to spot.
            let knot = k
                .checked_sub(1)
                .and_then(|j| self.knots[j].unfloored_prepaid);
            let Some(value) = knot else {
                prepaid.grad.spot += prepaid.value * weight / self.spot.value;
                continue;
            };
            let scale = prepaid.value * weight / value;
            if k == expiry_knot {
                prepaid.grad.forward = scale * self.knots[self.expiry].discount;
                prepaid.grad.discount = scale * self.knots[self.expiry].forward;
            }
            // A rounded endpoint can reach the next knot, which also includes this payment.
            if k >= expiry_knot && self.has_published_payment {
                prepaid.grad.payment_pv += scale;
            }
        }
        ((prepaid - self.escrow) / discount.max(Jet::constant(MIN_SCALE)))
            .max(self.spot * Jet::constant(MIN_ESCROW_RATIO))
    }

    fn ratio(&self, time: f64) -> Jet {
        Jet::forward(self.knots[self.expiry].forward) / self.raw_forward(time, self.discount(time))
    }

    fn forward(&self, time: f64, discount: Jet, terminal_ratio: Jet) -> Jet {
        let exponent = time / self.schedule.times[self.expiry + 1];
        self.raw_forward(time, discount) * terminal_ratio.powf(exponent)
    }
}

#[cfg(test)]
mod tests {
    use approx::abs_diff_eq;
    use approx::assert_abs_diff_eq;

    use crate::OptionKind::Call;
    use crate::OptionKind::Put;
    use crate::american::DriftModel;
    use crate::american::TreeInputs;
    use crate::american::grid::TerminalKnot;
    use crate::american::tangent::Tangent;

    #[test]
    fn overflowing_terminal_spots_invalidate_tangent_despite_exercise_floor() {
        let tree = TreeInputs {
            underlying: 100.0,
            forward: 100.0,
            maturity: 6.0,
            rate: 0.0,
            yield_rate: 0.0,
            dividends: vec![],
            drift: DriftModel::Futures {
                discount_schedule: None,
            },
            variance_clock: None,
            steps: 4096,
        }
        .prepare();
        let tangent = Tangent::futures(tree, None, 1.0);
        for (kind, strike) in [(Call, 90.0), (Put, 110.0)] {
            let result = tangent.price(kind, strike, 5.0, 1.0).unwrap();
            assert!(result.price.is_nan());
            assert!(result.gradient.forward.is_nan());
            assert!(!result.floor_active);
        }
    }

    #[test]
    fn terminal_knot_slopes_follow_black_variance_cutoff() {
        let knot = TerminalKnot {
            time: 0.9,
            discount: 0.98,
            var_fraction: 0.6,
        };
        // Just in the money, a spurious Black tangent has substantial time value sensitivity.
        let spot = 100.;
        for (kind, sign) in [(Call, 1.), (Put, -1.)] {
            let strike = spot - sign * 2.5e-7;
            let value = |s| knot.value(kind, strike, spot, s);
            let (delta, vega) = knot.slopes(sign, strike, spot, 5e-9);
            assert_eq!(
                value(5e-9),
                knot.discount * kind.intrinsic(spot, strike),
                "{kind:?}"
            );
            assert_abs_diff_eq!(delta, sign * knot.discount, epsilon = 1e-14);
            assert_eq!(vega, 0., "{kind:?}");
            let s = 2e-8;
            let h = 1e-10;
            let (_, vega) = knot.slopes(sign, strike, spot, s);
            let fd = (value(s + h) - value(s - h)) / (2. * h);
            assert!(
                fd > 0. && abs_diff_eq!(vega, fd, epsilon = 1e-4),
                "{kind:?} vega={vega} difference={fd}"
            );
        }
    }
}
