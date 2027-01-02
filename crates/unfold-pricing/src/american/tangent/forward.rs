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

//! Spot and futures lattice construction and rollback with fixed-clock sensitivities.

use std::alloc::Layout;

use crate::OptionKind;
use crate::american::lattice::Lattice;
use crate::american::lattice::MIN_PROB;
use crate::american::tangent::jet::Jet;
use crate::american::tangent::spot::DividendSpec;
use crate::american::tangent::spot::Payment;
use crate::american::tangent::spot::Point;
use crate::american::tangent::spot::Raw;
use crate::american::tangent::spot::SpotAdjointInput;
use crate::american::tangent::spot::SpotSchedule;
use crate::american::tangent::spot::knot_weight;
use crate::american::tree::ExerciseTree;
use crate::american::tree::JUMP_DRIFT_MARGIN;
use crate::american::tree::MAX_STEP_DISCOUNT;
use crate::american::tree::MAX_STEP_GROWTH;
use crate::american::tree::MIN_SCALE;
use crate::american::tree::MIN_STEP_DISCOUNT;
use crate::american::tree::MIN_STEP_GROWTH;
use crate::american::tree::TreeSchedule;
use crate::black::black_slopes;

/// The triangular exercise trace cannot be represented or allocated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceUnavailable;

pub(super) struct TangentLattice {
    pub(super) escrowed_spot: Jet,
    min_log_jump: Jet,
    pub(super) steps: Vec<TangentStep>,
    pub(super) earlier: Vec<DiscountPath>,
}

impl TangentLattice {
    pub(super) fn futures(grid: &Lattice, tree: &ExerciseTree) -> Self {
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
            escrowed_spot: Jet::forward(tree.floor.underlying),
            steps,
            min_log_jump: Jet::constant(grid.min_log_jump),
            earlier: Vec::new(),
        }
    }

    pub(super) fn futures_scheduled(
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
            escrowed_spot: Jet::forward(tree.floor.underlying),
            steps,
            earlier,
            min_log_jump: Jet::constant(grid.min_log_jump),
        }
    }

    pub(super) fn spot(
        grid: &Lattice,
        schedule: SpotSchedule<'_>,
        dividends: impl Iterator<Item = DividendSpec>,
    ) -> (Self, Option<SpotAdjointInput>) {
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
        let input = (schedule.expiry > 0).then(|| {
            points.push(Point::new(
                &schedule,
                grid.end_time,
                start_discount,
                start_forward,
                0.,
                false,
            ));
            let maturity = schedule.schedule.times[schedule.expiry + 1];
            SpotAdjointInput {
                expiry: schedule.expiry,
                maturity,
                forward_floor: forward_floor.value,
                event_anchor: Raw::new(&schedule, maturity, schedule.schedule.discount(maturity)),
                knots: schedule.knots,
                points,
                payments,
                max_log_step,
            }
        });
        let lattice = Self {
            escrowed_spot,
            steps,
            earlier: Vec::new(),
            min_log_jump: max_log.map(grid.min_log_jump, JUMP_DRIFT_MARGIN),
        };
        (lattice, input)
    }

    pub(super) fn rollback(
        &self,
        grid: &Lattice,
        kind: OptionKind,
        sign: f64,
        strike: f64,
        sigma: Jet,
        record_trace: bool,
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
        let mut trace = record_trace
            .then(|| {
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

pub(super) struct TangentStep {
    pub(super) node: Factors,
    pub(super) events: Vec<Factors>,
}

#[derive(Default)]
pub(super) struct Factors {
    pub(super) discount: Jet,
    pub(super) growth: Jet,
    before: Jet,
    after: Jet,
}

impl Factors {
    pub(super) fn cash(&self, kind: OptionKind) -> Jet {
        match kind {
            OptionKind::Call => self.before,
            OptionKind::Put => self.after,
        }
    }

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
}

/// Log-discount slopes for one independent earlier delivery knot.
/// Separate from Jet so its size stays fixed for every tree.
pub(super) struct DiscountPath {
    steps: Vec<f64>,
    knots: Vec<f64>,
    pub(super) control: f64,
}

#[derive(Clone, Copy)]
pub(super) struct Node {
    pub(super) spot: Jet,
    pub(super) american: Jet,
    pub(super) european: Jet,
}

#[derive(Default)]
pub(super) struct Earlier {
    pub(super) discounts: Vec<f64>,
    pub(super) forwards: Vec<f64>,
    pub(super) payments: Vec<f64>,
}

pub(super) struct Trace {
    // Appended in rollback order, starting with the longest row.
    visits: Vec<Visit>,
    pub(super) terminal_delta: Vec<f64>,
    pub(super) up: f64,
    pub(super) down: f64,
    pub(super) drift_bound: bool,
    exercised: bool,
}

impl Trace {
    pub(super) fn capacity(rows: usize) -> Option<usize> {
        let count = rows.checked_mul(rows.checked_add(1)?)? / 2;
        Layout::array::<Visit>(count).ok()?;
        Some(count)
    }

    pub(super) fn exercised(&self) -> bool {
        self.exercised
    }

    pub(super) fn row(&self, level: usize) -> &[Visit] {
        let start = self.len() - (level + 1) * (level + 2) / 2;
        &self.visits[start..=start + level]
    }

    fn new(last: usize, up: f64, down: f64, drift_bound: bool) -> Result<Self, TraceUnavailable> {
        let rows = last.checked_add(1).ok_or(TraceUnavailable)?;
        let count = Self::capacity(rows).ok_or(TraceUnavailable)?;
        let mut visits = Vec::new();
        let mut terminal_delta = Vec::new();
        visits
            .try_reserve_exact(count)
            .map_err(|_| TraceUnavailable)?;
        terminal_delta
            .try_reserve_exact(rows)
            .map_err(|_| TraceUnavailable)?;
        Ok(Self {
            visits,
            terminal_delta,
            up,
            down,
            drift_bound,
            exercised: false,
        })
    }

    fn len(&self) -> usize {
        self.visits.len()
    }

    fn record(&mut self, node: Node, exercised: bool) {
        self.exercised |= exercised;
        self.visits.push(Visit {
            spot: node.spot.value,
            american: node.american.value,
            european: node.european.value,
            decision: if exercised {
                Decision::Exercise
            } else {
                Decision::Continue
            },
        });
    }

    fn event(&mut self, index: usize, value: f64, exercised: bool, e: usize) {
        let visit = &mut self.visits[index];
        visit.american = value;
        if exercised {
            self.exercised = true;
            visit.decision = Decision::Event(e);
        }
    }
}

pub(super) struct Visit {
    pub(super) spot: f64,
    pub(super) american: f64,
    pub(super) european: f64,
    pub(super) decision: Decision,
}

pub(super) enum Decision {
    Continue,
    Exercise,
    Event(usize),
}

#[cfg(test)]
mod tests {
    use crate::american::tangent::forward::Trace;
    use crate::american::tangent::forward::TraceUnavailable;

    #[test]
    fn trace_reservation_rejects_layout_and_row_count_overflow() {
        let rows = 1usize << (usize::BITS / 2);
        for last in [rows / 2 - 1, rows - 1, usize::MAX] {
            let trace = Trace::new(last, 2., 0.5, false);
            assert!(matches!(trace, Err(TraceUnavailable)), "last={last}");
        }
        assert!(Trace::new(1, 2., 0.5, false).is_ok());
    }
}
