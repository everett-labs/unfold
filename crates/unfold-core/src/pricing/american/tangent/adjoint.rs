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

//! Reverse the two value trees once, then project the resulting interval
//! sensitivities onto the sparse log-linear spot schedule.

use std::alloc::Layout;
use std::iter;

use crate::ir::carry::ImpliedDividend;
use crate::ir::contract::OptionKind;
use crate::pricing::american::grid::JUMP_DRIFT_MARGIN;
use crate::pricing::american::grid::MAX_STEP_DISCOUNT;
use crate::pricing::american::grid::MAX_STEP_GROWTH;
use crate::pricing::american::grid::MIN_ESCROW_RATIO;
use crate::pricing::american::grid::MIN_SCALE;
use crate::pricing::american::grid::MIN_STEP_DISCOUNT;
use crate::pricing::american::grid::MIN_STEP_GROWTH;
use crate::pricing::american::rollback::MIN_PROB;
use crate::pricing::american::tangent::Earlier;
use crate::pricing::american::tangent::Jet;
use crate::pricing::american::tangent::Node;
use crate::pricing::american::tangent::Payment;
use crate::pricing::american::tangent::SpotSchedule;
use crate::pricing::american::tangent::TangentLattice;
use crate::pricing::american::tangent::TangentStep;
use crate::pricing::american::unfloored_prepaid;
use crate::support::error::Result;
use crate::support::error::UnfoldError;

pub(super) struct Trace {
    // Appended in rollback order, starting with the longest row.
    visits: Vec<Visit>,
    pub(super) terminal_delta: Vec<f64>,
    up: f64,
    down: f64,
    drift_bound: bool,
    exercised: bool,
}

impl Trace {
    pub(super) fn capacity(rows: usize) -> Option<usize> {
        let count = rows.checked_mul(rows.checked_add(1)?)? / 2;
        Layout::array::<Visit>(count).ok()?;
        Some(count)
    }

    pub(super) fn new(last: usize, up: f64, down: f64, drift_bound: bool) -> Result<Self> {
        let unavailable = || UnfoldError::solver_failure("American adjoint trace too large");
        let rows = last.checked_add(1).ok_or_else(unavailable)?;
        let count = Self::capacity(rows).ok_or_else(unavailable)?;
        let mut visits = Vec::new();
        let mut terminal_delta = Vec::new();
        visits.try_reserve_exact(count).map_err(|_| unavailable())?;
        terminal_delta
            .try_reserve_exact(rows)
            .map_err(|_| unavailable())?;
        Ok(Self {
            visits,
            terminal_delta,
            up,
            down,
            drift_bound,
            exercised: false,
        })
    }

    pub(super) fn exercised(&self) -> bool {
        self.exercised
    }

    pub(super) fn len(&self) -> usize {
        self.visits.len()
    }

    pub(super) fn record(&mut self, node: Node, exercised: bool) {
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

    pub(super) fn event(&mut self, index: usize, value: f64, exercised: bool, e: usize) {
        let visit = &mut self.visits[index];
        visit.american = value;
        if exercised {
            self.exercised = true;
            visit.decision = Decision::Event(e);
        }
    }

    fn row(&self, level: usize) -> &[Visit] {
        let start = self.len() - (level + 1) * (level + 2) / 2;
        &self.visits[start..=start + level]
    }
}

impl SpotAdjoint {
    pub(super) fn backward(
        &self,
        lattice: &TangentLattice,
        trace: Trace,
        kind: OptionKind,
        strike: f64,
        american: f64,
        european: f64,
    ) -> Earlier {
        let sign = if kind == OptionKind::Call { 1. } else { -1. };
        let last = lattice.steps.len() - 1;
        let mut states = vec![State::default(); last + 1];
        states[0] = State { american, european };
        let mut bars = vec![Sensitivity::default(); self.links.len()];
        let mut jump = 0.;
        let mut escrowed_spot = 0.;
        let mut offset = 0;
        let spread = trace.up - trace.down;
        for (level, step) in lattice.steps.iter().enumerate() {
            let node = &step.node;
            let discount = node.discount.value;
            let growth = node.growth.value;
            let probability = (growth - trace.down) / spread;
            let p = probability.clamp(MIN_PROB, 1. - MIN_PROB);
            let mut prob_bar = 0.;
            let children = (level < last).then(|| trace.row(level + 1));
            let row = trace.row(level);
            // Descending indices let the next row reuse the state-price buffer.
            for i in (0..=level).rev() {
                let visit = &row[i];
                let spot = visit.spot;
                let State { american, european } = states[i];
                let mut spot_bar = 0.;
                let continuing = match visit.decision {
                    Decision::Continue => american,
                    Decision::Exercise => {
                        if sign * (spot + node.cash(kind).value - strike) > 0. {
                            spot_bar = american * sign;
                            bars[offset].cash += spot_bar;
                        }
                        0.
                    }
                    Decision::Event(e) => {
                        let event = &step.events[e];
                        let at = spot * event.growth.value + event.cash(kind).value;
                        let payoff = sign * (at - strike);
                        if payoff > 0. {
                            let bar = &mut bars[offset + 1 + e];
                            let delta = american * event.discount.value * sign;
                            bar.discount += american * payoff;
                            bar.growth += delta * spot;
                            bar.cash += delta;
                            spot_bar = delta * event.growth.value;
                        }
                        0.
                    }
                };
                if let Some(children) = children {
                    let weighted = |v: &Visit| {
                        continuing * (v.american - v.european)
                            + (continuing + european) * v.european
                    };
                    let low = weighted(&children[i]);
                    let high = weighted(&children[i + 1]);
                    bars[offset].discount += p * high + (1. - p) * low;
                    prob_bar += discount * (high - low);
                    let up = discount * p;
                    let down = discount * (1. - p);
                    states[i + 1].american += up * continuing;
                    states[i + 1].european += up * european;
                    states[i] = State {
                        american: down * continuing,
                        european: down * european,
                    };
                } else {
                    let weight = continuing + european;
                    let delta = weight * discount * trace.terminal_delta[i];
                    bars[offset].discount += weight * (visit.european / discount);
                    bars[offset].growth += delta * spot;
                    spot_bar += delta * growth;
                }
                escrowed_spot += spot_bar * (spot / lattice.escrowed_spot.value);
                jump += spot_bar * spot * (2. * i as f64 - level as f64);
            }
            if (MIN_PROB..=1. - MIN_PROB).contains(&probability) {
                bars[offset].growth += prob_bar / spread;
                jump += prob_bar * (trace.down - p * (trace.up + trace.down)) / spread;
            }
            offset += 1 + step.events.len();
        }
        if trace.drift_bound {
            if let Some((index, slope)) = self.jump_source {
                bars[index].growth += jump * slope;
            }
        }
        self.project(kind, bars, -escrowed_spot)
    }
}

// The schedule includes the fixed origin. Only the two adjacent knots
// receive a derivative, even at a rounded endpoint beyond maturity.
#[derive(Clone, Copy)]
pub(super) struct Span {
    left: usize,
    right_weight: f64,
}

impl Span {
    pub(super) fn new(schedule: &SpotSchedule<'_>, time: f64) -> Self {
        let times = schedule.schedule.times();
        // A rounded endpoint can reach the next expiry, but never goes beyond it.
        let right = times
            .partition_point(|&t| t <= time)
            .clamp(1, (schedule.expiry + 2).min(times.len() - 1));
        let left = right - 1;
        Self {
            left,
            right_weight: ((time - times[left]) / (times[right] - times[left])).clamp(0., 1.),
        }
    }

    pub(super) fn weights(self) -> [(usize, f64); 2] {
        [
            (self.left, 1. - self.right_weight),
            (self.left + 1, self.right_weight),
        ]
    }

    fn add(self, bars: &mut [f64], value: f64) {
        for (k, weight) in self.weights() {
            bars[k] += weight * value;
        }
    }
}

pub(super) struct Original {
    window: usize,
    span: Span,
    discount: f64,
    cash: f64,
}

impl Original {
    pub(super) fn new(schedule: &SpotSchedule<'_>, event: &ImpliedDividend, discount: f64) -> Self {
        Self {
            window: schedule.carry.times.partition_point(|&t| t < event.latest),
            span: Span::new(schedule, event.estimated_time),
            discount,
            cash: event.estimated_cash,
        }
    }
}

pub(super) struct Point {
    time: f64,
    raw: Raw,
    discount: f64,
    forward: f64,
    remaining: f64,
    event: bool,
}

impl Point {
    pub(super) fn new(
        schedule: &SpotSchedule<'_>,
        time: f64,
        discount: Jet,
        forward: Jet,
        remaining: f64,
        event: bool,
    ) -> Self {
        Self {
            time,
            raw: Raw::new(schedule, time, discount.value),
            discount: discount.value,
            forward: forward.value,
            remaining,
            event,
        }
    }
}

pub(super) struct SpotAdjoint {
    expiry: usize,
    maturity: f64,
    forward_floor: f64,
    knots: Vec<Knot>,
    points: Vec<Point>,
    links: Vec<Link>,
    payments: Vec<Payment>,
    event_anchor: Raw,
    jump_source: Option<(usize, f64)>,
}

impl SpotAdjoint {
    pub(super) fn new(
        schedule: &SpotSchedule<'_>,
        steps: &[TangentStep],
        points: Vec<Point>,
        payments: Vec<Payment>,
        max_log_step: Option<usize>,
    ) -> Self {
        let carry = schedule.carry;
        let expiry = schedule.expiry;
        let maturity = carry.times[expiry];
        debug_assert!(carry.dividend_pv_steps().is_some());
        let published = carry.dividend_pv_steps().unwrap_or(&[]);
        let knots: Vec<_> = published
            .iter()
            .take(expiry + 2)
            .enumerate()
            .map(|(k, &pv)| Knot {
                discount: carry.d[k],
                forward: carry.f[k],
                unfloored_prepaid: unfloored_prepaid(carry, k),
                published: pv > 0.,
            })
            .collect();

        let forward_floor = schedule.forward_floor().value;
        let mut links = Vec::with_capacity(points.len() - 1);
        let mut jump_source = None;
        for (level, step) in steps.iter().enumerate() {
            let start = links.len();
            let next = start + 1 + step.events.len();
            let from = &points[start];
            if Some(level) == max_log_step {
                let growth = step.node.growth.value;
                let slope = JUMP_DRIFT_MARGIN * growth.ln().signum() / growth;
                jump_source = Some((start, slope));
            }
            for end in iter::once(next).chain(start + 1..next) {
                let to = &points[end];
                // An event discount below MIN_SCALE is constant both as a
                // numerator and as a cash divisor. Its payment PV still uses D(t).
                let numerator = if to.event {
                    to.discount.max(MIN_SCALE)
                } else {
                    to.discount
                };
                let d = numerator / from.discount.max(MIN_SCALE);
                let g = to.forward / from.forward.max(forward_floor);
                let discount = if (MIN_STEP_DISCOUNT..=MAX_STEP_DISCOUNT).contains(&d) {
                    d
                } else {
                    0.
                };
                let growth = if (MIN_STEP_GROWTH..=MAX_STEP_GROWTH).contains(&g) {
                    g
                } else {
                    0.
                };
                links.push(Link {
                    start,
                    end,
                    discount,
                    growth,
                });
            }
        }
        let event_anchor = Raw::new(schedule, maturity, schedule.schedule.discount(maturity));
        Self {
            expiry,
            maturity,
            forward_floor,
            knots,
            points,
            links,
            payments,
            event_anchor,
            jump_source,
        }
    }

    fn project(&self, kind: OptionKind, bars: Vec<Sensitivity>, escrow: f64) -> Earlier {
        #[derive(Clone, Copy, Default)]
        struct LogPoint {
            discount: f64,
            forward: f64,
        }
        let mut log = vec![LogPoint::default(); self.points.len()];
        for (link, bar) in self.links.iter().zip(&bars) {
            let start = &self.points[link.start];
            let end = &self.points[link.end];
            let d = bar.discount * link.discount;
            let f = bar.growth * link.growth;
            if start.raw.discount_active {
                log[link.start].discount -= d;
            }
            if start.forward >= self.forward_floor {
                log[link.start].forward -= f;
            }
            if !end.event || end.raw.discount_active {
                log[link.end].discount += d;
            }
            log[link.end].forward += f;
        }

        let mut curve = CurveBars {
            discount: vec![0.; self.knots.len() + 1],
            prepaid: vec![0.; self.knots.len() + 1],
            escrow,
        };
        let mut earlier = Earlier {
            discounts: vec![0.; self.expiry],
            forwards: vec![0.; self.expiry],
            payments: if self.knots[..self.expiry].iter().any(|k| k.published) {
                vec![0.; self.expiry]
            } else {
                Vec::new()
            },
        };
        let mut node_ratio = 0.;
        let mut event_ratio = 0.;
        let mut remaining = 0.;
        let mut payments = self.payments.iter().peekable();
        for (i, (point, slope)) in self.points.iter().zip(log).enumerate() {
            let raw = &point.raw;
            if i == 0 {
                curve.escrow -= slope.forward / point.forward;
            } else {
                raw.project(slope.forward, &mut curve);
                let correction = slope.forward * (point.time / self.maturity);
                if point.event {
                    event_ratio += correction;
                } else {
                    node_ratio += correction;
                }
            }

            // Cash still owed at every earlier exercise date shares this
            // payment's effective PV. Accumulate its weight as a prefix sum.
            let cash = bars.get(i).map_or(0., |b| b.cash);
            let mut discount = slope.discount;
            if raw.discount_active {
                discount -= cash * point.remaining;
            }
            if let Some(payment) = payments.next_if(|p| p.time == point.time) {
                let paid = if kind == OptionKind::Call { cash } else { 0. };
                let amount = paid + remaining * point.discount;
                discount += remaining * payment.pv.value;
                for original in &payment.originals {
                    original
                        .span
                        .add(&mut curve.discount, -amount * original.cash);
                    if original.window < self.expiry {
                        earlier.payments[original.window] += amount / original.discount;
                    }
                }
            }
            raw.span.add(&mut curve.discount, discount);
            remaining += cash / point.discount.max(MIN_SCALE);
        }
        // Grid nodes and off-grid exercises have distinct terminal normalizations.
        if let Some(last) = self.points.last() {
            last.raw.project(-node_ratio, &mut curve);
        }
        self.event_anchor.project(-event_ratio, &mut curve);
        for payment in &self.payments {
            for original in &payment.originals {
                if original.window < self.expiry {
                    earlier.payments[original.window] += curve.escrow;
                }
            }
        }

        // The published PV of window i enters every prepaid knot from i on,
        // even when the tree rejected escrow or rounded past the target date.
        let mut suffix = 0.;
        for (k, knot) in self.knots.iter().enumerate().rev() {
            let prepaid = knot
                .unfloored_prepaid
                .map_or(0., |value| curve.prepaid[k + 1] / value);
            suffix += prepaid;
            if k < self.expiry {
                earlier.forwards[k] = prepaid * knot.discount;
                earlier.discounts[k] =
                    curve.discount[k + 1] / knot.discount + prepaid * knot.forward;
                if knot.published {
                    earlier.payments[k] += suffix;
                }
            }
        }
        earlier
    }
}
enum Decision {
    Continue,
    Exercise,
    Event(usize),
}
struct Visit {
    spot: f64,
    american: f64,
    european: f64,
    decision: Decision,
}
#[derive(Clone, Copy, Default)]
struct State {
    american: f64,
    european: f64,
}
#[derive(Clone, Copy, Default)]
struct Sensitivity {
    discount: f64,
    growth: f64,
    cash: f64,
}
struct Knot {
    discount: f64,
    forward: f64,
    unfloored_prepaid: Option<f64>,
    published: bool,
}
// The derivatives of log(raw forward) at one interpolation point.
struct Raw {
    span: Span,
    prepaid: f64,
    net: f64,
    discount_active: bool,
}

impl Raw {
    fn new(schedule: &SpotSchedule<'_>, time: f64, discount: f64) -> Self {
        let prepaid = schedule.schedule.prepaid_with_dividends(time);
        let net = prepaid - schedule.escrow.value;
        // Jet::max keeps the raw forward on equality with the escrow floor.
        let active = net / discount.max(MIN_SCALE) >= schedule.spot.value * MIN_ESCROW_RATIO;
        Self {
            span: Span::new(schedule, time),
            prepaid,
            net: if active { net } else { 0. },
            discount_active: discount >= MIN_SCALE,
        }
    }

    fn project(&self, weight: f64, bars: &mut CurveBars) {
        if self.net > 0. {
            let scale = weight / self.net;
            self.span.add(&mut bars.prepaid, self.prepaid * scale);
            bars.escrow -= scale;
            if self.discount_active {
                self.span.add(&mut bars.discount, -weight);
            }
        }
    }
}
struct CurveBars {
    discount: Vec<f64>,
    prepaid: Vec<f64>,
    escrow: f64,
}
// A regular interval and its off-grid events share their starting point.
// Slopes are with respect to the log of the end / start ratio.
struct Link {
    start: usize,
    end: usize,
    discount: f64,
    growth: f64,
}
