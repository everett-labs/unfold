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

use std::iter;

use crate::OptionKind;
use crate::american::lattice::MIN_PROB;
use crate::american::tangent::forward::Decision;
use crate::american::tangent::forward::Earlier;
use crate::american::tangent::forward::TangentLattice;
use crate::american::tangent::forward::TangentStep;
use crate::american::tangent::forward::Trace;
use crate::american::tangent::forward::Visit;
use crate::american::tangent::spot::Payment;
use crate::american::tangent::spot::Point;
use crate::american::tangent::spot::Raw;
use crate::american::tangent::spot::SpotAdjointInput;
use crate::american::tangent::spot::SpotKnot;
use crate::american::tree::JUMP_DRIFT_MARGIN;
use crate::american::tree::MAX_STEP_DISCOUNT;
use crate::american::tree::MAX_STEP_GROWTH;
use crate::american::tree::MIN_SCALE;
use crate::american::tree::MIN_STEP_DISCOUNT;
use crate::american::tree::MIN_STEP_GROWTH;

pub(super) struct SpotAdjoint {
    expiry: usize,
    maturity: f64,
    forward_floor: f64,
    knots: Vec<SpotKnot>,
    points: Vec<Point>,
    links: Vec<Link>,
    payments: Vec<Payment>,
    event_anchor: Raw,
    jump_source: Option<(usize, f64)>,
}

impl SpotAdjoint {
    pub(super) fn new(steps: &[TangentStep], input: SpotAdjointInput) -> Self {
        let SpotAdjointInput {
            expiry,
            maturity,
            forward_floor,
            knots,
            points,
            payments,
            event_anchor,
            max_log_step,
        } = input;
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

    pub(super) fn backprop(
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
                curve.project(raw, slope.forward);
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
            curve.project(&last.raw, -node_ratio);
        }
        curve.project(&self.event_anchor, -event_ratio);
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

struct CurveBars {
    discount: Vec<f64>,
    prepaid: Vec<f64>,
    escrow: f64,
}

impl CurveBars {
    fn project(&mut self, raw: &Raw, weight: f64) {
        if raw.net > 0. {
            let scale = weight / raw.net;
            raw.span.add(&mut self.prepaid, raw.prepaid * scale);
            self.escrow -= scale;
            if raw.discount_active {
                raw.span.add(&mut self.discount, -weight);
            }
        }
    }
}

// A regular interval and its off-grid events share their starting point.
// Slopes are with respect to the log of the end / start ratio.
struct Link {
    start: usize,
    end: usize,
    discount: f64,
    growth: f64,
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
