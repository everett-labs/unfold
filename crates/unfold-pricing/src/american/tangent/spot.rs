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

//! Spot curve interpolation and cash dividend geometry for fixed-clock sensitivities.

use crate::american::lattice::Lattice;
use crate::american::tangent::jet::Jet;
use crate::american::tree::CashDividend;
use crate::american::tree::MIN_ESCROW_RATIO;
use crate::american::tree::MIN_SCALE;
use crate::american::tree::TreeSchedule;
use crate::american::tree::effective_drop;
use crate::american::tree::group_dividends;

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

pub(super) struct SpotSchedule<'a> {
    knots: Vec<SpotKnot>,
    expiry: usize,
    schedule: &'a TreeSchedule<'a>,
    spot: Jet,
    has_published_payment: bool,
    escrow: Jet,
}

impl<'a> SpotSchedule<'a> {
    pub(super) fn new(
        expiry: usize,
        schedule: &'a TreeSchedule<'a>,
        knots: Vec<SpotKnot>,
        spot: f64,
        grid: &Lattice,
        dividends: impl Iterator<Item = DividendSpec>,
    ) -> (Self, Vec<Payment>) {
        let mut curve = Self {
            has_published_payment: knots.get(expiry).is_some_and(|knot| knot.published),
            knots,
            expiry,
            schedule,
            spot: Jet::spot(spot),
            escrow: Jet::default(),
        };
        let (payments, has_escrowed_payment) = curve.payments(grid, dividends);
        curve.escrow = if has_escrowed_payment {
            Jet::payment_pv(grid.escrow_pv)
        } else {
            Jet::constant(grid.escrow_pv)
        };
        (curve, payments)
    }

    pub(super) fn maturity(&self) -> f64 {
        self.schedule.times[self.expiry + 1]
    }

    pub(super) fn has_earlier_knots(&self) -> bool {
        self.expiry > 0
    }

    pub(super) fn escrowed_spot(&self) -> Jet {
        self.spot - self.escrow
    }

    pub(super) fn forward_floor(&self) -> Jet {
        // A binding denominator floor still moves with spot.
        self.spot.scale(MIN_SCALE)
    }

    pub(super) fn discount(&self, time: f64) -> Jet {
        let discount = self.schedule.discount(time);
        let expiry_discount = self.knots[self.expiry].discount;
        let slope =
            discount * knot_weight(&self.schedule.times[1..], self.expiry, time) / expiry_discount;
        Jet::with_discount(discount, slope)
    }

    pub(super) fn ratio(&self, time: f64) -> Jet {
        Jet::forward(self.knots[self.expiry].forward) / self.raw_forward(time, self.discount(time))
    }

    pub(super) fn forward(&self, time: f64, discount: Jet, terminal_ratio: Jet) -> Jet {
        let exponent = time / self.maturity();
        self.raw_forward(time, discount) * terminal_ratio.powf(exponent)
    }

    pub(super) fn point(
        &self,
        time: f64,
        discount: Jet,
        forward: Jet,
        remaining: f64,
        event: bool,
    ) -> Point {
        Point {
            time,
            raw: Raw::new(self, time, discount.value),
            discount: discount.value,
            forward: forward.value,
            remaining,
            event,
        }
    }

    pub(super) fn into_adjoint_input(
        self,
        points: Vec<Point>,
        payments: Vec<Payment>,
        max_log_step: Option<usize>,
    ) -> Option<SpotAdjointInput> {
        self.has_earlier_knots().then(|| {
            let maturity = self.maturity();
            SpotAdjointInput {
                expiry: self.expiry,
                maturity,
                forward_floor: self.forward_floor().value,
                event_anchor: Raw::new(&self, maturity, self.schedule.discount(maturity)),
                knots: self.knots,
                points,
                payments,
                max_log_step,
            }
        })
    }

    fn payments(
        &self,
        grid: &Lattice,
        dividends: impl Iterator<Item = DividendSpec>,
    ) -> (Vec<Payment>, bool) {
        if grid.escrow_pv == 0.0 {
            return (Vec::new(), false);
        }
        let maturity = self.maturity();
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
            let originals = if self.has_earlier_knots() {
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
}

pub(super) struct Payment {
    pub(super) originals: Vec<Original>,
    pub(super) time: f64,
    pub(super) amount: Jet,
    pub(super) pv: Jet,
}

pub(super) struct Original {
    pub(super) window: usize,
    pub(super) span: Span,
    pub(super) discount: f64,
    pub(super) cash: f64,
}

impl Original {
    fn new(schedule: &SpotSchedule<'_>, event: &DividendSpec, discount: f64) -> Self {
        Self {
            window: schedule.schedule.times[1..].partition_point(|&t| t < event.latest),
            span: Span::new(schedule, event.time),
            discount,
            cash: event.cash,
        }
    }
}

pub(super) struct Point {
    pub(super) time: f64,
    pub(super) raw: Raw,
    pub(super) discount: f64,
    pub(super) forward: f64,
    pub(super) remaining: f64,
    pub(super) event: bool,
}

// The derivatives of log(raw forward) at one interpolation point.
pub(super) struct Raw {
    pub(super) span: Span,
    pub(super) prepaid: f64,
    pub(super) net: f64,
    pub(super) discount_active: bool,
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
}

// The schedule includes the fixed origin. Only the two adjacent knots
// receive a derivative, even at a rounded endpoint beyond maturity.
#[derive(Clone, Copy)]
pub(super) struct Span {
    left: usize,
    right_weight: f64,
}

impl Span {
    pub(super) fn add(self, bars: &mut [f64], value: f64) {
        for (k, weight) in self.weights() {
            bars[k] += weight * value;
        }
    }

    fn new(schedule: &SpotSchedule<'_>, time: f64) -> Self {
        let times = schedule.schedule.times;
        // A rounded endpoint can reach the next expiry, but never goes beyond it.
        let right = times
            .partition_point(|&t| t <= time)
            .min((schedule.expiry + 2).min(times.len() - 1))
            .max(1);
        let left = right - 1;
        Self {
            left,
            right_weight: ((time - times[left]) / (times[right] - times[left])).clamp(0., 1.),
        }
    }

    fn weights(self) -> [(usize, f64); 2] {
        [
            (self.left, 1. - self.right_weight),
            (self.left + 1, self.right_weight),
        ]
    }
}

/// Geometry retained only when there are earlier spot knots to differentiate.
pub(super) struct SpotAdjointInput {
    pub(super) expiry: usize,
    pub(super) maturity: f64,
    pub(super) forward_floor: f64,
    pub(super) knots: Vec<SpotKnot>,
    pub(super) points: Vec<Point>,
    pub(super) payments: Vec<Payment>,
    pub(super) event_anchor: Raw,
    pub(super) max_log_step: Option<usize>,
}

pub(super) fn knot_weight(times: &[f64], expiry: usize, time: f64) -> f64 {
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
