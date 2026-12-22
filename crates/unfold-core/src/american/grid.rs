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

//! Build the recombining grid for S* = spot minus the value of remaining
//! cash dividends. Restore those dividends whenever exercise is considered.

use super::ExerciseTree;
use super::TreeInputs;
use crate::carry::CashDividend;
use crate::carry::TreeSchedule;
use crate::interpolation::interp_clamped;

// Shared bounds for the scalar grid and its tangent.
pub(super) const MIN_STEP_DISCOUNT: f64 = 1e-6;
pub(super) const MAX_STEP_DISCOUNT: f64 = 1.05;
pub(super) const MIN_STEP_GROWTH: f64 = 0.5;
pub(super) const MAX_STEP_GROWTH: f64 = 2.0;
pub(super) const MIN_ESCROW_RATIO: f64 = 1e-6;
pub(super) const MIN_SCALE: f64 = 1e-12;
pub(super) const JUMP_DRIFT_MARGIN: f64 = 1.25;

const EX_DATE_TOL: f64 = 1e-12;

pub(super) struct Lattice {
    pub escrowed_spot: f64,
    pub escrow_pv: f64,
    pub variance_dt: f64,
    pub min_log_jump: f64,
    pub steps: Vec<Step>,
    pub end_time: f64,
    pub last_dt: f64,
    pub last_rate: f64,
    pub last_yield: f64,
}

/// Discount and expected growth over a single calendar interval.
pub(super) struct Step {
    pub time: f64,
    pub dt: f64,
    pub discount: f64,
    pub growth: f64,
    /// Cash still escrowed immediately after this node.
    pub remaining_pv: f64,
    /// Cash paid at this node, available only before the drop.
    pub node_dividend: f64,
    pub events: Vec<ExDividend>,
}

/// Exercise at an ex-date between nodes. Discount and growth run only
/// from the preceding node to the event.
pub(super) struct ExDividend {
    pub time: f64,
    pub discount: f64,
    pub growth: f64,
    pub pv_before: f64,
    pub pv_after: f64,
}

struct Level {
    time: f64,
    discount: f64,
    escrowed_forward: f64,
}

impl Level {
    /// The same one-step bounds apply at grid dates and off-grid ex-dates.
    fn factors_to(&self, discount: f64, escrowed_forward: f64) -> (f64, f64) {
        let discount =
            (discount / self.discount.max(MIN_SCALE)).clamp(MIN_STEP_DISCOUNT, MAX_STEP_DISCOUNT);
        let growth = (escrowed_forward / self.escrowed_forward.max(MIN_SCALE))
            .clamp(MIN_STEP_GROWTH, MAX_STEP_GROWTH);
        (discount, growth)
    }
}

impl TreeInputs<'_> {
    pub(super) fn prepare(mut self) -> ExerciseTree {
        let t = self.maturity;
        if t <= 1e-10 {
            self.schedule = None;
        }
        let discount = self.discount(t);
        self.dividends
            .retain(|d| d.time > 0.0 && d.time < t && d.amount > 0.0);
        let mut pv: f64 = self
            .dividends
            .iter()
            .map(|d| d.amount * self.discount(d.time))
            .sum();
        // Escrow only plausible cash flows. Otherwise keep the continuous yield.
        if !(pv > 0.0 && pv < 0.8 * self.underlying) {
            self.dividends.clear();
            pv = 0.0;
        }
        let escrowed_spot = self.underlying - pv;
        if self.forward <= 0.0 || self.forward.is_nan() {
            self.forward = escrowed_spot * ((self.rate - self.yield_rate) * t).exp();
        }
        if pv > 0.0 {
            self.yield_rate =
                self.rate - (self.forward / escrowed_spot).max(1e-12).ln() / t.max(1e-8);
        }
        ExerciseTree {
            floor: super::ExerciseFloor::immediate(self.underlying),
            forward: self.forward,
            maturity: t,
            discount,
            lattice: (t > 1e-10).then(|| self.lattice(escrowed_spot, pv)),
        }
    }

    fn discount(&self, time: f64) -> f64 {
        match self.schedule {
            Some(curve) => curve.discount(time),
            None => (-self.rate * time).exp(),
        }
    }

    fn lattice(mut self, escrowed_spot: f64, pv: f64) -> Lattice {
        let variance_dt = self.maturity / self.steps as f64;
        let times = self.calendar_times(variance_dt);
        let levels = self.forward_path(&times, escrowed_spot, pv);
        let mut max_log_growth = 0.0_f64;
        let mut steps = Vec::with_capacity(self.steps);
        for pair in levels.windows(2) {
            let (start, end) = (&pair[0], &pair[1]);
            let dt = (end.time - start.time).max(1e-9 * self.maturity);
            let (discount, growth) = if self.schedule.is_some() {
                let (discount, growth) = start.factors_to(end.discount, end.escrowed_forward);
                max_log_growth = max_log_growth.max(growth.ln().abs());
                (discount, growth)
            } else {
                let drift = (self.rate - self.yield_rate) * dt;
                max_log_growth = max_log_growth.max(drift.abs());
                ((-self.rate * dt).exp(), drift.exp())
            };
            steps.push(Step {
                time: start.time,
                dt,
                discount,
                growth,
                remaining_pv: 0.0,
                node_dividend: 0.0,
                events: Vec::new(),
            });
        }

        // The final interval uses analytic Black–Scholes continuation.
        let last = self.steps - 1;
        let last_dt = (times[self.steps] - times[last]).max(1e-9 * self.maturity);
        let (last_rate, last_yield) = if self.schedule.is_some() {
            let rate = -steps[last].discount.ln() / last_dt;
            (rate, rate - steps[last].growth.ln() / last_dt)
        } else {
            (self.rate, self.yield_rate)
        };
        if !self.dividends.is_empty() {
            self.add_dividends(&levels, &mut steps, pv);
        }
        Lattice {
            escrowed_spot,
            escrow_pv: pv,
            variance_dt,
            // Keep even the largest drift inside the up and down jumps.
            min_log_jump: (JUMP_DRIFT_MARGIN * max_log_growth + 1e-4).max(1e-4),
            steps,
            end_time: times[self.steps],
            last_dt,
            last_rate,
            last_yield,
        }
    }

    /// Space nodes equally in cumulative ATM variance when a clock is
    /// available. Otherwise the same steps are uniform in calendar time.
    fn calendar_times(&self, uniform_dt: f64) -> Vec<f64> {
        let n = self.steps;
        if let Some((times, variances)) = self.variance_clock {
            let total = variances.last().copied().unwrap_or(0.0);
            if times.len() >= 2 && total > 1e-12 {
                let mut grid = Vec::with_capacity(n + 1);
                grid.push(0.0);
                for i in 1..n {
                    let w = (i as f64 / n as f64) * total;
                    grid.push(interp_clamped(w, variances, times));
                }
                grid.push(self.maturity);
                return grid;
            }
        }
        (0..=n).map(|i| i as f64 * uniform_dt).collect()
    }

    fn escrowed_forward(&self, curve: &TreeSchedule<'_>, time: f64, discount: f64, pv: f64) -> f64 {
        let prepaid = curve.prepaid_with_dividends(time) - pv;
        (prepaid / discount.max(MIN_SCALE)).max(MIN_ESCROW_RATIO * self.underlying)
    }

    /// Anchor the escrowed path to S* at zero and the target forward at
    /// maturity. Distribute the terminal log correction linearly in time.
    fn forward_path(&self, times: &[f64], escrowed_spot: f64, pv: f64) -> Vec<Level> {
        let mut levels: Vec<_> = times
            .iter()
            .map(|&time| {
                if let Some(curve) = self.schedule {
                    let discount = curve.discount(time);
                    let escrowed_forward = self.escrowed_forward(curve, time, discount, pv);
                    Level {
                        time,
                        discount,
                        escrowed_forward,
                    }
                } else {
                    Level {
                        time,
                        discount: 1.0,
                        escrowed_forward: escrowed_spot,
                    }
                }
            })
            .collect();
        if self.schedule.is_some() {
            levels[0].escrowed_forward = escrowed_spot;
            let end = levels[self.steps].escrowed_forward;
            if self.forward > 0.0 && end > 0.0 {
                let ratio = self.forward / end;
                for point in &mut levels[1..] {
                    point.escrowed_forward *= ratio.powf(point.time / self.maturity);
                }
            }
        }
        levels
    }

    fn remaining_pv(&self, time: f64, discount: f64) -> f64 {
        self.dividends
            .iter()
            .filter(|d| d.time > time)
            .map(|d| match self.schedule {
                Some(curve) => d.amount * curve.discount(d.time) / discount.max(1e-12),
                None => d.amount * (-self.rate * (d.time - time)).exp(),
            })
            .sum()
    }

    fn add_dividends(&mut self, levels: &[Level], steps: &mut [Step], pv: f64) {
        group_dividends(steps, &mut self.dividends);
        let nodes = &levels[..self.steps];
        for (step, point) in steps.iter_mut().zip(nodes) {
            step.remaining_pv = self.remaining_pv(point.time, point.discount);
        }
        for d in &self.dividends {
            let i = nodes.partition_point(|p| p.time <= d.time) - 1;
            let start = &nodes[i];
            if d.time == start.time {
                steps[i].node_dividend = d.amount;
                continue;
            }
            let at_event = self.discount(d.time).max(1e-12);
            let (discount, growth) = if let Some(curve) = self.schedule {
                let mut forward = self.escrowed_forward(curve, d.time, at_event, pv);
                if self.forward > 0.0 {
                    let t = self.maturity;
                    let terminal = self.escrowed_forward(curve, t, curve.discount(t), pv);
                    forward *= (self.forward / terminal).powf(d.time / t);
                }
                start.factors_to(at_event, forward)
            } else {
                let dt = d.time - start.time;
                (
                    (-self.rate * dt).exp(),
                    ((self.rate - self.yield_rate) * dt).exp(),
                )
            };
            let pv_after = self.remaining_pv(d.time, at_event);
            steps[i].events.push(ExDividend {
                time: d.time,
                discount,
                growth,
                pv_before: pv_after + d.amount,
                pv_after,
            });
        }
    }
}

pub(super) fn group_dividends<T: Copy + std::ops::Add<Output = T>>(
    steps: &[Step],
    dividends: &mut Vec<CashDividend<T>>,
) {
    // Escrow was computed at the original dates. Only the exercise
    // schedule moves jumps out of the analytic last interval.
    let cutoff = steps[steps.len() - 1].time;
    for d in dividends.iter_mut() {
        if d.time > cutoff + EX_DATE_TOL {
            d.time = (cutoff - 1e-9).max(0.5 * cutoff);
        }
        // Snap from either side using the actual calendar grid. This
        // also preserves exercise at the start of analytic continuation.
        let i = steps.partition_point(|p| p.time <= d.time + EX_DATE_TOL) - 1;
        if d.time <= steps[i].time + EX_DATE_TOL {
            d.time = steps[i].time;
        }
    }
    // All payments at one effective date form a single jump. Group
    // before valuing remaining cash so neither side sees a partial drop.
    dividends.sort_by(|a, b| a.time.total_cmp(&b.time));
    dividends.dedup_by(|next, first| {
        if next.time > first.time + EX_DATE_TOL {
            return false;
        }
        first.amount = first.amount + next.amount;
        true
    });
}
