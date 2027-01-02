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

//! Build the recombining grid for S* = spot minus the value of remaining
//! cash dividends. Restore those dividends whenever exercise is considered.

use unfold_math::interp_clamped;
use unfold_math::interp_clamped_by;
use unfold_math::log_ratio;
use unfold_math::monotone_lerp;

use crate::OptionKind;
use crate::american::lattice::ExerciseEvent;
use crate::american::lattice::FINE;
use crate::american::lattice::FRONT;
use crate::american::lattice::Lattice;
use crate::american::lattice::Resolution;
use crate::american::lattice::Step;
use crate::american::lattice::TerminalKnot;
use crate::american::lattice::TreePrices;
use crate::american::lattice::finite_max;
use crate::american::lattice::payoff;
use crate::black::black_price;

/// Strike-independent data for one expiry and one choice of tree size.
pub struct ExerciseTree {
    pub(super) floor: ExerciseFloor,
    pub(super) forward: f64,
    pub(super) maturity: f64,
    pub(super) discount: f64,
    // Time accumulated on the target expiry's variance clock at each earlier futures expiry.
    earlier_variance_times: Vec<f64>,
    pub(super) lattice: Option<Lattice>,
}

impl ExerciseTree {
    pub fn continuous_spot(
        spot: f64,
        forward: f64,
        maturity: f64,
        rate: f64,
        steps: usize,
    ) -> Self {
        TreeInputs {
            underlying: spot,
            forward,
            maturity,
            rate,
            yield_rate: rate - log_ratio(forward, spot) / maturity,
            dividends: Vec::new(),
            drift: DriftModel::ContinuousSpot,
            variance_clock: None,
            min_steps: steps,
        }
        .prepare()
    }

    /// Include earlier listed exercise dates in addition to immediate exercise.
    pub fn with_floor(self, floor: ExerciseFloor) -> Self {
        Self { floor, ..self }
    }

    pub fn forward(&self) -> f64 {
        self.forward
    }

    pub fn maturity(&self) -> f64 {
        self.maturity
    }

    pub fn discount(&self) -> f64 {
        self.discount
    }

    pub fn exercise_floor(&self, kind: OptionKind, strike: f64) -> f64 {
        self.floor.value(kind, strike)
    }

    pub fn price(&self, kind: OptionKind, strike: f64, sigma: f64) -> TreePrices {
        let european = black_price(
            kind,
            self.forward,
            strike,
            self.maturity,
            sigma,
            self.discount,
        );
        let intrinsic = payoff(kind, self.floor.underlying, strike);
        let american = self.lattice.as_ref().map_or_else(
            || finite_max(european, intrinsic),
            |lattice| lattice.price(kind, strike, sigma, european, intrinsic),
        );
        let american = self
            .earlier_exercises(kind, strike, sigma)
            .fold(american, |value, (_, exercise)| finite_max(value, exercise));
        let american = finite_max(american, self.exercise_floor(kind, strike));
        TreePrices::new(american, european)
    }

    pub fn exercise_premium(&self, kind: OptionKind, strike: f64, sigma: f64) -> f64 {
        self.price(kind, strike, sigma).premium()
    }

    // Stopping on one listed date is admissible even when grid spacing or a
    // step discount bound hides the peak. Use the same variance clock as the tree.
    pub(super) fn earlier_exercises(
        &self,
        kind: OptionKind,
        strike: f64,
        sigma: f64,
    ) -> impl Iterator<Item = (f64, f64)> {
        self.earlier_variance_times
            .iter()
            .zip(&self.floor.earlier)
            .map(move |(&t, &(f, d))| (t, black_price(kind, f, strike, t, sigma, d)))
    }
}

/// Tree parameters for one maturity. Supply at least two steps. A variance
/// clock pairs calendar times with cumulative variances, both starting at zero.
pub struct TreeInputs<'a> {
    pub underlying: f64,
    pub forward: f64,
    pub maturity: f64,
    pub rate: f64,
    pub yield_rate: f64,
    pub dividends: Vec<CashDividend>,
    pub drift: DriftModel<'a>,
    pub variance_clock: Option<(&'a [f64], &'a [f64])>,
    /// Minimum number of steps before refinement. For maturities over one year,
    /// spot trees use at least `(75.0 * maturity).round().min(150.0)` steps.
    /// Futures trees use `min_steps` directly. Values below two skip the lattice.
    pub min_steps: usize,
}

impl TreeInputs<'_> {
    pub fn prepare(self) -> ExerciseTree {
        self.build(Resolution::Uniform)
    }

    pub fn prepare_refined(self) -> ExerciseTree {
        self.build(Resolution::Refined)
    }

    fn build(mut self, requested: Resolution) -> ExerciseTree {
        let t = self.maturity;
        let discount = if t <= 1e-10 {
            (-self.rate * t).exp()
        } else {
            self.discount(t)
        };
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
        let earlier_variance_times = match self.drift {
            DriftModel::Futures {
                discount_schedule: Some(curve),
            } => match VarianceClock::usable(self.variance_clock) {
                Some(clock) => clock.variances[1..clock.variances.len() - 1]
                    .iter()
                    .map(|v| t * (v / clock.total))
                    .collect(),
                None => {
                    let times = curve.times;
                    let last = times.partition_point(|&time| time < t);
                    times[1..last].to_vec()
                }
            },
            _ => Vec::new(),
        };
        ExerciseTree {
            earlier_variance_times,
            floor: ExerciseFloor::immediate(self.underlying),
            forward: self.forward,
            maturity: t,
            discount,
            lattice: (self.min_steps >= 2 && t > 1e-10).then(|| {
                let steps = self.effective_steps();
                self.lattice(escrowed_spot, pv, steps, requested.resolve(steps))
            }),
        }
    }

    fn effective_steps(&self) -> usize {
        match self.drift {
            DriftModel::Spot(_) | DriftModel::ContinuousSpot if self.maturity > 1.0 => self
                .min_steps
                .max((75.0 * self.maturity).round().min(150.0) as usize),
            DriftModel::Spot(_) | DriftModel::ContinuousSpot | DriftModel::Futures { .. } => {
                self.min_steps
            }
        }
    }

    fn lattice(
        mut self,
        escrowed_spot: f64,
        pv: f64,
        n_coarse: usize,
        resolution: Resolution,
    ) -> Lattice {
        let variance_dt = self.maturity / n_coarse as f64;
        let (fine_steps, start) = match resolution {
            Resolution::Uniform => (0, 0),
            Resolution::Refined => (FINE, FRONT),
        };
        // Map each point through the variance clock before assigning events.
        // A carry knot or dividend can land exactly on a refined date.
        let times: Vec<_> = (0..fine_steps)
            .map(|i| self.node_time(i, 4 * n_coarse, variance_dt * 0.25))
            .chain((start..=n_coarse).map(|i| self.node_time(i, n_coarse, variance_dt)))
            .collect();
        let n_steps = times.len() - 1;
        let levels = self.forward_path(&times, escrowed_spot, pv);
        let mut max_log_growth = 0.0_f64;
        let mut steps = Vec::with_capacity(n_steps);
        for (i, pair) in levels.windows(2).enumerate() {
            let scale = if i < fine_steps { 2.0 } else { 1.0 };
            let (start, end) = (&pair[0], &pair[1]);
            let dt = (end.time - start.time).max(1e-9 * self.maturity);
            let (discount, growth) = match self.drift {
                DriftModel::Spot(_) => {
                    let (discount, growth) =
                        start.factors_to(end.discount, end.escrowed_forward, self.underlying);
                    max_log_growth = max_log_growth.max(scale * growth.ln().abs());
                    (discount, growth)
                }
                DriftModel::ContinuousSpot => {
                    let drift = (self.rate - self.yield_rate) * dt;
                    max_log_growth = max_log_growth.max(scale * drift.abs());
                    ((-self.rate * dt).exp(), drift.exp())
                }
                DriftModel::Futures { discount_schedule } => {
                    let discount = match discount_schedule {
                        Some(_) => start.discount_to(end.discount),
                        None => (-self.rate * dt).exp(),
                    };
                    (discount, 1.0)
                }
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
        let last = n_steps - 1;
        let last_dt = (times[n_steps] - times[last]).max(1e-9 * self.maturity);
        let step_rate = || -steps[last].discount.ln() / last_dt;
        let (last_rate, last_yield) = match self.drift {
            DriftModel::Spot(_) => {
                let rate = step_rate();
                (rate, rate - steps[last].growth.ln() / last_dt)
            }
            DriftModel::ContinuousSpot => (self.rate, self.yield_rate),
            DriftModel::Futures { discount_schedule } => {
                let rate = discount_schedule.map_or(self.rate, |_| step_rate());
                (rate, rate)
            }
        };
        let last_knots = self.terminal_knots(&levels[last], n_coarse, last_dt);
        if !self.dividends.is_empty() {
            self.add_dividends(&levels, &mut steps, pv);
        }
        if resolution == Resolution::Refined {
            self.add_schedule_knots(&levels, &mut steps, pv);
        }
        Lattice {
            resolution,
            escrowed_spot,
            escrow_pv: pv,
            variance_dt,
            // Keep even the largest drift inside the up and down jumps.
            min_log_jump: (JUMP_DRIFT_MARGIN * max_log_growth + 1e-4).max(1e-4),
            steps,
            end_time: times[n_steps],
            last_dt,
            last_rate,
            last_yield,
            last_knots,
        }
    }

    /// Anchor the escrowed path to S* at zero and the target forward at
    /// maturity. Distribute the terminal log correction linearly in time.
    fn forward_path(&self, times: &[f64], escrowed_spot: f64, pv: f64) -> Vec<Level> {
        let mut levels: Vec<_> = times
            .iter()
            .map(|&time| {
                let discount = self
                    .drift
                    .discount_schedule()
                    .map_or(1.0, |curve| curve.discount(time));
                let escrowed_forward = match self.drift {
                    DriftModel::Spot(curve) => self.escrowed_forward(curve, time, discount, pv),
                    _ => escrowed_spot,
                };
                Level {
                    time,
                    discount,
                    escrowed_forward,
                }
            })
            .collect();
        if let DriftModel::Spot(_) = self.drift {
            levels[0].escrowed_forward = escrowed_spot;
            let end = levels[levels.len() - 1].escrowed_forward;
            if self.forward > 0.0 && end > 0.0 {
                let ratio = self.forward / end;
                for point in &mut levels[1..] {
                    point.escrowed_forward *= ratio.powf(point.time / self.maturity);
                }
            }
        }
        levels
    }

    fn escrowed_forward(&self, curve: &TreeSchedule<'_>, time: f64, discount: f64, pv: f64) -> f64 {
        let prepaid = curve.prepaid_with_dividends(time) - pv;
        (prepaid / discount.max(MIN_SCALE)).max(MIN_ESCROW_RATIO * self.underlying)
    }

    fn discount(&self, time: f64) -> f64 {
        match self.drift.discount_schedule() {
            Some(curve) => curve.discount(time),
            None => (-self.rate * time).exp(),
        }
    }

    fn remaining_pv(&self, time: f64, discount: f64) -> f64 {
        self.dividends
            .iter()
            .filter(|d| d.time > time)
            .map(|d| match self.drift {
                DriftModel::Spot(curve) => d.amount * curve.discount(d.time) / discount.max(1e-12),
                _ => d.amount * (-self.rate * (d.time - time)).exp(),
            })
            .sum()
    }

    fn add_dividends(&mut self, levels: &[Level], steps: &mut [Step], pv: f64) {
        for d in &mut self.dividends {
            d.time = effective_drop(steps, d.time);
        }
        group_dividends(&mut self.dividends, |a, b| *a += *b);
        let nodes = &levels[..steps.len()];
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
            let (discount, growth) = if let DriftModel::Spot(curve) = self.drift {
                let mut forward = self.escrowed_forward(curve, d.time, at_event, pv);
                if self.forward > 0.0 {
                    let t = self.maturity;
                    let terminal = self.escrowed_forward(curve, t, curve.discount(t), pv);
                    forward *= (self.forward / terminal).powf(d.time / t);
                }
                start.factors_to(at_event, forward, self.underlying)
            } else {
                let dt = d.time - start.time;
                (
                    (-self.rate * dt).exp(),
                    ((self.rate - self.yield_rate) * dt).exp(),
                )
            };
            let pv_after = self.remaining_pv(d.time, at_event);
            steps[i].events.push(ExerciseEvent {
                time: d.time,
                discount,
                growth,
                pv_before: pv_after + d.amount,
                pv_after,
            });
        }
    }

    /// Preserve exercise opportunities at interior carry-schedule knots that
    /// fall strictly between variance-spaced tree nodes.
    fn add_schedule_knots(&self, levels: &[Level], steps: &mut [Step], pv: f64) {
        let Some(curve) = self.drift.discount_schedule() else {
            return;
        };
        let nodes = &levels[..steps.len()];
        let cutoff = steps[steps.len() - 1].time;
        let terminal = match self.drift {
            DriftModel::Spot(_) if self.forward > 0.0 => {
                let t = self.maturity;
                self.escrowed_forward(curve, t, curve.discount(t), pv)
            }
            _ => 0.0,
        };
        for &time in curve.times {
            if !(time > EX_DATE_TOL && time < cutoff - EX_DATE_TOL) {
                continue;
            }
            let i = nodes.partition_point(|p| p.time <= time) - 1;
            let start = &nodes[i];
            if (time - start.time).abs() <= EX_DATE_TOL {
                continue;
            }
            if i + 1 < nodes.len() && (nodes[i + 1].time - time).abs() <= EX_DATE_TOL {
                continue;
            }
            if steps[i]
                .events
                .iter()
                .any(|ev| (ev.time - time).abs() <= EX_DATE_TOL)
            {
                continue;
            }
            let at_event = curve.discount(time);
            let (discount, growth) = match self.drift {
                DriftModel::Spot(_) => {
                    let at_event = at_event.max(MIN_SCALE);
                    let mut forward = self.escrowed_forward(curve, time, at_event, pv);
                    if self.forward > 0.0 && terminal > 0.0 {
                        forward *= (self.forward / terminal).powf(time / self.maturity);
                    }
                    start.factors_to(at_event, forward, self.underlying)
                }
                _ => (start.discount_to(at_event), 1.0),
            };
            let pv_rem = if pv > 0.0 {
                self.remaining_pv(time, at_event)
            } else {
                0.0
            };
            steps[i].events.push(ExerciseEvent {
                time,
                discount,
                growth,
                pv_before: pv_rem,
                pv_after: pv_rem,
            });
            steps[i].events.sort_by(|a, b| a.time.total_cmp(&b.time));
        }
    }

    fn terminal_knots(&self, start: &Level, n_coarse: usize, last_dt: f64) -> Vec<TerminalKnot> {
        let DriftModel::Futures {
            discount_schedule: Some(curve),
        } = self.drift
        else {
            return Vec::new();
        };
        let clock = VarianceClock::usable(self.variance_clock);
        let times = curve.times;
        let first = times.partition_point(|&t| t <= start.time + EX_DATE_TOL);
        times
            .iter()
            .enumerate()
            .skip(first)
            .take_while(|&(_, &t)| t < self.maturity - EX_DATE_TOL)
            .map(|(i, &time)| {
                let fraction = match clock {
                    Some(VarianceClock {
                        variances, total, ..
                    }) => {
                        // Front refinement leaves one full coarse variance step at the back.
                        let previous = total * (1.0 - 1.0 / n_coarse as f64);
                        (variances[i] - previous) / (total - previous)
                    }
                    None => (time - start.time) / last_dt,
                };
                TerminalKnot {
                    time,
                    discount: start.discount_to(curve.discount(time)),
                    var_fraction: fraction.clamp(0.0, 1.0),
                }
            })
            .collect()
    }

    /// Space nodes equally in cumulative ATM variance when a clock is
    /// available. Otherwise the same steps are uniform in calendar time.
    fn node_time(&self, i: usize, n: usize, dt: f64) -> f64 {
        if i == 0 {
            return 0.0;
        }
        let Some(clock) = VarianceClock::usable(self.variance_clock) else {
            return i as f64 * dt;
        };
        if i == n {
            return self.maturity;
        }
        clock.time(i, n)
    }
}

/// Source of per-step discounts and underlying growth.
#[derive(Clone, Copy)]
pub enum DriftModel<'a> {
    Spot(&'a TreeSchedule<'a>),
    // Standalone continuous-yield pricing has no fitted carry curve.
    ContinuousSpot,
    Futures {
        discount_schedule: Option<&'a TreeSchedule<'a>>,
    },
}

impl<'a> DriftModel<'a> {
    fn discount_schedule(self) -> Option<&'a TreeSchedule<'a>> {
        match self {
            Self::Spot(curve) => Some(curve),
            Self::ContinuousSpot => None,
            Self::Futures { discount_schedule } => discount_schedule,
        }
    }
}

/// Log-linear interpolation knots including time zero. Spot schedules also
/// carry log prepaid ratios relative to spot and the maximum prepaid value.
pub struct TreeSchedule<'a> {
    pub times: &'a [f64],
    pub spot: f64,
    pub max_prepaid: f64,
    pub log_discounts: Vec<f64>,
    pub log_prepaid: Vec<f64>,
}

impl TreeSchedule<'_> {
    pub fn discount(&self, time: f64) -> f64 {
        interp_clamped_by(time, self.times, &self.log_discounts, monotone_lerp).exp()
    }

    pub fn prepaid_with_dividends(&self, time: f64) -> f64 {
        let log_ratio = interp_clamped(time, self.times, &self.log_prepaid);
        let ratio = log_ratio.exp();
        let price = if ratio.is_finite() {
            self.spot * ratio
        } else {
            // Even the largest finite price divided by the smallest positive
            // spot fits in three factors when multiplied from spot.
            let factor = (log_ratio / 3.).exp();
            self.spot * factor * factor * factor
        };
        // Log-linear interpolation cannot exceed the largest knot, but
        // rounding the reconstructed price near f64::MAX can overflow.
        if price > self.max_prepaid {
            self.max_prepaid
        } else {
            price
        }
    }
}

/// Discrete cash payment at its ex-dividend time in years.
#[derive(Debug, PartialEq)]
pub struct CashDividend<T = f64> {
    pub time: f64,
    pub amount: T,
}

/// Exercise today or at any earlier listed maturity, independent of volatility.
pub struct ExerciseFloor {
    pub underlying: f64,
    pub earlier: Vec<(f64, f64)>,
}

impl ExerciseFloor {
    pub fn immediate(underlying: f64) -> Self {
        Self {
            underlying,
            earlier: Vec::new(),
        }
    }

    // A variance-spaced tree can skip an earlier maturity where carry
    // changes direction. Exercising only on that date is admissible.
    // Convexity bounds its discounted payoff from below even without
    // knowing the distribution at that date.
    pub fn value(&self, kind: OptionKind, strike: f64) -> f64 {
        self.maximum(kind, strike).0
    }

    pub(super) fn maximum(&self, kind: OptionKind, strike: f64) -> (f64, Option<usize>) {
        let mut value = kind.intrinsic(self.underlying, strike);
        let mut source = None;
        for (i, &(forward, discount)) in self.earlier.iter().enumerate() {
            let exercise = discount * kind.intrinsic(forward, strike);
            if exercise > value {
                value = exercise;
                source = Some(i);
            }
        }
        (value, source)
    }
}

/// Escrow uses original dates. Move jumps out of the analytic last interval
/// for exercise, then snap from either side using the actual calendar grid.
pub(super) fn effective_drop(steps: &[Step], time: f64) -> f64 {
    let cutoff = steps[steps.len() - 1].time;
    let time = if time <= cutoff + EX_DATE_TOL {
        time
    } else {
        (cutoff - 1e-9).max(0.5 * cutoff)
    };
    let i = steps.partition_point(|p| p.time <= time + EX_DATE_TOL) - 1;
    if time <= steps[i].time + EX_DATE_TOL {
        steps[i].time
    } else {
        time
    }
}

pub(super) fn group_dividends<T>(
    dividends: &mut Vec<CashDividend<T>>,
    merge: impl Fn(&mut T, &mut T),
) {
    // All payments at one effective date form a single jump. Group
    // before valuing remaining cash so neither side sees a partial drop.
    dividends.sort_by(|a, b| a.time.total_cmp(&b.time));
    dividends.dedup_by(|next, first| {
        if next.time > first.time + EX_DATE_TOL {
            return false;
        }
        merge(&mut first.amount, &mut next.amount);
        true
    });
}

// Shared bounds for the scalar grid and its tangent.
pub(super) const MIN_STEP_DISCOUNT: f64 = 1e-6;
pub(super) const MAX_STEP_DISCOUNT: f64 = 1.05;
pub(super) const MIN_STEP_GROWTH: f64 = 0.5;
pub(super) const MAX_STEP_GROWTH: f64 = 2.0;
pub(super) const MIN_ESCROW_RATIO: f64 = 1e-6;
pub(super) const MIN_SCALE: f64 = 1e-12;
pub(super) const JUMP_DRIFT_MARGIN: f64 = 1.25;

struct Level {
    time: f64,
    discount: f64,
    escrowed_forward: f64,
}

impl Level {
    fn discount_to(&self, discount: f64) -> f64 {
        (discount / self.discount.max(MIN_SCALE)).clamp(MIN_STEP_DISCOUNT, MAX_STEP_DISCOUNT)
    }

    /// The same one-step bounds apply at grid dates and off-grid ex-dates.
    fn factors_to(&self, discount: f64, escrowed_forward: f64, spot: f64) -> (f64, f64) {
        let discount = self.discount_to(discount);
        // Anchoring to the terminal forward can lower the path below the raw escrow floor.
        let growth = (escrowed_forward / self.escrowed_forward.max(spot * MIN_SCALE))
            .clamp(MIN_STEP_GROWTH, MAX_STEP_GROWTH);
        (discount, growth)
    }
}

#[derive(Clone, Copy)]
struct VarianceClock<'a> {
    times: &'a [f64],
    variances: &'a [f64],
    total: f64,
}

impl<'a> VarianceClock<'a> {
    /// All exercise dates use calendar time when variance is too small to invert.
    fn usable(clock: Option<(&'a [f64], &'a [f64])>) -> Option<Self> {
        let (times, variances) = clock?;
        let total = *variances.last()?;
        (times.len() >= 2 && total > 1e-12).then_some(Self {
            times,
            variances,
            total,
        })
    }

    /// Interior node of the inverse clock. At a knot take the right span,
    /// matching the log-linear carry interpolation at the resulting date.
    fn time(self, i: usize, n: usize) -> f64 {
        debug_assert!(i > 0 && i < n);

        let q = i as f64 / n as f64;
        let target = q * self.total;
        let left =
            (self.variances.partition_point(|&v| v <= target) - 1).min(self.variances.len() - 2);
        let dv = self.variances[left + 1] - self.variances[left];
        let dt = self.times[left + 1] - self.times[left];
        let u = (target - self.variances[left]) / dv;
        self.times[left] + u * dt
    }
}

const EX_DATE_TOL: f64 = 1e-12;

#[cfg(test)]
impl<'a> TreeSchedule<'a> {
    pub(super) fn zero_yield_for_test(
        times: &'a [f64],
        log_discounts: Vec<f64>,
        spot: f64,
    ) -> Self {
        Self {
            times,
            spot,
            max_prepaid: spot,
            log_discounts,
            log_prepaid: vec![0.; times.len()],
        }
    }
}
