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

//! Fitted carry columns and the dividend and forward data shared by all consumers.

use exn::bail;

use crate::ir::chain::PreparedChain;
use crate::ir::chain::delivery::DeliveryCalendar;
use crate::ir::chain::delivery::DeliveryGroup;
use crate::ir::contract::ContractSpec;
use crate::support::error::Result;
use crate::support::error::UnfoldError;
use crate::support::error::positive;
use crate::support::numerics::interp_clamped;
use crate::support::numerics::log_ratio;
use crate::support::numerics::monotone_lerp;

/// How a forward at one fitted maturity was obtained.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CarrySource {
    /// Joint fit across maturities for linear contracts.
    JointFit {
        /// Number of call/put pairs used at this maturity, possibly zero.
        parity_pairs: usize,
        /// Penalty weight on the published futures price. Zero disables the penalty.
        /// Absent when no futures price was supplied.
        public_forward_weight: Option<f64>,
    },
    /// Published forward used directly for an inverse contract.
    PublicForward,
    /// Inverse call/put parity, C - P = 1 - K/F.
    InverseParity,
    /// Missing inverse forward filled by log-linear interpolation.
    Interpolated,
    /// Missing inverse forward filled from the nearest endpoint.
    FlatExtrapolation,
    /// Supplied spot reference used when a delivery or inverse chain lacks direct anchors.
    SpotReference,
}

/// Apply the same inverse forward fallback during fitting and snapshot validation.
pub(crate) fn fill_missing_forwards(
    times: &[f64],
    forwards: &mut [f64],
    sources: &mut [CarrySource],
    spot: Option<f64>,
) -> Result<()> {
    let (known_times, log_forwards): (Vec<_>, Vec<_>) = times
        .iter()
        .zip(forwards.iter())
        .filter(|&(_, &f)| f.is_finite() && f > 0.0)
        .map(|(&t, &f)| (t, f.ln()))
        .unzip();
    if known_times.is_empty() {
        let Some(spot) = spot else {
            bail!(UnfoldError::insufficient_quotes(
                "no two-sided C/P pairs or public_forward available for inverse carry",
            ));
        };
        forwards.fill(spot);
        sources.fill(CarrySource::SpotReference);
        return Ok(());
    }

    let first = known_times[0];
    let last = known_times[known_times.len() - 1];
    for (j, forward) in forwards.iter_mut().enumerate() {
        if !forward.is_finite() {
            *forward = interp_clamped(times[j], &known_times, &log_forwards).exp();
            sources[j] = if times[j] < first || times[j] > last {
                CarrySource::FlatExtrapolation
            } else {
                CarrySource::Interpolated
            };
        }
    }

    Ok(())
}

/// Discrete dividends inferred between successive expiry dates.
///
/// A window can aggregate several payments. Times are in years from the snapshot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpliedDividend {
    /// Previous maturity, or zero for the first window.
    pub earliest: f64,
    /// Maturity ending the window.
    pub latest: f64,
    /// Ex-dividend time in years. Defaults to the window midpoint when no
    /// declared ex-date is supplied for the window.
    pub estimated_time: f64,
    /// Fitted present value of all discrete dividends in this window.
    pub present_value: f64,
    /// Present value divided by the log-linearly interpolated discount factor at
    /// [`estimated_time`](Self::estimated_time).
    pub estimated_cash: f64,
}

pub(crate) const MIN_PUBLISHED_DIVIDEND_RATIO: f64 = 5e-4;

/// Discrete dividends inferred from a linear spot option chain.
#[derive(Debug, Clone)]
pub(crate) struct DividendSchedule {
    raw_steps: Vec<f64>,
    pub(crate) pv_steps: Vec<f64>,
    pub(crate) ex_times: Vec<Option<f64>>,
    pub(crate) cumulative: Vec<f64>,
    pub(crate) published: Vec<f64>,
    pub(crate) events: Vec<ImpliedDividend>,
}

pub(crate) fn log_discount_between(left: f64, right: f64, weight: f64) -> f64 {
    monotone_lerp(left.ln(), right.ln(), weight)
}

pub(crate) struct DividendTiming {
    pub(crate) time: f64,
    pub(crate) weight: f64,
    pub(crate) log_discount: f64,
}

pub(crate) fn dividend_timing(
    times: &[f64],
    discounts: &[f64],
    j: usize,
    declared_ex_time: Option<f64>,
) -> DividendTiming {
    let left = j.checked_sub(1);
    let start = left.map_or(0., |i| times[i]);
    let time = declared_ex_time.unwrap_or_else(|| start.midpoint(times[j]));
    let weight = (time - start) / (times[j] - start);
    let log_d = log_discount_between(left.map_or(1., |i| discounts[i]), discounts[j], weight);
    DividendTiming {
        time,
        weight,
        log_discount: log_d,
    }
}

impl DividendSchedule {
    pub(crate) fn from_published(
        times: &[f64],
        discounts: &[f64],
        pv_steps: Vec<f64>,
        ex_times: Vec<Option<f64>>,
    ) -> Result<Self> {
        Self::build(times, discounts, pv_steps.clone(), pv_steps, ex_times)
    }

    fn build(
        times: &[f64],
        discounts: &[f64],
        raw_steps: Vec<f64>,
        pv_steps: Vec<f64>,
        ex_times: Vec<Option<f64>>,
    ) -> Result<Self> {
        debug_assert_eq!(ex_times.len(), times.len());
        let mut events = Vec::new();
        for (j, &present_value) in pv_steps.iter().enumerate() {
            if present_value == 0.0 {
                continue;
            }
            let timing = dividend_timing(times, discounts, j, ex_times[j]);
            let estimated_cash = present_value / timing.log_discount.exp();
            positive("estimated_cash", estimated_cash)?;
            events.push(ImpliedDividend {
                earliest: j.checked_sub(1).map_or(0., |i| times[i]),
                latest: times[j],
                estimated_time: timing.time,
                present_value,
                estimated_cash,
            });
        }
        Ok(Self {
            cumulative: Self::cumulative(&raw_steps),
            published: Self::cumulative(&pv_steps),
            raw_steps,
            pv_steps,
            ex_times,
            events,
        })
    }

    fn cumulative(steps: &[f64]) -> Vec<f64> {
        steps
            .iter()
            .scan(0., |sum, &v| {
                *sum += v;
                Some(*sum)
            })
            .collect::<Vec<_>>()
    }
}

/// Exercise-plateau dividend and discount observation extracted from deep-ITM wings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ExercisePlateau {
    pub(crate) expiry: usize,
    pub(crate) discount: f64,
    pub(crate) dividend_pv: f64,
}

pub(crate) fn rate_floor(allow_negative_rates: bool) -> f64 {
    if allow_negative_rates { -0.05 } else { 0.0 }
}

/// Legal annualized zero-rate interval for the contract and forward source.
pub(crate) fn rate_bounds(
    min_rate: f64,
    max_rate: f64,
    spec: ContractSpec,
    published: bool,
) -> (f64, f64) {
    if spec.is_futures_style_margin() {
        return (0.0, 0.0);
    }
    let max_rate = if spec.is_futures() && published {
        max_rate.min(0.06)
    } else {
        max_rate
    };
    (min_rate, max_rate)
}

/// Discount interval implied by the same zero-rate limits.
pub(crate) fn discount_bounds((min_rate, max_rate): (f64, f64), t: f64) -> (f64, f64) {
    if min_rate == 0.0 && max_rate == 0.0 {
        return (1.0, 1.0);
    }
    let d_lo = (-max_rate * t).exp();
    let d_hi = if min_rate == 0.0 {
        1.0
    } else {
        (-min_rate * t).exp()
    };
    (d_lo, d_hi)
}

pub(crate) fn dividend_cap(t: f64) -> f64 {
    (0.05 + 0.20 * t).min(0.25)
}

pub(crate) fn prepaid_cap(t: f64) -> f64 {
    (0.02 * t).exp()
}

/// Fitted linear carry quantities in contract units, before deriving forwards and yields.
pub(crate) struct LinearCarry {
    pub(crate) prepaid: Vec<f64>,
    pub(crate) spot: f64,
    pub(crate) discounts: Vec<f64>,
    pub(crate) dividend_steps: Vec<f64>,
}

pub(crate) enum Publication {
    Threshold,
    Frozen,
}

pub(crate) fn linear_curve(
    chain: &PreparedChain<'_>,
    times: Vec<f64>,
    expiries: Vec<Option<String>>,
    estimates: LinearCarry,
    forwards: Vec<f64>,
    sources: Vec<CarrySource>,
    publication: Publication,
) -> Result<Carry> {
    let spec = chain.spec;
    let LinearCarry {
        prepaid,
        spot,
        discounts,
        dividend_steps: steps,
    } = estimates;
    let ex_times: Vec<Option<f64>> = chain
        .expiries
        .iter()
        .map(|e| e.declared_dividend.map(|d| d.ex_time))
        .collect();
    let dividends = (!spec.is_futures())
        .then(|| match publication {
            Publication::Threshold => dividend_schedule(&times, &discounts, steps, ex_times, spot),
            Publication::Frozen => {
                DividendSchedule::from_published(&times, &discounts, steps, ex_times)
            }
        })
        .transpose()?;
    let deliveries = chain
        .expiries
        .iter()
        .map(|e| e.delivery.map(str::to_owned))
        .collect();
    Ok(ForwardCurve {
        spec,
        calendar: chain.calendar.clone(),
        expiries,
        times,
        forwards,
        sources,
    }
    .linear(deliveries, discounts, prepaid, spot, dividends))
}

pub(crate) fn carry_caps(t: f64) -> (f64, f64) {
    (prepaid_cap(t), dividend_cap(t))
}

#[derive(Debug, Clone)]
pub(crate) struct Carry {
    pub(crate) spec: ContractSpec,
    pub(crate) expiries: Vec<Option<String>>,
    deliveries: Vec<Option<String>>,
    pub(crate) calendar: DeliveryCalendar,
    pub(crate) times: Vec<f64>,
    pub(crate) d: Vec<f64>,
    pub(crate) a: Vec<f64>,
    pub(crate) f: Vec<f64>,
    pub(crate) r: Vec<f64>,
    pub(crate) q: Vec<f64>,
    // Pricing schedules need a numeric starting value even when spot is unavailable.
    pub(crate) s0: f64,
    spot: Option<f64>,
    pub(crate) dividends: Option<DividendSchedule>,
    pub(crate) q_cont: Vec<f64>,
    sources: Vec<CarrySource>,
}

impl Carry {
    /// Expiry labels supplied with the quotes, ordered by maturity.
    pub(crate) fn labels(&self) -> &[Option<String>] {
        &self.expiries
    }

    /// Futures delivery identifiers in maturity order. Each missing identifier
    /// denotes an independent expiry for futures. Spot entries are all `None`.
    pub(crate) fn deliveries(&self) -> &[Option<String>] {
        &self.deliveries
    }

    /// Times to expiry in years.
    pub(crate) fn maturities(&self) -> &[f64] {
        &self.times
    }

    /// Fitted spot for linear spot options, the supplied spot reference for
    /// inverse options, and `None` for futures.
    pub(crate) fn spot(&self) -> Option<f64> {
        self.spot
    }

    pub(crate) fn shares_futures_tree(&self, group: &DeliveryGroup) -> bool {
        self.spec.is_american()
            && self.spec.is_futures()
            && !self.spec.is_futures_style_margin()
            && group.expiries().len() > 1
    }

    pub(crate) fn is_futures(&self) -> bool {
        self.spec.is_futures()
    }

    /// Forward prices F(T).
    pub(crate) fn forwards(&self) -> &[f64] {
        &self.f
    }

    /// Discount factors D(T) for upfront linear contracts.
    pub(crate) fn discount_factors(&self) -> Option<&[f64]> {
        (!self.spec.is_inverse() && !self.spec.is_futures_style_margin()).then_some(&self.d)
    }

    /// Prepaid forwards A(T) = D(T) F(T) for upfront linear contracts.
    pub(crate) fn prepaid_forwards(&self) -> Option<&[f64]> {
        self.discount_factors().map(|_| self.a.as_slice())
    }

    /// Continuously compounded zero rates -ln(D(T)) / T for upfront linear contracts.
    pub(crate) fn zero_rates(&self) -> Option<&[f64]> {
        self.discount_factors().map(|_| self.r.as_slice())
    }

    /// Total implied yields -ln(A(T) / S₀) / T, including discrete dividends.
    /// Only available for linear spot options.
    pub(crate) fn implied_yields(&self) -> Option<&[f64]> {
        (!self.spec.is_inverse() && !self.spec.is_futures()).then_some(&self.q)
    }

    /// Implied discrete dividends in chronological order. Linear spot options
    /// return an empty slice if no dividends were detected. Futures and inverse
    /// options return `None`. Windows without dividends are omitted, so event
    /// indices do not correspond to [`maturities()`](Self::maturities).
    pub(crate) fn dividends(&self) -> Option<&[ImpliedDividend]> {
        self.dividends.as_ref().map(|d| d.events.as_slice())
    }

    /// Origin of each forward, including any missing-data fallback.
    pub(crate) fn sources(&self) -> &[CarrySource] {
        &self.sources
    }

    /// Divide a linear price by its prepaid forward D F. Inverse quotes are
    /// already expressed in normalized units.
    pub(crate) fn premium_scale(&self, expiry: usize) -> f64 {
        if self.spec.is_inverse() {
            1.0
        } else {
            self.a[expiry]
        }
    }

    pub(crate) fn prepaid_with_published_dividends(&self, j: usize) -> f64 {
        self.a[j] + self.dividends.as_ref().map_or(0., |s| s.published[j])
    }

    pub(crate) fn raw_dividend_pv_steps(&self) -> Option<&[f64]> {
        self.dividends.as_ref().map(|s| s.raw_steps.as_slice())
    }

    pub(crate) fn dividend_pv_steps(&self) -> Option<&[f64]> {
        self.dividends.as_ref().map(|s| s.pv_steps.as_slice())
    }

    pub(crate) fn dividend_ex_time(&self, j: usize) -> Option<f64> {
        let schedule = self.dividends.as_ref()?;
        if schedule.pv_steps[j] == 0.0 {
            return None;
        }
        let start = j.checked_sub(1).map_or(0.0, |i| self.times[i]);
        let midpoint = start.midpoint(self.times[j]);
        schedule.ex_times[j].filter(|&t| t != midpoint)
    }
}

/// Forward observations on the delivery calendar, common to linear and inverse curves.
pub(crate) struct ForwardCurve {
    pub(crate) spec: ContractSpec,
    pub(crate) calendar: DeliveryCalendar,
    pub(crate) expiries: Vec<Option<String>>,
    pub(crate) times: Vec<f64>,
    pub(crate) forwards: Vec<f64>,
    pub(crate) sources: Vec<CarrySource>,
}

impl ForwardCurve {
    pub(crate) fn inverse(self, spot: Option<f64>) -> Carry {
        let Self {
            expiries,
            times,
            forwards,
            sources,
            ..
        } = self;
        let n = times.len();
        // D = 1 is the pricing convention. The public curve leaves unidentifiable
        // rates and discounts absent.
        let s0 = spot.unwrap_or(forwards[0]);
        let yields: Vec<_> = forwards
            .iter()
            .zip(&times)
            .map(|(&forward, &t)| (s0.ln() - forward.ln()) / t.max(1e-8))
            .collect();
        Carry {
            deliveries: vec![None; n],
            calendar: self.calendar,
            expiries,
            times,
            d: vec![1.0; n],
            a: forwards.clone(),
            f: forwards,
            r: vec![0.0; n],
            q: yields.clone(),
            q_cont: yields,
            s0,
            dividends: None,
            spec: self.spec,
            spot,
            sources,
        }
    }

    pub(crate) fn linear(
        self,
        deliveries: Vec<Option<String>>,
        discounts: Vec<f64>,
        prepaid: Vec<f64>,
        spot: f64,
        dividends: Option<DividendSchedule>,
    ) -> Carry {
        let Self {
            spec,
            calendar,
            expiries,
            times,
            forwards,
            sources,
        } = self;
        let rates: Vec<_> = discounts
            .iter()
            .zip(&times)
            .map(|(&d, &t)| -d.ln() / t)
            .collect();

        // For futures there is no common spot. Starting at F₀ with q = r
        // keeps the tree's expected futures price constant.
        let (initial, yields, continuous_yields) = if let Some(schedule) = &dividends {
            let (total, continuous) = implied_yields(&times, &prepaid, &schedule.pv_steps, spot);
            (spot, total, continuous)
        } else {
            (forwards[0], rates.clone(), rates.clone())
        };
        Carry {
            deliveries,
            calendar,
            expiries,
            times,
            d: discounts,
            a: prepaid,
            f: forwards,
            r: rates,
            q: yields,
            s0: initial,
            dividends,
            q_cont: continuous_yields,
            spec,
            spot: (!spec.is_futures()).then_some(spot),
            sources,
        }
    }
}

// Carry queries and snapshot validation share the same prepaid forward
// on either side of an inferred dividend.
pub(crate) fn smooth_log_ratio(left: f64, right: f64, spot: f64, weight: f64) -> f64 {
    (1. - weight) * log_ratio(left, spot) + weight * log_ratio(right, spot)
}

pub(crate) fn dividend_ratio(left: f64, right: f64, pv: f64) -> f64 {
    // With the same continuous yield on both halves, the pre- and post-step
    // values have product A_lo * A_hi and difference PV. Solve for the
    // positive pre-step value and use its ratio to the smooth midpoint.
    let midpoint = left.sqrt() * right.sqrt();
    let half_pv = 0.5 * pv;
    (half_pv.hypot(midpoint) + half_pv) / midpoint
}

/// Solve `(a * z).exp_m1() - ((a - 1) * z).exp_m1() = pv / M` for `z >= 0`,
/// where `M = exp((1 - a) ln(left) + a ln(right))` and `a in (0, 1)`.
pub(crate) fn off_midpoint_log_jump(left: f64, right: f64, pv: f64, a: f64) -> f64 {
    if !(a > 0.0 && a < 1.0 && [left, right, pv].iter().all(|&x| x > 0.0 && x.is_finite())) {
        return f64::NAN;
    }

    let target = monotone_lerp(log_ratio(pv, left), log_ratio(pv, right), a).exp();
    if !target.is_finite() || target < 0.0 {
        return f64::NAN;
    }

    if target == 0.0 {
        return 0.0;
    }

    let u1 = target.ln_1p() / a;
    let mut hi = if target < 1.0 {
        u1.min(-(-target).ln_1p())
    } else {
        u1
    };
    if !hi.is_finite() || hi <= 0.0 {
        return f64::NAN;
    }

    let eval = |z: f64| (a * z).exp_m1() - ((a - 1.0) * z).exp_m1() - target;
    while eval(hi) < 0.0 {
        hi *= 2.0;
        if !hi.is_finite() {
            return f64::NAN;
        }
    }

    let mut lo = 0.0_f64;
    let mut z = lo.midpoint(hi);
    for iter in 0..96 {
        let val = eval(z);
        if val == 0.0 {
            return z;
        }
        if val < 0.0 {
            lo = z;
        } else {
            hi = z;
        }
        let mid = lo.midpoint(hi);
        if mid == lo || mid == hi {
            return mid;
        }
        if iter < 32 || iter % 2 == 0 {
            let deriv = a * (a * z).exp() + (1.0 - a) * ((a - 1.0) * z).exp();
            let cand = z - val / deriv;
            if cand > lo && cand < hi && cand.is_finite() {
                if (cand - z).abs() <= 4.0 * f64::EPSILON * cand {
                    return cand;
                }
                z = cand;
                continue;
            }
        }
        z = mid;
    }

    z
}

fn dividend_schedule(
    times: &[f64],
    discounts: &[f64],
    mut pv_steps: Vec<f64>,
    ex_times: Vec<Option<f64>>,
    spot: f64,
) -> Result<DividendSchedule> {
    // Preserve solver coordinates for damping. Apply the reporting
    // threshold only to the schedule used for pricing and yields.
    let raw_steps = pv_steps.clone();
    for step in &mut pv_steps {
        if *step < MIN_PUBLISHED_DIVIDEND_RATIO * spot {
            *step = 0.;
        }
    }
    DividendSchedule::build(times, discounts, raw_steps, pv_steps, ex_times)
}

/// The total yield uses A. Adding back cumulative dividend PV gives the
/// prepaid forward attributable to continuous carry alone.
fn implied_yields(
    times: &[f64],
    prepaid: &[f64],
    steps: &[f64],
    spot: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut cumulative = 0.0;
    let mut total = Vec::with_capacity(times.len());
    let mut continuous = Vec::with_capacity(times.len());
    for (j, &time) in times.iter().enumerate() {
        cumulative += steps[j];
        let yield_rate = |a: f64| log_ratio(spot, a) / time;
        total.push(yield_rate(prepaid[j]));
        continuous.push(yield_rate(prepaid[j] + cumulative));
    }

    (total, continuous)
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;

    #[test]
    fn dividend_windows_skip_gaps_and_reuse_cash_amounts_across_expiries() {
        let schedule = dividend_schedule(
            &[0.25, 0.50, 0.75, 1.0],
            &[0.98, 0.96, 0.94, 0.92],
            vec![0.98_f64.sqrt(), 0.0, 2. * (0.96_f64 * 0.94).sqrt(), 0.0],
            vec![None; 4],
            100.,
        )
        .unwrap();
        let [first, second] = schedule.events.as_slice() else {
            panic!("expected two events");
        };
        assert_eq!((first.earliest, first.latest), (0.0, 0.25));
        assert_eq!((second.earliest, second.latest), (0.50, 0.75));
        assert_eq!(first.estimated_time, 0.125);
        assert_eq!(second.estimated_time, 0.625);
        assert_abs_diff_eq!(first.estimated_cash, 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(second.estimated_cash, 2.0, epsilon = 1e-12);
        let total = first.present_value + second.present_value;
        assert_eq!(
            schedule.published,
            [first.present_value, first.present_value, total, total]
        );
    }

    #[test]
    fn dividend_verification_tracks_both_sides_of_publication() {
        let schedule = |pv| {
            dividend_schedule(
                &[0.25, 0.5],
                &[0.99, 0.98],
                vec![pv, 1.],
                vec![None; 2],
                100.,
            )
            .unwrap()
        };
        let below = schedule(0.0499);
        let at = schedule(0.05);
        let above = schedule(0.0501);
        let [first, second] = at.events.as_slice() else {
            panic!("the threshold payment must be published")
        };
        assert_eq!((first.estimated_time, first.present_value), (0.125, 0.05));
        assert_eq!((second.estimated_time, second.present_value), (0.375, 1.));
        assert_eq!(below.events, [*second]);
        assert_eq!(above.events[1], *second);
        assert_eq!(below.published[0], 0.);
        assert_eq!(below.cumulative[0], 0.0499);
        assert_eq!(at.published, at.cumulative);
        assert_eq!(above.published, above.cumulative);
    }
}
