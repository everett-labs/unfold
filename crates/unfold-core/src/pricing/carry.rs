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

//! Carry bounds, forward curves and discrete dividend schedules.

use exn::bail;
use unfold_math::interp_clamped_by;
use unfold_math::log_ratio;
use unfold_math::monotone_lerp;

use crate::contract::ContractSpec;
use crate::ir::carry::Carry;
use crate::ir::carry::CarrySource;
use crate::ir::carry::DividendSchedule;
use crate::ir::carry::ImpliedDividend;
use crate::ir::chain::DeliveryCalendar;
use crate::ir::chain::PreparedChain;
use crate::support::error::Result;
use crate::support::error::UnfoldError;
use crate::support::error::positive;

/// Apply the same inverse forward fallback during fitting and snapshot validation.
/// Only NaN denotes a gap. Direct observations must be finite and positive.
pub(crate) fn fill_missing_forwards(
    times: &[f64],
    forwards: &mut [f64],
    sources: &mut [CarrySource],
    spot: Option<f64>,
) -> Result<()> {
    debug_assert_eq!(forwards.len(), times.len());
    debug_assert_eq!(sources.len(), times.len());

    let mut known_times = Vec::new();
    let mut log_forwards = Vec::new();
    for (&time, &forward) in times.iter().zip(forwards.iter()) {
        if forward.is_nan() {
            continue;
        }
        positive("forward", forward)?;
        known_times.push(time);
        log_forwards.push(forward.ln());
    }

    if known_times.is_empty() {
        let Some(spot) = spot else {
            bail!(UnfoldError::insufficient_quotes(
                "no two-sided C/P pairs or public_forward available for inverse carry",
            ));
        };
        positive("spot", spot)?;
        forwards.fill(spot);
        sources.fill(CarrySource::SpotReference);
        return Ok(());
    }

    let first = known_times[0];
    let last = known_times[known_times.len() - 1];
    for (j, forward) in forwards.iter_mut().enumerate() {
        if forward.is_nan() {
            *forward =
                interp_clamped_by(times[j], &known_times, &log_forwards, monotone_lerp).exp();
            sources[j] = if times[j] < first || times[j] > last {
                CarrySource::FlatExtrapolation
            } else {
                CarrySource::Interpolated
            };
        }
    }

    Ok(())
}

/// Validate that a maturity lies within `[MIN_MATURITY, MAX_MATURITY]`.
pub(crate) fn validate_maturity(field: &str, maturity: f64) -> Result<()> {
    if !maturity.is_finite() || !(MIN_MATURITY..=MAX_MATURITY).contains(&maturity) {
        bail!(UnfoldError::invalid_input(format!(
            "{field} must be finite and in {MIN_MATURITY:e}..={MAX_MATURITY}, got {maturity}"
        )));
    }
    Ok(())
}

/// Validate that an annualized rate-maturity exponent lies within `[-MAX_ABS_RATE_TIME,
/// MAX_ABS_RATE_TIME]`.
pub(crate) fn validate_rate_time(field: &str, rate_time: f64) -> Result<()> {
    if !rate_time.is_finite() || rate_time.abs() > MAX_ABS_RATE_TIME {
        bail!(UnfoldError::invalid_input(format!(
            "{field} rate-maturity product must be finite with |r * T| <= {MAX_ABS_RATE_TIME}, got {rate_time}"
        )));
    }
    Ok(())
}

/// Built-in annualized rate deadband and Huber scale (25 bp) for external rate curves.
pub(crate) const RATE_DEADBAND: f64 = 0.0025;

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
    if spec.is_futures_style_margin() || spec.is_inverse() {
        return (0.0, 0.0);
    }
    let max_rate = if spec.is_futures() && published {
        max_rate.min(0.06)
    } else {
        max_rate
    };
    (min_rate, max_rate)
}

/// Validated strictly positive, finite discount-factor interval `[lo, hi]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct DiscountBounds {
    lo: f64,
    hi: f64,
}

impl DiscountBounds {
    /// Construct validated discount bounds from a zero-rate interval `(min_rate, max_rate)` at
    /// maturity `t`.
    pub(crate) fn try_new((min_rate, max_rate): (f64, f64), t: f64) -> Result<Self> {
        validate_maturity("maturity", t)?;
        if !min_rate.is_finite() || !max_rate.is_finite() || min_rate > max_rate {
            bail!(UnfoldError::invalid_input(format!(
                "invalid zero-rate bounds [{min_rate}, {max_rate}]"
            )));
        }
        if min_rate == 0.0 && max_rate == 0.0 {
            return Ok(Self { lo: 1.0, hi: 1.0 });
        }
        let lo_exp = -max_rate * t;
        let hi_exp = -min_rate * t;
        validate_rate_time("carry.max_rate", lo_exp)?;
        validate_rate_time("carry.min_rate", hi_exp)?;
        let lo = lo_exp.exp();
        let hi = if min_rate == 0.0 { 1.0 } else { hi_exp.exp() };
        debug_assert!(lo.is_finite() && hi.is_finite() && lo > 0.0 && lo <= hi);
        Ok(Self { lo, hi })
    }

    /// Construct a singleton bound `[d, d]` for a finite positive discount factor.
    pub(crate) fn point(d: f64) -> Result<Self> {
        if !d.is_finite() || d <= 0.0 {
            bail!(UnfoldError::solver_failure(format!(
                "discount factor must be finite and positive, got {d}"
            )));
        }
        Ok(Self { lo: d, hi: d })
    }

    /// Order two finite positive endpoints into a valid interval, returning `None` if either is
    /// non-finite or non-positive.
    pub(crate) fn ordered(a: f64, b: f64) -> Option<Self> {
        if !(a.is_finite() && b.is_finite() && a > 0.0 && b > 0.0) {
            return None;
        }
        Some(if a <= b {
            Self { lo: a, hi: b }
        } else {
            Self { lo: b, hi: a }
        })
    }

    #[inline]
    pub(crate) fn lo(self) -> f64 {
        self.lo
    }

    #[inline]
    pub(crate) fn hi(self) -> f64 {
        self.hi
    }

    #[inline]
    pub(crate) fn width(self) -> f64 {
        self.hi - self.lo
    }

    #[inline]
    pub(crate) fn midpoint(self) -> f64 {
        self.lo.midpoint(self.hi)
    }

    #[inline]
    pub(crate) fn is_fixed(self) -> bool {
        self.lo == self.hi
    }

    #[inline]
    pub(crate) fn contains(self, d: f64) -> bool {
        d >= self.lo && d <= self.hi
    }

    /// Check whether `d` lies within `[lo, hi]` up to `tol` scaled by `bound.max(1.0)`.
    #[inline]
    pub(crate) fn contains_within(self, d: f64, tol: f64) -> bool {
        d.is_finite()
            && d >= self.lo - tol * self.lo.max(1.0)
            && d <= self.hi + tol * self.hi.max(1.0)
    }

    /// Clamp `d` into `[lo, hi]`, preserving `NaN` instead of panicking.
    #[inline]
    pub(crate) fn clamp(self, d: f64) -> f64 {
        if d.is_nan() {
            d
        } else if d < self.lo {
            self.lo
        } else if d > self.hi {
            self.hi
        } else {
            d
        }
    }

    /// Cap the upper bound by `cap`, returning `None` if non-finite or if the interval becomes
    /// empty.
    #[inline]
    pub(crate) fn with_upper_cap(self, cap: f64) -> Option<Self> {
        if !cap.is_finite() {
            return None;
        }
        let hi = self.hi.min(cap);
        (self.lo <= hi).then_some(Self { lo: self.lo, hi })
    }

    /// Raise the lower bound by `floor`, returning `None` if non-finite or if the interval becomes
    /// empty.
    #[inline]
    pub(crate) fn with_lower_floor(self, floor: f64) -> Option<Self> {
        if !floor.is_finite() {
            return None;
        }
        let lo = self.lo.max(floor);
        (lo <= self.hi).then_some(Self { lo, hi: self.hi })
    }

    /// Propagate non-increasing discount monotonicity across maturities without inverting any
    /// bound.
    pub(crate) fn propagate_monotone(bounds: &mut [Self]) -> Result<()> {
        for i in 1..bounds.len() {
            let cap = bounds[i - 1].hi;
            bounds[i] = bounds[i].with_upper_cap(cap).ok_or_else(|| {
                UnfoldError::solver_failure("incompatible monotone discount bounds")
            })?;
        }
        for i in (1..bounds.len()).rev() {
            let floor = bounds[i].lo;
            bounds[i - 1] = bounds[i - 1].with_lower_floor(floor).ok_or_else(|| {
                UnfoldError::solver_failure("incompatible monotone discount bounds")
            })?;
        }
        Ok(())
    }
}

pub(crate) fn dividend_cap(t: f64) -> f64 {
    (0.05 + 0.20 * t).min(0.25)
}

pub(crate) fn prepaid_cap(t: f64) -> f64 {
    (0.02 * t).exp()
}

pub(crate) fn carry_caps(t: f64) -> (f64, f64) {
    (prepaid_cap(t), dividend_cap(t))
}

/// Exercise-plateau dividend and discount observation extracted from deep-ITM wings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ExercisePlateau {
    pub(crate) expiry: usize,
    pub(crate) discount: f64,
    pub(crate) dividend_pv: f64,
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
    let underlying = if spec.is_futures() {
        LinearUnderlying::Futures
    } else {
        let ex_times = chain
            .expiries
            .iter()
            .map(|e| e.declared_dividend.map(|d| d.ex_time))
            .collect();
        let dividends = match publication {
            Publication::Threshold => dividend_schedule(&times, &discounts, steps, ex_times, spot),
            Publication::Frozen => published_dividend_schedule(&times, &discounts, steps, ex_times),
        }?;
        LinearUnderlying::Spot { spot, dividends }
    };
    let deliveries = chain
        .expiries
        .iter()
        .map(|e| e.delivery.map(str::to_owned))
        .collect();
    ForwardCurve {
        spec,
        calendar: chain.calendar.clone(),
        expiries,
        times,
        forwards,
        sources,
    }
    .linear(deliveries, discounts, prepaid, underlying)
}

pub(crate) enum LinearUnderlying {
    Spot {
        spot: f64,
        dividends: DividendSchedule,
    },
    Futures,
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
    pub(crate) fn inverse(self, spot: Option<f64>) -> Result<Carry> {
        self.debug_assert_columns();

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
            .map(|(&forward, &t)| log_ratio(s0, forward) / t.max(1e-8))
            .collect();
        validate_carry(Carry {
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
        })
    }

    pub(crate) fn linear(
        self,
        deliveries: Vec<Option<String>>,
        discounts: Vec<f64>,
        prepaid: Vec<f64>,
        underlying: LinearUnderlying,
    ) -> Result<Carry> {
        self.debug_assert_columns();
        debug_assert_eq!(deliveries.len(), self.times.len());
        debug_assert_eq!(discounts.len(), self.times.len());
        debug_assert_eq!(prepaid.len(), self.times.len());
        debug_assert_eq!(
            matches!(underlying, LinearUnderlying::Futures),
            self.spec.is_futures()
        );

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

        let (spot, dividends, (q, q_cont)) = match underlying {
            LinearUnderlying::Spot { spot, dividends } => {
                let yields = implied_yields(&times, &prepaid, &dividends.pv_steps, spot);
                (Some(spot), Some(dividends), yields)
            }
            // Starting at F₀ with q = r keeps the tree's expected futures price constant.
            LinearUnderlying::Futures => (None, None, (rates.clone(), rates.clone())),
        };
        validate_carry(Carry {
            deliveries,
            calendar,
            expiries,
            times,
            d: discounts,
            a: prepaid,
            s0: spot.unwrap_or(forwards[0]),
            f: forwards,
            r: rates,
            q,
            dividends,
            q_cont,
            spec,
            spot,
            sources,
        })
    }

    fn debug_assert_columns(&self) {
        let n = self.times.len();
        debug_assert!(!self.times.is_empty());
        debug_assert_eq!(self.forwards.len(), n);
        debug_assert_eq!(self.expiries.len(), n);
        debug_assert_eq!(self.sources.len(), n);
        debug_assert_eq!(self.calendar.n_expiries(), n);
    }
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

pub(crate) const MIN_PUBLISHED_DIVIDEND_RATIO: f64 = 5e-4;

pub(crate) fn published_dividend_schedule(
    times: &[f64],
    discounts: &[f64],
    pv_steps: Vec<f64>,
    ex_times: Vec<Option<f64>>,
) -> Result<DividendSchedule> {
    build_dividend_schedule(times, discounts, pv_steps.clone(), pv_steps, ex_times)
}

/// Minimum accepted maturity in years (~31 ms), matching `MIN_DIVIDEND_EX_TIME`.
const MIN_MATURITY: f64 = 1e-9;

/// Maximum accepted maturity in years.
const MAX_MATURITY: f64 = 1_000.0;

/// Maximum accepted `|zero_rate * maturity|` exponent for rate curves and carry bounds.
/// Keeps every legal discount factor within `[exp(-50), exp(50)]` (~`[1.9e-22, 5.2e21]`).
const MAX_ABS_RATE_TIME: f64 = 50.0;

fn validate_carry(carry: Carry) -> Result<Carry> {
    let strictly_positive = |x: f64| x.is_finite() && x > 0.0;
    let positive_columns = carry.times.iter().all(|&x| strictly_positive(x))
        && carry.d.iter().all(|&x| strictly_positive(x))
        && carry.a.iter().all(|&x| strictly_positive(x))
        && carry.f.iter().all(|&x| strictly_positive(x))
        && strictly_positive(carry.s0)
        && carry.spot.is_none_or(strictly_positive);
    let finite_rates = carry
        .r
        .iter()
        .chain(&carry.q)
        .chain(&carry.q_cont)
        .all(|x| x.is_finite());
    if !positive_columns || !finite_rates {
        bail!(UnfoldError::solver_failure(
            "carry curve produced non-finite or non-positive values"
        ));
    }
    carry.debug_assert_invariants();
    Ok(carry)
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
    build_dividend_schedule(times, discounts, raw_steps, pv_steps, ex_times)
}

fn build_dividend_schedule(
    times: &[f64],
    discounts: &[f64],
    raw_steps: Vec<f64>,
    pv_steps: Vec<f64>,
    ex_times: Vec<Option<f64>>,
) -> Result<DividendSchedule> {
    debug_assert_eq!(discounts.len(), times.len());
    debug_assert_eq!(pv_steps.len(), times.len());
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
    let schedule = DividendSchedule {
        cumulative: cumulative(&raw_steps),
        published: cumulative(&pv_steps),
        raw_steps,
        pv_steps,
        ex_times,
        events,
    };
    schedule.debug_assert_len(times.len());
    Ok(schedule)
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
impl DiscountBounds {
    // Direct constructor for unit tests with explicit finite positive bounds.
    pub(crate) const fn from_pair(lo: f64, hi: f64) -> Self {
        assert!(lo.is_finite() && hi.is_finite() && lo > 0.0 && lo <= hi);
        Self { lo, hi }
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;
    use crate::ErrorKind;

    #[test]
    fn missing_forward_fill_rejects_invalid_observations() {
        for invalid in [0.0, -1.0, f64::INFINITY, f64::NEG_INFINITY] {
            let mut forwards = [100.0, invalid, 121.0];
            let mut sources = [CarrySource::PublicForward; 3];
            let err = fill_missing_forwards(&[1., 2., 3.], &mut forwards, &mut sources, None)
                .unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidInput);
        }

        for spot in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut forwards = [f64::NAN; 3];
            let mut sources = [CarrySource::SpotReference; 3];
            let err = fill_missing_forwards(&[1., 2., 3.], &mut forwards, &mut sources, Some(spot))
                .unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidInput);
        }
    }

    #[test]
    fn interpolated_forward_stays_finite_when_weight_rounds_to_one() -> Result<()> {
        let times = [
            2_f64.powi(-40),
            8192.0 + 2.0 * 2_f64.powi(-39),
            8192.0 + 3.0 * 2_f64.powi(-39),
        ];
        let mut forwards = [1e-100, f64::NAN, f64::MAX];
        let mut sources = [
            CarrySource::PublicForward,
            CarrySource::SpotReference,
            CarrySource::PublicForward,
        ];
        fill_missing_forwards(&times, &mut forwards, &mut sources, None)?;

        assert!(forwards[1].is_finite() && forwards[1] > 0.0);
        assert_eq!(sources[1], CarrySource::Interpolated);
        Ok(())
    }

    #[test]
    fn missing_forward_fill_preserves_direct_values_and_sources() -> Result<()> {
        let mut forwards = [100.0, f64::NAN, 121.0];
        let mut sources = [
            CarrySource::PublicForward,
            CarrySource::SpotReference,
            CarrySource::InverseParity,
        ];
        fill_missing_forwards(&[1., 2., 3.], &mut forwards, &mut sources, None)?;

        assert_eq!(forwards[0], 100.0);
        assert_abs_diff_eq!(forwards[1], 110.0, epsilon = 1e-12);
        assert_eq!(forwards[2], 121.0);
        assert_eq!(
            sources,
            [
                CarrySource::PublicForward,
                CarrySource::Interpolated,
                CarrySource::InverseParity,
            ]
        );
        Ok(())
    }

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

    #[test]
    fn off_midpoint_log_jump_matches_midpoint_formula_and_exact_pv_step() {
        // At these weights the smooth prepaid is 1e150 in either direction,
        // even though dividing the PV by the smaller endpoint overflows.
        for (left, right, a) in [(1e-200, 1e200, 0.875), (1e200, 1e-200, 0.125)] {
            let z = off_midpoint_log_jump(left, right, 1e150, a);
            assert_abs_diff_eq!((a * z).exp() - ((a - 1.) * z).exp(), 1., epsilon = 1e-12);
        }

        for (left, right, pv) in [
            (100.0, 98.5, 1.5),
            (100.0, 96.0, 0.001),
            (100.0, 50.0, 40.0),
            (100.0, 102.0, 2.0),
        ] {
            let closed = 2.0 * dividend_ratio(left, right, pv).ln();
            let solved = off_midpoint_log_jump(left, right, pv, 0.5);
            assert_abs_diff_eq!(solved, closed, epsilon = 1e-13 * (1.0 + closed));
        }

        for a in [1e-25, 1e-12, 1e-8, 0.05, 0.12, 0.88, 0.99, 1.0 - 1e-8] {
            for (left, right, pv) in [
                (100.0, 98.0, 1e-6),
                (100.0, 97.5, 2.0),
                (100.0, 60.0, 35.0),
                (100.0, 100.0, 95.0),
            ] {
                let z = off_midpoint_log_jump(left, right, pv, a);
                assert!(z.is_finite() && z > 0.0, "a={a}, pv={pv}, z={z}");
                let smooth = monotone_lerp(left.ln(), right.ln(), a);
                let before = (smooth + a * z).exp();
                let after = (smooth + (a - 1.0) * z).exp();
                assert_abs_diff_eq!(before - after, pv, epsilon = 1e-11 * (left + pv));
                if a > 1e-3 && a < 1.0 - 1e-3 {
                    let slope_before = log_ratio(before, left) / a;
                    let slope_after = log_ratio(right, after) / (1.0 - a);
                    assert_abs_diff_eq!(slope_before, slope_after, epsilon = 1e-11);
                }
            }
        }
    }

    #[test]
    fn discount_bounds_enforces_domain_clamps_safely_and_rejects_inversion() {
        use crate::ErrorKind;

        for (rates, t) in [
            ((0.0, 0.15), MIN_MATURITY),
            ((-0.05, 0.05), MAX_MATURITY),
            ((-MAX_ABS_RATE_TIME, MAX_ABS_RATE_TIME), 1.0),
            ((0.0, 0.0), MAX_MATURITY),
        ] {
            let b = DiscountBounds::try_new(rates, t).unwrap();
            assert!(b.lo().is_finite() && b.hi().is_finite() && b.lo() > 0.0 && b.lo() <= b.hi());
        }
        for (rates, t) in [
            ((0.0, 0.15), 0.0),
            ((0.0, 0.15), MIN_MATURITY * 0.5),
            ((0.0, 0.01), MAX_MATURITY + 1.0),
            ((-0.05, 0.15), 1e100),
            ((0.0, MAX_ABS_RATE_TIME + 0.1), 1.0),
            ((-(MAX_ABS_RATE_TIME + 0.1), 0.0), 1.0),
            ((0.2, 0.1), 1.0),
        ] {
            let err = DiscountBounds::try_new(rates, t).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidInput, "{rates:?} t={t}");
        }

        let bounds = DiscountBounds::from_pair(0.9, 1.05);
        assert!(bounds.clamp(f64::NAN).is_nan());
        for low in [f64::NEG_INFINITY, -1.0, -0.0, 0.0, f64::from_bits(1), 0.89] {
            assert_eq!(bounds.clamp(low), 0.9);
        }
        for high in [1.06, f64::MAX, f64::INFINITY] {
            assert_eq!(bounds.clamp(high), 1.05);
        }
        assert_eq!(bounds.clamp(0.97), 0.97);

        let mut incompatible = [
            DiscountBounds::point(0.95).unwrap(),
            DiscountBounds::point(0.98).unwrap(),
        ];
        assert_eq!(
            DiscountBounds::propagate_monotone(&mut incompatible)
                .unwrap_err()
                .kind(),
            ErrorKind::SolverFailure
        );

        // Scale-aware tolerance handles huge negative-rate upper bounds (exp(50)) without vanishing
        // below 1 ULP, and rejects NaN / real breaches directly.
        let huge = DiscountBounds::try_new((-0.05, 0.05), MAX_MATURITY).unwrap();
        assert!(huge.contains_within(huge.hi() * (1.0 + 1e-10), 1e-6));
        assert!(!huge.contains_within(huge.hi() * (1.0 + 1e-5), 1e-6));
        assert!(!huge.contains_within(f64::NAN, 1e-6));

        // Inverse contracts always fix zero rates to (0, 0) regardless of max_rate.
        let inv = rate_bounds(-0.05, 100.0, ContractSpec::inverse_spot(), false);
        assert_eq!(inv, (0.0, 0.0));
        let inv_bounds = DiscountBounds::try_new(inv, MAX_MATURITY).unwrap();
        assert_eq!((inv_bounds.lo(), inv_bounds.hi()), (1.0, 1.0));
    }

    #[test]
    fn forward_curve_rejects_nonfinite_or_nonpositive_carry() {
        use crate::ErrorKind;
        use crate::ExerciseStyle::European;
        use crate::PremiumStyle::Upfront;
        use crate::ir::chain::CalendarEntry;

        let spec = ContractSpec::linear_futures(European, Upfront);
        let calendar = DeliveryCalendar::from_entries(
            spec,
            [CalendarEntry {
                input_index: 0,
                maturity: 1.0,
                label: None,
                delivery: None,
            }]
            .into_iter(),
        );
        let build = |f: f64, d: f64| {
            ForwardCurve {
                spec,
                calendar: calendar.clone(),
                expiries: vec![None],
                times: vec![1.0],
                forwards: vec![f],
                sources: vec![CarrySource::SpotReference],
            }
            .linear(vec![None], vec![d], vec![d * f], LinearUnderlying::Futures)
        };
        assert!(build(100.0, 0.95).is_ok());
        for (f, d) in [
            (100.0, 0.0),
            (100.0, -0.5),
            (f64::NAN, 0.95),
            (f64::INFINITY, 0.95),
        ] {
            assert_eq!(build(f, d).unwrap_err().kind(), ErrorKind::SolverFailure);
        }
    }
}
