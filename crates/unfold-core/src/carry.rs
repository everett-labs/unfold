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

//! Infer forwards F, discounts D and prepaid forwards A = D F from put-call parity.
//! Linear spot contracts also identify a spot level and discrete dividends.

mod inverse;
mod joint;
mod parity;
mod solver;

use std::f64::consts::LN_2;

use crate::carry::parity::ForwardReference;
use crate::chain::ContractSpec;
use crate::chain::DeliveryCalendar;
use crate::chain::DeliveryGroup;
use crate::chain::MIN_DIVIDEND_EX_TIME;
use crate::chain::PremiumStyle;
use crate::chain::PreparedChain;
use crate::chain::SettlementKind;
use crate::chain::UnderlyingKind;
use crate::chain::same_maturity;
use crate::engine::ResolvedQuoteSelection;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::interpolation::interp_clamped;
use crate::interpolation::interp_clamped_by;
use crate::spline_qp::ExpirySnapshot;
use crate::validation::non_negative;
use crate::validation::positive;

/// Bounds on fitted zero rates for linear contracts with upfront premiums.
/// American futures enforce these bounds across deliveries in maturity order.
#[derive(Debug, Clone)]
pub struct CarryConfig {
    /// Allow rates down to −5% and discount factors that rise with maturity.
    /// Defaults to `false`, which requires nonnegative rates.
    pub allow_negative_rates: bool,
    /// Annualized, continuously compounded rate cap. Defaults to `0.15` (15%).
    /// For futures with a published forward, the fit uses the lower of this cap and 6%.
    pub max_rate: f64,
}

impl Default for CarryConfig {
    fn default() -> Self {
        Self {
            allow_negative_rates: false,
            max_rate: 0.15,
        }
    }
}

impl CarryConfig {
    /// Check that [`Self::max_rate`] is finite and strictly positive.
    pub fn validate(&self) -> Result<()> {
        positive("carry.max_rate", self.max_rate)
    }

    /// Legal annualized zero-rate interval `(min_rate, max_rate)` for this contract.
    pub(crate) fn rate_bounds(&self, spec: ContractSpec, published: bool) -> (f64, f64) {
        if spec.is_futures_style_margin() {
            return (0.0, 0.0);
        }
        let max_rate = if spec.is_futures() && published {
            self.max_rate.min(0.06)
        } else {
            self.max_rate
        };
        let min_rate = if self.allow_negative_rates {
            -0.05
        } else {
            0.0
        };
        (min_rate, max_rate)
    }

    /// Use one discount interval for the raw quote screen and both carry programs.
    pub(crate) fn discount_bounds(
        &self,
        spec: ContractSpec,
        t: f64,
        published: bool,
    ) -> (f64, f64) {
        if spec.is_futures_style_margin() {
            return (1.0, 1.0);
        }
        let (min_rate, max_rate) = self.rate_bounds(spec, published);
        let d_lo = (-max_rate * t).exp();
        let d_hi = if min_rate == 0.0 {
            1.0
        } else {
            (-min_rate * t).exp()
        };
        (d_lo, d_hi)
    }
}

/// Reference discount for the published forward screen and the futures QP prior.
fn futures_discount_prior(spec: ContractSpec, t: f64) -> f64 {
    if spec.is_futures_style_margin() {
        1.0
    } else {
        (-0.02 * t).exp()
    }
}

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
const MIN_PREPAID_RATIO: f64 = 1e-12;

/// Discrete dividends inferred from a linear spot option chain.
#[derive(Debug, Clone)]
pub(crate) struct DividendSchedule {
    raw_steps: Vec<f64>,
    pv_steps: Vec<f64>,
    ex_times: Vec<Option<f64>>,
    cumulative: Vec<f64>,
    published: Vec<f64>,
    events: Vec<ImpliedDividend>,
}

// Divide before taking logs so a common change of price units cancels.
// For extreme ratios, keep the powers of two outside the division.
pub(crate) fn log_price_ratio(numerator: f64, denominator: f64) -> f64 {
    let ratio = numerator / denominator;
    if ratio.is_normal() {
        return ratio.ln();
    }
    let (n, i) = libm::frexp(numerator);
    let (d, j) = libm::frexp(denominator);
    f64::from(i - j).mul_add(LN_2, (n / d).ln())
}

// Take logs before blending so tiny adjacent discounts never need to be multiplied.
fn blend_log_discount(left_log: f64, right_log: f64, weight: f64) -> f64 {
    // One rounded affine expression stays monotone even on nearly flat spans.
    // The rounded slope can overshoot the far endpoint by one ulp.
    if weight == 1. {
        return right_log;
    }
    let value = weight.mul_add(right_log - left_log, left_log);
    if left_log <= right_log {
        value.min(right_log)
    } else {
        value.max(right_log)
    }
}

pub(crate) fn log_discount_between(left: f64, right: f64, weight: f64) -> f64 {
    blend_log_discount(left.ln(), right.ln(), weight)
}

struct DividendTiming {
    time: f64,
    weight: f64,
    log_discount: f64,
}

fn dividend_timing(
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
    fn new(
        times: &[f64],
        discounts: &[f64],
        mut pv_steps: Vec<f64>,
        ex_times: Vec<Option<f64>>,
        spot: f64,
    ) -> Result<Self> {
        // Preserve solver coordinates for damping. Apply the reporting
        // threshold only to the schedule used for pricing and yields.
        let raw_steps = pv_steps.clone();
        for step in &mut pv_steps {
            if *step < MIN_PUBLISHED_DIVIDEND_RATIO * spot {
                *step = 0.;
            }
        }
        Self::build(times, discounts, raw_steps, pv_steps, ex_times)
    }

    fn from_published(
        times: &[f64],
        discounts: &[f64],
        pv_steps: Vec<f64>,
        ex_times: Vec<Option<f64>>,
    ) -> Result<Self> {
        Self::build(times, discounts, pv_steps.clone(), pv_steps, ex_times)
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

    // Damping uses the continuous solver coordinates. Verification must
    // also catch whole events entering or leaving the pricing schedule.
    pub(crate) fn changes(&self, old: &Self, j: usize) -> [f64; 2] {
        [
            self.cumulative[j] - old.cumulative[j],
            self.published[j] - old.published[j],
        ]
    }

    fn cash_flows_before(&self, maturity: f64) -> Vec<CashDividend> {
        cash_events_before(&self.events, maturity)
            .map(|event| CashDividend {
                time: event.estimated_time,
                amount: event.estimated_cash,
            })
            .collect()
    }
}

/// Carry at one maturity in years. Optional values follow the columns of [`CarryCurve`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct CarryPoint {
    pub maturity: f64,
    pub forward: f64,
    pub discount_factor: Option<f64>,
    pub prepaid_forward: Option<f64>,
    pub zero_rate: Option<f64>,
    pub implied_yield: Option<f64>,
}

/// Treatment of inferred dividends between listed spot expiries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DividendPolicy {
    /// Spread inferred discrete dividends smoothly across enclosing intervals.
    #[default]
    Smooth,
    /// Apply each inferred dividend at its [`ImpliedDividend::estimated_time`]
    /// (the declared ex-date when supplied, or the window midpoint otherwise).
    /// The drop is right-continuous and takes effect for `maturity >= estimated_time`.
    DiscreteAtEstimatedTime,
}

/// Options shared by [`CarryCurve::interpolate_with`] and
/// [`Surface::interpolate_expiry_with`](crate::Surface::interpolate_expiry_with).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CarryQuery<'a> {
    /// Exact futures delivery name. Leave unset for spot.
    pub delivery: Option<&'a str>,
    /// Only affects linear spot contracts.
    pub dividends: DividendPolicy,
}

/// Forward prices, discount factors and yields across fitted expiries.
///
/// [`Surface::carry`](crate::Surface::carry) returns columns in ascending order
/// of [`maturities`](Self::maturities). For example, `forwards()[i]` and `sources()[i]`
/// describe the same expiry. A column is `None` when the contract cannot identify it.
/// Expiries on the same futures delivery share a forward. All deliveries
/// share the currency discount curve.
/// Use [`Self::interpolate`] for carry between listed maturities.
#[derive(Debug, Clone)]
pub struct CarryCurve {
    spec: ContractSpec,
    pub(crate) expiries: Vec<Option<String>>,
    deliveries: Vec<Option<String>>,
    pub(crate) calendar: DeliveryCalendar,
    pub(crate) times: Vec<f64>,
    pub(crate) d: Vec<f64>,
    pub(crate) a: Vec<f64>,
    pub(crate) f: Vec<f64>,
    pub(crate) r: Vec<f64>,
    q: Vec<f64>,
    // Pricing schedules need a numeric starting value even when spot is unavailable.
    pub(crate) s0: f64,
    spot: Option<f64>,
    pub(crate) dividends: Option<DividendSchedule>,
    pub(crate) q_cont: Vec<f64>,
    sources: Vec<CarrySource>,
}

enum CarryStrategy {
    LinearSpot,
    InverseSpot,
    UpfrontFutures,
    FuturesMargin,
}

impl From<ContractSpec> for CarryStrategy {
    fn from(spec: ContractSpec) -> Self {
        use PremiumStyle::*;
        use SettlementKind::*;
        use UnderlyingKind::*;

        match (spec.settlement(), spec.underlying(), spec.premium_style()) {
            (Linear, Spot, Upfront) => Self::LinearSpot,
            (Inverse, _, _) => Self::InverseSpot,
            (Linear, Futures, Upfront) => Self::UpfrontFutures,
            (Linear, _, FuturesStyle) => Self::FuturesMargin,
        }
    }
}

enum CarryTarget {
    Exact(usize),
    Between(CarryInterval),
}

struct CarryInterval {
    first: usize,
    hi: usize,
    listed_discount_and_rate: Option<(f64, f64)>,
    maturity: f64,
    start: f64,
    end: f64,
    midpoint: f64,
    weight: f64,
}

impl CarryInterval {
    fn left(&self, values: &[f64], origin: f64) -> f64 {
        self.hi.checked_sub(1).map_or(origin, |j| values[j])
    }

    fn blend(&self, left: f64, right: f64) -> f64 {
        (1.0 - self.weight) * left + self.weight * right
    }

    fn smooth_log_ratio(left: f64, right: f64, spot: f64, weight: f64) -> f64 {
        (1. - weight) * log_price_ratio(left, spot) + weight * log_price_ratio(right, spot)
    }

    fn dividend_ratio(left: f64, right: f64, pv: f64) -> f64 {
        // With the same continuous yield on both halves, the pre- and post-step
        // values have product A_lo * A_hi and difference PV. Solve for the
        // positive pre-step value and use its ratio to the smooth midpoint.
        let midpoint = left.sqrt() * right.sqrt();
        let half_pv = 0.5 * pv;
        (half_pv.hypot(midpoint) + half_pv) / midpoint
    }

    /// Solve `(a * z).exp_m1() - ((a - 1) * z).exp_m1() = pv / M` for `z >= 0`,
    /// where `M = exp((1 - a) ln(left) + a ln(right))` and `a in (0, 1)`.
    fn off_midpoint_log_jump(left: f64, right: f64, pv: f64, a: f64) -> f64 {
        if !(a > 0.0 && a < 1.0 && [left, right, pv].iter().all(|&x| x > 0.0 && x.is_finite())) {
            return f64::NAN;
        }
        let target =
            blend_log_discount(log_price_ratio(pv, left), log_price_ratio(pv, right), a).exp();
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

    fn log_dividend_adjustment(&self, left: f64, right: f64, pv: f64, ex_time: Option<f64>) -> f64 {
        if pv == 0.0 {
            return 0.0;
        }
        match ex_time {
            Some(t) if t != self.midpoint => {
                let event_weight = (t - self.start) / (self.end - self.start);
                let jump = Self::off_midpoint_log_jump(left, right, pv, event_weight);
                let exponent = if self.maturity < t {
                    self.weight
                } else {
                    self.weight - 1.0
                };
                exponent * jump
            }
            _ => {
                let ratio = Self::dividend_ratio(left, right, pv);
                let exponent = if self.maturity < self.midpoint {
                    self.weight
                } else {
                    self.weight - 1.0
                };
                2.0 * exponent * ratio.ln()
            }
        }
    }
}

impl CarryPoint {
    fn forward_only(maturity: f64, forward: f64) -> Self {
        Self {
            maturity,
            forward,
            discount_factor: None,
            prepaid_forward: None,
            zero_rate: None,
            implied_yield: None,
        }
    }
}

impl CarryCurve {
    /// Seed each American futures delivery independently. The direct fit
    /// enforces the shared discount bounds after quote selection.
    pub(crate) fn direct_seed(
        chain: &PreparedChain<'_>,
        cfg: &CarryConfig,
        paired_only: bool,
        previous: Option<(&Self, &[usize])>,
    ) -> Result<Self> {
        let groups = chain.calendar.groups();
        if groups.len() == 1 {
            return estimate_carry_with(chain, cfg, paired_only);
        }

        let mut slots = vec![None; chain.expiries.len()];
        for group in groups {
            let indices = group.expiries();
            // OTM rescreening invalidates only deliveries that lost pairs.
            if let Some((prior, _)) = previous
                .filter(|(_, counts)| indices.iter().all(|&j| chain.pairs[j].len() == counts[j]))
            {
                for &j in indices {
                    slots[j] = Some((prior.f[j], prior.d[j], prior.a[j], prior.sources[j]));
                }
                continue;
            }
            let seed = estimate_carry(&chain.delivery_block(group), cfg)?;
            for (i, &j) in indices.iter().enumerate() {
                slots[j] = Some((seed.f[i], seed.d[i], seed.a[i], seed.sources[i]));
            }
        }
        let mut forwards = Vec::with_capacity(slots.len());
        let mut discounts = Vec::with_capacity(slots.len());
        let mut prepaid = Vec::with_capacity(slots.len());
        let mut sources = Vec::with_capacity(slots.len());
        for slot in slots {
            let Some((f, d, a, source)) = slot else {
                exn::bail!(UnfoldError::solver_failure("missing delivery carry"));
            };
            forwards.push(f);
            discounts.push(d);
            prepaid.push(a);
            sources.push(source);
        }
        let initial = forwards[0];
        let deliveries = chain
            .expiries
            .iter()
            .map(|e| e.delivery.map(str::to_owned))
            .collect();
        CarryInputs {
            spec: chain.spec,
            calendar: chain.calendar.clone(),
            expiries: chain
                .expiries
                .iter()
                .map(|e| e.label.map(str::to_owned))
                .collect(),
            times: chain.expiries.iter().map(|e| e.maturity).collect(),
            forwards,
            sources,
        }
        .linear(deliveries, discounts, prepaid, initial, None)
        .checked(chain)
    }

    pub(crate) fn delivery_block(&self, local: &PreparedChain<'_>, indices: &[usize]) -> Self {
        let select = |values: &[f64]| indices.iter().map(|&j| values[j]).collect();
        CarryInputs {
            spec: self.spec,
            calendar: local.calendar.clone(),
            expiries: indices.iter().map(|&j| self.expiries[j].clone()).collect(),
            times: select(&self.times),
            forwards: select(&self.f),
            sources: indices.iter().map(|&j| self.sources[j]).collect(),
        }
        .linear(
            indices
                .iter()
                .map(|&j| self.deliveries[j].clone())
                .collect(),
            select(&self.d),
            select(&self.a),
            self.s0,
            None,
        )
    }

    pub(crate) fn trial(
        &self,
        chain: &PreparedChain<'_>,
        spot: f64,
        f: Vec<f64>,
        d: Vec<f64>,
        steps: Vec<f64>,
    ) -> Result<Self> {
        self.trial_curve(chain, spot, f, d, steps, Publication::Threshold)
    }

    pub(crate) fn trial_published(
        &self,
        chain: &PreparedChain<'_>,
        spot: f64,
        f: Vec<f64>,
        d: Vec<f64>,
        published_steps: Vec<f64>,
    ) -> Result<Self> {
        self.trial_curve(chain, spot, f, d, published_steps, Publication::Frozen)
    }

    fn trial_curve(
        &self,
        chain: &PreparedChain<'_>,
        spot: f64,
        f: Vec<f64>,
        d: Vec<f64>,
        steps: Vec<f64>,
        publication: Publication,
    ) -> Result<Self> {
        let n = self.times.len();
        if f.len() != n || d.len() != n || chain.expiries.len() != n {
            exn::bail!(UnfoldError::invalid_input(
                "trial carry expiry count mismatch"
            ));
        }
        let prepaid = f.iter().zip(&d).map(|(f, d)| f * d).collect();
        linear_curve(
            chain,
            self.times.clone(),
            self.expiries.clone(),
            joint::Estimates {
                spot,
                prepaid,
                discounts: d,
                dividend_steps: steps,
            },
            f,
            self.sources.clone(),
            publication,
        )
    }

    pub(crate) fn caps(t: f64) -> (f64, f64) {
        (joint::prepaid_cap(t), joint::dividend_cap(t))
    }

    pub(crate) fn plateaus(
        chain: &PreparedChain<'_>,
        cfg: &CarryConfig,
        paired_only: bool,
    ) -> Result<Vec<(usize, f64, f64)>> {
        Ok(parity::collect_with(chain, cfg, paired_only)?
            .exercise_windows
            .into_iter()
            .map(|e| {
                let d = (e.spot - e.call.mid.value()) / e.call.strike;
                (e.expiry, d, e.put.mid.value() + e.spot - d * e.put.strike)
            })
            .collect())
    }

    /// Expiry labels supplied with the quotes, ordered by maturity.
    pub fn labels(&self) -> &[Option<String>] {
        &self.expiries
    }

    /// Futures delivery identifiers in maturity order. Each missing identifier
    /// denotes an independent expiry for futures. Spot entries are all `None`.
    pub fn deliveries(&self) -> &[Option<String>] {
        &self.deliveries
    }

    /// Times to expiry in years.
    pub fn maturities(&self) -> &[f64] {
        &self.times
    }

    /// Fitted spot for linear spot options, the supplied spot reference for
    /// inverse options, and `None` for futures.
    pub fn spot(&self) -> Option<f64> {
        self.spot
    }

    pub(crate) fn is_futures(&self) -> bool {
        self.spec.is_futures()
    }

    /// Forward prices F(T).
    pub fn forwards(&self) -> &[f64] {
        &self.f
    }

    /// Discount factors D(T) for upfront linear contracts.
    pub fn discount_factors(&self) -> Option<&[f64]> {
        (!self.spec.is_inverse() && !self.spec.is_futures_style_margin()).then_some(&self.d)
    }

    /// Prepaid forwards A(T) = D(T) F(T) for upfront linear contracts.
    pub fn prepaid_forwards(&self) -> Option<&[f64]> {
        self.discount_factors().map(|_| self.a.as_slice())
    }

    /// Continuously compounded zero rates -ln(D(T)) / T for upfront linear contracts.
    pub fn zero_rates(&self) -> Option<&[f64]> {
        self.discount_factors().map(|_| self.r.as_slice())
    }

    /// Total implied yields -ln(A(T) / S₀) / T, including discrete dividends.
    /// Only available for linear spot options.
    pub fn implied_yields(&self) -> Option<&[f64]> {
        (!self.spec.is_inverse() && !self.spec.is_futures()).then_some(&self.q)
    }

    /// Implied discrete dividends in chronological order. Linear spot options
    /// return an empty slice if no dividends were detected. Futures and inverse
    /// options return `None`. Windows without dividends are omitted, so event
    /// indices do not correspond to [`maturities()`](Self::maturities).
    pub fn dividends(&self) -> Option<&[ImpliedDividend]> {
        self.dividends.as_ref().map(|d| d.events.as_slice())
    }

    /// Interpolate with smooth dividends and no explicit delivery.
    pub fn interpolate(&self, maturity: f64) -> Result<CarryPoint> {
        self.interpolate_with(maturity, CarryQuery::default())
    }

    /// Interpolate log-linearly up to the last fitted maturity. Spot curves
    /// extend back to time zero (exclusive) only when a spot price is available.
    /// Futures queries stay within one delivery's listed range. With multiple
    /// deliveries, specify a name unless querying an unnamed expiry exactly.
    /// Pass `curve.maturities()[j]` directly for an exact listed-node match.
    pub fn interpolate_with(&self, maturity: f64, query: CarryQuery<'_>) -> Result<CarryPoint> {
        self.interpolate_in_group(maturity, query)
            .map(|(point, _)| point)
    }

    pub(crate) fn interpolate_in_group(
        &self,
        maturity: f64,
        query: CarryQuery<'_>,
    ) -> Result<(CarryPoint, &DeliveryGroup)> {
        let (target, group) = self.resolve_target(maturity, query.delivery)?;
        let point = match target {
            CarryTarget::Exact(j) => self.point_at(j),
            CarryTarget::Between(interval) => match CarryStrategy::from(self.spec) {
                CarryStrategy::LinearSpot => self.linear_spot(&interval, query.dividends),
                CarryStrategy::InverseSpot => self.inverse_spot(&interval),
                CarryStrategy::UpfrontFutures => self.upfront_futures(&interval),
                CarryStrategy::FuturesMargin => self.futures_margin(&interval),
            },
        };
        if !point.forward.is_finite()
            || ![
                point.discount_factor,
                point.prepaid_forward,
                point.zero_rate,
                point.implied_yield,
            ]
            .into_iter()
            .flatten()
            .all(f64::is_finite)
        {
            exn::bail!(UnfoldError::invalid_input("non-finite carry point"));
        }
        Ok((point, group))
    }

    fn point_at(&self, j: usize) -> CarryPoint {
        CarryPoint {
            maturity: self.times[j],
            forward: self.f[j],
            discount_factor: self.discount_factors().map(|d| d[j]),
            prepaid_forward: self.prepaid_forwards().map(|a| a[j]),
            zero_rate: self.zero_rates().map(|r| r[j]),
            implied_yield: self.implied_yields().map(|q| q[j]),
        }
    }

    fn linear_spot(&self, interval: &CarryInterval, dividends: DividendPolicy) -> CarryPoint {
        let log_d = self.log_discount(interval);
        let log_a = self.log_prepaid_ratio(interval, dividends);
        CarryPoint {
            maturity: interval.maturity,
            // Rounding a subnormal discount before division can overflow the forward.
            forward: (self.s0.ln() + log_a - log_d).exp(),
            discount_factor: Some(log_d.exp()),
            prepaid_forward: Some((self.s0.ln() + log_a).exp()),
            zero_rate: Some(-log_d / interval.maturity),
            implied_yield: Some(-log_a / interval.maturity),
        }
    }

    fn inverse_spot(&self, interval: &CarryInterval) -> CarryPoint {
        let left = interval.left(&self.f, self.s0);
        let forward = interval.blend(left.ln(), self.f[interval.hi].ln()).exp();
        CarryPoint::forward_only(interval.maturity, forward)
    }

    fn upfront_futures(&self, interval: &CarryInterval) -> CarryPoint {
        let forward = self.f[interval.first];
        let (discount, rate) = self.discount_and_rate(interval);
        CarryPoint {
            maturity: interval.maturity,
            forward,
            discount_factor: Some(discount),
            prepaid_forward: Some(discount * forward),
            zero_rate: Some(rate),
            implied_yield: None,
        }
    }

    fn futures_margin(&self, interval: &CarryInterval) -> CarryPoint {
        CarryPoint::forward_only(interval.maturity, self.f[interval.first])
    }

    fn discount_and_rate(&self, interval: &CarryInterval) -> (f64, f64) {
        interval.listed_discount_and_rate.unwrap_or_else(|| {
            let log_d = self.log_discount(interval);
            (log_d.exp(), -log_d / interval.maturity)
        })
    }

    fn log_discount(&self, interval: &CarryInterval) -> f64 {
        let left = interval.left(&self.d, 1.0);
        log_discount_between(left, self.d[interval.hi], interval.weight)
    }

    fn log_prepaid_ratio(&self, interval: &CarryInterval, dividends: DividendPolicy) -> f64 {
        let left = interval.left(&self.a, self.s0);
        let right = self.a[interval.hi];
        let smooth = CarryInterval::smooth_log_ratio(left, right, self.s0, interval.weight);
        match dividends {
            DividendPolicy::Smooth => smooth,
            DividendPolicy::DiscreteAtEstimatedTime => {
                let (pv, ex_time) = self.dividends.as_ref().map_or((0.0, None), |s| {
                    (s.pv_steps[interval.hi], s.ex_times[interval.hi])
                });
                smooth + interval.log_dividend_adjustment(left, right, pv, ex_time)
            }
        }
    }

    fn resolve_target(
        &self,
        maturity: f64,
        delivery: Option<&str>,
    ) -> Result<(CarryTarget, &DeliveryGroup)> {
        positive("maturity", maturity)?;
        let hi = self.times.partition_point(|&t| t < maturity);
        let &end = self
            .times
            .get(hi)
            .ok_or_else(|| UnfoldError::invalid_input("maturity exceeds the last expiry"))?;
        let listed = (end == maturity).then_some(hi);
        let group = self.query_group(delivery, listed)?;
        let first = group.first_expiry();
        let earliest = self.spot.map_or(self.times[first], |_| 0.0);
        let (_, &last) = group.slice(&self.times).last();
        if !(earliest..=last).contains(&maturity) {
            exn::bail!(UnfoldError::invalid_input(format!(
                "maturity outside fitted range for {}",
                group.display_name()
            )));
        }
        if let Some(j) = listed.filter(|&j| self.calendar.group_of(j).id() == group.id()) {
            return Ok((CarryTarget::Exact(j), group));
        }

        let start = hi.checked_sub(1).map_or(0.0, |j| self.times[j]);
        let interval = CarryInterval {
            first,
            hi,
            listed_discount_and_rate: listed.map(|j| (self.d[j], self.r[j])),
            maturity,
            start,
            end,
            midpoint: start.midpoint(end),
            weight: (maturity - start) / (end - start),
        };
        Ok((CarryTarget::Between(interval), group))
    }

    fn query_group(&self, delivery: Option<&str>, listed: Option<usize>) -> Result<&DeliveryGroup> {
        let groups = self.calendar.groups();
        match (delivery, groups) {
            (Some(_), _) if !self.spec.is_futures() => {
                exn::bail!(UnfoldError::invalid_input(
                    "spot contracts have no delivery"
                ))
            }
            (Some(name), _) => Ok(groups
                .iter()
                .find(|g| self.deliveries[g.first_expiry()].as_deref() == Some(name))
                .ok_or_else(|| UnfoldError::invalid_input(format!("unknown delivery {name:?}")))?),
            (None, [only]) => Ok(only),
            // Unnamed futures each form a singleton with no selectable name.
            (None, _) => Ok(listed
                .filter(|&j| self.deliveries[j].is_none())
                .map(|j| self.calendar.group_of(j))
                .ok_or_else(|| {
                    UnfoldError::invalid_input("multiple futures deliveries, specify delivery")
                })?),
        }
    }

    /// Origin of each forward, including any missing-data fallback.
    pub fn sources(&self) -> &[CarrySource] {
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

    /// Yield and cash flows for the American tree. Once a discrete payment is
    /// included, use only the residual continuous yield to avoid double counting.
    pub(crate) fn tree_dividends(&self, j: usize) -> (f64, Vec<CashDividend>) {
        let Some(schedule) = self.dividends.as_ref() else {
            return (self.q[j], Vec::new());
        };
        let cash_flows = schedule.cash_flows_before(self.times[j]);
        let yield_rate = if cash_flows.is_empty() {
            self.q[j]
        } else {
            self.q_cont[j]
        };
        (yield_rate, cash_flows)
    }

    pub(crate) fn shares_futures_tree(&self, group: &DeliveryGroup) -> bool {
        self.spec.is_american()
            && self.spec.is_futures()
            && !self.spec.is_futures_style_margin()
            && group.expiries().len() > 1
    }

    /// A delivery block must see the same discount path before and after merging.
    pub(crate) fn futures_discount_schedule<'a>(
        &self,
        group: &DeliveryGroup,
        times: &'a [f64],
    ) -> TreeSchedule<'a> {
        debug_assert_eq!(times.len(), group.expiries().len() + 1);
        debug_assert_eq!(times[0], 0.0);
        let mut log_discounts = Vec::with_capacity(times.len());
        log_discounts.push(0.0);
        for (k, &j) in group.expiries().iter().enumerate() {
            debug_assert_eq!(times[k + 1], self.times[j]);
            log_discounts.push(self.d[j].ln());
        }
        TreeSchedule {
            times,
            spot: 1.0,
            max_prepaid: 1.0,
            log_discounts,
            log_prepaid: Vec::new(),
        }
    }

    fn prepaid_with_published_dividends(&self, j: usize) -> f64 {
        self.a[j] + self.dividends.as_ref().map_or(0., |s| s.published[j])
    }

    /// A knot below the tree floor has no sensitivity to its prepaid input.
    pub(crate) fn unfloored_prepaid(&self, j: usize) -> Option<f64> {
        let prepaid = self.prepaid_with_published_dividends(j);
        (prepaid / self.s0 >= MIN_PREPAID_RATIO).then_some(prepaid)
    }

    /// Include t = 0 and add back the inferred dividend steps before log
    /// interpolation. The tree will escrow its own pre-expiry cash flows.
    pub(crate) fn tree_schedule<'a>(&self, times: &'a [f64]) -> TreeSchedule<'a> {
        debug_assert_eq!(&times[1..], self.maturities());
        let mut log_discounts = Vec::with_capacity(times.len());
        let mut log_prepaid = Vec::with_capacity(times.len());
        let mut max_prepaid = self.s0;
        log_discounts.push(0.0);
        log_prepaid.push(0.0);
        for j in 0..self.times.len() {
            log_discounts.push(self.d[j].ln());
            let prepaid = self.prepaid_with_published_dividends(j);
            max_prepaid = max_prepaid.max(prepaid);
            log_prepaid.push(log_price_ratio(prepaid, self.s0).max(MIN_PREPAID_RATIO.ln()));
        }
        TreeSchedule {
            times,
            spot: self.s0,
            max_prepaid,
            log_discounts,
            log_prepaid,
        }
    }
}

#[derive(Debug, PartialEq)]
pub(crate) struct CashDividend<T = f64> {
    pub time: f64,
    pub amount: T,
}

pub(crate) fn cash_events_before(
    events: &[ImpliedDividend],
    maturity: f64,
) -> impl Iterator<Item = &ImpliedDividend> {
    events
        .iter()
        .take_while(move |event| event.estimated_time < maturity)
        .filter(|event| event.estimated_time > MIN_DIVIDEND_EX_TIME)
}

pub(crate) struct TreeSchedule<'a> {
    times: &'a [f64],
    spot: f64,
    max_prepaid: f64,
    log_discounts: Vec<f64>,
    log_prepaid: Vec<f64>,
}

impl<'a> TreeSchedule<'a> {
    pub(crate) fn times(&self) -> &'a [f64] {
        self.times
    }

    pub fn discount(&self, time: f64) -> f64 {
        interp_clamped_by(time, self.times, &self.log_discounts, blend_log_discount).exp()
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

/// Estimate carry from raw quotes, seeding the direct fit for American contracts.
pub(crate) fn estimate_carry(chain: &PreparedChain<'_>, cfg: &CarryConfig) -> Result<CarryCurve> {
    estimate_carry_with(chain, cfg, false)
}

fn estimate_carry_with(
    chain: &PreparedChain<'_>,
    cfg: &CarryConfig,
    paired_only: bool,
) -> Result<CarryCurve> {
    let expiries: Vec<_> = chain
        .expiries
        .iter()
        .map(|e| e.label.map(str::to_owned))
        .collect();
    let times: Vec<_> = chain.expiries.iter().map(|e| e.maturity).collect();
    let spec = chain.spec;
    if spec.is_inverse() {
        return inverse::estimate(chain, expiries, times);
    }

    let data = parity::collect_with(chain, cfg, paired_only)?;
    let mut estimates = joint::fit(&data, &times, chain, cfg)?;
    let sources = data
        .slices
        .iter()
        .map(|slice| match slice.reference {
            ForwardReference::SpotFallback(_) => CarrySource::SpotReference,
            _ => CarrySource::JointFit {
                parity_pairs: slice.pairs.iter().filter(|p| p.reliability > 0.0).count(),
                public_forward_weight: slice.published.map(|anchor| anchor.weight),
            },
        })
        .collect();
    let mut forwards: Vec<_> = estimates
        .prepaid
        .iter()
        .zip(&estimates.discounts)
        .map(|(a, d)| a / d)
        .collect();
    if spec.is_futures() {
        for group in chain.calendar.groups() {
            let first = group.first_expiry();
            let (f, sync) = match data.slices[first].reference {
                ForwardReference::SpotFallback(price) => (price, group.expiries()),
                _ => (forwards[first], group.tail_expiries()),
            };
            for &j in sync {
                forwards[j] = f;
                estimates.prepaid[j] = estimates.discounts[j] * f;
            }
        }
    }
    let policy = Publication::Threshold;
    linear_curve(chain, times, expiries, estimates, forwards, sources, policy)
}

enum Publication {
    Threshold,
    Frozen,
}

fn linear_curve(
    chain: &PreparedChain<'_>,
    times: Vec<f64>,
    expiries: Vec<Option<String>>,
    estimates: joint::Estimates,
    forwards: Vec<f64>,
    sources: Vec<CarrySource>,
    publication: Publication,
) -> Result<CarryCurve> {
    let spec = chain.spec;
    let joint::Estimates {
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
            Publication::Threshold => {
                DividendSchedule::new(&times, &discounts, steps, ex_times, spot)
            }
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
    CarryInputs {
        spec,
        calendar: chain.calendar.clone(),
        expiries,
        times,
        forwards,
        sources,
    }
    .linear(deliveries, discounts, prepaid, spot, dividends)
    .checked(chain)
}

struct CarryInputs {
    spec: ContractSpec,
    calendar: DeliveryCalendar,
    expiries: Vec<Option<String>>,
    times: Vec<f64>,
    forwards: Vec<f64>,
    sources: Vec<CarrySource>,
}

impl CarryInputs {
    fn inverse(self, spot: Option<f64>) -> CarryCurve {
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
            .map(|(&forward, &t)| log_price_ratio(s0, forward) / t.max(1e-8))
            .collect();
        CarryCurve {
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

    fn linear(
        self,
        deliveries: Vec<Option<String>>,
        discounts: Vec<f64>,
        prepaid: Vec<f64>,
        spot: f64,
        dividends: Option<DividendSchedule>,
    ) -> CarryCurve {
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
        CarryCurve {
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

impl CarryCurve {
    pub(super) fn checked(self, chain: &PreparedChain<'_>) -> Result<Self> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        if !positive(self.s0) || self.spot.is_some_and(|s| !positive(s)) {
            exn::bail!(UnfoldError::solver_failure("non-finite carry spot"));
        }
        let bad: Vec<_> = (0..self.times.len())
            .filter(|&j| {
                !positive(self.f[j])
                    || !positive(self.d[j])
                    || !positive(self.a[j])
                    || !self.r[j].is_finite()
                    || !self.q[j].is_finite()
                    || !self.q_cont[j].is_finite()
            })
            .map(|j| chain.expiries[j].input_index)
            .collect();
        if !bad.is_empty() {
            exn::bail!(
                UnfoldError::solver_failure("non-finite carry rates").with_expiry_indices(bad)
            );
        }
        Ok(self)
    }

    pub(crate) fn raw_dividend_pv_steps(&self) -> Option<&[f64]> {
        self.dividends.as_ref().map(|s| s.raw_steps.as_slice())
    }

    pub(crate) fn dividend_pv_steps(&self) -> Option<&[f64]> {
        self.dividends.as_ref().map(|s| s.pv_steps.as_slice())
    }

    pub(crate) fn try_dividend_pv_steps(&self) -> Result<&[f64]> {
        self.dividend_pv_steps().ok_or_else(|| {
            exn::Exn::new(UnfoldError::invalid_input("missing spot dividend schedule"))
        })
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

    pub(crate) fn from_snapshot(
        spec: ContractSpec,
        spot: Option<f64>,
        rows: &[ExpirySnapshot],
    ) -> Result<Self> {
        use CarryStrategy::*;

        if let Some(value) = spot {
            positive("spot", value)?;
        }
        let entries = rows
            .iter()
            .enumerate()
            .map(|(j, e)| (j, e.maturity, e.label.as_deref(), e.delivery.as_deref()));
        let sources = rows.iter().map(|e| e.source(spec, spot));
        let inputs = CarryInputs {
            spec,
            calendar: DeliveryCalendar::from_entries(spec, entries),
            times: rows.iter().map(|e| e.maturity).collect(),
            expiries: rows.iter().map(|e| e.label.clone()).collect(),
            forwards: rows.iter().map(|e| e.forward).collect(),
            sources: sources.collect::<Result<_>>()?,
        };
        let curve = match CarryStrategy::from(spec) {
            InverseSpot => inputs.restore_inverse(spot, rows)?,
            LinearSpot => inputs.restore_spot(spot, rows)?,
            UpfrontFutures | FuturesMargin => inputs.restore_futures(spot, rows)?,
        };
        let mut rates = curve.r.iter().chain(&curve.q).chain(&curve.q_cont);
        if !rates.all(|x| x.is_finite()) {
            exn::bail!(UnfoldError::invalid_input("non-finite carry rates"));
        }
        Ok(curve)
    }
}

impl CarryInputs {
    fn restore_inverse(self, spot: Option<f64>, rows: &[ExpirySnapshot]) -> Result<CarryCurve> {
        // Replay the fit with only direct observations, ignoring all claimed fills.
        let mut sources = self.sources.clone();
        let mut expected = self.forwards.clone();
        for (f, source) in expected.iter_mut().zip(&sources) {
            if !matches!(
                source,
                CarrySource::PublicForward | CarrySource::InverseParity
            ) {
                *f = f64::NAN;
            }
        }
        inverse::fill_missing(&self.times, &mut expected, &mut sources, spot)
            .map_err(|_| UnfoldError::invalid_input("missing inverse anchor"))?;
        for (j, row) in rows.iter().enumerate() {
            if sources[j] != self.sources[j]
                || !same_forward(row.forward, expected[j])
                || row.discount_factor.is_some()
                || row.prepaid_forward.is_some()
                || row.dividend_pv_step.is_some()
                || row.dividend_ex_time.is_some()
                || row.quote_selection != ResolvedQuoteSelection::OtmOnly
            {
                exn::bail!(UnfoldError::invalid_input("invalid inverse carry"));
            }
        }
        Ok(self.inverse(spot))
    }

    fn restore_spot(self, spot: Option<f64>, rows: &[ExpirySnapshot]) -> Result<CarryCurve> {
        let spot = spot.ok_or_else(|| UnfoldError::invalid_input("missing spot"))?;
        let (discounts, prepaid) = linear_columns(rows)?;
        let mut steps = Vec::with_capacity(rows.len());
        let mut ex_times = Vec::with_capacity(rows.len());
        for (j, ((row, a), d)) in rows.iter().zip(&prepaid).zip(&discounts).enumerate() {
            // Smooth log forwards are affine between nodes. Discrete carry adds
            // two more extrema candidates at the dividend jump below.
            let log_forward = spot.ln() + (a.ln() - spot.ln()) - d.ln();
            positive("smooth forward", log_forward.exp())?;
            let Some(pv) = row.dividend_pv_step else {
                exn::bail!(UnfoldError::invalid_input("missing dividend step"));
            };
            non_negative("dividend_pv_step", pv)?;
            if let Some(ex_time) = row.dividend_ex_time {
                if !self.spec.is_american() {
                    exn::bail!(UnfoldError::invalid_input(
                        "dividend_ex_time requires a linear American spot contract"
                    ));
                }
                let start = j.checked_sub(1).map_or(0.0, |i| self.times[i]);
                let end = self.times[j];
                let weight = (ex_time - start) / (end - start);
                if pv == 0.0
                    || !ex_time.is_finite()
                    || ex_time <= MIN_DIVIDEND_EX_TIME
                    || ex_time <= start
                    || ex_time >= end
                    || same_maturity(ex_time, start)
                    || same_maturity(ex_time, end)
                    || !(weight > 0.0 && weight < 1.0)
                {
                    exn::bail!(UnfoldError::invalid_input("invalid dividend_ex_time"));
                }
            }
            steps.push(pv);
            ex_times.push(row.dividend_ex_time);
        }
        let schedule = DividendSchedule::from_published(&self.times, &discounts, steps, ex_times)?;
        for (j, &pv) in schedule
            .pv_steps
            .iter()
            .enumerate()
            .filter(|&(_, pv)| *pv > 0.)
        {
            let left = j.checked_sub(1).map_or(spot, |i| prepaid[i]);
            let right = prepaid[j];
            let start = j.checked_sub(1).map_or(0.0, |i| self.times[i]);
            let midpoint = start.midpoint(self.times[j]);
            let timing = dividend_timing(&self.times, &discounts, j, schedule.ex_times[j]);
            // Adjacent floats have no interior query. Listed times use exact nodes.
            if timing.weight == 0. || timing.weight == 1. {
                continue;
            }
            let smooth = CarryInterval::smooth_log_ratio(left, right, spot, timing.weight);
            let jump = match schedule.ex_times[j] {
                Some(t) if t != midpoint => {
                    CarryInterval::off_midpoint_log_jump(left, right, pv, timing.weight)
                }
                _ => {
                    let ratio = CarryInterval::dividend_ratio(left, right, pv);
                    positive("dividend midpoint ratio", ratio)?;
                    2.0 * ratio.ln()
                }
            };
            non_negative("dividend log jump", jump)?;
            for exponent in [timing.weight - 1., timing.weight] {
                let log_a = smooth + exponent * jump;
                if !(-log_a / timing.time).is_finite() {
                    exn::bail!(UnfoldError::invalid_input("non-finite dividend yield"));
                }
                let a = (spot.ln() + log_a).exp();
                positive("dividend prepaid forward", a)?;
                positive(
                    "dividend forward",
                    (spot.ln() + log_a - timing.log_discount).exp(),
                )?;
            }
        }
        let mut totals = schedule.published.iter().zip(&prepaid);
        if totals.any(|(&pv, a)| pv >= spot || !(a + pv).is_finite()) {
            exn::bail!(UnfoldError::invalid_input("invalid dividend schedule"));
        }
        let names = vec![None; rows.len()];
        Ok(self.linear(names, discounts, prepaid, spot, Some(schedule)))
    }

    fn restore_futures(self, spot: Option<f64>, rows: &[ExpirySnapshot]) -> Result<CarryCurve> {
        if spot.is_some()
            || rows
                .iter()
                .any(|e| e.dividend_pv_step.is_some() || e.dividend_ex_time.is_some())
        {
            exn::bail!(UnfoldError::invalid_input("unexpected spot or dividend"));
        }
        let (discounts, prepaid) = linear_columns(rows)?;
        let fallback = |j: usize| self.sources[j] == CarrySource::SpotReference;
        let mut references = (0..rows.len())
            .filter(|&j| fallback(j))
            .map(|j| self.forwards[j]);
        if let Some(common) = references.next() {
            if !references.all(|f| same_forward(f, common)) {
                exn::bail!(UnfoldError::invalid_input(
                    "inconsistent futures spot reference"
                ));
            }
        }
        for group in self.calendar.groups() {
            let first = group.first_expiry();
            let last = group.last_expiry();
            let forward = self.forwards[first];
            let rest = group.tail_expiries();
            if rest
                .iter()
                .any(|&j| self.forwards[j] != forward || fallback(j) != fallback(first))
            {
                exn::bail!(UnfoldError::invalid_input("inconsistent delivery carry"));
            }
            for d in &discounts[first..=last] {
                positive("delivery prepaid forward", d * forward)?;
            }
        }
        // Margin discounts can differ from unity by the solver's feasibility error.
        if self.spec.is_futures_style_margin() && discounts.iter().any(|d| (d - 1.).abs() > 1e-6) {
            exn::bail!(UnfoldError::invalid_input("invalid margin discount factor"));
        }
        let deliveries = rows.iter().map(|e| e.delivery.clone()).collect();
        Ok(self.linear(deliveries, discounts, prepaid, rows[0].forward, None))
    }
}

fn same_forward(actual: f64, expected: f64) -> bool {
    expected.is_finite() && (actual - expected).abs() <= 1e-9 * expected
}

fn linear_columns(rows: &[ExpirySnapshot]) -> Result<(Vec<f64>, Vec<f64>)> {
    rows.iter()
        .map(|row| {
            let (Some(d), Some(a)) = (row.discount_factor, row.prepaid_forward) else {
                exn::bail!(UnfoldError::invalid_input("missing linear carry"));
            };
            positive("discount_factor", d)?;
            positive("prepaid_forward", a)?;
            let product = d * row.forward;
            positive("discounted forward", product)?;
            if (product - a).abs() > 1e-9 * a.max(product) {
                exn::bail!(UnfoldError::invalid_input("inconsistent prepaid forward"));
            }
            Ok((d, a))
        })
        .collect()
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
        let yield_rate = |a: f64| log_price_ratio(spot, a) / time;
        total.push(yield_rate(prepaid[j]));
        continuous.push(yield_rate(prepaid[j] + cumulative));
    }
    (total, continuous)
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;
    use crate::ExerciseStyle::American;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::PremiumStyle::Upfront;
    use crate::Quote;

    #[test]
    fn direct_seed_refreshes_the_whole_delivery_that_lost_a_pair() -> Result<()> {
        let spec = ContractSpec::linear_futures(American, Upfront);
        let cfg = CarryConfig::default();
        let mut books = [
            (0.1, "A", 100.),
            (0.2, "B", 150.),
            (0.3, "A", 100.),
            (0.4, "B", 150.),
        ]
        .map(|(t, delivery, k)| {
            let quotes = vec![Quote::call(k, 4.9, 5.1), Quote::put(k, 4.9, 5.1)];
            let mut expiry = ExpiryQuotes::new(t, quotes);
            expiry.delivery = Some(delivery.into());
            expiry
        });
        books[2]
            .quotes
            .extend([Quote::call(101., 4.79, 4.81), Quote::put(101., 5.19, 5.21)]);
        let check = |seed: &CarryCurve, books: &[ExpiryQuotes]| -> Result<()> {
            for indices in [[0, 2], [1, 3]] {
                let input = OptionChain::new(spec, 0.01, indices.map(|j| books[j].clone()).into());
                let reference = estimate_carry(&input.prepare()?, &cfg)?;
                for (i, j) in indices.into_iter().enumerate() {
                    assert_eq!(seed.point_at(j), reference.point_at(i));
                    assert_eq!(seed.sources()[j], reference.sources()[i]);
                }
            }
            Ok(())
        };
        let input = OptionChain::new(spec, 0.01, books.to_vec());
        let chain = input.prepare()?;
        let prior = CarryCurve::direct_seed(&chain, &cfg, false, None)?;
        check(&prior, &books)?;

        let counts = chain.pairs.iter().map(Vec::len).collect::<Vec<_>>();
        books[2].quotes.pop();
        let screened = OptionChain::new(spec, 0.01, books.to_vec());
        let next =
            CarryCurve::direct_seed(&screened.prepare()?, &cfg, false, Some((&prior, &counts)))?;
        check(&next, &books)?;
        assert!(prior.forwards()[0] - next.forwards()[0] > 0.01);
        for j in [1, 3] {
            assert_eq!(next.point_at(j), prior.point_at(j));
        }
        Ok(())
    }

    #[test]
    fn exercise_plateau_implies_consistent_trial_carry() -> crate::Result<()> {
        let books = [(0.25, -0.5), (0.5, 0.), (0.75, 0.)].map(|(t, extra)| {
            let mut quotes = vec![Quote::call(100., 4., 5.), Quote::put(100., 4., 5.)];
            for (k, mid) in [(80., 20.8 + extra), (90., 10.9 + extra)] {
                quotes.push(Quote::call(k, mid - 0.01, mid + 0.01));
                quotes.push(Quote::put(200. - k, mid - 0.01, mid + 0.01));
            }
            ExpiryQuotes::new(t, quotes)
        });
        let mut input = OptionChain::new(ContractSpec::linear_spot(American), 0.01, books.into());
        input.spot_ref = Some(100.);
        let chain = input.prepare()?;
        let cfg = Default::default();
        let [(expiry, d, pv)]: [_; 1] = CarryCurve::plateaus(&chain, &cfg, false)?
            .try_into()
            .unwrap();
        assert_eq!(expiry, 1);
        assert_abs_diff_eq!(d, 0.99, epsilon = 1e-12);
        assert_abs_diff_eq!(pv, 2., epsilon = 1e-12);
        for (t, prepaid, dividend) in [(0.5, 0.01_f64.exp(), 0.15), (1., 0.02_f64.exp(), 0.25)] {
            let (prepaid_cap, dividend_cap) = CarryCurve::caps(t);
            assert_abs_diff_eq!(prepaid_cap, prepaid, epsilon = 1e-12);
            assert_abs_diff_eq!(dividend_cap, dividend, epsilon = 1e-12);
        }
        let carry = estimate_carry(&chain, &cfg)?;
        let forwards = vec![100., 98. / d, 98. / d];
        let trial = carry.trial(&chain, 100., forwards, vec![1., d, d], vec![0., pv, 0.])?;
        assert_abs_diff_eq!(trial.prepaid_forwards().unwrap()[1], 98., epsilon = 1e-12);
        let cash = trial.dividends().unwrap()[0].estimated_cash;
        assert_abs_diff_eq!(cash, 2. / d.sqrt(), epsilon = 1e-12);
        Ok(())
    }

    impl<'a> TreeSchedule<'a> {
        pub(crate) fn zero_yield_for_test(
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

    #[test]
    fn dividend_verification_tracks_both_sides_of_publication() {
        let schedule = |pv| {
            DividendSchedule::new(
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
        let [raw, effective] = above.changes(&below, 1);
        assert!(raw.abs() < 0.001 && effective > 0.05);
        assert!(
            schedule(0.0502)
                .changes(&above, 1)
                .iter()
                .all(|v| v.abs() < 0.001)
        );
        assert!(below.changes(&schedule(0.04), 0)[0] > 0.001);
    }

    #[test]
    fn american_carry_preserves_yields_and_scales_tree_prices_exactly() -> crate::Result<()> {
        let books = [0.25, 0.75].map(|t| {
            ExpiryQuotes::new(t, vec![Quote::call(100., 4., 5.), Quote::put(100., 4., 5.)])
        });
        let mut input = OptionChain::new(ContractSpec::linear_spot(American), 0.01, books.into());
        input.spot_ref = Some(100.);
        input.declared_dividends = vec![crate::DeclaredDividend::date_only(0.4)];
        let chain = input.prepare()?;
        let seed = estimate_carry(&chain, &CarryConfig::default())?;
        let trial = |scale| {
            seed.trial(
                &chain,
                100. * scale,
                vec![99. * scale, 96. * scale],
                vec![1., 1.],
                vec![0., 2. * scale],
            )
        };
        let base = trial(1.)?;
        let times = [0., 0.25, 0.75];
        let tree = base.tree_schedule(&times);
        for scale in [1. / 128., 1024.] {
            let scaled = trial(scale)?;
            let scaled_tree = scaled.tree_schedule(&times);
            for t in [0., 0.1, 0.25, 0.4, 0.75] {
                assert_eq!(
                    scaled_tree.prepaid_with_dividends(t),
                    scale * tree.prepaid_with_dividends(t),
                    "scale={scale}, t={t}"
                );
            }
            assert_eq!(
                scaled.implied_yields().unwrap(),
                base.implied_yields().unwrap()
            );
            assert_eq!(scaled.tree_dividends(1).0, base.tree_dividends(1).0);
            for dividends in [
                DividendPolicy::Smooth,
                DividendPolicy::DiscreteAtEstimatedTime,
            ] {
                let query = CarryQuery {
                    delivery: None,
                    dividends,
                };
                assert_eq!(
                    scaled.interpolate_with(0.4, query)?.implied_yield.unwrap(),
                    base.interpolate_with(0.4, query)?.implied_yield.unwrap(),
                    "scale={scale}, dividends={dividends:?}"
                );
            }
        }

        // The final prepaid is finite even though its ratio to spot overflows.
        let extreme = seed.trial(&chain, 0.25, vec![0.25, 1e308], vec![1.; 2], vec![0.; 2])?;
        let tree = extreme.tree_schedule(&times);
        for (t, expected) in [(0.25, 0.25), (0.5, 5e153), (0.75, 1e308)] {
            approx::assert_relative_eq!(
                tree.prepaid_with_dividends(t),
                expected,
                max_relative = 1e-12
            );
        }

        for spot in [2., 2_f64.powi(-30)] {
            let flat = seed.trial(
                &chain,
                spot,
                vec![f64::MAX / 2.; 2],
                vec![2.; 2],
                vec![0.; 2],
            )?;
            let midpoint = flat.tree_schedule(&times).prepaid_with_dividends(0.5);
            assert!(midpoint.is_finite(), "spot={spot}, midpoint={midpoint}");
            approx::assert_relative_eq!(midpoint, f64::MAX, max_relative = 1e-12);
        }
        Ok(())
    }

    #[test]
    fn tree_discounts_stay_finite_and_nonincreasing_on_flat_and_falling_spans() {
        let high = f64::MAX.ln();
        let lower = f64::from_bits(high.to_bits() - 1);
        let tree = TreeSchedule::zero_yield_for_test(
            &[0., 1., 101., 1101.],
            vec![0., high, high, lower],
            1.,
        );
        let peak = tree.discount(1.);
        assert!(peak.is_finite());
        for time in 2..=101 {
            assert_eq!(tree.discount(f64::from(time)), peak);
        }
        for time in 101..1101 {
            let start = tree.discount(f64::from(time));
            let end = tree.discount(f64::from(time + 1));
            assert!(end > 0. && end / start <= 1.);
        }
        assert_eq!(tree.discount(1101.), lower.exp());
    }

    #[test]
    fn tree_and_dividends_follow_the_same_exponential_curve_across_gaps() -> crate::Result<()> {
        use approx::assert_relative_eq;
        use serde_json::json;

        let times = [0., 1., 3., 4.];
        // The steep curve has two adjacent knots whose product underflows.
        for base in [0.5_f64, 1e-70] {
            let discount = |t| base.powf(t);
            let rows = [(1., 90., 10.), (3., 90., 0.), (4., 85., 5.)].map(|(t, a, pv)| {
                serde_json::from_value(json!({
                    "maturity": t, "quote_selection": "all",
                    "forward": a / discount(t), "prepaid_forward": a,
                    "discount_factor": discount(t), "dividend_pv_step": pv,
                    "carry_source": {"kind": "joint_fit", "parity_pairs": 2},
                    "width": 0.2, "breakpoints": [0.25, 0.5, 1., 1.5, 1.75],
                    "controls": [0.75, 2./3., 5./12., 0., 0., 0., 0.],
                    "left_tail_alpha": 2., "right_tail_lambda": 4., "left_tail_put": 0.
                }))
                .unwrap()
            });
            let curve =
                CarryCurve::from_snapshot(ContractSpec::linear_spot(American), Some(100.), &rows)?;
            let tree = curve.tree_schedule(&times);
            let events = curve.dividends().unwrap();
            assert_eq!(events.len(), 2);
            for (event, (time, pv)) in events.iter().zip([(0.5, 10.), (3.5, 5.)]) {
                assert_eq!(event.estimated_time, time);
                assert_relative_eq!(
                    event.estimated_cash,
                    pv / discount(time),
                    max_relative = 1e-12
                );
            }
            for t in [0.5, 1., 1.5, 3., 3.5, 4.] {
                let d = curve.interpolate(t)?.discount_factor.unwrap();
                assert_relative_eq!(d, discount(t), epsilon = 0., max_relative = 1e-12);
                assert_relative_eq!(
                    tree.discount(t),
                    discount(t),
                    epsilon = 0.,
                    max_relative = 1e-12
                );
            }
        }
        Ok(())
    }

    #[test]
    fn dividend_windows_skip_gaps_and_reuse_cash_amounts_across_expiries() {
        let schedule = DividendSchedule::new(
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
        let all = schedule.cash_flows_before(1.0);
        assert_eq!(all.len(), 2);
        assert_eq!(schedule.cash_flows_before(0.25), all[..1]);
        assert_eq!(schedule.cash_flows_before(0.50), all[..1]);
        assert_eq!(schedule.cash_flows_before(0.75), all);
    }

    #[test]
    fn off_midpoint_log_jump_matches_midpoint_formula_and_exact_pv_step() {
        // At these weights the smooth prepaid is 1e150 in either direction,
        // even though dividing the PV by the smaller endpoint overflows.
        for (left, right, a) in [(1e-200, 1e200, 0.875), (1e200, 1e-200, 0.125)] {
            let z = CarryInterval::off_midpoint_log_jump(left, right, 1e150, a);
            assert_abs_diff_eq!((a * z).exp() - ((a - 1.) * z).exp(), 1., epsilon = 1e-12);
        }

        for (left, right, pv) in [
            (100.0, 98.5, 1.5),
            (100.0, 96.0, 0.001),
            (100.0, 50.0, 40.0),
            (100.0, 102.0, 2.0),
        ] {
            let closed = 2.0 * CarryInterval::dividend_ratio(left, right, pv).ln();
            let solved = CarryInterval::off_midpoint_log_jump(left, right, pv, 0.5);
            assert_abs_diff_eq!(solved, closed, epsilon = 1e-13 * (1.0 + closed));
        }

        for a in [1e-25, 1e-12, 1e-8, 0.05, 0.12, 0.88, 0.99, 1.0 - 1e-8] {
            for (left, right, pv) in [
                (100.0, 98.0, 1e-6),
                (100.0, 97.5, 2.0),
                (100.0, 60.0, 35.0),
                (100.0, 100.0, 95.0),
            ] {
                let z = CarryInterval::off_midpoint_log_jump(left, right, pv, a);
                assert!(z.is_finite() && z > 0.0, "a={a}, pv={pv}, z={z}");
                let smooth = blend_log_discount(left.ln(), right.ln(), a);
                let before = (smooth + a * z).exp();
                let after = (smooth + (a - 1.0) * z).exp();
                assert_abs_diff_eq!(before - after, pv, epsilon = 1e-11 * (left + pv));
                if a > 1e-3 && a < 1.0 - 1e-3 {
                    let slope_before = (before.ln() - left.ln()) / a;
                    let slope_after = (right.ln() - after.ln()) / (1.0 - a);
                    assert_abs_diff_eq!(slope_before, slope_after, epsilon = 1e-11);
                }
            }
        }
    }
}
