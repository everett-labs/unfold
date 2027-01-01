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

use crate::ir::chain::DeliveryCalendar;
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

    pub(crate) fn build(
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

/// Forward prices, discount factors and yields across fitted expiries.
///
/// Each column follows the ascending order
/// of [`maturities`](Self::maturities). For example, `forwards()[i]` and `sources()[i]`
/// describe the same expiry. A column is `None` when the contract cannot identify it.
/// Expiries on the same futures delivery share a forward. All deliveries
/// share the currency discount curve.
/// Use [`Self::interpolate`] for carry between listed maturities.
#[derive(Debug, Clone)]
pub struct CarryCurve {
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

impl CarryCurve {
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
    pub spec: ContractSpec,
    pub calendar: DeliveryCalendar,
    pub expiries: Vec<Option<String>>,
    pub times: Vec<f64>,
    pub forwards: Vec<f64>,
    pub sources: Vec<CarrySource>,
}

impl ForwardCurve {
    pub(crate) fn inverse(self, spot: Option<f64>) -> CarryCurve {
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

    pub(crate) fn linear(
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
