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

use crate::contract::ContractSpec;
use crate::ir::chain::DeliveryCalendar;

/// Fitted carry curves and pricing inputs in maturity order.
#[derive(Debug, Clone)]
pub(crate) struct Carry {
    /// Contract conventions for pricing and curve availability.
    pub(crate) spec: ContractSpec,
    /// Expiry labels supplied with the quotes.
    pub(crate) expiries: Vec<Option<String>>,
    /// Futures delivery IDs. Unnamed futures are independent, and spot has no IDs.
    pub(crate) deliveries: Vec<Option<String>>,
    /// Delivery groups and calendar pairs for these expiries.
    pub(crate) calendar: DeliveryCalendar,
    /// Times to expiry T in years.
    pub(crate) times: Vec<f64>,
    /// Discount factors D(T).
    pub(crate) d: Vec<f64>,
    /// Prepaid forwards A(T) = D(T) F(T).
    pub(crate) a: Vec<f64>,
    /// Forward prices F(T).
    pub(crate) f: Vec<f64>,
    /// Continuously compounded zero rates r(T).
    pub(crate) r: Vec<f64>,
    /// Total implied yields q(T), including discrete dividends.
    pub(crate) q: Vec<f64>,
    /// Pricing start S₀, using [`Self::spot`] or the first forward.
    pub(crate) s0: f64,
    /// Fitted spot for linear spot options, supplied spot for inverse, or `None` for futures.
    pub(crate) spot: Option<f64>,
    /// Discrete dividend schedule for linear spot options only.
    pub(crate) dividends: Option<DividendSchedule>,
    /// Continuous yields excluding published discrete dividends.
    pub(crate) q_cont: Vec<f64>,
    /// Origin of each forward, including any missing-data fallback.
    pub(crate) sources: Vec<CarrySource>,
}

impl Carry {
    pub(crate) fn debug_assert_invariants(&self) {
        let n = self.times.len();
        debug_assert!(!self.times.is_empty());
        debug_assert_eq!(self.expiries.len(), n);
        debug_assert_eq!(self.deliveries.len(), n);
        debug_assert_eq!([self.d.len(), self.a.len(), self.f.len()], [n; 3]);
        debug_assert_eq!([self.r.len(), self.q.len(), self.q_cont.len()], [n; 3]);
        debug_assert_eq!(self.sources.len(), n);
        debug_assert_eq!(self.calendar.n_expiries(), n);
        debug_assert_eq!(
            self.dividends.is_some(),
            !self.spec.is_inverse() && !self.spec.is_futures()
        );

        if let Some(schedule) = &self.dividends {
            schedule.debug_assert_len(n);
        }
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
    /// indices do not correspond to [`Self::times`].
    pub(crate) fn dividends(&self) -> Option<&[ImpliedDividend]> {
        self.dividends.as_ref().map(|d| d.events.as_slice())
    }

    /// Divide a linear price by its prepaid forward D F. Inverse quotes are
    /// already expressed in normalized units.
    pub(crate) fn premium_scale(&self, j: usize) -> f64 {
        if self.spec.is_inverse() {
            1.0
        } else {
            self.a[j]
        }
    }

    pub(crate) fn prepaid_with_published_dividends(&self, j: usize) -> f64 {
        self.a[j] + self.dividends.as_ref().map_or(0.0, |s| s.published[j])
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
        let start = j.checked_sub(1).map_or(0.0, |prev| self.times[prev]);
        let midpoint = start.midpoint(self.times[j]);
        schedule.ex_times[j].filter(|&t| t != midpoint)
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

/// Discrete dividends inferred from a linear spot option chain.
#[derive(Debug, Clone)]
pub(crate) struct DividendSchedule {
    /// Fitted dividend present value per expiry window before thresholding.
    pub(crate) raw_steps: Vec<f64>,
    /// Published dividend present value per expiry window after thresholding.
    pub(crate) pv_steps: Vec<f64>,
    /// Optional ex-dividend time in years for each window.
    pub(crate) ex_times: Vec<Option<f64>>,
    /// Cumulative fitted present value through each expiry.
    pub(crate) cumulative: Vec<f64>,
    /// Cumulative published present value through each expiry.
    pub(crate) published: Vec<f64>,
    /// Nonzero published dividends in chronological order.
    pub(crate) events: Vec<ImpliedDividend>,
}

impl DividendSchedule {
    pub(crate) fn debug_assert_len(&self, n: usize) {
        debug_assert_eq!(self.raw_steps.len(), n);
        debug_assert_eq!(self.pv_steps.len(), n);
        debug_assert_eq!(self.ex_times.len(), n);
        debug_assert_eq!(self.cumulative.len(), n);
        debug_assert_eq!(self.published.len(), n);
    }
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
