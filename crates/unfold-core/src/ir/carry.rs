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
use crate::ir::chain::DeliveryGroup;

#[derive(Debug, Clone)]
pub(crate) struct Carry {
    pub(crate) spec: ContractSpec,
    /// Expiry labels supplied with the quotes, ordered by maturity.
    pub(crate) expiries: Vec<Option<String>>,
    /// Futures delivery identifiers in maturity order. Each missing identifier
    /// denotes an independent expiry for futures. Spot entries are all `None`.
    pub(crate) deliveries: Vec<Option<String>>,
    pub(crate) calendar: DeliveryCalendar,
    /// Times to expiry in years.
    pub(crate) times: Vec<f64>,
    pub(crate) d: Vec<f64>,
    pub(crate) a: Vec<f64>,
    /// Forward prices F(T).
    pub(crate) f: Vec<f64>,
    pub(crate) r: Vec<f64>,
    pub(crate) q: Vec<f64>,
    /// Numerical starting value for pricing schedules. Linear spot uses the
    /// fitted spot, inverse uses the supplied spot or the first forward, and
    /// futures use the first forward. Only [`Self::spot`] reports economic spot.
    pub(crate) s0: f64,
    /// Fitted spot for linear spot options, the supplied spot reference for
    /// inverse options, and `None` for futures.
    pub(crate) spot: Option<f64>,
    pub(crate) dividends: Option<DividendSchedule>,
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
        debug_assert_eq!(
            self.calendar
                .groups()
                .iter()
                .map(|group| group.expiries().len())
                .sum::<usize>(),
            n
        );
        debug_assert_eq!(
            self.dividends.is_some(),
            !self.spec.is_inverse() && !self.spec.is_futures()
        );
        if let Some(schedule) = &self.dividends {
            schedule.debug_assert_len(n);
        }
    }

    pub(crate) fn shares_futures_tree(&self, group: &DeliveryGroup) -> bool {
        self.spec.is_american()
            && self.spec.is_futures()
            && !self.spec.is_futures_style_margin()
            && group.expiries().len() > 1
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
    pub(crate) raw_steps: Vec<f64>,
    pub(crate) pv_steps: Vec<f64>,
    pub(crate) ex_times: Vec<Option<f64>>,
    pub(crate) cumulative: Vec<f64>,
    pub(crate) published: Vec<f64>,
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
