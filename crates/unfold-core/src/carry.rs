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

use parity::ForwardReference;
pub(crate) use parity::informative_time_value;
pub(crate) use parity::usable_american_range;

use crate::chain::ContractSpec;
use crate::chain::DeliveryCalendar;
use crate::chain::PreparedChain;
use crate::error::Result;
use crate::interpolation::interp_clamped;
use crate::prices::ExercisePremium;
use crate::prices::ExercisePremiums;
use crate::validation::positive;

/// Bounds on fitted zero rates for linear contracts with upfront premiums.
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

    /// Use one discount interval for the raw quote screen and both carry programs.
    fn discount_bounds(&self, spec: ContractSpec, t: f64, published: bool) -> (f64, f64) {
        if spec.is_futures_style_margin() {
            return (1.0, 1.0);
        }
        let max_rate = if spec.is_futures() && published {
            self.max_rate.min(0.06)
        } else {
            self.max_rate
        };
        let d_lo = (-max_rate * t).exp();
        let d_hi = if self.allow_negative_rates {
            (0.05 * t).exp()
        } else {
            1.0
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
    /// Midpoint of the window. The exact ex-dividend date is unknown.
    pub estimated_time: f64,
    /// Fitted present value of all discrete dividends in this window.
    pub present_value: f64,
    /// Present value divided by the linearly interpolated discount factor at the midpoint.
    pub estimated_cash: f64,
}

/// Discrete dividends inferred from a linear spot option chain.
#[derive(Debug, Clone)]
pub struct DividendSchedule {
    pv_steps: Vec<f64>,
    events: Vec<ImpliedDividend>,
}

impl DividendSchedule {
    fn new(times: &[f64], discounts: &[f64], pv_steps: Vec<f64>) -> Self {
        let mut events = Vec::new();
        for (j, &present_value) in pv_steps.iter().enumerate() {
            if present_value == 0.0 {
                continue;
            }
            let (earliest, d_start) = if j == 0 {
                (0.0, 1.0)
            } else {
                (times[j - 1], discounts[j - 1])
            };
            let latest = times[j];
            let estimated_time = 0.5 * (earliest + latest);
            let discount = interp_clamped(
                estimated_time,
                &[earliest, latest],
                &[d_start, discounts[j]],
            );
            events.push(ImpliedDividend {
                earliest,
                latest,
                estimated_time,
                present_value,
                estimated_cash: present_value / discount.max(1e-12),
            });
        }
        Self { pv_steps, events }
    }

    /// Events in chronological order. Windows without dividends are omitted,
    /// so event indices do not correspond to [`CarryCurve::maturities`].
    pub fn events(&self) -> &[ImpliedDividend] {
        &self.events
    }

    fn cash_flows_before(&self, maturity: f64) -> Vec<CashDividend> {
        self.events
            .iter()
            .take_while(|event| event.estimated_time < maturity)
            .filter(|event| event.estimated_time > 1e-9)
            .map(|event| CashDividend {
                time: event.estimated_time,
                amount: event.estimated_cash,
            })
            .collect()
    }
}

/// Forward prices, discount factors and yields across fitted expiries.
///
/// [`Surface::carry`](crate::Surface::carry) returns columns in ascending order
/// of [`maturities`](Self::maturities). For example, `forwards()[i]` and `sources()[i]`
/// describe the same expiry. A column is `None` when the contract cannot identify it.
/// Expiries on the same futures delivery share a forward. All deliveries
/// share the currency discount curve.
/// For one maturity, use [`Surface::expiry`](crate::Surface::expiry).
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
    // Effective spread widening for smoothing, measured in ticks per leg.
    pub(crate) parity_conflict_ticks: Vec<f64>,
    // Indexed by the original call row. None means unexamined, Some(0) rejected.
    pub(crate) parity_reliability: Vec<Option<f64>>,
    dividends: Option<DividendSchedule>,
    q_cont: Vec<f64>,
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

    /// Implied discrete dividends for linear spot options. An empty schedule means
    /// no dividends were detected. Futures and inverse options return `None`.
    pub fn dividends(&self) -> Option<&DividendSchedule> {
        self.dividends.as_ref()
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
        let Some(schedule) = self.dividends() else {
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

    /// Include t = 0 and add back the inferred dividend steps before log
    /// interpolation. The tree will escrow its own pre-expiry cash flows.
    pub(crate) fn tree_schedule<'a>(&self, times: &'a [f64]) -> TreeSchedule<'a> {
        debug_assert_eq!(&times[1..], self.maturities());
        let mut log_discounts = Vec::with_capacity(times.len());
        let mut log_prepaid = Vec::with_capacity(times.len());
        log_discounts.push(0.0);
        log_prepaid.push(self.s0.max(1e-12).ln());
        let mut cumulative_pv = 0.0;
        for j in 0..self.times.len() {
            if let Some(schedule) = self.dividends() {
                cumulative_pv += schedule.pv_steps[j];
            }
            log_discounts.push(self.d[j].max(1e-12).ln());
            log_prepaid.push((self.a[j] + cumulative_pv).max(1e-12).ln());
        }
        TreeSchedule {
            times,
            log_discounts,
            log_prepaid,
        }
    }
}

#[derive(Debug, PartialEq)]
pub(crate) struct CashDividend {
    pub time: f64,
    pub amount: f64,
}

pub(crate) struct TreeSchedule<'a> {
    times: &'a [f64],
    log_discounts: Vec<f64>,
    log_prepaid: Vec<f64>,
}

impl TreeSchedule<'_> {
    pub fn discount(&self, time: f64) -> f64 {
        interp_clamped(time, self.times, &self.log_discounts).exp()
    }

    pub fn prepaid_with_dividends(&self, time: f64) -> f64 {
        interp_clamped(time, self.times, &self.log_prepaid).exp()
    }
}

/// American premiums and the dividend schedule used to compute them.
#[derive(Clone, Copy)]
pub(crate) struct ExerciseAdjustment<'a> {
    pub premiums: &'a [ExercisePremium],
    pub dividends: Option<&'a DividendSchedule>,
}

/// Fit the carry curve for one pass. The initial pass uses raw quoted
/// premiums. Later passes strip the most recent American exercise premium.
pub(crate) fn estimate_carry(
    chain: &PreparedChain<'_>,
    adjustment: Option<ExerciseAdjustment<'_>>,
    cfg: &CarryConfig,
) -> Result<CarryCurve> {
    let expiries: Vec<_> = chain.expiries.iter().map(|e| e.label.clone()).collect();
    let times: Vec<_> = chain.expiries.iter().map(|e| e.maturity).collect();
    let spec = chain.spec;
    if spec.is_inverse() {
        return inverse::estimate(chain, expiries, times);
    }

    let premiums = adjustment.map_or(ExercisePremiums::Unstripped, |a| {
        ExercisePremiums::Stripped(a.premiums)
    });
    let dividends = adjustment.and_then(|a| a.dividends);
    let data = parity::collect(chain, premiums, cfg)?;
    let conflicts = solver::conflicts(&data)?;
    let estimates = joint::fit(&data, &times, chain, cfg, &conflicts, dividends)?;
    let mut parity_reliability = vec![None; chain.rows.len()];
    for slice in &data.slices {
        for pair in &slice.pairs {
            parity_reliability[pair.call] = Some(pair.reliability);
        }
    }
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
    let joint::Estimates {
        mut prepaid,
        spot,
        discounts,
        dividend_steps,
    } = estimates;
    let mut forwards: Vec<_> = prepaid.iter().zip(&discounts).map(|(a, d)| a / d).collect();
    let rates: Vec<_> = discounts
        .iter()
        .zip(&times)
        .map(|(&d, &t)| -d.max(1e-12).ln() / t.max(1e-8))
        .collect();

    // For futures there is no common spot. Starting at F₀ with q = r
    // keeps the tree's expected futures price constant.
    let (initial, yields, continuous_yields) = if spec.is_futures() {
        // Preserve the first fitted prepaid value: D * (A / D) can shift A by one ULP.
        for group in chain.calendar.groups() {
            let first = group.first_expiry();
            let (f, sync) = match data.slices[first].reference {
                ForwardReference::SpotFallback(price) => (price, group.expiries()),
                _ => (forwards[first], group.tail_expiries()),
            };
            for &j in sync {
                forwards[j] = f;
                prepaid[j] = discounts[j] * f;
            }
        }
        (forwards[0], rates.clone(), rates.clone())
    } else {
        let (total, continuous) = implied_yields(&times, &prepaid, &dividend_steps, spot);
        (spot, total, continuous)
    };
    let dividends =
        (!spec.is_futures()).then(|| DividendSchedule::new(&times, &discounts, dividend_steps));
    Ok(CarryCurve {
        deliveries: chain.expiries.iter().map(|e| e.delivery.clone()).collect(),
        calendar: chain.calendar.clone(),
        expiries,
        times,
        d: discounts,
        a: prepaid,
        f: forwards,
        r: rates,
        q: yields,
        s0: initial,
        parity_conflict_ticks: conflicts,
        parity_reliability,
        dividends,
        q_cont: continuous_yields,
        spec,
        spot: (!spec.is_futures()).then_some(spot),
        sources,
    })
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
        let yield_rate = |a: f64| -(a / spot).max(1e-12).ln() / time.max(1e-8);
        total.push(yield_rate(prepaid[j]));
        continuous.push(yield_rate(prepaid[j] + cumulative));
    }
    (total, continuous)
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::DividendSchedule;
    use super::TreeSchedule;

    impl<'a> TreeSchedule<'a> {
        pub(crate) fn zero_yield_for_test(
            times: &'a [f64],
            log_discounts: Vec<f64>,
            spot: f64,
        ) -> Self {
            Self {
                times,
                log_discounts,
                log_prepaid: vec![spot.ln(); times.len()],
            }
        }
    }

    #[test]
    fn dividend_windows_skip_gaps_and_reuse_cash_amounts_across_expiries() {
        let schedule = DividendSchedule::new(
            &[0.25, 0.50, 0.75, 1.0],
            &[0.98, 0.96, 0.94, 0.92],
            vec![0.99, 0.0, 1.90, 0.0],
        );
        let [first, second] = schedule.events() else {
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
}
