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

use crate::chain::ContractSpec;
use crate::chain::DeliveryCalendar;
use crate::chain::PreparedChain;
use crate::error::Result;
use crate::error::UnfoldError;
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
pub(crate) struct DividendSchedule {
    pv_steps: Vec<f64>,
    cumulative: Vec<f64>,
    published: Vec<f64>,
    events: Vec<ImpliedDividend>,
}

impl DividendSchedule {
    fn new(times: &[f64], discounts: &[f64], mut pv_steps: Vec<f64>, spot: f64) -> Self {
        // Preserve solver coordinates for damping. Apply the reporting
        // threshold only to the schedule used for pricing and yields.
        let cumulative = |steps: &[f64]| {
            steps
                .iter()
                .scan(0., |sum, &v| {
                    *sum += v;
                    Some(*sum)
                })
                .collect::<Vec<_>>()
        };
        let raw = cumulative(&pv_steps);
        for step in &mut pv_steps {
            if *step < 5e-4 * spot {
                *step = 0.;
            }
        }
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
        Self {
            cumulative: raw,
            published: cumulative(&pv_steps),
            pv_steps,
            events,
        }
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
    pub(crate) dividends: Option<DividendSchedule>,
    q_cont: Vec<f64>,
    sources: Vec<CarrySource>,
}

impl CarryCurve {
    // Only the spot and prepaid prices participate in the coupled smile step.
    // Keep the refit's constrained discounts and raw dividend increments.
    pub(crate) fn with_spot_prices(
        &self,
        chain: &PreparedChain<'_>,
        spot: f64,
        prepaid: &[f64],
        cfg: &CarryConfig,
    ) -> Option<Self> {
        let schedule = self.dividends.as_ref()?;
        let mut previous = 0.;
        let mut steps = Vec::with_capacity(self.times.len());
        for (j, &t) in self.times.iter().enumerate() {
            let pv = schedule.cumulative[j];
            if !(spot > 0. && prepaid[j] > 0.)
                || pv > joint::dividend_cap(t) * spot
                || (!cfg.allow_negative_rates && prepaid[j] > joint::prepaid_cap(t) * spot)
            {
                return None;
            }
            steps.push(pv - previous);
            previous = pv;
        }
        let forwards = prepaid.iter().zip(&self.d).map(|(a, d)| a / d).collect();
        let estimates = joint::Estimates {
            spot,
            prepaid: prepaid.to_vec(),
            discounts: self.d.clone(),
            dividend_steps: steps,
        };
        Some(linear_curve(
            chain,
            self.times.clone(),
            self.expiries.clone(),
            estimates,
            forwards,
            self.sources.clone(),
        ))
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

    /// Include t = 0 and add back the inferred dividend steps before log
    /// interpolation. The tree will escrow its own pre-expiry cash flows.
    pub(crate) fn tree_schedule<'a>(&self, times: &'a [f64]) -> TreeSchedule<'a> {
        debug_assert_eq!(&times[1..], self.maturities());
        let mut log_discounts = Vec::with_capacity(times.len());
        let mut log_prepaid = Vec::with_capacity(times.len());
        log_discounts.push(0.0);
        log_prepaid.push(self.s0.max(1e-12).ln());
        for j in 0..self.times.len() {
            let cumulative_pv = self
                .dividends
                .as_ref()
                .map_or(0., |schedule| schedule.published[j]);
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
    pub carry: &'a CarryCurve,
}

/// Fit the carry curve for one pass. The initial pass uses raw quoted
/// premiums. Later passes strip the most recent American exercise premium.
pub(crate) fn estimate_carry(
    chain: &PreparedChain<'_>,
    adjustment: Option<ExerciseAdjustment<'_>>,
    cfg: &CarryConfig,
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

    let premiums = adjustment.map_or(ExercisePremiums::Unstripped, |a| {
        ExercisePremiums::Adjusted {
            premiums: a.premiums,
            carry: a.carry,
        }
    });
    let dividends = adjustment.and_then(|a| a.carry.dividends.as_ref());
    let data = parity::collect(chain, premiums, cfg)?;
    let estimates = joint::fit(&data, &times, chain, cfg, dividends)?;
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
    let mut estimates = estimates;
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
    Ok(linear_curve(
        chain, times, expiries, estimates, forwards, sources,
    ))
}

fn linear_curve(
    chain: &PreparedChain<'_>,
    times: Vec<f64>,
    expiries: Vec<Option<String>>,
    estimates: joint::Estimates,
    forwards: Vec<f64>,
    sources: Vec<CarrySource>,
) -> CarryCurve {
    let spec = chain.spec;
    let joint::Estimates {
        prepaid,
        spot,
        discounts,
        dividend_steps,
    } = estimates;
    let dividends = (!spec.is_futures())
        .then(|| DividendSchedule::new(&times, &discounts, dividend_steps, spot));
    let rates: Vec<_> = discounts
        .iter()
        .zip(&times)
        .map(|(&d, &t)| -d.max(1e-12).ln() / t.max(1e-8))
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
        deliveries: chain
            .expiries
            .iter()
            .map(|e| e.delivery.map(str::to_owned))
            .collect(),
        calendar: chain.calendar.clone(),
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

/// Use a common secant fraction so curve constraints survive interpolation.
#[derive(Default)]
pub(crate) struct CarryStep {
    previous: Vec<f64>,
    fraction: f64,
}

impl CarryCurve {
    pub(crate) fn cumulative_pv(&self, j: usize) -> f64 {
        self.dividends.as_ref().map_or(0., |d| d.cumulative[j])
    }
}

impl CarryStep {
    pub fn advance(
        &mut self,
        chain: &PreparedChain<'_>,
        old: &CarryCurve,
        trial: CarryCurve,
    ) -> Result<CarryCurve> {
        let mut delta = Vec::new();
        // Strike units stay fixed across passes. Spot has one group,
        // while each futures delivery can use a different price unit.
        for group in chain.calendar.groups() {
            let unit = group
                .slice(&chain.expiries)
                .iter()
                .flat_map(|(_, expiry)| &chain.rows[expiry.rows.clone()])
                .map(|row| row.strike)
                .fold(0., f64::max);
            if chain.spec.is_futures() {
                let j = group.first_expiry();
                delta.push((trial.f[j] - old.f[j]) / unit);
            } else {
                delta.push((trial.s0 - old.s0) / unit);
                for &j in group.expiries() {
                    delta.push((trial.a[j] - old.a[j]) / unit);
                    delta.push((trial.cumulative_pv(j) - old.cumulative_pv(j)) / unit);
                }
            }
        }
        delta.extend(trial.d.iter().zip(&old.d).map(|(new, old)| new - old));
        let fraction = secant_fraction(&self.previous, &delta, self.fraction)?;
        self.previous = delta;
        self.fraction = fraction;
        if fraction == 1. {
            return Ok(trial);
        }
        let blend = |a: f64, b: f64| a + fraction * (b - a);
        let n = trial.times.len();
        let discounts = (0..n)
            .map(|j| blend(old.d[j], trial.d[j]))
            .collect::<Vec<_>>();
        let (forwards, prepaid) = if chain.spec.is_futures() {
            let f = (0..n)
                .map(|j| blend(old.f[j], trial.f[j]))
                .collect::<Vec<_>>();
            let a = (0..n).map(|j| f[j] * discounts[j]).collect();
            (f, a)
        } else {
            let a = (0..n)
                .map(|j| blend(old.a[j], trial.a[j]))
                .collect::<Vec<_>>();
            let f = (0..n).map(|j| a[j] / discounts[j]).collect();
            (f, a)
        };
        let dividend_steps = (0..n)
            .scan(0., |previous, j| {
                let value = blend(old.cumulative_pv(j), trial.cumulative_pv(j));
                let step = value - *previous;
                *previous = value;
                Some(step)
            })
            .collect();
        let estimates = joint::Estimates {
            spot: blend(old.s0, trial.s0),
            prepaid,
            discounts,
            dividend_steps,
        };
        Ok(linear_curve(
            chain,
            trial.times,
            trial.expiries,
            estimates,
            forwards,
            trial.sources,
        ))
    }
}

// Both increments need the same scale to preserve their relative lengths.
fn secant_fraction(previous: &[f64], next: &[f64], accepted: f64) -> Result<f64> {
    if !next.iter().all(|v| v.is_finite()) {
        exn::bail!(UnfoldError::solver_failure("nonfinite carry increment"));
    }
    let scale = previous
        .iter()
        .chain(next)
        .map(|x| x.abs())
        .fold(0., f64::max);
    if scale == 0. {
        return Ok(1.);
    }
    let (mut dot, mut old_norm, mut new_norm) = (0., 0., 0.);
    for (x, y) in previous.iter().zip(next) {
        let (x, y) = (x / scale, y / scale);
        dot += x * y;
        old_norm += x * x;
        new_norm += y * y;
    }
    if dot >= 0. {
        return Ok(1.);
    }
    let ratio = (old_norm - dot) / (old_norm + new_norm - 2. * dot);
    if !(ratio > 0. && ratio <= 1.) {
        exn::bail!(UnfoldError::solver_failure("invalid carry secant ratio"));
    }
    // A reversal spans the last accepted displacement, including its damping.
    let fraction = accepted * ratio;
    if !(fraction > 0. && fraction <= 1.) {
        exn::bail!(UnfoldError::solver_failure("invalid carry secant fraction"));
    }
    Ok(fraction)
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
    use crate::ContractSpec;
    use crate::ExerciseStyle::American;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::PremiumStyle::Upfront;
    use crate::Quote;
    use crate::prices::ExercisePremium;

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
    fn carry_reversal_is_independent_of_other_delivery_units() -> crate::Result<()> {
        let run = |unit: f64| -> crate::Result<[f64; 2]> {
            let book = |t, scale: f64| {
                let mut quotes = Vec::new();
                for (k, call, put) in [(95., 8.9, 4.), (105., 4., 8.9)] {
                    for mut quote in [
                        Quote::call(k * scale, (call - 0.01) * scale, (call + 0.01) * scale),
                        Quote::put(k * scale, (put - 0.01) * scale, (put + 0.01) * scale),
                    ] {
                        quote.tick = Some(0.01 * scale);
                        quotes.push(quote);
                    }
                }
                let mut expiry = ExpiryQuotes::new(t, quotes);
                expiry.delivery = Some(format!("{t}"));
                expiry
            };
            let spec = ContractSpec::linear_futures(American, Upfront);
            let input = OptionChain::new(spec, 0.01, vec![book(0.25, 1.), book(0.5, unit)]);
            let chain = input.prepare()?;
            let cfg = super::CarryConfig::default();
            let mut step = super::CarryStep::default();
            let seed = super::estimate_carry(&chain, None, &cfg)?;
            let refit = |carry, a, b| {
                let premiums = [0., a, 0., a, 0., b * unit, 0., b * unit].map(ExercisePremium::new);
                let adjustment = super::ExerciseAdjustment {
                    premiums: &premiums,
                    carry,
                };
                super::estimate_carry(&chain, Some(adjustment), &cfg)
            };
            // The first delivery reverses as its put premiums fall. The other keeps rising.
            let first = step.advance(&chain, &seed, refit(&seed, 0.4, 0.1)?)?;
            let trial = refit(&first, 0.1, 0.2)?;
            let lower = trial.forwards()[0];
            let next = step.advance(&chain, &first, trial)?;
            let a = next.forwards()[0];
            assert!(lower < a && a < first.forwards()[0]);
            Ok([a, next.forwards()[1] / unit])
        };
        for (a, b) in run(1.)?.into_iter().zip(run(10_000.)?) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-6);
        }
        Ok(())
    }

    #[test]
    fn carry_reversal_preserves_relative_step_lengths_at_extreme_scales() -> crate::Result<()> {
        assert_eq!(super::secant_fraction(&[1.], &[-1e-18], 1.)?, 1.);
        assert_eq!(super::secant_fraction(&[1.], &[-1e-18], 0.5)?, 0.5);
        assert_eq!(super::secant_fraction(&[1.], &[0.5], 0.5)?, 1.);
        for scale in [1e-200, 1., 1e200] {
            assert_abs_diff_eq!(
                super::secant_fraction(&[scale, 2. * scale], &[-2. * scale, -4. * scale], 1.)?,
                1. / 3.,
                epsilon = 1e-15
            );
        }
        Ok(())
    }

    #[test]
    fn dividend_verification_tracks_both_sides_of_publication() {
        let schedule = |pv| DividendSchedule::new(&[0.25, 0.5], &[0.99, 0.98], vec![pv, 1.], 100.);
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
    fn dividend_windows_skip_gaps_and_reuse_cash_amounts_across_expiries() {
        let schedule = DividendSchedule::new(
            &[0.25, 0.50, 0.75, 1.0],
            &[0.98, 0.96, 0.94, 0.92],
            vec![0.99, 0.0, 1.90, 0.0],
            100.,
        );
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
}
