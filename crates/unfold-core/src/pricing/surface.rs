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

//! Turn fitted curves into a queryable surface. Prices and densities use the
//! spline directly. Anchors, the American tree and smoothed IV each need a
//! different continuation where observed time value vanishes.

use std::iter;
use std::sync::OnceLock;

use exn::bail;

use crate::ir::carry::CarryCurve;
use crate::ir::carry::CarrySource;
use crate::ir::chain::DeliveryGroup;
use crate::ir::chain::DeliveryGroupId;
use crate::ir::chain::PreparedExpiry;
use crate::ir::contract::ContractSpec;
use crate::ir::contract::QuoteSelection;
use crate::ir::contract::ResolvedQuoteSelection;
use crate::ir::prices::NormalizedCall;
use crate::ir::spline::CallSpline;
use crate::ir::spline::ExpirySpline;
use crate::ir::spline::SplineSolution;
use crate::pricing::black::implied_s_from_normalized_call;
use crate::pricing::black::usable_iv;
use crate::support::error::Result;
use crate::support::error::UnfoldError;
use crate::support::numerics::Pchip;
use crate::support::numerics::interp_clamped;
use crate::support::numerics::log_ratio;
use crate::support::numerics::median;
use crate::support::numerics::monotone_lerp;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Tails {
    pub(crate) below: f64,
    pub(crate) above: f64,
}

impl Tails {
    pub(crate) const NAN: Self = Self {
        below: f64::NAN,
        above: f64::NAN,
    };

    // For small differences, integrate directly to avoid cancellation.
    pub(crate) fn interval(self, right: Self) -> Option<f64> {
        let mass = if self.below > right.above {
            self.above - right.above
        } else {
            right.below - self.below
        };
        (mass >= 1e-6).then_some(mass)
    }
}

/// Integrate from both wings once per expiry. Normalizing the accumulated
/// mass keeps the CDF continuous across knots despite solver residuals.
#[derive(Clone, Debug)]
pub(crate) struct Cumulative {
    pub(crate) nodes: Vec<Tails>,
    pub(crate) total: f64,
    pub(crate) valid: bool,
}

/// Fitted option prices and risk-neutral distributions across maturities.
///
/// Use [`Self::expiries`] to visit each maturity, [`Self::expiry_by_label`] to
/// find a named one, or [`Self::carry`] for the full forward curve.
/// Query other maturities with [`Self::interpolate_expiry`]. Save the fit
/// with [`Self::to_snapshot`] and restore it with [`Self::from_snapshot`].
///
/// Each expiry has its own cubic call spline. At each boundary the analytic
/// tail matches the price, slope and density. Within a delivery, later splines
/// cover at least the earlier normalized strike range and their tails decay
/// at the same rate or more slowly.
#[derive(Debug, Clone)]
pub struct Surface {
    pub(crate) refine_exercise: bool,
    carry: CarryCurve,
    spec: ContractSpec,
    quote_selection: Vec<ResolvedQuoteSelection>,
    pub(crate) default_min_tree_steps: usize,
    slices: Vec<ExpirySpline>,
    solver_tol: f64,
    pub(crate) cumulative: Vec<OnceLock<Cumulative>>,
    /// Interpolate each delivery on its own ATM variance clock.
    anchor_clocks: Vec<OnceLock<Option<Pchip>>>,
    pub(crate) tail_deltas: Vec<OnceLock<(f64, f64)>>,
    tree_clocks: Vec<OnceLock<TreeClock>>,
}

/// Calendar time and cumulative ATM variance from the valuation date.
#[derive(Debug, Clone, Default)]
pub(crate) struct TreeClock {
    pub(crate) times: Vec<f64>,
    pub(crate) variances: Vec<f64>,
}

impl TreeClock {
    /// Bound the spot variance rate relative to the median annualized variance.
    pub(crate) fn bound_spot_rates(&mut self) {
        let mut rates: Vec<_> = self.variances[1..]
            .iter()
            .zip(&self.times[1..])
            .map(|(&v, &t)| v / t.max(1e-8))
            .collect();
        let reference = median(&mut rates).max(1e-4);
        for (i, times) in self.times.windows(2).enumerate() {
            let dt = (times[1] - times[0]).max(1e-9);
            let start = self.variances[i];
            let increment = self.variances[i + 1] - start;
            self.variances[i + 1] =
                start + increment.clamp(0.25 * reference * dt, 3.5 * reference * dt);
        }
    }
}

impl Surface {
    pub(crate) fn new(
        spline: SplineSolution,
        carry: CarryCurve,
        spec: ContractSpec,
        quote_selection: Vec<ResolvedQuoteSelection>,
        default_min_tree_steps: usize,
        solver_tol: f64,
    ) -> Self {
        let SplineSolution { slices } = spline;
        let n = carry.maturities().len();
        let n_groups = carry.calendar.groups().len();
        debug_assert_eq!(slices.len(), n);
        debug_assert_eq!(quote_selection.len(), n);
        Self {
            refine_exercise: false,
            anchor_clocks: vec![OnceLock::new(); n_groups],
            tree_clocks: if spec.is_american() {
                vec![OnceLock::new(); n_groups]
            } else {
                Vec::new()
            },
            carry,
            spec,
            quote_selection,
            default_min_tree_steps,
            slices,
            solver_tol,
            cumulative: vec![OnceLock::new(); n],
            tail_deltas: vec![OnceLock::new(); n],
        }
    }

    /// Number of distinct fitted maturities.
    pub fn n_expiries(&self) -> usize {
        self.slices.len()
    }

    /// Times to expiry in years, in the same order as [`Self::expiries`].
    /// Returns the same slice as [`CarryCurve::maturities`].
    pub fn maturities(&self) -> &[f64] {
        self.carry.maturities()
    }

    /// Forward prices, rates and dividends in the same expiry order as [`Self::maturities`].
    pub fn carry(&self) -> &CarryCurve {
        &self.carry
    }

    /// Contract conventions used to fit and reprice the chain.
    pub fn spec(&self) -> ContractSpec {
        self.spec
    }

    /// Resolved rule for reporting strike ranges and scoring quotes. Returns
    /// [`QuoteSelection::ContractDefault`] when the rule varies by delivery.
    /// The default American joint fit considers all listed quotes even
    /// when only OTM quotes are scored.
    pub fn quote_selection(&self) -> QuoteSelection {
        let first = self.quote_selection[0];
        if self.quote_selection.iter().any(|&rule| rule != first) {
            return QuoteSelection::ContractDefault;
        }
        match first {
            ResolvedQuoteSelection::All => QuoteSelection::All,
            ResolvedQuoteSelection::OtmOnly => QuoteSelection::OtmOnly,
        }
    }

    pub(crate) fn resolved_quote_selection(&self) -> &[ResolvedQuoteSelection] {
        &self.quote_selection
    }

    pub(crate) fn matching_expiry_index(&self, expiry: &PreparedExpiry<'_>) -> Option<usize> {
        (0..self.n_expiries()).find(|&j| {
            expiry.matches_maturity(self.maturities()[j])
                && self
                    .carry
                    .calendar
                    .group_of(j)
                    .key()
                    .matches_contract(self.spec, expiry)
        })
    }

    pub(crate) fn into_solution(self) -> SplineSolution {
        SplineSolution {
            slices: self.slices,
        }
    }

    pub(crate) fn set_listed_ranges(&mut self, ranges: Vec<Option<(f64, f64)>>) {
        debug_assert_eq!(self.slices.len(), ranges.len());
        for (slice, range) in self.slices.iter_mut().zip(ranges) {
            slice.quoted_strike_range = range;
        }
    }

    pub(crate) fn quoted_strike_range(&self, j: usize) -> Option<(f64, f64)> {
        self.slices[j].quoted_strike_range
    }

    pub(crate) fn curve(&self, j: usize) -> &CallSpline {
        &self.slices[j].curve
    }

    /// Resolve normalized prices before premium scaling or tail integration.
    /// The shape audit rejects any minimum still negative after this step.
    pub(crate) fn resolve_zero(&self, value: f64) -> f64 {
        if (-self.solver_tol..0.0).contains(&value) {
            0.0
        } else {
            value
        }
    }

    pub(crate) fn slice_width(&self, j: usize) -> f64 {
        self.slices[j].width
    }

    pub(crate) fn reference_iv(&self, j: usize) -> f64 {
        self.slices[j].width / self.maturities()[j].sqrt()
    }

    /// The normalized smile and clock depend only on the curves and maturities.
    pub(crate) fn with_carry(self, carry: CarryCurve) -> Self {
        debug_assert_eq!(self.maturities(), carry.maturities());
        Self { carry, ..self }
    }

    pub(crate) fn slices(&self) -> &[ExpirySpline] {
        &self.slices
    }

    pub(crate) fn solver_tol(&self) -> f64 {
        self.solver_tol
    }

    #[inline]
    pub(crate) fn iv_at_ratio(&self, j: usize, x: f64) -> Option<f64> {
        usable_iv(x, self.curve(j).normalized_call(x), self.maturities()[j])
    }

    /// Use fitted IV for the exercise tree, falling back to the reference IV
    /// where the spline price has no usable Black inverse.
    #[inline]
    pub(crate) fn exercise_iv(&self, j: usize, strike: f64) -> f64 {
        self.exercise_iv_status(j, strike).0
    }

    /// Only an inverted IV responds to changes in the fitted call.
    pub(crate) fn exercise_iv_status(&self, j: usize, strike: f64) -> (f64, bool) {
        match self.iv_at_ratio(j, strike / self.carry().f[j]) {
            Some(iv) => (iv, true),
            None => (self.reference_iv(j), false),
        }
    }
    /// The anchor interpolates in increasing ATM variance. If inversion
    /// fails, use the reference width. This never enters strict IV queries.
    pub(crate) fn increasing_atm_variances(
        &self,
        indices: impl Iterator<Item = usize>,
    ) -> Vec<f64> {
        self.increasing_variances(indices, None, None).collect()
    }

    fn increasing_variances(
        &self,
        indices: impl Iterator<Item = usize>,
        shift: Option<(usize, NormalizedCall)>,
        origin: Option<f64>,
    ) -> impl Iterator<Item = f64> {
        indices.scan(origin, move |previous, j| {
            let call = match shift {
                Some((i, shifted)) if j == i => shifted,
                _ => self.curve(j).normalized_call(1.0),
            };
            let s = implied_s_from_normalized_call(1.0, call);
            let value = if s.is_finite() {
                s * s
            } else {
                self.slice_width(j).powi(2)
            };
            *previous = Some(match *previous {
                Some(last) if value <= last => last + 1e-9,
                _ => value,
            });
            *previous
        })
    }

    fn tree_clock(
        &self,
        group: &DeliveryGroup,
        shift: Option<(usize, NormalizedCall)>,
    ) -> TreeClock {
        if self.spec().is_futures() && !self.carry().shares_futures_tree(group) {
            return TreeClock::default();
        }
        let indices = group.expiries();
        let times = iter::once(0.0)
            .chain(indices.iter().map(|&j| self.maturities()[j]))
            .collect::<Vec<_>>();
        // Shared futures include the fixed origin in the monotonicity pass.
        let origin = self.spec().is_futures().then_some(0.);
        let mut variances = Vec::with_capacity(times.len());
        variances.push(0.);
        variances.extend(self.increasing_variances(indices.iter().copied(), shift, origin));
        let mut clock = TreeClock { times, variances };
        if !self.spec().is_futures() {
            clock.bound_spot_rates();
        }
        clock
    }

    pub(crate) fn tree_clock_for(&self, id: DeliveryGroupId) -> &TreeClock {
        let group = self.carry().calendar.group(id);
        self.tree_clocks[id.index()].get_or_init(|| self.tree_clock(group, None))
    }

    pub(crate) fn shift_clock(mut self, j: usize, call: NormalizedCall) -> Self {
        let group = self.carry().calendar.group_of(j);
        let index = group.id().index();
        let clock = self.tree_clock(group, Some((j, call)));
        self.tree_clocks[index] = OnceLock::from(clock);
        self
    }

    pub(crate) fn variance_weight(&self, id: DeliveryGroupId, lo: usize, hi: usize, t: f64) -> f64 {
        let group = self.carry().calendar.group(id).expiries();
        debug_assert!(lo < hi && hi < group.len());
        let Some(clock) = self.anchor_clocks[id.index()].get_or_init(|| {
            let variances = self.increasing_atm_variances(group.iter().copied());
            self.variance_clock(group, &variances)
        }) else {
            // Extreme spacings can overflow the cubic slopes.
            let t0 = self.maturities()[group[lo]];
            let t1 = self.maturities()[group[hi]];
            return ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
        };
        let start = clock.values()[lo];
        let span = clock.values()[hi] - start;
        ((clock.eval(t) - start) / span).clamp(0.0, 1.0)
    }

    pub(crate) fn shares_tree_clock(&self, j: usize) -> bool {
        let group = self.carry().calendar.group_of(j);
        // A shared clock has at least two expiries in addition to the origin.
        self.tree_clock_for(group.id()).times.len() > 2
    }

    pub(crate) fn delivery_tree_times(&self, group: DeliveryGroupId) -> &[f64] {
        debug_assert!(self.spec().is_american());
        &self.tree_clock_for(group).times
    }

    /// The first expiry has uniform variance steps even on a shared delivery.
    pub(crate) fn atm_var_schedule(&self, j: usize) -> Option<(&[f64], &[f64])> {
        if self.tree_clocks.is_empty() {
            return None;
        }
        let group = self.carry().calendar.group_of(j);
        let clock = self.tree_clock_for(group.id());
        if clock.times.is_empty() || j == group.first_expiry() {
            return None;
        }
        let local = group.expiries().partition_point(|&i| i < j);
        Some((&clock.times[..local + 2], &clock.variances[..local + 2]))
    }
    pub(crate) fn variance_clock(&self, indices: &[usize], variances: &[f64]) -> Option<Pchip> {
        debug_assert_eq!(indices.len(), variances.len());
        let times = indices.iter().map(|&j| self.maturities()[j]);
        Pchip::try_new(times.zip(variances.iter().copied()))
    }
}

impl CarryCurve {
    pub(crate) fn shares_futures_tree(&self, group: &DeliveryGroup) -> bool {
        self.spec.is_american()
            && self.spec.is_futures()
            && !self.spec.is_futures_style_margin()
            && group.expiries().len() > 1
    }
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

#[cfg(test)]
impl Surface {
    /// Use a real carry curve and delivery calendar with controlled spline
    /// coefficients, including violations the constrained fit would exclude.
    pub(crate) fn from_test_curves(
        chain: &crate::OptionChain,
        curves: Vec<CallSpline>,
        solver_tol: f64,
    ) -> Self {
        use crate::parity::estimate_carry;

        let input = chain.prepare().unwrap();
        let carry = estimate_carry(&input, &Default::default()).unwrap();
        let slices = curves
            .into_iter()
            .map(|curve| ExpirySpline {
                curve,
                width: 0.2,
                quoted_strike_range: None,
            })
            .collect();
        Self::new(
            SplineSolution { slices },
            carry,
            chain.spec,
            vec![ResolvedQuoteSelection::All; input.expiries.len()],
            75,
            solver_tol,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::testing::load_fixture;

    #[test]
    fn overflowing_variance_slopes_use_clamped_calendar_time() {
        let mut chain = load_fixture("syn_american_discrete_div");
        chain.expiries.truncate(2);
        let curves = [0.01, 0.05]
            .map(|c| CallSpline::from_controls(&[0.5, 0.8, 1., 1.2, 1.5], vec![c; 7], 0., 3., 5.));
        let mut surface = Surface::from_test_curves(&chain, curves.into(), 1e-9);
        // Force an overflowing secant without changing the fitted variances.
        let step = f64::from_bits(1);
        surface.carry.times = vec![step, 5. * step];
        let id = surface.carry().calendar.group_of(0).id();
        let weight = |t| surface.variance_weight(id, 0, 1, t);
        assert_eq!(weight(2. * step), 0.25);
        assert_eq!(weight(0.), 0.);
        assert_eq!(weight(6. * step), 1.);
    }
}
