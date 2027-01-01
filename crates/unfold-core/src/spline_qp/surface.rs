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

//! Turn fitted curves into a queryable surface. Prices and densities use the
//! spline directly. Anchors, the American tree and smoothed IV each need a
//! different continuation where observed time value vanishes.

pub(crate) mod snapshot;

use std::iter;
use std::sync::OnceLock;

use crate::black::implied_s_from_normalized_call;
use crate::black::implied_vol_from_normalized_call;
use crate::carry::curve::CarryCurve;
use crate::chain::ContractSpec;
use crate::chain::DeliveryGroup;
use crate::chain::DeliveryGroupId;
use crate::chain::OptionKind;
use crate::chain::PreparedChain;
use crate::chain::QuoteSelection;
use crate::chain::ResolvedQuoteSelection;
use crate::expiry::Cumulative;
use crate::prices::NormalizedCall;
use crate::spline_qp::CallSpline;
use crate::spline_qp::ExpirySpline;
use crate::spline_qp::SplineSolution;
use crate::spline_qp::quotes::listed_ranges;
use crate::support::numerics::Pchip;
use crate::support::numerics::median;
use crate::support::numerics::smoothstep;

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
    tail_delta_l: Vec<f64>,
    tail_delta_r: Vec<f64>,
    tree_clocks: Vec<TreeClock>,
}

/// Calendar time and cumulative ATM variance from the valuation date.
#[derive(Debug, Clone, Default)]
struct TreeClock {
    times: Vec<f64>,
    variances: Vec<f64>,
}

impl TreeClock {
    /// Bound the spot variance rate relative to the median annualized variance.
    fn bound_spot_rates(&mut self) {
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

/// A fixed pair of previous slices and their ATM variance interpolation weight.
#[derive(Clone, Copy)]
pub(super) struct AnchorTarget<'a> {
    surface: &'a Surface,
    lo: usize,
    hi: usize,
    alpha: f64,
}

impl<'a> AnchorTarget<'a> {
    pub(super) fn resolve(
        previous: Option<&'a Surface>,
        chain: &PreparedChain<'_>,
    ) -> Vec<Option<Self>> {
        let mut targets = vec![None; chain.expiries.len()];
        let Some(surface) = previous else {
            return targets;
        };
        let previous_calendar = &surface.carry.calendar;
        for group in chain.calendar.groups() {
            let first = &chain.expiries[group.first_expiry()];
            let Some(id) = previous_calendar.matching_group(surface.spec, first) else {
                continue;
            };
            for &j in group.expiries() {
                targets[j] = Some(surface.group_anchor(id, chain.expiries[j].maturity));
            }
        }
        targets
    }

    pub(super) fn call(self, x: f64) -> f64 {
        let left = self.surface.curve(self.lo).call(x);
        if self.lo == self.hi {
            return left;
        }
        (1.0 - self.alpha) * left + self.alpha * self.surface.curve(self.hi).call(x)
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
        debug_assert_eq!(slices.len(), n);
        debug_assert_eq!(quote_selection.len(), n);
        let mut surface = Self {
            refine_exercise: false,
            anchor_clocks: vec![OnceLock::new(); carry.calendar.groups().len()],
            carry,
            spec,
            quote_selection,
            default_min_tree_steps,
            slices,
            solver_tol,
            cumulative: vec![OnceLock::new(); n],
            tail_delta_l: vec![0.0; n],
            tail_delta_r: vec![0.0; n],
            tree_clocks: Vec::new(),
        };

        if spec.is_american() {
            surface.tree_clocks = surface
                .carry
                .calendar
                .groups()
                .iter()
                .map(|group| surface.tree_clock(group, None))
                .collect();
        }
        surface.match_tail_volatility();
        surface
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

    pub(super) fn into_solution(self) -> SplineSolution {
        SplineSolution {
            slices: self.slices,
        }
    }

    pub(super) fn set_listed_ranges(&mut self, listed: &PreparedChain<'_>) {
        let ranges = listed_ranges(&self.carry, listed, &self.quote_selection);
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

    fn reference_iv(&self, j: usize) -> f64 {
        self.slices[j].width / self.maturities()[j].sqrt()
    }

    /// The anchor interpolates in increasing ATM variance. If inversion
    /// fails, use the reference width. This never enters strict IV queries.
    fn increasing_atm_variances(&self, indices: impl Iterator<Item = usize>) -> Vec<f64> {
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
                self.slices[j].width.powi(2)
            };
            *previous = Some(match *previous {
                Some(last) if value <= last => last + 1e-9,
                _ => value,
            });
            *previous
        })
    }

    /// The normalized smile and clock depend only on the curves and maturities.
    pub(crate) fn with_carry(self, carry: CarryCurve) -> Self {
        debug_assert_eq!(self.maturities(), carry.maturities());
        Self { carry, ..self }
    }

    pub(super) fn shift_clock(mut self, j: usize, call: NormalizedCall) -> Self {
        let group = self.carry.calendar.group_of(j);
        self.tree_clocks[group.id().index()] = self.tree_clock(group, Some((j, call)));
        self
    }

    fn tree_clock(
        &self,
        group: &DeliveryGroup,
        shift: Option<(usize, NormalizedCall)>,
    ) -> TreeClock {
        if self.spec.is_futures() && !self.carry.shares_futures_tree(group) {
            return TreeClock::default();
        }
        let indices = group.expiries();
        let times = iter::once(0.0)
            .chain(indices.iter().map(|&j| self.maturities()[j]))
            .collect::<Vec<_>>();
        // Shared futures include the fixed origin in the monotonicity pass.
        let origin = self.spec.is_futures().then_some(0.);
        let mut variances = Vec::with_capacity(times.len());
        variances.push(0.);
        variances.extend(self.increasing_variances(indices.iter().copied(), shift, origin));
        let mut clock = TreeClock { times, variances };
        if !self.spec.is_futures() {
            clock.bound_spot_rates();
        }
        clock
    }

    fn match_tail_volatility(&mut self) {
        for j in 0..self.n_expiries() {
            let curve = self.curve(j);
            let peak = curve
                .breaks()
                .iter()
                .map(|&x| curve.density(x))
                .fold(0.0_f64, f64::max);
            let density_floor = 1e-5 * peak;
            self.tail_delta_l[j] = self.tail_offset(j, OptionKind::Put, density_floor);
            self.tail_delta_r[j] = self.tail_offset(j, OptionKind::Call, density_floor);
        }
    }

    /// Match the reference IV to the spline at the outermost reliable time value.
    /// A put measures time value on the left wing, a call on the right.
    fn tail_offset(&self, j: usize, wing: OptionKind, density_floor: f64) -> f64 {
        const TARGET: f64 = 5e-5;
        let curve = self.curve(j);
        let grid = curve.breaks();
        let time_value = |x: f64, call: f64| match wing {
            OptionKind::Put => call - (1.0 - x),
            OptionKind::Call => call,
        };
        let reliable = |&i: &usize| {
            let x = grid[i];
            let on_wing = match wing {
                OptionKind::Put => x <= 1.0,
                OptionKind::Call => x >= 1.0,
            };
            on_wing && time_value(x, curve.call(x)) >= TARGET && curve.density(x) >= density_floor
        };
        let mut knots = 0..grid.len();
        let inner = match wing {
            OptionKind::Put => knots.find(reliable),
            OptionKind::Call => knots.rfind(reliable),
        };
        let Some(i) = inner else {
            return 0.0;
        };
        let outer = match wing {
            OptionKind::Put => i.checked_sub(1),
            OptionKind::Call => (i + 1 < grid.len()).then_some(i + 1),
        };

        let mut x = grid[i];
        if let Some(next) = outer.filter(|&k| time_value(grid[k], curve.call(grid[k])) < TARGET) {
            // Inside and outside refer to distance from the forward, so this
            // bisection works in either direction.
            let mut inside = x;
            let mut outside = grid[next];
            for _ in 0..8 {
                let mid = 0.5 * (inside + outside);
                if time_value(mid, curve.call(mid)) >= TARGET {
                    inside = mid;
                } else {
                    outside = mid;
                }
            }
            x = 0.5 * (inside + outside);
        }
        let call = curve.normalized_call(x);
        let iv = implied_vol_from_normalized_call(x, call, self.maturities()[j]);
        let reference = self.reference_iv(j);
        if iv.is_finite() && reference.is_finite() {
            (iv - reference).clamp(-0.50, 0.50)
        } else {
            0.0
        }
    }

    /// Clamp to the matching group's endpoints and interpolate only in its own ATM variance.
    fn group_anchor(&self, id: DeliveryGroupId, t: f64) -> AnchorTarget<'_> {
        let group = self.carry.calendar.group(id).expiries();
        let times = self.maturities();
        let hi = group.partition_point(|&j| times[j] < t);
        let lo = hi.saturating_sub(1);
        let hi = hi.min(group.len() - 1);
        let (left, right) = (group[lo], group[hi]);
        let nearest = if t - times[left] <= times[right] - t {
            left
        } else {
            right
        };
        let distance = (times[nearest] - t).abs();
        let exact = if self.spec.is_futures() {
            distance <= 1e-12
        } else {
            distance < 1e-12
        };
        if lo == hi || exact {
            return AnchorTarget {
                surface: self,
                lo: nearest,
                hi: nearest,
                alpha: 0.0,
            };
        }

        AnchorTarget {
            surface: self,
            lo: left,
            hi: right,
            alpha: self.variance_weight(id, lo, hi, t),
        }
    }

    fn variance_clock(&self, indices: &[usize], variances: &[f64]) -> Option<Pchip> {
        debug_assert_eq!(indices.len(), variances.len());
        let times = indices.iter().map(|&j| self.maturities()[j]);
        Pchip::try_new(times.zip(variances.iter().copied()))
    }

    pub(crate) fn variance_weight(&self, id: DeliveryGroupId, lo: usize, hi: usize, t: f64) -> f64 {
        let group = self.carry.calendar.group(id).expiries();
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

    #[inline]
    pub(crate) fn iv_at_ratio(&self, j: usize, x: f64) -> Option<f64> {
        Self::usable_iv(x, self.curve(j).normalized_call(x), self.maturities()[j])
    }

    #[inline]
    pub(crate) fn usable_iv(x: f64, call: NormalizedCall, maturity: f64) -> Option<f64> {
        Self::filter_iv(implied_vol_from_normalized_call(x, call, maturity))
    }

    pub(crate) fn filter_iv(strict_iv: f64) -> Option<f64> {
        (strict_iv.is_finite() && strict_iv > 1e-4).then_some(strict_iv)
    }

    /// Use fitted IV for the exercise tree, falling back to the reference IV
    /// where the spline price has no usable Black inverse.
    #[inline]
    pub(crate) fn exercise_iv(&self, j: usize, strike: f64) -> f64 {
        self.exercise_iv_status(j, strike).0
    }

    /// Only an inverted IV responds to changes in the fitted call.
    pub(crate) fn exercise_iv_status(&self, j: usize, strike: f64) -> (f64, bool) {
        match self.iv_at_ratio(j, strike / self.carry.f[j]) {
            Some(iv) => (iv, true),
            None => (self.reference_iv(j), false),
        }
    }

    /// Tail-smoothed European implied volatility at expiry `j` and ratio `K / F`.
    ///
    /// As normalized time value falls from 6e−5 to 1.8e−5, move from the
    /// Black inverse to the shifted reference IV. Wing IV may then diverge from
    /// the implied volatility of [`crate::Expiry::european_price`].
    #[inline]
    pub(crate) fn smoothed_iv_at_ratio(&self, j: usize, x: f64) -> f64 {
        let call = self.curve(j).normalized_call(x);
        let c = call.value();
        let time_value = if x >= 1.0 { c } else { c - (1.0 - x) };
        let strict_iv = implied_vol_from_normalized_call(x, call, self.maturities()[j]);
        let reference_iv = self.reference_iv(j);
        let delta = if x >= 1.0 {
            self.tail_delta_r[j]
        } else {
            self.tail_delta_l[j]
        };
        let iv_tail = (reference_iv + delta).max(1e-4);

        let log_lo = 1.8e-5_f64.ln();
        let log_hi = 6.0e-5_f64.ln();
        let blend = smoothstep(time_value.max(1e-16).ln(), log_lo, log_hi);
        let spline_iv = if strict_iv.is_finite() {
            strict_iv
        } else {
            iv_tail
        };
        blend * spline_iv + (1.0 - blend) * iv_tail
    }

    pub(super) fn shares_tree_clock(&self, j: usize) -> bool {
        let group = self.carry.calendar.group_of(j);
        // A shared clock has at least two expiries in addition to the origin.
        self.tree_clocks[group.id().index()].times.len() > 2
    }

    pub(crate) fn delivery_tree_times(&self, group: DeliveryGroupId) -> &[f64] {
        debug_assert!(self.spec.is_american());
        &self.tree_clocks[group.index()].times
    }

    /// The first expiry has uniform variance steps even on a shared delivery.
    pub(crate) fn atm_var_schedule(&self, j: usize) -> Option<(&[f64], &[f64])> {
        let group = self.carry.calendar.group_of(j);
        let clock = self.tree_clocks.get(group.id().index())?;
        if clock.times.is_empty() || j == group.first_expiry() {
            return None;
        }
        let local = group.expiries().partition_point(|&i| i < j);
        Some((&clock.times[..local + 2], &clock.variances[..local + 2]))
    }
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
        use crate::carry::estimate_carry;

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
    use crate::black::normalized_call_from_w;
    use crate::spline_qp::basis::Basis;
    use crate::spline_qp::qp::Qp;
    use crate::support::testing::load_fixture;

    #[test]
    fn overflowing_variance_slopes_use_clamped_calendar_time() {
        let mut chain = load_fixture("syn_american_discrete_div");
        chain.expiries.truncate(2);
        let basis = Basis::new(&mut Qp::default(), vec![0.5, 0.8, 1., 1.2, 1.5], 3., 5.);
        let curves = [0.01, 0.05].map(|c| basis.solve(&[0.001, c, 0.002]));
        let mut surface = Surface::from_test_curves(&chain, curves.into(), 1e-9);
        // Force an overflowing secant without changing the fitted variances.
        let step = f64::from_bits(1);
        surface.carry.times = vec![step, 5. * step];
        let id = surface.carry.calendar.group_of(0).id();
        let weight = |t| surface.variance_weight(id, 0, 1, t);
        assert_eq!(weight(2. * step), 0.25);
        assert_eq!(weight(0.), 0.);
        assert_eq!(weight(6. * step), 1.);
    }

    #[test]
    fn shifting_tree_variance_preserves_spline_prices() {
        let mut chain = load_fixture("syn_american_discrete_div");
        chain.expiries.truncate(3);
        let basis = Basis::new(&mut Qp::default(), vec![0.5, 0.8, 1., 1.2, 1.5], 3., 5.);
        let controls = [0.01, 0.05, 0.11].map(|c| [0.001, c, 0.002]);
        let curves = controls.iter().map(|c| basis.solve(c)).collect();
        let surface = Surface::from_test_curves(&chain, curves, 1e-9);
        let (times, vars) = surface.atm_var_schedule(2).unwrap();
        let (times, mut expected) = (times.to_vec(), vars.to_vec());
        expected[2] += 0.005;
        let call = normalized_call_from_w(1., expected[2]);
        let shifted = surface.shift_clock(1, NormalizedCall::new(call));
        let (knots, vars) = shifted.atm_var_schedule(2).unwrap();
        assert_eq!(knots, times);
        approx::assert_abs_diff_eq!(vars, expected.as_slice(), epsilon = 1e-10);
        let solution = shifted.into_solution();
        for (j, c) in controls.iter().enumerate() {
            let curve = &solution.slices[j].curve;
            let probe = Basis::probe_like(&mut Qp::default(), curve);
            for x in [0.4, 0.9, 1., 1.7] {
                let price = basis.call(x).eval(c);
                approx::assert_abs_diff_eq!(curve.call(x), price, epsilon = 1e-12);
                approx::assert_abs_diff_eq!(probe.call(x).eval(c), price, epsilon = 1e-12);
            }
        }
    }
}
