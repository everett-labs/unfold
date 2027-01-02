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

//! Shared variance clocks and grid settings for an individual pricing pass.

use std::fmt;
use std::iter;
use std::ops::Deref;
use std::sync::OnceLock;

use unfold_math::Pchip;
use unfold_math::clamp_to;
use unfold_math::median;
use unfold_pricing::BlackInversion;

use crate::ir::chain::DeliveryGroup;
use crate::ir::chain::DeliveryGroupId;
use crate::ir::surface::SurfaceRef;
use crate::pricing::black::usable_iv;

/// Calendar time and cumulative ATM variance from the valuation date.
#[derive(Debug, Clone, Default)]
pub(crate) struct TreeClock {
    times: Vec<f64>,
    variances: Vec<f64>,
}

impl TreeClock {
    pub(crate) fn is_strictly_increasing(&self) -> bool {
        self.variances.iter().all(|v| v.is_finite())
            && self.variances.windows(2).all(|p| p[0] < p[1])
    }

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
                start + clamp_to(increment, 0.25 * reference * dt, 3.5 * reference * dt);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ExerciseGridMode {
    Uniform,
    Refined,
}

#[derive(Clone)]
pub(crate) struct TreeClocks(Vec<OnceLock<TreeClock>>);

impl fmt::Debug for TreeClocks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl TreeClocks {
    pub(crate) fn new(surface: SurfaceRef<'_>) -> Self {
        Self(if surface.carry.spec.is_american() {
            vec![OnceLock::new(); surface.carry.calendar.groups().len()]
        } else {
            Vec::new()
        })
    }

    pub(crate) fn shift(&mut self, surface: SurfaceRef<'_>, j: usize, call: f64) {
        let group = surface.carry.calendar.group_of(j);
        self.0[group.id().index()] = OnceLock::from(tree_clock(surface, group, Some((j, call))));
    }
}

/// Borrow the fitted values and their clocks together for a pricing pass.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PricingSurface<'a> {
    data: SurfaceRef<'a>,
    clocks: &'a TreeClocks,
    pub(super) mode: ExerciseGridMode,
    pub(super) min_tree_steps: usize,
}

impl<'a> Deref for PricingSurface<'a> {
    type Target = SurfaceRef<'a>;
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<'a> PricingSurface<'a> {
    pub(crate) fn new(
        data: SurfaceRef<'a>,
        clocks: &'a TreeClocks,
        mode: ExerciseGridMode,
        min_tree_steps: usize,
    ) -> Self {
        Self {
            data,
            clocks,
            mode,
            min_tree_steps,
        }
    }

    pub(crate) fn tree_clock_for(&self, id: DeliveryGroupId) -> &'a TreeClock {
        let group = self.carry.calendar.group(id);
        self.clocks.0[id.index()].get_or_init(|| tree_clock(self.data, group, None))
    }

    pub(crate) fn shares_tree_clock(&self, j: usize) -> bool {
        let group = self.carry.calendar.group_of(j);
        // A shared clock has at least two expiries in addition to the origin.
        self.tree_clock_for(group.id()).times.len() > 2
    }

    pub(super) fn delivery_tree_times(&self, group: DeliveryGroupId) -> &'a [f64] {
        debug_assert!(self.carry.spec.is_american());
        &self.tree_clock_for(group).times
    }

    /// The first expiry has uniform variance steps even on a shared delivery.
    pub(super) fn atm_var_schedule(&self, j: usize) -> Option<(&'a [f64], &'a [f64])> {
        if self.clocks.0.is_empty() {
            return None;
        }
        let group = self.carry.calendar.group_of(j);
        let clock = self.tree_clock_for(group.id());
        if clock.times.is_empty() || j == group.first_expiry() {
            return None;
        }
        let local = group.expiries().partition_point(|&i| i < j);
        Some((&clock.times[..local + 2], &clock.variances[..local + 2]))
    }
}

/// Previous fit with its delivery-specific interpolation clocks.
#[derive(Clone, Copy)]
pub(crate) struct Anchor<'a> {
    data: SurfaceRef<'a>,
    clocks: &'a [OnceLock<Option<Pchip>>],
}

impl<'a> Deref for Anchor<'a> {
    type Target = SurfaceRef<'a>;
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<'a> Anchor<'a> {
    pub(crate) fn new(data: SurfaceRef<'a>, clocks: &'a [OnceLock<Option<Pchip>>]) -> Self {
        Self { data, clocks }
    }

    pub(crate) fn variance_weight(&self, id: DeliveryGroupId, lo: usize, hi: usize, t: f64) -> f64 {
        let group = self.carry.calendar.group(id).expiries();
        debug_assert!(lo < hi && hi < group.len());
        let Some(clock) = self.clocks[id.index()].get_or_init(|| {
            let variances = increasing_atm_variances(self.data, group.iter().copied());
            variance_clock(self.data, group, &variances)
        }) else {
            // Extreme spacings can overflow the cubic slopes.
            let t0 = self.maturities()[group[lo]];
            let t1 = self.maturities()[group[hi]];
            return ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
        };
        let weight = clock.interval_weight(lo, hi, t).clamp(0.0, 1.0);
        // A rounding-sized mixture weight can still introduce a singular tail at a listed expiry.
        if weight.min(1.0 - weight) <= 2.0 * f64::EPSILON {
            weight.round()
        } else {
            weight
        }
    }
}

#[inline]
pub(crate) fn iv_at_ratio(surface: SurfaceRef<'_>, j: usize, x: f64) -> Option<f64> {
    usable_iv(
        BlackInversion::from_normalized_call(x, surface.curve(j).call(x)),
        surface.maturities()[j],
    )
}

/// Only an inverted IV responds to changes in the fitted call.
pub(crate) fn exercise_iv_status(surface: SurfaceRef<'_>, j: usize, strike: f64) -> (f64, bool) {
    match iv_at_ratio(surface, j, strike / surface.carry.f[j]) {
        Some(iv) => (iv, true),
        None => (surface.reference_iv(j), false),
    }
}

/// The anchor interpolates in increasing ATM variance. If inversion
/// fails, use the reference width. This never enters strict IV queries.
pub(crate) fn increasing_atm_variances(
    surface: SurfaceRef<'_>,
    indices: impl Iterator<Item = usize>,
) -> Vec<f64> {
    increasing_variances(surface, indices, None, None).collect()
}

pub(crate) fn variance_clock(
    surface: SurfaceRef<'_>,
    indices: &[usize],
    variances: &[f64],
) -> Option<Pchip> {
    debug_assert_eq!(indices.len(), variances.len());
    let times = indices.iter().map(|&j| surface.maturities()[j]);
    Pchip::try_new(times.zip(variances.iter().copied()))
}

/// Use fitted IV for the exercise tree, falling back to the reference IV
/// where the spline price has no usable Black inverse.
#[inline]
pub(super) fn exercise_iv(surface: SurfaceRef<'_>, j: usize, strike: f64) -> f64 {
    exercise_iv_status(surface, j, strike).0
}

fn increasing_variances(
    surface: SurfaceRef<'_>,
    indices: impl Iterator<Item = usize>,
    shift: Option<(usize, f64)>,
    origin: Option<f64>,
) -> impl Iterator<Item = f64> {
    indices.scan(origin, move |previous, j| {
        let call = match shift {
            Some((i, shifted)) if j == i => shifted,
            _ => surface.curve(j).call(1.0),
        };
        let s = BlackInversion::from_normalized_call(1.0, call).width();
        let value = if s.is_finite() {
            s * s
        } else {
            surface.slices[j].width.powi(2)
        };
        *previous = Some(match *previous {
            Some(last) if value <= last => last + 1e-9,
            _ => value,
        });
        *previous
    })
}

fn tree_clock(
    surface: SurfaceRef<'_>,
    group: &DeliveryGroup,
    shift: Option<(usize, f64)>,
) -> TreeClock {
    if surface.carry.spec.is_futures() && !group.shares_futures_tree(surface.carry.spec) {
        return TreeClock::default();
    }
    let indices = group.expiries();
    let times = iter::once(0.0)
        .chain(indices.iter().map(|&j| surface.maturities()[j]))
        .collect::<Vec<_>>();
    // Shared futures include the fixed origin in the monotonicity pass.
    let origin = surface.carry.spec.is_futures().then_some(0.);
    let mut variances = Vec::with_capacity(times.len());
    variances.push(0.);
    variances.extend(increasing_variances(
        surface,
        indices.iter().copied(),
        shift,
        origin,
    ));
    let mut clock = TreeClock { times, variances };
    if !surface.carry.spec.is_futures() {
        clock.bound_spot_rates();
    }
    clock
}

#[cfg(test)]
impl PricingSurface<'_> {
    pub(crate) fn expected_spot_shift(&self, j: usize, expiry: usize, delta: f64) -> Vec<f64> {
        let group = self.carry.calendar.group_of(j).id();
        let mut expected = self.tree_clock_for(group).variances.clone();
        self.assert_spot_schedule(j, &expected);
        expected[expiry + 1] += delta;
        expected
    }

    pub(crate) fn assert_spot_schedule(&self, j: usize, expected: &[f64]) {
        let (times, vars) = self.atm_var_schedule(j).unwrap();
        assert_eq!(times[0], 0.);
        assert_eq!(&times[1..], &self.maturities()[..=j]);
        approx::assert_abs_diff_eq!(vars, expected, epsilon = 1e-10);
    }
}
