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

//! Turn fitted nodes into a queryable surface. Prices and densities use the
//! spline directly. Anchors, the American tree and smoothed IV each need a
//! different continuation where observed time value vanishes.

use std::sync::OnceLock;

use super::SplineSolution;
use super::Surface;
use super::grid;
use super::grid::Cubic;
use crate::black::implied_vol_from_normalized_call;
use crate::carry::CarryCurve;
use crate::chain::ContractSpec;
use crate::chain::ExpiryQuotes;
use crate::chain::OptionKind;
use crate::engine::ResolvedQuoteSelection;
use crate::interpolation::Pchip;
use crate::interpolation::smoothstep;
use crate::prior::WingPrior;
use crate::statistics::median;

enum Anchor {
    Spot(f64),
    Expiry(usize),
    Blend { lo: usize, hi: usize, alpha: f64 },
}

impl Surface {
    pub(crate) fn new(
        spline: SplineSolution,
        carry: CarryCurve,
        prior: WingPrior,
        spec: ContractSpec,
        quote_selection: ResolvedQuoteSelection,
        default_min_tree_steps: usize,
    ) -> Self {
        let SplineSolution {
            x_grid,
            h,
            c_nodes,
            f_nodes,
            raw_min_density,
            tails,
        } = spline;
        let n = carry.maturities().len();
        let m = x_grid.len();
        assert!(m >= 2, "spline grid requires at least 2 knots");
        assert_eq!(h.len(), m - 1);
        assert_eq!(c_nodes.len(), n * m);
        assert_eq!(f_nodes.len(), n * m);
        let h0 = h[0];
        let h_end = h[m - 2];

        let mut left_slopes = Vec::with_capacity(n);
        let mut right_slopes = Vec::with_capacity(n);
        for (c, f) in c_nodes.chunks_exact(m).zip(f_nodes.chunks_exact(m)) {
            left_slopes.push((c[1] - c[0]) / h0 - (h0 / 3.0) * f[0] - (h0 / 6.0) * f[1]);
            right_slopes.push(
                (c[m - 1] - c[m - 2]) / h_end + (h_end / 6.0) * f[m - 2] + (h_end / 3.0) * f[m - 1],
            );
        }

        let mut surface = Self {
            carry,
            default_min_tree_steps,
            x_grid,
            h,
            c_nodes,
            f_nodes,
            raw_min_density,
            cumulative: vec![OnceLock::new(); n],
            left_slopes,
            right_slopes,
            prior,
            spec,
            quote_selection,
            left_tail_alpha: tails.alpha,
            right_tail_lambda: tails.lambda,
            adjusted_atm_variances: Vec::new(),
            atm_variance_clock: None,
            tail_delta_l: vec![0.0; n],
            tail_delta_r: vec![0.0; n],
            tree_variances: vec![0.0; n + 1],
            t_knots_all: Vec::with_capacity(n + 1),
        };

        surface.prepare_variance_clocks();
        surface.match_tail_volatility();
        surface
    }

    /// The anchor interpolates in increasing ATM variance. A failed inversion
    /// falls back to the prior. This adjustment never enters public IV queries.
    fn increasing_atm_variances(&self, indices: impl Iterator<Item = usize>) -> Vec<f64> {
        let mut variances = Vec::with_capacity(indices.size_hint().0);
        for j in indices {
            let t = self.maturities()[j];
            let call = self.normalized_call_at_expiry(j, 1.0);
            let iv = implied_vol_from_normalized_call(1.0, call, t);
            let variance = if iv.is_finite() {
                iv * iv * t
            } else {
                self.prior.reference_total_variances[j]
            };
            variances.push(match variances.last() {
                Some(&last) if variance <= last => last + 1e-9,
                _ => variance,
            });
        }
        variances
    }

    fn prepare_variance_clocks(&mut self) {
        self.adjusted_atm_variances = self.increasing_atm_variances(0..self.n_expiries());
        if self.n_expiries() >= 2 {
            self.atm_variance_clock = Some(Pchip::new(
                self.maturities().to_vec(),
                self.adjusted_atm_variances.clone(),
            ));
        }

        // Use one ATM clock for every strike in an American tree. Bound each
        // interval's variance rate relative to the median annualized variance.
        self.t_knots_all.push(0.0);
        self.t_knots_all.extend_from_slice(self.carry.maturities());
        let mut rates: Vec<_> = self
            .adjusted_atm_variances
            .iter()
            .zip(self.maturities())
            .map(|(&variance, &t)| variance / t.max(1e-8))
            .collect();
        let reference = median(&mut rates).max(1e-4);
        for (j, times) in self.t_knots_all.windows(2).enumerate() {
            let dt = (times[1] - times[0]).max(1e-9);
            let previous = self.tree_variances[j];
            let increment = self.adjusted_atm_variances[j] - previous;
            self.tree_variances[j + 1] =
                previous + increment.clamp(0.25 * reference * dt, 3.50 * reference * dt);
        }
    }

    fn match_tail_volatility(&mut self) {
        for j in 0..self.n_expiries() {
            let peak = self
                .densities_at(j)
                .iter()
                .copied()
                .fold(0.0_f64, f64::max)
                .max(1e-12);
            let density_floor = 1e-5 * peak;
            self.tail_delta_l[j] = self.tail_offset(j, OptionKind::Put, density_floor);
            self.tail_delta_r[j] = self.tail_offset(j, OptionKind::Call, density_floor);
        }
    }

    /// Match the prior to the spline at the outermost reliable time value.
    /// A put measures time value on the left wing, a call on the right.
    fn tail_offset(&self, j: usize, wing: OptionKind, density_floor: f64) -> f64 {
        const TARGET: f64 = 5e-5;
        let calls = self.calls_at(j);
        let densities = self.densities_at(j);
        let time_value = |x: f64, call: f64| match wing {
            OptionKind::Put => call - (1.0 - x),
            OptionKind::Call => call,
        };
        let reliable = |&i: &usize| {
            let x = self.x_grid[i];
            let on_wing = match wing {
                OptionKind::Put => x <= 1.0,
                OptionKind::Call => x >= 1.0,
            };
            on_wing && time_value(x, calls[i]) >= TARGET && densities[i] >= density_floor
        };
        let mut knots = 0..self.n_grid();
        let inner = match wing {
            OptionKind::Put => knots.find(reliable),
            OptionKind::Call => knots.rfind(reliable),
        };
        let Some(i) = inner else {
            return 0.0;
        };
        let outer = match wing {
            OptionKind::Put => i.checked_sub(1),
            OptionKind::Call => (i + 1 < self.n_grid()).then_some(i + 1),
        };

        let mut x = self.x_grid[i];
        if let Some(next) = outer.filter(|&k| time_value(self.x_grid[k], calls[k]) < TARGET) {
            // Inside and outside refer to distance from the forward, so this
            // bisection works in either direction.
            let mut inside = x;
            let mut outside = self.x_grid[next];
            for _ in 0..8 {
                let mid = 0.5 * (inside + outside);
                if time_value(mid, self.normalized_call_at_expiry(j, mid)) >= TARGET {
                    inside = mid;
                } else {
                    outside = mid;
                }
            }
            x = 0.5 * (inside + outside);
        }
        let call = self.normalized_call_at_expiry(j, x);
        let iv = implied_vol_from_normalized_call(x, call, self.maturities()[j]);
        let reference = self.prior.iv(j, x.ln());
        if iv.is_finite() && reference.is_finite() {
            (iv - reference).clamp(-0.50, 0.50)
        } else {
            0.0
        }
    }

    pub(crate) fn calls_at(&self, j: usize) -> &[f64] {
        let m = self.n_grid();
        &self.c_nodes[j * m..(j + 1) * m]
    }

    pub(crate) fn densities_at(&self, j: usize) -> &[f64] {
        let m = self.n_grid();
        &self.f_nodes[j * m..(j + 1) * m]
    }

    /// Interval i joins knots i and i+1 within a single expiry.
    #[inline]
    pub(crate) fn segment(&self, expiry: usize, i: usize) -> Cubic {
        let calls = self.calls_at(expiry);
        let densities = self.densities_at(expiry);
        Cubic {
            c0: calls[i],
            c1: calls[i + 1],
            f0: densities[i],
            f1: densities[i + 1],
            h: self.h[i],
        }
    }

    /// Normalized European call c(x), extended by analytic tails beyond the grid.
    #[inline]
    pub(crate) fn normalized_call_at_expiry(&self, j: usize, x: f64) -> f64 {
        let m = self.x_grid.len();
        let calls = self.calls_at(j);
        let x0 = self.x_grid[0];
        let x_end = self.x_grid[m - 1];

        if x < x0 {
            let xl = x.max(0.0);
            let p0 = (calls[0] - (1.0 - x0)).max(0.0);
            return (1.0 - xl) + p0 * (xl / x0).powf(self.left_tail_alpha);
        }
        if x > x_end {
            let c_end = calls[m - 1].max(0.0);
            return c_end * (-self.right_tail_lambda * (x - x_end)).exp();
        }
        let i = grid::interval(&self.x_grid, x);
        let segment = self.segment(j, i);
        segment.value((x - self.x_grid[i]) / segment.h)
    }

    /// Normalized density f = c'' is linear within each grid interval.
    #[inline]
    pub(crate) fn normalized_density(&self, j: usize, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        let m = self.x_grid.len();
        let calls = self.calls_at(j);
        let x0 = self.x_grid[0];
        let x_end = self.x_grid[m - 1];

        if x < x0 {
            let p0 = (calls[0] - (1.0 - x0)).max(0.0);
            let a = self.left_tail_alpha;
            return p0 * a * (a - 1.0) * (x / x0).powf(a - 2.0) / (x0 * x0);
        }
        if x > x_end {
            let c_end = calls[m - 1].max(0.0);
            let lam = self.right_tail_lambda;
            return c_end * lam * lam * (-lam * (x - x_end)).exp();
        }
        let i = grid::interval(&self.x_grid, x);
        let segment = self.segment(j, i);
        segment.density((x - self.x_grid[i]) / segment.h)
    }

    /// Resolve the previous expiry or interpolation weights once for the whole strike grid.
    pub(super) fn anchor_for(&self, expiry: &ExpiryQuotes) -> Option<impl Fn(f64) -> f64 + '_> {
        let t = expiry.maturity;
        let target = if !self.spec.is_futures() {
            Anchor::Spot(t)
        } else if let Some(id) = expiry.delivery.as_deref() {
            let group = self
                .carry
                .calendar
                .groups
                .iter()
                .find(|group| self.carry.deliveries()[group[0]].as_deref() == Some(id))?;
            self.delivery_anchor(group, t)
        } else {
            Anchor::Expiry(self.unnamed_expiry(expiry)?)
        };
        Some(move |x| match target {
            Anchor::Spot(t) => self.normalized_call_clamped(x, t),
            Anchor::Expiry(j) => self.normalized_call_at_expiry(j, x),
            Anchor::Blend { lo, hi, alpha } => {
                (1.0 - alpha) * self.normalized_call_at_expiry(lo, x)
                    + alpha * self.normalized_call_at_expiry(hi, x)
            }
        })
    }

    fn unnamed_expiry(&self, expiry: &ExpiryQuotes) -> Option<usize> {
        let mut candidates =
            (0..self.n_expiries()).filter(|&j| self.carry.deliveries()[j].is_none());
        let by_label = expiry.label.as_ref().and_then(|label| {
            candidates
                .clone()
                .find(|&j| self.carry.labels()[j].as_ref() == Some(label))
        });
        by_label.or_else(|| candidates.find(|&j| expiry.matches_maturity(self.maturities()[j])))
    }

    fn delivery_anchor(&self, group: &[usize], t: f64) -> Anchor {
        let times = self.maturities();
        let hi = group.partition_point(|&j| times[j] < t);
        if hi == 0 {
            return Anchor::Expiry(group[0]);
        }
        if hi == group.len() {
            return Anchor::Expiry(group[hi - 1]);
        }
        let lo = hi - 1;
        let nearest = if t - times[group[lo]] <= times[group[hi]] - t {
            lo
        } else {
            hi
        };
        if (times[group[nearest]] - t).abs() <= 1e-12 {
            return Anchor::Expiry(group[nearest]);
        }

        // Rebuild from raw ATM calls. The global monotonicity adjustment may
        // have lifted a knot because of an unrelated delivery.
        let variances = self.increasing_atm_variances(group.iter().copied());
        let start = variances[lo];
        let span = variances[hi] - start;
        let clock = Pchip::new(group.iter().map(|&j| times[j]).collect(), variances);
        let alpha = ((clock.eval(t) - start) / span).clamp(0.0, 1.0);
        Anchor::Blend {
            lo: group[lo],
            hi: group[hi],
            alpha,
        }
    }

    /// Interpolate the anchor at fixed `x = K / F` on its ATM variance clock.
    /// Rolling past a boundary uses the nearest fitted expiry. A single expiry
    /// supplies the anchor for every requested maturity.
    pub(super) fn normalized_call_clamped(&self, x: f64, t: f64) -> f64 {
        let n = self.n_expiries();
        let Some(clock) = &self.atm_variance_clock else {
            return self.normalized_call_at_expiry(0, x);
        };
        let times = self.maturities();
        let t_clamped = t.clamp(times[0], times[n - 1]);
        let hi = times.partition_point(|&v| v < t_clamped).clamp(1, n - 1);
        let lo = hi - 1;
        let nearest = if t_clamped - times[lo] <= times[hi] - t_clamped {
            lo
        } else {
            hi
        };
        if (times[nearest] - t_clamped).abs() < 1e-12 {
            return self.normalized_call_at_expiry(nearest, x);
        }
        let variances = &self.adjusted_atm_variances;
        let alpha = ((clock.eval(t_clamped) - variances[lo]) / (variances[hi] - variances[lo]))
            .clamp(0.0, 1.0);
        (1.0 - alpha) * self.normalized_call_at_expiry(lo, x)
            + alpha * self.normalized_call_at_expiry(hi, x)
    }

    #[inline]
    pub(crate) fn iv_at_ratio(&self, j: usize, x: f64) -> Option<f64> {
        let c = self.normalized_call_at_expiry(j, x);
        let strict_iv = implied_vol_from_normalized_call(x, c, self.maturities()[j]);
        (strict_iv.is_finite() && strict_iv > 1e-4).then_some(strict_iv)
    }

    /// Use fitted IV for the exercise tree, falling back to the prior
    /// where the spline price has no usable Black inverse.
    #[inline]
    pub(crate) fn exercise_iv(&self, j: usize, strike: f64) -> f64 {
        let x = strike / self.carry.f[j];
        self.iv_at_ratio(j, x)
            .unwrap_or_else(|| self.prior.iv(j, x.max(1e-12).ln()))
    }

    /// Tail-smoothed European implied volatility at expiry `j` and ratio `K / F`.
    ///
    /// As normalized time value falls from 6e−5 to 1.8e−5, move from the
    /// Black inverse to the shifted prior. Wing IV may then diverge from
    /// the implied volatility of [`crate::Expiry::european_price`].
    #[inline]
    pub(crate) fn smoothed_iv_at_ratio(&self, j: usize, x: f64) -> f64 {
        let c = self.normalized_call_at_expiry(j, x);
        let time_value = if x >= 1.0 { c } else { c - (1.0 - x) };
        let strict_iv = implied_vol_from_normalized_call(x, c, self.maturities()[j]);
        let prior_iv = self.prior.iv(j, x.ln());
        let delta = if x >= 1.0 {
            self.tail_delta_r[j]
        } else {
            self.tail_delta_l[j]
        };
        let iv_tail = (prior_iv + delta).max(1e-4);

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

    /// Calendar times and cumulative ATM variances from zero through expiry j.
    #[inline]
    pub(crate) fn atm_var_schedule(&self, j: usize) -> (&[f64], &[f64]) {
        (
            &self.t_knots_all[..(j + 2)],
            &self.tree_variances[..(j + 2)],
        )
    }
}
