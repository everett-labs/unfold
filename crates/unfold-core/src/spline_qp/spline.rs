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

//! Clamped cubic calls on K/F. The second derivative interpolates its
//! knot values linearly, so a single inequality per knot covers all K.
use std::array;
use std::cmp::Ordering;
use std::f64::consts::PI;

use crate::audit::measure_curve;
use crate::prices::NormalizedCall;
use crate::spline_qp::grid::tail_elasticity;
use crate::spline_qp::qp::COEFFICIENT_LIMIT;
use crate::spline_qp::qp::Qp;
use crate::spline_qp::qp::Row;
use crate::spline_qp::quotes::LocalWidth;
use crate::support::numerics::smoothstep;

#[derive(Clone, Debug)]
struct Axis {
    t: Vec<f64>,
    power: f64,
    rate: f64,
}

impl Axis {
    fn new(knots: &[f64], power: f64, rate: f64) -> Self {
        let mut t = vec![knots[0]; 3];
        t.extend_from_slice(knots);
        t.extend([knots[knots.len() - 1]; 3]);
        Self { t, power, rate }
    }

    fn breaks(&self) -> &[f64] {
        &self.t[3..self.t.len() - 3]
    }

    fn bounds(&self) -> (f64, f64) {
        (self.t[0], self.t[self.t.len() - 1])
    }

    // Greville abscissae reproduce the affine call-put difference exactly.
    fn intrinsic(&self, i: usize) -> f64 {
        let x = self.t[i + 1..=i + 3].iter().sum::<f64>() / 3.;
        (1. - x).max(0.)
    }

    fn span(&self, x: f64) -> usize {
        let b = self.breaks();
        b[1..b.len() - 1].partition_point(|&u| u <= x)
    }

    // Nonzero B-splines on interval i use consecutive controls starting
    // at i. Differentiation removes one repeated knot at either end.
    fn weights(&self, i: usize, x: f64, degree: usize) -> [f64; 4] {
        let mut w = [1., 0., 0., 0.];
        for level in 1..=degree {
            let mut carry = 0.;
            for (j, v) in w[..level].iter_mut().enumerate() {
                let a = self.t[i + 4 + j - level];
                let b = self.t[i + 4 + j];
                let q = *v / (b - a);
                *v = carry + (b - x) * q;
                carry = (x - a) * q;
            }
            w[level] = carry;
        }
        w
    }
}

#[derive(Clone, Copy)]
pub(super) struct WingGuide {
    pub left: f64,
    pub right: f64,
    pub power: f64,
    pub grade: f64,
    pub coarse: bool,
}

#[derive(Clone, Debug)]
pub struct Basis {
    axis: Axis,
    calls: Vec<Row>,
    densities: Vec<Row>,
    put: Row,
    left_margin: f64,
    left_min_density: f64,
    right_min_density: f64,
}

impl Basis {
    pub fn new(qp: &mut Qp, knots: Vec<f64>, power: f64, rate: f64) -> Self {
        Self::build(qp, knots, power, rate, None, 0.)
    }

    pub(in crate::spline_qp) fn probe_like(qp: &mut Qp, curve: &Curve) -> Self {
        Self::new(
            qp,
            curve.breaks().to_vec(),
            curve.axis.power,
            curve.axis.rate,
        )
    }

    // Express deviations from the pilot in ticks. This removes the large
    // constant premium and keeps quote sensitivities near one even when
    // a tick is a tiny fraction of the forward.
    pub(crate) fn around(qp: &mut Qp, pilot: &Curve, tick: f64, margin: f64) -> Self {
        Self::build(
            qp,
            pilot.breaks().to_vec(),
            pilot.axis.power,
            pilot.axis.rate,
            Some((pilot, tick)),
            margin,
        )
    }

    fn build(
        qp: &mut Qp,
        knots: Vec<f64>,
        power: f64,
        rate: f64,
        reference: Option<(&Curve, f64)>,
        margin: f64,
    ) -> Self {
        let n = knots.len();
        debug_assert!(n >= 5 && knots[0] > 0. && knots.windows(2).all(|p| p[0] < p[1]));
        debug_assert!(power > 1. && rate > 0.);
        let (l, r) = (knots[0], knots[n - 1]);
        debug_assert!(l < 1. && 1. < r);
        let axis = Axis::new(&knots, power, rate);

        // The probe stays in normalized prices with unscaled shape rows.
        // In tick coordinates a unit row already moves by one tick.
        let (pilot, unit, min_norm) = match reference {
            None => (None, 1., 0.),
            Some((curve, tick)) => (Some(curve), tick, 1.),
        };

        // At a clamped end the first three controls encode value, slope
        // and density. Solve for them analytically in terms of the tail
        // premium. Allocate from left to right to preserve the band.
        // At very small joins a unit move in the put can produce an
        // enormous density. Express that variable in density units when
        // a tick would already exceed one unit of curvature.
        let curvature = power * (power - 1.) / (l * l);
        // A subquadratic power turns even a roundoff-sized negative
        // put into unbounded negative density. Give that join the same
        // budgeted reserve as an American put, even for European fits.
        let left_reserve = if power < 2. && pilot.is_some() {
            margin.max(f64::EPSILON.sqrt() * unit)
        } else {
            margin
        };
        let put_unit = if left_reserve > 0. {
            unit.min(1. / curvature)
        } else {
            unit
        };
        let put = qp.var() * put_unit + Row::constant(pilot.map_or(0., |p| p.put));
        let mut control = |center| qp.var() * unit + Row::constant(center);
        let hl = knots[1] - l;
        let dl = put.clone() * (power / l) - Row::constant(1.);
        let fl = put.clone() * curvature;
        let left = Row::constant(1. - l) + put.clone();
        let left1 = left.clone() + dl.clone() * (hl / 3.);
        let left2 = left1.clone() + (dl + fl.clone() * (hl / 2.)) * ((knots[2] - l) / 3.);
        let mut calls = vec![left, left1, left2];
        calls.extend(
            (3..n - 1).map(|i| control(pilot.map_or_else(|| axis.intrinsic(i), |p| p.controls[i]))),
        );
        let hr = r - knots[n - 2];
        // Matching exponential value, slope and curvature amplifies the
        // endpoint premium most at the third control from the right.
        // Measure both American steps and their roundoff reserve in ticks
        // of that control, even when the last cell spans many decay lengths.
        let amplification =
            1. + rate * hr / 3. + rate * (1. + rate * hr / 2.) * (r - knots[n - 3]) / 3.;
        let call_unit = if margin > 0. {
            unit / amplification
        } else {
            unit
        };
        let call = qp.var() * call_unit + Row::constant(pilot.map_or(0., |p| p.right));
        let dr = call.clone() * -rate;
        let fr = call.clone() * (rate * rate);
        let right1 = call.clone() - dr.clone() * (hr / 3.);
        let right2 = right1.clone() - (dr - fr.clone() * (hr / 2.)) * ((r - knots[n - 3]) / 3.);
        calls.extend([right2, right1, call]);

        let slopes = calls
            .windows(2)
            .enumerate()
            .map(|(i, p)| (p[1].clone() - p[0].clone()) * (3. / (axis.t[i + 4] - axis.t[i + 1])))
            .collect::<Vec<_>>();
        let mut densities = vec![fl];
        densities.extend((1..n - 1).map(|i| {
            (slopes[i + 1].clone() - slopes[i].clone()) * (2. / (axis.t[i + 4] - axis.t[i + 2]))
        }));
        densities.push(fr);
        // Endpoint densities are positive multiples of the wing prices.
        // The upper bound on the put also enforces the left call slope.
        // Reserve at most a quarter per wing for the analytical tail plus
        // either a flat floor to 1 or the triangle forced by the end cell.
        // A cell can straddle 1. Its triangle contributes half the join
        // density times the span, centered one third of the way inward.
        let (left_margin, right_margin, left_min_density, right_min_density) = if left_reserve > 0.
        {
            let left_mass = power / l + curvature * (1. - l).max(hl / 2.);
            let right_tail_moment = 1. + rate * r + (rate * (r - 1.)) * (rate * (r + 1.) / 2.);
            let right_cell_mass = rate * (1. + rate * hr / 2.);
            let right_cell_moment = 1. + rate * r + (rate * hr / 2.) * (rate * (r - hr / 3.));
            let right_budget = right_tail_moment
                .max(right_cell_mass)
                .max(right_cell_moment);
            let left_margin = (left_reserve * (put_unit / unit)).min(0.25 / left_mass);
            let right_margin = (margin * (call_unit / unit)).min(0.25 / right_budget);
            (
                left_margin,
                right_margin,
                left_margin * curvature,
                right_margin * (rate * rate),
            )
        } else {
            (0., 0., 0., 0.)
        };
        qp.nonnegative(put.clone() - Row::constant(left_margin), min_norm);
        qp.le(put.clone(), Row::constant(l / power));
        qp.nonnegative(
            calls[calls.len() - 1].clone() - Row::constant(right_margin),
            min_norm,
        );
        for f in &densities[1..n - 1] {
            qp.nonnegative(f.clone(), min_norm);
        }
        Self {
            axis,
            calls,
            densities,
            put,
            left_margin,
            left_min_density,
            right_min_density,
        }
    }

    // Convexity and the tail slopes keep all slope controls in [-1, 0].
    // Call controls therefore decrease to the right call and put controls
    // increase from the left put. Give all binding bounds the same
    // weight on the centered retry, independent of tick and tail scale.
    pub(super) fn bound_controls(&self, qp: &mut Qp) {
        qp.nonnegative(
            self.put.clone() - Row::constant(self.left_margin),
            COEFFICIENT_LIMIT,
        );
        for i in 1..self.calls.len() {
            let value = self.calls[i].clone() - Row::constant(self.axis.intrinsic(i));
            qp.nonnegative(value, COEFFICIENT_LIMIT);
        }
    }

    pub fn call(&self, x: f64) -> Row {
        let (l, r) = self.axis.bounds();
        if x < l {
            return Row::constant(1. - x) + self.put.clone() * (x / l).powf(self.axis.power);
        }
        if x > r {
            return self.calls[self.calls.len() - 1].clone() * (-self.axis.rate * (x - r)).exp();
        }
        let i = self.axis.span(x);
        self.axis
            .weights(i, x, 3)
            .into_iter()
            .zip(&self.calls[i..])
            .fold(Row::default(), |sum, (w, c)| sum + c.clone() * w)
    }

    /// In z=(K/F-1)/width the standardized density is width*C''.
    /// Spread each slope jump over its dual cell and integrate the squared
    /// result. Three adjacent densities touch only five call controls.
    pub fn regularize(&self, qp: &mut Qp, local: &LocalWidth, r2: f64, r0: f64) {
        let width = local.atm;
        let x = self.axis.breaks();
        for (i, f) in self.densities.iter().enumerate() {
            let left = i.saturating_sub(1);
            let right = (i + 1).min(x.len() - 1);
            let cell = (x[right] - x[left]) / (2. * width);
            if r2 > 0. && i > 0 && i + 1 < x.len() {
                let slope = |j: usize| {
                    (self.densities[j + 1].clone() - self.densities[j].clone())
                        * (width * width / (x[j + 1] - x[j]))
                };
                qp.penalty(
                    slope(i) - slope(i - 1),
                    r2 / cell * (local.length(local.at(x[i])) / width).powi(5),
                );
            }
            // Trapezoidal lognormal anchor for weakly quoted wings.
            if r0 > 0. {
                let z = x[i].ln() / width + width / 2.;
                let target = (-0.5 * z * z).exp() / ((2. * PI).sqrt() * x[i]);
                qp.penalty(f.clone() * width - Row::constant(target), r0 * cell);
            }
        }
    }

    /// Integrate squared density slope on the actual intervals. Outside
    /// the quoted log-strike range, taper the density toward the local-width
    /// Black reference over one ATM expiry width and disallow new unsupported
    /// modes in the tails.
    pub(super) fn density_smooth(
        &self,
        qp: &mut Qp,
        local: &LocalWidth,
        weight: f64,
        quoted: (f64, f64),
        guide: Option<WingGuide>,
    ) {
        // Two-point Gauss-Legendre nodes on [0, 1] integrate squared error of
        // the piecewise-linear density exactly without a midpoint sawtooth nullspace.
        const GAUSS_HI: f64 = 0.5 + 0.288_675_134_594_812_9;
        const GAUSS_LO: f64 = 1. - GAUSS_HI;

        let w = local.atm;
        let x = self.axis.breaks();
        // Apply both wing rules outside the same one-width body. A short
        // run of nearly linear prices at the forward needs room to gain
        // density beyond its last strike. Also leave the Black mode free.
        let left = quoted.0.min(-1.5 * w * w).min(-w);
        let right = quoted.1.max(w);
        let target = |k: f64| {
            let width = local.at(k);
            let z = k.ln() / width + width / 2.;
            (-0.5 * z * z).exp() / ((2. * PI).sqrt() * k) * (w / width)
        };
        for (i, pair) in self.densities.windows(2).enumerate() {
            let delta = (x[i + 1] - x[i]) / w;
            let change = (pair[1].clone() - pair[0].clone()) * w;
            let mid = (x[i] + x[i + 1]) * 0.5;
            let width = local.at(mid);
            qp.penalty(change, weight / delta * (local.length(width) / w).powi(3));
            let gap = (quoted.0 - mid.ln()).max(mid.ln() - quoted.1).max(0.) / w;
            let wing = 16. * delta * gap.powi(2) / (1. + gap.powi(2));
            if wing > 0. {
                for (a, b) in [(GAUSS_HI, GAUSS_LO), (GAUSS_LO, GAUSS_HI)] {
                    let k = a * x[i] + b * x[i + 1];
                    let density = (pair[0].clone() * a + pair[1].clone() * b) * w;
                    qp.penalty(density - Row::constant(target(k)), 0.5 * wing);
                }
            }
            // In a wing, penalize any *increase* going away from the body.
            // A coarse, disconnected book cannot resolve two separate modes
            // within one width, so start the soft shoulder penalty half a
            // width from the forward while keeping the outer boundary unchanged.
            // In the high-volatility regime (w > 1), the lognormal density mode
            // at -1.5*w^2 shifts well past -w; smoothly extend the left body
            // radius across w ~ 1 so the soft shoulder penalty does not fight
            // the lognormal mode itself.
            let base_body = if guide.is_some_and(|g| g.coarse) {
                0.5 * w
            } else {
                w
            };
            let body = if mid > 1. {
                base_body
            } else {
                let high_vol = smoothstep(w, 0.9, 1.1);
                base_body.max(1.5 * w * w * high_vol)
            };
            let distance = ((mid.ln().abs() - body) / w).max(0.);
            let is_outer = mid.ln() <= left || mid.ln() >= right;
            let bounded_left = mid < 1. && width < w * (1. - 1e-6);
            let bounded_right = mid > 1. && local.right_at(mid) < w * (1. - 1e-6);
            let (outer, inner) = if mid > 1. {
                (&pair[1], &pair[0])
            } else {
                (&pair[0], &pair[1])
            };
            let rate = if !is_outer && i > 0 && i + 2 < x.len() && guide.is_some() && distance > 0.
            {
                let tail_cap = if mid > 1. {
                    (0.75 * self.axis.rate * w).max(0.05)
                } else if bounded_left {
                    0.05
                } else {
                    (0.75 * (self.axis.power - 2.).max(0.) * w / mid).max(0.30)
                };
                (0.05 + 0.40 * distance.min(2.)).min(tail_cap).max(0.05)
            } else {
                0.05
            };
            // The original anti-increase hinge remains active even on
            // saturated meshes. Only its additional decay target fades.
            let decay = 0.05 + guide.map_or(0., |g| g.grade) * (rate - 0.05);
            let r_upper = (-decay * delta).exp();
            let mut excess = outer.clone() - inner.clone() * r_upper;
            if is_outer || i == 0 || i + 2 == x.len() {
                let floor = if mid > 1. {
                    self.right_min_density
                } else {
                    self.left_min_density
                };
                // Decay only the excess over the mandatory join density.
                // Below the floor or when r_upper underflows, that alone
                // would allow an outward increase.
                if floor > 0. {
                    qp.le((outer.clone() - inner.clone()) * w, Row::default());
                    excess = excess - Row::constant((1. - r_upper) * floor);
                }
                qp.le(excess * w, Row::default());
            } else if distance > 0. {
                qp.wing_penalty(excess * w, (distance / 0.005).powi(2) / delta);
            }
            let wing_quoted = if mid < 1. {
                quoted.0 < -w
            } else {
                quoted.1 > w
            };
            let abs_k = mid.ln().abs();
            if is_outer && wing_quoted && abs_k >= 2.3 * w && !(bounded_left || bounded_right) {
                if let Some(g) = guide {
                    let (wl, wr, p_tail) = (g.left, g.right, g.power);
                    let dk = (x[i + 1] / x[i]).ln();
                    let (a_base, mult, floor) = if abs_k >= 3. * w {
                        let a = if mid < 1. {
                            let xl = (-quoted.0).max(1.5 * w * w).max(3. * w);
                            (tail_elasticity(xl, wl) - 2.).max(p_tail - 2.)
                        } else {
                            let xr = quoted.1.max(3. * w);
                            (tail_elasticity(xr, wr) + 1.).max(2.)
                        };
                        (a, 1.5, 1e-4)
                    } else {
                        let a = if mid < 1. {
                            (tail_elasticity(abs_k, wl) - 2.).max(p_tail - 2.)
                        } else {
                            (tail_elasticity(abs_k, wr) + 1.).max(2.)
                        };
                        (a, 1.8, 1e-4)
                    };
                    let r_min = (-mult * a_base.max(0.) * dk)
                        .exp()
                        .max(floor)
                        .min(0.5 * r_upper);
                    let deficit = (inner.clone() * r_min - outer.clone()) * w;
                    // Advisory outer-wing floor: enforced wherever compatible
                    // with hard no-arbitrage constraints, and automatically
                    // dropped if binding calendar / early-exercise cuts make
                    // the combined inequalities primal infeasible.
                    qp.advisory_le(deficit, Row::default());
                }
            }
        }
    }

    pub fn solve(&self, solution: &[f64]) -> Curve {
        // Differentiate the actual price controls independently of the
        // constraints, including at the two polynomial/tail joins.
        let controls: Vec<_> = self.calls.iter().map(|r| r.eval(solution)).collect();
        Curve::build(self.axis.clone(), controls, self.put.eval(solution))
    }
}

#[derive(Clone, Debug)]
pub struct Curve {
    axis: Axis,
    controls: Vec<f64>,
    /// Local power series in u=(x-left)/interval_width.
    pub(crate) pieces: Vec<[f64; 4]>,
    pub(crate) put: f64,
    pub(crate) right: f64,
}

impl Curve {
    pub(super) fn valid_controls(&self, tol: f64) -> bool {
        // Converting to local cubics and subtracting intrinsic can round
        // the actual minimum below a control sitting at the tolerance.
        let m = measure_curve(self);
        m.all_finite
            && !m.unbounded_negative_left_tail
            && m.min_premium >= -tol
            && self
                .controls
                .iter()
                .enumerate()
                .all(|(i, &c)| c.is_finite() && c - self.axis.intrinsic(i) >= -tol)
    }

    pub(crate) fn controls(&self) -> &[f64] {
        &self.controls
    }

    pub(crate) fn from_controls(
        breakpoints: &[f64],
        controls: Vec<f64>,
        left_tail_put: f64,
        power: f64,
        rate: f64,
    ) -> Self {
        Self::build(Axis::new(breakpoints, power, rate), controls, left_tail_put)
    }

    fn build(axis: Axis, controls: Vec<f64>, put: f64) -> Self {
        let t = &axis.t;
        let slopes: Vec<_> = controls
            .windows(2)
            .enumerate()
            .map(|(i, p)| 3. * (p[1] - p[0]) / (t[i + 4] - t[i + 1]))
            .collect();
        let densities: Vec<_> = slopes
            .windows(2)
            .enumerate()
            .map(|(i, p)| 2. * (p[1] - p[0]) / (t[i + 4] - t[i + 2]))
            .collect();
        let pieces = axis
            .breaks()
            .windows(2)
            .enumerate()
            .map(|(i, p)| {
                let value = |v: &[f64], degree| {
                    axis.weights(i, p[0], degree)
                        .iter()
                        .zip(&v[i..])
                        .map(|(w, c)| w * c)
                        .sum::<f64>()
                };
                let h = p[1] - p[0];
                [
                    value(&controls, 3),
                    h * value(&slopes, 2),
                    h * h * densities[i] / 2.,
                    h * h * (densities[i + 1] - densities[i]) / 6.,
                ]
            })
            .collect();
        Curve {
            axis,
            pieces,
            put,
            right: controls[controls.len() - 1],
            controls,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_pieces(
        knots: Vec<f64>,
        pieces: Vec<[f64; 4]>,
        put: f64,
        right: f64,
        power: f64,
        rate: f64,
    ) -> Self {
        Self {
            axis: Axis::new(&knots, power, rate),
            controls: Vec::new(),
            pieces,
            put,
            right,
        }
    }

    pub(crate) fn extrapolate(&self, other: &Self, alpha: f64) -> Self {
        let controls = self
            .controls
            .iter()
            .zip(&other.controls)
            .map(|(&a, &b)| a + alpha * (b - a))
            .collect();
        let put = self.put + alpha * (other.put - self.put);
        Self::build(self.axis.clone(), controls, put)
    }

    pub fn breaks(&self) -> &[f64] {
        self.axis.breaks()
    }

    pub(crate) fn join_bounds(&self) -> (f64, f64) {
        self.axis.bounds()
    }
    pub(crate) fn tails(&self) -> (f64, f64) {
        (self.axis.power, self.axis.rate)
    }

    // Both ends must lie in a single spline span.
    pub(crate) fn restricted_piece(&self, a: f64, b: f64) -> [f64; 4] {
        let i = self.axis.span(a);
        let x = self.breaks()[i];
        let h = self.breaks()[i + 1] - x;
        restricted(self.pieces[i], (a - x) / h, (b - a) / h)
    }

    pub(crate) fn nests_within(&self, late: &Self) -> bool {
        let (l, r) = self.axis.bounds();
        let (outer_l, outer_r) = late.axis.bounds();
        let (alpha, rate) = self.tails();
        let (power, decay) = late.tails();
        0. < outer_l
            && outer_l <= l
            && l < 1.
            && 1. < r
            && r <= outer_r
            && alpha >= power
            && power > 1.
            && rate >= decay
            && decay > 0.
            && [self, late].into_iter().all(|curve| {
                curve.pieces.len() + 1 == curve.breaks().len()
                    && [curve.put, curve.right, curve.axis.power, curve.axis.rate]
                        .into_iter()
                        .all(f64::is_finite)
                    && curve
                        .breaks()
                        .windows(2)
                        .all(|p| p[0] < p[1] && p[1].is_finite())
            })
    }

    pub(crate) fn normalized_call(&self, x: f64) -> NormalizedCall {
        NormalizedCall::new(self.call(x))
    }

    pub fn call(&self, x: f64) -> f64 {
        self.eval(x, 0)
    }
    pub fn slope(&self, x: f64) -> f64 {
        self.eval(x, 1)
    }
    pub fn density(&self, x: f64) -> f64 {
        self.eval(x, 2)
    }

    fn eval(&self, x: f64, k: usize) -> f64 {
        let (l, r) = self.axis.bounds();
        if x < l {
            let p = self.axis.power;
            return match k {
                0 => 1. - x + self.put * (x / l).powf(p),
                1 => -1. + self.put * p / l * (x / l).powf(p - 1.),
                _ if self.put == 0. => 0.,
                _ => {
                    let scale = self.put.abs().ln() + p.ln() + (p - 1.).ln() - 2. * l.ln();
                    let power = if p == 2. {
                        0.
                    } else {
                        (p - 2.) * (x.ln() - l.ln())
                    };
                    (scale + power).exp().copysign(self.put)
                }
            };
        }
        if x > r {
            // Scale the premium before the second multiplication: rate² can overflow.
            let rate = self.axis.rate;
            let v = self.right * (-rate * (x - r)).exp();
            return match k {
                0 => v,
                1 => -rate * v,
                _ => (rate * v) * rate,
            };
        }
        let i = self.axis.span(x);
        let h = self.breaks()[i + 1] - self.breaks()[i];
        let u = (x - self.breaks()[i]) / h;
        let [a, b, c, d] = self.pieces[i];
        match k {
            0 => ((d * u + c) * u + b) * u + a,
            1 => ((3. * d * u + 2. * c) * u + b) / h,
            _ => (6. * d * u + 2. * c) / (h * h),
        }
    }
}

// Compose a local polynomial with u = shift + scale * t.
fn restricted([a, b, c, d]: [f64; 4], shift: f64, scale: f64) -> [f64; 4] {
    [
        ((d * shift + c) * shift + b) * shift + a,
        ((3. * d * shift + 2. * c) * shift + b) * scale,
        (3. * d * shift + c) * scale * scale,
        d * scale * scale * scale,
    ]
}

// Solve a*u² + b*u + c = 0 without subtracting near-equal roots.
// A repeated root cannot be an interior extremum of the cubic.
pub(crate) fn stationary(a: f64, b: f64, c: f64) -> [f64; 2] {
    if a == 0. {
        return if b == 0. { [0., 0.] } else { [-c / b, 0.] };
    }
    let disc = b.mul_add(b, -4. * a * c);
    if disc <= 0. {
        return [0., 0.];
    }
    let q = -0.5 * (b + disc.sqrt().copysign(b));
    [q / a, c / q]
}

fn finite(x: f64) -> Option<f64> {
    x.is_finite().then_some(x)
}

// A common binary scale preserves rounding while keeping tiny
// coefficients from vanishing in products and discriminants.
fn scaled_coefficients([a, b, c]: [f64; 3]) -> Option<[f64; 3]> {
    let peak = finite(a)?.abs().max(finite(b)?.abs()).max(finite(c)?.abs());
    if peak == 0. {
        return Some([0.; 3]);
    }
    let scale = libm::scalbn(1., libm::ilogb(peak));
    Some([a / scale, b / scale, c / scale])
}

// An overflowing quotient lies outside (0, 1) and says nothing
// about the other root. Only NaN makes a root indeterminate.
fn roots(a: f64, b: f64, c: f64) -> Option<[f64; 2]> {
    let [a, b, c] = scaled_coefficients([a, b, c])?;
    let roots = stationary(a, b, c);
    roots.iter().all(|r| !r.is_nan()).then_some(roots)
}

// Preserve relative differences between adjacent values, including when
// their individual logarithms round to the same number.
fn log_ratio(a: f64, b: f64) -> f64 {
    if (a - b).abs() <= 0.5 * b {
        ((a - b) / b).ln_1p()
    } else {
        a.ln() - b.ln()
    }
}

// The exponent is nonpositive. A product overflowing to -infinity is
// complete decay, but a subnormal factor may still scale a large amount.
fn decayed(amount: f64, exponent: f64) -> f64 {
    let factor = exponent.exp();
    if factor.is_normal() {
        amount * factor
    } else {
        (amount.abs().ln() + exponent).exp().copysign(amount)
    }
}

#[derive(Clone, Copy)]
enum Tail {
    Power { put: f64, join: f64, alpha: f64 },
    Exponential { call: f64, join: f64, rate: f64 },
}

impl Tail {
    // Keep the distance to the join in local coordinates. Rounding a
    // strike to the join first can erase most of a steep tail's decay.
    fn log_base(self, start: f64, end: f64, u: f64) -> f64 {
        let h = end - start;
        match self {
            Self::Power { join, .. } => {
                let x = if u == 1. { end } else { start + h * u };
                if u == 0. || x < 0.5 * join {
                    log_ratio(x, join)
                } else {
                    (((end - join) - h * (1. - u)) / join).ln_1p()
                }
            }
            Self::Exponential { join, .. } => {
                if u == 1. {
                    join - end
                } else {
                    (join - start) - h * u
                }
            }
        }
    }

    fn value(self, start: f64, end: f64, u: f64) -> f64 {
        match self {
            Self::Power { put, join, alpha } => {
                // Away from the join, retain exact powers without a log round trip.
                let x = if u == 1. {
                    end
                } else {
                    start + (end - start) * u
                };
                if x <= 0.5 * join {
                    let factor = (x / join).powf(alpha);
                    if factor.is_normal() {
                        return put * factor;
                    }
                }
                decayed(put, alpha * self.log_base(start, end, u))
            }
            Self::Exponential { call, rate, .. } => {
                decayed(call, rate * self.log_base(start, end, u))
            }
        }
    }

    // After dividing G' by the positive analytical slope factor, its
    // turns solve Q = w P' + (v + m u) P'' = 0. Keep P' intact here:
    // expanding Q can round a turn onto a zero of P' on steep wings.
    fn partitions(self, x: f64, h: f64, coefficients: [f64; 3]) -> Option<[[f64; 2]; 7]> {
        let [b, c, d] = scaled_coefficients(coefficients)?;
        let mut split = [[0.; 2]; 7];
        if [b, c, d] == [0.; 3] {
            return Some(split);
        }
        let (w, v, m, denom) = match self {
            Self::Power { alpha, .. } => {
                // Divide by h first, then normalize. Form w + 2m before
                // scaling to preserve the cancellation at alpha = 3.
                let start = x / h;
                let scale = (alpha - 1.).max(start).max(1.);
                (
                    (alpha - 1.) / scale,
                    -start / scale,
                    -1. / scale,
                    (alpha - 3.) / scale,
                )
            }
            Self::Exponential { rate, .. } => {
                let k = rate * h;
                if k > 1. {
                    let v = if k.is_finite() {
                        k.recip()
                    } else {
                        rate.recip() / h
                    };
                    (1., v, 0., 1.)
                } else {
                    (k, 1., 0., k)
                }
            }
        };
        let q = |u: f64| {
            let first = cubic_slope([b, c, d], u)?;
            let second = finite((6. * d).mul_add(u, 2. * c))?;
            if first == 0. {
                // Even if the reciprocal scale underflows, its sign is known.
                return (v.signum() * second).partial_cmp(&0.);
            }
            w.mul_add(first, m.mul_add(u, v) * second).partial_cmp(&0.)
        };
        // Q and P' can turn less than one ulp apart. Probe both sides
        // of each rounded vertex to catch a one-float sign change.
        let neighbors = |u| {
            [
                libm::nextafter(u, f64::NEG_INFINITY),
                u,
                libm::nextafter(u, f64::INFINITY),
            ]
        };
        let mut points = [0.; 6];
        if d != 0. {
            let p_vertex = -c / (3. * d);
            points[..3].copy_from_slice(&neighbors(p_vertex));
            if denom != 0. {
                // Keep the small vertex displacement separate. For a distant
                // P' vertex use the coefficient form to avoid cancellation.
                let vertex = if p_vertex.abs() <= 2. {
                    p_vertex - m.mul_add(p_vertex, v) / denom
                } else {
                    -c.mul_add(w + m, 3. * d * v) / (3. * d) / denom
                };
                points[3..].copy_from_slice(&neighbors(vertex));
            }
            points.sort_unstable_by(f64::total_cmp);
        }
        let (mut lo, mut left) = (0., q(0.)?);
        for (pair, hi) in split.iter_mut().zip(points.into_iter().chain([1.])) {
            if !(hi > lo && hi <= 1.) {
                continue;
            }
            let right = q(hi)?;
            if left != right {
                // Approach a zero at a boundary from the nonzero side.
                let sign = if left.is_eq() { right.reverse() } else { left };
                *pair = bisect(lo, hi, sign, q)?;
            }
            (lo, left) = (hi, right);
        }
        Some(split)
    }
}

// Compensated Horner evaluation of P'. Near a double root even the
// rounding of the inner multiply-add can reverse the slope. Recover
// the product residual and the sum residual (TwoSum) before scaling.
fn cubic_slope([b, c, d]: [f64; 3], u: f64) -> Option<f64> {
    let a = 3. * d;
    let product = a * u;
    let sum = product + 2. * c;
    let shift = sum - product;
    let error = (product - (sum - shift)) + (2. * c - shift) + a.mul_add(u, -product);
    finite(error.mul_add(u, sum.mul_add(u, b)))
}

// A steep tail can decay across the final pair of adjacent floats.
// Retain both candidates when no representable midpoint remains.
fn bisect(
    mut lo: f64,
    mut hi: f64,
    left: Ordering,
    slope: impl Fn(f64) -> Option<Ordering>,
) -> Option<[f64; 2]> {
    loop {
        let mid = lo.midpoint(hi);
        if mid == lo || mid == hi {
            return Some([lo, hi]);
        }
        let value = slope(mid)?;
        if value.is_eq() {
            return Some([mid; 2]);
        }
        if value == left {
            lo = mid;
        } else {
            hi = mid;
        }
    }
}

fn mixed_gaps(
    tail: Tail,
    x: f64,
    end: f64,
    late: [f64; 4],
    mut record: impl FnMut((f64, f64)),
) -> Option<()> {
    let h = end - x;
    let [mut a, mut b, c, d] = late;
    // The analytical slope is amplitude * exp(scale + power * log_base).
    // Compare magnitudes in log space so neither rate*h overflow nor a
    // vanishing premium can erase a sign change.
    let (amplitude, scale, power) = match tail {
        Tail::Power { put, join, alpha } => {
            a -= 1. - x;
            b += h;
            (put, alpha.ln() + (h / join).ln(), alpha - 1.)
        }
        Tail::Exponential { call, rate, .. } => (-call, rate.ln() + h.ln(), rate),
    };
    let gap = |u| {
        let strike = if u == 1. { end } else { x + h * u };
        let v = tail.value(x, end, u);
        Some((strike, finite(v - (((d * u + c) * u + b) * u + a))?))
    };
    let slope = |u| {
        let p = cubic_slope([b, c, d], u)?;
        if amplitude == 0. || p == 0. || amplitude.is_sign_positive() != p.is_sign_positive() {
            return amplitude.partial_cmp(&p);
        }
        let ratio = log_ratio(amplitude.abs(), p.abs()) + scale + power * tail.log_base(x, end, u);
        (amplitude.signum() * ratio).partial_cmp(&0.)
    };
    let split = tail.partitions(x, h, [b, c, d])?;
    record(gap(0.)?);
    let (mut lo, mut left) = (0., slope(0.)?);
    for hi in split
        .into_iter()
        .flatten()
        .filter(|&u| u > 0. && u < 1.)
        .chain([1.])
    {
        let right = slope(hi)?;
        if !left.is_eq() && right == left.reverse() {
            for u in bisect(lo, hi, left, slope)? {
                record(gap(u)?);
            }
        }
        record(gap(hi)?);
        (lo, left) = (hi, right);
    }
    Some(())
}

/// Check both sides of every join, including analytical premiums that
/// may differ from the polynomial endpoint by a solver residual.
/// Return the largest gap per strike above a finite, nonnegative tolerance,
/// or a single NaN pair if separation cannot be certified.
pub fn violations(early: &Curve, late: &Curve, tol: f64) -> Vec<(f64, f64)> {
    calendar_cuts(early, late, tol).unwrap_or_else(|| vec![(f64::NAN, f64::NAN)])
}

fn calendar_cuts(early: &Curve, late: &Curve, tol: f64) -> Option<Vec<(f64, f64)>> {
    let (l, r) = early.axis.bounds();
    let (outer_l, outer_r) = late.axis.bounds();
    let (alpha, rate) = early.tails();
    if !early.nests_within(late) || !tol.is_finite() || tol < 0. {
        return None;
    }
    let left = Tail::Power {
        put: early.put,
        join: l,
        alpha,
    };
    let right = Tail::Exponential {
        call: early.right,
        join: r,
        rate,
    };
    let mut cuts = Vec::new();
    let mut record = |(x, gap): (f64, f64)| {
        if gap > tol {
            cuts.push((x, gap));
        }
    };
    // In outward distance t = log(join/x) or x-join, the gap is
    // A exp(-fast t) - B exp(-slow t). Any positive maximum is at
    // the join unless both premiums are negative (solver residuals).
    for (tail, join, fast, b, slow) in [
        (left, outer_l, alpha, late.put, late.axis.power),
        (right, outer_r, rate, late.right, late.axis.rate),
    ] {
        let a = finite(tail.value(join, join, 0.))?;
        record((join, finite(a - b)?));
        if a >= 0. || b >= 0. || fast == slow {
            continue;
        }
        let log = log_ratio(-a, -b) + log_ratio(fast, slow);
        if log <= 0. {
            continue;
        }
        let delta = fast - slow;
        let gap = decayed(-b, -log * (slow / delta)) * (delta / fast);
        if gap > tol {
            let t = finite(log / delta)?;
            let x = match tail {
                Tail::Power { .. } => join * (-t).exp(),
                Tail::Exponential { .. } => finite(join + t)?,
            };
            if x == 0. {
                return None;
            }
            record((x, gap));
        }
    }

    let mut grid = early.breaks().to_vec();
    grid.extend_from_slice(late.breaks());
    grid.sort_unstable_by(f64::total_cmp);
    grid.dedup();
    for p in grid.windows(2) {
        let later = late.restricted_piece(p[0], p[1]);
        if p[1] <= l || p[0] >= r {
            let tail = if p[1] <= l { left } else { right };
            mixed_gaps(tail, p[0], p[1], later, &mut record)?;
            continue;
        }
        let earlier = early.restricted_piece(p[0], p[1]);
        let [a, b, c, d] = array::from_fn(|i| earlier[i] - later[i]);
        record((p[0], finite(a)?));
        for u in roots(3. * d, 2. * c, b)?
            .into_iter()
            .filter(|u| *u > 0. && *u < 1.)
            .chain([1.])
        {
            let value = finite(((d * u + c) * u + b) * u + a)?;
            let x = if u == 1. {
                p[1]
            } else {
                p[0] + (p[1] - p[0]) * u
            };
            record((x, value));
        }
    }
    cuts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(b.1.total_cmp(&a.1)));
    cuts.dedup_by(|a, b| a.0 == b.0);
    Some(cuts)
}

#[cfg(test)]
mod tests;
