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

//! Linear QP basis over clamped cubic call spline controls and analytic wing joins.

use std::f64::consts::PI;

use unfold_math::log_ratio;
use unfold_math::smoothstep;

use crate::calibrate::grid::tail_elasticity;
use crate::calibrate::qp::COEFFICIENT_LIMIT;
use crate::calibrate::qp::Qp;
use crate::calibrate::qp::Row;
use crate::calibrate::quotes::LocalWidth;
use crate::ir::spline::Axis;
use crate::ir::spline::CallSpline;

#[derive(Clone, Copy)]
pub(super) struct WingGuide {
    pub(super) left: f64,
    pub(super) right: f64,
    pub(super) power: f64,
    pub(super) grade: f64,
    pub(super) coarse: bool,
}

#[derive(Clone, Debug)]
pub(super) struct Basis {
    axis: Axis,
    calls: Vec<Row>,
    densities: Vec<Row>,
    put: Row,
    left_margin: f64,
    left_min_density: f64,
    right_min_density: f64,
}

impl Basis {
    pub(super) fn new(qp: &mut Qp, knots: Vec<f64>, power: f64, rate: f64) -> Self {
        Self::build(qp, knots, power, rate, None, 0.)
    }

    pub(super) fn probe_like(qp: &mut Qp, curve: &CallSpline) -> Self {
        let (power, rate) = curve.tails();
        Self::new(qp, curve.breaks().to_vec(), power, rate)
    }

    // Express deviations from the pilot in ticks. This removes the large
    // constant premium and keeps quote sensitivities near one even when
    // a tick is a tiny fraction of the forward.
    pub(super) fn around(qp: &mut Qp, pilot: &CallSpline, tick: f64, margin: f64) -> Self {
        let (power, rate) = pilot.tails();
        Self::build(
            qp,
            pilot.breaks().to_vec(),
            power,
            rate,
            Some((pilot, tick)),
            margin,
        )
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

    pub(super) fn call(&self, x: f64) -> Row {
        let (l, r) = self.axis.bounds();
        if x < l {
            return Row::constant(1. - x) + self.put.clone() * (x / l).powf(self.axis.power());
        }
        if x > r {
            return self.calls[self.calls.len() - 1].clone() * (-self.axis.rate() * (x - r)).exp();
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
    pub(super) fn regularize(&self, qp: &mut Qp, local: &LocalWidth, r2: f64, r0: f64) {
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
                    (0.75 * self.axis.rate() * w).max(0.05)
                } else if bounded_left {
                    0.05
                } else {
                    (0.75 * (self.axis.power() - 2.).max(0.) * w / mid).max(0.30)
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
                    let dk = log_ratio(x[i + 1], x[i]);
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

    pub(super) fn solve(&self, solution: &[f64]) -> CallSpline {
        // Differentiate the actual price controls independently of the
        // constraints, including at the two polynomial/tail joins.
        let controls: Vec<_> = self.calls.iter().map(|r| r.eval(solution)).collect();
        CallSpline::build(self.axis.clone(), controls, self.put.eval(solution))
    }

    fn build(
        qp: &mut Qp,
        knots: Vec<f64>,
        power: f64,
        rate: f64,
        reference: Option<(&CallSpline, f64)>,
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
            (3..n - 1)
                .map(|i| control(pilot.map_or_else(|| axis.intrinsic(i), |p| p.controls()[i]))),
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

        let t = axis.knots();
        let slopes = calls
            .windows(2)
            .enumerate()
            .map(|(i, p)| (p[1].clone() - p[0].clone()) * (3. / (t[i + 4] - t[i + 1])))
            .collect::<Vec<_>>();
        let mut densities = vec![fl];
        densities.extend(
            (1..n - 1).map(|i| {
                (slopes[i + 1].clone() - slopes[i].clone()) * (2. / (t[i + 4] - t[i + 2]))
            }),
        );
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
}

#[cfg(test)]
mod tests;
