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
use super::qp::Qp;
use super::qp::Row;
use super::quotes::LocalWidth;
use crate::prices::NormalizedCall;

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
        assert!(n >= 5 && knots[0] > 0. && knots.windows(2).all(|p| p[0] < p[1]));
        assert!(power > 1. && rate > 0.);
        let (l, r) = (knots[0], knots[n - 1]);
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
        let put_unit = if margin > 0. {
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
        // Greville abscissae reproduce the affine intrinsic wing exactly.
        calls.extend((3..n - 1).map(|i| {
            let x = axis.t[i + 1..=i + 3].iter().sum::<f64>() / 3.;
            control(pilot.map_or((1. - x).max(0.), |p| p.controls[i]))
        }));
        let call = control(pilot.map_or(0., |p| p.right));
        let hr = r - knots[n - 2];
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
        // Reserve at most a quarter of each tail's slope budget. The
        // right call is bounded by both unit prepaid and unit delta.
        let left_margin = (margin * (put_unit / unit))
            .min(0.25 * l / power / (1. + (power - 1.) * hl / (2. * l)));
        let right_margin = margin.min(0.25 / (rate * (1. + rate * hr / 2.)).max(1.));
        qp.nonnegative(put.clone() - Row::constant(left_margin), min_norm);
        qp.le(put.clone(), Row::constant(l / power));
        qp.nonnegative(
            calls.last().unwrap().clone() - Row::constant(right_margin),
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
        }
    }

    pub fn call(&self, x: f64) -> Row {
        let (l, r) = self.axis.bounds();
        if x < l {
            return Row::constant(1. - x) + self.put.clone() * (x / l).powf(self.axis.power);
        }
        if x > r {
            return self.calls.last().unwrap().clone() * (-self.axis.rate * (x - r)).exp();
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
                let target = (-0.5 * z * z).exp() / ((2. * std::f64::consts::PI).sqrt() * x[i]);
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
            (-0.5 * z * z).exp() / ((2. * std::f64::consts::PI).sqrt() * k) * (w / width)
        };
        // Two-point Gauss-Legendre nodes on [0, 1] integrate squared error of
        // the piecewise-linear density exactly without a midpoint sawtooth nullspace.
        const GAUSS_HI: f64 = 0.5 + 0.288_675_134_594_812_9;
        const GAUSS_LO: f64 = 1. - GAUSS_HI;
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
                let high_vol = crate::interpolation::smoothstep(w, 0.9, 1.1);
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
            let excess = (outer.clone() - inner.clone() * r_upper) * w;
            if is_outer || i == 0 || i + 2 == x.len() {
                qp.le(excess, Row::default());
            } else if distance > 0. {
                qp.wing_penalty(excess, (distance / 0.005).powi(2) / delta);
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
                            (super::grid::tail_elasticity(xl, wl) - 2.).max(p_tail - 2.)
                        } else {
                            let xr = quoted.1.max(3. * w);
                            (super::grid::tail_elasticity(xr, wr) + 1.).max(2.)
                        };
                        (a, 1.5, 1e-4)
                    } else {
                        let a = if mid < 1. {
                            (super::grid::tail_elasticity(abs_k, wl) - 2.).max(p_tail - 2.)
                        } else {
                            (super::grid::tail_elasticity(abs_k, wr) + 1.).max(2.)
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
            right: *controls.last().unwrap(),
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
    pub(crate) fn tails(&self) -> (f64, f64) {
        (self.axis.power, self.axis.rate)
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

/// All violating stationary points and knots in one pass.
/// Since both normalized tails have identical shape and joins, each
/// tail difference is monotone from the common limit zero to its join.
pub fn violations(early: &Curve, late: &Curve, tol: f64) -> Vec<(f64, f64)> {
    if early.axis.bounds() != late.axis.bounds() || early.tails() != late.tails() {
        return vec![(f64::NAN, f64::NAN)];
    }
    let mut grid = early.breaks().to_vec();
    grid.extend_from_slice(late.breaks());
    grid.sort_unstable_by(f64::total_cmp);
    grid.dedup();
    let put = early.put - late.put;
    let right = early.right - late.right;
    if !put.is_finite() || !right.is_finite() {
        return vec![(f64::NAN, f64::NAN)];
    }
    let mut cuts = Vec::new();
    for (i, p) in grid.windows(2).enumerate() {
        let local = |c: &Curve| {
            let i = c.axis.span(p[0]);
            let x = c.breaks()[i];
            let h = c.breaks()[i + 1] - x;
            restricted(c.pieces[i], (p[0] - x) / h, (p[1] - p[0]) / h)
        };
        let early = local(early);
        let late = local(late);
        let gap: [f64; 4] = std::array::from_fn(|i| early[i] - late[i]);
        if gap.iter().any(|v| !v.is_finite()) {
            return vec![(f64::NAN, f64::NAN)];
        }
        let [a, b, c, d] = gap;
        if i == 0 && a.max(put) > tol {
            cuts.push((grid[0], a.max(put)));
        }
        for u in stationary(3. * d, 2. * c, b)
            .into_iter()
            .filter(|u| *u > 0. && *u < 1.)
            .chain([1.])
        {
            let value = ((d * u + c) * u + b) * u + a;
            let value = if i + 2 == grid.len() && u == 1. {
                value.max(right)
            } else {
                value
            };
            if !value.is_finite() {
                return vec![(f64::NAN, f64::NAN)];
            }
            if value > tol {
                let x = if u == 1. {
                    p[1]
                } else {
                    p[0] + (p[1] - p[0]) * u
                };
                cuts.push((x, value));
            }
        }
    }
    cuts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn singular_left_power_scales_before_overflow() {
        let curve = |put| Curve::from_pieces(vec![0.5, 1.5], vec![[0.; 4]], put, 0., 1.01, 4.);
        let x = 5e-321;
        assert_eq!(curve(0.).density(x), 0.);
        // Split x^-0.99 into a bounded power and a ratio of similar small numbers.
        let expected = 1.01 * 0.01 * (1e-320 / x) * (x / 0.5_f64).powf(0.01) / 0.5;
        assert!((curve(1e-320).density(x) / expected - 1.).abs() < 1e-12);
    }

    #[test]
    fn tiny_right_premium_keeps_density_finite() {
        let curve = Curve::from_pieces(vec![0.5, 1.5], vec![[0.; 4]], 0., 1e-320, 2., 1e155);
        assert!(curve.density(2.).is_finite());
    }

    #[test]
    fn wing_guide_enforces_outer_floor_only_when_wing_is_quoted() -> crate::Result<()> {
        let w = 0.15;
        let knots: Vec<f64> = (-6..=6).map(|k| (k as f64 * 0.6 * w).exp()).collect();
        let local = LocalWidth::flat(w);
        let guide = WingGuide {
            left: w,
            right: w,
            power: 6.0,
            grade: 1.0,
            coarse: false,
        };
        let solve_with_quoted = |quoted: (f64, f64)| -> crate::Result<Curve> {
            let mut pilot_qp = Qp::default();
            let pilot_basis = Basis::new(&mut pilot_qp, knots.clone(), 6.0, 6.0);
            pilot_basis.regularize(&mut pilot_qp, &local, 0.05, 0.002);
            let (psol, _) = pilot_qp.solve(1e-10)?;
            let pilot = pilot_basis.solve(&psol);

            let mut qp = Qp::default();
            let basis = Basis::around(&mut qp, &pilot, 1e-4, 0.);
            basis.regularize(&mut qp, &local, 0.05, 0.002);
            basis.density_smooth(&mut qp, &local, 0.1, quoted, Some(guide));
            // Push outer right-wing call price down to test whether the
            // advisory outer lower-bound deficit prevents a density cliff to zero.
            let x_mid = (1.5 * w).exp();
            let c_mid = crate::black::normalized_call_from_w(x_mid, w * w);
            qp.penalty((basis.call(x_mid) - Row::constant(c_mid)) * 1e3, 1.0);
            qp.penalty(basis.call(*knots.last().unwrap()) * 1e4, 1.0);
            let (sol, _) = qp.solve(1e-10)?;
            Ok(basis.solve(&sol))
        };

        // Quoted right wing (> w): outer deficit prevents the far right tail from collapsing to 0.
        let quoted_curve = solve_with_quoted((-1.8 * w, 1.8 * w))?;
        let far_right = *knots.last().unwrap();
        let inner_right = knots[knots.len() - 3];
        assert!(
            quoted_curve.density(far_right) > 1e-8 * quoted_curve.density(inner_right),
            "expected WingGuide outer floor to keep quoted wing density positive: far={}, inner={}",
            quoted_curve.density(far_right),
            quoted_curve.density(inner_right)
        );
        // Unquoted right wing (<= w): outer deficit is inactive so the harsh upper
        // penalty can drive the unquoted outer tail arbitrarily close to zero.
        let unquoted_curve = solve_with_quoted((-0.5 * w, 0.5 * w))?;
        assert!(
            unquoted_curve.density(far_right) < 0.25 * quoted_curve.density(far_right),
            "unquoted wing should not inherit quoted-wing outer floor: unquoted={}, quoted={}",
            unquoted_curve.density(far_right),
            quoted_curve.density(far_right)
        );
        Ok(())
    }

    #[test]
    fn wing_guide_yields_to_hard_calendar_cut_without_infeasibility() -> crate::Result<()> {
        // Two expiries sharing a wide delivery grid where a hard outer-wing
        // density floor on the earlier expiry conflicts with a hard calendar
        // cut capping its outer call price below the later expiry.
        let w = 0.06;
        let knots: Vec<f64> = (-6..=10).map(|k| (k as f64 * 0.6 * w).exp()).collect();
        let local = LocalWidth::flat(w);
        let guide = WingGuide {
            left: w,
            right: w,
            power: 4.0,
            grade: 1.0,
            coarse: false,
        };
        let mut pilot_qp = Qp::default();
        let pilot_basis = Basis::new(&mut pilot_qp, knots.clone(), 4.0, 4.0);
        pilot_basis.regularize(&mut pilot_qp, &local, 0.05, 0.002);
        let (psol, _) = pilot_qp.solve(1e-10)?;
        let pilot = pilot_basis.solve(&psol);

        let mut qp = Qp::default();
        let basis = Basis::around(&mut qp, &pilot, 1e-4, 0.);
        basis.regularize(&mut qp, &local, 0.05, 0.002);
        basis.density_smooth(&mut qp, &local, 0.1, (-2.4 * w, 2.4 * w), Some(guide));
        // Anchor positive time value at the outer edge of the quoted core
        // while imposing a hard upper bound at the next outer knot (emulating
        // a binding calendar / early-exercise cut). A hard outer-wing density
        // floor (`outer >= inner * r_min`) conflicts with this bound and goes
        // PrimalInfeasible, whereas the advisory inequality yields cleanly.
        let x_edge = (2.4 * w).exp();
        let c_edge = crate::black::normalized_call_from_w(x_edge, w * w);
        qp.le(Row::constant(c_edge), basis.call(x_edge));
        let x_far = (3.6 * w).exp();
        qp.le(basis.call(x_far), Row::constant(1e-12));

        let (sol, _) = qp.solve(1e-10)?;
        let curve = basis.solve(&sol);
        assert!(
            curve.call(x_far) <= 1e-7,
            "hard upper calendar bound must hold: call({x_far:.4}) = {}",
            curve.call(x_far)
        );
        assert!(
            curve.call(x_edge) >= c_edge - 1e-7,
            "quoted edge lower bound must hold: call({x_edge:.4}) = {} < {c_edge}",
            curve.call(x_edge)
        );
        Ok(())
    }
}
