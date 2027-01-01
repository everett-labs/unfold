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

//! Clamped cubic calls on K/F. The second derivative interpolates its
//! knot values linearly, so a single inequality per knot covers all K.

use std::array;
use std::cmp::Ordering;

use crate::ir::prices::NormalizedCall;

pub(crate) const DEFAULT_SHAPE_TOLERANCE: f64 = 1e-6;

/// Differentiation amplifies small price errors. Use the same boundary
/// as the shape audit for knot densities, before any interpolation or
/// integration. Tail premiums use the tighter price boundary instead.
pub(crate) fn resolve_density(value: f64) -> f64 {
    if (-DEFAULT_SHAPE_TOLERANCE..0.0).contains(&value) {
        0.0
    } else {
        value
    }
}

pub(crate) fn valid_width(width: f64) -> bool {
    width.is_finite() && width > 0. && (4. * width).exp().is_finite()
}

/// Check both sides of every join, including analytical premiums that
/// may differ from the polynomial endpoint by a solver residual.
/// Return the largest gap per strike above a finite, nonnegative tolerance,
/// or a single NaN pair if separation cannot be certified.
pub(crate) fn violations(early: &CallSpline, late: &CallSpline, tol: f64) -> Vec<(f64, f64)> {
    calendar_cuts(early, late, tol).unwrap_or_else(|| vec![(f64::NAN, f64::NAN)])
}

#[derive(Debug, Clone)]
pub(crate) struct ExpirySpline {
    pub(crate) curve: CallSpline,
    pub(crate) width: f64,
    pub(crate) quoted_strike_range: Option<(f64, f64)>,
}

pub(crate) struct SplineSolution {
    pub(crate) slices: Vec<ExpirySpline>,
}

#[derive(Clone, Debug)]
pub(crate) struct Axis {
    t: Vec<f64>,
    power: f64,
    rate: f64,
}

impl Axis {
    pub(crate) fn new(knots: &[f64], power: f64, rate: f64) -> Self {
        let mut t = vec![knots[0]; 3];
        t.extend_from_slice(knots);
        t.extend([knots[knots.len() - 1]; 3]);
        Self { t, power, rate }
    }

    pub(crate) fn knots(&self) -> &[f64] {
        &self.t
    }

    pub(crate) fn power(&self) -> f64 {
        self.power
    }

    pub(crate) fn rate(&self) -> f64 {
        self.rate
    }

    pub(crate) fn breaks(&self) -> &[f64] {
        &self.t[3..self.t.len() - 3]
    }

    pub(crate) fn bounds(&self) -> (f64, f64) {
        (self.t[0], self.t[self.t.len() - 1])
    }

    // Greville abscissae reproduce the affine call-put difference exactly.
    pub(crate) fn intrinsic(&self, i: usize) -> f64 {
        let x = self.t[i + 1..=i + 3].iter().sum::<f64>() / 3.;
        (1. - x).max(0.)
    }

    pub(crate) fn span(&self, x: f64) -> usize {
        let b = self.breaks();
        b[1..b.len() - 1].partition_point(|&u| u <= x)
    }

    // Nonzero B-splines on interval i use consecutive controls starting
    // at i. Differentiation removes one repeated knot at either end.
    pub(crate) fn weights(&self, i: usize, x: f64, degree: usize) -> [f64; 4] {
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

/// Differentiate the actual price polynomials and integrate the raw
/// density. Using the query CDF here would hide mass and convexity errors.
pub(crate) struct SplineMeasurement {
    pub(crate) all_finite: bool,
    pub(crate) unbounded_negative_left_tail: bool,
    pub(crate) join_price_error: f64,
    pub(crate) join_slope_error: f64,
    pub(crate) join_density_error: f64,
    pub(crate) min_premium: f64,
    pub(crate) min_slope: f64,
    pub(crate) max_slope: f64,
    pub(crate) min_density: f64,
    pub(crate) mass: f64,
    pub(crate) mean: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct CallSpline {
    axis: Axis,
    controls: Vec<f64>,
    /// Local power series in u=(x-left)/interval_width.
    pub(crate) pieces: Vec<[f64; 4]>,
    pub(crate) put: f64,
    pub(crate) right: f64,
}

impl CallSpline {
    pub(crate) fn measure(&self) -> SplineMeasurement {
        let mut all_finite = true;
        let mut join_price_error = 0.0_f64;
        let mut join_slope_error = 0.0_f64;
        let mut join_density_error = 0.0_f64;
        let mut min_premium = 0.0_f64;
        let mut min_slope = -1.0_f64;
        let mut max_slope = 0.0_f64;
        let mut min_density = f64::INFINITY;
        let grid = self.breaks();
        let (l, r) = (grid[0], grid[grid.len() - 1]);
        let (power, rate) = self.tails();
        let left = power * self.put / l;
        // CallSpline::eval multiplies the decayed premium by rate twice in this
        // order. Finiteness at the join bounds both products everywhere to its right.
        let right = rate * self.right;
        let mut mass = left + right;
        let mut mean = (power - 1.0) * self.put + self.right * (1.0 + rate * r);

        // The power-law put and exponential call have monotone derivatives
        // outside the joins, so their extrema are at the joins or limits.
        // For power below two, x^(power - 2) diverges at zero. Even a
        // negative put within solver tolerance makes density unbounded below.
        let unbounded_negative_left_tail = power < 2. && self.put < 0.;
        // The grid straddles the forward. The smallest tail premiums
        // are therefore attained at the joins or at the zero limits.
        min_premium = min_premium.min(self.put).min(self.right);
        let tails = [
            (l, 1.0 - l + self.put, left - 1.0, left * (power - 1.0) / l),
            (r, self.right, -right, rate * right),
        ];
        for (x, call, slope, density) in tails {
            all_finite &= [call, slope, density].into_iter().all(f64::is_finite);
            let error = |a: f64, b: f64| {
                let delta = (a - b).abs();
                if delta.is_finite() {
                    delta
                } else {
                    f64::INFINITY
                }
            };
            join_price_error = join_price_error.max(error(self.call(x), call));
            join_slope_error = join_slope_error.max(error(self.slope(x), slope));
            join_density_error = join_density_error.max(error(self.density(x), density));
            min_slope = min_slope.min(slope);
            max_slope = max_slope.max(slope);
            min_density = min_density.min(density);
        }

        for (knots, &[a, b, c, d]) in grid.windows(2).zip(&self.pieces) {
            let h = knots[1] - knots[0];
            let f0 = 2.0 * c / (h * h);
            let f1 = (2.0 * c + 6.0 * d) / (h * h);
            all_finite &= f0.is_finite() && f1.is_finite();
            // Slopes within tolerance can still let time value dip below
            // zero between knots. Check extrema of call and parity put.
            for u in [0.0, 1.0].into_iter().chain(
                [b, b + h]
                    .into_iter()
                    .flat_map(|s| stationary(3.0 * d, 2.0 * c, s))
                    .filter(|&u| u > 0.0 && u < 1.0),
            ) {
                let call = ((d * u + c) * u + b) * u + a;
                let put = call - (1.0 - (knots[0] + h * u));
                all_finite &= call.is_finite() && put.is_finite();
                min_premium = min_premium.min(call).min(put);
            }
            min_density = min_density.min(f0).min(f1);
            // A quadratic slope can turn only at a zero of the linear density.
            let turn = if d == 0.0 {
                None
            } else {
                let u = -c / (3.0 * d);
                (u > 0.0 && u < 1.0).then_some(u)
            };
            for u in [0.0, 1.0].into_iter().chain(turn) {
                let slope = (b + (2.0 * c + 3.0 * d * u) * u) / h;
                all_finite &= slope.is_finite();
                min_slope = min_slope.min(slope);
                max_slope = max_slope.max(slope);
            }
            let area = h * (f0 + f1) / 2.0;
            mass += area;
            mean += knots[0] * area + h * h * (f0 + 2.0 * f1) / 6.0;
        }
        SplineMeasurement {
            all_finite,
            unbounded_negative_left_tail,
            join_price_error,
            join_slope_error,
            join_density_error,
            min_premium,
            min_slope,
            max_slope,
            min_density,
            mass,
            mean,
        }
    }

    pub(crate) fn valid_controls(&self, tol: f64) -> bool {
        // Converting to local cubics and subtracting intrinsic can round
        // the actual minimum below a control sitting at the tolerance.
        let m = self.measure();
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

    pub(crate) fn build(axis: Axis, controls: Vec<f64>, put: f64) -> Self {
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
        CallSpline {
            axis,
            pieces,
            put,
            right: controls[controls.len() - 1],
            controls,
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

    pub(crate) fn breaks(&self) -> &[f64] {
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

    pub(crate) fn call(&self, x: f64) -> f64 {
        self.eval(x, 0)
    }

    pub(crate) fn slope(&self, x: f64) -> f64 {
        self.eval(x, 1)
    }

    pub(crate) fn density(&self, x: f64) -> f64 {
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
fn stationary(a: f64, b: f64, c: f64) -> [f64; 2] {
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

fn calendar_cuts(early: &CallSpline, late: &CallSpline, tol: f64) -> Option<Vec<(f64, f64)>> {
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
