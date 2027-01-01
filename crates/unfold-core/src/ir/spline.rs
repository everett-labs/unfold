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

use crate::ir::prices::NormalizedCall;

#[derive(Debug, Clone)]
pub(crate) struct ExpirySpline {
    pub(crate) curve: CallSpline,
    pub(crate) width: f64,
    pub(crate) quoted_strike_range: Option<(f64, f64)>,
}

impl ExpirySpline {
    pub(crate) fn valid_width(width: f64) -> bool {
        width.is_finite() && width > 0. && (4. * width).exp().is_finite()
    }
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
    pub(crate) fn controls(&self) -> &[f64] {
        &self.controls
    }

    pub(crate) fn control_intrinsic(&self, i: usize) -> f64 {
        self.axis.intrinsic(i)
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
        // Compose the local polynomial with u = shift + scale * t.
        let shift = (a - x) / h;
        let scale = (b - a) / h;
        let [a, b, c, d] = self.pieces[i];
        [
            ((d * shift + c) * shift + b) * shift + a,
            ((3. * d * shift + 2. * c) * shift + b) * scale,
            (3. * d * shift + c) * scale * scale,
            d * scale * scale * scale,
        ]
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn singular_left_power_scales_before_overflow() {
        let curve = |put| CallSpline::from_pieces(vec![0.5, 1.5], vec![[0.; 4]], put, 0., 1.01, 4.);
        let x = 5e-321;
        assert_eq!(curve(0.).density(x), 0.);
        // Split x^-0.99 into a bounded power and a ratio of similar small numbers.
        let expected = 1.01 * 0.01 * (1e-320 / x) * (x / 0.5_f64).powf(0.01) / 0.5;
        assert!((curve(1e-320).density(x) / expected - 1.).abs() < 1e-12);
    }

    #[test]
    fn tiny_right_premium_keeps_density_finite() {
        let curve = CallSpline::from_pieces(vec![0.5, 1.5], vec![[0.; 4]], 0., 1e-320, 2., 1e155);
        assert!(curve.density(2.).is_finite());
    }
}
