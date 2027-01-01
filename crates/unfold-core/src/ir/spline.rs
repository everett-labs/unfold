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

/// Call spline, width and quoted strike range for one expiry.
#[derive(Debug, Clone)]
pub(crate) struct ExpirySpline {
    pub(crate) curve: CallSpline,
    pub(crate) width: f64,
    pub(crate) quoted_strike_range: Option<(f64, f64)>,
}

impl ExpirySpline {
    pub(crate) fn valid_width(width: f64) -> bool {
        width.is_finite() && width > 0.0 && (4.0 * width).exp().is_finite()
    }
}

/// Clamped cubic call curve on K/F with power and exponential tails.
#[derive(Debug, Clone)]
pub(crate) struct CallSpline {
    axis: Axis,
    controls: Vec<f64>,
    /// Local cubic coefficients in u = (x − left) / interval width.
    pub(crate) pieces: Vec<[f64; 4]>,
    pub(crate) put: f64,
    pub(crate) right: f64,
}

impl CallSpline {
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
        debug_assert_eq!(controls.len(), axis.breaks().len() + 2);

        let t = &axis.t;
        let slopes: Vec<_> = controls
            .windows(2)
            .enumerate()
            .map(|(i, p)| 3.0 * (p[1] - p[0]) / (t[i + 4] - t[i + 1]))
            .collect();

        let densities: Vec<_> = slopes
            .windows(2)
            .enumerate()
            .map(|(i, p)| 2.0 * (p[1] - p[0]) / (t[i + 4] - t[i + 2]))
            .collect();

        let pieces = axis
            .breaks()
            .windows(2)
            .enumerate()
            .map(|(i, p)| {
                let h = p[1] - p[0];
                [
                    axis.basis_dot(i, p[0], 3, &controls),
                    h * axis.basis_dot(i, p[0], 2, &slopes),
                    h * h * densities[i] / 2.0,
                    h * h * (densities[i + 1] - densities[i]) / 6.0,
                ]
            })
            .collect();

        Self {
            axis,
            pieces,
            put,
            right: controls[controls.len() - 1],
            controls,
        }
    }

    pub(crate) fn call(&self, x: f64) -> f64 {
        self.eval(x, Derivative::Value)
    }

    pub(crate) fn slope(&self, x: f64) -> f64 {
        self.eval(x, Derivative::Slope)
    }

    pub(crate) fn density(&self, x: f64) -> f64 {
        self.eval(x, Derivative::Density)
    }

    pub(crate) fn breaks(&self) -> &[f64] {
        self.axis.breaks()
    }

    pub(crate) fn span(&self, x: f64) -> usize {
        self.axis.span(x)
    }

    pub(crate) fn join_bounds(&self) -> (f64, f64) {
        self.axis.bounds()
    }

    pub(crate) fn tails(&self) -> (f64, f64) {
        (self.axis.power, self.axis.rate)
    }

    pub(crate) fn controls(&self) -> &[f64] {
        &self.controls
    }

    pub(crate) fn control_intrinsic(&self, i: usize) -> f64 {
        self.axis.intrinsic(i)
    }

    fn eval(&self, x: f64, order: Derivative) -> f64 {
        let (left, right) = self.axis.bounds();
        if x < left {
            self.eval_left_tail(x, left, order)
        } else if x > right {
            self.eval_right_tail(x, right, order)
        } else {
            self.eval_interior(x, order)
        }
    }

    fn eval_left_tail(&self, x: f64, left: f64, order: Derivative) -> f64 {
        let p = self.axis.power;
        match order {
            Derivative::Value => 1.0 - x + self.put * (x / left).powf(p),
            Derivative::Slope => -1.0 + self.put * p / left * (x / left).powf(p - 1.0),
            Derivative::Density if self.put == 0.0 => 0.0,
            Derivative::Density => {
                let scale = self.put.abs().ln() + p.ln() + (p - 1.0).ln() - 2.0 * left.ln();
                let power = if p == 2.0 {
                    0.0
                } else {
                    (p - 2.0) * (x.ln() - left.ln())
                };
                (scale + power).exp().copysign(self.put)
            }
        }
    }

    fn eval_right_tail(&self, x: f64, right: f64, order: Derivative) -> f64 {
        let rate = self.axis.rate;
        let value = self.right * (-rate * (x - right)).exp();
        match order {
            Derivative::Value => value,
            Derivative::Slope => -rate * value,
            // Scale the premium first because rate² can overflow.
            Derivative::Density => (rate * value) * rate,
        }
    }

    fn eval_interior(&self, x: f64, order: Derivative) -> f64 {
        let i = self.span(x);
        let h = self.breaks()[i + 1] - self.breaks()[i];
        let u = (x - self.breaks()[i]) / h;
        let [a, b, c, d] = self.pieces[i];
        match order {
            Derivative::Value => ((d * u + c) * u + b) * u + a,
            Derivative::Slope => ((3.0 * d * u + 2.0 * c) * u + b) / h,
            Derivative::Density => (6.0 * d * u + 2.0 * c) / (h * h),
        }
    }
}

/// Clamped knot vector and tail parameters for a call spline.
#[derive(Debug, Clone)]
pub(crate) struct Axis {
    t: Vec<f64>,
    power: f64,
    rate: f64,
}

impl Axis {
    pub(crate) fn new(knots: &[f64], power: f64, rate: f64) -> Self {
        debug_assert!(knots.len() >= 2);
        debug_assert!(knots.iter().all(|k| k.is_finite()));
        debug_assert!(knots[0] > 0.0);
        debug_assert!(knots.windows(2).all(|w| w[0] < w[1]));

        let mut t = vec![knots[0]; 3];
        t.extend_from_slice(knots);
        t.extend([knots[knots.len() - 1]; 3]);
        Self { t, power, rate }
    }

    pub(crate) fn breaks(&self) -> &[f64] {
        &self.t[3..self.t.len() - 3]
    }

    pub(crate) fn bounds(&self) -> (f64, f64) {
        (self.t[0], self.t[self.t.len() - 1])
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

    pub(crate) fn span(&self, x: f64) -> usize {
        let b = self.breaks();
        b[1..b.len() - 1].partition_point(|&u| u <= x)
    }

    /// Nonzero B-splines on interval i use consecutive controls starting
    /// at i. Differentiation removes one repeated knot at either end.
    pub(crate) fn weights(&self, i: usize, x: f64, degree: usize) -> [f64; 4] {
        debug_assert!(degree <= 3);
        debug_assert!(i + 1 < self.breaks().len());

        let mut w = [1.0, 0.0, 0.0, 0.0];
        for level in 1..=degree {
            let mut carry = 0.0;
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

    /// Greville abscissae reproduce the affine call-put difference exactly.
    pub(crate) fn intrinsic(&self, i: usize) -> f64 {
        let x = self.t[i + 1..=i + 3].iter().sum::<f64>() / 3.0;
        (1.0 - x).max(0.0)
    }

    fn basis_dot(&self, i: usize, x: f64, degree: usize, values: &[f64]) -> f64 {
        self.weights(i, x, degree)
            .iter()
            .zip(&values[i..])
            .map(|(w, c)| w * c)
            .sum::<f64>()
    }
}

/// Requested value or derivative of the call curve.
#[derive(Debug)]
enum Derivative {
    Value,
    Slope,
    Density,
}

#[cfg(test)]
impl CallSpline {
    pub(crate) fn from_pieces(
        knots: Vec<f64>,
        pieces: Vec<[f64; 4]>,
        put: f64,
        right: f64,
        power: f64,
        rate: f64,
    ) -> Self {
        debug_assert_eq!(pieces.len() + 1, knots.len());

        Self {
            axis: Axis::new(&knots, power, rate),
            // Synthetic curves specify the local cubics directly and have no controls.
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
    fn span_owns_interior_knots_on_the_right_and_clamps_at_both_ends() {
        let curve = CallSpline::from_pieces(
            vec![0.5, 1.0, 1.5, 2.0],
            vec![[0.0; 4]; 3],
            0.0,
            0.0,
            2.0,
            1.0,
        );
        let points = [0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0];
        assert_eq!(points.map(|x| curve.span(x)), [0, 0, 0, 1, 1, 2, 2, 2]);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic]
    fn axis_rejects_an_infinite_right_endpoint() {
        Axis::new(&[0.5, f64::INFINITY], 3.0, 2.0);
    }

    #[test]
    fn singular_left_power_scales_before_overflow() {
        let curve =
            |put| CallSpline::from_pieces(vec![0.5, 1.5], vec![[0.0; 4]], put, 0.0, 1.01, 4.0);
        let x = 5e-321;
        assert_eq!(curve(0.0).density(x), 0.0);
        // Split x^-0.99 into a bounded power and a ratio of similar small numbers.
        let expected = 1.01 * 0.01 * (1e-320 / x) * (x / 0.5_f64).powf(0.01) / 0.5;
        assert!((curve(1e-320).density(x) / expected - 1.0).abs() < 1e-12);
    }

    #[test]
    fn tiny_right_premium_keeps_density_finite() {
        let curve =
            CallSpline::from_pieces(vec![0.5, 1.5], vec![[0.0; 4]], 0.0, 1e-320, 2.0, 1e155);
        assert!(curve.density(2.0).is_finite());
    }
}
