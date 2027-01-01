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

//! Clamped linear interpolation, smooth transitions and shape-preserving cubic interpolation.

/// Linear interpolation on increasing knots, constant beyond either endpoint.
#[inline]
pub fn interp_clamped(x: f64, knots: &[f64], values: &[f64]) -> f64 {
    interp_clamped_by(x, knots, values, |a, b, w| a + w * (b - a))
}

/// Interpolate within a knot interval using the supplied blend and clamp outside the grid.
#[inline]
pub fn interp_clamped_by(
    x: f64,
    knots: &[f64],
    values: &[f64],
    blend: impl FnOnce(f64, f64, f64) -> f64,
) -> f64 {
    let n = knots.len();
    debug_assert_eq!(n, values.len());

    if n == 0 {
        return f64::NAN;
    }
    if n == 1 || x <= knots[0] {
        return values[0];
    }
    if x >= knots[n - 1] {
        return values[n - 1];
    }
    // Binary search for largest i such that knots[i] <= x
    let idx = knots
        .partition_point(|&v| v <= x)
        .saturating_sub(1)
        .min(n - 2);
    let dx = knots[idx + 1] - knots[idx];
    if dx <= 0.0 {
        return values[idx];
    }
    let u = (x - knots[idx]) / dx;
    blend(values[idx], values[idx + 1], u)
}

/// Blend monotonically between finite endpoints with a finite difference.
pub fn monotone_lerp(left_log: f64, right_log: f64, weight: f64) -> f64 {
    // One rounded affine expression stays monotone even on nearly flat spans.
    // The rounded slope can overshoot the far endpoint by one ulp.
    if weight == 1. {
        return right_log;
    }
    let value = weight.mul_add(right_log - left_log, left_log);
    if left_log <= right_log {
        value.min(right_log)
    } else {
        value.max(right_log)
    }
}

/// Smooth transition with zero slope at both ends.
pub fn smoothstep(value: f64, low: f64, high: f64) -> f64 {
    let u = ((value - low) / (high - low)).clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Piecewise cubic Hermite interpolant with a shared slope at each knot.
#[derive(Debug, Clone)]
pub struct Pchip {
    x: Vec<f64>,
    y: Vec<f64>,
    d: Vec<f64>,
}

impl Pchip {
    /// Construct a shape-preserving PCHIP interpolator on strictly increasing knots `x`.
    pub fn try_new(points: impl IntoIterator<Item = (f64, f64)>) -> Option<Self> {
        let (x, y): (Vec<_>, Vec<_>) = points.into_iter().unzip();
        let n = x.len();
        if n < 2 || !x.iter().chain(&y).all(|v| v.is_finite()) {
            return None;
        }

        let mut h = vec![0.0; n - 1];
        let mut delta = vec![0.0; n - 1];
        for i in 0..(n - 1) {
            h[i] = x[i + 1] - x[i];
            if !(h[i] > 0.0 && h[i].is_finite()) {
                return None;
            }
            delta[i] = (y[i + 1] - y[i]) / h[i];
            if !delta[i].is_finite() {
                return None;
            }
        }
        if n == 2 {
            return Some(Self {
                x,
                y,
                d: vec![delta[0]; 2],
            });
        }

        // A local extremum needs a horizontal tangent. Between secants of
        // the same sign, use their spacing-weighted harmonic mean.
        let mut d = vec![0.0; n];
        for k in 1..(n - 1) {
            if delta[k - 1] * delta[k] > 0.0 {
                let w1 = 2.0 * h[k] + h[k - 1];
                let w2 = h[k] + 2.0 * h[k - 1];
                d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
            }
        }

        d[0] = edge_slope(h[0], h[1], delta[0], delta[1]);
        d[n - 1] = edge_slope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);

        d.iter().all(|v| v.is_finite()).then_some(Self { x, y, d })
    }

    pub fn values(&self) -> &[f64] {
        &self.y
    }

    /// Beyond the knot range, continue the first or last cubic segment.
    pub fn eval(&self, xq: f64) -> f64 {
        let i = self
            .x
            .partition_point(|&x| x <= xq)
            .saturating_sub(1)
            .min(self.x.len() - 2);
        let hi = self.x[i + 1] - self.x[i];
        let t = (xq - self.x[i]) / hi;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        h00 * self.y[i] + h10 * hi * self.d[i] + h01 * self.y[i + 1] + h11 * hi * self.d[i + 1]
    }
}

/// Limit the one-sided quadratic estimate to preserve the end interval's shape.
fn edge_slope(h0: f64, h1: f64, m0: f64, m1: f64) -> f64 {
    let mut d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if !d.is_finite() {
        return d;
    }
    if d.signum() != m0.signum() {
        d = 0.0;
    } else if m0.signum() != m1.signum() && d.abs() > (3.0 * m0).abs() {
        d = 3.0 * m0;
    }
    d
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;

    #[test]
    fn linear_interpolation_clamps_beyond_the_endpoints() {
        let times = [0.0, 0.5, 1.0];
        let levels = [1.0, 2.0, 3.0];
        assert_eq!(interp_clamped(0.25, &times, &levels), 1.5);
        assert_eq!(interp_clamped(1.5, &times, &levels), 3.0);
    }

    #[test]
    fn cubic_interpolation_extends_the_endpoint_segment() {
        let times = [0.0, 0.5, 1.0];
        let levels = [1.0, 2.0, 3.0];
        let cubic = Pchip::try_new(times.into_iter().zip(levels)).expect("valid knots");
        assert_eq!(cubic.eval(0.25), 1.5);
        assert_eq!(cubic.eval(1.5), 4.0);
    }

    #[test]
    fn pchip_preserves_shape_and_joins_smoothly() {
        let x = [0.0, 0.25, 2.0, 3.0];
        for y in [
            [0.0, 2.0, 2.5, 5.0],
            [0.0, 2.0, -1.0, 1.0],
            // A steep middle segment must not bend the flat start or overshoot the end.
            [0.0, 0.0, 4.0, 3.75],
        ] {
            let curve = Pchip::try_new(x.into_iter().zip(y)).expect("valid knots");
            for i in 0..3 {
                let mut prev = y[i];
                let end = y[i + 1];
                for j in 1..=32 {
                    let value = curve.eval(x[i] + (x[i + 1] - x[i]) * f64::from(j) / 32.0);
                    assert!((prev.min(end)..=prev.max(end)).contains(&value));
                    prev = value;
                }
                assert_eq!(prev, end);
            }
            let h = 1e-6;
            let secant = |i: usize| (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
            for i in 1..3 {
                let left = (y[i] - curve.eval(x[i] - h)) / h;
                let right = (curve.eval(x[i] + h) - y[i]) / h;
                assert_abs_diff_eq!(left, right, epsilon = 1e-4);
                let (a, b) = (secant(i - 1), secant(i));
                if a * b <= 0.0 {
                    assert_abs_diff_eq!(left, 0.0, epsilon = 1e-4);
                } else {
                    assert!((a.min(b)..=a.max(b)).contains(&left));
                }
            }
        }
    }

    #[test]
    fn two_knots_define_a_straight_line() {
        let line = Pchip::try_new([(1.0, 5.0), (3.0, 1.0)]).expect("valid knots");
        assert_eq!(line.eval(1.5), 4.0);
        assert_eq!(line.eval(4.0), -1.0);
    }

    #[test]
    fn pchip_uses_the_actual_spacing_of_close_knots() {
        let line = Pchip::try_new([(0.0, 0.0), (1e-20, 1.0)]).expect("distinct knots");
        assert_abs_diff_eq!(line.eval(2.5e-21), 0.25, epsilon = 1e-15);
    }

    #[test]
    fn pchip_requires_at_least_two_strictly_increasing_knots() {
        assert!(Pchip::try_new([]).is_none());
        assert!(Pchip::try_new([(0.0, 1.0)]).is_none());
        assert!(Pchip::try_new([(0.0, 1.0), (0.0, 2.0)]).is_none());
        assert!(Pchip::try_new([(1.0, 1.0), (0.0, 2.0)]).is_none());
    }

    #[test]
    fn pchip_rejects_non_finite_coordinates_spacings_and_slopes() {
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(Pchip::try_new([(0.0, 0.0), (v, 1.0)]).is_none());
            assert!(Pchip::try_new([(0.0, v), (1.0, 1.0)]).is_none());
        }
        assert!(Pchip::try_new([(-f64::MAX, 0.0), (f64::MAX, 1.0)]).is_none());
        assert!(Pchip::try_new([(0.0, 0.0), (0.5, f64::MAX)]).is_none());
        // Both secants are finite, but the one-sided slope overflows.
        assert!(Pchip::try_new([(0.0, 0.0), (1.0, f64::MAX), (2.0, 0.0)]).is_none());
        // Both products at the left endpoint overflow, giving infinity minus infinity.
        let points = [(0.0, -1e308), (4.0, 0.0), (5.0, 5e307), (6.0, 5e307)];
        assert!(Pchip::try_new(points).is_none());
    }
}
