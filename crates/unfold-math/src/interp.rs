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
    interp_clamped_by(x, knots, values, monotone_lerp)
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
    if n == 0 || values.len() != n || x.is_nan() {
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
    let (x0, x1) = (knots[idx], knots[idx + 1]);
    let dx = x1 - x0;
    if dx <= 0.0 {
        return values[idx];
    }
    let u = if dx.is_infinite() {
        (0.5 * x - 0.5 * x0) / (0.5 * x1 - 0.5 * x0)
    } else {
        (x - x0) / dx
    };
    blend(values[idx], values[idx + 1], u)
}

/// Blend monotonically between finite endpoints.
pub fn monotone_lerp(left: f64, right: f64, weight: f64) -> f64 {
    if !weight.is_finite() || left.is_nan() || right.is_nan() {
        return f64::NAN;
    }
    if weight == 0.0 || left == right {
        return left;
    }
    if weight == 1.0 {
        return right;
    }
    let delta = right - left;
    if delta.is_infinite() {
        return (1.0 - weight) * left + weight * right;
    }
    // One rounded affine expression stays monotone even on nearly flat spans.
    // The rounded slope can overshoot the far endpoint by one ulp.
    let value = weight.mul_add(delta, left);
    if left <= right {
        value.min(right)
    } else {
        value.max(right)
    }
}

/// Smooth transition with zero slope at both ends. Requires `low <= high`.
pub fn smoothstep(value: f64, low: f64, high: f64) -> f64 {
    debug_assert!(low <= high || low.is_nan() || high.is_nan());
    if value.is_nan() || low.is_nan() || high.is_nan() {
        return f64::NAN;
    }
    if value <= low {
        return 0.0;
    }
    if value >= high {
        return 1.0;
    }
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
            let (a, b) = (delta[k - 1], delta[k]);
            if a != 0.0 && b != 0.0 && a.is_sign_positive() == b.is_sign_positive() {
                let scale = h[k - 1].max(h[k]);
                let (h0, h1) = (h[k - 1] / scale, h[k] / scale);
                let w1 = 2.0 * h1 + h0;
                let w2 = h1 + 2.0 * h0;
                // Factor out the signed smaller secant so neither reciprocal is needed.
                let (small, large, ws, wl) = if a.abs() <= b.abs() {
                    (a, b, w1, w2)
                } else {
                    (b, a, w2, w1)
                };
                d[k] = small * ((ws + wl) / (ws + wl * (small / large)));
            }
        }

        d[0] = edge_slope(h[0], h[1], delta[0], delta[1]);
        d[n - 1] = edge_slope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);

        d.iter().all(|v| v.is_finite()).then_some(Self { x, y, d })
    }

    pub fn values(&self) -> &[f64] {
        &self.y
    }

    /// Fraction of the rise from knot `lo` to knot `hi`, before clamping.
    /// Returns NaN for invalid indices or a nonpositive rise.
    pub fn interval_weight(&self, lo: usize, hi: usize, xq: f64) -> f64 {
        if xq.is_nan() || lo >= hi || hi >= self.x.len() || self.y[hi] <= self.y[lo] {
            return f64::NAN;
        }
        if xq == self.x[hi] {
            return 1.0;
        }
        let i = self.segment(xq);
        if hi == lo + 1 && i == lo {
            return self.segment_weight(i, xq);
        }
        let span = self.y[hi] - self.y[lo];
        let offset = self.segment_offset(i, xq);
        let base = self.y[i] - self.y[lo];
        let num = base + offset;
        if span.is_infinite() || base.is_infinite() || num.is_infinite() {
            // Leave room for all three terms even when the curve rises beyond the interval.
            return (0.25 * self.y[i] - 0.25 * self.y[lo] + 0.25 * offset)
                / (0.25 * self.y[hi] - 0.25 * self.y[lo]);
        }
        num / span
    }

    /// Beyond the knot range, continue the first or last cubic segment.
    pub fn eval(&self, xq: f64) -> f64 {
        if xq.is_nan() {
            return f64::NAN;
        }
        let i = self.segment(xq);
        if xq == self.x[i + 1] {
            return self.y[i + 1];
        }
        let (left, right) = (self.y[i], self.y[i + 1]);
        let value = if self.x.len() == 2 && left != right {
            let u = (xq - self.x[0]) / (self.x[1] - self.x[0]);
            u.mul_add(right - left, left)
        } else {
            left + self.segment_offset(i, xq)
        };
        if (self.x[i]..=self.x[i + 1]).contains(&xq) {
            let (lo, hi) = if left <= right {
                (left, right)
            } else {
                (right, left)
            };
            if value.is_nan() {
                f64::NAN
            } else if value < lo {
                lo
            } else if value > hi {
                hi
            } else {
                value
            }
        } else {
            value
        }
    }

    fn segment(&self, xq: f64) -> usize {
        self.x
            .partition_point(|&x| x <= xq)
            .saturating_sub(1)
            .min(self.x.len() - 2)
    }

    // An absolute ordinate may have no representable values between these knots.
    fn segment_weight(&self, i: usize, xq: f64) -> f64 {
        let h = self.x[i + 1] - self.x[i];
        let u = (xq - self.x[i]) / h;
        if self.x.len() == 2 {
            return u;
        }
        let dy = self.y[i + 1] - self.y[i];
        let tangent = |d: f64| {
            let rise = h * d;
            if rise.is_infinite() {
                d / (dy / h)
            } else {
                rise / dy
            }
        };
        let weight = cubic_offset(u, 1.0, tangent(self.d[i]), tangent(self.d[i + 1]));
        if (0.0..=1.0).contains(&u) {
            weight.clamp(0.0, 1.0)
        } else {
            weight
        }
    }

    fn segment_offset(&self, i: usize, xq: f64) -> f64 {
        if self.y[i] == self.y[i + 1] && self.d[i] == 0.0 && self.d[i + 1] == 0.0 {
            return 0.0;
        }
        let h = self.x[i + 1] - self.x[i];
        let u = (xq - self.x[i]) / h;
        let dy = self.y[i + 1] - self.y[i];
        // Each scaled tangent can reach three times the rise. Leave room for the cubic
        // coefficients.
        if dy.abs() > f64::MAX / 16.0 {
            return dy * self.segment_weight(i, xq);
        }
        cubic_offset(u, dy, h * self.d[i], h * self.d[i + 1])
    }
}

/// Hermite polynomial relative to the left ordinate, with tangents in units of the segment.
fn cubic_offset(u: f64, dy: f64, a: f64, b: f64) -> f64 {
    u * (a + u * ((3.0 * dy - 2.0 * a - b) + u * (a + b - 2.0 * dy)))
}

/// Limit the one-sided quadratic estimate to preserve the end interval's shape.
fn edge_slope(h0: f64, h1: f64, m0: f64, m1: f64) -> f64 {
    // Snapshot validation relies on rejecting unrepresentable endpoint terms.
    if !((2.0 * h0 + h1) * m0).is_finite() || !(h0 * m1).is_finite() {
        return f64::NAN;
    }
    if m0 == 0.0 {
        return 0.0;
    }
    let r = h0 / (h0 + h1);
    let mut d = m0 + (r * m0 - r * m1);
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
    fn smoothstep_handles_degenerate_edges_without_nan() {
        assert_eq!(smoothstep(0.0, 0.0, 0.0), 0.0);
        assert_eq!(smoothstep(-1.0, 0.0, 0.0), 0.0);
        assert_eq!(smoothstep(1.0, 0.0, 0.0), 1.0);
        assert_eq!(smoothstep(0.5, 0.0, 1.0), 0.5);
        assert!(smoothstep(f64::NAN, 0.0, 1.0).is_nan());
    }

    #[test]
    fn linear_interpolation_clamps_beyond_the_endpoints() {
        let times = [0.0, 0.5, 1.0];
        let levels = [1.0, 2.0, 3.0];
        assert_eq!(interp_clamped(0.25, &times, &levels), 1.5);
        assert_eq!(interp_clamped(1.5, &times, &levels), 3.0);
    }

    #[test]
    fn interpolation_propagates_invalid_inputs() {
        for weight in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(monotone_lerp(1.0, 2.0, weight).is_nan());
        }
        assert!(monotone_lerp(f64::NAN, 2.0, 0.5).is_nan());
        assert!(monotone_lerp(1.0, f64::NAN, 0.5).is_nan());
        let knots = [0.0, 1.0];
        assert!(interp_clamped(f64::NAN, &knots, &knots).is_nan());
        assert!(interp_clamped(0.5, &knots, &[1.0]).is_nan());
        assert!(interp_clamped(0.5, &[1.0], &knots).is_nan());
    }

    #[test]
    fn linear_interpolation_handles_overflowing_differences() {
        let wide = [-f64::MAX, f64::MAX];
        let unit = [0.0, 1.0];
        assert_eq!(interp_clamped(0.5, &unit, &wide), 0.0);
        assert_eq!(interp_clamped(0.0, &wide, &unit), 0.5);
    }

    #[test]
    fn interval_weights_resolve_single_ulp_variance_gaps() {
        let a = 0.04000000000000001;
        let b = 0.040000000000000015;
        let line = Pchip::try_new([(1.0, a), (2.0, b)]).unwrap();
        let curve = Pchip::try_new([(0.0, a - (b - a)), (1.0, a), (2.0, b)]).unwrap();
        let mut previous = 0.0;
        for t in [0.02, 0.03, 0.08, 0.70] {
            let weight = line.interval_weight(0, 1, 1.0 + t);
            assert!(weight > previous);
            assert_abs_diff_eq!(weight, t, epsilon = f64::EPSILON);
            assert_eq!(curve.interval_weight(1, 2, 1.0 + t), weight);
            assert_eq!(curve.interval_weight(0, 2, 1.0 + t), (1.0 + t) / 2.0);
            previous = weight;
        }
    }

    #[test]
    fn interval_weights_require_a_valid_rising_interval() {
        let curve = Pchip::try_new([(0.0, 1.0), (1.0, 2.0), (2.0, 2.0)]).unwrap();
        assert_eq!(curve.interval_weight(0, 1, 0.5), 0.6875);
        assert!(curve.interval_weight(0, 1, f64::NAN).is_nan());
        for (lo, hi) in [(1, 1), (1, 0), (0, 3), (1, 2)] {
            assert!(curve.interval_weight(lo, hi, 0.5).is_nan());
        }
    }

    #[test]
    fn interval_weights_follow_the_query_onto_flat_segments() {
        let curve = Pchip::try_new([(0.0, 0.0), (1.0, 1.0), (2.0, 1.0)]).unwrap();
        for xq in [1.5, 2.0, f64::INFINITY] {
            assert_eq!(curve.interval_weight(0, 1, xq), 1.0);
            assert_eq!(curve.eval(xq), 1.0);
        }
        let flat_start = Pchip::try_new([(0.0, 0.0), (1.0, 0.0), (2.0, 1.0)]).unwrap();
        assert_eq!(flat_start.interval_weight(1, 2, f64::NEG_INFINITY), 0.0);
    }

    #[test]
    fn interval_weights_rescale_an_overflowing_numerator_with_a_finite_span() {
        let curve = Pchip::try_new([
            (0.0, -1e308),
            (1.0, -5e307),
            (2.0, 0.0),
            (3.0, 5e307),
            (4.0, 1e308),
            (5.0, 5e307),
            (6.0, 0.0),
        ])
        .unwrap();
        assert_eq!(curve.interval_weight(0, 6, 4.0), 2.0);
        assert_abs_diff_eq!(curve.interval_weight(0, 6, 3.9), 1.9905, epsilon = 1e-15);
    }

    #[test]
    fn interior_queries_cannot_overshoot_the_largest_finite_ordinate() {
        let curve =
            Pchip::try_new([(0.0, -7e306), (1.0, 0.0), (2.0, f64::MAX), (3.0, f64::MAX)]).unwrap();
        let xq = f64::from_bits(2.0_f64.to_bits() - 1);
        assert_eq!(curve.eval(xq), f64::MAX);
        assert_eq!(curve.interval_weight(1, 2, xq), 1.0);
        assert_abs_diff_eq!(curve.interval_weight(0, 3, xq), 1.0, epsilon = f64::EPSILON);

        let line = Pchip::try_new([(-100.0, 6.000634870662652e307), (1.0, f64::MAX)]).unwrap();
        assert_eq!(line.eval(f64::from_bits(1.0_f64.to_bits() - 1)), f64::MAX);
    }

    #[test]
    fn interval_weights_handle_a_rise_wider_than_f64() {
        let curve = Pchip::try_new([
            (0.0, -1e308),
            (1.0, -8e307),
            (2.0, 0.0),
            (3.0, 8e307),
            (4.0, 1e308),
        ])
        .unwrap();
        assert_eq!(curve.interval_weight(0, 4, 2.0), 0.5);
        assert!((0.1..0.5).contains(&curve.interval_weight(0, 4, 1.5)));
        assert!((-8e307..0.0).contains(&curve.eval(1.5)));
    }

    #[test]
    fn pchip_preserves_tiny_secants_and_large_spacings() {
        for sign in [-1.0, 1.0] {
            let tiny =
                Pchip::try_new([(0.0, 0.0), (1.0, sign * 1e-200), (2.0, sign * 2e-200)]).unwrap();
            assert_abs_diff_eq!(tiny.eval(0.5), sign * 5e-201, epsilon = 1e-215);
            let wide = Pchip::try_new([(0.0, 0.0), (1e154, sign), (2e154, sign * 2.0)]).unwrap();
            assert_abs_diff_eq!(wide.eval(5e153), sign * 0.5, epsilon = 1e-15);
        }
    }

    #[test]
    fn distant_extrapolation_preserves_lines_and_flat_segments() {
        let line = Pchip::try_new([(0.0, 1.0), (1.0, 2.0)]).unwrap();
        assert_eq!(line.eval(1e8), 100000001.0);
        let flat = Pchip::try_new([(0.0, 1.0), (1.0, 1.0)]).unwrap();
        assert_eq!(flat.eval(1e6), 1.0);
        assert_eq!(flat.eval(f64::NEG_INFINITY), 1.0);
        let plateau = Pchip::try_new([(0.0, 2.0), (1.0, 1.0), (2.0, 1.0)]).unwrap();
        assert_eq!(plateau.eval(1e6), 1.0);
        assert!(plateau.eval(f64::NAN).is_nan());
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
        assert!(Pchip::try_new([(1.0, 0.0), (2.0, 1.0), (1e308, 2.0)]).is_none());
    }
}
