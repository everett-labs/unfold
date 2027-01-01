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

//! Shape checks and raw distribution moments of a normalized call spline.

use crate::ir::spline::CallSpline;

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

impl SplineMeasurement {
    pub(crate) fn measure(curve: &CallSpline) -> Self {
        let mut all_finite = true;
        let mut join_price_error = 0.0_f64;
        let mut join_slope_error = 0.0_f64;
        let mut join_density_error = 0.0_f64;
        let mut min_premium = 0.0_f64;
        let mut min_slope = -1.0_f64;
        let mut max_slope = 0.0_f64;
        let mut min_density = f64::INFINITY;
        let grid = curve.breaks();
        let (l, r) = (grid[0], grid[grid.len() - 1]);
        let (power, rate) = curve.tails();
        let left = power * curve.put / l;
        // CallSpline::eval multiplies the decayed premium by rate twice in this
        // order. Finiteness at the join bounds both products everywhere to its right.
        let right = rate * curve.right;
        let mut mass = left + right;
        let mut mean = (power - 1.0) * curve.put + curve.right * (1.0 + rate * r);

        // The power-law put and exponential call have monotone derivatives
        // outside the joins, so their extrema are at the joins or limits.
        // For power below two, x^(power - 2) diverges at zero. Even a
        // negative put within solver tolerance makes density unbounded below.
        let unbounded_negative_left_tail = power < 2. && curve.put < 0.;
        // The grid straddles the forward. The smallest tail premiums
        // are therefore attained at the joins or at the zero limits.
        min_premium = min_premium.min(curve.put).min(curve.right);
        let tails = [
            (l, 1.0 - l + curve.put, left - 1.0, left * (power - 1.0) / l),
            (r, curve.right, -right, rate * right),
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
            join_price_error = join_price_error.max(error(curve.call(x), call));
            join_slope_error = join_slope_error.max(error(curve.slope(x), slope));
            join_density_error = join_density_error.max(error(curve.density(x), density));
            min_slope = min_slope.min(slope);
            max_slope = max_slope.max(slope);
            min_density = min_density.min(density);
        }

        for (knots, &[a, b, c, d]) in grid.windows(2).zip(&curve.pieces) {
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
        Self {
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

    pub(crate) fn valid_controls(curve: &CallSpline, tol: f64) -> bool {
        // Converting to local cubics and subtracting intrinsic can round
        // the actual minimum below a control sitting at the tolerance.
        let m = Self::measure(curve);
        m.all_finite
            && !m.unbounded_negative_left_tail
            && m.min_premium >= -tol
            && curve
                .controls()
                .iter()
                .enumerate()
                .all(|(i, &c)| c.is_finite() && c - curve.control_intrinsic(i) >= -tol)
    }
}

/// On a span of the combined knot grid, return the cubic in local coordinates
/// or `None` if the span lies in an analytic tail.
pub(crate) fn interior_piece(curve: &CallSpline, a: f64, b: f64) -> Option<[f64; 4]> {
    let (left, right) = curve.join_bounds();
    if b <= left || a >= right {
        return None;
    }
    Some(restricted_piece(curve, a, b))
}

// Both ends must lie in a single spline span.
pub(super) fn restricted_piece(curve: &CallSpline, a: f64, b: f64) -> [f64; 4] {
    let breaks = curve.breaks();
    let i = curve.span(a);
    let x = breaks[i];
    let h = breaks[i + 1] - x;
    // Compose the local polynomial with u = shift + scale * t.
    let shift = (a - x) / h;
    let scale = (b - a) / h;
    let [a, b, c, d] = curve.pieces[i];
    [
        ((d * shift + c) * shift + b) * shift + a,
        ((3. * d * shift + 2. * c) * shift + b) * scale,
        (3. * d * shift + c) * scale * scale,
        d * scale * scale * scale,
    ]
}

// Solve a*u² + b*u + c = 0 without subtracting near-equal roots.
// A repeated root cannot be an interior extremum of the cubic.
pub(super) fn stationary(a: f64, b: f64, c: f64) -> [f64; 2] {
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

#[cfg(test)]
mod tests {
    use crate::ir::spline::Axis;
    use crate::ir::spline::CallSpline;
    use crate::pricing::shape::SplineMeasurement;

    fn intrinsic_controls(knots: &[f64], power: f64, rate: f64) -> Vec<f64> {
        let axis = Axis::new(knots, power, rate);
        (0..knots.len() + 2).map(|i| axis.intrinsic(i)).collect()
    }

    #[test]
    fn wing_controls_allow_only_bounded_roundoff_in_call_and_put_prices() {
        let knots: Vec<_> = (0..=8).map(|i| f64::from(4 + 3 * i) / 16.).collect();
        let tol = 2_f64.powi(-32);
        // On this uniform grid the two tested Greville points are 5/8 and 11/8.
        let base = intrinsic_controls(&knots, 2., 2.);
        for (i, floor) in [(3, 3. / 8.), (7, 0.)] {
            let valid = |shortfall| {
                let mut calls = base.clone();
                calls[i] = floor - shortfall;
                let curve = CallSpline::from_controls(&knots, calls, 0., 2., 2.);
                SplineMeasurement::valid_controls(&curve, tol)
            };
            assert!(valid(tol), "control {i} at tolerance");
            assert!(!valid(tol + f64::EPSILON), "control {i} beyond tolerance");
        }

        let tail = |power| CallSpline::from_controls(&knots, base.clone(), -tol / 16., power, 2.);
        assert!(
            SplineMeasurement::valid_controls(&tail(2.), tol),
            "bounded left density"
        );
        assert!(
            !SplineMeasurement::valid_controls(&tail(1.5), tol),
            "unbounded negative left density"
        );
    }

    #[test]
    fn put_roundoff_beyond_tolerance_is_rejected_even_when_controls_pass() {
        let knots: Vec<_> = (1..=15).map(|i| f64::from(i) * 0.1).collect();
        let tol = 2_f64.powi(-32);
        let mut calls = intrinsic_controls(&knots, 2., 2.);
        // Three adjacent puts exactly at the floor. At the shared knot the
        // cubic rounds one call ulp lower when converted to the power basis.
        for call in &mut calls[3..=5] {
            let intrinsic = *call;
            *call -= tol;
            assert_eq!(*call - intrinsic, -tol, "put control at the boundary");
        }
        let curve = CallSpline::from_controls(&knots, calls, 0., 2., 2.);
        let put = curve.call(knots[3]) - (1. - knots[3]);
        let minimum = SplineMeasurement::measure(&curve).min_premium;
        assert!(put < -tol, "put at the shared knot: {put}");
        assert!(
            !SplineMeasurement::valid_controls(&curve, tol),
            "minimum put: {minimum}"
        );
        assert!(
            SplineMeasurement::valid_controls(&curve, -minimum),
            "minimum put: {minimum}"
        );
    }
}
