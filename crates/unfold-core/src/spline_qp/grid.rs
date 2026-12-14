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

//! Construct the common moneyness grid and evaluate the cubic between two knots.

use exn::bail;

use crate::carry::CarryCurve;
use crate::chain::PreparedChain;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::prior::WingPrior;
use crate::statistics::percentile_sorted;

fn linspace(start: f64, end: f64, count: usize, include_end: bool) -> impl Iterator<Item = f64> {
    let intervals = if include_end { count - 1 } else { count };
    (0..count).map(move |i| start + (end - start) * (i as f64) / intervals as f64)
}

/// Place knots in k = ln(K/F) to resolve the smile, then return x = K/F
/// for the call spline. The limits use all strikes. The dense region uses
/// two-sided quotes when available.
pub(super) fn build_common_x_grid(
    chain: &PreparedChain,
    carry: &CarryCurve,
    prior: &WingPrior,
    n_grid: usize,
) -> Result<Vec<f64>> {
    let mut listed = Vec::with_capacity(chain.rows.len());
    let mut two_sided = Vec::with_capacity(chain.rows.len());
    for row in &chain.rows {
        let k = (row.strike / carry.f[row.expiry]).ln();
        if k.is_finite() {
            listed.push(k);
            if row.raw_spread().is_some() {
                two_sided.push(k);
            }
        }
    }
    listed.sort_by(f64::total_cmp);
    two_sided.sort_by(f64::total_cmp);
    let active = if two_sided.is_empty() {
        &listed
    } else {
        &two_sided
    };

    let (Some(&first_listed), Some(&last_listed)) = (listed.first(), listed.last()) else {
        bail!(UnfoldError::insufficient_quotes(
            "no finite log-moneyness for the spline grid"
        ));
    };
    // The widest smile sets the wings. The narrowest sets the ATM spacing,
    // which matters when a near-expiry slice shares a grid with long maturities.
    let min_std_dev = prior
        .reference_total_variances
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(1e-12)
        .sqrt();
    let max_std_dev = prior
        .reference_total_variances
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(1e-12)
        .sqrt();

    let k_min = (first_listed - 0.12)
        .min(-0.45)
        .min(-2.5 * max_std_dev)
        .max(-4.6);
    let k_max_cap = 2.0_f64.max((last_listed + 0.15).min(2.8));
    let k_max = (last_listed + 0.14)
        .max(0.45)
        .max(2.2 * max_std_dev)
        .min(k_max_cap);

    let atm_width = (6.0 * min_std_dev).clamp(0.012, 0.16);

    let active_left = (k_min + 0.04).max((-0.32_f64).min(percentile_sorted(active, 2.0) - 0.05));
    let active_right = (k_max - 0.04).min(0.32_f64.max(percentile_sorted(active, 98.0) + 0.08));

    // Reserve most knots for the actively quoted region, then split the rest
    // between the wings in proportion to their log-moneyness spans.
    let budget = n_grid.saturating_sub(12).max(44);
    let n_active = ((0.76 * budget as f64) as usize).max(32);
    let left_span = (active_left - k_min).max(1e-3);
    let right_span = (k_max - active_right).max(1e-3);
    let n_wings = budget.saturating_sub(n_active).max(8);
    let n_left =
        (((n_wings as f64) * left_span / (left_span + right_span)).round() as usize).max(4);
    let n_right = n_wings.saturating_sub(n_left).max(4);

    let mut knots = Vec::with_capacity(n_left + n_active + 21 + n_right + 1);
    knots.extend(linspace(k_min, active_left, n_left, false));
    knots.extend(linspace(active_left, active_right, n_active, false));
    knots.extend(linspace(-atm_width, atm_width, 21, true));
    knots.extend(linspace(active_right, k_max, n_right + 1, true));
    knots.sort_by(f64::total_cmp);

    let min_gap =
        (1.5e-3_f64.max(0.25 * min_std_dev)).min(0.35 * (k_max - k_min) / (n_grid.max(48) as f64));
    // Keep the first knot in each cluster, then restore the outermost right boundary.
    let end = knots.last().copied();
    knots.dedup_by(|next, prev| *next - *prev < min_gap);
    if let (Some(end), Some(tail)) = (end, knots.last_mut()) {
        if end - *tail > 1e-6 {
            *tail = end;
        }
    }
    Ok(knots.into_iter().map(f64::exp).collect())
}

/// At the right endpoint evaluate the last interval at t = 1.
pub(super) fn interval(knots: &[f64], x: f64) -> usize {
    knots
        .partition_point(|&knot| knot <= x)
        .saturating_sub(1)
        .min(knots.len() - 2)
}

/// A cubic in the local coordinate t = (x - x₀)/h. Endpoint densities f = c''
/// are derivatives with respect to x, so their contributions carry a factor h².
pub(crate) struct Cubic {
    pub c0: f64,
    pub c1: f64,
    pub f0: f64,
    pub f1: f64,
    pub h: f64,
}

impl Cubic {
    pub fn value(&self, t: f64) -> f64 {
        let u = 1.0 - t;
        u * self.c0
            + t * self.c1
            + (self.h * self.h / 6.0) * ((u * u * u - u) * self.f0 + (t * t * t - t) * self.f1)
    }

    pub fn density(&self, t: f64) -> f64 {
        (1.0 - t) * self.f0 + t * self.f1
    }

    /// The density is linear in x. Trapezoids therefore integrate it exactly.
    pub fn mass(&self) -> f64 {
        0.5 * self.h * (self.f0 + self.f1)
    }

    /// Integrate x f(x) over the interval [x₀, x₁].
    pub fn first_moment(&self, x0: f64, x1: f64) -> f64 {
        (self.h / 6.0) * ((2.0 * x0 + x1) * self.f0 + (x0 + 2.0 * x1) * self.f1)
    }

    /// Integrate both sides of an interior point independently to retain
    /// precision when the point is close to either endpoint.
    pub fn split_mass(&self, left_width: f64, right_width: f64) -> (f64, f64) {
        let f = (right_width * self.f0 + left_width * self.f1) / self.h;
        (
            0.5 * left_width * (self.f0 + f),
            0.5 * right_width * (f + self.f1),
        )
    }

    /// Distance from the left endpoint containing the given mass fraction.
    /// Rationalize the quadratic root so nearly flat densities stay accurate.
    pub fn quantile_offset(&self, fraction: f64) -> f64 {
        let root = ((1.0 - fraction) * self.f0 * self.f0 + fraction * self.f1 * self.f1).sqrt();
        let t = fraction * (self.f0 + self.f1) / (self.f0 + root);
        t * self.h
    }

    fn stationary_points(&self) -> [Option<f64>; 2] {
        // dc/dt = a t² + b t + c. Equal endpoint densities remove the quadratic term.
        let scale = self.h * self.h / 6.0;
        let a = scale * 3.0 * (self.f1 - self.f0);
        let b = scale * 6.0 * self.f0;
        let c = (self.c1 - self.c0) + scale * (-2.0 * self.f0 - self.f1);
        let discriminant = b * b - 4.0 * a * c;
        if discriminant < 0.0 {
            return [None, None];
        }
        if a.abs() < 1e-14 {
            let root = if b.abs() > 1e-14 { Some(-c / b) } else { None };
            return [root, None];
        }
        let root = discriminant.sqrt();
        [Some((-b - root) / (2.0 * a)), Some((-b + root) / (2.0 * a))]
    }
}

/// Compare calendar pairs at the interior extrema of c_far(x) - c_near(x).
/// The solver and the audit both check the knots separately.
pub(crate) fn find_subinterval_calendar_violations(
    x_grid: &[f64],
    calls: &[f64],
    densities: &[f64],
    pairs: &[(usize, usize)],
    tolerance: f64,
) -> Vec<(usize, usize, f64)> {
    let m = x_grid.len();
    let mut cuts = Vec::new();
    for &(j, k) in pairs {
        let near = j * m;
        let far = k * m;
        for (i, knots) in x_grid.windows(2).enumerate() {
            let difference = Cubic {
                c0: calls[far + i] - calls[near + i],
                c1: calls[far + i + 1] - calls[near + i + 1],
                f0: densities[far + i] - densities[near + i],
                f1: densities[far + i + 1] - densities[near + i + 1],
                h: knots[1] - knots[0],
            };
            for t in difference.stationary_points().into_iter().flatten() {
                if t > 1e-6 && t < 1.0 - 1e-6 && difference.value(t) < -tolerance {
                    cuts.push((j, k, knots[0] + t * difference.h));
                }
            }
        }
    }
    cuts
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::Cubic;

    #[test]
    fn triangular_density_has_analytic_mass_moment_and_quantile() {
        // f(x) = (x - 1)/2 for 1 ≤ x ≤ 3, hence F(2) = 1/4.
        let segment = Cubic {
            c0: 4.0 / 3.0,
            c1: 0.0,
            f0: 0.0,
            f1: 1.0,
            h: 2.0,
        };
        assert_eq!(segment.mass(), 1.0);
        assert_abs_diff_eq!(segment.first_moment(1.0, 3.0), 7.0 / 3.0, epsilon = 1e-14);
        assert_eq!(segment.split_mass(1.0, 1.0), (0.25, 0.75));
        assert_eq!(segment.quantile_offset(0.25), 1.0);
    }

    #[test]
    fn interior_extrema_of_the_calendar_difference() {
        // d(t) = t³ - 1.5 t² + 0.5625 t has a maximum at 1/4 and a minimum at 3/4.
        let gap = Cubic {
            c0: 0.0,
            c1: 0.0625,
            f0: -3.0,
            f1: 3.0,
            h: 1.0,
        };
        assert_eq!(gap.stationary_points(), [Some(0.25), Some(0.75)]);
        assert_eq!(gap.value(0.25), 0.0625);
        assert_eq!(gap.value(0.75), 0.0);
    }
}
