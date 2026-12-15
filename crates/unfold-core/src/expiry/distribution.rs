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

//! Distribution queries for one fitted expiry.

use super::Coordinate;
use super::Expiry;
use crate::audit::DEFAULT_SHAPE_TOLERANCE;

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

/// Risk-neutral distribution of the terminal underlying price for one expiry.
///
/// Queries start in price units. Use [`normalized()`](Self::normalized) for
/// forward ratios or [`log_returns()`](Self::log_returns) for their natural logs.
/// Each view uses the same European-equivalent curve, including for American
/// options. For inverse contracts, premiums are in coins, but the distribution
/// describes the price of one coin in the quote currency. Probabilities use the
/// quote currency's forward measure, assuming no discounting in coins.
///
/// Density follows the fitted spline, treating negative knot values within
/// the default shape tolerance (1e-6 in forward ratios) as zero. Probability and quantile queries
/// integrate that density analytically, correcting for small deviations from unit mass due
/// to solver tolerances.
///
/// ```
/// # fn example(expiry: unfold_core::Expiry<'_>) {
/// let dist = expiry.distribution();
/// let lower = dist.quantile(0.10);
/// let upper = dist.quantile(0.90);
/// let within_10_pct = dist.normalized().prob_between(0.9, 1.1);
/// # }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Distribution<'a> {
    expiry: Expiry<'a>,
    coordinate: Coordinate,
}

impl<'a> Distribution<'a> {
    pub(super) fn new(expiry: Expiry<'a>) -> Self {
        Self {
            expiry,
            coordinate: Coordinate::Price,
        }
    }

    /// Use the ratio to the forward, so a strike `K` is queried at `K / F`.
    pub fn normalized(&self) -> Self {
        Self {
            coordinate: Coordinate::Normalized,
            ..*self
        }
    }

    /// Use `ln(K / F)` relative to the forward at this expiry, even from a normalized view.
    pub fn log_returns(&self) -> Self {
        Self {
            coordinate: Coordinate::LogMoneyness,
            ..*self
        }
    }

    fn ratio(&self, value: f64) -> f64 {
        self.coordinate.ratio(value, self.expiry.forward())
    }

    /// Fitted probability density per unit of the active coordinate.
    pub fn density(&self, value: f64) -> f64 {
        let x = self.ratio(value);
        if x <= 0.0 || x.is_infinite() {
            return 0.0;
        }
        let surface = self.expiry.surface;
        let curve = surface.curve(self.expiry.index);
        let grid = curve.breaks();
        let density = if x < grid[0] || x > grid[grid.len() - 1] {
            // Resolve the same tail premium as the cumulative integral.
            // A steep tail can amplify even a tiny residual in its density.
            let premium = if x < grid[0] { curve.put } else { curve.right };
            if surface.resolve_zero(premium) == 0.0 {
                0.0
            } else {
                curve.density(x)
            }
        } else {
            let i = grid[1..grid.len() - 1].partition_point(|&k| k <= x);
            let span = LinearDensity::new(self.expiry, i);
            span.value(x - grid[i], grid[i + 1] - x)
        };
        match self.coordinate {
            Coordinate::Price => density / self.expiry.forward(),
            Coordinate::Normalized => density,
            Coordinate::LogMoneyness => density * x,
        }
    }

    /// Probability of finishing at or below `value` in the active coordinate.
    pub fn cdf(&self, value: f64) -> f64 {
        self.tails(self.ratio(value)).below
    }

    /// Probability of finishing above `value`, retaining precision in the right tail.
    pub fn prob_above(&self, value: f64) -> f64 {
        self.tails(self.ratio(value)).above
    }

    /// Probability of finishing in `(lo, hi]`. Empty or reversed intervals have zero mass.
    pub fn prob_between(&self, lo: f64, hi: f64) -> f64 {
        if lo.is_nan() || hi.is_nan() {
            return f64::NAN;
        }
        if lo >= hi {
            return 0.0;
        }
        let left = self.tails(self.ratio(lo));
        let right = self.tails(self.ratio(hi));
        // Subtract probabilities on the side with the smaller outer tail.
        if left.below > right.above {
            (left.above - right.above).max(0.0)
        } else {
            (right.below - left.below).max(0.0)
        }
    }

    /// Fitted probability inside [the selected strike span](Expiry::quoted_strike_range)
    /// in any coordinate view. Coverage includes gaps between strikes and does
    /// not measure market confidence or how well quotes identify the density.
    /// Returns zero for a single strike and `None` without a two-sided quote.
    pub fn quoted_mass(&self) -> Option<f64> {
        let (lo, hi) = self.expiry.quoted_strike_range()?;
        Some(self.expiry.distribution().prob_between(lo, hi))
    }

    /// Smallest value whose CDF reaches `p`, in the active coordinate.
    /// Returns `None` unless `0 < p < 1`.
    pub fn quantile(&self, p: f64) -> Option<f64> {
        if !(0.0 < p && p < 1.0) {
            return None;
        }
        let curve = self.expiry.surface.curve(self.expiry.index);
        let grid = curve.breaks();
        let (power, rate) = curve.tails();
        let mass = self.cumulative();
        // Search the smaller tail so a tiny survival probability is never
        // reconstructed by subtracting a rounded CDF from one.
        let upper = p > 0.5;
        let target = if upper { 1.0 - p } else { p };
        let i = mass.nodes.partition_point(|node| {
            if upper {
                node.above > target
            } else {
                node.below < target
            }
        });
        let last = grid.len() - 1;
        let x = if i == 0 {
            grid[0] * (p / mass.nodes[0].below).powf(1.0 / (power - 1.0))
        } else if i > last {
            grid[last] + (mass.nodes[last].above / (1.0 - p)).ln() / rate
        } else {
            let left = mass.nodes[i - 1];
            let right = mass.nodes[i];
            let fraction = if upper {
                (left.above - target) / (left.above - right.above)
            } else {
                (target - left.below) / (right.below - left.below)
            };
            let segment = LinearDensity::new(self.expiry, i - 1);
            grid[i - 1] + segment.quantile_offset(fraction)
        };
        Some(match self.coordinate {
            Coordinate::Price => x * self.expiry.forward(),
            Coordinate::Normalized => x,
            Coordinate::LogMoneyness => x.ln(),
        })
    }

    fn cumulative(&self) -> &Cumulative {
        self.expiry.surface.cumulative[self.expiry.index]
            .get_or_init(|| Cumulative::new(self.expiry))
    }

    fn tails(&self, x: f64) -> Tails {
        if x <= 0.0 {
            return Tails {
                below: 0.0,
                above: 1.0,
            };
        }
        if x.is_nan() {
            return Tails { below: x, above: x };
        }
        let curve = self.expiry.surface.curve(self.expiry.index);
        let grid = curve.breaks();
        let (power, rate) = curve.tails();
        let last = grid.len() - 1;
        let mass = self.cumulative();
        if x < grid[0] {
            let below = mass.nodes[0].below * (x / grid[0]).powf(power - 1.0);
            return Tails {
                below,
                above: 1.0 - below,
            };
        }
        if x > grid[last] {
            let above = mass.nodes[last].above * (-rate * (x - grid[last])).exp();
            return Tails {
                below: 1.0 - above,
                above,
            };
        }

        let i = grid.partition_point(|&k| k < x);
        if grid[i] == x {
            return mass.nodes[i];
        }
        let segment = LinearDensity::new(self.expiry, i - 1);
        let (left, right) = segment.split_mass(x - grid[i - 1], grid[i] - x);
        Tails {
            below: (mass.nodes[i - 1].below + left / mass.total).min(1.0),
            above: (mass.nodes[i].above + right / mass.total).min(1.0),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Tails {
    below: f64,
    above: f64,
}

/// On each cubic interval the second derivative interpolates its two
/// endpoint values linearly. Use the same endpoints for every query.
struct LinearDensity {
    h: f64,
    f0: f64,
    f1: f64,
}

impl LinearDensity {
    fn new(expiry: Expiry<'_>, i: usize) -> Self {
        let curve = expiry.surface.curve(expiry.index);
        let h = curve.breaks()[i + 1] - curve.breaks()[i];
        let [_, _, c, d] = curve.pieces[i];
        Self {
            h,
            f0: resolve_density(2.0 * c / (h * h)),
            f1: resolve_density((2.0 * c + 6.0 * d) / (h * h)),
        }
    }

    fn value(&self, left: f64, right: f64) -> f64 {
        (right * self.f0 + left * self.f1) / self.h
    }

    fn mass(&self) -> f64 {
        0.5 * self.h * (self.f0 + self.f1)
    }

    /// Integrate each side independently for points very close to a knot.
    fn split_mass(&self, left: f64, right: f64) -> (f64, f64) {
        let f = self.value(left, right);
        (0.5 * left * (self.f0 + f), 0.5 * right * (f + self.f1))
    }

    /// Rationalize the quadratic root to retain precision on nearly flat segments.
    fn quantile_offset(&self, fraction: f64) -> f64 {
        let root = ((1.0 - fraction) * self.f0 * self.f0 + fraction * self.f1 * self.f1).sqrt();
        self.h * fraction * (self.f0 + self.f1) / (self.f0 + root)
    }
}

/// Integrate from both wings once per expiry. Normalizing the accumulated
/// mass keeps the CDF continuous across knots despite solver residuals.
#[derive(Clone, Debug)]
pub(crate) struct Cumulative {
    nodes: Vec<Tails>,
    total: f64,
}

impl Cumulative {
    fn new(expiry: Expiry<'_>) -> Self {
        let surface = expiry.surface;
        let curve = surface.curve(expiry.index);
        let (power, rate) = curve.tails();
        let grid = curve.breaks();
        let last = grid.len() - 1;
        let mut nodes = vec![Tails::default(); grid.len()];
        nodes[0].below = power * surface.resolve_zero(curve.put) / grid[0];
        nodes[last].above = rate * surface.resolve_zero(curve.right);
        let area = |i| LinearDensity::new(expiry, i).mass();
        for i in 0..last {
            nodes[i + 1].below = nodes[i].below + area(i);
        }
        for i in (0..last).rev() {
            nodes[i].above = nodes[i + 1].above + area(i);
        }
        let total = nodes[last].below + nodes[last].above;
        for node in &mut nodes {
            node.below = (node.below / total).min(1.0);
            node.above = (node.above / total).min(1.0);
        }
        Self { nodes, total }
    }
}
