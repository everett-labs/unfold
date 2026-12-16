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

mod statistics;

use std::ops::Bound;
use std::ops::RangeBounds;

use exn::bail;
pub use statistics::Moments;

use super::Coordinate;
use super::Expiry;
use crate::Result;
use crate::UnfoldError;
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

/// A coordinate-independent restriction, expressed in forward ratios.
#[derive(Clone, Copy, Debug)]
struct Condition(Bound<f64>, Bound<f64>);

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
    low: f64,
    high: f64,
    mass: Option<f64>,
    restriction: Option<Condition>,
}

impl<'a> Distribution<'a> {
    pub(super) fn new(expiry: Expiry<'a>) -> Self {
        Self {
            expiry,
            coordinate: Coordinate::Price,
            low: 0.,
            high: f64::INFINITY,
            mass: None,
            restriction: None,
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
        // Compare in the caller's units before undoing a lossy ln/exp
        // or multiply/divide round trip at a support boundary.
        if self.restriction.is_some() {
            if value == self.output(self.low) {
                return self.low;
            }
            if value == self.output(self.high) {
                return self.high;
            }
        }
        self.coordinate.ratio(value, self.expiry.forward())
    }

    fn output(&self, x: f64) -> f64 {
        match self.coordinate {
            Coordinate::Price => x * self.expiry.forward(),
            Coordinate::Normalized => x,
            Coordinate::LogMoneyness => x.ln(),
        }
    }

    /// Restrict this view in its current units. Open endpoints have zero
    /// density. Further restrictions intersect this one.
    pub fn condition(&self, range: impl RangeBounds<f64>) -> Result<Self> {
        let bound = |b: Bound<&f64>| -> Result<Bound<f64>> {
            let (Bound::Excluded(&v) | Bound::Included(&v)) = b else {
                return Ok(Bound::Unbounded);
            };
            let x = self.ratio(v);
            if !v.is_finite()
                || !x.is_finite()
                || x == 0. && (v > 0. || self.coordinate == Coordinate::LogMoneyness)
            {
                bail!(UnfoldError::invalid_input(
                    "unrepresentable distribution bound"
                ));
            }
            Ok(b.map(|_| x))
        };
        let Condition(old_low, old_high) = self
            .restriction
            .unwrap_or(Condition(Bound::Unbounded, Bound::Unbounded));
        let intersect = |new: Bound<f64>, old, limit, lower: bool| match new {
            Bound::Included(x) | Bound::Excluded(x)
                if (lower && x > limit) || (!lower && x < limit) =>
            {
                (x, new)
            }
            Bound::Excluded(x) if x == limit && x > 0. => (x, new),
            _ => (limit, old),
        };
        let (low, start) = intersect(bound(range.start_bound())?, old_low, self.low, true);
        let (high, end) = intersect(bound(range.end_bound())?, old_high, self.high, false);
        if low >= high {
            bail!(UnfoldError::invalid_input("empty distribution interval"));
        }
        let clipped = Self {
            low,
            high,
            restriction: Some(Condition(start, end)),
            ..*self
        };
        let mass = clipped.checked_mass()?;
        Ok(Self {
            mass: Some(mass),
            ..clipped
        })
    }

    fn contains(&self, x: f64) -> bool {
        x > 0.
            && x.is_finite()
            && self
                .restriction
                .is_none_or(|Condition(a, b)| (a, b).contains(&x))
    }

    fn checked_mass(&self) -> Result<f64> {
        let total = self
            .pieces(self.low, self.high)
            .map(Piece::checked_mass)
            .sum::<Result<f64>>()?;
        if !total.is_finite() || total <= 0. {
            bail!(UnfoldError::invalid_input(
                "distribution interval must have positive finite mass"
            ));
        }
        Ok(total)
    }

    fn pieces(&self, low: f64, high: f64) -> impl DoubleEndedIterator<Item = Piece> + '_ {
        let surface = self.expiry.surface;
        let curve = surface.curve(self.expiry.index);
        let grid = curve.breaks();
        let (alpha, rate) = curve.tails();
        let last = grid.len() - 1;
        let left = grid[0];
        let right = grid[last];
        let start = grid[1..].partition_point(|&x| x <= low);
        let end = grid[..last].partition_point(|&x| x < high);
        let spans = (start..end).map(move |i| {
            let a = low.max(grid[i]);
            let b = high.min(grid[i + 1]);
            let line = LinearDensity::new(self.expiry, i);
            let l = if a == grid[i] {
                line.f0
            } else {
                line.value(a - grid[i], grid[i + 1] - a)
            };
            let r = if b == grid[i + 1] {
                line.f1
            } else {
                line.value(b - grid[i], grid[i + 1] - b)
            };
            Piece {
                a,
                b,
                shape: Shape::Line(l, r),
            }
        });
        let b = high.min(left);
        let a = low.max(right);
        let power = (low < b).then(|| Piece {
            a: low,
            b,
            shape: Shape::Power(
                alpha - 1.,
                if self.high <= left && surface.resolve_zero(curve.put) > 0. {
                    (b / self.high).powf(alpha - 1.)
                } else {
                    alpha * surface.resolve_zero(curve.put) / left * (b / left).powf(alpha - 1.)
                },
            ),
        });
        let exponential = (a < high).then(|| Piece {
            a,
            b: high,
            shape: Shape::Exponential(
                rate,
                if self.low >= right && surface.resolve_zero(curve.right) > 0. {
                    (-rate * (a - self.low)).exp()
                } else {
                    rate * surface.resolve_zero(curve.right) * (-rate * (a - right)).exp()
                },
            ),
        });
        power.into_iter().chain(spans).chain(exponential)
    }

    /// Densities in input order.
    pub fn densities(&self, values: &[f64]) -> Vec<f64> {
        values.iter().map(|&x| self.density(x)).collect()
    }

    /// Cumulative probabilities in input order.
    pub fn cdfs(&self, values: &[f64]) -> Vec<f64> {
        values.iter().map(|&x| self.cdf(x)).collect()
    }

    /// Survival probabilities in input order.
    pub fn probs_above(&self, values: &[f64]) -> Vec<f64> {
        values.iter().map(|&x| self.prob_above(x)).collect()
    }

    /// Invert probabilities in input order, including uniform samples in (0, 1).
    pub fn quantiles(&self, probs: &[f64]) -> Vec<Option<f64>> {
        probs.iter().map(|&p| self.quantile(p)).collect()
    }

    /// Fitted probability density per unit of the active coordinate.
    pub fn density(&self, value: f64) -> f64 {
        let x = self.ratio(value);
        if x.is_nan() {
            return x;
        }
        if !self.contains(x) {
            return 0.0;
        }
        let surface = self.expiry.surface;
        let curve = surface.curve(self.expiry.index);
        let grid = curve.breaks();
        let (alpha, rate) = curve.tails();
        let density = if self.high <= grid[0] {
            (alpha - 1.) / self.high * (x / self.high).powf(alpha - 2.)
        } else if self.low >= grid[grid.len() - 1] {
            rate * (-rate * (x - self.low)).exp()
        } else if x < grid[0] || x > grid[grid.len() - 1] {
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
        let density = density / self.mass.unwrap_or(1.);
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
        self.probability(self.ratio(lo), self.ratio(hi))
    }

    fn probability(&self, lo: f64, hi: f64) -> f64 {
        let a = self.low.max(lo);
        let b = self.high.min(hi);
        if a >= b {
            return 0.;
        }
        if a == self.low && b == self.high {
            return 1.;
        }
        let total = self.mass.unwrap_or_else(|| self.cumulative().total);
        self.pieces(a, b).map(|p| p.mass()).sum::<f64>() / total
    }

    /// Fitted probability inside [the selected strike span](Expiry::quoted_strike_range)
    /// in any coordinate view. Coverage includes gaps between strikes and does
    /// not measure market confidence or how well quotes identify the density.
    /// Returns zero for a single strike and `None` without a two-sided quote.
    pub fn quoted_mass(&self) -> Option<f64> {
        let (lo, hi) = self.expiry.quoted_strike_range()?;
        Some(self.probability(lo / self.expiry.forward(), hi / self.expiry.forward()))
    }

    /// Smallest value whose CDF reaches `p`, in the active coordinate.
    /// Returns `None` unless `0 < p < 1`.
    pub fn quantile(&self, p: f64) -> Option<f64> {
        if !(0.0 < p && p < 1.0) {
            return None;
        }
        if let Some(total) = self.mass {
            let pieces = self.pieces(self.low, self.high);
            let x = if p <= 0.5 {
                invert(pieces, p * total, false)
            } else {
                invert(pieces.rev(), (1. - p) * total, true)
            };
            return Some(self.output(x));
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
        Some(self.output(x))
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
        if self.mass.is_some() {
            return Tails {
                below: self.probability(self.low, x),
                above: self.probability(x, self.high),
            };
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
        let dist = expiry.distribution();
        let len = expiry.surface.curve(expiry.index).breaks().len();
        let mut nodes = vec![Tails::default(); len];
        let mut total = 0.;
        for (node, piece) in nodes.iter_mut().zip(dist.pieces(0., f64::INFINITY)) {
            total += piece.mass();
            node.below = total;
        }
        let mut above = 0.;
        for (node, piece) in nodes
            .iter_mut()
            .rev()
            .zip(dist.pieces(0., f64::INFINITY).rev())
        {
            above += piece.mass();
            node.above = above;
        }
        total += nodes[len - 1].above;
        for node in &mut nodes {
            node.below = (node.below / total).min(1.0);
            node.above = (node.above / total).min(1.0);
        }
        Self { nodes, total }
    }
}

// Wing weights are the mass from the near endpoint out to zero or infinity.
#[derive(Clone, Copy)]
enum Shape {
    Line(f64, f64),
    Power(f64, f64),
    Exponential(f64, f64),
}

#[derive(Clone, Copy)]
struct Piece {
    a: f64,
    b: f64,
    shape: Shape,
}

impl Piece {
    fn checked_mass(self) -> Result<f64> {
        let valid = match self.shape {
            Shape::Line(l, r) => l >= 0. && r >= 0.,
            Shape::Power(k, w) | Shape::Exponential(k, w) => k > 0. && w >= 0.,
        };
        if !valid {
            bail!(UnfoldError::solver_failure(
                "invalid or negative fitted density"
            ));
        }
        Ok(self.mass())
    }

    fn mass(self) -> f64 {
        match self.shape {
            Shape::Line(l, r) => (self.b - self.a) * 0.5 * (l + r),
            Shape::Power(k, w) => -w * (k * self.log_ratio()).exp_m1(),
            Shape::Exponential(k, w) => -w * (k * (self.a - self.b)).exp_m1(),
        }
    }

    fn log_ratio(self) -> f64 {
        if self.a < 0.5 * self.b {
            (self.a / self.b).ln()
        } else {
            ((self.a - self.b) / self.b).ln_1p()
        }
    }
}

fn invert(pieces: impl Iterator<Item = Piece>, mut target: f64, upper: bool) -> f64 {
    for piece in pieces {
        let mass = piece.mass();
        if mass == 0. {
            continue;
        }
        if target > mass {
            target -= mass;
            continue;
        }
        let Piece { a, b, shape } = piece;
        let fraction = target / mass;
        if fraction == 0. {
            return if upper { b } else { a };
        }
        if fraction == 1. {
            return if upper { a } else { b };
        }
        return match shape {
            Shape::Line(l, r) => {
                let (f0, f1) = if upper { (r, l) } else { (l, r) };
                let line = LinearDensity { h: b - a, f0, f1 };
                if upper {
                    b - line.quantile_offset(fraction)
                } else {
                    a + line.quantile_offset(fraction)
                }
            }
            Shape::Power(k, w) => {
                let ratio = if upper {
                    (-target / w).ln_1p()
                } else if mass < 0.5 * w {
                    ((target - mass) / w).ln_1p()
                } else {
                    ((k * piece.log_ratio()).exp() + target / w).ln()
                };
                b * (ratio / k).exp()
            }
            Shape::Exponential(k, w) => {
                let ratio = if !upper {
                    (-target / w).ln_1p()
                } else if mass < 0.5 * w {
                    ((target - mass) / w).ln_1p()
                } else {
                    ((k * (a - b)).exp() + target / w).ln()
                };
                a - ratio / k
            }
        };
    }
    unreachable!("positive mass covers the smaller tail")
}
