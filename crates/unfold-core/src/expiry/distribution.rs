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
use std::ops::Bound::Excluded;
use std::ops::Bound::Included;
use std::ops::Bound::Unbounded;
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

/// Terminal price divided by the forward, independent of the active coordinate.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
struct Ratio(f64);

impl Ratio {
    const ZERO: Self = Self(0.);
    const INFINITY: Self = Self(f64::INFINITY);
}

#[derive(Clone, Copy, Debug)]
struct Condition {
    low: Bound<Ratio>,
    high: Bound<Ratio>,
    mass: f64,
}

impl Condition {
    fn low_x(self) -> Ratio {
        match self.low {
            Included(x) | Excluded(x) => x,
            Unbounded => Ratio::ZERO,
        }
    }

    fn high_x(self) -> Ratio {
        match self.high {
            Included(x) | Excluded(x) => x,
            Unbounded => Ratio::INFINITY,
        }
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
    condition: Option<Condition>,
}

impl<'a> Distribution<'a> {
    pub(super) fn new(expiry: Expiry<'a>) -> Self {
        Self {
            expiry,
            coordinate: Coordinate::Price,
            condition: None,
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

    fn ratio(&self, value: f64) -> Ratio {
        Ratio(self.coordinate.ratio(value, self.expiry.forward()))
    }

    fn output(&self, Ratio(x): Ratio) -> f64 {
        match self.coordinate {
            Coordinate::Price => x * self.expiry.forward(),
            Coordinate::Normalized => x,
            Coordinate::LogMoneyness => x.ln(),
        }
    }

    /// Restrict this view in its current units. Open endpoints have zero
    /// density. Further restrictions intersect this one. Explicit bounds
    /// must be finite and the retained mass must be positive and normal.
    pub fn condition(&self, range: impl RangeBounds<f64>) -> Result<Self> {
        let start = range.start_bound();
        let end = range.end_bound();
        if matches!((start, end), (Included(a) | Excluded(a), Included(b) | Excluded(b)) if a >= b)
        {
            bail!(UnfoldError::invalid_input("empty distribution interval"));
        }
        let mut c = self.condition.unwrap_or(Condition {
            low: Unbounded,
            high: Unbounded,
            mass: 1.,
        });
        let endpoints = [c.low_x(), c.high_x()];
        let intersect =
            |bound: Bound<&f64>, old, limit, tighter: fn(Ratio, Ratio) -> bool| -> Result<_> {
                let (Included(&v) | Excluded(&v)) = bound else {
                    return Ok(old);
                };
                let x = self.ratio(v);
                if !v.is_finite()
                    || !x.0.is_finite()
                    || (x == Ratio::ZERO && (v > 0. || self.coordinate == Coordinate::LogMoneyness))
                {
                    bail!(UnfoldError::invalid_input(
                        "unrepresentable distribution bound"
                    ));
                }
                // Reapplying a displayed endpoint must preserve its ratio and
                // exclusion even when exp(ln(x)) or (x * forward) / forward drifts.
                let x = endpoints
                    .into_iter()
                    .find(|&end| v == self.output(end))
                    .unwrap_or(x);
                if tighter(x, limit) || (x == limit && matches!(bound, Excluded(_))) {
                    Ok(bound.map(|_| x))
                } else {
                    Ok(old)
                }
            };
        c.low = intersect(start, c.low, c.low_x(), |x, y| x > y)?;
        c.high = intersect(end, c.high, c.high_x(), |x, y| x < y)?;
        if c.low_x() >= c.high_x() {
            bail!(UnfoldError::invalid_input("empty distribution interval"));
        }
        c.mass = self
            .pieces(c.low_x(), c.high_x())
            .map(Piece::checked_mass)
            .sum::<Result<_>>()?;
        if !c.mass.is_finite() || c.mass < f64::MIN_POSITIVE {
            bail!(UnfoldError::invalid_input(
                "distribution mass is too small or nonfinite"
            ));
        }
        Ok(Self {
            condition: Some(c),
            ..*self
        })
    }

    fn pieces(&self, low: Ratio, high: Ratio) -> impl DoubleEndedIterator<Item = Piece> + '_ {
        let surface = self.expiry.surface;
        let curve = surface.curve(self.expiry.index);
        let grid = curve.breaks();
        let (alpha, rate) = curve.tails();
        let last = grid.len() - 1;
        let left = grid[0];
        let right = grid[last];
        let start = grid[1..].partition_point(|&x| x <= low.0);
        let end = grid[..last].partition_point(|&x| x < high.0);
        let spans = (start..end).map(move |i| {
            let a = Ratio(low.0.max(grid[i]));
            let b = Ratio(high.0.min(grid[i + 1]));
            let line = LinearDensity::new(self.expiry, i);
            let at = |Ratio(x)| {
                let t = (x - grid[i]) / line.h;
                line.f0 + (line.f1 - line.f0) * t
            };
            let shape = Shape::Line(at(a), at(b));
            Piece { a, b, shape }
        });
        let b = Ratio(high.0.min(left));
        let a = Ratio(low.0.max(right));
        let power = (low < b).then(|| {
            let weight = alpha * surface.resolve_zero(curve.put) / left;
            let shape = Shape::Power(alpha - 1., weight * (b.0 / left).powf(alpha - 1.));
            Piece { a: low, b, shape }
        });
        let exponential = (a < high).then(|| {
            let weight = rate * surface.resolve_zero(curve.right);
            let shape = Shape::Exponential(rate, weight * (-rate * (a.0 - right)).exp());
            Piece { a, b: high, shape }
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
        if value.is_nan() {
            return value;
        }
        if let Some(c) = self.condition {
            // Test before converting the query. Nearby log returns can round to the same ratio.
            let output = |x| self.output(x);
            if !(c.low.map(output), c.high.map(output)).contains(&value) {
                return 0.;
            }
        }
        let Ratio(x) = self.ratio(value);
        if x <= 0. || !x.is_finite() {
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
        let density = density / self.condition.map_or(1., |c| c.mass);
        match self.coordinate {
            Coordinate::Price => density / self.expiry.forward(),
            Coordinate::Normalized => density,
            Coordinate::LogMoneyness => density * x,
        }
    }

    /// Probability of finishing at or below `value` in the active coordinate.
    pub fn cdf(&self, value: f64) -> f64 {
        let x = self.ratio(value);
        if self.condition.is_some() {
            return self.probability(Ratio::ZERO, x);
        }
        self.tails(x).below
    }

    /// Probability of finishing above `value`, retaining precision in the right tail.
    pub fn prob_above(&self, value: f64) -> f64 {
        let x = self.ratio(value);
        if self.condition.is_some() {
            return self.probability(x, Ratio::INFINITY);
        }
        self.tails(x).above
    }

    /// Probability of finishing in `(lo, hi]`. Empty or reversed intervals have zero mass.
    pub fn prob_between(&self, lo: f64, hi: f64) -> f64 {
        self.probability(self.ratio(lo), self.ratio(hi))
    }

    fn probability(&self, lo: Ratio, hi: Ratio) -> f64 {
        if lo.0.is_nan() || hi.0.is_nan() {
            return f64::NAN;
        }
        if lo >= hi {
            return 0.;
        }
        let (a, b, total) = if let Some(c) = self.condition {
            (
                Ratio(lo.0.max(c.low_x().0)),
                Ratio(hi.0.min(c.high_x().0)),
                c.mass,
            )
        } else {
            let left = self.tails(lo);
            let right = self.tails(hi);
            let mass = if left.below > right.above {
                left.above - right.above
            } else {
                right.below - left.below
            };
            // Only reintegrate when subtracting cached tails risks cancellation.
            if mass >= 1e-6 {
                return mass;
            }
            (Ratio(lo.0.max(0.)), hi, self.cumulative().total)
        };
        if a >= b {
            return 0.;
        }
        self.pieces(a, b).map(Piece::mass).sum::<f64>() / total
    }

    /// Fitted probability inside [the selected strike span](Expiry::quoted_strike_range)
    /// in any coordinate view. Coverage includes gaps between strikes and does
    /// not measure market confidence or how well quotes identify the density.
    /// Returns zero for a single strike and `None` without a two-sided quote.
    pub fn quoted_mass(&self) -> Option<f64> {
        let (lo, hi) = self.expiry.quoted_strike_range()?;
        let forward = self.expiry.forward();
        Some(self.probability(Ratio(lo / forward), Ratio(hi / forward)))
    }

    /// Smallest value whose CDF reaches `p`, in the active coordinate.
    /// Returns `None` unless `0 < p < 1`.
    pub fn quantile(&self, p: f64) -> Option<f64> {
        if !(0.0 < p && p < 1.0) {
            return None;
        }
        if let Some(c) = self.condition {
            let pieces = self.pieces(c.low_x(), c.high_x());
            let x = if p <= 0.5 {
                invert(pieces, p * c.mass, Direction::Forward)
            } else {
                invert(pieces.rev(), (1. - p) * c.mass, Direction::Backward)
            };
            return Some(self.output(x));
        }
        let curve = self.expiry.surface.curve(self.expiry.index);
        let grid = curve.breaks();
        let (power, rate) = curve.tails();
        let mass = self.cumulative();
        // Search the smaller tail so a tiny survival probability is never
        // reconstructed by subtracting a rounded CDF from one.
        let i = if p <= 0.5 {
            mass.nodes.partition_point(|node| node.below < p)
        } else {
            mass.nodes.partition_point(|node| node.above > 1. - p)
        };
        let last = grid.len() - 1;
        let x = if i == 0 {
            Ratio(grid[0] * (p / mass.nodes[0].below).powf(1.0 / (power - 1.0)))
        } else if i > last {
            Ratio(grid[last] + (mass.nodes[last].above / (1.0 - p)).ln() / rate)
        } else {
            let left = mass.nodes[i - 1];
            let right = mass.nodes[i];
            let fraction = if p > 0.5 {
                (left.above - (1. - p)) / (left.above - right.above)
            } else {
                (p - left.below) / (right.below - left.below)
            };
            let segment = LinearDensity::new(self.expiry, i - 1);
            Ratio(grid[i - 1] + segment.h * linear_quantile(segment.f0, segment.f1, fraction))
        };
        Some(self.output(x))
    }

    fn cumulative(&self) -> &Cumulative {
        self.expiry.surface.cumulative[self.expiry.index]
            .get_or_init(|| Cumulative::new(self.expiry))
    }

    fn tails(&self, Ratio(x): Ratio) -> Tails {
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

    /// Integrate each side independently for points very close to a knot.
    fn split_mass(&self, left: f64, right: f64) -> (f64, f64) {
        let f = self.value(left, right);
        (0.5 * left * (self.f0 + f), 0.5 * right * (f + self.f1))
    }
}

/// Rationalize the quadratic root to retain precision on nearly flat segments.
fn linear_quantile(l: f64, r: f64, p: f64) -> f64 {
    let root = ((1. - p) * l * l + p * r * r).sqrt();
    p * (l + r) / (l + root)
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
        for (node, piece) in nodes
            .iter_mut()
            .zip(dist.pieces(Ratio::ZERO, Ratio::INFINITY))
        {
            total += piece.mass();
            node.below = total;
        }
        let mut above = 0.;
        for (node, piece) in nodes
            .iter_mut()
            .rev()
            .zip(dist.pieces(Ratio::ZERO, Ratio::INFINITY).rev())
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
    a: Ratio,
    b: Ratio,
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
        let (a, b) = (self.a.0, self.b.0);
        match self.shape {
            Shape::Line(l, r) => (b - a) * 0.5 * (l + r),
            Shape::Power(k, w) => -w * (k * self.log_ratio()).exp_m1(),
            Shape::Exponential(k, w) => -w * (k * (a - b)).exp_m1(),
        }
    }

    fn log_ratio(self) -> f64 {
        let (a, b) = (self.a.0, self.b.0);
        if a < 0.5 * b {
            (a / b).ln()
        } else {
            ((a - b) / b).ln_1p()
        }
    }
}

#[derive(Clone, Copy)]
enum Direction {
    Forward,
    Backward,
}

fn invert(pieces: impl Iterator<Item = Piece>, mut target: f64, direction: Direction) -> Ratio {
    for piece in pieces {
        let mass = piece.mass();
        // On equality keep moving left across any plateau to the preceding positive piece.
        if target > mass || (matches!(direction, Direction::Backward) && target == mass) {
            target -= mass;
            continue;
        }
        if target == 0. || target == mass {
            return piece.b;
        }
        let (a, b) = (piece.a.0, piece.b.0);
        return Ratio(match (piece.shape, direction) {
            (Shape::Line(l, r), Direction::Forward) => {
                a + (b - a) * linear_quantile(l, r, target / mass)
            }
            (Shape::Line(l, r), Direction::Backward) => {
                b - (b - a) * linear_quantile(r, l, target / mass)
            }
            (Shape::Power(k, w), Direction::Forward) => {
                b * ((a / b).powf(k) + target / w).powf(1. / k)
            }
            (Shape::Power(k, w), Direction::Backward) => b * ((-target / w).ln_1p() / k).exp(),
            (Shape::Exponential(k, w), Direction::Forward) => a - (-target / w).ln_1p() / k,
            (Shape::Exponential(k, w), Direction::Backward) => {
                a - ((k * (a - b)).exp() + target / w).ln() / k
            }
        });
    }
    unreachable!("positive mass covers the smaller tail")
}
