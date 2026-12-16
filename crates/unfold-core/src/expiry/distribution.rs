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
use super::Ratio;
use super::Source;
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

#[derive(Clone, Copy, Debug)]
struct PowerWing {
    end: Ratio,
    k: f64,
    weight: f64,
}

impl PowerWing {
    fn below(self, x: Ratio) -> f64 {
        self.weight * (x.0 / self.end.0).powf(self.k)
    }

    fn piece(self, low: Ratio, high: Ratio) -> Option<Piece> {
        let b = Ratio(high.0.min(self.end.0));
        (low < b).then(|| Piece {
            a: low,
            b,
            shape: Shape::Power(self.k, self.below(b)),
        })
    }
}

#[derive(Clone, Copy)]
struct Segment {
    piece: Piece,
}

impl Segment {
    fn displayed(piece: Piece) -> Self {
        Self { piece }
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
    source: Source<'a>,
    coordinate: Coordinate,
    condition: Option<Condition>,
}

impl<'a> Distribution<'a> {
    pub(super) fn new(source: Source<'a>) -> Self {
        Self {
            source,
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
        Ratio(self.coordinate.ratio(value, self.source.forward()))
    }

    fn output(&self, Ratio(x): Ratio) -> f64 {
        match self.coordinate {
            Coordinate::Price => x * self.source.forward(),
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
        // Sum each component before weighting, in the same order as interval_mass.
        c.mass = self
            .source
            .components()
            .map(|(w, e)| {
                let mass = e
                    .pieces(c.low_x(), c.high_x())
                    .map(Piece::checked_mass)
                    .sum::<Result<f64>>()?;
                Ok(w * mass)
            })
            .sum::<Result<f64>>()?;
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
        let density = self.source.blend(|e| e.density_at(Ratio(x)));
        let density = density / self.condition.map_or(1., |c| c.mass);
        match self.coordinate {
            Coordinate::Price => density / self.source.forward(),
            Coordinate::Normalized => density,
            Coordinate::LogMoneyness => density * x,
        }
    }

    /// Probability of finishing at or below `value` in the active coordinate.
    pub fn cdf(&self, value: f64) -> f64 {
        self.below(self.ratio(value))
    }

    fn below(&self, x: Ratio) -> f64 {
        if self.condition.is_some() {
            return self.probability(Ratio::ZERO, x);
        }
        self.source.blend(|e| e.tails(x).below)
    }

    /// Probability of finishing above `value`, retaining precision in the right tail.
    pub fn prob_above(&self, value: f64) -> f64 {
        self.above(self.ratio(value))
    }

    fn above(&self, x: Ratio) -> f64 {
        if self.condition.is_some() {
            return self.probability(x, Ratio::INFINITY);
        }
        self.source.blend(|e| e.tails(x).above)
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
        self.source
            .blend(|e| e.interval_mass(lo, hi, self.condition))
            / self.condition.map_or(1., |c| c.mass)
    }

    /// Fitted probability inside [the selected strike span](Expiry::quoted_strike_range)
    /// in any coordinate view. Coverage includes gaps between strikes and does
    /// not measure market confidence or how well quotes identify the density.
    /// Returns zero for a single strike and `None` for blends or without a two-sided quote.
    pub fn quoted_mass(&self) -> Option<f64> {
        let Source::Fitted(expiry) = self.source else {
            return None;
        };
        let (lo, hi) = expiry.quoted_strike_range()?;
        let forward = self.source.forward();
        Some(self.probability(Ratio(lo / forward), Ratio(hi / forward)))
    }

    /// Smallest value whose CDF reaches `p`, in the active coordinate.
    /// Returns `None` unless `0 < p < 1`.
    pub fn quantile(&self, p: f64) -> Option<f64> {
        if !(0.0 < p && p < 1.0) {
            return None;
        }
        let x = match self.source {
            Source::Fitted(e) => e.quantile_at(p, self.condition),
            Source::Blended { .. } => {
                let (low, high) = self.quantile_bracket(p)?;
                self.blended_quantile(p, low, high)
            }
        };
        Some(self.output(x))
    }

    fn quantile_bracket(&self, p: f64) -> Option<(Ratio, Ratio)> {
        // Drop inactive components before inversion. Conditioning can also
        // leave just one component with support inside the retained interval.
        let mut endpoints = self
            .source
            .components()
            .filter(|(w, _)| *w > 0.)
            .filter_map(|(_, e)| {
                let mut condition = self.condition;
                if let Some(c) = &mut condition {
                    c.mass = e.pieces(c.low_x(), c.high_x()).map(Piece::mass).sum();
                    if c.mass == 0. {
                        return None;
                    }
                }
                Some(e.quantile_at(p, condition))
            });
        let a = endpoints.next()?;
        let b = endpoints.next().unwrap_or(a);
        Some(if a < b { (a, b) } else { (b, a) })
    }

    fn blended_quantile(&self, p: f64, mut low: Ratio, mut high: Ratio) -> Ratio {
        // Positive ratios have the same ordering as their bit patterns.
        // Bisect to adjacent floats even for brackets spanning many decades.
        while high.0.to_bits() - low.0.to_bits() > 1 {
            let mid = Ratio(f64::from_bits((low.0.to_bits() + high.0.to_bits()) / 2));
            // At zero density only the CDF defines the plateau boundary.
            // Independently accumulated survival can disagree by one ULP.
            let empty = self.source.blend(|e| e.density_at(mid)) == 0.;
            let before = if empty || p <= 0.5 {
                let below = self.below(mid);
                if empty && below == p {
                    return self.plateau_start(low, mid);
                }
                below < p
            } else {
                self.above(mid) > 1. - p
            };
            if before {
                low = mid;
            } else {
                high = mid;
            }
        }
        high
    }

    // Stop at the last occupied span, even when the CDF rounds to the
    // plateau probability slightly before the exact boundary.
    fn plateau_start(&self, low: Ratio, mid: Ratio) -> Ratio {
        self.source
            .components()
            .filter_map(|(_, e)| e.pieces(low, mid).rev().find(|p| p.mass() > 0.))
            .fold(low, |start, p| if p.b > start { p.b } else { start })
    }
}

impl<'a> Expiry<'a> {
    fn pieces(self, low: Ratio, high: Ratio) -> impl DoubleEndedIterator<Item = Piece> + 'a {
        self.wing()
            .piece(low, high)
            .into_iter()
            .chain(self.spline(low, high))
    }

    fn wing(self) -> PowerWing {
        let curve = self.surface.curve(self.index);
        let end = Ratio(curve.breaks()[0]);
        let alpha = curve.tails().0;
        PowerWing {
            end,
            k: alpha - 1.,
            weight: alpha * self.surface.resolve_zero(curve.put) / end.0,
        }
    }

    fn spline(self, low: Ratio, high: Ratio) -> impl DoubleEndedIterator<Item = Piece> + 'a {
        let surface = self.surface;
        let curve = surface.curve(self.index);
        let grid = curve.breaks();
        let rate = curve.tails().1;
        let last = grid.len() - 1;
        let right = grid[last];
        let start = grid[1..].partition_point(|&x| x <= low.0);
        let end = grid[..last].partition_point(|&x| x < high.0);
        let spans = (start..end).map(move |i| {
            let a = Ratio(low.0.max(grid[i]));
            let b = Ratio(high.0.min(grid[i + 1]));
            let line = LinearDensity::new(self, i);
            let at = |Ratio(x)| {
                let t = (x - grid[i]) / line.h;
                line.f0 + (line.f1 - line.f0) * t
            };
            let shape = Shape::Line(at(a), at(b));
            Piece { a, b, shape }
        });
        let a = Ratio(low.0.max(right));
        let exponential = (a < high).then(|| {
            let weight = rate * surface.resolve_zero(curve.right);
            let shape = Shape::Exponential(rate, weight * (-rate * (a.0 - right)).exp());
            Piece { a, b: high, shape }
        });
        spans.chain(exponential)
    }

    fn density_at(self, Ratio(x): Ratio) -> f64 {
        let surface = self.surface;
        let curve = surface.curve(self.index);
        let grid = curve.breaks();
        if x < grid[0] || x > grid[grid.len() - 1] {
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
            let span = LinearDensity::new(self, i);
            span.value(x - grid[i], grid[i + 1] - x)
        }
    }

    fn interval_mass(self, lo: Ratio, hi: Ratio, condition: Option<Condition>) -> f64 {
        let (a, b, total) = if let Some(c) = condition {
            (
                Ratio(lo.0.max(c.low_x().0)),
                Ratio(hi.0.min(c.high_x().0)),
                1.,
            )
        } else {
            let left = self.tails(lo);
            let right = self.tails(hi);
            let mass = if left.below > right.above {
                left.above - right.above
            } else {
                right.below - left.below
            };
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

    fn quantile_at(self, p: f64, condition: Option<Condition>) -> Ratio {
        if let Some(c) = condition {
            let pieces = self.pieces(c.low_x(), c.high_x()).map(Segment::displayed);
            return invert(pieces, c.mass, p).ratio();
        }
        self.invert_tails(p, 1. - p)
    }

    fn invert_tails(self, below: f64, above: f64) -> Ratio {
        let curve = self.surface.curve(self.index);
        let grid = curve.breaks();
        let (power, rate) = curve.tails();
        let mass = self.cumulative();
        // Search the smaller tail so a tiny survival probability is never
        // reconstructed by subtracting a rounded CDF from one.
        let i = if below <= above {
            mass.nodes.partition_point(|node| node.below < below)
        } else {
            mass.nodes.partition_point(|node| node.above > above)
        };
        let last = grid.len() - 1;
        if i == 0 {
            Ratio(grid[0] * (below / mass.nodes[0].below).powf(1.0 / (power - 1.0)))
        } else if i > last {
            Ratio(grid[last] + (mass.nodes[last].above / above).ln() / rate)
        } else {
            let left = mass.nodes[i - 1];
            let right = mass.nodes[i];
            let fraction = if above < below {
                (left.above - above) / (left.above - right.above)
            } else {
                (below - left.below) / (right.below - left.below)
            };
            let segment = LinearDensity::new(self, i - 1);
            Ratio(grid[i - 1] + segment.h * linear_quantile(segment.f0, segment.f1, fraction))
        }
    }

    fn cumulative(self) -> &'a Cumulative {
        self.surface.cumulative[self.index].get_or_init(|| Cumulative::new(self))
    }

    fn tails(self, Ratio(x): Ratio) -> Tails {
        if x <= 0.0 {
            return Tails {
                below: 0.0,
                above: 1.0,
            };
        }
        if x.is_nan() {
            return Tails { below: x, above: x };
        }
        let curve = self.surface.curve(self.index);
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
        let segment = LinearDensity::new(self, i - 1);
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
        let len = expiry.surface.curve(expiry.index).breaks().len();
        let mut nodes = vec![Tails::default(); len];
        let mut total = 0.;
        for (node, piece) in nodes
            .iter_mut()
            .zip(expiry.pieces(Ratio::ZERO, Ratio::INFINITY))
        {
            total += piece.mass();
            node.below = total;
        }
        let mut above = 0.;
        for (node, piece) in nodes
            .iter_mut()
            .rev()
            .zip(expiry.pieces(Ratio::ZERO, Ratio::INFINITY).rev())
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

struct Root(Ratio);

impl Root {
    fn ratio(self) -> Ratio {
        self.0
    }
}

// Work in conditional probabilities: target * total can underflow even
// when the retained mass is normal and the quantile is finite.
fn invert(pieces: impl DoubleEndedIterator<Item = Segment>, total: f64, p: f64) -> Root {
    if p <= 0.5 {
        invert_from(pieces, total, p, Direction::Forward)
    } else {
        invert_from(pieces.rev(), total, 1. - p, Direction::Backward)
    }
}

fn invert_from(
    pieces: impl Iterator<Item = Segment>,
    total: f64,
    mut target: f64,
    direction: Direction,
) -> Root {
    for Segment { piece } in pieces {
        let raw = piece.mass();
        let mass = raw / total;
        // On equality keep moving left across any plateau to the preceding positive piece.
        if target > mass || (matches!(direction, Direction::Backward) && target == mass) {
            target -= mass;
            continue;
        }
        if target == 0. || target == mass {
            return Root(piece.b);
        }
        let fraction = target / mass;
        let wing_fraction = |weight: f64| fraction * (raw / weight);
        let (a, b) = (piece.a.0, piece.b.0);
        let x = match piece.shape {
            Shape::Line(l, r) => match direction {
                Direction::Forward => a + (b - a) * linear_quantile(l, r, fraction),
                Direction::Backward => b - (b - a) * linear_quantile(r, l, fraction),
            },
            Shape::Power(k, w) => match direction {
                Direction::Forward => {
                    let arg = (a / b).powf(k) + wing_fraction(w);
                    b * arg.powf(1. / k)
                }
                Direction::Backward => {
                    let offset = (-wing_fraction(w)).ln_1p() / k;
                    b * offset.exp()
                }
            },
            Shape::Exponential(k, w) => match direction {
                Direction::Forward => a - (-wing_fraction(w)).ln_1p() / k,
                Direction::Backward => a - ((k * (a - b)).exp() + wing_fraction(w)).ln() / k,
            },
        };
        return Root(Ratio(x));
    }
    unreachable!("positive mass covers the smaller tail")
}
