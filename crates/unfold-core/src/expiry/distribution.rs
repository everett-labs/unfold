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

mod integration;
mod statistics;
mod variance;

use std::ops::Bound;
use std::ops::Bound::Excluded;
use std::ops::Bound::Included;
use std::ops::Bound::Unbounded;
use std::ops::RangeBounds;

use exn::bail;
pub use statistics::Moments;
pub use variance::ModelFreeVariance;
pub use variance::VarianceBreakdown;

use super::Contraction;
use super::Coordinate;
use super::Expiry;
use super::Mixture;
use super::Ratio;
use super::Source;
use super::greeks::DualGreeks;
use super::greeks::StrikeScale;
use super::greeks::check_resolved;
use crate::OptionKind;
use crate::Result;
use crate::UnfoldError;
use crate::audit::DEFAULT_SHAPE_TOLERANCE;
use crate::black::scaled_product;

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

// Integration uses the ratio. Membership and attained extrema need the
// original value because neither exponentiation nor division is injective.
#[derive(Clone, Copy, Debug)]
struct Endpoint {
    ratio: Ratio,
    coordinate: Coordinate,
    value: f64,
    // A tighter input can be included while its ratio is already excluded.
    exclude_projection: bool,
}

impl Endpoint {
    fn display(self, view: &Distribution) -> f64 {
        if self.coordinate == view.coordinate {
            self.value
        } else {
            Root::Ratio(self.ratio).output(view.coordinate, view.source.forward())
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Condition {
    low: Bound<Endpoint>,
    high: Bound<Endpoint>,
    mass: f64,
}

impl Condition {
    fn low_x(self) -> Ratio {
        match self.low {
            Included(x) | Excluded(x) => x.ratio,
            Unbounded => Ratio::ZERO,
        }
    }

    fn high_x(self) -> Ratio {
        match self.high {
            Included(x) | Excluded(x) => x.ratio,
            Unbounded => Ratio::INFINITY,
        }
    }

    fn endpoints(self) -> impl DoubleEndedIterator<Item = Endpoint> {
        [self.low, self.high]
            .into_iter()
            .filter_map(|bound| match bound {
                Included(x) | Excluded(x) => Some(x),
                Unbounded => None,
            })
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PowerWing {
    end: Ratio,
    // A contraction can round end to one while the log join is still distinct.
    pub(super) log_end: f64,
    k: f64,
    weight: f64,
}

// The log-return coordinate needs x f(x) instead of f(x).
#[derive(Clone, Copy)]
enum DensityWeight {
    Unit,
    Ratio,
}

impl PowerWing {
    fn log_density(self, log_x: f64, weight: DensityWeight, log_weight: f64) -> f64 {
        let distance = log_x - self.log_end;
        let power = match weight {
            DensityWeight::Unit => (self.k - 1.) * distance - self.log_end,
            DensityWeight::Ratio => self.k * distance,
        };
        log_weight + self.k.ln() + power
    }

    fn below_log(self, log_x: f64) -> f64 {
        if log_x == f64::NEG_INFINITY {
            return 0.;
        }
        self.weight * (self.k * (log_x - self.log_end)).exp()
    }

    fn piece(self, low: Ratio, high: Ratio) -> Option<Piece> {
        let high_log = high.0.ln();
        let log_b = high_log.min(self.log_end);
        (low.0.ln() < log_b).then(|| Piece {
            a: low,
            b: if high_log < self.log_end {
                high
            } else {
                self.end
            },
            shape: Shape::Power(self.k, self.below_log(log_b), log_b),
        })
    }
}

#[derive(Clone, Copy)]
enum Domain<'a> {
    Displayed,
    Spline(Contraction<'a>),
}

#[derive(Clone, Copy)]
struct Segment<'a> {
    piece: Piece,
    domain: Domain<'a>,
}

impl Segment<'_> {
    fn displayed(piece: Piece) -> Self {
        Self {
            piece,
            domain: Domain::Displayed,
        }
    }
}

impl<'a> Contraction<'a> {
    fn segments(self, low: Ratio, high: Ratio) -> impl DoubleEndedIterator<Item = Segment<'a>> {
        let wing = self.wing.piece(low, high).map(Segment::displayed);
        let spline = self
            .expiry
            .spline(self.spline_bound(low), self.spline_bound(high));
        wing.into_iter().chain(spline.map(move |piece| Segment {
            piece,
            domain: Domain::Spline(self),
        }))
    }

    fn interval_mass(self, lo: Ratio, hi: Ratio, condition: Option<Condition>) -> f64 {
        let total = if let Some(c) = condition {
            c.mass
        } else if let Some(mass) = self.tails(lo).interval(self.tails(hi)) {
            return mass;
        } else {
            self.expiry.cumulative().total
        };
        self.segments(lo, hi).map(|s| s.piece.mass()).sum::<f64>() / total
    }

    fn quantile(self, p: f64, condition: Option<Condition>, coordinate: Coordinate) -> f64 {
        if let Some(c) = condition {
            return invert(self.segments(c.low_x(), c.high_x()), c.mass, p)
                .output(coordinate, self.forward);
        }
        let w = self.wing.weight / self.total;
        let log_x = if p <= w {
            self.wing.log_end + (p / w).ln() / self.wing.k
        } else {
            self.log_ratio(self.expiry.quantile_at(p, None))
        };
        Root::Log(log_x).output(coordinate, self.forward)
    }

    // Only the spline and right wing need original coordinates. Mapping
    // the join exactly also prevents a spurious sliver of the original wing.
    fn spline_bound(self, x: Ratio) -> Ratio {
        let left = Ratio(self.expiry.surface.curve(self.expiry.index).breaks()[0]);
        let log_x = x.0.ln();
        if log_x <= self.wing.log_end {
            return left;
        }
        Ratio(((log_x + self.log_mean) / self.s).exp().max(left.0))
    }

    fn log_ratio(self, Ratio(z): Ratio) -> f64 {
        self.s * z.ln() - self.log_mean
    }

    fn tails(self, x: Ratio) -> Tails {
        if x.0.is_nan() {
            return Tails {
                below: x.0,
                above: x.0,
            };
        }
        let log_x = x.0.max(0.).ln();
        if log_x <= self.wing.log_end {
            let below = self.wing.below_log(log_x) / self.total;
            return Tails {
                below,
                above: 1. - below,
            };
        }
        self.expiry.tails(self.spline_bound(x))
    }

    fn density(self, x: Ratio, coordinate: Coordinate, condition: Option<Condition>) -> f64 {
        let weight = match coordinate {
            Coordinate::Normalized | Coordinate::Price => DensityWeight::Unit,
            Coordinate::LogMoneyness => DensityWeight::Ratio,
        };
        let mass = condition.map_or(self.total, |c| c.mass);
        let density = match self.point(x, weight, mass) {
            ContractedPoint::Wing(_, _, log_density) => log_density.exp(),
            ContractedPoint::Spline(z) => {
                let density = self.expiry.density_at(z);
                match weight {
                    DensityWeight::Unit => scaled_product(&[density, z.0], &[x.0, self.s, mass]),
                    DensityWeight::Ratio => scaled_product(&[density, z.0], &[self.s, mass]),
                }
            }
            ContractedPoint::Invalid(value) => value,
        };
        match coordinate {
            Coordinate::Price => density / self.forward,
            _ => density,
        }
    }

    pub(super) fn scaled_dual(self, x: Ratio, scale: StrikeScale) -> Result<DualGreeks> {
        match self.point(x, DensityWeight::Unit, self.total) {
            ContractedPoint::Wing(side, tail, density) => Ok(scale.log_wing(side, tail, density)),
            ContractedPoint::Spline(z) => {
                let density = self.expiry.density_at(z);
                check_resolved(density)?;
                let tails = self.expiry.tails(z);
                let slope = match scale.kind {
                    OptionKind::Call => -tails.above,
                    OptionKind::Put => tails.below,
                };
                let (p, f) = (scale.premium, self.forward);
                let gamma = scaled_product(&[p, density, z.0], &[f, f, x.0, self.s, self.total]);
                Ok(DualGreeks {
                    delta: scaled_product(&[p, slope], &[f]),
                    gamma,
                })
            }
            ContractedPoint::Invalid(_) => bail!(UnfoldError::solver_failure(
                "invalid contracted wing premium"
            )),
        }
    }

    // Distribution and strike derivatives share the same joins and Jacobian.
    // Defer exponentiation until the caller has applied its native scale.
    fn point(self, x: Ratio, weight: DensityWeight, mass: f64) -> ContractedPoint {
        let log_x = x.0.ln();
        let curve = self.expiry.surface.curve(self.expiry.index);
        let grid = curve.breaks();
        if log_x <= self.wing.log_end {
            // Reconstruct the log mass before alpha * put can round in the subnormal range.
            let put = self.expiry.surface.resolve_zero(curve.put);
            let log_weight = put.ln() + curve.tails().0.ln() - grid[0].ln() - mass.ln();
            let tail = log_weight + self.wing.k * (log_x - self.wing.log_end);
            let density = self.wing.log_density(log_x, weight, log_weight);
            return ContractedPoint::Wing(OptionKind::Put, tail, density);
        }
        let z = self.spline_bound(x);
        let right = grid[grid.len() - 1];
        if z.0 <= right {
            return ContractedPoint::Spline(z);
        }
        let call = self.expiry.surface.resolve_zero(curve.right);
        if call < 0. || !call.is_finite() {
            return ContractedPoint::Invalid(call);
        }
        if call == 0. {
            return ContractedPoint::Wing(OptionKind::Call, f64::NEG_INFINITY, f64::NEG_INFINITY);
        }
        let lambda = curve.tails().1;
        let log_z = (log_x + self.log_mean) / self.s;
        let decay = if z.0.is_finite() {
            lambda * (z.0 - right)
        } else {
            // The inverse map can overflow even when lambda * z is small.
            (lambda.ln() + log_z).exp() * (1. - right * (-log_z).exp())
        };
        let log_tail = call.ln() - decay + lambda.ln() - mass.ln();
        let factor = match weight {
            DensityWeight::Unit => -log_x,
            DensityWeight::Ratio => 0.,
        };
        let log_density = log_tail + lambda.ln() + log_z + factor - self.s.ln();
        ContractedPoint::Wing(OptionKind::Call, log_tail, log_density)
    }
}

enum ContractedPoint {
    Spline(Ratio),
    // Option side, log tail mass, log density.
    Wing(OptionKind, f64, f64),
    Invalid(f64),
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
/// # fn example(expiry: unfold_core::Expiry<'_>) -> unfold_core::Result<()> {
/// let dist = expiry.distribution();
/// let lower = dist.quantile(0.10);
/// let upper = dist.quantile(0.90);
/// let within_10_pct = dist.normalized().prob_between(0.9, 1.1);
/// let downside = dist.condition(..expiry.forward())?;
/// let quartiles = downside.quantiles(&[0.25, 0.50, 0.75]);
/// # Ok(())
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
        // A projected endpoint can drift on conversion back to a ratio.
        // If both display identically, the CDF includes the entire interval
        // at that value and the strict upper tail contains none of it.
        if let Some(c) = self.condition {
            if let Some(end) = c.endpoints().rev().find(|end| end.display(self) == value) {
                return end.ratio;
            }
        }
        Ratio(self.coordinate.ratio(value, self.source.forward()))
    }

    fn output(&self, x: Ratio) -> f64 {
        if let Some(c) = self.condition {
            if let Some(end) = c.endpoints().find(|end| end.ratio == x) {
                return end.display(self);
            }
        }
        Root::Ratio(x).output(self.coordinate, self.source.forward())
    }

    fn clamp(&self, value: f64) -> f64 {
        self.condition.map_or(value, |c| {
            value.clamp(self.output(c.low_x()), self.output(c.high_x()))
        })
    }

    fn projected_bound(&self, bound: Bound<Endpoint>) -> Bound<Endpoint> {
        match bound {
            Included(end) if end.coordinate != self.coordinate && end.exclude_projection => {
                Excluded(end)
            }
            _ => bound,
        }
    }

    fn contains(&self, value: f64) -> bool {
        // Test before converting the query. Nearby log returns can round to the same ratio.
        self.condition.is_none_or(|c| {
            let display = |bound| self.projected_bound(bound).map(|end| end.display(self));
            (display(c.low), display(c.high)).contains(&value)
        })
    }

    fn intersect(
        &self,
        bound: Bound<&f64>,
        old: Bound<Endpoint>,
        limit: Ratio,
        tighter: fn(f64, f64) -> bool,
    ) -> Result<Bound<Endpoint>> {
        let (Included(&value) | Excluded(&value)) = bound else {
            return Ok(old);
        };
        let ratio = self.ratio(value);
        if !value.is_finite()
            || !ratio.0.is_finite()
            || (ratio == Ratio::ZERO && (value > 0. || self.coordinate == Coordinate::LogMoneyness))
        {
            bail!(UnfoldError::invalid_input(
                "unrepresentable distribution bound"
            ));
        }
        let displayed = self.output(limit);
        if tighter(value, displayed) {
            let exclude_projection = ratio == limit
                && match old {
                    Excluded(_) => true,
                    Included(end) => end.exclude_projection,
                    Unbounded => false,
                };
            return Ok(bound.map(|_| Endpoint {
                ratio,
                coordinate: self.coordinate,
                value,
                exclude_projection,
            }));
        }
        // On a tie keep the original projection, even when opening the bound.
        Ok(match (self.projected_bound(old), bound) {
            (Included(end), Excluded(_)) if value == displayed => Excluded(end),
            _ => old,
        })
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
        c.low = self.intersect(start, c.low, c.low_x(), |x, y| x > y)?;
        c.high = self.intersect(end, c.high, c.high_x(), |x, y| x < y)?;
        if c.low_x() >= c.high_x() {
            bail!(UnfoldError::invalid_input("empty distribution interval"));
        }
        // Sum each component before weighting, in the same order as interval_mass.
        let (low, high) = (c.low_x(), c.high_x());
        c.mass = match self.source {
            Source::Contracted(t) => t
                .segments(low, high)
                .map(|s| s.piece.checked_mass())
                .sum::<Result<f64>>()?,
            Source::Mixture(mix) => mix
                .components()
                .map(|(w, e)| {
                    let mass = e
                        .pieces(low, high)
                        .map(Piece::checked_mass)
                        .sum::<Result<f64>>()?;
                    Ok(w * mass)
                })
                .sum::<Result<f64>>()?,
        };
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
        if !self.contains(value) {
            return 0.;
        }
        let x = self.ratio(value);
        if x.0 <= 0. || !x.0.is_finite() {
            return 0.0;
        }
        match self.source {
            Source::Contracted(t) => t.density(x, self.coordinate, self.condition),
            Source::Mixture(mix) => self.mixture_density(mix, x),
        }
    }

    fn mixture_density(&self, mix: Mixture<'a>, x: Ratio) -> f64 {
        let density = mix.blend(|e| e.density_at(x));
        let density = density / self.condition.map_or(1., |c| c.mass);
        match self.coordinate {
            Coordinate::Price => density / self.source.forward(),
            Coordinate::Normalized => density,
            Coordinate::LogMoneyness => density * x.0,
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
        match self.source {
            Source::Contracted(t) => t.tails(x).below,
            Source::Mixture(mix) => mix.blend(|e| e.tails(x).below),
        }
    }

    /// Probability of finishing above `value`, retaining precision in the right tail.
    pub fn prob_above(&self, value: f64) -> f64 {
        self.above(self.ratio(value))
    }

    fn above(&self, x: Ratio) -> f64 {
        if self.condition.is_some() {
            return self.probability(x, Ratio::INFINITY);
        }
        match self.source {
            Source::Contracted(t) => t.tails(x).above,
            Source::Mixture(mix) => mix.blend(|e| e.tails(x).above),
        }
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
        let (a, b) = self.condition.map_or((Ratio(lo.0.max(0.)), hi), |c| {
            (Ratio(lo.0.max(c.low_x().0)), Ratio(hi.0.min(c.high_x().0)))
        });
        if a >= b {
            return 0.;
        }
        match self.source {
            Source::Contracted(t) => t.interval_mass(a, b, self.condition),
            Source::Mixture(mix) => mix.blend(|e| e.interval_mass(a, b, self.condition)),
        }
    }

    /// Fitted probability inside [the selected strike span](Expiry::quoted_strike_range)
    /// in any coordinate view. Coverage includes gaps between strikes and does
    /// not measure market confidence or how well quotes identify the density.
    /// Returns zero for a single strike and `None` for blends, contractions or without a two-sided
    /// quote.
    pub fn quoted_mass(&self) -> Option<f64> {
        let expiry = match self.source {
            Source::Mixture(Mixture::Fitted(e)) => e,
            Source::Mixture(Mixture::Blended { .. }) | Source::Contracted(_) => return None,
        };
        let (lo, hi) = expiry.quoted_strike_range()?;
        let forward = expiry.forward();
        Some(self.probability(Ratio(lo / forward), Ratio(hi / forward)))
    }

    /// Smallest value whose CDF reaches `p`, in the active coordinate.
    /// Returns `None` unless `0 < p < 1`.
    pub fn quantile(&self, p: f64) -> Option<f64> {
        if !(0.0 < p && p < 1.0) {
            return None;
        }
        let value = match self.source {
            Source::Mixture(Mixture::Fitted(e)) => self.output(e.quantile_at(p, self.condition)),
            Source::Contracted(t) => t.quantile(p, self.condition, self.coordinate),
            Source::Mixture(mix @ Mixture::Blended { .. }) => {
                let (low, high) = self.quantile_bracket(mix, p)?;
                self.output(self.blended_quantile(mix, p, low, high))
            }
        };
        Some(self.clamp(value))
    }

    fn quantile_bracket(&self, mix: Mixture<'a>, p: f64) -> Option<(Ratio, Ratio)> {
        // Drop inactive components before inversion. Conditioning can also
        // leave just one component with support inside the retained interval.
        let mut endpoints = mix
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

    fn blended_quantile(&self, mix: Mixture<'a>, p: f64, mut low: Ratio, mut high: Ratio) -> Ratio {
        // Positive ratios have the same ordering as their bit patterns.
        // Bisect to adjacent floats even for brackets spanning many decades.
        while high.0.to_bits() - low.0.to_bits() > 1 {
            let mid = Ratio(f64::from_bits((low.0.to_bits() + high.0.to_bits()) / 2));
            // At zero density only the CDF defines the plateau boundary.
            // Independently accumulated survival can disagree by one ULP.
            let empty = mix.blend(|e| e.density_at(mid)) == 0.;
            let before = if empty || p <= 0.5 {
                let below = self.below(mid);
                if empty && below == p {
                    return Self::plateau_start(mix, low, mid);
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
    fn plateau_start(mix: Mixture<'a>, low: Ratio, mid: Ratio) -> Ratio {
        mix.components()
            .filter_map(|(_, e)| e.pieces(low, mid).rev().find(|p| p.mass() > 0.))
            .fold(low, |start, p| if p.b > start { p.b } else { start })
    }
}

impl<'a> Expiry<'a> {
    pub(crate) fn checked_total_mass(self) -> Result<f64> {
        self.pieces(Ratio::ZERO, Ratio::INFINITY)
            .map(Piece::checked_mass)
            .sum()
    }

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
            log_end: end.0.ln(),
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

    pub(super) fn density_at(self, Ratio(x): Ratio) -> f64 {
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
        let total = if let Some(c) = condition {
            c.mass
        } else if let Some(mass) = self.tails(lo).interval(self.tails(hi)) {
            return mass;
        } else {
            self.cumulative().total
        };
        self.pieces(lo, hi).map(Piece::mass).sum::<f64>() / total
    }

    fn quantile_at(self, p: f64, condition: Option<Condition>) -> Ratio {
        if let Some(c) = condition {
            let pieces = self.pieces(c.low_x(), c.high_x()).map(Segment::displayed);
            return invert(pieces, c.mass, p).ratio();
        }
        let curve = self.surface.curve(self.index);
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
        if i == 0 {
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

impl Tails {
    // For small differences, integrate directly to avoid cancellation.
    fn interval(self, right: Self) -> Option<f64> {
        let mass = if self.below > right.above {
            self.above - right.above
        } else {
            right.below - self.below
        };
        (mass >= 1e-6).then_some(mass)
    }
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
    if p == 0. || p == 1. {
        return p;
    }
    let square = (1. - p) * l * l + p * r * r;
    let numerator = p * (l + r);
    if square.is_normal() && numerator.is_normal() {
        let x = numerator / (l + square.sqrt());
        if x <= 1. {
            return x;
        }
    }

    // Zero-mass spans are skipped by the caller. A rising triangle
    // needs no density arithmetic even when its height is subnormal.
    if l == 0. {
        return p.sqrt();
    }
    // Density scale cancels. Weight before squaring and multiply by the
    // smaller probability last so even a subnormal target retains its bits.
    let scale = l.max(r);
    let (l, r) = (l / scale, r / scale);
    let root = ((1. - p).sqrt() * l).hypot(p.sqrt() * r);
    if p <= 0.5 {
        p * ((l + r) / (l + root))
    } else {
        1. - (1. - p) * ((l + r) / (r + root))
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
    Power(f64, f64, f64), // exponent, weight, log of the upper bound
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
            Shape::Power(k, w, _) | Shape::Exponential(k, w) => k > 0. && w >= 0.,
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
            Shape::Power(k, w, log_b) => -w * (k * self.log_ratio(log_b)).exp_m1(),
            Shape::Exponential(k, w) => -w * (k * (a - b)).exp_m1(),
        }
    }

    fn log_ratio(self, log_b: f64) -> f64 {
        let (a, b) = (self.a.0, self.b.0);
        // Use the local difference only when b retains the full log boundary.
        if a >= 0.5 * b && log_b == b.ln() {
            ((a - b) / b).ln_1p()
        } else {
            a.ln() - log_b
        }
    }
}

#[derive(Clone, Copy)]
enum Direction {
    Forward,
    Backward,
}

// Keep the direct power root for linear views and its logarithm for underflow.
enum Root {
    Ratio(Ratio),
    Power { ratio: Ratio, log: f64 },
    Log(f64),
}

impl Root {
    fn ratio(self) -> Ratio {
        match self {
            Self::Ratio(x) | Self::Power { ratio: x, .. } => x,
            Self::Log(log) => Ratio(log.exp()),
        }
    }

    fn output(self, coordinate: Coordinate, forward: f64) -> f64 {
        match coordinate {
            Coordinate::Price => self.ratio().0 * forward,
            Coordinate::Normalized => self.ratio().0,
            Coordinate::LogMoneyness => match self {
                Self::Ratio(x) => x.0.ln(),
                Self::Power { log, .. } | Self::Log(log) => log,
            },
        }
    }
}

impl Domain<'_> {
    fn root(self, x: Ratio) -> Root {
        match self {
            Self::Displayed => Root::Ratio(x),
            Self::Spline(t) => Root::Log(t.log_ratio(x)),
        }
    }
}

// Work in conditional probabilities: target * total can underflow even
// when the retained mass is normal and the quantile is finite.
fn invert<'a>(pieces: impl DoubleEndedIterator<Item = Segment<'a>>, total: f64, p: f64) -> Root {
    if p <= 0.5 {
        invert_from(pieces, total, p, Direction::Forward)
    } else {
        invert_from(pieces.rev(), total, 1. - p, Direction::Backward)
    }
}

fn invert_from<'a>(
    pieces: impl Iterator<Item = Segment<'a>>,
    total: f64,
    mut target: f64,
    direction: Direction,
) -> Root {
    for Segment { piece, domain } in pieces {
        let raw = piece.mass();
        let mass = raw / total;
        // On equality keep moving left across any plateau to the preceding positive piece.
        if target > mass || (matches!(direction, Direction::Backward) && target == mass) {
            target -= mass;
            continue;
        }
        if target == 0. || target == mass {
            if let Shape::Power(_, _, log_b) = piece.shape {
                return Root::Power {
                    ratio: piece.b,
                    log: log_b,
                };
            }
            return domain.root(piece.b);
        }
        let fraction = target / mass;
        let wing_fraction = |weight: f64| fraction * (raw / weight);
        let (a, b) = (piece.a.0, piece.b.0);
        let x = match piece.shape {
            Shape::Line(l, r) => match direction {
                Direction::Forward => a + (b - a) * linear_quantile(l, r, fraction),
                Direction::Backward => b - (b - a) * linear_quantile(r, l, fraction),
            },
            Shape::Power(k, w, log_b) => {
                return match direction {
                    Direction::Forward => {
                        let arg = (k * piece.log_ratio(log_b)).exp() + wing_fraction(w);
                        Root::Power {
                            ratio: Ratio(b * arg.powf(1. / k)),
                            log: log_b + arg.ln() / k,
                        }
                    }
                    Direction::Backward => {
                        let offset = (-wing_fraction(w)).ln_1p() / k;
                        Root::Power {
                            ratio: Ratio(b * offset.exp()),
                            log: log_b + offset,
                        }
                    }
                };
            }
            Shape::Exponential(k, w) => match direction {
                Direction::Forward => a - (-wing_fraction(w)).ln_1p() / k,
                Direction::Backward => a - ((k * (a - b)).exp() + wing_fraction(w)).ln() / k,
            },
        };
        return domain.root(Ratio(x));
    }
    unreachable!("positive mass covers the smaller tail")
}

#[cfg(test)]
mod tests {
    use super::Coordinate;
    use super::PowerWing;
    use super::Ratio;
    use super::Segment;
    use super::invert;
    use super::linear_quantile;

    #[test]
    fn power_piece_can_have_coincident_displayed_bounds() {
        let wing = PowerWing {
            end: Ratio(1.),
            log_end: 1e-17,
            k: 1e17,
            weight: 1.,
        };
        let piece = wing.piece(Ratio(1.), Ratio::INFINITY).unwrap();
        assert_eq!(piece.a, piece.b);
        let mass = -(-1_f64).exp_m1();
        assert_eq!(piece.mass(), mass);
        for p in [0.25, 0.75] {
            let root = invert(std::iter::once(Segment::displayed(piece)), mass, p);
            let y = root.output(Coordinate::LogMoneyness, 1.);
            let expected = 1. + (-(1. - p) * mass).ln_1p();
            assert!((y * wing.k - expected).abs() < 1e-15);
        }
    }

    #[test]
    fn fitted_power_mass_preserves_one_ulp_width() {
        let b = 0.2_f64;
        let a = f64::from_bits(b.to_bits() - 1);
        let wing = PowerWing {
            end: Ratio(b),
            log_end: b.ln(),
            k: 1.,
            weight: 1.,
        };
        let piece = wing.piece(Ratio(a), Ratio(b)).unwrap();
        approx::assert_relative_eq!(
            piece.mass(),
            (b - a) / b,
            epsilon = 0.,
            max_relative = 1e-14
        );
    }

    #[test]
    fn linear_quantile_extreme_scales() {
        let tiny = f64::from_bits(1);
        for p in [tiny, 1e-320] {
            let x = linear_quantile(0., 3e-13, p);
            assert!(x > 0. && x * x == p);
            assert_eq!(linear_quantile(1e-200, 1e-200, p), p);
        }
        // Integrating from 0 to 1/2 under a line rising from 1 to 3
        // gives 3/8 of its area, regardless of density units.
        for scale in [1e-200, 1., 1e200] {
            let x = linear_quantile(scale, 3. * scale, 3. / 8.);
            assert!((x - 0.5).abs() <= f64::EPSILON);
            let y = linear_quantile(3. * scale, scale, 5. / 8.);
            assert!((y - 0.5).abs() <= f64::EPSILON);
        }
    }
}
