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

mod expectation;
mod integration;
mod statistics;
mod variance;

use std::ops::Bound;
use std::ops::Bound::Excluded;
use std::ops::Bound::Included;
use std::ops::Bound::Unbounded;
use std::ops::RangeBounds;

use exn::bail;

use crate::chain::OptionKind;
use crate::expiry::Contraction;
use crate::expiry::Coordinate;
use crate::expiry::Expiry;
use crate::expiry::Mixture;
use crate::expiry::Ratio;
use crate::expiry::Source;
use crate::expiry::distribution::integration::Center;
use crate::expiry::distribution::integration::exponential;
use crate::expiry::distribution::integration::integrate;
use crate::expiry::greeks::DualGreeks;
use crate::expiry::greeks::StickyScale;
use crate::expiry::greeks::StrikeScale;
use crate::expiry::greeks::SurfaceGreeks;
use crate::expiry::greeks::check_resolved;
use crate::support::error::Result;
use crate::support::error::UnfoldError;
use crate::support::numerics::scaled_product;

pub use crate::expiry::distribution::expectation::ExpectationEstimate;
pub use crate::expiry::distribution::expectation::ExpectationOptions;
pub use crate::expiry::distribution::statistics::Moments;
pub use crate::expiry::distribution::variance::ModelFreeVariance;
pub use crate::expiry::distribution::variance::VarianceBreakdown;

pub(crate) const DEFAULT_SHAPE_TOLERANCE: f64 = 1e-6;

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

// Keep the caller's coordinate until the curve actually needs a ratio.
// Two different log returns can project to the same ratio, even zero.
#[derive(Clone, Copy, Debug)]
enum Point {
    Ratio(Ratio),
    Log(f64),
}

impl From<Ratio> for Point {
    fn from(x: Ratio) -> Self {
        Self::Ratio(x)
    }
}

impl Point {
    fn ratio(self) -> Ratio {
        match self {
            Self::Ratio(x) => x,
            Self::Log(y) => Ratio(y.exp()),
        }
    }

    fn log(self) -> f64 {
        match self {
            Self::Ratio(x) if x.0 <= 0. => f64::NEG_INFINITY,
            Self::Ratio(x) => x.0.ln(),
            Self::Log(y) => y,
        }
    }

    fn before(self, other: Self) -> bool {
        match (self, other) {
            (Self::Ratio(a), Self::Ratio(b)) => a < b,
            _ => self.log() < other.log(),
        }
    }

    // Quantile brackets contain finite log returns or positive finite
    // ratios. Only the latter have the same ordering as their bit patterns.
    fn midpoint(self, high: Self) -> Option<Self> {
        if !self.before(high) {
            return None;
        }
        let mid = match (self, high) {
            (Self::Ratio(a), Self::Ratio(b)) => {
                let bits = a.0.to_bits().midpoint(b.0.to_bits());
                Self::Ratio(Ratio(f64::from_bits(bits)))
            }
            _ => Self::Log(self.log().midpoint(high.log())),
        };
        (self.before(mid) && mid.before(high)).then_some(mid)
    }

    fn is_nan(self) -> bool {
        match self {
            Self::Ratio(x) => x.0.is_nan(),
            Self::Log(y) => y.is_nan(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Endpoint {
    ratio: Ratio,
    coordinate: Coordinate,
    value: f64,
    // A tighter input can be included while its ratio is already excluded.
    exclude_projection: bool,
}

impl Endpoint {
    fn point(self) -> Point {
        match self.coordinate {
            Coordinate::LogMoneyness => Point::Log(self.value),
            _ => Point::Ratio(self.ratio),
        }
    }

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
    fn low(self) -> Point {
        match self.low {
            Included(x) | Excluded(x) => x.point(),
            Unbounded => Point::Ratio(Ratio::ZERO),
        }
    }

    fn high(self) -> Point {
        match self.high {
            Included(x) | Excluded(x) => x.point(),
            Unbounded => Point::Ratio(Ratio::INFINITY),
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

// Log returns require x f(x) and sticky gamma requires x² f(x).
#[derive(Clone, Copy)]
enum DensityWeight {
    Unit,
    Ratio,
    SquaredRatio,
}

impl PowerWing {
    fn log_density(self, log_x: f64, weight: DensityWeight, log_weight: f64) -> f64 {
        let distance = log_x - self.log_end;
        let power = match weight {
            DensityWeight::Unit => (self.k - 1.) * distance - self.log_end,
            DensityWeight::Ratio => self.k * distance,
            DensityWeight::SquaredRatio => (self.k + 1.) * distance + self.log_end,
        };
        log_weight + self.k.ln() + power
    }

    fn below_log(self, log_x: f64) -> f64 {
        if log_x == f64::NEG_INFINITY {
            return 0.;
        }
        self.weight * (self.k * (log_x - self.log_end)).exp()
    }

    fn piece(self, low: Point, high: Point) -> Option<Piece> {
        let a = low.ratio();
        let (b, log_b) = if high.log() < self.log_end {
            (high.ratio(), high.log())
        } else {
            (self.end, self.log_end)
        };
        // A narrow ratio interval can also have coincident logarithms.
        let width = match (low, high) {
            (Point::Ratio(_), Point::Ratio(_)) => -a.log_relative_to(b, log_b),
            _ => log_b - low.log(),
        };
        (width > 0.).then(|| Piece {
            a,
            b,
            shape: Shape::Power(self.k, self.below_log(log_b), log_b, width),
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
    fn segments(
        self,
        low: impl Into<Point>,
        high: impl Into<Point>,
    ) -> impl DoubleEndedIterator<Item = Segment<'a>> {
        let (low, high) = (low.into(), high.into());
        let wing = self.wing.piece(low, high).map(Segment::displayed);
        let spline = self
            .expiry
            .spline(self.spline_bound(low), self.spline_bound(high));
        wing.into_iter().chain(spline.map(move |piece| Segment {
            piece,
            domain: Domain::Spline(self),
        }))
    }

    fn interval_mass(self, lo: Point, hi: Point, condition: Option<Condition>) -> f64 {
        let total = if let Some(c) = condition {
            c.mass
        } else if let Some(mass) = self.tails(lo).interval(self.tails(hi)) {
            return mass;
        } else {
            self.expiry.cumulative().total
        };
        self.segments(lo, hi).map(|s| s.piece.mass()).sum::<f64>() / total
    }

    fn quantile(self, p: f64, condition: Option<Condition>) -> Option<Root> {
        // Construction already checked every piece and the total mass.
        if let Some(c) = condition {
            return invert(self.segments(c.low(), c.high()), c.mass, p);
        }
        let w = self.wing.weight / self.total;
        let log_x = if p <= w {
            self.wing.log_end + (p / w).ln() / self.wing.k
        } else {
            self.log_ratio(self.expiry.quantile_at(p, None)?.ratio())
        };
        Some(Root::Log(log_x))
    }

    // Only the spline and right wing need original coordinates. Mapping
    // the join exactly also prevents a spurious sliver of the original wing.
    fn spline_bound(self, x: impl Into<Point>) -> Ratio {
        let left = Ratio(self.expiry.surface.curve(self.expiry.index).breaks()[0]);
        let log_x = x.into().log();
        if log_x <= self.wing.log_end {
            return left;
        }
        Ratio(self.log_z(log_x).exp().max(left.0))
    }

    fn log_z(self, log_x: f64) -> f64 {
        (log_x + self.log_mean) / self.s
    }

    fn log_ratio(self, Ratio(z): Ratio) -> f64 {
        self.s * z.ln() - self.log_mean
    }

    fn tails(self, x: Point) -> Tails {
        if x.is_nan() {
            return Tails::NAN;
        }
        let log_x = x.log();
        if log_x <= self.wing.log_end {
            let below = self.wing.below_log(log_x) / self.total;
            return Tails {
                below,
                above: 1. - below,
            };
        }
        self.expiry.tails(self.spline_bound(x).into())
    }

    fn density(self, x: Point, coordinate: Coordinate, condition: Option<Condition>) -> f64 {
        let mass = condition.map_or(self.total, |c| c.mass);
        let density = self.density_at(x, coordinate, mass);
        match coordinate {
            Coordinate::Price => density / self.forward,
            _ => density,
        }
    }

    // Density in ratio or log units, before conversion to contract prices.
    fn density_at(self, x: impl Into<Point>, coordinate: Coordinate, mass: f64) -> f64 {
        let x = x.into();
        let weight = match coordinate {
            Coordinate::Normalized | Coordinate::Price => DensityWeight::Unit,
            Coordinate::LogMoneyness => DensityWeight::Ratio,
        };
        match self.point(x.log(), weight, mass) {
            ContractedPoint::Wing(_, _, log_density) => log_density.exp(),
            ContractedPoint::Spline(z) => {
                let density = self.expiry.density_at(z);
                match coordinate {
                    Coordinate::Normalized | Coordinate::Price => {
                        scaled_product(&[density, z.0], &[x.ratio().0, self.s, mass])
                    }
                    Coordinate::LogMoneyness => scaled_product(&[density, z.0], &[self.s, mass]),
                }
            }
            ContractedPoint::Invalid(value) => value,
        }
    }

    pub(super) fn scaled_dual(self, x: Ratio, scale: StrikeScale) -> Result<DualGreeks> {
        match self.point(x.0.ln(), DensityWeight::Unit, self.total) {
            ContractedPoint::Wing(side, tail, density) => Ok(scale.log_wing(side, tail, density)),
            ContractedPoint::Spline(z) => {
                let density = self.expiry.density_at(z);
                check_resolved(density)?;
                let tails = self.expiry.tails(z.into());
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

    pub(super) fn scaled_sticky(self, x: Ratio, scale: StickyScale) -> Result<SurfaceGreeks> {
        let m = scale.multiplier;
        let underlying = scale.underlying;
        // A density gap can put almost the entire first moment on either
        // side. Integrate the smaller side when parity would lose precision.
        let needs_direct = |side, delta: f64| side != scale.kind && delta.abs() > 0.5 * m;
        match self.point(x.0.ln(), DensityWeight::SquaredRatio, self.total) {
            ContractedPoint::Invalid(_) => bail!(UnfoldError::solver_failure(
                "invalid contracted wing premium"
            )),
            ContractedPoint::Wing(OptionKind::Put, _, log_density) => {
                // p - x p' = -x² f(x) / (k + 1) throughout the power wing,
                // including the part that can extend above the forward.
                if log_density == f64::NEG_INFINITY {
                    return Ok(scale.parity(OptionKind::Put, 0., 0.));
                }
                let delta = -(log_density - self.wing.k.ln_1p() + m.ln()).exp();
                let gamma = (log_density + m.ln() - underlying.ln()).exp();
                if needs_direct(OptionKind::Put, delta) {
                    // The partial power moment scales as (x / end)^(k + 1).
                    let log_fraction = (self.wing.k + 1.) * (x.0.ln() - self.wing.log_end);
                    let slice = self.left_power_moment(m)? * -log_fraction.exp_m1();
                    let left = self.expiry.surface.curve(self.expiry.index).breaks()[0];
                    let upper = self.spline_delta(Ratio(left), OptionKind::Call, m)?;
                    return Ok(scale.parity(OptionKind::Call, slice + upper, gamma));
                }
                Ok(scale.parity(OptionKind::Put, delta, gamma))
            }
            ContractedPoint::Wing(OptionKind::Call, log_tail, log_density) => {
                let gamma = (log_density + m.ln() - underlying.ln()).exp();
                let log_z = self.log_z(x.0.ln());
                let delta = self.right_moment(log_z, log_tail, m)?;
                if needs_direct(OptionKind::Call, delta) {
                    let z = log_z.exp();
                    if z.is_finite() {
                        let direct = -self.lower_moment(Ratio(z), m)?;
                        return Ok(scale.parity(OptionKind::Put, direct, gamma));
                    }
                }
                Ok(scale.parity(OptionKind::Call, delta, gamma))
            }
            ContractedPoint::Spline(z) => {
                let density = self.expiry.density_at(z);
                check_resolved(density)?;
                let gamma =
                    scaled_product(&[m, density, z.0, x.0], &[underlying, self.s, self.total]);
                let side = x.otm_side();
                let delta = self.spline_delta(z, side, m)?;
                if needs_direct(side, delta) {
                    let direct = self.spline_delta(z, scale.kind, m)?;
                    return Ok(scale.parity(scale.kind, direct, gamma));
                }
                Ok(scale.parity(side, delta, gamma))
            }
        }
    }

    // Sticky delta is a signed truncated first moment. Sum only positive
    // contributions, keeping both analytic wings out of the spline quadrature.
    fn spline_delta(self, z: Ratio, side: OptionKind, m: f64) -> Result<f64> {
        if side == OptionKind::Put {
            return Ok(-self.lower_moment(z, m)?);
        }
        let curve = self.expiry.surface.curve(self.expiry.index);
        let grid = curve.breaks();
        let right = Ratio(grid[grid.len() - 1]);
        let call = self.expiry.surface.resolve_zero(curve.right);
        check_resolved(call)?;
        let log_tail = call.ln() + curve.tails().1.ln() - self.total.ln();
        Ok(self.spline_moment(z, right, m)? + self.right_moment(right.0.ln(), log_tail, m)?)
    }

    fn spline_moment(self, low: Ratio, high: Ratio, m: f64) -> Result<f64> {
        let mut sum = 0.;
        for piece in self.expiry.spline(low, high) {
            let mass = piece.checked_mass()?;
            if mass > 0. {
                let mean = Segment::displayed(piece).centered(Center::log(Ratio(1.)), |y| {
                    (self.s * y - self.log_mean).exp()
                })?;
                sum += scaled_product(&[m, mass, mean], &[self.total]);
            }
        }
        Ok(sum)
    }

    fn left_power_moment(self, m: f64) -> Result<f64> {
        let curve = self.expiry.surface.curve(self.expiry.index);
        let left = curve.breaks()[0];
        let alpha = curve.tails().0;
        let put = self.expiry.surface.resolve_zero(curve.put);
        check_resolved(put)?;
        // On the power wing E[X | Z <= left] = X(left) k / (k + s),
        // where k = alpha - 1. A tiny k concentrates the mass near zero.
        let log_mass = put.ln() + alpha.ln() - left.ln() - self.total.ln();
        let log_mean = self.wing.log_end - (self.s / (alpha - 1.)).ln_1p();
        Ok((log_mass + log_mean + m.ln()).exp())
    }

    fn lower_moment(self, z: Ratio, m: f64) -> Result<f64> {
        let curve = self.expiry.surface.curve(self.expiry.index);
        let grid = curve.breaks();
        let (left, right) = (grid[0], grid[grid.len() - 1]);
        let power = self.left_power_moment(m)?;
        let body = self.spline_moment(Ratio(left), Ratio(z.0.min(right)), m)?;
        if z.0 <= right {
            return Ok(power + body);
        }
        let call = self.expiry.surface.resolve_zero(curve.right);
        check_resolved(call)?;
        if call == 0. {
            return Ok(power + body);
        }
        let lambda = curve.tails().1;
        let tail = bounded_exponential_moment(z.0 - right, lambda, call, m, self.total, |t| {
            self.log_ratio(Ratio(right + t)).exp()
        })?;
        Ok(power + body + tail)
    }

    // Given Z > z, Z = z + Exp(1) / lambda. Use this same expression at
    // the join and beyond it, even if the tail mass itself rounds to zero.
    fn right_moment(self, log_z: f64, log_tail: f64, m: f64) -> Result<f64> {
        if log_tail == f64::NEG_INFINITY {
            return Ok(0.);
        }
        let lambda = self.expiry.surface.curve(self.expiry.index).tails().1;
        let log_factor = log_exponential_moment(lambda.ln() + log_z, self.s)?;
        let log_x = self.s * log_z - self.log_mean;
        Ok((log_tail + log_x + m.ln() + log_factor).exp())
    }

    // Distribution and Greeks share the same joins and Jacobian.
    // Defer exponentiation until the caller has applied its native scale.
    fn point(self, log_x: f64, weight: DensityWeight, mass: f64) -> ContractedPoint {
        let curve = self.expiry.surface.curve(self.expiry.index);
        let grid = curve.breaks();
        if log_x <= self.wing.log_end {
            // Reconstruct the log mass before alpha * put can round in the subnormal range.
            let put = self.expiry.surface.resolve_zero(curve.put);
            if put < 0. || !put.is_finite() {
                return ContractedPoint::Invalid(put);
            }
            if put == 0. {
                return ContractedPoint::Wing(
                    OptionKind::Put,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                );
            }
            let log_weight = put.ln() + curve.tails().0.ln() - grid[0].ln() - mass.ln();
            let tail = log_weight + self.wing.k * (log_x - self.wing.log_end);
            let density = self.wing.log_density(log_x, weight, log_weight);
            return ContractedPoint::Wing(OptionKind::Put, tail, density);
        }
        let z = self.spline_bound(Point::Log(log_x));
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
        let log_z = self.log_z(log_x);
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
            DensityWeight::SquaredRatio => log_x,
        };
        let log_density = log_tail + lambda.ln() + log_z + factor - self.s.ln();
        ContractedPoint::Wing(OptionKind::Call, log_tail, log_density)
    }
}

// Integrate the bounded part of the right wing directly. For short intervals
// keep the width separate, even when lambda * width is subnormal. For long
// intervals use exponential coordinates to resolve mass close to the join.
fn bounded_exponential_moment(
    width: f64,
    lambda: f64,
    call: f64,
    m: f64,
    total: f64,
    value: impl Fn(f64) -> f64,
) -> Result<f64> {
    let decay = lambda * width;
    if decay < 0.5 {
        let mean = integrate(|u| value(u * width) * (-decay * u).exp())?;
        return Ok(scaled_product(
            &[m, call, lambda, lambda, width, mean],
            &[total],
        ));
    }
    let mean = exponential(decay, 1., |t| value(t / lambda))?;
    let mass = -(-decay).exp_m1();
    Ok(scaled_product(&[m, call, lambda, mass, mean], &[total]))
}

// Log of E[(1 + T/u)^s] for T ~ Exp(1), u = lambda*z and 0 < s < 1.
fn log_exponential_moment(log_u: f64, s: f64) -> Result<f64> {
    if log_u <= 0. {
        // I = u^(-s) exp(u) Gamma(1+s, u). Subtract the alternating
        // lower-gamma series where the upper gamma stays bounded away from zero.
        let u = log_u.exp();
        let a = 1. + s;
        let mut series = 1. / a;
        let mut term = 1.;
        // The first omitted term is at most 1 / (19! * 20).
        for n in 1..=18 {
            let n = f64::from(n);
            term *= -u / n;
            series += term / (a + n);
        }
        let upper = libm::tgamma(a) - u.powf(a) * series;
        return Ok(-s * log_u + (u.exp() * upper).ln());
    }

    // Integrate I - 1 to retain small corrections. Once 1/u is below
    // machine precision the next term is negligible relative to s/u.
    let inv_u = (-log_u).exp();
    if inv_u <= f64::EPSILON {
        return Ok((s * inv_u).ln_1p());
    }
    exponential(f64::INFINITY, 1., |t| (s * (t * inv_u).ln_1p()).exp_m1()).map(f64::ln_1p)
}

enum ContractedPoint {
    Spline(Ratio),
    // Option side, log tail mass, log density.
    Wing(OptionKind, f64, f64),
    Invalid(f64),
}

impl<'a> Mixture<'a> {
    fn distribution_components(self) -> impl Iterator<Item = (f64, Expiry<'a>)> {
        self.components().filter(|(w, _)| *w > 0.)
    }

    fn distribution_sum(self, f: impl Fn(Expiry<'a>) -> f64) -> f64 {
        self.distribution_components().map(|(w, e)| w * f(e)).sum()
    }

    // A single fitted law keeps raw units throughout conditioning. In a
    // blend each expiry must contribute its clock weight at full support.
    fn measure_components(self) -> impl Iterator<Item = (ComponentScale, Expiry<'a>)> {
        self.distribution_components().map(move |(weight, e)| {
            let scale = match self {
                Self::Fitted(_) => ComponentScale::raw(weight),
                Self::Blended { .. } => ComponentScale::blended(weight, e),
            };
            (scale, e)
        })
    }

    fn conditioned(self, c: Condition, f: impl Fn(Expiry<'a>) -> f64) -> f64 {
        // Match condition's sum before dividing so the full interval is exactly one.
        let sum = self
            .measure_components()
            .map(|(scale, e)| scale.weighted(f(e)))
            .sum::<Option<f64>>();
        if let Some(sum) = sum {
            return sum / c.mass;
        }
        // Subnormal contributions may already have rounded in c.mass.
        // Scale both sums identically so full mass stays exact across gaps.
        let sum = self
            .measure_components()
            .map(|(scale, e)| scale.apply(f(e), c.mass))
            .sum::<f64>();
        sum / self.scaled_retained(c)
    }

    fn scaled_retained(self, c: Condition) -> f64 {
        self.measure_components()
            .map(|(scale, e)| scale.apply(e.raw_mass(c.low(), c.high()), c.mass))
            .sum()
    }
}

#[derive(Clone, Copy)]
struct ComponentScale {
    weight: f64,
    total: f64,
    valid: bool,
}

impl ComponentScale {
    fn raw(weight: f64) -> Self {
        Self {
            weight,
            total: 1.,
            valid: true,
        }
    }

    fn blended(weight: f64, expiry: Expiry<'_>) -> Self {
        let cumulative = expiry.cumulative();
        Self {
            weight,
            total: cumulative.total,
            valid: cumulative.valid,
        }
    }

    fn checked(self) -> Result<Self> {
        if !self.valid || !self.total.is_finite() || self.total <= 0. {
            bail!(UnfoldError::solver_failure("invalid distribution mass"));
        }
        Ok(self)
    }

    fn weighted(self, value: f64) -> Option<f64> {
        // Match the CDF's order: one ULP can move a quantile across a gap.
        let weighted = self.weight * (value / self.total);
        (weighted.is_normal() || value == 0.).then_some(weighted)
    }

    fn apply(self, value: f64, mass: f64) -> f64 {
        if let Some(weighted) = self.weighted(value) {
            weighted / mass
        } else {
            scaled_product(&[self.weight, value], &[self.total, mass])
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
/// Density, probabilities and quantiles use the same unit-mass distribution.
/// Each fitted component treats negative knot densities within the default
/// shape tolerance (1e-6 in forward ratios) as zero and divides the density
/// by its total resolved mass before blending.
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

    fn point(&self, value: f64) -> Point {
        // A finite log bound can project to zero, outside linear support.
        if value <= 0. && self.coordinate != Coordinate::LogMoneyness {
            return Point::Ratio(Ratio::ZERO);
        }
        // On a shared projection the CDF includes the entire interval.
        if let Some(c) = self.condition {
            if let Some(end) = c.endpoints().rev().find(|end| end.display(self) == value) {
                return end.point();
            }
        }
        match self.coordinate {
            Coordinate::LogMoneyness => Point::Log(value),
            _ => Point::Ratio(Ratio(self.coordinate.ratio(value, self.source.forward()))),
        }
    }

    fn ratio(&self, value: f64) -> Ratio {
        self.point(value).ratio()
    }

    fn displayed_bounds(&self) -> (f64, f64) {
        let display = |bound, default| match bound {
            Included(end) | Excluded(end) => Endpoint::display(end, self),
            Unbounded => Root::Ratio(default).output(self.coordinate, self.source.forward()),
        };
        let (lo, hi) = self
            .condition
            .map_or((Unbounded, Unbounded), |c| (c.low, c.high));
        (display(lo, Ratio::ZERO), display(hi, Ratio::INFINITY))
    }

    fn clamp(&self, value: f64) -> f64 {
        let (lo, hi) = self.displayed_bounds();
        value.clamp(lo, hi)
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
        limit: Point,
        displayed: f64,
        tighter: fn(f64, f64) -> bool,
    ) -> Result<Bound<Endpoint>> {
        let (Included(&value) | Excluded(&value)) = bound else {
            return Ok(old);
        };
        let point = self.point(value);
        let ratio = point.ratio();
        if !value.is_finite() || !ratio.0.is_finite() || (ratio == Ratio::ZERO && value > 0.) {
            bail!(UnfoldError::invalid_input(
                "unrepresentable distribution bound"
            ));
        }
        // Nonpositive linear bounds precede every finite log endpoint,
        // including those whose displayed ratio is zero.
        let (input, previous) = if self.coordinate != Coordinate::LogMoneyness && value <= 0. {
            (point.log(), limit.log())
        } else {
            (value, displayed)
        };
        if tighter(input, previous) {
            let exclude_projection = ratio == limit.ratio()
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
            (Included(end), Excluded(_)) if input == previous => Excluded(end),
            _ => old,
        })
    }

    fn support(&self) -> (Point, Point) {
        self.condition
            .map_or((Ratio::ZERO.into(), Ratio::INFINITY.into()), |c| {
                (c.low(), c.high())
            })
    }

    fn for_each_segment(
        &self,
        mut visit: impl FnMut(f64, Segment<'a>) -> Result<()>,
    ) -> Result<()> {
        let (low, high) = self.support();
        // Normalize before multiplying by small offsets in remote wings.
        let mass = self.condition.map_or(1., |c| c.mass);
        match self.source {
            Source::Contracted(t) => t
                .segments(low, high)
                .try_for_each(|s| visit(s.piece.checked_mass()? / mass, s)),
            Source::Mixture(mix) => mix.measure_components().try_for_each(|(scale, e)| {
                let scale = scale.checked()?;
                e.pieces(low, high).try_for_each(|p| {
                    visit(scale.apply(p.checked_mass()?, mass), Segment::displayed(p))
                })
            }),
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
        let (lo, hi) = self.displayed_bounds();
        c.low = self.intersect(start, c.low, c.low(), lo, |x, y| x > y)?;
        c.high = self.intersect(end, c.high, c.high(), hi, |x, y| x < y)?;
        if !c.low().before(c.high()) {
            bail!(UnfoldError::invalid_input("empty distribution interval"));
        }
        // Sum each component before weighting, in the same order as raw_mass.
        let (low, high) = (c.low(), c.high());
        c.mass = match self.source {
            Source::Contracted(t) => t
                .segments(low, high)
                .map(|s| s.piece.checked_mass())
                .sum::<Result<f64>>()?,
            Source::Mixture(mix) => mix
                .measure_components()
                .map(|(scale, e)| {
                    let mass = e
                        .pieces(low, high)
                        .map(Piece::checked_mass)
                        .sum::<Result<f64>>()?;
                    Ok(scale.checked()?.apply(mass, 1.))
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

    /// Probability density per unit of the active coordinate. Integrating it
    /// over an interval gives [`prob_between`](Self::prob_between), including
    /// after conditioning.
    pub fn density(&self, value: f64) -> f64 {
        if value.is_nan() {
            return value;
        }
        if !value.is_finite() || !self.contains(value) {
            return 0.;
        }
        let x = self.point(value);
        if matches!(x, Point::Ratio(r) if r.0 <= 0. || !r.0.is_finite()) {
            return 0.0;
        }
        match self.source {
            Source::Contracted(t) => t.density(x, self.coordinate, self.condition),
            Source::Mixture(mix) => self.mixture_density(mix, x),
        }
    }

    fn mixture_density(&self, mix: Mixture<'a>, point: Point) -> f64 {
        let x = point.ratio();
        if !x.0.is_finite() {
            return 0.;
        }
        let mass = self.condition.map_or(1., |c| c.mass);
        let (jacobian, forward) = match self.coordinate {
            Coordinate::Price => (1., self.source.forward()),
            Coordinate::Normalized => (1., 1.),
            Coordinate::LogMoneyness => (x.0, 1.),
        };
        let sum = |unit: f64| {
            let mut rounded = false;
            let mut occupied = false;
            let mut density = 0.;
            for (weight, e) in mix.distribution_components() {
                // A fitted condition already stores the raw retained mass.
                let scale = match (mix, self.condition) {
                    (Mixture::Fitted(_), Some(_)) => ComponentScale::raw(weight),
                    _ => ComponentScale::blended(weight, e),
                };
                // A failed fit can have nonpositive mass. Keep its signed
                // density visible instead of reversing or erasing the defect.
                let total = if scale.total > 0. && scale.total.is_finite() {
                    scale.total
                } else {
                    1.
                };
                let (y, jacobian) = match (self.coordinate, point) {
                    (Coordinate::LogMoneyness, Point::Log(log_x)) if log_x < e.wing().log_end => {
                        let wing = e.wing();
                        (wing.k * wing.below_log(log_x), 1.)
                    }
                    _ => (e.density_at(x), jacobian),
                };
                rounded |= self.condition.is_some() && scale.weighted(y).is_none();
                if !y.is_normal() {
                    if let Some((log_y, premium)) = e.log_wing_density(point, self.coordinate) {
                        occupied = true;
                        let log =
                            log_y + weight.ln() - total.ln() - mass.ln() - forward.ln() - unit.ln();
                        density += log.exp().copysign(premium);
                        continue;
                    }
                    if y == 0. {
                        continue;
                    }
                }
                occupied = true;
                density += scaled_product(&[weight, y, jacobian], &[total, mass, forward, unit]);
            }
            occupied.then(|| match self.condition {
                Some(c) if rounded => density / mix.scaled_retained(c),
                _ => density,
            })
        };
        // Add tiny contributions before rounding to subnormal units.
        match sum(1.) {
            None => 0.,
            Some(y) if matches!(mix, Mixture::Blended { .. }) && y.abs() < f64::MIN_POSITIVE => {
                // Large signed contributions can cancel before rescaling overflows.
                match sum(f64::EPSILON).map(|v| v * f64::EPSILON) {
                    Some(wide) if wide.is_finite() => wide,
                    _ => y,
                }
            }
            Some(y) => y,
        }
    }

    /// Probability of finishing at or below `value` in the active coordinate.
    pub fn cdf(&self, value: f64) -> f64 {
        self.below(self.point(value))
    }

    fn below(&self, x: Point) -> f64 {
        if self.condition.is_some() {
            return self.probability(Ratio::ZERO.into(), x);
        }
        match self.source {
            Source::Contracted(t) => t.tails(x).below,
            Source::Mixture(mix) => mix.distribution_sum(|e| e.tails(x).below),
        }
    }

    /// Probability of finishing above `value`, retaining precision in the right tail.
    pub fn prob_above(&self, value: f64) -> f64 {
        self.above(self.point(value))
    }

    fn above(&self, x: Point) -> f64 {
        if self.condition.is_some() {
            return self.probability(x, Ratio::INFINITY.into());
        }
        match self.source {
            Source::Contracted(t) => t.tails(x).above,
            Source::Mixture(mix) => mix.distribution_sum(|e| e.tails(x).above),
        }
    }

    /// Probability of finishing in `(lo, hi]`. Empty or reversed intervals have zero mass.
    pub fn prob_between(&self, lo: f64, hi: f64) -> f64 {
        self.probability(self.point(lo), self.point(hi))
    }

    fn probability(&self, lo: Point, hi: Point) -> f64 {
        if lo.is_nan() || hi.is_nan() {
            return f64::NAN;
        }
        let (low, high) = self.support();
        let a = if lo.before(low) { low } else { lo };
        let b = if high.before(hi) { high } else { hi };
        if !a.before(b) {
            return 0.;
        }
        match self.source {
            Source::Contracted(t) => t.interval_mass(a, b, self.condition),
            Source::Mixture(mix) => match self.condition {
                None => mix.distribution_sum(|e| e.interval_mass(a, b)),
                Some(c) => mix.conditioned(c, |e| e.raw_mass(a, b)),
            },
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
        Some(self.probability(Ratio(lo / forward).into(), Ratio(hi / forward).into()))
    }

    /// Smallest value whose CDF reaches `p`, in the active coordinate.
    /// Returns `None` for probabilities outside (0, 1), invalid component
    /// mass, or an unrepresentable quantile in the active coordinate.
    pub fn quantile(&self, p: f64) -> Option<f64> {
        if !(0.0 < p && p < 1.0) {
            return None;
        }
        let root = match self.source {
            Source::Mixture(Mixture::Fitted(e)) => e.quantile_at(p, self.condition)?,
            Source::Contracted(t) => t.quantile(p, self.condition)?,
            Source::Mixture(mix @ Mixture::Blended { .. }) => self.blended_quantile(mix, p)?,
        };
        // Check before projecting rounding drift back onto an input endpoint.
        let value = root.checked_output(self.coordinate, self.source.forward())?;
        Some(self.clamp(value))
    }

    fn blended_quantile(&self, mix: Mixture<'a>, p: f64) -> Option<Root> {
        // Only a zero retained mass removes a component. An inversion
        // failure in either contributing component invalidates the bracket.
        let mut endpoints = mix.distribution_components().filter_map(|(_, e)| {
            let mut condition = self.condition;
            if let Some(c) = &mut condition {
                c.mass = e.raw_mass(c.low(), c.high());
                if c.mass == 0. {
                    return None;
                }
            }
            Some(e.quantile_at(p, condition))
        });
        let first = endpoints.next()??;
        let Some(second) = endpoints.next() else {
            return Some(first);
        };
        let (mut low, mut high) = self.quantile_bracket(first, second?, p)?;
        while let Some(mid) = low.midpoint(high) {
            // At zero density only the CDF defines the plateau boundary.
            // Independently accumulated survival can disagree by one ULP.
            let empty = mix.distribution_components().all(|(_, e)| e.empty_at(mid));
            let before = if empty || p <= 0.5 {
                let below = self.below(mid);
                if empty && below == p {
                    return Some(Root::Ratio(Self::plateau_start(
                        mix,
                        low.ratio(),
                        mid.ratio(),
                    )));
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
        Some(match high {
            Point::Log(y) => Root::Log(y),
            Point::Ratio(x) => Root::Ratio(x),
        })
    }

    fn quantile_bracket(&self, first: Root, second: Root, p: f64) -> Option<(Point, Point)> {
        // A component can exceed the ratio range while the mixture
        // quantile is representable. Check the mixture at that boundary.
        let endpoint = |root: Root| match root {
            Root::Ratio(Ratio(f64::INFINITY)) => {
                let end = Ratio(f64::MAX);
                (self.above(end.into()) <= 1. - p).then_some(Root::Ratio(end))
            }
            Root::Power {
                ratio: Ratio::ZERO,
                log,
            } if log.is_finite() && self.coordinate != Coordinate::LogMoneyness => {
                let start = Ratio(f64::from_bits(1));
                Some(if self.below(start.into()) < p {
                    Root::Ratio(start)
                } else {
                    Root::Log(log)
                })
            }
            _ => Some(root),
        };
        let (first, second) = (endpoint(first)?, endpoint(second)?);
        // If the first positive ratio already reaches p, retain both logs
        // until the final conversion decides whether the result rounds to zero.
        let log = self.coordinate == Coordinate::LogMoneyness
            || matches!(first, Root::Log(_))
            || matches!(second, Root::Log(_));
        let point = |root: Root| {
            if log {
                root.checked_output(Coordinate::LogMoneyness, 1.)
                    .map(Point::Log)
            } else {
                root.checked_output(Coordinate::Normalized, 1.)
                    .map(|x| Point::Ratio(Ratio(x)))
            }
        };
        let (a, b) = (point(first)?, point(second)?);
        Some(if a.before(b) { (a, b) } else { (b, a) })
    }

    // Stop at the last occupied span, even when the CDF rounds to the
    // plateau probability slightly before the exact boundary.
    fn plateau_start(mix: Mixture<'a>, low: Ratio, mid: Ratio) -> Ratio {
        mix.distribution_components()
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

    fn pieces(
        self,
        low: impl Into<Point>,
        high: impl Into<Point>,
    ) -> impl DoubleEndedIterator<Item = Piece> + 'a {
        let (low, high) = (low.into(), high.into());
        self.wing()
            .piece(low, high)
            .into_iter()
            .chain(self.spline(low.ratio(), high.ratio()))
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

    // Throughout either analytic wing the premium determines support.
    // A positive density can round to zero long before the tail mass does.
    fn empty_at(self, point: Point) -> bool {
        let wing = self.wing();
        if point.log() < wing.log_end {
            return wing.weight == 0.;
        }
        let curve = self.surface.curve(self.index);
        let grid = curve.breaks();
        let x = point.ratio();
        if x.0 > grid[grid.len() - 1] {
            return self.surface.resolve_zero(curve.right) == 0.;
        }
        self.density_at(x) == 0.
    }

    // A ratio density outside floating-point range may still be finite in
    // the requested units. Keep the resolved premium for its sign.
    fn log_wing_density(self, point: Point, coordinate: Coordinate) -> Option<(f64, f64)> {
        let x = point.ratio().0;
        let curve = self.surface.curve(self.index);
        let grid = curve.breaks();
        let right = grid[grid.len() - 1];
        let (alpha, rate) = curve.tails();
        if point.log() < self.wing().log_end {
            let put = self.surface.resolve_zero(curve.put);
            if put == 0. {
                return None;
            }
            let log_mass = put.abs().ln() + alpha.ln() - grid[0].ln();
            let weight = match coordinate {
                Coordinate::Normalized | Coordinate::Price => DensityWeight::Unit,
                Coordinate::LogMoneyness => DensityWeight::Ratio,
            };
            let log_y = self.wing().log_density(point.log(), weight, log_mass);
            Some((log_y, put))
        } else if x > right {
            let call = self.surface.resolve_zero(curve.right);
            (call != 0.).then(|| {
                let log_y = call.abs().ln() + 2. * rate.ln() - rate * (x - right);
                let log_y = match coordinate {
                    Coordinate::Normalized | Coordinate::Price => log_y,
                    Coordinate::LogMoneyness => log_y + x.ln(),
                };
                (log_y, call)
            })
        } else {
            None
        }
    }

    fn raw_mass(self, lo: Point, hi: Point) -> f64 {
        self.pieces(lo, hi).map(Piece::mass).sum()
    }

    fn interval_mass(self, lo: Point, hi: Point) -> f64 {
        if matches!(hi, Point::Log(y) if y <= self.wing().log_end) {
            return self.raw_mass(lo, hi) / self.cumulative().total;
        }
        self.tails(lo)
            .interval(self.tails(hi))
            .unwrap_or_else(|| self.raw_mass(lo, hi) / self.cumulative().total)
    }

    fn quantile_at(self, p: f64, condition: Option<Condition>) -> Option<Root> {
        let mass = self.cumulative();
        if !mass.valid || !mass.total.is_finite() || mass.total <= 0. {
            return None;
        }
        if let Some(c) = condition {
            let pieces = self.pieces(c.low(), c.high()).map(Segment::displayed);
            return invert(pieces, c.mass, p);
        }
        let curve = self.surface.curve(self.index);
        let grid = curve.breaks();
        let (power, rate) = curve.tails();
        // Search the smaller tail so a tiny survival probability is never
        // reconstructed by subtracting a rounded CDF from one.
        let i = if p <= 0.5 {
            mass.nodes.partition_point(|node| node.below < p)
        } else {
            mass.nodes.partition_point(|node| node.above > 1. - p)
        };
        let last = grid.len() - 1;
        if i == 0 {
            let fraction = p / mass.nodes[0].below;
            let k = power - 1.;
            Some(Root::Power {
                ratio: Ratio(grid[0] * fraction.powf(1. / k)),
                log: grid[0].ln() + fraction.ln() / k,
            })
        } else if i > last {
            let x = grid[last] + (mass.nodes[last].above / (1.0 - p)).ln() / rate;
            Some(Root::Ratio(Ratio(x)))
        } else {
            let left = mass.nodes[i - 1];
            let right = mass.nodes[i];
            let fraction = if p > 0.5 {
                (left.above - (1. - p)) / (left.above - right.above)
            } else {
                (p - left.below) / (right.below - left.below)
            };
            let segment = LinearDensity::new(self, i - 1);
            let x = grid[i - 1] + segment.h * linear_quantile(segment.f0, segment.f1, fraction);
            Some(Root::Ratio(Ratio(x)))
        }
    }

    fn cumulative(self) -> &'a Cumulative {
        self.surface.cumulative[self.index].get_or_init(|| Cumulative::new(self))
    }

    fn tails(self, point: Point) -> Tails {
        if let Point::Log(y) = point {
            let wing = self.wing();
            if y == wing.log_end {
                return self.cumulative().nodes[0];
            }
            if y < wing.log_end {
                let join = self.cumulative().nodes[0];
                let decay = wing.k * (y - wing.log_end);
                let below = join.below * decay.exp();
                let above = if below > 0.5 {
                    join.above - join.below * decay.exp_m1()
                } else {
                    1. - below
                };
                return Tails { below, above };
            }
        }
        let x = point.ratio().0;
        if x <= 0.0 {
            return Tails {
                below: 0.0,
                above: 1.0,
            };
        }
        if x.is_nan() {
            return Tails::NAN;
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
    const NAN: Self = Self {
        below: f64::NAN,
        above: f64::NAN,
    };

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
    valid: bool,
}

impl Cumulative {
    fn new(expiry: Expiry<'_>) -> Self {
        let len = expiry.surface.curve(expiry.index).breaks().len();
        let mut nodes = vec![Tails::default(); len];
        let mut total = 0.;
        let mut valid = true;
        // The final right wing contributes to the total but has no following knot.
        for (i, piece) in expiry.pieces(Ratio::ZERO, Ratio::INFINITY).enumerate() {
            total += piece.checked_mass().unwrap_or_else(|_| {
                valid = false;
                piece.mass()
            });
            if let Some(node) = nodes.get_mut(i) {
                node.below = total;
            }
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
        for node in &mut nodes {
            node.below = (node.below / total).min(1.0);
            node.above = (node.above / total).min(1.0);
        }
        Self {
            nodes,
            total,
            valid,
        }
    }
}

// Wing weights are the mass from the near endpoint out to zero or infinity.
#[derive(Clone, Copy)]
enum Shape {
    Line(f64, f64),
    Power(f64, f64, f64, f64), // exponent, weight, log upper bound, log width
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
            Shape::Power(k, w, ..) | Shape::Exponential(k, w) => k > 0. && w >= 0.,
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
            Shape::Power(k, w, _, width) => -w * (-k * width).exp_m1(),
            Shape::Exponential(k, w) => -w * (k * (a - b)).exp_m1(),
        }
    }
}

impl Ratio {
    fn log_relative_to(self, end: Ratio, log_b: f64) -> f64 {
        let (a, b) = (self.0, end.0);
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

    fn checked_output(self, coordinate: Coordinate, forward: f64) -> Option<f64> {
        let value = self.output(coordinate, forward);
        (value.is_finite() && (coordinate == Coordinate::LogMoneyness || value > 0.))
            .then_some(value)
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
fn invert<'a>(
    pieces: impl DoubleEndedIterator<Item = Segment<'a>>,
    total: f64,
    p: f64,
) -> Option<Root> {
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
) -> Option<Root> {
    for Segment { piece, domain } in pieces {
        let raw = piece.mass();
        let mass = raw / total;
        // On equality keep moving left across any plateau to the preceding positive piece.
        if target > mass || (matches!(direction, Direction::Backward) && target == mass) {
            target -= mass;
            continue;
        }
        if target == 0. || target == mass {
            if let Shape::Power(_, _, log_b, _) = piece.shape {
                return Some(Root::Power {
                    ratio: piece.b,
                    log: log_b,
                });
            }
            return Some(domain.root(piece.b));
        }
        let fraction = target / mass;
        let wing_fraction = |weight: f64| fraction * (raw / weight);
        let (a, b) = (piece.a.0, piece.b.0);
        let x = match piece.shape {
            Shape::Line(l, r) => match direction {
                Direction::Forward => a + (b - a) * linear_quantile(l, r, fraction),
                Direction::Backward => b - (b - a) * linear_quantile(r, l, fraction),
            },
            Shape::Power(k, w, log_b, width) => {
                // Near the upper bound preserve the missing fraction.
                // For a deep lower tail retain its probability directly.
                let removed = match direction {
                    Direction::Forward => (1. - fraction) * (raw / w),
                    Direction::Backward => wing_fraction(w),
                };
                if matches!(direction, Direction::Forward) && removed > 0.5 {
                    let arg = (-k * width).exp() + wing_fraction(w);
                    return Some(Root::Power {
                        ratio: Ratio(b * arg.powf(1. / k)),
                        log: log_b + arg.ln() / k,
                    });
                }
                let offset = (-removed).ln_1p() / k;
                return Some(Root::Power {
                    ratio: Ratio(b * offset.exp()),
                    log: log_b + offset,
                });
            }
            Shape::Exponential(k, w) => match direction {
                Direction::Forward => a - (-wing_fraction(w)).ln_1p() / k,
                Direction::Backward => a - ((k * (a - b)).exp() + wing_fraction(w)).ln() / k,
            },
        };
        return Some(domain.root(Ratio(x)));
    }
    None
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;
    use std::iter;

    use super::*;

    #[test]
    fn bounded_exponential_moment_agrees_at_half_decay() -> crate::Result<()> {
        // With lambda = 2 the prefactors give unit mass before truncation.
        // Integrate sqrt(1 + t/2) exp(-t) over [0, 1/2] by parts.
        let at = |width| bounded_exponential_moment(width, 2., 0.25, 3., 1.5, |x| (1. + x).sqrt());
        let edge = 0.25_f64;
        let left = at(f64::from_bits(edge.to_bits() - 1))?;
        let right = at(edge)?;
        let expected = 1. - (-0.5_f64).exp() * 1.25_f64.sqrt()
            + (PI / 8.).sqrt()
                * 2_f64.exp()
                * (libm::erfc(2_f64.sqrt()) - libm::erfc(2.5_f64.sqrt()));
        approx::assert_relative_eq!(left, right, epsilon = 0., max_relative = 1e-14);
        approx::assert_relative_eq!(right, expected, epsilon = 0., max_relative = 1e-14);
        Ok(())
    }

    #[test]
    fn exponential_moment_is_continuous_at_unit_decay() -> crate::Result<()> {
        for s in [1e-17, 1e-6, 0.25, 0.5, 0.75, 1. - 1e-9] {
            let series = log_exponential_moment(0., s)?.exp();
            let integral = log_exponential_moment(f64::EPSILON, s)?.exp();
            approx::assert_relative_eq!(series, integral, max_relative = 1e-13);
        }
        Ok(())
    }

    #[test]
    fn power_piece_can_have_coincident_displayed_bounds() {
        let wing = PowerWing {
            end: Ratio(1.),
            log_end: 1e-17,
            k: 1e17,
            weight: 1.,
        };
        let piece = wing
            .piece(Ratio(1.).into(), Ratio::INFINITY.into())
            .unwrap();
        assert_eq!(piece.a, piece.b);
        let mass = -(-1_f64).exp_m1();
        assert_eq!(piece.mass(), mass);
        for p in [0.25, 0.75] {
            let root = invert(iter::once(Segment::displayed(piece)), mass, p).unwrap();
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
        let piece = wing.piece(Ratio(a).into(), Ratio(b).into()).unwrap();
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
