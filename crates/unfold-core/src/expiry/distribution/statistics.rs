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

use std::ops::Bound;
use std::ops::RangeBounds;

use exn::bail;
use ricemath_quad::Options;
use ricemath_quad::Pair;
use ricemath_quad::Workspace;
use ricemath_quad::qag;

use super::Contraction;
use super::Coordinate;
use super::Distribution;
use super::Domain;
use super::Expiry;
use super::Mixture;
use super::Piece;
use super::PowerWing;
use super::Ratio;
use super::Segment;
use super::Shape;
use super::Source;
use crate::Result;
use crate::UnfoldError;

/// Central statistics in the distribution's active units.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Moments {
    /// Expected value.
    pub mean: f64,
    /// Second central moment.
    pub variance: f64,
    /// Standardized third moment, undefined for a point mass.
    pub skewness: Option<f64>,
    /// Standardized fourth moment minus three, undefined for a point mass.
    pub excess_kurtosis: Option<f64>,
}

impl<'a> Contraction<'a> {
    pub(in crate::expiry) fn new(expiry: Expiry<'a>, maturity: f64, forward: f64) -> Result<Self> {
        let s = (maturity / expiry.maturity()).sqrt();
        // Keep the O(s) shift when the mean rounds to one.
        let (delta_sum, total) = Self::power_sum(expiry, s, f64::exp_m1)?;
        let delta = delta_sum / total;
        let log_mean = if delta > -0.5 {
            delta.ln_1p()
        } else {
            // Near -1 the difference loses precision instead.
            let (sum, _) = Self::power_sum(expiry, s, f64::exp)?;
            (sum / total).ln()
        };
        let wing = expiry.wing();
        let log_end = s * wing.log_end - log_mean;
        let end = log_end.exp();
        let k = wing.k / s;
        let positive = |x: f64| x.is_finite() && x > 0.;
        if !(positive(s)
            && positive(total)
            && log_mean.is_finite()
            && log_end.is_finite()
            && positive(end)
            && positive(k))
        {
            bail!(UnfoldError::solver_failure(
                "invalid contracted distribution"
            ));
        }
        Ok(Self {
            wing: PowerWing {
                end: Ratio(end),
                log_end,
                k,
                weight: wing.weight,
            },
            expiry,
            forward,
            s,
            total,
            log_mean,
        })
    }

    fn power_sum(expiry: Expiry<'_>, s: f64, exp: impl Fn(f64) -> f64) -> Result<(f64, f64)> {
        let mut total = 0.;
        let mut sum = 0.;
        for piece in expiry.pieces(Ratio::ZERO, Ratio::INFINITY) {
            let mass = piece.checked_mass()?;
            if mass > 0. {
                let mean = match piece.shape {
                    Shape::Power(k, _, log_b) => exp(s * log_b - (s / k).ln_1p()),
                    _ => Segment::displayed(piece)
                        .centered(Center::log(Ratio(1.)), |y| exp(s * y))?,
                };
                sum += mass * mean;
            }
            total += mass;
        }
        Ok((sum, total))
    }

    // Integrate only the OTM side. Relative to the inverse strike the
    // absolute payoff is x |exp(s log(z / h(x))) - 1|.
    pub(in crate::expiry) fn time_value(self, x: Ratio) -> Result<f64> {
        let log_x = x.0.ln();
        if log_x <= self.wing.log_end {
            let put = self.wing.below_log(log_x) / self.total * (x.0 / (self.wing.k + 1.));
            return Ok(put - (x.0 - 1.).max(0.));
        }
        let strike = self.spline_bound(x);
        if strike == Ratio::INFINITY {
            return Ok(0.);
        }
        let (low, high) = if x.0 <= 1. {
            (Ratio::ZERO, strike)
        } else {
            (strike, Ratio::INFINITY)
        };
        let mut premium = 0.;
        for piece in self.expiry.pieces(low, high) {
            let mass = piece.mass();
            if mass > 0. {
                premium += mass
                    * Segment::displayed(piece)
                        .centered(Center::log(strike), |y| (self.s * y).exp_m1().abs())?;
            }
        }
        Ok(x.0 * (premium / self.total))
    }
}

impl<'a> Distribution<'a> {
    /// Expected value in the current coordinate.
    pub fn mean(&self) -> Result<f64> {
        if let Some(mean) = self.known_mean() {
            return Ok(mean);
        }
        let (mean, ..) = self.first_pass()?;
        Ok(mean * self.scale())
    }

    fn known_mean(&self) -> Option<f64> {
        match self.source {
            Source::Mixture(_) => None,
            Source::Contracted(_) => (self.condition.is_none()
                && self.coordinate != Coordinate::LogMoneyness)
                .then(|| self.output(Ratio(1.))),
        }
    }

    fn scale(&self) -> f64 {
        if self.coordinate == Coordinate::Price {
            self.source.forward()
        } else {
            1.
        }
    }

    fn axis(&self) -> Axis {
        match self.coordinate {
            Coordinate::Price | Coordinate::Normalized => Axis::Linear,
            Coordinate::LogMoneyness => Axis::Log,
        }
    }

    fn bounds(&self) -> (Ratio, Ratio) {
        self.condition
            .map_or((Ratio::ZERO, Ratio::INFINITY), |c| (c.low_x(), c.high_x()))
    }

    fn for_each_segment(
        &self,
        mut visit: impl FnMut(f64, Segment<'a>) -> Result<()>,
    ) -> Result<()> {
        let (low, high) = self.bounds();
        match self.source {
            Source::Contracted(t) => t.segments(low, high).try_for_each(|s| visit(1., s)),
            Source::Mixture(mix) => mix.components().try_for_each(|(w, e)| {
                e.pieces(low, high)
                    .try_for_each(|p| visit(w, Segment::displayed(p)))
            }),
        }
    }

    fn first_pass(&self) -> Result<(f64, Center, f64)> {
        let mut center = Center {
            axis: self.axis(),
            origin: Ratio::ZERO,
            displacement: 0.,
            unit: 1.,
        };
        // Normalize before multiplying by small offsets in remote wings.
        let normalizer = self.condition.map_or(1., |c| c.mass);
        let mut mass = 0.;
        let mut sum = 0.;
        self.for_each_segment(|w, p| {
            let weight = w * p.piece.checked_mass()?;
            if weight == 0. {
                return Ok(());
            }
            if mass == 0. {
                center.origin = p.origin(center.axis);
            }
            mass += weight;
            sum += (weight / normalizer) * p.centered(center, |x| x)?;
            Ok(())
        })?;
        center.displacement = sum / (mass / normalizer);
        let origin = match center.axis {
            Axis::Linear => center.origin.0,
            Axis::Log => center.origin.0.ln(),
        };
        let mean = origin + center.displacement;
        if !(mean * self.scale()).is_finite() {
            bail!(UnfoldError::solver_failure("non-finite distribution mean"));
        }
        Ok((mean, center, mass))
    }

    /// Integrate about the mean to avoid subtracting nearly equal raw moments.
    pub fn moments(&self) -> Result<Moments> {
        let (mean, mut center, total) = self.first_pass()?;
        let mean = self.known_mean().unwrap_or_else(|| mean * self.scale());
        let expectation = |center, f: fn(f64) -> f64| -> Result<f64> {
            let mut sum = 0.;
            self.for_each_segment(|w, p| {
                let weight = w * p.piece.mass() / total;
                if weight > 0. {
                    sum += weight * p.centered(center, f)?;
                }
                Ok(())
            })?;
            Ok(sum)
        };
        // Mean absolute deviation tracks the occupied scale even in tiny or unbounded wings.
        center.unit = expectation(center, f64::abs)?;
        if center.unit == 0. {
            return Ok(Moments {
                mean,
                variance: 0.,
                skewness: None,
                excess_kurtosis: None,
            });
        }
        let second = expectation(center, |x| x * x)?;
        let third = expectation(center, |x| x.powi(3))?;
        let fourth = expectation(center, |x| x.powi(4))?;
        let scale = self.scale();
        let unit = center.unit * scale;
        let variance = second * unit * unit;
        let skewness = (second > 0.).then(|| third / (second * second.sqrt()));
        let excess_kurtosis = (second > 0.).then(|| fourth / second.powi(2) - 3.);
        if !variance.is_finite()
            || variance < 0.
            || skewness
                .into_iter()
                .chain(excess_kurtosis)
                .any(|v| !v.is_finite())
        {
            bail!(UnfoldError::solver_failure(
                "non-finite distribution moments"
            ));
        }
        Ok(Moments {
            mean,
            variance,
            skewness,
            excess_kurtosis,
        })
    }

    /// Leftmost density maximum, or None if no leftmost maximizer exists.
    pub fn mode(&self) -> Result<Option<f64>> {
        let (low, high) = self.bounds();
        match self.source {
            Source::Mixture(Mixture::Fitted(e)) => {
                self.mode_of(e.pieces(low, high).map(|p| Ok(Segment::displayed(p))))
            }
            Source::Contracted(t) => self.mode_of(t.segments(low, high).map(Ok)),
            Source::Mixture(Mixture::Blended { lo, hi, weight, .. }) => {
                self.mode_of(merged_segments(lo, hi, weight, low, high))
            }
        }
    }

    fn mode_of(&self, segments: impl Iterator<Item = Result<Segment<'a>>>) -> Result<Option<f64>> {
        let mut best = 0.;
        let mut peak = Peak::Unattained;
        for segment in segments {
            let segment = segment?;
            if segment.piece.checked_mass()? == 0. {
                continue;
            }
            let (s, factor) = segment.projection(self);
            let Piece { a, b, shape } = segment.piece;
            // Visit candidates from left to right. An excluded peak still
            // sets the height that a later, attained peak must match.
            let mut consider = |x: Ratio, height: f64| {
                let height = height * factor;
                if height < best || (height == best && !matches!(peak, Peak::Unattained)) {
                    return;
                }
                best = height;
                peak = segment.peak(self, s, x);
            };
            let power = 1. - s;
            match shape {
                Shape::Line(l, r) => {
                    consider(a, a.0.powf(power) * l);
                    if l > r && power > 0. {
                        let width = b.0 - a.0;
                        let x = Ratio(power / (1. + power) * (a.0 + width * l / (l - r)));
                        if a < x && x < b {
                            let f = ((b.0 - x.0) * l + (x.0 - a.0) * r) / width;
                            consider(x, x.0.powf(power) * f);
                        }
                    }
                    consider(b, b.0.powf(power) * r);
                }
                Shape::Power(k, w, log_b) => {
                    let height = w * k / b.0.powf(s);
                    if k > s {
                        consider(b, height);
                    } else if k == s {
                        consider(a, height);
                    } else {
                        consider(a, height * ((k - s) * segment.piece.log_ratio(log_b)).exp());
                    }
                }
                Shape::Exponential(k, w) => {
                    let x = Ratio((power / k).clamp(a.0, b.0));
                    consider(x, x.0.powf(power) * k * w * (-k * (x.0 - a.0)).exp());
                }
            }
        }
        Ok(match peak {
            Peak::Attained(x) => Some(x),
            Peak::Unattained | Peak::OpenPlateau => None,
        })
    }
}

fn merged_segments<'a>(
    lo: Expiry<'a>,
    hi: Expiry<'a>,
    weight: f64,
    low: Ratio,
    high: Ratio,
) -> impl Iterator<Item = Result<Segment<'a>>> {
    // The delivery grid fixes both wing joins and exponents.
    let mut left = lo.pieces(low, high).peekable();
    let mut right = hi.pieces(low, high).peekable();
    std::iter::from_fn(move || {
        let l = *left.peek()?;
        let r = *right.peek()?;
        if l.b <= r.b {
            left.next();
        }
        if r.b <= l.b {
            right.next();
        }
        Some(l.merge(r, weight).map(Segment::displayed))
    })
}

enum Peak {
    Unattained,
    Attained(f64),
    OpenPlateau,
}

impl Peak {
    // An interior peak can round onto an excluded displayed endpoint.
    fn displayed(view: &Distribution, value: f64) -> Self {
        if view.contains(value) {
            Self::Attained(value)
        } else {
            Self::Unattained
        }
    }
}

impl Segment<'_> {
    fn origin(self, axis: Axis) -> Ratio {
        let a = self.piece.a;
        // Center a rising wing near the forward at one to retain sub-ULP
        // linear offsets. A falling wing can have its mean very near zero.
        let near_forward =
            matches!(self.piece.shape, Shape::Power(k, _, _) if k > 1. && self.piece.b.0 > 0.5);
        match self.domain {
            Domain::Displayed
                if a == Ratio::ZERO && (matches!(axis, Axis::Log) || near_forward) =>
            {
                Ratio(1.)
            }
            Domain::Displayed => a,
            Domain::Spline(t) => Ratio(t.log_ratio(a).exp()),
        }
    }

    fn projection(self, view: &Distribution) -> (f64, f64) {
        match self.domain {
            Domain::Displayed if matches!(view.axis(), Axis::Log) => (0., 1.),
            Domain::Displayed => (1., 1.),
            Domain::Spline(t) if matches!(view.axis(), Axis::Log) => (0., 1. / t.s),
            Domain::Spline(t) => (t.s, t.log_mean.exp() / t.s),
        }
    }

    fn peak(self, view: &Distribution, s: f64, x: Ratio) -> Peak {
        // A rounded join lies inside the segment bounds even if its ratio
        // coincides with an open endpoint. Test its actual displayed value.
        if let Shape::Power(k, _, log_b) = self.piece.shape {
            if k > s && view.coordinate == Coordinate::LogMoneyness && log_b != x.0.ln() {
                return Peak::displayed(view, log_b);
            }
        }
        let mut bounds = (Bound::Unbounded, Bound::Unbounded);
        if let Some(c) = view.condition {
            let ratio = |bound| view.projected_bound(bound).map(|e| e.ratio);
            bounds = (ratio(c.low), ratio(c.high));
            if let Domain::Spline(t) = self.domain {
                bounds.0 = if c.low_x().0.ln() < t.wing.log_end {
                    Bound::Unbounded
                } else {
                    bounds.0.map(|r| t.spline_bound(r))
                };
                bounds.1 = bounds.1.map(|r| t.spline_bound(r));
            }
        }
        if !(x > Ratio::ZERO && bounds.contains(&x)) {
            return match self.piece.shape {
                Shape::Line(l, r) if s == 1. && l == r => Peak::OpenPlateau,
                Shape::Power(k, _, _) if k == s => Peak::OpenPlateau,
                _ => Peak::Unattained,
            };
        }
        let (low, high) = view.bounds();
        let projected = view.clamp(match bounds {
            (Bound::Included(a), _) if x == a => view.output(low),
            (_, Bound::Included(b)) if x == b => view.output(high),
            _ => self
                .domain
                .root(x)
                .output(view.coordinate, view.source.forward()),
        });
        Peak::displayed(view, projected)
    }
}

#[derive(Clone, Copy)]
enum Axis {
    Linear,
    Log,
}

// Keep the displacement separate even when the rounded mean coincides
// with an endpoint of a one-ULP interval.
#[derive(Clone, Copy)]
struct Center {
    origin: Ratio,
    displacement: f64,
    axis: Axis,
    unit: f64,
}

impl Center {
    fn log(origin: Ratio) -> Self {
        Self {
            axis: Axis::Log,
            origin,
            displacement: 0.,
            unit: 1.,
        }
    }

    fn offset(self, Ratio(x): Ratio) -> f64 {
        let delta = x - self.origin.0;
        let relative = match self.axis {
            Axis::Linear => delta,
            Axis::Log if delta.abs() < 0.5 * self.origin.0 => (delta / self.origin.0).ln_1p(),
            Axis::Log => x.ln() - self.origin.0.ln(),
        };
        relative - self.displacement
    }

    fn offset_from_log(self, x: Ratio, log_x: f64) -> f64 {
        match self.axis {
            Axis::Log => log_x - self.origin.0.ln() - self.displacement,
            Axis::Linear if self.origin == Ratio(1.) => log_x.exp_m1() - self.displacement,
            Axis::Linear => self.offset(x),
        }
    }
}

impl Piece {
    fn merge(self, other: Self, weight: f64) -> Result<Self> {
        self.checked_mass()?;
        other.checked_mass()?;
        let a = if self.a > other.a { self.a } else { other.a };
        let b = if self.b < other.b { self.b } else { other.b };
        let blend = |l: f64, r: f64| (1. - weight) * l + weight * r;
        let shape = match (self.shape, other.shape) {
            (Shape::Power(k, l, log_l), Shape::Power(_, r, log_r)) => {
                Shape::Power(k, blend(l, r), log_l.min(log_r))
            }
            (Shape::Exponential(k, l), Shape::Exponential(_, r)) => {
                Shape::Exponential(k, blend(l, r))
            }
            (Shape::Line(l0, l1), Shape::Line(r0, r1)) => {
                let at = |x: Ratio| {
                    let line =
                        |p: Piece, l: f64, r: f64| l + (r - l) * ((x.0 - p.a.0) / (p.b.0 - p.a.0));
                    blend(line(self, l0, l1), line(other, r0, r1))
                };
                Shape::Line(at(a), at(b))
            }
            _ => unreachable!("delivery curves share wing boundaries"),
        };
        Ok(Self { a, b, shape })
    }
}

impl Segment<'_> {
    // Integrate local distances so even a one-ULP interval has interior points.
    fn centered(self, center: Center, f: impl Fn(f64) -> f64) -> Result<f64> {
        let (a, b) = (self.piece.a.0, self.piece.b.0);
        let moment = |x: f64| f(x / center.unit);
        match self.piece.shape {
            Shape::Line(l, r) => {
                let offset = self.domain.offset(center, self.piece.a);
                integrate(|u| {
                    let dx = u * (b - a);
                    moment(offset(dx)) * (l * (1. - u) + r * u) / ((l + r) / 2.)
                })
            }
            Shape::Power(k, _, log_b) => {
                let log_ratio = self.piece.log_ratio(log_b);
                let offset = if center.origin == self.piece.a && a > 0. && a >= 0.5 * b {
                    let delta = match center.axis {
                        Axis::Log => -log_ratio,
                        Axis::Linear => a * (-log_ratio).exp_m1(),
                    };
                    delta - center.displacement
                } else {
                    center.offset_from_log(self.piece.b, log_b)
                };
                let limit = -k * log_ratio;
                match center.axis {
                    Axis::Linear => exponential(limit, k, |t| {
                        let z = -t / k;
                        // Preserve small x far from b and small differences near b.
                        moment(if t > k {
                            center.offset(Ratio(b * z.exp()))
                        } else {
                            offset + b * z.exp_m1()
                        })
                    }),
                    Axis::Log => exponential(limit, 1., |t| moment(offset - t / k)),
                }
            }
            Shape::Exponential(k, _) => {
                let offset = self.domain.offset(center, self.piece.a);
                exponential(k * (b - a), 1., |t| moment(offset(t / k)))
            }
        }
    }
}

impl Domain<'_> {
    // Transport local displacements without rounding the two endpoints.
    fn offset(self, center: Center, a: Ratio) -> impl Fn(f64) -> f64 {
        move |dx| match self {
            Self::Displayed if matches!(center.axis, Axis::Log) => {
                center.offset(a) + (dx / a.0).ln_1p()
            }
            Self::Displayed => center.offset(a) + dx,
            Self::Spline(t) if matches!(center.axis, Axis::Log) => {
                let offset = t.log_ratio(a) - center.origin.0.ln() - center.displacement;
                offset + t.s * (dx / a.0).ln_1p()
            }
            Self::Spline(t) => {
                let log_start = t.log_ratio(a);
                let start = Ratio(log_start.exp());
                center.offset_from_log(start, log_start)
                    + start.0 * (t.s * (dx / a.0).ln_1p()).exp_m1()
            }
        }
    }
}

// Both t = k ln(b/x) and t = k(x-a) have unit exponential density.
// Map [0, limit] to [0, end] via t/(1+t), including an infinite limit.
fn exponential(limit: f64, scale: f64, f: impl Fn(f64) -> f64) -> Result<f64> {
    let end = if limit.is_infinite() {
        1.
    } else {
        limit / (1. + limit)
    };
    let mass = -(-limit).exp_m1();
    let density = |v: f64| {
        let t = v / (1. - v);
        f(t) * (-t).exp() * (1. + t).powi(2)
    };
    // Log spacing resolves both the power wing's exp(-t/k) and the unit density.
    if scale < end {
        let span = (end / scale).ln_1p();
        return integrate(|u| {
            let v = scale * (u * span).exp_m1();
            density(v) * ((scale + v) / mass) * span
        });
    }
    integrate(|u| density(u * end) * (end / mass))
}

// Odd moments can cancel to zero. Sample the midpoint too because the
// density can vanish at the left endpoint.
fn integrate(f: impl Fn(f64) -> f64) -> Result<f64> {
    let (left, mid) = (f(0.), f(0.5));
    // f64::max ignores a single NaN.
    if !left.is_finite() || !mid.is_finite() {
        bail!(UnfoldError::solver_failure("non-finite moment integrand"));
    }
    let mut options = Options::default();
    options.epsrel = 1e-13;
    options.epsabs = options.epsrel * left.abs().max(mid.abs());
    let mut work = Workspace::<f64, 128>::new();
    let result = qag(f, 0., 1., Pair::Gk15, &options, &mut work)
        .map_err(|e| UnfoldError::solver_failure(format!("moment integration: {e}")))?;
    if !result.is_converged() || !result.value.is_finite() {
        bail!(UnfoldError::solver_failure(format!(
            "moment integration: {:?}",
            result.status
        )));
    }
    Ok(result.value)
}

#[cfg(test)]
mod tests {
    use super::integrate;

    #[test]
    fn signed_integral_can_cancel_with_zero_left_density() {
        let value = integrate(|x| x * (x - 2. / 3.)).unwrap();
        assert!(value.abs() < 1e-15);
    }

    #[test]
    fn rejects_nonfinite_interior_samples() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(integrate(|x| if x == 0. { value } else { 1. }).is_err());
            assert!(integrate(|x| if x > 0. { value } else { 1. }).is_err());
            assert!(integrate(|x| if x > 0.6 { value } else { 1. }).is_err());
        }
    }
}
