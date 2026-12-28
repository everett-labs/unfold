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
use super::integration::Axis;
use super::integration::Center;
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
        match self.source {
            Source::Mixture(Mixture::Fitted(e)) => self.mode_of(e, Domain::Displayed),
            Source::Contracted(t) => self.mode_of(t.expiry, Domain::Spline(t)),
            Source::Mixture(Mixture::Blended { lo, hi, weight, .. }) => {
                self.blended_mode(lo, hi, weight)
            }
        }
    }

    // Only relative heights matter. On short linear intervals divide by
    // the average density so a tiny width cannot overflow every candidate.
    fn mode_denominator(&self) -> f64 {
        let Some(c) = self.condition else { return 1. };
        let width = c.high_x().0 - c.low_x().0;
        if matches!(self.axis(), Axis::Linear) && width < 1. {
            let average = c.mass / width;
            if average.is_finite() && average > 0. {
                return average;
            }
        }
        c.mass
    }

    fn mode_of(&self, expiry: Expiry<'a>, domain: Domain<'a>) -> Result<Option<f64>> {
        let (low, high) = self.bounds();
        // The contracted left wing is already in displayed ratios. Its
        // spline and exponential still use the original expiry's ratios.
        let (wing, start, end) = match domain {
            Domain::Displayed => (expiry.wing(), low, high),
            Domain::Spline(t) => (t.wing, t.spline_bound(low), t.spline_bound(high)),
        };
        // Clipping the power mass first can erase a divergent density at zero.
        let wing = wing.extends_above(low).then_some(Piece {
            a: low,
            b: wing.end,
            shape: Shape::Power(wing.k, wing.weight, wing.log_end),
        });
        // Preserve the original line slopes. Clipping at two close bounds
        // can round a rising or falling line into a flat one.
        let grid = expiry.surface.curve(expiry.index).breaks();
        let i = grid.partition_point(|&x| x <= start.0);
        let j = grid.partition_point(|&x| x < end.0);
        let spline_low = if i > 0 && i < grid.len() {
            Ratio(grid[i - 1])
        } else {
            start
        };
        let spline_high = grid.get(j).copied().map_or(end, Ratio);
        let spline = expiry
            .spline(spline_low, spline_high)
            .map(|piece| Segment { piece, domain });
        let segments = wing.map(Segment::displayed).into_iter().chain(spline);
        let last = grid[grid.len() - 1];
        let mut best = 0.;
        let mut peak = Peak::Unattained;
        let denom = self.mode_denominator();
        for segment in segments {
            let Piece { a, b, shape } = segment.piece;
            // condition() already checked the retained part of each span.
            if self.condition.is_none() {
                segment.piece.checked_mass()?;
            }
            let (s, weight) = segment.projection(self);
            let scale = ModeScale { weight, denom };
            let power = 1. - s;
            let project = |x: Ratio, y| scale.density(y, x.0.powf(power));
            // Even an interior maximum can round across a wing join when
            // density maps the displayed coordinate back to a ratio.
            let join = |candidate: &Peak| {
                let Peak::Attained(value) = *candidate else {
                    return None;
                };
                let ratio = self.ratio(value);
                if ratio.0 <= 0. || !ratio.0.is_finite() {
                    return Some(0.);
                }
                let Domain::Spline(t) = domain else {
                    // The fitted spline owns both knots. Keep the analytic
                    // height while the displayed point stays on the same side.
                    let other_side = match shape {
                        Shape::Line(..) => ratio.0 < grid[0] || ratio.0 > last,
                        Shape::Power(..) => ratio >= b,
                        Shape::Exponential(..) => ratio.0 <= last,
                    };
                    return other_side.then(|| project(ratio, expiry.density_at(ratio)));
                };
                // After contraction the power wing owns the left knot.
                let other_side = match shape {
                    Shape::Power(..) => ratio.0.ln() > t.wing.log_end,
                    Shape::Line(..) => {
                        ratio.0.ln() <= t.wing.log_end || t.spline_bound(ratio).0 > last
                    }
                    Shape::Exponential(..) => t.spline_bound(ratio).0 <= last,
                };
                other_side.then(|| t.density_at(ratio, self.coordinate, denom))
            };
            // Visit candidates from left to right. An excluded peak still
            // sets the height that a later, attained peak must match.
            let mut consider = |x: Ratio, limit: f64, pruned: bool| {
                let candidate = segment.peak(self, s, x);
                let point = join(&candidate).unwrap_or(limit);
                if pruned && point <= limit {
                    return;
                }
                let height = limit.max(point);
                if !peak.prefers(best, height) {
                    return;
                }
                best = height;
                peak = if point == height {
                    candidate
                } else {
                    segment.unattained(s)
                };
            };
            match shape {
                Shape::Line(l, r) => {
                    // Maximize x^power times the line before scaling. Even
                    // distinct endpoint densities can round to the same height.
                    let width = b.0 - a.0;
                    let vertex = if power == 0. && l >= r {
                        a.0
                    } else if l <= r {
                        b.0
                    } else {
                        power / (1. + power) * (a.0 + width * (l / (l - r)))
                    };
                    let x = Ratio(vertex.clamp(a.0.max(start.0), b.0.min(end.0)));
                    if x != a && a.0 == grid[0] {
                        consider(a, project(a, l), true);
                    }
                    let y = if x == b || l == r {
                        r
                    } else {
                        ((b.0 - x.0) / width) * l + ((x.0 - a.0) / width) * r
                    };
                    consider(x, project(x, y), false);
                    if x != b && b.0 == last {
                        consider(b, project(b, r), true);
                    }
                }
                Shape::Power(k, w, log_b) => {
                    let x = if k <= s { a } else { Ratio(b.0.min(high.0)) };
                    let height = |x| segment.piece.power_height(x, k, w, log_b, s, scale);
                    consider(x, height(x), false);
                    if x != b {
                        consider(b, height(b), true);
                    }
                }
                Shape::Exponential(k, w) => {
                    // The reciprocal rate may exceed every finite ratio.
                    let x = Ratio((power / k).clamp(a.0, b.0));
                    let height = |x| segment.piece.exponential_height(x, k, w, power, scale);
                    if x != a && a.0 == last {
                        consider(a, height(a), true);
                    }
                    if x.0.is_finite() {
                        consider(x, height(x), false);
                    }
                }
            }
        }
        Ok(match peak {
            Peak::Attained(x) => Some(x),
            Peak::Unattained | Peak::OpenPlateau => None,
        })
    }

    fn includes_mode(&self, value: f64) -> bool {
        value.is_finite()
            && (matches!(self.axis(), Axis::Log) || value > 0.)
            && self.contains(value)
    }

    fn blended_mode(&self, lo: Expiry<'a>, hi: Expiry<'a>, weight: f64) -> Result<Option<f64>> {
        let (low, high) = self.bounds();
        let segments = merged_segments(lo, hi, weight, low, high);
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

// Keep the factors separate so extreme scales can be combined in log space.
#[derive(Clone, Copy)]
struct ModeScale {
    weight: f64,
    denom: f64,
}

impl ModeScale {
    fn log(self) -> f64 {
        self.weight.ln() - self.denom.ln()
    }

    fn density(self, y: f64, jacobian: f64) -> f64 {
        let projected = y * jacobian;
        let scale = self.weight / self.denom;
        if projected.is_normal() && scale.is_normal() {
            projected * scale
        } else if y == 0. || jacobian == 0. {
            0.
        } else {
            (y.abs().ln() + jacobian.ln() + self.log())
                .exp()
                .copysign(y)
        }
    }
}

impl PowerWing {
    // Distinct ratios can have the same log, and a contraction can
    // preserve a log boundary even when the ratios coincide.
    fn extends_above(self, low: Ratio) -> bool {
        low < self.end || low.0.ln() < self.log_end
    }
}

impl Piece {
    // A small but positive premium can still give an infinite limit at zero.
    // Combine the exponents when either factor loses its range in isolation.
    fn power_height(self, x: Ratio, k: f64, w: f64, log_b: f64, s: f64, scale: ModeScale) -> f64 {
        if w == 0. || scale.weight == 0. {
            return 0.;
        }
        if x == Ratio::ZERO && k < s {
            return f64::INFINITY;
        }
        let exponent = if k == s || x == self.b {
            0.
        } else {
            (k - s) * Self { a: x, ..self }.log_ratio(log_b)
        };
        // Scale after evaluating the join, as on the adjacent spline.
        let density = w * k;
        let projected = density / self.b.0.powf(s);
        let multiplier = scale.weight / scale.denom;
        let height = projected * multiplier;
        let factor = exponent.exp();
        if density.is_normal()
            && projected.is_normal()
            && multiplier.is_normal()
            && height.is_normal()
            && factor.is_normal()
        {
            height * factor
        } else {
            (w.ln() + scale.log() + k.ln() - s * log_b + exponent).exp()
        }
    }

    fn exponential_height(self, x: Ratio, k: f64, w: f64, power: f64, scale: ModeScale) -> f64 {
        if w == 0. || scale.weight == 0. {
            return 0.;
        }
        // Apply the rate to the tail mass before projecting the density.
        // The rate times the Jacobian alone can overflow at a distant join.
        let density = w * k;
        let projected = density * x.0.powf(power);
        let multiplier = scale.weight / scale.denom;
        let height = projected * multiplier;
        let exponent = -k * (x.0 - self.a.0);
        let factor = exponent.exp();
        if density.is_normal()
            && projected.is_normal()
            && multiplier.is_normal()
            && height.is_normal()
            && factor.is_normal()
        {
            height * factor
        } else {
            (w.ln() + k.ln() + power * x.0.ln() + scale.log() + exponent).exp()
        }
    }
}

enum Peak {
    Unattained,
    Attained(f64),
    OpenPlateau,
}

impl Peak {
    // Only a positive density can win. A later tie can fill an unattained peak.
    fn prefers(&self, best: f64, height: f64) -> bool {
        height > 0. && (height > best || (height == best && matches!(self, Self::Unattained)))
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

    fn unattained(self, s: f64) -> Peak {
        match self.piece.shape {
            Shape::Line(l, r) if s == 1. && l == r => Peak::OpenPlateau,
            Shape::Power(k, _, _) if k == s => Peak::OpenPlateau,
            _ => Peak::Unattained,
        }
    }

    fn peak(self, view: &Distribution, s: f64, x: Ratio) -> Peak {
        // A log join and a bound can share a ratio. Prefer the join when
        // included, otherwise let the bound determine attainment below.
        if let Shape::Power(k, _, log_b) = self.piece.shape {
            if k > s
                && view.coordinate == Coordinate::LogMoneyness
                && x == self.piece.b
                && log_b != self.piece.b.0.ln()
                && view.includes_mode(log_b)
            {
                return Peak::Attained(log_b);
            }
        }
        let mut bounds = (Bound::Unbounded, Bound::Unbounded);
        if let Some(c) = view.condition {
            let ratio = |bound| view.projected_bound(bound).map(|e| e.ratio);
            bounds = (ratio(c.low), ratio(c.high));
            if let Domain::Spline(t) = self.domain {
                bounds.0 = if t.wing.extends_above(c.low_x()) {
                    Bound::Unbounded
                } else {
                    bounds.0.map(|r| t.spline_bound(r))
                };
                bounds.1 = bounds.1.map(|r| t.spline_bound(r));
            }
        }
        if !(x > Ratio::ZERO && bounds.contains(&x)) {
            return self.unattained(s);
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
        // An interior peak can round onto an excluded displayed endpoint.
        match view.source {
            Source::Mixture(Mixture::Blended { .. }) if !view.contains(projected) => {
                Peak::Unattained
            }
            Source::Mixture(Mixture::Blended { .. }) => Peak::Attained(projected),
            _ if view.includes_mode(projected) => Peak::Attained(projected),
            _ => self.unattained(s),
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
