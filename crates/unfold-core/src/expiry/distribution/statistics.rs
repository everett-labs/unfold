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
        let (low, high) = self.bounds();
        match self.source {
            // Clock interpolation may round to an endpoint. Exclude the
            // inactive component before evaluating an unbounded density.
            Source::Mixture(
                Mixture::Fitted(e)
                | Mixture::Blended {
                    lo: e, weight: 0., ..
                }
                | Mixture::Blended {
                    hi: e, weight: 1., ..
                },
            ) => self.mode_of(e.pieces(low, high).map(Segment::displayed), Some(e)),
            Source::Contracted(t) => self.mode_of(t.segments(low, high), None),
            Source::Mixture(Mixture::Blended { lo, hi, weight, .. }) => {
                self.blended_mode(lo, hi, weight)
            }
        }
    }

    fn mode_of(
        &self,
        segments: impl Iterator<Item = Segment<'a>>,
        fitted: Option<Expiry<'a>>,
    ) -> Result<Option<f64>> {
        let mut best = 0.;
        let mut peak = Peak::Unattained;
        for segment in segments {
            if segment.piece.checked_mass()? == 0. {
                continue;
            }
            let (s, factor) = segment.projection(self);
            let Piece { a, b, shape } = segment.piece;
            let power = 1. - s;
            // The tail limit and the spline value at its join can differ.
            // Keep the point even if conditioning removed the spline span.
            let join = fitted.and_then(|e| {
                let x = segment.piece.tail_join(e)?;
                matches!(segment.peak(self, s, x), Peak::Attained(_))
                    .then(|| (x, x.0.powf(power) * e.density_at(x)))
            });
            // Visit candidates from left to right. An excluded peak still
            // sets the height that a later, attained peak must match.
            let mut consider = |x: Ratio, limit: f64| {
                let limit = limit * factor;
                let point = match join {
                    Some((at, y)) if x == at => y,
                    _ => limit,
                };
                let height = limit.max(point);
                if height < best || (height == best && !matches!(peak, Peak::Unattained)) {
                    return;
                }
                best = height;
                peak = if point == height {
                    segment.peak(self, s, x)
                } else {
                    Peak::Unattained
                };
            };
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
                    } else {
                        let scale = if k == s {
                            1.
                        } else {
                            ((k - s) * segment.piece.log_ratio(log_b)).exp()
                        };
                        consider(a, height * scale);
                        if join.is_some() {
                            consider(b, height);
                        }
                    }
                }
                Shape::Exponential(k, w) => {
                    let x = Ratio((power / k).clamp(a.0, b.0));
                    if x != a && join.is_some() {
                        consider(a, a.0.powf(power) * k * w);
                    }
                    consider(x, x.0.powf(power) * k * w * (-k * (x.0 - a.0)).exp());
                }
            }
        }
        Ok(match peak {
            Peak::Attained(x) => Some(x),
            Peak::Unattained | Peak::OpenPlateau => None,
        })
    }

    fn blended_mode(&self, lo: Expiry<'_>, hi: Expiry<'_>, weight: f64) -> Result<Option<f64>> {
        let (low, high) = self.bounds();
        let log = matches!(self.axis(), Axis::Log);
        let mut best = 0.;
        let mut peak = Peak::Unattained;
        for (l, r) in overlaps(lo, hi, low, high) {
            l.checked_mass()?;
            r.checked_mass()?;
            let a = l.a.0.max(r.a.0);
            let b = l.b.0.min(r.b.0);
            let joins = [l.tail_join(lo), r.tail_join(hi)];
            let blend = |x: f64| {
                let left = l.mode_terms(x, log);
                let right = r.mode_terms(x, log);
                std::array::from_fn::<_, 3, _>(|i| (1. - weight) * left[i] + weight * right[i])
            };
            let plateau = !log && blend(a)[1] == 0. && blend(b)[1] == 0.;
            let mut consider = |x| {
                let limit = blend(x)[0];
                let value = self.output(Ratio(x));
                let included = x > 0. && self.contains(value);
                // Tails are open at the spline joins. Conditioning can remove
                // the entire spline span while retaining its endpoint.
                let point = if !included {
                    0.
                } else if joins.contains(&Some(Ratio(x))) {
                    let density =
                        (1. - weight) * lo.density_at(Ratio(x)) + weight * hi.density_at(Ratio(x));
                    if log { x * density } else { density }
                } else {
                    limit
                };
                let height = limit.max(point);
                if height <= 0.
                    || height < best
                    || (height == best && !matches!(peak, Peak::Unattained))
                {
                    return;
                }
                best = height;
                peak = if point == height {
                    Peak::Attained(value)
                } else if plateau {
                    Peak::OpenPlateau
                } else {
                    Peak::Unattained
                };
            };
            consider(a);
            visit_stationary_points(l.shape, r.shape, a, b, log, blend, &mut consider);
            if b.is_finite() {
                consider(b);
            }
        }
        Ok(match peak {
            Peak::Attained(x) => Some(x),
            Peak::Unattained | Peak::OpenPlateau => None,
        })
    }
}

fn overlaps<'a>(
    lo: Expiry<'a>,
    hi: Expiry<'a>,
    low: Ratio,
    high: Ratio,
) -> impl Iterator<Item = (Piece, Piece)> + 'a {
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
        Some((l, r))
    })
}

impl Piece {
    fn tail_join(self, expiry: Expiry<'_>) -> Option<Ratio> {
        let grid = expiry.surface.curve(expiry.index).breaks();
        match self.shape {
            Shape::Power(..) if self.b.0 == grid[0] => Some(self.b),
            Shape::Exponential(..) if self.a.0 == grid[grid.len() - 1] => Some(self.a),
            _ => None,
        }
    }

    // Density, first and second derivatives with respect to forward ratio.
    // On a log axis the displayed density includes the Jacobian x.
    fn mode_terms(self, x: f64, log: bool) -> [f64; 3] {
        let a = self.a.0;
        let b = self.b.0;
        match self.shape {
            Shape::Line(l, r) => {
                let slope = (r - l) / (b - a);
                let y = l + (r - l) * ((x - a) / (b - a));
                if log {
                    [x * y, y + x * slope, 2. * slope]
                } else {
                    [y, slope, 0.]
                }
            }
            Shape::Power(k, w, _) => {
                let p = if log { k } else { k - 1. };
                let scale = if log { w * k } else { w * k / b };
                if scale == 0. || p == 0. {
                    return [scale, 0., 0.];
                }
                let y = scale * (x / b).powf(p);
                // A zero endpoint only occurs on two power wings, where
                // convexity in log strike leaves only the values relevant.
                if x == 0. {
                    return [y, 0., 0.];
                }
                let slope = p * y / x;
                [y, slope, (p - 1.) * slope / x]
            }
            Shape::Exponential(k, w) => {
                let y = w * k * (-k * (x - a)).exp();
                if log {
                    [x * y, (1. - k * x) * y, (k * x - 2.) * k * y]
                } else {
                    [y, -k * y, k * k * y]
                }
            }
        }
    }
}

// The early wing may overlap a later line or a slower wing. Split the
// overlap into intervals containing at most one maximum, in strike order.
fn visit_stationary_points(
    early: Shape,
    late: Shape,
    a: f64,
    b: f64,
    log: bool,
    terms: impl Fn(f64) -> [f64; 3],
    mut visit: impl FnMut(f64),
) {
    use Shape::*;
    let mut cuts = [a, a, b, b];
    match (early, late) {
        // A sum of powers is convex in log strike. On a linear price axis
        // a sum of exponentials is decreasing.
        (Power(..), Power(..)) => return,
        (Exponential(..), Exponential(..)) if !log => return,
        (Line(..), Line(..)) => {
            if log {
                let [_, slope, curvature] = terms(a);
                if curvature < 0. {
                    let x = a - slope / curvature;
                    if a < x && x < b {
                        visit(x);
                    }
                }
            }
            return;
        }
        (Exponential(k, _), Exponential(h, _)) => {
            // Between the individual peaks u <= v, the ratio of opposing
            // slopes turns where (x-u)(v-x) = uv. Outside, slopes agree.
            let (u, v) = (1. / k, 1. / h);
            if u >= b || v <= a {
                return;
            }
            if u == v {
                visit(u);
                return;
            }
            // Either component can have zero mass, so keep both endpoints.
            cuts = [a.max(u), a.max(u), b.min(v), b.min(v)];
            let d = 1. - u / v;
            let disc = d * d - 4. * (u / v);
            if disc > 0. {
                let offset = (d + disc.sqrt()) / 2.;
                cuts[1] = (u + u / offset).clamp(cuts[0], cuts[3]);
                cuts[2] = (u + v * offset).clamp(cuts[1], cuts[3]);
            }
        }
        (tail, Line(..)) if log => {
            // A log-weighted line has constant curvature. A power's
            // curvature is monotone, an exponential's turns once at 3/k.
            let split = match tail {
                Exponential(k, _) => (3. / k).clamp(a, b),
                _ => b,
            };
            cuts[1] = crossing(a, split, |x| terms(x)[2]).unwrap_or(a);
            cuts[2] = crossing(split, b, |x| terms(x)[2]).unwrap_or(b);
        }
        _ => {}
    }
    if cuts[0] > a {
        visit(cuts[0]);
    }
    for pair in cuts.windows(2) {
        if let Some(x) = crossing(pair[0], pair[1], |x| terms(x)[1]) {
            visit(x);
        }
    }
    if cuts[3] < b {
        visit(cuts[3]);
    }
}

fn crossing(mut a: f64, mut b: f64, f: impl Fn(f64) -> f64) -> Option<f64> {
    if a >= b {
        return None;
    }
    let (left, right) = (f(a), f(b));
    let sign = left > 0.;
    if left == 0. || right == 0. || sign == (right > 0.) {
        return None;
    }
    while b.to_bits() - a.to_bits() > 1 {
        let mid = f64::from_bits((a.to_bits() + b.to_bits()) / 2);
        let value = f(mid);
        if value == 0. {
            return Some(mid);
        }
        if (value > 0.) == sign {
            a = mid;
        } else {
            b = mid;
        }
    }
    Some(b)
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
