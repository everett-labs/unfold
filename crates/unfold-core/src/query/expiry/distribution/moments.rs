// Copyright 2027 Everett Labs Developers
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

use std::array;
use std::iter;
use std::ops::Bound;
use std::ops::RangeBounds;

use exn::bail;

use crate::query::expiry::Contraction;
use crate::query::expiry::Coordinate;
use crate::query::expiry::Expiry;
use crate::query::expiry::Mixture;
use crate::query::expiry::Ratio;
use crate::query::expiry::Source;
use crate::query::expiry::distribution::ComponentScale;
use crate::query::expiry::distribution::Distribution;
use crate::query::expiry::distribution::Domain;
use crate::query::expiry::distribution::Piece;
use crate::query::expiry::distribution::Point;
use crate::query::expiry::distribution::PowerWing;
use crate::query::expiry::distribution::Root;
use crate::query::expiry::distribution::Segment;
use crate::query::expiry::distribution::Shape;
use crate::query::expiry::distribution::integration::Axis;
use crate::query::expiry::distribution::integration::Center;
use crate::support::error::Result;
use crate::support::error::UnfoldError;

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
    pub(in crate::query::expiry) fn new(
        expiry: Expiry<'a>,
        maturity: f64,
        forward: f64,
    ) -> Result<Self> {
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

    // Integrate only the OTM side. Relative to the inverse strike the
    // absolute payoff is x |exp(s log(z / h(x))) - 1|.
    pub(in crate::query::expiry) fn time_value(self, x: Ratio) -> Result<f64> {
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

    fn power_sum(expiry: Expiry<'_>, s: f64, exp: impl Fn(f64) -> f64) -> Result<(f64, f64)> {
        let mut total = 0.;
        let mut sum = 0.;
        for piece in expiry.pieces(Ratio::ZERO, Ratio::INFINITY) {
            let mass = piece.checked_mass()?;
            if mass > 0. {
                let mean = match piece.shape {
                    Shape::Power(k, _, log_b, _) => exp(s * log_b - (s / k).ln_1p()),
                    _ => Segment::displayed(piece)
                        .centered(Center::log(Ratio(1.)), |y| exp(s * y))?,
                };
                sum += mass * mean;
            }
            total += mass;
        }
        Ok((sum, total))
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

    /// Integrate about the mean to avoid subtracting nearly equal raw moments.
    pub fn moments(&self) -> Result<Moments> {
        let (mean, mut center, total) = self.first_pass()?;
        let mean = self.known_mean().unwrap_or_else(|| mean * self.scale());
        let expectation = |center, f: fn(f64) -> f64| -> Result<f64> {
            let mut sum = 0.;
            self.for_each_segment(|mass, p| {
                let weight = mass / total;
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
            ) => self.mode_of(e, Domain::Displayed),
            Source::Contracted(t) => self.mode_of(t.expiry, Domain::Spline(t)),
            Source::Mixture(Mixture::Blended { lo, hi, weight, .. }) => {
                self.blended_mode(lo, hi, weight)
            }
        }
    }

    fn known_mean(&self) -> Option<f64> {
        match self.source {
            Source::Mixture(_) => None,
            Source::Contracted(_) => (self.condition.is_none()
                && self.coordinate != Coordinate::LogMoneyness)
                .then(|| self.scale()),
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

    fn first_pass(&self) -> Result<(f64, Center, f64)> {
        let mut center = Center {
            axis: self.axis(),
            origin: Ratio::ZERO,
            displacement: 0.,
            unit: 1.,
        };
        let mut mass = 0.;
        let mut sum = 0.;
        self.for_each_segment(|weight, p| {
            if weight == 0. {
                return Ok(());
            }
            if mass == 0. {
                center.origin = p.origin(center.axis);
            }
            mass += weight;
            sum += weight * p.centered(center, |x| x)?;
            Ok(())
        })?;
        center.displacement = sum / mass;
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

    // Only relative heights matter. On short linear intervals divide by
    // the average density so a tiny width cannot overflow every candidate.
    fn mode_denominator(&self) -> f64 {
        let Some(c) = self.condition else { return 1. };
        let width = c.high().ratio().0 - c.low().ratio().0;
        if matches!(self.axis(), Axis::Linear) && width < 1. {
            let average = c.mass / width;
            if average.is_finite() && average > 0. {
                return average;
            }
        }
        c.mass
    }

    // In log units every occupied power wing is strictly increasing.
    // If the entire support precedes the first join, only the original
    // upper endpoint can attain the maximum, even for a sum of wings.
    fn log_wing_mode(&self) -> Option<f64> {
        let (_, high) = self.displayed_bounds();
        self.includes_mode(high).then_some(high)
    }

    fn mode_of(&self, expiry: Expiry<'a>, domain: Domain<'a>) -> Result<Option<f64>> {
        let (low, high) = self.support();
        // The contracted left wing is already in displayed ratios. Its
        // spline and exponential still use the original expiry's ratios.
        let (wing, start, end) = match domain {
            Domain::Displayed => (expiry.wing(), low.ratio(), high.ratio()),
            Domain::Spline(t) => (t.wing, t.spline_bound(low), t.spline_bound(high)),
        };
        if self.coordinate == Coordinate::LogMoneyness && high.log() < wing.log_end {
            return Ok(self.log_wing_mode());
        }
        let wing = wing.mode_power(low);
        let spline = expiry
            .mode_spline(start, end)
            .map(|piece| Segment { piece, domain });
        let segments = wing.map(Segment::displayed).into_iter().chain(spline);
        let [first, last] = expiry.mode_joins();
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
            let scale = ModeScale {
                component: ComponentScale::raw(weight),
                denom,
            };
            let power = 1. - s;
            let project = |x: Ratio, y| scale.density(y, x.0.powf(power));
            // Even an interior maximum can round across a wing join when
            // density maps the displayed coordinate back to a ratio.
            let join = |candidate: &Peak| {
                let Peak::Attained(value) = *candidate else {
                    return None;
                };
                let point = self.point(value);
                let ratio = point.ratio();
                if ratio.0 <= 0. || !ratio.0.is_finite() {
                    return Some(0.);
                }
                let Domain::Spline(t) = domain else {
                    return segment
                        .piece
                        .recheck_join(point, [first, last])
                        .then(|| project(ratio, expiry.density_at(ratio)));
                };
                // After contraction the power wing owns the left knot.
                let other_side = match shape {
                    Shape::Power(..) => point.log() > t.wing.log_end,
                    Shape::Line(..) => {
                        point.log() <= t.wing.log_end || t.spline_bound(point) > last
                    }
                    Shape::Exponential(..) => t.spline_bound(point) <= last,
                };
                other_side.then(|| t.density_at(point, self.coordinate, denom))
            };
            // Visit candidates from left to right. An excluded peak still
            // sets the height that a later, attained peak must match.
            let mut consider = |x: Ratio, limit: f64, pruned: bool| {
                let candidate = segment.peak(self, s, x, last);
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
                    if x != a && a == first {
                        consider(a, project(a, l), true);
                    }
                    let y = segment.piece.line_at(x.0, l, r);
                    consider(x, project(x, y), false);
                    if x != b && b == last {
                        consider(b, project(b, r), true);
                    }
                }
                Shape::Power(k, w, log_b, _) => {
                    let x = if k <= s {
                        a
                    } else {
                        Ratio(b.0.min(high.ratio().0))
                    };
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
                    if x != a && a == last {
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

    fn blended_mode(&self, lo: Expiry<'_>, hi: Expiry<'_>, weight: f64) -> Result<Option<f64>> {
        let (low, high) = self.support();
        let log = matches!(self.axis(), Axis::Log);
        if log && high.log() < lo.wing().log_end.min(hi.wing().log_end) {
            return Ok(self.log_wing_mode());
        }
        let (lower, upper) = self.displayed_bounds();
        let denom = self.mode_denominator();
        let left = ComponentScale::blended(1. - weight, lo).checked()?;
        let right = ComponentScale::blended(weight, hi).checked()?;
        let early = ModeScale {
            component: left,
            denom,
        };
        let late = ModeScale {
            component: right,
            denom,
        };
        let log_ratio =
            log_quotient(left.weight, right.weight) + log_quotient(right.total, left.total);
        let early_joins = lo.mode_joins();
        let late_joins = hi.mode_joins();
        let mut best = 0.;
        let mut peak = Peak::Unattained;
        let mut interior = Vec::new();
        for (l, r) in overlaps(lo, hi, low, high.ratio()) {
            let a = l.a.0.max(r.a.0).max(low.ratio().0);
            let b = l.b.0.min(r.b.0).min(high.ratio().0);
            let blend = |x: f64, log| {
                let left = l.mode_terms(x, log, early);
                let right = r.mode_terms(x, log, late);
                array::from_fn::<_, 3, _>(|i| left[i] + right[i])
            };
            let affine = if log {
                None
            } else {
                l.affine_direction(r, log_ratio)
            };
            let plateau = affine == Some(0.);
            let display = |x| Root::Ratio(Ratio(x)).output(self.coordinate, self.source.forward());
            let candidate = |x, value| {
                let left = l.mode_terms(x, log, early)[0];
                let right = r.mode_terms(x, log, late)[0];
                let limit = left + right;
                let x = Ratio(x);
                let included = x > Ratio::ZERO && self.includes_mode(value);
                // A single displayed value can round across both expiries' joins.
                let displayed = included
                    .then(|| self.point(value))
                    .filter(|p| p.ratio().0 > 0. && p.ratio().0.is_finite());
                let point = if let Some(displayed) = displayed {
                    let ratio = displayed.ratio();
                    let jacobian = if log { ratio.0 } else { 1. };
                    let at = |piece: Piece, expiry: Expiry, scale: ModeScale, joins, height| {
                        if piece.recheck_join(displayed, joins) {
                            scale.density(expiry.density_at(ratio), jacobian)
                        } else {
                            height
                        }
                    };
                    at(l, lo, early, early_joins, left) + at(r, hi, late, late_joins, right)
                } else {
                    0.
                };
                let peak = if included && point >= limit {
                    Peak::Attained(value)
                } else if plateau {
                    Peak::OpenPlateau
                } else {
                    Peak::Unattained
                };
                ModeCandidate {
                    limit,
                    height: limit.max(point),
                    peak,
                }
            };
            let mut consider = |c: ModeCandidate, pruned: bool| {
                if (!pruned || c.height > c.limit) && peak.prefers(best, c.height) {
                    best = c.height;
                    peak = c.peak;
                }
            };
            // Partition before comparing heights. A nonzero slope on
            // a monotone span resolves a rounded tie.
            let slopes =
                blended_mode_slopes((l, r), [a, b], log, log_ratio, affine, blend, &mut interior);
            // Match each bound to its own endpoint. A knot strictly inside
            // the interval can share a rounded ratio with either bound.
            let start = if Ratio(a) != low.ratio()
                || l.starts_after(low, early_joins[1])
                || r.starts_after(low, late_joins[1])
            {
                candidate(a, display(a))
            } else {
                candidate(a, lower)
            };
            let end = b.is_finite().then(|| {
                let join = early_joins.contains(&Ratio(b)) || late_joins.contains(&Ratio(b));
                let value = if Ratio(b) != high.ratio() || (log && join && b.ln() < upper) {
                    display(b)
                } else {
                    upper
                };
                candidate(b, value)
            });
            let [left, right] = slopes.endpoints;
            let [rising, falling] = if !interior.is_empty() {
                [left > 0., right < 0.]
            } else if left > 0. && right < 0. && b.to_bits() - a.to_bits() == 1 {
                // The peak lies between adjacent floats. Compare both heights
                // unless only one endpoint actually attains its limit.
                let first = matches!(start.peak, Peak::Attained(_));
                let last = end
                    .as_ref()
                    .is_some_and(|c| matches!(c.peak, Peak::Attained(_)));
                [!first && last, first && !last]
            } else {
                // A stationary endpoint can be the higher peak across a
                // valley even when there is no interior maximum.
                let ModeSlopes { min, max, .. } = slopes;
                [min >= 0. && max > 0., max <= 0. && min < 0.]
            };
            consider(start, rising);
            for x in interior.drain(..) {
                consider(candidate(x, display(x)), false);
            }
            if let Some(end) = end {
                consider(end, falling || plateau);
            }
        }
        Ok(match peak {
            Peak::Attained(x) => Some(x),
            Peak::Unattained | Peak::OpenPlateau => None,
        })
    }
}

fn blended_mode_slopes(
    (l, r): (Piece, Piece),
    [a, b]: [f64; 2],
    log: bool,
    log_ratio: f64,
    affine: Option<f64>,
    blend: impl Fn(f64, bool) -> [f64; 3],
    interior: &mut Vec<f64>,
) -> ModeSlopes {
    if let Some(direction) = affine {
        return ModeSlopes::new([direction; 2]);
    }

    match (l.shape, r.shape) {
        // The density is convex in log strike. Opposing powers
        // can have a minimum, but never an interior maximum.
        (Shape::Power(k, w, log_l, _), Shape::Power(h, v, log_r, _)) => {
            let s = if log { 0. } else { 1. };
            let p = if w == 0. { 0. } else { k - s };
            let q = if v == 0. { 0. } else { h - s };
            if p > 0. && q < 0. {
                // Compare magnitudes of x f'(x) before underflow.
                // Nesting puts the increasing power on the early wing.
                let relative = log_quotient(p, -q)
                    + log_quotient(w, v)
                    + log_ratio
                    + log_quotient(k, h)
                    + (log_r - log_l);
                ModeSlopes::new([a, b].map(|x| {
                    if x == 0. {
                        return -1.;
                    }
                    relative + p * Ratio(x).log_relative_to(l.b, log_l)
                        - q * Ratio(x).log_relative_to(r.b, log_r)
                }))
            } else {
                ModeSlopes::new([p, q])
            }
        }
        // Use the direction shared by both pieces even when
        // the power underflows against a constant line.
        (Shape::Power(k, w, _, _), Shape::Line(y, z)) if !log && w > 0. && k > 1. && y <= z => {
            ModeSlopes::new([1.; 2])
        }
        (Shape::Power(k, w, _, _), Shape::Line(y, z)) if !log && w > 0. && k < 1. && y >= z => {
            ModeSlopes::new([-1.; 2])
        }
        (_, Shape::Exponential(..)) if !log => ModeSlopes::new([-1.; 2]),
        (Shape::Exponential(_, w), Shape::Line(y, z)) if !log && (w > 0. || y > z) && y >= z => {
            ModeSlopes::new([-1.; 2])
        }
        _ => visit_stationary_points(l, r, [a, b], log, log_ratio, blend, |x| {
            interior.push(x);
        }),
    }
}

impl PowerWing {
    // Distinct ratios can have the same log, and a contraction can
    // preserve a log boundary even when the ratios coincide.
    fn extends_above(self, low: Point) -> bool {
        match low {
            Point::Log(y) => y < self.log_end,
            Point::Ratio(x) => x < self.end || x.0.ln() < self.log_end,
        }
    }

    // Retain the original power scale and clip only the search interval.
    // Clipping its mass first can erase a divergent density at zero.
    fn mode_power(self, low: Point) -> Option<Piece> {
        self.piece(low, Ratio::INFINITY.into())
    }
}

impl<'a> Expiry<'a> {
    fn mode_joins(self) -> [Ratio; 2] {
        let grid = self.surface.curve(self.index).breaks();
        [Ratio(grid[0]), Ratio(grid[grid.len() - 1])]
    }

    // Keep the original line slope too. Interpolating at two close
    // bounds can round a rising or falling line into a flat one.
    fn mode_spline(self, low: Ratio, high: Ratio) -> impl Iterator<Item = Piece> + 'a {
        let grid = self.surface.curve(self.index).breaks();
        let i = grid.partition_point(|&x| x <= low.0);
        let j = grid.partition_point(|&x| x < high.0);
        let start = if i > 0 && i < grid.len() {
            Ratio(grid[i - 1])
        } else {
            low
        };
        let end = grid.get(j).copied().map_or(high, Ratio);
        self.spline(start, end)
    }
}

fn overlaps<'a>(
    lo: Expiry<'a>,
    hi: Expiry<'a>,
    low: Point,
    high: Ratio,
) -> impl Iterator<Item = (Piece, Piece)> + 'a {
    let pieces = |e: Expiry<'a>| {
        e.wing()
            .mode_power(low)
            .into_iter()
            .chain(e.mode_spline(low.ratio(), high))
            .peekable()
    };
    let mut left = pieces(lo);
    let mut right = pieces(hi);
    iter::from_fn(move || {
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

// Keep the factors separate: a positive mixture weight divided by a
// large average density can round to zero even for a divergent wing.
#[derive(Clone, Copy)]
struct ModeScale {
    component: ComponentScale,
    denom: f64,
}

impl ModeScale {
    fn multiplier(self) -> f64 {
        self.component.apply(1., self.denom)
    }

    fn log(self) -> f64 {
        self.component.weight.ln() - self.component.total.ln() - self.denom.ln()
    }

    fn density(self, y: f64, jacobian: f64) -> f64 {
        let projected = y * jacobian;
        let scale = self.multiplier();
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

// Dividing first preserves relative differences between very small factors.
fn log_quotient(num: f64, den: f64) -> f64 {
    let ratio = num / den;
    if ratio.is_normal() {
        ratio.ln()
    } else {
        num.ln() - den.ln()
    }
}

impl Piece {
    // Lines retain their original knots. A power starts at the condition
    // bound, and an exponential can also be clipped inside its wing.
    fn starts_after(self, low: Point, last: Ratio) -> bool {
        match self.shape {
            Shape::Power(..) => false,
            Shape::Line(..) => low.before(self.a.into()),
            Shape::Exponential(..) => low.before(last.into()),
        }
    }

    // The spline owns both knots. Keep the analytic height while the
    // displayed point stays on the same side of the join.
    fn recheck_join(self, point: Point, [first, last]: [Ratio; 2]) -> bool {
        let ratio = point.ratio();
        match self.shape {
            Shape::Line(..) => ratio < first || ratio > last,
            Shape::Power(..) => ratio >= first && !point.before(first.into()),
            Shape::Exponential(..) => ratio <= last,
        }
    }

    // A small but positive premium can still give an infinite limit at zero.
    // Combine the exponents when either factor loses its range in isolation.
    fn power_height(self, x: Ratio, k: f64, w: f64, log_b: f64, s: f64, scale: ModeScale) -> f64 {
        if w == 0. || scale.component.weight == 0. {
            return 0.;
        }
        if x == Ratio::ZERO && k < s {
            return f64::INFINITY;
        }
        let exponent = if k == s || x == self.b {
            0.
        } else {
            (k - s) * x.log_relative_to(self.b, log_b)
        };
        // Scale after evaluating the join, as on the adjacent spline.
        let density = w * k;
        let projected = density / self.b.0.powf(s);
        let multiplier = scale.multiplier();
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
        if w == 0. || scale.component.weight == 0. {
            return 0.;
        }
        // Apply the rate to the tail mass before projecting the density.
        // The rate times the Jacobian alone can overflow at a distant join.
        let density = w * k;
        let exponent = -k * (x.0 - self.a.0);
        let factor = exponent.exp();
        // Near a log peak, changes in x and decay cancel. Combine them
        // before scaling so rounding does not break a tie at adjacent ratios.
        let projection = x.0.powf(power) * factor;
        let projected = density * projection;
        let multiplier = scale.multiplier();
        let height = projected * multiplier;
        if density.is_normal()
            && factor.is_normal()
            && projection.is_normal()
            && projected.is_normal()
            && multiplier.is_normal()
            && height.is_normal()
        {
            height
        } else {
            (w.ln() + k.ln() + power * x.0.ln() + scale.log() + exponent).exp()
        }
    }

    fn line_at(self, x: f64, l: f64, r: f64) -> f64 {
        if x == self.b.0 || l == r {
            r
        } else {
            let width = self.b.0 - self.a.0;
            ((self.b.0 - x) / width) * l + ((x - self.a.0) / width) * r
        }
    }

    // Compare weighted affine slopes before dividing by knot spacing.
    // A nonconstant line may have a derivative smaller than one subnormal.
    fn affine_direction(self, other: Self, log_ratio: f64) -> Option<f64> {
        let slope = |piece: Self| match piece.shape {
            Shape::Line(l, r) => Some((r - l, (piece.b.0 - piece.a.0).ln())),
            Shape::Power(2., w, log_b, _) => Some((2. * w, 2. * log_b)),
            Shape::Power(1., _, _, _) | Shape::Power(_, 0., _, _) | Shape::Exponential(_, 0.) => {
                Some((0., 0.))
            }
            _ => None,
        };
        let (l, left) = slope(self)?;
        let (r, right) = slope(other)?;
        if l == 0. {
            return Some(r);
        }
        if r == 0. || l.signum() == r.signum() {
            return Some(l);
        }
        let relative = log_ratio + log_quotient(l.abs(), r.abs()) + (right - left);
        Some(l.signum() * relative)
    }

    // Density and its first two derivatives in forward ratio. For the log
    // view multiply the derivatives by x and x² respectively. This preserves
    // their signs without losing the peak of a very slow exponential to k².
    fn mode_terms(self, x: f64, log: bool, scale: ModeScale) -> [f64; 3] {
        let a = self.a.0;
        let b = self.b.0;
        match self.shape {
            Shape::Line(l, r) => {
                let width = b - a;
                let y = self.line_at(x, l, r);
                if log {
                    let height = scale.density(y, x);
                    let change = x * scale.density(r - l, x / width);
                    // For an affine f, (x f(x))' = f(2x). Combine before
                    // scaling so a vertex at an excluded bound stays there.
                    let slope = (l - r).mul_add((b - x - x) / width, r);
                    [height, scale.density(slope, x), 2. * change]
                } else {
                    [
                        scale.density(y, 1.),
                        scale.density(r - l, width.recip()),
                        0.,
                    ]
                }
            }
            Shape::Power(k, w, log_b, _) => {
                let s = if log { 0. } else { 1. };
                let p = k - s;
                let y = self.power_height(Ratio(x), k, w, log_b, s, scale);
                if log {
                    [y, p * y, (p - 1.) * (p * y)]
                } else {
                    // At zero only the limit matters, since two power wings
                    // cannot have an interior maximum.
                    let slope = if p == 1. {
                        scale.density(w, k) / b / b
                    } else if x == 0. {
                        0.
                    } else {
                        p * y / x
                    };
                    [y, slope, 0.]
                }
            }
            Shape::Exponential(k, w) => {
                let power = if log { 1. } else { 0. };
                let y = self.exponential_height(Ratio(x), k, w, power, scale);
                if y == 0. {
                    return [0.; 3];
                }
                if log {
                    let t = k * x;
                    let slope = if x == 1. / k {
                        0.
                    } else {
                        (-k).mul_add(x, 1.) * y
                    };
                    [y, slope, (t - 2.) * (t * y)]
                } else {
                    [y, -k * y, 0.]
                }
            }
        }
    }
}

struct ModeSlopes {
    endpoints: [f64; 2],
    min: f64,
    max: f64,
}

impl ModeSlopes {
    fn new([left, right]: [f64; 2]) -> Self {
        Self {
            endpoints: [left, right],
            min: left.min(right),
            max: left.max(right),
        }
    }
}

// The early wing may overlap a later line or a slower wing. Split the
// overlap into intervals containing at most one maximum, in strike order.
fn visit_stationary_points(
    early: Piece,
    late: Piece,
    [a, b]: [f64; 2],
    log: bool,
    log_ratio: f64,
    blend: impl Fn(f64, bool) -> [f64; 3],
    mut visit: impl FnMut(f64),
) -> ModeSlopes {
    use Shape::*;
    let terms = |x| blend(x, log);
    let left = terms(a)[1];
    let right = if b.is_finite() { terms(b)[1] } else { 0. };
    let mut slopes = ModeSlopes::new([left, right]);
    let mut cuts = [a, a, b, b, b];
    match (early.shape, late.shape) {
        (Line(..), Line(..)) => {
            // An endpoint vertex can round into the open interval.
            if !(left > 0. && right < 0.) {
                return slopes;
            }
            // Differentiate x times the line before scaling by x². At a
            // tiny lower bound the scaled curvature can round to zero.
            let [y, slope, _] = blend(a, false);
            if slope < 0. {
                let x = 0.5 * a - 0.5 * y / slope;
                if a < x && x < b {
                    visit(x);
                    return slopes;
                }
            }
            // The vertex can round onto a bound even on a wide span.
            // Bracket it below if the endpoint slopes still disagree.
        }
        (Exponential(k, _), Exponential(h, _)) => {
            // Between the individual peaks u <= v, the ratio of opposing
            // slopes turns where (x-u)(v-x) = uv. Outside, slopes agree.
            let (u, v) = (1. / k, 1. / h);
            if u >= b || v <= a {
                return slopes;
            }
            if u == v {
                visit(u);
                return slopes;
            }
            // An individual peak is a candidate only if the other wing
            // contributes no slope there (including a zero-mass wing).
            let start = a.max(u);
            let end = b.min(v);
            cuts = [start, start, end, end, end];
            let ratio = h / k;
            let d = 1. - ratio;
            let disc = d.mul_add(d, -4. * ratio);
            if disc > 0. {
                let offset = (d + disc.sqrt()) / 2.;
                // The turns sit the same distance from u and v. That
                // distance is at least u, but can be less than half an
                // ULP of v. Sample the rising side before the slow peak.
                let distance = u / offset;
                cuts[1] = (u + distance).clamp(start, end);
                if v.is_finite() && v > 0. {
                    let before_peak = f64::from_bits(v.to_bits() - 1);
                    cuts[2] = (v - distance).min(before_peak).clamp(cuts[1], end);
                }
            }
        }
        (Power(k, w, log_b, _), Line(l, r)) if log && w > 0. && k > 1. && k != 2. && l > r => {
            // The power's curvature at its join B is w k² (k-1) / B².
            // Balance it against the line's constant curvature before
            // scaling by x², which can erase both terms near zero.
            let width = late.b.0 - late.a.0;
            let relative = -log_ratio
                + log_quotient(l - r, w)
                + log_quotient(2., k - 1.)
                + 2. * (log_b - k.ln())
                - width.ln();
            // Scale the original join directly. Taking its log and then
            // exponentiating can move it by several representable steps.
            let offset = relative / (k - 2.);
            let factor = offset.exp();
            let x = if factor.is_normal() {
                early.b.0 * factor
            } else {
                (log_b + offset).exp()
            };
            // Even if the cut rounds onto a bound, its neighbor can still
            // separate a maximum from a minimum inside the overlap.
            if x.is_finite() && x > 0. {
                let lo = f64::from_bits(x.to_bits() - 1);
                let hi = f64::from_bits(x.to_bits() + 1);
                if lo < b && hi > a {
                    cuts[1] = lo.clamp(a, b);
                    cuts[2] = x.clamp(a, b);
                    cuts[3] = hi.clamp(a, b);
                }
            }
        }
        (Exponential(k, _), Line(..)) if log => {
            // The exponential's curvature turns once at 3/k.
            let split = (3. / k).clamp(a, b);
            cuts[1] = crossing(a, split, |x| terms(x)[2]).map_or(a, |[_, hi]| hi);
            cuts[2] = crossing(split, b, |x| terms(x)[2]).map_or(b, |[_, hi]| hi);
        }
        _ => {}
    }

    // Follow the signs on either side of a zero cut. Only a transition
    // from rising to falling gives a maximum. Outside the two exponential
    // peaks the component slopes agree, even if both underflow.
    let mut rising_from = (cuts[0] > a).then_some(a);
    let mut stationary = None;
    for (i, &cut) in cuts.iter().enumerate() {
        if i > 0 && cut == cuts[i - 1] {
            continue;
        }
        let slope = if cut == a {
            left
        } else if cut == b && b.is_finite() {
            right
        } else {
            let slope = terms(cut.min(f64::MAX))[1];
            slopes.min = slopes.min.min(slope);
            slopes.max = slopes.max.max(slope);
            slope
        };
        if slope > 0. {
            rising_from = Some(cut);
            stationary = None;
            continue;
        }
        if slope == 0. {
            if a < cut && cut < b {
                stationary.get_or_insert(cut);
            }
            // Beyond the slower exponential's peak both wings fall.
            if cut != cuts[4] || cut == b {
                continue;
            }
        }
        let Some(start) = rising_from.take() else {
            continue;
        };
        if let Some(x) = stationary.take() {
            visit(x);
        } else if let Some([lo, hi]) = crossing(start, cut, |x| terms(x)[1]) {
            if a < lo && lo < b {
                visit(lo);
            }
            if hi != lo && a < hi && hi < b {
                visit(hi);
            }
        }
    }

    slopes
}

// Return an exact root or the two consecutive ratios enclosing it.
fn crossing(mut a: f64, mut b: f64, f: impl Fn(f64) -> f64) -> Option<[f64; 2]> {
    // An exponential's reciprocal rate can exceed the finite ratio range.
    b = b.min(f64::MAX);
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
            return Some([mid; 2]);
        }
        if (value > 0.) == sign {
            a = mid;
        } else {
            b = mid;
        }
    }

    Some([a, b])
}

struct ModeCandidate {
    limit: f64,
    height: f64,
    peak: Peak,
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
            matches!(self.piece.shape, Shape::Power(k, _, _, _) if k > 1. && self.piece.b.0 > 0.5);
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
            Shape::Power(k, _, _, _) if k == s => Peak::OpenPlateau,
            _ => Peak::Unattained,
        }
    }

    fn peak(self, view: &Distribution, s: f64, x: Ratio, last: Ratio) -> Peak {
        // A log join and a bound can share a ratio. Prefer the join when
        // included, otherwise let the bound determine attainment below.
        if let Shape::Power(k, _, log_b, _) = self.piece.shape {
            if k > s
                && view.coordinate == Coordinate::LogMoneyness
                && x == self.piece.b
                && view.includes_mode(log_b)
            {
                return Peak::Attained(log_b);
            }
        }
        let mut bounds = (Bound::Unbounded, Bound::Unbounded);
        if let Some(c) = view.condition {
            let project = |bound| {
                view.projected_bound(bound).map(|e| match self.domain {
                    Domain::Displayed => e.ratio,
                    Domain::Spline(t) => t.spline_bound(e.point()),
                })
            };
            bounds = (project(c.low), project(c.high));
            let starts_after = match self.domain {
                Domain::Displayed => self.piece.starts_after(c.low(), last),
                Domain::Spline(t) => t.wing.extends_above(c.low()),
            };
            if starts_after {
                bounds.0 = Bound::Unbounded;
            }
        }
        if !(x > Ratio::ZERO && bounds.contains(&x)) {
            return self.unattained(s);
        }
        let (low, high) = view.displayed_bounds();
        let projected = view.clamp(match bounds {
            (Bound::Included(a), _) if x == a => low,
            (_, Bound::Included(b)) if x == b => high,
            _ => self
                .domain
                .root(x)
                .output(view.coordinate, view.source.forward()),
        });
        // An interior peak can round onto an excluded displayed endpoint.
        if view.includes_mode(projected) {
            Peak::Attained(projected)
        } else {
            self.unattained(s)
        }
    }
}
