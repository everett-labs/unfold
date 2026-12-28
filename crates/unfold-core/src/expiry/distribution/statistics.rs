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
                    return segment
                        .piece
                        .recheck_join(ratio, [first, last])
                        .then(|| project(ratio, expiry.density_at(ratio)));
                };
                // After contraction the power wing owns the left knot.
                let other_side = match shape {
                    Shape::Power(..) => ratio.0.ln() > t.wing.log_end,
                    Shape::Line(..) => {
                        ratio.0.ln() <= t.wing.log_end || t.spline_bound(ratio) > last
                    }
                    Shape::Exponential(..) => t.spline_bound(ratio) <= last,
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
                    if x != a && a == first {
                        consider(a, project(a, l), true);
                    }
                    let y = segment.piece.line_at(x.0, l, r);
                    consider(x, project(x, y), false);
                    if x != b && b == last {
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
        let (low, high) = self.bounds();
        let log = matches!(self.axis(), Axis::Log);
        let denom = self.mode_denominator();
        let early = ModeScale {
            weight: 1. - weight,
            denom,
        };
        let late = ModeScale { weight, denom };
        let early_joins = lo.mode_joins();
        let late_joins = hi.mode_joins();
        let mut best = 0.;
        let mut peak = Peak::Unattained;
        let mut interior = Vec::new();
        for (l, r) in overlaps(lo, hi, low, high) {
            if self.condition.is_none() {
                l.checked_mass()?;
                r.checked_mass()?;
            }
            let a = l.a.0.max(r.a.0).max(low.0);
            let b = l.b.0.min(r.b.0).min(high.0);
            let blend = |x: f64, log| {
                let left = l.mode_terms(x, log, early);
                let right = r.mode_terms(x, log, late);
                std::array::from_fn::<_, 3, _>(|i| left[i] + right[i])
            };
            let affine = if log {
                None
            } else {
                l.affine_direction(r, weight)
            };
            let plateau = affine == Some(0.);
            let candidate = |x| {
                let left = l.mode_terms(x, log, early)[0];
                let right = r.mode_terms(x, log, late)[0];
                let limit = left + right;
                let x = Ratio(x);
                let value = self.output(x);
                let included = x > Ratio::ZERO && self.includes_mode(value);
                // A single displayed value can round across both expiries' joins.
                let displayed = included
                    .then(|| self.ratio(value))
                    .filter(|r| r.0 > 0. && r.0.is_finite());
                let point = if let Some(ratio) = displayed {
                    let jacobian = if log { ratio.0 } else { 1. };
                    let at = |piece: Piece, expiry: Expiry, scale: ModeScale, joins, height| {
                        if piece.recheck_join(ratio, joins) {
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
            let slopes = if let Some(direction) = affine {
                ModeSlopes::new([direction; 2])
            } else {
                match (l.shape, r.shape) {
                    // The density is convex in log strike. Opposing powers
                    // can have a minimum, but never an interior maximum.
                    (Shape::Power(k, w, log_l), Shape::Power(h, v, log_r)) => {
                        let s = if log { 0. } else { 1. };
                        let p = if w == 0. { 0. } else { k - s };
                        let q = if v == 0. { 0. } else { h - s };
                        if p > 0. && q < 0. {
                            // Compare magnitudes of x f'(x) before underflow.
                            // Nesting puts the increasing power on the early wing.
                            let relative = log_quotient(p, -q)
                                + log_quotient(w, v)
                                + log_quotient(early.weight, late.weight)
                                + log_quotient(k, h)
                                + (log_r - log_l);
                            ModeSlopes::new([a, b].map(|x| {
                                if x == 0. {
                                    return -1.;
                                }
                                let at = |piece: Piece| Piece {
                                    a: Ratio(x),
                                    ..piece
                                };
                                relative + p * at(l).log_ratio(log_l) - q * at(r).log_ratio(log_r)
                            }))
                        } else {
                            ModeSlopes::new([p, q])
                        }
                    }
                    // Use the direction shared by both pieces even when
                    // the power underflows against a constant line.
                    (Shape::Power(k, w, _), Shape::Line(y, z))
                        if !log && w > 0. && k > 1. && y <= z =>
                    {
                        ModeSlopes::new([1.; 2])
                    }
                    (Shape::Power(k, w, _), Shape::Line(y, z))
                        if !log && w > 0. && k < 1. && y >= z =>
                    {
                        ModeSlopes::new([-1.; 2])
                    }
                    (_, Shape::Exponential(..)) if !log => ModeSlopes::new([-1.; 2]),
                    (Shape::Exponential(_, w), Shape::Line(y, z))
                        if !log && (w > 0. || y > z) && y >= z =>
                    {
                        ModeSlopes::new([-1.; 2])
                    }
                    _ => visit_stationary_points(l, r, [a, b], log, weight, blend, |x| {
                        interior.push(x);
                    }),
                }
            };
            let start = candidate(a);
            let end = b.is_finite().then(|| candidate(b));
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
                consider(candidate(x), false);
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

impl PowerWing {
    // Distinct ratios can have the same log, and a contraction can
    // preserve a log boundary even when the ratios coincide.
    fn extends_above(self, low: Ratio) -> bool {
        low < self.end || low.0.ln() < self.log_end
    }

    // Retain the original power scale and clip only the search interval.
    // Clipping its mass first can erase a divergent density at zero.
    fn mode_power(self, low: Ratio) -> Option<Piece> {
        self.extends_above(low).then_some(Piece {
            a: low,
            b: self.end,
            shape: Shape::Power(self.k, self.weight, self.log_end),
        })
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
    low: Ratio,
    high: Ratio,
) -> impl Iterator<Item = (Piece, Piece)> + 'a {
    let pieces = |e: Expiry<'a>| {
        e.wing()
            .mode_power(low)
            .into_iter()
            .chain(e.mode_spline(low, high))
            .peekable()
    };
    let mut left = pieces(lo);
    let mut right = pieces(hi);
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

// Keep the factors separate: a positive mixture weight divided by a
// large average density can round to zero even for a divergent wing.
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
    // The spline owns both knots. Keep the analytic height while the
    // displayed point stays on the same side of the join.
    fn recheck_join(self, ratio: Ratio, [first, last]: [Ratio; 2]) -> bool {
        match self.shape {
            Shape::Line(..) => ratio < first || ratio > last,
            Shape::Power(..) => ratio >= first,
            Shape::Exponential(..) => ratio <= last,
        }
    }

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
        let exponent = -k * (x.0 - self.a.0);
        let factor = exponent.exp();
        // Near a log peak, changes in x and decay cancel. Combine them
        // before scaling so rounding does not break a tie at adjacent ratios.
        let projection = x.0.powf(power) * factor;
        let projected = density * projection;
        let multiplier = scale.weight / scale.denom;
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
    fn affine_direction(self, other: Self, weight: f64) -> Option<f64> {
        let slope = |piece: Self| match piece.shape {
            Shape::Line(l, r) => Some((r - l, (piece.b.0 - piece.a.0).ln())),
            Shape::Power(2., w, log_b) => Some((2. * w, 2. * log_b)),
            Shape::Power(1., _, _) | Shape::Power(_, 0., _) | Shape::Exponential(_, 0.) => {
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
        let relative =
            log_quotient(1. - weight, weight) + log_quotient(l.abs(), r.abs()) + (right - left);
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
                    [height, height + change, 2. * change]
                } else {
                    [
                        scale.density(y, 1.),
                        scale.density(r - l, width.recip()),
                        0.,
                    ]
                }
            }
            Shape::Power(k, w, log_b) => {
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
    weight: f64,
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
        (Power(k, w, log_b), Line(l, r)) if log && w > 0. && k > 1. && k != 2. && l > r => {
            // The power's curvature at its join B is w k² (k-1) / B².
            // Balance it against the line's constant curvature before
            // scaling by x², which can erase both terms near zero.
            let width = late.b.0 - late.a.0;
            let relative = log_quotient(weight, 1. - weight)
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
        if view.includes_mode(projected) {
            Peak::Attained(projected)
        } else {
            self.unattained(s)
        }
    }
}
