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

//! Split the conditional measure locally, preserving the caller's open boundaries.

use std::iter;

use crate::query::expiry::Coordinate;
use crate::query::expiry::Ratio;
use crate::query::expiry::distribution::DistributionView;
use crate::query::expiry::distribution::Domain;
use crate::query::expiry::distribution::Piece;
use crate::query::expiry::distribution::Point;
use crate::query::expiry::distribution::Segment;
use crate::query::expiry::distribution::Shape;
use crate::query::expiry::distribution::expectation::Map;
use crate::query::expiry::distribution::expectation::Weight;
use crate::support::error::Result;
use crate::support::error::UnfoldError;

impl DistributionView<'_> {
    pub(super) fn active_breaks(&self, breaks: &[f64]) -> Vec<f64> {
        let (low, high) = self.displayed_bounds();
        let support = low..=high;
        let mut points = breaks
            .iter()
            .copied()
            .filter(|&x| {
                support.contains(&x) && (self.coordinate == Coordinate::LogMoneyness || x > 0.)
            })
            .map(|x| if x == 0. { 0. } else { x })
            .collect::<Vec<_>>();
        points.sort_unstable_by(f64::total_cmp);
        points.dedup();
        points
    }
}

impl Segment<'_> {
    // Lines use the original spline coordinate. Both wings use exponential
    // decay measured from the near end of this already conditioned piece.
    fn resolve_break(self, view: &DistributionView, x: f64) -> f64 {
        let p = self.piece;
        let log_x = || match view.coordinate {
            Coordinate::LogMoneyness => x,
            Coordinate::Normalized => x.ln(),
            Coordinate::Price => x.ln() - view.source.forward().ln(),
        };
        if let Shape::Power(k, _, log_b, _) = p.shape {
            return k * (log_b - log_x());
        }
        let z = match self.domain {
            Domain::Displayed => view.ratio(x).0,
            Domain::Spline(c) if view.coordinate == Coordinate::LogMoneyness => c.log_z(x).exp(),
            Domain::Spline(c) => c.spline_bound(view.ratio(x)).0,
        };
        match p.shape {
            Shape::Exponential(rate, _) if !z.is_finite() => {
                // Just as in project(), the decay time can be finite even
                // when the underlying spline ratio is unrepresentable.
                let log_z = match self.domain {
                    Domain::Displayed => log_x(),
                    Domain::Spline(c) => c.log_z(log_x()),
                };
                (rate.ln() + log_z).exp() - rate * p.a.0
            }
            Shape::Exponential(rate, _) => rate * (z - p.a.0),
            _ => z,
        }
    }
}

impl Weight {
    // A small share or a remote cut can erase the probability before it
    // multiplies a large payoff. Form its log from the original factors.
    fn split(parent: f64, share: f64, decay: f64) -> Self {
        let probability = parent * ((-decay).exp() * share);
        if share > 0. && probability < f64::MIN_POSITIVE {
            Self::Log(parent.ln() - decay + share.ln())
        } else {
            Self::Direct(probability)
        }
    }
}

impl<'a> Map<'a> {
    // Adjacent floats leave one possible sample only when the other
    // endpoint of the slice is an included bound, never a second cut.
    pub(super) fn endpoint_sample(self, view: &DistributionView) -> Option<f64> {
        let (low, high) = view.displayed_bounds();
        let (bound, cut) = match (self.lower_break, self.upper_break) {
            (None, Some(cut)) => (low, cut),
            (Some(cut), None) => (high, cut),
            _ => return None,
        };
        (low < cut
            && cut < high
            && bound.is_finite()
            && (view.coordinate == Coordinate::LogMoneyness || bound > 0.)
            && libm::nextafter(bound, cut) == cut
            && view.contains(bound))
        .then_some(bound)
    }

    pub(super) fn split(
        view: &DistributionView,
        segment: Segment<'a>,
        weight: f64,
        breaks: &[f64],
    ) -> impl Iterator<Item = Result<Self>> {
        let p = segment.piece;
        // Match each boundary to its own displayed endpoint. Two log
        // bounds can share a ratio, even on opposite sides of a break.
        let display = |z, bound: Point, value: f64, clip: fn(f64, f64) -> f64| {
            let root = segment
                .domain
                .root(z)
                .output(view.coordinate, view.source.forward());
            match segment.domain {
                // A projected bound can shorten a spline span but cannot
                // extend it across a join sharing the same rounded ratio.
                Domain::Displayed if bound.ratio() == z => match p.shape {
                    Shape::Power(..) => value,
                    _ => clip(value, root),
                },
                Domain::Spline(c) if bound.log() > c.wing.log_end && c.spline_bound(bound) == z => {
                    clip(value, root)
                }
                _ => root,
            }
        };
        let (lo, hi) = view.support();
        let (lower, upper) = view.displayed_bounds();
        let (low, high) = match (p.shape, view.coordinate) {
            (Shape::Power(_, _, log_b, width), Coordinate::LogMoneyness) => {
                // Subtracting the width can move an exact endpoint cut
                // one float into the interval. Prefer the original bound.
                let log_a = if p.a == lo.ratio() {
                    lower
                } else {
                    log_b - width
                };
                (log_a, log_b)
            }
            _ => (
                display(p.a, lo, lower, f64::max),
                display(p.b, hi, upper, f64::min),
            ),
        };
        let first = breaks.partition_point(|&x| x <= low);
        let last = breaks.partition_point(|&x| x < high).max(first);
        let lower = breaks[..first].last().copied();
        let upper = breaks.get(last).copied();
        let power = matches!(p.shape, Shape::Power(..));
        // Increasing decay moves toward lower displayed values only on the power wing.
        let orient = move |a, b| if power { [b, a] } else { [a, b] };
        let [mut previous, far] = orient(lower, upper);
        let mut inside = breaks[first..last].iter().copied();
        let mut next = move || {
            if power {
                inside.next_back()
            } else {
                inside.next()
            }
        };
        let (mut start, limit, step) = match p.shape {
            Shape::Power(k, _, _, width) => (0., k * width, k),
            Shape::Exponential(rate, _) => (0., rate * (p.b.0 - p.a.0), f64::INFINITY),
            Shape::Line(..) => (p.a.0, p.b.0, f64::INFINITY),
        };
        // Merge the geometric join grid with the user's cuts. A cut between
        // two grid points must not change the position of the next one.
        let mut join = step;
        let mut cut = next();
        iter::from_fn(move || {
            if start >= limit {
                return None;
            }
            let end = cut.map_or(limit, |x| segment.resolve_break(view, x));
            if cut.is_some() && !(start < end && end < limit) {
                start = limit;
                let error = UnfoldError::invalid_input("collapsed payoff breakpoint");
                return Some(Err(error.into()));
            }
            // Let a nearby user cut or condition boundary replace a grid
            // point. Retaining both can leave a sliver with no open nodes.
            while step < 0.5 && join < 1. && join - start < 0.01 * join {
                join *= 2.;
            }
            let near_join = step < 0.5 && join < 1.;
            let stop = if near_join && end - join >= 0.01 * join {
                join
            } else {
                end
            };
            let (piece, probability, span) = match p.shape {
                Shape::Line(..) if start == p.a.0 && stop == limit => {
                    (p, Weight::Direct(weight), 0.)
                }
                Shape::Line(l, r) => {
                    // Scale out the parent density before integrating a tiny trapezoid.
                    let width = p.b.0 - p.a.0;
                    let at = |z| {
                        (p.b.0 - z) / width * (l / (l + r)) + (z - p.a.0) / width * (r / (l + r))
                    };
                    let (a, b) = (at(start), at(stop));
                    let piece = Piece {
                        a: Ratio(start),
                        b: Ratio(stop),
                        shape: Shape::Line(a, b),
                    };
                    let fraction = (stop - start) / width * (a + b);
                    (piece, Weight::split(weight, fraction, 0.), 0.)
                }
                _ => {
                    let span = stop - start;
                    let share = (-span).exp_m1() / (-limit).exp_m1();
                    (p, Weight::split(weight, share, start), span)
                }
            };
            let [lower_break, upper_break] = orient(previous, cut.or(far));
            let map = Self {
                segment: Segment { piece, ..segment },
                weight: probability,
                offset: start,
                span,
                q: if near_join || span == 0. {
                    1
                } else if span.is_infinite() {
                    8
                } else {
                    4
                },
                lower_break,
                upper_break,
            };
            start = stop;
            if stop == end {
                previous = cut;
                cut = next();
            }
            Some(Ok(map))
        })
    }
}
