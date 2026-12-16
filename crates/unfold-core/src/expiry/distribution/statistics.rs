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

use exn::bail;

use super::Coordinate;
use super::Distribution;
use super::Piece;
use super::Ratio;
use super::Shape;
use crate::Result;
use crate::UnfoldError;

/// Central statistics in the distribution's active units.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Moments {
    /// Expected value.
    pub mean: f64,
    /// Second central moment.
    pub variance: f64,
    /// Standardized third moment, undefined at zero variance.
    pub skewness: Option<f64>,
    /// Standardized fourth moment minus three, undefined at zero variance.
    pub excess_kurtosis: Option<f64>,
}

impl Distribution<'_> {
    /// Expected value in the current coordinate.
    pub fn mean(&self) -> Result<f64> {
        let (mean, ..) = self.first_pass()?;
        Ok(mean * self.scale())
    }

    fn scale(&self) -> f64 {
        if self.coordinate == Coordinate::Price {
            self.expiry.forward()
        } else {
            1.
        }
    }

    fn bounds(&self) -> (Ratio, Ratio) {
        self.condition
            .map_or((Ratio::ZERO, Ratio::INFINITY), |c| (c.low_x(), c.high_x()))
    }

    fn first_pass(&self) -> Result<(f64, Center, f64, [Ratio; 2])> {
        let (low, high) = self.bounds();
        let mut span = [Ratio::ZERO; 2];
        let mut center = Center {
            axis: match self.coordinate {
                Coordinate::Price | Coordinate::Normalized => Axis::Linear,
                Coordinate::LogMoneyness => Axis::Log,
            },
            origin: Ratio::ZERO,
            displacement: 0.,
            unit: 1.,
        };
        // Normalize before multiplying by small offsets in remote wings.
        let normalizer = self.condition.map_or(1., |c| c.mass);
        let mut mass = 0.;
        let mut sum = 0.;
        for p in self.pieces(low, high) {
            let weight = p.checked_mass()?;
            if weight == 0. {
                continue;
            }
            if mass == 0. {
                span[0] = p.a;
                center.origin = match center.axis {
                    Axis::Log if p.a == Ratio::ZERO => Ratio(1.),
                    _ => p.a,
                };
            }
            span[1] = p.b;
            mass += weight;
            sum += (weight / normalizer) * p.centered(center, 1)[1];
        }
        center.displacement = sum / (mass / normalizer);
        let origin = match center.axis {
            Axis::Linear => center.origin.0,
            Axis::Log => center.origin.0.ln(),
        };
        let mean = origin + center.displacement;
        if !(mean * self.scale()).is_finite() {
            bail!(UnfoldError::solver_failure("non-finite distribution mean"));
        }
        Ok((mean, center, mass, span))
    }

    /// Integrate about the mean to avoid subtracting nearly equal raw moments.
    pub fn moments(&self) -> Result<Moments> {
        let (mean, mut center, total, [low, high]) = self.first_pass()?;
        // Scale before taking powers, so even tiny wings retain their fourth moment.
        let (a, b) = (low.0, high.0);
        center.unit = match center.axis {
            Axis::Linear if b.is_finite() && b > a => b - a,
            Axis::Log if a > 0. && b.is_finite() && b > a => (b / a).ln(),
            _ => 1.,
        };
        let mut sums = [0.; 5];
        for p in self.pieces(low, high) {
            let weight = p.mass() / total;
            if weight == 0. {
                continue;
            }
            let local = p.centered(center, 4);
            for n in 2..=4 {
                sums[n] += weight * local[n];
            }
        }
        let scale = self.scale();
        let variance = sums[2] * (center.unit * scale).powi(2);
        let skewness = (variance > 0.).then(|| sums[3] / (sums[2] * sums[2].sqrt()));
        let excess_kurtosis = (variance > 0.).then(|| sums[4] / sums[2].powi(2) - 3.);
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
            mean: mean * scale,
            variance,
            skewness,
            excess_kurtosis,
        })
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
    fn offset(self, Ratio(x): Ratio) -> f64 {
        let delta = x - self.origin.0;
        let relative = match self.axis {
            Axis::Linear => delta,
            Axis::Log if delta.abs() < 0.5 * self.origin.0 => (delta / self.origin.0).ln_1p(),
            Axis::Log => x.ln() - self.origin.0.ln(),
        };
        relative - self.displacement
    }
}

impl Piece {
    // Work in ratios until the final price scaling. For each piece, expand
    // about its nearby endpoint, so all powers are of local distances.
    fn centered(self, center: Center, order: usize) -> [f64; 5] {
        let (a, b) = (self.a.0, self.b.0);
        let mut raw = [0.; 5];
        raw[0] = 1.;
        let (offset, scale) = match (center.axis, self.shape) {
            (Axis::Linear, Shape::Line(l, r)) => {
                for (n, value) in raw.iter_mut().enumerate().take(order + 1).skip(1) {
                    let j = n as f64;
                    *value = 2. * (l / (j + 1.) + r) / ((j + 2.) * (l + r));
                }
                (center.offset(self.a), b - a)
            }
            (Axis::Log, Shape::Line(l, r)) => {
                // t = ln(x/a)/h. Integrate e^(ht) and
                // e^(2ht)-e^(ht) term by term, without subtracting primitives.
                let h = -self.log_ratio();
                let mut term = 1.;
                let mut doubled = 1.;
                raw[0] = 0.;
                for i in 0.. {
                    let coefficient = l * term + (r - l) * (doubled - term) / h.exp_m1();
                    for (n, value) in raw.iter_mut().enumerate().take(order + 1) {
                        *value += coefficient / (i + n + 1) as f64;
                    }
                    term *= h / (i + 1) as f64;
                    doubled *= 2. * h / (i + 1) as f64;
                    if doubled <= f64::EPSILON * h {
                        break;
                    }
                }
                for n in 1..=order {
                    raw[n] /= raw[0];
                }
                raw[0] = 1.;
                (center.offset(self.a), h)
            }
            (Axis::Linear, Shape::Power(k, _)) => {
                // Incomplete beta moments of t = 1-x/b.
                let d = (b - a) / b;
                let z = k * self.log_ratio();
                for n in 1..=order {
                    let j = n as f64;
                    raw[n] = if z > -1. && d < 0.5 {
                        let mut term = 1.;
                        let mut sum = 0.;
                        for i in 0.. {
                            sum += term / (j + i as f64 + 1.);
                            term *= d * (i as f64 + 1. - k) / (i + 1) as f64;
                            if term.abs() < f64::EPSILON {
                                break;
                            }
                        }
                        k * d.powi(n as i32 + 1) * sum / (-z.exp_m1())
                    } else {
                        (j * raw[n - 1] - d.powi(n as i32) * k * z.exp() / (-z.exp_m1())) / (k + j)
                    };
                }
                (center.offset(self.b), -b)
            }
            (Axis::Log, Shape::Exponential(k, _)) => {
                return log_wing(self.a, k, k * (b - a), center, order);
            }
            (Axis::Log, Shape::Power(k, _)) | (Axis::Linear, Shape::Exponential(k, _)) => {
                let (limit, offset, scale) = match center.axis {
                    Axis::Log => (-k * self.log_ratio(), center.offset(self.b), -1. / k),
                    Axis::Linear => (k * (b - a), center.offset(self.a), 1. / k),
                };
                // Truncated unit exponential. Use the positive lower gamma
                // series near zero, integration by parts elsewhere.
                for n in 1..=order {
                    let j = n as f64;
                    raw[n] = if limit < 1. {
                        let mut term = 1. / (j + 1.);
                        let mut sum = term;
                        for i in 2.. {
                            term *= limit / (j + i as f64);
                            sum += term;
                            if term < f64::EPSILON {
                                break;
                            }
                        }
                        limit.powi(n as i32 + 1) * sum / limit.exp_m1()
                    } else if limit > 750. {
                        j * raw[n - 1]
                    } else {
                        j * raw[n - 1] - limit.powi(n as i32) / limit.exp_m1()
                    };
                }
                (offset, scale)
            }
        };
        let (offset, scale) = (offset / center.unit, scale / center.unit);
        // Repeated multiplication by offset + scale*t under the integral.
        for degree in 1..=order {
            for n in (degree..=order).rev() {
                raw[n] = offset * raw[n - 1] + scale * raw[n];
            }
        }
        raw
    }
}

// Eight-point Gauss-Legendre in t=lambda*(x-a). Panels grow with the
// logarithm's distance from its singularity. Beyond 64 the exponential
// contributes less than 1e-20 even to the fourth unit exponential moment.
fn log_wing(Ratio(a): Ratio, k: f64, limit: f64, center: Center, order: usize) -> [f64; 5] {
    let offset = center.offset(Ratio(a));
    let mut sums = [0.; 5];
    let mut lo = 0.;
    let end = limit.min(64.);
    while lo < end {
        let hi = (lo + (a * k + lo).min(2.)).min(end);
        let half = (hi - lo) * 0.5;
        for (node, weight) in [
            (0.1834346424956498, 0.362683783378362),
            (0.525532409916329, 0.3137066458778873),
            (0.7966664774136267, 0.2223810344533745),
            (0.9602898564975363, 0.1012285362903763),
        ] {
            for sign in [-1., 1.] {
                let t = lo + half * (1. + sign * node);
                let x = (offset + (t / (a * k)).ln_1p()) / center.unit;
                let mut term = half * weight * (-t).exp() / (-(-limit).exp_m1());
                for value in &mut sums[1..=order] {
                    term *= x;
                    *value += term;
                }
            }
        }
        lo = hi;
    }
    sums
}
