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
        let (mean, _, _) = self.first_pass()?;
        Ok(mean * self.scale())
    }

    fn scale(&self) -> f64 {
        if self.coordinate == Coordinate::Price {
            self.expiry.forward()
        } else {
            1.
        }
    }

    fn first_pass(&self) -> Result<(f64, Center, f64)> {
        let mut center = Center {
            origin: self.low,
            displacement: 0.,
            log: self.coordinate == Coordinate::LogMoneyness,
        };
        if center.log && self.low == 0. {
            center.origin = 1.;
        }
        let mut mass = 0.;
        let mut sum = 0.;
        for p in self.pieces(self.low, self.high) {
            let weight = p.checked_mass()?;
            if weight == 0. {
                continue;
            }
            mass += weight;
            sum += weight * p.centered(center, 1)[1];
        }
        center.displacement = sum / mass;
        let origin = if center.log {
            center.origin.ln()
        } else {
            center.origin
        };
        let mean = origin + center.displacement;
        if !(mean * self.scale()).is_finite() {
            bail!(UnfoldError::solver_failure("non-finite distribution mean"));
        }
        Ok((mean, center, mass))
    }

    /// Integrate about the mean to avoid subtracting nearly equal raw moments.
    pub fn moments(&self) -> Result<Moments> {
        let (mean, center, total) = self.first_pass()?;
        let mut sums = [0.; 5];
        for p in self.pieces(self.low, self.high) {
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
        let variance = sums[2] * scale * scale;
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

    /// Leftmost density maximum, or None for an unattained supremum.
    pub fn mode(&self) -> Result<Option<f64>> {
        self.checked_mass()?;
        let log = self.coordinate == Coordinate::LogMoneyness;
        let mut best = 0.;
        let mut mode = None;
        for p in self.pieces(self.low, self.high) {
            let Piece { a, b, shape } = p;
            if p.mass() == 0. {
                continue;
            }
            let mut consider = |x: f64, f: f64| {
                let height = if log { x * f } else { f };
                if height > best || (height == best && mode.is_none()) {
                    best = height;
                    mode = self.contains(x).then_some(x);
                }
            };
            match shape {
                Shape::Line(l, r) => {
                    consider(a, l);
                    if log && l > r {
                        let x = 0.5 * (a + (b - a) * l / (l - r));
                        if a < x && x < b {
                            consider(x, l * (b - x) / (b - a) + r * (x - a) / (b - a));
                        }
                    }
                    consider(b, r);
                }
                Shape::Power(k, w) => {
                    if !log && k < 1. && a == 0. {
                        return Ok(None);
                    }
                    let x = if log || k > 1. { b } else { a };
                    consider(x, w * k / b * (x / b).powf(k - 1.));
                }
                Shape::Exponential(k, w) => {
                    let x = if log { (1. / k).clamp(a, b) } else { a };
                    consider(x, w * k * (-k * (x - a)).exp());
                }
            }
        }
        Ok(mode
            .map(|x| self.output(x))
            .filter(|&value| self.density(value) > 0.))
    }
}

// Keep the displacement separate even when the rounded mean coincides
// with an endpoint of a one-ULP interval.
#[derive(Clone, Copy)]
struct Center {
    origin: f64,
    displacement: f64,
    log: bool,
}

impl Center {
    fn offset(self, x: f64) -> f64 {
        let delta = x - self.origin;
        let relative = if !self.log {
            delta
        } else if delta.abs() < 0.5 * self.origin {
            (delta / self.origin).ln_1p()
        } else {
            x.ln() - self.origin.ln()
        };
        relative - self.displacement
    }
}

impl Piece {
    // Work in ratios until the final price scaling. For each piece, expand
    // about its nearby endpoint, so all powers are of local distances.
    fn centered(self, center: Center, order: usize) -> [f64; 5] {
        let Piece { a, b, shape } = self;
        let log = center.log;
        let mut raw = [0.; 5];
        raw[0] = 1.;
        let (offset, scale) = match shape {
            Shape::Line(l, r) if !log => {
                for (n, value) in raw.iter_mut().enumerate().take(order + 1).skip(1) {
                    let j = n as f64;
                    *value = 2. * (l / (j + 1.) + r) / ((j + 2.) * (l + r));
                }
                (center.offset(a), b - a)
            }
            Shape::Line(l, r) => {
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
                (center.offset(a), h)
            }
            Shape::Power(k, _) if !log => {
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
                (center.offset(b), -b)
            }
            Shape::Exponential(k, _) if log => {
                return log_wing(a, k, k * (b - a), center.offset(a), order);
            }
            Shape::Power(k, _) | Shape::Exponential(k, _) => {
                let (limit, offset, scale) = if log {
                    (-k * self.log_ratio(), center.offset(b), -1. / k)
                } else {
                    (k * (b - a), center.offset(a), 1. / k)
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
fn log_wing(a: f64, k: f64, limit: f64, offset: f64, order: usize) -> [f64; 5] {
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
                let x = offset + (t / (a * k)).ln_1p();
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
