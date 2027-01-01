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

//! Shared projection and quadrature for terminal distribution segments.

use exn::bail;
use ricemath_quad::Options;
use ricemath_quad::Pair;
use ricemath_quad::Workspace;
use ricemath_quad::qag;

use crate::query::expiry::Ratio;
use crate::query::expiry::distribution::Domain;
use crate::query::expiry::distribution::Segment;
use crate::query::expiry::distribution::Shape;
use crate::support::error::Result;
use crate::support::error::UnfoldError;

#[derive(Clone, Copy)]
pub(super) enum Axis {
    Linear,
    Log,
}

// Keep the displacement separate even when the rounded mean coincides
// with an endpoint of a one-ULP interval.
#[derive(Clone, Copy)]
pub(super) struct Center {
    pub(super) origin: Ratio,
    pub(super) displacement: f64,
    pub(super) axis: Axis,
    pub(super) unit: f64,
}

impl Center {
    pub(super) fn log(origin: Ratio) -> Self {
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

impl Segment<'_> {
    // Integrate local distances so even a one-ULP interval has interior points.
    pub(super) fn centered(self, center: Center, f: impl Fn(f64) -> f64) -> Result<f64> {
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
            Shape::Power(k, _, log_b, width) => {
                // The width starts at the original log bound. The center
                // starts at its rounded ratio, which can differ.
                let offset = if center.origin == self.piece.a && a.is_normal() && a >= 0.5 * b {
                    let log_delta = -self.piece.a.log_relative_to(self.piece.b, log_b);
                    let delta = match center.axis {
                        Axis::Log => log_delta,
                        Axis::Linear => a * log_delta.exp_m1(),
                    };
                    delta - center.displacement
                } else {
                    center.offset_from_log(self.piece.b, log_b)
                };
                let limit = k * width;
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
// f(t) must grow sub-exponentially so zero weight safely handles underflow as t → ∞.
pub(super) fn exponential(limit: f64, scale: f64, f: impl Fn(f64) -> f64) -> Result<f64> {
    let end = if limit.is_infinite() {
        1.
    } else {
        limit / (1. + limit)
    };
    let mass = -(-limit).exp_m1();
    let density = |v: f64| {
        let t = v / (1. - v);
        let weight = (-t).exp();
        if weight == 0. {
            return 0.;
        }
        f(t) * weight * (1. + t).powi(2)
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
pub(super) fn integrate(f: impl Fn(f64) -> f64) -> Result<f64> {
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
    use super::*;

    #[test]
    fn signed_integral_can_cancel_with_zero_left_density() {
        let value = integrate(|x| x * (x - 2. / 3.)).unwrap();
        approx::assert_abs_diff_eq!(value, 0., epsilon = 1e-15);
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
