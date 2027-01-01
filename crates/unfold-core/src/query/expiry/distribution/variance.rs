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

//! Continuous-strike replication by integration against terminal probability.

use std::ops::Bound;
use std::ops::RangeBounds;

use exn::bail;

use crate::query::expiry::Expiry;
use crate::query::expiry::InterpolatedExpiry;
use crate::query::expiry::Mixture;
use crate::query::expiry::Ratio;
use crate::query::expiry::Source;
use crate::query::expiry::distribution::Domain;
use crate::query::expiry::distribution::Segment;
use crate::query::expiry::distribution::Shape;
use crate::query::expiry::distribution::integration::Center;
use crate::query::expiry::distribution::integration::exponential;
use crate::query::expiry::distribution::integration::integrate;
use crate::support::error::Result;
use crate::support::error::UnfoldError;

/// Annualized model-free implied variance (continuous-strike log-contract
/// variance) computed from the European-equivalent terminal distribution,
/// with an optional decomposition relative to [`Expiry::quoted_strike_range`].
///
/// The resolved [`Distribution`](crate::Distribution) determines the result,
/// including its density tolerance and probability normalization. On a consistent
/// arbitrage-free surface this equals `(2/T) ∫ Q(K)/(D K²) dK`, where Q is the
/// European-equivalent OTM price in quote currency and D is the discount factor.
/// On restored snapshots with join residuals, integrating [`Expiry::european_price`]
/// directly can give a slightly different value.
///
/// This measure applies to European and American spot and futures contracts,
/// including futures-style margin. No exercise tree is built. Inverse contracts
/// use the quote-currency forward measure, as in [`Expiry::iv`] and the distribution.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct ModelFreeVariance {
    /// Full-distribution annualized variance (decimal squared, e.g. `0.04` for 20% vol).
    pub variance: f64,
    /// Variance contributions inside and outside the quoted strike span, when available.
    pub breakdown: Option<VarianceBreakdown>,
}

/// Decomposition of [`ModelFreeVariance::variance`] relative to the quoted
/// strike span (`variance == left_tail + quoted + right_tail`). The tail
/// boundaries are the outer quoted strikes, independent of the spline joins.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct VarianceBreakdown {
    /// Annualized variance contributed by strikes inside the quoted strike span.
    pub quoted: f64,
    /// Annualized variance contributed by strikes below the lowest quoted strike.
    pub left_tail: f64,
    /// Annualized variance contributed by strikes above the highest quoted strike.
    pub right_tail: f64,
}

impl ModelFreeVariance {
    /// Annualized decimal volatility (e.g. `0.20` for 20%), in [`Expiry::iv`] units.
    pub fn vol(&self) -> f64 {
        self.variance.sqrt()
    }

    /// Square root of the quoted-span variance contribution. This quantity
    /// does not condition volatility on finishing inside the quoted span.
    pub fn quoted_vol(&self) -> Option<f64> {
        self.breakdown.map(|b| b.quoted.sqrt())
    }

    /// Fraction of variance outside the quoted span, undefined without a
    /// breakdown or when full variance is zero or nonfinite.
    pub fn tail_share(&self) -> Option<f64> {
        let b = self.breakdown?;
        if self.variance == 0. || !self.variance.is_finite() {
            return None;
        }
        Some((b.left_tail + b.right_tail) / self.variance)
    }
}

impl Expiry<'_> {
    /// Annualized [model-free implied variance](ModelFreeVariance) from the
    /// European-equivalent terminal distribution (VIX-style continuous strikes).
    ///
    /// As for [`Distribution::quoted_mass`](crate::Distribution::quoted_mass), a
    /// breakdown is available for fitted expiries with a [quoted span](Self::quoted_strike_range).
    /// A single strike contributes zero quoted variance and gives a tail share
    /// of one for positive full variance. If restored metadata cannot represent
    /// the span as positive forward ratios, only full variance is returned.
    pub fn model_free_variance(&self) -> Result<ModelFreeVariance> {
        self.distribution().source.variance(self.maturity())
    }

    /// Annualized [model-free implied variance](ModelFreeVariance) contributed by
    /// OTM strikes in `range`. Specify strikes in price units. Unbounded
    /// endpoints extend to zero and infinity. Inclusion flags have no effect and equal bounds give
    /// zero.
    ///
    /// Returns [`InvalidInput`](crate::ErrorKind::InvalidInput) for reversed,
    /// negative or nonfinite explicit bounds, or if normalization loses a
    /// positive endpoint or collapses distinct strikes to the same ratio.
    pub fn model_free_variance_in(&self, range: impl RangeBounds<f64>) -> Result<f64> {
        self.distribution()
            .source
            .variance_in(range, self.maturity())
    }
}

impl InterpolatedExpiry<'_> {
    /// Annualized [model-free implied variance](ModelFreeVariance) from the
    /// European-equivalent terminal distribution. An exact listed maturity
    /// retains the [fitted breakdown](Expiry::model_free_variance) when available.
    /// Blended and contracted expiries have no quoted span.
    ///
    /// For constant maturity, [`Surface::interpolate_expiry`](crate::Surface::interpolate_expiry)
    /// uses the surface's ATM variance clock rather than Cboe's calendar-time
    /// linear interpolation.
    ///
    /// ```
    /// # fn example(surface: &unfold_core::Surface) -> unfold_core::Result<()> {
    /// let vol = surface
    ///     .interpolate_expiry(30.0 / 365.0)?
    ///     .model_free_variance()?
    ///     .vol();
    /// # Ok(())
    /// # }
    /// ```
    pub fn model_free_variance(&self) -> Result<ModelFreeVariance> {
        self.source.variance(self.maturity())
    }

    /// Annualized [model-free implied variance](ModelFreeVariance) restricted to
    /// strikes in `range`. Uses the interpolated forward and the same strike
    /// units and validation as [`Expiry::model_free_variance_in`].
    pub fn model_free_variance_in(&self, range: impl RangeBounds<f64>) -> Result<f64> {
        self.source.variance_in(range, self.maturity())
    }
}

impl Source<'_> {
    fn quoted_ratios(self) -> Option<(Ratio, Ratio)> {
        let Self::Mixture(Mixture::Fitted(e)) = self else {
            return None;
        };
        let (lo, hi) = e.quoted_strike_range()?;
        let a = Ratio::from_positive_strike(lo, e.forward()).ok()?;
        let b = Ratio::from_positive_strike(hi, e.forward()).ok()?;
        (lo == hi || a < b).then_some((a, b))
    }

    fn variance(self, maturity: f64) -> Result<ModelFreeVariance> {
        let value = |a, b| annualize(self.strip(a, b)?, maturity);
        if let Some((a, b)) = self.quoted_ratios() {
            let left_tail = value(Ratio::ZERO, a)?;
            let quoted = if a == b { 0. } else { value(a, b)? };
            let right_tail = value(b, Ratio::INFINITY)?;
            let variance = left_tail + quoted + right_tail;
            if !variance.is_finite() {
                bail!(UnfoldError::solver_failure(
                    "non-finite model-free variance"
                ));
            }
            Ok(ModelFreeVariance {
                variance,
                breakdown: Some(VarianceBreakdown {
                    quoted,
                    left_tail,
                    right_tail,
                }),
            })
        } else {
            Ok(ModelFreeVariance {
                variance: value(Ratio::ZERO, Ratio::INFINITY)?,
                breakdown: None,
            })
        }
    }

    fn variance_in(self, range: impl RangeBounds<f64>, maturity: f64) -> Result<f64> {
        let bound = |end: Bound<&f64>, default: Ratio| -> Result<_> {
            match end {
                Bound::Unbounded => Ok((default.0, default)),
                Bound::Included(&k) | Bound::Excluded(&k) => {
                    Ok((k, Ratio::from_strike(k, self.forward())?))
                }
            }
        };
        let (lo, a) = bound(range.start_bound(), Ratio::ZERO)?;
        let (hi, b) = bound(range.end_bound(), Ratio::INFINITY)?;
        if lo == hi {
            return Ok(0.);
        }
        if a >= b {
            bail!(UnfoldError::invalid_input(
                "strike ratios must be increasing"
            ));
        }
        annualize(self.strip(a, b)?, maturity)
    }

    fn strip(self, a: Ratio, b: Ratio) -> Result<f64> {
        match self {
            Self::Contracted(c) => {
                c.expiry.checked_right_premium()?;
                let integral = payoff_integral(a.0, b.0, |low, high, payoff| {
                    c.segments(low, high).map(|s| s.integral(payoff)).sum()
                })?;
                normalize(integral, c.total)
            }
            // CDF mixtures weight probabilities, so normalize before blending.
            Self::Mixture(mix) => mix
                .distribution_components()
                .map(|(w, e)| {
                    let mass = e.checked_total_mass()?;
                    Ok(w * normalize(e.fitted_strip(a.0, b.0)?, mass)?)
                })
                .sum(),
        }
    }
}

fn normalize(integral: f64, mass: f64) -> Result<f64> {
    if !mass.is_finite() || mass <= 0. {
        bail!(UnfoldError::solver_failure("invalid distribution mass"));
    }
    Ok(integral / mass)
}

fn annualize(integral: f64, maturity: f64) -> Result<f64> {
    let variance = if maturity >= 2. * f64::MIN_POSITIVE {
        integral / (0.5 * maturity)
    } else {
        2. * (integral / maturity)
    };
    if !variance.is_finite() || variance < 0. {
        bail!(UnfoldError::solver_failure(
            "non-finite model-free variance"
        ));
    }
    Ok(variance)
}

impl Expiry<'_> {
    pub(super) fn checked_right_premium(self) -> Result<f64> {
        let curve = self.surface.curve(self.index);
        let premium = self.surface.resolve_zero(curve.right);
        if premium < 0. || (premium > 0. && curve.tails().1 * premium == 0.) {
            bail!(UnfoldError::solver_failure(
                "unrepresentable right-tail mass"
            ));
        }
        Ok(premium)
    }

    fn fitted_strip(self, a: f64, b: f64) -> Result<f64> {
        let premium = self.checked_right_premium()?;
        let curve = self.surface.curve(self.index);
        let rate = curve.tails().1;
        let join = curve.join_bounds().1;
        // Split the call strikes at the join. Below it the entire exponential
        // wing sees a tangent payoff. Above it only the wing can contribute.
        let mut sum = 0.;
        if a < join {
            let edge = b.min(join);
            sum = payoff_integral(a, edge, |low, high, payoff| {
                self.pieces(low, Ratio(high.0.min(join)))
                    .map(|piece| Segment::displayed(piece).integral(payoff))
                    .sum()
            })?;
            if edge > 1. {
                let pivot = a.max(1.);
                let w = rate * premium;
                // E[(X - join) 1{X > join}] = w / rate. Use the premium
                // directly, even if 1 / rate would overflow.
                sum += w * bregman_log_linear(edge, pivot)
                    + ((w * (join - edge) + premium) / pivot) * ((edge - pivot) / edge);
            }
        }
        if b > join && premium > 0. {
            let low = a.max(join);
            let call = premium * (-rate * (low - join)).exp();
            sum += right_strip(low, b, rate, call)?;
        }
        Ok(sum)
    }
}

fn right_strip(low: f64, high: f64, rate: f64, call: f64) -> Result<f64> {
    let scale = rate * low;
    if scale <= 1. {
        // u = 1 - low / x removes x^-2 even for very slow decay.
        let end = if high.is_infinite() {
            1.
        } else {
            (high - low) / high
        };
        return Ok(call / low
            * end
            * integrate(|v| {
                let u = end * v;
                (-scale * u / (1. - u)).exp()
            })?);
    }
    // t = rate * (x - low). Keep x / low dimensionless to avoid squaring x.
    let limit = rate * (high - low);
    let mass = -(-limit).exp_m1();
    Ok(call / low / scale * mass * exponential(limit, 1., |t| (1. + t / scale).recip().powi(2))?)
}

// At terminal ratio X the OTM payoff integrated over strikes is B(X/pivot)
// inside the strip and its tangent beyond the outer edge. Clip each branch
// before quadrature so a narrow region of support cannot fall between nodes.
#[derive(Clone, Copy)]
enum Payoff {
    Log { pivot: f64 },
    Tangent { edge: f64, pivot: f64 },
}

fn payoff_integral(
    a: f64,
    b: f64,
    panel: impl Fn(Ratio, Ratio, Payoff) -> Result<f64>,
) -> Result<f64> {
    let mut sum = 0.;
    if a < 1. {
        let pivot = b.min(1.);
        if a > 0. {
            sum += panel(Ratio::ZERO, Ratio(a), Payoff::Tangent { edge: a, pivot })?;
        }
        sum += panel(Ratio(a), Ratio(pivot), Payoff::Log { pivot })?;
    }
    if b > 1. {
        let pivot = a.max(1.);
        sum += panel(Ratio(pivot), Ratio(b), Payoff::Log { pivot })?;
        if b.is_finite() {
            sum += panel(
                Ratio(b),
                Ratio::INFINITY,
                Payoff::Tangent { edge: b, pivot },
            )?;
        }
    }
    Ok(sum)
}

impl Segment<'_> {
    fn integral(self, payoff: Payoff) -> Result<f64> {
        let mass = self.piece.mass();
        if mass == 0. {
            return Ok(0.);
        }
        if let Domain::Spline(_) = self.domain {
            // Transport log displacements through the contraction before
            // exponentiating. At short maturities exp(y) can round to one.
            let mean = match payoff {
                Payoff::Log { pivot } => {
                    self.centered(Center::log(Ratio(pivot)), bregman_log_exp)?
                }
                Payoff::Tangent { edge, pivot } => {
                    let relative = self.centered(Center::log(Ratio(edge)), f64::exp_m1)?;
                    bregman_log_linear(edge, pivot) + relative * ((edge - pivot) / pivot)
                }
            };
            return Ok(mass * mean);
        }

        let (a, b) = (self.piece.a.0, self.piece.b.0);
        let mean = match (self.piece.shape, payoff) {
            (Shape::Line(l, r), Payoff::Log { pivot }) => {
                let width = b - a;
                return Ok(width
                    * integrate(|u| {
                        let dx = u * width;
                        let d = ((a - pivot) + dx) / pivot;
                        let value = if d.abs() < 0.05 {
                            log_series(d)
                        } else {
                            bregman_log_linear(a + dx, pivot)
                        };
                        value * (l * (1. - u) + r * u)
                    })?);
            }
            (Shape::Line(l, r), Payoff::Tangent { edge, pivot }) => {
                let offset = (b - a) * ((l + 2. * r) / (3. * (l + r)));
                tangent(edge, pivot, (a - edge) + offset)
            }
            (Shape::Power(k, _, log_b, width), Payoff::Log { pivot }) => {
                let log_end = log_b - pivot.ln();
                if a == 0. {
                    // Split at the conditional mean. The Jensen gap is
                    // 1/k - ln(1 + 1/k), independent of the upper endpoint.
                    let d = 1. / k;
                    let gap = if d < 0.05 {
                        log_series(d)
                    } else {
                        d - d.ln_1p()
                    };
                    bregman_log_exp(log_end - d.ln_1p()) + gap
                } else {
                    let limit = k * width;
                    exponential(limit, k.min(1.), |t| bregman_log_exp(log_end - t / k))?
                }
            }
            (Shape::Power(k, _, log_b, width), Payoff::Tangent { edge, pivot }) => {
                if a == 0. {
                    let log_rel = log_b - edge.ln();
                    let distance = -log_rel.exp_m1() + log_rel.exp() / (k + 1.);
                    bregman_log_linear(edge, pivot) + distance * ((pivot - edge) / pivot)
                } else {
                    // Here a = edge. In E[X/a - 1], cancel the linear terms
                    // of k expm1(-log) + expm1(k log) before rounding.
                    let log = -width;
                    let excess = k * bregman_log_exp(-log) + bregman_log_exp(k * log);
                    let relative = excess / ((k + 1.) * -(k * log).exp_m1());
                    tangent(edge, pivot, edge * relative)
                }
            }
            (Shape::Exponential(..), _) => unreachable!("displayed exponential integrated at join"),
        };
        Ok(mass * mean)
    }
}

fn tangent(edge: f64, pivot: f64, offset: f64) -> f64 {
    let lo = edge.min(pivot);
    let hi = edge.max(pivot);
    bregman_log_linear(edge, pivot) + (offset / lo) * ((edge - pivot) / hi)
}

fn bregman_log_linear(x: f64, pivot: f64) -> f64 {
    let d = (x - pivot) / pivot;
    if d.abs() < 0.05 {
        log_series(d)
    } else {
        d - (x / pivot).ln()
    }
}

// d - ln(1 + d), with the displacement supplied before rounding 1 + d.
fn log_series(d: f64) -> f64 {
    let mut sum = 1. / 12.;
    for n in (2..12).rev() {
        sum = 1. / f64::from(n) - d * sum;
    }
    d * d * sum
}

fn bregman_log_exp(y: f64) -> f64 {
    if y.abs() < 0.05 {
        let mut sum = 1.;
        for n in (3..=10).rev() {
            sum = 1. + y * sum / f64::from(n);
        }
        0.5 * y * y * sum
    } else {
        y.exp_m1() - y
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;

    use super::*;

    #[test]
    fn log_payoffs_retain_quadratic_scale_across_the_series_boundary() {
        // Independently evaluated with 75 decimal digits, including rounding
        // x = 1 + d to binary64 before computing x - 1 - ln x.
        for (d, exp, linear) in [
            (-0.5, 0.10653065971263342, 0.19314718055994531),
            (-0.051, 0.0012786705324269346, 0.0013464803722091894),
            (-0.05, 0.0012294245007140093, 0.0012932943875505357),
            (-0.049, 0.0011811296985048535, 0.0012412164367467486),
            (-1e-6, 4.999998333333749e-13, 5.000003333623391e-13),
            (-1e-12, 4.999999999998333e-25, 4.99977878524897e-25),
            (1e-12, 5.000000000001666e-25, 5.000889045336643e-25),
            (1e-6, 5.000001666667083e-13, 4.999996665846501e-13),
            (0.049, 0.0012203507400281486, 0.0011626705858398738),
            (0.05, 0.0012710963760240398, 0.001209835830567999),
            (0.051, 0.0013228932832039127, 0.0012579081051859232),
            (10., 22015.465794806718, 7.602104727201629),
        ] {
            assert_relative_eq!(bregman_log_exp(d), exp, epsilon = 0., max_relative = 1e-14);
            assert_relative_eq!(
                bregman_log_linear(1. + d, 1.),
                linear,
                epsilon = 0.,
                max_relative = 1e-14
            );
        }
        assert_eq!(bregman_log_exp(-1000.), 999.);
        assert_eq!(bregman_log_exp(0.), 0.);
        assert_eq!(bregman_log_linear(5., 5.), 0.);
    }

    #[test]
    fn annualization_avoids_overflow_and_subnormal_denominator_loss() -> Result<()> {
        assert_eq!(annualize(f64::MAX, f64::MAX)?, 2.);
        let tiny = f64::from_bits(1);
        assert_eq!(annualize(tiny, tiny)?, 2.);
        assert!(annualize(1., tiny).is_err());
        Ok(())
    }

    #[test]
    fn tail_share_retains_small_tails_and_rejects_undefined_ratios() {
        let mut value = ModelFreeVariance {
            variance: 1.,
            breakdown: Some(VarianceBreakdown {
                quoted: 1.,
                left_tail: 1e-20,
                right_tail: 1e-20,
            }),
        };
        assert_eq!(value.tail_share(), Some(2e-20));
        for variance in [0., f64::INFINITY, f64::NAN] {
            value.variance = variance;
            assert_eq!(value.tail_share(), None);
        }
    }
}
