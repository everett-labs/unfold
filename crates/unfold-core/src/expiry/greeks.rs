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

//! European-equivalent sensitivities of listed and interpolated expiries.

use exn::bail;

use super::DeltaBasis;
use super::Expiry;
use super::Mixture;
use super::Ratio;
use super::Source;
use crate::OptionKind;
use crate::OptionKind::Call;
use crate::OptionKind::Put;
use crate::Result;
use crate::Surface;
use crate::UnfoldError;
use crate::black::GreekScale;
use crate::black::scaled_product;
use crate::validation::positive;

/// Analytic European-equivalent Black/BSM Greeks evaluated at the strict `iv(strike)`.
///
/// Volatility is decimal (`1.0` = 100% vol), time is in years and
/// `theta = -∂V/∂T` at fixed volatility, strike and basis-specific parameters.
/// Forward bases hold the forward fixed. Discounted forward also holds the zero
/// rate fixed. Spot holds spot, zero rate and total implied yield fixed.
/// For inverse contracts, values differentiate the quote-currency equivalent
/// `U = F * V_coin`. All higher-order Greeks (`gamma`, `vanna`, `volga`)
/// differentiate the ordinary option value under `basis`, not `premium_adjusted_delta`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct BlackGreeks {
    pub basis: DeltaBasis,
    pub iv: f64,
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    pub theta: f64,
    pub vanna: f64,
    pub volga: f64,
    /// Delta less premium divided by the differentiated underlying.
    pub premium_adjusted_delta: f64,
}

/// IV-independent sticky-moneyness sensitivities derived directly from the
/// fitted European-equivalent price curve `c(K / F)`, subject to the library's
/// existing density and wing-premium resolution tolerances.
/// Inverse contracts use the quote-currency equivalent `F * V_coin`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct SurfaceGreeks {
    pub basis: DeltaBasis,
    pub sticky_moneyness_delta: f64,
    pub sticky_moneyness_gamma: f64,
}

/// First and second strike derivatives of `european_price(kind, strike)` in
/// native contract premium units (`delta` per strike, `gamma` per strike squared).
/// Linear premiums are in quote currency and inverse premiums in underlying
/// coins. Subject to the existing density and wing-premium resolution
/// tolerances and independent of [`DeltaBasis`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct DualGreeks {
    pub delta: f64,
    pub gamma: f64,
}

pub(super) fn scale(
    basis: DeltaBasis,
    surface: &Surface,
    forward: f64,
    discount: Option<f64>,
    prepaid: Option<f64>,
    rate: Option<f64>,
    yield_rate: Option<f64>,
) -> Result<GreekScale> {
    let multiplier = basis.multiplier(surface, discount, prepaid)?;
    let required = |name, value: Option<f64>| {
        value.filter(|v| v.is_finite()).ok_or_else(|| {
            UnfoldError::invalid_input(format!("missing or non-finite {name} for {basis:?}"))
        })
    };
    let (discount, rate) = match basis {
        DeltaBasis::Forward => (1., 0.),
        DeltaBasis::DiscountedForward if surface.spec().is_futures_style_margin() => (1., 0.),
        DeltaBasis::DiscountedForward | DeltaBasis::Spot => (
            required("discount", discount)?,
            required("zero rate", rate)?,
        ),
    };
    positive("discount factor", discount)?;
    let (underlying, yield_rate) = match basis {
        DeltaBasis::Spot => {
            let spot = required("spot", surface.carry().spot())?;
            positive("spot", spot)?;
            (spot, Some(required("implied yield", yield_rate)?))
        }
        DeltaBasis::Forward | DeltaBasis::DiscountedForward => (forward, None),
    };
    Ok(GreekScale {
        basis,
        multiplier,
        underlying,
        discount,
        rate,
        yield_rate,
    })
}

fn finite(values: &[f64]) -> Result<()> {
    if !values.iter().all(|x| x.is_finite()) {
        bail!(UnfoldError::solver_failure(
            "non-finite European-equivalent Greek"
        ));
    }
    Ok(())
}

pub(super) fn black(
    scale: GreekScale,
    kind: OptionKind,
    strike: f64,
    forward: f64,
    maturity: f64,
    iv: f64,
) -> Result<BlackGreeks> {
    // The strict IV query has already validated both strike and K/F.
    let g = scale.black(kind, forward, strike / forward, maturity, iv);
    finite(&[
        g.iv,
        g.delta,
        g.gamma,
        g.vega,
        g.theta,
        g.vanna,
        g.volga,
        g.premium_adjusted_delta,
    ])?;
    Ok(g)
}

pub(super) fn surface(
    source: Source<'_>,
    kind: OptionKind,
    strike: f64,
    scale: GreekScale,
) -> Result<SurfaceGreeks> {
    let x = Ratio::from_positive_strike(strike, source.forward())?;
    let (delta, weighted_density) = Derivative::Sticky.evaluate(source, kind, x)?;
    let delta = scale.multiplier * delta;
    // On spot, D (F/S)² / F = (A/S) / S. Never square the Jacobian.
    let gamma = scaled_product(&[scale.multiplier, weighted_density], &[scale.underlying]);
    finite(&[delta, gamma])?;
    Ok(SurfaceGreeks {
        basis: scale.basis,
        sticky_moneyness_delta: delta,
        sticky_moneyness_gamma: gamma,
    })
}

pub(super) fn dual(
    source: Source<'_>,
    kind: OptionKind,
    strike: f64,
    prepaid: Option<f64>,
) -> Result<DualGreeks> {
    let forward = source.forward();
    let x = Ratio::from_positive_strike(strike, forward)?;
    let (slope, density) = Derivative::Strike.evaluate(source, kind, x)?;
    let premium = match source {
        Source::Mixture(Mixture::Fitted(e)) => e.surface.carry().premium_scale(e.index),
        Source::Mixture(Mixture::Blended { lo: e, .. })
        | Source::Contracted(super::Contraction { expiry: e, .. }) => {
            if e.surface.spec().is_inverse() {
                1.
            } else {
                prepaid.unwrap_or(forward)
            }
        }
    };
    // Keep both quotients separate to avoid squaring the forward. A
    // subnormal quotient may lose bits needed after the final scaling.
    let unit = premium / forward;
    let curvature = density / forward;
    let delta = if unit.is_normal() {
        unit * slope
    } else {
        scaled_product(&[premium, slope], &[forward])
    };
    let gamma = if unit.is_normal() && curvature.is_normal() {
        unit * curvature
    } else {
        scaled_product(&[premium, density], &[forward, forward])
    };
    finite(&[delta, gamma])?;
    Ok(DualGreeks { delta, gamma })
}

// Compute only the requested pair. The density itself and its x²-weighted
// counterpart can have very different representable ranges in a wing.
#[derive(Clone, Copy)]
enum Derivative {
    Sticky,
    Strike,
}

impl Derivative {
    fn evaluate(self, source: Source<'_>, kind: OptionKind, x: Ratio) -> Result<(f64, f64)> {
        match source {
            Source::Mixture(mix) => {
                let mut delta = 0.;
                let mut gamma = 0.;
                for (weight, expiry) in mix.components().filter(|(w, _)| *w != 0.) {
                    let (first, second) = self.fitted(expiry, kind, x)?;
                    check_density(second)?;
                    delta += weight * first;
                    gamma += weight * second;
                }
                Ok((delta, gamma))
            }
            Source::Contracted(c) => {
                let (delta, gamma) = match self {
                    Self::Strike => (c.strike_slope(x, kind), c.normalized_density(x)),
                    Self::Sticky => match c.power_sticky_greeks(x, kind) {
                        Some(pair) => pair,
                        None => {
                            let side = otm_side(x);
                            let delta =
                                sticky_delta(kind, x, c.time_value(x)?, c.strike_slope(x, side));
                            (delta, c.sticky_density(x))
                        }
                    },
                };
                check_density(gamma)?;
                Ok((delta, gamma))
            }
        }
    }

    fn fitted(self, e: Expiry<'_>, kind: OptionKind, ratio: Ratio) -> Result<(f64, f64)> {
        let x = ratio.0;
        let curve = e.surface.curve(e.index);
        let grid = curve.breaks();
        let left = grid[0];
        let right = grid[grid.len() - 1];
        let (alpha, lambda) = curve.tails();
        if x < left {
            let put = e.surface.resolve_zero(curve.put);
            check_premium(put)?;
            return Ok(self.power(kind, x, left, put, alpha));
        }
        if x > right {
            let call = e.surface.resolve_zero(curve.right);
            check_premium(call)?;
            return Ok(self.exponential(kind, x, right, call, lambda));
        }
        // Both joins belong to the spline. The fitted slope is independent
        // of the total mass used to normalize distribution probabilities.
        let density = e.density_at(ratio);
        check_density(density)?;
        let slope = |side| match side {
            Call => curve.slope(x),
            Put => curve.slope(x) + 1.,
        };
        Ok(match self {
            Self::Strike => (slope(kind), density),
            Self::Sticky => {
                let side = otm_side(ratio);
                let value = e.normalized_price(side, ratio);
                (
                    sticky_delta(kind, ratio, value, slope(side)),
                    x * (x * density),
                )
            }
        })
    }

    fn power(self, kind: OptionKind, x: f64, left: f64, put: f64, alpha: f64) -> (f64, f64) {
        let log_ratio = || x.ln() - left.ln();
        match self {
            Self::Sticky => {
                let p = put * (x / left).powf(alpha);
                let (delta, gamma) = if p.is_normal() || put == 0. {
                    let magnitude = (alpha - 1.) * p;
                    (-magnitude, alpha * magnitude)
                } else {
                    let log = put.ln() + (alpha - 1.).ln() + alpha * log_ratio();
                    (-log.exp(), (log + alpha.ln()).exp())
                };
                (if kind == Put { delta } else { 1. + delta }, gamma)
            }
            Self::Strike => {
                let ratio = x / left;
                let slope = if put == 0. {
                    0.
                } else if ratio.is_normal() {
                    scaled_product(&[put, alpha, ratio.powf(alpha - 1.)], &[left])
                } else {
                    // Dividing a subnormal strike by the join can lose most of its bits.
                    (put.ln() + alpha.ln() - left.ln() + (alpha - 1.) * log_ratio()).exp()
                };
                let density = if put == 0. {
                    0.
                } else {
                    let power = if alpha == 2. {
                        0.
                    } else {
                        (alpha - 2.) * log_ratio()
                    };
                    (put.ln() + alpha.ln() + (alpha - 1.).ln() - 2. * left.ln() + power).exp()
                };
                (if kind == Put { slope } else { slope - 1. }, density)
            }
        }
    }

    fn exponential(
        self,
        kind: OptionKind,
        x: f64,
        right: f64,
        call: f64,
        lambda: f64,
    ) -> (f64, f64) {
        let decay = lambda * (x - right);
        let c = call * (-decay).exp();
        // Group lambda*x before taking powers. If the exponential alone
        // underflows, its derivatives can still be representable.
        let factor = match self {
            Self::Sticky => lambda * x,
            Self::Strike => lambda,
        };
        let (first, second) = if call == 0. {
            (0., 0.)
        } else if c.is_normal() && factor.is_finite() {
            (factor * c, (factor * c) * factor)
        } else {
            let log_factor = if factor.is_finite() {
                factor.ln()
            } else {
                lambda.ln() + x.ln()
            };
            let log_c = call.ln() - decay;
            ((log_c + log_factor).exp(), (log_c + 2. * log_factor).exp())
        };
        let delta = match (self, kind) {
            (Self::Sticky, Call) => c + first,
            (Self::Sticky, Put) => c + first - 1.,
            (Self::Strike, Call) => -first,
            (Self::Strike, Put) => 1. - first,
        };
        (delta, second)
    }
}

fn otm_side(Ratio(x): Ratio) -> OptionKind {
    if x >= 1. { Call } else { Put }
}

fn sticky_delta(kind: OptionKind, x: Ratio, value: f64, slope: f64) -> f64 {
    let otm = value - x.0 * slope;
    match (otm_side(x), kind) {
        (Call, Put) => otm - 1.,
        (Put, Call) => otm + 1.,
        _ => otm,
    }
}

fn check_premium(value: f64) -> Result<()> {
    if !value.is_finite() || value < 0. {
        bail!(UnfoldError::solver_failure("invalid resolved wing premium"));
    }
    Ok(())
}

fn check_density(value: f64) -> Result<()> {
    if !value.is_finite() || value < 0. {
        bail!(UnfoldError::solver_failure("invalid resolved density"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;
    use crate::spline_qp::Curve;
    use crate::test_support::load_fixture;

    #[test]
    fn sticky_wings_keep_the_weighted_density_in_range() {
        let (delta, gamma) = Derivative::Sticky.exponential(Call, 1e300, 2., 5e-9, 1e-300);
        assert!((gamma / (5e-9 / std::f64::consts::E) - 1.).abs() < 1e-15);
        assert_eq!(delta, 2. * gamma);
        let (delta, gamma) = Derivative::Sticky.exponential(Call, f64::MAX, 2., 0.1, 4.);
        assert_eq!((delta, gamma), (0., 0.));
        let (_, gamma) = Derivative::Sticky.exponential(Call, 752., 2., 0.1, 1.);
        assert!(gamma > 0. && gamma.is_subnormal());
        let (_, gamma) = Derivative::Strike.power(Put, f64::from_bits(1), 0.5, 0.125, 2.);
        assert!((gamma - 1.).abs() < 1e-15);
    }

    fn fitted(density: f64, join: f64) -> Surface {
        let mut chain = load_fixture("ext_bimodal_event");
        chain.expiries.truncate(1);
        // Unit span with endpoint densities (density, 2).
        let curve = Curve::from_pieces(
            vec![0.5, 1.5],
            vec![[0.5, -1., density / 2., (2. - density) / 6.]],
            join,
            join,
            2.,
            4.,
        );
        Surface::from_test_curves(&chain, vec![curve], 1e-8)
    }

    #[test]
    fn resolved_endpoints_are_interpolated_before_scaling_by_spot() -> Result<()> {
        let s = fitted(-5e-7, 0.);
        let e = s.expiry(0).unwrap();
        let density = e.distribution().normalized().density(1.);
        assert!((density - 1.).abs() < 1e-15);
        let source = Source::Mixture(Mixture::Fitted(e));
        let scale = GreekScale {
            basis: DeltaBasis::Spot,
            underlying: 1e-160,
            multiplier: 0.5,
            discount: 0.5e-160 / e.forward(),
            rate: 1.,
            yield_rate: Some(0.),
        };
        assert!((e.forward() / scale.underlying).powi(2).is_infinite());
        let g = surface(source, Call, e.forward(), scale)?;
        assert!((g.sticky_moneyness_gamma / 5e159 - 1.).abs() < 1e-15);
        assert_eq!(e.dual_greeks(Put, 0.5 * e.forward())?.gamma, 0.);
        Ok(())
    }

    #[test]
    fn active_invalid_components_cannot_be_hidden_by_a_blend() -> Result<()> {
        let bad = fitted(-0.01, -1e-5);
        let good = fitted(1., 0.1);
        for x in [0.4, 0.5, 2.] {
            for weight in [0.9, 1.] {
                let source = Source::Mixture(Mixture::Blended {
                    lo: bad.expiry(0).unwrap(),
                    hi: good.expiry(0).unwrap(),
                    weight,
                    forward: 1.,
                });
                for derivative in [Derivative::Sticky, Derivative::Strike] {
                    let result = derivative.evaluate(source, Call, Ratio(x));
                    if weight == 1. {
                        result?;
                    } else {
                        assert_eq!(result.unwrap_err().kind(), ErrorKind::SolverFailure);
                    }
                }
            }
        }
        Ok(())
    }
}
