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
/// differentiate the ordinary option value under `basis`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct BlackGreeks {
    pub basis: DeltaBasis,
    pub iv: f64,
    pub delta: f64,
    pub gamma: f64,
    /// Price sensitivity per unit of decimal volatility.
    pub vega: f64,
    pub theta: f64,
    /// Volatility derivative of delta.
    pub vanna: f64,
    /// Volatility derivative of vega.
    pub volga: f64,
    /// Delta less premium divided by the differentiated underlying.
    pub premium_adjusted_delta: f64,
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
    let adjusted = g.premium_adjusted_delta;
    let values = [
        g.iv, g.delta, g.gamma, g.vega, g.theta, g.vanna, g.volga, adjusted,
    ];
    if !values.into_iter().all(f64::is_finite) {
        bail!(UnfoldError::solver_failure("non-finite Black Greek"));
    }
    Ok(g)
}

/// First and second strike derivatives of [`european_price`](super::Expiry::european_price)
/// in native contract premium units (`delta`: premium per strike, `gamma`: premium per
/// strike squared — quote currency for linear contracts, underlying coin units for
/// inverse contracts). Independent of [`DeltaBasis`].
///
/// Uses the same numerical tolerance resolution as the terminal distribution.
/// Away from tolerance clipping or join residuals, it matches finite differences
/// of `european_price`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct DualGreeks {
    pub delta: f64,
    pub gamma: f64,
}

pub(super) fn dual(
    source: Source<'_>,
    kind: OptionKind,
    strike: f64,
    prepaid: Option<f64>,
) -> Result<DualGreeks> {
    let forward = source.forward();
    let x = Ratio::from_positive_strike(strike, forward)?;
    let scale = StrikeScale {
        kind,
        forward,
        premium: source.premium_scale(prepaid),
        weight: 1.,
    };
    let g = match source {
        Source::Mixture(mix) => {
            let mut sum = DualGreeks {
                delta: 0.,
                gamma: 0.,
            };
            for (weight, e) in mix.components().filter(|(w, _)| *w != 0.) {
                let g = StrikeScale { weight, ..scale }.fitted(e, x)?;
                sum.delta += g.delta;
                sum.gamma += g.gamma;
            }
            sum
        }
        Source::Contracted(c) => c.scaled_dual(x, scale)?,
    };
    if !g.delta.is_finite() || !g.gamma.is_finite() {
        bail!(UnfoldError::solver_failure("non-finite dual Greek"));
    }
    Ok(g)
}

// Keep the mixture weight separate: even weight * premium can underflow.
#[derive(Clone, Copy)]
pub(super) struct StrikeScale {
    pub(super) kind: OptionKind,
    pub(super) premium: f64,
    forward: f64,
    weight: f64,
}

impl StrikeScale {
    fn wing(self, side: OptionKind, magnitude: f64, gamma: f64) -> DualGreeks {
        let unit = scaled_product(&[self.weight, self.premium], &[self.forward]);
        let delta = match (side, self.kind) {
            (Put, Put) => magnitude,
            (Put, Call) => magnitude - unit,
            (Call, Call) => -magnitude,
            (Call, Put) => unit - magnitude,
        };
        DualGreeks { delta, gamma }
    }

    pub(super) fn log_wing(self, side: OptionKind, slope: f64, density: f64) -> DualGreeks {
        let f = self.forward.ln();
        let log_unit = self.weight.ln() + (self.premium.ln() - f);
        let gamma = (density + log_unit - f).exp();
        self.wing(side, (slope + log_unit).exp(), gamma)
    }

    fn fitted(self, e: Expiry<'_>, ratio: Ratio) -> Result<DualGreeks> {
        let x = ratio.0;
        let curve = e.surface.curve(e.index);
        let grid = curve.breaks();
        let left = grid[0];
        let right = grid[grid.len() - 1];
        let (alpha, lambda) = curve.tails();
        let (w, p, f) = (self.weight, self.premium, self.forward);
        if x < left {
            let put = e.surface.resolve_zero(curve.put);
            check_resolved(put)?;
            if put == 0. {
                return Ok(self.wing(Put, 0., 0.));
            }
            // Keep the distance accurate both near the join and for subnormal x / left.
            let distance = if x > left * 0.5 {
                ((x - left) / left).ln_1p()
            } else {
                x.ln() - left.ln()
            };
            let base = put.ln() + alpha.ln() - left.ln();
            let slope = base + (alpha - 1.) * distance;
            let density = base + (alpha - 1.).ln() - left.ln() + (alpha - 2.) * distance;
            return Ok(self.log_wing(Put, slope, density));
        }
        if x > right {
            let call = e.surface.resolve_zero(curve.right);
            check_resolved(call)?;
            if call == 0. {
                return Ok(self.wing(Call, 0., 0.));
            }
            let decay = lambda * (x - right);
            let c = call * (-decay).exp();
            if c.is_normal() && lambda.is_finite() {
                let magnitude = scaled_product(&[w, p, lambda, c], &[f]);
                let gamma = scaled_product(&[w, p, lambda, lambda, c], &[f, f]);
                return Ok(self.wing(Call, magnitude, gamma));
            }
            let log_c = call.ln() - decay;
            return Ok(self.log_wing(Call, log_c + lambda.ln(), log_c + 2. * lambda.ln()));
        }

        // Both joins belong to the spline. Its slope is independent of total mass.
        let density = e.density_at(ratio);
        check_resolved(density)?;
        let slope = match self.kind {
            Call => curve.slope(x),
            Put => curve.slope(x) + 1.,
        };
        Ok(DualGreeks {
            delta: scaled_product(&[w, p, slope], &[f]),
            gamma: scaled_product(&[w, p, density], &[f, f]),
        })
    }
}

pub(super) fn check_resolved(value: f64) -> Result<()> {
    if !value.is_finite() || value < 0. {
        bail!(UnfoldError::solver_failure(
            "invalid density or wing premium"
        ));
    }
    Ok(())
}
