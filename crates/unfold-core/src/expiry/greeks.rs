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

use crate::black::GreekScale;
use crate::black::scaled_product;
use crate::chain::OptionKind;
use crate::chain::OptionKind::Call;
use crate::chain::OptionKind::Put;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::expiry::DeltaBasis;
use crate::expiry::Expiry;
use crate::expiry::Mixture;
use crate::expiry::Ratio;
use crate::expiry::Source;
use crate::spline_qp::Surface;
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

/// IV-independent Sticky-Moneyness sensitivities derived directly from the
/// fitted European-equivalent price curve `c(K / F)`.
///
/// For fitted and blended expiries, gamma measures price curvature using the
/// terminal distribution's density tolerance without normalizing by total mass.
/// Away from tolerance clipping or join residuals, it matches finite differences
/// under a sticky-moneyness shift of the fitted curve.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct SurfaceGreeks {
    pub basis: DeltaBasis,
    pub sticky_moneyness_delta: f64,
    pub sticky_moneyness_gamma: f64,
}

impl SurfaceGreeks {
    fn is_finite(self) -> bool {
        self.sticky_moneyness_delta.is_finite() && self.sticky_moneyness_gamma.is_finite()
    }
}

pub(super) fn surface(
    source: Source<'_>,
    kind: OptionKind,
    strike: f64,
    scale: GreekScale,
) -> Result<SurfaceGreeks> {
    let x = Ratio::from_positive_strike(strike, source.forward())?;
    let sticky = StickyScale {
        basis: scale.basis,
        kind,
        multiplier: scale.multiplier,
        underlying: scale.underlying,
        weight: 1.,
    };
    let g = match source {
        Source::Mixture(Mixture::Fitted(e)) => sticky.fitted(e, x)?,
        Source::Mixture(mix) => {
            // Sum with 52 extra binary places so two half-subnormals can
            // contribute one representable Greek. Use native units if this
            // power-of-two shift would overflow a large but finite result.
            let wide = sticky.blend(mix, x, f64::EPSILON)?;
            if wide.is_finite() {
                wide
            } else {
                sticky.blend(mix, x, 1.)?
            }
        }
        Source::Contracted(c) => c.scaled_sticky(x, sticky)?,
    };
    if !g.is_finite() {
        bail!(UnfoldError::solver_failure("non-finite surface Greek"));
    }
    Ok(g)
}

// Gamma scales by m / underlying even for spot. Keeping the factors separate
// avoids squaring F / spot or rounding a tiny mixture weight prematurely.
#[derive(Clone, Copy)]
pub(super) struct StickyScale {
    pub(super) basis: DeltaBasis,
    pub(super) kind: OptionKind,
    pub(super) multiplier: f64,
    pub(super) underlying: f64,
    weight: f64,
}

impl StickyScale {
    fn blend(self, mix: Mixture<'_>, x: Ratio, unit: f64) -> Result<SurfaceGreeks> {
        let mut sum = SurfaceGreeks {
            basis: self.basis,
            sticky_moneyness_delta: 0.,
            sticky_moneyness_gamma: 0.,
        };
        for (weight, e) in mix.components().filter(|(w, _)| *w != 0.) {
            let g = Self {
                weight: weight / unit,
                ..self
            }
            .fitted(e, x)?;
            sum.sticky_moneyness_delta += g.sticky_moneyness_delta;
            sum.sticky_moneyness_gamma += g.sticky_moneyness_gamma;
        }
        sum.sticky_moneyness_delta *= unit;
        sum.sticky_moneyness_gamma *= unit;
        Ok(sum)
    }

    pub(super) fn parity(self, side: OptionKind, delta: f64, gamma: f64) -> SurfaceGreeks {
        let unit = scaled_product(&[self.weight, self.multiplier], &[]);
        SurfaceGreeks {
            basis: self.basis,
            sticky_moneyness_delta: match (side, self.kind) {
                (Call, Put) => delta - unit,
                (Put, Call) => delta + unit,
                _ => delta,
            },
            sticky_moneyness_gamma: gamma,
        }
    }

    fn fitted(self, e: Expiry<'_>, ratio: Ratio) -> Result<SurfaceGreeks> {
        let x = ratio.0;
        let curve = e.surface.curve(e.index);
        let grid = curve.breaks();
        let left = grid[0];
        let right = grid[grid.len() - 1];
        let (alpha, lambda) = curve.tails();
        let (w, m, underlying) = (self.weight, self.multiplier, self.underlying);
        if x < left {
            let put = e.surface.resolve_zero(curve.put);
            check_resolved(put)?;
            if put == 0. {
                return Ok(self.parity(Put, 0., 0.));
            }
            // p - x p' = -(alpha - 1) p, even when alpha is close to one.
            let log_mag = put.ln() + (alpha - 1.).ln() + alpha * log_distance(x, left);
            let log_wm = w.ln() + m.ln();
            let delta = -(log_mag + log_wm).exp();
            let gamma = (log_mag + alpha.ln() + log_wm - underlying.ln()).exp();
            return Ok(self.parity(Put, delta, gamma));
        }
        if x > right {
            let call = e.surface.resolve_zero(curve.right);
            check_resolved(call)?;
            if call == 0. {
                return Ok(self.parity(Call, 0., 0.));
            }
            let decay = lambda * (x - right);
            let c = call * (-decay).exp();
            let u = lambda * x;
            // Round (1 + u)c once. The two terms can both underflow separately.
            if c.is_normal() && u.is_finite() {
                let delta = scaled_product(&[w, m, 1. + u, c], &[]);
                let gamma = scaled_product(&[w, m, u, u, c], &[underlying]);
                return Ok(self.parity(Call, delta, gamma));
            }
            let (log_u, log_factor) = if u.is_finite() {
                (u.ln(), u.ln_1p())
            } else {
                let log_u = lambda.ln() + x.ln();
                (log_u, log_u)
            };
            let log_c = call.ln() - decay;
            let log_wm = w.ln() + m.ln();
            let delta = (log_c + log_factor + log_wm).exp();
            let gamma = (log_c + 2. * log_u + log_wm - underlying.ln()).exp();
            return Ok(self.parity(Call, delta, gamma));
        }

        let density = e.density_at(ratio);
        check_resolved(density)?;
        let side = ratio.otm_side();
        let value = e.normalized_price(side, ratio);
        let slope = match side {
            Call => curve.slope(x),
            Put => curve.slope(x) + 1.,
        };
        let delta = scaled_product(&[w, m, value - x * slope], &[]);
        let gamma = scaled_product(&[w, m, x, x, density], &[underlying]);
        Ok(self.parity(side, delta, gamma))
    }
}

// Keep the distance accurate both near the join and for subnormal x / left.
fn log_distance(x: f64, left: f64) -> f64 {
    if x > left * 0.5 {
        ((x - left) / left).ln_1p()
    } else {
        x.ln() - left.ln()
    }
}

/// First and second strike derivatives of [`european_price`](super::Expiry::european_price)
/// in native contract premium units (`delta`: premium per strike, `gamma`: premium per
/// strike squared — quote currency for linear contracts, underlying coin units for
/// inverse contracts). Independent of [`DeltaBasis`].
///
/// For fitted and blended expiries, gamma measures price curvature using the
/// terminal distribution's density tolerance without normalizing by total mass.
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
            let distance = log_distance(x, left);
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
