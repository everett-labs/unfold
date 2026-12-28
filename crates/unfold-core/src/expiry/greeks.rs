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
use crate::OptionKind;
use crate::Result;
use crate::Surface;
use crate::UnfoldError;
use crate::black::GreekScale;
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
