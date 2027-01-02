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

//! Black-76 prices and sensitivities under the contract's hedge conventions.

use exn::bail;
use unfold_pricing::BlackHedge;
use unfold_pricing::BlackInversion;

use crate::contract::DeltaBasis;
use crate::ir::carry::Carry;
use crate::support::error::Result;
use crate::support::error::UnfoldError;
use crate::support::error::positive;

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

pub(crate) const IV_FLOOR: f64 = 1e-4;

/// Apply the surface IV floor only after strict Black inversion.
pub(crate) fn usable_iv(quote: BlackInversion, maturity: f64) -> Option<f64> {
    let iv = quote.implied_vol(maturity);
    (iv.is_finite() && iv > IV_FLOOR).then_some(iv)
}

/// Convert a forward delta to the requested hedge basis. Spot and discounted
/// forward use the target expiry's prepaid and discount factors respectively.
pub(crate) fn delta_multiplier(
    basis: DeltaBasis,
    carry: &Carry,
    discount: Option<f64>,
    prepaid: Option<f64>,
) -> Result<f64> {
    let spec = carry.spec;
    let spot = carry.spot;
    let m = match basis {
        DeltaBasis::Forward => Some(1.),
        DeltaBasis::DiscountedForward if spec.is_inverse() => None,
        DeltaBasis::DiscountedForward if spec.is_futures_style_margin() => Some(1.),
        DeltaBasis::DiscountedForward => discount,
        DeltaBasis::Spot if spec.is_inverse() || spec.is_futures() => None,
        DeltaBasis::Spot => prepaid.zip(spot).map(|(a, s)| a / s),
    };
    let Some(m) = m else {
        bail!(UnfoldError::invalid_input("unsupported delta basis"));
    };
    positive("delta multiplier", m)?;
    Ok(m)
}

/// Validated carry for the target maturity. The differentiated underlying
/// is the spot for BSM and the forward for both Black-76 conventions.
#[derive(Clone, Copy)]
pub(crate) struct GreekScale {
    pub(crate) basis: DeltaBasis,
    pub(crate) hedge: BlackHedge,
}

impl GreekScale {
    pub(crate) fn new(
        basis: DeltaBasis,
        carry: &Carry,
        forward: f64,
        discount: Option<f64>,
        prepaid: Option<f64>,
        rate: Option<f64>,
        yield_rate: Option<f64>,
    ) -> Result<Self> {
        let multiplier = delta_multiplier(basis, carry, discount, prepaid)?;
        let required = |name, value: Option<f64>| {
            value.filter(|v| v.is_finite()).ok_or_else(|| {
                UnfoldError::invalid_input(format!("missing or non-finite {name} for {basis:?}"))
            })
        };
        let hedge = match basis {
            DeltaBasis::Forward => BlackHedge::forward(forward, 1., 0.),
            DeltaBasis::DiscountedForward if carry.spec.is_futures_style_margin() => {
                BlackHedge::forward(forward, 1., 0.)
            }
            DeltaBasis::DiscountedForward => {
                BlackHedge::forward(forward, multiplier, required("zero rate", rate)?)
            }
            DeltaBasis::Spot => {
                let discount = required("discount", discount)?;
                let rate = required("zero rate", rate)?;
                positive("discount factor", discount)?;
                let spot = required("spot", carry.spot)?;
                positive("spot", spot)?;
                BlackHedge::spot(
                    forward,
                    spot,
                    multiplier,
                    discount,
                    rate,
                    required("implied yield", yield_rate)?,
                )
            }
        };
        Ok(Self { basis, hedge })
    }
}

#[cfg(test)]
use unfold_pricing::black_price as kernel_black_price;

#[cfg(test)]
use crate::contract::OptionKind;

/// Black-76 price in contract units.
#[cfg(test)]
#[inline]
pub(crate) fn black_price(
    kind: OptionKind,
    forward: f64,
    strike: f64,
    t: f64,
    sigma: f64,
    discount: f64,
) -> f64 {
    kernel_black_price(kind.pricing(), forward, strike, t, sigma, discount)
}

#[cfg(test)]
mod tests {
    use unfold_math::norm_cdf;

    use super::*;

    #[test]
    fn surface_floor_filters_annualized_iv_without_discarding_the_quote() {
        // One ATM premium with width 0.0001, viewed at different maturities.
        let call = norm_cdf(0.00005) - norm_cdf(-0.00005);
        let quote = BlackInversion::from_normalized_call(1., call);
        assert!(quote.implied_vol(1.00001) > 0.);
        assert_eq!(usable_iv(quote, 1.00001), None);
        assert!(usable_iv(quote, 0.99999).is_some());
        assert!(usable_iv(quote, 0.25).is_some());
    }
}
