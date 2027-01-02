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

use std::f64::consts::FRAC_1_SQRT_2;

use exn::bail;
use unfold_math::erfcx;
use unfold_math::norm_cdf;
use unfold_math::norm_pdf;
use unfold_math::scaled_product;
use unfold_pricing::BlackTerms;
use unfold_pricing::black_otm_price_at_fixed_d1;
use unfold_pricing::black_price as kernel_black_price;

use crate::contract::DeltaBasis;
use crate::contract::OptionKind;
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

/// Black-76 price in contract units.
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
    pub(crate) multiplier: f64,
    pub(crate) underlying: f64,
    discount: f64,
    rate: f64,
    yield_rate: Option<f64>,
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
        let (discount, rate) = match basis {
            DeltaBasis::Forward => (1., 0.),
            DeltaBasis::DiscountedForward if carry.spec.is_futures_style_margin() => (1., 0.),
            DeltaBasis::DiscountedForward | DeltaBasis::Spot => (
                required("discount", discount)?,
                required("zero rate", rate)?,
            ),
        };
        positive("discount factor", discount)?;
        let (underlying, yield_rate) = match basis {
            DeltaBasis::Spot => {
                let spot = required("spot", carry.spot)?;
                positive("spot", spot)?;
                (spot, Some(required("implied yield", yield_rate)?))
            }
            DeltaBasis::Forward | DeltaBasis::DiscountedForward => (forward, None),
        };
        Ok(Self {
            basis,
            multiplier,
            underlying,
            discount,
            rate,
            yield_rate,
        })
    }

    pub(crate) fn black(
        self,
        kind: OptionKind,
        forward: f64,
        x: f64,
        t: f64,
        iv: f64,
    ) -> BlackGreeks {
        let sqrt_t = t.sqrt();
        let s = iv * sqrt_t;
        let terms = BlackTerms::new(x.ln(), s);
        let BlackTerms { d1, d2 } = terms;
        let eta = if kind == OptionKind::Call { 1. } else { -1. };
        let phi = norm_pdf(d1);
        let delta = eta * norm_cdf(eta * d1);
        // x phi(d2) = phi(d1). Scale the small tail before it can underflow.
        let adjusted = eta
            * if eta * d2 <= 0. {
                0.5 * (-0.5 * d1 * d1).exp() * erfcx(d2.abs() * FRAC_1_SQRT_2)
            } else {
                x * norm_cdf(eta * d2)
            };
        let m = self.multiplier;
        let d = self.discount;
        let r = self.rate;
        let carry = match self.yield_rate {
            Some(q) if q != r => {
                scaled_product(&[d, forward, q, delta], &[])
                    - scaled_product(&[d, forward, r, adjusted], &[])
            }
            _ if r == 0. => 0.,
            _ => {
                // Strict IV can resolve widths below the pricing cutoff.
                let otm = if x == 1. {
                    terms.otm_price(x, kind.pricing())
                } else {
                    black_otm_price_at_fixed_d1(d1, s)
                };
                scaled_product(&[d, forward, r, kind.intrinsic(1., x) + otm], &[])
            }
        };
        BlackGreeks {
            basis: self.basis,
            iv,
            delta: m * delta,
            premium_adjusted_delta: m * adjusted,
            gamma: scaled_product(&[m, phi], &[self.underlying, s]),
            vega: scaled_product(&[d, forward, sqrt_t, phi], &[]),
            theta: scaled_product(&[d, forward, -0.5, phi, iv], &[sqrt_t]) + carry,
            vanna: scaled_product(&[-phi, d2, m], &[iv]),
            volga: scaled_product(&[phi, d1, d2, d, forward, sqrt_t], &[iv]),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    const FORWARD: GreekScale = GreekScale {
        basis: DeltaBasis::Forward,
        multiplier: 1.,
        underlying: 1.,
        discount: 1.,
        rate: 0.,
        yield_rate: None,
    };

    fn scales(r: f64, q: f64) -> [GreekScale; 3] {
        let d = (-r).exp();
        let discounted = GreekScale {
            basis: DeltaBasis::DiscountedForward,
            multiplier: d,
            discount: d,
            rate: r,
            ..FORWARD
        };
        let spot = GreekScale {
            basis: DeltaBasis::Spot,
            multiplier: (-q).exp(),
            underlying: (q - r).exp(),
            yield_rate: Some(q),
            ..discounted
        };
        [FORWARD, discounted, spot]
    }

    #[test]
    fn call_put_parity_holds_for_both_forward_and_spot_hedges() {
        for scale in scales(-0.04, -0.07) {
            for x in [0.7, 1., 1.3] {
                let c = scale.black(OptionKind::Call, 1., x, 1., 0.3);
                let p = scale.black(OptionKind::Put, 1., x, 1., 0.3);
                let m = scale.multiplier;
                let carry = scale.yield_rate.unwrap_or(scale.rate) - scale.rate * x;
                assert!((c.delta - p.delta - m).abs() < 1e-15);
                assert!(
                    (c.premium_adjusted_delta - p.premium_adjusted_delta - m * x).abs() < 1e-15
                );
                assert!((c.theta - p.theta - scale.discount * carry).abs() < 1e-15);
                assert_eq!(
                    (c.gamma, c.vega, c.vanna, c.volga),
                    (p.gamma, p.vega, p.vanna, p.volga)
                );
            }
        }
    }

    #[test]
    fn strict_width_below_the_pricing_cutoff_still_has_time_sensitivities() {
        let g = FORWARD.black(OptionKind::Call, 1., 1., 1e-18, 0.5);
        let phi = 1. / (2. * PI).sqrt();
        assert!((g.gamma * 5e-10 - phi).abs() < 1e-15);
        assert!((g.vega / 1e-9 - phi).abs() < 1e-15);
        assert!((g.theta * 4e-9 + phi).abs() < 1e-15);
        assert!(g.vanna > 0. && g.volga < 0.);

        // At T=1 the carry contribution remains visible at tiny ATM widths.
        // The ATM premium is phi(0) * s up to a cubic correction.
        let s = 5e-9;
        let (r, q) = (0.08_f64, 0.03_f64);
        let d = (-r).exp();
        let [_, discounted, spot] = scales(r, q);
        for (kind, sign) in [(OptionKind::Call, 1.), (OptionKind::Put, -1.)] {
            let g = discounted.black(kind, 1., 1., 1., s);
            assert!((g.theta / (d * phi * s) - (r - 0.5)).abs() < 1e-15);
            let g = spot.black(kind, 1., 1., 1., s);
            let expected = 0.5 * d * (sign * (q - r) + (q + r - 1.) * phi * s);
            assert!((g.theta - expected).abs() < 1e-16);
        }
    }

    #[test]
    fn premium_adjustment_survives_an_underflowed_strike_probability() {
        let x = f64::MAX;
        let g = FORWARD.black(OptionKind::Call, 1., x, 1., 25.);
        let d1 = 12.5 - x.ln() / 25.;
        let a = 25. - d1;
        assert_eq!(norm_cdf(-a), 0.);
        // Mills bounds for Phi(-a) / phi(a).
        let ratio = g.premium_adjusted_delta / norm_pdf(d1);
        assert!(a / (a * a + 1.) < ratio && ratio < 1. / a);
    }
}
