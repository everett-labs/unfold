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

//! Black-76 in forward units. Use x = K/F, k = ln(x), s = σ√T, w = s².
//! Pricing and inversion both work on the out-of-the-money side of parity
//! to preserve small time values in the wings.

use std::f64::consts::FRAC_1_SQRT_2;
use std::f64::consts::PI;

use crate::chain::OptionKind;
use crate::prices::NormalizedCall;

pub(crate) const MIN_VARIANCE: f64 = 1e-16;
pub(crate) const INVERSION_MARGIN: f64 = 1e-14;
const INV_SQRT_2PI: f64 = 0.3989422804014327; // 1 / sqrt(2 * pi)

/// Standard normal probability density function `phi(x)`.
#[inline]
pub(crate) fn norm_pdf(x: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Standard normal cumulative distribution function Φ(x).
#[inline]
pub(crate) fn norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * FRAC_1_SQRT_2)
}

/// Scaled complementary error function for nonnegative arguments.
pub(crate) fn erfcx(x: f64) -> f64 {
    if x < 3. {
        let square = x * x;
        return square.exp() * libm::erfc(x) * x.mul_add(x, -square).exp();
    }
    // Laplace's continued fraction, evaluated backwards. Forming x² or
    // multiplying by sqrt(pi) in the denominator could overflow.
    let mut tail = 0.;
    for n in (1..=48).rev() {
        tail = (0.5 * f64::from(n)) / (x + tail);
    }
    (1. / PI.sqrt()) / (x + tail)
}

/// Inverse standard normal CDF for 0 < p < 1.
pub(crate) fn norm_cdf_inv(p: f64) -> f64 {
    if p == 0.5 {
        return 0.;
    }
    let tail = p.min(1. - p);
    let log_p = tail.ln();
    let t = (-2. * log_p).sqrt();
    // Abramowitz & Stegun 26.2.23, then Halley iterations on the smaller tail.
    let mut x = t
        - (2.515517 + t * (0.802853 + t * 0.010328))
            / (1. + t * (1.432788 + t * (0.189269 + t * 0.001308)));
    for _ in 0..3 {
        let step = if tail < f64::MIN_POSITIVE {
            // Newton on log Phi(-x) avoids a quantized subnormal residual.
            let scaled = 0.5 * erfcx(x * FRAC_1_SQRT_2);
            ((-0.5 * x).mul_add(x, -log_p) + scaled.ln()) * scaled / INV_SQRT_2PI
        } else {
            let residual = if tail > 0.25 {
                // Preserve the displacement from half down to its last bit.
                (0.5 - tail) - 0.5 * libm::erf(x * FRAC_1_SQRT_2)
            } else {
                norm_cdf(-x) - tail
            };
            let newton = residual / norm_pdf(x);
            newton / (1. - 0.5 * x * newton)
        };
        x += step;
    }
    if p < 0.5 { -x } else { x }
}

pub(crate) fn black_forward_delta(kind: OptionKind, x: f64, s: f64) -> f64 {
    let sign = if kind == OptionKind::Call { 1. } else { -1. };
    black_slopes(sign, x, s).0
}

/// R(a) - R(a+s) for small s or large a, where R(a) = Phi(-a) / phi(a).
fn mills_difference(a: f64, s: f64) -> f64 {
    if a >= 4. {
        // Difference the two continued fractions before rounding their values.
        // Each level has the form 1 / (a + n * next).
        let (mut left, mut right, mut diff) = (0., 0., 0.);
        for n in (1..=48).rev() {
            let n = f64::from(n);
            left = 1. / (a + n * left);
            right = 1. / (a + s + n * right);
            diff = (s - n * diff) * left * right;
        }
        return diff;
    }
    // Taylor coefficients from R' = a R - 1. Here -s/2 <= a < 4.
    let mut prev = norm_cdf(-a) / norm_pdf(a);
    let mut term = s * a.mul_add(prev, -1.);
    let mut sum = term;
    for n in 2..=14 {
        let next = s * (a * term + s * prev) / f64::from(n);
        (prev, term) = (term, next);
        sum += term;
    }
    -sum
}

/// OTM premium at fixed d1 = z and standard deviation s >= 0.
/// The scaled tail equals exp(k) Phi(-|d2|), even when exp(k) overflows.
pub(crate) fn black_otm_price_at_fixed_d1(z: f64, s: f64) -> f64 {
    if s == 0. {
        return 0.;
    }
    let k = s * (0.5 * s - z);
    // For closely spaced tails factor out phi(z) before differencing.
    // This also avoids subtracting rounded subnormal probabilities.
    let a = if k >= 0. { -z } else { z - s };
    if s < 0.1 || a >= 4. {
        return norm_pdf(z) * mills_difference(a, s);
    }
    let scaled = 0.5 * (-0.5 * z * z).exp() * erfcx((s - z).abs() * FRAC_1_SQRT_2);
    if k >= 0. {
        norm_cdf(z) - scaled
    } else if s <= z {
        scaled - norm_cdf(-z)
    } else {
        k.exp() - scaled - norm_cdf(-z)
    }
}

struct BlackTerms {
    d1: f64,
    d2: f64,
}

impl BlackTerms {
    #[inline]
    fn new(k: f64, s: f64) -> Self {
        let d1 = -k / s + 0.5 * s;
        Self { d1, d2: d1 - s }
    }

    #[inline]
    fn otm_price(&self, x: f64, side: OptionKind) -> f64 {
        if x == 1. {
            // CDF(d1) - CDF(-d1) loses the entire ATM premium when the
            // standard deviation is smaller than machine precision.
            return libm::erf(self.d1 * FRAC_1_SQRT_2);
        }
        match side {
            OptionKind::Call => norm_cdf(self.d1) - x * norm_cdf(self.d2),
            OptionKind::Put => x * norm_cdf(-self.d2) - norm_cdf(-self.d1),
        }
    }
}

/// C / (D F) or P / (D F). At the forward, evaluate the requested side directly.
#[inline]
fn normalized_price(kind: OptionKind, x: f64, w: f64) -> f64 {
    let intrinsic = kind.intrinsic(1.0, x);
    if w <= MIN_VARIANCE || x <= 0.0 {
        return intrinsic;
    }
    let side = if x > 1.0 {
        OptionKind::Call
    } else if x < 1.0 {
        OptionKind::Put
    } else {
        kind
    };
    let time_value = BlackTerms::new(x.ln(), w.sqrt()).otm_price(x, side);
    (intrinsic + time_value).max(intrinsic)
}

#[inline]
pub(crate) fn normalized_call_from_w(x: f64, w: f64) -> f64 {
    normalized_price(OptionKind::Call, x, w)
}

/// Undiscounted forward delta and standard deviation sensitivity per unit forward.
pub(crate) fn black_slopes(sign: f64, x: f64, s: f64) -> (f64, f64) {
    let terms = BlackTerms::new(x.ln(), s);
    (sign * norm_cdf(sign * terms.d1), norm_pdf(terms.d1))
}

/// ∂c/∂σ = √T φ(d₁) for c = C / (D F).
#[inline]
pub(crate) fn normalized_vega_sigma(x: f64, w: f64, t: f64) -> f64 {
    if w <= MIN_VARIANCE || x <= 0.0 || t <= 0.0 {
        return 0.0;
    }
    let terms = BlackTerms::new(x.ln(), w.sqrt());
    t.sqrt() * norm_pdf(terms.d1)
}

/// Compute σ²T even when σ² alone overflows or underflows.
#[inline]
pub(crate) fn total_variance(sigma: f64, t: f64) -> f64 {
    scaled_product(&[sigma, sigma, t], &[])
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
    let normalized = normalized_price(kind, strike / forward, total_variance(sigma, t));
    discount * forward * normalized
}

/// Invert a normalized call to s = σ√T. Allow rounding at intrinsic value.
/// Return NaN outside the usable price range or too close to the upper bound.
pub(crate) fn implied_s_from_normalized_call(x: f64, c: NormalizedCall) -> f64 {
    let c = c.value();
    if !(x.is_finite() && c.is_finite()) || x <= 0.0 {
        return f64::NAN;
    }
    implied_s_from_time_value(x, c - (1.0 - x).max(0.0))
}

/// Use the OTM price directly when the quote is available on that side.
/// Converting a tiny put to a call and back can erase its entire time value.
pub(crate) fn implied_s_from_time_value(x: f64, target: f64) -> f64 {
    let (side, upper) = if x >= 1.0 {
        (OptionKind::Call, 1.0)
    } else {
        (OptionKind::Put, x)
    };
    if (-1e-14..=0.0).contains(&target) {
        return 0.0;
    }
    if !(target > 0.0 && target < upper - INVERSION_MARGIN) {
        return f64::NAN;
    }

    let k = x.ln();
    let inflection = (2.0 * k.abs()).sqrt();
    let mut lo = 0.0_f64;
    let mut hi = (inflection + 4.0).max(8.0);
    for _ in 0..10 {
        if BlackTerms::new(k, hi).otm_price(x, side) >= target {
            break;
        }
        hi *= 2.0;
    }

    let near_atm = (2.0 * PI).sqrt() * target / x.sqrt();
    let mut s = inflection.max(near_atm).clamp(lo, hi * 0.9);
    for _ in 0..32 {
        let terms = BlackTerms::new(k, s);
        let price = terms.otm_price(x, side);
        let error = price - target;
        if error < 0.0 {
            lo = lo.max(s);
        } else {
            hi = hi.min(s);
        }
        if error.abs() / target.max(1e-30) < 1e-12 && (hi - lo) < 1e-11 {
            break;
        }

        // Bisect when the local step leaves the bracket or the derivative vanishes.
        s = terms
            .next_s(s, price, target)
            .filter(|&next| next > lo && next < hi)
            .unwrap_or(0.5 * (lo + hi));
    }
    s
}

impl BlackTerms {
    fn next_s(&self, s: f64, price: f64, target: f64) -> Option<f64> {
        let vega = norm_pdf(self.d1);
        if vega > 1e-14 && price > 1e-12 {
            // Halley's correction uses price'' / price' = d₁ d₂ / s.
            let newton = (price - target) / vega;
            let correction = 1.0 - 0.5 * newton * (self.d1 * self.d2 / s);
            let step = if correction.abs() > 0.2 {
                newton / correction
            } else {
                newton
            };
            Some(s - step)
        } else if price > 1e-300 && vega > 1e-300 {
            // For tiny premiums, apply Newton to the log of the time value.
            let step = (price.ln() - target.ln()) * (price / vega);
            Some(s - step)
        } else {
            None
        }
    }
}

/// Invert normalized call price `c(x, sigma^2 T) -> annualized implied volatility sigma`.
#[inline]
pub(crate) fn implied_vol_from_normalized_call(x: f64, c: NormalizedCall, t: f64) -> f64 {
    if t <= 0.0 {
        return f64::NAN;
    }
    implied_s_from_normalized_call(x, c) / t.sqrt()
}

// Keep the ordinary arithmetic path for typical scales. If an intermediate
// leaves the normal range, combine binary exponents before rounding to f64.
pub(crate) fn scaled_product(numerators: &[f64], denominators: &[f64]) -> f64 {
    let mut value = 1.;
    let mut normal = true;
    for &factor in numerators {
        value *= factor;
        normal &= value.is_normal();
    }
    for &factor in denominators {
        value /= factor;
        normal &= value.is_normal();
    }
    if normal {
        return value;
    }
    let mut fraction = 1.;
    let mut exponent = 0;
    for &factor in numerators {
        let (m, e) = libm::frexp(factor);
        fraction *= m;
        exponent += e;
    }
    for &factor in denominators {
        let (m, e) = libm::frexp(factor);
        fraction /= m;
        exponent -= e;
    }
    libm::scalbn(fraction, exponent)
}

/// Basis for Delta queries, Black Greeks, and sticky-moneyness surface Greeks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeltaBasis {
    /// Undiscounted Black-76 forward basis (multiplier 1) for all contracts.
    #[default]
    Forward,
    /// D(T) for upfront linear, one for futures-style margin. Unavailable for inverse.
    DiscountedForward,
    /// Continuous-yield spot delta with multiplier A(T) / S0, only for linear spot.
    Spot,
}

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

/// Validated carry for the target maturity. The differentiated underlying
/// is the spot for BSM and the forward for both Black-76 conventions.
#[derive(Clone, Copy)]
pub(crate) struct GreekScale {
    pub basis: DeltaBasis,
    pub multiplier: f64,
    pub underlying: f64,
    pub discount: f64,
    pub rate: f64,
    pub yield_rate: Option<f64>,
}

impl GreekScale {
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
                    terms.otm_price(x, kind)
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
mod tests;
