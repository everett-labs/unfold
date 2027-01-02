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

//! Black-76 in forward units. Use x = K/F, k = ln(x), s = σ√T, w = s².
//! Pricing and inversion both work on the out-of-the-money side of parity
//! to preserve small time values in the wings.

use std::f64::consts::FRAC_1_SQRT_2;
use std::f64::consts::PI;

use unfold_math::clamp_to;
use unfold_math::erfcx;
use unfold_math::norm_cdf;
use unfold_math::norm_pdf;
use unfold_math::scaled_product;

use crate::OptionKind;

/// Standardized Black coordinates for log-moneyness `k` and standard deviation `s`.
pub struct BlackTerms {
    pub d1: f64,
    pub d2: f64,
}

impl BlackTerms {
    #[inline]
    pub fn new(k: f64, s: f64) -> Self {
        let d1 = -k / s + 0.5 * s;
        Self { d1, d2: d1 - s }
    }

    /// Time value for the out-of-the-money side, in forward units.
    #[inline]
    pub fn otm_price(&self, x: f64, side: OptionKind) -> f64 {
        self.otm_price_with_s(x, side, self.d1 - self.d2)
    }

    // Pass the original width when available: d1 - d2 can lose significant digits.
    #[inline]
    fn otm_price_with_s(&self, x: f64, side: OptionKind, s: f64) -> f64 {
        if x == 1. {
            // CDF(d1) - CDF(-d1) loses the entire ATM premium when the
            // standard deviation is smaller than machine precision.
            return libm::erf(self.d1 * FRAC_1_SQRT_2);
        }
        // Subtracting two rounded tail probabilities magnifies their relative errors.
        let a = match side {
            OptionKind::Call => -self.d1,
            OptionKind::Put => self.d2,
        };
        if a >= 4. || s < 0.1 {
            let density = norm_pdf(self.d1);
            if density == 0. {
                return 0.;
            }
            return density * mills_difference(a, s);
        }
        match side {
            OptionKind::Call => norm_cdf(self.d1) - x * norm_cdf(self.d2),
            OptionKind::Put => x * norm_cdf(-self.d2) - norm_cdf(-self.d1),
        }
    }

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

/// Black-76 price in contract units.
#[inline]
pub fn black_price(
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

/// Call premium divided by the discounted forward for total variance `w`.
#[inline]
pub fn normalized_call_from_w(x: f64, w: f64) -> f64 {
    normalized_price(OptionKind::Call, x, w)
}

/// OTM premium at fixed d1 = z and standard deviation s >= 0.
/// The scaled tail equals exp(k) Phi(-|d2|), even when exp(k) overflows.
pub fn black_otm_price_at_fixed_d1(z: f64, s: f64) -> f64 {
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

/// Compute σ²T even when σ² alone overflows or underflows.
#[inline]
pub fn total_variance(sigma: f64, t: f64) -> f64 {
    scaled_product(&[sigma, sigma, t], &[])
}

/// Signed forward delta before discounting.
pub fn black_forward_delta(kind: OptionKind, x: f64, s: f64) -> f64 {
    let sign = if kind == OptionKind::Call { 1. } else { -1. };
    black_slopes(sign, x, s).0
}

/// ∂c/∂σ = √T φ(d₁) for c = C / (D F).
#[inline]
pub fn normalized_vega_sigma(x: f64, w: f64, t: f64) -> f64 {
    if w <= MIN_VARIANCE || x <= 0.0 || t <= 0.0 {
        return 0.0;
    }

    let terms = BlackTerms::new(x.ln(), w.sqrt());
    t.sqrt() * norm_pdf(terms.d1)
}

/// Use the OTM price directly when the quote is available on that side.
/// Converting a tiny put to a call and back can erase its entire time value.
pub fn implied_s_from_time_value(x: f64, target: f64) -> f64 {
    if !(x.is_finite() && target.is_finite()) || x <= 0.0 {
        return f64::NAN;
    }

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
    let mut best_abs_err = loop {
        let price = BlackTerms::new(k, hi).otm_price_with_s(x, side, hi);
        if price >= target {
            break price - target;
        }
        // Even at the largest finite x, d1 exceeds 20 at s = 64.
        if hi >= 64.0 {
            return f64::NAN;
        }
        hi *= 2.0;
    };
    let mut best_s = hi;
    let tolerance = 1e-12 * target;

    let near_atm = (2.0 * PI).sqrt() * target / x.sqrt();
    let mut s = clamp_to(inflection.max(near_atm), lo, hi * 0.9);
    for _ in 0..32 {
        let terms = BlackTerms::new(k, s);
        let price = terms.otm_price_with_s(x, side, s);
        let error = price - target;
        if error == 0.0 {
            return s;
        }
        if error.abs() < best_abs_err {
            best_s = s;
            best_abs_err = error.abs();
        }
        if error < 0.0 {
            lo = s;
        } else {
            hi = s;
        }

        // A rounded local step can be stationary even with a wide bracket.
        let next = terms.next_s(s, price, target);
        let midpoint = 0.5 * (lo + hi);
        if midpoint == lo
            || midpoint == hi
            || (error.abs() <= tolerance && (hi - lo <= 1e-11 * s || next == Some(s)))
        {
            break;
        }

        // Bisect when the local step leaves the bracket or the derivative vanishes.
        s = next
            .filter(|&next| next > lo && next < hi)
            .unwrap_or(midpoint);
    }

    if best_abs_err <= tolerance {
        best_s
    } else {
        f64::NAN
    }
}

/// Invert a normalized call to s = σ√T. Allow rounding at intrinsic value.
/// Return NaN outside the usable price range or too close to the upper bound.
pub fn implied_s_from_normalized_call(x: f64, c: f64) -> f64 {
    if !(x.is_finite() && c.is_finite()) || x <= 0.0 {
        return f64::NAN;
    }

    implied_s_from_time_value(x, c - (1.0 - x).max(0.0))
}

/// Invert normalized call price `c(x, sigma^2 T) -> annualized implied volatility sigma`.
#[inline]
pub fn implied_vol_from_normalized_call(x: f64, c: f64, t: f64) -> f64 {
    if !t.is_finite() || t <= 0.0 {
        return f64::NAN;
    }

    implied_s_from_normalized_call(x, c) / t.sqrt()
}

/// Invert a normalized call and retain only usable annualized volatility.
#[inline]
pub fn usable_iv(x: f64, call: f64, maturity: f64) -> Option<f64> {
    filter_iv(implied_vol_from_normalized_call(x, call, maturity))
}

/// Keep finite annualized volatility above the pricing floor.
pub fn filter_iv(strict_iv: f64) -> Option<f64> {
    (strict_iv.is_finite() && strict_iv > 1e-4).then_some(strict_iv)
}

/// At or below this total variance the normalized price is intrinsic.
pub(crate) const MIN_VARIANCE: f64 = 1e-16;

/// Undiscounted forward delta and standard deviation sensitivity per unit forward.
pub(crate) fn black_slopes(sign: f64, x: f64, s: f64) -> (f64, f64) {
    let terms = BlackTerms::new(x.ln(), s);
    (sign * norm_cdf(sign * terms.d1), norm_pdf(terms.d1))
}

const INVERSION_MARGIN: f64 = 1e-14;

/// C / (D F) or P / (D F). At the forward, evaluate the requested side directly.
#[inline]
fn normalized_price(kind: OptionKind, x: f64, w: f64) -> f64 {
    if !x.is_finite() || w.is_nan() {
        return f64::NAN;
    }

    let intrinsic = kind.intrinsic(1.0, x);
    if w <= MIN_VARIANCE || x <= 0.0 {
        return intrinsic;
    }
    if w.is_infinite() {
        return match kind {
            OptionKind::Call => 1.0,
            OptionKind::Put => x,
        };
    }

    let side = if x > 1.0 {
        OptionKind::Call
    } else if x < 1.0 {
        OptionKind::Put
    } else {
        kind
    };
    let s = w.sqrt();
    let time_value = BlackTerms::new(x.ln(), s).otm_price_with_s(x, side, s);
    (intrinsic + time_value).max(intrinsic)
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

#[cfg(test)]
mod tests {
    use std::f64::consts::SQRT_2;

    use approx::abs_diff_eq;
    use approx::assert_abs_diff_eq;

    use super::*;

    #[test]
    fn fixed_d1_premiums_resolve_both_put_branches_and_tiny_widths() {
        // Direct high-precision evaluations of the Black CDF differences.
        for (z, s, expected) in [
            (-10., 1e-12, 7.474560254588601e-37),
            (-2., 1e-9, 8.490702613945274e-12),
            (0., 1e-6, 3.9894203040156567e-7),
            (2., 1e-4, 8.490991062238884e-7),
            (10., 1e-9, 7.474560255315792e-34),
            (-2., 0.2, 0.0015896193420728358),
            (2., 0.2, 0.001821226713835877),
            (2., 3., 0.1649792559821348),
            (2., 50., 0.9761255438147285),
        ] {
            let price = black_otm_price_at_fixed_d1(z, s);
            assert!((price / expected - 1.).abs() < 1e-13, "z={z}, s={s}");
        }
    }

    // Evaluate the call directly on both wings, independently of BlackTerms.
    fn reference_call(x: f64, s: f64) -> f64 {
        let cdf = |z: f64| 0.5 * (1.0 + libm::erf(z / SQRT_2));
        let z = (1.0 / x).ln() / s;
        cdf(z + s / 2.0) - x * cdf(z - s / 2.0)
    }

    #[test]
    fn inversion_distinguishes_intrinsic_from_invalid_quotes() {
        assert_eq!(implied_s_from_normalized_call(0.5, 0.5 - 1e-15), 0.0);
        assert!(implied_s_from_normalized_call(0.5, 0.49).is_nan());
        assert!(implied_s_from_normalized_call(1.2, 1.0).is_nan());
        assert!(implied_s_from_normalized_call(0.0, 1.0).is_nan());
    }

    #[test]
    fn inversion_expands_the_initial_bracket_near_the_call_limit() {
        let target = reference_call(1., 10.);
        assert_abs_diff_eq!(implied_s_from_time_value(1., target), 10., epsilon = 1e-9);
    }

    #[test]
    fn inversion_validates_inputs_before_allowing_intrinsic_rounding() {
        for x in [f64::NAN, 0., -1., f64::INFINITY, f64::NEG_INFINITY] {
            for target in [-1e-15, 0., 1e-4] {
                assert!(implied_s_from_time_value(x, target).is_nan());
            }
        }
        for target in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(implied_s_from_time_value(1., target).is_nan());
        }
        for t in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0., -1.] {
            assert!(implied_vol_from_normalized_call(1., 0.1, t).is_nan());
        }
        assert_eq!(implied_s_from_time_value(1., 0.), 0.);
    }

    #[test]
    fn inversion_preserves_tiny_time_values_on_either_wing_and_at_the_forward() {
        for target in [1e-12, 1e-20, 1e-30, 1e-31, 1e-50, 1e-100, 1e-250] {
            for x in [1., 1.25, 2., 0.5, 0.8] {
                let s = implied_s_from_time_value(x, target);
                let side = if x >= 1. {
                    OptionKind::Call
                } else {
                    OptionKind::Put
                };
                let price = BlackTerms::new(x.ln(), s).otm_price(x, side);
                assert!(
                    (price - target).abs() <= 1e-12 * target,
                    "x={x}, target={target:e}, s={s:e}, price={price:e}"
                );
                if x == 1. {
                    // The ATM expansion starts with s / sqrt(2 pi).
                    assert!((s / target - (2. * PI).sqrt()).abs() < 1e-14);
                    continue;
                }

                // Bound s independently using the monotone difference of Gaussian tails.
                let reference = |width: f64| {
                    let z = x.ln().abs() / width;
                    let tail = |d: f64| 0.5 * libm::erfc(d * FRAC_1_SQRT_2);
                    x.min(1.) * tail(z - width / 2.) - x.max(1.) * tail(z + width / 2.)
                };
                assert!(reference(s * (1. - 1e-11)) < target);
                assert!(reference(s * (1. + 1e-11)) > target);
            }
        }
    }

    #[test]
    fn prices_respect_variance_limits_and_propagate_invalid_inputs() {
        assert_eq!(normalized_call_from_w(2., f64::INFINITY), 1.);
        let put = |x, sigma| black_price(OptionKind::Put, 1., x, 1., sigma, 1.);
        assert_eq!(put(2., f64::INFINITY), 2.);
        assert!(put(2., f64::NAN).is_nan());
        assert!(normalized_call_from_w(2., f64::NAN).is_nan());
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(normalized_call_from_w(x, 0.).is_nan());
            assert!(put(x, 1.).is_nan());
        }
        for w in [f64::NEG_INFINITY, -1., 0., MIN_VARIANCE] {
            assert_eq!(normalized_call_from_w(0.5, w), 0.5);
        }
    }

    #[test]
    fn implied_deviation_round_trips_resolvable_time_values() {
        let deviations = [0.01, 0.05, 0.25, 0.8, 2.2];
        for &x in &[0.35, 0.7, 0.99, 1.0, 1.01, 1.5, 2.5, 5.0] {
            let mut checked = 0;
            for s in deviations {
                let tv = reference_call(x, s) - (1.0 - x).max(0.0);
                if tv > 1e-13 {
                    let c = normalized_call_from_w(x, s * s);
                    let s_inv = implied_s_from_normalized_call(x, c);
                    assert!(
                        abs_diff_eq!(s_inv, s, epsilon = 1e-9),
                        "x={x} s={s} c={c} s_inv={s_inv}"
                    );
                    checked += 1;
                }
            }
            // Near the forward even the two smallest deviations are resolvable.
            let expected = if (0.99..=1.01).contains(&x) {
                deviations.len()
            } else {
                3
            };
            assert_eq!(checked, expected, "x={x}");
        }
    }

    #[test]
    fn black_prices_inversion_and_vega_match_the_direct_call_formula() {
        let (forward, discount, t, sigma) = (100.0, 0.97, 0.5_f64, 0.3);
        let s = sigma * t.sqrt();
        for x in [0.8_f64, 1.0, 1.2] {
            let reference = |vol: f64| reference_call(x, vol * t.sqrt());
            let call = reference(sigma);
            assert!(
                abs_diff_eq!(normalized_call_from_w(x, s * s), call, epsilon = 1e-12),
                "x={x}"
            );
            let implied = implied_s_from_normalized_call(x, call);
            assert!(abs_diff_eq!(implied, s, epsilon = 1e-9), "x={x}");

            let strike = forward * x;
            let price = |kind| black_price(kind, forward, strike, t, sigma, discount);
            let call_price = price(OptionKind::Call);
            assert!(
                abs_diff_eq!(call_price, discount * forward * call, epsilon = 1e-10),
                "x={x}"
            );
            let spread = call_price - price(OptionKind::Put);
            assert!(
                abs_diff_eq!(spread, discount * (forward - strike), epsilon = 1e-10),
                "x={x}"
            );

            let h = 1e-5;
            let slope = (reference(sigma + h) - reference(sigma - h)) / (2.0 * h);
            assert!(
                abs_diff_eq!(normalized_vega_sigma(x, s * s, t), slope, epsilon = 1e-8),
                "x={x}"
            );
        }
    }

    #[test]
    fn black_price_preserves_total_variance_when_annual_variance_overflows() {
        let s = 1.;
        let t = 1e-309_f64;
        let sigma = s / t.sqrt();
        assert_abs_diff_eq!(total_variance(sigma, t), s * s, epsilon = 1e-15);
        let call = black_price(OptionKind::Call, 1., 1., t, sigma, 1.);
        assert_abs_diff_eq!(call, reference_call(1., s), epsilon = 1e-15);
        assert_eq!(total_variance(0.25, 0.5), 1. / 32.);
        assert_eq!(total_variance(sigma, 0.), 0.);
        assert_eq!(total_variance(0., t), 0.);
    }
}
