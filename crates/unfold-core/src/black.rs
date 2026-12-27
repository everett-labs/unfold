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
    let d1 = BlackTerms::new(x.ln(), s).d1;
    match kind {
        OptionKind::Call => norm_cdf(d1),
        OptionKind::Put => -norm_cdf(-d1),
    }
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
        prev = term;
        term = next;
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
    let normalized = normalized_price(kind, strike / forward, sigma * sigma * t);
    discount * forward * normalized
}

/// Invert a normalized call to s = σ√T. Allow rounding at intrinsic value.
/// Return NaN outside the usable price range or too close to the upper bound.
fn implied_s_from_normalized_call(x: f64, c: f64) -> f64 {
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
    implied_s_from_normalized_call(x, c.value()) / t.sqrt()
}

#[cfg(test)]
mod tests {
    use approx::abs_diff_eq;

    use super::*;

    #[test]
    fn scaled_erfc_preserves_relative_accuracy_into_the_asymptotic_tail() {
        for i in 0..=200 {
            let x = f64::from(i) / 10.;
            let expected = (x * x).exp() * libm::erfc(x);
            assert!((erfcx(x) / expected - 1.).abs() < 4e-14, "x={x}");
        }
        for (x, expected) in [
            (3., 0.17900115118138996),
            (10., 0.05614099274382259),
            (100., 0.005641613782989433),
            (1e6, 5.641895835474742e-7),
            (1e150, 5.641895835477563e-151),
        ] {
            assert!((erfcx(x) / expected - 1.).abs() < 5e-16, "x={x}");
        }
        assert!(erfcx(f64::MAX) > 0.);
    }

    #[test]
    fn normal_quantile_preserves_the_probability_just_below_half() {
        let p = f64::from_bits(0.5_f64.to_bits() - 1);
        // The first neglected term of the inverse CDF is cubic in p - 1/2.
        let expected = (p - 0.5) * (2. * PI).sqrt();
        assert!((norm_cdf_inv(p) / expected - 1.).abs() <= f64::EPSILON);
    }

    #[test]
    fn normal_quantile_round_trips_central_and_subnormal_probabilities() {
        for p in (1..100).map(|i| f64::from(i) / 100.).chain([
            1e-12,
            1e-50,
            1e-200,
            1e-300,
            f64::MIN_POSITIVE,
            1e-315,
            f64::from_bits(1),
        ]) {
            let z = norm_cdf_inv(p);
            assert!((norm_cdf(z) / p - 1.).abs() < 5e-13, "p={p}, z={z}");
        }
        for p in [0.5, 0.125, 0.03125, 2_f64.powi(-52)] {
            assert_eq!(norm_cdf_inv(1. - p), -norm_cdf_inv(p));
        }
    }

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
            assert!(
                (price / expected - 1.).abs() < 1e-13,
                "z={z}, s={s}, price={price}"
            );
        }
        for z in [-40., -5., 0., 2., 40.] {
            assert_eq!(black_otm_price_at_fixed_d1(z, 0.), 0.);
            for s in [1e-12, 1e-4, 0.1, 1., 50., 200.] {
                let price = black_otm_price_at_fixed_d1(z, s);
                assert!((0. ..=1.).contains(&price));
                assert!(price > 0. || z.abs() > 38.);
            }
        }
    }

    // Evaluate the call directly on both wings, independently of BlackTerms.
    fn reference_call(x: f64, s: f64) -> f64 {
        let cdf = |z: f64| 0.5 * (1.0 + libm::erf(z / std::f64::consts::SQRT_2));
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
    fn inversion_preserves_tiny_time_values_on_either_wing_and_at_the_forward() {
        let price = 1e-30;
        let atm = implied_s_from_time_value(1., price);
        // The ATM expansion starts with s / sqrt(2 pi).
        assert!((atm / price - (2. * PI).sqrt()).abs() < 1e-12);
        for x in [0.5_f64, 2.] {
            let s = implied_s_from_time_value(x, price);
            let z = x.ln().abs() / s;
            let tail = |d: f64| 0.5 * libm::erfc(d * FRAC_1_SQRT_2);
            let expected = x.min(1.) * tail(z - s / 2.) - x.max(1.) * tail(z + s / 2.);
            assert!(
                (expected / price - 1.).abs() < 1e-8,
                "x={x}, s={s}, price={expected}"
            );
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
            assert!(
                abs_diff_eq!(implied_s_from_normalized_call(x, call), s, epsilon = 1e-9),
                "x={x}"
            );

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
}
