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

//! Products, log ratios and exact power-of-two scaling across extreme floating-point scales.

use std::f64::consts::LN_2;

/// Exact power-of-two scale factor `2^shift` for dimensionless coordinate arithmetic.
///
/// Multiplying or dividing by `2^shift` adjusts only the IEEE-754 exponent, preserving
/// every mantissa bit on normal inputs while keeping extreme magnitudes near `O(1)` so
/// intermediate products cannot overflow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinaryScale {
    shift: i32,
}

impl BinaryScale {
    /// Unit scale (`2^0 = 1.0`).
    pub const ONE: Self = Self { shift: 0 };

    /// Choose `2^e` so `value / 2^e` lies in `[0.5, 1.0)`, falling back to `Self::ONE`
    /// when `value` is not finite and strictly positive.
    pub fn from_positive(value: f64) -> Self {
        if value.is_finite() && value > 0.0 {
            let (_, shift) = libm::frexp(value);
            Self { shift }
        } else {
            Self::ONE
        }
    }

    /// Choose `2^e` from the largest finite positive value in `values`.
    pub fn from_max(values: impl IntoIterator<Item = f64>) -> Self {
        let peak = values
            .into_iter()
            .filter(|v| v.is_finite() && *v > 0.0)
            .fold(0.0_f64, f64::max);
        Self::from_positive(peak)
    }

    /// Divide `value` by `2^shift` without mantissa rounding on normal outputs.
    #[inline]
    pub fn normalize(self, value: f64) -> f64 {
        libm::scalbn(value, -self.shift)
    }

    /// Multiply `value` by `2^shift` without mantissa rounding on normal outputs.
    #[inline]
    pub fn denormalize(self, value: f64) -> f64 {
        libm::scalbn(value, self.shift)
    }

    /// Compute `(value * 2^shift) / divisor` for finite positive `divisor`, avoiding
    /// intermediate overflow or subnormal loss when `self` and `divisor` differ widely.
    #[inline]
    pub fn div_by(self, value: f64, divisor: f64) -> f64 {
        let ratio = self.normalize(divisor);
        if ratio.is_normal() {
            return value / ratio;
        }
        if value == 0.0 && divisor.is_finite() && divisor > 0.0 {
            return 0.0;
        }
        let (vm, ve) = libm::frexp(value);
        let (dm, de) = libm::frexp(divisor);
        let exponent = (i64::from(self.shift) + i64::from(ve) - i64::from(de))
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        libm::scalbn(vm / dm, exponent)
    }
}

/// Clamp `value` into `[low, high]` without panicking on inverted or `NaN` bounds.
/// Returns `NaN` when any operand is `NaN` or `low > high`.
#[inline]
pub fn clamp_to(value: f64, low: f64, high: f64) -> f64 {
    if value.is_nan() || low.is_nan() || high.is_nan() || low > high {
        return f64::NAN;
    }
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

/// Keep the ordinary arithmetic path for typical scales. If an intermediate
/// leaves the normal range, combine binary exponents before rounding to f64.
pub fn scaled_product(numerators: &[f64], denominators: &[f64]) -> f64 {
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
    let mut exponent = 0_i64;
    for &factor in numerators {
        let (m, e) = libm::frexp(factor);
        let (f, shift) = libm::frexp(fraction * m);
        fraction = f;
        exponent += i64::from(e + shift);
    }
    for &factor in denominators {
        let (m, e) = libm::frexp(factor);
        let (f, shift) = libm::frexp(fraction / m);
        fraction = f;
        exponent += i64::from(shift - e);
    }
    let exponent = exponent.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    libm::scalbn(fraction, exponent)
}

/// Divide before taking logs so a common scale factor cancels.
/// For extreme ratios, keep the powers of two outside the division.
pub fn log_ratio(numerator: f64, denominator: f64) -> f64 {
    if numerator > 0.0 && denominator > 0.0 && numerator.is_finite() && denominator.is_finite() {
        let diff = numerator - denominator;
        if diff.abs() <= 0.5 * denominator {
            return (diff / denominator).ln_1p();
        }
    }
    let ratio = numerator / denominator;
    if ratio.is_normal() {
        return ratio.ln();
    }
    let (n, i) = libm::frexp(numerator);
    let (d, j) = libm::frexp(denominator);
    f64::from(i - j).mul_add(LN_2, (n / d).ln())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_ratio_preserves_relative_changes_near_unity() {
        for (a, b) in [(2.0_f64, 1.9999999999999998), (100.00000000000001, 100.0)] {
            for (n, d) in [(a, b), (b, a)] {
                let expected = ((n - d) / d).ln_1p();
                assert!((log_ratio(n, d) - expected).abs() <= f64::EPSILON * expected.abs());
            }
        }
    }

    #[test]
    fn scaled_product_normalizes_long_products_and_quotients() {
        assert_eq!(scaled_product(&[0.5; 1075], &[0.5; 1075]), 1.0);
        assert_eq!(scaled_product(&[], &[2.0; 1024]), f64::MIN_POSITIVE / 4.0);
    }

    #[test]
    fn clamp_to_propagates_nan_and_inverted_bounds_without_panicking() {
        assert_eq!(clamp_to(0.5, 0.0, 1.0), 0.5);
        assert_eq!(clamp_to(-1.0, 0.0, 1.0), 0.0);
        assert_eq!(clamp_to(2.0, 0.0, 1.0), 1.0);
        assert!(clamp_to(0.5, 2.0, 1.0).is_nan());
        assert!(clamp_to(f64::NAN, 0.0, 1.0).is_nan());
        assert!(clamp_to(0.5, f64::NAN, 1.0).is_nan());
        assert!(clamp_to(0.5, 0.0, f64::NAN).is_nan());
    }

    #[test]
    fn binary_scale_preserves_mantissa_and_handles_extreme_exponents() {
        for value in [
            f64::MIN_POSITIVE / 16.0,
            1e-295,
            0.375,
            5_825.125,
            1e15,
            1e295,
            f64::MAX,
        ] {
            let scale = BinaryScale::from_positive(value);
            let normalized = scale.normalize(value);
            assert!(
                (0.5..1.0).contains(&normalized),
                "value={value:e} normalized={normalized}"
            );
            assert_eq!(scale.denormalize(normalized), value);
        }
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(BinaryScale::from_positive(invalid), BinaryScale::ONE);
        }
        let scale = BinaryScale::from_max([0.0, -5.0, f64::NAN, 1e-10, 1e295]);
        assert!((0.5..1.0).contains(&scale.normalize(1e295)));
        // Subnormal reciprocal and extreme scale-to-divisor ratio avoid intermediate overflow.
        let tiny = f64::from_bits(1) * 2_f64.powi(74);
        let tiny_scale = BinaryScale::from_positive(tiny);
        assert_eq!(
            tiny_scale.div_by(tiny_scale.normalize(tiny), f64::from_bits(1)),
            2_f64.powi(74)
        );
        let huge_scale = BinaryScale::from_positive(f64::MAX);
        assert_eq!(huge_scale.div_by(1.5, 2.0), huge_scale.denormalize(0.75));
    }

    #[test]
    fn scaled_product_recovers_after_overflow_and_underflow() {
        let tiny = f64::from_bits(1);
        let large = f64::MAX;
        assert_eq!(scaled_product(&[large, 2.], &[large]), 2.);
        assert_eq!(scaled_product(&[tiny, -0.5], &[tiny]), -0.5);
        assert_eq!(scaled_product(&[1.], &[tiny, large]), 1. / (tiny * large));
        assert_eq!(scaled_product(&[large, large, 0.], &[]), 0.);
    }
}
