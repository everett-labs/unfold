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

//! Products and log ratios across extreme floating-point scales.

use std::f64::consts::LN_2;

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

/// Divide before taking logs so a common scale factor cancels.
/// For extreme ratios, keep the powers of two outside the division.
pub fn log_ratio(numerator: f64, denominator: f64) -> f64 {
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
    fn scaled_product_recovers_after_overflow_and_underflow() {
        let tiny = f64::from_bits(1);
        let large = f64::MAX;
        assert_eq!(scaled_product(&[large, 2.], &[large]), 2.);
        assert_eq!(scaled_product(&[tiny, -0.5], &[tiny]), -0.5);
        assert_eq!(scaled_product(&[1.], &[tiny, large]), 1. / (tiny * large));
        assert_eq!(scaled_product(&[large, large, 0.], &[]), 0.);
    }
}
