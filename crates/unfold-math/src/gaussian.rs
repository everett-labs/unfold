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

//! Standard normal density, probabilities, quantiles and scaled complementary error function.

use std::f64::consts::FRAC_1_SQRT_2;
use std::f64::consts::PI;

/// Standard normal probability density function `phi(x)`.
#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Standard normal cumulative distribution function Φ(x).
#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * FRAC_1_SQRT_2)
}

/// Scaled complementary error function for nonnegative arguments.
pub fn erfcx(x: f64) -> f64 {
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
pub fn norm_cdf_inv(p: f64) -> f64 {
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

const INV_SQRT_2PI: f64 = 0.3989422804014327; // 1 / sqrt(2 * pi)

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_erfc_preserves_relative_accuracy_into_the_asymptotic_tail() {
        assert!((erfcx(3.) / 0.17900115118138996 - 1.).abs() < 5e-16);
        assert!((erfcx(1e150) / 5.641895835477563e-151 - 1.).abs() < 5e-16);
        assert!(erfcx(f64::MAX) > 0.);
    }

    #[test]
    fn normal_quantile_resolves_central_and_subnormal_probabilities() {
        let p = f64::from_bits(0.5_f64.to_bits() - 1);
        // The first neglected term of the inverse CDF is cubic in p - 1/2.
        let expected = (p - 0.5) * (2. * PI).sqrt();
        assert!((norm_cdf_inv(p) / expected - 1.).abs() <= f64::EPSILON);
        for p in [0.9, 0.5, 0.1, 1e-50, 1e-300, 1e-315, f64::from_bits(1)] {
            let z = norm_cdf_inv(p);
            assert!((norm_cdf(z) / p - 1.).abs() < 5e-13, "p={p}, z={z}");
        }
    }
}
