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
use unfold_math::norm_cdf_inv;
use unfold_math::norm_pdf;
use unfold_math::scaled_product;

use crate::OptionKind;

/// Analytic Black sensitivities in the selected hedge units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlackGreeks {
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    pub theta: f64,
    pub vanna: f64,
    pub volga: f64,
    pub premium_adjusted_delta: f64,
}

/// Market inputs held fixed across strikes at one maturity.
#[derive(Clone, Copy)]
pub struct BlackHedge {
    forward: f64,
    underlying: f64,
    multiplier: f64,
    discount: f64,
    rate: f64,
    yield_rate: f64,
}

impl BlackHedge {
    /// Hold the forward fixed. Use unit discount and zero rate for undiscounted Greeks.
    pub const fn forward(forward: f64, discount: f64, rate: f64) -> Self {
        Self {
            forward,
            underlying: forward,
            multiplier: discount,
            discount,
            rate,
            // Equal rates leave the forward unchanged as time passes.
            yield_rate: rate,
        }
    }

    /// Hold spot, the zero rate and the implied yield fixed.
    /// The delta multiplier is the prepaid forward divided by spot.
    pub fn spot(
        forward: f64,
        spot: f64,
        multiplier: f64,
        discount: f64,
        rate: f64,
        yield_rate: f64,
    ) -> Self {
        Self {
            forward,
            underlying: spot,
            multiplier,
            discount,
            rate,
            yield_rate,
        }
    }

    pub fn underlying(self) -> f64 {
        self.underlying
    }

    pub fn delta_multiplier(self) -> f64 {
        self.multiplier
    }

    /// Differentiate at a positive strike, maturity in years and annualized volatility.
    pub fn greeks(self, kind: OptionKind, strike: f64, t: f64, iv: f64) -> BlackGreeks {
        let forward = self.forward;
        let x = strike / forward;
        let sqrt_t = t.sqrt();
        let s = iv * sqrt_t;
        let terms = BlackTerms::from_ratio(x, s);
        let BlackTerms { d1, d2, .. } = terms;
        let eta = kind.sign();
        let phi = norm_pdf(d1);
        let delta = terms.forward_delta(kind);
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
        let q = self.yield_rate;
        let carry = if q != r {
            scaled_product(&[d, forward, q, delta], &[])
                - scaled_product(&[d, forward, r, adjusted], &[])
        } else if r == 0. {
            0.
        } else {
            // Strict IV can resolve widths below the pricing cutoff.
            let otm = terms.otm_price();
            scaled_product(&[d, forward, r, kind.intrinsic(1., x) + otm], &[])
        };
        BlackGreeks {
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

/// A normalized quote for Black inversion. Keep tiny OTM premiums in their native form.
#[derive(Clone, Copy)]
pub struct BlackInversion {
    x: f64,
    time_value: f64,
}

impl BlackInversion {
    /// Call divided by the discounted forward, at x = K/F.
    pub fn from_normalized_call(x: f64, call: f64) -> Self {
        Self::from_time_value(x, call - (1. - x).max(0.))
    }

    /// Normalized OTM premium. Going through a call can erase a tiny put entirely.
    pub fn from_time_value(x: f64, time_value: f64) -> Self {
        Self { x, time_value }
    }

    /// Normalized premium above intrinsic, before any rounding tolerance.
    pub fn time_value(self) -> f64 {
        self.time_value
    }

    /// Annualized volatility for a maturity in years.
    pub fn implied_vol(self, maturity: f64) -> f64 {
        if !maturity.is_finite() || maturity <= 0. {
            return f64::NAN;
        }
        self.width() / maturity.sqrt()
    }

    /// Implied standard deviation, allowing rounding at intrinsic value.
    /// Return NaN outside the usable price range or on failure to converge.
    pub fn width(self) -> f64 {
        let x = self.x;
        let target = self.time_value;
        if !(x.is_finite() && target.is_finite()) || x <= 0.0 {
            return f64::NAN;
        }

        let upper = x.min(1.);
        if (-1e-14..=0.0).contains(&target) {
            return 0.0;
        }

        if !(target > 0.0 && target < upper - INVERSION_MARGIN) {
            return f64::NAN;
        }

        let moneyness = Moneyness::from_ratio(x);
        let inflection = (2.0 * moneyness.k.abs()).sqrt();
        let mut lo = 0.0_f64;
        let mut hi = (inflection + 4.0).max(8.0);
        let mut best_abs_err = loop {
            let price = moneyness.terms(hi).otm_price();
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
            let terms = moneyness.terms(s);
            let price = terms.otm_price();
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
            let next = terms.propose_width(price, target);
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
}

/// Distinguish an invalid request from a valid but unrepresentable tail probability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaError {
    OutOfRange,
    Underflow,
}

/// A fixed signed Black delta as the total standard deviation varies.
#[derive(Debug, Clone, Copy)]
pub struct FixedDelta {
    d1: f64,
    minimum_ratio: f64,
}

impl FixedDelta {
    /// Invert a signed delta in units of the supplied positive hedge multiplier.
    pub fn from_signed(kind: OptionKind, delta: f64, multiplier: f64) -> Result<Self, DeltaError> {
        let call = kind == OptionKind::Call;
        let d = if call { delta } else { -delta };
        if !(multiplier.is_finite() && d > 0. && d < multiplier) {
            return Err(DeltaError::OutOfRange);
        }
        // Subtract before division to preserve the smaller tail near the bound.
        let complement = multiplier - d;
        if d == complement {
            return Ok(Self::from_d1(0.));
        }
        let tail = d.min(complement) / multiplier;
        if tail == 0. {
            return Err(DeltaError::Underflow);
        }
        let sign = if call == (d < complement) { 1. } else { -1. };
        Ok(Self::from_d1(sign * norm_cdf_inv(tail)))
    }

    /// Start from the normal coordinate when it is already known.
    pub fn from_d1(d1: f64) -> Self {
        let minimum_ratio = if d1 > 0. { (-0.5 * d1 * d1).exp() } else { 1. };
        Self { d1, minimum_ratio }
    }

    /// Width at which K/F is smallest on the nonnegative width axis.
    pub fn turn_width(self) -> f64 {
        self.d1.max(0.)
    }

    pub fn minimum_ratio(self) -> f64 {
        self.minimum_ratio
    }

    /// Log of K/F, even when K/F itself would overflow.
    pub fn log_moneyness(self, width: f64) -> f64 {
        width * (0.5 * width - self.d1)
    }

    /// Absolute d2 on either branch. At and above the forward the direct
    /// sum is nonnegative and retains d1 even if the minimum ratio rounds to one.
    pub fn abs_d2(self, x: f64) -> f64 {
        let turn = self.minimum_ratio;
        if self.d1 > 0. && x < 1. && x - turn < turn {
            // Avoid cancellation of d1² and 2 ln(x) near the minimum.
            (2. * ((x - turn) / turn).ln_1p()).sqrt()
        } else {
            self.d1.mul_add(self.d1, 2. * x.ln()).sqrt()
        }
    }

    /// OTM premium in forward units. The scaled tail remains usable even if K/F overflows.
    pub fn otm_price(self, s: f64) -> f64 {
        if s == 0. {
            return 0.;
        }

        let z = self.d1;
        let k = self.log_moneyness(s);
        let side = if k >= 0. {
            OptionKind::Call
        } else {
            OptionKind::Put
        };
        if let Some(price) = tail_price(side, z, s) {
            return price;
        }

        let scaled = 0.5 * (-0.5 * z * z).exp() * erfcx((s - z).abs() * FRAC_1_SQRT_2);
        if side == OptionKind::Call {
            norm_cdf(z) - scaled
        } else if s <= z {
            scaled - norm_cdf(-z)
        } else {
            k.exp() - scaled - norm_cdf(-z)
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

/// Call or put premium divided by the discounted forward, for x = K/F and total variance w.
#[inline]
pub fn normalized_price(kind: OptionKind, x: f64, w: f64) -> f64 {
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

    let time_value = BlackTerms::from_ratio(x, w.sqrt()).otm_price();
    (intrinsic + time_value).max(intrinsic)
}

/// Compute σ²T even when σ² alone overflows or underflows.
#[inline]
pub fn total_variance(sigma: f64, t: f64) -> f64 {
    scaled_product(&[sigma, sigma, t], &[])
}

/// Signed forward delta before discounting.
pub fn black_forward_delta(kind: OptionKind, x: f64, s: f64) -> f64 {
    BlackTerms::from_ratio(x, s).forward_delta(kind)
}

/// ∂c/∂σ = √T φ(d₁) for c = C / (D F), given width = σ√T.
#[inline]
pub fn normalized_vega(x: f64, width: f64, t: f64) -> f64 {
    if width * width <= MIN_VARIANCE || x <= 0.0 || t <= 0.0 {
        return 0.0;
    }

    let terms = BlackTerms::from_ratio(x, width);
    t.sqrt() * norm_pdf(terms.d1)
}

/// At or below this total variance the normalized price is intrinsic.
pub(crate) const MIN_VARIANCE: f64 = 1e-16;

/// Undiscounted forward delta and standard deviation sensitivity per unit forward.
pub(crate) fn delta_and_density(kind: OptionKind, x: f64, s: f64) -> (f64, f64) {
    let terms = BlackTerms::from_ratio(x, s);
    (terms.forward_delta(kind), norm_pdf(terms.d1))
}

const INVERSION_MARGIN: f64 = 1e-14;

/// Black coordinates for a strike-to-forward ratio and standard deviation.
struct BlackTerms {
    x: f64,
    // Recovering s as d1 - d2 can lose the entire width.
    s: f64,
    d1: f64,
    d2: f64,
}

impl BlackTerms {
    /// Build from x = K/F and s = σ√T.
    #[inline]
    fn from_ratio(x: f64, s: f64) -> Self {
        Moneyness::from_ratio(x).terms(s)
    }

    #[inline]
    fn forward_delta(&self, kind: OptionKind) -> f64 {
        let sign = kind.sign();
        sign * norm_cdf(sign * self.d1)
    }

    /// Time value for the out-of-the-money side, in forward units.
    #[inline]
    fn otm_price(&self) -> f64 {
        if self.x == 1. {
            // CDF(d1) - CDF(-d1) loses the entire ATM premium when the
            // standard deviation is smaller than machine precision.
            return libm::erf(self.d1 * FRAC_1_SQRT_2);
        }
        let side = if self.x > 1. {
            OptionKind::Call
        } else {
            OptionKind::Put
        };
        if let Some(price) = tail_price(side, self.d1, self.s) {
            return price;
        }
        match side {
            OptionKind::Call => norm_cdf(self.d1) - self.x * norm_cdf(self.d2),
            OptionKind::Put => self.x * norm_cdf(-self.d2) - norm_cdf(-self.d1),
        }
    }

    fn propose_width(&self, price: f64, target: f64) -> Option<f64> {
        let s = self.s;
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

/// Keep the ratio and its logarithm together across inversion steps.
struct Moneyness {
    x: f64,
    k: f64,
}

impl Moneyness {
    #[inline]
    fn from_ratio(x: f64) -> Self {
        Self { x, k: x.ln() }
    }

    #[inline]
    fn terms(&self, s: f64) -> BlackTerms {
        let d1 = -self.k / s + 0.5 * s;
        BlackTerms {
            x: self.x,
            s,
            d1,
            d2: d1 - s,
        }
    }
}

/// Factor out the density when subtracting rounded tails would lose precision.
#[inline]
fn tail_price(side: OptionKind, d1: f64, s: f64) -> Option<f64> {
    let a = match side {
        OptionKind::Call => -d1,
        OptionKind::Put => d1 - s,
    };
    if a >= 4. || s < 0.1 {
        let density = norm_pdf(d1);
        if density == 0. {
            return Some(0.);
        }
        return Some(density * mills_ratio_difference(a, s));
    }
    None
}

/// R(a) - R(a+s) for small s or large a, where R(a) = Phi(-a) / phi(a).
fn mills_ratio_difference(a: f64, s: f64) -> f64 {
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

    const FORWARD: BlackHedge = BlackHedge::forward(1., 1., 0.);

    fn hedges(r: f64, q: f64) -> [BlackHedge; 3] {
        let d = (-r).exp();
        [
            FORWARD,
            BlackHedge::forward(1., d, r),
            BlackHedge::spot(1., (q - r).exp(), (-q).exp(), d, r, q),
        ]
    }

    #[test]
    fn call_put_parity_holds_for_both_forward_and_spot_hedges() {
        let (r, q) = (-0.04_f64, -0.07_f64);
        let d = (-r).exp();
        let [forward, discounted, spot] = hedges(r, q);
        for (hedge, m, discount, rate, yield_rate) in [
            (forward, 1., 1., 0., 0.),
            (discounted, d, d, r, r),
            (spot, (-q).exp(), d, r, q),
        ] {
            for x in [0.7, 1., 1.3] {
                let c = hedge.greeks(OptionKind::Call, x, 1., 0.3);
                let p = hedge.greeks(OptionKind::Put, x, 1., 0.3);
                let carry = yield_rate - rate * x;
                assert!((c.delta - p.delta - m).abs() < 1e-15);
                assert!(
                    (c.premium_adjusted_delta - p.premium_adjusted_delta - m * x).abs() < 1e-15
                );
                assert!((c.theta - p.theta - discount * carry).abs() < 1e-15);
                assert_eq!(
                    (c.gamma, c.vega, c.vanna, c.volga),
                    (p.gamma, p.vega, p.vanna, p.volga)
                );
            }
        }
    }

    #[test]
    fn strict_width_below_the_pricing_cutoff_still_has_time_sensitivities() {
        let g = FORWARD.greeks(OptionKind::Call, 1., 1e-18, 0.5);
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
        let [_, discounted, spot] = hedges(r, q);
        for (kind, sign) in [(OptionKind::Call, 1.), (OptionKind::Put, -1.)] {
            let g = discounted.greeks(kind, 1., 1., s);
            assert!((g.theta / (d * phi * s) - (r - 0.5)).abs() < 1e-15);
            let g = spot.greeks(kind, 1., 1., s);
            let expected = 0.5 * d * (sign * (q - r) + (q + r - 1.) * phi * s);
            assert!((g.theta - expected).abs() < 1e-16);
        }
    }

    #[test]
    fn premium_adjustment_survives_an_underflowed_strike_probability() {
        let x = f64::MAX;
        let g = FORWARD.greeks(OptionKind::Call, x, 1., 25.);
        let d1 = 12.5 - x.ln() / 25.;
        let a = 25. - d1;
        assert_eq!(norm_cdf(-a), 0.);
        // Mills bounds for Phi(-a) / phi(a).
        let ratio = g.premium_adjusted_delta / norm_pdf(d1);
        assert!(a / (a * a + 1.) < ratio && ratio < 1. / a);
    }

    #[test]
    fn otm_price_preserves_width_when_the_coordinates_round_together() {
        // At two standard deviations, the leading premium per unit width
        // is the Gaussian excess E[(Z - 2)+]. The next correction is O(s).
        let s = f64::EPSILON / 2.;
        let expected = (-2_f64).exp() / (2. * PI).sqrt() - libm::erfc(SQRT_2);
        for x in [1. - 2. * s, 1. + 2. * s] {
            let price = BlackTerms::from_ratio(x, s).otm_price();
            assert_abs_diff_eq!(price / s, expected, epsilon = 1e-14);
        }
    }

    #[test]
    fn signed_delta_preserves_the_smaller_tail_before_division() {
        let m = 1.3_f64;
        let d = f64::from_bits(m.to_bits() - 1);
        let z = -norm_cdf_inv((m - d) / m);
        for (kind, sign) in [(OptionKind::Call, 1.), (OptionKind::Put, -1.)] {
            let target = FixedDelta::from_signed(kind, sign * d, m).unwrap();
            assert_eq!(target.log_moneyness(1.), 0.5 - sign * z);
            let middle = FixedDelta::from_signed(kind, sign * m / 2., m).unwrap();
            assert_eq!(middle.log_moneyness(1.), 0.5);
            for invalid in [0., -sign * d, sign * m] {
                assert_eq!(
                    FixedDelta::from_signed(kind, invalid, m).unwrap_err(),
                    DeltaError::OutOfRange
                );
            }
        }
        let tiny = f64::from_bits(1);
        assert_eq!(
            FixedDelta::from_signed(OptionKind::Call, tiny, 3.).unwrap_err(),
            DeltaError::Underflow
        );
        assert!(
            FixedDelta::from_signed(OptionKind::Call, tiny, 1.)
                .unwrap()
                .log_moneyness(1.)
                .is_finite()
        );
    }

    #[test]
    fn fixed_delta_retains_d2_when_the_minimum_ratio_rounds_to_one() {
        let d1 = 1e-9;
        let fixed = FixedDelta::from_d1(d1);
        assert_eq!(fixed.abs_d2(1.), d1);
        let above = 1. + f64::EPSILON;
        let expected = d1.hypot((2. * f64::EPSILON.ln_1p()).sqrt());
        assert_abs_diff_eq!(
            fixed.abs_d2(above),
            expected,
            epsilon = expected * f64::EPSILON
        );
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
            let price = FixedDelta::from_d1(z).otm_price(s);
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
        assert_eq!(
            BlackInversion::from_normalized_call(0.5, 0.5 - 1e-15).width(),
            0.0
        );
        assert!(
            BlackInversion::from_normalized_call(0.5, 0.49)
                .width()
                .is_nan()
        );
        assert!(
            BlackInversion::from_normalized_call(1.2, 1.0)
                .width()
                .is_nan()
        );
        assert!(
            BlackInversion::from_normalized_call(0.0, 1.0)
                .width()
                .is_nan()
        );
    }

    #[test]
    fn inversion_expands_the_initial_bracket_near_the_call_limit() {
        let target = reference_call(1., 10.);
        assert_abs_diff_eq!(
            BlackInversion::from_time_value(1., target).width(),
            10.,
            epsilon = 1e-9
        );
    }

    #[test]
    fn inversion_validates_inputs_before_allowing_intrinsic_rounding() {
        for x in [f64::NAN, 0., -1., f64::INFINITY, f64::NEG_INFINITY] {
            for target in [-1e-15, 0., 1e-4] {
                assert!(BlackInversion::from_time_value(x, target).width().is_nan());
            }
        }
        for target in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(BlackInversion::from_time_value(1., target).width().is_nan());
        }
        for t in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0., -1.] {
            assert!(
                BlackInversion::from_normalized_call(1., 0.1)
                    .implied_vol(t)
                    .is_nan()
            );
        }
        assert_eq!(BlackInversion::from_time_value(1., 0.).width(), 0.);
    }

    #[test]
    fn inversion_preserves_tiny_time_values_on_either_wing_and_at_the_forward() {
        for target in [1e-12, 1e-20, 1e-30, 1e-31, 1e-50, 1e-100, 1e-250] {
            for x in [1., 1.25, 2., 0.5, 0.8] {
                let s = BlackInversion::from_time_value(x, target).width();
                let price = BlackTerms::from_ratio(x, s).otm_price();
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
        assert_eq!(normalized_price(OptionKind::Call, 2., f64::INFINITY), 1.);
        let put = |x, sigma| black_price(OptionKind::Put, 1., x, 1., sigma, 1.);
        assert_eq!(put(2., f64::INFINITY), 2.);
        assert!(put(2., f64::NAN).is_nan());
        assert!(normalized_price(OptionKind::Call, 2., f64::NAN).is_nan());
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(normalized_price(OptionKind::Call, x, 0.).is_nan());
            assert!(put(x, 1.).is_nan());
        }
        for w in [f64::NEG_INFINITY, -1., 0., MIN_VARIANCE] {
            assert_eq!(normalized_price(OptionKind::Call, 0.5, w), 0.5);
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
                    let c = normalized_price(OptionKind::Call, x, s * s);
                    let s_inv = BlackInversion::from_normalized_call(x, c).width();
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
                abs_diff_eq!(
                    normalized_price(OptionKind::Call, x, s * s),
                    call,
                    epsilon = 1e-12
                ),
                "x={x}"
            );
            let implied = BlackInversion::from_normalized_call(x, call).width();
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
                abs_diff_eq!(normalized_vega(x, s, t), slope, epsilon = 1e-8),
                "x={x}"
            );
        }
    }

    #[test]
    fn vega_uses_the_pricing_cutoff_in_variance_units() {
        let below = 1e-8_f64.next_down();
        let above = 1e-8_f64.next_up();
        assert_eq!(normalized_vega(1., below, 1.), 0.);
        assert_abs_diff_eq!(
            normalized_vega(1., above, 1.),
            1. / (2. * PI).sqrt(),
            epsilon = 1e-15
        );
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
