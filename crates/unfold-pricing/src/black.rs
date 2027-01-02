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

//! Black-76 in forward units. Use x = K/F, k = ln(x), width = σ√T, variance = width².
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
use crate::OptionKind::Call;
use crate::OptionKind::Put;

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

/// Call or put premium divided by the discounted forward, for x = K/F and total variance σ²T.
#[inline]
pub fn normalized_price(kind: OptionKind, x: f64, variance: f64) -> f64 {
    if !x.is_finite() || variance.is_nan() {
        return f64::NAN;
    }

    let intrinsic = kind.intrinsic(1.0, x);
    if variance <= MIN_VARIANCE || x <= 0.0 {
        return intrinsic;
    }
    if variance.is_infinite() {
        return match kind {
            Call => 1.0,
            Put => x,
        };
    }

    let time_value = BlackTerms::from_ratio(x, variance.sqrt()).otm_price();
    (intrinsic + time_value).max(intrinsic)
}

/// Compute σ²T even when σ² alone overflows or underflows.
#[inline]
pub fn total_variance(sigma: f64, t: f64) -> f64 {
    scaled_product(&[sigma, sigma, t], &[])
}

/// Signed forward delta before discounting, given width = σ√T.
pub fn black_forward_delta(kind: OptionKind, x: f64, width: f64) -> f64 {
    BlackTerms::from_ratio(x, width).forward_delta(kind)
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
            let exhausted = midpoint == lo || midpoint == hi;
            let settled = hi - lo <= 1e-11 * s || next == Some(s);

            if exhausted || (settled && error.abs() <= tolerance) {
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
        let call = kind == Call;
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

    /// OTM premium in forward units. Keep the calculation in log moneyness because
    /// reconstructing K/F from a fixed delta can overflow.
    pub fn otm_price(self, width: f64) -> f64 {
        if width == 0. {
            return 0.;
        }

        let d1 = self.d1;
        let k = self.log_moneyness(width);
        let side = if k >= 0. { Call } else { Put };

        if let Some(price) = tail_price(side, d1, width) {
            return price;
        }

        let tail = scaled_strike_tail(d1, d1 - width);
        match side {
            Call => norm_cdf(d1) - tail,
            Put if width <= d1 => tail - norm_cdf(-d1),
            Put => k.exp() - tail - norm_cdf(-d1),
        }
    }
}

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
        let phi = norm_pdf(d1);

        let delta = terms.forward_delta(kind);
        let adjusted = terms.premium_adjusted_delta(kind);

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

/// At or below this total variance the normalized price is intrinsic.
pub(crate) const MIN_VARIANCE: f64 = 1e-16;

/// Undiscounted forward delta and standard deviation sensitivity per unit forward.
pub(crate) fn delta_and_density(kind: OptionKind, x: f64, width: f64) -> (f64, f64) {
    let terms = BlackTerms::from_ratio(x, width);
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
        match kind {
            Call => norm_cdf(self.d1),
            Put => -norm_cdf(-self.d1),
        }
    }

    fn premium_adjusted_delta(&self, kind: OptionKind) -> f64 {
        let sign = kind.sign();
        let tail = if sign * self.d2 <= 0. {
            scaled_strike_tail(self.d1, self.d2)
        } else {
            self.x * norm_cdf(sign * self.d2)
        };
        sign * tail
    }

    /// Time value for the out-of-the-money side, in forward units.
    #[inline]
    fn otm_price(&self) -> f64 {
        let Self { x, s, d1, d2 } = *self;
        if x == 1. {
            // Subtracting two rounded CDFs can erase the entire ATM premium.
            return libm::erf(d1 * FRAC_1_SQRT_2);
        }

        let side = if x > 1. { Call } else { Put };
        if let Some(price) = tail_price(side, d1, s) {
            return price;
        }

        match side {
            Call => norm_cdf(d1) - x * norm_cdf(d2),
            Put => x * norm_cdf(-d2) - norm_cdf(-d1),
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

/// x Φ(−|d₂|). Use x φ(d₂) = φ(d₁) before the tail can underflow.
#[inline]
fn scaled_strike_tail(d1: f64, d2: f64) -> f64 {
    0.5 * (-0.5 * d1 * d1).exp() * erfcx(d2.abs() * FRAC_1_SQRT_2)
}

/// Factor out the density when subtracting rounded tails would lose precision.
#[inline]
fn tail_price(side: OptionKind, d1: f64, s: f64) -> Option<f64> {
    let a = match side {
        Call => -d1,
        Put => d1 - s,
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
mod tests;
