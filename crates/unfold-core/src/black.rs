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

//! Exact Black-76 pricing, Greeks, and safeguarded Halley/Newton implied volatility inversion.

use std::f64::consts::FRAC_1_SQRT_2;
use std::f64::consts::PI;

const INV_SQRT_2PI: f64 = 0.3989422804014327; // 1 / sqrt(2 * pi)

/// Standard normal probability density function `phi(x)`.
#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Standard normal cumulative distribution function `Phi(x)` accurate to ~1e-15 across tails.
#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * FRAC_1_SQRT_2)
}

/// Normalized Black-76 call price `c(x, w) = C / (D * F)` where `x = K / F` and `w = sigma^2 * T`.
#[inline]
pub fn normalized_call_from_w(x: f64, w: f64) -> f64 {
    let intrinsic = (1.0 - x).max(0.0);
    if w <= 1e-16 || x <= 0.0 {
        return intrinsic;
    }
    let s = w.sqrt();
    let k = x.ln();
    let d1 = -k / s + 0.5 * s;
    let d2 = d1 - s;
    let val = if x >= 1.0 {
        norm_cdf(d1) - x * norm_cdf(d2)
    } else {
        let otm_put = x * norm_cdf(-d2) - norm_cdf(-d1);
        (1.0 - x) + otm_put
    };
    val.max(intrinsic)
}

/// Normalized Black-76 put price `p(x, w) = P / (D * F) = c(x, w) + x - 1`.
#[inline]
pub fn normalized_put_from_w(x: f64, w: f64) -> f64 {
    let intrinsic = (x - 1.0).max(0.0);
    if w <= 1e-16 || x <= 0.0 {
        return intrinsic;
    }
    let s = w.sqrt();
    let k = x.ln();
    let d1 = -k / s + 0.5 * s;
    let d2 = d1 - s;
    let val = if x <= 1.0 {
        x * norm_cdf(-d2) - norm_cdf(-d1)
    } else {
        let otm_call = norm_cdf(d1) - x * norm_cdf(d2);
        (x - 1.0) + otm_call
    };
    val.max(intrinsic)
}

/// `dc / d(sigma) = sqrt(T) * phi(d1)` for normalized call price `c = C / (D * F)`.
#[inline]
pub fn normalized_vega_sigma(x: f64, w: f64, t: f64) -> f64 {
    if w <= 1e-16 || x <= 0.0 || t <= 0.0 {
        return 0.0;
    }
    let s = w.sqrt();
    let d1 = -x.ln() / s + 0.5 * s;
    t.sqrt() * norm_pdf(d1)
}

/// `dc / ds` where `s = sqrt(w) = sigma * sqrt(T)`.
#[inline]
pub fn normalized_vega_s(x: f64, s: f64) -> f64 {
    if s <= 1e-12 || x <= 0.0 {
        return 0.0;
    }
    let d1 = -x.ln() / s + 0.5 * s;
    norm_pdf(d1)
}

/// Black-76 European option price: `D * F * c(K/F, sigma^2 T)` (or put).
#[inline]
pub fn black_price(f: f64, k: f64, t: f64, sigma: f64, d: f64, is_call: bool) -> f64 {
    let x = k / f;
    let w = sigma * sigma * t;
    let norm = if is_call {
        normalized_call_from_w(x, w)
    } else {
        normalized_put_from_w(x, w)
    };
    d * f * norm
}

/// Exact scalar inversion of normalized call price `c(x, s^2) -> s = sigma * sqrt(T)`.
///
/// Uses OTM time-value coordinates + safeguarded Halley/log-Newton + bisection fallback.
/// Returns `f64::NAN` if `c` violates static arbitrage bounds `(1 - x)^+ <= c < 1`.
pub fn implied_s_from_normalized_call(x: f64, c: f64) -> f64 {
    if !(x.is_finite() && c.is_finite()) || x <= 0.0 {
        return f64::NAN;
    }
    let is_otm_call = x >= 1.0;
    let tv = if is_otm_call { c } else { c - (1.0 - x) };
    let upper = if is_otm_call { 1.0 } else { x };

    if (-1e-14..=0.0).contains(&tv) {
        return 0.0;
    }
    if !(tv > 0.0 && tv < upper - 1e-14) {
        return f64::NAN;
    }

    let kv = x.ln();
    let abs_k = kv.abs();

    let mut lo = 1e-10_f64;
    let mut hi = ((2.0 * abs_k).sqrt() + 4.0).max(8.0);

    for _ in 0..10 {
        let d1 = -kv / hi + 0.5 * hi;
        let d2 = d1 - hi;
        let val_hi = if is_otm_call {
            norm_cdf(d1) - x * norm_cdf(d2)
        } else {
            x * norm_cdf(-d2) - norm_cdf(-d1)
        };
        if val_hi >= tv {
            break;
        }
        hi *= 2.0;
    }

    let s0 = (2.0 * abs_k).sqrt().max((2.0 * PI).sqrt() * tv / x.sqrt());
    let mut s = s0.clamp(lo * 1.1, hi * 0.9);

    for _ in 0..32 {
        let d1 = -kv / s + 0.5 * s;
        let d2 = d1 - s;
        let val = if is_otm_call {
            norm_cdf(d1) - x * norm_cdf(d2)
        } else {
            x * norm_cdf(-d2) - norm_cdf(-d1)
        };
        let diff = val - tv;
        if diff < 0.0 {
            lo = lo.max(s);
        } else {
            hi = hi.min(s);
        }

        if diff.abs() / tv.max(1e-30) < 1e-12 && (hi - lo) < 1e-11 {
            break;
        }

        let vega = norm_pdf(d1);
        let s_new = if vega > 1e-14 && val > 1e-12 {
            let nr = diff / vega;
            let halley_denom = 1.0 - 0.5 * nr * (d1 * d2 / s);
            let step = if halley_denom.abs() > 0.2 {
                nr / halley_denom
            } else {
                nr
            };
            s - step
        } else if val > 1e-300 && vega > 1e-300 {
            let step = (val.ln() - tv.ln()) * (val / vega);
            s - step
        } else {
            0.5 * (lo + hi)
        };

        if s_new <= lo || s_new >= hi || !s_new.is_finite() {
            s = 0.5 * (lo + hi);
        } else {
            s = s_new;
        }
    }
    s
}

/// Invert normalized call price `c(x, sigma^2 T) -> annualized implied volatility sigma`.
#[inline]
pub fn implied_vol_from_normalized_call(x: f64, c: f64, t: f64) -> f64 {
    if t <= 0.0 {
        return f64::NAN;
    }
    implied_s_from_normalized_call(x, c) / t.sqrt()
}

/// Clamped 1D linear interpolation.
#[inline]
pub fn interp_clamped(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    debug_assert_eq!(n, fp.len());
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 || x <= xp[0] {
        return fp[0];
    }
    if x >= xp[n - 1] {
        return fp[n - 1];
    }
    // Binary search for largest i such that xp[i] <= x
    let idx = xp.partition_point(|&v| v <= x).saturating_sub(1).min(n - 2);
    let dx = xp[idx + 1] - xp[idx];
    if dx <= 0.0 {
        return fp[idx];
    }
    let u = (x - xp[idx]) / dx;
    fp[idx] + u * (fp[idx + 1] - fp[idx])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_black_iv_roundtrip_extreme() {
        for &x in &[0.35, 0.7, 0.99, 1.0, 1.01, 1.5, 2.5, 5.0] {
            for &s in &[0.01, 0.05, 0.25, 0.8, 2.2] {
                let c = normalized_call_from_w(x, s * s);
                let tv = if x >= 1.0 { c } else { c - (1.0 - x) };
                if tv > 1e-13 {
                    let s_inv = implied_s_from_normalized_call(x, c);
                    assert!((s_inv - s).abs() < 1e-9, "x={x} s={s} c={c} s_inv={s_inv}");
                }
            }
        }
    }
}
