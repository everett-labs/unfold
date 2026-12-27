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

//! Invert signed Black delta by matching OTM prices at fixed d1.

use exn::bail;

use super::Expiry;
use crate::OptionKind;
use crate::OptionKind::Call;
use crate::Result;
use crate::UnfoldError;
use crate::black;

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

/// One resolved smile point in Delta coordinates.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct DeltaPoint {
    pub basis: DeltaBasis,
    /// Strike in contract strike units.
    pub strike: f64,
    /// Strict annualized Black-76 IV at `strike`.
    pub iv: f64,
    /// Achieved signed Black delta recomputed at `(strike, iv)` under `basis`.
    pub delta: f64,
}

impl DeltaBasis {
    fn multiplier(self, e: Expiry<'_>) -> Result<f64> {
        let spec = e.surface.spec();
        let spot = e.surface.carry().spot();
        let m = match self {
            Self::Forward => Some(1.),
            Self::DiscountedForward if spec.is_inverse() => None,
            Self::DiscountedForward if spec.is_futures_style_margin() => Some(1.),
            Self::DiscountedForward => e.discount_factor(),
            Self::Spot if spec.is_inverse() || spec.is_futures() => None,
            Self::Spot => e.prepaid_forward().zip(spot).map(|(a, s)| a / s),
        };
        let Some(m) = m else {
            bail!(UnfoldError::invalid_input("unsupported delta basis"));
        };
        crate::validation::positive("delta multiplier", m)?;
        Ok(m)
    }
}

fn fixed_d1(kind: OptionKind, delta: f64, m: f64) -> Result<Option<f64>> {
    let d = if kind == Call { delta } else { -delta };
    if !(d > 0. && d < m) {
        bail!(UnfoldError::invalid_input("invalid signed delta"));
    }
    if d == m - d {
        return Ok(Some(0.));
    }
    // Subtract before division to preserve the smaller tail near the bound.
    let tail = d.min(m - d) / m;
    let lower = (kind == Call) == (d <= m - d);
    let sign = if lower { 1. } else { -1. };
    Ok((tail > 0.).then(|| sign * black::norm_cdf_inv(tail)))
}

fn log_ratio(z: f64, s: f64) -> f64 {
    s * (0.5 * s - z)
}

fn representable(f: f64, strike: f64) -> bool {
    let x = strike / f;
    strike > 0. && strike.is_finite() && x > 0. && x.is_finite()
}

// Nonnegative floats have ordered bits. Return the last valid float toward b.
fn bisect(a: f64, b: f64, valid: impl Fn(f64) -> bool) -> f64 {
    let (mut a, mut b) = (a.to_bits(), b.to_bits());
    while a.abs_diff(b) > 1 {
        let mid = (a + b) / 2;
        let inside = valid(f64::from_bits(mid));
        (a, b) = if inside { (mid, b) } else { (a, mid) };
    }
    f64::from_bits(a)
}

fn intervals(f: f64, z: f64) -> Vec<(f64, f64)> {
    // |z| < 39 even for subnormal tails, so k(128) > 1024.
    let max = bisect(0., 1024., |k| representable(f, f * k.exp()));
    let end = bisect(0., 128., |s| log_ratio(z, s) <= max);
    if z > 0. {
        let min = -bisect(0., 1024., |k| representable(f, f * (-k).exp()));
        let valid = |s| log_ratio(z, s) >= min;
        if !valid(z) {
            return vec![(0., bisect(0., z, valid)), (bisect(end, z, valid), end)];
        }
    }
    vec![(0., end)]
}

struct Query<'a> {
    e: Expiry<'a>,
    z: f64,
}

// Adjacent s endpoints (equal for an exact root), optional join ratio, upward jump.
struct Candidate(f64, f64, Option<f64>, bool);

impl Query<'_> {
    // A join ratio marks the first float after a join, even if another cut coincides.
    fn cuts(&self, a: f64, b: f64) -> Vec<(f64, Option<f64>)> {
        let (e, z) = (self.e, self.z);
        let turn = z.clamp(a, b);
        let hint = e.atm_iv().unwrap_or_default() * e.maturity().sqrt();
        let mut cuts = Vec::from([a, turn, 2. * z, hint, b].map(|s| (s, None)));
        let grid = e.surface.curve(e.index).breaks();
        for join in [grid[0], grid[grid.len() - 1]] {
            let below = |s| {
                let x = log_ratio(z, s).exp();
                if join < 1. { x < join } else { x <= join }
            };
            for (lo, hi) in [(a, turn), (turn, b)] {
                let side = below(lo);
                if below(hi) != side {
                    let s = bisect(lo, hi, |s| below(s) == side);
                    cuts.extend([(s, None), (f64::from_bits(s.to_bits() + 1), Some(join))]);
                }
            }
        }
        cuts.retain(|&(s, _)| a <= s && s <= b);
        cuts.sort_by_key(|(s, join)| (s.to_bits(), join.is_none()));
        cuts.dedup_by(|x, y| x.0 == y.0);
        cuts
    }

    fn price(&self, x: f64) -> f64 {
        // Match strict IV, including loss of put time value in the rounded full call.
        let call = self.e.surface.curve(self.e.index).call(x);
        (call - (1. - x).max(0.)).max(0.)
    }

    fn candidates(&self) -> Result<Vec<Candidate>> {
        let black = |s| black::black_otm_price_at_fixed_d1(self.z, s);
        let residual = |s| black(s) - self.price(log_ratio(self.z, s).exp());
        let mut roots = Vec::new();
        for (a, b) in intervals(self.e.forward(), self.z) {
            let (mut lo, mut left) = (a, 0.);
            for (hi, join) in self.cuts(a, b) {
                let right = residual(hi);
                if !right.is_finite() {
                    bail!(UnfoldError::solver_failure("nonfinite delta residual"));
                }
                let crosses = left < 0. && right > 0.;
                let near = join.is_some_and(|j| {
                    let curve = self.e.surface.curve(self.e.index);
                    let intrinsic = (1. - j).max(0.);
                    let wing = if j < 1. { curve.put } else { curve.right };
                    let call = intrinsic + self.e.surface.resolve_zero(wing);
                    let mut limits = [self.price(j), (call - intrinsic).max(0.)];
                    if (hi <= self.z) != (j < 1.) {
                        limits.reverse();
                    }
                    // Bound Black rounding and cancellation of the intrinsic value on either side.
                    let [before, after] = limits;
                    let pad = |p| f64::EPSILON * (32. * p + 2. * intrinsic);
                    (left <= pad(before) && black(hi) >= before - pad(before))
                        || (black(lo) <= after + pad(after) && right >= -pad(after))
                });
                if crosses || near {
                    let s_lo = bisect(lo, hi, |s| residual(s) <= 0.);
                    let s_hi = f64::from_bits(s_lo.to_bits() + 1);
                    roots.push(Candidate(s_lo, s_hi, join, crosses && join.is_some()));
                }
                if hi > 0. && right == 0. {
                    roots.push(Candidate(hi, hi, None, false));
                }
                (lo, left) = (hi, right);
            }
        }
        Ok(roots)
    }
}

pub(super) fn resolve(
    e: Expiry<'_>,
    kind: OptionKind,
    target: f64,
    basis: DeltaBasis,
) -> Result<Option<DeltaPoint>> {
    let m = basis.multiplier(e)?;
    let Some(z) = fixed_d1(kind, target, m)? else {
        return Ok(None);
    };
    let candidates = Query { e, z }.candidates()?;
    let (f, sqrt_t) = (e.forward(), e.maturity().sqrt());
    let d = target.abs();
    let tolerance = 1e-9_f64.min(1e-5 * d.min(m - d));
    let grid = e.surface.curve(e.index).breaks();
    let joins = [grid[0], grid[grid.len() - 1]].map(|x| (f * x).to_bits());
    // For deltas indistinguishable at rounding precision, prefer the closest join strike.
    let rank = |p: DeltaPoint| {
        let [a, b] = joins.map(|k| k.abs_diff(p.strike.to_bits()));
        let floor = tolerance.min(16. * f64::EPSILON * d);
        let err = (p.delta - target).abs();
        (err.max(floor), a.min(b).min(33), err)
    };
    let delta_at = |k: f64, iv: f64| m * black::black_forward_delta(kind, k / f, iv * sqrt_t);
    let mut failed = false;
    let mut verify = |Candidate(s_lo, s_hi, join, upward_jump)| -> Result<Option<DeltaPoint>> {
        // Adjacent s values can map many strike ULPs apart on either side of a join.
        let [a, b] = [s_lo, s_hi].map(|s| log_ratio(z, s).exp());
        let mut centers = [a, b, join.unwrap_or(a)].map(|x| (f * x).to_bits());
        centers.sort_unstable();
        let mut probes = Vec::new();
        for k in centers {
            probes.extend((-2..=2).filter_map(|i| k.checked_add_signed(i)));
        }
        // Signed delta decreases with strike on each continuous branch.
        'pairs: for pair in centers.windows(2) {
            let (mut lo, mut hi) = (pair[0], pair[1]);
            if hi - lo <= 32 {
                probes.extend(lo..=hi);
                continue;
            }
            let lo_has_iv = e.iv(f64::from_bits(lo))?.is_some();
            let hi_has_iv = e.iv(f64::from_bits(hi))?.is_some();
            while hi - lo > 32 {
                let mid = (lo + hi) / 2;
                let k = f64::from_bits(mid);
                let right = match e.iv(k)? {
                    Some(iv) => delta_at(k, iv) > target,
                    None if lo_has_iv != hi_has_iv => hi_has_iv,
                    None => continue 'pairs, // No direction to follow. Keep the endpoint probes.
                };
                (lo, hi) = if right { (mid, hi) } else { (lo, mid) };
            }
            probes.extend(lo.saturating_sub(2)..=hi.saturating_add(2));
        }
        probes.sort_unstable();
        probes.dedup();
        probes.retain(|&bits| representable(f, f64::from_bits(bits)));
        let (mut best, mut prev) = (None, None);
        let (mut all_strict, mut bracket) = (true, false);
        for bits in probes {
            let strike = f64::from_bits(bits);
            let Some(iv) = e.iv(strike)? else {
                all_strict = false;
                prev = None;
                continue;
            };
            let delta = delta_at(strike, iv);
            let error = delta - target;
            if let Some((last, err)) = prev {
                let crosses = (err < 0. && error > 0.) || (err > 0. && error < 0.);
                bracket |= bits == last + 1 && crosses;
            }
            prev = Some((bits, error));
            let point = DeltaPoint {
                basis,
                strike,
                iv,
                delta,
            };
            if best.is_none_or(|p| rank(point) < rank(p)) {
                best = Some(point);
            }
        }
        if best.is_some_and(|p| (p.delta - target).abs() <= tolerance) {
            Ok(best)
        } else {
            // A zero wing has no strict delta on the other side of the join.
            let skipped = upward_jump && (all_strict || bracket);
            failed |= best.is_some() && skipped;
            Ok(None)
        }
    };
    let mut found: Option<DeltaPoint> = None;
    for c in candidates {
        let Some(p) = verify(c)? else { continue };
        if let Some(prev) = found {
            if (p.strike - prev.strike).abs() > 1e-10 * prev.strike
                && p.strike.to_bits().abs_diff(prev.strike.to_bits()) > 1
            {
                bail!(UnfoldError::solver_failure("multiple strikes match delta"));
            }
            if rank(p) >= rank(prev) {
                continue;
            }
        }
        found = Some(p);
    }
    if found.is_none() && failed {
        bail!(UnfoldError::solver_failure("strict IV missed delta"));
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_preserves_the_smaller_tail_before_division() -> Result<()> {
        let m = 1.3_f64;
        let d = f64::from_bits(m.to_bits() - 1);
        let z = -black::norm_cdf_inv((m - d) / m);
        assert_eq!(fixed_d1(Call, d, m)?, Some(z));
        assert_eq!(fixed_d1(OptionKind::Put, -d, m)?, Some(-z));
        assert_eq!(fixed_d1(Call, f64::from_bits(1), 3.)?, None);
        Ok(())
    }

    #[test]
    fn feasible_intervals_exclude_unrepresentable_strikes_on_both_branches() {
        for (f, z, count) in [(1., -38., 1), (f64::MAX, 3., 1), (1e-300, 20., 2)] {
            let ranges = intervals(f, z);
            assert_eq!(ranges.len(), count);
            for (a, b) in ranges {
                let valid = |s| representable(f, f * log_ratio(z, s).exp());
                assert!(a < b && valid(a) && valid(b));
                assert!(a == 0. || !valid(f64::from_bits(a.to_bits() - 1)));
                assert!(!valid(f64::from_bits(b.to_bits() + 1)));
            }
        }
    }
}
