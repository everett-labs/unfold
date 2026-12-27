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

use super::Mixture;
use super::Ratio;
use super::Source;
use super::Surface;
use crate::OptionKind;
use crate::OptionKind::Call;
use crate::Result;
use crate::UnfoldError;
use crate::black;
use crate::spline_qp::Curve;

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
    pub(super) fn multiplier(
        self,
        surface: &Surface,
        discount: Option<f64>,
        prepaid: Option<f64>,
    ) -> Result<f64> {
        let spec = surface.spec();
        let spot = surface.carry().spot();
        let m = match self {
            Self::Forward => Some(1.),
            Self::DiscountedForward if spec.is_inverse() => None,
            Self::DiscountedForward if spec.is_futures_style_margin() => Some(1.),
            Self::DiscountedForward => discount,
            Self::Spot if spec.is_inverse() || spec.is_futures() => None,
            Self::Spot => prepaid.zip(spot).map(|(a, s)| a / s),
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
    try_bisect(a, b, |x| Ok(valid(x))).expect("infallible predicate")
}

fn try_bisect(a: f64, b: f64, valid: impl Fn(f64) -> Result<bool>) -> Result<f64> {
    let (mut a, mut b) = (a.to_bits(), b.to_bits());
    while a.abs_diff(b) > 1 {
        let mid = (a + b) / 2;
        let inside = valid(f64::from_bits(mid))?;
        (a, b) = if inside { (mid, b) } else { (a, mid) };
    }
    Ok(f64::from_bits(a))
}

fn crosses(a: f64, b: f64) -> bool {
    (a < 0. && b > 0.) || (a > 0. && b < 0.)
}

fn bisect_crossing(a: f64, b: f64, left: f64, f: impl Fn(f64) -> f64) -> f64 {
    bisect(a, b, |x| {
        let y = f(x);
        if left < 0. { y <= 0. } else { y >= 0. }
    })
}

// In u = (x - a) / width the slope is quadratic. Its only possible
// interior extremum is where the density vanishes.
fn violates_slope_bounds([_, b, c, d]: [f64; 4], width: f64) -> bool {
    let outside = |u: f64| {
        let slope = ((3. * d * u + 2. * c) * u + b) / width;
        !(-1. ..=0.).contains(&slope)
    };
    if outside(0.) || outside(1.) {
        return true;
    }
    if d == 0. {
        return false;
    }
    let vertex = -c / (3. * d);
    vertex > 0. && vertex < 1. && outside(vertex)
}

// Each input interval is monotone for f. Keep existing cuts too, since
// a zero at an extremum need not change sign.
fn split_at_zeros(points: &mut Vec<f64>, f: impl Fn(f64) -> f64) {
    let mut roots = Vec::new();
    for pair in points.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let left = f(a);
        if crosses(left, f(b)) {
            roots.push(bisect_crossing(a, b, left, &f));
        }
    }
    points.extend(roots);
    points.sort_by(f64::total_cmp);
    points.dedup();
}

fn abs_d2(z: f64, turn: f64, x: f64) -> f64 {
    if z > 0. && x - turn < turn {
        // Avoid cancellation of z² and 2 ln x near the minimum.
        (2. * ((x - turn) / turn).ln_1p()).sqrt()
    } else {
        z.mul_add(z, 2. * x.ln()).sqrt()
    }
}

impl<'a> Mixture<'a> {
    fn active(self) -> impl Iterator<Item = (f64, &'a Curve)> {
        self.components()
            .filter(|(w, _)| *w != 0.)
            .map(|(w, e)| (w, e.surface.curve(e.index)))
    }

    // Match the one-sided limit of the full call, including negative component wings.
    fn wing_limit(self, j: f64) -> f64 {
        let intrinsic = (1. - j).max(0.);
        let call = self.blend(|e| {
            let curve = e.surface.curve(e.index);
            let wing = if j < 1. { curve.put } else { curve.right };
            intrinsic + wing
        });
        (call - intrinsic).max(0.)
    }

    // Components of one delivery share the outer joins and tail exponents.
    fn joins(self) -> [f64; 2] {
        let grid = self.active().next().unwrap().1.breaks();
        [grid[0], grid[grid.len() - 1]]
    }
}

// On the power tail c' increases, so G for d2 < 0 strictly decreases.
// The other branch has 1 + c' >= 0 throughout.
fn left_tail_cut(mix: Mixture<'_>, z: f64) -> Option<f64> {
    if z <= 0. {
        return None;
    }
    let (_, curve) = mix.active().next()?;
    let left = curve.breaks()[0];
    let (alpha, _) = curve.tails();
    let scale = mix.blend(|e| alpha * e.surface.curve(e.index).put / left);
    if scale <= 1. {
        return None;
    }
    let turn = log_ratio(z, z).exp();
    if turn >= left {
        return None;
    }
    let scaled_g = |x| {
        let q = abs_d2(z, turn, x);
        // Use the power law up to and including its one-sided limit at the join.
        let slope = scale * (x / left).powf(alpha - 1.) - 1.;
        black::norm_pdf(q) - q * (black::norm_cdf(-q) + slope)
    };
    (scaled_g(left) < 0.).then(|| bisect_crossing(turn, left, black::norm_pdf(0.), scaled_g))
}

// For the price residual H(s), H'/x = phi(d2) + d2 (Phi(d2) + c'(x)).
// The normal tail bound makes this positive whenever -1 <= c' <= 0.
fn stationary_cuts(
    [_, linear, quadratic, cubic]: [f64; 4],
    a: f64,
    b: f64,
    z: f64,
    mut split: impl FnMut(f64, bool),
) {
    let width = b - a;
    let slope = |x: f64| {
        let u = (x - a) / width;
        ((3. * cubic * u + 2. * quadratic) * u + linear) / width
    };
    let density = |x: f64| {
        let u = (x - a) / width;
        (6. * cubic * u + 2. * quadratic) / width / width
    };
    // Scale G'' by the span width to avoid overflowing the third derivative.
    let scaled_third = 6. * cubic / width / width;

    // On each branch q = |d2| = sqrt(z² + 2 ln x). Divide H' by x q:
    // G = phi(q)/q - Phi(-q) plus either 1 + c' (d2 > 0) or -c' (d2 < 0).
    // The normal term has derivative -phi(q)/(x q³) and strictly decreasing
    // second derivative. The cubic adds a constant to G'', so splitting at
    // zeros of G'', G', then G isolates even a pair of turns in one span.
    let turn = if z > 0. { log_ratio(z, z).exp() } else { 1. };
    let q = |x| abs_d2(z, turn, x);
    let weight = |x: f64, t: f64| {
        if t == 0. {
            return f64::INFINITY;
        }
        let pdf = black::norm_pdf(t);
        if pdf == 0. { 0. } else { pdf / t.powi(3) / x }
    };
    for sign in [-1., 1.] {
        let lo = a.max(turn);
        let hi = if sign > 0. { b.min(1.) } else { b };
        if lo >= hi {
            continue;
        }
        let mut points = vec![lo, hi];
        split_at_zeros(&mut points, |x| {
            let t = q(x);
            weight(x, t) * (width / x) * (2. + 3. / (t * t)) + sign * scaled_third
        });
        split_at_zeros(&mut points, |x| sign * density(x) - weight(x, q(x)));
        split_at_zeros(&mut points, |x| {
            let t = q(x);
            let adjustment = if sign > 0. { 1. + slope(x) } else { -slope(x) };
            // Multiply G by q to evaluate its finite scaled limit at the turn.
            black::norm_pdf(t) + t * (adjustment - black::norm_cdf(-t))
        });
        for x in points {
            split(x, sign > 0.);
        }
    }
}

// Restrict each cubic to the common span before blending its derivatives.
// This keeps the width-scaled third derivative even on very narrow spans.
fn blended_piece(mix: Mixture<'_>, a: f64, b: f64) -> [f64; 4] {
    let mut piece = [0.; 4];
    for (w, curve) in mix.active() {
        let grid = curve.breaks();
        let i = grid.partition_point(|&x| x <= a) - 1;
        let h = grid[i + 1] - grid[i];
        let u = (a - grid[i]) / h;
        let r = (b - a) / h;
        let [_, l, q, c] = curve.pieces[i];
        piece[1] += w * (((3. * c * u + 2. * q) * u + l) * r);
        piece[2] += w * ((3. * c * u + q) * r * r);
        piece[3] += w * (c * r * r * r);
    }
    piece
}

fn spline_cuts(mix: Mixture<'_>, z: f64, mut split: impl FnMut(f64, bool)) {
    for (_, curve) in mix.active() {
        for (span, &piece) in curve.breaks().windows(2).zip(&curve.pieces) {
            let (a, b) = (span[0], span[1]);
            if !violates_slope_bounds(piece, b - a) {
                continue;
            }
            // Only the other component can have knots strictly inside this span.
            let mut l = a;
            for (_, component) in mix.active() {
                let grid = component.breaks();
                let first = grid.partition_point(|&x| x <= a);
                for &r in grid[first..].iter().take_while(|&&x| x < b) {
                    stationary_cuts(blended_piece(mix, l, r), l, r, z, &mut split);
                    l = r;
                }
            }
            stationary_cuts(blended_piece(mix, l, b), l, b, z, &mut split);
        }
    }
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

// Equality belongs to the spline at both outer joins.
fn below_join(x: f64, j: f64) -> bool {
    if j < 1. { x < j } else { x <= j }
}

struct Query<'a> {
    source: Source<'a>,
    z: f64,
}

// Adjacent s endpoints (equal for an exact root), optional join ratio, upward jump.
struct Candidate(f64, f64, Option<f64>, bool);

impl Query<'_> {
    // A join ratio marks the first float after a join, even if another cut coincides.
    fn cuts(&self, a: f64, b: f64, hint: f64) -> Vec<(f64, Option<f64>)> {
        let z = self.z;
        let turn = z.clamp(a, b);
        let mut cuts = Vec::from([a, turn, 2. * z, hint, b].map(|s| (s, None)));
        // Bracket each ratio on the actual s grid, including near s = z where
        // inverting the quadratic via ln(x) can lose the discriminant.
        let mut split = |lo, hi, boundary, join| {
            let below = |s| match self.source {
                Source::Mixture(_) => below_join(log_ratio(z, s).exp(), boundary),
                // The continuous wing end can round to one in ratio space.
                Source::Contracted(_) => log_ratio(z, s) <= boundary,
            };
            let side = below(lo);
            if below(hi) != side {
                let s = bisect(lo, hi, |s| below(s) == side);
                cuts.extend([(s, None), (f64::from_bits(s.to_bits() + 1), join)]);
            }
        };
        for (lo, hi) in [(a, turn), (turn, b)] {
            match self.source {
                Source::Mixture(mix) => {
                    for j in mix.joins() {
                        split(lo, hi, j, Some(j));
                    }
                }
                Source::Contracted(c) => split(lo, hi, c.wing.log_end, None),
            }
        }
        if let Source::Mixture(mix) = self.source {
            if let Some(x) = left_tail_cut(mix, z) {
                split(turn, b, x, None);
            }
            spline_cuts(mix, z, |x, positive_d2| {
                let (lo, hi) = if positive_d2 { (a, turn) } else { (turn, b) };
                split(lo, hi, x, None);
            });
        }
        cuts.retain(|&(s, _)| a <= s && s <= b);
        cuts.sort_by_key(|(s, join)| (s.to_bits(), join.is_none()));
        cuts.dedup_by(|x, y| x.0 == y.0);
        cuts
    }

    fn price(&self, x: f64) -> Result<f64> {
        // Match strict IV, including loss of put time value in the rounded full call.
        match self.source {
            Source::Mixture(mix) => {
                let c = mix.blend(|e| e.surface.curve(e.index).call(x));
                let tv = if x < 1. { c - (1. - x) } else { c };
                Ok(tv.max(0.))
            }
            Source::Contracted(c) => c.time_value(Ratio(x)),
        }
    }

    fn candidates(&self, hint: f64) -> Result<Vec<Candidate>> {
        let black = |s| black::black_otm_price_at_fixed_d1(self.z, s);
        let residual = |s| {
            let h = black(s) - self.price(log_ratio(self.z, s).exp())?;
            if !h.is_finite() {
                bail!(UnfoldError::solver_failure("nonfinite delta residual"));
            }
            Ok(h)
        };
        let mut roots = Vec::new();
        for (a, b) in intervals(self.source.forward(), self.z) {
            let (mut lo, mut left) = (a, 0.);
            for (hi, join) in self.cuts(a, b, hint) {
                let right = residual(hi)?;
                // Downward jumps at joins are discontinuities, not interior roots.
                let crossing = crosses(left, right) && (join.is_none() || left < 0.);
                let near = if let (Some(j), Source::Mixture(mix)) = (join, self.source) {
                    let intrinsic = (1. - j).max(0.);
                    let mut limits = [self.price(j)?, mix.wing_limit(j)];
                    if (hi <= self.z) != (j < 1.) {
                        limits.reverse();
                    }
                    // Bound Black rounding and cancellation of the intrinsic value on either side.
                    let [before, after] = limits;
                    let pad = |p| f64::EPSILON * (32. * p + 8. * intrinsic);
                    let (pb, pa) = (pad(before), pad(after));
                    let (low, high) = (black(lo), black(hi));
                    // Black at the join lies in [low, high]. Either side can cross in either
                    // direction.
                    (left <= pb && high >= before - pb)
                        || (left >= -pb && low <= before + pb)
                        || (low <= after + pa && right >= -pa)
                        || (high >= after - pa && right <= pa)
                } else {
                    false
                };
                if crossing || near {
                    let s_lo = try_bisect(lo, hi, |s| {
                        let y = residual(s)?;
                        Ok(if left < 0. { y <= 0. } else { y >= 0. })
                    })?;
                    let s_hi = f64::from_bits(s_lo.to_bits() + 1);
                    roots.push(Candidate(s_lo, s_hi, join, crossing && join.is_some()));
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

// Adjacent s values can map many strike ULPs apart on either side of a join.
fn probe_strikes(
    probes: &mut Vec<u64>,
    mut lo: u64,
    mut hi: u64,
    target: f64,
    delta: impl Fn(u64) -> Result<Option<f64>>,
) -> Result<()> {
    if hi - lo <= 32 {
        probes.extend(lo..=hi);
        return Ok(());
    }
    // A slope violation can make signed delta increase with strike.
    let (low, high) = (delta(lo)?, delta(hi)?);
    let increasing = match (low, high) {
        (Some(l), Some(h)) => l < h,
        (Some(l), None) => l < target,
        (None, Some(h)) => target < h,
        (None, None) => false,
    };
    while hi - lo > 32 {
        let mid = (lo + hi) / 2;
        let right = match delta(mid)? {
            Some(d) if increasing => d < target,
            Some(d) => d > target,
            None if low.is_some() != high.is_some() => high.is_some(),
            None => return Ok(()), // No direction to follow. Keep the endpoint probes.
        };
        (lo, hi) = if right { (mid, hi) } else { (lo, mid) };
    }
    probes.extend(lo.saturating_sub(2)..=hi.saturating_add(2));
    Ok(())
}

pub(super) fn resolve(
    source: Source<'_>,
    maturity: f64,
    kind: OptionKind,
    target: f64,
    basis: DeltaBasis,
    m: f64,
    iv: impl Fn(f64) -> Result<Option<f64>>,
) -> Result<Option<DeltaPoint>> {
    let Some(z) = fixed_d1(kind, target, m)? else {
        return Ok(None);
    };
    let (f, sqrt_t) = (source.forward(), maturity.sqrt());
    let hint = iv(f)?.unwrap_or_default() * sqrt_t;
    let candidates = Query { source, z }.candidates(hint)?;
    let d = target.abs();
    let tolerance = 1e-9_f64.min(1e-5 * d.min(m - d));
    let joins = match source {
        Source::Mixture(mix) => mix.joins().map(|x| (f * x).to_bits()),
        Source::Contracted(_) => [u64::MAX; 2],
    };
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
        let [a, b] = [s_lo, s_hi].map(|s| log_ratio(z, s).exp());
        let mut centers = [a, b, join.unwrap_or(a)].map(|x| (f * x).to_bits());
        centers.sort_unstable();
        let mut probes = Vec::new();
        for k in centers {
            probes.extend((-2..=2).filter_map(|i| k.checked_add_signed(i)));
        }
        let [mut lo, _, hi] = centers;
        let mut probe = |a, b| {
            probe_strikes(&mut probes, a, b, target, |bits| {
                let k = f64::from_bits(bits);
                Ok(iv(k)?.map(|vol| delta_at(k, vol)))
            })
        };
        // Rounding K / F decides which adjacent strikes straddle the jump.
        if let Some(j) = join {
            let below = |k| below_join(k / f, j);
            let (l, h) = (f64::from_bits(lo), f64::from_bits(hi));
            if below(l) && !below(h) {
                let before = bisect(l, h, below).to_bits();
                probe(lo, before)?;
                lo = before + 1;
            }
        }
        probe(lo, hi)?;
        probes.sort_unstable();
        probes.dedup();
        probes.retain(|&bits| representable(f, f64::from_bits(bits)));
        let (mut best, mut prev) = (None, None);
        let (mut all_strict, mut bracket) = (true, false);
        for bits in probes {
            let strike = f64::from_bits(bits);
            let Some(iv) = iv(strike)? else {
                all_strict = false;
                prev = None;
                continue;
            };
            let delta = delta_at(strike, iv);
            let error = delta - target;
            if let Some((last, err)) = prev {
                bracket |= bits == last + 1 && crosses(err, error);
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
    use super::Candidate;
    use super::Mixture;
    use super::Query;
    use super::Source;
    use super::fixed_d1;
    use super::intervals;
    use super::log_ratio;
    use super::probe_strikes;
    use super::representable;
    use super::stationary_cuts;
    use super::violates_slope_bounds;
    use crate::OptionKind;
    use crate::OptionKind::Call;
    use crate::OptionKind::Put;
    use crate::Result;
    use crate::Surface;
    use crate::black;
    use crate::spline_qp::Curve;
    use crate::test_support::load_fixture;

    fn test_surface(curve: Curve) -> Surface {
        let mut chain = load_fixture("ext_bimodal_event");
        chain.expiries.truncate(1);
        Surface::from_test_curves(&chain, vec![curve], 1e-8)
    }

    #[test]
    fn blended_wing_keeps_the_strict_put_next_to_the_join() -> Result<()> {
        let curve = |put, lift| {
            let controls = [0.75, 2. / 3., 5. / 12., 0., 0., 0., 0.];
            Curve::from_controls(
                &[0.25, 0.5, 1., 1.5, 1.75],
                controls.map(|c| c + lift).to_vec(),
                put,
                2.,
                0.1,
            )
        };
        let chain = load_fixture("ext_bimodal_event");
        let curves = vec![curve(-1e-9, 0.), curve(1e-7, 1.2e-7)];
        let snapshot = Surface::from_test_curves(&chain, curves, 1e-8).to_snapshot();
        let surface = Surface::from_snapshot(snapshot)?;
        let t = surface.maturities();
        let e = surface.interpolate_expiry((t[0] + t[1]) / 2.)?;
        let source = e.source;
        let Source::Mixture(mix) = source else {
            unreachable!()
        };
        let k = f64::from_bits((0.25 * e.forward()).to_bits() - 1);
        let x = k / e.forward();
        assert!(x < 0.25);
        let vol = e.iv(k)?.unwrap();
        let d = black::black_forward_delta(Put, x, vol * e.maturity().sqrt());
        let z = fixed_d1(Put, d, 1.)?.unwrap();
        let query = Query { source, z };
        // Both ratios round to the same intrinsic. Clamping first inflates the wing limit.
        assert_eq!(mix.wing_limit(0.25), query.price(x)?);
        assert!(query.candidates(0.)?.iter().any(|c| c.2 == Some(0.25)));
        assert_eq!(e.strike_for_delta(Put, d)?, Some(k));
        Ok(())
    }

    #[test]
    fn candidate_search_finds_all_three_crossings_including_the_decreasing_one() -> Result<()> {
        let curve = Curve::from_controls(
            &[0.25, 0.5, 1., 1.5, 1.75],
            vec![0.75, 2. / 3., 5. / 12., 7e-6, 2e-6, 4.25e-6, 5e-6],
            0.,
            2.,
            0.1,
        );
        let surface = test_surface(curve);
        let e = surface.expiry(0).unwrap();
        let z = black::norm_cdf_inv(1.32e-4);
        let source = Source::Mixture(Mixture::Fitted(e));
        let query = Query { source, z };
        let roots = query.candidates(e.atm_iv().unwrap_or_default() * e.maturity().sqrt())?;
        assert_eq!(roots.len(), 3);
        let expected = [1.495124056872, 1.667784013444, 1.818866054416];
        for (Candidate(s, _, _, _), expected) in roots.into_iter().zip(expected) {
            let x = log_ratio(z, s).exp();
            assert!((x - expected).abs() < 1e-10);
            let iv = e.iv(x * e.forward())?.unwrap();
            let delta = black::black_forward_delta(Call, x, iv * e.maturity().sqrt());
            assert!((delta - 1.32e-4).abs() < 1e-12);
        }
        Ok(())
    }

    #[test]
    fn decreasing_crossing_at_a_continuous_right_join_is_kept() -> Result<()> {
        // The final span has slope +6e-6 at the join. Adjacent s values
        // skip x = 5, with a positive residual before and a negative one after.
        let curve = Curve::from_controls(
            &[0.25, 0.5, 1., 5. - 1. / 128., 5.],
            vec![0.75, 2. / 3., 5. / 12., 0.01, 0., 4.375e-9, 2e-8],
            0.,
            2.,
            1e-3,
        );
        let surface = test_surface(curve);
        let e = surface.expiry(0).unwrap();
        let z = -4.957167309482986;
        let source = Source::Mixture(Mixture::Fitted(e));
        let query = Query { source, z };
        let roots = query.candidates(e.atm_iv().unwrap_or_default() * e.maturity().sqrt())?;
        let Candidate(lo, hi, _, jump) = roots.iter().find(|c| c.2 == Some(5.)).unwrap();
        let residual = |s| {
            black::black_otm_price_at_fixed_d1(z, s) - query.price(log_ratio(z, s).exp()).unwrap()
        };
        assert!(!jump && residual(*lo) > 0. && residual(*hi) < 0.);
        Ok(())
    }

    #[test]
    fn slope_check_includes_interior_extrema_of_both_signs() {
        // Both endpoint slopes are -0.5. The vertex is at u = 0.5.
        for sign in [-1., 1.] {
            let piece = [0., -0.5, 1.5 * sign, -sign];
            assert!(violates_slope_bounds(piece, 1.));
            assert!(!violates_slope_bounds(
                [0., -0.5, sign, -2. * sign / 3.],
                1.
            ));
        }
    }

    #[test]
    fn stationary_cuts_isolate_three_turns_in_one_span() {
        // At z = 0 the span starts at q = 0. G' is negative at both ends
        // but positive in the middle, so finding all turns requires G''.
        let mut cuts = Vec::new();
        let piece = [0., 0.61, -0.9, 1.45 / 3.];
        stationary_cuts(piece, 1., 2., 0., |x, _| cuts.push(x));
        for root in [1.13273451332208, 1.33559499673896, 1.73898533149943] {
            assert!(cuts.iter().any(|x| (x - root).abs() < 1e-12));
        }
    }

    #[test]
    fn tiny_span_preserves_the_zero_of_the_scaled_second_derivative() {
        let z = 27.;
        let a = log_ratio(z, z).exp();
        // With width a, c''' = 0.6 / a² overflows while a * c''' is finite.
        let piece = [0., 0., 0., 0.1 * a];
        let mut cuts = Vec::new();
        stationary_cuts(piece, a, 2. * a, z, |x, positive_d2| {
            if !positive_d2 {
                cuts.push(x / a);
            }
        });
        assert!(cuts.iter().any(|y| (y - 1.583502896657097).abs() < 1e-12));
    }

    #[test]
    fn wide_strike_search_follows_both_delta_directions() -> Result<()> {
        let lo = 1_f64.to_bits();
        for sign in [-1., 1.] {
            for missing in [None, Some(lo), Some(lo + 512)] {
                let mut probes = Vec::new();
                probe_strikes(&mut probes, lo, lo + 512, 0.5, |bits| {
                    let d = 0.5 + sign * ((bits - lo) as f64 - 115.) / 1024.;
                    Ok((Some(bits) != missing).then_some(d))
                })?;
                assert!(probes.contains(&(lo + 115)), "{sign} {missing:?}");
            }
        }
        Ok(())
    }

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
