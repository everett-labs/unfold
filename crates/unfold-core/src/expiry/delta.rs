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
use crate::OptionKind;
use crate::Result;
use crate::Surface;
use crate::UnfoldError;
use crate::black::black_forward_delta;
use crate::black::black_otm_price_at_fixed_d1;
use crate::black::norm_cdf;
use crate::black::norm_cdf_inv;
use crate::black::norm_pdf;
use crate::validation::positive;

/// Underlying coordinate and discounting convention for Delta queries, Black Greeks, and
/// sticky-moneyness surface Greeks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeltaBasis {
    /// Undiscounted Black-76 forward basis (multiplier 1) for all contracts.
    #[default]
    Forward,
    /// Forward delta multiplied by D(T) for upfront linear contracts or by
    /// one for futures-style margin. Unavailable for inverse contracts.
    DiscountedForward,
    /// Continuous-yield BSM spot delta (multiplier A(T) / S0 = exp(-q_total T)).
    /// Available only for linear spot contracts.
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
        let m = match self {
            Self::Forward => Some(1.),
            Self::DiscountedForward if spec.is_inverse() => None,
            Self::DiscountedForward if spec.is_futures_style_margin() => Some(1.),
            Self::DiscountedForward => discount,
            Self::Spot if spec.is_inverse() || spec.is_futures() => None,
            Self::Spot => prepaid
                .zip(surface.carry().spot())
                .map(|(a, spot)| a / spot),
        };
        let Some(m) = m else {
            bail!(UnfoldError::invalid_input(format!(
                "unsupported delta basis {self:?} for {spec:?}"
            )));
        };
        positive("delta multiplier", m)?;
        Ok(m)
    }
}

fn fixed_d1(kind: OptionKind, delta: f64, m: f64) -> Result<Option<f64>> {
    let magnitude = match kind {
        OptionKind::Call => delta,
        OptionKind::Put => -delta,
    };
    if !(magnitude > 0. && magnitude < m) {
        bail!(UnfoldError::invalid_input(format!(
            "{kind:?} delta has invalid sign or magnitude for multiplier {m}: {delta}"
        )));
    }
    // Subtract before division to retain every available bit near the bound.
    let complement = m - magnitude;
    let tail = magnitude.min(complement) / m;
    if tail == 0. {
        return Ok(None);
    }
    let quantile = norm_cdf_inv(tail);
    Ok(Some(match (kind, magnitude <= complement) {
        (OptionKind::Call, true) | (OptionKind::Put, false) => quantile,
        (OptionKind::Call, false) | (OptionKind::Put, true) => -quantile,
    }))
}

fn log_ratio(z: f64, s: f64) -> f64 {
    s * (0.5 * s - z)
}

fn positive_finite(x: f64) -> bool {
    x > 0. && x.is_finite()
}

fn representable(forward: f64, k: f64) -> bool {
    let x = k.exp();
    let strike = forward * x;
    positive_finite(x) && positive_finite(strike) && positive_finite(strike / forward)
}

// Search nonnegative floats down to adjacent bit patterns. The valid end
// may be on either side of the invalid end.
fn boundary(inside: f64, outside: f64, valid: impl Fn(f64) -> bool) -> f64 {
    let (mut a, mut b) = (inside.to_bits(), outside.to_bits());
    while a.abs_diff(b) > 1 {
        let mid = (a + b) / 2;
        if valid(f64::from_bits(mid)) {
            a = mid;
        } else {
            b = mid;
        }
    }
    f64::from_bits(a)
}

fn intervals(forward: f64, z: f64) -> Vec<(f64, f64)> {
    // exp(±1024) is already outside the floating-point domain. Even at
    // the smallest representable probability |z| < 39, so k(128) > 1024.
    let max = boundary(0., 1024., |k| representable(forward, k));
    let end = boundary(0., 128., |s| log_ratio(z, s) <= max);
    if z > 0. {
        let min = -boundary(0., 1024., |k| representable(forward, -k));
        let above_min = |s| log_ratio(z, s) >= min;
        if !above_min(z) {
            return vec![
                (0., boundary(0., z, above_min)),
                (boundary(end, z, above_min), end),
            ];
        }
    }
    vec![(0., end)]
}

#[derive(Clone, Copy)]
struct Cut {
    s: f64,
    join: Option<f64>,
}

// The slope is quadratic in the local coordinate u = (x - a) / width.
// Its extrema are at the endpoints and possibly the zero of the density.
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

fn crosses(a: f64, b: f64) -> bool {
    (a < 0. && b > 0.) || (a > 0. && b < 0.)
}

// Each input interval is monotone for f. Retain the old cuts as well,
// including any stationary zero that does not change sign.
fn split_at_zeros(points: &mut Vec<f64>, f: impl Fn(f64) -> f64) {
    let mut roots = Vec::new();
    for pair in points.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let left = f(a);
        if crosses(left, f(b)) {
            roots.push(boundary(a, b, |x| (f(x) < 0.) == (left < 0.)));
        }
    }
    points.extend(roots);
    points.sort_by(f64::total_cmp);
    points.dedup();
}

// H' / x = phi(d2) + d2 (Phi(d2) + c'(x)). For -1 <= c' <= 0
// the normal tail bound makes this positive. Restored curves can have
// small slope violations, so isolate every change of direction there.
fn stationary_cuts(mix: Mixture<'_>, z: f64, a: f64, b: f64, split: &mut impl FnMut(f64)) {
    let density = |x| mix.blend(|e| e.surface.curve(e.index).density(x));
    let slope = |x| mix.blend(|e| e.surface.curve(e.index).slope(x));
    let third = (density(b) - density(a)) / (b - a);

    // On each branch q = |d2| = sqrt(z² + 2 ln x). Divide H' by x q:
    // G = phi(q)/q - Phi(-q) plus either 1 + c' (d2 > 0) or -c' (d2 < 0).
    // The first term has derivative -phi(q)/(x q³). Its second derivative
    // is strictly decreasing, and the spline adds only a constant to G''.
    // Split successively at zeros of G'', G', and G so two stationary
    // points inside one cubic cannot hide behind equal endpoint signs.
    let turn = if z > 0. { (-0.5 * z * z).exp() } else { 1. };
    let lo = a.max(turn);
    for sign in [-1., 1.] {
        let hi = if sign > 0. { b.min(1.) } else { b };
        if lo >= hi {
            continue;
        }
        let q = |x: f64| {
            if z > 0. && x - turn < turn {
                // Avoid cancellation of z² and 2 ln x near the minimum.
                (2. * ((x - turn) / turn).ln_1p()).sqrt()
            } else {
                z.mul_add(z, 2. * x.ln()).sqrt()
            }
        };
        let mut points = vec![lo, hi];
        split_at_zeros(&mut points, |x| {
            let t = q(x);
            if t == 0. {
                return f64::INFINITY;
            }
            norm_pdf(t) * (2. + 3. / (t * t)) / (x * x * t.powi(3)) + sign * third
        });
        split_at_zeros(&mut points, |x| {
            let t = q(x);
            if t == 0. {
                return f64::NEG_INFINITY;
            }
            sign * density(x) - norm_pdf(t) / (x * t.powi(3))
        });
        split_at_zeros(&mut points, |x| {
            let t = q(x);
            let adjustment = if sign > 0. { 1. + slope(x) } else { -slope(x) };
            // Multiply back by q to evaluate the finite limit at the turn.
            norm_pdf(t) + t * (adjustment - norm_cdf(-t))
        });
        for x in points {
            split(x);
        }
    }
}

fn spline_cuts(mix: Mixture<'_>, z: f64, mut split: impl FnMut(f64)) {
    let active = || {
        mix.components()
            .filter(|(w, _)| *w != 0.)
            .map(|(_, e)| e.surface.curve(e.index))
    };
    for curve in active() {
        for (span, &piece) in curve.breaks().windows(2).zip(&curve.pieces) {
            let (a, b) = (span[0], span[1]);
            if !violates_slope_bounds(piece, b - a) {
                continue;
            }
            // Active components share outer joins but can have different
            // interior knots. The blend is cubic on their common refinement.
            let mut knots = vec![a, b];
            for component in active() {
                let grid = component.breaks();
                let first = grid.partition_point(|&x| x <= a);
                let last = grid.partition_point(|&x| x < b);
                knots.extend_from_slice(&grid[first..last]);
            }
            knots.sort_by(f64::total_cmp);
            knots.dedup();
            for pair in knots.windows(2) {
                stationary_cuts(mix, z, pair[0], pair[1], &mut split);
            }
        }
    }
}

fn cuts(source: Source<'_>, z: f64, hint: Option<f64>) -> Vec<Cut> {
    let mut cuts = Vec::new();
    // Split at the turning point too, so each interval has one strike direction.
    for s in [Some(z), Some(2. * z), hint].into_iter().flatten() {
        if positive_finite(s) {
            cuts.push(Cut { s, join: None });
        }
    }
    let mut split = |k: f64, join: Option<f64>| {
        let discriminant = z.mul_add(z, 2. * k);
        if discriminant < 0. {
            return;
        }
        // Rationalize the root that would subtract nearly equal numbers.
        let far = z + discriminant.sqrt().copysign(z);
        if far != 0. {
            for s in [far, -2. * k / far] {
                if positive_finite(s) {
                    cuts.push(Cut { s, join });
                }
            }
        }
    };
    match source {
        Source::Mixture(mix) => {
            for (weight, e) in mix.components() {
                if weight != 0. {
                    let b = e.surface.curve(e.index).breaks();
                    for x in [b[0], b[b.len() - 1]] {
                        split(x.ln(), Some(x));
                    }
                }
            }
            spline_cuts(mix, z, |x| split(x.ln(), None));
        }
        // Contraction integrates a single distribution, so the price is
        // continuous here. Neighboring ratios can be a whole wing apart.
        Source::Contracted(c) => split(c.wing.log_end, None),
    }
    cuts.sort_by(|a, b| {
        a.s.total_cmp(&b.s)
            .then(b.join.is_some().cmp(&a.join.is_some()))
    });
    cuts.dedup_by(|a, b| a.s == b.s);
    cuts
}

struct Query<'a> {
    source: Source<'a>,
    z: f64,
    kind: OptionKind,
    target: f64,
    basis: DeltaBasis,
    multiplier: f64,
    sqrt_t: f64,
}

impl Query<'_> {
    fn residual(&self, s: f64, x: f64) -> Result<f64> {
        let market = match self.source {
            Source::Mixture(mix) => {
                let side = if x < 1. {
                    OptionKind::Put
                } else {
                    OptionKind::Call
                };
                mix.blend(|e| e.normalized_price(side, Ratio(x)))
            }
            Source::Contracted(c) => c.time_value(Ratio(x))?,
        };
        let h = black_otm_price_at_fixed_d1(self.z, s) - market;
        if !h.is_finite() {
            bail!(UnfoldError::solver_failure("nonfinite delta residual"));
        }
        Ok(h)
    }

    fn ratio(&self, s: f64) -> f64 {
        log_ratio(self.z, s).exp()
    }

    // Between stationary points either orientation is possible.
    fn bisect(&self, mut lo: f64, mut hi: f64, increasing: bool) -> Result<f64> {
        loop {
            let mid = (lo + hi) * 0.5;
            let x = self.ratio(mid);
            if mid == lo || mid == hi {
                return Ok(x);
            }
            let h = self.residual(mid, x)?;
            if h == 0. {
                return Ok(x);
            }
            if (h < 0.) == increasing {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    }

    fn candidates(&self, hint: Option<f64>) -> Result<Vec<Candidate>> {
        let cuts = cuts(self.source, self.z, hint);
        let mut roots = Vec::new();
        for (start, end) in intervals(self.source.forward(), self.z) {
            let mut lo = start;
            let mut left = self.residual(lo, self.ratio(lo))?;
            if start > 0. && left == 0. {
                roots.push(Candidate {
                    x: self.ratio(start),
                    jump: false,
                });
            }
            let last = Cut { s: end, join: None };
            for &Cut { s, join } in cuts
                .iter()
                .filter(|c| c.s > start && c.s < end)
                .chain([&last])
            {
                let (right, after) = if let Some(x) = join {
                    // Evaluate the two limits on the actual ratio grid. At
                    // the minimum both sides approach from greater ratios.
                    let below = f64::from_bits(x.to_bits() - 1);
                    let above = f64::from_bits(x.to_bits() + 1);
                    let before = if s <= self.z { above } else { below };
                    let after = if s >= self.z { above } else { below };
                    (self.residual(s, before)?, self.residual(s, after)?)
                } else {
                    let h = self.residual(s, self.ratio(s))?;
                    (h, h)
                };
                if crosses(left, right) {
                    roots.push(Candidate {
                        x: self.bisect(lo, s, left < 0.)?,
                        jump: false,
                    });
                }
                let jump = crosses(right, after);
                if jump || right == 0. || after == 0. {
                    roots.push(Candidate {
                        x: join.unwrap_or_else(|| self.ratio(s)),
                        jump,
                    });
                }
                lo = s;
                left = after;
            }
        }
        Ok(roots)
    }

    fn verify(
        &self,
        candidate: Candidate,
        iv: &impl Fn(f64) -> Result<Option<f64>>,
    ) -> Result<Verification> {
        let f = self.source.forward();
        let k = f * candidate.x;
        if !positive_finite(k) {
            return Ok(Verification::Unavailable);
        }
        let mut best: Option<DeltaPoint> = None;
        let mut previous = None;
        let mut all_strict = true;
        let mut bracket = false;
        // K / F can round two adjacent strikes to the same side of a join.
        for bits in (-2..=2).filter_map(|offset| k.to_bits().checked_add_signed(offset)) {
            let strike = f64::from_bits(bits);
            let x = strike / f;
            if !positive_finite(strike) || !positive_finite(x) {
                previous = None;
                continue;
            }
            let Some(vol) = iv(strike)? else {
                all_strict = false;
                previous = None;
                continue;
            };
            let delta = self.multiplier * black_forward_delta(self.kind, x, vol * self.sqrt_t);
            let error = delta - self.target;
            if let Some(prev) = previous {
                bracket |= crosses(prev, error);
            }
            previous = Some(error);
            if best.is_none_or(|p| error.abs() < (p.delta - self.target).abs()) {
                best = Some(DeltaPoint {
                    basis: self.basis,
                    strike,
                    iv: vol,
                    delta,
                });
            }
        }
        let Some(point) = best else {
            return Ok(Verification::Unavailable);
        };
        let magnitude = self.target.abs();
        let tolerance = 1e-9_f64.max(1e-6 * magnitude.min(self.multiplier - magnitude));
        if (point.delta - self.target).abs() <= tolerance {
            Ok(Verification::Matched(point))
        } else if candidate.jump {
            Ok(Verification::Failed)
        } else if bracket || !all_strict {
            // A bracket locates the root but the strike grid or strict IV
            // domain may leave no usable point within the delta tolerance.
            Ok(Verification::Unavailable)
        } else {
            Ok(Verification::Failed)
        }
    }
}

struct Candidate {
    x: f64,
    jump: bool,
}

enum Verification {
    Matched(DeltaPoint),
    Unavailable,
    Failed,
}

pub(super) fn resolve(
    source: Source<'_>,
    maturity: f64,
    kind: OptionKind,
    target: f64,
    basis: DeltaBasis,
    multiplier: f64,
    iv: impl Fn(f64) -> Result<Option<f64>>,
) -> Result<Option<DeltaPoint>> {
    let Some(z) = fixed_d1(kind, target, multiplier)? else {
        return Ok(None);
    };
    let query = Query {
        source,
        z,
        kind,
        target,
        basis,
        multiplier,
        sqrt_t: maturity.sqrt(),
    };
    let hint = iv(source.forward())?.map(|vol| vol * query.sqrt_t);
    let mut found: Option<DeltaPoint> = None;
    let mut failed = false;
    for candidate in query.candidates(hint)? {
        match query.verify(candidate, &iv)? {
            Verification::Unavailable => (),
            Verification::Failed => failed = true,
            Verification::Matched(point) => {
                if let Some(prev) = found {
                    if (point.strike - prev.strike).abs() > 1e-10 * prev.strike
                        && point.strike.to_bits().abs_diff(prev.strike.to_bits()) > 1
                    {
                        bail!(UnfoldError::solver_failure(
                            "multiple strikes match the requested delta"
                        ));
                    }
                    if (point.delta - target).abs() >= (prev.delta - target).abs() {
                        continue;
                    }
                }
                found = Some(point);
            }
        }
    }
    if found.is_none() && failed {
        bail!(UnfoldError::solver_failure(
            "strict IV could not resolve the requested delta across the surface"
        ));
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spline_qp::Curve;
    use crate::test_support::load_fixture;

    fn right_wing_surface() -> Surface {
        let mut chain = load_fixture("ext_bimodal_event");
        chain.expiries.truncate(1);
        let curve = Curve::from_controls(
            &[0.25, 0.5, 1., 1.5, 1.75],
            vec![0.75, 2. / 3., 5. / 12., 7e-6, 2e-6, 4.25e-6, 5e-6],
            0.,
            2.,
            0.1,
        );
        Surface::from_test_curves(&chain, vec![curve], 1e-8)
    }

    #[test]
    fn candidate_search_finds_all_three_crossings_including_the_decreasing_one() -> Result<()> {
        let surface = right_wing_surface();
        let e = surface.expiry(0).unwrap();
        let query = Query {
            source: Source::Mixture(Mixture::Fitted(e)),
            kind: OptionKind::Call,
            z: norm_cdf_inv(1.32e-4),
            target: 1.32e-4,
            basis: DeltaBasis::Forward,
            multiplier: 1.,
            sqrt_t: e.maturity().sqrt(),
        };
        let roots = query.candidates(None)?;
        assert_eq!(roots.len(), 3);
        for (root, expected) in
            roots
                .into_iter()
                .zip([1.495124056872, 1.667784013444, 1.818866054416])
        {
            assert!((root.x - expected).abs() < 1e-10);
            assert!(matches!(
                query.verify(root, &|k| e.iv(k))?,
                Verification::Matched(_)
            ));
        }
        Ok(())
    }

    #[test]
    fn verification_reaches_the_second_neighbor_when_the_first_rounds_to_the_join() -> Result<()> {
        let surface = right_wing_surface();
        let e = surface.expiry(0).unwrap();
        let forward = 1.11_f64;
        let x = 0.273;
        let bits = (forward * x).to_bits();
        assert_eq!(f64::from_bits(bits - 1) / forward, x);
        let expected = f64::from_bits(bits - 2);
        assert!(expected / forward < x);
        let query = Query {
            source: Source::Mixture(Mixture::Blended {
                lo: e,
                hi: e,
                weight: 0.5,
                forward,
            }),
            kind: OptionKind::Put,
            z: -x.ln() / 0.3 + 0.15,
            target: black_forward_delta(OptionKind::Put, x, 0.3),
            basis: DeltaBasis::Forward,
            multiplier: 1.,
            sqrt_t: 1.,
        };
        let iv = |k| Ok(Some(if k / forward < x { 0.3 } else { 1. }));
        let result = query.verify(Candidate { x, jump: true }, &iv)?;
        assert!(matches!(result, Verification::Matched(p) if p.strike == expected));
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
    fn normalization_preserves_the_smaller_tail_before_division() -> Result<()> {
        let m = 1.3_f64;
        let d = f64::from_bits(m.to_bits() - 1);
        let z = -norm_cdf_inv((m - d) / m);
        assert_eq!(fixed_d1(OptionKind::Call, d, m)?, Some(z));
        assert_eq!(fixed_d1(OptionKind::Put, -d, m)?, Some(-z));
        assert_eq!(fixed_d1(OptionKind::Call, f64::from_bits(1), 3.)?, None);
        Ok(())
    }

    #[test]
    fn feasible_intervals_exclude_unrepresentable_strikes_on_both_branches() {
        for (f, z, count) in [(1., -38., 1), (f64::MAX, 3., 1), (1e-300, 20., 2)] {
            let ranges = intervals(f, z);
            assert_eq!(ranges.len(), count);
            for (a, b) in ranges {
                assert!(a < b);
                assert!(representable(f, log_ratio(z, a)));
                assert!(representable(f, log_ratio(z, b)));
                if a > 0. {
                    assert!(!representable(
                        f,
                        log_ratio(z, f64::from_bits(a.to_bits() - 1))
                    ));
                }
                assert!(!representable(
                    f,
                    log_ratio(z, f64::from_bits(b.to_bits() + 1))
                ));
            }
        }
    }
}
