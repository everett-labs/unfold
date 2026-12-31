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

use std::convert::Infallible;
use std::f64::consts::FRAC_1_SQRT_2;
use std::f64::consts::PI;
use std::result;

use exn::bail;

use crate::black::black_forward_delta;
use crate::black::black_otm_price_at_fixed_d1;
use crate::black::erfcx;
use crate::black::norm_cdf_inv;
use crate::black::norm_pdf;
use crate::chain::OptionKind;
use crate::chain::OptionKind::Call;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::expiry::Mixture;
use crate::expiry::Ratio;
use crate::expiry::Source;
use crate::spline_qp::Curve;
use crate::spline_qp::Surface;
use crate::validation::positive;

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
        positive("delta multiplier", m)?;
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
    Ok((tail > 0.).then(|| sign * norm_cdf_inv(tail)))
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
    match bisect_with::<Infallible>(a, b, |x| Ok(valid(x))) {
        Ok(value) => value,
        Err(never) => match never {},
    }
}

fn try_bisect(a: f64, b: f64, valid: impl Fn(f64) -> Result<bool>) -> Result<f64> {
    bisect_with(a, b, valid)
}

fn bisect_with<E>(
    a: f64,
    b: f64,
    valid: impl Fn(f64) -> result::Result<bool, E>,
) -> result::Result<f64, E> {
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
        let call: f64 = self
            .active()
            .map(|(w, curve)| {
                let (left, right) = curve.join_bounds();
                let price = if j == left {
                    intrinsic + curve.put
                } else if j == right {
                    curve.right
                } else {
                    curve.call(j)
                };
                w * price
            })
            .sum();
        (call - intrinsic).max(0.)
    }

    fn joins(self) -> Vec<f64> {
        let mut joins = self
            .active()
            .flat_map(|(_, c)| {
                let (left, right) = c.join_bounds();
                [left, right]
            })
            .collect::<Vec<_>>();
        joins.sort_unstable_by(f64::total_cmp);
        joins.dedup();
        joins
    }
}

// On each branch q = |d2| = sqrt(z² + 2 ln x). For the price residual H,
// G = H'/(x q) = N + (1 + c') for d2 > 0, N - c' otherwise, where
// N = phi(q)/q - Phi(-q) > 0. Thus only slopes outside [-1, 0] need cuts.
// Keep the normal term and its derivatives in logs: both the normal and
// the analytic wing can underflow at the same strike.
fn log_normal(q: f64) -> f64 {
    let mills = (PI / 2.).sqrt() * erfcx(q * FRAC_1_SQRT_2);
    norm_pdf(0.).ln() - 0.5 * q * q - q.ln() + (-q * mills).ln_1p()
}

// log(-x N') = log(phi(q)/q³).
fn log_weight(q: f64) -> f64 {
    norm_pdf(0.).ln() - 0.5 * q * q - 3. * q.ln()
}

// Only signs matter for bisection. Factor out the largest magnitude
// before adding terms a * exp(b), including the singular limit at q = 0.
fn scaled_sum<const N: usize>(terms: [(f64, f64); N]) -> f64 {
    let logs = terms.map(|(a, b)| a.abs().ln() + b);
    let peak = logs.into_iter().fold(f64::NEG_INFINITY, f64::max);
    if peak == f64::NEG_INFINITY {
        return 0.;
    }
    logs.into_iter()
        .zip(terms)
        .map(|(log, (a, _))| {
            let size = if log == peak { 1. } else { (log - peak).exp() };
            size.copysign(a)
        })
        .sum()
}

#[derive(Clone, Copy)]
struct Power {
    join: f64,
    alpha: f64,
    put: f64,
}

impl Power {
    fn new(curve: &Curve) -> Self {
        Self {
            join: curve.breaks()[0],
            alpha: curve.tails().0,
            put: curve.put,
        }
    }

    // Log magnitude of the put slope, excluding the intrinsic call slope.
    fn log_slope(self, x: f64) -> f64 {
        let log_x = if x > 0.5 * self.join {
            ((x - self.join) / self.join).ln_1p()
        } else {
            x.ln() - self.join.ln()
        };
        self.put.abs().ln() + self.alpha.ln() - self.join.ln() + (self.alpha - 1.) * log_x
    }
}

#[derive(Clone, Copy)]
struct Exponential {
    join: f64,
    rate: f64,
    call: f64,
}

impl Exponential {
    fn new(curve: &Curve) -> Self {
        Self {
            join: curve.join_bounds().1,
            rate: curve.tails().1,
            call: curve.right,
        }
    }

    fn log_slope(self, x: f64) -> f64 {
        self.call.abs().ln() + self.rate.ln() - self.rate * (x - self.join)
    }
}

fn left_tail_cuts(mix: Mixture<'_>, end: f64, z: f64, mut split: impl FnMut(f64, bool)) {
    if z <= 0. {
        return;
    }
    let turn = log_ratio(z, z).exp();
    if turn >= end {
        return;
    }
    let mut powers = mix.active().map(|(w, c)| (w, Power::new(c)));
    let Some((w, a)) = powers.next() else {
        return;
    };
    let (v, b) = powers.next().unwrap_or((0., a));
    let (p, r) = (a.alpha - 1., b.alpha - 1.);
    let q = |x| abs_d2(z, turn, x);
    for sign in [-1., 1.] {
        if sign > 0. && a.put >= 0. && b.put >= 0. {
            continue;
        }
        if sign < 0. && a.log_slope(end) <= 0. && b.log_slope(end) <= 0. {
            continue;
        }
        let u = sign * w.copysign(a.put);
        let t = sign * v.copysign(b.put);
        let mut points = vec![turn, end];
        // With D = x d/dx, (D-p)DG removes the first power. Its normal
        // term is positive and decreasing, the remaining power grows in
        // magnitude. Its one possible zero splits DG / x^p into monotone
        // intervals, even for opposite signs and nearly equal powers.
        if t > 0. && r < p {
            split_at_zeros(&mut points, |x| {
                let h = q(x);
                scaled_sum([
                    (1., log_weight(h) + (1. + p + 3. / h.powi(2)).ln()),
                    (-v, b.log_slope(x) + r.ln() + (r - p).abs().ln()),
                ])
            });
        }
        split_at_zeros(&mut points, |x| {
            scaled_sum([
                (-1., log_weight(q(x))),
                (u, a.log_slope(x) + p.ln()),
                (t, b.log_slope(x) + r.ln()),
            ])
        });
        split_at_zeros(&mut points, |x| {
            scaled_sum([
                (if sign < 0. { 1. } else { 0. }, 0.),
                (u, a.log_slope(x)),
                (t, b.log_slope(x)),
                (1., log_normal(q(x))),
            ])
        });
        for x in points {
            split(x, sign > 0.);
        }
    }
}

fn right_tail_cuts(mix: Mixture<'_>, start: f64, z: f64, mut split: impl FnMut(f64, bool)) {
    // Only d2 < 0 is reachable here, so even c' < -1 is harmless.
    // At a positive blended call, c' can be positive only if the faster
    // exponential is negative. Nonpositive calls have no strict IV.
    let mut wings = mix.active().map(|(w, c)| (w, Exponential::new(c)));
    let Some((w, fast)) = wings.next() else {
        return;
    };
    let Some((v, slow)) = wings.next() else {
        return;
    };
    if fast.call >= 0. || slow.call <= 0. || fast.rate <= slow.rate {
        return;
    }
    // G times exp(fast.rate * x) is strictly convex: the negative term
    // becomes constant, the other exponential grows, and N is log-convex
    // (the integral from x to infinity of log-convex phi(q)/(x q³)).
    let q = |x| abs_d2(z, 0., x);
    let mut points = vec![start, f64::MAX];
    split_at_zeros(&mut points, |x| {
        scaled_sum([
            (fast.rate, log_normal(q(x))),
            (-1., log_weight(q(x)) - x.ln()),
            (v, (fast.rate - slow.rate).ln() + slow.log_slope(x)),
        ])
    });
    split_at_zeros(&mut points, |x| {
        scaled_sum([
            (1., log_normal(q(x))),
            (v, slow.log_slope(x)),
            (-w, fast.log_slope(x)),
        ])
    });
    for x in points {
        split(x, false);
    }
}

#[derive(Clone, Copy)]
enum Wing {
    Power(Power),
    Exponential(Exponential),
}

impl Wing {
    // Signed log magnitude of derivative n, excluding intrinsic value.
    fn derivative(self, x: f64, n: i32) -> (f64, f64) {
        match self {
            Self::Power(p) => {
                if p.put == 0. {
                    return (0., 0.);
                }
                let mut sign = p.put.signum();
                let mut log = p.log_slope(x);
                for i in 1..n {
                    let factor = p.alpha - f64::from(i);
                    if factor == 0. {
                        return (0., 0.);
                    }
                    sign *= factor.signum();
                    log += factor.abs().ln() - x.ln();
                }
                (sign, log)
            }
            Self::Exponential(e) => {
                if e.call == 0. {
                    return (0., 0.);
                }
                let sign = if n % 2 == 0 {
                    e.call.signum()
                } else {
                    -e.call.signum()
                };
                (sign, e.log_slope(x) + f64::from(n - 1) * e.rate.ln())
            }
        }
    }
}

fn stationary_cuts(
    [_, linear, quadratic, cubic]: [f64; 4],
    wing: Option<(f64, Wing)>,
    a: f64,
    b: f64,
    z: f64,
    mut split: impl FnMut(f64, bool),
) {
    let width = b - a;
    let u = |x: f64| (x - a) / width;
    let turn = if z > 0. { log_ratio(z, z).exp() } else { 1. };
    let q = |x| abs_d2(z, turn, x);
    let derivative = |x, n| {
        wing.map_or((0., 0.), |(w, tail)| {
            let (sign, log) = tail.derivative(x, n);
            (w * sign, log)
        })
    };
    for sign in [-1., 1.] {
        let lo = a.max(turn);
        let hi = if sign > 0. { b.min(1.) } else { b };
        if lo >= hi {
            continue;
        }
        let mut points = vec![lo, hi];
        // G''' = sign * c'''' - N3. A positive power contribution
        // grows after multiplication by x^4, while x^4 N3 decreases.
        // For an exponential, log(N3 / |c''''|) has increasing derivative.
        // Split there first so both possible zeros of G''' are bracketed.
        let (fourth, _) = derivative(lo, 4);
        if sign * fourth > 0. {
            if let Some((_, Wing::Exponential(e))) = wing {
                split_at_zeros(&mut points, |x| {
                    let v = 1. / q(x).powi(2);
                    let ratio = (18. + v * (75. + 105. * v)) / (6. + v * (15. + 15. * v));
                    e.rate - (4. + v * ratio) / x
                });
            }
            split_at_zeros(&mut points, |x| {
                let h = q(x);
                let v = 1. / h.powi(2);
                let n3 = log_weight(h) - 3. * x.ln() + (6. + v * (15. + 15. * v)).ln();
                n3 - fourth.abs().ln() - derivative(x, 4).1
            });
        }
        // The cubic contributes a constant to G''. Keep its derivatives
        // in local coordinates: even width^-3 alone can overflow.
        split_at_zeros(&mut points, |x| {
            let h = q(x);
            let (s, log) = derivative(x, 3);
            scaled_sum([
                (1., log_weight(h) - 2. * x.ln() + (2. + 3. / h.powi(2)).ln()),
                (sign * 6. * cubic, -3. * width.ln()),
                (sign * s, log),
            ])
        });
        split_at_zeros(&mut points, |x| {
            let (s, log) = derivative(x, 2);
            scaled_sum([
                (-1., log_weight(q(x)) - x.ln()),
                (
                    sign * (6. * cubic * u(x) + 2. * quadratic),
                    -2. * width.ln(),
                ),
                (sign * s, log),
            ])
        });
        split_at_zeros(&mut points, |x| {
            let (s, log) = derivative(x, 1);
            let intrinsic = match wing {
                Some((w, Wing::Power(_))) => w,
                _ => 0.,
            };
            let adjustment = if sign > 0. { 1. - intrinsic } else { intrinsic };
            let t = u(x);
            let slope = (3. * cubic * t + 2. * quadratic) * t + linear;
            scaled_sum([
                (adjustment, 0.),
                (sign * slope, -width.ln()),
                (sign * s, log),
                (1., log_normal(q(x))),
            ])
        });
        for x in points {
            split(x, sign > 0.);
        }
    }
}

fn spline_cuts(mix: Mixture<'_>, z: f64, mut split: impl FnMut(f64, bool)) {
    let mut knots = mix
        .active()
        .flat_map(|(_, c)| c.breaks().iter().copied())
        .collect::<Vec<_>>();
    knots.sort_unstable_by(f64::total_cmp);
    knots.dedup();
    let (Some(&first), Some(&last)) = (knots.first(), knots.last()) else {
        return;
    };
    left_tail_cuts(mix, first, z, &mut split);
    right_tail_cuts(mix, last, z, &mut split);

    // Nested joins leave at least one spline and at most one analytic
    // wing on every elementary interval of the union.
    for span in knots.windows(2) {
        let (a, b) = (span[0], span[1]);
        let mut piece = [0.; 4];
        let mut wing = None;
        let mut check = false;
        for (w, curve) in mix.active() {
            let (left, right) = curve.join_bounds();
            if b <= left {
                let p = Power::new(curve);
                check |= p.put < 0. || p.log_slope(b) > 0.;
                wing = Some((w, Wing::Power(p)));
            } else if a >= right {
                let e = Exponential::new(curve);
                check |= e.call < 0. || e.log_slope(a) > 0.;
                wing = Some((w, Wing::Exponential(e)));
            } else {
                let local = curve.restricted_piece(a, b);
                check |= violates_slope_bounds(local, b - a);
                for (out, coefficient) in piece.iter_mut().zip(local) {
                    *out += w * coefficient;
                }
            }
        }
        if check {
            stationary_cuts(piece, wing, a, b, z, &mut split);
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
        match self.source {
            Source::Mixture(mix) => {
                for j in mix.joins() {
                    split(a, turn, j, Some(j));
                    split(turn, b, j, Some(j));
                }
                spline_cuts(mix, z, |x, positive_d2| {
                    let (lo, hi) = if positive_d2 { (a, turn) } else { (turn, b) };
                    split(lo, hi, x, None);
                });
            }
            Source::Contracted(c) => {
                split(a, turn, c.wing.log_end, None);
                split(turn, b, c.wing.log_end, None);
            }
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
        let black = |s| black_otm_price_at_fixed_d1(self.z, s);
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
        Source::Mixture(mix) => mix
            .joins()
            .into_iter()
            .map(|x| (f * x).to_bits())
            .collect::<Vec<_>>(),
        Source::Contracted(_) => Vec::new(),
    };
    // For deltas indistinguishable at rounding precision, prefer the closest join strike.
    let rank = |p: DeltaPoint| {
        let distance = joins
            .iter()
            .fold(33, |d, k| d.min(k.abs_diff(p.strike.to_bits())));
        let floor = tolerance.min(16. * f64::EPSILON * d);
        let err = (p.delta - target).abs();
        (err.max(floor), distance, err)
    };
    let delta_at = |k: f64, iv: f64| m * black_forward_delta(kind, k / f, iv * sqrt_t);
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
mod tests;
