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

//! Broadie–Detemple binomial Black–Scholes rollback. The final interval is
//! analytic. Earlier intervals compare continuation with available exercise.

use crate::american::ExerciseFloor;
use crate::american::ExerciseTree;
use crate::american::grid::ExerciseEvent;
use crate::american::grid::FINE;
use crate::american::grid::Lattice;
use crate::american::grid::Step;
use crate::american::grid::TerminalKnot;
use crate::black::MIN_VARIANCE;
use crate::black::black_price;
use crate::black::norm_cdf;
use crate::carry::log_price_ratio;
use crate::chain::OptionKind;
use crate::prices::ExercisePremium;

pub(super) const MIN_VOL: f64 = 1e-3;
pub(super) const MAX_VOL: f64 = 5.0;
pub(super) const MIN_PROB: f64 = 1e-6;
// Switch to (S + anchor)-scaled rollback before exp(moves * jump) or
// anchor * exp(moves * jump) approaches f64::MAX, or before single-step jump
// makes risk-neutral p fall near MIN_PROB (at jump = 10, p_raw ~ 4.5e-5 >> 1e-6).
pub(super) const OVERFLOW_LOG_LIMIT: f64 = 650.0;
const MAX_UNSCALED_JUMP: f64 = 10.0;

#[inline]
pub(super) fn overflows_spot_scale(anchor: f64, max_moves: f64, jump: f64) -> bool {
    let max_log_ratio = max_moves * jump;
    !max_log_ratio.is_finite()
        || max_log_ratio >= OVERFLOW_LOG_LIMIT
        || anchor.ln() + max_log_ratio >= OVERFLOW_LOG_LIMIT
}

/// Return `(r / (r + 1), 1 / (r + 1))` for `r = exp(log_r)` without overflow or cancellation.
#[inline]
fn sigmoid_pair(log_r: f64) -> (f64, f64) {
    if log_r >= 0.0 {
        let e = (-log_r).exp();
        let denom = 1.0 + e;
        (1.0 / denom, e / denom)
    } else {
        let e = log_r.exp();
        let denom = 1.0 + e;
        (e / denom, 1.0 / denom)
    }
}

/// `(S + anchor)` numéraire parameters for overflow-free binomial rollback.
#[derive(Clone, Copy)]
struct ScaledNumeraire {
    s0: f64,
    strike: f64,
    anchor: f64,
    log_shift: f64,
}

impl ScaledNumeraire {
    #[inline]
    fn new(s0: f64, strike: f64) -> Self {
        let anchor = s0.max(strike);
        Self {
            s0,
            strike,
            anchor,
            log_shift: log_price_ratio(s0, anchor),
        }
    }

    #[inline]
    fn weights(self, log_r: f64) -> (f64, f64) {
        sigmoid_pair(log_r + self.log_shift)
    }

    #[inline]
    fn unscale(self, value: f64) -> f64 {
        self.s0 * value + self.anchor * value
    }

    /// Intrinsic payoff of `S * growth + cash` against `strike`, divided by `S + anchor`.
    #[inline]
    fn intrinsic(
        self,
        kind: OptionKind,
        alpha: f64,
        one_minus_alpha: f64,
        cash: f64,
        growth: f64,
    ) -> f64 {
        if one_minus_alpha == 0.0 {
            return match kind {
                OptionKind::Call => alpha * growth,
                OptionKind::Put => 0.0,
            };
        }
        let cash_ratio = cash / self.anchor;
        let strike_ratio = self.strike / self.anchor;
        match kind {
            OptionKind::Call => {
                (alpha * growth + one_minus_alpha * (cash_ratio - strike_ratio)).max(0.0)
            }
            OptionKind::Put => {
                (one_minus_alpha * (strike_ratio - cash_ratio) - alpha * growth).max(0.0)
            }
        }
    }

    /// Black–Scholes value at `S = s0 * exp(log_r)`, divided by `S + anchor`.
    #[inline]
    fn black(
        self,
        kind: OptionKind,
        log_r: f64,
        s: f64,
        discount: f64,
        yield_discount: f64,
        drift: f64,
    ) -> f64 {
        let (alpha, one_minus_alpha) = self.weights(log_r);
        if self.strike <= 0.0 {
            return match kind {
                OptionKind::Call => alpha * yield_discount,
                OptionKind::Put => 0.0,
            };
        }
        let k_term = if one_minus_alpha == 0.0 {
            0.0
        } else {
            one_minus_alpha * (self.strike / self.anchor) * discount
        };
        if s * s <= MIN_VARIANCE {
            return match kind {
                OptionKind::Call => (alpha * yield_discount - k_term).max(0.0),
                OptionKind::Put => (k_term - alpha * yield_discount).max(0.0),
            };
        }
        let log_ratio = log_r + log_price_ratio(self.s0, self.strike);
        let d1 = (log_ratio + drift) / s + 0.5 * s;
        let d2 = d1 - s;
        match kind {
            OptionKind::Call => {
                (alpha * yield_discount * norm_cdf(d1) - k_term * norm_cdf(d2)).max(0.0)
            }
            OptionKind::Put => {
                (k_term * norm_cdf(-d2) - alpha * yield_discount * norm_cdf(-d1)).max(0.0)
            }
        }
    }
}

/// Discounted rollback weights in `(S + anchor)`-numéraire units.
/// Uses `down = exp(-jump)` exclusively when `up` overflows or pushes raw `p`
/// below `MIN_PROB`, keeping `p * (u - 1) = (g - d) / (1 + d)` finite and exact.
#[inline]
fn scaled_step_weights(step: &Step, up: f64, down: f64, alpha: f64) -> (f64, f64) {
    if up.is_finite() {
        let p_raw = (step.growth - down) / (up - down);
        if p_raw >= MIN_PROB {
            let p = p_raw.min(1.0 - MIN_PROB);
            let du = step.discount * p * (1.0 + alpha * (up - 1.0));
            let dd = step.discount * (1.0 - p) * (1.0 - alpha * (1.0 - down));
            return (du, dd);
        }
    }
    let g_minus_d = (step.growth - down).max(0.0);
    let denom = (1.0 - down * down).max(f64::MIN_POSITIVE);
    let p = (down * g_minus_d / denom).clamp(0.0, 1.0 - MIN_PROB);
    let p_um1 = if step.growth > down {
        g_minus_d / (1.0 + down)
    } else {
        0.0
    };
    let du = step.discount * (p + alpha * p_um1);
    let dd = step.discount * (1.0 - p) * (1.0 - alpha * (1.0 - down));
    (du, dd)
}

// The taper denominator adds two price differences. Scale its roundoff
// threshold with the contract, including the strike for small payoffs.
pub(super) fn taper_threshold(strike: f64, american: f64, intrinsic: f64) -> f64 {
    const TAPER_TOL: f64 = 1e-14;
    TAPER_TOL * strike.max(american).max(intrinsic)
}

pub(crate) struct TreePrices {
    pub american: f64,
    european: f64,
}

impl TreePrices {
    pub fn premium(&self) -> ExercisePremium {
        ExercisePremium::new((self.american - self.european).max(0.0))
    }

    /// Correct the lattice's European pricing error. Taper the correction
    /// as immediate exercise becomes optimal.
    fn corrected(&self, black: f64, intrinsic: f64, strike: f64) -> f64 {
        let continuation_excess = (self.american - intrinsic).max(0.0);
        let sum = continuation_excess + self.premium().value();
        let weight = if sum > taper_threshold(strike, self.american, intrinsic) {
            continuation_excess / sum
        } else {
            1.0
        };
        let corrected = self.american + weight * (black - self.european);
        corrected.max(intrinsic.max(black))
    }
}

impl ExerciseTree {
    // Stopping on one listed date is admissible even when grid spacing or a
    // step discount bound hides the peak. Use the same variance clock as the tree.
    pub(super) fn earlier_exercises(
        &self,
        kind: OptionKind,
        strike: f64,
        sigma: f64,
    ) -> impl Iterator<Item = (f64, f64)> {
        self.earlier_variance_times
            .iter()
            .zip(&self.floor.earlier)
            .map(move |(&t, &(f, d))| (t, black_price(kind, f, strike, t, sigma, d)))
    }

    pub fn price(&self, kind: OptionKind, strike: f64, sigma: f64) -> TreePrices {
        let european = black_price(
            kind,
            self.forward,
            strike,
            self.maturity,
            sigma,
            self.discount,
        );
        let intrinsic = kind.intrinsic(self.floor.underlying, strike);
        let american = match &self.lattice {
            Some(lattice) => lattice
                .rollback(kind, strike, sigma.clamp(MIN_VOL, MAX_VOL))
                .corrected(european, intrinsic, strike),
            None => european.max(intrinsic),
        };
        let american = self
            .earlier_exercises(kind, strike, sigma)
            .fold(american, |value, (_, exercise)| value.max(exercise))
            .max(self.floor.value(kind, strike));
        TreePrices { american, european }
    }
}

impl ExerciseFloor {
    // A variance-spaced tree can skip an earlier maturity where carry
    // changes direction. Exercising only on that date is admissible.
    // Convexity bounds its discounted payoff from below even without
    // knowing the distribution at that date.
    pub(crate) fn value(&self, kind: OptionKind, strike: f64) -> f64 {
        self.maximum(kind, strike).0
    }

    pub(super) fn maximum(&self, kind: OptionKind, strike: f64) -> (f64, Option<usize>) {
        let mut value = kind.intrinsic(self.underlying, strike);
        let mut source = None;
        for (i, &(forward, discount)) in self.earlier.iter().enumerate() {
            let exercise = discount * kind.intrinsic(forward, strike);
            if exercise > value {
                value = exercise;
                source = Some(i);
            }
        }
        (value, source)
    }
}

impl Step {
    fn exercise_cash(&self, kind: OptionKind) -> f64 {
        match kind {
            OptionKind::Call => self.remaining_pv + self.node_dividend,
            OptionKind::Put => self.remaining_pv,
        }
    }
}

impl ExerciseEvent {
    fn exercise_cash(&self, kind: OptionKind) -> f64 {
        match kind {
            OptionKind::Call => self.pv_before,
            OptionKind::Put => self.pv_after,
        }
    }
}

// Average max(g,0) for a linear exercise gap g with a symmetric
// triangular kernel. Half the harmonic mean of opposing gaps gives
// the half-cell change for a centred crossing and limits steep slopes.
// Without a bracket (including at the root) keep the exact decision.
fn exercise(values: &mut [f64], gaps: &[f64]) {
    for j in 0..values.len() {
        let g = gaps[j];
        values[j] += g.max(0.0);
        if j == 0 || j + 1 == values.len() || gaps[j - 1] * gaps[j + 1] >= 0.0 {
            continue;
        }
        let a = gaps[j - 1].abs();
        let b = gaps[j + 1].abs();
        let width = a.min(b) / (1.0 + a.min(b) / a.max(b));
        let overlap = width - g.abs();
        if overlap > 0.0 {
            values[j] += overlap * (overlap / width).powi(2) / 6.0;
        }
    }
}

// Numéraire-invariant counterpart to `exercise`: convert neighbor gaps at
// S_{j-1} = S_j d² and S_{j+1} = S_j u² into node j's `(S_j + anchor)` units
// before forming the triangular smoothing kernel.
fn exercise_scaled(
    values: &mut [f64],
    gaps: &[f64],
    jump: f64,
    log_shift: f64,
    up2: f64,
    down2: f64,
) {
    let width = values.len();
    for j in 0..width {
        let g = gaps[j];
        values[j] += g.max(0.0);
        if j == 0 || j + 1 == width || gaps[j - 1] * gaps[j + 1] >= 0.0 || !up2.is_finite() {
            continue;
        }
        let log_r = (2.0 * j as f64 - (width - 1) as f64) * jump;
        let (alpha, _) = sigmoid_pair(log_r + log_shift);
        let a = gaps[j - 1].abs() * (1.0 - alpha * (1.0 - down2));
        let b = gaps[j + 1].abs() * (1.0 + alpha * (up2 - 1.0));
        if !(a.is_finite() && b.is_finite()) || a == 0.0 || b == 0.0 {
            continue;
        }
        let width_k = a.min(b) / (1.0 + a.min(b) / a.max(b));
        let overlap = width_k - g.abs();
        if overlap > 0.0 {
            values[j] += overlap * (overlap / width_k).powi(2) / 6.0;
        }
    }
}

// The fine nodes at the join are spaced by r in spot, the coarse nodes by
// r². Cubic Lagrange interpolation in spot reproduces affine payoffs. Limit
// the midpoint by monotonicity and the convex secant, using a guard on each
// end so even the outermost intervals have a full stencil.
fn refine(v: &mut [f64], r: f64) {
    let r2 = r * r;
    let r8 = r2 * r2 * r2 * r2;
    let mut fine = [0.0; FINE + 1];
    if !r8.is_finite() {
        for j in 0..=FINE / 2 {
            fine[2 * j] = v[j + 1];
            if j < FINE / 2 {
                let l = v[j + 1];
                let h = v[j + 2];
                fine[2 * j + 1] = l + (h - l) / (r + 1.0);
            }
        }
        v[..=FINE].copy_from_slice(&fine);
        return;
    }
    let d = (r + 1.0).powi(3) * (r2 + 1.0);
    let w = (r2 + r + 1.0).powi(2) / d;
    let z = 1.0 / (d * (r2 - r + 1.0));
    for j in 0..=FINE / 2 {
        fine[2 * j] = v[j + 1];
        if j < FINE / 2 {
            let l = v[j + 1];
            let h = v[j + 2];
            let raw = w * (r2 * l + h / r) - z * (r8 * v[j] + v[j + 3] / r);
            let hi = (r * l + h) / (r + 1.0);
            fine[2 * j + 1] = raw.max(l.min(h)).min(hi);
        }
    }
    v[..=FINE].copy_from_slice(&fine);
}

// Convex secant V(S_M) = (V_L + d V_H) / (1 + d) expressed in (S + anchor)-scaled
// units using only d = exp(-jump) in [0, 1] and alpha_M = S_M / (S_M + anchor).
fn join_midpoint_floor(
    join_step: &Step,
    kind: OptionKind,
    strike: f64,
    spot: f64,
    european: f64,
    cash: f64,
) -> f64 {
    join_step.events.iter().fold(
        european.max(kind.intrinsic(spot + cash, strike)),
        |best, event| {
            let at_event = spot * event.growth + event.exercise_cash(kind);
            best.max(event.discount * kind.intrinsic(at_event, strike))
        },
    )
}

fn refine_scaled(v: &mut [f64], down: f64, jump: f64, log_shift: f64) {
    let mut fine = [0.0; FINE + 1];
    let half = (FINE / 2) as f64;
    let one_minus_d = 1.0 - down;
    let inv_one_plus_d = 1.0 / (1.0 + down);
    for j in 0..=FINE / 2 {
        fine[2 * j] = v[j + 1];
        if j < FINE / 2 {
            let log_m = (2.0 * j as f64 - half + 1.0) * jump;
            let (am, om_m) = sigmoid_pair(log_m + log_shift);
            let wl = (1.0 - am * one_minus_d) * inv_one_plus_d;
            let wh = (1.0 - om_m * one_minus_d) * inv_one_plus_d;
            fine[2 * j + 1] = wl * v[j + 1] + wh * v[j + 2];
        }
    }
    v[..=FINE].copy_from_slice(&fine);
}

impl TerminalKnot {
    pub(super) fn value(&self, kind: OptionKind, strike: f64, spot: f64, s: f64) -> f64 {
        let payoff = if strike <= 0.0 {
            match kind {
                OptionKind::Call => spot,
                OptionKind::Put => 0.0,
            }
        } else if spot <= 0.0 {
            match kind {
                OptionKind::Call => 0.0,
                OptionKind::Put => strike,
            }
        } else if !spot.is_finite() {
            match kind {
                OptionKind::Call => f64::INFINITY,
                OptionKind::Put => 0.0,
            }
        } else if s * s <= MIN_VARIANCE {
            kind.intrinsic(spot, strike)
        } else {
            black_price(kind, spot, strike, 1.0, s, 1.0)
        };
        self.discount * payoff
    }

    fn value_scaled(
        &self,
        numeraire: ScaledNumeraire,
        kind: OptionKind,
        log_r: f64,
        s: f64,
    ) -> f64 {
        self.discount * numeraire.black(kind, log_r, s, 1.0, 1.0, 0.0)
    }
}

impl Lattice {
    // Exercising at a listed expiry is available only to the American leg.
    fn with_terminal_exercise(
        &self,
        kind: OptionKind,
        strike: f64,
        spot: f64,
        sigma: f64,
        continuation: f64,
    ) -> f64 {
        self.last_knots.iter().fold(continuation, |value, knot| {
            let s = sigma * (knot.var_fraction * self.variance_dt).sqrt();
            value.max(knot.value(kind, strike, spot, s))
        })
    }

    fn with_terminal_exercise_scaled(
        &self,
        numeraire: ScaledNumeraire,
        kind: OptionKind,
        log_r: f64,
        sigma: f64,
        continuation: f64,
    ) -> f64 {
        self.last_knots.iter().fold(continuation, |value, knot| {
            let s = sigma * (knot.var_fraction * self.variance_dt).sqrt();
            value.max(knot.value_scaled(numeraire, kind, log_r, s))
        })
    }

    fn rollback(&self, kind: OptionKind, strike: f64, sigma: f64) -> TreePrices {
        if self.fine_steps > 0 {
            return self.refined(kind, strike, sigma);
        }
        let log_up = (sigma * self.variance_dt.sqrt()).max(self.min_log_jump);
        let up = log_up.exp();
        let n = self.steps.len();
        let last = n - 1;
        let anchor = self.escrowed_spot.max(strike);
        if !up.is_finite() || overflows_spot_scale(anchor, last as f64, log_up) {
            return self.rollback_scaled(kind, strike, sigma, log_up, up, (-log_up).exp());
        }
        let down = 1.0 / up;
        let last_vol = sigma * (self.variance_dt / self.last_dt).sqrt();
        let mut spots = vec![0.0; n];
        let mut european = vec![0.0; n];
        let mut american = vec![0.0; n];

        // At N−1 there are N nodes. j counts upward moves, so the spot
        // excluding escrow is S*₀ uʲ d^(N−1−j) with d = 1/u.
        let cash = self.steps[last].exercise_cash(kind);
        for j in 0..n {
            let spot = self.escrowed_spot * ((2.0 * j as f64 - last as f64) * log_up).exp();
            let continuation = self.last_continuation(kind, strike, spot, last_vol);
            let exercise = kind.intrinsic(spot + cash, strike);
            spots[j] = spot;
            european[j] = continuation;
            american[j] = self
                .with_terminal_exercise(kind, strike, spot, sigma, continuation)
                .max(exercise);
        }

        // Visit nodes from low to high so both children are still available
        // when their parent overwrites the lower child.
        for (i, step) in self.steps[..last].iter().enumerate().rev() {
            let p = ((step.growth - down) / (up - down)).clamp(MIN_PROB, 1.0 - MIN_PROB);
            let discounted_up = step.discount * p;
            let discounted_down = step.discount * (1.0 - p);
            let cash = step.exercise_cash(kind);
            // Split the regular rollback from the sparse ex-date sweep.
            // With no inner event iterator the sibling updates vectorize.
            for j in 0..=i {
                let spot = spots[j + 1] * down;
                spots[j] = spot;
                european[j] = discounted_up * european[j + 1] + discounted_down * european[j];
                let value = discounted_up * american[j + 1] + discounted_down * american[j];
                let exercise = kind.intrinsic(spot + cash, strike);
                american[j] = if exercise > value { exercise } else { value };
            }
            for event in &step.events {
                let cash = event.exercise_cash(kind);
                for j in 0..=i {
                    let at_event = spots[j] * event.growth + cash;
                    let exercise = event.discount * kind.intrinsic(at_event, strike);
                    if exercise > american[j] {
                        american[j] = exercise;
                    }
                }
            }
        }
        TreePrices {
            american: american[0],
            european: european[0],
        }
    }

    // Exact (S + anchor)-numéraire rollback when extreme steps or maturity would
    // overflow S*₀ exp(moves * jump). Scaled values stay bounded for both
    // calls and puts, and recover exact contract prices via (S*₀ + anchor) Ṽ₀ at root.
    fn rollback_scaled(
        &self,
        kind: OptionKind,
        strike: f64,
        sigma: f64,
        log_up: f64,
        up: f64,
        down: f64,
    ) -> TreePrices {
        let numeraire = ScaledNumeraire::new(self.escrowed_spot, strike);
        let n = self.steps.len();
        let last = n - 1;
        let last_vol = sigma * (self.variance_dt / self.last_dt).sqrt();
        let mut european = vec![0.0; n];
        let mut american = vec![0.0; n];

        let cash = self.steps[last].exercise_cash(kind);
        for j in 0..n {
            let log_r = (2.0 * j as f64 - last as f64) * log_up;
            let (alpha, one_minus_alpha) = numeraire.weights(log_r);
            let continuation = self.last_continuation_scaled(numeraire, kind, log_r, last_vol);
            let exercise = numeraire.intrinsic(kind, alpha, one_minus_alpha, cash, 1.0);
            european[j] = continuation;
            american[j] = self
                .with_terminal_exercise_scaled(numeraire, kind, log_r, sigma, continuation)
                .max(exercise);
        }

        for (i, step) in self.steps[..last].iter().enumerate().rev() {
            let cash = step.exercise_cash(kind);
            for j in 0..=i {
                let log_r = (2.0 * j as f64 - i as f64) * log_up;
                let (alpha, one_minus_alpha) = numeraire.weights(log_r);
                let (du, dd) = scaled_step_weights(step, up, down, alpha);
                european[j] = du * european[j + 1] + dd * european[j];
                let value = du * american[j + 1] + dd * american[j];
                let exercise = numeraire.intrinsic(kind, alpha, one_minus_alpha, cash, 1.0);
                american[j] = if exercise > value { exercise } else { value };
            }
            for event in &step.events {
                let cash = event.exercise_cash(kind);
                for (j, cell) in american[..=i].iter_mut().enumerate() {
                    let log_r = (2.0 * j as f64 - i as f64) * log_up;
                    let (alpha, one_minus_alpha) = numeraire.weights(log_r);
                    let exercise = event.discount
                        * numeraire.intrinsic(kind, alpha, one_minus_alpha, cash, event.growth);
                    if exercise > *cell {
                        *cell = exercise;
                    }
                }
            }
        }
        TreePrices {
            american: numeraire.unscale(american[0]),
            european: numeraire.unscale(european[0]),
        }
    }

    // Resolve the first exercise decisions on a finer grid. At the
    // join 4J fine moves span 2J coarse moves, plus two cubic guards.
    fn refined(&self, kind: OptionKind, strike: f64, sigma: f64) -> TreePrices {
        let jump = (sigma * self.variance_dt.sqrt()).max(self.min_log_jump);
        let mut up = jump.exp();
        let last = self.steps.len() - 1;
        let join = self.fine_steps;
        let mut width = last - join + join / 2 + 3;
        let anchor = self.escrowed_spot.max(strike);
        if !up.is_finite() || overflows_spot_scale(anchor, (width - 1) as f64, jump) {
            return self.refined_scaled(kind, strike, sigma, jump, up, (-jump).exp());
        }
        let mut down = 1.0 / up;
        let mut spots = vec![0.0; width];
        let mut european = vec![0.0; width];
        let mut american = vec![0.0; width];
        let mut gaps = vec![0.0; width];
        let cash = self.steps[last].exercise_cash(kind);
        let last_vol = sigma * (self.variance_dt / self.last_dt).sqrt();
        for j in 0..width {
            let moves = 2.0 * j as f64 - (width - 1) as f64;
            spots[j] = self.escrowed_spot * (moves * jump).exp();
            european[j] = self.last_continuation(kind, strike, spots[j], last_vol);
            american[j] = self.with_terminal_exercise(kind, strike, spots[j], sigma, european[j]);
            gaps[j] = kind.intrinsic(spots[j] + cash, strike) - american[j];
        }
        exercise(&mut american, &gaps);
        for (i, step) in self.steps[..last].iter().enumerate().rev() {
            if i + 1 == join {
                debug_assert_eq!(width, join / 2 + 3);
                refine(&mut american, up);
                refine(&mut european, up);
                width = join + 1;
                up = (0.5 * jump).exp();
                down = 1.0 / up;
                let join_step = &self.steps[join];
                let cash = join_step.exercise_cash(kind);
                for (j, s) in spots[..width].iter_mut().enumerate() {
                    *s = self.escrowed_spot * ((j as f64 - join as f64 / 2.0) * jump).exp();
                    // The cubic stencil has negative outer weights. Restore
                    // all admissible alternatives at inserted midpoints, including
                    // any off-grid events attached to the join interval.
                    if j % 2 == 1 {
                        let mut floor = european[j].max(kind.intrinsic(*s + cash, strike));
                        for event in &join_step.events {
                            let at_event = *s * event.growth + event.exercise_cash(kind);
                            floor = floor.max(event.discount * kind.intrinsic(at_event, strike));
                        }
                        american[j] = american[j].max(floor);
                    }
                }
            }
            width -= 1;
            let p = ((step.growth - down) / (up - down)).clamp(MIN_PROB, 1.0 - MIN_PROB);
            let du = step.discount * p;
            let dd = step.discount * (1.0 - p);
            let cash = step.exercise_cash(kind);
            for j in 0..width {
                spots[j] = spots[j + 1] * down;
                european[j] = du * european[j + 1] + dd * european[j];
                american[j] = du * american[j + 1] + dd * american[j];
                gaps[j] = kind.intrinsic(spots[j] + cash, strike) - american[j];
            }
            exercise(&mut american[..width], &gaps[..width]);
            for event in &step.events {
                let cash = event.exercise_cash(kind);
                for j in 0..width {
                    let at_event = spots[j] * event.growth + cash;
                    gaps[j] = event.discount * kind.intrinsic(at_event, strike) - american[j];
                }
                exercise(&mut american[..width], &gaps[..width]);
            }
        }
        TreePrices {
            american: american[0],
            european: european[0],
        }
    }

    fn refined_scaled(
        &self,
        kind: OptionKind,
        strike: f64,
        sigma: f64,
        jump: f64,
        mut up: f64,
        mut down: f64,
    ) -> TreePrices {
        let numeraire = ScaledNumeraire::new(self.escrowed_spot, strike);
        let last = self.steps.len() - 1;
        let join = self.fine_steps;
        let mut width = last - join + join / 2 + 3;
        let mut european = vec![0.0; width];
        let mut american = vec![0.0; width];
        let mut gaps = vec![0.0; width];
        let cash = self.steps[last].exercise_cash(kind);
        let last_vol = sigma * (self.variance_dt / self.last_dt).sqrt();
        for j in 0..width {
            let log_r = (2.0 * j as f64 - (width - 1) as f64) * jump;
            let (alpha, one_minus_alpha) = numeraire.weights(log_r);
            european[j] = self.last_continuation_scaled(numeraire, kind, log_r, last_vol);
            american[j] =
                self.with_terminal_exercise_scaled(numeraire, kind, log_r, sigma, european[j]);
            let intrinsic = numeraire.intrinsic(kind, alpha, one_minus_alpha, cash, 1.0);
            gaps[j] = intrinsic - american[j];
        }
        exercise_scaled(
            &mut american,
            &gaps,
            jump,
            numeraire.log_shift,
            up * up,
            down * down,
        );

        let mut scaled = true;
        let mut spots = Vec::new();
        let mut step_jump = jump;
        for (i, step) in self.steps[..last].iter().enumerate().rev() {
            if i + 1 == join {
                debug_assert_eq!(width, join / 2 + 3);
                // Unscale the narrow 19-node join slice only when jump is moderate
                // enough to keep fine-step p_raw >> MIN_PROB and r^8 * v[j] finite.
                if up.is_finite()
                    && jump <= MAX_UNSCALED_JUMP
                    && !overflows_spot_scale(numeraire.anchor, (width + 1) as f64, jump)
                {
                    for j in 0..width {
                        let log_r = (2.0 * j as f64 - (width - 1) as f64) * jump;
                        let spot = numeraire.s0 * log_r.exp();
                        american[j] = american[j] * spot + american[j] * numeraire.anchor;
                        european[j] = european[j] * spot + european[j] * numeraire.anchor;
                    }
                    refine(&mut american, up);
                    refine(&mut european, up);
                    scaled = false;
                    width = join + 1;
                    up = (0.5 * jump).exp();
                    down = (-0.5 * jump).exp();
                    spots.resize(width, 0.0);
                    let join_step = &self.steps[join];
                    let cash = join_step.exercise_cash(kind);
                    for (j, s) in spots[..width].iter_mut().enumerate() {
                        *s = numeraire.s0 * ((j as f64 - join as f64 / 2.0) * jump).exp();
                        if j % 2 == 1 {
                            let floor =
                                join_midpoint_floor(join_step, kind, strike, *s, european[j], cash);
                            american[j] = american[j].max(floor);
                        }
                    }
                } else {
                    refine_scaled(&mut american, down, jump, numeraire.log_shift);
                    refine_scaled(&mut european, down, jump, numeraire.log_shift);
                    width = join + 1;
                    step_jump = 0.5 * jump;
                    up = step_jump.exp();
                    down = (-step_jump).exp();
                    let join_step = &self.steps[join];
                    let cash = join_step.exercise_cash(kind);
                    for j in (1..width).step_by(2) {
                        let log_r = (2.0 * j as f64 - (width - 1) as f64) * step_jump;
                        let (alpha, one_minus_alpha) = numeraire.weights(log_r);
                        let floor = join_step.events.iter().fold(
                            european[j].max(numeraire.intrinsic(
                                kind,
                                alpha,
                                one_minus_alpha,
                                cash,
                                1.0,
                            )),
                            |best, event| {
                                let ex = event.discount
                                    * numeraire.intrinsic(
                                        kind,
                                        alpha,
                                        one_minus_alpha,
                                        event.exercise_cash(kind),
                                        event.growth,
                                    );
                                best.max(ex)
                            },
                        );
                        american[j] = american[j].max(floor);
                    }
                }
            }
            width -= 1;
            let cash = step.exercise_cash(kind);
            if !scaled {
                let p = ((step.growth - down) / (up - down)).clamp(MIN_PROB, 1.0 - MIN_PROB);
                let du = step.discount * p;
                let dd = step.discount * (1.0 - p);
                for j in 0..width {
                    spots[j] = spots[j + 1] * down;
                    european[j] = du * european[j + 1] + dd * european[j];
                    american[j] = du * american[j + 1] + dd * american[j];
                    gaps[j] = kind.intrinsic(spots[j] + cash, strike) - american[j];
                }
                exercise(&mut american[..width], &gaps[..width]);
                for event in &step.events {
                    let cash = event.exercise_cash(kind);
                    for j in 0..width {
                        let at_event = spots[j] * event.growth + cash;
                        gaps[j] = event.discount * kind.intrinsic(at_event, strike) - american[j];
                    }
                    exercise(&mut american[..width], &gaps[..width]);
                }
            } else {
                for j in 0..width {
                    let log_r = (2.0 * j as f64 - (width - 1) as f64) * step_jump;
                    let (alpha, one_minus_alpha) = numeraire.weights(log_r);
                    let (du_s, dd_s) = scaled_step_weights(step, up, down, alpha);
                    european[j] = du_s * european[j + 1] + dd_s * european[j];
                    american[j] = du_s * american[j + 1] + dd_s * american[j];
                    let intrinsic = numeraire.intrinsic(kind, alpha, one_minus_alpha, cash, 1.0);
                    gaps[j] = intrinsic - american[j];
                }
                exercise_scaled(
                    &mut american[..width],
                    &gaps[..width],
                    step_jump,
                    numeraire.log_shift,
                    up * up,
                    down * down,
                );
                for event in &step.events {
                    let cash = event.exercise_cash(kind);
                    for j in 0..width {
                        let log_r = (2.0 * j as f64 - (width - 1) as f64) * step_jump;
                        let (alpha, one_minus_alpha) = numeraire.weights(log_r);
                        let ex = event.discount
                            * numeraire.intrinsic(kind, alpha, one_minus_alpha, cash, event.growth);
                        gaps[j] = ex - american[j];
                    }
                    exercise_scaled(
                        &mut american[..width],
                        &gaps[..width],
                        step_jump,
                        numeraire.log_shift,
                        up * up,
                        down * down,
                    );
                }
            }
        }
        if scaled {
            TreePrices {
                american: numeraire.unscale(american[0]),
                european: numeraire.unscale(european[0]),
            }
        } else {
            TreePrices {
                american: american[0],
                european: european[0],
            }
        }
    }

    fn last_continuation_scaled(
        &self,
        numeraire: ScaledNumeraire,
        kind: OptionKind,
        log_r: f64,
        sigma: f64,
    ) -> f64 {
        let dt = self.last_dt;
        let r = self.last_rate;
        let q = self.last_yield;
        let discount = (-r * dt).exp();
        let yield_discount = (-q * dt).exp();
        let s = sigma * dt.sqrt();
        numeraire.black(kind, log_r, s, discount, yield_discount, (r - q) * dt)
    }

    /// Black–Scholes over the last calendar interval, with volatility
    /// rescaled to spend exactly one step's variance.
    #[inline]
    pub(super) fn last_continuation(
        &self,
        kind: OptionKind,
        strike: f64,
        spot: f64,
        sigma: f64,
    ) -> f64 {
        let dt = self.last_dt;
        let r = self.last_rate;
        let q = self.last_yield;
        let discount = (-r * dt).exp();
        let yield_discount = (-q * dt).exp();
        if strike <= 0.0 {
            return match kind {
                OptionKind::Call => spot * yield_discount,
                OptionKind::Put => 0.0,
            };
        }
        if spot <= 0.0 {
            return match kind {
                OptionKind::Call => 0.0,
                OptionKind::Put => strike * discount,
            };
        }
        if !spot.is_finite() {
            return match kind {
                OptionKind::Call => f64::INFINITY,
                OptionKind::Put => 0.0,
            };
        }
        let s = sigma * dt.sqrt();
        let log_ratio = log_price_ratio(spot, strike);
        let d1 = (log_ratio + (r - q) * dt) / s + 0.5 * s;
        let d2 = d1 - s;
        match kind {
            OptionKind::Call => {
                spot * yield_discount * norm_cdf(d1) - strike * discount * norm_cdf(d2)
            }
            OptionKind::Put => {
                strike * discount * norm_cdf(-d2) - spot * yield_discount * norm_cdf(-d1)
            }
        }
    }
}

#[cfg(test)]
mod tests;
