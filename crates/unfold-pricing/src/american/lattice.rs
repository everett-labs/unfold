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

//! Broadie–Detemple binomial Black–Scholes rollback. The final interval is
//! analytic. Earlier intervals compare continuation with available exercise.

use crate::OptionKind;
use crate::american::grid::FINE;
use crate::american::grid::Grid;
use crate::american::grid::Resolution;
use crate::american::grid::Step;
use crate::american::grid::finite_max;
use crate::american::grid::payoff;

pub(super) const MIN_VOL: f64 = 1e-3;
pub(super) const MAX_VOL: f64 = 5.0;
pub(super) const MIN_PROB: f64 = 1e-6;

pub(super) struct Roots {
    pub(super) american: f64,
    pub(super) european: f64,
}

impl Roots {
    const INVALID: Self = Self {
        american: f64::NAN,
        european: f64::NAN,
    };
}

pub(super) fn rollback(grid: &Grid, kind: OptionKind, strike: f64, sigma: f64) -> Roots {
    let log_jump = finite_max(sigma * grid.variance_dt.sqrt(), grid.min_log_jump);
    let rollback = Rollback {
        grid,
        kind,
        strike,
        sigma,
        log_jump,
        coarse: Jump::new(log_jump),
        terminal_vol: grid.terminal.volatility(sigma, grid.variance_dt),
    };
    match grid.resolution {
        Resolution::Uniform => rollback.uniform(),
        Resolution::Refined => rollback.refined(),
    }
}

struct Rollback<'a> {
    grid: &'a Grid,
    kind: OptionKind,
    strike: f64,
    sigma: f64,
    log_jump: f64,
    coarse: Jump,
    terminal_vol: f64,
}

impl Rollback<'_> {
    fn terminal_node(&self, j: usize, width: usize) -> Option<TerminalNode> {
        let grid = self.grid;
        let moves = 2.0 * j as f64 - (width - 1) as f64;
        let spot = grid.escrowed_spot * (moves * self.log_jump).exp();
        if !spot.is_finite() {
            return None;
        }
        let european = grid
            .terminal
            .continuation(self.kind, self.strike, spot, self.terminal_vol);
        Some(TerminalNode { spot, european })
    }

    // Earlier listed expiries are available only to the American leg.
    fn with_terminal_exercise(&self, node: &TerminalNode) -> f64 {
        let grid = self.grid;
        let knots = &grid.terminal.knots;
        knots.iter().fold(node.european, |value, knot| {
            let s = self.sigma * knot.scale(grid.variance_dt);
            finite_max(value, knot.value(self.kind, self.strike, node.spot, s))
        })
    }

    fn uniform(&self) -> Roots {
        let grid = self.grid;
        let kind = self.kind;
        let strike = self.strike;
        let down = self.coarse.down;
        let n = grid.steps.len();
        let last = n - 1;
        let mut spots = vec![0.0; n];
        let mut european = vec![0.0; n];
        let mut american = vec![0.0; n];

        // At N−1 there are N nodes. j counts upward moves, so the spot
        // excluding escrow is S*₀ uʲ d^(N−1−j) with d = 1/u.
        let cash = grid.steps[last].exercise_cash(kind);
        for j in 0..n {
            let Some(node) = self.terminal_node(j, n) else {
                return Roots::INVALID;
            };
            let exercise = payoff(kind, node.spot + cash, strike);
            spots[j] = node.spot;
            european[j] = node.european;
            american[j] = finite_max(self.with_terminal_exercise(&node), exercise);
        }

        // Visit nodes from low to high so both children are still available
        // when their parent overwrites the lower child.
        for (i, step) in grid.steps[..last].iter().enumerate().rev() {
            let (du, dd) = self.coarse.weights(step);
            let cash = step.exercise_cash(kind);
            // Split the regular rollback from the sparse ex-date sweep.
            // With no inner event iterator the sibling updates vectorize.
            for j in 0..=i {
                let spot = spots[j + 1] * down;
                spots[j] = spot;
                european[j] = du * european[j + 1] + dd * european[j];
                let value = du * american[j + 1] + dd * american[j];
                let exercise = payoff(kind, spot + cash, strike);
                american[j] = finite_max(value, exercise);
            }
            for event in &step.events {
                let cash = event.exercise_cash(kind);
                for j in 0..=i {
                    let at_event = spots[j] * event.growth + cash;
                    let exercise = event.discount * payoff(kind, at_event, strike);
                    american[j] = finite_max(american[j], exercise);
                }
            }
        }
        Roots {
            american: american[0],
            european: european[0],
        }
    }

    // At the join 4J fine moves span 2J coarse moves, plus two cubic guards.
    fn refined(&self) -> Roots {
        let grid = self.grid;
        let kind = self.kind;
        let strike = self.strike;
        let mut jump = self.coarse;
        let last = grid.steps.len() - 1;
        let mut width = last - FINE + FINE / 2 + 3;
        let mut spots = vec![0.0; width];
        let mut european = vec![0.0; width];
        let mut american = vec![0.0; width];
        let mut gaps = vec![0.0; width];
        let cash = grid.steps[last].exercise_cash(kind);
        for j in 0..width {
            let Some(node) = self.terminal_node(j, width) else {
                return Roots::INVALID;
            };
            spots[j] = node.spot;
            european[j] = node.european;
            american[j] = self.with_terminal_exercise(&node);
            gaps[j] = payoff(kind, node.spot + cash, strike) - american[j];
        }
        exercise(&mut american, &gaps);
        for (i, step) in grid.steps[..last].iter().enumerate().rev() {
            if i + 1 == FINE {
                debug_assert_eq!(width, FINE / 2 + 3);
                jump = self.join(&mut spots, &mut american, &mut european);
                width = FINE + 1;
            }
            width -= 1;
            let (du, dd) = jump.weights(step);
            let cash = step.exercise_cash(kind);
            for j in 0..width {
                spots[j] = spots[j + 1] * jump.down;
                european[j] = du * european[j + 1] + dd * european[j];
                american[j] = du * american[j + 1] + dd * american[j];
                gaps[j] = payoff(kind, spots[j] + cash, strike) - american[j];
            }
            exercise(&mut american[..width], &gaps[..width]);
            for event in &step.events {
                let cash = event.exercise_cash(kind);
                for j in 0..width {
                    let at_event = spots[j] * event.growth + cash;
                    gaps[j] = event.discount * payoff(kind, at_event, strike) - american[j];
                }
                exercise(&mut american[..width], &gaps[..width]);
            }
        }
        Roots {
            american: american[0],
            european: european[0],
        }
    }

    fn join(&self, spots: &mut [f64], american: &mut [f64], european: &mut [f64]) -> Jump {
        refine(american, self.coarse.up);
        refine(european, self.coarse.up);
        let fine = Jump::new(0.5 * self.log_jump);
        let step = &self.grid.steps[FINE];
        let kind = self.kind;
        let strike = self.strike;
        let cash = step.exercise_cash(kind);
        for (j, spot) in spots[..=FINE].iter_mut().enumerate() {
            let moves = j as f64 - FINE as f64 / 2.0;
            *spot = self.grid.escrowed_spot * (moves * self.log_jump).exp();
            // The cubic stencil has negative outer weights. Restore all
            // admissible alternatives at inserted midpoints, including
            // off-grid events attached to the join interval.
            if j % 2 == 1 {
                let mut floor = finite_max(european[j], payoff(kind, *spot + cash, strike));
                for event in &step.events {
                    let at_event = *spot * event.growth + event.exercise_cash(kind);
                    floor = finite_max(floor, event.discount * payoff(kind, at_event, strike));
                }
                american[j] = finite_max(american[j], floor);
            }
        }
        fine
    }
}

struct TerminalNode {
    spot: f64,
    european: f64,
}

#[derive(Clone, Copy)]
struct Jump {
    up: f64,
    down: f64,
}

impl Jump {
    fn new(log_jump: f64) -> Self {
        let up = log_jump.exp();
        Self { up, down: 1.0 / up }
    }

    fn weights(self, step: &Step) -> (f64, f64) {
        let p = ((step.growth - self.down) / (self.up - self.down)).clamp(MIN_PROB, 1.0 - MIN_PROB);
        (step.discount * p, step.discount * (1.0 - p))
    }
}

// Average max(g,0) for a linear exercise gap g with a symmetric
// triangular kernel. Half the harmonic mean of opposing gaps gives
// the half-cell change for a centred crossing and limits steep slopes.
// Without a bracket (including at the root) keep the exact decision.
fn exercise(values: &mut [f64], gaps: &[f64]) {
    for j in 0..values.len() {
        let g = gaps[j];
        values[j] += finite_max(g, 0.0);
        if j == 0 || j + 1 == values.len() {
            continue;
        }
        let left = gaps[j - 1];
        let right = gaps[j + 1];
        let crosses = (left > 0.0 && right < 0.0) || (left < 0.0 && right > 0.0);
        if !crosses || !left.is_finite() || !right.is_finite() {
            continue;
        }
        let a = left.abs();
        let b = right.abs();
        let width = a.min(b) / (1.0 + a.min(b) / a.max(b));
        let overlap = width - g.abs();
        if overlap > 0.0 {
            values[j] += overlap * (overlap / width).powi(2) / 6.0;
        }
    }
}

// The fine nodes at the join are spaced by r in spot, the coarse nodes by
// r². Cubic Lagrange interpolation in spot reproduces affine payoffs. Limit
// the midpoint by monotonicity and the convex secant, using a guard on each
// end so even the outermost intervals have a full stencil.
fn refine(v: &mut [f64], r: f64) {
    let r2 = r * r;
    let d = (r + 1.0).powi(3) * (r2 + 1.0);
    let w = (r2 + r + 1.0).powi(2) / d;
    let z = 1.0 / (d * (r2 - r + 1.0));
    let mut fine = [0.0; FINE + 1];
    for j in 0..=FINE / 2 {
        fine[2 * j] = v[j + 1];
        if j < FINE / 2 {
            let l = v[j + 1];
            let h = v[j + 2];
            let raw = w * (r2 * l + h / r) - z * (r.powi(8) * v[j] + v[j + 3] / r);
            let hi = (r * l + h) / (r + 1.0);
            fine[2 * j + 1] = if raw.is_finite() && hi.is_finite() {
                raw.max(l.min(h)).min(hi)
            } else {
                f64::NAN
            };
        }
    }

    v[..=FINE].copy_from_slice(&fine);
}

#[cfg(test)]
mod tests;
