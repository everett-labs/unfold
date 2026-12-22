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

use super::ExerciseTree;
use super::grid::Lattice;
use super::grid::Step;
use crate::black::black_price;
use crate::black::norm_cdf;
use crate::chain::OptionKind;
use crate::prices::ExercisePremium;

pub(super) const MIN_VOL: f64 = 1e-3;
pub(super) const MAX_VOL: f64 = 5.0;
pub(super) const MIN_PROB: f64 = 1e-6;
pub(super) const TAPER_TOL: f64 = 1e-14;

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
    fn corrected(&self, black: f64, intrinsic: f64) -> f64 {
        let continuation_excess = (self.american - intrinsic).max(0.0);
        let sum = continuation_excess + self.premium().value();
        let weight = if sum > TAPER_TOL {
            continuation_excess / sum
        } else {
            1.0
        };
        let corrected = self.american + weight * (black - self.european);
        corrected.max(intrinsic.max(black))
    }
}

impl ExerciseTree {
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
                .corrected(european, intrinsic),
            None => european.max(intrinsic),
        };
        let american = american.max(self.floor.value(kind, strike));
        TreePrices { american, european }
    }
}

impl super::ExerciseFloor {
    // A variance-spaced tree can skip an earlier maturity where carry
    // changes direction. Exercising only on that date is admissible.
    // Convexity bounds its discounted payoff from below even without
    // knowing the distribution at that date.
    pub(crate) fn value(&self, kind: OptionKind, strike: f64) -> f64 {
        self.earlier
            .iter()
            .map(|&(forward, discount)| discount * kind.intrinsic(forward, strike))
            .fold(kind.intrinsic(self.underlying, strike), f64::max)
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

impl Lattice {
    fn rollback(&self, kind: OptionKind, strike: f64, sigma: f64) -> TreePrices {
        let log_up = (sigma * self.variance_dt.sqrt()).max(self.min_log_jump);
        let up = log_up.exp();
        let down = 1.0 / up;
        let n = self.steps.len();
        let last = n - 1;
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
            american[j] = continuation.max(exercise);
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
                let cash = match kind {
                    OptionKind::Call => event.pv_before,
                    OptionKind::Put => event.pv_after,
                };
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
        let s = sigma * dt.sqrt();
        let d1 = ((spot / strike).ln() + (r - q + 0.5 * sigma * sigma) * dt) / s;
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
