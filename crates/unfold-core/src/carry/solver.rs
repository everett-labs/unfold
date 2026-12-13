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

//! Carry programs can end with shared-forward equalities. The per-expiry
//! conflict check uses P = 0. The joint fit reuses P, A and b when changing q.

use clarabel::algebra::CscMatrix;
use clarabel::solver::DefaultSettingsBuilder;
use clarabel::solver::DefaultSolver;
use clarabel::solver::IPSolver;
use clarabel::solver::SupportedConeT;
use exn::ResultExt;

use super::parity::Interval;
use super::parity::ParityData;
use crate::engine::SolverStatus;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::sparse::ConstraintRows;
use crate::statistics::median;

/// Collect each cone's rows independently so callers can add constraints in any order.
pub(super) struct Constraints {
    inequalities: ConstraintRows,
    equalities: ConstraintRows,
}

impl Constraints {
    pub fn with_capacity(columns: usize, rows: usize, entries: usize) -> Self {
        Self {
            inequalities: ConstraintRows::with_capacity(columns, rows, entries),
            equalities: ConstraintRows::with_capacity(columns, 0, 0),
        }
    }

    pub fn push_inequality(&mut self, terms: impl IntoIterator<Item = (usize, f64)>, rhs: f64) {
        self.inequalities.push(terms, rhs);
    }

    pub fn push_equality(&mut self, terms: impl IntoIterator<Item = (usize, f64)>, rhs: f64) {
        self.equalities.push(terms, rhs);
    }
}

pub(super) struct Program {
    p: CscMatrix<f64>,
    a: CscMatrix<f64>,
    b: Vec<f64>,
    cones: Vec<SupportedConeT<f64>>,
}

impl Program {
    pub fn new(p: CscMatrix<f64>, constraints: Constraints) -> Self {
        let Constraints {
            mut inequalities,
            equalities,
        } = constraints;
        let mut cones = vec![SupportedConeT::NonnegativeConeT(inequalities.rhs().len())];
        if !equalities.rhs().is_empty() {
            cones.push(SupportedConeT::ZeroConeT(equalities.rhs().len()));
            inequalities.append(equalities);
        }
        let (a, b) = inequalities.into_parts();
        Self { p, a, b, cones }
    }

    pub fn solve(&self, stage: &str, q: &[f64]) -> Result<Vec<f64>> {
        let settings = DefaultSettingsBuilder::default()
            .verbose(false)
            .tol_gap_abs(1e-10)
            .tol_gap_rel(1e-10)
            .tol_feas(1e-10)
            .build()
            .or_raise(|| UnfoldError::solver_failure(format!("invalid {stage} settings")))?;
        let mut solver = DefaultSolver::new(&self.p, q, &self.a, &self.b, &self.cones, settings)
            .or_raise(|| UnfoldError::solver_failure(format!("{stage} initialization failed")))?;
        solver.solve();
        let solution = solver.solution;
        SolverStatus::checked(stage, solution.status, solution.iterations, &solution.x)?;
        Ok(solution.x)
    }
}

pub(super) fn conflicts(data: &ParityData, tick: f64) -> Result<Vec<f64>> {
    data.slices
        .iter()
        .map(|slice| {
            let (d_lo, d_hi) = slice.discount_bounds;
            minimax_conflict(&slice.pairs, tick, d_lo, d_hi)
        })
        .collect()
}

/// Minimize ε ≥ 0 such that lower - 2ε ≤ A - K D ≤ upper + 2ε for every
/// strike. Widening both legs by ε widens their difference by 2ε.
fn minimax_conflict(pairs: &[Interval], tick: f64, d_min: f64, d_max: f64) -> Result<f64> {
    if pairs.is_empty() {
        return Ok(0.0);
    }
    const PREPAID: usize = 0;
    const DISCOUNT: usize = 1;
    const EPSILON: usize = 2;

    let mut strikes: Vec<_> = pairs.iter().map(|p| p.strike).collect();
    let scale = median(&mut strikes).max(1e-8);
    let mut constraints = Constraints::with_capacity(3, 2 * pairs.len() + 4, 6 * pairs.len() + 4);
    for pair in pairs {
        let k = pair.strike / scale;
        constraints.push_inequality(
            [(PREPAID, 1.0), (DISCOUNT, -k), (EPSILON, -2.0)],
            pair.upper / scale,
        );
        constraints.push_inequality(
            [(PREPAID, -1.0), (DISCOUNT, k), (EPSILON, -2.0)],
            -pair.lower / scale,
        );
    }
    constraints.push_inequality([(PREPAID, -1.0)], 0.0);
    constraints.push_inequality([(DISCOUNT, -1.0)], -d_min);
    constraints.push_inequality([(DISCOUNT, 1.0)], d_max);
    constraints.push_inequality([(EPSILON, -1.0)], 0.0);

    let lp = Program::new(CscMatrix::zeros((3, 3)), constraints);
    let solution = lp.solve("parity conflict LP", &[0.0, 0.0, 1.0])?;
    Ok((solution[EPSILON].max(0.0) * scale) / tick.max(1e-12))
}

#[cfg(test)]
mod tests {
    use clarabel::algebra::CscMatrix;

    use super::Constraints;
    use super::Program;
    use super::conflicts;
    use crate::ContractSpec;
    use crate::ExerciseStyle::European;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::PremiumStyle;
    use crate::Quote;
    use crate::carry::CarryConfig;
    use crate::carry::estimate_carry;
    use crate::carry::parity;

    #[test]
    fn cone_membership_is_independent_of_insertion_order() -> crate::Result<()> {
        // Maximize y subject to x = 2 and 0 ≤ y ≤ x.
        let mut rows = Constraints::with_capacity(2, 3, 4);
        rows.push_inequality([(1, 1.0), (0, -1.0)], 0.0);
        rows.push_equality([(0, 1.0)], 2.0);
        rows.push_inequality([(1, -1.0)], 0.0);
        let program = Program::new(CscMatrix::zeros((2, 2)), rows);
        let solution = program.solve("mixed constraints", &[0.0, -1.0])?;
        assert!((solution[0] - 2.0).abs() < 1e-8);
        assert!((solution[1] - 2.0).abs() < 1e-8);
        Ok(())
    }

    #[test]
    fn minimax_relaxation_is_in_ticks_per_leg() -> crate::Result<()> {
        // These midpoints imply F = 100 and F = 102 at D = 1. Matching
        // both at 101 needs a unit of slack in C - P, or two 0.25 ticks per leg.
        let quotes = vec![
            Quote::call(100.0, 5.0, 5.0),
            Quote::put(100.0, 5.0, 5.0),
            Quote::call(110.0, 2.0, 2.0),
            Quote::put(110.0, 10.0, 10.0),
        ];
        let spec = ContractSpec::linear_futures(European, PremiumStyle::FuturesStyle);
        let input = OptionChain::new(spec, 0.25, vec![ExpiryQuotes::new(1.0, quotes)]);
        let data = parity::collect(&input.prepare()?, None, &CarryConfig::default())?;
        let ticks = conflicts(&data, 0.25)?;
        assert!((ticks[0] - 2.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn conflict_and_joint_fit_use_the_same_discount_interval() -> crate::Result<()> {
        let spot = ContractSpec::linear_spot(European);
        let future = ContractSpec::linear_futures(European, PremiumStyle::Upfront);
        let margined = ContractSpec::linear_futures(European, PremiumStyle::FuturesStyle);
        let published = Some(100.0);
        // Discount implied by two exact pairs and its nearest feasible value.
        for (spec, forward, t, max_rate, implied, feasible) in [
            (spot, None, 1.0, 0.15, 1.04, 1.04),
            (spot, None, 0.1, 0.15, 1.015, 0.005_f64.exp()),
            (future, published, 1.0, 0.15, 0.90, (-0.06_f64).exp()),
            (future, None, 1.0, 0.15, 0.90, 0.90),
            (future, published, 1.0, 0.03, 0.95, (-0.03_f64).exp()),
            (margined, published, 1.0, 0.15, 1.04, 1.0),
        ] {
            let itm = 2.0 + 5.0 * implied;
            let quotes = vec![
                Quote::call(95.0, itm, itm),
                Quote::put(95.0, 2.0, 2.0),
                Quote::call(105.0, 2.0, 2.0),
                Quote::put(105.0, itm, itm),
            ];
            let mut expiry = ExpiryQuotes::new(t, quotes);
            expiry.public_forward = forward;
            let tick = 0.01;
            let chain = OptionChain::new(spec, tick, vec![expiry]);
            let cfg = CarryConfig {
                allow_negative_rates: true,
                max_rate,
            };
            let carry = estimate_carry(&chain.prepare()?, None, &cfg)?;
            // Split the slope mismatch equally over two strikes and two legs.
            let ticks = 10.0 * (implied - feasible).abs() / (4.0 * tick);
            assert!(
                (carry.parity_conflict_ticks[0] - ticks).abs() < 1e-5,
                "{carry:?}"
            );
            assert!((carry.d[0] - feasible).abs() < 1e-5, "{carry:?}");
        }
        Ok(())
    }
}
