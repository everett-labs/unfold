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

//! Linear constraints in Clarabel order. All equalities precede the inequalities,
//! so each subsequent calendar refinement can append rows without renumbering.

use std::collections::BTreeMap;

use clarabel::algebra::CscMatrix;
use clarabel::solver::DefaultSettingsBuilder;
use clarabel::solver::DefaultSolver;
use clarabel::solver::IPSolver;
use clarabel::solver::SupportedConeT;
use exn::ResultExt;

use super::SplineGrid;
use super::SplineQuote;
use super::TailParameters;
use super::quote_slacks;
use crate::carry::CarryCurve;
use crate::chain::OptionKind;
use crate::chain::PreparedChain;
use crate::engine::SolverStatus;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::prices::ExercisePremium;
use crate::sparse::ConstraintRows;

pub(super) struct Constraints {
    rows: ConstraintRows,
    n_equalities: usize,
}

impl Constraints {
    pub(super) fn new(grid: SplineGrid<'_>, tails: TailParameters, n_slacks: usize) -> Self {
        let nodes = grid.n_expiries * grid.x.len();
        let mut constraints = Self {
            rows: ConstraintRows::with_capacity(
                grid.first_slack() + n_slacks,
                3 * nodes + 2 * n_slacks,
                10 * nodes + 6 * n_slacks,
            ),
            n_equalities: 0,
        };
        constraints.spline_continuity(grid);
        constraints.tail_slopes(grid, tails);
        constraints.n_equalities = constraints.rows.rhs().len();

        constraints.shape_bounds(grid, tails);
        constraints.calendar_at_knots(grid);
        constraints
    }

    pub(super) fn solve(
        &self,
        p: &CscMatrix<f64>,
        q: &[f64],
        tolerance: f64,
    ) -> Result<(Vec<f64>, SolverStatus)> {
        let a_csc = self.rows.matrix();
        let cones = [
            SupportedConeT::ZeroConeT(self.n_equalities),
            SupportedConeT::NonnegativeConeT(self.rows.rhs().len() - self.n_equalities),
        ];
        let settings = DefaultSettingsBuilder::default()
            .verbose(false)
            .tol_gap_abs(tolerance)
            .tol_gap_rel(tolerance)
            .tol_feas(tolerance)
            .build()
            .or_raise(|| UnfoldError::solver_failure("invalid spline QP settings"))?;

        let mut solver = DefaultSolver::new(p, q, &a_csc, self.rows.rhs(), &cones, settings)
            .or_raise(|| UnfoldError::solver_failure("spline QP solver initialization failed"))?;
        solver.solve();
        let status = SolverStatus::checked(
            "spline QP",
            solver.solution.status,
            solver.solution.iterations,
            &solver.solution.x,
        )?;
        Ok((solver.solution.x, status))
    }

    // Adjacent cubics already share c and c''. Match c' at the interior knots.
    fn spline_continuity(&mut self, grid: SplineGrid<'_>) {
        for j in 0..grid.n_expiries {
            for i in 1..grid.x.len() - 1 {
                let left = grid.h[i - 1];
                let right = grid.h[i];
                let scale = (left * right).sqrt();
                self.rows.push(
                    [
                        (grid.call(j, i - 1), scale / left),
                        (grid.call(j, i), -scale * (1.0 / left + 1.0 / right)),
                        (grid.call(j, i + 1), scale / right),
                        (grid.density(j, i - 1), -scale * left / 6.0),
                        (grid.density(j, i), -scale * (left + right) / 3.0),
                        (grid.density(j, i + 1), -scale * right / 6.0),
                    ],
                    0.0,
                );
            }
        }
    }

    // Robin conditions: x p'(x) = α p(x) on the left and c'(x) = -λ c(x) on the right.
    fn tail_slopes(&mut self, grid: SplineGrid<'_>, tails: TailParameters) {
        let x0 = grid.x[0];
        let h = grid.h[0];
        for j in 0..grid.n_expiries {
            self.rows.push(
                [
                    (grid.call(j, 0), tails.alpha + x0 / h),
                    (grid.call(j, 1), -x0 / h),
                    (grid.density(j, 0), x0 * h / 3.0),
                    (grid.density(j, 1), x0 * h / 6.0),
                ],
                tails.alpha * (1.0 - x0) + x0,
            );
        }

        let last = grid.x.len() - 1;
        let h = grid.h[last - 1];
        for j in 0..grid.n_expiries {
            self.rows.push(
                [
                    (grid.call(j, last - 1), -1.0 / h),
                    (grid.call(j, last), 1.0 / h + tails.lambda),
                    (grid.density(j, last - 1), h / 6.0),
                    (grid.density(j, last), h / 3.0),
                ],
                0.0,
            );
        }
    }

    fn shape_bounds(&mut self, grid: SplineGrid<'_>, tails: TailParameters) {
        // Linear interpolation of f preserves nonnegativity between knots.
        for j in 0..grid.n_expiries {
            for i in 0..grid.x.len() {
                self.rows.push([(grid.density(j, i), -1.0)], 0.0);
            }
        }

        // 0 ≤ p(x₀) ≤ x₀/α and c(x_last) ≥ 0.
        let x0 = grid.x[0];
        for j in 0..grid.n_expiries {
            self.rows.push([(grid.call(j, 0), -1.0)], x0 - 1.0);
        }
        for j in 0..grid.n_expiries {
            self.rows
                .push([(grid.call(j, 0), 1.0)], (1.0 - x0) + x0 / tails.alpha);
        }
        for j in 0..grid.n_expiries {
            self.rows
                .push([(grid.call(j, grid.x.len() - 1), -1.0)], 0.0);
        }
    }

    fn calendar_at_knots(&mut self, grid: SplineGrid<'_>) {
        for &(near, far) in grid.calendar_pairs {
            for i in 0..grid.x.len() {
                self.rows
                    .push([(grid.call(near, i), 1.0), (grid.call(far, i), -1.0)], 0.0);
            }
        }
    }

    /// Enforce c_near(x) ≤ c_far(x) at the same K/F between knots.
    pub(super) fn calendar_cut(&mut self, grid: SplineGrid<'_>, near: usize, far: usize, x: f64) {
        let basis = grid.basis(x);
        let near = grid.call_terms(near, basis);
        let far = grid.call_terms(far, basis).map(|(col, w)| (col, -w));
        self.rows.push(near.into_iter().chain(far), 0.0);
    }

    /// Compare American prices at the same listed K. Each expiry has its own x = K/F.
    pub(super) fn american_calendars(
        &mut self,
        grid: SplineGrid<'_>,
        chain: &PreparedChain,
        carry: &CarryCurve,
        premiums: &[ExercisePremium],
    ) {
        let mut by_expiry = vec![BTreeMap::new(); grid.n_expiries];
        for (row, &premium) in chain.rows.iter().zip(premiums) {
            let (call, put) = by_expiry[row.expiry]
                .entry(row.strike.to_bits())
                .or_insert((None, None));
            match row.kind {
                OptionKind::Call => *call = Some(premium),
                OptionKind::Put => *put = Some(premium),
            }
        }

        for (j, pair) in by_expiry.windows(2).enumerate() {
            let near_prepaid = carry.a[j];
            let far_prepaid = carry.a[j + 1];
            let inv_near = 1.0 / near_prepaid;
            let ratio = far_prepaid * inv_near;
            for (&strike_bits, &(near_call, near_put)) in &pair[0] {
                let Some(&(far_call, far_put)) = pair[1].get(&strike_bits) else {
                    continue;
                };
                let strike = f64::from_bits(strike_bits);
                let near_x = strike / carry.f[j];
                let far_x = strike / carry.f[j + 1];
                if !grid.contains(near_x) || !grid.contains(far_x) {
                    continue;
                }

                // Put parity changes only the bound, so the tighter side implies both rows.
                let call = near_call
                    .zip(far_call)
                    .map(|(near, far)| far.value() - near.value());
                // A frozen exercise premium on a deep ITM put can force its paired OTM call
                // higher on every pass when immediate exercise is optimal.
                let put = near_put
                    .zip(far_put)
                    .filter(|_| far_x <= 1.03)
                    .map(|(near, far)| {
                        let parity_shift =
                            far_prepaid * (far_x - 1.0) - near_prepaid * (near_x - 1.0);
                        (far.value() - near.value()) + parity_shift
                    });
                let Some(rhs) = call.into_iter().chain(put).reduce(f64::min) else {
                    continue;
                };
                let near = grid.call_terms(j, grid.basis(near_x));
                let far = grid
                    .call_terms(j + 1, grid.basis(far_x))
                    .map(|(col, w)| (col, -ratio * w));
                self.rows.push(near.into_iter().chain(far), rhs * inv_near);
            }
        }
    }

    pub(super) fn quote_spreads(&mut self, grid: SplineGrid<'_>, quotes: &[SplineQuote]) {
        // c - slack ≤ ask, -c - slack ≤ -bid. Each side has its own slack ≥ 0.
        for (slack, bound) in quote_slacks(grid.first_slack(), quotes) {
            let quote = bound.quote;
            let terms = grid
                .call_terms(quote.expiry, quote.basis)
                .map(|(col, w)| (col, bound.sign * w));
            self.rows.push(
                terms.into_iter().chain([(slack, -1.0)]),
                bound.sign * bound.price.value(),
            );
            self.rows.push([(slack, -1.0)], 0.0);
        }
    }
}
