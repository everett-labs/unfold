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
use crate::sparse::CooBuilder;

pub(super) struct Constraints {
    entries: Vec<(usize, usize, f64)>,
    rhs: Vec<f64>,
    n_equalities: usize,
}

impl Constraints {
    pub(super) fn new(grid: SplineGrid<'_>, tails: TailParameters, n_slacks: usize) -> Self {
        let nodes = grid.n_expiries * grid.x.len();
        let mut rows = Self {
            entries: Vec::with_capacity(10 * nodes + 6 * n_slacks),
            rhs: Vec::with_capacity(3 * nodes + 2 * n_slacks),
            n_equalities: 0,
        };
        rows.spline_continuity(grid);
        rows.tail_slopes(grid, tails);
        rows.n_equalities = rows.rhs.len();

        rows.shape_bounds(grid, tails);
        rows.calendar_at_knots(grid);
        rows
    }

    fn push(&mut self, terms: impl IntoIterator<Item = (usize, f64)>, rhs: f64) {
        let row = self.rhs.len();
        self.entries
            .extend(terms.into_iter().map(|(col, value)| (row, col, value)));
        self.rhs.push(rhs);
    }

    pub(super) fn solve(
        &self,
        p: &CscMatrix<f64>,
        q: &[f64],
        tolerance: f64,
    ) -> Result<(Vec<f64>, SolverStatus)> {
        let a_csc = self.matrix(q.len());
        let cones = [
            SupportedConeT::ZeroConeT(self.n_equalities),
            SupportedConeT::NonnegativeConeT(self.rhs.len() - self.n_equalities),
        ];
        let settings = DefaultSettingsBuilder::default()
            .verbose(false)
            .tol_gap_abs(tolerance)
            .tol_gap_rel(tolerance)
            .tol_feas(tolerance)
            .build()
            .or_raise(|| UnfoldError::solver_failure("invalid spline QP settings"))?;

        let mut solver = DefaultSolver::new(p, q, &a_csc, &self.rhs, &cones, settings)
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

    fn matrix(&self, n_vars: usize) -> CscMatrix<f64> {
        let mut matrix = CooBuilder::with_capacity(self.rhs.len(), n_vars, self.entries.len());
        for &(row, col, value) in &self.entries {
            matrix.push(row, col, value);
        }
        matrix.into_csc()
    }

    // Adjacent cubics already share c and c''. Match c' at the interior knots.
    fn spline_continuity(&mut self, grid: SplineGrid<'_>) {
        for j in 0..grid.n_expiries {
            for i in 1..grid.x.len() - 1 {
                let left = grid.h[i - 1];
                let right = grid.h[i];
                let scale = (left * right).sqrt();
                self.push(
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
            self.push(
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
            self.push(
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
                self.push([(grid.density(j, i), -1.0)], 0.0);
            }
        }

        // 0 ≤ p(x₀) ≤ x₀/α and c(x_last) ≥ 0.
        let x0 = grid.x[0];
        for j in 0..grid.n_expiries {
            self.push([(grid.call(j, 0), -1.0)], x0 - 1.0);
        }
        for j in 0..grid.n_expiries {
            self.push([(grid.call(j, 0), 1.0)], (1.0 - x0) + x0 / tails.alpha);
        }
        for j in 0..grid.n_expiries {
            self.push([(grid.call(j, grid.x.len() - 1), -1.0)], 0.0);
        }
    }

    fn calendar_at_knots(&mut self, grid: SplineGrid<'_>) {
        for j in 0..grid.n_expiries - 1 {
            for i in 0..grid.x.len() {
                self.push([(grid.call(j, i), 1.0), (grid.call(j + 1, i), -1.0)], 0.0);
            }
        }
    }

    /// Enforce c_j(x) ≤ c_{j+1}(x) at the same K/F between knots.
    pub(super) fn calendar_cut(&mut self, grid: SplineGrid<'_>, j: usize, x: f64) {
        let basis = grid.basis(x);
        let near = grid.call_terms(j, basis);
        let far = grid.call_terms(j + 1, basis).map(|(col, w)| (col, -w));
        self.push(near.into_iter().chain(far), 0.0);
    }

    /// Compare American prices at the same listed K. Each expiry has its own x = K/F.
    pub(super) fn american_calendars(
        &mut self,
        grid: SplineGrid<'_>,
        chain: &PreparedChain,
        carry: &CarryCurve,
        premiums: &[f64],
    ) {
        let mut by_expiry = vec![BTreeMap::new(); grid.n_expiries];
        for (row, &premium) in chain.rows.iter().zip(premiums) {
            by_expiry[row.expiry].insert(
                (row.strike.to_bits(), row.kind == OptionKind::Call),
                premium,
            );
        }

        for (j, pair) in by_expiry.windows(2).enumerate() {
            let near_prepaid = carry.a[j];
            let far_prepaid = carry.a[j + 1];
            let inv_near = 1.0 / near_prepaid;
            let ratio = far_prepaid * inv_near;
            for (&(strike_bits, is_call), &near_premium) in &pair[0] {
                let Some(&far_premium) = pair[1].get(&(strike_bits, is_call)) else {
                    continue;
                };
                let strike = f64::from_bits(strike_bits);
                let near_x = strike / carry.f[j];
                let far_x = strike / carry.f[j + 1];
                if !grid.contains(near_x) || !grid.contains(far_x) {
                    continue;
                }
                // A frozen exercise premium on a deep ITM put can force its paired OTM call
                // higher on every pass when immediate exercise is optimal.
                if !is_call && far_x > 1.03 {
                    continue;
                }

                // Price = A * c(x) + exercise premium, plus A * (x - 1) for puts.
                // Divide both sides by the near expiry's prepaid forward A.
                let parity_shift = if is_call {
                    0.0
                } else {
                    far_prepaid * (far_x - 1.0) - near_prepaid * (near_x - 1.0)
                };
                let rhs = (far_premium - near_premium) + parity_shift;
                let near = grid.call_terms(j, grid.basis(near_x));
                let far = grid
                    .call_terms(j + 1, grid.basis(far_x))
                    .map(|(col, w)| (col, -ratio * w));
                self.push(near.into_iter().chain(far), rhs * inv_near);
            }
        }
    }

    pub(super) fn quote_spreads(
        &mut self,
        grid: SplineGrid<'_>,
        quotes: &[SplineQuote],
        first_slack: usize,
    ) {
        // c - slack ≤ ask, -c - slack ≤ -bid. Each side has its own slack ≥ 0.
        for (slack, bound) in quote_slacks(first_slack, quotes) {
            let quote = bound.quote;
            let terms = grid
                .call_terms(quote.expiry, quote.basis)
                .map(|(col, w)| (col, bound.sign * w));
            self.push(
                terms.into_iter().chain([(slack, -1.0)]),
                bound.sign * bound.price,
            );
            self.push([(slack, -1.0)], 0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Constraints;
    use super::SplineGrid;
    use super::SplineQuote;
    use super::TailParameters;
    use crate::spline_qp::find_subinterval_calendar_violations;

    const GRID: SplineGrid<'static> = SplineGrid {
        x: &[0.5, 1.5],
        h: &[1.0],
        n_expiries: 2,
    };
    const TAILS: TailParameters = TailParameters {
        alpha: 3.0,
        lambda: 4.0,
    };

    // Positive residuals violate A z ≤ b.
    fn residuals(rows: &Constraints, solution: &[f64]) -> Vec<f64> {
        let mut values: Vec<_> = rows.rhs.iter().map(|b| -b).collect();
        for &(row, col, coefficient) in &rows.entries {
            values[row] += coefficient * solution[col];
        }
        values
    }

    #[test]
    fn calendar_cut_catches_a_crossing_between_ordered_knots() {
        // The far call starts 1/32 above the near call at both knots, but its
        // curvature lowers the midpoint by 1/16 relative to the chord.
        let calls = [0.625, 0.125, 0.65625, 0.15625];
        let densities = [0.0, 0.0, 0.5, 0.5];
        let cuts = find_subinterval_calendar_violations(GRID.x, &calls, &densities, 2, 1e-7);
        assert_eq!(cuts, [(0, 1.0)]);

        let mut rows = Constraints::new(GRID, TAILS, 0);
        let (j, x) = cuts[0];
        rows.calendar_cut(GRID, j, x);
        let solution = [0.625, 0.125, 0.0, 0.0, 0.65625, 0.15625, 0.5, 0.5];
        let values = residuals(&rows, &solution);
        assert_eq!(values.last(), Some(&(1.0 / 32.0)));
    }

    #[test]
    fn each_quoted_side_uses_its_own_slack() {
        let quote = |x, bid, ask| SplineQuote {
            expiry: 0,
            basis: GRID.basis(x),
            bid,
            ask,
            scale: 1.0,
            weight: 1.0,
            midpoint: None,
        };
        let quotes = [quote(0.5, Some(0.75), None), quote(1.5, None, Some(0.0625))];
        let mut rows = Constraints::new(GRID, TAILS, 2);
        let start = rows.rhs.len();
        rows.quote_spreads(GRID, &quotes, 8);
        // Despite the input order, the ask slack comes first. Both slacks exactly
        // cover the distance from the fitted call to their respective bounds.
        let solution = [0.625, 0.125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0625, 0.125];
        assert_eq!(
            &residuals(&rows, &solution)[start..],
            &[0.0, -0.0625, 0.0, -0.125]
        );
    }
}
