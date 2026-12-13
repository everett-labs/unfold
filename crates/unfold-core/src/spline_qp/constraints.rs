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
        premiums: &[f64],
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
                let call = near_call.zip(far_call).map(|(near, far)| far - near);
                // A frozen exercise premium on a deep ITM put can force its paired OTM call
                // higher on every pass when immediate exercise is optimal.
                let put = near_put
                    .zip(far_put)
                    .filter(|_| far_x <= 1.03)
                    .map(|(near, far)| {
                        let parity_shift =
                            far_prepaid * (far_x - 1.0) - near_prepaid * (near_x - 1.0);
                        (far - near) + parity_shift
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
                bound.sign * bound.price,
            );
            self.rows.push([(slack, -1.0)], 0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Constraints;
    use super::SplineGrid;
    use super::SplineQuote;
    use super::TailParameters;
    use crate::ContractSpec;
    use crate::ExerciseStyle::American;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::Quote;
    use crate::carry::estimate_carry;
    use crate::spline_qp::find_subinterval_calendar_violations;

    const GRID: SplineGrid<'static> = SplineGrid {
        x: &[0.5, 1.5],
        h: &[1.0],
        n_expiries: 2,
        calendar_pairs: &[(0, 1)],
    };
    const TAILS: TailParameters = TailParameters {
        alpha: 3.0,
        lambda: 4.0,
    };

    #[test]
    fn american_calendar_keeps_the_tightest_eligible_bound_in_strike_order() -> crate::Result<()> {
        let quotes = vec![
            Quote::call(104.0, 1.0, 2.0),
            Quote::put(104.0, 5.0, 6.0),
            Quote::put(75.0, 1.0, 2.0),
            Quote::call(103.0, 2.0, 3.0),
            Quote::put(103.0, 5.0, 6.0),
            Quote::call(100.0, 4.0, 5.0),
            Quote::put(100.0, 4.0, 5.0),
            Quote::call(40.0, 60.0, 61.0),
        ];
        let input = OptionChain::new(
            ContractSpec::linear_spot(American),
            0.01,
            vec![
                ExpiryQuotes::new(0.5, quotes.clone()),
                ExpiryQuotes::new(1.0, quotes),
            ],
        );
        let chain = input.prepare()?;
        let mut carry = estimate_carry(&chain, None, &Default::default())?;
        carry.f = vec![100.0, 100.0];
        carry.a = vec![64.0, 32.0];
        let near = [1.0; 8];
        let far = [4.0, 0.0, 2.0, 2.0, 2.0, 0.5, 1.0, 0.0];
        let mut constraints = Constraints::new(GRID, TAILS, 0);
        let start = constraints.rows.rhs().len();
        constraints.american_calendars(GRID, &chain, &carry, &[near, far].concat());

        // 75 has only a put, 100 binds on the call, 103 on the put after parity.
        // At 104 the tighter put is excluded. 40 is outside the spline grid.
        let bounds = [1.0 + 8.0, -0.5, 1.0 - 32.0 * (1.03 - 1.0), 3.0];
        assert_eq!(&constraints.rows.rhs()[start..], &bounds.map(|b| b / 64.0));
        Ok(())
    }

    #[test]
    fn calendar_cut_catches_a_crossing_between_ordered_knots() {
        // The far call starts 1/32 above the near call at both knots, but its
        // curvature lowers the midpoint by 1/16 relative to the chord.
        let grid = SplineGrid {
            n_expiries: 3,
            calendar_pairs: &[(0, 2)],
            ..GRID
        };
        let calls = [0.625, 0.125, 0.5, 0.0, 0.65625, 0.15625];
        let densities = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5];
        let cuts = find_subinterval_calendar_violations(
            grid.x,
            &calls,
            &densities,
            grid.calendar_pairs,
            1e-7,
        );
        assert_eq!(cuts, [(0, 2, 1.0)]);

        let mut constraints = Constraints::new(grid, TAILS, 0);
        let (near, far, x) = cuts[0];
        constraints.calendar_cut(grid, near, far, x);
        let solution = [
            0.625, 0.125, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.65625, 0.15625, 0.5, 0.5,
        ];
        let values = constraints.rows.residuals(&solution);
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
        let mut constraints = Constraints::new(GRID, TAILS, 2);
        let start = constraints.rows.rhs().len();
        constraints.quote_spreads(GRID, &quotes);
        // Despite the input order, the ask slack comes first. Both slacks exactly
        // cover the distance from the fitted call to their respective bounds.
        let solution = [0.625, 0.125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0625, 0.125];
        assert_eq!(
            &constraints.rows.residuals(&solution)[start..],
            &[0.0, -0.0625, 0.0, -0.125]
        );
    }
}
