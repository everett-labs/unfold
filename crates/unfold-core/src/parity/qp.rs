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

//! Carry programs can end with shared-forward equalities. The per-expiry
//! conflict check uses P = 0. The joint fit reuses P, A and b when changing q.

use clarabel::algebra::CscMatrix;
use clarabel::solver::DefaultSettingsBuilder;
use clarabel::solver::DefaultSolver;
use clarabel::solver::IPSolver;
use clarabel::solver::SolverStatus as ClarabelStatus;
use clarabel::solver::SupportedConeT;
use exn::ResultExt;
use exn::bail;
use unfold_math::median;
use unfold_math::scaled_product;

use crate::parity::pairs::Interval;
use crate::parity::pairs::ParitySlice;
use crate::parity::pairs::active_pairs;
use crate::parity::pairs::slice_tick;
use crate::parity::sparse::ConstraintRows;
use crate::pricing::carry::DiscountBounds;
use crate::support::error::Result;
use crate::support::error::SolverStatus;
use crate::support::error::UnfoldError;

/// Collect each cone's rows independently so callers can add constraints in any order.
pub(super) struct Constraints {
    inequalities: ConstraintRows,
    equalities: ConstraintRows,
}

impl Constraints {
    pub(super) fn with_capacity(columns: usize, rows: usize, entries: usize) -> Self {
        Self {
            inequalities: ConstraintRows::with_capacity(columns, rows, entries),
            equalities: ConstraintRows::with_capacity(columns, 0, 0),
        }
    }

    pub(super) fn push_inequality(
        &mut self,
        terms: impl IntoIterator<Item = (usize, f64)>,
        rhs: f64,
    ) {
        self.inequalities.push(terms, rhs);
    }

    pub(super) fn push_equality(
        &mut self,
        terms: impl IntoIterator<Item = (usize, f64)>,
        rhs: f64,
    ) {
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
    pub(super) fn new(p: CscMatrix<f64>, constraints: Constraints) -> Self {
        let mut rows = constraints.inequalities;
        let mut cones = vec![SupportedConeT::NonnegativeConeT(rows.rhs().len())];
        let equalities = constraints.equalities;
        if !equalities.rhs().is_empty() {
            cones.push(SupportedConeT::ZeroConeT(equalities.rhs().len()));
            rows.append(equalities);
        }
        let (a, b) = rows.into_parts();
        Self { p, a, b, cones }
    }

    pub(super) fn solve(&self, stage: &str, q: &[f64]) -> Result<Vec<f64>> {
        if !self.p.nzval.iter().all(|v| v.is_finite())
            || !q.iter().all(|v| v.is_finite())
            || !self.a.nzval.iter().all(|v| v.is_finite())
            || !self.b.iter().all(|v| v.is_finite())
        {
            bail!(UnfoldError::solver_failure(format!(
                "non-finite {stage} QP data"
            )));
        }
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
        checked_status(stage, solution.status, solution.iterations, &solution.x)?;
        Ok(solution.x)
    }
}

impl ParitySlice {
    pub(super) fn measure_conflict(&self) -> Result<f64> {
        // The consensus discount already respects both rate bounds.
        if self.has_overlap() {
            return Ok(0.0);
        }
        minimax_conflict(&self.pairs, self.discount_bounds)
    }
}

fn checked_status(
    stage: &str,
    status: ClarabelStatus,
    iterations: u32,
    solution: &[f64],
) -> Result<SolverStatus> {
    if solution.iter().all(|v| v.is_finite()) {
        match status {
            ClarabelStatus::Solved => return Ok(SolverStatus::Solved),
            ClarabelStatus::AlmostSolved => return Ok(SolverStatus::AlmostSolved),
            _ => {}
        }
    }
    bail!(UnfoldError::solver_failure(format!(
        "{stage} solver failed (status={status:?}, iterations={iterations})"
    )))
}

/// Minimize the largest reliability-weighted interval violation. Widening
/// both legs by one tick widens their difference by the sum of their ticks.
fn minimax_conflict(pairs: &[Interval], bounds: DiscountBounds) -> Result<f64> {
    const PREPAID: usize = 0;
    const DISCOUNT: usize = 1;
    const EPSILON: usize = 2;

    // Express epsilon in price units at a typical strike to keep the
    // coefficients near two even for contracts with very small ticks.
    let mut strikes: Vec<_> = active_pairs(pairs).map(|p| p.strike).collect();
    if strikes.is_empty() {
        return Ok(0.0);
    }
    let tick = slice_tick(pairs);
    let scale = median(&mut strikes);
    if !(tick.is_finite() && tick > 0.0 && scale.is_finite() && scale > 0.0) {
        return Ok(0.0);
    }
    let mut constraints = Constraints::with_capacity(3, 2 * pairs.len() + 4, 6 * pairs.len() + 4);
    for pair in active_pairs(pairs) {
        // The joint fit weights squared residuals by reliability. This LP
        // measures absolute distances in ticks, so use the square root.
        let w = pair.reliability.sqrt();
        let widening = pair.pair_tick / tick;
        let k = w * pair.strike / scale;
        if let Some(limit) = pair.upper {
            constraints.push_inequality(
                [(PREPAID, w), (DISCOUNT, -k), (EPSILON, -widening)],
                w * limit / scale,
            );
        }
        if let Some(limit) = pair.lower {
            constraints.push_inequality(
                [(PREPAID, -w), (DISCOUNT, k), (EPSILON, -widening)],
                -w * limit / scale,
            );
        }
    }
    constraints.push_inequality([(PREPAID, -1.0)], 0.0);
    constraints.push_inequality([(DISCOUNT, -1.0)], -bounds.lo());
    constraints.push_inequality([(DISCOUNT, 1.0)], bounds.hi());
    constraints.push_inequality([(EPSILON, -1.0)], 0.0);

    let lp = Program::new(CscMatrix::zeros((3, 3)), constraints);
    let solution = lp.solve("parity conflict LP", &[0.0, 0.0, 1.0])?;
    Ok(scaled_product(
        &[solution[EPSILON].max(0.0), scale],
        &[tick],
    ))
}

#[cfg(test)]
mod tests {
    use approx::abs_diff_eq;
    use approx::assert_abs_diff_eq;
    use clarabel::solver::SolverStatus as ClarabelStatus;

    use crate::ContractSpec;
    use crate::ErrorKind;
    use crate::ExerciseStyle::European;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::PremiumStyle;
    use crate::Quote;
    use crate::parity::ParitySolver;
    use crate::parity::config::CarryConfig;
    use crate::parity::pairs;
    use crate::parity::qp::checked_status;
    use crate::parity::qp::minimax_conflict;
    use crate::support::error::SolverStatus;
    use crate::support::testing::pair;

    fn check_conflict(input: &OptionChain, expected: f64) -> crate::Result<()> {
        let data = pairs::collect(&input.prepare()?, &CarryConfig::default())?;
        assert_abs_diff_eq!(data.slices[0].measure_conflict()?, expected, epsilon = 1e-6);
        Ok(())
    }

    #[test]
    fn solver_status_requires_convergence_and_finite_values() {
        let checked =
            |status, x: &[f64]| checked_status("test", status, 1, x).map_err(|e| e.kind());
        let failure = Err(ErrorKind::SolverFailure);
        for (status, expected) in [
            (ClarabelStatus::Solved, SolverStatus::Solved),
            (ClarabelStatus::AlmostSolved, SolverStatus::AlmostSolved),
        ] {
            assert_eq!(checked(status, &[0.0, -1.0, 2.0]), Ok(expected));
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert_eq!(checked(status, &[bad]), failure);
                assert_eq!(checked(status, &[0.0, bad, 2.0]), failure);
            }
        }
        for status in [
            ClarabelStatus::MaxIterations,
            ClarabelStatus::PrimalInfeasible,
            ClarabelStatus::NumericalError,
        ] {
            assert_eq!(checked(status, &[0.0]), failure);
        }
    }

    #[test]
    fn a_shifted_block_needs_a_majority_to_identify_it() -> crate::Result<()> {
        let spot = ContractSpec::linear_spot(European);
        let margined = ContractSpec::linear_futures(European, PremiumStyle::FuturesStyle);
        // Four clean strikes against three shifted ones split each clean
        // strike's slope votes evenly. A three-against-three tie at fixed D
        // instead needs the full (0.24 - 0.04) / 4 widening on each leg.
        for (spec, count, conflict) in [(spot, 7, 0.0), (margined, 6, 5.0)] {
            let mut quotes = Vec::new();
            for i in 0..count {
                let k = 100.0 + f64::from(i);
                let call = 110.0 - k + if i >= count - 3 { 0.24 } else { 0.0 };
                quotes.extend(pair(k, call, 10., 0.01));
            }
            for _ in 0..2 {
                let expiry = ExpiryQuotes::new(1.0, quotes.clone());
                let input = OptionChain::new(spec, 0.01, vec![expiry]);
                let chain = input.prepare()?;
                let cfg = CarryConfig::default();
                let data = pairs::collect(&chain, &cfg)?;
                assert_abs_diff_eq!(data.slices[0].measure_conflict()?, conflict, epsilon = 1e-6);
                let carry = ParitySolver::new(&cfg).estimate(&chain)?;
                let forward = carry.f[0];
                if count == 6 {
                    // The linear loss can be flat between the two groups.
                    assert!((100.02..100.22).contains(&forward));
                } else {
                    assert_abs_diff_eq!(forward, 100.0, epsilon = input.tick);
                    let discount = carry.discount_factors().map_or(1.0, |d| d[0]);
                    for i in 0..count - 3 {
                        let k = 100.0 + f64::from(i);
                        let clean_call = 110.0 - k;
                        let parity = discount * (forward - k);
                        assert!(
                            (clean_call - 0.01 - 10.01..=clean_call + 0.01 - 9.99)
                                .contains(&parity)
                        );
                    }
                }
                quotes.reverse();
            }
        }
        Ok(())
    }

    #[test]
    fn overlap_shortcut_matches_the_full_conflict_lp() -> crate::Result<()> {
        let spec = ContractSpec::linear_futures(European, PremiumStyle::FuturesStyle);
        let check = |shift| -> crate::Result<f64> {
            let mut quotes = vec![Quote::call(95.0, 6.0, 6.01)];
            if let Some(shift) = shift {
                for k in [99.0, 100.0, 101.0, 102.0] {
                    let call = 105.0 - k + if k == 102.0 { shift } else { 0.0 };
                    quotes.extend(pair(k, call, 5., 0.01));
                }
            }
            let mut expiry = ExpiryQuotes::new(1.0, quotes);
            expiry.public_forward = Some(100.0);
            let input = OptionChain::new(spec, 0.01, vec![expiry]);
            let data = pairs::collect(&input.prepare()?, &CarryConfig::default())?;
            let actual = data.slices[0].measure_conflict()?;
            // With no pairs only the overlap shortcut is meaningful.
            if shift.is_none() {
                return Ok(actual);
            }
            let slice = &data.slices[0];
            let reversed: Vec<_> = slice.pairs.iter().rev().copied().collect();
            let lp = minimax_conflict(&reversed, slice.discount_bounds)?;
            assert_abs_diff_eq!(actual, lp, epsilon = 1e-6);
            Ok(actual)
        };
        // Four ticks just close the overlap. One more would cost a quarter
        // tick per leg at full reliability. A larger outlier is rejected.
        assert_abs_diff_eq!(check(None)?, 0.0, epsilon = 1e-6);
        assert_abs_diff_eq!(check(Some(0.04))?, 0.0, epsilon = 1e-6);
        let partial = check(Some(0.05))?;
        assert!(partial > 0.0 && partial < 0.25);
        assert_abs_diff_eq!(check(Some(0.07))?, 0.0, epsilon = 1e-6);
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
            // This wide pair leaves the optimum free and keeps the median
            // tick fixed when the put at K=110 changes.
            Quote::call(105.0, 1.0, 5.0),
            Quote::put(105.0, 5.0, 7.0),
        ];
        let spec = ContractSpec::linear_futures(European, PremiumStyle::FuturesStyle);
        let mut input = OptionChain::new(spec, 0.25, vec![ExpiryQuotes::new(1.0, quotes)]);
        // Changing only the K=110 put makes one tick per leg close the
        // entire gap: 0.25 + 0.25 at K=100 and 0.25 + 1.25 at K=110.
        for (put_tick, expected) in [(None, 2.0), (Some(1.25), 1.0)] {
            input.expiries[0].quotes[3].tick = put_tick;
            check_conflict(&input, expected)?;
        }

        // One tick per leg closes the 4.2e-4 * k gap between the first two strikes
        // across tiny and huge scales well beyond any fixed 1e-12/1e-8 floor.
        for k in [1e-150, 1e-8, 1e150] {
            let gap = 4.2e-4 * k;
            let mid = 1e-2 * k;
            let base_tick = 1e-5 * k;
            let coarse_tick = 2e-4 * k;
            let mut quotes = [
                Quote::call(k, mid, mid),
                Quote::put(k, mid, mid),
                Quote::call(k + gap, mid, mid),
                Quote::put(k + gap, mid, mid),
                Quote::call(k + 0.5 * gap, mid, 2.0 * mid),
                Quote::put(k + 0.5 * gap, mid, 2.0 * mid),
            ];
            for q in &mut quotes[2..4] {
                q.tick = Some(coarse_tick);
            }
            for count in [4, 6] {
                let expiry = ExpiryQuotes::new(1.0, quotes[..count].to_vec());
                let input = OptionChain::new(spec, base_tick, vec![expiry]);
                check_conflict(&input, 1.0)?;
            }
        }

        // Each pair permits A > 0 alone. Together they imply D = 0.5 and
        // A = 0 or -2. In the latter case the best feasible line (A = 0,
        // D = 0.6) misses each gap by one unit, or two ticks per leg.
        let spec = ContractSpec::linear_spot(European);
        for (low, high, ticks) in [(6.0, 16.0, 0.0), (8.0, 18.0, 2.0)] {
            let quotes = [pair(10., 1., low, 0.), pair(30., 1., high, 0.)].concat();
            let input = OptionChain::new(spec, 0.25, vec![ExpiryQuotes::new(10.0, quotes)]);
            check_conflict(&input, ticks)?;
        }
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
            let quotes = [pair(95., itm, 2., 0.), pair(105., 2., itm, 0.)].concat();
            let mut expiry = ExpiryQuotes::new(t, quotes);
            expiry.public_forward = forward;
            let tick = 0.01;
            let chain = OptionChain::new(spec, tick, vec![expiry]);
            let cfg = CarryConfig {
                allow_negative_rates: true,
                max_rate,
            };
            let prepared = chain.prepare()?;
            let data = pairs::collect(&prepared, &cfg)?;
            let carry = ParitySolver::new(&cfg).estimate(&prepared)?;
            // Split the slope mismatch equally over two strikes and two legs.
            let ticks = 10.0 * (implied - feasible).abs() / (4.0 * tick);
            assert!(
                abs_diff_eq!(data.slices[0].measure_conflict()?, ticks, epsilon = 1e-5),
                "{carry:?}"
            );
            assert!(
                abs_diff_eq!(carry.d[0], feasible, epsilon = 1e-5),
                "{carry:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn program_solve_rejects_nonfinite_qp_data_before_clarabel() {
        use clarabel::algebra::CscMatrix;

        use crate::parity::qp::Constraints;
        use crate::parity::qp::Program;

        let build = |p_val: f64, a_val: f64, rhs: f64| {
            let p = CscMatrix::new(1, 1, vec![0, 1], vec![0], vec![p_val]);
            let mut rows = Constraints::with_capacity(1, 1, 1);
            rows.push_inequality([(0, a_val)], rhs);
            Program::new(p, rows)
        };
        assert!(build(2.0, 1.0, 1.0).solve("clean", &[-2.0]).is_ok());
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for res in [
                build(bad, 1.0, 1.0).solve("bad P", &[-2.0]),
                build(2.0, bad, 1.0).solve("bad A", &[-2.0]),
                build(2.0, 1.0, bad).solve("bad b", &[-2.0]),
                build(2.0, 1.0, 1.0).solve("bad q", &[bad]),
            ] {
                assert_eq!(res.unwrap_err().kind(), ErrorKind::SolverFailure);
            }
        }
    }
}
