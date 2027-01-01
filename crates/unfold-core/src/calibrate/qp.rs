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

//! Affine rows are expressed in the caller's physical coordinates. Only this
//! boundary knows Clarabel's sign convention and upper triangular Hessian.
use std::borrow::Cow;
use std::ops::Add;
use std::ops::Mul;
use std::ops::Sub;
use std::result;
use std::sync::Arc;
use std::sync::OnceLock;

use clarabel::algebra::CscMatrix;
use clarabel::solver::DefaultInfo;
use clarabel::solver::DefaultSettings;
use clarabel::solver::DefaultSolution;
use clarabel::solver::DefaultSolver;
use clarabel::solver::IPSolver;
use clarabel::solver::NonnegativeConeT;
use clarabel::solver::SolverStatus as ClarabelStatus;
use exn::ResultExt;
use exn::bail;

use crate::support::error::Result;
use crate::support::error::SolverStatus;
use crate::support::error::UnfoldError;

// Limit each contribution to AᵀA to 1e6, even for steep density rows.
pub(super) const COEFFICIENT_LIMIT: f64 = 1e3;

#[derive(Clone, Debug, Default)]
pub(crate) struct Row {
    const_term: f64,
    // Value at the accepted iterate minus the value at zero solver step.
    // A mandatory move changes the latter even without a free variable.
    reference_delta: f64,
    terms: Vec<(usize, f64)>,
}

impl Row {
    pub(super) fn has_terms(&self) -> bool {
        !self.terms.is_empty()
    }

    /// Append a scaled column without allocating a temporary row for each knot.
    pub(super) fn add_scaled(&mut self, column: &Self, slope: f64) {
        // A mandatory step can move the price even without a free variable.
        if slope == 0.
            || (!column.has_terms() && column.const_term == 0. && column.reference_delta == 0.)
        {
            return;
        }
        self.const_term += column.const_term * slope;
        self.reference_delta += column.reference_delta * slope;
        self.terms
            .extend(column.terms.iter().map(|&(i, v)| (i, v * slope)));
    }

    pub(super) fn constant(value: f64) -> Self {
        Self {
            const_term: value,
            ..Self::default()
        }
    }

    pub(super) fn fixed_step(value: f64) -> Self {
        Self {
            const_term: value,
            reference_delta: -value,
            terms: vec![],
        }
    }

    pub(super) fn var(index: usize) -> Self {
        Self {
            terms: vec![(index, 1.)],
            ..Self::default()
        }
    }

    // Derivatives and put parity reuse variables. Combine like terms
    // before the outer product so a cancelled term leaves no matrix entry.
    pub(super) fn canonical(mut self) -> Self {
        self.terms.sort_by_key(|&(j, _)| j);
        self.terms.dedup_by(|next, prev| {
            if next.0 != prev.0 {
                return false;
            }
            prev.1 += next.1;
            true
        });
        self.terms.retain(|&(_, v)| v != 0.);
        self
    }

    pub(super) fn eval(&self, x: &[f64]) -> f64 {
        self.terms
            .iter()
            .fold(self.const_term, |sum, &(j, v)| sum + v * x[j])
    }

    pub(super) fn constant_term(&self) -> f64 {
        self.const_term
    }

    // Reused price directions usually arrive sorted and unique. Other
    // callers (notably parity epigraphs) may still supply repeated terms.
    fn canonical_terms(&self) -> Cow<'_, [(usize, f64)]> {
        if self.terms.windows(2).all(|pair| pair[0].0 < pair[1].0) {
            Cow::Borrowed(&self.terms)
        } else {
            Cow::Owned(self.clone().canonical().terms)
        }
    }

    fn norm(&self) -> f64 {
        self.terms.iter().map(|(_, v)| v.abs()).fold(0., f64::max)
    }

    fn solver_scale(&self) -> f64 {
        let rhs = self.const_term.abs().max(1.);
        rhs.max(self.norm() / COEFFICIENT_LIMIT).recip()
    }
}

impl Add for Row {
    type Output = Self;
    fn add(mut self, other: Self) -> Self {
        self.const_term += other.const_term;
        self.reference_delta += other.reference_delta;
        self.terms.extend(other.terms);
        self
    }
}

impl Sub for Row {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        self + other * -1.
    }
}

impl Mul<f64> for Row {
    type Output = Self;
    fn mul(mut self, x: f64) -> Self {
        self.const_term *= x;
        self.reference_delta *= x;
        for (_, v) in &mut self.terms {
            *v *= x;
        }
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SolveMode {
    Standard,
    Predictor,
}

// Stage-local policy. A capped program and the next accepted Standard
// program both have to finish before another predictor can be tried.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PredictorPolicy {
    Enabled,
    RecoveringFromCap,
    ReArmed,
    StandardOnly,
}

impl PredictorPolicy {
    pub(super) fn mode(self) -> SolveMode {
        match self {
            Self::Enabled | Self::ReArmed => SolveMode::Predictor,
            Self::RecoveringFromCap | Self::StandardOnly => SolveMode::Standard,
        }
    }

    pub(super) fn next_program(self, end: Self, accepted: bool) -> Self {
        if accepted && self == Self::RecoveringFromCap && end == self {
            Self::ReArmed
        } else {
            end
        }
    }

    fn fallback(self, failure: SolveOutcome) -> Self {
        if self == Self::Enabled && matches!(failure, SolveOutcome::PredictorCap) {
            Self::RecoveringFromCap
        } else {
            Self::StandardOnly
        }
    }
}

#[derive(Default, Clone)]
pub(crate) struct Qp {
    linear: Vec<f64>,
    var_expiry: Vec<Option<usize>>,
    hessian: Hessian,
    inequalities: Vec<Row>,
    physical_inequalities: Vec<usize>,
    wing_slacks: Vec<(usize, Row)>,
    advisory: Vec<Row>,
    reference_cost: f64,
    // Derivative at the accepted point after minimizing over loss slacks.
    // Mandatory moves contribute even when the solver direction is zero.
    reference_gradient: Vec<f64>,
    fixed_slope: f64,
}

impl Qp {
    // Freeze R(x) - R(accepted) before introducing quote slacks. The
    // solver omits R(0), so reference_cost tracks R(accepted) - R(0).
    pub(super) fn regularizer(&self) -> impl Fn(&[f64]) -> f64 + Send + Sync + use<> {
        let q = self.linear.clone();
        let reference = self.reference_cost;
        let h = self
            .hessian
            .entries()
            .map(|(i, j, v)| (i, j, if i == j { v * 0.5 } else { v }))
            .collect::<Vec<_>>();
        move |x| {
            -reference
                + q.iter().zip(x).map(|(a, b)| a * b).sum::<f64>()
                + h.iter().map(|&(i, j, v)| v * x[i] * x[j]).sum::<f64>()
        }
    }

    // Density wing slacks use absolute coordinates even when spline
    // controls are increments. Subtract the old positive-part cost.
    pub(super) fn wing_penalty(&mut self, excess: Row, weight: f64) {
        let accepted = excess.const_term + excess.reference_delta;
        self.reference_cost += weight * accepted.max(0.).powi(2);
        self.add_slope(&excess, 2. * weight * accepted.max(0.));
        let idx = self.num_vars();
        let u = self.var();
        self.wing_slacks.push((idx, excess.clone().canonical()));
        self.slack_le(excess, u.clone());
        self.penalty(u, weight);
    }

    pub(super) fn wing_slacks(&self) -> Vec<(usize, Row)> {
        self.wing_slacks.clone()
    }

    /// Largest step multiplier `alpha >= 1` for which `alpha * x` preserves
    /// every physical inequality (plus any advisory inequality satisfied at `x`)
    /// within solver feasibility tolerance.
    pub(super) fn max_extrapolation(&self, x: &[f64], tol: f64) -> f64 {
        let mut max_alpha = f64::INFINITY;
        let bound = |row: &Row, max_alpha: &mut f64| {
            let c = row.const_term;
            let d = row.eval(x) - c;
            if d > tol {
                *max_alpha = max_alpha.min(((tol - c).max(0.)) / d);
            }
        };
        for &idx in &self.physical_inequalities {
            bound(&self.inequalities[idx], &mut max_alpha);
        }
        for row in &self.advisory {
            if row.eval(x) <= 1e-8 {
                bound(row, &mut max_alpha);
            }
        }
        max_alpha.max(1.)
    }

    pub(super) fn num_vars(&self) -> usize {
        self.linear.len()
    }

    pub(super) fn tag_vars(&mut self, start: usize, input_index: usize) {
        self.var_expiry.resize(self.num_vars(), None);
        self.var_expiry[start..].fill(Some(input_index));
    }

    pub(super) fn var(&mut self) -> Row {
        self.hessian.columns.push(Vec::new());
        self.reference_gradient.push(0.);
        self.linear.push(0.);
        Row::var(self.linear.len() - 1)
    }

    // Normalize the gap before both solver scaling and the extrapolation
    // feasibility check, whose tolerances are independent of price units.
    pub(super) fn le_in_ticks(&mut self, l: Row, r: Row, tick: f64) {
        self.le((l - r) * tick.recip(), Row::default());
    }

    pub(super) fn le(&mut self, l: Row, r: Row) {
        self.physical_inequalities.push(self.inequalities.len());
        self.inequalities.push((l - r).canonical());
    }

    /// Advisory inequality (`l <= r`) that is enforced whenever compatible
    /// with the hard no-arbitrage constraints, and dropped automatically if
    /// Clarabel certifies primal infeasibility.
    pub(super) fn advisory_le(&mut self, l: Row, r: Row) {
        self.advisory.push((l - r).canonical());
    }

    // A fine-tick quote can dwarf both wing prices and curvature on
    // wide intervals. Give each shape row at least the sensitivity of
    // one price in ticks, preserving stronger narrow-interval rows.
    pub(super) fn nonnegative(&mut self, row: Row, min_norm: f64) {
        let row = row.canonical();
        let norm = row.norm();
        let scale = if norm > 0. && norm < min_norm {
            min_norm / norm
        } else {
            1.
        };
        self.physical_inequalities.push(self.inequalities.len());
        self.inequalities.push(row * -scale);
    }

    pub(super) fn directional_derivative(&self, x: &[f64]) -> f64 {
        self.fixed_slope
            + self
                .reference_gradient
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum::<f64>()
    }

    pub(super) fn cost(&mut self, row: &Row, w: f64) {
        self.add_slope(row, w);
        self.reference_cost += w * row.reference_delta;
        self.add_linear_terms(row, w);
    }

    pub(super) fn penalty(&mut self, row: Row, w: f64) {
        self.penalty_with_damping(&row.canonical(), 0., w, 0.);
    }

    // w * (movement + error)² + damping * movement². Only the first
    // square is eligible for Huber expansion. Both see mandatory moves.
    pub(super) fn penalty_with_damping(
        &mut self,
        movement: &Row,
        error: f64,
        w: f64,
        damping: f64,
    ) {
        let weight = w + damping;
        let linear = 2. * (weight * movement.const_term + w * error);
        let delta = movement.reference_delta;
        self.add_slope(movement, 2. * w * (movement.const_term + delta + error));
        self.reference_cost += delta * (linear + weight * delta);
        self.add_linear_terms(movement, linear);
        let terms = movement.canonical_terms();
        for (end, &(j, b)) in terms.iter().enumerate() {
            self.hessian.add_column(j, &terms[..=end], 2. * weight * b);
        }
    }

    pub(super) fn expand(&mut self, r: &Row, w: f64) {
        self.expand_clipped(r, w, 1.);
    }

    // Extend w*r²/2 to min_t w*((r-t)²/2 + clip*|t|) in the original
    // residual units so a small clip never inflates the slack variables.
    pub(super) fn expand_clipped(&mut self, r: &Row, w: f64, clip: f64) {
        let index = self.linear.len();
        let (t, v) = self.loss_vars(r);
        let accepted = r.const_term + r.reference_delta;
        let excess = accepted - accepted.clamp(-clip, clip);
        self.reference_cost -= 0.5 * w * excess.powi(2);
        self.add_slope(r, -w * excess);
        self.add_linear_terms(&t, -w * r.const_term);
        let column = &mut self.hessian.columns[index];
        column.extend(r.canonical_terms().iter().map(|&(i, a)| (i, -w * a)));
        column.push((index, w));
        self.slack_le(t.clone(), v.clone());
        self.slack_le(t * -1., v.clone());
        self.add_linear_terms(&v, w * clip);
    }

    pub(super) fn hinge(&mut self, r: Row, w: f64) {
        self.add_slope(&r, w * (r.const_term + r.reference_delta).clamp(0., 1.));
        let (u, v) = self.loss_vars(&r);
        self.slack_le(r - u.clone(), v.clone());
        self.slack_le(Row::default(), v.clone());
        self.penalty(u, w / 2.);
        self.add_linear_terms(&v, w);
    }

    // For joint solves only, retry a failed predictor with the standard
    // factorization before falling back to a column-equilibrated solve.
    pub(super) fn solve_joint(
        &self,
        tol: f64,
        origin: Option<&[f64]>,
        mut predictor: PredictorPolicy,
    ) -> Result<(Vec<f64>, SolverStatus, PredictorPolicy)> {
        let shifted = origin.map(|x| self.centered(x)).transpose()?;
        let qp = shifted.as_ref().unwrap_or(self);
        let mode = predictor.mode();
        let (mut solution, status) = qp.attempt(tol, mode).or_else(|failure| {
            if mode == SolveMode::Predictor {
                predictor = predictor.fallback(failure);
                if let Ok(solution) = qp.solve(tol) {
                    return Ok(solution);
                }
            }
            predictor = PredictorPolicy::StandardOnly;
            qp.equilibrated(tol)
        })?;
        // A reduced-accuracy Standard exit still supplies a valid solution,
        // but is not evidence that the predictor is safe to try again.
        if predictor == PredictorPolicy::RecoveringFromCap && status == SolverStatus::AlmostSolved {
            predictor = PredictorPolicy::StandardOnly;
        }
        if let Some(x) = origin {
            for (delta, &value) in solution.iter_mut().zip(x) {
                *delta += value;
            }
            self.check_coordinates(&solution)?;
        }
        Ok((solution, status, predictor))
    }

    // A second coordinate system for ill-conditioned joint problems.
    // With x = S y transform the complete objective and every inequality.
    // Check absolute control bounds after mapping back to x, since the
    // variable norm in Clarabel's relative feasibility test changes.
    pub(super) fn equilibrated(&self, tol: f64) -> Result<(Vec<f64>, SolverStatus)> {
        let mut norm = vec![0_f64; self.linear.len()];
        let mut qp = self.clone();
        let h = &mut qp.hessian;
        for (i, j, v) in h.entries() {
            if i == j {
                norm[i] += v.abs();
            }
        }
        for row in qp.inequalities.iter().chain(&qp.advisory) {
            let scale = row.solver_scale();
            for &(i, v) in &row.terms {
                norm[i] += (v * scale).powi(2);
            }
        }
        let scales = norm
            .iter()
            .map(|v| v.sqrt().clamp(1e-4, 1e4).recip())
            .collect::<Vec<_>>();
        for (j, column) in h.columns.iter_mut().enumerate() {
            for (i, v) in column {
                *v *= scales[*i] * scales[j];
            }
        }
        for row in qp.inequalities.iter_mut().chain(&mut qp.advisory) {
            for (i, v) in &mut row.terms {
                *v *= scales[*i];
            }
        }
        for (v, s) in qp.linear.iter_mut().zip(&scales) {
            *v *= s;
        }
        let (mut x, status) = qp.solve(tol)?;
        for (v, s) in x.iter_mut().zip(scales) {
            *v *= s;
        }
        if !x.iter().all(|v| v.is_finite()) {
            bail!(UnfoldError::solver_failure(
                "nonfinite equilibrated solution"
            ));
        }
        Ok((x, status))
    }

    pub(super) fn solve(&self, tol: f64) -> Result<(Vec<f64>, SolverStatus)> {
        self.attempt(tol, SolveMode::Standard)
            .map_err(SolveOutcome::into_err)
    }

    fn owner(&self, j: usize) -> Option<usize> {
        self.var_expiry.get(j).copied().flatten()
    }

    fn row_owner(&self, row: &Row) -> Option<usize> {
        let mut owners = row.terms.iter().map(|&(j, _)| self.owner(j));
        let first = owners.next()??;
        owners.all(|owner| owner == Some(first)).then_some(first)
    }

    // Pending quote losses can be expanded after all expiry blocks are built.
    fn loss_vars(&mut self, row: &Row) -> (Row, Row) {
        let start = self.num_vars();
        let vars = (self.var(), self.var());
        if let Some(owner) = self.row_owner(row) {
            self.tag_vars(start, owner);
        }
        vars
    }

    fn slack_le(&mut self, l: Row, r: Row) {
        self.inequalities.push((l - r).canonical());
    }

    fn add_slope(&mut self, row: &Row, slope: f64) {
        if slope != 0. {
            self.fixed_slope -= slope * row.reference_delta;
            for &(j, v) in &row.terms {
                self.reference_gradient[j] += slope * v;
            }
        }
    }

    fn add_linear_terms(&mut self, row: &Row, w: f64) {
        for &(j, v) in &row.terms {
            self.linear[j] += v * w;
        }
    }

    #[cold]
    fn nonfinite_error(&self, a: &Entries, rhs: &[f64], include_advisory: bool) -> UnfoldError {
        fn invalid(values: &[f64]) -> impl Iterator<Item = usize> + '_ {
            values
                .iter()
                .enumerate()
                .filter_map(|(i, v)| (!v.is_finite()).then_some(i))
        }
        let h = &self.hessian;
        let row_at = |i: usize| {
            self.inequalities
                .get(i)
                .or_else(|| include_advisory.then(|| &self.advisory[i - self.inequalities.len()]))
        };
        let vars = h
            .entries()
            .filter(|&(_, _, v)| !v.is_finite())
            .flat_map(|(i, j, _)| [i, j])
            .chain(invalid(&self.linear))
            .chain(invalid(&a.values).map(|k| a.cols[k]))
            .chain(
                invalid(rhs)
                    .filter_map(row_at)
                    .flat_map(|row| row.terms.iter().map(|&(j, _)| j)),
            );
        UnfoldError::solver_failure("non-finite spline QP data")
            .with_expiry_indices(vars.filter_map(|j| self.owner(j)))
    }

    fn check_coordinates(&self, x: &[f64]) -> Result<()> {
        if x.iter().any(|v| !v.is_finite()) {
            let invalid = (0..x.len()).filter(|&j| !x[j].is_finite());
            let owners = invalid.filter_map(|j| self.owner(j));
            bail!(UnfoldError::solver_failure("nonfinite coordinates").with_expiry_indices(owners));
        }
        Ok(())
    }

    // Solve for the correction d in x = origin + d. Near an active
    // price bound its RHS is now the residual, even when the pilot was
    // far from intrinsic. The Hessian stays fixed and q becomes q + P x.
    fn centered(&self, origin: &[f64]) -> Result<Self> {
        self.check_coordinates(origin)?;
        let mut qp = self.clone();
        let h = &self.hessian;
        for (i, j, v) in h.entries() {
            qp.linear[i] += v * origin[j];
            if i != j {
                qp.linear[j] += v * origin[i];
            }
        }
        for row in qp.inequalities.iter_mut().chain(&mut qp.advisory) {
            row.const_term = row.eval(origin);
        }
        Ok(qp)
    }

    fn attempt(
        &self,
        tol: f64,
        mode: SolveMode,
    ) -> result::Result<(Vec<f64>, SolverStatus), SolveOutcome> {
        let p = self.hessian.matrix();
        match self.solve_with(&p, tol, mode, true) {
            Err(SolveOutcome::PrimalInfeasible(_)) if !self.advisory.is_empty() => {
                self.solve_with(&p, tol, mode, false)
            }
            result => result,
        }
    }

    fn solve_with(
        &self,
        p: &CscMatrix<f64>,
        tol: f64,
        mode: SolveMode,
        include_advisory: bool,
    ) -> result::Result<(Vec<f64>, SolverStatus), SolveOutcome> {
        let n = self.linear.len();
        let mut a = Entries::default();
        let mut rhs = Vec::new();
        let extra = if include_advisory {
            self.advisory.as_slice()
        } else {
            &[]
        };
        for row in self.inequalities.iter().chain(extra) {
            // Bound the RHS norm. Clarabel's relative feasibility test
            // also depends on the norms of the solution and slacks.
            let scale = row.solver_scale();
            for &(j, v) in &row.terms {
                a.push(rhs.len(), j, v * scale);
            }
            rhs.push(-row.const_term * scale);
        }
        if p.nzval
            .iter()
            .chain(&a.values)
            .chain(&self.linear)
            .chain(&rhs)
            .any(|v| !v.is_finite())
        {
            return Err(SolveOutcome::Other(
                self.nonfinite_error(&a, &rhs, include_advisory).into(),
            ));
        }
        let constraints = a.matrix(rhs.len(), n);
        let cones = [NonnegativeConeT(rhs.len())];
        let settings = DefaultSettings {
            verbose: false,
            tol_feas: tol,
            tol_gap_abs: tol.max(1e-9),
            tol_gap_rel: tol.max(1e-9),
            ..Default::default()
        };
        // Coupled SQP blocks are already in local tick coordinates. A
        // smaller static perturbation needs less iterative refinement of
        // each KKT factorization. This never changes a stopping tolerance.
        let settings = if mode == SolveMode::Predictor {
            DefaultSettings {
                // Bound speculative work. Even a reduced-accuracy exit
                // at this cap must defer to the standard factorization.
                max_iter: 64,
                static_regularization_constant: 1e-12,
                iterative_refinement_max_iter: 1,
                ..settings
            }
        } else {
            settings
        };
        let limit = settings.max_iter;
        let mut solver = DefaultSolver::new(p, &self.linear, &constraints, &rhs, &cones, settings)
            .or_raise(|| UnfoldError::solver_failure("spline QP initialization failed"))
            .map_err(SolveOutcome::Other)?;
        if mode == SolveMode::Predictor {
            // Observe the completed last step before Clarabel tests for
            // insufficient progress. Never request early termination.
            let at_limit = Arc::new(OnceLock::new());
            let record = Arc::clone(&at_limit);
            solver.set_termination_callback(move |info: &DefaultInfo<f64>| {
                if info.iterations == limit {
                    record.get_or_init(|| [info.res_primal, info.res_dual]);
                }
                false
            });
            solver.solve();
            if solver.solution.iterations >= limit {
                return Err(SolveOutcome::at_limit(
                    &solver.solution,
                    at_limit.get().copied(),
                ));
            }
        } else {
            solver.solve();
        }
        let s = solver.solution;
        match checked_status("spline QP", s.status, s.iterations, &s.x) {
            Ok(status) => Ok((s.x, status)),
            Err(err)
                if matches!(
                    s.status,
                    ClarabelStatus::PrimalInfeasible | ClarabelStatus::AlmostPrimalInfeasible
                ) =>
            {
                Err(SolveOutcome::PrimalInfeasible(err))
            }
            Err(err) => Err(SolveOutcome::Other(err)),
        }
    }

    #[cfg(test)]
    pub(super) fn eval_objective(&self, x: &[f64]) -> f64 {
        let linear: f64 = self.linear.iter().zip(x).map(|(a, b)| a * b).sum();
        let quad: f64 = self
            .hessian
            .entries()
            .map(|(i, j, v)| (if i == j { 0.5 * v } else { v }) * x[i] * x[j])
            .sum();
        linear + quad
    }
}

impl Qp {
    pub(super) fn probe(self, huber: Vec<(Row, f64)>) -> Result<Vec<f64>> {
        let n = self.linear.len();
        let mut base = vec![[0.; BAND]; n];
        for (i, j, v) in self.hessian.entries() {
            base[i][j - i] += v;
        }
        let count = (self.inequalities.len() + 2 * huber.len()) as f64;
        let mut dual = self
            .inequalities
            .into_iter()
            .map(|r| Dual::new(r, None))
            .chain(
                huber
                    .into_iter()
                    .map(|(r, w)| Dual::new(r.canonical(), Some(w))),
            )
            .collect::<Vec<_>>();
        let mut x = vec![0.; n];
        for _ in 0..128 {
            let mut matrix = base.clone();
            let mut rhs = self.linear.iter().map(|v| -v).collect::<Vec<_>>();
            let mut norm = self.linear.iter().map(|v| 1. + v.abs()).collect::<Vec<_>>();
            for i in 0..n {
                rhs[i] -= base[i][0] * x[i];
                norm[i] += (base[i][0] * x[i]).abs();
                for j in 1..(n - i).min(BAND) {
                    rhs[i] -= base[i][j] * x[i + j];
                    rhs[i + j] -= base[i][j] * x[i];
                    norm[i] += (base[i][j] * x[i + j]).abs();
                    norm[i + j] += (base[i][j] * x[i]).abs();
                }
            }
            let mu = dual.iter().map(Dual::gap).sum::<f64>() / count;
            let mut feasibility = 0f64;
            let mut hard_feasible = true;
            for d in &mut dual {
                d.step = [0.; 3];
                d.offset = d.row.eval(&x) - d.curvature * d.z;
                if d.curvature == 0. {
                    let scale = d.row.const_term.abs()
                        + d.row
                            .terms
                            .iter()
                            .map(|&(i, a)| (a * x[i]).abs())
                            .sum::<f64>();
                    hard_feasible &= d.offset <= 1e-12 + 1e-13 * scale;
                }
                feasibility = feasibility.max((d.offset + d.lower - d.upper).abs());
                d.scale = 1. / (d.curvature + d.lower / d.z + d.upper / d.other);
                for (m, &(i, a)) in d.row.terms.iter().enumerate() {
                    rhs[i] -= d.z * a;
                    norm[i] += (d.z * a).abs();
                    for &(j, b) in &d.row.terms[m..] {
                        matrix[i][j - i] += d.scale * a * b;
                    }
                }
            }
            let stationary = rhs.iter().zip(norm).all(|(v, n)| v.abs() < 1e-6 * n);
            let feasible = stationary && feasibility < 1e-6;
            // Endpoint controls are the OTM tail premiums, and every hard
            // inequality (tail bounds and interior densities) must hold
            // tightly so no interior spline call or put dips below zero.
            if mu < 1e-7
                && feasible
                && hard_feasible
                && x[0] >= 0.
                && x[n - 1] >= 0.
                && x.iter().all(|v| v.is_finite())
            {
                return Ok(x);
            }
            factor(&mut matrix)?;
            // Mehrotra predictor and centering/corrector reuse the factor.
            // Once feasible use a short centering step. A second-order
            // predictor at a box corner can overshoot on alternating faces.
            let mut target = if feasible { 0.1 * mu } else { 0. };
            for predictor in [true, false].into_iter().skip(usize::from(feasible)) {
                let mut b = rhs.clone();
                for d in &mut dual {
                    let [z, l, u] = d.step;
                    let lo = (target - z * l) / d.z;
                    let hi = (target + z * u) / d.other;
                    let dz = d.scale * (d.offset + lo - hi);
                    d.step = [dz, lo - d.lower, hi - d.upper];
                    for &(i, a) in &d.row.terms {
                        b[i] -= a * dz;
                    }
                }
                let dx = backsolve(&matrix, b);
                let mut step = 1f64;
                for d in &mut dual {
                    let dr = d.row.terms.iter().map(|&(i, v)| dx[i] * v).sum::<f64>();
                    d.step[0] += d.scale * dr;
                    let z = d.step[0];
                    d.step[1] -= d.lower / d.z * z;
                    d.step[2] += d.upper / d.other * z;
                    for (value, dir) in [
                        (d.z, z),
                        (d.other, -z),
                        (d.lower, d.step[1]),
                        (d.upper, d.step[2]),
                    ] {
                        if dir < 0. {
                            step = step.min(-value / dir);
                        }
                    }
                }
                if predictor {
                    let gap = dual
                        .iter()
                        .map(|d| {
                            let [z, l, u] = d.step;
                            let lower = (d.z + step * z) * (d.lower + step * l);
                            if d.curvature > 0. {
                                lower + (d.other - step * z) * (d.upper + step * u)
                            } else {
                                lower
                            }
                        })
                        .sum::<f64>()
                        / count;
                    target = mu * (gap / mu).powi(3);
                } else {
                    step *= 0.995;
                    for (v, h) in x.iter_mut().zip(dx) {
                        *v += step * h;
                    }
                    for d in &mut dual {
                        let [z, l, u] = d.step;
                        d.z += step * z;
                        d.other -= step * z;
                        d.lower += step * l;
                        d.upper += step * u;
                    }
                }
            }
        }
        bail!(UnfoldError::solver_failure("Huber probe did not converge"))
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

#[derive(Default, Clone)]
struct Entries {
    rows: Vec<usize>,
    cols: Vec<usize>,
    values: Vec<f64>,
}

impl Entries {
    fn push(&mut self, i: usize, j: usize, v: f64) {
        if v != 0. {
            self.rows.push(i);
            self.cols.push(j);
            self.values.push(v);
        }
    }

    // Bucket constraint coefficients by column, then sort distinct rows.
    fn matrix(&self, m: usize, n: usize) -> CscMatrix<f64> {
        let mut offsets = vec![0usize; n + 1];
        for &j in &self.cols {
            offsets[j] += 1;
        }
        let mut next = 0;
        for count in &mut offsets {
            let len = *count;
            *count = next;
            next += len;
        }
        let mut entries = vec![(0, 0.); next];
        for ((&i, &j), &v) in self.rows.iter().zip(&self.cols).zip(&self.values) {
            entries[offsets[j]] = (i, v);
            offsets[j] += 1;
        }
        let mut rows = Vec::new();
        let mut values = Vec::new();
        let mut sums = vec![None; m];
        let mut start = 0;
        for end in &mut offsets[..n] {
            let first = rows.len();
            for &(i, v) in &entries[start..*end] {
                if sums[i].is_none() {
                    rows.push(i);
                }
                *sums[i].get_or_insert(0.) += v;
            }
            rows[first..].sort_unstable();
            // Compact the sorted column in place after exact cancellation.
            for k in first..rows.len() {
                let i = rows[k];
                if let Some(v) = sums[i].take() {
                    if v != 0. {
                        rows[values.len()] = i;
                        values.push(v);
                    }
                }
            }
            rows.truncate(values.len());
            start = *end;
            *end = first;
        }
        offsets[n] = rows.len();
        CscMatrix::new(m, n, offsets, rows, values)
    }
}

// Each upper-triangular column owns one slot per touched row. A quote
// visits rows in order, so the dense carry block needs only a linear walk.
// Sparse spline and epigraph columns need no storage for intervening zeros.
#[derive(Default, Clone)]
struct Hessian {
    columns: Vec<Vec<(usize, f64)>>,
}

impl Hessian {
    fn add_column(&mut self, j: usize, terms: &[(usize, f64)], scale: f64) {
        let column = &mut self.columns[j];
        let mut next = 0;
        for &(i, a) in terms {
            debug_assert!(i <= j);
            let value = scale * a;
            if value == 0. {
                continue;
            }
            if next < column.len() && column[next].0 < i {
                next += column[next..].partition_point(|&(row, _)| row < i);
            }
            if next < column.len() && column[next].0 == i {
                column[next].1 += value;
            } else {
                column.insert(next, (i, value));
            }
            next += 1;
        }
    }

    fn entries(&self) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        self.columns
            .iter()
            .enumerate()
            .flat_map(|(j, column)| column.iter().map(move |&(i, v)| (i, j, v)))
    }

    fn matrix(&self) -> CscMatrix<f64> {
        let n = self.columns.len();
        let nnz = self.columns.iter().map(Vec::len).sum();
        let mut offsets = Vec::with_capacity(n + 1);
        let mut rows = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);
        for column in &self.columns {
            offsets.push(rows.len());
            for &(i, v) in column {
                if v != 0. {
                    rows.push(i);
                    values.push(v);
                }
            }
        }
        offsets.push(rows.len());
        CscMatrix::new(n, n, offsets, rows, values)
    }
}

enum SolveOutcome {
    PredictorCap,
    PrimalInfeasible(exn::Exn<UnfoldError>),
    Other(exn::Exn<UnfoldError>),
}

impl SolveOutcome {
    fn at_limit(s: &DefaultSolution<f64>, observed: Option<[f64; 2]>) -> Self {
        // Clarabel can promote either a failed KKT step (no observation)
        // or insufficient progress to AlmostSolved. The latter restores
        // the previous residuals after at least one strictly increased.
        // An ordinary cap copies the observed pair unchanged.
        let reported = [s.r_prim, s.r_dual];
        if matches!(
            s.status,
            ClarabelStatus::MaxIterations | ClarabelStatus::AlmostSolved | ClarabelStatus::Solved
        ) && observed == Some(reported)
            && reported.into_iter().all(f64::is_finite)
            && s.x.iter().all(|v| v.is_finite())
        {
            Self::PredictorCap
        } else {
            Self::Other(UnfoldError::solver_failure("predictor failed at iteration limit").into())
        }
    }

    fn into_err(self) -> exn::Exn<UnfoldError> {
        match self {
            Self::PredictorCap => {
                UnfoldError::solver_failure("predictor solve budget exhausted").into()
            }
            Self::PrimalInfeasible(err) | Self::Other(err) => err,
        }
    }
}

// Probe-only primal-dual solver. For a standardized one-sided error r,
// Huber(r+) = max_{0<=z<=1} z*r - z²/2. A hard constraint r<=0 has
// the same form without an upper bound or quadratic term. Eliminate these
// independent scalar multipliers before factorization. Only the five-point
// spline stencil remains, regardless of the number of quotes.
const BAND: usize = 5;

type Band = Vec<[f64; BAND]>;

struct Dual {
    row: Row,
    curvature: f64,
    z: f64,
    lower: f64,
    other: f64,
    upper: f64,
    step: [f64; 3],
    offset: f64,
    scale: f64,
}

impl Dual {
    fn new(row: Row, cap: Option<f64>) -> Self {
        let z = cap.map_or(1., |v| v / 2.);
        Self {
            row,
            curvature: cap.map_or(0., |v| 1. / v),
            z,
            lower: 1.,
            other: cap.map_or(f64::INFINITY, |_| z),
            upper: if cap.is_some() { 1. } else { 0. },
            step: [0.; 3],
            offset: 0.,
            scale: 0.,
        }
    }

    fn gap(&self) -> f64 {
        self.lower * self.z
            + if self.curvature > 0. {
                self.upper * self.other
            } else {
                0.
            }
    }
}

fn factor(matrix: &mut Band) -> Result<()> {
    for i in 0..matrix.len() {
        let root = matrix[i][0].sqrt();
        if !(root.is_finite() && root > 0.) {
            bail!(UnfoldError::solver_failure(format!("singular band at {i}")));
        }
        matrix[i][0] = root;
        let end = (matrix.len() - i).min(BAND);
        for value in &mut matrix[i][1..end] {
            *value /= root;
        }
        for j in 1..end {
            for k in j..end {
                matrix[i + j][k - j] -= matrix[i][j] * matrix[i][k];
            }
        }
    }

    Ok(())
}

fn backsolve(matrix: &Band, mut x: Vec<f64>) -> Vec<f64> {
    for i in 0..x.len() {
        x[i] /= matrix[i][0];
        for j in 1..(x.len() - i).min(BAND) {
            x[i + j] -= x[i] * matrix[i][j];
        }
    }

    for i in (0..x.len()).rev() {
        for j in 1..(x.len() - i).min(BAND) {
            x[i] -= x[i + j] * matrix[i][j];
        }
        x[i] /= matrix[i][0];
    }

    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibrate::basis::Basis;
    use crate::support::error::ErrorKind;

    #[test]
    fn only_a_clean_accepted_program_after_a_cap_rearms_the_predictor_once() {
        use PredictorPolicy::*;
        let mut s = DefaultSolution::new(1, 0);
        s.status = ClarabelStatus::AlmostSolved;
        s.r_prim = 1e-8;
        s.r_dual = 1e-9;
        let completed = Some([s.r_prim, s.r_dual]);
        let capped = Enabled.fallback(SolveOutcome::at_limit(&s, completed));
        let waiting = Enabled.next_program(capped, true);
        assert_eq!(waiting.mode(), SolveMode::Standard);
        assert_eq!(waiting.next_program(waiting, false), waiting);
        let retry = waiting.next_program(waiting, true);
        assert_eq!(retry.mode(), SolveMode::Predictor);
        let locked = retry.fallback(SolveOutcome::at_limit(&s, completed));
        assert_eq!(locked.next_program(locked, true), StandardOnly);
        // Equilibration or invalid controls in the recovery program veto the retry.
        assert_eq!(waiting.next_program(StandardOnly, true), StandardOnly);

        // A failed update and a rolled-back iterate can both report AlmostSolved.
        for observed in [None, Some([1e-7, s.r_dual]), Some([s.r_prim, 1e-7])] {
            let locked = Enabled.fallback(SolveOutcome::at_limit(&s, observed));
            assert_eq!(locked.next_program(locked, true), StandardOnly);
        }
        s.status = ClarabelStatus::NumericalError;
        let failed = Enabled.fallback(SolveOutcome::at_limit(&s, completed));
        assert_eq!(failed, StandardOnly);
    }

    #[test]
    fn regularizer_measures_change_from_before_mandatory_moves() {
        let mut qp = Qp::default();
        let (x, y) = (qp.var(), qp.var());
        let fixed = Row::fixed_step(0.5);
        assert!(!fixed.has_terms());
        let moved = x.clone() + (fixed - y.clone()) * 2.;
        assert!(moved.has_terms());
        qp.cost(&moved, 3.);
        qp.penalty(Row::constant(2.) + moved, 4.);
        qp.wing_penalty(Row::constant(1.) - x, 5.);
        qp.wing_penalty(y - Row::constant(1.), 6.);
        let change = qp.regularizer();
        let slack = qp.var();
        qp.penalty(slack, 100.);

        let baseline = 4. * 2_f64.powi(2) + 5.;
        for (a, b) in [(0_f64, 0_f64), (2., 1.5), (-1., 0.5)] {
            let z = a + 2. * (0.5 - b);
            let (l, r) = ((1. - a).max(0.), (b - 1.).max(0.));
            let cost = 3. * z + 4. * (2. + z).powi(2) + 5. * l * l + 6. * r * r;
            assert_eq!(change(&[a, b, l, r, 1.]), cost - baseline);
        }

        for (accepted, step, slack, expected) in [(1., 2., 0., -5.), (-1., -2., 1., 5.)] {
            let mut qp = Qp::default();
            qp.wing_penalty(Row::constant(accepted) - Row::fixed_step(step), 5.);
            assert_eq!(qp.regularizer()(&[slack]), expected);
        }
    }

    #[test]
    fn merged_losses_match_dense_objective_gradient_and_curvature() -> Result<()> {
        // m = 2x - y + 1/2, with a mandatory move. The center is in the
        // linear tail at the accepted point. A zero-confidence second
        // quote still damps x+y and a bid-only quote adds a hinge.
        let mut qp = Qp::default();
        let (x, y) = (qp.var(), qp.var());
        let movement = (x.clone() - y.clone() + Row::fixed_step(0.5) + x.clone()).canonical();
        qp.penalty_with_damping(&movement, 2., 1.5, 0.25);
        qp.penalty_with_damping(&(x.clone() + y.clone()), -3., 0., 0.5);
        let change = qp.regularizer();
        qp.expand(&(movement + Row::constant(2.)), 3.);
        qp.hinge(Row::constant(0.25) - x + y, 2.);

        // Independently expand the four squares in (x, y, t, |t|, u, v).
        // The one-sided residual is constrained by 1/4 - x + y <= u + v.
        let mut h = [[0.; 6]; 6];
        let mut q = [0., 0., 0., 3., 0., 2.];
        for (row, offset, weight) in [
            ([2., -1., -1., 0., 0., 0.], 2.5, 1.5),
            ([2., -1., 0., 0., 0., 0.], 0.5, 0.25),
            ([1., 1., 0., 0., 0., 0.], 0., 0.5),
            ([0., 0., 0., 0., 1., 0.], 0., 1.),
        ] {
            for i in 0..6 {
                q[i] += 2. * weight * offset * row[i];
                for j in 0..6 {
                    h[i][j] += 2. * weight * row[i] * row[j];
                }
            }
        }
        let dot = |a: &[f64; 6], b: &[f64; 6]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        for (a, b) in [(0_f64, 0_f64), (1., -0.5), (-1., 0.5), (-2., 2.)] {
            let m = 2. * a - b + 0.5;
            let r = 2. + m;
            let t = r - r.clamp(-1., 1.);
            let bid = (0.25 - a + b).max(0.);
            let z = [a, b, t, t.abs(), bid.min(1.), (bid - 1.).max(0.)];
            let hz = h.map(|row| dot(&row, &z));
            let gradient = qp.centered(&z)?.linear;
            let matrix = qp.hessian.matrix();
            let mut product = [0.; 6];
            for j in 0..6 {
                for k in matrix.colptr[j]..matrix.colptr[j + 1] {
                    let i = matrix.rowval[k];
                    product[i] += matrix.nzval[k] * z[j];
                    if i != j {
                        product[j] += matrix.nzval[k] * z[i];
                    }
                }
            }
            for i in 0..6 {
                approx::assert_abs_diff_eq!(gradient[i], q[i] + hz[i], epsilon = 1e-12);
                approx::assert_abs_diff_eq!(product[i], hz[i], epsilon = 1e-12);
            }
            let cost = dot(&q, &z) + 0.5 * dot(&hz, &z);
            approx::assert_abs_diff_eq!(qp.eval_objective(&z), cost, epsilon = 1e-12);
            let expected = 1.5 * (r * r - 4.) + 0.25 * m * m + 0.5 * (a + b).powi(2);
            approx::assert_abs_diff_eq!(change(&z), expected, epsilon = 1e-12);
            let slope = 3. * m + 0.5 * (b - a);
            approx::assert_abs_diff_eq!(qp.directional_derivative(&z), slope, epsilon = 1e-12);
        }
        Ok(())
    }

    #[test]
    fn equilibrated_solve_preserves_constrained_optimum() -> Result<()> {
        let mut qp = Qp::default();
        let (a, b) = (qp.var() * 1e3, qp.var() * 1e-3);
        qp.penalty(a.clone() + b.clone() - Row::constant(5.), 1.);
        qp.penalty(a.clone() - b.clone() - Row::constant(0.5), 2.);
        qp.le(a + b * 3., Row::constant(5.));
        // At (2, 1) the gradient is -2 times the active constraint normal.
        for x in [
            qp.solve(1e-9)?.0,
            qp.solve_joint(1e-9, None, PredictorPolicy::Enabled)?.0,
            qp.equilibrated(1e-9)?.0,
            qp.solve_joint(1e-9, Some(&[1e-3, -1e3]), PredictorPolicy::StandardOnly)?
                .0,
        ] {
            approx::assert_abs_diff_eq!(x[0] * 1e3, 2., epsilon = 1e-6);
            approx::assert_abs_diff_eq!(x[1] * 1e-3, 1., epsilon = 1e-6);
        }
        Ok(())
    }

    #[test]
    fn sparse_assembly_matches_clarabel_triplets() {
        let compare = |m, n, entries: &Entries| {
            let Entries { rows, cols, values } = entries.clone();
            let mut expected = CscMatrix::new_from_triplets(m, n, rows, cols, values);
            expected.dropzeros();
            assert_eq!(entries.matrix(m, n), expected);
        };
        let mut shuffled = Entries {
            rows: vec![3, 2, 3, 0, 2, 3, 2, 0],
            cols: vec![2, 2, 0, 2, 2, 2, 2, 0],
            values: vec![4., 1e16, 1., 5., 1. / 3., -4., -1e16, 2.],
        };
        compare(4, 5, &shuffled);
        // Cancel the large terms at (2, 2) before adding the fraction.
        shuffled.values.swap(4, 6);
        compare(4, 5, &shuffled);
        shuffled.rows.reverse();
        shuffled.cols.reverse();
        shuffled.values.reverse();
        compare(4, 5, &shuffled);
        for (m, n) in [(0, 0), (0, 3), (3, 0), (3, 4)] {
            compare(m, n, &Entries::default());
        }
    }

    #[test]
    fn sparse_matrices_drop_only_exact_cancellations() {
        let mut entries = Entries::default();
        let mut hessian = Hessian {
            columns: vec![vec![]; 2],
        };
        let tiny = f64::from_bits(1);
        for v in [1., -1.] {
            entries.push(0, 1, v);
            hessian.add_column(1, &[(0, v)], 1.);
        }
        entries.push(1, 1, tiny);
        hessian.add_column(1, &[(1, tiny)], 1.);
        let expected = CscMatrix::new(2, 2, vec![0, 0, 1], vec![1], vec![tiny]);
        assert_eq!(entries.matrix(2, 2), expected);
        assert_eq!(hessian.matrix(), expected);
    }

    #[test]
    fn probe_enforces_hard_inequalities_for_non_negative_steep_wing_prices() -> Result<()> {
        // Force an interior spline density constraint tightly active with a steep
        // wing target so an overly loose hard-inequality tolerance would allow a
        // negative interior European call or put price.
        let knots = vec![0.5, 0.7, 0.85, 0.95, 1.0, 1.05, 1.15, 1.3, 1.6];
        let mut qp = Qp::default();
        let basis = Basis::new(&mut qp, knots, 2., 2.);
        let mut loss = vec![];
        for &(x, target) in &[
            (0.75, 0.25001),
            (0.90, 0.10001),
            (1.00, 0.005),
            (1.10, 1e-6),
            (1.25, 1e-9),
        ] {
            let r = (basis.call(x) - Row::constant(target)) * 1e4;
            loss.push((r.clone(), 1.));
            loss.push((r * -1., 1.));
        }
        let x = qp.probe(loss)?;
        let curve = basis.solve(&x);
        for i in 0..=200 {
            let strike = 0.5 + 1.1 * f64::from(i) / 200.;
            let call = curve.call(strike);
            let put = call + strike - 1.;
            assert!(
                call >= -1e-12 && put >= -1e-12,
                "negative European value at x={strike}: call={call}, put={put}"
            );
        }
        Ok(())
    }

    #[test]
    fn advisory_inequality_yields_only_on_primal_infeasibility() -> Result<()> {
        // Feasible advisory inequality is strictly enforced.
        let mut qp = Qp::default();
        let x = qp.var();
        qp.penalty(x.clone(), 1.);
        qp.advisory_le(Row::constant(2.), x.clone());
        let (sol, _) = qp.solve(1e-9)?;
        approx::assert_abs_diff_eq!(sol[0], 2., epsilon = 1e-6);

        // Conflicting hard upper bound drops only the advisory inequality.
        qp.le(x.clone(), Row::constant(1.));
        let (sol, _) = qp.solve(1e-9)?;
        approx::assert_abs_diff_eq!(sol[0], 0., epsilon = 1e-6);

        // Truly infeasible hard constraints still fail with SolverFailure.
        qp.le(Row::constant(2.), x);
        let err = qp.solve(1e-9).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::SolverFailure);
        Ok(())
    }
}
