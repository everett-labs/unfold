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

//! Fit all linear expiries jointly. Each delivery shares a price unit for
//! prepaid prices and parity quotes. Spot and dividends share the spot unit.
//! Discounts are unitless.
//! A = D F is the prepaid forward and H is cumulative dividend PV.

use super::CarryConfig;
use super::futures_discount_prior;
use super::parity::ParityData;
use super::parity::active_pairs;
use super::solver::Constraints;
use super::solver::Program;
use crate::chain::ContractSpec;
use crate::chain::DeliveryGroup;
use crate::chain::PreparedChain;
use crate::chain::RATE_DEADBAND;
use crate::error::Result;
use crate::error::ResultContextExt;
use crate::error::UnfoldError;
use crate::interpolation::smoothstep;
use crate::sparse::CooBuilder;

/// Fitted quantities in contract units, before deriving forwards and yields.
pub(super) struct Estimates {
    pub prepaid: Vec<f64>,
    pub spot: f64,
    pub discounts: Vec<f64>,
    pub dividend_steps: Vec<f64>,
}

pub(super) fn fit(
    data: &ParityData,
    times: &[f64],
    chain: &PreparedChain,
    cfg: &CarryConfig,
) -> Result<Estimates> {
    let spec = chain.spec;
    let problem = Problem::new(data, times, chain, cfg)?;
    let cols = problem.columns();
    if !spec.is_futures() || chain.calendar.pairs().is_empty() {
        let solution = problem.solve_step(None)?;
        let mut estimates = cols.estimates(&solution, data);
        // Use the exact equality target at exercise boundaries, where even
        // roundoff in spot can change whether a bid survives.
        if let Some(spot) = data.fixed_spot {
            estimates.spot = spot;
        }
        return Ok(estimates);
    }
    let mut state = SharedForwardState::new(data, times, chain);
    let mut failed = Vec::new();
    for _ in 0..10 {
        let solution = problem.solve_step(Some(&state))?;
        // Daily margining fixes D = 1, making the first solve exact.
        if !chain.spec.is_futures_style_margin() {
            failed = state.update(cols, &solution);
        }
        if failed.is_empty() {
            return Ok(cols.estimates(&solution, data));
        }
    }
    exn::bail!(
        UnfoldError::solver_failure("shared futures forwards did not converge")
            .with_expiry_indices(
                failed
                    .into_iter()
                    .flat_map(|group| group.input_indices(chain))
            )
    )
}

struct DeliveryForward<'a> {
    group: &'a DeliveryGroup,
    forward: f64,
}

struct SharedForwardState<'a> {
    deliveries: Vec<DeliveryForward<'a>>,
    discounts: Vec<f64>,
}

impl<'a> SharedForwardState<'a> {
    fn new(data: &ParityData, times: &[f64], chain: &'a PreparedChain<'_>) -> Self {
        Self {
            deliveries: chain
                .calendar
                .groups()
                .iter()
                .map(|group| {
                    let j = group.first_expiry();
                    DeliveryForward {
                        group,
                        forward: data.slices[j].reference.price() / data.prepaid_scale(j),
                    }
                })
                .collect(),
            discounts: times
                .iter()
                .enumerate()
                .map(|(j, &t)| {
                    chain.rate_curve.as_ref().map_or_else(
                        || futures_discount_prior(chain.spec, t),
                        |curve| {
                            let (lo, hi) = data.slices[j].discount_bounds;
                            curve.discount(t).clamp(lo, hi)
                        },
                    )
                })
                .collect(),
        }
    }

    /// Equate linearized increments (A - F₀ D) / D₀ within each delivery.
    fn constrain(&self, cols: Columns, rows: &mut Constraints) {
        for &DeliveryForward { group, forward: f } in &self.deliveries {
            let j = group.first_expiry();
            for &k in group.tail_expiries() {
                let ratio = self.discounts[j] / self.discounts[k];
                rows.push_equality(
                    [
                        (cols.prepaid(j), 1.0),
                        (cols.discount(j), -f),
                        (cols.prepaid(k), -ratio),
                        (cols.discount(k), ratio * f),
                    ],
                    0.0,
                );
            }
        }
    }

    /// Equal forwards alone do not imply a stationary linearization.
    fn update(&mut self, cols: Columns, solution: &[f64]) -> Vec<&'a DeliveryGroup> {
        let forward = |j: usize| solution[cols.prepaid(j)] / solution[cols.discount(j)];
        let mut failed = Vec::new();
        for DeliveryForward { group, forward: f } in &mut self.deliveries {
            if group.tail_expiries().is_empty() {
                continue;
            }
            let new_f = forward(group.first_expiry());
            // Near the price floor, relative tolerances alone can demand
            // more precision than the solver provides.
            let mut converged = (new_f - *f).abs() <= (1e-7 * new_f).max(1e-10);
            *f = new_f;
            for &j in group.expiries() {
                let new_d = solution[cols.discount(j)];
                converged &= (forward(j) - new_f).abs() <= (1e-9 * new_f).max(1e-12);
                // Clarabel's 1e-10 gap tolerance with quadratic weight 5000
                // leaves about 1e-8 of discount jitter.
                converged &= (new_d - self.discounts[j]).abs() <= 1e-6;
                self.discounts[j] = new_d;
            }
            if !converged {
                failed.push(*group);
            }
        }
        failed
    }
}

struct ScaledPair {
    expiry: usize,
    strike: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    midpoint: Option<(f64, f64)>,
    width: f64,
    weight: f64,
}

fn scaled_pairs(data: &ParityData, chain: &PreparedChain<'_>) -> Result<Vec<ScaledPair>> {
    let mut pairs = Vec::with_capacity(data.slices.iter().map(|s| s.pairs.len()).sum());
    for (j, slice) in data.slices.iter().enumerate() {
        let scale = data.prepaid_scale(j);
        // Phase in the precision cap over one tick of widening per leg.
        let conflict = slice
            .measure_conflict()
            .at_expiries([chain.expiries[j].input_index])?;
        let blend = smoothstep(conflict, 0.0, 1.0);
        // One-sided books count against the bound budget only.
        let active = active_pairs(&slice.pairs);
        let start = pairs.len();
        let bound_support: f64 = active.clone().map(|p| p.reliability).sum();
        let mut support = 0.;
        for pair in active {
            let weight = pair.reliability;
            let distance = (pair.strike / slice.reference.price()).ln().abs();
            let spread = pair.spread;
            let cap = slice.width_floor(pair.pair_tick);
            let width_floor = pair.pair_tick + blend * (cap - pair.pair_tick);
            let noise = spread
                .max(width_floor)
                .hypot(pair.uncertainty * (pair.strike - slice.reference.price()));
            let width = noise * 1.0_f64.hypot(pair.risk / pair.time_value.hypot(noise));
            if pair.midpoint.is_some() {
                support += weight * (noise / width).powi(2);
            }
            let weight = (-0.5 * distance * distance).exp() * weight;
            pairs.push(ScaledPair {
                expiry: j,
                strike: pair.strike / scale,
                lower: pair.lower.map(|v| v / scale),
                upper: pair.upper.map(|v| v / scale),
                midpoint: pair.midpoint.map(|v| (v / scale, weight)),
                width: width / scale,
                weight,
            });
        }
        let expiry_weight = 12.0 / bound_support.max(12.0);
        let midpoint_weight = 12.0 / support.max(12.0);
        for pair in &mut pairs[start..] {
            if let Some((_, pull)) = &mut pair.midpoint {
                *pull *= midpoint_weight;
            }
            pair.weight *= expiry_weight;
        }
    }
    Ok(pairs)
}

#[derive(Clone, Copy)]
enum Form<'a> {
    Active(&'a [bool]),
    Spread,
    Huber,
}

/// Solver vector [A₀…Aₙ₋₁, S₀, D₀…Dₙ₋₁, H₀…Hₙ₋₁] followed by per-pair slacks.
/// The first two blocks hold above/below or residual/violation respectively.
#[derive(Clone, Copy)]
struct Columns {
    expiries: usize,
    pairs: usize,
}

impl Columns {
    fn prepaid(self, j: usize) -> usize {
        j
    }

    fn spot(self) -> usize {
        self.expiries
    }

    fn discount(self, j: usize) -> usize {
        self.expiries + 1 + j
    }

    fn dividends(self, j: usize) -> usize {
        2 * self.expiries + 1 + j
    }

    fn slacks(self, pair: usize) -> [usize; 3] {
        let first = 3 * self.expiries + 1 + pair;
        [first, first + self.pairs, first + 2 * self.pairs]
    }

    /// Convert cumulative H to nonnegative steps after rescaling. The L1
    /// reweighting uses scale = 1. Output thresholds use contract units.
    fn steps(self, solution: &[f64], scale: f64) -> Vec<f64> {
        let mut previous = 0.0;
        (0..self.expiries)
            .map(|j| {
                let cumulative = (solution[self.dividends(j)] * scale).max(0.0);
                let step = (cumulative - previous).max(0.0);
                previous = cumulative;
                step
            })
            .collect()
    }

    fn estimates(self, solution: &[f64], data: &ParityData) -> Estimates {
        let spot = solution[self.spot()] * data.spot_scale;
        let dividend_steps = self.steps(solution, data.spot_scale);
        Estimates {
            prepaid: (0..self.expiries)
                .map(|j| solution[self.prepaid(j)] * data.prepaid_scale(j))
                .collect(),
            discounts: (0..self.expiries)
                .map(|j| solution[self.discount(j)])
                .collect(),
            spot,
            dividend_steps,
        }
    }
}

struct RateExpiryPrior {
    expiry: usize,
    target: f64,
    deadband: f64,
    basis_coeff: f64,
    weight: f64,
}

struct RatePrior {
    expiries: Vec<RateExpiryPrior>,
    basis_ridge: Option<f64>,
}

impl RatePrior {
    const BASE_WEIGHT: f64 = 0.02;
    const MIN_WEIGHT: f64 = 1e-15;

    fn build(
        chain: &PreparedChain<'_>,
        pairs: &[ScaledPair],
        data: &ParityData,
        times: &[f64],
        cfg: &CarryConfig,
    ) -> Option<Self> {
        let curve = chain.rate_curve.as_ref()?;
        let n = times.len();
        // Two-pass centered WLS per expiry for y = A - D k so single-strike
        // expiries produce exact zero information with no cancellation drift.
        let mut sums = vec![[0.0_f64; 3]; n]; // [s0, sk, sy]
        for pair in pairs {
            let Some((mid, _)) = pair.midpoint else {
                continue;
            };
            let sigma = (0.5 * pair.width).max(1e-12);
            let prec = pair.weight / (sigma * sigma);
            let row = &mut sums[pair.expiry];
            row[0] += prec;
            row[1] += prec * pair.strike;
            row[2] += prec * mid;
        }
        let means: Vec<(f64, f64)> = sums
            .iter()
            .map(|&[s0, sk, sy]| {
                if s0 > 0.0 {
                    (sk / s0, sy / s0)
                } else {
                    (0.0, 0.0)
                }
            })
            .collect();
        let mut centered = vec![[0.0_f64; 2]; n]; // [sum(prec * dk^2), sum(prec * dk * dy)]
        for pair in pairs {
            let Some((mid, _)) = pair.midpoint else {
                continue;
            };
            let sigma = (0.5 * pair.width).max(1e-12);
            let prec = pair.weight / (sigma * sigma);
            let (k_bar, y_bar) = means[pair.expiry];
            let dk = pair.strike - k_bar;
            let dy = mid - y_bar;
            centered[pair.expiry][0] += prec * dk * dk;
            centered[pair.expiry][1] += prec * dk * dy;
        }

        let mut expiries = Vec::with_capacity(n);
        let mut votes = [0usize; 2];
        for (j, &t) in times.iter().enumerate() {
            let (lo, hi) = data.slices[j].discount_bounds;
            let (min_r, max_r) =
                cfg.rate_bounds(chain.spec, chain.expiries[j].public_forward.is_some());
            let z = curve.zero_rate(t).clamp(min_r, max_r);
            let target = (-z * t).exp().clamp(lo, hi);
            let basis_coeff = RATE_DEADBAND * t * target;
            let deadband = basis_coeff.max(1e-6);
            let [info_d, s_ky] = centered[j];
            let info_rate = (info_d * basis_coeff * basis_coeff).min(1e12);
            if info_rate > 1.0 && info_d > 0.0 {
                let d_hat = -s_ky / info_d;
                if d_hat > lo && d_hat < hi {
                    let gap = -d_hat.ln() / t - z;
                    if gap.abs() > RATE_DEADBAND {
                        votes[usize::from(gap > 0.0)] += 1;
                    }
                }
            }
            let weight = Self::BASE_WEIGHT / (1.0 + info_rate).powi(2);
            if weight > Self::MIN_WEIGHT {
                expiries.push(RateExpiryPrior {
                    expiry: j,
                    target,
                    deadband,
                    basis_coeff,
                    weight,
                });
            }
        }
        if expiries.is_empty() {
            return None;
        }
        let shared_basis = votes[0].max(votes[1]) >= 3 && votes[0].min(votes[1]) == 0;
        let total_weight: f64 = expiries.iter().map(|e| e.weight).sum();
        let basis_ridge = (shared_basis && total_weight > 0.0).then_some(0.001 * total_weight);
        Some(Self {
            expiries,
            basis_ridge,
        })
    }

    fn num_vars(&self) -> usize {
        2 * self.expiries.len() + usize::from(self.basis_ridge.is_some())
    }

    fn num_rows(&self) -> usize {
        4 * self.expiries.len()
    }

    fn num_entries(&self) -> usize {
        (8 + 2 * usize::from(self.basis_ridge.is_some())) * self.expiries.len()
    }
}

struct Problem<'a> {
    pairs: Vec<ScaledPair>,
    rate_prior: Option<RatePrior>,
    data: &'a ParityData,
    times: &'a [f64],
    chain: &'a PreparedChain<'a>,
    cfg: &'a CarryConfig,
}

impl<'a> Problem<'a> {
    fn new(
        data: &'a ParityData,
        times: &'a [f64],
        chain: &'a PreparedChain<'a>,
        cfg: &'a CarryConfig,
    ) -> Result<Self> {
        let pairs = scaled_pairs(data, chain)?;
        let rate_prior = RatePrior::build(chain, &pairs, data, times, cfg);
        Ok(Self {
            pairs,
            rate_prior,
            data,
            times,
            chain,
            cfg,
        })
    }

    fn columns(&self) -> Columns {
        Columns {
            expiries: self.times.len(),
            pairs: self.pairs.len(),
        }
    }

    fn solve_step(&self, shared: Option<&SharedForwardState<'_>>) -> Result<Vec<f64>> {
        let cols = self.columns();
        if self.chain.spec.is_american() {
            return self.solve_active(shared);
        }
        let (mut spread, q) = self.bounded_program(Form::Spread, shared);
        let mut tail_program = None;

        fit_dividends(q, cols, self.chain.spec, |q| {
            // The spread pilot certifies the Huber optimum inside one width,
            // where the slopes agree. If it stalls or leaves that region,
            // require the full Huber solve, including for dividend weights.
            if let Ok(solution) = spread.solve(q) {
                if self.pairs.iter().all(|pair| {
                    let value = solution[cols.prepaid(pair.expiry)]
                        - pair.strike * solution[cols.discount(pair.expiry)];
                    pair.lower.is_none_or(|lo| lo - value <= pair.width)
                        && pair.upper.is_none_or(|hi| value - hi <= pair.width)
                }) {
                    return Ok(solution);
                }
            }
            let (huber, cost) =
                tail_program.get_or_insert_with(|| self.bounded_program(Form::Huber, shared));
            let dividends = cols.dividends(0)..cols.dividends(cols.expiries);
            cost[dividends.clone()].copy_from_slice(&q[dividends]);
            huber.solve(cost)
        })
    }

    // The relaxed problem retains every midpoint. An omitted spread
    // contributes a nonnegative loss, zero inside its executable bounds.
    // Once all omitted bounds hold, the relaxation certifies the full
    // optimum. Recheck after dividend reweighting and every forward update.
    fn solve_active(&self, shared: Option<&SharedForwardState<'_>>) -> Result<Vec<f64>> {
        let cols = self.columns();
        let dividends = cols.dividends(0)..cols.dividends(cols.expiries);
        let mut active = vec![false; self.pairs.len()];
        fit_dividends(vec![0.; dividends.end], cols, self.chain.spec, |cost| {
            loop {
                let (mut qp, mut q) = self.bounded_program(Form::Active(&active), shared);
                for i in dividends.clone() {
                    q[i] += cost[i];
                }
                let Ok(x) = qp.solve(&q) else { break };
                let mut expanded = false;
                let mut tail = false;
                for (pair, included) in self.pairs.iter().zip(&mut active) {
                    let v =
                        x[cols.prepaid(pair.expiry)] - pair.strike * x[cols.discount(pair.expiry)];
                    let violation = pair
                        .lower
                        .map_or(0., |lo| lo - v)
                        .max(pair.upper.map_or(0., |hi| v - hi));
                    if !*included && violation > 0. {
                        *included = true;
                        expanded = true;
                    }
                    tail |= violation > pair.width;
                }
                if !expanded {
                    if tail {
                        break;
                    }
                    return Ok(x);
                }
            }
            let (mut huber, mut q) = self.bounded_program(Form::Huber, shared);
            for i in dividends.clone() {
                q[i] += cost[i];
            }
            huber.solve(&q)
        })
    }

    fn bounded_program<'b>(
        &'b self,
        form: Form<'b>,
        shared: Option<&'b SharedForwardState<'_>>,
    ) -> (BoundedProgram<'b>, Vec<f64>) {
        let (pilot, q) = self.program(form, shared, PriceBounds::Pilot);
        let program = BoundedProgram {
            problem: self,
            form,
            shared,
            pilot,
            full: None,
        };
        (program, q)
    }

    fn program(
        &self,
        form: Form<'_>,
        shared: Option<&SharedForwardState<'_>>,
        prices: PriceBounds,
    ) -> (Program, Vec<f64>) {
        let columns = self.columns();
        let (slacks, terms, bounds, entries) = match form {
            Form::Active(set) => (set.iter().filter(|&&v| v).count(), 5, 3, 7),
            Form::Spread => (2 * columns.pairs, 5, 4, 8),
            Form::Huber => (3 * columns.pairs, 2, 5, 13),
        };
        let rate_prior = self.rate_prior.as_ref();
        let first_bound = 3 * columns.expiries + 1 + slacks;
        let first_window = first_bound + self.data.exercise_bounds.len();
        let first_rate = first_window + 2 * self.data.exercise_windows.len();
        let rate_vars = rate_prior.map_or(0, RatePrior::num_vars);
        let rate_rows = rate_prior.map_or(0, RatePrior::num_rows);
        let rate_entries = rate_prior.map_or(0, RatePrior::num_entries);
        let n = first_rate + rate_vars;
        let mut objective = Objective {
            columns,
            p: CooBuilder::with_capacity(
                n,
                n,
                terms * columns.pairs + 40 * columns.expiries + rate_vars,
            ),
            q: vec![0.0; n],
        };
        let mut rows = Constraints::with_capacity(
            n,
            bounds * columns.pairs + 7 * columns.expiries + 2 + rate_rows,
            entries * columns.pairs + 16 * columns.expiries + rate_entries,
        );
        objective.parity_loss(&self.pairs, form, &mut rows);
        curve_constraints(
            &mut rows,
            columns,
            self.data,
            self.times,
            self.chain.spec,
            self.cfg,
            prices,
        );
        // The auxiliary variable measures distance outside each interval.
        let scale = self.data.spot_scale;
        for (i, &(lo, hi, reliability)) in self.data.exercise_bounds.iter().enumerate() {
            let slack = first_bound + i;
            rows.push_inequality([(columns.spot(), -1.), (slack, -1.)], -lo / scale);
            rows.push_inequality([(columns.spot(), 1.), (slack, -1.)], hi / scale);
            objective
                .p
                .add_quad(&[(slack, 1.)], super::parity::FULL_WEIGHT * reliability);
        }
        objective.curve_anchors(self.data, self.times, self.chain, &mut rows, first_window);
        if let Some(prior) = rate_prior {
            objective.rate_prior(prior, first_rate, &mut rows);
        }
        objective.curvature(self.times, self.chain.spec);
        if let Some(state) = shared {
            state.constrain(columns, &mut rows);
        }
        (Program::new(objective.p.into_csc(), rows), objective.q)
    }
}

// Leave headroom above the solver's 1e-10 feasibility tolerance.
const POSITIVE_PRICE: f64 = 1e-6;

#[derive(Clone, Copy)]
enum PriceBounds {
    Pilot,
    Full,
}

impl PriceBounds {
    fn floor(self) -> f64 {
        match self {
            Self::Pilot => 0.1,
            Self::Full => POSITIVE_PRICE,
        }
    }
}

struct BoundedProgram<'a> {
    problem: &'a Problem<'a>,
    form: Form<'a>,
    shared: Option<&'a SharedForwardState<'a>>,
    pilot: Program,
    full: Option<Program>,
}

impl BoundedProgram<'_> {
    fn solve(&mut self, cost: &[f64]) -> Result<Vec<f64>> {
        let cols = self.problem.columns();
        let checked = |qp: &Program| {
            let x = qp.solve("carry QP", cost)?;
            // AlmostSolved can exceed the positivity margin. Check [A, S₀, D]
            // before computing any ratio or logarithm.
            if x[..cols.dividends(0)].iter().any(|&v| v <= 0.0) {
                let affected = (0..cols.expiries)
                    .filter(|&j| x[cols.prepaid(j)] <= 0.0 || x[cols.discount(j)] <= 0.0)
                    .map(|j| self.problem.chain.expiries[j].input_index);
                exn::bail!(
                    UnfoldError::solver_failure(
                        "carry QP returned a nonpositive price or discount"
                    )
                    .with_expiry_indices(affected)
                );
            }
            Ok(x)
        };

        // An interior optimum of the convex pilot remains optimal when
        // the bounds relax. Recheck after each change in dividend costs.
        if let Ok(x) = checked(&self.pilot) {
            // Reserve the square root of the gap tolerance for slack.
            let threshold = PriceBounds::Pilot.floor() + 1e-5;
            if x[..=cols.spot()].iter().all(|&price| price > threshold) {
                return Ok(x);
            }
        }
        let full = self.full.get_or_insert_with(|| {
            self.problem
                .program(self.form, self.shared, PriceBounds::Full)
                .0
        });
        checked(full)
    }
}

struct ExerciseAnchor<'a> {
    wing: &'a super::parity::ExerciseWing,
    discount: f64,
    payment: f64,
    spot: f64,
}

struct Objective {
    columns: Columns,
    p: CooBuilder,
    q: Vec<f64>,
}

impl Objective {
    fn parity_loss(&mut self, pairs: &[ScaledPair], form: Form<'_>, rows: &mut Constraints) {
        let cols = self.columns;
        let mut next = cols.slacks(0)[0];
        for (i, pair) in pairs.iter().enumerate() {
            let a = cols.prepaid(pair.expiry);
            let d = cols.discount(pair.expiry);
            let width2 = pair.width * pair.width;
            let l1 = pair.weight / pair.width;
            let l2 = 0.25 * pair.weight / width2;
            let (mid, midpoint_weight) = pair.midpoint.unwrap_or((0., 0.));
            let weak = 2e-3 * midpoint_weight / width2;
            let bounded = pair.lower.zip(pair.upper);
            if !matches!(form, Form::Huber) || bounded.is_none() {
                self.p.add_quad(&[(a, 1.), (d, -pair.strike)], weak);
                self.q[a] -= 2. * weak * mid;
                self.q[d] += 2. * weak * pair.strike * mid;
            }
            match form {
                Form::Active(set) => {
                    if !set[i] {
                        continue;
                    }
                    // At most one side of an interval can be violated.
                    let slack = next;
                    next += 1;
                    for (limit, sign) in [(pair.upper, 1.), (pair.lower, -1.)] {
                        if let Some(limit) = limit {
                            rows.push_inequality(
                                [(a, sign), (d, -sign * pair.strike), (slack, -1.)],
                                sign * limit,
                            );
                        }
                    }
                    rows.push_inequality([(slack, -1.)], 0.);
                    self.q[slack] = l1;
                    self.p.add_quad(&[(slack, 1.)], l2);
                }
                Form::Spread => {
                    let [above, below, _] = cols.slacks(i);
                    for (limit, sign, slack) in [(pair.upper, 1., above), (pair.lower, -1., below)]
                    {
                        if let Some(limit) = limit {
                            rows.push_inequality(
                                [(a, sign), (d, -sign * pair.strike), (slack, -1.)],
                                sign * limit,
                            );
                        }
                        rows.push_inequality([(slack, -1.)], 0.);
                        self.q[slack] = l1;
                        self.p.add_quad(&[(slack, 1.)], l2);
                    }
                }
                Form::Huber => {
                    let [residual, violation, tail] = cols.slacks(i);
                    // Split the error into a bounded-slope core and a linear tail.
                    for (limit, sign) in [(pair.lower, -1.), (pair.upper, 1.)] {
                        rows.push_inequality(
                            [
                                (a, sign),
                                (d, -sign * pair.strike),
                                (residual, -sign),
                                (tail, -1.),
                            ],
                            sign * mid,
                        );
                        if let Some(limit) = limit {
                            rows.push_inequality(
                                [(residual, sign), (violation, -1.)],
                                sign * (limit - mid),
                            );
                        }
                    }
                    rows.push_inequality([(violation, -1.)], 0.);
                    self.q[violation] = l1;
                    self.p.add_quad(&[(violation, 1.)], l2);
                    let pull = bounded.map_or(0., |(lo, hi)| {
                        self.p.add_quad(&[(residual, 1.)], weak);
                        weak * ((hi - mid).max(mid - lo) + pair.width)
                    });
                    self.q[tail] = l1 + 2. * (l2 * pair.width + pull);
                }
            }
        }
    }

    fn curve_anchors(
        &mut self,
        data: &ParityData,
        times: &[f64],
        chain: &PreparedChain<'_>,
        rows: &mut Constraints,
        first_window: usize,
    ) {
        let spec = chain.spec;
        let default_discount_prior = chain.rate_curve.is_none();
        let cols = self.columns;
        let spot = cols.spot();
        let scale = data.spot_scale;
        for (i, event) in data.exercise_windows.iter().enumerate() {
            let j = event.expiry;
            let noise = event.call.noise.hypot(event.put.noise);
            let weight = event.confidence * (scale / noise).powi(2);
            // Approximate the ex-date discount linearly to keep exercise
            // constraints linear. Published cash uses log interpolation.
            let div_weight = chain.expiries[j]
                .declared_dividend
                .map_or(0.5, |d| d.weight);
            let call = ExerciseAnchor {
                wing: &event.call,
                discount: -event.call.strike,
                payment: 0.,
                spot: event.spot,
            };
            let put = ExerciseAnchor {
                wing: &event.put,
                discount: event.put.strike,
                payment: 1.,
                spot: -event.spot,
            };
            for (side, anchor) in [call, put].into_iter().enumerate() {
                let wing = anchor.wing;
                let slack = first_window + 2 * i + side;
                let d_left = (1.0 - div_weight) * anchor.discount / scale;
                let d_right = div_weight * anchor.discount / scale;
                let terms = [
                    (cols.discount(j - 1), d_left),
                    (cols.discount(j), d_right),
                    (cols.dividends(j), anchor.payment),
                    (cols.dividends(j - 1), -anchor.payment),
                ];
                for (limit, sign) in [(wing.interval.bid, -1.), (wing.interval.ask, 1.)] {
                    rows.push_inequality(
                        terms
                            .map(|(k, w)| (k, sign * w))
                            .into_iter()
                            .chain([(slack, -1.)]),
                        sign * (limit.value() - anchor.spot) / scale,
                    );
                }
                // Crossing an executable edge costs ten times the midpoint pull.
                self.p.add_quad(&[(slack, 1.)], 10. * weight);
                self.p.add_quad(&terms, weight);
                for (k, w) in terms {
                    self.q[k] -= 2. * weight * w * (wing.mid.value() - anchor.spot) / scale;
                }
            }
        }
        // Small L2 penalty on increments of H, independent of the L1 penalty.
        self.p.add_quad(&[(cols.dividends(0), 1.0)], 1e-3);
        for j in 1..times.len() {
            self.p.add_quad(
                &[(cols.dividends(j), 1.0), (cols.dividends(j - 1), -1.0)],
                1e-3,
            );
        }
        for (j, &time) in times.iter().enumerate() {
            let t = time.max(1.0 / 365.0);
            let a = cols.prepaid(j);
            let d = cols.discount(j);
            if let Some(anchor) = data.slices[j].forward_anchor() {
                // Penalize (A - D F) / F independently of the delivery unit.
                let scale = data.prepaid_scale(j);
                let forward = anchor.price / scale;
                let weight = anchor.weight * (scale / anchor.price).powi(2);
                self.p.add_quad(&[(a, 1.0), (d, -forward)], weight);
            }
            if !spec.is_futures() {
                // With no residual continuous yield, A + H = S₀.
                self.p.add_quad(
                    &[(a, 1.0), (cols.dividends(j), 1.0), (spot, -1.0)],
                    1.0 / t.max(0.05),
                );
            }
            if default_discount_prior {
                let (discount, weight) = if spec.is_futures() {
                    let prior = data.slices[j].discount_prior(futures_discount_prior(spec, t));
                    (prior, 5.0)
                } else {
                    let prior = (-0.03 * t).exp();
                    if spec.is_american() {
                        let slice = &data.slices[j];
                        let (lo, hi) = slice.discount_bounds;
                        let information = slice
                            .pairs
                            .iter()
                            .filter_map(|p| p.midpoint.map(|_| p.reliability))
                            .sum::<f64>();
                        let weight = if times.len() == 1 {
                            5.
                        } else {
                            1e-3 + 5. / (1. + information.powi(2))
                        };
                        (prior.clamp(lo, hi), weight)
                    } else {
                        (prior, 1e-3)
                    }
                };
                self.p.add_quad(&[(d, 1.0)], weight);
                self.q[d] += -2.0 * weight * discount;
            }
        }
        if spec.is_futures() {
            self.p.add_quad(&[(spot, 1.0)], 1e-3);
            self.q[spot] += -2.0 * 1e-3;
        }
    }

    fn rate_prior(&mut self, prior: &RatePrior, first_rate: usize, rows: &mut Constraints) {
        let cols = self.columns;
        let basis_col = prior.basis_ridge.map(|ridge| {
            let col = first_rate + 2 * prior.expiries.len();
            self.p.add_quad(&[(col, 1.0)], ridge);
            col
        });
        for (idx, entry) in prior.expiries.iter().enumerate() {
            let d = cols.discount(entry.expiry);
            let u = first_rate + 2 * idx;
            let v = u + 1;
            let delta = entry.deadband;
            for sign in [1.0, -1.0] {
                let mut terms = Vec::with_capacity(4);
                terms.push((d, sign));
                if let Some(col) = basis_col {
                    terms.push((col, sign * entry.basis_coeff));
                }
                terms.push((u, -delta));
                terms.push((v, -delta));
                rows.push_inequality(terms, sign * entry.target + delta);
            }
            rows.push_inequality([(u, -1.0)], 0.0);
            rows.push_inequality([(v, -1.0)], 0.0);
            self.p.add_quad(&[(u, 1.0)], 0.5 * entry.weight);
            self.q[v] += entry.weight;
        }
    }

    /// Penalize changes in slope across adjacent tenors. At time zero,
    /// D(0) = 1 is a constant and A(0) + H(0) = S₀ is a fitted variable.
    fn curvature(&mut self, times: &[f64], spec: ContractSpec) {
        let cols = self.columns;
        for j in 0..times.len() - 1 {
            let previous = if j == 0 { 0.0 } else { times[j - 1] };
            let left = (times[j] - previous).max(1.0 / 365.0);
            let right = (times[j + 1] - times[j]).max(1.0 / 365.0);
            let weight = 25.0 * 0.5 * (left + right);
            let a = 1.0 / left;
            let c = 1.0 / right;
            let b = -(a + c);

            if j == 0 {
                self.p
                    .add_quad(&[(cols.discount(0), b), (cols.discount(1), c)], weight);
                self.q[cols.discount(0)] += 2.0 * weight * b * a;
                self.q[cols.discount(1)] += 2.0 * weight * c * a;
            } else {
                self.p.add_quad(
                    &[
                        (cols.discount(j - 1), a),
                        (cols.discount(j), b),
                        (cols.discount(j + 1), c),
                    ],
                    weight,
                );
            }
            if spec.is_futures() {
                continue;
            }

            let [a0, h0, a1, h1] = [
                (cols.prepaid(j), b),
                (cols.dividends(j), b),
                (cols.prepaid(j + 1), c),
                (cols.dividends(j + 1), c),
            ];
            if j == 0 {
                self.p.add_quad(&[(cols.spot(), a), a0, h0, a1, h1], weight);
            } else {
                self.p.add_quad(
                    &[
                        (cols.prepaid(j - 1), a),
                        (cols.dividends(j - 1), a),
                        a0,
                        h0,
                        a1,
                        h1,
                    ],
                    weight,
                );
            }
        }
    }
}

pub(super) fn dividend_cap(t: f64) -> f64 {
    (0.05 + 0.20 * t).min(0.25)
}

pub(super) fn prepaid_cap(t: f64) -> f64 {
    (0.02 * t).exp()
}

fn curve_constraints(
    rows: &mut Constraints,
    cols: Columns,
    data: &ParityData,
    times: &[f64],
    spec: ContractSpec,
    cfg: &CarryConfig,
    prices: PriceBounds,
) {
    let spot = cols.spot();
    if let Some(price) = data.fixed_spot {
        rows.push_equality([(spot, 1.)], price / data.spot_scale);
    }
    for (j, &t) in times.iter().enumerate() {
        let a = cols.prepaid(j);
        let d = cols.discount(j);
        let h = cols.dividends(j);
        let (lower, upper) = data.slices[j].discount_bounds;
        rows.push_inequality([(d, -1.0)], -lower);
        rows.push_inequality([(d, 1.0)], upper);
        rows.push_inequality([(a, -1.0)], -prices.floor());

        // H starts at zero and cannot decrease or exceed the dividend cap.
        if j == 0 {
            rows.push_inequality([(h, -1.0)], 0.0);
        } else {
            rows.push_inequality([(cols.dividends(j - 1), 1.0), (h, -1.0)], 0.0);
        }
        let cap = dividend_cap(t);
        rows.push_inequality([(h, 1.0), (spot, -cap)], 0.0);
        if !cfg.allow_negative_rates {
            if j > 0 {
                rows.push_inequality([(d, 1.0), (cols.discount(j - 1), -1.0)], 0.0);
            }
            if !spec.is_futures() {
                rows.push_inequality([(a, 1.0), (spot, -prepaid_cap(t))], 0.0);
            }
        }
    }
    rows.push_inequality([(spot, -1.0)], -prices.floor());
}

fn fit_dividends(
    mut q: Vec<f64>,
    cols: Columns,
    spec: ContractSpec,
    mut solve: impl FnMut(&[f64]) -> Result<Vec<f64>>,
) -> Result<Vec<f64>> {
    let penalty = if spec.is_futures() { 100. } else { 0.25 };
    // With equal weights, Σ wⱼ (Hⱼ - Hⱼ₋₁) telescopes to w H_last.
    let last = cols.dividends(cols.expiries - 1);
    q[last] += penalty;
    let first = solve(&q)?;
    let steps = cols.steps(&first, 1.0);
    // Always reweight the American spot seed, even for small payments.
    if (!spec.is_american() || spec.is_futures())
        && steps.iter().copied().fold(0.0_f64, f64::max) < 2e-4
    {
        return Ok(first);
    }

    // One reweighted L1 pass favors sparse payments. In cumulative coordinates
    // the coefficient of Hⱼ is wⱼ - wⱼ₊₁, with zero weight after the last expiry.
    let epsilon = 2e-3;
    let weight = |step: f64| penalty * (2.5 * epsilon / (step + epsilon));
    q[last] -= penalty;
    for (j, pair) in steps.windows(2).enumerate() {
        q[cols.dividends(j)] += weight(pair[0]) - weight(pair[1]);
    }
    q[last] += weight(steps[cols.expiries - 1]);
    solve(&q)
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;
    use crate::ExerciseStyle::American;
    use crate::ExerciseStyle::European;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::PremiumStyle::Upfront;
    use crate::Quote;
    use crate::carry::parity;

    #[test]
    fn american_discount_is_continuous_when_a_pair_loses_support() -> crate::Result<()> {
        let fit_curve = |shift| {
            let books = [0.25, 0.5].map(|t| {
                let mut quotes = Vec::new();
                for k in [90., 95., 100., 105., 110.] {
                    let bump = if t == 0.5 && k == 100. { shift } else { 0. };
                    let call = 120. - (1. - 0.06 * t) * k + bump;
                    quotes.push(Quote::call(k, call - 0.05, call + 0.05));
                    quotes.push(Quote::put(k, 19.95, 20.05));
                }
                ExpiryQuotes::new(t, quotes)
            });
            let input = OptionChain::new(ContractSpec::linear_spot(American), 0.01, books.into());
            crate::carry::estimate_carry(&input.prepare()?, &CarryConfig::default())
        };
        // Two parity intervals span 0.20 together. Support fades over two more ticks.
        let boundary = 0.20 + 2. * 0.01;
        let inside = fit_curve(boundary - 1e-7)?;
        let outside = fit_curve(boundary + 1e-7)?;
        for (curve, count) in [(&inside, 5), (&outside, 4)] {
            for (j, expected) in [5, count].into_iter().enumerate() {
                let crate::CarrySource::JointFit { parity_pairs, .. } = curve.sources()[j] else {
                    panic!("expected a parity fit");
                };
                assert_eq!(parity_pairs, expected);
            }
        }
        let a = inside.discount_factors().unwrap();
        let b = outside.discount_factors().unwrap();
        assert_abs_diff_eq!(a[0], b[0], epsilon = 1e-7);
        assert_abs_diff_eq!(a[1], b[1], epsilon = 1e-7);
        assert!((fit_curve(0.)?.discount_factors().unwrap()[1] - b[1]).abs() > 1e-5);
        Ok(())
    }

    #[test]
    fn spread_shortcut_matches_huber_through_dividend_reweighting() -> crate::Result<()> {
        use crate::OptionKind::Call;
        use crate::OptionKind::Put;
        let times = [0.25, 0.50, 0.75];
        let cfg = CarryConfig::default();
        for (style, shift) in [
            (European, 0.),
            (European, 0.05),
            (European, 0.50),
            (American, 0.),
            (American, 0.2),
            (American, -0.2),
            (American, 2.),
            (American, -2.),
        ] {
            let spec = ContractSpec::linear_spot(style);
            let expiries = times.map(|t| {
                let prepaid = if t < 0.50 { 100.0 } else { 98.0 };
                let mut quotes = Vec::new();
                for k in [95.0, 100.0, 105.0] {
                    let center = t == 0.50 && k == 100.;
                    let call = prepaid - k + 10.0 + if center { shift } else { 0. };
                    if style == American && center {
                        quotes.extend(if shift < 0. {
                            [
                                Quote::ask_only(Call, k, call + 0.01),
                                Quote::bid_only(Put, k, 9.99),
                            ]
                        } else {
                            [
                                Quote::bid_only(Call, k, call - 0.01),
                                Quote::ask_only(Put, k, 10.01),
                            ]
                        });
                    } else {
                        quotes.extend([
                            Quote::call(k, call - 0.01, call + 0.01),
                            Quote::put(k, 9.99, 10.01),
                        ]);
                    }
                }
                ExpiryQuotes::new(t, quotes)
            });
            let mut input = OptionChain::new(spec, 0.01, expiries.into());
            for _ in 0..2 {
                let chain = input.prepare()?;
                let data = parity::collect(&chain, &cfg)?;
                let problem = Problem::new(&data, &times, &chain, &cfg)?;
                let cols = problem.columns();
                let (huber, q) = problem.program(Form::Huber, None, PriceBounds::Full);
                let solution =
                    fit_dividends(q, cols, spec, |cost| huber.solve("Huber reference", cost))?;
                let reference = cols.estimates(&solution, &data);
                let fitted = fit(&data, &times, &chain, &cfg)?;
                assert!(reference.dividend_steps[1] > 1.0);
                let value = reference.prepaid[1] - 100. * reference.discounts[1];
                // Distance to the executable edge, signed towards the violated side.
                let gap = if shift < 0. {
                    value + 2. - shift
                } else {
                    shift - 2. - value
                } - 0.02;
                // The two full spreads total 0.04. For the American half-line
                // the half-year exercise risk is 0.6, with less than 0.2 of
                // discount uncertainty over the two-point forward gap.
                match (style, shift.abs()) {
                    (_, 0.) => assert!(gap <= 0.),
                    (American, 0.2) => assert!(gap > 0. && gap < 0.6),
                    (American, _) => assert!(gap > 0.6_f64.hypot(0.2)),
                    (European, 0.05) => assert!(gap > 0. && gap < 0.04),
                    (European, _) => assert!(gap > 0.04),
                }
                assert_abs_diff_eq!(fitted.spot, reference.spot, epsilon = 1e-3);
                for j in 0..times.len() {
                    assert_abs_diff_eq!(fitted.prepaid[j], reference.prepaid[j], epsilon = 1e-3);
                    assert_abs_diff_eq!(
                        fitted.discounts[j],
                        reference.discounts[j],
                        epsilon = 1e-5
                    );
                    assert_abs_diff_eq!(
                        fitted.dividend_steps[j],
                        reference.dividend_steps[j],
                        epsilon = 1e-3
                    );
                }
                for book in &mut input.expiries {
                    book.quotes.reverse();
                }
            }
        }
        Ok(())
    }

    #[test]
    fn shared_upfront_forward_is_stationary() -> crate::Result<()> {
        let expiry = |t, call| {
            let quotes = vec![Quote::call(100.0, call, call), Quote::put(100.0, 1.0, 1.0)];
            let mut e = ExpiryQuotes::new(t, quotes);
            e.delivery = Some("A".into());
            e
        };
        let spec = ContractSpec::linear_futures(European, Upfront);
        let input = OptionChain::new(spec, 0.01, vec![expiry(0.02, 1.0), expiry(0.04, 1.2)]);
        let chain = input.prepare()?;
        let cfg = CarryConfig::default();
        let data = parity::collect(&chain, &cfg)?;
        let times = &[0.02, 0.04];
        let fitted = fit(&data, times, &chain, &cfg)?;

        // Solve once more with the equality linearized at the fitted F and D.
        let problem = Problem::new(&data, times, &chain, &cfg)?;
        let cols = problem.columns();
        let state = SharedForwardState {
            deliveries: vec![DeliveryForward {
                group: &chain.calendar.groups()[0],
                forward: fitted.prepaid[0] / fitted.discounts[0] / data.prepaid_scale(0),
            }],
            discounts: fitted.discounts,
        };
        let next = problem.solve_step(Some(&state))?;
        for (j, &discount) in state.discounts.iter().enumerate() {
            let new_d = next[cols.discount(j)];
            let new_f = next[cols.prepaid(j)] * data.prepaid_scale(j) / new_d;
            assert_abs_diff_eq!(new_f, fitted.prepaid[j] / discount, epsilon = 1e-8);
            assert_abs_diff_eq!(new_d, discount, epsilon = 1e-8);
        }
        Ok(())
    }

    #[test]
    fn tight_single_strike_expiry_keeps_full_rate_prior_without_cancellation() -> crate::Result<()>
    {
        let spec = ContractSpec::linear_futures(European, Upfront);
        let rate = 0.055;
        let times = [0.25, 0.5, 0.75, 1.0];
        let expiries = times
            .into_iter()
            .map(|t| {
                // Single tight strike (1e-5 half-spread) at K = 100 on F = 100 carries zero slope
                // information for D(T); centered WLS must give info_d == 0 and no bogus basis vote.
                let mut e = ExpiryQuotes::new(
                    t,
                    vec![
                        Quote::call(100.0, 5.0 - 1e-5, 5.0 + 1e-5),
                        Quote::put(100.0, 5.0 - 1e-5, 5.0 + 1e-5),
                    ],
                );
                e.delivery = Some("A".into());
                e
            })
            .collect();
        let mut input = OptionChain::new(spec, 1e-5, expiries);
        input.rate_curve = vec![crate::RatePoint::new(0.5, rate)];
        let chain = input.prepare()?;
        let cfg = CarryConfig::default();
        let data = parity::collect(&chain, &cfg)?;
        let problem = Problem::new(&data, &times, &chain, &cfg)?;
        let prior = problem.rate_prior.as_ref().unwrap();
        assert!(prior.basis_ridge.is_none());
        assert_eq!(prior.expiries.len(), 4);
        for entry in &prior.expiries {
            assert_abs_diff_eq!(entry.weight, RatePrior::BASE_WEIGHT, epsilon = 1e-15);
        }
        let fitted = fit(&data, &times, &chain, &cfg)?;
        for (&d, &t) in fitted.discounts.iter().zip(&times) {
            let implied = -d.ln() / t;
            assert!(
                (implied - rate).abs() <= RATE_DEADBAND + 1e-4,
                "single-strike expiry rate {implied} drifted outside deadband around {rate}"
            );
        }
        Ok(())
    }

    #[test]
    fn zero_dte_slice_does_not_inflate_rate_info_or_veto_shared_basis() -> crate::Result<()> {
        let spec = ContractSpec::linear_spot(European);
        let true_rate = 0.04;
        let shifted_curve_rate = 0.06;
        let t_zero_dte = 10.0 / (365.0 * 24.0 * 60.0);
        let times = [t_zero_dte, 0.25, 0.5, 1.0];
        let spot = 100.0;
        let strikes = [90.0, 100.0, 110.0];

        let make_expiry = |t: f64, implied_rate: f64, half_spread: f64| {
            let d = (-implied_rate * t).exp();
            let quotes = strikes
                .iter()
                .flat_map(|&k| {
                    // C - P = S - D * K with monotone, strictly convex call/put prices.
                    let parity = spot - d * k;
                    let tv = if (k - spot).abs() < 1e-6 { 2.0 } else { 0.5 };
                    let call = tv + parity.max(0.0);
                    let put = call - parity;
                    [
                        Quote::call(k, call - half_spread, call + half_spread),
                        Quote::put(k, put - half_spread, put + half_spread),
                    ]
                })
                .collect();
            ExpiryQuotes::new(t, quotes)
        };

        // 0DTE midpoint implies 9% (> shifted 6% + 25bp) from a ~1.7e-5 price tilt;
        // with unclamped basis_coeff, its rate information stays << 1 so it neither
        // casts an opposing vote against the 3 longer expiries nor loses its prior weight.
        let expiries = vec![
            make_expiry(t_zero_dte, 0.09, 5e-6),
            make_expiry(0.25, true_rate, 0.002),
            make_expiry(0.5, true_rate, 0.002),
            make_expiry(1.0, true_rate, 0.002),
        ];
        let mut input = OptionChain::new(spec, 1e-6, expiries);
        input.rate_curve = vec![crate::RatePoint::new(0.5, shifted_curve_rate)];
        let chain = input.prepare()?;
        let cfg = CarryConfig::default();
        let data = parity::collect(&chain, &cfg)?;
        let problem = Problem::new(&data, &times, &chain, &cfg)?;
        let prior = problem.rate_prior.as_ref().unwrap();

        assert!(
            prior.basis_ridge.is_some(),
            "0DTE slice must not cast a spurious opposing vote vetoing shared_basis"
        );
        let zero_dte_prior = prior.expiries.iter().find(|e| e.expiry == 0).unwrap();
        assert!(
            zero_dte_prior.weight > 0.5 * RatePrior::BASE_WEIGHT,
            "0DTE slice rate info should stay small, got weight {}",
            zero_dte_prior.weight
        );

        let fitted = fit(&data, &times, &chain, &cfg)?;
        for (&d, &t) in fitted.discounts[1..].iter().zip(&times[1..]) {
            let implied = -d.ln() / t;
            assert_abs_diff_eq!(implied, true_rate, epsilon = 1e-3);
        }
        Ok(())
    }
}
