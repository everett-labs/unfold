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

use std::f64::consts::FRAC_1_SQRT_2;
use std::iter;
use std::mem;
use std::sync::LazyLock;
use std::sync::OnceLock;

use exn::bail;
use unfold_math::BinaryScale;
use unfold_math::clamp_to;
use unfold_math::log_ratio;
use unfold_math::median;
use unfold_pricing::black_forward_delta;
use unfold_pricing::normalized_vega;

use crate::calibrate::american::DIVIDEND_FLOOR_TOL;
use crate::calibrate::american::DividendMode;
use crate::calibrate::american::DividendMode::Debias;
use crate::calibrate::american::DividendMode::Select;
use crate::calibrate::american::SpotMode;
use crate::calibrate::american::SpotPhase;
use crate::calibrate::american::Step;
use crate::calibrate::american::dividend_changes;
use crate::calibrate::american::seed::SpotAnchor;
use crate::calibrate::american::seed::supported_term;
use crate::calibrate::american::shifted_curve_rate;
use crate::calibrate::american::trial_carry;
use crate::calibrate::american::trial_published;
use crate::calibrate::american::weights::dynamic_expiry_weights;
use crate::calibrate::american::weights::effective_min_tick;
use crate::calibrate::american::weights::pilot_support;
use crate::calibrate::american::weights::precision;
use crate::calibrate::american::weights::reliable_min_tick;
use crate::calibrate::basis::Basis;
use crate::calibrate::candidate::Candidate;
use crate::calibrate::config::GAP;
use crate::calibrate::config::LOGNORMAL;
use crate::calibrate::probe::map_expiries;
use crate::calibrate::probe::spline_solution;
use crate::calibrate::qp::Qp;
use crate::calibrate::qp::Row;
use crate::calibrate::quotes::GUARD;
use crate::calibrate::quotes::PendingLoss;
use crate::contract::OptionKind;
use crate::contract::ResolvedQuoteSelection;
use crate::ir::carry::Carry;
use crate::ir::carry::CarrySource::JointFit;
use crate::ir::carry::CarrySource::SpotReference;
use crate::ir::chain::PreparedChain;
use crate::ir::chain::PreparedRateCurve;
use crate::ir::chain::RawSpread;
use crate::ir::chain::Row as ChainRow;
use crate::ir::spline::CallSpline;
use crate::ir::spline::ExpirySpline;
use crate::pricing::american::TreeMarket;
use crate::pricing::calendar::CalendarPricers;
use crate::pricing::calendar::violations;
use crate::pricing::carry::DiscountBounds;
use crate::pricing::carry::MIN_PUBLISHED_DIVIDEND_RATIO;
use crate::pricing::carry::RATE_DEADBAND;
use crate::pricing::carry::carry_caps;
use crate::pricing::carry::log_discount_between;
use crate::pricing::clock::exercise_iv_status;
use crate::pricing::pricer::ContractPricer;
use crate::pricing::pricer::TerminalPrices;
use crate::pricing::shape::SplineMeasurement;
use crate::support::error::Result;
use crate::support::error::UnfoldError;

pub(super) fn huber(r: f64) -> f64 {
    let a = r.abs();
    if a <= 1. { 0.5 * a * a } else { a - 0.5 }
}

pub(super) const CASH_L1: f64 = 0.002;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct FundingPrior {
    rate_weights: Vec<f64>,
    scales: Vec<f64>,
    basis_ridge: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct DividendPrior {
    windows: Vec<DividendWindowPrior>,
}

pub(super) struct Extrapolated {
    pub(super) surface: Candidate,
    pub(super) basis: f64,
    pub(super) change: f64,
    pub(super) residual: f64,
    pub(super) cache: TerminalPrices,
}

#[derive(Default)]
pub(super) struct Variables<'a> {
    spot: Row,
    forwards: Vec<Row>,
    payments: Vec<Row>,
    discounts: Vec<Row>,
    free_carry: Vec<(CarryVar, usize, f64)>, // variable, QP column, scale
    metric: Vec<(Row, f64)>,
    quotes: Vec<Vec<QuoteModel<'a>>>,
    pairs: Vec<Vec<PairModel>>,
    regularizer: Regularizer,
    shapes: Vec<CarryShape>,
    reg_len: usize,
    wing_slacks: Vec<(usize, Row)>,
    reg_solution: Vec<f64>,
    pub(super) max_extrapolation: f64,
    pub(super) funding_prior: Option<FundingPrior>,
    pub(super) dividend_prior: Option<DividendPrior>,
    pub(super) active_basis: bool,
    basis_move: Row,
    pub(super) next_basis: f64,
    change: f64,
    pub(super) predicted: f64,
    pub(super) slope: f64,
    pub(super) damping_work: f64,
    pub(super) direction: Vec<(f64, f64)>,
    pub(super) gradient: f64,
}

impl Variables<'_> {
    pub(super) fn record_extrapolation(&mut self, qp: &Qp, solution: &[f64], tol: f64) {
        self.slope = qp.directional_derivative(solution);
        self.max_extrapolation = qp.max_extrapolation(solution, tol);
        self.reg_solution = solution[..self.reg_len.min(solution.len())].to_vec();
    }

    fn add_shape(&self, qp: &mut Qp) {
        for shape in &self.shapes {
            shape.funding.add(qp);
            shape.yield_bend.add(qp);
        }
    }

    // Compute the actual change in the same log-slope loss used by the
    // tangent QP, including mandatory removals and bounded trial steps.
    fn shape_cost(&self, carry: &DecodedCarry) -> f64 {
        let Some(first) = self.shapes.first() else {
            return 0.;
        };
        let mut previous = (1., carry.spot);
        let mut slopes = (0., 0.);
        let mut total = 0.;
        let mut cost = 0.;
        let intervals = iter::once(first.prev_dt).chain(self.shapes.iter().map(|s| s.dt));
        for (j, dt) in intervals.enumerate() {
            total += carry.payments[j];
            let d = carry.discount[j];
            let b = carry.forward[j] * d + total;
            let r = log_ratio(d, previous.0) / dt;
            let q = log_ratio(b, previous.1) / dt;
            if j > 0 {
                let shape = &self.shapes[j - 1];
                cost += shape.funding.loss(r - slopes.0) + shape.yield_bend.loss(q - slopes.1);
            }
            previous = (d, b);
            slopes = (r, q);
        }
        cost
    }

    fn predicted_shape_cost(&self, x: &[f64]) -> f64 {
        self.shapes
            .iter()
            .map(|s| {
                s.funding.loss(s.funding.row.eval(x)) + s.yield_bend.loss(s.yield_bend.row.eval(x))
            })
            .sum()
    }

    fn free(&mut self, qp: &mut Qp, var: CarryVar, scale: f64) -> Row {
        self.free_carry.push((var, qp.num_vars(), scale));
        qp.var() * scale
    }

    fn carry_metric(&mut self, row: &Row, scale: f64, weight: f64) {
        if row.has_terms() {
            self.metric.push((row.clone() * scale, weight));
        }
    }

    fn eval_regularizer(&self, x: &[f64], at: &DecodedCarry, carry: &DecodedCarry) -> f64 {
        if self.free_carry.is_empty() {
            return self.regularizer.eval(x) + self.shape_cost(carry) - self.shape_cost(at);
        }
        // Reprice the regularizer at the same physical carry as the quotes.
        let mut actual = x.to_vec();
        for &(var, column, scale) in &self.free_carry {
            let delta = match var {
                CarryVar::Spot => continue, // Spot is never snapped.
                // Keep the solver coordinate for unsnapped forwards, including shared delivery.
                CarryVar::Forward(j) if at.forward[j] + x[column] * scale == carry.forward[j] => {
                    continue;
                }
                CarryVar::Forward(j) => carry.forward[j] - at.forward[j],
                CarryVar::Discount(j) => carry.discount[j] - at.discount[j],
                CarryVar::Payment(j) => carry.payments[j] - at.payments[j],
            };
            actual[column] = delta / scale;
        }
        self.regularizer.eval(&actual) + self.shape_cost(carry) - self.shape_cost(at)
    }

    fn evaluate(&mut self, x: &[f64], damping: f64, at: &DecodedCarry, carry: &DecodedCarry) {
        self.change = self.regularizer.eval(x) + self.predicted_shape_cost(x) - self.shape_cost(at);
        self.predicted = self.change;
        for m in self.quotes.iter().flatten() {
            self.predicted += m.change(m.value + m.movement.eval(x));
        }
        for p in self.pairs.iter().flatten() {
            self.predicted += p.change(p.value + p.movement.eval(x));
        }
        self.direction.clear();
        let mut norm2 = 0.;
        for (row, weight) in &self.metric {
            let movement = row.eval(x);
            norm2 += weight * movement.powi(2);
            self.direction.push((movement, *weight));
        }
        self.gradient = 2. * damping * norm2.sqrt();
        self.damping_work = 2. * damping * norm2;
        if !self.free_carry.is_empty() || !self.shapes.is_empty() {
            self.change = self.eval_regularizer(x, at, carry);
        }
    }
}

// The selected rows and their order are fixed for one solve. Keep only
// prices and derivatives in physical units, independent of QP columns.
pub(super) struct Tangents(Vec<OnceLock<Vec<QuoteTangent>>>);

impl Tangents {
    pub(super) fn new(surface: &Candidate) -> Self {
        Self((0..surface.n_expiries()).map(|_| OnceLock::new()).collect())
    }
}

impl<'a> Step<'a> {
    pub(super) fn warm(&mut self) -> Result<(Vec<ExpirySpline>, Carry)> {
        let mut qp = Qp::default();
        let linear = self.prepare(&mut qp)?;
        let chain = self.probe.chain;
        let at = self.current.carry();
        self.model.add_shape(&mut qp);
        self.add_funding(&mut qp, &linear, None);
        self.add_dividend_prior(&mut qp, &linear, None);
        for (j, rows) in linear.iter().enumerate() {
            let unit = self.probe.ticks[j].max(0.0001 * at.f[j]);
            qp.penalty(self.model.forwards[j].clone() * (1. / unit), 0.01);
            qp.penalty(self.model.discounts[j].clone() * (at.f[j] / unit), 0.0001);
            for w in rows.windows(2) {
                let Some(pair) = PairTerms::from_legs(w[0].pair_leg(), w[1].pair_leg()) else {
                    continue;
                };
                let err = w[0].value - w[1].value - pair.mid;
                let movement = w[0].carry_move.clone() - w[1].carry_move.clone();
                for (gap, wt) in [
                    (err, PairModel::CENTER),
                    (err - clamp_to(err, -pair.half, pair.half), 1.),
                ] {
                    if gap != 0. || wt == PairModel::CENTER {
                        let row = (movement.clone() + Row::constant(gap)) * (1. / pair.noise);
                        qp.penalty(
                            row,
                            0.5 * wt * pair.weight / (gap.abs() / pair.noise).max(1.),
                        );
                    }
                }
            }
            for q in rows {
                let res = q.row.bid.map_or(0., |b| (b.0 - q.value).max(0.))
                    - q.row.ask.map_or(0., |a| (q.value - a.0).max(0.));
                let w = (1. - q.slope).powi(2) * q.weight;
                if w > 0. && res != 0. {
                    let row = (q.carry_move.clone() + Row::constant(-res)) * (1. / q.noise);
                    qp.penalty(row, 0.5 * w / (res.abs() / q.noise).max(1.));
                }
            }
        }
        let x = if qp.num_vars() > 0 {
            qp.solve(self.probe.cfg.solver_tol)?.0
        } else {
            vec![]
        };
        self.model.next_basis = self.basis + self.model.basis_move.eval(&x);
        let mut raw = DecodedCarry::from_curve(at);
        raw.spot += self.model.spot.eval(&x);
        for (j, d) in raw.discount.iter_mut().enumerate() {
            *d += self.model.discounts[j].eval(&x);
            if self.spot.is_some() {
                raw.forward[j] += self.model.forwards[j].eval(&x);
                raw.payments[j] += self.model.payments[j].eval(&x);
            }
        }
        let times = self.spot.map(|_| at.times.as_slice());
        let carry = raw
            .bounded(Some(at), times, !self.cfg.allow_negative_rates, self.bounds)?
            .trial(at, chain)?;
        let curves = map_expiries(chain, |j| {
            let mut qp = Qp::default();
            let curve = self.current.curve(j);
            let basis = Basis::probe_like(&mut qp, curve);
            basis.regularize(&mut qp, &self.probe.observations[j].local, 1., LOGNORMAL);
            let mut loss = vec![];
            let rows = &linear[j];
            let mut values = Vec::with_capacity(rows.len());
            for q in rows {
                let v = Row::constant(q.value + q.carry_move.eval(&x))
                    + (basis.call(q.x) - Row::constant(q.call)) * (at.a[j] * q.slope);
                values.push(v.clone());
                if q.weight < 1e-10 || q.slope == 0. {
                    continue;
                }
                let w = q.center;
                if let Some(s) = q.row.raw_spread() {
                    let r = (v.clone() - Row::constant(s.midpoint().0)) * (1. / q.noise);
                    loss.push((r.clone(), w * q.weight));
                    loss.push((r * -1., w * q.weight));
                }
                if w < 1. {
                    for (bound, sign) in [(q.row.bid, -1.), (q.row.ask, 1.)] {
                        if let Some(b) = bound {
                            loss.push((
                                (v.clone() - Row::constant(b.0 - sign * q.inset))
                                    * (sign / q.noise),
                                (1. - w) * q.weight,
                            ));
                        }
                    }
                }
            }
            for (u, w) in rows.windows(2).enumerate() {
                if w[0].slope == w[1].slope {
                    continue;
                }
                let Some(pair) = PairTerms::from_legs(w[0].pair_leg(), w[1].pair_leg()) else {
                    continue;
                };
                if pair.weight < 1e-10 {
                    continue;
                }
                let diff = values[u].clone() - values[u + 1].clone();
                for (limit, sign) in [(pair.lower, -1.), (pair.upper, 1.)] {
                    loss.push((
                        (diff.clone() - Row::constant(limit)) * (sign / pair.noise),
                        pair.weight,
                    ));
                }
                let r = (diff - Row::constant(pair.mid)) * (1. / pair.noise);
                loss.push((r.clone(), pair.weight * PairModel::CENTER));
                loss.push((r * -1., pair.weight * PairModel::CENTER));
            }
            Ok(basis.solve(&qp.probe(loss)?))
        })?;
        Ok((spline_solution(curves, &self.probe.observations), carry))
    }

    pub(in crate::calibrate) fn build(
        &mut self,
        qp: &mut Qp,
        bases: &[Basis],
        pending: &mut Vec<PendingLoss>,
    ) -> Result<()> {
        let guard = self.loss_guard();
        let linear = self.prepare(qp)?;
        self.model.reg_len = qp.num_vars();
        self.model.wing_slacks = qp.wing_slacks();
        self.model.regularizer = Regularizer::new(qp.regularizer());

        self.model.add_shape(qp);
        self.add_funding(qp, &linear, Some(pending));
        self.add_dividend_prior(qp, &linear, Some(pending));
        for (row, w) in &self.model.metric {
            qp.penalty_with_damping(row, 0., 0., self.damping * w);
        }
        let at = self.current.carry();
        for (j, (basis, rows)) in bases.iter().zip(linear).enumerate() {
            let f = at.f[j];
            // Even the first maturity sets later exercise dates. Control its
            // unquoted ATM direction independently of today's exercise policy.
            if self.current.pricing().shares_tree_clock(j) {
                let unit = self.probe.ticks[j].max(f * 1e-5);
                // Center in the basis itself. Re-evaluating the spline at
                // the same point can differ by a rounding unit.
                let center = basis.call(1.);
                let origin = center.constant_term();
                let atm = (center - Row::constant(origin)).canonical() * (at.a[j] / unit);
                qp.penalty_with_damping(&atm, 0., 0., self.damping * SMILE_MOVE_WEIGHT);
                self.model.metric.push((atm, SMILE_MOVE_WEIGHT));
            }
            let mut result = Vec::with_capacity(rows.len());
            for q in rows {
                let r = q.row;
                let smile = (basis.call(q.x) - Row::constant(q.call)) * at.a[j];
                let movement = (smile.clone() * q.slope + q.carry_move).canonical();
                let unit = r.tick.max(f * 1e-5);
                let move_weight = if self.scaled { q.weight.max(1.) } else { 1. };
                let smile = (smile * (1. / unit)).canonical();
                qp.penalty_with_damping(&smile, 0., 0., self.damping * SMILE_MOVE_WEIGHT);
                self.model.metric.push((smile, SMILE_MOVE_WEIGHT));

                let scale = q.sign / q.noise;
                let error = (q.value - q.target) * scale;
                let spread = r.raw_spread();
                let mid_weight = if spread.is_some() {
                    q.center * q.weight
                } else {
                    0.
                };
                let normalized = movement.clone() * (1. / q.noise);
                qp.penalty_with_damping(
                    &normalized,
                    error,
                    mid_weight / 2.,
                    self.damping * move_weight,
                );
                add_quote_losses(
                    qp,
                    pending,
                    &QuoteLossTerms {
                        movement: &movement,
                        normalized: &normalized,
                        spread,
                        weight: q.weight,
                        center: q.center,
                        inset: q.inset,
                        value: q.value,
                        noise: q.noise,
                        sign: q.sign,
                        mid_weight,
                        error,
                        guard,
                    },
                );
                self.model.metric.push((normalized, move_weight));
                let model = QuoteModel {
                    row: r,
                    value: q.value,
                    premium: q.value - q.eu,
                    opposite: q.opposite,
                    movement,
                    target: q.target,
                    center: q.center,
                    inset: q.inset,
                    noise: q.noise,
                    weight: q.weight,
                    scale,
                };
                result.push(model);
            }
            let mut pairs = Vec::new();
            if at.f.len() > 5 {
                for (u, w) in result.windows(2).enumerate() {
                    let Some(pair) = PairTerms::from_legs(w[0].pair_leg(), w[1].pair_leg()) else {
                        continue;
                    };
                    let value = w[0].value - w[1].value;
                    let movement = (w[0].movement.clone() - w[1].movement.clone()).canonical();
                    let center_err = (value - pair.mid) / pair.noise;
                    let normalized = movement.clone() * (1. / pair.noise);
                    let center_weight = PairModel::CENTER * pair.weight;
                    qp.penalty_with_damping(&normalized, center_err, center_weight / 2., 0.);
                    let center_loss = PendingLoss::Quadratic {
                        row: normalized + Row::constant(center_err),
                        weight: center_weight,
                    };
                    record_loss(qp, pending, center_loss, center_err.abs() > 1. - guard);
                    for (limit, side) in [(pair.lower, -1.), (pair.upper, 1.)] {
                        let edge_err = side * (value - limit) / pair.noise;
                        let edge_row =
                            movement.clone() * (side / pair.noise) + Row::constant(edge_err);
                        let loss = PendingLoss::Inactive {
                            row: edge_row,
                            weight: pair.weight,
                        };
                        record_loss(qp, pending, loss, edge_err > -guard);
                    }
                    pairs.push(PairModel {
                        call: u,
                        put: u + 1,
                        value,
                        movement,
                        mid: pair.mid,
                        half: pair.half,
                        noise: pair.noise,
                        weight: pair.weight,
                    });
                }
            }
            self.model.quotes.push(result);
            self.model.pairs.push(pairs);
        }
        Ok(())
    }

    pub(in crate::calibrate) fn record_extrapolation(
        &mut self,
        qp: &Qp,
        solution: &[f64],
        tol: f64,
    ) {
        self.model.record_extrapolation(qp, solution, tol);
    }

    pub(in crate::calibrate) fn decode(&mut self, x: &[f64]) -> Result<Carry> {
        let at = self.current.carry();
        let before = DecodedCarry::from_curve(at);
        let mut raw = before.clone();
        raw.spot += self.model.spot.eval(x);
        for (j, d) in raw.discount.iter_mut().enumerate() {
            *d += self.model.discounts[j].eval(x);
            if self.spot.is_some() {
                raw.forward[j] += self.model.forwards[j].eval(x);
                raw.payments[j] += self.model.payments[j].eval(x);
            }
        }
        if self.spot.is_none() {
            raw.forward.fill(at.f[0] + self.model.forwards[0].eval(x));
        }
        let times = self.spot.map(|_| at.times.as_slice());
        let carry = raw.bounded(Some(at), times, !self.cfg.allow_negative_rates, self.bounds)?;
        self.model.evaluate(x, self.damping, &before, &carry);
        self.model.next_basis = self.basis + self.model.basis_move.eval(x);
        self.model.predicted += self.predicted_rate_change(x) + self.predicted_dividend_change(x);
        self.trial(carry)
    }

    pub(in crate::calibrate) fn refresh_calendar(&self) -> bool {
        self.spot.is_some_and(|s| s.phase != SpotPhase::Certified)
    }

    pub(in crate::calibrate) fn loss_guard(&self) -> f64 {
        // After a warm change in dividend support, proximity to an old
        // breakpoint predicts little. Expand only actual crossings until
        // the first certified proposal on this support.
        if self
            .spot
            .is_some_and(|s| s.phase == SpotPhase::ChangedSupport)
        {
            0.
        } else {
            GUARD
        }
    }

    pub(in crate::calibrate) fn calendar_tolerance(&self, carry: &Carry) -> f64 {
        match self.calendar_limit {
            Some(limit) => limit.including(carry).tolerance(),
            None => CalendarPricers::surface_tolerance(
                carry,
                self.probe.chain.min_tick(),
                CalendarPricers::DEFAULT_TOLERANCE,
            ),
        }
    }

    pub(in crate::calibrate) fn calendar_move(
        &self,
        earlier: usize,
        later: usize,
        kind: OptionKind,
        k: f64,
    ) -> Option<Row> {
        let key = (k.to_bits(), kind == OptionKind::Put);
        let leg = |j: usize| {
            let quotes = &self.model.quotes[j];
            let i = quotes
                .binary_search_by_key(&key, |m| quote_key(m.row))
                .ok()?;
            Some(quotes[i].movement.clone())
        };
        Some(leg(earlier)? - leg(later)?)
    }

    pub(in crate::calibrate) fn calendar_columns(
        &self,
        trial: &Candidate,
        bases: &[Basis],
        mut visit: impl FnMut(Row, &Candidate),
    ) -> Result<()> {
        let chain = self.probe.chain;
        let bump = 0.1 * chain.min_tick();
        let at = trial.carry();
        let mut shifted = trial.clone();
        // Local derivatives use exactly the events priced at the candidate.
        let published = at.dividend_pv_steps().unwrap_or_default();
        for &(var, _, _) in &self.model.free_carry {
            if matches!(var, CarryVar::Payment(j) if published[j] <= 0.) {
                continue;
            }
            let (mut s, mut f, mut d, mut pv) =
                (at.s0, at.f.clone(), at.d.clone(), published.to_vec());
            let (row, value, h) = match var {
                CarryVar::Spot => (&self.model.spot, &mut s, bump),
                CarryVar::Forward(j) => (&self.model.forwards[j], &mut f[j], bump),
                CarryVar::Discount(j) => {
                    let h = bump / f[j];
                    let h = if d[j] > h { -h } else { h };
                    (&self.model.discounts[j], &mut d[j], h)
                }
                CarryVar::Payment(j) => (&self.model.payments[j], &mut pv[j], bump),
            };
            let Some((next, inverse)) = perturb(*value, h) else {
                continue;
            };
            *value = next;
            if let CarryVar::Forward(j) = var {
                if chain.spec.is_futures() {
                    for &k in at.calendar.group_of(j).expiries() {
                        f[k] = next;
                    }
                }
            }
            let carry = trial_published(at, chain, s, f, d, pv)?;
            shifted = shifted.with_carry(carry);
            visit(row.clone() * inverse, &shifted);
        }
        // Each shift rebuilds the entire delivery clock from the original
        // curves, including the median used to bound spot variance rates.
        for group in at.calendar.groups() {
            let mut shifted = trial.clone();
            for &j in group.expiries() {
                let atm = trial.curve(j).call(1.);
                let h = bump / at.a[j];
                let h = if atm + h >= 1. { -h } else { h };
                if let Some((next, inverse)) = perturb(atm, h).filter(|&(x, _)| x < 1.) {
                    shifted = shifted.shift_clock(j, next);
                    visit(bases[j].call(1.) * inverse, &shifted);
                }
            }
        }
        Ok(())
    }

    pub(super) fn extrapolate(
        &self,
        trial: &Candidate,
        alpha: f64,
        make: &impl Fn(Vec<ExpirySpline>, Carry) -> Candidate,
    ) -> Result<Option<Extrapolated>> {
        let chain = self.probe.chain;
        let step_vec = |a: &[f64], b: &[f64]| -> Vec<f64> {
            debug_assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .map(|(&u, &v)| u + alpha * (v - u))
                .collect()
        };
        let curves = (0..chain.expiries.len())
            .map(|j| {
                let base = self.current.curve(j);
                let other = trial.curve(j);
                debug_assert_eq!(base.breaks(), other.breaks());
                let controls = step_vec(base.controls(), other.controls());
                let put = base.put + alpha * (other.put - base.put);
                let (power, rate) = base.tails();
                CallSpline::from_controls(base.breaks(), controls, put, power, rate)
            })
            .collect::<Vec<_>>();
        if curves
            .iter()
            .any(|c| !SplineMeasurement::valid_controls(c, self.probe.cfg.solver_tol))
        {
            return Ok(None);
        }
        for &pair in self.probe.carry.calendar.pairs() {
            let (i, j) = (pair.earlier, pair.later);
            if violations(&curves[i], &curves[j], GAP).is_none_or(|cuts| !cuts.is_empty()) {
                return Ok(None);
            }
        }
        let at = self.current.carry();
        let before = DecodedCarry::from_curve(at);
        let after = DecodedCarry::from_curve(trial.carry());
        let raw = DecodedCarry {
            spot: before.spot + alpha * (after.spot - before.spot),
            forward: step_vec(&before.forward, &after.forward),
            discount: step_vec(&before.discount, &after.discount),
            payments: step_vec(&before.payments, &after.payments),
        };
        let times = self.spot.map(|_| at.times.as_slice());
        let Ok(bounded) = raw.bounded(Some(at), times, !self.cfg.allow_negative_rates, self.bounds)
        else {
            return Ok(None);
        };
        let mut x_ext = self
            .model
            .reg_solution
            .iter()
            .map(|&v| v * alpha)
            .collect::<Vec<_>>();
        for (u, excess) in &self.model.wing_slacks {
            if *u < x_ext.len() {
                x_ext[*u] = excess.eval(&x_ext).max(0.);
            }
        }
        let reg_change = self.model.eval_regularizer(&x_ext, &before, &bounded);
        let Ok(carry) = self.trial(bounded) else {
            return Ok(None);
        };
        let next_basis = self.basis + alpha * (self.model.next_basis - self.basis);
        let candidate = make(spline_solution(curves, &self.probe.observations), carry);
        let mut cache = if !self.probe.checks_fixed_strikes(&candidate) {
            TerminalPrices::default()
        } else {
            let check = self.probe.check_calendar(&candidate, self)?;
            if !check.violations.is_empty() {
                return Ok(None);
            }
            check.cache
        };
        let (change, residual) =
            self.verify_with(&candidate, reg_change, next_basis, &mut cache)?;
        Ok(Some(Extrapolated {
            surface: candidate,
            basis: next_basis,
            change,
            residual,
            cache,
        }))
    }

    pub(super) fn verify(
        &self,
        trial: &Candidate,
        cache: &mut TerminalPrices,
    ) -> Result<(f64, f64)> {
        self.verify_with(trial, self.model.change, self.model.next_basis, cache)
    }

    fn clamped_curve_rate(&self, curve: &PreparedRateCurve, j: usize) -> f64 {
        let chain = self.probe.chain;
        let t = self.current.carry().times[j];
        let rate_bounds = self
            .cfg
            .rate_bounds(chain.spec, chain.expiries[j].public_forward.is_some());
        shifted_curve_rate(curve, t, rate_bounds, self.fixed_curve_shift.unwrap_or(0.0))
    }

    fn funding_prior(&self) -> Option<&FundingPrior> {
        self.funding_prior.or(self.model.funding_prior.as_ref())
    }

    fn funding_information(&self, j: usize, rows: &[LinearQuote<'_>], tick: f64) -> (f64, f64) {
        let chain = self.probe.chain;
        let at = self.current.carry();
        let public_forward_std = if self.spot.is_none() {
            match at.sources[j] {
                JointFit {
                    public_forward_weight: Some(w),
                    ..
                } if w > 0.0 => chain.expiries[j].public_forward.map(|price| {
                    let sigma = tick.max(0.0005 * price);
                    sigma / (w / 10000.0).sqrt()
                }),
                _ => None,
            }
        } else {
            None
        };
        // Compare quote information to the prior in its own units.
        // The pilot penalty acts directly on D with Hessian 2w.
        let scale = if chain.rate_curve.is_some() {
            at.times[j] * RATE_DEADBAND * at.d[j]
        } else {
            (2. * PILOT_DISCOUNT_WEIGHT).sqrt().recip()
        };
        let (local, common) = expiry_discount_information(rows, public_forward_std);
        (local * scale * scale, common * scale * scale)
    }

    fn compute_funding_prior(&self, linear: &[Vec<LinearQuote<'_>>]) -> FundingPrior {
        let chain = self.probe.chain;
        let at = self.current.carry();
        let tick = self.effective_min_tick();
        let (local_info, common_info): (Vec<_>, Vec<_>) = linear
            .iter()
            .enumerate()
            .map(|(j, rows)| self.funding_information(j, rows, tick))
            .unzip();
        // A shared futures delivery retains its parallel discount convention.
        // Spot has a separate forward and discount at each maturity.
        let attenuation = if self.spot.is_some() {
            &local_info
        } else {
            &common_info
        };
        // When discounts are linked the curve already supplies a shape.
        // Budget its level separately, retaining leverage where the basis
        // is below price resolution or parity cannot locate spot.
        let term = self
            .long_spot_anchor()
            .filter(|_| chain.rate_curve.is_some() && !self.cfg.allow_negative_rates);
        let rate_weights: Vec<f64> = attenuation
            .iter()
            .enumerate()
            .map(|(j, &raw_info)| {
                let prec = precision(chain, j);
                let level = if term.is_some() && prec > 0. {
                    let budget = RATE_DEADBAND / self.cfg.max_rate.hypot(RATE_DEADBAND);
                    let dt = at.times[j] - if j > 0 { at.times[j - 1] } else { 0. };
                    let resolution =
                        (self.expiry_min_tick(j).unwrap_or(tick) / self.probe.carry.s0).max(1e-4);
                    let share = match term {
                        Some(SpotAnchor::Anchored) => short_share(dt, resolution).powi(2),
                        Some(SpotAnchor::Unanchored) => budget / (budget + prec.sqrt()),
                        _ => 0.,
                    };
                    budget.max(share).powi(2)
                } else {
                    1.
                };
                let info = raw_info.min(10.0);
                level * RATE_PRIOR_BASE_WEIGHT / (1.0 + info + 0.5 * info * info)
            })
            .collect();
        let scales = at
            .times
            .iter()
            .zip(&at.f)
            .enumerate()
            .map(|(j, (&t, &f))| {
                (RATE_DEADBAND * t).max(self.expiry_min_tick(j).unwrap_or(tick) / f)
            })
            .collect();
        // Scale the basis ridge from well-identified free expiries only so a
        // wide uninformative expiry cannot freeze `basis` against tight voters.
        let well_identified_weight: f64 = (0..self.model.discounts.len())
            .filter(|&j| self.model.discounts[j].has_terms() && common_info[j] > 1.0)
            .map(|j| rate_weights[j])
            .sum();
        let ridge_scale = if well_identified_weight > 0.0 {
            well_identified_weight
        } else if self.basis != 0.0 || self.basis_active {
            (0..self.model.discounts.len())
                .filter(|&j| self.model.discounts[j].has_terms())
                .map(|j| rate_weights[j])
                .filter(|&w| w > 0.0)
                .reduce(f64::min)
                .unwrap_or(0.0)
        } else {
            0.0
        };
        let basis_ridge = BASIS_RIDGE * ridge_scale.min(1.0);
        FundingPrior {
            rate_weights,
            scales,
            basis_ridge,
        }
    }

    fn prepare(&mut self, qp: &mut Qp) -> Result<Vec<Vec<LinearQuote<'a>>>> {
        self.variables(qp)?;
        let linear = self.linearize()?;
        if self.probe.chain.rate_curve.is_none()
            && self.long_spot_anchor().is_some()
            && !self.cfg.allow_negative_rates
            && !self.spot.is_some_and(|s| s.plateau)
        {
            // Tight pairs clustered at one strike give little leverage on D.
            // Freeze the same Fisher attenuation as for an external curve.
            let anchored = self.long_spot_anchor() == Some(SpotAnchor::Anchored);
            if anchored && self.funding_prior.is_none() {
                self.model.funding_prior = Some(self.compute_funding_prior(&linear));
            }
            let at = self.current.carry();
            for (j, &d) in self.probe.carry.d.iter().enumerate() {
                if d < 1. {
                    let influence = self
                        .funding_prior()
                        .map_or(1., |p| p.rate_weights[j] / RATE_PRIOR_BASE_WEIGHT);
                    let delta = self.model.discounts[j].clone() + Row::constant(at.d[j] - d);
                    // The pilot estimates one flat rate. Bound its influence
                    // on a resolved term structure with a pseudo-Huber loss
                    // in the same standard-error units as the Fisher ratio.
                    let weight = if anchored {
                        let z = delta.constant_term() * (2. * PILOT_DISCOUNT_WEIGHT).sqrt();
                        influence / z.hypot(1.)
                    } else {
                        influence
                    };
                    qp.penalty(delta, PILOT_DISCOUNT_WEIGHT * weight);
                }
            }
        }
        Ok(linear)
    }

    fn add_funding(
        &mut self,
        qp: &mut Qp,
        linear: &[Vec<LinearQuote<'_>>],
        mut pending: Option<&mut Vec<PendingLoss>>,
    ) {
        self.model.next_basis = self.basis;
        let Some(rate_curve) = self.probe.chain.rate_curve.as_ref() else {
            return;
        };
        self.model.active_basis = false;
        self.model.basis_move = Row::default();
        let mut owned_prior = None;
        let prior = match self.funding_prior {
            Some(prior) => prior,
            None => owned_prior.insert(self.compute_funding_prior(linear)),
        };
        let at = self.current.carry();
        let activate_basis = if self.basis_active || self.basis != 0.0 {
            true
        } else if self.spot.is_some() && self.funding_prior.is_none() {
            // A spot pilot infers discounts before jointly fitting exercise.
            // Let only repriced expiries vote for a persistent basis.
            false
        } else {
            let tick = self.effective_min_tick();
            let mut votes = [0usize; 2];
            let mut voting_info = [0.0_f64; 2];
            for (j, &t) in at.times.iter().enumerate() {
                if !self.model.discounts[j].has_terms() {
                    continue;
                }
                let z = self.clamped_curve_rate(rate_curve, j);
                let gap = -at.d[j].ln() / t - z;
                // A spot expiry votes from its own discount evidence.
                // A parallel shift also moves earlier exercise dates
                // and would count their evidence at later maturities.
                let (local, common) = self.funding_information(j, &linear[j], tick);
                let info = if self.spot.is_some() { local } else { common };
                if gap.abs() > RATE_DEADBAND && info > 1.0 {
                    let side = usize::from(gap > 0.0);
                    votes[side] += 1;
                    voting_info[side] += info;
                }
            }
            let unanimous = votes[0].min(votes[1]) == 0;
            let maj_side = usize::from(votes[1] > votes[0]);
            let enough_votes = votes[maj_side] >= 3
                || (at.times.len() >= 4 && votes[maj_side] >= 2 && voting_info[maj_side] >= 4.0);
            unanimous && enough_votes
        };
        if prior.basis_ridge > 0.0 && activate_basis {
            let basis_move = qp.var() * RATE_DEADBAND;
            self.model.active_basis = true;
            self.model
                .carry_metric(&basis_move, 1.0 / RATE_DEADBAND, 0.01);
            qp.le(Row::constant(-BASIS_LIMIT - self.basis), basis_move.clone());
            qp.le(basis_move.clone(), Row::constant(BASIS_LIMIT - self.basis));
            qp.penalty(
                (basis_move.clone() + Row::constant(self.basis)) * (1.0 / RATE_DEADBAND),
                prior.basis_ridge,
            );
            self.model.basis_move = basis_move;
        }
        for (j, &t) in at.times.iter().enumerate() {
            if !self.model.discounts[j].has_terms() {
                continue;
            }
            let z = self.clamped_curve_rate(rate_curve, j);
            let scale = prior.scales[j];
            let r0 = (-at.d[j].ln() - (z + self.basis) * t) / scale;
            let weight = prior.rate_weights[j];
            if weight <= 0.0 {
                continue;
            }
            let r = (Row::constant(-at.d[j].ln() - (z + self.basis) * t)
                - self.model.discounts[j].clone() * (1.0 / at.d[j])
                - self.model.basis_move.clone() * t)
                * (1.0 / scale);
            for sign in [-1.0, 1.0] {
                let hinge_row = r.clone() * sign - Row::constant(1.0);
                let edge_err = sign * r0 - 1.0;
                if let Some(pending) = pending.as_deref_mut() {
                    if edge_err <= -self.loss_guard() {
                        pending.push(PendingLoss::Inactive {
                            row: hinge_row,
                            weight,
                        });
                        continue;
                    }
                }
                qp.hinge(hinge_row, weight);
            }
        }
        if let Some(prior) = owned_prior {
            self.model.funding_prior = Some(prior);
        }
    }

    fn predicted_rate_change(&self, x: &[f64]) -> f64 {
        let at = self.current.carry();
        self.rate_change_with(self.model.next_basis, |j| {
            at.d[j].ln() + self.model.discounts[j].eval(x) / at.d[j]
        })
    }

    fn rate_change_with(&self, next_basis: f64, next_log_d: impl Fn(usize) -> f64) -> f64 {
        let Some(rate_curve) = self.probe.chain.rate_curve.as_ref() else {
            return 0.0;
        };
        let Some(prior) = self.funding_prior() else {
            return 0.0;
        };
        let at = self.current.carry();
        let mut change = if self.model.active_basis {
            prior.basis_ridge * (next_basis.powi(2) - self.basis.powi(2)) / RATE_DEADBAND.powi(2)
        } else {
            0.0
        };
        for (j, &t) in at.times.iter().enumerate() {
            if !self.model.discounts[j].has_terms() {
                continue;
            }
            let weight = prior.rate_weights[j];
            if weight <= 0.0 {
                continue;
            }
            let z = self.clamped_curve_rate(rate_curve, j);
            let scale = prior.scales[j];
            let loss =
                |log_d: f64, b: f64| huber((((log_d + (z + b) * t) / scale).abs() - 1.).max(0.));
            change += weight * (loss(next_log_d(j), next_basis) - loss(at.d[j].ln(), self.basis));
        }
        change
    }

    fn dividend_prior(&self) -> Option<&DividendPrior> {
        self.dividend_prior.or(self.model.dividend_prior.as_ref())
    }

    fn compute_dividend_prior(&self, linear: &[Vec<LinearQuote<'_>>]) -> DividendPrior {
        let chain = self.probe.chain;
        let at = self.current.carry();
        let min_tick = self.effective_min_tick();
        let mut windows = Vec::new();
        for (j, expiry) in chain.expiries.iter().enumerate() {
            if !self.model.payments.get(j).is_some_and(Row::has_terms) {
                continue;
            }
            let Some(decl) = expiry.declared_dividend else {
                continue;
            };
            let Some(cash_amount) = decl.amount else {
                continue;
            };
            let left_d = j.checked_sub(1).map_or(1.0, |i| at.d[i]);
            let d_ex = log_discount_between(left_d, at.d[j], decl.weight).exp();
            let pv_cap = carry_caps(at.times[j]).1 * at.s0;
            let raw_pv = cash_amount * d_ex;
            let target_pv = if raw_pv.is_finite() {
                raw_pv.min(pv_cap)
            } else {
                pv_cap
            };
            let local_tick = self.expiry_min_tick(j).unwrap_or(min_tick);
            let mut near_noises: Vec<f64> = linear[j]
                .iter()
                .filter(|q| q.weight > 0.0 && (q.row.strike - at.f[j]).abs() <= 0.15 * at.f[j])
                .map(|q| q.noise)
                .collect();
            if near_noises.is_empty() {
                near_noises = linear[j]
                    .iter()
                    .filter(|q| q.weight > 0.0)
                    .map(|q| q.noise)
                    .collect();
            }
            let local_noise = if near_noises.is_empty() {
                local_tick
            } else {
                median(&mut near_noises)
            };
            // Max Huber slope `weight / scale <= 0.5 / (0.5 * local_noise) = 1 / local_noise`
            // is strictly bounded by one single quote's spread violation slope.
            let scale = (2.0 * local_tick)
                .max(0.0005 * at.s0)
                .max(0.02 * target_pv)
                .max(0.5 * local_noise);
            let mut info: f64 = linear[j]
                .iter()
                .filter(|q| q.weight > 0.0 && q.dpay != 0.0)
                .map(|q| q.weight * (q.dpay * (scale / q.noise)).powi(2))
                .sum();
            if j > 0 {
                let prev = expiry_parity_info(&linear[j - 1], at.f[j - 1], scale);
                let curr = expiry_parity_info(&linear[j], at.f[j], scale);
                if prev > 0.0 && curr > 0.0 {
                    info += 1.0 / (1.0 / prev + 1.0 / curr);
                }
            } else {
                let front = expiry_parity_info(&linear[0], at.f[0], scale);
                if front > 0.0 {
                    info += 0.5 * front;
                }
            }
            let info = info.min(100.0);
            let weight = DIVIDEND_PRIOR_BASE_WEIGHT / (1.0 + info + 0.5 * info * info);
            windows.push(DividendWindowPrior {
                expiry: j,
                target_pv,
                scale,
                weight,
            });
        }
        DividendPrior { windows }
    }

    fn add_dividend_prior(
        &mut self,
        qp: &mut Qp,
        linear: &[Vec<LinearQuote<'_>>],
        mut pending: Option<&mut Vec<PendingLoss>>,
    ) {
        if self.spot.is_none()
            || !self
                .probe
                .chain
                .expiries
                .iter()
                .any(|e| e.declared_dividend.and_then(|d| d.amount).is_some())
        {
            return;
        }
        let mut owned_prior = None;
        let prior = match self.dividend_prior {
            Some(prior) => prior,
            None => owned_prior.insert(self.compute_dividend_prior(linear)),
        };
        if let Some(old_pv) = self.current.carry().raw_dividend_pv_steps() {
            for w in &prior.windows {
                if w.weight <= 0.0 || !self.model.payments[w.expiry].has_terms() {
                    continue;
                }
                let r0 = (old_pv[w.expiry] - w.target_pv) / w.scale;
                let row =
                    self.model.payments[w.expiry].clone() * (1.0 / w.scale) + Row::constant(r0);
                qp.penalty(row.clone(), w.weight / 2.0);
                if let Some(pending) = pending.as_deref_mut() {
                    let loss = PendingLoss::Quadratic {
                        row,
                        weight: w.weight,
                    };
                    if r0.abs() > 1.0 - self.loss_guard() {
                        loss.expand(qp);
                    } else {
                        pending.push(loss);
                    }
                } else {
                    qp.expand(&row, w.weight);
                }
            }
        }
        if let Some(prior) = owned_prior {
            self.model.dividend_prior = Some(prior);
        }
    }

    fn predicted_dividend_change(&self, x: &[f64]) -> f64 {
        self.dividend_change_with(|j, h0| h0 + self.model.payments[j].eval(x))
    }

    fn exact_dividend_change(&self, trial: &Carry) -> f64 {
        let Some(new_pv) = trial.raw_dividend_pv_steps() else {
            return 0.0;
        };
        self.dividend_change_with(|j, _| new_pv[j])
    }

    fn dividend_change_with(&self, next_pv: impl Fn(usize, f64) -> f64) -> f64 {
        let Some(prior) = self.dividend_prior() else {
            return 0.0;
        };
        let Some(old_pv) = self.current.carry().raw_dividend_pv_steps() else {
            return 0.0;
        };
        prior
            .windows
            .iter()
            .filter(|w| {
                self.model
                    .payments
                    .get(w.expiry)
                    .is_some_and(Row::has_terms)
            })
            .map(|w| {
                let h0 = old_pv[w.expiry];
                let h1 = next_pv(w.expiry, h0);
                w.weight
                    * (huber((h1 - w.target_pv) / w.scale) - huber((h0 - w.target_pv) / w.scale))
            })
            .sum()
    }

    fn price_tangents(&self, market: &TreeMarket<'_>, j: usize) -> Result<Vec<QuoteTangent>> {
        let chain = self.probe.chain;
        let at = self.current.carry();
        let (f, t) = (at.f[j], at.times[j]);
        let tangent = market.tangent_for_expiry(j, self.current.min_tree_steps);
        let curve = self.current.curve(j);
        let pricer = ContractPricer::try_new(self.current.pricing(), j)?;
        let mut rows = chain.expiries[j]
            .rows
            .clone()
            .filter(|&i| self.selected[i])
            .collect::<Vec<_>>();
        rows.sort_unstable_by_key(|&i| quote_key(&chain.rows[i]));
        let mut out = Vec::with_capacity(rows.len());
        for group in rows.chunk_by(|&a, &b| chain.rows[a].strike == chain.rows[b].strike) {
            let k = chain.rows[group[0]].strike;
            let x = k / f;
            let (sigma, inverted) = exercise_iv_status(self.current.data.as_ref(), j, k);
            let width = sigma * t.sqrt();
            let vega = normalized_vega(x, width, t) * at.a[j];
            let call = curve.call(x);
            let call_delta = call - x * curve.slope(x);
            // The put adjustment cancels in the difference between the two deltas.
            let delta_gap = (inverted && vega > 1e-10 * f).then(|| {
                let black = black_forward_delta(OptionKind::Call.pricing(), x, width);
                at.d[j] * (call_delta - black)
            });
            for &i in group {
                let r = &chain.rows[i];
                let eu = pricer.european_price(r.kind, k)?;
                let price = tangent.price(r.kind, k, sigma, eu)?;
                let g = price.gradient;
                // When immediate exercise sets the price, only the floor moves.
                let (slope, df, dd) = if price.floor_active {
                    (0., g.forward, g.discount)
                } else {
                    let put = if r.kind == OptionKind::Put { 1. } else { 0. };
                    let delta = at.d[j] * (call_delta - put);
                    let (ratio, correction) = delta_gap.map_or((0., 0.), |gap| {
                        let ratio = g.volatility / vega;
                        (ratio, ratio * gap)
                    });
                    let df = delta + g.forward + correction;
                    ((1. + ratio).clamp(0., 2.), df, eu / at.d[j] + g.discount)
                };
                // Spot verifies listed rights independently. Futures only verify selected rows.
                let opposite = if r
                    .opposite
                    .is_none_or(|i| self.spot.is_none() && !self.selected[i])
                {
                    let kind = other_right(r.kind);
                    let eu = pricer.european_price(kind, k)?;
                    Some((kind, tangent.early_exercise_premium(kind, k, sigma, eu)?))
                } else {
                    None
                };
                out.push(QuoteTangent {
                    index: i,
                    x,
                    call,
                    vega,
                    eu,
                    value: price.price,
                    slope,
                    df,
                    dd,
                    dspot: g.spot,
                    dpay: g.payment_pv,
                    earlier_forwards: price.earlier_forwards,
                    earlier_discounts: price.earlier_discounts,
                    earlier_payments: price.earlier_payments,
                    opposite,
                });
            }
        }
        Ok(out)
    }

    fn linearize(&self) -> Result<Vec<Vec<LinearQuote<'a>>>> {
        let chain = self.probe.chain;
        let at = self.current.carry();
        let market = LazyLock::new(|| TreeMarket::new(at, self.current.pricing()));
        let plateau = self.spot.is_some_and(|s| s.plateau);
        let unresolved = self.dynamic_weights.map_or(0., |_| {
            if self
                .probe
                .carry
                .dividend_pv_steps()
                .is_some_and(|v| v.iter().any(|&x| x > 0.))
            {
                2.
            } else {
                (2. - 2. * (0..at.f.len()).map(|i| precision(chain, i)).sum::<f64>()).clamp(0., 1.)
            }
        });
        map_expiries(chain, |j| {
            let fresh = OnceLock::new();
            let cache = self.tangents.map_or(&fresh, |t| &t.0[j]);
            let rows = match cache.get() {
                Some(rows) => rows,
                None => {
                    let rows = self.price_tangents(&market, j)?;
                    cache.get_or_init(|| rows)
                }
            };
            let (f, t) = (at.f[j], at.times[j]);
            let group = at.calendar.group_of(j).expiries();
            let earlier = &group[..group.partition_point(|&i| i < j)];
            let transfer_wide = self.long_spot_anchor() == Some(SpotAnchor::Unanchored)
                && self.current.data.quote_selection[j] == ResolvedQuoteSelection::All;
            let mut out = Vec::with_capacity(rows.len());
            let mut priced = Vec::with_capacity(rows.len());
            for q in rows {
                let i = q.index;
                let r = &chain.rows[i];
                let (target, half, sign) = match (r.raw_spread(), r.bid, r.ask) {
                    (Some(s), _, _) => (s.midpoint().0, s.width() / 2., 1.),
                    (None, Some(b), _) => (b.0, 0., -1.),
                    (None, None, Some(a)) => (a.0, 0., 1.),
                    (None, None, None) => continue,
                };
                let floor = self.probe.cfg.noise_floor_vp * 0.01 * q.vega;
                let noise = r.tick.hypot(half).hypot(floor);
                let center = if self.spot.is_some() && at.f.len() > 5 {
                    confidence(
                        r,
                        !plateau
                            || r.opposite
                                .is_some_and(|o| chain.rows[o].raw_spread().is_some()),
                    )
                } else {
                    1.
                };
                let mut carry_move = Row::default();
                carry_move.add_scaled(&self.model.forwards[j], q.df);
                carry_move.add_scaled(&self.model.discounts[j], q.dd);
                // For spot a common rate shift holds every prepaid forward
                // fixed: dF/d(log D) = -F. Futures share a fixed forward.
                let mut common_dd = if self.spot.is_some() {
                    q.dd - f / at.d[j] * q.df
                } else {
                    q.dd
                };
                for (i, slope) in earlier_slopes(earlier, &q.earlier_forwards) {
                    carry_move.add_scaled(&self.model.forwards[i], slope);
                    common_dd -= slope * (at.f[i] * at.times[i]) / (at.d[j] * t);
                }
                for (i, slope) in earlier_slopes(earlier, &q.earlier_discounts) {
                    carry_move.add_scaled(&self.model.discounts[i], slope);
                    common_dd += slope * (at.d[i] * at.times[i]) / (at.d[j] * t);
                }
                carry_move.add_scaled(&self.model.spot, q.dspot);
                if let Some(payment) = self.model.payments.get(j) {
                    carry_move.add_scaled(payment, q.dpay);
                    for (i, slope) in earlier_slopes(earlier, &q.earlier_payments) {
                        carry_move.add_scaled(&self.model.payments[i], slope);
                    }
                }
                priced.push((i, q.value, noise));
                out.push(LinearQuote {
                    row: r,
                    weight: 1.,
                    x: q.x,
                    call: q.call,
                    eu: q.eu,
                    value: q.value,
                    slope: q.slope,
                    df: q.df,
                    local_dd: q.dd,
                    common_dd,
                    carry_move,
                    dpay: q.dpay,
                    target,
                    sign,
                    noise,
                    center,
                    inset: 0.,
                    opposite: q.opposite,
                });
            }
            if let Some(dyn_w) = self.dynamic_weights.filter(|_| transfer_wide) {
                let weights = dynamic_expiry_weights(
                    chain,
                    j,
                    self.current,
                    dyn_w.plateau_expiries.get(j).copied().unwrap_or(false),
                    &dyn_w.contrast[j],
                    &priced,
                    (self.probe.carry, unresolved),
                );
                for (q, (weight, center_scale, inset)) in out.iter_mut().zip(weights) {
                    q.weight = weight;
                    q.center *= center_scale;
                    q.inset = inset;
                }
            } else {
                for (q, &(i, _, _)) in out.iter_mut().zip(&priced) {
                    q.weight = self.reliability[i];
                }
            }
            Ok(out)
        })
    }

    fn trial(&self, carry: DecodedCarry) -> Result<Carry> {
        let at = self.current.carry();
        let chain = self.probe.chain;
        if let Some(Debias(support)) = self.spot.map(|s| s.mode) {
            // Keep the tree on the fixed support even if the QP lands a few
            // ulps below the floor. Reject larger violations, including extrapolations.
            let lower = (MIN_PUBLISHED_DIVIDEND_RATIO - DIVIDEND_FLOOR_TOL) * carry.spot;
            for (event, &pv) in support.iter().zip(&carry.payments) {
                let valid = if event.is_some() {
                    pv >= lower
                } else {
                    pv == 0.
                };
                if !valid {
                    bail!(UnfoldError::solver_failure(
                        "dividend outside debias support"
                    ));
                }
            }
        } else if self.long_spot_anchor().is_none() || !supported_term(chain, self.probe.carry) {
            return carry.trial(at, chain);
        }
        // Selection optimizes continuous payments. On supported long terms
        // defer the publication threshold to polish so the trial tree stays
        // continuous as a payment crosses the floor.
        trial_published(
            at,
            chain,
            carry.spot,
            carry.forward,
            carry.discount,
            carry.payments,
        )
    }

    fn verify_with(
        &self,
        trial: &Candidate,
        reg_change: f64,
        next_basis: f64,
        cache: &mut TerminalPrices,
    ) -> Result<(f64, f64)> {
        let old = self.current.carry();
        let new = trial.carry();
        let chain = self.probe.chain;
        let batches = map_expiries(chain, |j| {
            let quotes = &self.model.quotes[j];
            let pricer = ContractPricer::try_new(trial.pricing(), j)?;
            let mut local_cache = TerminalPrices::default();
            let mut reprice = |kind, k| -> Result<(f64, f64)> {
                let price = pricer.audit_price(kind, k, Some(&mut local_cache))?.0;
                Ok((price, price - pricer.european_price(kind, k)?))
            };
            let mut local_change = 0.;
            let mut local_res = 0_f64;
            let mut carry_move = (new.f[j] - old.f[j]).abs();
            if self.spot.is_some() {
                let (Some(before), Some(after)) = (&old.dividends, &new.dividends) else {
                    bail!(UnfoldError::invalid_input("missing spot dividend schedule"));
                };
                carry_move = carry_move.max((new.s0 - old.s0).abs());
                for delta in dividend_changes(before, after, j) {
                    carry_move = carry_move.max(delta.abs());
                }
                // Selection limits the fitting loss, but every listed contract must converge.
                let mut previous = None;
                let mut repriced = vec![0.; quotes.len()];
                for i in chain.expiries[j].rows.clone() {
                    let r = &chain.rows[i];
                    let k = r.strike;
                    let tick = r
                        .opposite
                        .map_or(r.tick, |o| r.tick.min(chain.rows[o].tick));
                    let (price, premium) = reprice(r.kind, k)?;
                    let selected = quotes.binary_search_by_key(&quote_key(r), |m| quote_key(m.row));
                    let (value, eep, opposite) = if let Ok(index) = selected {
                        let m = &quotes[index];
                        repriced[index] = price;
                        (m.value, m.premium, m.opposite)
                    } else {
                        let prev = match previous {
                            Some(ref prev) => prev,
                            None => {
                                previous.insert(ContractPricer::try_new(self.current.pricing(), j)?)
                            }
                        };
                        let value = prev.price(r.kind, k)?;
                        let opposite = if r.opposite.is_none() {
                            let other = other_right(r.kind);
                            Some((other, prev.early_exercise_premium(other, k)?))
                        } else {
                            None
                        };
                        (value, value - prev.european_price(r.kind, k)?, opposite)
                    };
                    let parity = (new.a[j] - k * new.d[j]) - (old.a[j] - k * old.d[j]);
                    let mut movement = carry_move
                        .max(parity.abs())
                        .max((price - value).abs())
                        .max((premium - eep).abs());
                    if let Some((kind, before)) = opposite {
                        let (_, after) = reprice(kind, k)?;
                        movement = movement.max((after - before).abs());
                    }
                    local_res = local_res.max(movement / tick);
                }
                // The loss sets the acceleration factor. Sum in strike/right
                // order so permuting the book cannot change the next step.
                for (m, &price) in quotes.iter().zip(&repriced) {
                    local_change += m.change(price);
                }
                for p in &self.model.pairs[j] {
                    local_change += p.change(repriced[p.call] - repriced[p.put]);
                }
                return Ok((local_change, local_res, local_cache));
            }
            let mut repriced = vec![0.; quotes.len()];
            let mut offset = 0;
            for group in quotes.chunk_by(|a, b| a.row.strike == b.row.strike) {
                let k = group[0].row.strike;
                let tick = group
                    .iter()
                    .map(|m| m.row.tick)
                    .fold(f64::INFINITY, f64::min);
                let parity = (new.a[j] - k * new.d[j]) - (old.a[j] - k * old.d[j]);
                let mut movement = carry_move.max(parity.abs());
                for (l, m) in group.iter().enumerate() {
                    let (price, premium) = reprice(m.row.kind, k)?;
                    repriced[offset + l] = price;
                    local_change += m.change(price);
                    local_res = local_res.max((price - m.value).abs() / m.row.tick);
                    movement = movement.max((premium - m.premium).abs());
                    if let Some((kind, before)) = m.opposite {
                        let (_, after) = reprice(kind, k)?;
                        movement = movement.max((after - before).abs());
                    }
                }
                offset += group.len();
                local_res = local_res.max(movement / tick);
            }
            for p in &self.model.pairs[j] {
                local_change += p.change(repriced[p.call] - repriced[p.put]);
            }
            Ok((local_change, local_res, local_cache))
        })?;
        let mut change = reg_change
            + self.rate_change_with(next_basis, |j| new.d[j].ln())
            + self.exact_dividend_change(new);
        let mut res = 0_f64;
        for (dc, dr, local_cache) in batches {
            change += dc;
            res = res.max(dr);
            cache.merge(local_cache);
        }
        Ok((change, res))
    }

    fn long_spot_anchor(&self) -> Option<SpotAnchor> {
        self.spot
            .filter(|_| self.probe.chain.expiries.len() > 5)
            .map(|s| s.anchor)
    }

    fn expiry_min_tick(&self, j: usize) -> Option<f64> {
        let chain = self.probe.chain;
        reliable_min_tick(
            chain,
            self.selected,
            self.reliability,
            chain.expiries[j].rows.clone(),
        )
    }

    fn effective_min_tick(&self) -> f64 {
        effective_min_tick(self.probe.chain, self.selected, self.reliability)
    }

    fn validated_spot(&self) -> Result<Option<(DividendMode<'a>, &'a [f64])>> {
        let Some(SpotMode { mode, .. }) = self.spot else {
            return Ok(None);
        };
        let at = self.current.carry();
        let base = self.probe.carry;
        let n = at.f.len();
        let Some(pv) = at.raw_dividend_pv_steps() else {
            bail!(UnfoldError::invalid_input("missing spot dividend schedule"));
        };
        let valid = match mode {
            Select {
                allowed, smoothed, ..
            } => {
                allowed.len() == n
                    && smoothed.len() == n
                    && base.raw_dividend_pv_steps().is_some_and(|v| v.len() == n)
            }
            Debias(support) => {
                support.len() == n && support.iter().flatten().all(|p| p.is_finite() && *p >= 0.)
            }
        };
        if !valid || pv.len() != n || self.bounds.len() != n {
            bail!(UnfoldError::invalid_input(
                "invalid spot step bounds or dividend support"
            ));
        }
        Ok(Some((mode, pv)))
    }

    fn carry_regime(&self, spot: Option<DividendMode<'_>>, tick: f64) -> CarryRegime {
        let monotone = !self.cfg.allow_negative_rates;
        let chain = self.probe.chain;
        let at = self.current.carry();
        let base = self.probe.carry;
        let anchor = self.spot.map(|s| s.anchor);
        let pilot = base.dividend_pv_steps().unwrap_or_default();
        let cash = pilot.iter().any(|&v| v > 0.);
        let has_rate_curve = chain.rate_curve.is_some();
        let term = self.long_spot_anchor();
        // With a funding reference the shape is observable even when
        // wide pairs alone cannot resolve a discount trend.
        let trend = if cash || (monotone && term.is_some() && has_rate_curve) {
            1.
        } else {
            1. - pilot_support(tick, base)
                * (2. - 2. * (0..at.f.len()).map(|j| precision(chain, j)).sum::<f64>())
                    .clamp(0., 1.)
        };
        let unanchored = term == Some(SpotAnchor::Unanchored);
        // Spot identifies the level at time zero. Smooth funding and continuous
        // carry across expiries even when spot is known or payments are disabled.
        let regularize_term = monotone && term.is_some() && trend > 0.;
        let plateau = self.spot.is_some_and(|s| s.plateau);
        // With no term reference, short books only identify local slopes
        // around a fixed payment with an observed spot and free discounts.
        let joint = !regularize_term
            && matches!(spot, Some(Debias(_)))
            && !plateau
            && anchor == Some(SpotAnchor::Anchored)
            && !has_rate_curve
            && monotone
            && self.bounds.iter().any(|b| !b.is_fixed());
        let slope = if regularize_term {
            SlopeRegime::LogTerm
        } else if joint {
            SlopeRegime::LogJoint
        } else {
            SlopeRegime::Linear
        };
        CarryRegime {
            anchor,
            unanchored,
            trend,
            slope,
            cash,
        }
    }

    fn forward_var(&mut self, qp: &mut Qp, j: usize, tick: f64, weight: f64) -> Row {
        let at = self.current.carry();
        let base = self.probe.carry;
        let df = self.model.free(qp, CarryVar::Forward(j), tick);
        let delta = df.clone() + Row::constant(at.f[j] - base.f[j]);
        qp.penalty(delta.clone() * (1. / tick), weight);
        qp.le_in_ticks(Row::constant(-0.1 * base.f[j]), delta.clone(), tick);
        qp.le_in_ticks(delta, Row::constant(0.1 * base.f[j]), tick);
        df
    }

    fn carry_evidence(&self, j: usize) -> (usize, Option<f64>) {
        match self.current.carry().sources[j] {
            JointFit {
                parity_pairs,
                public_forward_weight,
            } => (parity_pairs, public_forward_weight),
            _ => (0, None),
        }
    }

    fn expiry_forward(
        &mut self,
        qp: &mut Qp,
        input: ExpiryInput,
        spot: Option<DividendMode<'_>>,
        regime: &CarryRegime,
        shared: &Row,
    ) -> (Row, usize, bool) {
        let chain = self.probe.chain;
        let at = self.current.carry();
        let base = self.probe.carry;
        let ExpiryInput { j, tick, prec, .. } = input;
        let f = at.f[j];
        // Spot has one forward per expiry. Futures use the shared delivery forward.
        let Some(mode) = spot else {
            let (_, weight) = self.carry_evidence(j);
            if let Some((price, w)) = chain.expiries[j].public_forward.zip(weight) {
                let sigma = tick.max(0.0005 * price);
                let gap = shared.clone() + Row::constant(f - price);
                qp.penalty(gap * (1. / sigma), w / 10000.);
            }
            return (shared.clone(), 0, false);
        };
        let quoted = |i: usize| self.selected[i] && chain.rows[i].raw_spread().is_some();
        let pairs = chain.pairs[j]
            .iter()
            .filter(|p| quoted(p.call) && quoted(p.put))
            .count();
        let has_reference = chain.rate_curve.is_some() && regime.slope.regularizes_term();
        // Without parity the pilot forward is an extrapolation. When
        // funding is available, let the listed rights identify it.
        let anchored = if pairs == 0 {
            !has_reference
        } else {
            matches!(at.sources[j], SpotReference)
                || (regime.anchor == Some(SpotAnchor::Fixed) && chain.pairs[j].len() <= 3)
        };
        let active = match mode {
            Select { smoothed, .. } => smoothed[j],
            Debias(support) => support[j].is_some(),
        };
        let weight = if anchored {
            0.5
        } else if regime.unanchored && !regime.cash {
            (1. - regime.trend) * 0.01 / (1. + prec) + regime.trend * 1e-6
        } else if regime.unanchored && regime.cash {
            let fraction = tick / (tick + base.s0 * 1e-4);
            1e-6 + pilot_support(tick, base)
                * (0.02 * fraction.powi(2) / (1. + prec).powi(2) - 1e-6)
        } else {
            1e-6
        };
        (self.forward_var(qp, j, tick, weight), pairs, active)
    }

    fn expiry_discount(
        &mut self,
        qp: &mut Qp,
        input: ExpiryInput,
        active: bool,
        regime: &CarryRegime,
        state: &mut DiscountState,
    ) -> DiscountStep {
        let monotone = !self.cfg.allow_negative_rates;
        let chain = self.probe.chain;
        let at = self.current.carry();
        let ExpiryInput {
            j, t, tick, prec, ..
        } = input;
        let f = at.f[j];
        let plateau = self.spot.is_some_and(|s| s.plateau);
        let log_slopes = regime.slope.uses_log_slopes();
        let reference = chain
            .rate_curve
            .as_ref()
            .filter(|_| regime.slope.regularizes_term());

        // Keep slope weights fixed throughout a stage, even when a
        // selection step crosses the cash publication threshold.
        let bounds = self.bounds[j];
        let dd = if bounds.is_fixed() && bounds.lo() == at.d[j] {
            Row::default()
        } else if bounds.is_fixed() {
            Row::fixed_step(bounds.lo() - at.d[j])
        } else {
            let scale = tick / f;
            self.model.free(qp, CarryVar::Discount(j), scale)
        };
        let d = Row::constant(at.d[j]) + dd.clone();
        if d.has_terms() {
            qp.le(Row::constant(bounds.lo()), d.clone());
            qp.le(d.clone(), Row::constant(bounds.hi()));
        }
        if j > 0 && monotone && (d.has_terms() || state.prev.has_terms()) {
            qp.le(d.clone(), state.prev.clone());
        }
        // A constant log slope must stay constant even across intraday
        // expiries. Floor only the uncertainty horizon for linked slopes.
        let horizon = (t - state.time).max(1. / 365.);
        let dt = if log_slopes { t - state.time } else { horizon };
        // Project onto feasible discounts. A common basis cancels from
        // differences of adjacent log slopes.
        let target = reference.map_or(1., |curve| bounds.clamp(curve.discount(t)));
        let ref_d = target.min(state.prev_ref);
        let projected = target > state.prev_ref;
        let ref_slope = log_ratio(ref_d, state.prev_ref) / dt;
        let prev = mem::replace(&mut state.prev, d.clone());
        let slope = if log_slopes {
            log_linearize(d.clone(), at.d[j], 1.)
                - log_linearize(prev, if j == 0 { 1. } else { at.d[j - 1] }, 1.)
        } else {
            d.clone() - prev
        } * dt.recip();
        let event = monotone && !plateau && (active || state.last_event);
        let discount_change = state
            .last_slope
            .replace(slope.clone())
            .map(|old| slope - old);
        let ridge = if event { 2000. } else { 100. } * dt;
        if !log_slopes {
            if let Some(change) = &discount_change {
                qp.penalty(change.clone(), ridge);
            }
        }
        let reference_bend = if projected || state.prev_projected {
            0.
        } else {
            ref_slope - state.prev_ref_slope
        };
        self.add_discount_pilot_prior(qp, j, tick, prec, &d, regime);
        if chain.rate_curve.is_none() {
            let weight = if monotone { 1. / t.max(0.01) } else { 1. };
            qp.penalty(d.clone() - Row::constant(1.), weight);
        }
        state.last_event = active;
        state.prev_projected = projected;
        state.prev_ref_slope = ref_slope;
        state.prev_ref = ref_d;
        state.time = t;
        DiscountStep {
            dd,
            d,
            discount_change,
            reference_bend,
            dt,
            horizon,
            event,
            ridge,
        }
    }

    fn add_discount_pilot_prior(
        &self,
        qp: &mut Qp,
        j: usize,
        tick: f64,
        prec: f64,
        d: &Row,
        regime: &CarryRegime,
    ) {
        let chain = self.probe.chain;
        let base = self.probe.carry;
        let monotone = !self.cfg.allow_negative_rates;
        let plateau = self.spot.is_some_and(|s| s.plateau);
        if chain.rate_curve.is_some()
            || self.spot.is_none()
            || plateau
            || !monotone
            || base.d[j] >= 1.
        {
            return;
        }
        let n = self.current.carry().f.len();
        if n > 5 {
            if regime.unanchored && !regime.cash && regime.trend < 1. {
                qp.penalty(
                    (d.clone() - Row::constant(base.d[j])) * (base.f[j] / tick),
                    0.001 * (1. - regime.trend) / (1. + prec),
                );
            } else if regime.unanchored && regime.cash && pilot_support(tick, base) > 0. {
                qp.penalty(
                    (d.clone() - Row::constant(base.d[j])) * (base.f[j] / tick),
                    pilot_support(tick, base) * 0.001 / (1. + prec).powi(2),
                );
            }
        } else if n >= 4 {
            let has_tight_pair = chain.pairs[j].iter().any(|p| {
                let Some(c) = chain.rows[p.call].raw_spread() else {
                    return false;
                };
                let Some(put) = chain.rows[p.put].raw_spread() else {
                    return false;
                };
                c.width() + put.width() <= 0.01 * p.strike
            });
            if !has_tight_pair {
                qp.penalty(d.clone() - Row::constant(base.d[j]), 5000.);
            }
        }
    }

    fn build_carry_shape(
        &self,
        input: ExpiryInput,
        prev_dt: f64,
        d_step: &DiscountStep,
        discount_change: Row,
        yield_change: Row,
        regime: &CarryRegime,
    ) -> CarryShape {
        let ExpiryInput { j, tick, prec, .. } = input;
        let base = self.probe.carry;
        let has_rate_curve = self.probe.chain.rate_curve.is_some();
        let has_reference = has_rate_curve && regime.slope.regularizes_term();
        let price = (tick / base.s0).max(1e-4);
        let dt = d_step.dt;
        let distance = dt * prev_dt / (dt + prev_dt);
        let prev_horizon = prev_dt.max(1. / 365.);
        let area = d_step.horizon * prev_horizon;
        let span = area / (d_step.horizon + prev_horizon);
        // Keep the raw slope ridge per unit of elapsed time.
        // At nearly coincident maturities bound its precision
        // by one tick of middle-node interpolation error.
        let ridge_limit = (distance * base.s0 / tick).powi(2);
        let resolved = d_step.event && regime.slope.is_joint();
        let linked = resolved || regime.slope.regularizes_term() && (!has_rate_curve || prec > 0.);
        // With spot and a curve, a short, unresolved bend in
        // either log slope can mimic cash. Attenuate both by
        // parity precision symmetrically so neither curve
        // dumps bends onto the other on liquid books.
        let short_weight = if has_rate_curve && !regime.unanchored {
            4. * short_share(distance, price).powi(2) / (1. + prec)
        } else {
            0.
        };
        let rate_share = if has_rate_curve {
            1.
        } else if regime.unanchored {
            0.
        } else {
            prec.min(1.)
        };
        let scale = BendScale {
            distance,
            span,
            area,
            resolution: price,
            rate_share,
            linked,
            resolved,
        };
        // With anchored cash and no funding curve, the two
        // slopes share a single prepaid observation. Split
        // its price-only weight equally. Resolved parity
        // supplies independent discount information.
        let share = if has_reference {
            1.
        } else if regime.unanchored && !regime.cash {
            // With only forward drift to locate the trend,
            // compare tick precision with the structural
            // price resolution in the same variance units.
            (tick / base.s0 / price).powi(2)
        } else if regime.cash && !regime.unanchored {
            0.5 * (1. + rate_share)
        } else {
            1.
        };
        let shared = share * regime.trend / (1. + prec);
        // A short interval or precise parity supports the
        // supplied shape. In long gaps bound its influence,
        // leaving room for a repriced funding curve.
        let limit = if has_rate_curve {
            (prec / (1. + prec)).max(short_share(dt, price)).powi(2)
        } else {
            1.
        };
        let funding = scale.penalty(
            discount_change,
            d_step.reference_bend,
            self.cfg.max_rate,
            limit,
            shared + short_weight,
            d_step.ridge.min(ridge_limit),
        );
        let yield_strength = if has_rate_curve {
            1. + short_weight
        } else {
            shared
        };
        let yield_bend = scale.penalty(
            yield_change,
            0.,
            self.cfg.max_rate.max(base.q_cont[j].abs()),
            1.,
            yield_strength,
            (100. * dt).min(ridge_limit),
        );
        CarryShape {
            dt,
            prev_dt,
            funding,
            yield_bend,
        }
    }

    fn add_spot_expiry(
        &mut self,
        qp: &mut Qp,
        input: ExpiryInput,
        spot_step: (DividendMode<'_>, usize, f64),
        rows: (&Row, Row, DiscountStep),
        regime: &CarryRegime,
        state: &mut SpotCarryState,
    ) {
        let ExpiryInput {
            j, t, tick, unit, ..
        } = input;
        let (mode, pairs, pv_j) = spot_step;
        let (s, df, d_step) = rows;
        let monotone = !self.cfg.allow_negative_rates;
        let chain = self.probe.chain;
        let at = self.current.carry();
        let base = self.probe.carry;
        let f = at.f[j];
        let plateau = self.spot.is_some_and(|m| m.plateau);
        let has_rate_curve = chain.rate_curve.is_some();
        let has_reference = has_rate_curve && regime.slope.regularizes_term();
        let pilot = base.dividend_pv_steps().unwrap_or_default();

        let dh = self.payment(qp, mode, j, pv_j, tick, regime.slope.regularizes_term());
        state.total = state.total.clone() + (Row::constant(pv_j) + dh.clone());
        let (ac, hc) = carry_caps(t);
        qp.le_in_ticks(state.total.clone(), s.clone() * hc, tick);
        let a = Row::constant(at.a[j]) + df * at.d[j] + d_step.dd.clone() * f;
        if monotone {
            qp.le_in_ticks(a.clone(), s.clone() * ac, tick);
        }
        if !has_rate_curve
            && at.f.len() > 5
            && matches!(mode, Select { allowed, .. } if allowed[j])
            && pilot[j] > 0.
            && chain.expiries[j]
                .declared_dividend
                .and_then(|d| d.amount)
                .is_none()
            && !plateau
            && monotone
        {
            qp.le_in_ticks(
                a.clone() + state.total.clone() + Row::constant(tick * 0.01),
                state.prev_a.clone(),
                tick,
            );
        }
        let smooth = a + state.total.clone();
        // With a curve, let yield have the same free level in both
        // stages. Only the shape identifies a transient cash jump.
        let discrete = matches!(
            mode,
            Select {
                continuous: false,
                ..
            }
        );
        let anchor_variance = if regime.unanchored {
            1. + (tick * 10000. / base.s0).powi(2)
        } else {
            1.
        };
        let pin = 30000. / (1. + t.powi(4)) / anchor_variance;
        let weight = if plateau {
            (base.s0 / tick).powi(2) * t.max(0.05)
        } else if monotone && discrete && !has_reference {
            if pairs <= 2 { 1000. } else { pin }
        } else {
            1.
        };
        let gap = (smooth.clone() - s.clone()) * (1. / base.s0);
        qp.penalty(gap, weight / t.max(0.05));
        let prev_a = mem::replace(&mut state.prev_a, smooth.clone());
        let da = if regime.slope.uses_log_slopes() {
            let before = if j == 0 {
                at.s0
            } else {
                at.a[j - 1] + state.accepted_total
            };
            state.accepted_total += pv_j;
            // Remove the common price unit before subtracting the two logs.
            (log_linearize(smooth, at.a[j] + state.accepted_total, at.s0)
                - log_linearize(prev_a, before, at.s0))
                * d_step.dt.recip()
        } else {
            (smooth - prev_a) * (1. / (base.s0 * d_step.dt))
        };
        if let (Some(old), Some(change)) = (
            state.last_da.replace(da.clone()),
            d_step.discount_change.clone(),
        ) {
            let yield_change = da - old;
            if regime.slope.uses_log_slopes() {
                let shape = self.build_carry_shape(
                    input,
                    state.prev_dt,
                    &d_step,
                    change,
                    yield_change,
                    regime,
                );
                self.model.shapes.push(shape);
            } else {
                qp.penalty(yield_change, 100. * d_step.dt);
            }
        }
        state.prev_dt = d_step.dt;
        self.model.carry_metric(&dh, 1. / unit, 1.);
        self.model.payments.push(dh);
    }

    // Stabilize short published tenors until several pair spreads
    // resolve the discount across its configured interval.
    fn add_futures_discount_prior(&self, qp: &mut Qp, j: usize, t: f64, d: &Row) {
        let chain = self.probe.chain;
        let base = self.probe.carry;
        let monotone = !self.cfg.allow_negative_rates;
        if chain.rate_curve.is_some() || !monotone || chain.expiries[j].public_forward.is_none() {
            return;
        }
        let Ok(bounds) = self.cfg.discount_bounds(chain.spec, t, true) else {
            return;
        };
        let radius = 0.5 * bounds.width();
        if radius <= 0. {
            return;
        }
        let local_tick = self.expiry_min_tick(j).unwrap_or(f64::INFINITY);
        let information = chain.pairs[j]
            .iter()
            .filter(|p| self.selected[p.call] && self.selected[p.put])
            .filter_map(|p| {
                let c = chain.rows[p.call].raw_spread()?;
                let put = chain.rows[p.put].raw_spread()?;
                let spread = (c.width() + put.width()).max(local_tick);
                Some((2. * radius * (p.strike - base.f[j]).abs() / spread - 1.).clamp(0., 1.))
            })
            .sum::<f64>();
        qp.penalty(
            (d.clone() - Row::constant(bounds.midpoint())) * (1. / radius),
            0.01 / t.powi(3).max(0.005) / (1. + information.powi(2)),
        );
    }

    fn variables(&mut self, qp: &mut Qp) -> Result<()> {
        let chain = self.probe.chain;
        let at = self.current.carry();
        let base = self.probe.carry;
        let spot = self.validated_spot()?;
        let tick = self.effective_min_tick();
        if let Some(weight) = self.spot.and_then(|s| s.anchor.penalty()) {
            let ds = self.model.free(qp, CarryVar::Spot, tick);
            let delta = ds.clone() + Row::constant(at.s0 - base.s0);
            qp.penalty(delta * (1. / tick), weight);
            self.model.carry_metric(&ds, 1. / tick, 1.);
            self.model.spot = ds;
        }
        let s = Row::constant(at.s0) + self.model.spot.clone();
        // Futures share one forward across the delivery block.
        let shared = if spot.is_none() && (0..at.f.len()).any(|j| self.carry_evidence(j).0 != 0) {
            self.forward_var(qp, 0, tick, 1e-6)
        } else {
            Row::default()
        };
        let regime = self.carry_regime(spot.map(|(mode, _)| mode), tick);
        let mut discount_state = DiscountState::new();
        let mut spot_state = SpotCarryState::new(s.clone());
        for (j, &t) in at.times.iter().enumerate() {
            let f = at.f[j];
            let tick = spot.and_then(|_| self.expiry_min_tick(j)).unwrap_or(tick);
            let input = ExpiryInput {
                j,
                t,
                tick,
                unit: tick.max(f * 1e-5),
                prec: precision(chain, j),
            };
            let (df, pairs, active) =
                self.expiry_forward(qp, input, spot.map(|(m, _)| m), &regime, &shared);
            let d_step = self.expiry_discount(qp, input, active, &regime, &mut discount_state);
            self.model.carry_metric(&df, 1. / input.unit, 1.);
            self.model.carry_metric(&d_step.dd, f / input.unit, 0.01);
            self.model.forwards.push(df.clone());
            self.model.discounts.push(d_step.dd.clone());
            if let Some((mode, pv)) = spot {
                self.add_spot_expiry(
                    qp,
                    input,
                    (mode, pairs, pv[j]),
                    (&s, df, d_step),
                    &regime,
                    &mut spot_state,
                );
            } else {
                self.add_futures_discount_prior(qp, j, t, &d_step.d);
            }
        }
        Ok(())
    }

    fn payment(
        &mut self,
        qp: &mut Qp,
        mode: DividendMode,
        j: usize,
        pv: f64,
        tick: f64,
        regularize_term: bool,
    ) -> Row {
        let prior = match mode {
            Select { allowed, .. } => {
                if allowed[j] {
                    self.probe.carry.dividend_pv_steps().map(|steps| steps[j])
                } else {
                    None
                }
            }
            Debias(support) => support[j],
        };
        let Some(prior) = prior else {
            return if pv > 0. {
                Row::fixed_step(-pv)
            } else {
                Row::default()
            };
        };
        let dh = self.model.free(qp, CarryVar::Payment(j), tick);
        let h = Row::constant(pv) + dh.clone();
        let declared = self.probe.chain.expiries[j].declared_dividend;
        let ridge = match mode {
            Select { .. } => {
                qp.le_in_ticks(Row::default(), h.clone(), tick);
                let l1 = if prior > 0. && declared.is_some() {
                    0.001
                } else {
                    CASH_L1
                };
                qp.cost(&h, l1 / tick);
                // Only an unanchored term structure needs the pilot to
                // distinguish cash from a persistent change in drift.
                if self.long_spot_anchor() == Some(SpotAnchor::Unanchored)
                    && prior > 0.
                    && declared.and_then(|d| d.amount).is_none()
                {
                    0.05
                } else if regularize_term {
                    // Keep only the debias ridge on a linked term. The
                    // selection cost already charges for extra cash.
                    5e-6
                } else {
                    0.0005
                }
            }
            Debias(_) => {
                let spot = Row::constant(self.current.carry().s0) + self.model.spot.clone();
                qp.le_in_ticks(spot * MIN_PUBLISHED_DIVIDEND_RATIO, h.clone(), tick);
                5e-6
            }
        };
        qp.penalty((h - Row::constant(prior)) * (1. / tick), ridge);
        dh
    }

    #[cfg(test)]
    fn exact_rate_change(&self, trial: &Carry) -> f64 {
        self.rate_change_with(self.model.next_basis, |j| trial.d[j].ln())
    }
}

impl SpotAnchor {
    fn penalty(self) -> Option<f64> {
        match self {
            Self::Fixed => None,
            Self::Anchored => Some(0.1),
            Self::Unanchored => Some(1e-4),
        }
    }
}

const RATE_PRIOR_BASE_WEIGHT: f64 = 0.5;
const PILOT_DISCOUNT_WEIGHT: f64 = 15000.;
const DIVIDEND_PRIOR_BASE_WEIGHT: f64 = 0.5;
const BASIS_RIDGE: f64 = 0.005;
const BASIS_LIMIT: f64 = 0.25;
const SMILE_MOVE_WEIGHT: f64 = 0.001;

#[derive(Clone, Copy)]
enum CarryVar {
    Spot,
    Forward(usize),
    Discount(usize),
    Payment(usize),
}

#[derive(Clone)]
struct DecodedCarry {
    spot: f64,
    forward: Vec<f64>,
    discount: Vec<f64>,
    payments: Vec<f64>,
}

impl DecodedCarry {
    fn from_curve(at: &Carry) -> Self {
        Self {
            spot: at.s0,
            forward: at.f.clone(),
            discount: at.d.clone(),
            payments: at.raw_dividend_pv_steps().unwrap_or_default().to_vec(),
        }
    }

    fn trial(self, at: &Carry, chain: &PreparedChain<'_>) -> Result<Carry> {
        trial_carry(
            at,
            chain,
            self.spot,
            self.forward,
            self.discount,
            self.payments,
        )
    }

    fn bounded(
        mut self,
        at: Option<&Carry>,
        spot_times: Option<&[f64]>,
        monotone: bool,
        bounds: &[DiscountBounds],
    ) -> Result<Self> {
        const TOL: f64 = 1e-4;
        let valid = |x: f64| x.is_finite() && x > 0.;
        if spot_times.is_some() && !valid(self.spot) {
            bail!(UnfoldError::solver_failure("invalid spot"));
        }
        let cash_tol = TOL * self.spot;
        let (mut previous, mut raw_previous) = (1.0_f64, 1.0_f64);
        let (mut total, mut accepted_total) = (0., 0.);
        for (j, d) in self.discount.iter_mut().enumerate() {
            let f = &mut self.forward[j];
            if !valid(*f) || !valid(*d) {
                bail!(UnfoldError::solver_failure("invalid carry level"));
            }
            let limit = if monotone {
                bounds[j]
                    .with_upper_cap(previous)
                    .ok_or_else(|| UnfoldError::solver_failure("discount outside bounds"))?
            } else {
                bounds[j]
            };
            if !limit.contains_within(*d, TOL)
                || monotone && *d > raw_previous + TOL * raw_previous.max(1.)
            {
                bail!(UnfoldError::solver_failure("discount outside bounds"));
            }
            raw_previous = *d;
            *d = limit.clamp(*d);
            previous = *d;
            let Some(times) = spot_times else { continue };
            let (ac, hc) = carry_caps(times[j]);
            let (max_a, max_h) = (ac * self.spot, hc * self.spot);
            // Check both paths so successive roundoff corrections cannot hide a breach.
            let h = &mut self.payments[j];
            accepted_total += *h;
            if !h.is_finite()
                || *h < -cash_tol
                || accepted_total > max_h + cash_tol
                || total + h.max(0.) > max_h + cash_tol
            {
                bail!(UnfoldError::solver_failure("dividend outside bounds"));
            }
            *h = clamp_to(*h, 0., (max_h - total).max(0.));
            total += *h;
            if monotone {
                // The QP constrains the linearized prepaid forward A + D*df + F*dd;
                // allow each path's exact positive bilinear term df*dd before projecting F.
                let (raw_cross, clamped_cross) = at.map_or((0., 0.), |prev| {
                    let df = *f - prev.f[j];
                    (
                        (df * (raw_previous - prev.d[j])).max(0.),
                        (df * (*d - prev.d[j])).max(0.),
                    )
                });
                if raw_previous * *f > max_a + cash_tol + raw_cross
                    || *d * *f > max_a + cash_tol + clamped_cross
                {
                    bail!(UnfoldError::solver_failure(
                        "prepaid forward outside bounds"
                    ));
                }
                *f = f.min(max_a / *d);
                if !valid(*f) {
                    bail!(UnfoldError::solver_failure("invalid bounded forward"));
                }
            }
        }
        Ok(self)
    }
}

fn quote_key(row: &ChainRow) -> (u64, bool) {
    (row.strike.to_bits(), row.kind == OptionKind::Put)
}

fn other_right(kind: OptionKind) -> OptionKind {
    match kind {
        OptionKind::Call => OptionKind::Put,
        OptionKind::Put => OptionKind::Call,
    }
}

// Use midpoint information on tight books and transfer influence
// to executable bounds as the quoted interval becomes imprecise.
fn confidence(row: &ChainRow, confirmed: bool) -> f64 {
    row.raw_spread().map_or(0., |q| {
        let width = q.width() / row.tick;
        let narrow = (12. / width).min(1.).powi(2);
        let rel = q.width() / q.midpoint().0.max(row.tick);
        let floor = if confirmed { 0.9 } else { 0.4 };
        (floor + (1. - floor) * narrow)
            * (0.25
                + 0.75 / (1. + (rel / (0.5 + (q.width() / (row.strike * 0.001)).powi(2))).powi(4)))
    })
}

struct QuoteModel<'a> {
    row: &'a ChainRow,
    value: f64,
    premium: f64,
    opposite: Option<(OptionKind, f64)>,
    movement: Row,
    target: f64,
    center: f64,
    inset: f64,
    noise: f64,
    weight: f64,
    // A bid-only violation is positive below the limit.
    scale: f64,
}

impl<'a> QuoteModel<'a> {
    fn pair_leg(&self) -> PairLeg<'a> {
        PairLeg {
            row: self.row,
            noise: self.noise,
            weight: self.weight,
        }
    }

    fn change(&self, value: f64) -> f64 {
        let loss = |price: f64| {
            if let Some(spread) = self.row.raw_spread() {
                let mid = self.center * huber((price - self.target) / self.noise);
                if self.center >= 1. {
                    return mid;
                }
                let outside = (spread.bid.0 + self.inset - price).max(0.)
                    + (price + self.inset - spread.ask.0).max(0.);
                mid + (1. - self.center) * huber(outside / self.noise)
            } else {
                huber(((price - self.target) * self.scale).max(0.))
            }
        };
        self.weight * (loss(value) - loss(self.value))
    }
}

struct PairModel {
    call: usize,
    put: usize,
    value: f64,
    movement: Row,
    mid: f64,
    half: f64,
    noise: f64,
    weight: f64,
}

impl PairModel {
    // The two hinges have disjoint support. A weak centering term
    // resolves ties in the interior of an executable interval.
    const CENTER: f64 = 0.002;

    fn change(&self, diff: f64) -> f64 {
        let loss = |d: f64| {
            let offset = d - self.mid;
            huber((offset.abs() - self.half).max(0.) / self.noise)
                + Self::CENTER * huber(offset / self.noise)
        };
        self.weight * (loss(diff) - loss(self.value))
    }
}

#[derive(Clone, Copy)]
struct PairLeg<'a> {
    row: &'a ChainRow,
    noise: f64,
    weight: f64,
}

#[derive(Clone, Copy)]
struct PairInterval<'a> {
    call: &'a ChainRow,
    put: &'a ChainRow,
    call_spread: RawSpread,
    put_spread: RawSpread,
    lower: f64,
    upper: f64,
    mid: f64,
    half: f64,
}

impl<'a> PairInterval<'a> {
    fn from_rows(call: &'a ChainRow, put: &'a ChainRow) -> Option<Self> {
        if call.strike != put.strike || call.kind != OptionKind::Call || put.kind != OptionKind::Put
        {
            return None;
        }
        let (call_spread, put_spread) = (call.raw_spread()?, put.raw_spread()?);
        let lower = call_spread.bid.0 - put_spread.ask.0;
        let upper = call_spread.ask.0 - put_spread.bid.0;
        if lower > upper {
            return None;
        }
        Some(Self {
            call,
            put,
            call_spread,
            put_spread,
            lower,
            upper,
            mid: lower.midpoint(upper),
            half: 0.5 * (upper - lower),
        })
    }

    fn raw_leg_noises(self) -> (f64, f64) {
        (
            self.call.tick.hypot(0.5 * self.call_spread.width()),
            self.put.tick.hypot(0.5 * self.put_spread.width()),
        )
    }
}

#[derive(Clone, Copy)]
struct PairTerms {
    lower: f64,
    upper: f64,
    mid: f64,
    half: f64,
    noise: f64,
    weight: f64,
}

impl PairTerms {
    fn from_legs(call: PairLeg<'_>, put: PairLeg<'_>) -> Option<Self> {
        let interval = PairInterval::from_rows(call.row, put.row)?;
        let noise = call.noise.hypot(put.noise);
        let spread_factor = 0.1
            + 0.4
                * (2. * (call.row.tick + put.row.tick) / (interval.upper - interval.lower))
                    .min(1.)
                    .powi(6);
        let weight = spread_factor * call.weight.min(put.weight);
        if weight <= 0. {
            return None;
        }
        Some(Self {
            lower: interval.lower,
            upper: interval.upper,
            mid: interval.mid,
            half: interval.half,
            noise,
            weight,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct DividendWindowPrior {
    expiry: usize,
    target_pv: f64,
    scale: f64,
    weight: f64,
}

// Fraction of the combined price and rate variance due to price resolution.
fn short_share(dt: f64, resolution: f64) -> f64 {
    1. / (1. + (RATE_DEADBAND * dt / resolution).powi(2))
}

// Slopes are in years^-1. The reference is subtracted only from the
// structural term, leaving the weak raw-slope ridge on both curves.
struct Bend {
    row: Row,
    target: f64,
    scale: f64,
    clip: f64,
    weight: f64,
    ridge: f64,
}

impl Bend {
    fn add(&self, qp: &mut Qp) {
        qp.penalty(self.row.clone(), self.ridge);
        if self.weight > 0. && self.clip > 0. {
            let residual =
                ((self.row.clone() - Row::constant(self.target)) * self.scale.recip()).canonical();
            qp.penalty(residual.clone(), self.weight / 2.);
            qp.expand_clipped(&residual, self.weight, self.clip);
        }
    }

    fn loss(&self, change: f64) -> f64 {
        let mut loss = self.ridge * change.powi(2);
        if self.weight > 0. && self.clip > 0. {
            let a = ((change - self.target) / self.scale).abs();
            let h = if a <= self.clip {
                0.5 * a * a
            } else {
                self.clip * (a - 0.5 * self.clip)
            };
            loss += self.weight * h;
        }
        loss
    }
}

// Shape in middle-node log-price units. The interpolation error for two
// interval slopes differs from their jump by the harmonic time factor.
struct BendScale {
    distance: f64,
    span: f64,
    area: f64,
    resolution: f64,
    rate_share: f64,
    linked: bool,
    resolved: bool,
}

impl BendScale {
    fn penalty(
        &self,
        row: Row,
        target: f64,
        rate: f64,
        influence: f64,
        strength: f64,
        ridge: f64,
    ) -> Bend {
        let price = self.resolution;
        if self.resolved {
            return Bend {
                row,
                target,
                scale: price / self.distance,
                clip: 1.,
                weight: 1.,
                ridge,
            };
        }
        let curvature = 0.5 * rate.powi(2) * self.area;
        // A resolved term limits the local rate error as well as the price
        // error. Otherwise use the price-only quadratic in Huber units
        // (Huber starts at half a square). Neither scale uses cash noise.
        let rate_width = price.min(RATE_DEADBAND * self.span).hypot(curvature);
        let price_width = FRAC_1_SQRT_2 * price.hypot(curvature);
        let width = rate_width * self.rate_share + price_width * (1. - self.rate_share);
        // Shrink the linear tail without changing the Hessian at zero.
        let clip = (1. - self.rate_share) + self.rate_share * (price / width).min(influence);
        Bend {
            row,
            target,
            scale: width / self.distance,
            clip,
            weight: if self.linked { strength } else { 0. },
            ridge,
        }
    }
}

struct CarryShape {
    dt: f64,
    prev_dt: f64,
    funding: Bend,
    yield_bend: Bend,
}

type RegularizerFn = Box<dyn Fn(&[f64]) -> f64 + Send + Sync>;

struct Regularizer(RegularizerFn);

impl Regularizer {
    fn new(f: impl Fn(&[f64]) -> f64 + Send + Sync + 'static) -> Self {
        Self(Box::new(f))
    }

    fn eval(&self, x: &[f64]) -> f64 {
        (self.0)(x)
    }
}

impl Default for Regularizer {
    fn default() -> Self {
        Self::new(|_| 0.)
    }
}

// Return the shifted coordinate and the inverse of its realized displacement.
fn perturb(base: f64, h: f64) -> Option<(f64, f64)> {
    let mut shifted = base + h;
    let mut actual = shifted - base;
    if !actual.is_finite() || actual == 0. {
        shifted = base + base.abs().max(1.) * f64::EPSILON.sqrt() * h.signum();
        actual = shifted - base;
    }

    let inverse = actual.recip();
    (shifted > 0. && actual.is_finite() && inverse.is_finite()).then_some((shifted, inverse))
}

// Linearize log(x / scale) at the accepted curve, before mandatory support changes.
fn log_linearize(x: Row, value: f64, scale: f64) -> Row {
    x * value.recip() + Row::constant(log_ratio(value, scale) - 1.)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlopeRegime {
    Linear,
    LogTerm,
    LogJoint,
}

impl SlopeRegime {
    fn uses_log_slopes(self) -> bool {
        !matches!(self, Self::Linear)
    }

    fn regularizes_term(self) -> bool {
        matches!(self, Self::LogTerm)
    }

    fn is_joint(self) -> bool {
        matches!(self, Self::LogJoint)
    }
}

struct CarryRegime {
    anchor: Option<SpotAnchor>,
    unanchored: bool,
    trend: f64,
    slope: SlopeRegime,
    cash: bool,
}

#[derive(Clone, Copy)]
struct ExpiryInput {
    j: usize,
    t: f64,
    tick: f64,
    unit: f64,
    prec: f64,
}

struct DiscountState {
    prev: Row,
    last_slope: Option<Row>,
    prev_ref: f64,
    prev_ref_slope: f64,
    prev_projected: bool,
    last_event: bool,
    time: f64,
}

impl DiscountState {
    fn new() -> Self {
        Self {
            prev: Row::constant(1.),
            last_slope: None,
            prev_ref: 1.,
            prev_ref_slope: 0.,
            prev_projected: false,
            last_event: false,
            time: 0.,
        }
    }
}

struct DiscountStep {
    dd: Row,
    d: Row,
    discount_change: Option<Row>,
    reference_bend: f64,
    dt: f64,
    horizon: f64,
    event: bool,
    ridge: f64,
}

struct SpotCarryState {
    total: Row,
    prev_a: Row,
    last_da: Option<Row>,
    accepted_total: f64,
    prev_dt: f64,
}

impl SpotCarryState {
    fn new(s: Row) -> Self {
        Self {
            total: Row::default(),
            prev_a: s,
            last_da: None,
            accepted_total: 0.,
            prev_dt: 0.,
        }
    }
}

struct QuoteTangent {
    index: usize,
    x: f64,
    call: f64,
    vega: f64,
    eu: f64,
    value: f64,
    slope: f64,
    df: f64,
    dd: f64,
    dspot: f64,
    dpay: f64,
    earlier_forwards: Vec<f64>,
    earlier_discounts: Vec<f64>,
    earlier_payments: Vec<f64>,
    opposite: Option<(OptionKind, f64)>,
}

fn earlier_slopes<'a>(
    earlier: &'a [usize],
    slopes: &'a [f64],
) -> impl Iterator<Item = (usize, f64)> + 'a {
    // Empty vectors represent zero sensitivity across the delivery.
    debug_assert!(slopes.is_empty() || slopes.len() == earlier.len());
    earlier.iter().copied().zip(slopes.iter().copied())
}

struct LinearQuote<'a> {
    row: &'a ChainRow,
    weight: f64,
    x: f64,
    call: f64,
    eu: f64,
    value: f64,
    slope: f64,
    df: f64,
    local_dd: f64,
    common_dd: f64,
    carry_move: Row,
    dpay: f64,
    target: f64,
    sign: f64,
    noise: f64,
    center: f64,
    inset: f64,
    opposite: Option<(OptionKind, f64)>,
}

impl<'a> LinearQuote<'a> {
    fn pair_leg(&self) -> PairLeg<'a> {
        PairLeg {
            row: self.row,
            noise: self.noise,
            weight: self.weight,
        }
    }
}

// Project paired call/put Jacobians perpendicular to their common European
// smile response to measure the expiry's Fisher information on the discount.
fn expiry_discount_information(
    rows: &[LinearQuote<'_>],
    public_forward_std: Option<f64>,
) -> (f64, f64) {
    let unit = BinaryScale::from_max(rows.iter().map(|q| q.row.strike));
    // Stream the two discount columns through the same Givens rotations.
    // Subtracting the squared projection from the unprojected information
    // would lose precision when the funding column is nearly parallel to F.
    let mut forward_norm = public_forward_std.map_or(0.0, |std| {
        if !std.is_finite() || std < 0.0 {
            0.0
        } else {
            let normalized = unit.normalize(std);
            if normalized <= 1e-150 {
                f64::INFINITY
            } else {
                1.0 / normalized
            }
        }
    });
    let mut projected = [0.; 2];
    let mut information = [0.; 2];
    for w in rows.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        let Some(pair) = PairInterval::from_rows(a.row, b.row) else {
            continue;
        };
        if a.weight.min(b.weight) <= 0.0 {
            continue;
        }
        // Parity cancels smile vega, so use raw quote spread/tick uncertainty
        // rather than `a.noise` (which includes the smile `noise_floor_vp`).
        // Rely strictly on quote spread/tick precision and local Jacobians
        // (never current-iterate residuals) so freezing the prior on an
        // unconverged pilot iterate cannot attenuate clean tight pairs.
        let (sa_noise, sb_noise) = pair.raw_leg_noises();
        let noise = (b.slope * unit.normalize(sa_noise))
            .hypot(a.slope * unit.normalize(sb_noise))
            .max(unit.normalize(pair.half) * (a.slope + b.slope) * 0.5)
            .max(1e-12);
        let weight = 1.0 / noise;
        let x = (a.df * b.slope - b.df * a.slope) * weight;
        let norm = forward_norm.hypot(x);
        // A pair with zero forward sensitivity (or an exact forward pin)
        // already lies in the orthogonal complement, without +inf/+inf NaN.
        let (cos, sin) = if norm == 0. || forward_norm.is_infinite() {
            (1., 0.)
        } else {
            (forward_norm / norm, x / norm)
        };
        forward_norm = norm;
        for (i, (da, db)) in [(a.local_dd, b.local_dd), (a.common_dd, b.common_dd)]
            .into_iter()
            .enumerate()
        {
            let y = (unit.normalize(da) * b.slope - unit.normalize(db) * a.slope) * weight;
            let residual = cos * y - sin * projected[i];
            information[i] += residual * residual;
            projected[i] = cos * projected[i] + sin * y;
        }
    }

    (information[0], information[1])
}

// Measure dimensionless near-ATM put-call parity information at one expiry
// relative to `scale` using raw quote spreads, attenuating mispriced outlier
// pairs the same way as `expiry_discount_information`.
fn expiry_parity_info(rows: &[LinearQuote<'_>], forward: f64, scale: f64) -> f64 {
    let unit = BinaryScale::from_max([scale, forward]);
    let scale_norm = unit.normalize(scale);
    let mut info = 0.0;
    for w in rows.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if (a.row.strike - forward).abs() > 0.15 * forward {
            continue;
        }
        let Some(pair) = PairInterval::from_rows(a.row, b.row) else {
            continue;
        };
        let pair_weight = a.weight.min(b.weight);
        if pair_weight <= 0.0 {
            continue;
        }
        let (sa_noise, sb_noise) = pair.raw_leg_noises();
        let noise = unit
            .normalize(sa_noise)
            .hypot(unit.normalize(sb_noise))
            .max(unit.normalize(pair.half))
            .max(1e-12);
        let err = (a.value - b.value - pair.mid).abs();
        let ratio = if err > pair.half + 2.0 * (a.row.tick + b.row.tick) {
            pair_weight.sqrt() * (scale_norm / noise)
        } else {
            scale_norm / noise
        };
        info += ratio * ratio;
    }

    info
}

fn record_loss(qp: &mut Qp, pending: &mut Vec<PendingLoss>, loss: PendingLoss, active: bool) {
    if active {
        loss.expand(qp);
    } else {
        pending.push(loss);
    }
}

struct QuoteLossTerms<'a> {
    movement: &'a Row,
    normalized: &'a Row,
    spread: Option<RawSpread>,
    weight: f64,
    center: f64,
    inset: f64,
    value: f64,
    noise: f64,
    sign: f64,
    mid_weight: f64,
    error: f64,
    guard: f64,
}

fn add_quote_losses(qp: &mut Qp, pending: &mut Vec<PendingLoss>, terms: &QuoteLossTerms<'_>) {
    if terms.weight.is_nan() || terms.weight <= 0. {
        return;
    }

    let Some(spread) = terms.spread else {
        let loss = PendingLoss::Inactive {
            row: terms.normalized.clone() * terms.sign + Row::constant(terms.error),
            weight: terms.weight,
        };
        record_loss(qp, pending, loss, terms.error > -terms.guard);
        return;
    };
    if terms.mid_weight > 0. {
        let loss = PendingLoss::Quadratic {
            row: terms.normalized.clone() + Row::constant(terms.error),
            weight: terms.mid_weight,
        };
        record_loss(qp, pending, loss, terms.error.abs() > 1. - terms.guard);
    }

    let edge_weight = (1. - terms.center) * terms.weight;
    if edge_weight > 0. {
        for (limit, side) in [
            (spread.bid.0 + terms.inset, -1.),
            (spread.ask.0 - terms.inset, 1.),
        ] {
            let edge_err = side * (terms.value - limit) / terms.noise;
            let edge_row = terms.movement.clone() * (side / terms.noise) + Row::constant(edge_err);
            let loss = PendingLoss::Inactive {
                row: edge_row,
                weight: edge_weight,
            };
            record_loss(qp, pending, loss, edge_err > -terms.guard);
        }
    }
}

#[cfg(test)]
mod tests;
