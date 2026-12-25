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

use quotes::PendingLoss;

use super::DividendMode::*;
use super::*;
use crate::american::TreeMarket;
use crate::black::norm_cdf;
use crate::carry::CarrySource::JointFit;
use crate::chain::RATE_DEADBAND;
use crate::prices::NormalizedCall;

const RATE_PRIOR_BASE_WEIGHT: f64 = 0.5;
const BASIS_RIDGE: f64 = 0.005;
const BASIS_LIMIT: f64 = 0.25;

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
    fn from_curve(at: &CarryCurve) -> Self {
        Self {
            spot: at.s0,
            forward: at.f.clone(),
            discount: at.d.clone(),
            payments: at.raw_dividend_pv_steps().unwrap_or_default().to_vec(),
        }
    }

    fn trial(self, at: &CarryCurve, chain: &PreparedChain<'_>) -> Result<CarryCurve> {
        at.trial(chain, self.spot, self.forward, self.discount, self.payments)
    }

    fn bounded(
        mut self,
        at: Option<&CarryCurve>,
        spot_times: Option<&[f64]>,
        monotone: bool,
        bounds: &[(f64, f64)],
    ) -> Result<Self> {
        const TOL: f64 = 1e-4;
        let valid = |x: f64| x.is_finite() && x > 0.;
        if spot_times.is_some() && !valid(self.spot) {
            bail!(UnfoldError::solver_failure("invalid spot"));
        }
        let cash_tol = TOL * self.spot;
        let (mut previous, mut raw_previous) = (1., 1.);
        let (mut total, mut raw_total) = (0., 0.);
        for (j, d) in self.discount.iter_mut().enumerate() {
            let f = &mut self.forward[j];
            if !valid(*f) || !valid(*d) {
                bail!(UnfoldError::solver_failure("invalid carry level"));
            }
            let (lo, hi) = bounds[j];
            let upper = if monotone { hi.min(previous) } else { hi };
            if lo > upper
                || *d < lo - TOL
                || *d > upper + TOL
                || monotone && *d > raw_previous + TOL
            {
                bail!(UnfoldError::solver_failure("discount outside bounds"));
            }
            raw_previous = *d;
            *d = d.clamp(lo, upper);
            previous = *d;
            let Some(times) = spot_times else { continue };
            let (ac, hc) = CarryCurve::caps(times[j]);
            let (max_a, max_h) = (ac * self.spot, hc * self.spot);
            // Check both paths so successive roundoff corrections cannot hide a breach.
            let h = &mut self.payments[j];
            raw_total += *h;
            if !h.is_finite()
                || *h < -cash_tol
                || raw_total > max_h + cash_tol
                || total + h.max(0.) > max_h + cash_tol
            {
                bail!(UnfoldError::solver_failure("dividend outside bounds"));
            }
            *h = h.clamp(0., (max_h - total).max(0.));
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

fn quote_key(row: &crate::chain::Row) -> (u64, bool) {
    (row.strike.to_bits(), row.kind == OptionKind::Put)
}

fn other_right(kind: OptionKind) -> OptionKind {
    match kind {
        OptionKind::Call => OptionKind::Put,
        OptionKind::Put => OptionKind::Call,
    }
}

fn huber(r: f64) -> f64 {
    let a = r.abs();
    if a <= 1. { 0.5 * a * a } else { a - 0.5 }
}

// Effective precision before the first tree is available. A pair
// contributes continuously, including fractional information from wide books.
pub(super) fn precision(chain: &PreparedChain<'_>, j: usize) -> f64 {
    chain.pairs[j]
        .iter()
        .filter_map(|p| {
            let (c, y) = (&chain.rows[p.call], &chain.rows[p.put]);
            let width = c.raw_spread()?.width() + y.raw_spread()?.width();
            Some(1. / (1. + (width / (c.tick + y.tick)).powi(2)))
        })
        .sum()
}

fn unanchored_term(chain: &PreparedChain<'_>, j: usize) -> bool {
    !chain.spec.is_futures()
        && chain.expiries.len() > 5
        && chain.spot_ref.is_none()
        && chain.expiries[j].public_forward.is_none()
}

pub(super) fn pilot_support(unit: f64, base: &CarryCurve) -> f64 {
    (2. - base.s0 * 1e-4 / unit).clamp(0., 1.)
}

// Use midpoint information on tight books and transfer influence
// to executable bounds as the quoted interval becomes imprecise.
fn confidence(row: &crate::chain::Row, confirmed: bool) -> f64 {
    row.raw_spread().map_or(0., |q| {
        let width = q.width() / row.tick;
        let narrow = (12. / width).min(1.).powi(2);
        let rel = q.width() / q.midpoint().value().max(row.tick);
        let floor = if confirmed { 0.9 } else { 0.4 };
        (floor + (1. - floor) * narrow)
            * (0.25
                + 0.75 / (1. + (rel / (0.5 + (q.width() / (row.strike * 0.001)).powi(2))).powi(4)))
    })
}

struct QuoteModel<'a> {
    row: &'a crate::chain::Row,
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

impl QuoteModel<'_> {
    fn change(&self, value: f64) -> f64 {
        let loss = |price: f64| {
            if let Some(spread) = self.row.raw_spread() {
                let mid = self.center * huber((price - self.target) / self.noise);
                if self.center >= 1. {
                    return mid;
                }
                let outside = (spread.bid.value() + self.inset - price).max(0.)
                    + (price + self.inset - spread.ask.value()).max(0.);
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

#[derive(Clone, Debug, PartialEq)]
pub(super) struct FundingPrior {
    rate_info: Vec<f64>,
    rate_weights: Vec<f64>,
    scales: Vec<f64>,
    basis_ridge: f64,
}

type Regularizer = Box<dyn Fn(&[f64]) -> f64 + Send + Sync>;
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
    regularizer: Option<Regularizer>,
    pub(super) funding_prior: Option<FundingPrior>,
    pub(super) active_basis: bool,
    basis_move: Row,
    pub(super) next_basis: f64,
    change: f64,
    pub(super) predicted: f64,
    pub(super) gradient: f64,
}

impl Variables<'_> {
    fn free(&mut self, qp: &mut Qp, var: CarryVar, scale: f64) -> Row {
        self.free_carry.push((var, qp.num_vars(), scale));
        qp.var() * scale
    }

    fn carry_metric(&mut self, row: &Row, scale: f64, weight: f64) {
        if row.has_terms() {
            self.metric.push((row.clone() * scale, weight));
        }
    }

    fn evaluate(&mut self, x: &[f64], damping: f64, at: &DecodedCarry, carry: &DecodedCarry) {
        let regularizer = self.regularizer.as_ref().unwrap();
        self.change = regularizer(x);
        self.predicted = self.change;
        for m in self.quotes.iter().flatten() {
            self.predicted += m.change(m.value + m.movement.eval(x));
        }
        for p in self.pairs.iter().flatten() {
            self.predicted += p.change(p.value + p.movement.eval(x));
        }
        let metric = self.metric.iter();
        let norm2 = metric.map(|(r, w)| w * r.eval(x).powi(2)).sum::<f64>();
        self.gradient = 2. * damping * norm2.sqrt();

        if self.free_carry.is_empty() {
            return;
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
        self.change = regularizer(&actual);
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

impl Step<'_> {
    fn variables(&mut self, qp: &mut Qp) -> Result<()> {
        let monotone = !self.carry.allow_negative_rates;
        let chain = self.probe.chain;
        let at = self.current.carry();
        let base = self.probe.carry;
        let spot = if let Some(SpotMode { mode, .. }) = self.spot {
            let n = at.f.len();
            let Some(pv) = at.raw_dividend_pv_steps() else {
                bail!(UnfoldError::invalid_input("missing spot dividend schedule"));
            };
            let valid = match mode {
                Select { allowed, .. } => {
                    allowed.len() == n && base.raw_dividend_pv_steps().is_some_and(|v| v.len() == n)
                }
                Debias(support) => {
                    support.len() == n
                        && support.iter().flatten().all(|p| p.is_finite() && *p >= 0.)
                }
            };
            if !valid || pv.len() != n || self.bounds.len() != n {
                bail!(UnfoldError::invalid_input(
                    "invalid spot step bounds or dividend support"
                ));
            }
            Some((mode, pv))
        } else {
            None
        };
        let selected = self.selected;
        let min_tick = |rows: std::ops::Range<usize>| {
            rows.filter(|&i| selected[i] && (spot.is_none() || self.reliability[i] > 0.))
                .map(|i| chain.rows[i].tick)
                .reduce(f64::min)
        };
        let tick = match min_tick(0..chain.rows.len()) {
            Some(tick) => tick,
            None if spot.is_some() => chain.min_tick(),
            None => f64::INFINITY,
        };
        let fixed = at.f.len() == 1 && chain.spot_ref.is_some();
        if spot.is_some() && !fixed {
            let ds = self.model.free(qp, CarryVar::Spot, tick);
            let anchored = chain.spot_ref == Some(base.s0);
            let delta = ds.clone() + Row::constant(at.s0 - base.s0);
            qp.penalty(delta * (1. / tick), if anchored { 0.1 } else { 1e-4 });
            self.model.carry_metric(&ds, 1. / tick, 1.);
            self.model.spot = ds;
        }
        let s = Row::constant(at.s0) + self.model.spot.clone();
        let (mut total, mut prev_a, mut last_da) = (Row::default(), s.clone(), None::<Row>);
        let mut last_event = false;
        let quoted = |i: usize| selected[i] && chain.rows[i].raw_spread().is_some();
        let forward = |model: &mut Variables<'_>, qp: &mut Qp, j: usize, tick, weight| {
            let df = model.free(qp, CarryVar::Forward(j), tick);
            let delta = df.clone() + Row::constant(at.f[j] - base.f[j]);
            qp.penalty(delta.clone() * (1. / tick), weight);
            qp.le(Row::constant(-0.1 * base.f[j]), delta.clone());
            qp.le(delta, Row::constant(0.1 * base.f[j]));
            df
        };
        // Futures share one forward across the delivery block.
        let evidence = |j: usize| match at.sources()[j] {
            JointFit {
                parity_pairs,
                public_forward_weight,
            } => (parity_pairs, public_forward_weight),
            _ => (0, None),
        };
        let shared = if spot.is_none() && (0..at.f.len()).any(|j| evidence(j).0 != 0) {
            forward(&mut self.model, qp, 0, tick, 1e-6)
        } else {
            Row::default()
        };
        let cash = base
            .dividend_pv_steps()
            .is_some_and(|v| v.iter().any(|&x| x > 0.));
        let trend = if cash {
            1.
        } else {
            1. - pilot_support(tick, base)
                * (2. - 2. * (0..at.f.len()).map(|j| precision(chain, j)).sum::<f64>())
                    .clamp(0., 1.)
        };
        let has_rate_curve = chain.rate_curve.is_some();
        let (mut prev, mut last_slope, mut time) = (Row::constant(1.), None::<Row>, 0.);
        for (j, &t) in at.times.iter().enumerate() {
            let f = at.f[j];
            let tick = spot
                .and_then(|_| min_tick(chain.expiries[j].rows.clone()))
                .unwrap_or(tick);
            let unit = tick.max(f * 1e-5);
            let prec = precision(chain, j);
            let unanchored = unanchored_term(chain, j);
            // Spot has one forward per expiry. Futures use the shared delivery forward.
            let (df, pairs, active) = if let Some((mode, _)) = spot {
                let pairs = chain.pairs[j]
                    .iter()
                    .filter(|p| quoted(p.call) && quoted(p.put))
                    .count();
                let anchored = matches!(at.sources()[j], crate::carry::CarrySource::SpotReference)
                    || pairs == 0
                    || (fixed && chain.pairs[j].len() <= 3);
                let active = match mode {
                    Select { allowed, .. } => allowed[j] && at.dividend_pv_steps().unwrap()[j] > 0.,
                    Debias(support) => support[j].is_some(),
                };
                let weight = if anchored {
                    0.5
                } else if unanchored && !cash {
                    (1. - trend) * 0.01 / (1. + prec) + trend * 1e-6
                } else if unanchored && cash {
                    let fraction = tick / (tick + base.s0 * 1e-4);
                    1e-6 + pilot_support(tick, base)
                        * (0.02 * fraction.powi(2) / (1. + prec).powi(2) - 1e-6)
                } else {
                    1e-6
                };
                (forward(&mut self.model, qp, j, tick, weight), pairs, active)
            } else {
                let (_, weight) = evidence(j);
                if let Some((price, w)) = chain.expiries[j].public_forward.zip(weight) {
                    let sigma = tick.max(0.0005 * price);
                    let gap = shared.clone() + Row::constant(f - price);
                    qp.penalty(gap * (1. / sigma), w / 10000.);
                }
                (shared.clone(), 0, false)
            };

            // Smooth discount slopes more strongly on either side of a cash event.
            let (lo, hi) = self.bounds[j];
            let dd = if lo == hi && lo == at.d[j] {
                Row::default()
            } else if lo == hi {
                Row::fixed_step(lo - at.d[j])
            } else {
                let scale = tick / f;
                self.model.free(qp, CarryVar::Discount(j), scale)
            };
            let d = Row::constant(at.d[j]) + dd.clone();
            if d.has_terms() {
                qp.le(Row::constant(lo), d.clone());
                qp.le(d.clone(), Row::constant(hi));
            }
            if j > 0 && monotone && (d.has_terms() || prev.has_terms()) {
                qp.le(d.clone(), prev.clone());
            }
            let dt = (t - time).max(1. / 365.);
            let slope = (d.clone() - prev) * (1. / dt);
            let plateau = self.spot.is_some_and(|s| s.plateau);
            if let Some(old) = last_slope {
                if monotone && unanchored && trend > 0. {
                    let horizon = dt.min(base.times[j - 1]);
                    let resolution = tick.max(base.s0 * 1e-4);
                    let sigma = (f * horizon / resolution).min(1000.);
                    qp.penalty(
                        slope.clone() - old.clone(),
                        trend * sigma.powi(2) / (1. + prec),
                    );
                }
                let event = monotone && !plateau && (active || last_event);
                qp.penalty(slope.clone() - old, if event { 2000. } else { 100. } * dt);
            }
            if !has_rate_curve && spot.is_some() && !plateau && monotone && base.d[j] < 1. {
                if at.f.len() > 5 {
                    qp.penalty(d.clone() - Row::constant(base.d[j]), 15000.);
                    if unanchored && !cash && trend < 1. {
                        qp.penalty(
                            (d.clone() - Row::constant(base.d[j])) * (base.f[j] / tick),
                            0.001 * (1. - trend) / (1. + prec),
                        );
                    } else if unanchored && cash && pilot_support(tick, base) > 0. {
                        qp.penalty(
                            (d.clone() - Row::constant(base.d[j])) * (base.f[j] / tick),
                            pilot_support(tick, base) * 0.001 / (1. + prec).powi(2),
                        );
                    }
                } else if at.f.len() >= 4 {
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
            if !has_rate_curve {
                let weight = if monotone { 1. / t.max(0.01) } else { 1. };
                qp.penalty(d.clone() - Row::constant(1.), weight);
            }

            last_event = active;
            (prev, last_slope, time) = (d.clone(), Some(slope), t);
            self.model.carry_metric(&df, 1. / unit, 1.);
            self.model.carry_metric(&dd, f / unit, 0.01);
            self.model.forwards.push(df.clone());
            self.model.discounts.push(dd.clone());
            if let Some((mode, pv)) = spot {
                let dh = self.payment(qp, mode, j, pv[j], tick);
                total = total + (Row::constant(pv[j]) + dh.clone());
                let (ac, hc) = CarryCurve::caps(t);
                qp.le(total.clone(), s.clone() * hc);
                let a = Row::constant(at.a[j]) + df * at.d[j] + dd * f;
                if monotone {
                    qp.le(a.clone(), s.clone() * ac);
                }
                if at.f.len() > 5
                    && matches!(mode, Select { allowed, .. } if allowed[j])
                    && base.dividend_pv_steps().unwrap()[j] > 0.
                    && !plateau
                    && monotone
                {
                    qp.le(
                        a.clone() + total.clone() + Row::constant(tick * 0.01),
                        prev_a.clone(),
                    );
                }
                let smooth = a + total.clone();
                let discrete = matches!(
                    mode,
                    Select {
                        continuous: false,
                        ..
                    }
                );
                let anchor_variance = if unanchored {
                    1. + (tick * 10000. / base.s0).powi(2)
                } else {
                    1.
                };
                let weight = if plateau {
                    (base.s0 / tick).powi(2) * t.max(0.05)
                } else {
                    match (monotone && discrete, pairs) {
                        (false, _) => 1.,
                        (true, 0..=2) => 1000.,
                        _ => 30000. / (1. + t.powi(4)) / anchor_variance,
                    }
                };
                let gap = (smooth.clone() - s.clone()) * (1. / base.s0);
                qp.penalty(gap, weight / t.max(0.05));
                let da = (smooth.clone() - prev_a) * (1. / (dt * base.s0));
                if let Some(old) = last_da {
                    if monotone && unanchored && trend > 0. {
                        let resolution = tick.max(base.s0 * 1e-4);
                        let prev_dt =
                            base.times[j - 1] - if j > 1 { base.times[j - 2] } else { 0. };
                        let span = dt + prev_dt;
                        let distance = dt * prev_dt / span;
                        let width = resolution.hypot(f * self.carry.max_rate * dt * prev_dt);
                        let curvature = f * distance / width;
                        qp.penalty(
                            da.clone() - old.clone(),
                            trend * curvature.powi(2) / (1. + prec),
                        );
                    }
                    qp.penalty(da.clone() - old, 100. * dt);
                }
                (prev_a, last_da) = (smooth, Some(da));
                self.model.carry_metric(&dh, 1. / unit, 1.);
                self.model.payments.push(dh);
                continue;
            }
            // Stabilize short published tenors until several pair spreads
            // resolve the discount across its configured interval.
            let (lo, hi) = self.carry.discount_bounds(chain.spec, t, true);
            let radius = 0.5 * (hi - lo);
            if !has_rate_curve
                && monotone
                && chain.expiries[j].public_forward.is_some()
                && radius > 0.
            {
                let local_tick = min_tick(chain.expiries[j].rows.clone()).unwrap_or(f64::INFINITY);
                let information = chain.pairs[j]
                    .iter()
                    .filter(|p| self.selected[p.call] && self.selected[p.put])
                    .filter_map(|p| {
                        let c = chain.rows[p.call].raw_spread()?;
                        let put = chain.rows[p.put].raw_spread()?;
                        let spread = (c.width() + put.width()).max(local_tick);
                        Some(
                            (2. * radius * (p.strike - base.f[j]).abs() / spread - 1.)
                                .clamp(0., 1.),
                        )
                    })
                    .sum::<f64>();
                qp.penalty(
                    (d.clone() - Row::constant(lo.midpoint(hi))) * (1. / radius),
                    0.01 / t.powi(3).max(0.005) / (1. + information.powi(2)),
                );
            }
        }
        Ok(())
    }

    fn payment(&mut self, qp: &mut Qp, mode: DividendMode, j: usize, pv: f64, tick: f64) -> Row {
        let prior = match mode {
            Select { allowed, .. } => {
                allowed[j].then(|| self.probe.carry.dividend_pv_steps().unwrap()[j])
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
        qp.le(Row::default(), h.clone());
        let ridge = match mode {
            Select { .. } => {
                qp.cost(&h, 0.002 / tick);
                if prior > 0. { 0.05 } else { 0.0005 }
            }
            Debias(_) => 5e-6,
        };
        qp.penalty((h - Row::constant(prior)) * (1. / tick), ridge);
        dh
    }
}

struct LinearQuote<'a> {
    row: &'a crate::chain::Row,
    weight: f64,
    x: f64,
    eu: f64,
    value: f64,
    slope: f64,
    df: f64,
    dd: f64,
    dspot: f64,
    dpay: f64,
    target: f64,
    sign: f64,
    noise: f64,
    center: f64,
    inset: f64,
    opposite: Option<(OptionKind, f64)>,
}

// Project paired call/put Jacobians perpendicular to their common European
// smile response to measure the expiry's Fisher information on the discount.
fn expiry_discount_information(rows: &[LinearQuote<'_>], public_forward_prec: f64) -> f64 {
    let (mut ff, mut fd, mut dd) = (public_forward_prec, 0.0, 0.0);
    let mut pairs = 0usize;
    for w in rows.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if a.row.strike != b.row.strike
            || a.row.kind != OptionKind::Call
            || b.row.kind != OptionKind::Put
        {
            continue;
        }
        let (Some(sa), Some(sb)) = (a.row.raw_spread(), b.row.raw_spread()) else {
            continue;
        };
        let lower = sa.bid.value() - sb.ask.value();
        let upper = sa.ask.value() - sb.bid.value();
        if lower > upper {
            continue;
        }
        let half = 0.5 * (upper - lower);
        let pair_weight = a.weight.min(b.weight);
        if pair_weight <= 0.0 {
            continue;
        }
        // Parity cancels smile vega, so use raw quote spread/tick uncertainty
        // rather than `a.noise` (which includes the smile `noise_floor_vp`).
        // Clean in-spread pairs keep unit weight so smile-curvature ITM tapers
        // do not erase outer-strike discount leverage, while mispriced outlier
        // pairs still attenuate by `pair_weight`.
        let sa_noise = a.row.tick.hypot(0.5 * sa.width());
        let sb_noise = b.row.tick.hypot(0.5 * sb.width());
        let noise = (b.slope * sa_noise)
            .hypot(a.slope * sb_noise)
            .max(half * (a.slope + b.slope) * 0.5)
            .max(1e-12);
        let mid = lower.midpoint(upper);
        let err = (a.value - b.value - mid).abs();
        let weight = if err > half + 2.0 * (a.row.tick + b.row.tick) {
            pair_weight.sqrt() / noise
        } else {
            1.0 / noise
        };
        let x = (a.df * b.slope - b.df * a.slope) * weight;
        let y = (a.dd * b.slope - b.dd * a.slope) * weight;
        ff += x * x;
        fd += x * y;
        dd += y * y;
        pairs += 1;
    }
    if ff <= 0.0 || (pairs < 2 && public_forward_prec <= 0.0) {
        return 0.0;
    }
    (dd - fd * fd / ff).max(0.0)
}

impl<'a> Step<'a> {
    fn clamped_curve_rate(&self, j: usize) -> Option<f64> {
        let chain = self.probe.chain;
        let curve = chain.rate_curve.as_ref()?;
        let t = self.current.carry().times[j];
        let rate_bounds = self
            .carry
            .rate_bounds(chain.spec, chain.expiries[j].public_forward.is_some());
        Some(super::shifted_curve_rate(
            curve,
            t,
            rate_bounds,
            self.fixed_curve_shift.unwrap_or(0.0),
        ))
    }

    fn funding_prior(&self) -> Option<&FundingPrior> {
        self.funding_prior.or(self.model.funding_prior.as_ref())
    }

    fn compute_funding_prior(&self, linear: &[Vec<LinearQuote<'_>>]) -> FundingPrior {
        let chain = self.probe.chain;
        let at = self.current.carry();
        let tick = chain.min_tick();
        let rate_info: Vec<f64> = linear
            .iter()
            .enumerate()
            .map(|(j, rows)| {
                let pub_prec = if self.spot.is_none() {
                    match at.sources()[j] {
                        JointFit {
                            public_forward_weight: Some(w),
                            ..
                        } if w > 0.0 => chain.expiries[j].public_forward.map_or(0.0, |price| {
                            let sigma = tick.max(0.0005 * price);
                            (w / 10000.0) / (sigma * sigma)
                        }),
                        _ => 0.0,
                    }
                } else {
                    0.0
                };
                let dt = at.times[j] * RATE_DEADBAND * at.d[j];
                expiry_discount_information(rows, pub_prec) * dt * dt
            })
            .collect();
        let rate_weights: Vec<f64> = rate_info
            .iter()
            .map(|&raw_info| {
                let info = raw_info.min(10.0);
                RATE_PRIOR_BASE_WEIGHT / (1.0 + info + 0.5 * info * info)
            })
            .collect();
        let scales: Vec<f64> = at
            .times
            .iter()
            .zip(&at.f)
            .map(|(&t, &f)| (RATE_DEADBAND * t).max(tick / f))
            .collect();
        // Scale the basis ridge from well-identified free expiries only so a
        // wide uninformative expiry cannot freeze `basis` against tight voters.
        let well_identified_weight: f64 = (0..self.model.discounts.len())
            .filter(|&j| self.model.discounts[j].has_terms() && rate_info[j] > 1.0)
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
            rate_info,
            rate_weights,
            scales,
            basis_ridge,
        }
    }

    fn add_funding(
        &mut self,
        qp: &mut Qp,
        linear: &[Vec<LinearQuote<'_>>],
        mut pending: Option<&mut Vec<PendingLoss>>,
    ) {
        self.model.next_basis = self.basis;
        if self.probe.chain.rate_curve.is_none() {
            return;
        }
        self.model.active_basis = false;
        self.model.basis_move = Row::default();
        if self.funding_prior.is_none() {
            self.model.funding_prior = Some(self.compute_funding_prior(linear));
        }
        let at = self.current.carry();
        let (basis_ridge, activate_basis) = {
            let prior = self
                .funding_prior()
                .expect("funding prior initialized above");
            let activate = if self.basis_active || self.basis != 0.0 {
                true
            } else {
                let mut votes = [0usize; 2];
                let mut voting_info = [0.0_f64; 2];
                for (j, &t) in at.times.iter().enumerate() {
                    if !self.model.discounts[j].has_terms() {
                        continue;
                    }
                    let z = self.clamped_curve_rate(j).unwrap();
                    let gap = -at.d[j].ln() / t - z;
                    let info = prior.rate_info[j];
                    if gap.abs() > RATE_DEADBAND && info > 1.0 {
                        let side = usize::from(gap > 0.0);
                        votes[side] += 1;
                        voting_info[side] += info;
                    }
                }
                let unanimous = votes[0].min(votes[1]) == 0;
                let maj_side = usize::from(votes[1] > votes[0]);
                let enough_votes = votes[maj_side] >= 3
                    || (at.times.len() >= 4
                        && votes[maj_side] >= 2
                        && voting_info[maj_side] >= 4.0);
                unanimous && enough_votes
            };
            (prior.basis_ridge, activate)
        };
        if basis_ridge > 0.0 && activate_basis {
            let basis_move = qp.var() * RATE_DEADBAND;
            self.model.active_basis = true;
            self.model
                .carry_metric(&basis_move, 1.0 / RATE_DEADBAND, 0.01);
            qp.le(Row::constant(-BASIS_LIMIT - self.basis), basis_move.clone());
            qp.le(basis_move.clone(), Row::constant(BASIS_LIMIT - self.basis));
            qp.penalty(
                (basis_move.clone() + Row::constant(self.basis)) * (1.0 / RATE_DEADBAND),
                basis_ridge,
            );
            self.model.basis_move = basis_move;
        }
        let prior = self
            .funding_prior()
            .expect("funding prior initialized above");
        let guard = if qp.coupled { quotes::GUARD } else { 0.0 };
        for (j, &t) in at.times.iter().enumerate() {
            if !self.model.discounts[j].has_terms() {
                continue;
            }
            let weight = prior.rate_weights[j];
            if weight <= 0.0 {
                continue;
            }
            let z = self.clamped_curve_rate(j).unwrap();
            let scale = prior.scales[j];
            let r0 = (-at.d[j].ln() - (z + self.basis) * t) / scale;
            let r = (Row::constant(-at.d[j].ln() - (z + self.basis) * t)
                - self.model.discounts[j].clone() * (1.0 / at.d[j])
                - self.model.basis_move.clone() * t)
                * (1.0 / scale);
            for sign in [-1.0, 1.0] {
                let hinge_row = r.clone() * sign - Row::constant(1.0);
                let edge_err = sign * r0 - 1.0;
                if let Some(pending) = pending.as_deref_mut() {
                    if edge_err <= -guard {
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
    }

    fn predicted_rate_change(&self, x: &[f64]) -> f64 {
        let at = self.current.carry();
        self.rate_change_with(|j| at.d[j].ln() + self.model.discounts[j].eval(x) / at.d[j])
    }

    fn exact_rate_change(&self, trial: &CarryCurve) -> f64 {
        self.rate_change_with(|j| trial.d[j].ln())
    }

    fn rate_change_with(&self, next_log_d: impl Fn(usize) -> f64) -> f64 {
        if self.probe.chain.rate_curve.is_none() {
            return 0.0;
        }
        let Some(prior) = self.funding_prior() else {
            return 0.0;
        };
        let at = self.current.carry();
        let mut change = if self.model.active_basis {
            prior.basis_ridge * (self.model.next_basis.powi(2) - self.basis.powi(2))
                / RATE_DEADBAND.powi(2)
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
            let z = self.clamped_curve_rate(j).unwrap();
            let scale = prior.scales[j];
            let loss =
                |log_d: f64, b: f64| huber(((log_d + (z + b) * t).abs() / scale - 1.0).max(0.0));
            change += weight
                * (loss(next_log_d(j), self.model.next_basis) - loss(at.d[j].ln(), self.basis));
        }
        change
    }

    fn linearize(&self) -> Result<Vec<Vec<LinearQuote<'a>>>> {
        let chain = self.probe.chain;
        let at = self.current.carry();
        let market = TreeMarket::new(at, self.current);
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
        chain.map_expiries(|j| {
            let (f, t) = (at.f[j], at.times[j]);
            let tangent = market.tangent_for_expiry(j, self.current.default_min_tree_steps);
            let curve = self.current.curve(j);
            let pricer = self.current.expiry(j).unwrap().pricer();
            let transfer_wide = unanchored_term(chain, j)
                && self.current.resolved_quote_selection()[j] == ResolvedQuoteSelection::All;
            let mut rows = chain.expiries[j]
                .rows
                .clone()
                .filter(|&i| self.selected[i])
                .collect::<Vec<_>>();
            rows.sort_unstable_by_key(|&i| quote_key(&chain.rows[i]));
            let mut out = Vec::with_capacity(rows.len());
            let mut priced = Vec::with_capacity(rows.len());
            for i in rows {
                let r = &chain.rows[i];
                let (k, x) = (r.strike, r.strike / f);
                let (sigma, inverted) = self.current.exercise_iv_status(j, k);
                let eu = pricer.european_price(r.kind, k)?;
                let price = tangent.price(r.kind, k, sigma, eu);
                let (g, value) = (price.gradient, price.price);
                let vega = normalized_vega_sigma(x, sigma * sigma * t, t) * at.a[j];
                let ratio = if inverted && vega > 1e-10 * f {
                    g.volatility / vega
                } else {
                    0.
                };
                // When immediate exercise sets the price, only the floor moves.
                let (slope, df, dd) = if price.floor_active {
                    (0., g.forward, g.discount)
                } else {
                    let put = if r.kind == OptionKind::Put { 1. } else { 0. };
                    let delta = at.d[j] * (curve.call(x) - x * curve.slope(x) - put);
                    let v = (sigma * t.sqrt()).max(1e-12);
                    let black_delta = at.d[j] * (norm_cdf(-x.ln() / v + v / 2.) - put);
                    let df = delta + g.forward + ratio * (delta - black_delta);
                    ((1. + ratio).clamp(0., 2.), df, eu / at.d[j] + g.discount)
                };
                let (target, half, sign) = match r.raw_spread() {
                    Some(s) => (s.midpoint().value(), s.width() / 2., 1.),
                    None => match r.bid {
                        Some(b) => (b.value(), 0., -1.),
                        None => (r.ask.unwrap().value(), 0., 1.),
                    },
                };
                let floor = self.probe.cfg.noise_floor_vp * 0.01 * vega;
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
                // Spot verifies listed rights independently. Futures only verify selected rows.
                let opposite = if r
                    .opposite
                    .is_none_or(|i| self.spot.is_none() && !self.selected[i])
                {
                    let kind = other_right(r.kind);
                    let tree = tangent.tree();
                    let eu = pricer.european_price(kind, k)?;
                    let american = eu + tree.price(kind, k, sigma).premium().value();
                    Some((kind, american.max(tree.floor.value(kind, k)) - eu))
                } else {
                    None
                };
                priced.push((i, value, noise));
                out.push(LinearQuote {
                    row: r,
                    weight: 1.,
                    x,
                    eu,
                    value,
                    slope,
                    df,
                    dd,
                    dspot: g.spot,
                    dpay: g.payment_pv,
                    target,
                    sign,
                    noise,
                    center,
                    inset: 0.,
                    opposite,
                });
            }
            if let Some(dyn_w) = self.dynamic_weights.filter(|_| transfer_wide) {
                let weights = book::dynamic_expiry_weights(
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

    pub(super) fn warm(&mut self) -> Result<(SplineSolution, CarryCurve)> {
        let mut qp = Qp::default();
        self.variables(&mut qp)?;
        let chain = self.probe.chain;
        let at = self.current.carry();
        let linear = self.linearize()?;
        self.add_funding(&mut qp, &linear, None);
        let carry_move = |j: usize, q: &LinearQuote<'_>| {
            let mut m =
                self.model.forwards[j].clone() * q.df + self.model.discounts[j].clone() * q.dd;
            if self.model.spot.has_terms() {
                m = m + self.model.spot.clone() * q.dspot;
            }
            if let Some(payment) = self.model.payments.get(j) {
                m = m + payment.clone() * q.dpay;
            }
            m
        };
        let moves = linear
            .iter()
            .enumerate()
            .map(|(j, rows)| rows.iter().map(|q| carry_move(j, q)).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        for (j, (rows, cmoves)) in linear.iter().zip(&moves).enumerate() {
            let unit = self.probe.ticks[j].max(0.0001 * at.f[j]);
            qp.penalty(self.model.forwards[j].clone() * (1. / unit), 0.01);
            qp.penalty(self.model.discounts[j].clone() * (at.f[j] / unit), 0.0001);
            for (u, w) in rows.windows(2).enumerate() {
                let (a, b) = (w[0].row, w[1].row);
                if a.strike != b.strike || a.kind != OptionKind::Call || b.kind != OptionKind::Put {
                    continue;
                }
                let (Some(sa), Some(sb)) = (a.raw_spread(), b.raw_spread()) else {
                    continue;
                };
                let lower = sa.bid.value() - sb.ask.value();
                let upper = sa.ask.value() - sb.bid.value();
                if lower > upper {
                    continue;
                }
                let mid = lower.midpoint(upper);
                let half = 0.5 * (upper - lower);
                let noise = w[0].noise.hypot(w[1].noise);
                let weight = (0.1
                    + 0.4 * (2. * (a.tick + b.tick) / (upper - lower)).min(1.).powi(6))
                    * w[0].weight.min(w[1].weight);
                if weight <= 0. {
                    continue;
                }
                let err = w[0].value - w[1].value - mid;
                let movement = cmoves[u].clone() - cmoves[u + 1].clone();
                for (gap, wt) in [(err, PairModel::CENTER), (err - err.clamp(-half, half), 1.)] {
                    if gap != 0. || wt == PairModel::CENTER {
                        let row = (movement.clone() + Row::constant(gap)) * (1. / noise);
                        qp.penalty(row, 0.5 * wt * weight / (gap.abs() / noise).max(1.));
                    }
                }
            }
            for (q, cm) in rows.iter().zip(cmoves) {
                let res = q.row.bid.map_or(0., |b| (b.value() - q.value).max(0.))
                    - q.row.ask.map_or(0., |a| (q.value - a.value()).max(0.));
                let w = (1. - q.slope).powi(2) * q.weight;
                if w > 0. && res != 0. {
                    let row = (cm.clone() + Row::constant(-res)) * (1. / q.noise);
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
            .bounded(
                Some(at),
                times,
                !self.carry.allow_negative_rates,
                self.bounds,
            )?
            .trial(at, chain)?;
        let curves = chain.map_expiries(|j| {
            let mut qp = Qp::default();
            let curve = self.current.curve(j);
            let basis = Basis::probe_like(&mut qp, curve);
            basis.regularize(&mut qp, &self.probe.observations[j].local, 1., LOGNORMAL);
            let mut loss = vec![];
            let rows = &linear[j];
            let cmoves = &moves[j];
            let mut values = Vec::with_capacity(rows.len());
            for (q, cm) in rows.iter().zip(cmoves) {
                let v = Row::constant(q.value + cm.eval(&x))
                    + (basis.call(q.x) - Row::constant(curve.call(q.x))) * (at.a[j] * q.slope);
                values.push(v.clone());
                if q.weight < 1e-10 || q.slope == 0. {
                    continue;
                }
                let w = q.center;
                if let Some(s) = q.row.raw_spread() {
                    let r = (v.clone() - Row::constant(s.midpoint().value())) * (1. / q.noise);
                    loss.push((r.clone(), w * q.weight));
                    loss.push((r * -1., w * q.weight));
                }
                if w < 1. {
                    for (bound, sign) in [(q.row.bid, -1.), (q.row.ask, 1.)] {
                        if let Some(b) = bound {
                            loss.push((
                                (v.clone() - Row::constant(b.value() - sign * q.inset))
                                    * (sign / q.noise),
                                (1. - w) * q.weight,
                            ));
                        }
                    }
                }
            }
            for (u, w) in rows.windows(2).enumerate() {
                let (a, b) = (w[0].row, w[1].row);
                if a.strike != b.strike || a.kind != OptionKind::Call || b.kind != OptionKind::Put {
                    continue;
                }
                let (Some(sa), Some(sb)) = (a.raw_spread(), b.raw_spread()) else {
                    continue;
                };
                let lower = sa.bid.value() - sb.ask.value();
                let upper = sa.ask.value() - sb.bid.value();
                if lower > upper || w[0].slope == w[1].slope {
                    continue;
                }
                let mid = lower.midpoint(upper);
                let noise = w[0].noise.hypot(w[1].noise);
                let weight = (0.1
                    + 0.4 * (2. * (a.tick + b.tick) / (upper - lower)).min(1.).powi(6))
                    * w[0].weight.min(w[1].weight);
                if weight < 1e-10 {
                    continue;
                }
                let diff = values[u].clone() - values[u + 1].clone();
                for (limit, sign) in [(lower, -1.), (upper, 1.)] {
                    loss.push((
                        (diff.clone() - Row::constant(limit)) * (sign / noise),
                        weight,
                    ));
                }
                let r = (diff - Row::constant(mid)) * (1. / noise);
                loss.push((r.clone(), weight * PairModel::CENTER));
                loss.push((r * -1., weight * PairModel::CENTER));
            }
            Ok(basis.solve(&qp.probe(loss)?))
        })?;
        Ok((SplineSolution::new(curves, &self.probe.observations), carry))
    }

    pub(in crate::spline_qp) fn build(
        &mut self,
        qp: &mut Qp,
        bases: &[Basis],
        pending: &mut Vec<PendingLoss>,
    ) -> Result<()> {
        self.variables(qp)?;
        self.model.regularizer = Some(Box::new(qp.regularizer()));

        let guard = if qp.coupled { quotes::GUARD } else { 0. };
        let linear = self.linearize()?;
        self.add_funding(qp, &linear, Some(pending));
        let at = self.current.carry();
        for (j, (basis, rows)) in bases.iter().zip(linear).enumerate() {
            let f = at.f[j];
            let curve = self.current.curve(j);
            let mut result = Vec::with_capacity(rows.len());
            for q in rows {
                let r = q.row;
                let smile = (basis.call(q.x) - Row::constant(curve.call(q.x))) * at.a[j];
                let mut movement = smile.clone() * q.slope
                    + self.model.forwards[j].clone() * q.df
                    + self.model.discounts[j].clone() * q.dd;
                if self.model.spot.has_terms() {
                    movement = movement + self.model.spot.clone() * q.dspot;
                }
                if let Some(payment) = self.model.payments.get(j) {
                    movement = movement + payment.clone() * q.dpay;
                }
                let unit = r.tick.max(f * 1e-5);
                let move_weight = if self.scaled { q.weight.max(1.) } else { 1. };
                let metric = &mut self.model.metric;
                metric.push((smile * (1. / unit), 0.001));
                metric.push((movement.clone() * (1. / q.noise), move_weight));
                let scale = q.sign / q.noise;
                let error = (q.value - q.target) * scale;
                let row = movement.clone() * scale + Row::constant(error);
                if q.weight > 0. {
                    if let Some(spread) = r.raw_spread() {
                        let mid_weight = q.center * q.weight;
                        if mid_weight > 0. {
                            qp.penalty(row.clone(), mid_weight / 2.);
                            let loss = PendingLoss::Quadratic {
                                row,
                                weight: mid_weight,
                            };
                            if error.abs() > 1. - guard {
                                loss.expand(qp);
                            } else {
                                pending.push(loss);
                            }
                        }
                        let edge_weight = (1. - q.center) * q.weight;
                        if edge_weight > 0. {
                            for (limit, side) in [
                                (spread.bid.value() + q.inset, -1.),
                                (spread.ask.value() - q.inset, 1.),
                            ] {
                                let edge_err = side * (q.value - limit) / q.noise;
                                let edge_row =
                                    movement.clone() * (side / q.noise) + Row::constant(edge_err);
                                let loss = PendingLoss::Inactive {
                                    row: edge_row,
                                    weight: edge_weight,
                                };
                                if edge_err > -guard {
                                    loss.expand(qp);
                                } else {
                                    pending.push(loss);
                                }
                            }
                        }
                    } else {
                        let loss = PendingLoss::Inactive {
                            row,
                            weight: q.weight,
                        };
                        if error > -guard {
                            loss.expand(qp);
                        } else {
                            pending.push(loss);
                        }
                    }
                }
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
                    let (a, b) = (w[0].row, w[1].row);
                    if a.strike != b.strike
                        || a.kind != OptionKind::Call
                        || b.kind != OptionKind::Put
                    {
                        continue;
                    }
                    let (Some(sa), Some(sb)) = (a.raw_spread(), b.raw_spread()) else {
                        continue;
                    };
                    let lower = sa.bid.value() - sb.ask.value();
                    let upper = sa.ask.value() - sb.bid.value();
                    if lower > upper {
                        continue;
                    }
                    let mid = lower.midpoint(upper);
                    let half = 0.5 * (upper - lower);
                    let noise = w[0].noise.hypot(w[1].noise);
                    let weight = (0.1
                        + 0.4 * (2. * (a.tick + b.tick) / (upper - lower)).min(1.).powi(6))
                        * w[0].weight.min(w[1].weight);
                    if weight <= 0. {
                        continue;
                    }
                    let value = w[0].value - w[1].value;
                    let movement = w[0].movement.clone() - w[1].movement.clone();
                    let center_err = (value - mid) / noise;
                    let center_row = movement.clone() * (1. / noise) + Row::constant(center_err);
                    let center_weight = PairModel::CENTER * weight;
                    qp.penalty(center_row.clone(), center_weight / 2.);
                    let center_loss = PendingLoss::Quadratic {
                        row: center_row,
                        weight: center_weight,
                    };
                    if center_err.abs() > 1. - guard {
                        center_loss.expand(qp);
                    } else {
                        pending.push(center_loss);
                    }
                    for (limit, side) in [(lower, -1.), (upper, 1.)] {
                        let edge_err = side * (value - limit) / noise;
                        let edge_row = movement.clone() * (side / noise) + Row::constant(edge_err);
                        let loss = PendingLoss::Inactive {
                            row: edge_row,
                            weight,
                        };
                        if edge_err > -guard {
                            loss.expand(qp);
                        } else {
                            pending.push(loss);
                        }
                    }
                    pairs.push(PairModel {
                        call: u,
                        put: u + 1,
                        value,
                        movement,
                        mid,
                        half,
                        noise,
                        weight,
                    });
                }
            }
            self.model.quotes.push(result);
            self.model.pairs.push(pairs);
        }
        for (row, w) in &self.model.metric {
            qp.penalty(row.clone(), self.damping * w);
        }
        Ok(())
    }

    pub(in crate::spline_qp) fn decode(&mut self, x: &[f64]) -> Result<CarryCurve> {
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
        let carry = raw.bounded(
            Some(at),
            times,
            !self.carry.allow_negative_rates,
            self.bounds,
        )?;
        self.model.evaluate(x, self.damping, &before, &carry);
        self.model.next_basis = self.basis + self.model.basis_move.eval(x);
        self.model.predicted += self.predicted_rate_change(x);
        carry.trial(at, self.probe.chain)
    }

    pub(in crate::spline_qp) fn refresh_calendar(&self) -> bool {
        self.spot.is_some_and(|s| s.refresh)
    }

    pub(in crate::spline_qp) fn calendar_move(
        &self,
        i: usize,
        kind: OptionKind,
        k: f64,
    ) -> Option<Row> {
        self.spot?;
        let leg = |j: usize| {
            self.model.quotes[j]
                .iter()
                .find(|m| m.row.strike == k && m.row.kind == kind)
                .map(|m| m.movement.clone())
        };
        Some(leg(i)? - leg(i + 1)?)
    }

    pub(in crate::spline_qp) fn calendar_columns(
        &self,
        trial: &Surface,
        bases: &[Basis],
    ) -> Result<Vec<(Row, Surface)>> {
        let chain = self.probe.chain;
        let bump = 0.1 * chain.min_tick();
        let at = trial.carry();
        let mut columns = vec![];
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
            let carry = at.trial_published(chain, s, f, d, pv)?;
            columns.push((row.clone() * inverse, trial.clone().with_carry(carry)));
        }
        for (j, basis) in bases.iter().enumerate() {
            let atm = trial.curve(j).call(1.);
            let h = bump / at.a[j];
            let h = if atm + h >= 1. { -h } else { h };
            if let Some((next, inverse)) = perturb(atm, h).filter(|&(x, _)| x < 1.) {
                let shifted = trial.clone().shift_clock(j, NormalizedCall::new(next));
                columns.push((basis.call(1.) * inverse, shifted));
            }
        }
        Ok(columns)
    }

    pub(super) fn verify(&self, trial: &Surface, cache: &mut TerminalPrices) -> Result<(f64, f64)> {
        let old = self.current.carry();
        let new = trial.carry();
        let chain = self.probe.chain;
        let batches = chain.map_expiries(|j| {
            let quotes = &self.model.quotes[j];
            let pricer = trial.expiry(j).unwrap().pricer();
            let mut local_cache = TerminalPrices::default();
            let mut reprice = |kind, k| -> Result<(f64, f64)> {
                let price = pricer.audit_price(kind, k, Some(&mut local_cache))?.value();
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
                for delta in before.changes(after, j) {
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
                        local_change += m.change(price);
                        (m.value, m.premium, m.opposite)
                    } else {
                        let prev = previous
                            .get_or_insert_with(|| self.current.expiry(j).unwrap().pricer());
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
        let mut change = self.model.change + self.exact_rate_change(new);
        let mut res = 0_f64;
        for (dc, dr, local_cache) in batches {
            change += dc;
            res = res.max(dr);
            cache.merge(local_cache);
        }
        Ok((change, res))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ContractSpec;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::Quote;

    fn levels(spot: f64, f: f64, discount: Vec<f64>, payments: Vec<f64>) -> DecodedCarry {
        DecodedCarry {
            spot,
            forward: vec![f; discount.len()],
            discount,
            payments,
        }
    }

    fn futures(forward: f64, discount: Vec<f64>) -> DecodedCarry {
        levels(0., forward, discount, vec![])
    }

    const SPOT_TIMES: [f64; 3] = [0.25, 0.5, 0.75];

    fn bounded(raw: DecodedCarry, monotone: bool) -> Result<DecodedCarry> {
        raw.bounded(None, Some(&SPOT_TIMES), monotone, &[(0.9, 1.); 3])
    }

    #[test]
    fn spot_bounds_check_raw_and_snapped_cash() -> Result<()> {
        let max_h = CarryCurve::caps(SPOT_TIMES[1]).1 * 100.;
        let max_a = CarryCurve::caps(SPOT_TIMES[0]).0 * 100.;
        let cash = |a, b| levels(100., 100., vec![1.; 3], vec![a, b, 0.]);
        let rejects = |raw| assert!(bounded(raw, true).is_err_and(|e| e.kind() == SolverFailure));
        for excess in [0.009, 0.011] {
            let negative = cash(-excess, 0.);
            let cumulative = cash(5., max_h - 5. + excess);
            let mut prepaid = cash(0., 0.);
            prepaid.forward[0] = max_a + excess;
            assert_eq!(bounded(prepaid.clone(), false)?.forward[0], max_a + excess);
            if excess < 0.01 {
                assert_eq!(bounded(negative, true)?.payments[0], 0.);
                assert_eq!(bounded(cumulative, true)?.payments[1], max_h - 5.);
                assert_eq!(bounded(prepaid, true)?.forward[0], max_a);
            } else {
                [negative, cumulative, prepaid]
                    .into_iter()
                    .for_each(rejects);
            }
        }
        assert!(bounded(cash(-0.009, max_h + 0.012), true).is_err());
        assert!(bounded(cash(10.009, max_h - 10. + 0.009), true).is_err());
        // A positive bilinear term df*dd from a feasible linearized step
        // (A + D*df + F*dd <= max_a) is projected rather than rejected, while
        // an actual linearized breach beyond cash_tol still fails.
        let prev_input = OptionChain::new(
            ContractSpec::linear_spot(crate::ExerciseStyle::American),
            0.01,
            SPOT_TIMES
                .into_iter()
                .map(|t| {
                    ExpiryQuotes::new(
                        t,
                        vec![Quote::call(100., 4.9, 5.1), Quote::put(100., 4.9, 5.1)],
                    )
                })
                .collect(),
        );
        let prev_chain = prev_input.prepare()?;
        let base = crate::carry::estimate_carry(&prev_chain, &CarryConfig::default())?;
        let at = base.trial(&prev_chain, 100., vec![100.; 3], vec![0.95; 3], vec![0.; 3])?;
        let df = 5.;
        let dd = (max_a - at.a[0] - at.d[0] * df) / at.f[0];
        let mut bilinear = levels(100., at.f[0] + df, vec![at.d[0] + dd; 3], vec![0.; 3]);
        assert!(bilinear.forward[0] * bilinear.discount[0] > max_a + 0.01);
        let projected =
            bilinear
                .clone()
                .bounded(Some(&at), Some(&SPOT_TIMES), true, &[(0.9, 1.); 3])?;
        assert!((projected.forward[0] * projected.discount[0] - max_a).abs() < 1e-12);
        bilinear.forward[0] += 0.02 / bilinear.discount[0];
        assert!(
            bilinear
                .bounded(Some(&at), Some(&SPOT_TIMES), true, &[(0.9, 1.); 3])
                .is_err_and(|e| e.kind() == SolverFailure)
        );
        for bad in [0., -1., f64::INFINITY, f64::NAN] {
            rejects(levels(bad, 100., vec![1.; 3], vec![0.; 3]));
            rejects(levels(100., bad, vec![1.; 3], vec![0.; 3]));
            rejects(levels(100., 100., vec![bad; 3], vec![0.; 3]));
            if bad != 0. {
                assert!(bounded(levels(100., 100., vec![1.; 3], vec![bad; 3]), true).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn realized_merit_uses_snapped_forward_and_payment() -> Result<()> {
        const TICK: f64 = 0.01;
        let at = levels(100., 100., vec![1.; 3], vec![0.; 3]);
        let mut raw = at.clone();
        let cap = CarryCurve::caps(SPOT_TIMES[0]).0 * at.spot;
        raw.forward[0] = cap + 0.008;
        raw.payments[1] = -0.009;
        let mut qp = Qp::default();
        let mut model = Variables::default();
        let df = model.free(&mut qp, CarryVar::Forward(0), TICK);
        let dh = model.free(&mut qp, CarryVar::Payment(1), 2. * TICK);
        qp.penalty(df + dh, 3.);
        model.regularizer = Some(Box::new(qp.regularizer()));
        let (f, h) = (raw.forward[0] - at.forward[0], raw.payments[1]);
        let x = [f / TICK, h / (2. * TICK)];
        let predicted = 3. * (f + h).powi(2);
        model.evaluate(&x, 0., &at, &bounded(raw, true)?);
        approx::assert_abs_diff_eq!(model.predicted, predicted, epsilon = 1e-12);
        approx::assert_abs_diff_eq!(model.change, 3. * (cap - 100.).powi(2), epsilon = 1e-12);
        Ok(())
    }

    #[test]
    fn decoded_carry_only_snaps_within_one_basis_point() -> Result<()> {
        let decode = |f, a, b, monotone| {
            futures(f, vec![a, b]).bounded(None, None, monotone, &[(0.9, 1.); 2])
        };
        assert_eq!(decode(100., 1.00009, 0.89991, true)?.discount, [1., 0.9]);
        assert_eq!(decode(100., 0.95, 0.95009, true)?.discount, [0.95; 2]);
        assert_eq!(decode(100., 0.95, 0.98, false)?.discount, [0.95, 0.98]);
        for (a, b) in [
            (1.00011, 0.95),
            (0.95, 0.89989),
            (0.95, 0.95011),
            (0.89991, 0.90009),
        ] {
            assert!(decode(100., a, b, true).is_err_and(|e| e.kind() == SolverFailure));
        }
        Ok(())
    }

    #[test]
    fn decoded_carry_requires_finite_positive_levels() {
        let decode = |f, d| futures(f, vec![d]).bounded(None, None, false, &[(0., 1.)]);
        assert!(decode(100., 0.94).is_ok());
        for bad in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(decode(bad, 0.94).is_err());
            assert!(decode(100., bad).is_err());
        }
    }

    #[test]
    fn fixed_discount_and_heterogeneous_bounds() -> Result<()> {
        for fixed in [0.98, 0.985] {
            let mut bounds = [(0.9, 1.), (fixed, fixed), (0.95, 0.99)];
            propagate_bounds(&mut bounds);
            assert_eq!(bounds, [(fixed, 1.), (fixed, fixed), (0.95, fixed)]);
            let raw = futures(100., vec![fixed - 0.00001, fixed, fixed + 0.00001]);
            assert_eq!(raw.bounded(None, None, true, &bounds)?.discount, [fixed; 3]);
        }
        Ok(())
    }

    #[test]
    fn snapped_discount_uses_realized_carry_merit() -> Result<()> {
        let at = [0.98, 0.98];
        let mut qp = Qp::default();
        let mut model = Variables::default();
        let _forward = qp.var();
        for (j, scale) in [1e-4, 2e-4].into_iter().enumerate() {
            let dd = model.free(&mut qp, CarryVar::Discount(j), scale);
            model.metric.push((dd.clone(), 1.));
            qp.penalty(Row::constant(at[j] - 1.) + dd, 1.);
        }
        model.regularizer = Some(Box::new(qp.regularizer()));
        let x = [0., -0.2, 0.25];
        let raw = futures(100., vec![0.97998, 0.98005]);
        let cost = |d: &[f64]| d.iter().map(|v| (1. - v).powi(2)).sum::<f64>();
        let predicted = cost(&raw.discount) - cost(&at);
        let bounded = raw.bounded(None, None, true, &[(0.9, 1.); 2])?;
        let actual = cost(&bounded.discount) - cost(&at);
        assert!(predicted < 0. && actual > 0.);
        model.evaluate(&x, 1., &futures(100., at.to_vec()), &bounded);
        assert!((model.predicted - predicted).abs() < 1e-16);
        assert!((model.change - actual).abs() < 1e-16);
        assert!((model.gradient - 2. * 0.00002_f64.hypot(0.00005)).abs() < 1e-16);
        Ok(())
    }

    #[test]
    fn american_futures_step_improves_repriced_merit() -> Result<()> {
        check_step(StepCase::Merit)
    }

    #[test]
    fn fallback_iv_stays_fixed_under_forward_moves() -> Result<()> {
        check_step(StepCase::CompactSupport)
    }

    #[test]
    fn verify_uses_the_finer_tick_only_for_shared_premium_checks() -> Result<()> {
        check_step(StepCase::MixedTicks(OptionKind::Call))?;
        check_step(StepCase::MixedTicks(OptionKind::Put))?;
        check_step(StepCase::ExcludedCall)
    }

    enum StepCase {
        Merit,
        CompactSupport,
        MixedTicks(OptionKind),
        ExcludedCall,
    }

    fn check_step(case: StepCase) -> Result<()> {
        use crate::ContractSpec;
        use crate::ExerciseStyle::American;
        use crate::ExpiryQuotes;
        use crate::FitConfig;
        use crate::OptionChain;
        use crate::PremiumStyle::Upfront;
        use crate::Quote;
        use crate::QuoteSelection;

        let spec = ContractSpec::linear_futures(American, Upfront);
        let mut quotes = vec![
            Quote::put(90., 1.4, 1.6),
            Quote::put(100., 5.5, 5.7),
            Quote::call(100., 5.5, 5.7),
            Quote::call(110., 1.9, 2.1),
        ];
        let compact_support = matches!(case, StepCase::CompactSupport);
        let mixed = matches!(case, StepCase::MixedTicks(_) | StepCase::ExcludedCall);
        let fine_call = matches!(case, StepCase::MixedTicks(OptionKind::Call));
        let (k, fine) = (97.5, 0.0001);
        if mixed {
            let mut put = Quote::put(k, 4.3, 4.5);
            let mut call = Quote::call(k, 6.76, 6.96);
            call.tick = fine_call.then_some(fine);
            put.tick = (!fine_call).then_some(fine);
            if matches!(case, StepCase::ExcludedCall) {
                // Same-side bids cannot form a parity pair. Only the OTM put is selected.
                put.ask = None;
                call.ask = None;
            }
            quotes.extend([put, call]);
        }
        if compact_support {
            let mut itm = Quote::call(85., 15.9, 16.1);
            itm.tick = Some(0.0001);
            quotes.push(itm);
        }
        let mut expiry = ExpiryQuotes::new(if mixed { 10. } else { 0.5 }, quotes);
        expiry.public_forward = Some(100.);
        let input = OptionChain::new(spec, 0.01, vec![expiry]);
        let chain = input.prepare()?;
        let mut cfg = FitConfig::default();
        cfg.spline.noise_floor_vp = 0.;
        let carry = crate::carry::estimate_carry(&chain, &cfg.carry)?;
        let policy = QuoteSelection::OtmOnly;
        let selected = quotes::selected_rows(&chain, &carry, policy);
        let selection = [ResolvedQuoteSelection::OtmOnly];
        let probe = Probe::fit(&chain, &carry, policy, &cfg.spline, &selection)?;
        let tol = cfg.spline.solver_tol;
        let steps = cfg.american.min_tree_steps;
        let surface = |s, c| Surface::new(s, c, spec, selection.to_vec(), steps, tol);
        let mut solution = probe.solution();
        let fixed = if compact_support {
            // A convex spline with zero call value beyond 1.08 forwards.
            let mut qp = Qp::default();
            let basis = Basis::new(&mut qp, vec![0.92, 0.96, 1., 1.04, 1.08], 2., 2.);
            solution.curves[0] = basis.solve(&vec![0.; qp.num_vars()]);
            carry.d[0]
        } else if mixed {
            0.59
        } else {
            0.9855
        };
        let discount = |d| carry.trial(&chain, carry.s0, vec![100.], vec![d], vec![]);
        let current = surface(solution, if mixed { discount(0.6)? } else { carry.clone() });
        let reliability = chain
            .rows
            .iter()
            .map(|r| if r.kind == OptionKind::Put { 0.5 } else { 1. })
            .collect::<Vec<_>>();
        let mut step = Step {
            spot: None,
            predict: false,
            exhausted: false,
            widespread: false,
            current: &current,
            reliability: &reliability,
            dynamic_weights: None,
            probe: &probe,
            bounds: &[(fixed, fixed)],
            carry: &cfg.carry,
            selected: &selected,
            damping: 0.1,
            scaled: false,
            basis: 0.0,
            basis_active: false,
            funding_prior: None,
            fixed_curve_shift: None,
            model: Variables::default(),
        };
        let mut qp = Qp::default();
        let tick = input.tick / carry.premium_scale(0);
        let basis = Basis::around(&mut qp, current.curve(0), tick, f64::EPSILON.sqrt() * tick);
        let spline_vars = qp.num_vars();
        let mut pending = vec![];
        step.build(&mut qp, std::slice::from_ref(&basis), &mut pending)?;
        if mixed {
            let trial = surface(probe.solution(), discount(fixed)?);
            let before = current.expiry(0).unwrap().pricer();
            let after = trial.expiry(0).unwrap().pricer();
            let delta = |kind| -> Result<_> {
                let price = before.price(kind, k)? - after.price(kind, k)?;
                let old = before.early_exercise_premium(kind, k)?;
                let new = after.early_exercise_premium(kind, k)?;
                Ok((price.abs(), (old - new).abs()))
            };
            let (call, shared) = delta(OptionKind::Call)?;
            let (put, premium) = delta(OptionKind::Put)?;
            // The call price dominates only when the call has the finer tick.
            assert!(call > shared && shared > put.max(premium).max(0.01 * (100. - k)));
            let (_, movement) = step.verify(&trial, &mut TerminalPrices::default())?;
            let expected = if fine_call { call } else { shared };
            approx::assert_abs_diff_eq!(movement, expected / fine, epsilon = 1e-8);
            return Ok(());
        }
        if compact_support {
            let mut x = vec![0.; qp.num_vars()];
            x[spline_vars] = 0.01; // Forward shift in ticks, holding the spline fixed.
            let solution = SplineSolution::new(vec![basis.solve(&x)], &probe.observations);
            let trial = surface(solution, step.decode(&x)?);
            let shift = trial.carry().f[0] - carry.f[0];
            approx::assert_abs_diff_eq!(shift, 0.01 * input.tick, epsilon = 1e-12);
            let quote = step.model.quotes[0]
                .iter()
                .find(|m| m.row.strike == 110.)
                .unwrap();
            let price = |s: &Surface| {
                assert!(!s.exercise_iv_status(0, 110.).1);
                s.expiry(0).unwrap().pricer().price(OptionKind::Call, 110.)
            };
            let (a, b) = (price(&current)?, price(&trial)?);
            assert!(a > 0. && b > 0. && (b - a).abs() > 1e-9);
            approx::assert_abs_diff_eq!(quote.movement.eval(&x), b - a, epsilon = 1e-9);
            return Ok(());
        }
        assert!((fixed - carry.d[0]).abs() > 1e-4);
        for loss in pending {
            loss.expand(&mut qp);
        }
        let (x, _) = qp.solve(tol)?;
        let solution = SplineSolution::new(vec![basis.solve(&x)], &probe.observations);
        let trial = surface(solution, step.decode(&x)?);
        assert_eq!(trial.carry().d[0], fixed);
        // One ATM pair leaves the published discount prior at full strength.
        let radius = (1. - (-0.03_f64).exp()) / 2.;
        let cost = |f: f64, d: f64| {
            1e-6 * ((f - carry.f[0]) / 0.01).powi(2)
                + 0.5 * ((f - 100.) / 0.05).powi(2)
                + 2. * (d - 1.).powi(2)
                + 0.08 * ((d - 1. + radius) / radius).powi(2)
        };
        let regularizer = cost(trial.carry().f[0], fixed) - cost(carry.f[0], carry.d[0]);
        let (change, movement) = step.verify(&trial, &mut TerminalPrices::default())?;
        assert!(step.model.predicted < 0. && change < 0.);
        let before = current.expiry(0).unwrap().pricer();
        let after = trial.expiry(0).unwrap().pricer();
        let (mut largest, mut loss_change) = (0_f64, 0.);
        for (r, weight) in chain.rows.iter().zip(&reliability) {
            let mid = r.raw_spread().unwrap().midpoint().value();
            let loss = |price: f64| {
                let z = (price - mid).abs() / r.tick.hypot(0.1);
                if z <= 1. { z * z / 2. } else { z - 0.5 }
            };
            let a = before.price(r.kind, r.strike)?;
            let b = after.price(r.kind, r.strike)?;
            loss_change += weight * (loss(b) - loss(a));
            let parity = |c: &CarryCurve| c.d[0] * (c.f[0] - r.strike);
            let new = trial.carry();
            largest = largest
                .max((new.f[0] - carry.f[0]).abs() / r.tick)
                .max((parity(new) - parity(&carry)).abs() / r.tick)
                .max((b - a).abs() / r.tick);
            for kind in [OptionKind::Call, OptionKind::Put] {
                let old_eep = before.early_exercise_premium(kind, r.strike)?;
                let new_eep = after.early_exercise_premium(kind, r.strike)?;
                largest = largest.max((new_eep - old_eep).abs() / r.tick);
            }
        }
        assert!((change - regularizer - loss_change).abs() < 1e-8);
        assert!(largest > 0. && (movement - largest).abs() < 1e-8);
        Ok(())
    }

    #[test]
    fn rate_prior_predicted_and_verified_merit_match_huber_deadband() -> Result<()> {
        use crate::ContractSpec;
        use crate::ExerciseStyle::American;
        use crate::ExpiryQuotes;
        use crate::FitConfig;
        use crate::OptionChain;
        use crate::PremiumStyle::Upfront;
        use crate::Quote;
        use crate::QuoteSelection;
        use crate::RatePoint;

        let spec = ContractSpec::linear_futures(American, Upfront);
        let times: [f64; 4] = [0.5, 0.75, 1.0, 1.25];
        let true_rate: f64 = 0.04;
        // Independent binomial rollback for American upfront futures (zero futures drift).
        let binomial = |kind: OptionKind, k: f64, steps: usize| -> f64 {
            const DT: f64 = 1. / 400.;
            let up = (0.25 * DT.sqrt()).exp();
            let p = 1. / (1. + up);
            let disc = (-true_rate * DT).exp();
            let sign = if kind == OptionKind::Call { 1. } else { -1. };
            let mut values = vec![0.; steps + 2];
            for n in (0..=steps).rev() {
                let mut f = 100. * up.powi(-(n as i32));
                for i in 0..=n {
                    let hold = disc * ((1. - p) * values[i] + p * values[i + 1]);
                    values[i] = hold.max(sign * (f - k));
                    f *= up * up;
                }
            }
            values[0]
        };
        let expiries: Vec<_> = [200usize, 300, 400, 500]
            .into_iter()
            .zip(times)
            .map(|(steps, t)| {
                let mut quotes = Vec::new();
                for k in (84..=116).step_by(4).map(f64::from) {
                    let c = binomial(OptionKind::Call, k, steps);
                    let p = binomial(OptionKind::Put, k, steps);
                    quotes.push(if c > 0.015 {
                        Quote::call(k, c - 0.005, c + 0.005)
                    } else {
                        Quote::ask_only(OptionKind::Call, k, c + 0.005)
                    });
                    quotes.push(if p > 0.015 {
                        Quote::put(k, p - 0.005, p + 0.005)
                    } else {
                        Quote::ask_only(OptionKind::Put, k, p + 0.005)
                    });
                }
                let mut e = ExpiryQuotes::new(t, quotes);
                e.delivery = Some("A".into());
                e
            })
            .collect();

        // Check all four regimes:
        // 1. Inside deadband (zero penalty, no basis)
        // 2. Single-expiry +80bp offset (outside deadband, no shared basis)
        // 3. Uniform +200bp offset from basis = 0 (activates shared basis)
        // 4. Uniform +200bp offset starting from nonzero basis = -0.015
        let cases: Vec<(Vec<RatePoint>, f64, bool, bool)> = vec![
            (vec![RatePoint::new(0.5, 0.041)], 0.0, false, true),
            (
                vec![
                    RatePoint::new(0.5, 0.04),
                    RatePoint::new(0.75, 0.04),
                    RatePoint::new(1.0, 0.04),
                    RatePoint::new(1.25, 0.048),
                ],
                0.0,
                false,
                false,
            ),
            (vec![RatePoint::new(0.5, 0.060)], 0.0, true, false),
            (vec![RatePoint::new(0.5, 0.060)], -0.015, true, false),
        ];

        for (rate_curve, init_basis, expect_basis, expect_zero_cost) in cases {
            let mut input = OptionChain::new(spec, 0.01, expiries.clone());
            input.rate_curve = rate_curve;
            let chain = input.prepare()?;
            let mut cfg = FitConfig::default();
            cfg.spline.noise_floor_vp = 0.;
            let carry = crate::carry::estimate_carry(&chain, &cfg.carry)?;
            let at_d = times.iter().map(|&t| (-true_rate * t).exp()).collect();
            let at_carry = carry.trial(&chain, carry.s0, vec![100.; 4], at_d, vec![])?;
            let policy = QuoteSelection::OtmOnly;
            let selected = quotes::selected_rows(&chain, &at_carry, policy);
            let selection = vec![ResolvedQuoteSelection::OtmOnly; 4];
            let probe = Probe::fit(&chain, &at_carry, policy, &cfg.spline, &selection)?;
            let tol = cfg.spline.solver_tol;
            let steps = cfg.american.min_tree_steps;
            let make = |s, c| Surface::new(s, c, spec, selection.clone(), steps, tol);
            let current = make(probe.solution(), at_carry.clone());
            let bounds = times.map(|t| cfg.carry.discount_bounds(spec, t, false));
            let reliability = vec![1.; chain.rows.len()];
            let mut step = Step {
                spot: None,
                predict: false,
                exhausted: false,
                widespread: false,
                current: &current,
                reliability: &reliability,
                dynamic_weights: None,
                probe: &probe,
                bounds: &bounds,
                carry: &cfg.carry,
                selected: &selected,
                damping: 1e-4,
                scaled: false,
                basis: init_basis,
                basis_active: false,
                funding_prior: None,
                fixed_curve_shift: None,
                model: Variables::default(),
            };
            let mut qp = Qp::default();
            let bases = (0..4)
                .map(|j| {
                    let tick = input.tick / at_carry.premium_scale(j);
                    Basis::around(&mut qp, current.curve(j), tick, f64::EPSILON.sqrt() * tick)
                })
                .collect::<Vec<_>>();
            let mut pending = vec![];
            step.build(&mut qp, &bases, &mut pending)?;
            for loss in pending {
                loss.expand(&mut qp);
            }
            assert_eq!(step.model.active_basis, expect_basis);
            let (x, _) = qp.solve(tol)?;
            let curves = bases.iter().map(|b| b.solve(&x)).collect();
            let next_carry = step.decode(&x)?;
            let trial = make(
                SplineSolution::new(curves, &probe.observations),
                next_carry.clone(),
            );
            let predicted_rate_change = step.predicted_rate_change(&x);
            let exact_rate_change = step.exact_rate_change(&next_carry);
            if expect_zero_cost {
                assert_eq!(predicted_rate_change, 0.0);
                assert_eq!(exact_rate_change, 0.0);
            } else {
                assert!(
                    predicted_rate_change.abs() > 1e-9,
                    "expected non-zero funding change, got {predicted_rate_change}"
                );
            }
            if expect_basis {
                assert!(
                    step.model.next_basis < -0.005,
                    "next_basis={}",
                    step.model.next_basis
                );
                // High trust-region damping must shrink the basis move and report
                // a positive KKT gradient without inspecting metric internals.
                let mut high_step = Step {
                    spot: None,
                    predict: false,
                    exhausted: false,
                    widespread: false,
                    current: &current,
                    reliability: &reliability,
                    dynamic_weights: None,
                    probe: &probe,
                    bounds: &bounds,
                    carry: &cfg.carry,
                    selected: &selected,
                    damping: 100.0,
                    scaled: false,
                    basis: init_basis,
                    basis_active: false,
                    funding_prior: None,
                    fixed_curve_shift: None,
                    model: Variables::default(),
                };
                let mut high_qp = Qp::default();
                let high_bases = (0..4)
                    .map(|j| {
                        let tick = input.tick / at_carry.premium_scale(j);
                        Basis::around(
                            &mut high_qp,
                            current.curve(j),
                            tick,
                            f64::EPSILON.sqrt() * tick,
                        )
                    })
                    .collect::<Vec<_>>();
                let mut high_pending = vec![];
                high_step.build(&mut high_qp, &high_bases, &mut high_pending)?;
                for loss in high_pending {
                    loss.expand(&mut high_qp);
                }
                let (x_high, _) = high_qp.solve(tol)?;
                high_step.decode(&x_high)?;
                assert!(
                    (high_step.model.next_basis - init_basis).abs()
                        < 0.5 * (step.model.next_basis - init_basis).abs(),
                    "high damping failed to damp basis_move: low={} high={} init={init_basis}",
                    step.model.next_basis,
                    high_step.model.next_basis
                );
                assert!(high_step.model.gradient > 0.0);
            }

            // Non-circular check on the full QP objective: pin every spline, carry,
            // and basis decision variable to 0 so slacks take their optimal baseline
            // values, and verify `qp(x) - qp(0) == step.model.predicted + damping`.
            // Moving `add_funding` before `qp.regularizer()` would double-count
            // funding in `step.model.predicted` and immediately fail this check.
            let mut qp_zero = qp.clone();
            let zero_vars = step
                .model
                .free_carry
                .iter()
                .map(|&(_, col, _)| col)
                .max()
                .map_or(0, |c| c + 1);
            for col in 0..zero_vars {
                let row = Row::var(col);
                qp_zero.le(row.clone(), Row::constant(0.0));
                qp_zero.le(Row::constant(0.0), row);
            }
            if step.model.active_basis {
                let db = step.model.basis_move.clone();
                qp_zero.le(db.clone(), Row::constant(0.0));
                qp_zero.le(Row::constant(0.0), db);
            }
            let x_zero = qp_zero.solve(tol)?.0;
            let damping_cost: f64 = step
                .model
                .metric
                .iter()
                .map(|(r, w)| step.damping * w * r.eval(&x).powi(2))
                .sum();
            let full_qp_delta = qp.eval_objective(&x) - qp_zero.eval_objective(&x_zero);
            approx::assert_abs_diff_eq!(
                full_qp_delta,
                step.model.predicted + damping_cost,
                epsilon = 1e-7
            );

            // Independently build a funding-only QP using add_funding and compare
            // Clarabel's optimal funding objective at (dd, db) vs at (0, 0) against
            // step.predicted_rate_change(&x) so any factor-of-2 or sign mismatch fails.
            let linear = step.linearize()?;
            let mut fund_step = Step {
                spot: None,
                predict: false,
                exhausted: false,
                widespread: false,
                current: &current,
                reliability: &reliability,
                dynamic_weights: None,
                probe: &probe,
                bounds: &bounds,
                carry: &cfg.carry,
                selected: &selected,
                damping: 0.0,
                scaled: false,
                basis: init_basis,
                basis_active: false,
                funding_prior: None,
                fixed_curve_shift: None,
                model: Variables::default(),
            };
            let mut fund_qp = Qp::default();
            for (j, &f) in at_carry.f.iter().enumerate() {
                let scale = input.tick / f;
                let dd = fund_step
                    .model
                    .free(&mut fund_qp, CarryVar::Discount(j), scale);
                fund_step.model.discounts.push(dd);
            }
            fund_step.add_funding(&mut fund_qp, &linear, None);
            let mut fund_at_zero = fund_qp.clone();
            let mut fund_at_x = fund_qp;
            for (dd_row, step_dd) in fund_step.model.discounts.iter().zip(&step.model.discounts) {
                let target = step_dd.eval(&x);
                fund_at_zero.le(dd_row.clone(), Row::constant(0.0));
                fund_at_zero.le(Row::constant(0.0), dd_row.clone());
                fund_at_x.le(dd_row.clone(), Row::constant(target));
                fund_at_x.le(Row::constant(target), dd_row.clone());
            }
            if fund_step.model.active_basis {
                let db_row = fund_step.model.basis_move.clone();
                let target = step.model.basis_move.eval(&x);
                fund_at_zero.le(db_row.clone(), Row::constant(0.0));
                fund_at_zero.le(Row::constant(0.0), db_row.clone());
                fund_at_x.le(db_row.clone(), Row::constant(target));
                fund_at_x.le(Row::constant(target), db_row);
            }
            let x0 = fund_at_zero.solve(tol)?.0;
            let x1 = fund_at_x.solve(tol)?.0;
            let qp_funding_delta = fund_at_x.eval_objective(&x1) - fund_at_zero.eval_objective(&x0);
            approx::assert_abs_diff_eq!(qp_funding_delta, predicted_rate_change, epsilon = 1e-9);

            // Verify both step.model.predicted (from decode) and verified_change
            // (from verify) actually include the funding term on top of the
            // non-funding regularizer + quote/pair loss decomposition.
            let non_funding_predicted = step.model.regularizer.as_ref().unwrap()(&x)
                + step
                    .model
                    .quotes
                    .iter()
                    .flatten()
                    .map(|m| m.change(m.value + m.movement.eval(&x)))
                    .sum::<f64>()
                + step
                    .model
                    .pairs
                    .iter()
                    .flatten()
                    .map(|p| p.change(p.value + p.movement.eval(&x)))
                    .sum::<f64>();
            approx::assert_abs_diff_eq!(
                step.model.predicted,
                non_funding_predicted + predicted_rate_change,
                epsilon = 1e-12
            );

            let (verified_change, _) = step.verify(&trial, &mut TerminalPrices::default())?;
            let mut non_funding_verified = step.model.change;
            for (j, quotes) in step.model.quotes.iter().enumerate() {
                let pricer = trial.expiry(j).unwrap().pricer();
                let mut repriced = Vec::with_capacity(quotes.len());
                for m in quotes {
                    let price = pricer.price(m.row.kind, m.row.strike)?;
                    repriced.push(price);
                    non_funding_verified += m.change(price);
                }
                for p in &step.model.pairs[j] {
                    non_funding_verified += p.change(repriced[p.call] - repriced[p.put]);
                }
            }
            approx::assert_abs_diff_eq!(
                verified_change,
                non_funding_verified + exact_rate_change,
                epsilon = 1e-10
            );
            approx::assert_abs_diff_eq!(exact_rate_change, predicted_rate_change, epsilon = 1e-5);

            // Once basis activates, latching basis_active = true with a frozen
            // FundingPrior keeps active_basis = true even if basis later crosses
            // 0.0 at a point where discounts agree with the curve (zero votes);
            // the paired negative control (basis_active = false) stays inactive.
            if expect_basis && init_basis == 0.0 {
                let frozen = step.funding_prior().unwrap().clone();
                let curve_d = times
                    .iter()
                    .map(|&t| {
                        let z = step.clamped_curve_rate(0).unwrap();
                        (-z * t).exp()
                    })
                    .collect();
                let agreed_carry = carry.trial(&chain, carry.s0, vec![101.; 4], curve_d, vec![])?;
                let agreed_surface = make(probe.solution(), agreed_carry);
                for basis_active in [false, true] {
                    let mut latch_step = Step {
                        spot: None,
                        predict: false,
                        exhausted: false,
                        widespread: false,
                        current: &agreed_surface,
                        reliability: &reliability,
                        dynamic_weights: None,
                        probe: &probe,
                        bounds: &bounds,
                        carry: &cfg.carry,
                        selected: &selected,
                        damping: 1e-4,
                        scaled: false,
                        basis: 0.0,
                        basis_active,
                        funding_prior: Some(&frozen),
                        fixed_curve_shift: None,
                        model: Variables::default(),
                    };
                    let mut latch_qp = Qp::default();
                    let latch_bases = (0..4)
                        .map(|j| {
                            let tick = input.tick / agreed_surface.carry().premium_scale(j);
                            Basis::around(
                                &mut latch_qp,
                                agreed_surface.curve(j),
                                tick,
                                f64::EPSILON.sqrt() * tick,
                            )
                        })
                        .collect::<Vec<_>>();
                    let mut latch_pending = vec![];
                    latch_step.build(&mut latch_qp, &latch_bases, &mut latch_pending)?;
                    assert_eq!(latch_step.model.active_basis, basis_active);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn single_expiry_outlier_boundary_freezes_funding_prior_and_converges() -> Result<()> {
        use crate::ContractSpec;
        use crate::ExerciseStyle::American;
        use crate::ExpiryQuotes;
        use crate::FitConfig;
        use crate::OptionChain;
        use crate::PremiumStyle::Upfront;
        use crate::Quote;
        use crate::QuoteSelection;
        use crate::RatePoint;

        let spec = ContractSpec::linear_futures(American, Upfront);
        let t = 1.0;
        let true_rate = 0.04;
        let steps = 400usize;
        let binomial = |kind: OptionKind, k: f64| -> f64 {
            let dt = t / steps as f64;
            let up = (0.25 * dt.sqrt()).exp();
            let p = 1. / (1. + up);
            let disc = (-true_rate * dt).exp();
            let sign = if kind == OptionKind::Call { 1. } else { -1. };
            let mut values = vec![0.; steps + 2];
            for n in (0..=steps).rev() {
                let mut f = 100. * up.powi(-(n as i32));
                for i in 0..=n {
                    let hold = disc * ((1. - p) * values[i] + p * values[i + 1]);
                    values[i] = hold.max(sign * (f - k));
                    f *= up * up;
                }
            }
            values[0]
        };

        // Place an outer quote pair right at the `half + 2 * (tick_a + tick_b)`
        // outlier-attenuation boundary under a -200bp shifted curve (where basis
        // stays inactive on a single expiry).
        let tick = 0.01;
        let half = 0.02;
        let boundary = half + 2.0 * (tick + tick);
        let mut quotes = Vec::new();
        for k in [80., 88., 96., 100., 104., 112., 120.] {
            let c = binomial(OptionKind::Call, k);
            let p = binomial(OptionKind::Put, k);
            let shift = if k == 80. { boundary } else { 0.0 };
            quotes.push(Quote::call(k, c + shift - half, c + shift + half));
            quotes.push(Quote::put(k, p - half, p + half));
        }
        let mut input = OptionChain::new(spec, tick, vec![ExpiryQuotes::new(t, quotes)]);
        input.rate_curve = vec![RatePoint::new(t, true_rate - 0.02)];

        // Part 1: Verify the behavioral Lyapunov conservation law across the
        // outlier boundary: unfrozen weights produce a nonzero 2-cycle potential
        // sum `L_A(B) - L_A(A) + L_B(A) - L_B(B)`, whereas reusing the frozen
        // FundingPrior restores exact conservation (`== 0`) and matches the QP
        // funding objective delta.
        let chain = input.prepare()?;
        let cfg = FitConfig {
            quote_selection: QuoteSelection::OtmOnly,
            ..Default::default()
        };
        let (book, raw) = super::super::book::prepare(&chain, &cfg)?;
        let selected = quotes::selected_rows(&book, &raw, cfg.quote_selection);
        let selection = [ResolvedQuoteSelection::OtmOnly];
        let probe = Probe::fit(&book, &raw, cfg.quote_selection, &cfg.spline, &selection)?;
        let tol = cfg.spline.solver_tol;
        let tree_steps = cfg.american.min_tree_steps;
        let make = |s, c| Surface::new(s, c, spec, selection.to_vec(), tree_steps, tol);
        let d0 = (-true_rate * t).exp();
        let carry_below = raw.trial(&book, raw.s0, vec![100.], vec![d0 - 2e-4], vec![])?;
        let carry_above = raw.trial(&book, raw.s0, vec![100.1], vec![d0 + 2e-4], vec![])?;
        let surface_below = make(probe.solution(), carry_below);
        let surface_above = make(probe.solution(), carry_above);
        let bounds = [cfg.carry.discount_bounds(spec, t, false)];
        let reliability: Vec<f64> = book
            .rows
            .iter()
            .map(|r| if r.strike == 80. { 0.25 } else { 1.0 })
            .collect();

        macro_rules! build_step {
            ($surface:expr, $prior:expr) => {{
                let mut step = Step {
                    spot: None,
                    predict: false,
                    exhausted: false,
                    widespread: false,
                    current: $surface,
                    reliability: &reliability,
                    dynamic_weights: None,
                    probe: &probe,
                    bounds: &bounds,
                    carry: &cfg.carry,
                    selected: &selected,
                    damping: 1e-4,
                    scaled: false,
                    basis: 0.0,
                    basis_active: false,
                    funding_prior: $prior,
                    fixed_curve_shift: None,
                    model: Variables::default(),
                };
                let mut qp = Qp::default();
                let base_tick = tick / $surface.carry().premium_scale(0);
                let basis = Basis::around(
                    &mut qp,
                    $surface.curve(0),
                    base_tick,
                    f64::EPSILON.sqrt() * base_tick,
                );
                let mut pending = vec![];
                step.build(&mut qp, std::slice::from_ref(&basis), &mut pending)?;
                for loss in pending {
                    loss.expand(&mut qp);
                }
                assert!(!step.model.active_basis);
                (step, qp)
            }};
        }

        let (step_below, _) = build_step!(&surface_below, None);
        let (step_above_unfrozen, _) = build_step!(&surface_above, None);
        let unfrozen_cycle = step_below.exact_rate_change(surface_above.carry())
            + step_above_unfrozen.exact_rate_change(surface_below.carry());
        assert!(
            unfrozen_cycle.abs() > 1e-6,
            "crossing the outlier boundary without freezing must break potential conservation: \
             cycle={unfrozen_cycle}"
        );

        let frozen = step_below.funding_prior().unwrap().clone();
        let (mut step_above_frozen, qp_frozen) = build_step!(&surface_above, Some(&frozen));
        let frozen_cycle = step_below.exact_rate_change(surface_above.carry())
            + step_above_frozen.exact_rate_change(surface_below.carry());
        approx::assert_abs_diff_eq!(frozen_cycle, 0.0, epsilon = 1e-12);

        // Verify the solved QP funding objective delta matches predicted_rate_change
        // under the frozen FundingPrior.
        let (x, _) = qp_frozen.solve(tol)?;
        step_above_frozen.decode(&x)?;
        let predicted = step_above_frozen.predicted_rate_change(&x);
        let linear = step_above_frozen.linearize()?;
        let mut fund_step = Step {
            spot: None,
            predict: false,
            exhausted: false,
            widespread: false,
            current: &surface_above,
            reliability: &reliability,
            dynamic_weights: None,
            probe: &probe,
            bounds: &bounds,
            carry: &cfg.carry,
            selected: &selected,
            damping: 0.0,
            scaled: false,
            basis: 0.0,
            basis_active: false,
            funding_prior: Some(&frozen),
            fixed_curve_shift: None,
            model: Variables::default(),
        };
        let mut fund_qp = Qp::default();
        let dd = fund_step.model.free(
            &mut fund_qp,
            CarryVar::Discount(0),
            tick / surface_above.carry().f[0],
        );
        fund_step.model.discounts.push(dd.clone());
        fund_step.add_funding(&mut fund_qp, &linear, None);
        let mut fund_at_zero = fund_qp.clone();
        let mut fund_at_x = fund_qp;
        let target = step_above_frozen.model.discounts[0].eval(&x);
        fund_at_zero.le(dd.clone(), Row::constant(0.0));
        fund_at_zero.le(Row::constant(0.0), dd.clone());
        fund_at_x.le(dd.clone(), Row::constant(target));
        fund_at_x.le(Row::constant(target), dd);
        let x0 = fund_at_zero.solve(tol)?.0;
        let x1 = fund_at_x.solve(tol)?.0;
        let qp_funding_delta = fund_at_x.eval_objective(&x1) - fund_at_zero.eval_objective(&x0);
        approx::assert_abs_diff_eq!(qp_funding_delta, predicted, epsilon = 1e-9);

        // Part 2: End-to-end direct fit converges cleanly well within max_iterations
        // and passes audit without 2-cycling.
        let (surface, _, _, passes) =
            super::super::fit(&chain, &book, &raw, &cfg, &selection, None, &mut vec![])?;
        assert!(
            passes <= 20,
            "single-expiry -200bp boundary fit took {passes} iterations"
        );
        let audit = crate::audit_surface(&surface, Some(&input), 1e-4, 0.)?;
        assert!(audit.passed, "{audit:?}");
        Ok(())
    }
}

#[cfg(test)]
mod spot_tests;
