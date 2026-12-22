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

use super::*;
use crate::black::INVERSION_MARGIN;
use crate::prices::NormalizedCall;

// Keep the requested denominator on the ordinary path. Recomputing it
// from the rounded target would change even well-behaved columns.
fn perturb(x: f64, h: f64, lo: f64, hi: f64, allowed: impl Fn(f64) -> bool) -> Option<(f64, f64)> {
    if !x.is_finite() || !(lo..=hi).contains(&x) || !h.is_finite() || h == 0. {
        return None;
    }
    let valid = |y: f64| y.is_finite() && y > 0. && lo <= y && y <= hi && allowed(y);
    let target = x + h;
    if target != x && valid(target) && h.recip().is_finite() {
        return Some((target, h));
    }
    if target == x && x - h == x {
        return None;
    }
    // Prefer a full reverse step, then a shorter move toward the farther
    // bound. An adjacent discount can be the only representable move.
    let farther = if hi - x > x - lo { hi } else { lo };
    [x - h, x.midpoint(farther), farther]
        .into_iter()
        .find(|&y| valid(y) && (y - x).recip().is_finite())
        .map(|y| (y, y - x))
}

fn atm_probe(call: f64, h: f64) -> Option<(f64, f64)> {
    // The inversion margin applies to the shifted clock, not its origin.
    let limit = 1. - INVERSION_MARGIN;
    if call - h.abs() >= limit {
        return None;
    }
    perturb(call, h, 0., 1., |y| y < limit)
}

fn discount_probe(
    d: &[f64],
    j: usize,
    h: f64,
    monotone: bool,
    (mut lo, mut hi): (f64, f64),
) -> Option<(f64, f64)> {
    if monotone {
        if let Some(&next) = d.get(j + 1) {
            lo = lo.max(next);
        }
        hi = hi.min(if j == 0 { 1. } else { d[j - 1] });
    }
    perturb(d[j], h, lo, hi, |_| true)
}

struct DecodedCarry {
    spot: f64,
    forward: Vec<f64>,
    discount: Vec<f64>,
    payment: Vec<f64>,
}

impl DecodedCarry {
    // Permit a basis point of discount or prepaid (relative to spot).
    // Dividend steps are solved in tick units, with a spot-relative floor.
    fn bounded(
        mut self,
        times: &[f64],
        monotone: bool,
        terms: impl Fn(usize) -> ((f64, f64), f64),
    ) -> Result<Self> {
        const TOL: f64 = 1e-4;
        let spot = self.spot;
        if !spot.is_finite() || spot <= 0. {
            bail!(UnfoldError::solver_failure("invalid decoded spot"));
        }
        let mut previous = 1.;
        let mut raw_previous = 1.;
        let mut total = 0.;
        let mut raw_total = 0.;
        for (j, &t) in times.iter().enumerate() {
            let f = self.forward[j];
            let d = self.discount[j];
            if !f.is_finite() || f <= 0. || !d.is_finite() || d <= 0. {
                bail!(UnfoldError::solver_failure(
                    "invalid decoded forward or discount"
                ));
            }
            let ((lo, hi), unit) = terms(j);
            let upper = if monotone { hi.min(previous) } else { hi };
            if lo > upper || d < lo - TOL || d > upper + TOL || monotone && d > raw_previous + TOL {
                bail!(UnfoldError::solver_failure(
                    "decoded discount violated bounds"
                ));
            }
            raw_previous = d;
            previous = d.clamp(lo, upper);
            self.discount[j] = previous;
            let prepaid = f * d;
            let adjusted = f * previous;
            if !prepaid.is_finite() || prepaid <= 0. || !adjusted.is_finite() || adjusted <= 0. {
                bail!(UnfoldError::solver_failure("invalid decoded prepaid"));
            }

            let Some(payment) = self.payment.get_mut(j) else {
                continue;
            };
            let (ac, hc) = CarryCurve::caps(t);
            let pv_tol = TOL * unit.max(1e-6 * spot);
            raw_total += *payment;
            let remaining = hc * spot - total;
            if !payment.is_finite()
                || *payment < -pv_tol
                || raw_total > hc * spot + pv_tol
                || *payment > remaining + pv_tol
            {
                bail!(UnfoldError::solver_failure(
                    "decoded dividend violated bounds"
                ));
            }
            *payment = payment.clamp(0., remaining.max(0.));
            total += *payment;

            // The QP constrains a linearization. Check the actual product
            // both before and after snapping the discount to its bounds.
            if monotone {
                let cap = ac * spot;
                if prepaid.max(adjusted) > cap + TOL * spot {
                    bail!(UnfoldError::solver_failure(
                        "decoded carry violated nonlinear prepaid bound"
                    ));
                }
                self.forward[j] = f.min(cap / previous);
            }
        }
        Ok(self)
    }
}

impl Step<'_> {
    fn discount_bounds(&self, at: &CarryCurve, j: usize) -> (f64, f64) {
        self.cfg.carry.discount_bounds(
            self.chain.spec,
            at.times[j],
            self.chain.expiries[j].public_forward.is_some(),
        )
    }

    // Directional repricing of the actual candidate. One schedule column
    // moves every later exercise opportunity. A clock perturbation leaves
    // the local European price unchanged, so its effect adds to the strike
    // slope without counting the ATM value twice.
    pub(in crate::spline_qp) fn calendar_columns(
        &self,
        trial: &Surface,
        bases: &[Basis],
    ) -> Result<Vec<(Row, Surface)>> {
        let at = trial.carry();
        let bump = self.chain.min_tick() * 0.1;
        let mut columns = Vec::new();
        let mut add =
            |r: &Row, h: f64, s: f64, f: Vec<f64>, d: Vec<f64>, p: Vec<f64>| -> Result<()> {
                if r.has_terms() {
                    let carry = at.trial(self.chain, s, f, d, p)?;
                    columns.push((r.clone() * (1. / h), trial.clone().with_carry(carry)));
                }
                Ok(())
            };
        let p = at.dividend_pv_steps().unwrap().to_vec();
        add(
            &self.vars.spot,
            bump,
            at.s0 + bump,
            at.f.clone(),
            at.d.clone(),
            p.clone(),
        )?;
        for j in 0..at.f.len() {
            let mut f = at.f.clone();
            f[j] += bump;
            add(
                &self.vars.forward[j],
                bump,
                at.s0,
                f,
                at.d.clone(),
                p.clone(),
            )?;
            if let Some((value, h)) = discount_probe(
                &at.d,
                j,
                -bump / at.f[j],
                !self.cfg.carry.allow_negative_rates,
                self.discount_bounds(at, j),
            ) {
                let mut d = at.d.clone();
                d[j] = value;
                add(&self.vars.discount[j], h, at.s0, at.f.clone(), d, p.clone())?;
            }
            let mut payments = p.clone();
            payments[j] += bump;
            add(
                &self.vars.payment[j],
                bump,
                at.s0,
                at.f.clone(),
                at.d.clone(),
                payments,
            )?;
        }
        for (j, b) in bases.iter().enumerate() {
            let call = trial.curve(j).normalized_call(1.).value();
            if let Some((value, h)) = atm_probe(call, bump / at.a[j]) {
                columns.push((
                    b.call(1.) * h.recip(),
                    trial.clone().shift_clock(j, NormalizedCall::new(value)),
                ));
            }
        }
        Ok(columns)
    }
    pub(in crate::spline_qp) fn calendar_move(
        &self,
        i: usize,
        kind: OptionKind,
        k: f64,
    ) -> Option<Row> {
        if !self.scaled {
            return None;
        }
        let leg = |j: usize| {
            let l = self.quotes[j].iter().position(|m| {
                let r = &self.chain.rows[m.i];
                r.strike == k && r.kind == kind
            })?;
            Some(self.moves[j][l].clone())
        };
        Some(leg(i)? - leg(i + 1)?)
    }

    // Apply exactly the same metric in the QP and in its KKT residual.
    // Preserve the original trust penalty for low-confidence rows.
    fn movement_weight(&self, m: &QuoteModel) -> f64 {
        if self.scaled { m.weight.max(1.) } else { 1. }
    }

    // Block Gauss-Newton initializer. Only the carry variables enter
    // Clarabel here. Use the current Huber curvature majorant to avoid
    // growing the program with a slack pair for every listed strike.
    pub(super) fn warm(&mut self, probe: &Probe<'_>) -> Result<(SplineSolution, CarryCurve)> {
        let at = self.current.carry();
        let mut qp = Qp::default();
        self.vars = Variables::new(
            self.polish,
            self.plateau,
            self.chain,
            self.cfg,
            self.base,
            at,
            &mut qp,
        );
        self.quotes = self.chain.map_expiries(|j| self.models(j))?;
        for (j, q) in self.quotes.iter().enumerate() {
            let unit = local_tick(self.chain, j).max(0.0001 * at.f[j]);
            qp.penalty(self.vars.forward[j].clone() * (1. / unit), 0.01);
            qp.penalty(self.vars.discount[j].clone() * (at.f[j] / unit), 0.0001);
            for pair in paired(self.chain, q) {
                let Pair {
                    u,
                    mid,
                    half,
                    noise,
                    weight,
                } = pair;
                let err = q[u].value - q[u + 1].value - mid;
                let movement = q[u].carry.clone() - q[u + 1].carry.clone();
                for (gap, w) in [(err, Pair::CENTER), (err - err.clamp(-half, half), 1.)] {
                    if gap != 0. || w == Pair::CENTER {
                        let row = (movement.clone() + c(gap)) * (1. / noise);
                        qp.penalty(row, 0.5 * w * weight / (gap.abs() / noise).max(1.));
                    }
                }
            }
            for m in q {
                let row = &self.chain.rows[m.i];
                let r = -residual(row, m.value);
                let w = (1. - m.slope).powi(2) * m.weight;
                if w > 0. && r != 0. {
                    qp.penalty(
                        (m.carry.clone() + c(r)) * (1. / m.noise),
                        0.5 * w / (r.abs() / m.noise).max(1.),
                    );
                }
            }
        }
        let x = if qp.num_vars() > 0 {
            qp.solve(self.cfg.spline.solver_tol)?.0
        } else {
            vec![]
        };
        // A warm probe never consumes a joint merit or stationarity estimate.
        let carry = self.trial_carry(&x)?;
        let curves = self.chain.map_expiries(|j| {
            let mut qp = Qp::default();
            let curve = self.current.curve(j);
            let basis = Basis::probe_like(&mut qp, curve);
            basis.regularize(&mut qp, &probe.observations[j].local, 1., LOGNORMAL);
            let mut loss = vec![];
            let q = &self.quotes[j];
            let mut values = vec![];
            for m in q {
                let row = &self.chain.rows[m.i];
                let z = row.strike / at.f[j];
                let v = c(m.value + m.carry.eval(&x))
                    + (basis.call(z) - c(curve.call(z))) * (at.a[j] * m.slope);
                values.push(v.clone());
                if m.weight < 1e-10 || m.slope == 0. {
                    continue;
                }
                let w = m.center;
                if let Some(s) = row.raw_spread() {
                    let r = (v.clone() - c(s.midpoint().value())) * (1. / m.noise);
                    loss.push((r.clone(), w * m.weight));
                    loss.push((r * (-1.), w * m.weight));
                }
                if w < 1. {
                    for (bound, sign) in [(row.bid, -1.), (row.ask, 1.)] {
                        if let Some(b) = bound {
                            loss.push((
                                (v.clone() - c(b.value() - sign * m.inset)) * (sign / m.noise),
                                (1. - w) * m.weight,
                            ));
                        }
                    }
                }
            }
            for pair in paired(self.chain, q) {
                let Pair {
                    u,
                    mid,
                    noise,
                    weight,
                    ..
                } = pair;
                if weight < 1e-10 || q[u].slope == q[u + 1].slope {
                    continue;
                }
                let diff = values[u].clone() - values[u + 1].clone();
                for (limit, sign) in pair.bounds() {
                    loss.push(((diff.clone() - c(limit)) * (sign / noise), weight));
                }
                let r = (diff - c(mid)) * (1. / noise);
                loss.push((r.clone(), weight * Pair::CENTER));
                loss.push((r * (-1.), weight * Pair::CENTER));
            }
            Ok(basis.solve(&qp.probe(loss)?))
        })?;
        Ok((SplineSolution::new(curves, &probe.observations), carry))
    }
    pub(in crate::spline_qp) fn build(
        &mut self,
        qp: &mut Qp,
        bases: &[Basis],
        pending: &mut Vec<PendingLoss>,
    ) -> Result<()> {
        // The last accepted tree is a zero-step predictor for the
        // next trust region. Use a small band in standardized noise units.
        let guard = if qp.coupled { super::quotes::GUARD } else { 0. };
        let at = self.current.carry();
        self.vars = Variables::new(
            self.polish,
            self.plateau,
            self.chain,
            self.cfg,
            self.base,
            at,
            qp,
        );
        self.quotes = self.chain.map_expiries(|j| self.models(j))?;
        self.reg = Some(Box::new(qp.regularizer()));
        let tick = self.chain.min_tick();
        qp.penalty(self.vars.spot.clone() * (1. / tick), self.damping);
        for j in 0..self.quotes.len() {
            let tick = local_tick(self.chain, j).max(at.f[j] * 0.00001);
            qp.penalty(self.vars.forward[j].clone() * (1. / tick), self.damping);
            qp.penalty(self.vars.payment[j].clone() * (1. / tick), self.damping);
            qp.penalty(
                self.vars.discount[j].clone() * (at.f[j] / tick),
                self.damping * 0.01,
            );
        }
        for (j, quotes) in self.quotes.iter().enumerate() {
            let tick = local_tick(self.chain, j).max(at.f[j] * 0.00001);
            let mut moves = vec![];
            for m in quotes {
                let row = &self.chain.rows[m.i];
                let x = row.strike / at.f[j];
                let offset = bases[j].call(x) - c(self.current.curve(j).call(x));
                let smile = offset.clone() * at.a[j];
                let movement = smile * m.slope + m.carry.clone();
                qp.penalty(
                    movement.clone() * (1. / m.noise),
                    self.damping * self.movement_weight(m),
                );
                let shift = offset * (at.a[j] / tick);
                qp.penalty(shift.clone(), self.damping * 0.001);
                self.smile_steps.push(shift);
                let error = |v| (movement.clone() + c(m.value - v)) * (1. / m.noise);
                if let Some((level, sigma)) = m.bridge.filter(|_| !m.censored || self.bridge_active)
                {
                    qp.penalty((movement.clone() + c(m.value - level)) * (1. / sigma), 0.5);
                }
                let weight = m.weight;
                if weight == 0. {
                    moves.push(movement);
                    continue;
                }
                let w = m.center;
                if let Some(s) = row.raw_spread() {
                    let mid = s.midpoint().value();
                    let r = error(mid);
                    let weight = w * weight;
                    qp.penalty(r.clone(), weight / 2.);
                    if (m.value - mid).abs() > (1. - guard) * m.noise {
                        qp.expand(&r, weight)
                    } else {
                        pending.push(PendingLoss::Quadratic { row: r, weight });
                    }
                }
                let weight = (1. - w) * weight;
                if weight > 0. {
                    for (limit, sign) in [(row.bid, -1.), (row.ask, 1.)] {
                        if let Some(v) = limit {
                            let r = error(v.value() - sign * m.inset) * (sign);
                            if sign * (m.value - v.value()) + m.inset > -guard * m.noise {
                                qp.hinge(r, weight);
                            } else {
                                pending.push(PendingLoss::Inactive { row: r, weight });
                            }
                        }
                    }
                }
                moves.push(movement);
            }
            for pair in paired(self.chain, quotes) {
                let Pair {
                    u,
                    mid,
                    noise,
                    weight,
                    ..
                } = pair;
                if weight == 0. {
                    continue;
                }
                let diff = quotes[u].value - quotes[u + 1].value;
                let movement = moves[u].clone() - moves[u + 1].clone();
                for (limit, sign) in pair.bounds() {
                    let row = (movement.clone() + c(diff - limit)) * (sign / noise);
                    if sign * (diff - limit) > -guard * noise {
                        qp.hinge(row, weight);
                    } else {
                        pending.push(PendingLoss::Inactive { row, weight });
                    }
                }
                let weight = weight * Pair::CENTER;
                let row = (movement + c(diff - mid)) * (1. / noise);
                qp.penalty(row.clone(), weight / 2.);
                if (diff - mid).abs() > (1. - guard) * noise {
                    qp.expand(&row, weight)
                } else {
                    pending.push(PendingLoss::Quadratic { row, weight })
                }
            }
            self.moves.push(moves);
        }
        Ok(())
    }
    pub(in crate::spline_qp) fn decode(&mut self, x: &[f64]) -> Result<CarryCurve> {
        self.change = self.reg.as_ref().unwrap()(x);
        self.predicted = self.change;
        // In the trust metric the damping contribution to the first
        // order condition is 2 lambda ||step||. Measure its norm even
        // when the solver has reduced the radius on a rejected trial.
        let mut norm2 = (self.vars.spot.eval(x) / self.chain.min_tick()).powi(2);
        let at = self.current.carry();
        for (j, quotes) in self.quotes.iter().enumerate() {
            let tick = local_tick(self.chain, j).max(at.f[j] * 0.00001);
            norm2 += (self.vars.forward[j].eval(x) / tick).powi(2)
                + (self.vars.payment[j].eval(x) / tick).powi(2)
                + 0.01 * (self.vars.discount[j].eval(x) * at.f[j] / tick).powi(2);
            for (m, r) in quotes.iter().zip(&self.moves[j]) {
                norm2 += (r.eval(x) / m.noise).powi(2) * self.movement_weight(m);
            }
        }
        norm2 += 0.001
            * self
                .smile_steps
                .iter()
                .map(|r| r.eval(x).powi(2))
                .sum::<f64>();
        self.gradient = 2. * self.damping * norm2.sqrt();

        for (quotes, moves) in self.quotes.iter().zip(&self.moves) {
            let delta = |u: usize| moves[u].eval(x);
            for (u, m) in quotes.iter().enumerate() {
                let r = &self.chain.rows[m.i];
                if let Some((level, sigma)) = m.bridge.filter(|_| !m.censored || self.bridge_active)
                {
                    self.predicted += 0.5
                        * ((m.value + delta(u) - level).powi(2) - (m.value - level).powi(2))
                        / sigma.powi(2);
                }
                self.predicted += m.weight
                    * (merit(r, m.value + delta(u), m.noise, m.center, m.inset)
                        - merit(r, m.value, m.noise, m.center, m.inset));
            }
            for pair in paired(self.chain, quotes) {
                let u = pair.u;
                let diff = quotes[u].value - quotes[u + 1].value;
                self.predicted += pair.loss(diff + delta(u) - delta(u + 1)) - pair.loss(diff);
            }
        }
        self.trial_carry(x)
    }

    fn trial_carry(&self, x: &[f64]) -> Result<CarryCurve> {
        let at = self.current.carry();
        let apply = |old: &[f64], rows: &[Row]| {
            old.iter()
                .zip(rows)
                .map(|(v, r)| v + r.eval(x))
                .collect::<Vec<_>>()
        };
        let carry = DecodedCarry {
            spot: at.s0 + self.vars.spot.eval(x),
            forward: apply(&at.f, &self.vars.forward),
            discount: apply(&at.d, &self.vars.discount),
            payment: apply(at.dividend_pv_steps().unwrap_or(&[]), &self.vars.payment),
        }
        .bounded(&at.times, !self.cfg.carry.allow_negative_rates, |j| {
            (self.discount_bounds(at, j), local_tick(self.chain, j))
        })?;
        at.trial(
            self.chain,
            carry.spot,
            carry.forward,
            carry.discount,
            carry.payment,
        )
    }

    pub(super) fn verify(
        &self,
        trial: &Surface,
        cache: &TerminalPrices,
    ) -> Result<(f64, f64, TerminalPrices)> {
        let old = self.current.carry();
        let new = trial.carry();
        let steps = trial.default_min_tree_steps;
        let market = TreeMarket::new(new, trial);
        let batches = self.chain.map_expiries(|j| {
            let mut tree = TerminalTree::new(market.for_expiry(j, steps));
            let pricer = trial.expiry(j).unwrap().pricer();
            let certified = cache.for_scoring(j, steps);
            let shift = if let (Some(a), Some(b)) = (&old.dividends, &new.dividends) {
                let [raw, published] = a.changes(b, j);
                raw.abs().max(published.abs()).max((old.s0 - new.s0).abs())
            } else {
                (old.f[j] - new.f[j]).abs()
            };
            let mut loss = 0.;
            let mut max = 0_f64;
            let previous = self.current.expiry(j).unwrap().pricer();
            for m in &self.quotes[j] {
                let r = &self.chain.rows[m.i];
                let k = r.strike;
                // The calendar cache belongs to this exact trial. Only
                // reuse the contract at the requested resolution.
                let price = if let Some(price) = certified.and_then(|t| t.get(r.kind, k)) {
                    price
                } else {
                    pricer.effective_premium(r.kind, k, &mut tree)?;
                    tree.get(r.kind, k).unwrap()
                }
                .value();
                if let Some((level, sigma)) = m.bridge.filter(|_| !m.censored || self.bridge_active)
                {
                    loss +=
                        0.5 * ((price - level).powi(2) - (m.value - level).powi(2)) / sigma.powi(2);
                }
                loss += m.weight
                    * (merit(r, price, m.noise, m.center, m.inset)
                        - merit(r, m.value, m.noise, m.center, m.inset));
                let parity = |curve: &CarryCurve| curve.a[j] - k * curve.d[j];
                let tick = r
                    .opposite
                    .map_or(r.tick, |i| r.tick.min(self.chain.rows[i].tick));
                let premium = price - pricer.european_price(r.kind, k)?;
                let prior = m.value - previous.european_price(r.kind, k)?;
                if r.opposite.is_none() {
                    let other = if r.kind == OptionKind::Call {
                        OptionKind::Put
                    } else {
                        OptionKind::Call
                    };
                    let delta = pricer.early_exercise_premium(other, k)?
                        - previous.early_exercise_premium(other, k)?;
                    max = max.max(delta.abs() / tick);
                }
                for delta in [
                    shift,
                    parity(new) - parity(old),
                    price - m.value,
                    premium - prior,
                ] {
                    max = max.max(delta.abs() / tick);
                }
            }
            let quotes = &self.quotes[j];
            for pair in paired(self.chain, quotes) {
                let u = pair.u;
                let k = self.chain.rows[quotes[u].i].strike;
                let price = |kind| {
                    tree.get(kind, k)
                        .or_else(|| certified?.get(kind, k))
                        .unwrap()
                        .value()
                };
                let diff = price(OptionKind::Call) - price(OptionKind::Put);
                loss += pair.loss(diff) - pair.loss(quotes[u].value - quotes[u + 1].value);
            }
            Ok((loss, max, tree))
        })?;
        let mut change = self.change;
        let mut max = 0_f64;
        let cache = TerminalPrices::from_trees(
            steps,
            batches.into_iter().map(|(loss, res, tree)| {
                change += loss;
                max = max.max(res);
                tree
            }),
        );
        Ok((change, max, cache))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trial(discount: [f64; 2], payment: [f64; 2]) -> DecodedCarry {
        DecodedCarry {
            spot: 100.,
            forward: vec![100., 99.],
            discount: discount.into(),
            payment: payment.into(),
        }
    }

    fn check(carry: DecodedCarry) -> Result<DecodedCarry> {
        carry.bounded(&[0.5, 1.], true, |_| ((0.9, 1.), 0.01))
    }

    fn rejected(result: Result<DecodedCarry>) {
        assert!(result.is_err_and(|e| e.kind() == crate::ErrorKind::SolverFailure));
    }

    #[test]
    fn decoded_carry_requires_finite_positive_prices_and_finite_payments() {
        let valid = || trial([0.99, 0.98], [1., 2.]);
        for bad in [0., -1., f64::NAN, f64::INFINITY] {
            rejected(check(DecodedCarry {
                spot: bad,
                ..valid()
            }));
            rejected(check(DecodedCarry {
                forward: vec![100., bad],
                ..valid()
            }));
            rejected(check(trial([0.99, bad], [1., 2.])));
        }
        rejected(check(trial([0.99, 0.98], [1., f64::NAN])));
        let carry = check(valid()).unwrap();
        assert_eq!(carry.forward, [100., 99.]);
        assert_eq!(carry.discount, [0.99, 0.98]);
        assert_eq!(carry.payment, [1., 2.]);
    }

    #[test]
    fn discount_corrections_are_bounded_by_both_neighbors_and_rate_limits() {
        let discounts = |d| check(trial(d, [0., 0.]));
        assert_eq!(discounts([1.00005, 0.89995]).unwrap().discount, [1., 0.9]);
        assert_eq!(discounts([0.97, 0.97005]).unwrap().discount, [0.97, 0.97]);
        for d in [
            [1.001, 0.99],
            [0.99, 0.899],
            [0.97, 0.971],
            [0.89995, 0.90009],
        ] {
            rejected(discounts(d));
        }
        // A published future may have a tighter rate cap than its predecessor.
        let spec = crate::ContractSpec::linear_futures(
            crate::ExerciseStyle::American,
            crate::PremiumStyle::Upfront,
        );
        let cfg = crate::carry::CarryConfig::default();
        let times = [0.5, 1.];
        let floor = cfg.discount_bounds(spec, 1., true).0;
        let mixed = |first| {
            DecodedCarry {
                payment: vec![],
                ..trial([first, floor], [0., 0.])
            }
            .bounded(&times, true, |j| {
                (cfg.discount_bounds(spec, times[j], j == 1), 0.01)
            })
        };
        rejected(mixed(floor - 0.00001));
        assert_eq!(mixed(floor).unwrap().discount, [floor, floor]);
    }

    #[test]
    fn dividend_corrections_respect_the_cumulative_budget() {
        let payments = |p| check(trial([0.99, 0.98], p));
        assert_eq!(payments([-5e-7, 2.]).unwrap().payment, [0., 2.]);
        assert_eq!(payments([10., 15. + 5e-7]).unwrap().payment, [10., 15.]);
        rejected(payments([-2e-6, 2.]));
        rejected(payments([10., 15. + 2e-6]));
        rejected(payments([-8e-7, 25. + 1.5e-6]));
        rejected(payments([15. + 8e-7, 10. + 8e-7]));
    }

    #[test]
    fn prepaid_cap_checks_the_product_before_and_after_discount_correction() {
        let cap = 100. * 0.02_f64.exp();
        let candidate = |d, f| DecodedCarry {
            forward: vec![100., f],
            ..trial([1., d], [0., 0.])
        };
        let near = check(candidate(1., cap + 0.005)).unwrap();
        assert_eq!(near.forward, [100., cap]);
        rejected(check(candidate(1.00008, cap + 0.005)));
        rejected(check(candidate(0.89992, (cap + 0.015) / 0.9)));
        let unrestricted = candidate(1., cap + 1.)
            .bounded(&[0.5, 1.], false, |_| ((0.9, 1.05), 0.01))
            .unwrap();
        assert_eq!(unrestricted.forward, [100., cap + 1.]);
    }

    #[test]
    fn ordinary_calendar_columns_recover_the_directional_slope() {
        // A binary step makes the displacement exact in both directions.
        let h = 1. / 65536.;
        for (x, step, probe) in [
            (0.3, h, atm_probe(0.3, h)),
            (0.99, -h, discount_probe(&[0.99], 0, -h, true, (0.9, 1.))),
        ] {
            let (target, signed) = probe.unwrap();
            assert_eq!(target, x + step);
            let inverse = signed.recip();
            assert_eq!(inverse, (target - x).recip());
            let slope = (target * target - x * x) * inverse;
            assert!((slope - (2. * x + step)).abs() < 1e-10);
        }
        assert!(atm_probe(0.5, 1e-30).is_none());
    }

    #[test]
    fn saturated_clock_moves_inward_with_the_actual_negative_scale() {
        let call = 1. - INVERSION_MARGIN / 2.;
        assert!(atm_probe(call, INVERSION_MARGIN / 4.).is_none());
        let (target, h) = atm_probe(call, 1e-4).unwrap();
        assert_eq!(target, call - 1e-4);
        assert!(h < 0.);
        assert_eq!(h, target - call);
        assert!(Surface::usable_iv(1., NormalizedCall::new(target), 0.5).is_some());
    }

    #[test]
    fn discount_probe_respects_the_rate_cap_and_fixed_bounds() {
        let spec = crate::ContractSpec::linear_spot(crate::ExerciseStyle::American);
        let bounds = crate::carry::CarryConfig::default().discount_bounds(spec, 1., false);
        let lo = bounds.0;
        let (target, h) = discount_probe(&[lo], 0, -0.001, true, bounds).unwrap();
        assert_eq!(target, lo + 0.001);
        assert_eq!(h, target - lo);
        assert!(discount_probe(&[lo, lo], 1, -0.001, true, bounds).is_none());
        assert!(discount_probe(&[1.], 0, -0.001, false, (1., 1.)).is_none());
    }

    #[test]
    fn discount_probes_allow_equality_and_scale_bounded_moves() {
        let bounds = (0.9, 1.);
        let discounts = [1., 0.99, 0.99];
        let (target, h) = discount_probe(&discounts, 1, -0.02, true, bounds).unwrap();
        assert!(0.99 < target && target <= 1.);
        assert_eq!(h, target - 0.99);
        assert_eq!(
            discount_probe(&discounts, 1, -0.02, false, bounds),
            Some((0.97, -0.02))
        );
        let adjacent = f64::from_bits(1_f64.to_bits() - 1);
        assert_eq!(
            discount_probe(&[1., 1., adjacent], 1, -0.02, true, bounds),
            Some((adjacent, adjacent - 1.))
        );
        assert_eq!(
            discount_probe(&[1., 0.99], 0, -0.01, true, bounds),
            Some((0.99, -0.01))
        );
    }
}
