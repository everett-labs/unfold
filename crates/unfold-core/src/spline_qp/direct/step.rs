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

use super::*;
use crate::american::TreeMarket;
use crate::black::norm_cdf;
use crate::carry::CarrySource::JointFit;

struct DecodedCarry {
    forward: f64,
    discount: Vec<f64>,
}
impl DecodedCarry {
    fn bounded(mut self, monotone: bool, bounds: &[(f64, f64)]) -> Result<Self> {
        const TOL: f64 = 1e-4;
        let (mut previous, mut raw_previous) = (1., 1.);
        for (j, d) in self.discount.iter_mut().enumerate() {
            let f = self.forward;
            if !f.is_finite() || f <= 0. || !d.is_finite() || *d <= 0. {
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
        }
        Ok(self)
    }
}

struct QuoteModel<'a> {
    row: &'a crate::chain::Row,
    value: f64,
    premium: f64,
    opposite: Option<(OptionKind, f64)>,
    movement: Row,
    target: f64,
    weight: f64,
    // A bid-only violation is positive below the limit.
    scale: f64,
}

impl QuoteModel<'_> {
    fn change(&self, value: f64) -> f64 {
        let loss = |price: f64| {
            let r = (price - self.target) * self.scale;
            let r = if self.row.raw_spread().is_some() {
                r.abs()
            } else {
                r.max(0.)
            };
            if r <= 1. { 0.5 * r * r } else { r - 0.5 }
        };
        self.weight * (loss(value) - loss(self.value))
    }
}

type Regularizer = Box<dyn Fn(&[f64]) -> f64>;
#[derive(Default)]
pub(super) struct Variables<'a> {
    forward: Row,
    discounts: Vec<Row>,
    free_discounts: Vec<(usize, usize, f64)>, // expiry, QP column, scale
    metric: Vec<(Row, f64)>,
    quotes: Vec<Vec<QuoteModel<'a>>>,
    regularizer: Option<Regularizer>,
    change: f64,
    pub(super) predicted: f64,
    pub(super) gradient: f64,
}

impl Variables<'_> {
    fn evaluate(&mut self, x: &[f64], damping: f64, at: &[f64], carry: &DecodedCarry) {
        let regularizer = self.regularizer.as_ref().unwrap();
        self.change = regularizer(x);
        self.predicted = self.change;
        for m in self.quotes.iter().flatten() {
            self.predicted += m.change(m.value + m.movement.eval(x));
        }
        let metric = self.metric.iter();
        let norm2 = metric.map(|(r, w)| w * r.eval(x).powi(2)).sum::<f64>();
        self.gradient = 2. * damping * norm2.sqrt();

        if self.free_discounts.is_empty() {
            return;
        }
        // Reprice the regularizer at the same physical discounts as the quotes.
        let mut actual = x.to_vec();
        for &(j, column, scale) in &self.free_discounts {
            actual[column] = (carry.discount[j] - at[j]) / scale;
        }
        self.change = regularizer(&actual);
    }
}

impl Step<'_> {
    fn variables(&mut self, qp: &mut Qp) {
        let monotone = !self.carry.allow_negative_rates;
        let chain = self.probe.chain;
        let at = self.current.carry();
        let min_tick = |rows: std::ops::Range<usize>| {
            rows.filter(|&i| self.selected[i])
                .map(|i| chain.rows[i].tick)
                .fold(f64::INFINITY, f64::min)
        };
        let tick = min_tick(0..chain.rows.len());
        // Every expiry in this block refers to the same delivery.
        let evidence = |j: usize| match at.sources()[j] {
            JointFit {
                parity_pairs,
                public_forward_weight,
            } => (parity_pairs, public_forward_weight),
            _ => (0, None),
        };
        let base = self.probe.carry;
        let df = if (0..at.f.len()).all(|j| evidence(j).0 == 0) {
            Row::default()
        } else {
            let df = qp.var() * tick;
            let delta = df.clone() + Row::constant(at.f[0] - base.f[0]);
            qp.penalty(delta.clone() * (1. / tick), 1e-6);
            qp.le(Row::constant(-0.1 * base.f[0]), delta.clone());
            qp.le(delta, Row::constant(0.1 * base.f[0]));
            df
        };
        let (mut prev, mut last_slope, mut time) = (Row::constant(1.), None, 0.);
        for (j, &t) in at.times.iter().enumerate() {
            let f = at.f[j];
            let unit = tick.max(f * 1e-5);
            let (_, weight) = evidence(j);
            if let Some((price, w)) = chain.expiries[j].public_forward.zip(weight) {
                let sigma = tick.max(0.0005 * price);
                let gap = df.clone() + Row::constant(f - price);
                qp.penalty(gap * (1. / sigma), w / 10000.);
            }
            let (lo, hi) = self.bounds[j];
            let dd = if lo == hi && lo == at.d[j] {
                Row::default()
            } else if lo == hi {
                Row::fixed_step(lo - at.d[j])
            } else {
                let scale = tick / f;
                self.model.free_discounts.push((j, qp.num_vars(), scale));
                qp.var() * scale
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
            if let Some(old) = last_slope {
                qp.penalty(slope.clone() - old, 100. * dt);
            }
            let weight = if monotone { 1. / t.max(0.01) } else { 1. };
            qp.penalty(d.clone() - Row::constant(1.), weight);
            // Stabilize short published tenors until several pair spreads
            // resolve the discount across its configured interval.
            let (lo, hi) = self.carry.discount_bounds(chain.spec, t, true);
            let radius = 0.5 * (hi - lo);
            if monotone && chain.expiries[j].public_forward.is_some() && radius > 0. {
                let local_tick = min_tick(chain.expiries[j].rows.clone());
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
            (prev, last_slope, time) = (d, Some(slope), t);
            self.model.metric.push((df.clone() * (1. / unit), 1.));
            self.model.metric.push((dd.clone() * (f / unit), 0.01));
            self.model.discounts.push(dd);
        }
        self.model.forward = df;
    }

    pub(in crate::spline_qp) fn build(
        &mut self,
        qp: &mut Qp,
        bases: &[Basis],
        pending: &mut Vec<PendingLoss>,
    ) -> Result<()> {
        self.variables(qp);
        self.model.regularizer = Some(Box::new(qp.regularizer()));

        let chain = self.probe.chain;
        let at = self.current.carry();
        let market = TreeMarket::new(at, self.current);
        for (j, basis) in bases.iter().enumerate() {
            let (f, t) = (at.f[j], at.times[j]);
            let tangent = market.tangent_for_expiry(j, self.current.default_min_tree_steps);
            let curve = self.current.curve(j);
            let pricer = self.current.expiry(j).unwrap().pricer();
            let mut rows = chain.expiries[j]
                .rows
                .clone()
                .filter(|&i| self.selected[i])
                .map(|i| (&chain.rows[i], self.reliability[i]))
                .collect::<Vec<_>>();
            rows.sort_unstable_by_key(|(r, _)| (r.strike.to_bits(), r.kind == OptionKind::Put));
            let mut result = Vec::with_capacity(rows.len());
            for (r, weight) in rows {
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
                let smile = (basis.call(x) - Row::constant(curve.call(x))) * at.a[j];
                let movement = smile.clone() * slope
                    + self.model.forward.clone() * df
                    + self.model.discounts[j].clone() * dd;
                let (target, half, sign) = match r.raw_spread() {
                    Some(s) => (s.midpoint().value(), s.width() / 2., 1.),
                    None => match r.bid {
                        Some(b) => (b.value(), 0., -1.),
                        None => (r.ask.unwrap().value(), 0., 1.),
                    },
                };
                let floor = self.probe.cfg.noise_floor_vp * 0.01 * vega;
                let noise = r.tick.hypot(half).hypot(floor);
                let unit = r.tick.max(f * 1e-5);
                let radius = if self.scaled { r.tick } else { noise };
                let metric = &mut self.model.metric;
                metric.push((smile * (1. / unit), 0.001));
                metric.push((movement.clone() * (1. / radius), 1.));
                let scale = sign / noise;
                let error = (value - target) * scale;
                let row = movement.clone() * scale + Row::constant(error);
                let (loss, active) = if r.raw_spread().is_some() {
                    qp.penalty(row.clone(), weight / 2.);
                    (PendingLoss::Quadratic { row, weight }, error.abs() > 1.)
                } else {
                    (PendingLoss::Inactive { row, weight }, error > 0.)
                };
                if active {
                    loss.expand(qp);
                } else {
                    pending.push(loss);
                }
                // Price the other right only if it has no selected quote of its own.
                let opposite = if !r.opposite.is_some_and(|i| self.selected[i]) {
                    let kind = match r.kind {
                        OptionKind::Call => OptionKind::Put,
                        OptionKind::Put => OptionKind::Call,
                    };
                    let tree = tangent.tree();
                    let eu = pricer.european_price(kind, k)?;
                    let american = eu + tree.price(kind, k, sigma).premium().value();
                    Some((kind, american.max(tree.floor.value(kind, k)) - eu))
                } else {
                    None
                };
                let model = QuoteModel {
                    row: r,
                    value,
                    premium: value - eu,
                    opposite,
                    movement,
                    target,
                    weight,
                    scale,
                };
                result.push(model);
            }
            self.model.quotes.push(result);
        }
        for (row, w) in &self.model.metric {
            qp.penalty(row.clone(), self.damping * w);
        }
        Ok(())
    }

    pub(in crate::spline_qp) fn decode(&mut self, x: &[f64]) -> Result<CarryCurve> {
        let at = self.current.carry();
        let forward = at.f[0] + self.model.forward.eval(x);
        let shifts = at.d.iter().zip(&self.model.discounts);
        let discount = shifts.map(|(v, r)| v + r.eval(x)).collect();
        let carry = DecodedCarry { forward, discount }
            .bounded(!self.carry.allow_negative_rates, self.bounds)?;
        self.model.evaluate(x, self.damping, &at.d, &carry);
        let f = vec![carry.forward; at.f.len()];
        at.trial(self.probe.chain, at.s0, f, carry.discount, vec![])
    }

    pub(super) fn verify(&self, trial: &Surface, cache: &mut TerminalPrices) -> Result<(f64, f64)> {
        let mut change = self.model.change;
        let mut res = 0_f64;
        let old = self.current.carry();
        let new = trial.carry();
        for (j, quotes) in self.model.quotes.iter().enumerate() {
            let pricer = trial.expiry(j).unwrap().pricer();
            let mut reprice = |kind, k| -> Result<(f64, f64)> {
                let price = pricer.audit_price(kind, k, Some(cache))?.value();
                Ok((price, price - pricer.european_price(kind, k)?))
            };
            let forward = (new.f[j] - old.f[j]).abs();
            for group in quotes.chunk_by(|a, b| a.row.strike == b.row.strike) {
                let k = group[0].row.strike;
                let tick = group
                    .iter()
                    .map(|m| m.row.tick)
                    .fold(f64::INFINITY, f64::min);
                let parity = (new.a[j] - k * new.d[j]) - (old.a[j] - k * old.d[j]);
                let mut movement = forward.max(parity.abs());
                for m in group {
                    let (price, premium) = reprice(m.row.kind, k)?;
                    change += m.change(price);
                    res = res.max((price - m.value).abs() / m.row.tick);
                    movement = movement.max((premium - m.premium).abs());
                    if let Some((kind, before)) = m.opposite {
                        let (_, after) = reprice(kind, k)?;
                        movement = movement.max((after - before).abs());
                    }
                }
                res = res.max(movement / tick);
            }
        }
        Ok((change, res))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoded_carry_only_snaps_within_one_basis_point() -> Result<()> {
        let decode = |forward, a, b, monotone| {
            let discount = vec![a, b];
            DecodedCarry { forward, discount }.bounded(monotone, &[(0.9, 1.); 2])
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
        let decode = |forward, d| {
            let discount = vec![d];
            DecodedCarry { forward, discount }.bounded(false, &[(0., 1.)])
        };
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
            let raw = DecodedCarry {
                forward: 100.,
                discount: vec![fixed - 0.00001, fixed, fixed + 0.00001],
            };
            assert_eq!(raw.bounded(true, &bounds)?.discount, [fixed; 3]);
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
            model.free_discounts.push((j, qp.num_vars(), scale));
            let dd = qp.var() * scale;
            model.metric.push((dd.clone(), 1.));
            qp.penalty(Row::constant(at[j] - 1.) + dd, 1.);
        }
        model.regularizer = Some(Box::new(qp.regularizer()));
        let x = [0., -0.2, 0.25];
        let raw = DecodedCarry {
            forward: 100.,
            discount: vec![0.97998, 0.98005],
        };
        let cost = |d: &[f64]| d.iter().map(|v| (1. - v).powi(2)).sum::<f64>();
        let predicted = cost(&raw.discount) - cost(&at);
        let bounded = raw.bounded(true, &[(0.9, 1.); 2])?;
        let actual = cost(&bounded.discount) - cost(&at);
        assert!(predicted < 0. && actual > 0.);
        model.evaluate(&x, 1., &at, &bounded);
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
        let carry = crate::carry::estimate_carry(&chain, None, &cfg.carry)?;
        let policy = QuoteSelection::OtmOnly;
        let selected = quotes::selected_rows(&chain, &carry, policy);
        let selection = [ResolvedQuoteSelection::OtmOnly];
        let probe = Probe::fit(&chain, &carry, Direct(policy), &cfg.spline, &selection)?;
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
            current: &current,
            reliability: &reliability,
            probe: &probe,
            bounds: &[(fixed, fixed)],
            carry: &cfg.carry,
            selected: &selected,
            damping: 0.1,
            scaled: false,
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
}
