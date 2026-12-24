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

mod book;
mod seed;
mod spot;
#[cfg(test)]
mod spot_tests;
mod step;

pub(super) use book::contrast;
pub(crate) use book::prepare;

use super::*;
use crate::ErrorKind::SolverFailure;
use crate::carry::CarryConfig;
use crate::engine::FitConfig;

#[derive(Clone, Copy)]
enum DividendMode<'a> {
    Select {
        allowed: &'a [bool],
        continuous: bool,
    },
    Debias(&'a [Option<f64>]),
}

#[derive(Clone, Copy)]
struct SpotMode<'a> {
    mode: DividendMode<'a>,
    plateau: bool,
    refresh: bool,
}

#[derive(Clone, Copy)]
struct DynamicWeights<'a> {
    contrast: &'a [Vec<book::Contrast>],
    plateau_expiries: &'a [bool],
}

pub(super) struct Step<'a> {
    spot: Option<SpotMode<'a>>,
    pub(super) predict: bool,
    pub(super) exhausted: bool,
    pub(super) widespread: bool,
    pub(super) current: &'a Surface,
    reliability: &'a [f64],
    dynamic_weights: Option<DynamicWeights<'a>>,
    probe: &'a Probe<'a>,
    bounds: &'a [(f64, f64)],
    carry: &'a CarryConfig,
    selected: &'a [bool],
    pub(super) damping: f64,
    scaled: bool,
    model: step::Variables<'a>,
}

// A nonincreasing curve must satisfy every earlier upper and later lower bound.
pub(super) fn propagate_bounds(bounds: &mut [(f64, f64)]) {
    for i in 1..bounds.len() {
        bounds[i].1 = bounds[i].1.min(bounds[i - 1].1);
    }
    for i in (1..bounds.len()).rev() {
        bounds[i - 1].0 = bounds[i - 1].0.max(bounds[i].0);
    }
}

struct Accepted {
    surface: Surface,
    status: SolverStatus,
    cache: TerminalPrices,
}

pub(crate) fn fit(
    listed: &PreparedChain<'_>,
    chain: &PreparedChain<'_>,
    raw: &CarryCurve,
    cfg: &FitConfig,
    selection: &[ResolvedQuoteSelection],
    anchor: Option<&Surface>,
    cuts: &mut Vec<CalendarCut>,
) -> Result<(Surface, SolverStatus, TerminalPrices, usize)> {
    let mut bounds = chain
        .expiries
        .iter()
        .map(|e| {
            cfg.carry
                .discount_bounds(chain.spec, e.maturity, e.public_forward.is_some())
        })
        .collect::<Vec<_>>();
    if !cfg.carry.allow_negative_rates {
        propagate_bounds(&mut bounds);
    }
    let steps = cfg.american.min_tree_steps;
    let tol = cfg.spline.solver_tol;
    let make = |s, c| Surface::new(s, c, chain.spec, selection.to_vec(), steps, tol);
    if !chain.spec.is_futures() {
        let (mut fit, passes) = spot::fit(chain, raw, cfg, selection, &bounds, anchor, cuts)?;
        fit.surface.quoted_strike_ranges =
            quotes::listed_ranges(fit.surface.carry(), listed, selection);
        return Ok((fit.surface, fit.status, fit.cache, passes));
    }
    let policy = cfg.quote_selection;
    let groups = chain.calendar.groups();
    if groups.len() == 1 {
        let probe = Probe::fit(chain, raw, policy, &cfg.spline, selection)?;
        let (mut fit, passes) = block(probe, cfg, bounds, anchor, cuts, make)?;
        fit.surface.quoted_strike_ranges =
            quotes::listed_ranges(fit.surface.carry(), listed, selection);
        return Ok((fit.surface, fit.status, fit.cache, passes));
    }

    // Solve each delivery independently, then restore global maturity order for audit.
    let (mut f, mut d) = (raw.f.clone(), raw.d.clone());
    let mut cache = TerminalPrices::default();
    let mut slices = vec![None; f.len()];
    let (mut status, mut passes) = (SolverStatus::Solved, 0);
    for group in groups {
        let indices = group.expiries();
        let local = chain.delivery_block(indices);
        let initial = raw.delivery_block(&local, indices);
        let select = indices.iter().map(|&j| selection[j]).collect::<Vec<_>>();
        let limits = indices.iter().map(|&j| bounds[j]).collect();
        let probe = Probe::fit(&local, &initial, policy, &cfg.spline, &select)?;
        let build = |s, c| Surface::new(s, c, local.spec, select.clone(), steps, tol);
        let (fit, n) = block(probe, cfg, limits, anchor, &mut vec![], build)?;
        passes = passes.max(n);
        if fit.status == SolverStatus::AlmostSolved {
            status = fit.status;
        }
        let carry = fit.surface.carry();
        for (i, &j) in indices.iter().enumerate() {
            f[j] = carry.f[i];
            d[j] = carry.d[i];
            bounds[j] = (d[j], d[j]);
        }
        if !cfg.carry.allow_negative_rates {
            propagate_bounds(&mut bounds);
        }
        cache.extend_delivery(indices, fit.cache);
        let sol = fit.surface.into_solution();
        for (&j, slice) in indices.iter().zip(sol.curves.into_iter().zip(sol.widths)) {
            slices[j] = Some(slice);
        }
    }
    let carry = raw.trial(chain, raw.s0, f, d, vec![])?;
    let (curves, widths) = slices
        .into_iter()
        .map(|s| s.expect("every expiry belongs to a delivery"))
        .unzip();
    let out = SplineSolution {
        curves,
        widths,
        quoted_strike_ranges: quotes::listed_ranges(&carry, listed, selection),
    };
    Ok((make(out, carry), status, cache, passes))
}

fn block(
    probe: Probe<'_>,
    cfg: &FitConfig,
    mut bounds: Vec<(f64, f64)>,
    anchor: Option<&Surface>,
    cuts: &mut Vec<CalendarCut>,
    make: impl Fn(SplineSolution, CarryCurve) -> Surface,
) -> Result<(Accepted, usize)> {
    let chain = probe.chain;
    // Without parity evidence, pin a published expiry's discount to its
    // initial estimate within the interval left by earlier deliveries.
    for (j, e) in chain.expiries.iter().enumerate() {
        let paired = chain.pairs[j]
            .iter()
            .any(|p| chain.has_parity_pair(&chain.rows[p.call]));
        if e.public_forward.is_some() && !paired {
            let (lo, hi) = bounds[j];
            let fixed = probe.carry.d[j].clamp(lo, hi);
            bounds[j] = (fixed, fixed);
        }
    }
    if !cfg.carry.allow_negative_rates {
        propagate_bounds(&mut bounds);
    }
    let selected = quotes::selected_rows(chain, probe.carry, cfg.quote_selection);
    let pilot = make(probe.solution(), probe.carry.clone());
    let reliability = book::reliability(chain, &cfg.spline, &pilot, &selected, &[])?;
    let tol = cfg.american.tolerance_ticks;
    let n = selected.iter().filter(|&&s| s).count() as f64;
    let budget = cfg.american.max_iterations;
    let saved = cuts.len();
    let mut spent = 0;
    let attempt = |restart, cuts: &mut Vec<CalendarCut>, spent: &mut usize| -> Result<Accepted> {
        let mut trust = Trust::new(restart);
        let mut predict = !restart && !chain.calendar.pairs().is_empty();
        while *spent < budget {
            if !restart && trust.scaled && trust.damping > 1. / f64::EPSILON.sqrt() {
                break;
            }
            *spent += 1;
            let current = trust.accepted.as_ref().map_or(&pilot, |a| &a.surface);
            let mut step = Step {
                spot: None,
                predict,
                exhausted: false,
                widespread: false,
                current,
                reliability: &reliability,
                dynamic_weights: None,
                probe: &probe,
                bounds: &bounds,
                carry: &cfg.carry,
                selected: &selected,
                damping: trust.damping,
                scaled: trust.scaled,
                model: Default::default(),
            };
            let saved_cuts = cuts.len();
            let proposal = probe.program(anchor, cuts, &make, Some(&mut step));
            predict = step.predict;
            let trial = match proposal {
                Err(e) if e.kind() == SolverFailure && *spent < budget && trust.damping < 1. => {
                    cuts.truncate(saved_cuts);
                    predict = false;
                    trust.dampen();
                    continue;
                }
                result => Trial::verify(&step, result?)?,
            };
            // A near-stationary step can raise the repriced loss slightly. It still
            // certifies convergence at the accepted surface even if we reject the step.
            let converged = trial.converged(tol, n);
            trust.consider(trial);
            if trust.checked >= 2 && converged {
                return Ok(trust.accepted.expect("first feasible trial is accepted"));
            }
        }
        bail!(UnfoldError::solver_failure("American SQP did not converge"))
    };
    // Restart from the pilot with tick scaling, retaining the shared pass budget.
    let result = match attempt(false, cuts, &mut spent) {
        Err(e) if e.kind() == SolverFailure && budget - spent >= 2 => {
            cuts.truncate(saved);
            attempt(true, cuts, &mut spent)?
        }
        other => other?,
    };
    Ok((result, spent))
}

struct Trial {
    candidate: Accepted,
    change: f64,
    residual: f64,
    predicted: f64,
    gradient: f64,
}

impl Trial {
    fn verify(
        step: &Step<'_>,
        (surface, status, mut cache): (Surface, SolverStatus, TerminalPrices),
    ) -> Result<Self> {
        let (change, residual) = step.verify(&surface, &mut cache)?;
        let (predicted, gradient) = (step.model.predicted, step.model.gradient);
        if ![change, residual, predicted, gradient]
            .into_iter()
            .all(f64::is_finite)
        {
            bail!(UnfoldError::solver_failure("nonfinite American trial"));
        }
        Ok(Self {
            candidate: Accepted {
                surface,
                status,
                cache,
            },
            change,
            residual,
            predicted,
            gradient,
        })
    }

    fn converged(&self, tol: f64, n: f64) -> bool {
        self.residual < tol
            && self.predicted.abs() <= 0.5 * tol.powi(2) * n
            && self.gradient < tol * n.sqrt()
    }
}

struct Trust {
    accepted: Option<Accepted>,
    damping: f64,
    floor: f64,
    scaled: bool,
    uphill: bool,
    checked: usize,
    rejected: usize,
}

impl Trust {
    fn new(restart: bool) -> Self {
        Self {
            accepted: None,
            damping: if restart { 0.001 } else { 0.00001 },
            floor: 1e-7,
            scaled: restart,
            uphill: false,
            checked: 0,
            rejected: 0,
        }
    }

    fn dampen(&mut self) {
        self.damping = (self.damping * 30.).max(0.001);
    }

    fn consider(&mut self, trial: Trial) {
        self.checked += 1;
        self.scaled |= self.uphill && trial.predicted > 0.;
        self.uphill = trial.predicted > 0.;
        // The pilot may violate calendar constraints. After the first feasible
        // step, require improvement under exact tree repricing.
        if self.accepted.is_none() || trial.change <= 0. {
            self.accepted = Some(trial.candidate);
            self.damping = (self.damping * 0.4).max(self.floor);
        } else {
            self.rejected += 1;
            if self.rejected >= 2 {
                self.floor = self.floor.max(self.damping * 2.);
            }
            self.dampen();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ContractSpec;
    use crate::ExerciseStyle::American;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::PremiumStyle::Upfront;
    use crate::Quote;
    use crate::black::black_price;

    fn fit_book(
        chain: &PreparedChain<'_>,
        cfg: &FitConfig,
    ) -> Result<(CarryCurve, Surface, TerminalPrices)> {
        let (book, raw) = book::prepare(chain, cfg)?;
        let selection = vec![ResolvedQuoteSelection::OtmOnly; chain.expiries.len()];
        let (surface, _, cache, _) = fit(chain, &book, &raw, cfg, &selection, None, &mut vec![])?;
        Ok((raw, surface, cache))
    }

    fn otm() -> FitConfig {
        FitConfig {
            quote_selection: crate::QuoteSelection::OtmOnly,
            ..Default::default()
        }
    }

    #[test]
    fn single_and_interleaved_delivery_fits() -> Result<()> {
        let spec = ContractSpec::linear_futures(American, Upfront);
        let expiry = |t, delivery: &str, f, d| {
            let mut quotes = vec![];
            let wing = (delivery == "A").then_some(80.);
            for k in wing.into_iter().chain([f - 10., f, f + 10.]) {
                let price = |kind| black_price(kind, f, k, t, 0.3, d);
                let (c, p) = (price(OptionKind::Call), price(OptionKind::Put));
                quotes.push(Quote::call(k, c - 0.01, c + 0.01));
                quotes.push(if Some(k) == wing {
                    Quote::ask_only(OptionKind::Put, k, p + 0.01)
                } else {
                    Quote::put(k, p - 0.01, p + 0.01)
                });
            }
            if delivery == "B" {
                // Screening removes this impossible bid, but it was listed as a spread.
                quotes.push(Quote::call(145., 30., 30.02));
            }
            let mut e = ExpiryQuotes::new(t, quotes);
            e.delivery = Some(delivery.into());
            e
        };
        let expiries = vec![
            expiry(0.75, "A", 100., 0.97),
            expiry(0.5, "B", 125., 1.),
            expiry(0.25, "A", 100., 0.99),
        ];
        let single = OptionChain::new(spec, 0.01, vec![expiries[0].clone()]);
        let chain = single.prepare()?;
        // Even a loose tolerance cannot let the first feasible step certify itself.
        let mut cfg = otm();
        cfg.american.tolerance_ticks = 100.;
        let (_, surface, _) = fit_book(&chain, &cfg)?;
        cfg.american.max_iterations = 1;
        assert!(fit_book(&chain, &cfg).is_err_and(|e| e.kind() == SolverFailure));
        let range = surface.expiry(0).unwrap().quoted_strike_range();
        assert_eq!(range, Some((90., 110.)));
        let input = OptionChain::new(spec, 0.01, expiries);
        let chain = input.prepare()?;
        let (raw, surface, cache) = fit_book(&chain, &otm())?;
        assert!(raw.d[0] < raw.d[1]);
        let steps = surface.default_min_tree_steps;
        let carry = surface.carry();
        assert!(carry.d.windows(2).all(|w| w[0] >= w[1]));
        for (j, (f, hi)) in [(100., 110.), (125., 145.), (100., 110.)]
            .into_iter()
            .enumerate()
        {
            assert!((carry.f[j] - f).abs() < 0.01);
            let tree = cache.for_scoring(j, steps).unwrap();
            let expiry = surface.expiry(j).unwrap();
            assert_eq!(expiry.quoted_strike_range(), Some((f - 10., hi)));
            let pricer = expiry.pricer();
            for r in &chain.rows[chain.expiries[j].rows.clone()] {
                let cached = tree.get(r.kind, r.strike).unwrap().value();
                assert_eq!(cached, pricer.price(r.kind, r.strike)?);
            }
        }
        Ok(())
    }

    #[test]
    fn same_side_bids_cannot_unlock_a_published_discount() -> Result<()> {
        let spec = ContractSpec::linear_futures(American, Upfront);
        let discount = |call| -> Result<_> {
            let quotes = vec![
                Quote::call(101., 4.4, 4.6),
                call,
                Quote::bid_only(OptionKind::Put, 110., 11.),
            ];
            let mut e = ExpiryQuotes::new(0.5, quotes);
            e.public_forward = Some(100.);
            let input = OptionChain::new(spec, 0.01, vec![e]);
            let (raw, surface, _) = fit_book(&input.prepare()?, &otm())?;
            Ok((raw.d[0], surface.carry().d[0]))
        };
        let (seed, fitted) = discount(Quote::bid_only(OptionKind::Call, 110., 1.2))?;
        assert_eq!(fitted, seed);
        let (seed, fitted) = discount(Quote::call(110., 1.2, 1.21))?;
        let parity = (11. - 1.21) / (110. - 100.);
        assert!((fitted - parity).abs() < (seed - parity).abs());
        Ok(())
    }
}
