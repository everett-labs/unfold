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
    basis: f64,
    basis_active: bool,
    funding_prior: Option<&'a step::FundingPrior>,
    fixed_curve_shift: Option<f64>,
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
    basis: f64,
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
        let (mut fit, passes) = block(probe, cfg, bounds, None, anchor, cuts, make)?;
        fit.surface.quoted_strike_ranges =
            quotes::listed_ranges(fit.surface.carry(), listed, selection);
        return Ok((fit.surface, fit.status, fit.cache, passes));
    }

    // Solve each delivery independently, then restore global maturity order for audit.
    let (mut f, mut d) = (raw.f.clone(), raw.d.clone());
    let mut cache = TerminalPrices::default();
    let mut slices = vec![None; f.len()];
    let (mut status, mut passes) = (SolverStatus::Solved, 0);
    struct SolvedDiscount {
        d: f64,
        lo: f64,
        hi: f64,
    }
    let mut solve_group =
        |indices: &[usize], fixed_curve_shift: Option<f64>| -> Result<Vec<SolvedDiscount>> {
            let local = chain.delivery_block(indices);
            let initial = raw.delivery_block(&local, indices);
            let select = indices.iter().map(|&j| selection[j]).collect::<Vec<_>>();
            let limits: Vec<(f64, f64)> = indices.iter().map(|&j| bounds[j]).collect();
            let probe = Probe::fit(&local, &initial, policy, &cfg.spline, &select)?;
            let build = |s, c| Surface::new(s, c, local.spec, select.clone(), steps, tol);
            let (fit, n) = block(
                probe,
                cfg,
                limits.clone(),
                fixed_curve_shift,
                anchor,
                &mut vec![],
                build,
            )?;
            passes = passes.max(n);
            if fit.status == SolverStatus::AlmostSolved {
                status = fit.status;
            }
            let carry = fit.surface.carry();
            let solved: Vec<SolvedDiscount> = carry
                .d
                .iter()
                .zip(limits)
                .map(|(&dj, (lo, hi))| SolvedDiscount { d: dj, lo, hi })
                .collect();
            for (i, &j) in indices.iter().enumerate() {
                f[j] = carry.f[i];
                d[j] = solved[i].d;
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
            Ok(solved)
        };
    if let Some(curve) = chain.rate_curve.as_ref() {
        let info: Vec<f64> = (0..chain.expiries.len())
            .map(|j| expiry_rate_info(chain, j, raw.d[j]))
            .collect();
        let (well_identified, under_identified): (Vec<_>, Vec<_>) = groups
            .iter()
            .partition(|group| group.expiries().iter().any(|&j| info[j] > 1.0));
        // Pass 1: solve well-identified deliveries first so any parallel rate-curve
        // offset is measured from unbiased American-fitted discounts.
        let mut votes = [0usize; 2];
        let mut gaps = Vec::new();
        for group in well_identified {
            let indices = group.expiries();
            let solved = solve_group(indices, None)?;
            for (&j, s) in indices.iter().zip(solved) {
                if info[j] <= 1.0 || s.d <= s.lo + 1e-7 || s.d >= s.hi - 1e-7 {
                    continue;
                }
                let t = chain.expiries[j].maturity;
                let published = chain.expiries[j].public_forward.is_some();
                let rate_bounds = cfg.carry.rate_bounds(chain.spec, published);
                let z = shifted_curve_rate(curve, t, rate_bounds, 0.0);
                let gap = -s.d.ln() / t - z;
                if gap.abs() > crate::chain::RATE_DEADBAND {
                    votes[usize::from(gap > 0.0)] += 1;
                    gaps.push(gap);
                }
            }
        }
        let chain_shift = if votes[0].max(votes[1]) >= 3 && votes[0].min(votes[1]) == 0 {
            crate::statistics::median(&mut gaps)
        } else {
            0.0
        };
        // Pass 2: anchor under-identified deliveries directly to the shifted curve
        // (including Some(0.0) when Pass 1 agreed with the external curve).
        for group in under_identified {
            solve_group(group.expiries(), Some(chain_shift))?;
        }
    } else {
        for group in groups {
            solve_group(group.expiries(), None)?;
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

// Measure an expiry's discount-rate Fisher information strictly from strike spans
// and spread widths (no C - P midpoints, avoiding American early-exercise bias).
fn expiry_rate_info(chain: &PreparedChain<'_>, j: usize, raw_d: f64) -> f64 {
    let t = chain.expiries[j].maturity;
    let mut s0 = 0.0;
    let mut sk = 0.0;
    let mut obs = Vec::new();
    for p in &chain.pairs[j] {
        let (c, put) = (&chain.rows[p.call], &chain.rows[p.put]);
        let (Some(sc), Some(sp)) = (c.raw_spread(), put.raw_spread()) else {
            continue;
        };
        let lower = sc.bid.value() - sp.ask.value();
        let upper = sc.ask.value() - sp.bid.value();
        if lower > upper {
            continue;
        }
        let noise = (c.tick + put.tick).hypot(0.5 * (upper - lower)).max(1e-12);
        let prec = 1.0 / (noise * noise);
        s0 += prec;
        sk += prec * p.strike;
        obs.push((p.strike, prec));
    }
    if obs.len() < 2 || s0 <= 0.0 {
        return 0.0;
    }
    let k_bar = sk / s0;
    let info_d: f64 = obs
        .iter()
        .map(|&(k, prec)| prec * (k - k_bar).powi(2))
        .sum();
    let dt = t * crate::chain::RATE_DEADBAND * raw_d;
    info_d * dt * dt
}

// Apply an optional parallel shift to a legal-bounds-clamped external zero rate.
// Clamping before shifting keeps Pass 1 shift measurement and Pass 2 / Step
// shifted targets consistent even when the external curve lies outside rate_bounds.
pub(super) fn shifted_curve_rate(
    curve: &crate::chain::PreparedRateCurve,
    t: f64,
    (min_r, max_r): (f64, f64),
    shift: f64,
) -> f64 {
    (curve.zero_rate(t).clamp(min_r, max_r) + shift).clamp(min_r, max_r)
}

fn block(
    probe: Probe<'_>,
    cfg: &FitConfig,
    mut bounds: Vec<(f64, f64)>,
    fixed_curve_shift: Option<f64>,
    anchor: Option<&Surface>,
    cuts: &mut Vec<CalendarCut>,
    make: impl Fn(SplineSolution, CarryCurve) -> Surface,
) -> Result<(Accepted, usize)> {
    let chain = probe.chain;
    // Without parity evidence, pin a published expiry's discount to its
    // initial estimate (or shifted rate curve in Pass 2) within the interval left
    // by earlier deliveries.
    for (j, e) in chain.expiries.iter().enumerate() {
        let paired = chain.pairs[j]
            .iter()
            .any(|p| chain.has_parity_pair(&chain.rows[p.call]));
        if e.public_forward.is_some() && !paired {
            let (lo, hi) = bounds[j];
            let target = match (chain.rate_curve.as_ref(), fixed_curve_shift) {
                (Some(curve), Some(shift)) => {
                    let rate_bounds = cfg.carry.rate_bounds(chain.spec, true);
                    let z = shifted_curve_rate(curve, e.maturity, rate_bounds, shift);
                    (-z * e.maturity).exp()
                }
                _ => probe.carry.d[j],
            };
            let fixed = target.clamp(lo, hi);
            bounds[j] = (fixed, fixed);
            if !cfg.carry.allow_negative_rates {
                propagate_bounds(&mut bounds);
            }
        }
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
            let basis = trust.accepted.as_ref().map_or(0.0, |a| a.basis);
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
                basis,
                basis_active: trust.basis_active,
                funding_prior: trust.funding_prior.as_ref(),
                fixed_curve_shift,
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
    funding_prior: Option<step::FundingPrior>,
    active_basis: bool,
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
                basis: step.model.next_basis,
            },
            funding_prior: step.model.funding_prior.clone(),
            active_basis: step.model.active_basis,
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
    funding_prior: Option<step::FundingPrior>,
    basis_active: bool,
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
            funding_prior: None,
            basis_active: false,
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
            if self.funding_prior.is_none() {
                self.funding_prior = trial.funding_prior;
            }
            self.basis_active |= trial.active_basis;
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

    #[test]
    fn multi_delivery_rate_curve_pass2_exact_inverted_and_extreme() -> Result<()> {
        let spec = ContractSpec::linear_futures(American, Upfront);
        let binomial_expiry = |delivery: &str, level: f64, rate: f64, steps: usize, half: f64| {
            const DT: f64 = 1. / 800.;
            let up = (0.20 * DT.sqrt()).exp();
            let p = 1. / (1. + up);
            let disc = (-rate * DT).exp();
            let mut quotes = Vec::new();
            for k in (-8..=8).map(|i| level + 2. * f64::from(i)) {
                for (kind, sign) in [(OptionKind::Call, 1.), (OptionKind::Put, -1.)] {
                    let mut values = vec![0.; steps + 2];
                    for n in (0..=steps).rev() {
                        let mut f = level * up.powi(-(n as i32));
                        for i in 0..=n {
                            let hold = disc * ((1. - p) * values[i] + p * values[i + 1]);
                            values[i] = hold.max(sign * (f - k));
                            f *= up * up;
                        }
                    }
                    let mid = values[0];
                    quotes.push(if mid > half + 1e-4 {
                        if kind == OptionKind::Call {
                            Quote::call(k, mid - half, mid + half)
                        } else {
                            Quote::put(k, mid - half, mid + half)
                        }
                    } else {
                        Quote::ask_only(kind, k, (mid + half).max(0.01))
                    });
                }
            }
            let mut e = ExpiryQuotes::new(steps as f64 * DT, quotes);
            e.delivery = Some(delivery.into());
            e
        };
        let unpaired_calls = |delivery: &str, level: f64, rate: f64, steps: usize| {
            let mut e = binomial_expiry(delivery, level, rate, steps, 0.05);
            e.quotes.retain(|q| q.kind == OptionKind::Call);
            e.public_forward = Some(level);
            e
        };

        // 1. Pass 2 Some(0.0): exact 5% curve where Pass 1 American trees agree (chain_shift =
        //    0.0); unpaired delivery pins to the 5% curve rather than European-biased
        //    probe.carry.d.
        {
            let mut input = OptionChain::new(
                spec,
                0.01,
                vec![
                    binomial_expiry("A", 100., 0.05, 400, 0.01),
                    binomial_expiry("B", 105., 0.05, 500, 0.01),
                    binomial_expiry("C", 110., 0.05, 600, 0.01),
                    unpaired_calls("U", 115., 0.05, 800),
                ],
            );
            input.rate_curve = vec![
                crate::RatePoint::new(0.5, 0.05),
                crate::RatePoint::new(1.0, 0.05),
            ];
            let (_, surface, _) = fit_book(&input.prepare()?, &otm())?;
            let r_unpaired = surface.carry().zero_rates().unwrap()[3];
            assert!(
                (r_unpaired - 0.05).abs() < 1e-3,
                "Pass 2 Some(0.0) should pin unpaired expiry to 5% curve, got {r_unpaired}"
            );
        }

        // 2. Inverted curve + shift across two unpaired expiries in one delivery: immediate
        //    propagation inside block() prevents lo > hi infeasibility.
        {
            let mut input = OptionChain::new(
                spec,
                0.01,
                vec![
                    binomial_expiry("A", 100., 0.01, 400, 0.01),
                    binomial_expiry("B", 105., 0.01, 500, 0.01),
                    binomial_expiry("C", 110., 0.01, 600, 0.01),
                    unpaired_calls("U", 115., 0.01, 800),
                    unpaired_calls("U", 115., 0.01, 1200),
                ],
            );
            input.rate_curve = vec![
                crate::RatePoint::new(0.5, 0.055),
                crate::RatePoint::new(1.0, 0.055),
                crate::RatePoint::new(1.5, 0.036),
            ];
            let (_, surface, _) = fit_book(&input.prepare()?, &otm())?;
            let d = surface.carry().discount_factors().unwrap();
            assert!(d.windows(2).all(|w| w[0] >= w[1] - 1e-12), "d={d:?}");
            assert!(
                d[3] < d[2] - 1e-3 && (d[4] - d[3]).abs() < 1e-9,
                "inverted second unpaired target must clamp to d[3] < d[2]: d={d:?}"
            );
        }

        // 3. Extreme +50% curve: shifted_curve_rate clamps before shifting so the unpaired delivery
        //    tracks ~2% instead of staying pinned at 6%.
        {
            let published_tight = |delivery: &str, level: f64, steps: usize| {
                let mut e = binomial_expiry(delivery, level, 0.02, steps, 0.01);
                e.public_forward = Some(level);
                e
            };
            let mut input = OptionChain::new(
                spec,
                0.01,
                vec![
                    published_tight("A", 100., 400),
                    published_tight("B", 105., 600),
                    published_tight("C", 110., 800),
                    unpaired_calls("U", 115., 0.02, 1000),
                ],
            );
            input.rate_curve = vec![
                crate::RatePoint::new(0.5, 0.50),
                crate::RatePoint::new(1.25, 0.50),
            ];
            let (_, surface, _) = fit_book(&input.prepare()?, &otm())?;
            let r_unpaired = surface.carry().zero_rates().unwrap()[3];
            assert!(
                (r_unpaired - 0.02).abs() < 0.005,
                "extreme +50% curve should shift clamped cap to ~2%, got {r_unpaired}"
            );
        }

        Ok(())
    }
}
