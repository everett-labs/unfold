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

use seed::Seed;

use super::*;
use crate::statistics::median;

pub(super) fn fit(
    chain: &PreparedChain<'_>,
    raw: &CarryCurve,
    cfg: &FitConfig,
    selection: &[ResolvedQuoteSelection],
    bounds: &[(f64, f64)],
    anchor: Option<&Surface>,
    cuts: &mut Vec<CalendarCut>,
) -> Result<(Accepted, usize)> {
    let mut seed = seed::spot_seed(chain, raw, cfg, bounds)?;
    let saved = cuts.len();
    let mut spent = 0;
    let attempt = |seed: &Seed, restart, cuts: &mut Vec<CalendarCut>, spent: &mut usize| {
        let driver = Driver::new(chain, cfg, selection, seed, bounds, anchor)?;
        let selected = driver.stage(
            DividendMode::Select {
                allowed: &seed.allowed,
                continuous: seed.continuous,
            },
            None,
            restart,
            cuts,
            spent,
        )?;
        if seed.continuous
            || cfg.american.max_iterations - *spent < 2
            || (chain.expiries.len() > 5 && !seed::supported_term(chain, &seed.base))
        {
            return Ok(selected);
        }
        driver.polish(selected, seed.plateau, restart, cuts, spent)
    };
    let result = match attempt(&seed, false, cuts, &mut spent) {
        Err(e) if e.kind() == SolverFailure && cfg.american.max_iterations - spent >= 2 => {
            cuts.truncate(saved);
            let at = &seed.base;
            let mut d = raw.d.clone();
            let mut f = at.f.clone();
            seed::clamp_feasible(
                at.s0,
                &mut f,
                &mut d,
                &at.times,
                bounds,
                !cfg.carry.allow_negative_rates,
            );
            seed.base = raw.trial(chain, at.s0, f, d, at.dividend_pv_steps().unwrap().to_vec())?;
            attempt(&seed, true, cuts, &mut spent)?
        }
        other => other?,
    };
    Ok((result, spent))
}

struct Driver<'a> {
    probe: Probe<'a>,
    pilot: Surface,
    cfg: &'a FitConfig,
    selection: &'a [ResolvedQuoteSelection],
    bounds: &'a [(f64, f64)],
    anchor: Option<&'a Surface>,
    selected: Vec<bool>,
    reliability: Vec<f64>,
}

impl<'a> Driver<'a> {
    fn new(
        chain: &'a PreparedChain<'a>,
        cfg: &'a FitConfig,
        selection: &'a [ResolvedQuoteSelection],
        seed: &'a Seed,
        bounds: &'a [(f64, f64)],
        anchor: Option<&'a Surface>,
    ) -> Result<Self> {
        let base = &seed.base;
        let probe = Probe::fit(
            chain,
            base,
            Direct(cfg.quote_selection),
            &cfg.spline,
            selection,
        )?;
        let pilot = Surface::new(
            probe.solution(),
            base.clone(),
            chain.spec,
            selection.to_vec(),
            cfg.american.min_tree_steps,
            cfg.spline.solver_tol,
        );
        let selected = quotes::selected_rows(chain, base, cfg.quote_selection);
        let reliability = book::reliability(
            chain,
            &cfg.spline,
            &pilot,
            &selected,
            &seed.plateau_expiries,
        )?;
        Ok(Self {
            probe,
            pilot,
            cfg,
            selection,
            bounds,
            anchor,
            selected,
            reliability,
        })
    }

    fn polish(
        &self,
        selected: Accepted,
        plateau: bool,
        mut restart: bool,
        cuts: &mut Vec<CalendarCut>,
        spent: &mut usize,
    ) -> Result<Accepted> {
        let at = selected.surface.carry();
        let mut kept = at.dividend_pv_steps().unwrap().to_vec();
        if kept.len() >= 4 && !self.cfg.carry.allow_negative_rates && !plateau {
            let mut slopes = seed::slopes(at)
                .into_iter()
                .zip(&kept[1..])
                .filter_map(|(s, &v)| (v == 0.).then_some(s))
                .collect::<Vec<_>>();
            if !slopes.is_empty() {
                let drift = median(&mut slopes);
                for (j, v) in kept.iter_mut().enumerate().skip(1) {
                    let dt = at.times[j] - at.times[j - 1];
                    if *v > 0. && at.d[j] * (at.f[j - 1] * (dt * drift).exp() - at.f[j]) < 0.5 * *v
                    {
                        *v = 0.;
                    }
                }
            }
        }
        let mut support = kept
            .into_iter()
            .map(|v| (v > 0.).then_some(v))
            .collect::<Vec<_>>();
        let mut retry = support.len() >= 4
            && support.iter().flatten().count() > 1
            && support[0].is_none()
            && !plateau
            && !self.cfg.carry.allow_negative_rates;
        let mut current = selected;
        loop {
            let mut fit = self.stage(
                DividendMode::Debias(&support),
                Some(current),
                restart,
                cuts,
                spent,
            )?;
            let at = fit.surface.carry();
            let cash = at.dividend_pv_steps().unwrap();
            // A flat discount curve can absorb one of several jumps. Before
            // pruning, retry once from the financing implied by clean windows.
            if retry
                && support
                    .iter()
                    .zip(cash)
                    .any(|(event, &v)| event.is_some() && v == 0.)
            {
                retry = false;
                let mut slopes = seed::slopes(at)
                    .into_iter()
                    .zip(&support[1..])
                    .filter_map(|(s, v)| v.is_none().then_some(s))
                    .collect::<Vec<_>>();
                slopes.push((at.f[0] / at.s0).ln() / at.times[0]);
                let drift = median(&mut slopes).max(0.);
                let mut d = at
                    .times
                    .iter()
                    .map(|t| (-drift * t).exp())
                    .collect::<Vec<_>>();
                let mut f = at.f.clone();
                seed::clamp_feasible(at.s0, &mut f, &mut d, &at.times, self.bounds, true);
                let uncertainty = (0.001 * at.s0).max(4. * self.probe.chain.min_tick());
                let pv = recover_cash(cash, &support, &at.times, at.s0, &f, &d, uncertainty);
                if pv.iter().zip(cash).any(|(&p, &v)| p > 0. && v == 0.) {
                    if self.cfg.american.max_iterations - *spent < 2 {
                        bail!(UnfoldError::solver_failure(
                            "American spot financing retry requires two passes"
                        ));
                    }
                    support = pv.iter().map(|&p| (p > 0.).then_some(p)).collect();
                    // Refit on scaled coordinates after resetting the discount curve.
                    restart = true;
                    let warm = at.trial(self.probe.chain, at.s0, f, d, pv)?;
                    fit.surface = fit.surface.with_carry(warm);
                    current = fit;
                    continue;
                }
            }
            let mut changed = false;
            for (event, &v) in support
                .iter_mut()
                .zip(fit.surface.carry().dividend_pv_steps().unwrap())
            {
                if v == 0. && event.take().is_some() {
                    changed = true;
                }
            }
            if !changed {
                #[cfg(test)]
                assert!(
                    support
                        .iter()
                        .zip(fit.surface.carry().raw_dividend_pv_steps().unwrap())
                        .all(|(event, &v)| event.is_some() || v == 0.)
                );
                return Ok(fit);
            }
            if self.cfg.american.max_iterations - *spent < 2 {
                bail!(UnfoldError::solver_failure(
                    "American spot debias support did not stabilize"
                ));
            }
            current = fit;
        }
    }

    fn stage(
        &self,
        mode: DividendMode<'_>,
        initial: Option<Accepted>,
        restart: bool,
        cuts: &mut Vec<CalendarCut>,
        spent: &mut usize,
    ) -> Result<Accepted> {
        let cfg = self.cfg;
        let budget = cfg.american.max_iterations;
        let tol = cfg.american.tolerance_ticks;
        let n = self.selected.iter().filter(|&&v| v).count() as f64;
        let make = |s, c| {
            Surface::new(
                s,
                c,
                self.probe.chain.spec,
                self.selection.to_vec(),
                cfg.american.min_tree_steps,
                cfg.spline.solver_tol,
            )
        };
        let mut trust = Trust::new(restart && initial.is_none());
        trust.scaled = restart;
        // A warm start can carry cash outside the new support. Require a
        // feasible step on this support before accepting a certificate.
        let start = initial.as_ref().map_or(&self.pilot, |a| &a.surface);
        let mut refresh = true;
        let mut prev_move = f64::INFINITY;
        while *spent < budget {
            if !restart && trust.scaled && trust.damping > 1. / f64::EPSILON.sqrt() {
                break;
            }
            *spent += 1;
            let current = trust.accepted.as_ref().map_or(start, |a| &a.surface);
            let mut step = Step {
                spot: Some(SpotMode { mode, refresh }),
                current,
                reliability: &self.reliability,
                probe: &self.probe,
                bounds: self.bounds,
                carry: &cfg.carry,
                selected: &self.selected,
                damping: trust.damping,
                scaled: trust.scaled,
                model: Default::default(),
            };
            let proposal = self
                .probe
                .program(self.anchor, None, cuts, &make, Some(&mut step));
            let trial = match proposal {
                Err(e) if e.kind() == SolverFailure && *spent < budget && trust.damping < 1. => {
                    refresh = true;
                    trust.dampen();
                    continue;
                }
                result => Trial::verify(&step, result?)?,
            };
            refresh = false;
            let converged = trial.converged(tol, n);
            // Avoid expanding into a reversal near the tree's exercise boundary.
            if trust.rejected == 0
                && trust.damping <= 1e-6
                && prev_move < 10. * tol
                && trial.residual > 2. * prev_move
            {
                trust.floor = trust.floor.max(1e-6);
            }
            prev_move = trial.residual;
            let cautious =
                trust.rejected >= 2 && trial.change <= 0. && trial.change > 0.25 * trial.predicted;
            let damping = trust.damping;
            trust.consider(trial);
            if cautious {
                trust.damping = trust.damping.max(0.9 * damping);
            }
            if trust.checked >= 2 && converged {
                return Ok(trust.accepted.expect("first feasible trial is accepted"));
            }
        }
        bail!(UnfoldError::solver_failure(
            "American spot SQP did not converge"
        ))
    }
}

fn recover_cash(
    cash: &[f64],
    support: &[Option<f64>],
    times: &[f64],
    spot: f64,
    f: &[f64],
    d: &[f64],
    uncertainty: f64,
) -> Vec<f64> {
    // Reserve room for later surviving events before rescuing earlier ones.
    let mut caps = times
        .iter()
        .map(|&t| CarryCurve::caps(t).1 * spot)
        .collect::<Vec<_>>();
    for j in (1..caps.len()).rev() {
        caps[j - 1] = caps[j - 1].min(caps[j] - cash[j]);
    }
    let mut pv = cash.to_vec();
    let mut total = pv[0];
    for j in 1..pv.len() {
        let implied = d[j - 1] * f[j - 1] - d[j] * f[j];
        if support[j].is_some() && cash[j] == 0. && implied > uncertainty {
            pv[j] = implied.min((caps[j] - total).max(0.));
        }
        total += pv[j];
    }
    pv
}

#[cfg(test)]
#[test]
fn financing_retry_reserves_cash_even_when_implied_drop_is_small() {
    let times = [0.1, 0.3, 0.31, 0.5];
    let pv = recover_cash(
        &[0., 0., 0.4, 0.],
        &[None, Some(3.), Some(0.4), None],
        &times,
        100.,
        &[100., 85., 84.95, 83.],
        &[1.; 4],
        0.1,
    );
    assert_eq!(pv[2], 0.4);
    assert_eq!(pv[3], 0.);
    assert!((pv[1] + pv[2] - CarryCurve::caps(times[2]).1 * 100.).abs() < 1e-12);
}
