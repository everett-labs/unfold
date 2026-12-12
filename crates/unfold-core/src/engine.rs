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

//! Unified end-to-end `UnfoldEngine` supporting orthogonal `ContractSpec` dimensions.

use std::time::Instant;

use exn::bail;
use serde::Deserialize;
use serde::Serialize;

use crate::american::CarryScheduleRef;
use crate::american::american_eep_single;
use crate::audit::AuditReport;
use crate::audit::audit_surface;
use crate::carry::CarryCurve;
use crate::carry::estimate_carry;
use crate::chain::ContractSpec;
use crate::chain::OptionChain;
use crate::chain::OptionKind;
use crate::error::Result;
use crate::error::ResultContextExt;
use crate::error::UnfoldError;
use crate::prior::PriorConfig;
use crate::prior::fit_wing_prior;
use crate::spline_qp::SplineQPConfig;
use crate::spline_qp::SplineSurface;
use crate::spline_qp::solve_spline_qp;

/// Which strikes to use for surface calibration and quote-fit metrics.
/// Carry estimation always uses available call/put pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuoteSelection {
    /// Consider both ITM and OTM quotes, subject to the usual quality filters.
    All,
    /// Use calls at or above the forward and puts below the forward.
    OtmOnly,
}

impl QuoteSelection {
    fn default_for(spec: ContractSpec) -> Self {
        if spec.is_futures() || spec.is_inverse() {
            Self::OtmOnly
        } else {
            Self::All
        }
    }

    pub(crate) fn includes(self, is_call: bool, moneyness: f64) -> bool {
        self == Self::All || is_call == (moneyness >= 1.0 - 1e-12)
    }
}

/// Full configuration for `UnfoldEngine`.
#[derive(Debug, Clone)]
pub struct FitConfig {
    /// Defaults to [`QuoteSelection::OtmOnly`] for futures and inverse contracts,
    /// and [`QuoteSelection::All`] for other contracts. Inverse requires OTM only.
    pub quote_selection: Option<QuoteSelection>,
    pub prior: PriorConfig,
    pub qp: SplineQPConfig,
    pub eep_iterations: usize,
    pub eep_tol: f64,
    pub eep_tree_steps: usize,
    pub allow_negative_rates: bool,
    pub max_rate: f64,
    pub run_audit: bool,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            quote_selection: None,
            prior: PriorConfig::default(),
            qp: SplineQPConfig::default(),
            eep_iterations: 3,
            eep_tol: 1e-3,
            eep_tree_steps: 75,
            allow_negative_rates: false,
            max_rate: 0.15,
            run_audit: true,
        }
    }
}

impl FitConfig {
    /// Validate configuration parameters before running the fitting pipeline.
    pub fn validate(&self) -> Result<()> {
        if self.eep_iterations == 0 {
            bail!(UnfoldError::invalid_input(
                "eep_iterations must be at least 1",
            ));
        }
        if self.eep_tree_steps < 2 {
            bail!(UnfoldError::invalid_input(format!(
                "eep_tree_steps must be at least 2, got {}",
                self.eep_tree_steps
            )));
        }
        if !self.eep_tol.is_finite() || self.eep_tol < 0.0 {
            bail!(UnfoldError::invalid_input(format!(
                "eep_tol must be finite and non-negative, got {}",
                self.eep_tol
            )));
        }
        if !self.max_rate.is_finite() || self.max_rate <= 0.0 {
            bail!(UnfoldError::invalid_input(format!(
                "max_rate must be finite and positive, got {}",
                self.max_rate
            )));
        }
        if self.qp.n_grid < 5 {
            bail!(UnfoldError::invalid_input(format!(
                "qp.n_grid must be at least 5, got {}",
                self.qp.n_grid
            )));
        }
        if !self.qp.solver_tol.is_finite() || self.qp.solver_tol <= 0.0 {
            bail!(UnfoldError::invalid_input(format!(
                "qp.solver_tol must be finite and positive, got {}",
                self.qp.solver_tol
            )));
        }
        if self
            .qp
            .left_tail_alpha
            .is_some_and(|a| !a.is_finite() || a <= 1.0)
        {
            bail!(UnfoldError::invalid_input(format!(
                "qp.left_tail_alpha must be finite and > 1.0, got {:?}",
                self.qp.left_tail_alpha
            )));
        }
        if self
            .qp
            .right_tail_lambda
            .is_some_and(|l| !l.is_finite() || l <= 0.0)
        {
            bail!(UnfoldError::invalid_input(format!(
                "qp.right_tail_lambda must be finite and > 0.0, got {:?}",
                self.qp.right_tail_lambda
            )));
        }
        Ok(())
    }
}

/// Complete output of unfolding an option chain.
#[derive(Debug, Clone)]
pub struct UnfoldOutput {
    pub surface: SplineSurface,
    /// Arbitrage and density audit report, or `None` when `FitConfig::run_audit` is `false`.
    pub audit: Option<AuditReport>,
    pub diagnostics: SurfaceDiagnostics,
}

/// Runtime and quote-fit diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurfaceDiagnostics {
    pub total_ms: f64,
    pub carry_ms: f64,
    pub prior_ms: f64,
    pub qp_ms: f64,
    pub eep_ms: f64,
    pub audit_ms: f64,
    pub n_expiries: usize,
    pub n_quotes: usize,
    /// Quotes with both a bid and an ask used to compute the fit metrics.
    pub n_evaluated_quotes: usize,
    pub inside_pct: f64,
    pub within_one_tick_pct: f64,
    pub mean_outside_ticks: f64,
    pub max_outside_ticks: f64,
    pub max_outside_price: f64,
    pub solver_status: String,
    pub eep_iterations: usize,
}

/// Quote-fit evaluation metrics against market bid/ask intervals.
#[derive(Debug, Clone, Copy)]
pub struct QuoteFitMetrics {
    /// Quotes with both a bid and an ask used to compute the fit metrics.
    pub n_evaluated_quotes: usize,
    pub inside_pct: f64,
    pub within_one_tick_pct: f64,
    pub mean_outside_ticks: f64,
    pub max_outside_ticks: f64,
    pub max_outside_price: f64,
}

/// Evaluate bid/ask interval fit against market quotes.
pub fn evaluate_quote_fit(
    surface: &SplineSurface,
    chain: &OptionChain,
    tol_ticks: f64,
    eep_tree_steps: usize,
) -> QuoteFitMetrics {
    let selection = surface.quote_selection();
    let mut vt2: Vec<f64> = Vec::new();
    let mut vp2: Vec<f64> = Vec::new();

    for expiry in &chain.expiries {
        let Ok(j) = surface
            .times()
            .binary_search_by(|t| t.total_cmp(&expiry.maturity))
        else {
            continue;
        };
        let rows = &expiry.quotes;
        let contracts: Vec<_> = rows
            .iter()
            .map(|r| (r.strike, r.kind == OptionKind::Call))
            .collect();
        let model_px = if surface.spec().is_american() {
            surface.american_price_slice_batch(j, &contracts, eep_tree_steps)
        } else {
            contracts
                .iter()
                .map(|&(k, ic)| surface.european_price_slice_scalar(j, k, ic))
                .collect()
        };

        let fj = surface.carry().f[j];
        for (r, px) in rows.iter().zip(model_px) {
            if !selection.includes(r.kind == OptionKind::Call, r.strike / fj) {
                continue;
            }
            let (Some(bid), Some(ask)) = (r.bid, r.ask) else {
                continue;
            };
            let err = (bid - px).max(px - ask).max(0.0);
            vt2.push(err / r.tick.unwrap_or(chain.tick));
            vp2.push(err);
        }
    }

    if vt2.is_empty() {
        return QuoteFitMetrics {
            n_evaluated_quotes: 0,
            inside_pct: 0.0,
            within_one_tick_pct: 0.0,
            mean_outside_ticks: 0.0,
            max_outside_ticks: 0.0,
            max_outside_price: 0.0,
        };
    }

    let n = vt2.len() as f64;
    let inside_cnt = vt2.iter().filter(|&&v| v <= tol_ticks).count() as f64;
    let w1t_cnt = vt2.iter().filter(|&&v| v <= 1.0 + tol_ticks).count() as f64;
    let mean_t = vt2.iter().sum::<f64>() / n;
    let max_t = vt2.iter().copied().fold(0.0_f64, f64::max);
    let max_p = vp2.iter().copied().fold(0.0_f64, f64::max);

    QuoteFitMetrics {
        n_evaluated_quotes: vt2.len(),
        inside_pct: 100.0 * inside_cnt / n,
        within_one_tick_pct: 100.0 * w1t_cnt / n,
        mean_outside_ticks: mean_t,
        max_outside_ticks: max_t,
        max_outside_price: max_p,
    }
}

/// Stateless arbitrage-free option distribution & surface unfolding engine.
#[derive(Debug, Clone)]
pub struct UnfoldEngine {
    pub config: FitConfig,
}

impl Default for UnfoldEngine {
    fn default() -> Self {
        Self::new(FitConfig::default())
    }
}

impl UnfoldEngine {
    pub fn new(config: FitConfig) -> Self {
        Self { config }
    }

    /// Unfold an `OptionChain` into a strictly arbitrage-free `SplineSurface`, `AuditReport`,
    /// and `SurfaceDiagnostics`. Optionally accepts a stateless `prev_surface` anchor for
    /// downstream streaming layers.
    pub fn fit(
        &self,
        chain: &OptionChain,
        prev_surface: Option<&SplineSurface>,
    ) -> Result<UnfoldOutput> {
        let input = chain;
        let chain = &input.prepare()?;
        let name = input.label.as_deref().unwrap_or("option chain");
        self.config.validate()?;

        let t_start = Instant::now();
        let cfg = &self.config;
        let spec = chain.spec;
        let selection = cfg
            .quote_selection
            .unwrap_or_else(|| QuoteSelection::default_for(spec));
        if spec.is_inverse() && selection == QuoteSelection::All {
            bail!(UnfoldError::invalid_input(
                "inverse settlement requires QuoteSelection::OtmOnly"
            ));
        }

        let mut carry_ms = 0.0;
        let mut prior_ms = 0.0;
        let mut qp_ms = 0.0;
        let mut eep_ms = 0.0;

        // All fitting stages index premiums by the same maturity-sorted row, before filtering.
        let mut premiums: Option<Vec<f64>> = None;

        let is_amer_style = spec.is_american();
        let n_passes = if is_amer_style {
            cfg.eep_iterations + 1
        } else {
            1
        };

        let compute_eep_for_carry = |carry_cur: &CarryCurve, ref_surf: &SplineSurface| {
            let mut result = vec![0.0; chain.rows.len()];

            let (tk, dk, atk) = carry_cur.term_schedule();
            let cs_opt = (!spec.is_futures()).then(|| CarryScheduleRef::new(&tk, &dk, &atk));

            let mut start = 0;
            for (j, expiry) in chain.expiries.iter().enumerate() {
                let end = start + expiry.quotes.len();
                let rows = start..end;
                start = end;
                let t_j = carry_cur.times[j];
                if spec.is_futures() {
                    let f_j = carry_cur.f[j];
                    let r_j = carry_cur.r[j];
                    for i in rows {
                        let r = &chain.rows[i];
                        let sig = ref_surf.iv_for_eep_scalar(j, r.k);
                        let (_, _, eep) = american_eep_single(
                            f_j,
                            r.k,
                            t_j,
                            r_j,
                            r_j,
                            sig,
                            r.is_call,
                            cfg.eep_tree_steps,
                            &[],
                            Some(f_j),
                            None,
                            None,
                        );
                        result[i] = eep;
                    }
                } else {
                    let divs = carry_cur.discrete_dividends_up_to(j, 2e-4);
                    let q_use = if !divs.is_empty() && carry_cur.q_cont.len() > j {
                        carry_cur.q_cont[j]
                    } else {
                        carry_cur.q[j]
                    };
                    let eff_steps = if t_j > 1.0 {
                        cfg.eep_tree_steps
                            .max((75.0 * t_j).round().min(150.0) as usize)
                    } else {
                        cfg.eep_tree_steps
                    };
                    let cs = cs_opt.as_ref().unwrap();
                    let var_sched = (j > 0).then(|| ref_surf.atm_var_schedule(j));
                    for i in rows {
                        let r = &chain.rows[i];
                        let sig = ref_surf.iv_for_eep_scalar(j, r.k);
                        let (_, _, eep) = american_eep_single(
                            carry_cur.s0,
                            r.k,
                            t_j,
                            carry_cur.r[j],
                            q_use,
                            sig,
                            r.is_call,
                            eff_steps,
                            &divs,
                            Some(carry_cur.f[j]),
                            Some(cs),
                            var_sched,
                        );
                        result[i] = eep;
                    }
                }
            }
            result
        };

        let mut surface_opt: Option<SplineSurface> = None;
        let mut status_str = String::new();
        let mut executed_eep_iters = 0usize;

        for it in 0..n_passes {
            if is_amer_style && it > 0 {
                executed_eep_iters = it;
            }
            let t0 = Instant::now();
            let carry = estimate_carry(
                chain,
                premiums.as_deref(),
                cfg.allow_negative_rates,
                cfg.max_rate,
                true,
            )
            .with_context(|| format!("carry estimation failed for `{}` (pass {it})", name))?;
            carry_ms += t0.elapsed().as_secs_f64() * 1000.0;

            let max_delta = if let (Some(old), Some(ps)) = (&mut premiums, &surface_opt) {
                let t1 = Instant::now();
                let updated = compute_eep_for_carry(&carry, ps);
                let delta = updated
                    .iter()
                    .zip(old.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                *old = updated;
                eep_ms += t1.elapsed().as_secs_f64() * 1000.0;
                delta
            } else {
                f64::INFINITY
            };

            let t0 = Instant::now();
            let prior = fit_wing_prior(chain, &carry, premiums.as_deref(), &cfg.prior)
                .with_context(|| {
                    format!("wing prior calibration failed for `{}` (pass {it})", name)
                })?;
            prior_ms += t0.elapsed().as_secs_f64() * 1000.0;

            let is_final_pass =
                (it == n_passes - 1) || (is_amer_style && it >= 2 && max_delta < cfg.eep_tol);
            let mut qp_cfg_pass = cfg.qp.clone();
            if !is_final_pass {
                qp_cfg_pass.max_cal_refinements = 0;
            }

            let t0 = Instant::now();
            let (surf, st) = solve_spline_qp(
                chain,
                &carry,
                &prior,
                &qp_cfg_pass,
                selection,
                premiums.as_deref(),
                prev_surface,
            )
            .with_context(|| format!("spline QP solve failed for `{}` (pass {it})", name))?;
            qp_ms += t0.elapsed().as_secs_f64() * 1000.0;
            status_str = st;
            surface_opt = Some(surf);

            if is_amer_style && it == 0 && n_passes > 1 {
                let t1 = Instant::now();
                premiums = Some(compute_eep_for_carry(&carry, surface_opt.as_ref().unwrap()));
                eep_ms += t1.elapsed().as_secs_f64() * 1000.0;
            } else if is_final_pass {
                break;
            }
        }

        let surface = surface_opt.expect("at least one pass executed");

        let t0 = Instant::now();
        let audit = if cfg.run_audit {
            Some(audit_surface(&surface, Some(input), 1e-6, 1e-3))
        } else {
            None
        };
        let audit_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let qfit = evaluate_quote_fit(&surface, input, 1e-4, cfg.eep_tree_steps);
        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        let diagnostics = SurfaceDiagnostics {
            total_ms,
            carry_ms,
            prior_ms,
            qp_ms,
            eep_ms,
            audit_ms,
            n_expiries: surface.n_expiries(),
            n_quotes: chain.rows.len(),
            n_evaluated_quotes: qfit.n_evaluated_quotes,
            inside_pct: qfit.inside_pct,
            within_one_tick_pct: qfit.within_one_tick_pct,
            mean_outside_ticks: qfit.mean_outside_ticks,
            max_outside_ticks: qfit.max_outside_ticks,
            max_outside_price: qfit.max_outside_price,
            solver_status: status_str,
            eep_iterations: executed_eep_iters,
        };

        Ok(UnfoldOutput {
            surface,
            audit,
            diagnostics,
        })
    }
}

/// Minimal one-call entry point: unfold an arbitrage-free probability surface from raw bid/ask
/// quotes.
pub fn unfold(chain: &OptionChain, config: Option<FitConfig>) -> Result<UnfoldOutput> {
    UnfoldEngine::new(config.unwrap_or_default()).fit(chain, None)
}
