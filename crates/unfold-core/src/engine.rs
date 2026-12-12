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

//! Fit a single chain with [`unfold`] or [`unfold_with`], or reuse an [`Engine`].

use std::time::Instant;

use exn::bail;
use serde::Deserialize;
use serde::Serialize;

use crate::american::AmericanConfig;
use crate::american::CarryScheduleRef;
use crate::american::american_eep_single;
use crate::american::spot_tree_steps;
use crate::audit::AuditReport;
use crate::audit::audit_surface;
use crate::carry::CarryConfig;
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
use crate::spline_qp::SplineConfig;
use crate::spline_qp::Surface;
use crate::spline_qp::solve_spline_qp;

/// Which quotes to use for surface calibration and quote-fit metrics.
/// Carry estimation still uses available call/put pairs. For American options,
/// the fitted surface affects early exercise premiums used in later carry estimates.
///
/// | Contract | `ContractDefault` | `All` | `OtmOnly` |
/// | --- | --- | --- | --- |
/// | Linear spot | `All` | Allowed | Allowed |
/// | Linear futures | `OtmOnly` | Allowed | Allowed |
/// | Inverse spot | `OtmOnly` | Rejected | Allowed |
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum QuoteSelection {
    /// Choose from the chain's [`ContractSpec`] on each fit.
    #[default]
    ContractDefault,
    /// Consider both ITM and OTM quotes, subject to the usual quality filters.
    All,
    /// Use calls at or above the forward and puts below the forward.
    OtmOnly,
}

impl QuoteSelection {
    fn resolve(self, spec: ContractSpec) -> Result<ResolvedQuoteSelection> {
        Ok(match self {
            Self::ContractDefault if spec.is_futures() || spec.is_inverse() => {
                ResolvedQuoteSelection::OtmOnly
            }
            Self::All if spec.is_inverse() => bail!(UnfoldError::invalid_input(
                "QuoteSelection::All is invalid for inverse settlement. Use ContractDefault or OtmOnly."
            )),
            Self::ContractDefault | Self::All => ResolvedQuoteSelection::All,
            Self::OtmOnly => ResolvedQuoteSelection::OtmOnly,
        })
    }
}

/// Only concrete selections reach the solver and the fitted surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResolvedQuoteSelection {
    All,
    OtmOnly,
}

impl ResolvedQuoteSelection {
    pub(crate) fn includes(self, is_call: bool, moneyness: f64) -> bool {
        self == Self::All || is_call == (moneyness >= 1.0 - 1e-12)
    }
}

/// Configuration for [`unfold_with`] and [`Engine`].
#[derive(Debug, Clone)]
pub struct FitConfig {
    /// Defaults to [`QuoteSelection::ContractDefault`].
    pub quote_selection: QuoteSelection,
    pub carry: CarryConfig,
    pub american: AmericanConfig,
    pub prior: PriorConfig,
    pub spline: SplineConfig,
    pub run_audit: bool,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            quote_selection: QuoteSelection::default(),
            carry: CarryConfig::default(),
            american: AmericanConfig::default(),
            prior: PriorConfig::default(),
            spline: SplineConfig::default(),
            run_audit: true,
        }
    }
}

impl FitConfig {
    /// Validate configuration parameters before running the fitting pipeline.
    pub fn validate(&self) -> Result<()> {
        self.american.validate()?;
        self.carry.validate()?;
        self.prior.validate()?;
        self.spline.validate()
    }
}

/// Complete output of unfolding an option chain.
#[derive(Debug, Clone)]
pub struct Fit {
    pub surface: Surface,
    /// Arbitrage and density audit report, or `None` when `FitConfig::run_audit` is `false`.
    pub audit: Option<AuditReport>,
    pub diagnostics: Diagnostics,
}

/// Runtime and quote-fit diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Diagnostics {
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
    surface: &Surface,
    chain: &OptionChain,
    tol_ticks: f64,
    min_tree_steps: usize,
) -> QuoteFitMetrics {
    let selection = surface.resolved_quote_selection();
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
            surface.american_price_slice_batch(j, &contracts, min_tree_steps)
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

/// Reusable fit configuration. Each fit is independent unless the caller supplies
/// a previous surface to [`Self::fit_anchored`].
#[derive(Debug, Clone, Default)]
pub struct Engine {
    config: FitConfig,
}

impl Engine {
    /// Validate the configuration once. Contract-specific checks run on each fit.
    pub fn new(config: FitConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Borrow the engine's read-only configuration.
    pub fn config(&self) -> &FitConfig {
        &self.config
    }

    /// Fit independently, including the first snapshot of an anchored series.
    pub fn fit(&self, chain: &OptionChain) -> Result<Fit> {
        Self::fit_validated(chain, &self.config, None)
    }

    /// Fit the next snapshot using the previous surface as a reference.
    /// Start with [`Self::fit`] and pass the previous fit's surface on each update.
    /// The engine keeps no history.
    ///
    /// ```
    /// use unfold_core::Engine;
    /// use unfold_core::FitConfig;
    /// # use unfold_core::{Fit, OptionChain, Result};
    /// # fn update(first: OptionChain, next: OptionChain) -> Result<Fit> {
    /// let mut config = FitConfig::default();
    /// config.spline.anchor_weight = 1.0; // Same penalty weight as the default prior.
    /// let engine = Engine::new(config)?;
    ///
    /// let previous = engine.fit(&first)?;
    /// let current = engine.fit_anchored(&next, &previous.surface)?;
    /// # Ok(current)
    /// # }
    /// ```
    ///
    /// The penalty compares normalized call prices at equal moneyness and time to expiry.
    /// Maturities outside the previous surface's range use its nearest endpoint.
    ///
    /// Requires a positive [`SplineConfig::anchor_weight`] and matching [`ContractSpec`].
    /// The caller must supply a surface for the same underlying. Labels are for display only.
    pub fn fit_anchored(&self, chain: &OptionChain, anchor: &Surface) -> Result<Fit> {
        if self.config.spline.anchor_weight == 0.0 {
            bail!(UnfoldError::invalid_input(
                "fit_anchored requires a positive spline.anchor_weight"
            ));
        }
        if chain.spec != anchor.spec() {
            bail!(UnfoldError::invalid_input(
                "the chain and anchor must have the same ContractSpec"
            ));
        }
        Self::fit_validated(chain, &self.config, Some(anchor))
    }

    fn fit_validated(
        input: &OptionChain,
        cfg: &FitConfig,
        anchor: Option<&Surface>,
    ) -> Result<Fit> {
        let chain = &input.prepare()?;
        let name = input.label.as_deref().unwrap_or("option chain");

        let t_start = Instant::now();
        let spec = chain.spec;
        let selection = cfg.quote_selection.resolve(spec)?;

        let mut carry_ms = 0.0;
        let mut prior_ms = 0.0;
        let mut qp_ms = 0.0;
        let mut eep_ms = 0.0;

        // All fitting stages index premiums by the same maturity-sorted row, before filtering.
        let mut premiums: Option<Vec<f64>> = None;

        let is_amer_style = spec.is_american();
        let n_passes = if is_amer_style {
            cfg.american.max_iterations + 1
        } else {
            1
        };

        let compute_eep_for_carry = |carry_cur: &CarryCurve, ref_surf: &Surface| {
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
                            cfg.american.min_tree_steps,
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
                    let eff_steps = spot_tree_steps(cfg.american.min_tree_steps, t_j);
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

        let mut surface_opt: Option<Surface> = None;
        let mut status_str = String::new();
        let mut executed_eep_iters = 0usize;

        for it in 0..n_passes {
            if is_amer_style && it > 0 {
                executed_eep_iters = it;
            }
            let t0 = Instant::now();
            let carry = estimate_carry(chain, premiums.as_deref(), &cfg.carry, true)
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

            let is_final_pass = (it == n_passes - 1)
                || (is_amer_style && it >= 2 && max_delta < cfg.american.premium_tolerance);
            let mut spline_cfg = cfg.spline.clone();
            if !is_final_pass {
                spline_cfg.max_cal_refinements = 0;
            }

            let t0 = Instant::now();
            let (surf, st) = solve_spline_qp(
                chain,
                &carry,
                &prior,
                &spline_cfg,
                selection,
                premiums.as_deref(),
                anchor,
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

        let qfit = evaluate_quote_fit(&surface, input, 1e-4, cfg.american.min_tree_steps);
        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        let diagnostics = Diagnostics {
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

        Ok(Fit {
            surface,
            audit,
            diagnostics,
        })
    }
}

/// Fit an option chain with the default [`FitConfig`].
pub fn unfold(chain: &OptionChain) -> Result<Fit> {
    Engine::default().fit(chain)
}

/// Fit one chain with a borrowed configuration. For repeated fits, [`Engine::new`]
/// validates the configuration once.
pub fn unfold_with(chain: &OptionChain, config: &FitConfig) -> Result<Fit> {
    config.validate()?;
    Engine::fit_validated(chain, config, None)
}
