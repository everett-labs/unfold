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

mod diagnostics;

use std::time::Instant;

pub use diagnostics::Diagnostics;
pub use diagnostics::QuoteFitMetrics;
pub use diagnostics::SolverStatus;
pub use diagnostics::Timing;
use exn::bail;

use crate::american::AmericanConfig;
use crate::american::american_eep_single;
use crate::american::spot_tree_steps;
use crate::audit::AuditReport;
use crate::audit::audit_validated;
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
use crate::validation::non_negative;

/// Which quotes to use for surface calibration and quote-fit metrics.
///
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

/// Settings shared by [`unfold_with`] and [`Engine`].
///
/// To use at least 300 tree steps for every American option in a chain,
/// change one field on the default configuration.
///
/// ```
/// # fn example(chain: unfold_core::OptionChain) -> unfold_core::Result<()> {
/// use unfold_core::FitConfig;
/// use unfold_core::unfold_with;
///
/// let mut config = FitConfig::default();
/// config.american.min_tree_steps = 300;
/// let fit = unfold_with(&chain, &config)?;
/// # Ok(())
/// # }
/// ```
///
/// To change the tree size only when repricing, use
/// [`Pricer::with_min_tree_steps`](crate::Pricer::with_min_tree_steps).
#[derive(Debug, Clone)]
pub struct FitConfig {
    /// Quotes used for fitting and scoring. Defaults to [`QuoteSelection::ContractDefault`].
    pub quote_selection: QuoteSelection,
    /// Interest rate bounds for estimating forwards and discount factors.
    pub carry: CarryConfig,
    /// Tree size and stopping criteria for early exercise premium updates.
    pub american: AmericanConfig,
    /// Reference volatility smile used where quotes are sparse.
    pub prior: PriorConfig,
    /// Quote penalties, surface smoothness and the weight of a previous fit.
    pub spline: SplineConfig,
    /// Run [`audit_surface`](crate::audit_surface) after fitting. Defaults to `true`. Quote errors are
    /// measured even when the audit is disabled.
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
    /// Check all four stages. Compatibility with the chain's [`ContractSpec`]
    /// is checked when fitting.
    pub fn validate(&self) -> Result<()> {
        self.american.validate()?;
        self.carry.validate()?;
        self.prior.validate()?;
        self.spline.validate()
    }
}

/// The fitted surface, quote diagnostics and optional audit.
///
/// A successful fit can still fail an audit. Check [`AuditReport::passed`] for
/// shape, distribution and calendar violations, and [`Diagnostics::quote_fit`]
/// for distance to observed spreads.
#[derive(Debug, Clone)]
pub struct Fit {
    /// Query prices, implied volatility and distributions via [`Surface::expiries`].
    pub surface: Surface,
    /// Checks on the fitted surface. `None` when [`FitConfig::run_audit`] is `false`.
    pub audit: Option<AuditReport>,
    /// Quote errors, solver status, iteration counts and elapsed times.
    pub diagnostics: Diagnostics,
}

/// Measure how far fitted prices fall outside quoted spreads.
///
/// Use [`Diagnostics::quote_fit`] for the original fit. Call this function to
/// score another snapshot of the same contracts or change the tolerance.
/// Measure both snapshots' maturities from the same valuation time. A tolerance
/// of `1e-12` years absorbs rounding. Other maturities are skipped without interpolation.
/// Only quotes with both a bid and an ask count, subject to [`Surface::quote_selection`].
/// Each quote uses its own tick or the chain default.
///
/// `tol_ticks` adds slack to the two percentages only. The fit uses `1e-4`.
///
/// # Errors
///
/// Returns [`InsufficientQuotes`](crate::ErrorKind::InsufficientQuotes) if no spreads
/// qualify. Rejects invalid chains, mismatched contract conventions, ambiguous
/// maturity matches, negative or non-finite tolerances and pricing errors.
pub fn evaluate_quote_fit(
    surface: &Surface,
    chain: &OptionChain,
    tol_ticks: f64,
) -> Result<QuoteFitMetrics> {
    non_negative("tol_ticks", tol_ticks)?;
    chain.validate_for(surface.spec())?;
    evaluate_validated(surface, chain, tol_ticks)
}

fn evaluate_validated(
    surface: &Surface,
    chain: &OptionChain,
    tol_ticks: f64,
) -> Result<QuoteFitMetrics> {
    let selection = surface.resolved_quote_selection();
    let mut vt2: Vec<f64> = Vec::new();
    let mut vp2: Vec<f64> = Vec::new();

    let matches = chain.match_expiries(surface.times())?;
    if matches.is_empty() {
        bail!(UnfoldError::insufficient_quotes(
            "no input maturity matches the fitted surface within 1e-12 years"
        ));
    }
    for (i, j) in matches {
        let expiry = &chain.expiries[i];
        // SAFETY: match_expiries returned an index into this surface's own maturities.
        let fitted = surface
            .expiry(j)
            .expect("each fitted maturity has an expiry");
        let pricer = fitted.pricer();
        let fj = fitted.forward();
        for (q, r) in expiry.quotes.iter().enumerate() {
            if !selection.includes(r.kind == OptionKind::Call, r.strike / fj) {
                continue;
            }
            let (Some(bid), Some(ask)) = (r.bid, r.ask) else {
                continue;
            };
            let px = pricer
                .price(r.kind, r.strike)
                .with_context(|| format!("pricing expiries[{i}].quotes[{q}]"))?;
            let err = (bid - px).max(px - ask).max(0.0);
            vt2.push(err / r.tick.unwrap_or(chain.tick));
            vp2.push(err);
        }
    }

    if vt2.is_empty() {
        bail!(UnfoldError::insufficient_quotes(
            "no selected quote at a matched maturity has both a bid and an ask"
        ));
    }

    let n = vt2.len() as f64;
    let inside_cnt = vt2.iter().filter(|&&v| v <= tol_ticks).count() as f64;
    let w1t_cnt = vt2.iter().filter(|&&v| v <= 1.0 + tol_ticks).count() as f64;
    let mean_t = vt2.iter().sum::<f64>() / n;
    non_negative("mean quote error in ticks", mean_t)?;
    let max_t = vt2.iter().copied().fold(0.0_f64, f64::max);
    let max_p = vp2.iter().copied().fold(0.0_f64, f64::max);

    Ok(QuoteFitMetrics {
        n_evaluated_quotes: vt2.len(),
        inside_spread_pct: 100.0 * inside_cnt / n,
        within_one_tick_pct: 100.0 * w1t_cnt / n,
        mean_outside_ticks: mean_t,
        max_outside_ticks: max_t,
        max_outside_price: max_p,
    })
}

/// Fit multiple chains with one validated [`FitConfig`].
///
/// Each [`fit`](Self::fit) is independent. To use an earlier snapshot as a
/// reference, pass its surface explicitly to [`Self::fit_anchored`].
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
        let start = Instant::now();
        let chain = &input.prepare()?;
        cfg.spline.validate_grid_budget(input.expiries.len())?;
        let name = input.label.as_deref().unwrap_or("option chain");
        let spec = chain.spec;
        let selection = cfg.quote_selection.resolve(spec)?;
        let mut timing = Timing {
            prepare: start.elapsed(),
            ..Timing::default()
        };

        // All fitting stages index premiums by the same maturity-sorted row, before filtering.
        let mut premiums: Option<Vec<f64>> = None;

        let max_iterations = if spec.is_american() {
            cfg.american.max_iterations
        } else {
            0
        };

        let compute_eep_for_carry = |carry_cur: &CarryCurve, ref_surf: &Surface| {
            let mut result = vec![0.0; chain.rows.len()];

            let cs_opt =
                (!spec.is_futures()).then(|| carry_cur.tree_schedule(&ref_surf.t_knots_all));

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
                    let (q_use, divs) = carry_cur.tree_dividends(j);
                    let eff_steps = spot_tree_steps(cfg.american.min_tree_steps, t_j);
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
                            cs_opt.as_ref(),
                            var_sched,
                        );
                        result[i] = eep;
                    }
                }
            }
            result
        };

        let mut previous = None;
        let mut it = 0;
        let (surface, solver_status) = loop {
            let t0 = Instant::now();
            let carry = estimate_carry(chain, premiums.as_deref(), &cfg.carry, true)
                .with_context(|| format!("carry estimation failed for `{}` (pass {it})", name))?;
            timing.carry += t0.elapsed();

            let max_delta = if let (Some(old), Some(ps)) = (&mut premiums, &previous) {
                let t1 = Instant::now();
                let updated = compute_eep_for_carry(&carry, ps);
                let delta = updated
                    .iter()
                    .zip(old.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                *old = updated;
                timing.early_exercise += t1.elapsed();
                delta
            } else {
                f64::INFINITY
            };

            let t0 = Instant::now();
            let prior = fit_wing_prior(chain, &carry, premiums.as_deref(), &cfg.prior)
                .with_context(|| {
                    format!("wing prior calibration failed for `{}` (pass {it})", name)
                })?;
            timing.prior += t0.elapsed();

            let is_final_pass =
                it == max_iterations || (it >= 2 && max_delta < cfg.american.premium_tolerance);
            let mut spline_cfg = cfg.spline.clone();
            if !is_final_pass {
                spline_cfg.max_cal_refinements = 0;
            }

            let t0 = Instant::now();
            let (spline, status) = solve_spline_qp(
                chain,
                &carry,
                &prior,
                &spline_cfg,
                selection,
                premiums.as_deref(),
                anchor,
            )
            .with_context(|| format!("spline QP solve failed for `{}` (pass {it})", name))?;
            let surface = Surface::new(
                spline,
                carry,
                prior,
                spec,
                selection,
                cfg.american.min_tree_steps,
            );
            timing.spline += t0.elapsed();
            if is_final_pass {
                break (surface, status);
            }
            if it == 0 {
                let t1 = Instant::now();
                premiums = Some(compute_eep_for_carry(surface.carry(), &surface));
                timing.early_exercise += t1.elapsed();
            }
            previous = Some(surface);
            it += 1;
        };

        // prepare() validated this chain before fitting. Only standalone queries
        // need to validate a separate snapshot.
        let audit = if cfg.run_audit {
            let t0 = Instant::now();
            let report = audit_validated(&surface, Some(input), 1e-6, 1e-3)?;
            timing.audit = t0.elapsed();
            Some(report)
        } else {
            None
        };
        let t0 = Instant::now();
        let quote_fit = evaluate_validated(&surface, input, 1e-4)?;
        timing.quote_fit = t0.elapsed();
        timing.total = start.elapsed();

        let diagnostics = Diagnostics {
            n_expiries: surface.n_expiries(),
            n_quotes: chain.rows.len(),
            quote_fit,
            timing,
            solver_status,
            american_iterations: it,
        };

        Ok(Fit {
            surface,
            audit,
            diagnostics,
        })
    }
}

/// Fit one option chain with the default settings and run the audit.
///
/// # Example
///
/// The chain below has one expiry in three months and a tick size of 0.01.
///
/// ```
/// use unfold_core::ContractSpec;
/// use unfold_core::ExerciseStyle;
/// use unfold_core::ExpiryQuotes;
/// use unfold_core::OptionChain;
/// use unfold_core::Quote;
/// use unfold_core::unfold;
///
/// let spec = ContractSpec::linear_spot(ExerciseStyle::European);
/// let quotes = vec![
///     Quote::call(95.0, 6.77, 6.87),
///     Quote::put(95.0, 1.82, 1.92),
///     Quote::call(100.0, 3.90, 4.00),
///     Quote::put(100.0, 3.90, 4.00),
///     Quote::call(105.0, 1.99, 2.09),
///     Quote::put(105.0, 6.94, 7.04),
/// ];
/// let expiry = ExpiryQuotes::new(0.25, quotes);
/// let chain = OptionChain::new(spec, 0.01, vec![expiry]);
/// let fit = unfold(&chain)?;
///
/// for expiry in fit.surface.expiries() {
///     let f = expiry.forward();
///     let iv = expiry.atm_iv();
///     println!("forward={f:.2} iv={iv:.4?}");
/// #   // Keep the rounded values in the crate overview in sync with this example.
/// #   assert!((f - 100.0).abs() < 0.01);
/// #   assert!((expiry.price(unfold_core::OptionKind::Call, f)? - 3.91).abs() < 0.005);
/// #   assert!(iv.is_some_and(|v| (v - 0.198).abs() < 0.0005));
/// #   assert!((expiry.distribution().cdf(0.9 * f)? - 0.147).abs() < 0.0005);
/// }
/// # assert_eq!(fit.diagnostics.quote_fit.n_evaluated_quotes, 6);
/// # unfold_core::Result::Ok(())
/// ```
///
/// # Errors
///
/// Returns an error for invalid inputs, insufficient quotes or a solver failure.
/// Inspect [`UnfoldError::kind`] to distinguish them. A failed audit is reported
/// in [`Fit::audit`].
pub fn unfold(chain: &OptionChain) -> Result<Fit> {
    Engine::default().fit(chain)
}

/// Fit one chain with custom settings.
///
/// See [`FitConfig`] for an example. For repeated fits with the same settings,
/// [`Engine::new`] validates the configuration once.
///
/// # Errors
///
/// In addition to the [errors from `unfold`](unfold#errors), returns an error
/// for invalid settings or a [`QuoteSelection`] incompatible with the contract.
pub fn unfold_with(chain: &OptionChain, config: &FitConfig) -> Result<Fit> {
    config.validate()?;
    Engine::fit_validated(chain, config, None)
}
