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

use exn::bail;

use crate::api::surface::Surface;
use crate::book::OptionChain;
use crate::engine::Calibration;
use crate::engine::Diagnostics;
use crate::engine::FitConfig;
use crate::engine::Pipeline;
use crate::engine::QuoteFitMetrics;
use crate::query::audit::AuditReport;
use crate::query::audit::audit_surface_ref;
use crate::support::error::Result;
use crate::support::error::UnfoldError;
use crate::support::error::non_negative;

/// The fitted surface, quote diagnostics and optional audit.
///
/// A successful fit can still fail an audit. Check [`AuditReport::passed`] for
/// shape, distribution and calendar violations, and [`Diagnostics::quote_fit`]
/// for distance to observed spreads.
#[derive(Debug, Clone)]
pub struct Fit {
    /// Query prices, implied volatility and distributions via
    /// [`Surface::expiries`](crate::Surface::expiries).
    pub surface: Surface,
    /// Checks on the fitted surface. `None` when [`FitConfig::run_audit`] is `false`.
    pub audit: Option<AuditReport>,
    /// Quote errors, solver status, iteration counts and elapsed times.
    pub diagnostics: Diagnostics,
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
    /// config.spline.anchor_weight = 1.0;
    /// let engine = Engine::new(config)?;
    ///
    /// let previous = engine.fit(&first)?;
    /// let current = engine.fit_anchored(&next, &previous.surface)?;
    /// # Ok(current)
    /// # }
    /// ```
    ///
    /// The penalty compares normalized call prices at equal moneyness. Spot contracts
    /// and named futures interpolate in time, clamping to the nearest endpoint.
    /// Named futures use only the matching delivery.
    ///
    /// Futures without a delivery match only other unnamed futures. A supplied label
    /// requires an exact label match, regardless of maturity. Maturity matching
    /// (within `1e-12` years) applies only when both labels are absent. Unmatched
    /// futures receive no anchor penalty.
    ///
    /// Requires a positive
    /// [`SplineConfig::anchor_weight`](crate::config::SplineConfig::anchor_weight) and matching
    /// [`ContractSpec`](crate::ContractSpec). The caller must supply a surface for the
    /// same underlying.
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
        let Calibration {
            surface,
            cache,
            audit,
            diagnostics,
        } = Pipeline::new(cfg).fit(input, anchor.map(|s| s.view().anchor()))?;
        Ok(Fit {
            surface: Surface::new(surface, cache, cfg.american.min_tree_steps),
            audit,
            diagnostics,
        })
    }
}

/// Fit one option chain with the default settings and run the audit.
///
/// # Example
///
/// Fit five call–put pairs with 90 days to expiry and a tick size of 0.01.
/// The fitted surface lets you price both options at 102.5, between quoted strikes.
///
/// ```
/// use unfold_core::ContractSpec;
/// use unfold_core::ExerciseStyle::European;
/// use unfold_core::ExpiryQuotes;
/// use unfold_core::OptionChain;
/// use unfold_core::OptionKind::Call;
/// use unfold_core::OptionKind::Put;
/// use unfold_core::Quote;
/// use unfold_core::unfold;
///
/// let quotes = vec![
///     Quote::call(90.0, 10.55, 10.65),
///     Quote::put(90.0, 0.65, 0.75),
///     Quote::call(95.0, 6.77, 6.87),
///     Quote::put(95.0, 1.82, 1.92),
///     Quote::call(100.0, 3.90, 4.00),
///     Quote::put(100.0, 3.90, 4.00),
///     Quote::call(105.0, 1.99, 2.09),
///     Quote::put(105.0, 6.94, 7.04),
///     Quote::call(110.0, 0.89, 0.99),
///     Quote::put(110.0, 10.79, 10.89),
/// ];
/// let spec = ContractSpec::linear_spot(European);
/// let expiry = ExpiryQuotes::new(90.0 / 365.0, quotes);
/// let chain = OptionChain::new(spec, 0.01, vec![expiry]);
/// let fit = unfold(&chain)?;
///
/// assert!(fit.audit.as_ref().is_some_and(|audit| audit.passed));
/// let metrics = &fit.diagnostics.quote_fit;
/// assert_eq!(metrics.n_evaluated_quotes, 10);
/// assert_eq!(metrics.inside_spread_pct, 100.0);
///
/// # assert_eq!(fit.surface.n_expiries(), 1);
/// for expiry in fit.surface.expiries() {
///     println!("Forward = {:.2}", expiry.forward());
///     if let Some(iv) = expiry.atm_iv() {
///         println!("ATM IV = {:.2}%", 100.0 * iv);
///     }
///     let k = 102.5;
///     let prices = expiry.prices(&[(Call, k), (Put, k)])?;
///     println!("Call and put at {k} = {prices:.2?}");
///     let tail = expiry.distribution().cdf(90.0);
///     println!("P(S_T <= 90) = {:.2}%", 100.0 * tail);
/// #   let f = expiry.forward();
/// #   let d = expiry.discount_factor().unwrap();
/// #   assert!((f - 100.0).abs() < 0.1);
/// #   assert!(0.9 < d && d <= 1.0);
/// #   assert!(expiry.atm_iv().is_some_and(|iv| iv.is_finite() && iv > 0.0));
/// #   assert!(1.99 < prices[0] && prices[0] < 4.00);
/// #   assert!(3.90 < prices[1] && prices[1] < 7.04);
/// #   assert!(((prices[0] - prices[1]) - d * (f - k)).abs() < 1e-8);
/// #   assert!(0.0 < tail && tail < 0.5);
/// #   assert!((tail + expiry.distribution().prob_above(90.0) - 1.0).abs() < 1e-12);
/// }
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
/// for invalid settings or a [`QuoteSelection`](crate::QuoteSelection) incompatible with the
/// contract.
pub fn unfold_with(chain: &OptionChain, config: &FitConfig) -> Result<Fit> {
    config.validate()?;
    Engine::fit_validated(chain, config, None)
}
/// Check a fitted surface for shape, distribution and calendar violations.
///
/// `tol` applies to shape (including price, slope and density at the joins) and normalized
/// calendar checks. The mass and first moment each have a fixed absolute tolerance of `1e-4`.
///
/// For American options, `american_tol` sets a minimum tolerance in premium units.
/// The price scale is spot or the smallest forward among comparable futures pairs.
/// The tick floor uses the smallest quote tick across the chain, including inherited
/// defaults. Measure maturities from the same valuation time. Quotes must match
/// maturity within `1e-12` years and, for futures, the explicit delivery ID.
/// Without a chain or shared strikes the fixed-strike check has no verdict.
///
/// # Errors
///
/// Rejects invalid chains, contract conventions that differ from the surface,
/// negative or non-finite tolerances and failed price queries. A completed
/// check that finds a violation returns a report with [`AuditReport::passed`] set to `false`.
pub fn audit_surface(
    surface: &Surface,
    chain: Option<&OptionChain>,
    tol: f64,
    american_tol: f64,
) -> Result<AuditReport> {
    non_negative("tol", tol)?;
    non_negative("american_tol", american_tol)?;
    let prepared = chain
        .map(|input| input.prepare_for(surface.spec()))
        .transpose()?;
    audit_surface_ref(surface.view(), prepared.as_ref(), tol, american_tol, None)
}

/// Measure how far fitted prices fall outside quoted spreads.
///
/// Use [`Diagnostics::quote_fit`] for the original fit. Call this function to
/// score another snapshot of the same contracts or change the tolerance.
/// Measure both snapshots' maturities from the same valuation time. A tolerance
/// of `1e-12` years absorbs rounding. Other maturities are skipped without interpolation.
/// Futures require matching delivery IDs. If both IDs are unset, the expiry
/// labels must also match, including when both labels are unset.
/// Only quotes with both a bid and an ask count, subject to
/// [`Surface::quote_selection`](crate::Surface::quote_selection). Each quote uses its own tick or
/// the chain default.
///
/// `tol_ticks` adds slack to the two percentages only. The fit uses `1e-4`.
///
/// # Errors
///
/// Returns [`InsufficientQuotes`](crate::ErrorKind::InsufficientQuotes) if no spreads
/// qualify. Rejects invalid chains, mismatched contract conventions, negative or
/// non-finite tolerances and pricing errors.
pub fn score_quotes(
    surface: &Surface,
    chain: &OptionChain,
    tol_ticks: f64,
) -> Result<QuoteFitMetrics> {
    non_negative("tol_ticks", tol_ticks)?;
    let prepared = chain.prepare_for(surface.spec())?;
    QuoteFitMetrics::evaluate(surface.view(), &prepared, tol_ticks, None)
}
