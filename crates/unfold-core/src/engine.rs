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

mod calibration;
mod confidence;
mod diagnostics;

use std::time::Instant;

use calibration::Calibrated;
use calibration::Calibration;
pub use confidence::CalibrationConfidence;
pub use confidence::ConfidenceLevel;
pub use confidence::ConfidenceReason;
pub use confidence::CounterfactualSensitivity;
pub use confidence::SuspectStrike;
pub use diagnostics::Diagnostics;
pub use diagnostics::QuoteFitMetrics;
pub use diagnostics::SolverStatus;
pub use diagnostics::Timing;
use exn::bail;

use crate::american::AmericanConfig;
use crate::american::TerminalPrices;
use crate::audit::AuditReport;
use crate::audit::audit_validated;
use crate::carry::CarryConfig;
use crate::chain::ContractSpec;
use crate::chain::OptionChain;
use crate::chain::OptionKind;
use crate::chain::PreparedChain;
use crate::error::Result;
use crate::error::ResultContextExt;
use crate::error::UnfoldError;
use crate::expiry::CalendarPricers;
use crate::spline_qp::SplineConfig;
use crate::spline_qp::Surface;
use crate::spline_qp::direct::CashPolicy;
use crate::validation::non_negative;

/// Which quotes to use for surface calibration and quote-fit metrics.
///
/// Carry estimation still uses available call/put pairs.
///
/// | Contract | `ContractDefault` | `All` | `OtmOnly` |
/// | --- | --- | --- | --- |
/// | Linear spot | `All` | Allowed | Allowed |
/// | Linear futures | `OtmOnly` | Allowed | Allowed |
/// | Inverse spot | `OtmOnly` | Rejected | Allowed |
///
/// For American options, the table gives the default rule for reporting and
/// scoring. An upfront futures delivery switches to `All` if no two-sided OTM
/// quote survives screening at its initial forward.
///
/// With `ContractDefault`, the preliminary American fit follows the same rule
/// and skips unpaired upfront quotes more than 3% in the money. The joint fit
/// considers all listed quotes, subject to the usual quality filters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum QuoteSelection {
    /// Choose from the chain's [`ContractSpec`] on each fit.
    #[default]
    ContractDefault,
    /// Consider both ITM and OTM quotes, subject to the usual quality filters.
    All,
    /// Use calls at or above the forward and puts below the forward.
    ///
    /// For American options, the joint fit retains both legs of executable
    /// parity pairs and all OTM quotes, excluding unpaired ITM quotes based
    /// on the initial forward. Scoring and reported strike ranges use only
    /// quotes that are OTM at the fitted forward.
    OtmOnly,
}

pub(crate) fn allows_delivery_fallback(spec: ContractSpec) -> bool {
    spec.is_american() && spec.is_futures() && !spec.is_futures_style_margin()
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ResolvedQuoteSelection {
    All,
    OtmOnly,
}

impl ResolvedQuoteSelection {
    pub(crate) fn includes(self, kind: OptionKind, moneyness: f64) -> bool {
        self == Self::All || kind.is_otm(moneyness)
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
    /// Tree size and stopping criteria for joint American calibration.
    pub american: AmericanConfig,
    /// Grid resolution, quote penalties, smoothing, tail behavior, solver
    /// tolerances and anchoring to a previous fit.
    pub spline: SplineConfig,
    /// Run [`audit_surface`](crate::audit_surface) after fitting. Defaults to `true`. Quote errors
    /// are measured even when the audit is disabled.
    pub run_audit: bool,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            quote_selection: QuoteSelection::default(),
            carry: CarryConfig::default(),
            american: AmericanConfig::default(),
            spline: SplineConfig::default(),
            run_audit: true,
        }
    }
}

impl FitConfig {
    /// Check the carry, exercise and spline settings. Compatibility with the chain's
    /// [`ContractSpec`] is checked when fitting.
    pub fn validate(&self) -> Result<()> {
        self.american.validate()?;
        self.carry.validate()?;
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
/// Futures require matching delivery IDs. If both IDs are unset, the expiry
/// labels must also match, including when both labels are unset.
/// Only quotes with both a bid and an ask count, subject to [`Surface::quote_selection`].
/// Each quote uses its own tick or the chain default.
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
    evaluate_validated(surface, &prepared, tol_ticks, None)
}

fn evaluate_validated(
    surface: &Surface,
    chain: &PreparedChain<'_>,
    tol_ticks: f64,
    cache: Option<&TerminalPrices>,
) -> Result<QuoteFitMetrics> {
    let selection = surface.resolved_quote_selection();
    let mut errors = SpreadErrors::default();
    let calendar = &surface.carry().calendar;
    // Accumulate errors and report the first failed quote in caller order.
    let mut expiries: Vec<_> = chain.expiries.iter().collect();
    expiries.sort_unstable_by_key(|expiry| expiry.input_index);
    for expiry in expiries {
        let i = expiry.input_index;
        let Some((j, fitted)) = surface.expiries().enumerate().find(|(j, e)| {
            expiry.matches_maturity(e.maturity())
                && calendar
                    .group_of(*j)
                    .key()
                    .matches_contract(surface.spec(), expiry)
        }) else {
            continue;
        };
        let pricer = fitted.pricer();
        for (q, quote) in chain.rows[expiry.rows.clone()].iter().enumerate() {
            if !selection[j].includes(quote.kind, quote.strike / fitted.forward()) {
                continue;
            }
            let Some(spread) = quote.raw_spread() else {
                continue;
            };
            let price = pricer
                .scoring_price(quote.kind, quote.strike, cache)
                .at_expiries([i])
                .with_context(|| format!("pricing expiries[{i}].quotes[{q}]"))?
                .value();
            let outside = (spread.bid.value() - price)
                .max(price - spread.ask.value())
                .max(0.0);
            errors.record(outside, quote.tick, tol_ticks);
        }
    }
    errors.metrics()
}

#[derive(Default)]
struct SpreadErrors {
    count: usize,
    inside: usize,
    within_one_tick: usize,
    total_ticks: f64,
    max_ticks: f64,
    max_price: f64,
}

impl SpreadErrors {
    fn record(&mut self, outside: f64, tick: f64, tolerance: f64) {
        let ticks = outside / tick;
        self.count += 1;
        self.inside += usize::from(ticks <= tolerance);
        self.within_one_tick += usize::from(ticks <= 1.0 + tolerance);
        self.total_ticks += ticks;
        self.max_ticks = self.max_ticks.max(ticks);
        self.max_price = self.max_price.max(outside);
    }

    fn metrics(self) -> Result<QuoteFitMetrics> {
        if self.count == 0 {
            bail!(UnfoldError::insufficient_quotes(
                "no matching bid/ask spreads to score"
            ));
        }
        let n = self.count as f64;
        let mean_outside_ticks = self.total_ticks / n;
        non_negative("mean quote error in ticks", mean_outside_ticks)?;
        Ok(QuoteFitMetrics {
            n_evaluated_quotes: self.count,
            inside_spread_pct: 100.0 * self.inside as f64 / n,
            within_one_tick_pct: 100.0 * self.within_one_tick as f64 / n,
            mean_outside_ticks,
            max_outside_ticks: self.max_ticks,
            max_outside_price: self.max_price,
        })
    }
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
    /// Requires a positive [`SplineConfig::anchor_weight`] and matching [`ContractSpec`].
    /// The caller must supply a surface for the same underlying.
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
        let name = input.label.as_deref().unwrap_or("option chain");
        let selection = cfg.quote_selection.resolve(chain.spec)?;
        let mut timing = Timing {
            prepare: start.elapsed(),
            ..Timing::default()
        };

        let Calibrated {
            mut cache,
            surface,
            solver_status,
            american_iterations,
        } = Calibration {
            chain,
            name,
            config: cfg,
            selection: vec![selection; chain.expiries.len()],
            anchor,
            cash_policy: CashPolicy::Joint,
            timing: &mut timing,
        }
        .run()?;

        // prepare() validated this chain before fitting. Only standalone queries
        // need to validate a separate snapshot.
        let audit = if cfg.run_audit {
            let t0 = Instant::now();
            let report = audit_validated(
                &surface,
                Some(chain),
                crate::audit::DEFAULT_SHAPE_TOLERANCE,
                CalendarPricers::DEFAULT_TOLERANCE,
                cache.as_mut(),
            )?;
            timing.audit = t0.elapsed();
            Some(report)
        } else {
            None
        };
        let t0 = Instant::now();
        let quote_fit = evaluate_validated(&surface, chain, 1e-4, cache.as_ref())?;
        timing.quote_fit = t0.elapsed();
        let confidence = confidence::assess(input, chain, &surface, audit.as_ref(), cfg, anchor);
        timing.total = start.elapsed();

        let diagnostics = Diagnostics {
            n_expiries: surface.n_expiries(),
            n_quotes: chain.rows.len(),
            quote_fit,
            timing,
            solver_status,
            american_iterations,
            confidence,
        };

        Ok(Fit {
            surface,
            audit,
            diagnostics,
        })
    }

    pub(super) fn solve_counterfactual(
        input: &OptionChain,
        cfg: &FitConfig,
        anchor: Option<&Surface>,
        cash_policy: CashPolicy,
    ) -> Option<Surface> {
        let chain = input.prepare().ok()?;
        let name = input.label.as_deref().unwrap_or("option chain");
        let selection = cfg.quote_selection.resolve(chain.spec).ok()?;
        let mut timing = Timing::default();
        let Calibrated {
            mut cache, surface, ..
        } = Calibration {
            chain: &chain,
            name,
            config: cfg,
            selection: vec![selection; chain.expiries.len()],
            anchor,
            cash_policy,
            timing: &mut timing,
        }
        .run()
        .ok()?;
        let audit = audit_validated(
            &surface,
            Some(&chain),
            crate::audit::DEFAULT_SHAPE_TOLERANCE,
            CalendarPricers::DEFAULT_TOLERANCE,
            cache.as_mut(),
        )
        .ok()?;
        audit.passed.then_some(surface)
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
/// for invalid settings or a [`QuoteSelection`] incompatible with the contract.
pub fn unfold_with(chain: &OptionChain, config: &FitConfig) -> Result<Fit> {
    config.validate()?;
    Engine::fit_validated(chain, config, None)
}
