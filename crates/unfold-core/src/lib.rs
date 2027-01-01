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

//! Fit a price surface to option bids and asks, then query each expiry's implied
//! volatility and risk-neutral distribution.
//!
//! # Query a fit
//!
//! Start with an [`OptionChain`] of calls and puts grouped by expiry.
//! The [complete example](unfold#example) pairs calls and puts at five strikes
//! for a single 90-day expiry.
//!
//! ```
//! # fn example(chain: unfold_core::OptionChain) -> unfold_core::Result<()> {
//! use unfold_core::OptionKind::Call;
//! use unfold_core::OptionKind::Put;
//! use unfold_core::unfold;
//!
//! let fit = unfold(&chain)?;
//! for expiry in fit.surface.expiries() {
//!     println!("Forward = {:.2}", expiry.forward());
//!     if let Some(iv) = expiry.atm_iv() {
//!         println!("ATM IV = {:.2}%", 100.0 * iv);
//!     }
//!     let k = 102.5;
//!     let prices = expiry.prices(&[(Call, k), (Put, k)])?;
//!     println!("Call and put at {k} = {prices:.2?}");
//!     let tail = expiry.distribution().cdf(90.0);
//!     println!("P(S_T <= 90) = {:.2}%", 100.0 * tail);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! The fitted forward is 100.00 and the at-the-money implied volatility is 20.15%.
//! At the unquoted strike of 102.5, the call costs 2.88 and the put costs 5.36.
//! The risk-neutral probability of finishing at or below 90 is 15.91%.
//!
//! # Supported contracts
//!
//! | Contract | Constructor | Conventions |
//! | --- | --- | --- |
//! | Linear spot | [`ContractSpec::linear_spot`] | European or American exercise, upfront premium |
//! | Linear futures | [`ContractSpec::linear_futures`] | European or American exercise, upfront premium or daily margining |
//! | Inverse spot | [`ContractSpec::inverse_spot`] | European exercise, upfront premium in underlying units |
//!
//! Choose [`ExerciseStyle`] for linear contracts and [`PremiumStyle`] for futures.
//! For futures and inverse contracts, you can supply a published forward per
//! expiry via [`ExpiryQuotes::public_forward`].
//!
//! Futures expiries share a forward and calendar checks only when they share an
//! [`ExpiryQuotes::delivery`]. With upfront premiums, all deliveries share a discount curve.
//! Each delivery needs a call/put pair or published forward (or a chain spot reference)
//! to estimate its forward and at least one usable quote midpoint to estimate volatility.
//! Calendar constraints and [checks](CalendarAudit) compare consecutive expiries within
//! each delivery. Spot and inverse chains compare all consecutive maturities.
//!
//! # From quotes to a distribution
//!
//! 1. Estimate forwards `F` and, where possible, discount factors `D` from paired call and put
//!    quotes. For European-equivalent premiums, put–call parity gives `C − P = D(F − K)` for linear
//!    contracts (`D = 1` for futures-style margining) and `C − P = 1 − K/F` in underlying units for
//!    inverse contracts.
//! 2. Fit [European-equivalent call prices](config::SplineConfig) at strike ratios `x = K/F`.
//!    Linear calls use `c(x) = C/(D F)`. Inverse premiums are already normalized.
//! 3. For American spot and futures options, fit the curve and carry jointly to raw quotes. Reprice
//!    with early exercise and check both price movements and stationarity of the joint fit against
//!    the [configured tolerance](config::AmericanConfig::tolerance_ticks). Exhausting the update
//!    budget returns [`ErrorKind::SolverFailure`].
//! 4. Derive the distribution of `S_T/F` from the final European-equivalent call curve. For an
//!    exact fit, `−c′(x)` gives the upper tail and `c″(x)` gives the density. [`Distribution`]
//!    resolves small negative densities within tolerance and normalizes each fitted component to
//!    unit mass, including its analytic tails.
//!
//! Check [quote errors](Diagnostics::quote_fit) and [surface invariants](AuditReport)
//! separately. A smooth, arbitrage-free fit can still miss an observed spread.
//!
//! # API guide
//!
//! | Task | Entry points |
//! | --- | --- |
//! | Build a chain | [`ContractSpec`], [`Quote`], [`ExpiryQuotes`], [`OptionChain`] |
//! | Supply rate or dividend priors | [`OptionChain::rate_curve`], [`RatePoint`], [`OptionChain::declared_dividends`], [`DeclaredDividend`] |
//! | Fit with defaults | [`unfold`], [`Fit`], [`Surface::expiries`] |
//! | Change fit settings | [`unfold_with`], [`FitConfig`], [`QuoteSelection`], [`config`] |
//! | Fit successive snapshots | [`Engine::fit`], [`Engine::fit_anchored`] |
//! | Price options and read IV | [`Expiry::prices`], [`Expiry::iv`], [`Pricer`] |
//! | Query smiles by delta | [`Expiry::smile_at_delta`], [`Expiry::strike_for_delta`], [`Expiry::iv_at_delta`], [`DeltaBasis`] |
//! | Read European Greeks | [`Expiry::black_greeks`], [`Expiry::surface_greeks`], [`Expiry::dual_greeks`] |
//! | Measure log-contract variance | [`Expiry::model_free_variance`], [`Expiry::model_free_variance_in`], [`ModelFreeVariance`] |
//! | Query probabilities and quantiles | [`Expiry::distribution`], [`Distribution`] |
//! | Summarize a tail | [`Distribution::condition`], [`Distribution::moments`], [`Moments`] |
//! | Value custom terminal payoffs | [`Distribution::expectation`], [`Distribution::expectation_with`], [`ExpectationOptions`] |
//! | Compare forwards and rates | [`Surface::carry`], [`CarryCurve::interpolate`] |
//! | Choose a delivery or dividend treatment | [`CarryQuery`], [`DividendPolicy`] |
//! | Price between expiries | [`Surface::interpolate_expiry`], [`InterpolatedExpiry`] |
//! | Save or restore a surface | [`SurfaceSnapshot`], [`Surface::to_snapshot`], [`Surface::from_snapshot`] |
//! | Check fit quality | [`Diagnostics::quote_fit`], [`Diagnostics::confidence`], [`CalibrationConfidence`], [`AuditReport`] |
//! | Recheck an existing surface | [`audit_surface`], [`score_quotes`] |
//! | Locate affected inputs | [`UnfoldError::expiry_indices`] |

#![cfg_attr(
    not(test),
    deny(
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::unwrap_used
    )
)]
#![deny(clippy::tests_outside_test_module)]

// Layer 0: non-domain engineering support
mod support;

// Layer 1a: contract specifications and conventions
mod contract;

// Layer 1b: stage-boundary intermediate representations (chain, carry, spline, surface)
mod ir;

// Layer 2: model pricing kernels
mod pricing;

// Layer 3a: option book inputs, normalization, and quote screening
mod book;

// Layer 3b: independent domain pipelines
mod calibrate;
mod parity;
mod query;
mod snapshot;

// Layer 4: top-level orchestration
mod engine;

// Layer 5: public handles and entry points
mod api;

pub use exn::Exn;

pub use crate::api::carry::CarryCurve;
pub use crate::api::engine::Engine;
pub use crate::api::engine::Fit;
pub use crate::api::engine::audit_surface;
pub use crate::api::engine::score_quotes;
pub use crate::api::engine::unfold;
pub use crate::api::engine::unfold_with;
pub use crate::api::expiry::Distribution;
pub use crate::api::expiry::Expiry;
pub use crate::api::expiry::InterpolatedExpiry;
pub use crate::api::expiry::Pricer;
pub use crate::api::surface::Surface;
pub use crate::book::DeclaredDividend;
pub use crate::book::ExpiryQuotes;
pub use crate::book::OptionChain;
pub use crate::book::Quote;
pub use crate::book::RatePoint;
pub use crate::contract::ContractSpec;
pub use crate::contract::DeltaBasis;
pub use crate::contract::ExerciseStyle;
pub use crate::contract::OptionKind;
pub use crate::contract::PremiumStyle;
pub use crate::contract::QuoteSelection;
pub use crate::contract::SettlementKind;
pub use crate::contract::UnderlyingKind;
pub use crate::engine::CalibrationConfidence;
pub use crate::engine::ConfidenceLevel;
pub use crate::engine::ConfidenceReason;
pub use crate::engine::CounterfactualSensitivity;
pub use crate::engine::Diagnostics;
pub use crate::engine::FitConfig;
pub use crate::engine::QuoteFitMetrics;
pub use crate::engine::SuspectStrike;
pub use crate::engine::Timing;
pub use crate::ir::carry::CarrySource;
pub use crate::ir::carry::ImpliedDividend;
pub use crate::pricing::black::BlackGreeks;
pub use crate::query::audit::AmericanCalendarAudit;
pub use crate::query::audit::AmericanCalendarWorst;
pub use crate::query::audit::AuditReport;
pub use crate::query::audit::CalendarAudit;
pub use crate::query::audit::DistributionAudit;
pub use crate::query::audit::ShapeAudit;
pub use crate::query::carry::CarryPoint;
pub use crate::query::carry::CarryQuery;
pub use crate::query::carry::DividendPolicy;
pub use crate::query::expiry::delta::DeltaPoint;
pub use crate::query::expiry::distribution::expectation::ExpectationEstimate;
pub use crate::query::expiry::distribution::expectation::ExpectationOptions;
pub use crate::query::expiry::distribution::moments::Moments;
pub use crate::query::expiry::distribution::variance::ModelFreeVariance;
pub use crate::query::expiry::distribution::variance::VarianceBreakdown;
pub use crate::query::expiry::greeks::DualGreeks;
pub use crate::query::expiry::greeks::SurfaceGreeks;
pub use crate::snapshot::SurfaceSnapshot;
pub use crate::support::error::ErrorKind;
pub use crate::support::error::Result;
pub use crate::support::error::SolverStatus;
pub use crate::support::error::UnfoldError;

/// Settings for individual stages of a fit.
///
/// To change a single setting, start with [`FitConfig::default()`](crate::FitConfig)
/// and edit the field directly. Import a type from this module when you want
/// to build or reuse a group of settings.
///
/// ```
/// use unfold_core::FitConfig;
/// use unfold_core::config::AmericanConfig;
///
/// let config = FitConfig {
///     american: AmericanConfig {
///         min_tree_steps: 300,
///         ..Default::default()
///     },
///     ..Default::default()
/// };
/// # assert!(config.validate().is_ok());
/// ```
pub mod config {
    pub use crate::calibrate::AmericanConfig;
    pub use crate::calibrate::SplineConfig;
    pub use crate::parity::CarryConfig;
}
