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

mod american;
mod audit;
mod black;
mod carry;
mod chain;
mod engine;
mod error;
mod expiry;
mod interpolation;
mod parallel;
mod prices;
mod sparse;
mod spline_qp;
mod statistics;
mod validation;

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
    pub use crate::american::AmericanConfig;
    pub use crate::carry::CarryConfig;
    pub use crate::spline_qp::SplineConfig;
}

pub use crate::audit::AmericanCalendarAudit;
pub use crate::audit::AmericanCalendarWorst;
pub use crate::audit::AuditReport;
pub use crate::audit::CalendarAudit;
pub use crate::audit::DistributionAudit;
pub use crate::audit::ShapeAudit;
pub use crate::audit::audit_surface;
pub use crate::carry::CarryCurve;
pub use crate::carry::CarryPoint;
pub use crate::carry::CarryQuery;
pub use crate::carry::CarrySource;
pub use crate::carry::DividendPolicy;
pub use crate::carry::ImpliedDividend;
pub use crate::chain::ContractSpec;
pub use crate::chain::DeclaredDividend;
pub use crate::chain::ExerciseStyle;
pub use crate::chain::ExpiryQuotes;
pub use crate::chain::OptionChain;
pub use crate::chain::OptionKind;
pub use crate::chain::PremiumStyle;
pub use crate::chain::Quote;
pub use crate::chain::RatePoint;
pub use crate::chain::SettlementKind;
pub use crate::chain::UnderlyingKind;
pub use crate::engine::CalibrationConfidence;
pub use crate::engine::ConfidenceLevel;
pub use crate::engine::ConfidenceReason;
pub use crate::engine::CounterfactualSensitivity;
pub use crate::engine::Diagnostics;
pub use crate::engine::Engine;
pub use crate::engine::Fit;
pub use crate::engine::FitConfig;
pub use crate::engine::QuoteFitMetrics;
pub use crate::engine::QuoteSelection;
pub use crate::engine::SolverStatus;
pub use crate::engine::SuspectStrike;
pub use crate::engine::Timing;
pub use crate::engine::score_quotes;
pub use crate::engine::unfold;
pub use crate::engine::unfold_with;
pub use crate::error::ErrorKind;
pub use crate::error::Exn;
pub use crate::error::Result;
pub use crate::error::UnfoldError;
pub use crate::expiry::BlackGreeks;
pub use crate::expiry::DeltaBasis;
pub use crate::expiry::DeltaPoint;
pub use crate::expiry::Distribution;
pub use crate::expiry::DualGreeks;
pub use crate::expiry::ExpectationEstimate;
pub use crate::expiry::ExpectationOptions;
pub use crate::expiry::Expiry;
pub use crate::expiry::InterpolatedExpiry;
pub use crate::expiry::ModelFreeVariance;
pub use crate::expiry::Moments;
pub use crate::expiry::Pricer;
pub use crate::expiry::SurfaceGreeks;
pub use crate::expiry::VarianceBreakdown;
pub use crate::spline_qp::Surface;
pub use crate::spline_qp::SurfaceSnapshot;

#[cfg(test)]
pub(crate) mod test_support;
