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
//! The [complete example](unfold#example) builds one from six quotes.
//!
//! ```
//! # fn example(chain: unfold_core::OptionChain) -> unfold_core::Result<()> {
//! use unfold_core::OptionKind::Call;
//! use unfold_core::unfold;
//!
//! let fit = unfold(&chain)?;
//! for e in fit.surface.expiries() {
//!     let f = e.forward();
//!     let call = e.price(Call, f)?;
//!     let iv = e.atm_iv();
//!     let dist = e.distribution();
//!     let tail = dist.cdf(0.9 * f);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! For the 90-day [`Expiry`] in the example, the forward is 100. A call
//! struck at 100 costs about 3.91, with 19.9% implied volatility. The
//! risk-neutral probability of finishing at or below 90 (`tail`) is about 14.7%.
//!
//! # From quotes to a distribution
//!
//! 1. Infer forwards `F` and, where identifiable, discounts `D` from call and put spreads. Linear
//!    contracts use `C − P = D(F − K)`. Inverse contracts use `C − P = 1 − K/F` in underlying
//!    units.
//! 2. Fit a reference smile to implied standard deviations `σ√T`. This [prior](config::PriorConfig)
//!    guides the curve where quotes are sparse.
//! 3. Fit European-equivalent calls on a common strike ratio `x = K/F`. For linear contracts `c(x)
//!    = C/(D F)`. Inverse premiums already use normalized units. The slope gives the upper tail
//!    `P(S_T/F > x) = −c′(x)` and the curvature `c″(x)` gives its density.
//! 4. For American contracts, estimate exercise premiums on a tree and repeat the fit after
//!    stripping them. [Repricing](Pricer::price) adds the premium back to the European-equivalent
//!    value.
//!
//! Check [quote errors](Diagnostics::quote_fit) and [surface invariants](AuditReport)
//! separately. A smooth, arbitrage-free fit can still miss an observed spread.
//!
//! # API guide
//!
//! | Task | Entry points |
//! | --- | --- |
//! | Build a chain | [`ContractSpec`], [`Quote`], [`ExpiryQuotes`], [`OptionChain`] |
//! | Fit with defaults | [`unfold`], [`Fit`], [`Surface::expiries`] |
//! | Change fit settings | [`unfold_with`], [`FitConfig`], [`QuoteSelection`], [`config`] |
//! | Fit successive snapshots | [`Engine::fit`], [`Engine::fit_anchored`] |
//! | Price options and read IV | [`Expiry::prices`], [`Expiry::iv`], [`Pricer`] |
//! | Query probabilities and quantiles | [`Expiry::distribution`], [`Distribution`] |
//! | Compare forwards and rates | [`Surface::carry`], [`CarryCurve`] |
//! | Check fit quality | [`Diagnostics::quote_fit`], [`AuditReport`] |

mod american;
mod audit;
mod black;
mod carry;
mod chain;
mod engine;
mod error;
mod expiry;
mod interpolation;
mod market;
mod prior;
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
    pub use crate::prior::PriorConfig;
    pub use crate::spline_qp::SplineConfig;
}

pub use audit::AmericanCalendarAudit;
pub use audit::AmericanCalendarWorst;
pub use audit::AuditReport;
pub use audit::CalendarAudit;
pub use audit::DistributionAudit;
pub use audit::ShapeAudit;
pub use audit::audit_surface;
pub use carry::CarryCurve;
pub use carry::CarrySource;
pub use carry::DividendSchedule;
pub use carry::ImpliedDividend;
pub use chain::ContractSpec;
pub use chain::ExerciseStyle;
pub use chain::ExpiryQuotes;
pub use chain::OptionChain;
pub use chain::OptionKind;
pub use chain::PremiumStyle;
pub use chain::Quote;
pub use chain::SettlementKind;
pub use chain::UnderlyingKind;
pub use engine::Diagnostics;
pub use engine::Engine;
pub use engine::Fit;
pub use engine::FitConfig;
pub use engine::QuoteFitMetrics;
pub use engine::QuoteSelection;
pub use engine::SolverStatus;
pub use engine::Timing;
pub use engine::evaluate_quote_fit;
pub use engine::unfold;
pub use engine::unfold_with;
pub use error::ErrorKind;
pub use error::Exn;
pub use error::Result;
pub use error::UnfoldError;
pub use expiry::Distribution;
pub use expiry::Expiry;
pub use expiry::Pricer;
pub use spline_qp::Surface;
