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

//! **Everett Unfold (`unfold-core`)**
//!
//! Unfold strictly arbitrage-free risk-neutral probability distributions, forward and dividend
//! term structures, and smooth implied volatility manifolds directly from raw option `bid/ask`
//! quotes.

pub mod american;
pub mod audit;
pub mod black;
pub mod carry;
pub mod chain;
pub mod engine;
pub mod error;
mod expiry;
pub(crate) mod pchip;
pub mod prior;
pub(crate) mod sparse;
pub mod spline_qp;
mod validation;

pub use american::AmericanConfig;
pub use audit::AmericanCalendarAudit;
pub use audit::AmericanCalendarWorst;
pub use audit::AuditReport;
pub use audit::CalendarAudit;
pub use audit::DistributionAudit;
pub use audit::ShapeAudit;
pub use audit::audit_surface;
pub use carry::CarryConfig;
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
pub use prior::PriorConfig;
pub use prior::WingPrior;
pub use spline_qp::SplineConfig;
pub use spline_qp::Surface;
