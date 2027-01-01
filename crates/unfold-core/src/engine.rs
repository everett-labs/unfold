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

//! Orchestrate calibration, diagnostics, and confidence checks.

mod confidence;
mod config;
mod fit;
mod metrics;
mod pipeline;

pub use crate::engine::confidence::CalibrationConfidence;
pub use crate::engine::confidence::ConfidenceLevel;
pub use crate::engine::confidence::ConfidenceReason;
pub use crate::engine::confidence::CounterfactualSensitivity;
pub use crate::engine::confidence::SuspectStrike;
pub use crate::engine::config::FitConfig;
pub use crate::engine::metrics::Diagnostics;
pub use crate::engine::metrics::QuoteFitMetrics;
pub use crate::engine::metrics::Timing;

pub(crate) use crate::engine::fit::FitResult;
pub(crate) use crate::engine::fit::fit_validated;
pub(crate) use crate::engine::metrics::evaluate_validated;

#[cfg(test)]
pub(crate) use crate::engine::pipeline::american_config;
#[cfg(test)]
pub(crate) use crate::engine::pipeline::american_seed;
