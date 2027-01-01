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

mod api;
mod confidence;
mod metrics;
mod pipeline;

pub use crate::engine::api::Engine;
pub use crate::engine::api::Fit;
pub use crate::engine::api::FitConfig;
pub use crate::engine::api::unfold;
pub use crate::engine::api::unfold_with;
pub use crate::engine::confidence::CalibrationConfidence;
pub use crate::engine::confidence::ConfidenceLevel;
pub use crate::engine::confidence::ConfidenceReason;
pub use crate::engine::confidence::CounterfactualSensitivity;
pub use crate::engine::confidence::SuspectStrike;
pub use crate::engine::metrics::Diagnostics;
pub use crate::engine::metrics::QuoteFitMetrics;
pub use crate::engine::metrics::Timing;
pub use crate::engine::metrics::score_quotes;
