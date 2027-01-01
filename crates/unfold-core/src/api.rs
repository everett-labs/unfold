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

//! Public handles assembled from the fitting, pricing, query and snapshot layers.

mod carry;
mod engine;
mod expiry;
mod surface;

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
