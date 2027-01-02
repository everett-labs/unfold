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

//! Estimate early exercise premiums with a binomial Black–Scholes tree and a European control.
//! All strikes at an expiry share the time grid, carry and cash dividends.

mod grid;
mod lattice;
mod tree;

mod tangent;

pub use crate::american::grid::CashDividend;
pub use crate::american::grid::DriftModel;
pub use crate::american::grid::TreeSchedule;
pub use crate::american::tangent::DividendSpec;
pub use crate::american::tangent::ExerciseGradient;
pub use crate::american::tangent::SpotKnot;
pub use crate::american::tangent::Tangent;
pub use crate::american::tangent::TangentPrice;
pub use crate::american::tangent::TraceUnavailable;
pub use crate::american::tree::ExerciseFloor;
pub use crate::american::tree::ExerciseTree;
pub use crate::american::tree::TreeInputs;
pub use crate::american::tree::TreePrices;

#[cfg(test)]
mod tests;
