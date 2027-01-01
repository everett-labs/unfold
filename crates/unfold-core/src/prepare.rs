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

//! Option chain validation, prior preparation, quote selection, and local parity contrast.

mod contrast;
mod input;
mod priors;
mod quotes;

pub use crate::prepare::input::DeclaredDividend;
pub use crate::prepare::input::ExpiryQuotes;
pub use crate::prepare::input::OptionChain;
pub use crate::prepare::input::Quote;
pub use crate::prepare::input::RatePoint;

pub(crate) use crate::prepare::contrast::Contrast;
pub(crate) use crate::prepare::contrast::Parity;
pub(crate) use crate::prepare::contrast::contrast;
pub(crate) use crate::prepare::contrast::contrast_scores;
pub(crate) use crate::prepare::contrast::line;
pub(crate) use crate::prepare::contrast::parity;
pub(crate) use crate::prepare::priors::LinearCarry;
pub(crate) use crate::prepare::priors::Publication;
pub(crate) use crate::prepare::priors::carry_caps;
pub(crate) use crate::prepare::priors::discount_bounds;
pub(crate) use crate::prepare::priors::dividend_cap;
pub(crate) use crate::prepare::priors::linear_curve;
pub(crate) use crate::prepare::priors::prepaid_cap;
pub(crate) use crate::prepare::priors::rate_bounds;
pub(crate) use crate::prepare::priors::rate_floor;
pub(crate) use crate::prepare::quotes::is_selected;
pub(crate) use crate::prepare::quotes::map_expiries;
pub(crate) use crate::prepare::quotes::selected_rows;
pub(crate) use crate::prepare::quotes::worker_count;

#[cfg(test)]
pub(crate) use crate::prepare::priors::dividend_schedule;
