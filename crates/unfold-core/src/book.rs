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

//! Option chain validation, prior preparation, and local parity contrast.

mod contrast;
mod input;
mod priors;
mod quotes;

pub use crate::book::input::DeclaredDividend;
pub use crate::book::input::ExpiryQuotes;
pub use crate::book::input::OptionChain;
pub use crate::book::input::Quote;
pub use crate::book::input::RatePoint;

pub(crate) use crate::book::contrast::Contrast;
pub(crate) use crate::book::contrast::Parity;
