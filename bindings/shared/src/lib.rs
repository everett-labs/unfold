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

//! Shared conversions for the local bindings. No interpreter or Wasm runtime required.

mod carry;
mod config;
mod error;
mod evaluate;

pub use carry::CarryCurve;
pub use carry::CarrySource;
pub use carry::ImpliedDividend;
pub use config::AMERICAN_TOL;
pub use config::Config;
pub use config::SHAPE_TOL;
pub use config::TOL_TICKS;
pub use error::Failure;
pub use evaluate::DEFAULT_FIELDS;
pub use evaluate::EVALUATION_FIELDS;
pub use evaluate::evaluate;
pub use evaluate::validate_fields;

/// A mixed surface preserves the per-delivery contract default.
pub fn quote_selection(surface: &unfold_core::Surface) -> &'static str {
    use unfold_core::QuoteSelection;
    match surface.quote_selection() {
        QuoteSelection::All => "all",
        QuoteSelection::OtmOnly => "otm_only",
        QuoteSelection::ContractDefault => "contract_default",
    }
}
