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

//! Internal Black-76 and binomial American option pricing kernels for `unfold-core`.
//! The `0.x` API may change between releases.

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

mod black;

pub mod american;

pub use crate::black::BlackGreeks;
pub use crate::black::BlackHedge;
pub use crate::black::BlackInversion;
pub use crate::black::DeltaError;
pub use crate::black::FixedDelta;
pub use crate::black::black_forward_delta;
pub use crate::black::black_price;
pub use crate::black::normalized_price;
pub use crate::black::normalized_vega;
pub use crate::black::total_variance;

/// The right to buy or sell the underlying at the strike.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptionKind {
    Call,
    Put,
}

impl OptionKind {
    /// Payoff on immediate exercise.
    #[inline]
    pub fn intrinsic(self, underlying: f64, strike: f64) -> f64 {
        match self {
            Self::Call => (underlying - strike).max(0.0),
            Self::Put => (strike - underlying).max(0.0),
        }
    }

    pub(crate) fn sign(self) -> f64 {
        match self {
            Self::Call => 1.,
            Self::Put => -1.,
        }
    }
}
