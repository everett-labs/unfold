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

//! Internal numerical primitives for `unfold-pricing` and `unfold-core`.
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

mod arithmetic;
mod gaussian;
mod interp;
mod stats;

pub use crate::arithmetic::BinaryScale;
pub use crate::arithmetic::clamp_to;
pub use crate::arithmetic::log_ratio;
pub use crate::arithmetic::scaled_product;
pub use crate::gaussian::erfcx;
pub use crate::gaussian::norm_cdf;
pub use crate::gaussian::norm_cdf_inv;
pub use crate::gaussian::norm_pdf;
pub use crate::interp::Pchip;
pub use crate::interp::interp_clamped;
pub use crate::interp::interp_clamped_by;
pub use crate::interp::monotone_lerp;
pub use crate::interp::smoothstep;
pub use crate::stats::central_half;
pub use crate::stats::median;
pub use crate::stats::percentile_sorted;
