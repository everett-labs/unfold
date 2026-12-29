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

//! Randomized adversarial chains, invariance checks and API edge cases for unfold-core.
//!
//! Set UNFOLD_FUZZ_CASES to increase the per-test sweep and UNFOLD_FUZZ_SEED to
//! a numeric offset or "random". Replay a failure with its reported numeric offset.

mod api_edges;
mod contracts_and_tails;
mod harness;
mod invariance;
mod rates_and_dividends;
mod scale_and_poison;
mod surface_identities;

use std::collections::hash_map::RandomState;
use std::env;
use std::hash::BuildHasher;
use std::sync::OnceLock;
use std::time::SystemTime;

fn fuzz_case_count(default: usize) -> usize {
    env::var("UNFOLD_FUZZ_CASES")
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|&count| count > 0)
        .unwrap_or(default)
}

fn fuzz_seed_offset() -> u64 {
    static OFFSET: OnceLock<u64> = OnceLock::new();
    *OFFSET.get_or_init(|| match env::var("UNFOLD_FUZZ_SEED").as_deref() {
        Ok("random") => RandomState::new().hash_one(SystemTime::now()),
        Ok(value) => value.parse().unwrap_or(0),
        Err(_) => 0,
    })
}
