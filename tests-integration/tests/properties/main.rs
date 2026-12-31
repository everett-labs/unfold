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

//! Randomized property tests for adversarial option chains and invariants.
//!
//! Set UNFOLD_PROP_CASES to control the case count and UNFOLD_PROP_SEED to
//! a numeric offset or "random". Replay a failure with its reported numeric offset.

mod contracts_and_tails;
mod invariance;
mod rates_and_dividends;
mod scale_and_poison;
mod surface_identities;

use std::collections::hash_map::RandomState;
use std::env;
use std::hash::BuildHasher;
use std::sync::OnceLock;
use std::time::SystemTime;

use tests_integration::harness::Rng;
use tests_integration::harness::Stream;
use tests_integration::harness::case_with_offset;

pub(crate) fn case(stream: Stream, idx: usize) -> (Rng, String) {
    case_with_offset(stream, idx, property_seed_offset())
}

fn property_case_count(default: usize) -> usize {
    env::var("UNFOLD_PROP_CASES")
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|&count| count > 0)
        .unwrap_or(default)
}

fn property_seed_offset() -> u64 {
    static OFFSET: OnceLock<u64> = OnceLock::new();
    *OFFSET.get_or_init(|| match env::var("UNFOLD_PROP_SEED").as_deref() {
        Ok("random") => RandomState::new().hash_one(SystemTime::now()),
        Ok(value) => value.parse().unwrap_or(0),
        Err(_) => 0,
    })
}
