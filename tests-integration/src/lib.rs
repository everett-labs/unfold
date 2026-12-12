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

//! Workspace integration test harness for `unfold-core`.

use std::f64::consts::SQRT_2;

/// Independent Black-76 reference for generating quotes and checking IV round trips.
/// Prices are in units of the prepaid forward, with `x = K/F` and `w = IV² T`.
pub fn reference_call(x: f64, w: f64) -> f64 {
    assert!(x.is_finite() && x > 0.0 && w.is_finite() && w >= 0.0);
    if w == 0.0 {
        return (1.0 - x).max(0.0);
    }
    let cdf = |z: f64| 0.5 * libm::erfc(-z / SQRT_2);
    let d1 = (0.5 * w - x.ln()) / w.sqrt();
    cdf(d1) - x * cdf(d1 - w.sqrt())
}
