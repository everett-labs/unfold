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

#[cfg_attr(test, expect(dead_code))]
mod book;
mod step;

use super::*;
#[cfg(test)]
use crate::ErrorKind::SolverFailure;
use crate::carry::CarryConfig;
use crate::engine::FitConfig;

pub(super) struct Step<'a> {
    pub(super) current: &'a Surface,
    probe: &'a Probe<'a>,
    bounds: &'a [(f64, f64)],
    carry: &'a CarryConfig,
    damping: f64,
    scaled: bool,
    model: step::Variables<'a>,
}

// A nonincreasing curve must satisfy every earlier upper and later lower bound.
pub(super) fn propagate_bounds(bounds: &mut [(f64, f64)]) {
    for i in 1..bounds.len() {
        bounds[i].1 = bounds[i].1.min(bounds[i - 1].1);
    }
    for i in (1..bounds.len()).rev() {
        bounds[i - 1].0 = bounds[i - 1].0.max(bounds[i].0);
    }
}
