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

//! Single-shot European joint spline calibration at fixed carry.

use crate::ir::carry::CarryCurve;
use crate::ir::spline::SplineSolution;
use crate::pricing::surface::Surface;
use crate::support::error::Result;
use crate::support::error::SolverStatus;

pub(crate) use crate::calibrate::probe::Probe;

impl Probe<'_> {
    pub(crate) fn solve(
        self,
        anchor: Option<&Surface>,
        surface: impl Fn(SplineSolution, CarryCurve) -> Surface,
    ) -> Result<(Surface, SolverStatus)> {
        let (surface, status, _) = self.program(anchor, &mut Vec::new(), &surface, None, None)?;
        Ok((surface, status))
    }
}

#[cfg(test)]
mod tests;
