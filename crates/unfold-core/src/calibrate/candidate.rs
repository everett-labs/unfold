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

//! SQP trial state. Only exercise trees need a cache during calibration.

use crate::ir::carry::Carry;
use crate::ir::contract::ContractSpec;
use crate::ir::contract::ResolvedQuoteSelection;
use crate::ir::prices::NormalizedCall;
use crate::ir::spline::CallSpline;
use crate::ir::spline::SplineSolution;
use crate::ir::surface::FittedSurface;
use crate::pricing::clock::ExerciseGridMode;
use crate::pricing::clock::PricingSurface;
use crate::pricing::clock::TreeClocks;

#[derive(Clone, Debug)]
pub(super) struct Candidate {
    pub(super) data: FittedSurface,
    clocks: TreeClocks,
    pub(super) min_tree_steps: usize,
    #[cfg(test)]
    queries: OnceLock<QueryCache>,
}

impl Candidate {
    pub(super) fn new(
        spline: SplineSolution,
        carry: Carry,
        spec: ContractSpec,
        quote_selection: Vec<ResolvedQuoteSelection>,
        min_tree_steps: usize,
        solver_tol: f64,
    ) -> Self {
        let data = FittedSurface::new(spline, carry, spec, quote_selection, solver_tol);
        let clocks = TreeClocks::new(data.as_ref());
        Self {
            data,
            #[cfg(test)]
            queries: OnceLock::new(),
            clocks,
            min_tree_steps,
        }
    }

    pub(super) fn pricing(&self) -> PricingSurface<'_> {
        PricingSurface {
            data: self.data.as_ref(),
            clocks: &self.clocks,
            mode: ExerciseGridMode::Uniform,
            min_tree_steps: self.min_tree_steps,
        }
    }

    pub(super) fn n_expiries(&self) -> usize {
        self.data.slices.len()
    }

    pub(super) fn carry(&self) -> &Carry {
        &self.data.carry
    }

    pub(super) fn curve(&self, j: usize) -> &CallSpline {
        self.data.as_ref().curve(j)
    }

    pub(super) fn shift_clock(mut self, j: usize, call: NormalizedCall) -> Self {
        self.clocks.shift(self.data.as_ref(), j, call);
        self
    }

    pub(super) fn with_carry(mut self, carry: Carry) -> Self {
        debug_assert_eq!(self.carry().maturities(), carry.maturities());
        self.data.carry = carry;
        self
    }

    pub(super) fn into_solution(self) -> SplineSolution {
        SplineSolution {
            slices: self.data.slices,
        }
    }

    pub(super) fn set_listed_ranges(&mut self, ranges: Vec<Option<(f64, f64)>>) {
        debug_assert_eq!(self.data.slices.len(), ranges.len());
        for (slice, range) in self.data.slices.iter_mut().zip(ranges) {
            slice.quoted_strike_range = range;
        }
    }
}

#[cfg(test)]
use crate::query::cache::QueryCache;
#[cfg(test)]
use crate::query::cache::QuerySurface;
#[cfg(test)]
use std::sync::OnceLock;

#[cfg(test)]
impl Candidate {
    pub(super) fn from_fit(data: FittedSurface, min_tree_steps: usize) -> Self {
        Self::new(
            SplineSolution {
                slices: data.slices,
            },
            data.carry,
            data.spec,
            data.quote_selection,
            min_tree_steps,
            data.solver_tol,
        )
    }

    pub(super) fn queries(&self) -> QuerySurface<'_> {
        let pricing = self.pricing();
        let cache = self.queries.get_or_init(|| QueryCache::new(pricing.data));
        QuerySurface { pricing, cache }
    }

    pub(super) fn published(&self) -> crate::Surface {
        crate::Surface::from_test_fit(self.data.clone(), self.min_tree_steps)
    }
}
