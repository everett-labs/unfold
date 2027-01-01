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

//! Owned calibration result and the same data borrowed for read-only evaluation.

use crate::ir::carry::Carry;
use crate::ir::chain::PreparedExpiry;
use crate::ir::contract::ContractSpec;
use crate::ir::contract::QuoteSelection;
use crate::ir::contract::ResolvedQuoteSelection;
use crate::ir::spline::CallSpline;
use crate::ir::spline::ExpirySpline;
use crate::ir::spline::SplineSolution;

#[derive(Clone, Debug)]
pub(crate) struct FittedSurface {
    pub(crate) carry: Carry,
    pub(crate) spec: ContractSpec,
    pub(crate) quote_selection: Vec<ResolvedQuoteSelection>,
    pub(crate) slices: Vec<ExpirySpline>,
    pub(crate) solver_tol: f64,
}

impl FittedSurface {
    pub(crate) fn new(
        spline: SplineSolution,
        carry: Carry,
        spec: ContractSpec,
        quote_selection: Vec<ResolvedQuoteSelection>,
        solver_tol: f64,
    ) -> Self {
        let SplineSolution { slices } = spline;
        debug_assert_eq!(slices.len(), carry.maturities().len());
        debug_assert_eq!(slices.len(), quote_selection.len());
        Self {
            carry,
            spec,
            quote_selection,
            slices,
            solver_tol,
        }
    }

    pub(crate) fn as_ref(&self) -> SurfaceRef<'_> {
        SurfaceRef {
            carry: &self.carry,
            spec: self.spec,
            quote_selection: &self.quote_selection,
            slices: &self.slices,
            solver_tol: self.solver_tol,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SurfaceRef<'a> {
    pub(crate) carry: &'a Carry,
    pub(crate) spec: ContractSpec,
    pub(crate) quote_selection: &'a [ResolvedQuoteSelection],
    pub(crate) slices: &'a [ExpirySpline],
    pub(crate) solver_tol: f64,
}

impl<'a> SurfaceRef<'a> {
    pub(crate) fn n_expiries(self) -> usize {
        self.slices.len()
    }

    pub(crate) fn maturities(self) -> &'a [f64] {
        self.carry.maturities()
    }

    pub(crate) fn carry(self) -> &'a Carry {
        self.carry
    }

    pub(crate) fn spec(self) -> ContractSpec {
        self.spec
    }

    pub(crate) fn quote_selection(self) -> QuoteSelection {
        let first = self.quote_selection[0];
        if self.quote_selection.iter().any(|&rule| rule != first) {
            return QuoteSelection::ContractDefault;
        }
        match first {
            ResolvedQuoteSelection::All => QuoteSelection::All,
            ResolvedQuoteSelection::OtmOnly => QuoteSelection::OtmOnly,
        }
    }

    pub(crate) fn resolved_quote_selection(self) -> &'a [ResolvedQuoteSelection] {
        self.quote_selection
    }

    pub(crate) fn matching_expiry_index(self, expiry: &PreparedExpiry<'_>) -> Option<usize> {
        (0..self.n_expiries()).find(|&j| {
            expiry.matches_maturity(self.maturities()[j])
                && self
                    .carry
                    .calendar
                    .group_of(j)
                    .key()
                    .matches_contract(self.spec, expiry)
        })
    }

    pub(crate) fn quoted_strike_range(self, j: usize) -> Option<(f64, f64)> {
        self.slices[j].quoted_strike_range
    }

    pub(crate) fn curve(self, j: usize) -> &'a CallSpline {
        &self.slices[j].curve
    }

    pub(crate) fn resolve_zero(self, value: f64) -> f64 {
        if (-self.solver_tol..0.0).contains(&value) {
            0.0
        } else {
            value
        }
    }

    pub(crate) fn slice_width(self, j: usize) -> f64 {
        self.slices[j].width
    }

    pub(crate) fn reference_iv(self, j: usize) -> f64 {
        self.slices[j].width / self.maturities()[j].sqrt()
    }

    pub(crate) fn slices(self) -> &'a [ExpirySpline] {
        self.slices
    }

    pub(crate) fn solver_tol(self) -> f64 {
        self.solver_tol
    }
}
