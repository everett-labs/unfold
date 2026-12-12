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

//! Borrowed views of fitted expiries.

use std::fmt;

use crate::carry::CarrySource;
use crate::spline_qp::Surface;

/// One fitted expiry, borrowed from a [`Surface`].
///
/// Use [`Surface::expiries`] to visit fitted expiries in ascending maturity order.
/// For a single column across all maturities, use [`Surface::carry`].
#[derive(Clone, Copy)]
pub struct Expiry<'a> {
    surface: &'a Surface,
    index: usize,
}

impl Surface {
    /// Fitted expiry at a zero-based index in ascending maturity order.
    /// Returns `None` if the index is out of bounds.
    pub fn expiry(&self, index: usize) -> Option<Expiry<'_>> {
        (index < self.n_expiries()).then_some(Expiry {
            surface: self,
            index,
        })
    }

    /// Find a fitted expiry by its exact, case-sensitive label.
    /// Expiries without a label are skipped.
    pub fn expiry_by_label(&self, label: &str) -> Option<Expiry<'_>> {
        self.expiries().find(|expiry| expiry.label() == Some(label))
    }

    /// All fitted expiries in ascending maturity order, including unlabelled ones.
    ///
    /// ```
    /// # fn example(surface: &unfold_core::Surface) {
    /// for expiry in surface.expiries() {
    ///     println!("T={} F={}", expiry.maturity(), expiry.forward());
    /// }
    /// # }
    /// ```
    pub fn expiries(&self) -> impl ExactSizeIterator<Item = Expiry<'_>> + DoubleEndedIterator {
        (0..self.n_expiries()).map(|index| Expiry {
            surface: self,
            index,
        })
    }
}

impl<'a> Expiry<'a> {
    /// Label supplied with the quotes, if any.
    pub fn label(&self) -> Option<&'a str> {
        self.surface.carry().labels()[self.index].as_deref()
    }

    /// Time to expiry in years.
    pub fn maturity(&self) -> f64 {
        self.surface.carry().maturities()[self.index]
    }

    /// Forward price F(T).
    pub fn forward(&self) -> f64 {
        self.surface.carry().forwards()[self.index]
    }

    /// Discount factor D(T) for upfront linear contracts.
    pub fn discount_factor(&self) -> Option<f64> {
        self.surface
            .carry()
            .discount_factors()
            .map(|d| d[self.index])
    }

    /// Prepaid forward D(T) F(T) for upfront linear contracts.
    pub fn prepaid_forward(&self) -> Option<f64> {
        self.surface
            .carry()
            .prepaid_forwards()
            .map(|a| a[self.index])
    }

    /// Continuously compounded zero rate for upfront linear contracts.
    pub fn zero_rate(&self) -> Option<f64> {
        self.surface.carry().zero_rates().map(|r| r[self.index])
    }

    /// Total implied yield including discrete dividends, for linear spot options.
    pub fn implied_yield(&self) -> Option<f64> {
        self.surface.carry().implied_yields().map(|q| q[self.index])
    }

    /// How the forward at this maturity was obtained.
    pub fn carry_source(&self) -> CarrySource {
        self.surface.carry().sources()[self.index]
    }
}

impl fmt::Debug for Expiry<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Expiry")
            .field("label", &self.label())
            .field("maturity", &self.maturity())
            .field("forward", &self.forward())
            .finish_non_exhaustive()
    }
}
