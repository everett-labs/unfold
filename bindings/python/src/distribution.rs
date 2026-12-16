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

//! Coordinate views over an expiry's risk-neutral terminal distribution.

use pyo3::prelude::*;

use crate::input::Number;
use crate::surface::Expiry;

enum Coordinate {
    Price,
    Normalized,
    LogReturns,
}

/// Risk-neutral distribution in price, normalized or log-return coordinates.
#[pyclass(frozen, module = "unfold_py")]
pub(crate) struct Distribution {
    expiry: Expiry,
    coordinate: Coordinate,
}

impl Distribution {
    pub(crate) fn new(expiry: Expiry) -> Self {
        Self {
            expiry,
            coordinate: Coordinate::Price,
        }
    }

    fn view(&self) -> unfold_core::Distribution<'_> {
        let d = self.expiry.view().distribution();
        match self.coordinate {
            Coordinate::Price => d,
            Coordinate::Normalized => d.normalized(),
            Coordinate::LogReturns => d.log_returns(),
        }
    }
}

#[pymethods]
impl Distribution {
    /// Return a view in units of the forward, leaving this view unchanged.
    fn normalized(&self) -> Self {
        Self {
            expiry: self.expiry.clone(),
            coordinate: Coordinate::Normalized,
        }
    }

    /// Return a view in natural log returns relative to the forward.
    fn log_returns(&self) -> Self {
        Self {
            expiry: self.expiry.clone(),
            coordinate: Coordinate::LogReturns,
        }
    }

    /// Fitted probability in the selected two-sided strike span, or None if absent.
    /// A single strike gives zero. All coordinate views report the same coverage.
    #[getter]
    fn quoted_mass(&self) -> Option<f64> {
        self.view().quoted_mass()
    }

    /// Probability density per unit of the current coordinate.
    fn density(&self, value: Number) -> f64 {
        self.view().density(value.0)
    }

    /// Probability of finishing at or below value.
    fn cdf(&self, value: Number) -> f64 {
        self.view().cdf(value.0)
    }

    /// Probability of finishing strictly above value.
    fn prob_above(&self, value: Number) -> f64 {
        self.view().prob_above(value.0)
    }

    /// Probability of finishing in (lo, hi].
    fn prob_between(&self, lo: Number, hi: Number) -> f64 {
        self.view().prob_between(lo.0, hi.0)
    }

    /// Quantile in the current coordinate, or None unless 0 < p < 1.
    fn quantile(&self, p: Number) -> Option<f64> {
        self.view().quantile(p.0)
    }
}
