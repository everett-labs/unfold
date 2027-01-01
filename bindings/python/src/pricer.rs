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

//! A pricer owns an expiry handle and borrows its surface for the entire
//! Python object's lifetime. The core can reuse its lazy tree schedules.

use pyo3::prelude::*;
use self_cell::self_cell;
use unfold_core::Pricer as CorePricer;

use crate::error::python_error;
use crate::input::Number;
use crate::input::contract;
use crate::input::kind as parse_kind;
use crate::input::rows;
use crate::surface::Expiry;

self_cell!(
    struct PricerCell {
        owner: Expiry,

        // OnceLock inside the core pricer makes the lifetime invariant.
        #[not_covariant]
        dependent: CorePricer,
    }
);

/// Reusable pricing view of one expiry. Changing coordinates returns a new
/// view with the same tree settings and leaves the original unchanged.
#[pyclass(frozen, module = "unfold_py")]
pub(crate) struct Pricer {
    inner: PricerCell,
    min_tree_steps: Option<usize>,
}

impl Pricer {
    pub(crate) fn new(expiry: Expiry, min_tree_steps: Option<usize>) -> PyResult<Self> {
        Self::build(expiry, min_tree_steps, Coordinate::Price)
    }

    fn build(
        expiry: Expiry,
        min_tree_steps: Option<usize>,
        coordinate: Coordinate,
    ) -> PyResult<Self> {
        let inner = PricerCell::try_new(expiry, |e| {
            let mut p = e.view().pricer();
            if let Some(steps) = min_tree_steps {
                p = p.with_min_tree_steps(steps).map_err(python_error)?;
            }
            Ok::<_, PyErr>(match coordinate {
                Coordinate::Price => p,
                Coordinate::Normalized => p.normalized(),
                Coordinate::LogMoneyness => p.log_moneyness(),
            })
        })?;
        Ok(Self {
            inner,
            min_tree_steps,
        })
    }

    fn with_coordinate(&self, coordinate: Coordinate) -> PyResult<Self> {
        Self::build(
            self.inner.borrow_owner().clone(),
            self.min_tree_steps,
            coordinate,
        )
    }
}

#[pymethods]
impl Pricer {
    /// Accept K / F and return normalized premiums.
    fn normalized(&self) -> PyResult<Self> {
        self.with_coordinate(Coordinate::Normalized)
    }

    /// Accept ln(K / F) and return normalized premiums. Zero is at the forward.
    fn log_moneyness(&self) -> PyResult<Self> {
        self.with_coordinate(Coordinate::LogMoneyness)
    }

    /// Price under the fitted exercise convention, in the active view's units.
    fn price(&self, py: Python<'_>, kind: &str, strike: Number) -> PyResult<f64> {
        let kind = parse_kind(kind, "kind")?;
        py.detach(|| self.inner.with_dependent(|_, p| p.price(kind, strike.0)))
            .map_err(python_error)
    }

    /// Price (kind, strike) pairs in the current coordinate, preserving order.
    fn prices(&self, contracts: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        self.inner.with_dependent(|_, p| prices(p, contracts))
    }

    /// Price under European exercise in the active view's units.
    fn european_price(&self, kind: &str, strike: Number) -> PyResult<f64> {
        let kind = parse_kind(kind, "kind")?;
        self.inner
            .with_dependent(|_, p| p.european_price(kind, strike.0))
            .map_err(python_error)
    }

    /// Exercise premium in the current units, including any intrinsic value floor.
    fn early_exercise_premium(&self, py: Python<'_>, kind: &str, strike: Number) -> PyResult<f64> {
        let kind = parse_kind(kind, "kind")?;
        py.detach(|| {
            self.inner
                .with_dependent(|_, p| p.early_exercise_premium(kind, strike.0))
        })
        .map_err(python_error)
    }
}

/// Shared by expiry and pricer queries, including coordinate-specific errors.
pub(crate) fn prices(pricer: &CorePricer<'_>, contracts: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let py = contracts.py();
    let mut batch = Vec::new();
    for (i, row) in rows(contracts, "contracts")?.enumerate() {
        match row.and_then(|row| contract(&row, i)) {
            Ok(pair) => batch.push(pair),
            Err(error) => {
                // Rust may reject a strike before the malformed Python row.
                py.detach(|| pricer.prices(&batch)).map_err(python_error)?;
                return Err(error);
            }
        }
    }

    py.detach(|| pricer.prices(&batch)).map_err(python_error)
}

enum Coordinate {
    Price,
    Normalized,
    LogMoneyness,
}
