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

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use self_cell::self_cell;
use unfold_bindings::Coordinate;
use unfold_bindings::Restriction;

use crate::error::python_error;
use crate::input::Number;
use crate::input::number;
use crate::input::rows;
use crate::surface::Expiry;
use crate::surface::InterpolatedExpiry;

#[pyclass(frozen, get_all, module = "unfold_py")]
pub(crate) struct Moments {
    mean: f64,
    variance: f64,
    skewness: Option<f64>,
    excess_kurtosis: Option<f64>,
}

#[derive(Clone)]
pub(crate) enum Source {
    Fitted(Expiry),
    Interpolated(InterpolatedExpiry),
}

impl Source {
    fn base(&self) -> (unfold_core::Distribution<'_>, f64) {
        match self {
            Self::Fitted(e) => {
                let view = e.view();
                (view.distribution(), view.forward())
            }
            Self::Interpolated(e) => (e.view().distribution(), e.view().forward()),
        }
    }
}

self_cell!(
    struct DistributionCell {
        owner: Source,
        #[covariant]
        dependent: CoreDistribution,
    }
);

/// Risk-neutral distribution in price, normalized or log-return coordinates.
#[pyclass(frozen, module = "unfold_py")]
pub(crate) struct Distribution {
    cell: DistributionCell,
    coordinate: Coordinate,
    bounds: Option<Restriction>,
}

impl Distribution {
    pub(crate) fn new(source: Source) -> Self {
        Self {
            cell: DistributionCell::new(source, |s| s.base().0),
            coordinate: Coordinate::Price,
            bounds: None,
        }
    }

    fn rebuild(&self, coordinate: Coordinate, bounds: Option<Restriction>) -> PyResult<Self> {
        let cell = DistributionCell::try_new(self.cell.borrow_owner().clone(), |source| {
            let (base, forward) = source.base();
            coordinate
                .distribution_of(base, forward, bounds)
                .map_err(python_error)
        })?;
        Ok(Self {
            cell,
            coordinate,
            bounds,
        })
    }

    fn view(&self) -> &CoreDistribution<'_> {
        self.cell.borrow_dependent()
    }
}

#[pymethods]
impl Distribution {
    /// Return a view in units of the forward, leaving this view unchanged.
    fn normalized(&self) -> PyResult<Self> {
        self.rebuild(Coordinate::Normalized, self.bounds)
    }

    /// Return a view in natural log returns relative to the forward.
    fn log_returns(&self) -> PyResult<Self> {
        self.rebuild(Coordinate::LogReturns, self.bounds)
    }

    /// Fitted probability in the selected two-sided strike span, or None if absent.
    /// A single strike gives zero. All coordinate views report the same coverage.
    #[getter]
    fn quoted_mass(&self) -> Option<f64> {
        self.view().quoted_mass()
    }

    /// Probability density per unit of the current coordinate.
    ///
    /// Each fitted component is normalized by its total resolved mass before blending.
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

    /// Intersect the current support with bounds in this view's units.
    #[pyo3(signature = (low=None, high=None))]
    fn condition(&self, low: Option<Number>, high: Option<Number>) -> PyResult<Self> {
        let (base, forward) = self.cell.borrow_owner().base();
        let bounds = self
            .coordinate
            .condition_of(
                base,
                forward,
                self.bounds,
                low.map(|v| v.0),
                high.map(|v| v.0),
            )
            .map_err(python_error)?;
        self.rebuild(self.coordinate, Some(bounds))
    }

    fn mean(&self) -> PyResult<f64> {
        self.view().mean().map_err(python_error)
    }

    fn mode(&self) -> PyResult<Option<f64>> {
        self.view().mode().map_err(python_error)
    }

    fn moments(&self) -> PyResult<Moments> {
        let m = self.view().moments().map_err(python_error)?;
        Ok(Moments {
            mean: m.mean,
            variance: m.variance,
            skewness: m.skewness,
            excess_kurtosis: m.excess_kurtosis,
        })
    }

    fn densities(&self, values: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        Ok(self.view().densities(&grid(values, "values")?))
    }

    fn cdfs(&self, values: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        Ok(self.view().cdfs(&grid(values, "values")?))
    }

    fn probs_above(&self, values: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        Ok(self.view().probs_above(&grid(values, "values")?))
    }

    fn quantiles(&self, probs: &Bound<'_, PyAny>) -> PyResult<Vec<Option<f64>>> {
        Ok(self.view().quantiles(&grid(probs, "probs")?))
    }
}

fn grid(values: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    if let Some(ndim) = values.getattr_opt("ndim")? {
        if !ndim.eq(1)? {
            return Err(PyTypeError::new_err(format!(
                "{name} must be one-dimensional"
            )));
        }
    }

    rows(values, name)?
        .enumerate()
        .map(|(i, row)| number(&row?, &format!("{name}[{i}]")))
        .collect()
}

type CoreDistribution<'a> = unfold_core::Distribution<'a>;
