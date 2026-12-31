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

//! Native entry points for unfold_py. All numerical work stays in Rust.

#![cfg_attr(
    not(test),
    deny(
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::unwrap_used
    )
)]

mod distribution;
mod error;
mod evaluate;
mod input;
mod pricer;
mod surface;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use pythonize::pythonize;

use crate::distribution::Distribution;
use crate::error::python_error;
use crate::pricer::Pricer;
use crate::surface::Expiry;
use crate::surface::InterpolatedExpiry;
use crate::surface::Surface;

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(unfold, module)?)?;
    module.add_function(wrap_pyfunction!(audit_surface, module)?)?;
    module.add_function(wrap_pyfunction!(score_quotes, module)?)?;
    module.add("SHAPE_TOL", unfold_bindings::SHAPE_TOL)?;
    module.add("AMERICAN_TOL", unfold_bindings::AMERICAN_TOL)?;
    module.add("TOL_TICKS", unfold_bindings::TOL_TICKS)?;
    module.add_class::<Surface>()?;
    module.add_class::<Expiry>()?;
    module.add_class::<InterpolatedExpiry>()?;
    module.add_class::<surface::DeltaPoint>()?;
    module.add_class::<surface::BlackGreeks>()?;
    module.add_class::<surface::SurfaceGreeks>()?;
    module.add_class::<surface::DualGreeks>()?;
    module.add_class::<surface::ModelFreeVariance>()?;
    module.add_class::<surface::VarianceBreakdown>()?;
    module.add_class::<Pricer>()?;
    module.add_class::<Distribution>()?;
    module.add_class::<distribution::Moments>()?;
    Ok(())
}

#[pyfunction(signature = (chain, config, anchor))]
fn unfold<'py>(
    py: Python<'py>,
    chain: &Bound<'py, PyAny>,
    config: Option<&Bound<'py, PyDict>>,
    anchor: Option<&Surface>,
) -> PyResult<(Surface, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let chain = input::chain(chain)?;
    let config = config.map(input::config).transpose()?.unwrap_or_default();
    let fit = py
        .detach(|| config.fit(&chain, anchor.map(|s| s.0.as_ref())))
        .map_err(python_error)?;
    Ok((
        Surface::new(fit.surface),
        pythonize(py, &fit.diagnostics)?,
        pythonize(py, &fit.audit)?,
    ))
}

#[pyfunction(signature = (surface, chain, tol, american_tol))]
fn audit_surface<'py>(
    py: Python<'py>,
    surface: &Surface,
    chain: Option<&Bound<'py, PyAny>>,
    tol: input::Number,
    american_tol: input::Number,
) -> PyResult<Bound<'py, PyAny>> {
    let chain = chain.map(input::chain).transpose()?;
    let report = py
        .detach(|| unfold_core::audit_surface(&surface.0, chain.as_ref(), tol.0, american_tol.0))
        .map_err(python_error)?;
    Ok(pythonize(py, &report)?)
}

#[pyfunction]
fn score_quotes<'py>(
    py: Python<'py>,
    surface: &Surface,
    chain: &Bound<'py, PyAny>,
    tol_ticks: input::Number,
) -> PyResult<Bound<'py, PyAny>> {
    let chain = input::chain(chain)?;
    let metrics = py
        .detach(|| unfold_core::score_quotes(&surface.0, &chain, tol_ticks.0))
        .map_err(python_error)?;
    Ok(pythonize(py, &metrics)?)
}
