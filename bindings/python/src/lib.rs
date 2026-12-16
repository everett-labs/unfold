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

mod distribution;
mod error;
mod evaluate;
mod input;
mod pricer;
mod surface;

use pyo3::prelude::*;
use pythonize::pythonize;

use crate::distribution::Distribution;
use crate::error::python_error;
use crate::pricer::Pricer;
use crate::surface::Expiry;
use crate::surface::Surface;

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(unfold, module)?)?;
    module.add_class::<Surface>()?;
    module.add_class::<Expiry>()?;
    module.add_class::<Pricer>()?;
    module.add_class::<Distribution>()?;
    module.add_class::<distribution::Moments>()?;
    Ok(())
}

#[pyfunction]
fn unfold<'py>(
    py: Python<'py>,
    chain: &Bound<'py, PyAny>,
) -> PyResult<(Surface, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let chain = input::chain(chain)?;
    let fit = py
        .detach(|| unfold_core::unfold(&chain))
        .map_err(python_error)?;
    Ok((
        Surface::new(fit.surface),
        pythonize(py, &fit.diagnostics)?,
        pythonize(py, &fit.audit)?,
    ))
}
