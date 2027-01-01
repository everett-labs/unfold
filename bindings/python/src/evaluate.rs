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

//! A single native traversal for the requested plot columns.

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use unfold_bindings::DEFAULT_FIELDS;
use unfold_bindings::evaluate as columns;
use unfold_bindings::validate_evaluation;
use unfold_bindings::validate_fields;
use unfold_core::Surface;

use crate::error::python_error;
use crate::input::delta_basis;
use crate::input::number;
use crate::input::rows;

pub(crate) fn evaluate<'py>(
    surface: &Surface,
    index: usize,
    strikes: &Bound<'py, PyAny>,
    fields: Option<&Bound<'py, PyAny>>,
    basis: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let py = strikes.py();
    let basis = delta_basis(basis)?;
    let selected = select(fields)?;
    validate_evaluation(surface, index, &selected, basis).map_err(python_error)?;
    if let Some(ndim) = strikes.getattr_opt("ndim")? {
        if !ndim.eq(1)? {
            return Err(PyTypeError::new_err("strikes must be one-dimensional"));
        }
    }
    let mut points = Vec::new();
    for (i, row) in rows(strikes, "strikes")?.enumerate() {
        match row.and_then(|row| number(&row, &format!("strikes[{i}]"))) {
            Ok(k) => points.push(k),
            Err(error) => {
                py.detach(|| columns(surface, index, &points, &selected, basis))
                    .map_err(python_error)?;
                return Err(error);
            }
        }
    }
    let data = py
        .detach(|| columns(surface, index, &points, &selected, basis))
        .map_err(python_error)?;
    let result = PyDict::new(py);
    result.set_item("strike", points)?;
    for (key, values) in selected.into_iter().zip(data) {
        result.set_item(key, values)?;
    }
    Ok(result)
}

fn select(fields: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<String>> {
    let Some(fields) = fields else {
        return Ok(DEFAULT_FIELDS.map(str::to_owned).into());
    };
    let mut selected = Vec::new();
    for (i, field) in rows(fields, "fields")?.enumerate() {
        let name = field?
            .extract::<String>()
            .map_err(|_| PyTypeError::new_err(format!("fields[{i}] must be a string")))?;
        selected.push(name);
        // Check before reading a later field or consuming any strikes.
        validate_fields(&selected).map_err(python_error)?;
    }
    Ok(selected)
}
