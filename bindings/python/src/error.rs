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

//! Preserve the common error payload and Python's catch hierarchy.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use unfold_bindings::Failure;
use unfold_core::ErrorKind;
use unfold_core::Exn;
use unfold_core::UnfoldError;

pyo3::import_exception!(unfold_py, InvalidInputError);
pyo3::import_exception!(unfold_py, InsufficientQuotesError);
pyo3::import_exception!(unfold_py, SolverError);

pub(crate) fn invalid(message: String) -> PyErr {
    InvalidInputError::new_err(message)
}

pub(crate) fn python_error(err: Exn<UnfoldError>) -> PyErr {
    let kind = err.kind();
    let failure = Failure::from(err);
    let args = (failure.message, failure.causes, failure.expiry_indices);
    match kind {
        ErrorKind::InvalidInput => InvalidInputError::new_err(args),
        ErrorKind::InsufficientQuotes => InsufficientQuotesError::new_err(args),
        ErrorKind::SolverFailure => SolverError::new_err(args),
        _ => PyRuntimeError::new_err(args),
    }
}
