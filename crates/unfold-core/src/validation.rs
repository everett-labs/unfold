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

//! Scalar checks shared by the fitting stages.

use std::ops::RangeInclusive;

use exn::bail;

use crate::error::Result;
use crate::error::UnfoldError;

#[track_caller]
pub(crate) fn count(field: &str, value: usize, range: RangeInclusive<usize>) -> Result<()> {
    if !range.contains(&value) {
        bail!(UnfoldError::invalid_input(format!(
            "{field} must be in {range:?}, got {value}"
        )));
    }
    Ok(())
}

#[track_caller]
pub(crate) fn positive(field: &str, value: f64) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        bail!(UnfoldError::invalid_input(format!(
            "{field} must be finite and positive, got {value}"
        )));
    }
    Ok(())
}

#[track_caller]
pub(crate) fn non_negative(field: &str, value: f64) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        bail!(UnfoldError::invalid_input(format!(
            "{field} must be finite and non-negative, got {value}"
        )));
    }
    Ok(())
}
