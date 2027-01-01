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

//! Error types, scalar validation helpers, and [`exn`]-backed result aliases for `unfold-core`.
//!
//! Public APIs return [`Result<T>`] (`exn::Result<T, UnfoldError>`), preserving both a flat,
//! machine-readable [`ErrorKind`] at the crate boundary and the full causal context tree with
//! source locations in [`Exn<UnfoldError>`].

use core::error::Error;
use core::fmt;
use std::sync::OnceLock;

use exn::bail;
use serde::Deserialize;
use serde::Serialize;

pub use exn::Exn;

/// A value or an [`UnfoldError`] with its chain of causes.
pub type Result<T> = exn::Result<T, UnfoldError>;

/// Convergence status of the final spline solve.
///
/// Both variants require a finite solution. Other outcomes return a fit error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum SolverStatus {
    /// Met the requested tolerances.
    Solved,
    /// Met the solver's relaxed tolerances.
    AlmostSolved,
}

/// Machine-readable classification of an [`UnfoldError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Too few quotes or anchors for a fit, or no qualifying bid/ask spreads to score.
    InsufficientQuotes,
    /// Invalid chain, contract specification, configuration or query argument.
    InvalidInput,
    /// An optimization or calibration failed, produced a non-finite result, or
    /// exhausted its iteration or refinement budget before converging.
    SolverFailure,
}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InsufficientQuotes => f.write_str("insufficient quotes"),
            Self::InvalidInput => f.write_str("invalid input"),
            Self::SolverFailure => f.write_str("solver failure"),
        }
    }
}

/// A fitting, validation or query error with a category and a message.
///
/// Use [`Self::kind`] to decide how to handle an error. Format the enclosing
/// [`Exn`] with `{:?}` to include causes and source locations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnfoldError {
    kind: ErrorKind,
    message: String,
    // Exn exposes its top frame by shared reference. Record attribution in place
    // so adding indices never adds a duplicate cause or changes the error location.
    expiry_indices: OnceLock<Box<[usize]>>,
}

impl UnfoldError {
    /// Create a new [`UnfoldError`] with an explicit [`ErrorKind`] and message.
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            expiry_indices: OnceLock::new(),
        }
    }

    /// Create an [`ErrorKind::InsufficientQuotes`] error.
    pub fn insufficient_quotes(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::InsufficientQuotes, message)
    }

    /// Create an [`ErrorKind::InvalidInput`] error.
    pub fn invalid_input(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::InvalidInput, message)
    }

    /// Create an [`ErrorKind::SolverFailure`] error.
    pub fn solver_failure(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::SolverFailure, message)
    }

    /// Returns the structured [`ErrorKind`] of this error.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// Zero-based positions in the caller's original expiry list, sorted and unique.
    /// Use these to index the input chain before sorting by maturity.
    /// Empty for whole-chain errors, configuration errors and standalone queries.
    pub fn expiry_indices(&self) -> &[usize] {
        self.expiry_indices.get().map_or(&[], Box::as_ref)
    }

    pub(crate) fn with_expiry_indices(self, indices: impl IntoIterator<Item = usize>) -> Self {
        self.attach_expiries(indices);
        self
    }

    pub(crate) fn context(&self, kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            expiry_indices: self.expiry_indices.clone(),
        }
    }

    /// Returns the human-readable detail message of this error.
    pub fn message(&self) -> &str {
        &self.message
    }

    fn attach_expiries(&self, indices: impl IntoIterator<Item = usize>) {
        let mut indices = indices.into_iter().peekable();
        if indices.peek().is_some() {
            self.expiry_indices.get_or_init(|| {
                let mut indices: Vec<_> = indices.collect();
                indices.sort_unstable();
                indices.dedup();
                indices.into_boxed_slice()
            });
        }
    }
}

impl fmt::Display for UnfoldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind, self.message)
    }
}

impl Error for UnfoldError {}

/// Internal helper to attach stage context to an [`Exn<UnfoldError>`] while preserving its
/// [`ErrorKind`] and the most specific expiry attribution.
pub(crate) trait ResultContextExt<T> {
    fn with_context(self, message: impl FnOnce() -> String) -> Result<T>;
    fn at_expiries(self, indices: impl IntoIterator<Item = usize>) -> Result<T>;
}

impl<T> ResultContextExt<T> for Result<T> {
    #[track_caller]
    fn with_context(self, message: impl FnOnce() -> String) -> Result<T> {
        match self {
            Ok(v) => Ok(v),
            Err(err) => {
                let context = err.context(err.kind(), message());
                Err(err.raise(context))
            }
        }
    }

    fn at_expiries(self, indices: impl IntoIterator<Item = usize>) -> Result<T> {
        self.inspect_err(|err| err.attach_expiries(indices))
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn inner() -> Result<()> {
        bail!(UnfoldError::insufficient_quotes("empty option chain"));
    }

    #[test]
    fn exn_preserves_kind_and_context_tree() {
        let err = inner()
            .at_expiries([4, 1, 4])
            .with_context(|| "carry estimation failed".to_string())
            .at_expiries([0, 1, 2, 3, 4])
            .unwrap_err();
        assert_eq!(err.expiry_indices(), &[1, 4]);
        assert_eq!(err.kind(), ErrorKind::InsufficientQuotes);
        assert_eq!(err.message(), "carry estimation failed");
        let rendered = format!("{err:?}");
        assert!(rendered.contains("carry estimation failed"), "{rendered}");
        assert_eq!(
            rendered.matches("empty option chain").count(),
            1,
            "{rendered}"
        );
    }
}
