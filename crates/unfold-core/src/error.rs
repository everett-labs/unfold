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

//! Error types and [`exn`]-backed result aliases for `unfold-core`.
//!
//! Public APIs return [`Result<T>`] (`exn::Result<T, UnfoldError>`), preserving both a flat,
//! machine-readable [`ErrorKind`] at the crate boundary and the full causal context tree with
//! source locations in [`Exn<UnfoldError>`].

use core::error::Error;
use core::fmt;

pub use exn::Exn;

/// Result alias used throughout `unfold-core`.
pub type Result<T> = exn::Result<T, UnfoldError>;

/// Machine-readable classification of an [`UnfoldError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Option chain lacks enough valid two-sided quotes or anchors to identify carry, prior, or
    /// surface parameters.
    InsufficientQuotes,
    /// Input chain, contract specification, or configuration contains invalid values.
    InvalidInput,
    /// Underlying conic QP / LP solver failed to initialize or converge.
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

/// Flat, context-bearing error exposed at the `unfold-core` public boundary.
///
/// Wrapped inside [`Exn<UnfoldError>`] so callers can inspect [`UnfoldError::kind`] directly via
/// deref while retaining the full causal error tree and call-site locations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnfoldError {
    kind: ErrorKind,
    message: String,
}

impl UnfoldError {
    /// Create a new [`UnfoldError`] with an explicit [`ErrorKind`] and message.
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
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

    /// Returns the human-readable detail message of this error.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for UnfoldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind, self.message)
    }
}

impl Error for UnfoldError {}

/// Internal helper to attach stage context to an [`Exn<UnfoldError>`] while preserving its
/// [`ErrorKind`].
pub(crate) trait ResultContextExt<T> {
    fn with_context(self, message: impl FnOnce() -> String) -> Result<T>;
}

impl<T> ResultContextExt<T> for Result<T> {
    #[track_caller]
    fn with_context(self, message: impl FnOnce() -> String) -> Result<T> {
        match self {
            Ok(v) => Ok(v),
            Err(err) => {
                let kind = err.kind();
                Err(err.raise(UnfoldError::new(kind, message())))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use exn::bail;

    use super::*;

    fn inner() -> Result<()> {
        bail!(UnfoldError::insufficient_quotes("empty option chain"));
    }

    #[test]
    fn test_exn_preserves_kind_and_context_tree() {
        let err = inner()
            .with_context(|| "carry estimation failed".to_string())
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InsufficientQuotes);
        assert_eq!(err.message(), "carry estimation failed");
        let rendered = format!("{err:?}");
        assert!(rendered.contains("carry estimation failed"), "{rendered}");
        assert!(rendered.contains("empty option chain"), "{rendered}");
    }
}
