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

use serde::Serialize;
use unfold_core::Exn;
use unfold_core::UnfoldError;

/// Outer Rust error and all underlying messages in depth-first order, without paths.
#[derive(Debug, Serialize)]
pub struct Failure {
    pub kind: String,
    pub message: String,
    pub causes: Vec<String>,
    pub expiry_indices: Vec<usize>,
}

impl From<Exn<UnfoldError>> for Failure {
    fn from(err: Exn<UnfoldError>) -> Self {
        let mut causes = Vec::new();
        let mut pending = err.frame().children().iter().rev().collect::<Vec<_>>();
        while let Some(frame) = pending.pop() {
            causes.push(frame.error().to_string());
            pending.extend(frame.children().iter().rev());
        }
        Self {
            kind: format!("{:?}", err.kind()),
            message: err.message().into(),
            causes,
            expiry_indices: err.expiry_indices().to_vec(),
        }
    }
}

#[cfg(test)]
mod tests {
    use unfold_core::ContractSpec;
    use unfold_core::ExerciseStyle;
    use unfold_core::ExpiryQuotes;
    use unfold_core::OptionChain;
    use unfold_core::Quote;

    use super::*;

    #[test]
    fn failure_preserves_input_expiry_indices() {
        let expiry = |t| ExpiryQuotes::new(t, vec![Quote::call(100.0, 1.0, 2.0)]);
        let chain = OptionChain::new(
            ContractSpec::linear_spot(ExerciseStyle::European),
            0.01,
            vec![expiry(0.5), expiry(0.1), expiry(0.5)],
        );
        let failure = Failure::from(chain.validate().unwrap_err());
        assert_eq!(failure.expiry_indices, [0, 2]);
    }

    #[test]
    fn failure_preserves_siblings_and_nested_causes() {
        let first = Exn::new(UnfoldError::invalid_input("detail"))
            .raise(UnfoldError::invalid_input("first"));
        let second = Exn::new(UnfoldError::insufficient_quotes("second"));
        let outer = Exn::raise_all(UnfoldError::solver_failure("outer"), [first, second]);
        let failure = Failure::from(outer);
        assert_eq!(failure.kind, "SolverFailure");
        assert_eq!(failure.message, "outer");
        assert!(failure.expiry_indices.is_empty());
        assert_eq!(
            failure.causes,
            [
                "invalid input: first",
                "invalid input: detail",
                "insufficient quotes: second",
            ]
        );
    }
}
