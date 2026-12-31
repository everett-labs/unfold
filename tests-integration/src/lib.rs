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

//! Workspace integration test harness for `unfold-core`.

pub mod harness;
pub mod snapshot;
pub mod spot;

use std::f64::consts::SQRT_2;
use std::fs;
use std::path::Path;
use std::path::PathBuf;

use serde::Deserialize;
use unfold_core::CalibrationConfidence;
use unfold_core::Fit;
use unfold_core::OptionChain;
use unfold_core::OptionKind;

/// Convenience result alias for integration tests that mix error types.
pub type TestResult<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Path to the workspace `fixtures/` directory.
pub fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tests-integration has workspace root parent")
        .join("fixtures")
}

/// Load the input [`OptionChain`] for a named fixture under `fixtures/{name}.json`.
pub fn load_fixture(name: &str) -> OptionChain {
    #[derive(Deserialize)]
    struct FixtureFile {
        input: OptionChain,
    }

    let path = fixtures_dir().join(format!("{name}.json"));
    let bytes = fs::read(&path)
        .unwrap_or_else(|err| panic!("failed to read fixture {}: {err}", path.display()));
    let fixture: FixtureFile = serde_json::from_slice(&bytes)
        .unwrap_or_else(|err| panic!("failed to parse fixture {}: {err}", path.display()));
    fixture.input
}

/// Assert that a fit's audit passed, including calendar checks when pairs were checked.
pub fn assert_audit_passed(fit: &Fit) {
    let audit = fit.audit.as_ref().expect("fit should include an audit");
    assert!(audit.passed, "{audit:?}");
    if let Some(cal) = audit.calendar {
        if cal.checked_pairs > 0 {
            assert_eq!(cal.passed, Some(true), "{audit:?}");
        }
    }
}

/// Assert ordering, finiteness, and non-negativity invariants on [`CalibrationConfidence`].
pub fn assert_confidence_invariants(conf: &CalibrationConfidence) {
    assert!(conf.reasons.windows(2).all(|w| w[0] < w[1]), "{conf:?}");
    for indices in [
        &conf.weak_forwards,
        &conf.weak_discounts,
        &conf.rate_disagreement,
        &conf.dividend_disagreement,
    ] {
        assert!(indices.windows(2).all(|w| w[0] < w[1]), "{conf:?}");
    }
    if let Some(gap) = conf.max_rate_gap_bp {
        assert!(gap.is_finite() && gap >= 0.0, "{conf:?}");
    }
    if let Some(gap) = conf.max_dividend_gap_ticks {
        assert!(gap.is_finite() && gap >= 0.0, "{conf:?}");
    }
    if let Some(suspect) = conf.suspect_strike {
        assert!(
            suspect.strike.is_finite() && suspect.strike > 0.0,
            "{conf:?}"
        );
        assert!(
            suspect.score.is_finite() && suspect.score >= 0.0,
            "{conf:?}"
        );
    }
    if let Some(sensitivity) = conf.sensitivity {
        for value in [
            sensitivity.forward_ticks,
            sensitivity.spot_ticks,
            sensitivity.discount_bp,
            sensitivity.dividend_ticks,
        ] {
            assert!(value.is_finite() && value >= 0.0, "{conf:?}");
        }
    }
}

/// Independent Black-76 reference for generating quotes and checking IV round trips.
/// Prices are in units of the prepaid forward, with `x = K/F` and `w = IV² T`.
pub fn reference_call(x: f64, w: f64) -> f64 {
    assert!(x.is_finite() && x > 0.0 && w.is_finite() && w >= 0.0);
    if w == 0.0 {
        return (1.0 - x).max(0.0);
    }
    let cdf = |z: f64| 0.5 * libm::erfc(-z / SQRT_2);
    let d1 = (0.5 * w - x.ln()) / w.sqrt();
    cdf(d1) - x * cdf(d1 - w.sqrt())
}

/// Independent binomial rollback for upfront American options on driftless futures.
pub fn reference_american_futures(
    kind: OptionKind,
    level: f64,
    strike: f64,
    rate: f64,
    vol: f64,
    dt: f64,
    steps: usize,
) -> f64 {
    let sign = if kind == OptionKind::Call { 1. } else { -1. };
    let up = (vol * dt.sqrt()).exp();
    let p = 1. / (1. + up);
    let discount = (-rate * dt).exp();
    let mut values = vec![0.; steps + 2];
    for n in (0..=steps).rev() {
        let mut f = level * up.powi(-(n as i32));
        for i in 0..=n {
            let hold = discount * ((1. - p) * values[i] + p * values[i + 1]);
            values[i] = hold.max(sign * (f - strike));
            f *= up * up;
        }
    }
    values[0]
}
