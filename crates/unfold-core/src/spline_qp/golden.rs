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

//! Golden checks that need the fitted wing prior or the exact density knots.

use std::fs;
use std::path::Path;

use serde::Deserialize;
use serde::de::DeserializeOwned;

use crate::OptionChain;
use crate::unfold;

#[derive(Deserialize)]
struct Manifest {
    fixtures: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    file: String,
}

#[derive(Deserialize)]
struct Fixture {
    input: OptionChain,
    expected: Expected,
}

#[derive(Deserialize)]
struct Expected {
    prior: ExpectedPrior,
    invariants: Invariants,
    #[serde(default)]
    extra_assertions: PeakChecks,
}

#[derive(Deserialize)]
struct ExpectedPrior {
    #[serde(rename = "theta")]
    reference_total_variances: Vec<f64>,
    z_shift: Option<Vec<f64>>,
}

#[derive(Deserialize)]
struct Invariants {
    slice0_peaks: usize,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct PeakChecks {
    require_bimodal_slice0: bool,
    require_unimodal: bool,
}

fn read_json<T: DeserializeOwned>(file: &str) -> T {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(file);
    let data = fs::read(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    serde_json::from_slice(&data).unwrap_or_else(|e| panic!("parse {path:?}: {e}"))
}

pub(super) fn load_fixture(name: &str) -> OptionChain {
    read_json::<Fixture>(&format!("{}.json", name.to_ascii_lowercase())).input
}

fn count_peaks(density: &[f64]) -> usize {
    let threshold = 0.05 * density.iter().copied().fold(0.0_f64, f64::max);
    density
        .windows(3)
        .filter(|w| w[1] > w[0] && w[1] >= w[2] && w[1] > threshold)
        .count()
}

#[test]
fn golden_wing_prior_and_density_knots() {
    let manifest: Manifest = read_json("manifest.json");
    for Entry { file } in manifest.fixtures {
        let Fixture { input, expected } = read_json(&file);
        let fit = unfold(&input).unwrap_or_else(|e| panic!("unfold {file}: {e:?}"));
        let surface = &fit.surface;
        let prior = &surface.prior;
        let variances = &prior.reference_total_variances;
        let reference = &expected.prior.reference_total_variances;
        assert_eq!(variances.len(), reference.len(), "{file}: prior length");
        for (j, (&got, &target)) in variances.iter().zip(reference).enumerate() {
            let error = (got - target).abs() / target.max(1e-10);
            assert!(
                error <= 0.02,
                "{file}: prior variance[{j}] relative error {error:.2e}"
            );
        }
        if let Some(shifts) = expected.prior.z_shift {
            assert_eq!(prior.z_shift.len(), shifts.len(), "{file}: z_shift length");
            for (j, (&got, target)) in prior.z_shift.iter().zip(shifts).enumerate() {
                let error = (got - target).abs();
                assert!(error <= 0.05, "{file}: z_shift[{j}] error {error:.3e}");
            }
        }
        let checks = expected.extra_assertions;
        if checks.require_bimodal_slice0 {
            let peaks = count_peaks(&surface.f_nodes()[..surface.n_grid()]);
            assert!(
                expected.invariants.slice0_peaks >= 2,
                "{file}: expected bimodal fixture"
            );
            assert!(
                peaks >= 2,
                "{file}: expected bimodal first expiry, got {peaks} peaks"
            );
        }
        if checks.require_unimodal {
            for (j, row) in surface.f_nodes().chunks_exact(surface.n_grid()).enumerate() {
                assert_eq!(count_peaks(row), 1, "{file}: expected unimodal expiry {j}");
            }
        }
    }
}
