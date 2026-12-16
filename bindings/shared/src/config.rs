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

//! Deserialize partial records directly into the core's defaulted configuration.

use serde::Deserialize;
use unfold_core::Engine;
use unfold_core::Fit;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::QuoteSelection;
use unfold_core::Surface;
use unfold_core::config::AmericanConfig;
use unfold_core::config::CarryConfig;
use unfold_core::config::SplineConfig;

pub const SHAPE_TOL: f64 = 1e-6;
pub const AMERICAN_TOL: f64 = 1e-3;
pub const TOL_TICKS: f64 = 1e-4;

#[derive(Default, Deserialize)]
#[serde(transparent)]
pub struct Config(#[serde(with = "Settings")] FitConfig);

impl Config {
    pub fn fit(self, chain: &OptionChain, anchor: Option<&Surface>) -> unfold_core::Result<Fit> {
        let engine = Engine::new(self.0)?;
        match anchor {
            Some(surface) => engine.fit_anchored(chain, surface),
            None => engine.fit(chain),
        }
    }
}

#[derive(Deserialize)]
#[serde(
    remote = "FitConfig",
    default = "FitConfig::default",
    deny_unknown_fields
)]
struct Settings {
    #[serde(with = "Selection")]
    quote_selection: QuoteSelection,
    #[serde(with = "Carry")]
    carry: CarryConfig,
    #[serde(with = "American")]
    american: AmericanConfig,
    #[serde(with = "Spline")]
    spline: SplineConfig,
    run_audit: bool,
}

#[derive(Deserialize)]
#[serde(remote = "QuoteSelection", rename_all = "snake_case")]
enum Selection {
    ContractDefault,
    All,
    OtmOnly,
}

#[derive(Deserialize)]
#[serde(
    remote = "CarryConfig",
    default = "CarryConfig::default",
    deny_unknown_fields
)]
struct Carry {
    allow_negative_rates: bool,
    max_rate: f64,
}

#[derive(Deserialize)]
#[serde(
    remote = "AmericanConfig",
    default = "AmericanConfig::default",
    deny_unknown_fields
)]
struct American {
    #[cfg_attr(target_arch = "wasm32", serde(deserialize_with = "count"))]
    max_iterations: usize,
    tolerance_ticks: f64,
    #[cfg_attr(target_arch = "wasm32", serde(deserialize_with = "count"))]
    min_tree_steps: usize,
}

#[derive(Deserialize)]
#[serde(
    remote = "SplineConfig",
    default = "SplineConfig::default",
    deny_unknown_fields
)]
struct Spline {
    #[cfg_attr(target_arch = "wasm32", serde(deserialize_with = "count"))]
    max_intervals: usize,
    density_smooth: f64,
    tenor_smooth: f64,
    noise_floor_vp: f64,
    anchor_weight: f64,
    solver_tol: f64,
    #[cfg_attr(target_arch = "wasm32", serde(deserialize_with = "count"))]
    max_cal_refinements: usize,
    left_tail_alpha: Option<f64>,
    right_tail_lambda: Option<f64>,
}

// The JS MessagePack encoder sends even integer-valued numbers as doubles.
#[cfg(target_arch = "wasm32")]
fn count<'de, D: serde::Deserializer<'de>>(input: D) -> Result<usize, D::Error> {
    let value = f64::deserialize(input)?;
    if !(0.0..=u32::MAX as f64).contains(&value) || value.fract() != 0.0 {
        return Err(serde::de::Error::custom(
            "expected a nonnegative 32-bit integer",
        ));
    }
    Ok(value as usize)
}
