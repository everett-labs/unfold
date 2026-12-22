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
    #[serde(skip)]
    solver: unfold_core::AmericanSolver,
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
#[cfg(any(target_arch = "wasm32", test))]
fn count<'de, D: serde::Deserializer<'de>>(input: D) -> Result<usize, D::Error> {
    let value = f64::deserialize(input)?;
    if !(0.0..=u32::MAX as f64).contains(&value) || value.fract() != 0.0 {
        return Err(serde::de::Error::custom(
            "expected a nonnegative 32-bit integer",
        ));
    }
    Ok(value as usize)
}

#[cfg(test)]
mod tests {
    use Value::*;
    use serde::Deserializer;
    use serde::de::IntoDeserializer;
    use serde::de::Visitor;
    use serde::de::value::Error;
    use serde::de::value::F64Deserializer;
    use serde::de::value::MapDeserializer;

    use super::*;

    // Feed heterogeneous records to Serde without a wire-format dependency.
    enum Value {
        Flag(bool),
        Number(f64),
        Tail(f64),
        Variant(&'static str),
        Record(Vec<(&'static str, Value)>),
    }

    impl<'de> IntoDeserializer<'de, Error> for Value {
        type Deserializer = Self;

        fn into_deserializer(self) -> Self {
            self
        }
    }

    impl<'de> Deserializer<'de> for Value {
        type Error = Error;

        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
            match self {
                Flag(v) => visitor.visit_bool(v),
                Number(v) => visitor.visit_f64(v),
                Tail(v) => visitor.visit_some(v.into_deserializer()),
                Variant(v) => visitor.visit_enum(v.into_deserializer()),
                Record(fields) => visitor.visit_map(MapDeserializer::new(fields.into_iter())),
            }
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf
            option unit unit_struct newtype_struct seq tuple tuple_struct map struct
            enum identifier ignored_any
        }
    }

    #[test]
    fn partial_records_preserve_core_defaults() {
        let defaults = FitConfig::default();
        let Config(empty) = Config::deserialize(Record(vec![])).unwrap();
        assert_eq!(empty.quote_selection, defaults.quote_selection);
        assert_eq!(empty.run_audit, defaults.run_audit);
        assert_eq!(empty.carry.max_rate, defaults.carry.max_rate);
        assert_eq!(
            empty.american.max_iterations,
            defaults.american.max_iterations
        );
        assert_eq!(
            empty.spline.left_tail_alpha,
            defaults.spline.left_tail_alpha
        );
        assert_eq!(
            empty.spline.right_tail_lambda,
            defaults.spline.right_tail_lambda
        );

        let Config(cfg) = Config::deserialize(Record(vec![
            ("quote_selection", Variant("otm_only")),
            ("carry", Record(vec![("allow_negative_rates", Flag(true))])),
            ("american", Record(vec![("tolerance_ticks", Number(0.5))])),
            (
                "spline",
                Record(vec![
                    ("left_tail_alpha", Tail(2.0)),
                    ("right_tail_lambda", Tail(3.0)),
                ]),
            ),
        ]))
        .unwrap();
        assert_eq!(cfg.quote_selection, QuoteSelection::OtmOnly);
        assert_eq!(cfg.run_audit, defaults.run_audit);
        assert!(cfg.carry.allow_negative_rates);
        assert_eq!(cfg.carry.max_rate, defaults.carry.max_rate);
        assert_eq!(cfg.american.tolerance_ticks, 0.5);
        assert_eq!(
            cfg.american.min_tree_steps,
            defaults.american.min_tree_steps
        );
        assert_eq!(cfg.spline.left_tail_alpha, Some(2.0));
        assert_eq!(cfg.spline.right_tail_lambda, Some(3.0));
        assert_eq!(cfg.spline.max_intervals, defaults.spline.max_intervals);
    }

    #[test]
    fn rejects_unknown_fields_at_each_level() {
        for (section, key, typo) in [
            (None, "run_audit", "run_audits"),
            (Some("carry"), "max_rate", "max_rates"),
            (Some("american"), "tolerance_ticks", "tolerance_tick"),
            (Some("spline"), "solver_tol", "solver_toll"),
        ] {
            let parse = |name| {
                Config::deserialize(match section {
                    None => Record(vec![(name, Flag(false))]),
                    Some(group) => Record(vec![(group, Record(vec![(name, Number(0.01))]))]),
                })
            };
            parse(key).unwrap();
            assert!(parse(typo).is_err(), "accepted {typo}");
        }
    }

    #[test]
    fn wasm_count_accepts_only_unsigned_32_bit_integers() {
        for (value, expected) in [
            (-1.0, None),
            (f64::NAN, None),
            (f64::INFINITY, None),
            (f64::NEG_INFINITY, None),
            (1.5, None),
            (-0.0, Some(0)),
            (0.0, Some(0)),
            (42.0, Some(42)),
            (u32::MAX as f64, Some(u32::MAX as usize)),
            (u32::MAX as f64 + 1.0, None),
            (((1u64 << 53) - 1) as f64, None),
        ] {
            let result = count(F64Deserializer::<Error>::new(value));
            assert_eq!(result.ok(), expected, "{value:?}");
        }
    }
}
