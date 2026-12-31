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

//! Shared helpers for building and restoring synthetic surface snapshots.

use serde_json::Value;
use serde_json::json;
use unfold_core::OptionChain;
use unfold_core::Surface;
use unfold_core::unfold;

use crate::load_fixture;

pub fn wire(chain: OptionChain) -> Value {
    let snapshot = unfold(&chain).unwrap().surface.to_snapshot();
    let value = serde_json::to_value(snapshot).unwrap();
    restore(&value).unwrap();
    value
}

pub fn restore(value: &Value) -> unfold_core::Result<Surface> {
    Surface::from_snapshot(serde_json::from_value(value.clone()).unwrap())
}

pub fn linear(row: &mut Value, forward: f64, discount: f64) {
    row["forward"] = json!(forward);
    row["discount_factor"] = json!(discount);
    row["prepaid_forward"] = json!(forward * discount);
}

/// Self-contained European spot snapshot for the symmetric triangular density on `[0.5, 1.5]`.
pub fn triangle_snapshot(forward: f64, discount: f64, spot: f64, strike_range: [f64; 2]) -> Value {
    json!({
        "version": 1, "spot": spot, "default_min_tree_steps": 75, "solver_tol": 1e-8,
        "spec": {"exercise":"european", "premium_style":"upfront",
                 "settlement":"linear", "underlying":"spot"},
        "expiries": [{
            "maturity": 0.5, "quote_selection": "all", "forward": forward,
            "prepaid_forward": discount * forward, "discount_factor": discount,
            "dividend_pv_step": 0., "carry_source": {"kind":"joint_fit", "parity_pairs": 3},
            "width": 0.2, "quoted_strike_range": strike_range,
            "breakpoints": [0.25, 0.5, 1., 1.5, 1.75],
            "controls": [0.75, 2. / 3., 5. / 12., 0., 0., 0., 0.],
            "left_tail_alpha": 2., "right_tail_lambda": 4., "left_tail_put": 0.
        }]
    })
}

pub fn triangle() -> Value {
    let mut value = wire(load_fixture("ext_bimodal_event"));
    value["expiries"].as_array_mut().unwrap().truncate(1);
    // A triangular density on [0.5, 1.5], with flat zero-density outer spans.
    let row = &mut value["expiries"][0];
    row["breakpoints"] = json!([0.25, 0.5, 1., 1.5, 1.75]);
    row["controls"] = json!([0.75, 2. / 3., 5. / 12., 0., 0., 0., 0.]);
    row["left_tail_alpha"] = json!(2.);
    row["right_tail_lambda"] = json!(4.);
    row["left_tail_put"] = json!(0.);
    value
}

pub fn power(k: f64) -> unfold_core::Result<Surface> {
    let mut wire = triangle();
    let row = &mut wire["expiries"][0];
    row["left_tail_alpha"] = json!(1. + k);
    row["left_tail_put"] = json!(1e-8);
    restore(&wire)
}

pub fn tiny_exponential() -> unfold_core::Result<Surface> {
    let mut wire = triangle();
    wire["expiries"][0]["controls"][6] = json!(1e-20 / 4.);
    restore(&wire)
}

pub fn triangle_pair() -> (Value, f64) {
    let mut value = triangle();
    let mut late = value["expiries"][0].clone();
    let t = late["maturity"].as_f64().unwrap();
    late["label"] = Value::Null;
    late["maturity"] = json!(2. * t);
    late["breakpoints"][4] = json!(2.);
    value["expiries"].as_array_mut().unwrap().push(late);
    (value, t)
}
