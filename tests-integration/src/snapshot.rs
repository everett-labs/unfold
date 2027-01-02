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
use unfold_core::Distribution;
use unfold_core::OptionChain;
use unfold_core::Surface;
use unfold_core::unfold;

use crate::harness::assert_invalid;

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
            "dividend_pv_step": 0., "carry_source": {"kind":"joint_fit", "parity_pairs": 3, "public_forward_weight":null},
            "label":null, "delivery":null,
            "width": 0.2, "quoted_strike_range": strike_range,
            "breakpoints": [0.25, 0.5, 1., 1.5, 1.75],
            "controls": [0.75, 2. / 3., 5. / 12., 0., 0., 0., 0.],
            "left_tail_alpha": 2., "right_tail_lambda": 4., "left_tail_put": 0.
        }]
    })
}

pub fn triangle() -> Value {
    triangle_snapshot(100., 1., 100., [80., 120.])
}

pub fn triangle_at(f: f64, d: f64, spot: f64) -> unfold_core::Result<Surface> {
    restore(&triangle_snapshot(f, d, spot, [0.8, 1.2]))
}

/// Density `min(x, 2-x)` on `[0, 2]`. A gap perturbs the cubic put at its join.
pub fn power_triangle(j: f64, gap: f64, t: f64) -> unfold_core::Result<Surface> {
    let mut wire = triangle_snapshot(1., 1., 1., [0.8, 1.2]);
    let row = &mut rows(&mut wire)[0];
    row["maturity"] = json!(t);
    let put = j.powi(3) / 6.;
    let w = 2. - j;
    row["breakpoints"] = json!([j, 1., 1.25, 1.5, 2.]);
    row["controls"] = json!([1. - j + put, w * w / 6., w / 8., 1. / 16., 0., 0., 0.]);
    row["left_tail_alpha"] = json!(3.);
    row["left_tail_put"] = json!(put - gap);
    restore(&wire)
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

pub fn rows(value: &mut Value) -> &mut [Value] {
    value["expiries"].as_array_mut().unwrap()
}

pub fn normalized_at(surface: &Surface, t: f64) -> unfold_core::Result<Distribution<'_>> {
    Ok(surface.interpolate_expiry(t)?.distribution().normalized())
}

pub fn tiny_inverse() -> Value {
    let mut wire = triangle_snapshot(1e-200, 1., 1e-200, [0.8, 1.2]);
    wire["spec"]["settlement"] = json!("inverse");
    let row = &mut wire["expiries"][0];
    row["carry_source"] = json!({"kind":"inverse_parity"});
    row["quote_selection"] = json!("otm_only");
    for field in ["prepaid_forward", "discount_factor", "dividend_pv_step"] {
        row[field] = Value::Null;
    }
    wire
}

pub fn reject_fields(valid: &Value, changes: &[(&str, Value)]) {
    for (path, value) in changes {
        let mut bad = valid.clone();
        *bad.pointer_mut(path).unwrap() = value.clone();
        assert_invalid(restore(&bad), path);
        let snapshot = serde_json::from_str(&bad.to_string()).unwrap();
        assert_invalid(Surface::from_snapshot(snapshot), path);
    }
}

#[track_caller]
pub fn reject(value: &Value) {
    crate::assert_invalid_query(restore(value));
}
