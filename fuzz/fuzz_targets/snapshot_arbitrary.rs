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

#![no_main]

use arbitrary::Result;
use arbitrary::Unstructured;
use libfuzzer_sys::fuzz_target;
use serde_json::Value;
use serde_json::json;
use unfold_core::ContractSpec;
use unfold_core::Surface;
use unfold_core::SurfaceSnapshot;
use unfold_fuzz::oracle::verify_reloaded_surface;
use unfold_fuzz::synth::arb_f64;
use unfold_fuzz::synth::arb_spec;

fn source(u: &mut Unstructured<'_>, spec: ContractSpec) -> Result<Value> {
    let default = if spec.is_inverse() {
        "inverse_parity"
    } else {
        "joint_fit"
    };
    let kind = match u.int_in_range(0..=11)? {
        1 => "public_forward",
        2 => "inverse_parity",
        3 => "interpolated",
        4 => "flat_extrapolation",
        5 => "spot_reference",
        6 => "joint_fit",
        _ => default,
    };
    let mut value = json!({"kind":kind});
    if kind == "joint_fit" {
        value["parity_pairs"] = json!(u.arbitrary::<u64>()?);
        value["public_forward_weight"] = if u.int_in_range(0..=7)? == 1 {
            json!(arb_f64(u, 1.0)?)
        } else {
            Value::Null
        };
    }
    Ok(value)
}

fn expiry(
    u: &mut Unstructured<'_>,
    spec: ContractSpec,
    index: usize,
    f: f64,
    t: f64,
    selection: &str,
) -> Result<Value> {
    let spot = !spec.is_inverse() && !spec.is_futures();
    let label = u.arbitrary::<bool>()?.then(|| format!("E{index}"));
    let delivery = (spec.is_futures() && u.arbitrary::<bool>()?).then_some("D");
    let dividend = spot && spec.is_american() && u.arbitrary::<bool>()?;
    let df = if spec.is_futures_style_margin() {
        1.0
    } else {
        (-0.02 * t).exp()
    };
    // A triangular density centered at one has a piecewise cubic call curve. Its linear wings
    // meet zero-premium tails with matching slopes and curvatures.
    let h = 3.0 * f64::from(u.int_in_range(1..=8)?) / 64.0;
    let mut knots = vec![1.0 - 2.0 * h, 1.0 - h, 1.0, 1.0 + h, 1.0 + 2.0 * h];
    let mut controls = vec![2.0 * h, 5.0 * h / 3.0, h, 0.0, 0.0, 0.0, 0.0];
    match u.int_in_range(0..=15)? {
        1 => {
            let i = u.int_in_range(0..=knots.len() - 1)?;
            knots[i] = arb_f64(u, 1.0)?;
        }
        2 => {
            let i = u.int_in_range(0..=controls.len() - 1)?;
            controls[i] = arb_f64(u, 0.2)?;
        }
        3 | 4 => {
            let n = u.int_in_range(0..=18)?;
            let m = if u.arbitrary()? {
                n + 2
            } else {
                u.int_in_range(0..=20)?
            };
            knots = (0..n).map(|_| arb_f64(u, 1.0)).collect::<Result<_>>()?;
            controls = (0..m).map(|_| arb_f64(u, 0.1)).collect::<Result<_>>()?;
        }
        5 => controls.resize(u.int_in_range(0..=12)?, 0.0),
        _ => {}
    }
    let mut row = json!({
        "maturity":t, "label":label, "delivery":delivery, "quote_selection":selection,
        "forward":f, "prepaid_forward":(!spec.is_inverse()).then_some(f*df),
        "discount_factor":(!spec.is_inverse()).then_some(df),
        "dividend_pv_step":spot.then_some(if dividend {0.01*f} else {0.0}),
        "dividend_ex_time":dividend.then_some(t*0.75),
        "carry_source":source(u,spec)?, "width":h,
        "quoted_strike_range":[0.85*f,1.15*f], "breakpoints":knots,
        "left_tail_alpha":4.0, "right_tail_lambda":6.0, "left_tail_put":0.0, "controls":controls
    });
    // Mutate individual fields without making a long row of independent rejection decisions.
    match u.int_in_range(0..=31)? {
        1 => row["maturity"] = json!(t * 0.1),
        2 => row["label"] = json!(""),
        3 => row["delivery"] = json!("D2"),
        4 => row["quote_selection"] = json!("all"),
        5 => row["quoted_strike_range"] = json!([arb_f64(u, f)?, arb_f64(u, f)?]),
        6..=15 => {
            let field = u.choose(&[
                "maturity",
                "forward",
                "prepaid_forward",
                "discount_factor",
                "dividend_pv_step",
                "dividend_ex_time",
                "width",
                "left_tail_alpha",
                "right_tail_lambda",
                "left_tail_put",
            ])?;
            row[*field] = json!(arb_f64(u, 1.0)?);
        }
        _ => {}
    }
    Ok(row)
}

fn generate(u: &mut Unstructured<'_>) -> Result<Value> {
    let spec = arb_spec(u)?;
    let n = u.int_in_range(0..=6)?;
    let f = f64::from(u.int_in_range(1..=10000)?);
    let selection = if spec.is_inverse() || u.arbitrary()? {
        "otm_only"
    } else {
        "all"
    };
    let mut t = 0.0;
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        t += f64::from(u.int_in_range(1..=180)?) / 365.0;
        rows.push(expiry(u, spec, i, f, t, selection)?);
    }
    let mut val = json!({
        "version":1,"spec":spec,"spot":(!spec.is_futures()).then_some(f),
        "default_min_tree_steps":u.int_in_range(2..=100)?, "solver_tol":1e-10, "expiries":rows
    });
    match u.int_in_range(0..=15)? {
        1 => val["version"] = json!(u.arbitrary::<u32>()?),
        2 => val["spot"] = Value::Null,
        3 => val["spot"] = json!(arb_f64(u, f)?),
        4 => val["default_min_tree_steps"] = json!(u.choose(&[0, 1, 4_097, u64::MAX])?),
        5 => val["solver_tol"] = json!(arb_f64(u, 1e-10)?),
        _ => {}
    }
    Ok(val)
}

fuzz_target!(|data: &[u8]| {
    if let Ok(value) = generate(&mut Unstructured::new(data))
        && let Ok(snapshot) = serde_json::from_value::<SurfaceSnapshot>(value)
        && let Ok(surface) = Surface::from_snapshot(snapshot)
    {
        verify_reloaded_surface(&surface);
    }
});
