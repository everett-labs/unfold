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

//! Independent readings from unfold-core. Keep this module free of binding code.

use serde_json::Value;
use serde_json::json;
use unfold_core::CarryCurve;
use unfold_core::CarrySource;
use unfold_core::Expiry;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::Pricer;
use unfold_core::unfold;

use super::error;

fn source(s: CarrySource) -> Value {
    let (kind, pairs, weight) = match s {
        CarrySource::JointFit {
            parity_pairs,
            public_forward_weight,
        } => ("joint_fit", Some(parity_pairs), public_forward_weight),
        CarrySource::PublicForward => ("public_forward", None, None),
        CarrySource::InverseParity => ("inverse_parity", None, None),
        CarrySource::Interpolated => ("interpolated", None, None),
        CarrySource::FlatExtrapolation => ("flat_extrapolation", None, None),
        CarrySource::SpotReference => ("spot_reference", None, None),
    };
    json!({"kind": kind, "parity_pairs": pairs, "public_forward_weight": weight})
}

pub(super) fn carry(c: &CarryCurve) -> Value {
    let dividends =
        c.dividends().map(|schedule| {
            schedule.events().iter().map(|d| json!({
            "earliest": d.earliest, "latest": d.latest, "estimated_time": d.estimated_time,
            "present_value": d.present_value, "estimated_cash": d.estimated_cash,
        })).collect::<Vec<_>>()
        });
    json!({
        "labels": c.labels(), "deliveries": c.deliveries(), "maturities": c.maturities(), "spot": c.spot(),
        "forwards": c.forwards(), "discount_factors": c.discount_factors(),
        "prepaid_forwards": c.prepaid_forwards(), "zero_rates": c.zero_rates(),
        "implied_yields": c.implied_yields(), "dividends": dividends,
        "sources": c.sources().iter().copied().map(source).collect::<Vec<_>>(),
    })
}

// Remove all parity pairs from the inverse fixture and vary only which
// published forwards exist. No changes to the repository fixture are needed.
pub(super) fn sparse_forwards(mut chain: OptionChain) -> unfold_core::Result<Vec<Value>> {
    for e in &mut chain.expiries {
        e.quotes.retain(|q| q.kind == Call);
    }
    let mut cases = Vec::new();
    for forwards in [
        [None, None, None],
        [None, Some(50_100.0), None],
        [Some(50_000.0), None, Some(51_000.0)],
    ] {
        for (e, f) in chain.expiries.iter_mut().zip(forwards) {
            e.public_forward = f;
        }
        let fit = unfold(&chain)?;
        cases.push(json!({"input": chain, "carry": carry(fit.surface.carry())}));
    }
    Ok(cases)
}

fn prices(p: &Pricer<'_>, k: f64) -> unfold_core::Result<Value> {
    Ok(json!({
        "prices": p.prices(&[(Call, k), (Put, k), (Call, k)])?,
        "european": [p.european_price(Call, k)?, p.european_price(Put, k)?],
        "premium": [p.early_exercise_premium(Call, k)?, p.early_exercise_premium(Put, k)?],
    }))
}

pub(super) fn queries(e: Expiry<'_>, strike: f64) -> unfold_core::Result<Value> {
    let ratio = strike / e.forward();
    let log = ratio.ln();
    let p = e.pricer().with_min_tree_steps(300)?;
    Ok(json!({
        "point": { "strike": strike, "ratio": ratio, "log": log },
        "discountFactor": e.discount_factor(), "prepaidForward": e.prepaid_forward(),
        "impliedYield": e.implied_yield(), "carrySource": source(e.carry_source()),
        "atmTotalVariance": e.atm_total_variance(), "ivSmoothed": e.iv_smoothed(strike)?,
        "default": {
            "prices": e.prices(&[(Call, strike), (Put, strike), (Call, strike)])?,
            "european": [e.european_price(Call, strike)?, e.european_price(Put, strike)?],
            "premium": [e.early_exercise_premium(Call, strike)?, e.early_exercise_premium(Put, strike)?],
        },
        "tree": prices(&p, strike)?,
        "normalized": prices(&p.normalized(), ratio)?,
        "log": prices(&p.log_moneyness(), log)?,
    }))
}

pub(super) fn errors(e: Expiry<'_>) -> Value {
    let normalized = e.pricer().normalized();
    let log = e.pricer().log_moneyness();
    json!({
        "zeroSteps": error(e.pricer().with_min_tree_steps(0)),
        "oneStep": error(e.pricer().with_min_tree_steps(1)),
        "zeroSmoothed": error(e.iv_smoothed(0.0)),
        "tinySmoothed": error(e.iv_smoothed(f64::from_bits(1))),
        "badEuropean": error(e.european_price(Call, -1.0)),
        "badPremium": error(e.early_exercise_premium(Put, f64::NAN)),
        "negativeRatio": error(normalized.price(Call, -0.2)),
        "ratioBatch": error(normalized.prices(&[(Put, 1.), (Call, -0.2), (Put, -5.)])),
        "logOverflow": error(log.european_price(Call, 1000.)),
        "logUnderflow": error(log.early_exercise_premium(Put, -1000.)),
        "logBatch": error(log.prices(&[(Call, -0.1), (Put, f64::INFINITY)])),
    })
}
