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

//! Snapshot validation, anchored refits and public queries at numerical boundaries.

use serde_json::Value;
use serde_json::json;
use unfold_core::CarryQuery;
use unfold_core::ContractSpec;
use unfold_core::DeclaredDividend;
use unfold_core::DividendPolicy;
use unfold_core::Engine;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::RatePoint;
use unfold_core::Surface;
use unfold_core::SurfaceSnapshot;
use unfold_core::unfold_with;

use crate::harness::Rng;
use crate::harness::Stream;
use crate::harness::SynthParams;
use crate::harness::assert_fit_invariants;
use crate::harness::assert_invalid;
use crate::harness::audit;
use crate::harness::build_synthetic_chain;
use crate::harness::case;
use crate::harness::check_adversarial_fit;
use crate::harness::checked;
use crate::harness::dividend_chain;
use crate::property_case_count;

fn book(spec: ContractSpec, spot: f64, r: f64) -> SynthParams {
    SynthParams {
        spot,
        r,
        deliveries: ["A", "B", "A", "B"].map(|name| Some(name.into())).into(),
        delivery_forwards: vec![spot, spot * 1.02, spot, spot * 1.02],
        ..SynthParams::new(spec, vec![0.10, 0.25, 0.50, 0.85])
    }
}

fn dividend_surface(rng: &mut Rng, ctx: &str) -> Surface {
    let chain = dividend_chain(rng);
    let config = FitConfig::default();
    let fit = checked(unfold_with(&chain, &config), ctx);
    assert_fit_invariants(&chain, &config, &fit, true, ctx);
    assert!(
        fit.surface
            .carry()
            .dividends()
            .is_some_and(|events| events.iter().any(|event| event.estimated_time == 0.16)),
        "{ctx} missing declared ex-time"
    );
    fit.surface
}

#[test]
fn malformed_snapshots_reject_invalid_payloads() {
    let (mut rng, ctx) = case(Stream::Malformed, 0);
    let surface = dividend_surface(&mut rng, &ctx);
    let valid = checked(serde_json::to_value(surface.to_snapshot()), &ctx);

    // The original payload must survive both validation layers.
    let original = checked(serde_json::from_value(valid.clone()), &ctx);
    let restored = checked(Surface::from_snapshot(original), &ctx);
    let audit = audit(&restored, None, &ctx);
    assert!(audit.passed, "{ctx} {audit:?}");

    // Unknown fields fail wire decoding before semantic validation.
    let mut unknown = valid.clone();
    unknown["extra_field"] = json!(123);
    assert!(
        serde_json::from_str::<SurfaceSnapshot>(&unknown.to_string()).is_err(),
        "{ctx} extra_field"
    );

    let rows = &valid["expiries"];
    let first = &rows[0];
    let start = &first["maturity"];
    let end = &rows[1]["maturity"];
    let mut swapped = rows.as_array().expect(&ctx).clone();
    swapped.swap(0, 1);
    let mut knots = first["breakpoints"].as_array().expect(&ctx).clone();
    knots.swap(1, 2);
    let controls = first["controls"].as_array().expect(&ctx);
    let n = controls.len();
    let mut date_without_payment = first.clone();
    date_without_payment["dividend_pv_step"] = json!(0.0);
    date_without_payment["dividend_ex_time"] = json!(0.05);

    // All 39 remaining payloads are well-typed and must fail restoration.
    let rejected: [(&str, Value); 39] = [
        ("/version", json!(0)),
        ("/version", json!(99)),
        ("/spot", json!(0.0)),
        ("/spot", json!(-10.0)),
        ("/spot", Value::Null),
        ("/default_min_tree_steps", json!(0)),
        ("/default_min_tree_steps", json!(1)),
        ("/default_min_tree_steps", json!(u64::MAX)),
        ("/solver_tol", json!(0.0)),
        ("/solver_tol", json!(-1e-9)),
        ("/expiries", json!([])),
        ("/expiries", Value::Array(swapped)),
        ("/expiries/1/maturity", start.clone()),
        ("/expiries/0/maturity", json!(-0.1)),
        ("/expiries/0/forward", json!(0.0)),
        ("/expiries/0/discount_factor", json!(1e300)),
        ("/expiries/0/discount_factor", json!(0.0)),
        ("/expiries/1/dividend_pv_step", json!(-0.5)),
        ("/expiries/1/dividend_pv_step", json!(1e6)),
        ("/expiries/1/dividend_ex_time", json!(0.05)),
        ("/expiries/1/dividend_ex_time", json!(0.30)),
        ("/expiries/1/dividend_ex_time", start.clone()),
        ("/expiries/1/dividend_ex_time", end.clone()),
        ("/expiries/0", date_without_payment),
        ("/expiries/1/dividend_ex_time", json!(-0.01)),
        ("/expiries/0/left_tail_alpha", json!(1.0)),
        ("/expiries/0/left_tail_alpha", json!(-2.0)),
        ("/expiries/0/right_tail_lambda", json!(0.0)),
        ("/expiries/0/width", json!(0.0)),
        ("/expiries/0/width", json!(1e9)),
        ("/expiries/0/breakpoints", json!([0.5, 1.0, 1.5])),
        ("/expiries/0/breakpoints", Value::Array(knots)),
        ("/expiries/0/controls", json!(controls[..n - 1])),
        ("/expiries/0/controls", json!(vec![-5.0; n])),
        ("/expiries/0/controls", json!(vec![1e200; n])),
        ("/expiries/0/left_tail_put", json!(-1.0)),
        ("/expiries/0/carry_source", json!({"kind":"public_forward"})),
        ("/expiries/0/quoted_strike_range", json!([120.0, 80.0])),
        ("/expiries/0/quoted_strike_range", json!([-10.0, 80.0])),
    ];
    for (i, (path, replacement)) in rejected.into_iter().enumerate() {
        let ctx = format!("{ctx} mutation={i} {path}");
        let mut payload = valid.clone();
        *payload.pointer_mut(path).expect(&ctx) = replacement;
        let snapshot = checked(serde_json::from_str(&payload.to_string()), &ctx);
        assert_invalid(Surface::from_snapshot(snapshot), &ctx);
    }
}

#[test]
fn anchored_refits_preserve_invariants_across_perturbed_chains() {
    let specs = [
        ContractSpec::linear_spot(American),
        ContractSpec::linear_spot(European),
        ContractSpec::linear_futures(American, Upfront),
        ContractSpec::linear_futures(European, Upfront),
        ContractSpec::inverse_spot(),
    ];
    let count = property_case_count(50);
    for (i, spec) in specs.into_iter().enumerate().take(count) {
        let (mut rng, ctx) = case(Stream::Anchors, i);
        let mut params = book(spec, 100., 0.04);
        let initial = build_synthetic_chain(&params, &mut rng).chain;
        let engine = Engine::default();
        let anchor = checked(engine.fit(&initial), &ctx);
        assert_fit_invariants(&initial, engine.config(), &anchor, false, &ctx);

        // Keep carry and maturities fixed and move the whole smile upward.
        if i == 0 {
            params.base_vol += 0.08;
            let moved = build_synthetic_chain(&params, &mut rng).chain;
            let distance = |weight| {
                let mut cfg = FitConfig::default();
                cfg.spline.anchor_weight = weight;
                let engine = checked(Engine::new(cfg), &ctx);
                let fit = checked(engine.fit_anchored(&moved, &anchor.surface), &ctx);
                assert_fit_invariants(&moved, engine.config(), &fit, false, &ctx);
                fit.surface
                    .expiries()
                    .zip(anchor.surface.expiries())
                    .map(|(a, b)| (a.atm_iv().expect(&ctx) - b.atm_iv().expect(&ctx)).abs())
                    .sum::<f64>()
            };
            let weak = distance(1e-4);
            let strong = distance(1e4);
            assert!(
                weak > 0.05 && strong < 0.99 * weak,
                "{ctx} weak={weak} strong={strong}"
            );
        }

        for idx in (i..count).step_by(specs.len()) {
            let j = idx / specs.len();
            let (mut rng, ctx) = case(Stream::Anchors, specs.len() + idx);
            let weight = [1e-4, 1., 100., 1e5, 0.][j / 2 % 5];
            let ctx = format!("{ctx} {spec:?} weight={weight}");
            let mut cfg = FitConfig::default();
            cfg.spline.anchor_weight = weight;
            let engine = checked(Engine::new(cfg), &ctx);
            let params = book(spec, rng.range_f64(50., 200.), rng.range_f64(0., 0.12));
            let mut chain = build_synthetic_chain(&params, &mut rng).chain;
            if j % 2 == 1 {
                chain.expiries.remove(0);
            }
            for expiry in &mut chain.expiries {
                expiry.maturity *= rng.range_f64(0.85, 1.15);
            }
            let result = engine.fit_anchored(&chain, &anchor.surface);
            if weight == 0. {
                assert_invalid(result, &ctx);
            } else {
                let fit = checked(result, &ctx);
                assert_fit_invariants(&chain, engine.config(), &fit, false, &ctx);
            }
        }
    }
}

#[test]
fn adversarial_query_probes_never_panic() {
    let (mut rng, ctx) = case(Stream::Queries, 0);
    let surface = dividend_surface(&mut rng, &ctx);
    let expiry = surface.expiry(1).expect(&ctx);
    let pricer = expiry.pricer();
    let dist = expiry.distribution();
    let query = CarryQuery {
        delivery: None,
        dividends: DividendPolicy::DiscreteAtEstimatedTime,
    };
    for x in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.,
        -0.,
        -1.,
        -1e300,
        1e-300,
        1e-12,
        1e12,
        1e300,
        0.16,
        0.16 - 1e-15,
        0.16 + 1e-15,
        0.85,
        0.85 + 1e-12,
        0.85 + 1e-6,
    ] {
        let ctx = format!("{ctx} x={x:?}");
        for price in [
            expiry.price(Call, x),
            expiry.price(Put, x),
            expiry.european_price(Call, x),
            expiry.early_exercise_premium(Put, x),
            pricer.normalized().price(Call, x),
        ] {
            if !x.is_finite() || x < 0. {
                assert_invalid(price, &ctx);
            } else {
                let value = checked(price, &ctx);
                assert!(value.is_finite() && value >= 0., "{ctx} price={value}");
            }
        }
        let log_price = pricer.log_moneyness().price(Call, x);
        if !x.exp().is_finite() || x.exp() == 0. {
            assert_invalid(log_price, &ctx);
        } else {
            let value = checked(log_price, &ctx);
            assert!(value.is_finite() && value >= 0., "{ctx} log price={value}");
        }
        if x.is_finite() && x > 0. {
            let iv = checked(expiry.iv(x), &ctx);
            let smooth = checked(expiry.iv_smoothed(x), &ctx);
            for value in [iv, Some(smooth)].into_iter().flatten() {
                assert!(value.is_finite() && value > 0., "{ctx} iv={value}");
            }
        } else {
            assert_invalid(expiry.iv(x), &ctx);
            assert_invalid(expiry.iv_smoothed(x), &ctx);
        }

        let probabilities = [
            dist.cdf(x),
            dist.prob_above(x),
            dist.prob_between(x, x + 1.),
            dist.log_returns().cdf(x),
        ];
        let density = dist.density(x);
        if x.is_nan() {
            assert!(
                probabilities.into_iter().all(f64::is_nan) && density.is_nan(),
                "{ctx}"
            );
        } else {
            assert!(
                probabilities.iter().all(|p| (0.0..=1.0).contains(p)),
                "{ctx} {probabilities:?}"
            );
            assert!(
                density.is_finite() && density >= 0.,
                "{ctx} density={density}"
            );
        }
        for quantile in [dist.quantile(x), dist.log_returns().quantile(x)] {
            if x > 0. && x < 1. {
                assert!(quantile.is_some_and(f64::is_finite), "{ctx} {quantile:?}");
            } else {
                assert_eq!(quantile, None, "{ctx}");
            }
        }
        assert_invalid(dist.condition(x..=x), &ctx);
        let lower = dist.condition(x..);
        let upper = dist.condition(..x);
        if !x.is_finite() {
            assert_invalid(lower, &ctx);
            assert_invalid(upper, &ctx);
        }
        let carry = surface.carry().interpolate_with(x, query);
        let interpolated = surface.interpolate_expiry_with(x, query);
        if x > 0. && x <= 0.85 {
            let forward = checked(carry, &ctx).forward;
            assert!(
                forward.is_finite() && forward > 0.,
                "{ctx} forward={forward}"
            );
            assert_eq!(forward, checked(interpolated, &ctx).forward(), "{ctx}");
        } else {
            assert_invalid(carry, &ctx);
            assert_invalid(interpolated, &ctx);
        }
    }
}

#[test]
fn extreme_magnitude_inputs_preserve_invariants() {
    let (mut rng, ctx) = case(Stream::Magnitudes, 0);
    let params = book(ContractSpec::linear_spot(American), 100., 0.04);
    let base = build_synthetic_chain(&params, &mut rng).chain;
    let config = FitConfig::default();
    let mut ok_count = 0;
    let mut check = |chain: &OptionChain, detail: String| {
        if check_adversarial_fit(chain, &config, &format!("{ctx} {detail}")) {
            ok_count += 1;
        }
    };
    for amount in [50., 99., 100., 1000., 1e100, 1e-100] {
        let mut chain = base.clone();
        chain.declared_dividends = vec![DeclaredDividend::cash(0.16, amount)];
        check(&chain, format!("amount={amount:e}"));
    }
    for scale in [1e-12, 1e-6, 1e8, 1e12, 1e50, 1e150] {
        let quotes = vec![
            Quote::call(0.9 * scale, 0.11 * scale, 0.12 * scale),
            Quote::put(0.9 * scale, 0.01 * scale, 0.02 * scale),
            Quote::call(scale, 0.04 * scale, 0.05 * scale),
            Quote::put(scale, 0.04 * scale, 0.05 * scale),
            Quote::call(1.1 * scale, 0.01 * scale, 0.02 * scale),
            Quote::put(1.1 * scale, 0.11 * scale, 0.12 * scale),
        ];
        let mut chain = OptionChain::new(
            ContractSpec::linear_spot(European),
            1e-4 * scale,
            vec![ExpiryQuotes::new(0.25, quotes)],
        );
        chain.spot_ref = Some(scale);
        check(&chain, format!("scale={scale:e}"));
    }
    for rate in [-50., -10., 10., 50., 100.] {
        let mut chain = base.clone();
        chain.rate_curve = vec![RatePoint::new(0.01, rate), RatePoint::new(0.5, rate)];
        check(&chain, format!("rate={rate}"));
    }
    assert!(ok_count > 0, "{ctx} no extreme input solved");
}
