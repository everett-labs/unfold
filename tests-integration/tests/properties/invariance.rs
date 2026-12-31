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

//! Check fit invariants under input reordering, unit changes, serialization and anchored refits.

use std::iter;

use serde_json::json;
use tests_integration::harness::Rng;
use tests_integration::harness::Stream;
use tests_integration::harness::SynthParams;
use tests_integration::harness::assert_fit_invariants;
use tests_integration::harness::assert_invalid;
use tests_integration::harness::audit;
use tests_integration::harness::build_synthetic_chain;
use tests_integration::harness::checked;
use tests_integration::harness::dividend_chain;
use unfold_core::CarryQuery;
use unfold_core::ContractSpec;
use unfold_core::DeclaredDividend;
use unfold_core::DividendPolicy;
use unfold_core::Engine;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::RatePoint;
use unfold_core::Surface;
use unfold_core::unfold_with;

use crate::case;
use crate::property_case_count;

#[derive(Clone, Copy, PartialEq)]
enum Comparison {
    Permutation,
    Scale,
    Empty,
    Snapshot,
}

fn paired_chain(rng: &mut Rng, comparison: Comparison) -> OptionChain {
    let spot_dividend = comparison == Comparison::Snapshot && rng.bool_p(0.5);
    let spec = if spot_dividend {
        ContractSpec::linear_spot(American)
    } else {
        *rng.choose(&[
            ContractSpec::linear_spot(American),
            ContractSpec::linear_spot(European),
            ContractSpec::linear_futures(American, Upfront),
            ContractSpec::linear_futures(European, Upfront),
            ContractSpec::linear_futures(American, FuturesStyle),
            ContractSpec::inverse_spot(),
        ])
    };
    let spot = rng.log_uniform(20.0, 500.0);
    let r = rng.range_f64(0.015, 0.065);
    let n = rng.range_usize(2, 5);
    let maturities: Vec<_> = (1..=n).map(|i| i as f64 * 0.16 + 0.05).collect();
    let mut divs = Vec::new();
    let mut declared = Vec::new();
    if spec == ContractSpec::linear_spot(American) {
        let ex = maturities[0] + rng.range_f64(0.15, 0.85) * (maturities[1] - maturities[0]);
        let cash = 0.015 * spot;
        divs.push((ex, cash));
        if comparison == Comparison::Permutation {
            // Two different windows make the declaration order observable.
            divs.push((0.08, 0.01 * spot));
            declared.push(DeclaredDividend::date_only(0.08));
            declared.push(DeclaredDividend::cash(ex, cash));
        } else if comparison == Comparison::Snapshot
            || (comparison == Comparison::Scale && rng.bool_p(0.7))
        {
            declared.push(if rng.bool_p(0.5) {
                DeclaredDividend::cash(ex, cash)
            } else {
                DeclaredDividend::date_only(ex)
            });
        }
    }
    let params = SynthParams {
        spot,
        r,
        divs,
        base_vol: rng.range_f64(0.18, 0.38),
        deliveries: (0..n)
            .map(|j| Some(format!("delivery-{}", j % 2)))
            .collect(),
        delivery_forwards: (0..n)
            .map(|j| spot * (1.0 + 0.015 * (j % 2) as f64))
            .collect(),
        rel_half_spread: 0.004,
        include_spot_ref: !spec.is_futures() && rng.bool_p(0.8),
        crr_steps: 140,
        ..SynthParams::new(spec, maturities)
    };
    let mut chain = build_synthetic_chain(&params, rng).chain;
    chain.declared_dividends = declared;
    if comparison != Comparison::Empty
        && !spec.is_futures_style_margin()
        && !spec.is_inverse()
        && (comparison == Comparison::Permutation || rng.bool_p(0.7))
    {
        chain.rate_curve = vec![
            RatePoint::new(0.08, r + 0.002),
            RatePoint::new(0.30, r - 0.001),
            RatePoint::new(1.00, r + 0.004),
        ];
    }
    chain
}

fn fit_surface(chain: &OptionChain, ctx: &str) -> unfold_core::Result<Surface> {
    let config = FitConfig::default();
    let fit = unfold_with(chain, &config)?;
    assert_fit_invariants(chain, &config, &fit, false, ctx);
    Ok(fit.surface)
}

#[derive(Debug, Default)]
struct Drift {
    relative_forward: f64,
    discount: f64,
    atm_iv: f64,
    wing_iv: f64,
    price: f64,
    exercise_premium: f64,
    cdf: f64,
    quantile: f64,
}

impl Drift {
    fn within(&self, tolerance: f64) -> bool {
        [
            self.relative_forward,
            self.discount,
            self.atm_iv,
            self.wing_iv,
            self.price,
            self.exercise_premium,
            self.cdf,
            self.quantile,
        ]
        .into_iter()
        .all(|v| v <= tolerance)
    }
}

fn drift(original: &Surface, changed: &Surface, scale: f64, ctx: &str) -> Drift {
    let a = original.carry();
    let b = changed.carry();
    assert_eq!(a.maturities(), b.maturities(), "{ctx}");
    let mut drift = Drift::default();
    for (x, y) in original.expiries().zip(changed.expiries()) {
        let relative = (y.forward() / scale - x.forward()).abs() / x.forward();
        drift.relative_forward = drift.relative_forward.max(relative);
        let iv = x.atm_iv().expect(ctx);
        let changed_iv = y.atm_iv().expect(ctx);
        assert!(
            iv.is_finite() && iv > 0.0 && changed_iv.is_finite() && changed_iv > 0.0,
            "{ctx} IV={iv} vs {changed_iv}"
        );
        drift.atm_iv = drift.atm_iv.max((iv - changed_iv).abs());
        // Undo the unit change first. Use relative error above one premium
        // unit and absolute error for small prices and vanishing exercise premia.
        let premium_scale = if original.spec().is_inverse() {
            1.0
        } else {
            scale
        };
        let difference = |a: f64, b: f64| (a - b / premium_scale).abs() / a.abs().max(1.0);
        let (dx, dy) = (x.distribution(), y.distribution());
        let (px, py) = (x.pricer(), y.pricer());
        for ratio in [0.85, 0.95, 1.0, 1.05, 1.15] {
            let k = ratio * x.forward();
            let ks = k * scale;
            for kind in [Call, Put] {
                let a = checked(px.price(kind, k), ctx);
                let b = checked(py.price(kind, ks), ctx);
                drift.price = drift.price.max(difference(a, b));
                if original.spec().is_american() {
                    let a = checked(px.early_exercise_premium(kind, k), ctx);
                    let b = checked(py.early_exercise_premium(kind, ks), ctx);
                    drift.exercise_premium = drift.exercise_premium.max(difference(a, b));
                }
            }
            let a = checked(x.iv(k), ctx);
            let b = checked(y.iv(ks), ctx);
            assert_eq!(a.is_some(), b.is_some(), "{ctx} K={k} {a:?} {b:?}");
            if let (Some(a), Some(b)) = (a, b) {
                drift.wing_iv = drift.wing_iv.max((a - b).abs());
            }
            let (p, q) = (dx.cdf(k), dy.cdf(ks));
            assert!(
                (0.0..=1.0).contains(&p) && (0.0..=1.0).contains(&q),
                "{ctx} K={k} {p} vs {q}"
            );
            drift.cdf = drift.cdf.max((p - q).abs());
        }
        for p in [0.1, 0.5, 0.9] {
            let a = dx.quantile(p).expect(ctx);
            let b = dy.quantile(p).expect(ctx) / scale;
            assert!(
                a.is_finite() && b.is_finite() && a > 0. && b > 0.,
                "{ctx} p={p}"
            );
            drift.quantile = drift.quantile.max((a - b).abs() / a);
        }
    }
    if let Some(discounts) = a.discount_factors() {
        for (x, y) in discounts.iter().zip(b.discount_factors().expect(ctx)) {
            drift.discount = drift.discount.max((x - y).abs());
        }
    }
    drift
}

fn permute<T: PartialEq + Clone>(rng: &mut Rng, items: &mut [T]) {
    if items.len() > 1 {
        let original = items.to_vec();
        rng.shuffle(items);
        if items == original {
            items.reverse();
        }
    }
}

#[test]
fn permutation_invariance_holds_across_randomized_chains() {
    for i in 0..property_case_count(24) {
        let (mut rng, ctx) = case(Stream::Permutation, i);
        let mut chain = paired_chain(&mut rng, Comparison::Permutation);
        let original = checked(fit_surface(&chain, &ctx), &ctx);
        permute(&mut rng, &mut chain.expiries);
        for expiry in &mut chain.expiries {
            permute(&mut rng, &mut expiry.quotes);
        }
        permute(&mut rng, &mut chain.rate_curve);
        permute(&mut rng, &mut chain.declared_dividends);
        let changed = checked(fit_surface(&chain, &ctx), &ctx);
        let diff = drift(&original, &changed, 1.0, &ctx);
        assert!(diff.within(1e-6), "{ctx} {diff:?}");
        let before = original.carry().dividends();
        let after = changed.carry().dividends();
        assert_eq!(before.map(<[_]>::len), after.map(<[_]>::len), "{ctx}");
        if let Some(events) = before {
            let spot = original.carry().spot().expect(&ctx);
            for (a, b) in events.iter().zip(after.expect(&ctx)) {
                assert!(
                    (a.estimated_time - b.estimated_time).abs() <= 1e-9
                        && (a.estimated_cash - b.estimated_cash).abs() <= 1e-6 * spot
                        && (a.present_value - b.present_value).abs() <= 1e-6 * spot,
                    "{ctx} {a:?} vs {b:?}"
                );
            }
        }
    }
}

fn rescale(chain: &mut OptionChain, scale: f64) {
    // Inverse quotes are already expressed in units of the underlying.
    let premium = if chain.spec.is_inverse() { 1.0 } else { scale };
    chain.tick *= premium;
    chain.spot_ref = chain.spot_ref.map(|s| s * scale);
    for dividend in &mut chain.declared_dividends {
        dividend.amount = dividend.amount.map(|cash| cash * scale);
    }
    for expiry in &mut chain.expiries {
        expiry.public_forward = expiry.public_forward.map(|f| f * scale);
        for quote in &mut expiry.quotes {
            quote.strike *= scale;
            quote.bid = quote.bid.map(|price| price * premium);
            quote.ask = quote.ask.map(|price| price * premium);
            quote.tick = quote.tick.map(|tick| tick * premium);
        }
    }
}

#[test]
fn scale_invariance_holds_across_randomized_chains() {
    let mut failures = Vec::new();
    for i in 0..property_case_count(24) {
        let (mut rng, ctx) = case(Stream::Scale, i);
        let mut chain = paired_chain(&mut rng, Comparison::Scale);
        let original = checked(fit_surface(&chain, &ctx), &ctx);
        let scale = *rng.choose(&[10.0, 100.0, 1000.0, 0.01]);
        let ctx = format!("{ctx} {:?} scale={scale}", chain.spec);
        rescale(&mut chain, scale);
        let changed = checked(fit_surface(&chain, &ctx), &ctx);
        let diff = drift(&original, &changed, scale, &ctx);
        if !diff.within(1e-4) {
            failures.push(format!("{ctx} {diff:?}"));
        }
    }
    assert!(
        failures.is_empty(),
        "scale drift exceeds 1e-4\n{}",
        failures.join("\n")
    );
}

#[test]
fn empty_references_produce_bit_identical_fits() {
    for i in 0..property_case_count(16) {
        let (mut rng, ctx) = case(Stream::EmptyReferences, i);
        let chain = paired_chain(&mut rng, Comparison::Empty);
        let mut wire = checked(serde_json::to_value(chain), &ctx);
        let fields = ["rate_curve", "declared_dividends"];
        for field in fields {
            wire.as_object_mut().expect(&ctx).remove(field);
        }
        let fit = |value| {
            let chain: OptionChain = checked(serde_json::from_value(value), &ctx);
            assert!(
                chain.rate_curve.is_empty() && chain.declared_dividends.is_empty(),
                "{ctx}"
            );
            let surface = checked(fit_surface(&chain, &ctx), &ctx);
            let bytes = checked(serde_json::to_vec(&surface.to_snapshot()), &ctx);
            let bits: Vec<_> = surface
                .carry()
                .forwards()
                .iter()
                .map(|f| f.to_bits())
                .collect();
            (bytes, bits)
        };
        let (snapshot, forwards) = fit(wire.clone());
        for empty in [json!([]), json!(null)] {
            for field in fields {
                wire[field] = empty.clone();
            }
            let (bytes, bits) = fit(wire.clone());
            assert!(snapshot == bytes, "{ctx} {empty} snapshot changed");
            assert_eq!(forwards, bits, "{ctx} {empty} forwards changed");
        }
    }
}

#[test]
fn snapshot_roundtrip_preserves_surface_and_discrete_carry() {
    // A declared payment is a prior. Randomized fits need not publish it.
    let control = (dividend_chain(), String::from("declared dividend control"));
    let randomized = (0..property_case_count(20)).map(|i| {
        let (mut rng, ctx) = case(Stream::RoundTrip, i + 1);
        (paired_chain(&mut rng, Comparison::Snapshot), ctx)
    });
    for (i, (chain, ctx)) in iter::once(control).chain(randomized).enumerate() {
        let original = checked(fit_surface(&chain, &ctx), &ctx);
        let bytes = checked(serde_json::to_vec(&original.to_snapshot()), &ctx);
        let restored = checked(
            Surface::from_snapshot(checked(serde_json::from_slice(&bytes), &ctx)),
            &ctx,
        );
        let audit = audit(&restored, Some(&chain), &ctx);
        assert!(audit.passed, "{ctx} {audit:?}");

        let a = original.carry();
        let b = restored.carry();
        assert_eq!(a.spot(), b.spot(), "{ctx}");
        assert_eq!(a.forwards(), b.forwards(), "{ctx}");
        assert_eq!(a.discount_factors(), b.discount_factors(), "{ctx}");
        assert_eq!(a.dividends(), b.dividends(), "{ctx}");
        if i == 0 {
            assert!(
                a.dividends()
                    .expect(&ctx)
                    .iter()
                    .any(|event| event.estimated_time != event.earliest.midpoint(event.latest)),
                "{ctx} expected an off-midpoint dividend"
            );
        }
        for event in a.dividends().unwrap_or_default() {
            let t = event.estimated_time;
            let eps = 1e-5 * (event.latest - event.earliest);
            let query = CarryQuery {
                dividends: DividendPolicy::DiscreteAtEstimatedTime,
                delivery: None,
            };
            let [before, at, _] = [t - eps, t, t + eps].map(|probe| {
                let left = checked(a.interpolate_with(probe, query), &ctx);
                let right = checked(b.interpolate_with(probe, query), &ctx);
                assert_eq!(left, right, "{ctx} T={probe}");
                right.forward
            });
            assert!(before > at, "{ctx} missing forward drop at T={t}");
        }
        for (x, y) in original.expiries().zip(restored.expiries()) {
            for ratio in [0.85, 1.0, 1.15] {
                let strike = ratio * x.forward();
                for kind in [Call, Put] {
                    let before = checked(x.price(kind, strike), &ctx);
                    let after = checked(y.price(kind, strike), &ctx);
                    assert!(
                        (before - after).abs() <= 1e-9 * x.forward().max(1.0),
                        "{ctx} {kind:?} K={strike} {before} vs {after}"
                    );
                }
            }
        }
    }
}

fn anchor_book(spec: ContractSpec, spot: f64, r: f64) -> SynthParams {
    SynthParams {
        spot,
        r,
        deliveries: ["A", "B", "A", "B"].map(|name| Some(name.into())).into(),
        delivery_forwards: vec![spot, spot * 1.02, spot, spot * 1.02],
        ..SynthParams::new(spec, vec![0.10, 0.25, 0.50, 0.85])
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
        let mut params = anchor_book(spec, 100., 0.04);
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
            let params = anchor_book(spec, rng.range_f64(50., 200.), rng.range_f64(0., 0.12));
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
