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

use serde_json::Value;
use serde_json::json;
use unfold_core::ExerciseStyle::*;
use unfold_core::OptionKind::*;
use unfold_core::PremiumStyle::*;
use unfold_core::*;

type Check<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn fixture(name: &str) -> OptionChain {
    let path = format!("{}/../fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    let mut data: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    serde_json::from_value(data["input"].take()).unwrap()
}

#[test]
fn schema_v1() -> Check {
    let row = json!({
        "maturity": 0.5, "label": null, "delivery": null, "quote_selection": "all",
        "forward": 100., "prepaid_forward": null, "discount_factor": null,
        "dividend_pv_step": null, "width": 0.2, "quoted_strike_range": null,
        "breakpoints": [0.8, 1., 1.2], "controls": [0.21, 0.15, 0.08, 0.04, 0.01],
        "left_tail_alpha": 2., "right_tail_lambda": 4., "left_tail_put": 0.01,
        "carry_source": {"kind":"joint_fit", "parity_pairs":u64::MAX, "public_forward_weight":null}
    });
    let mut wire = json!({
        "version":1, "spot":null, "default_min_tree_steps":100, "solver_tol":1e-8,
        "spec":{"exercise":"american", "premium_style":"upfront",
                "settlement":"linear", "underlying":"spot"},
        "expiries":[row]
    });
    let kinds = "public_forward inverse_parity interpolated flat_extrapolation spot_reference";
    for kind in kinds.split_whitespace() {
        let mut other = row.clone();
        other["carry_source"] = json!({"kind":kind});
        other["quote_selection"] = json!("otm_only");
        wire["expiries"].as_array_mut().unwrap().push(other);
    }
    let parse = serde_json::from_value::<SurfaceSnapshot>;
    assert_eq!(serde_json::to_value(parse(wire.clone())?)?, wire);
    let mut omitted = wire.clone();
    let joint = "/expiries/0/carry_source";
    for path in ["", "/expiries/0", joint] {
        let obj = omitted.pointer_mut(path).unwrap().as_object_mut().unwrap();
        obj.retain(|_, v| !v.is_null());
    }
    assert_eq!(serde_json::to_value(parse(omitted.clone())?)?, wire);
    for path in ["", "/expiries/0", joint, "/expiries/1/carry_source"] {
        let mut bad = wire.clone();
        bad.pointer_mut(path).unwrap()["extra"] = json!(5);
        assert!(parse(bad).is_err());
    }
    omitted.as_object_mut().unwrap().remove("spec");
    assert!(parse(omitted).is_err());
    wire["version"] = json!(2);
    assert_eq!(parse(wire.clone())?.schema_version(), 2);
    wire["version"] = json!(u64::from(u32::MAX) + 1);
    assert!(parse(wire).is_err());
    Ok(())
}

fn source(value: CarrySource) -> Value {
    match value {
        CarrySource::JointFit {
            parity_pairs,
            public_forward_weight,
        } => json!({
            "kind":"joint_fit", "parity_pairs":parity_pairs,
            "public_forward_weight":public_forward_weight
        }),
        CarrySource::PublicForward => json!({"kind":"public_forward"}),
        CarrySource::InverseParity => json!({"kind":"inverse_parity"}),
        CarrySource::Interpolated => json!({"kind":"interpolated"}),
        CarrySource::FlatExtrapolation => json!({"kind":"flat_extrapolation"}),
        CarrySource::SpotReference => json!({"kind":"spot_reference"}),
    }
}

fn round_trip(chain: OptionChain) -> Check<Value> {
    check_round_trip(chain, &mut 0)
}

fn check_round_trip(chain: OptionChain, checked: &mut usize) -> Check<Value> {
    let config = FitConfig {
        run_audit: false,
        ..Default::default()
    };
    let surface = unfold_with(&chain, &config)?.surface;
    let cold = surface.to_snapshot();
    let bytes = serde_json::to_vec(&cold)?;
    assert_eq!(cold.schema_version(), 1);
    assert_eq!(cold, serde_json::from_slice(&bytes)?);
    let wire: Value = serde_json::from_slice(&bytes)?;
    let carry = surface.carry();
    assert_eq!(wire["spec"], json!(surface.spec()));
    assert_eq!(wire["spot"], json!(carry.spot()));
    let rows = wire["expiries"].as_array().unwrap();
    assert_eq!(rows.len(), chain.expiries.len());
    let mut previous = std::collections::HashMap::new();
    for (j, e) in surface.expiries().enumerate() {
        let row = &rows[j];
        assert_eq!(row["maturity"], json!(surface.maturities()[j]));
        assert_eq!(row["label"], json!(carry.labels()[j]));
        assert_eq!(row["delivery"], json!(carry.deliveries()[j]));
        assert_eq!(row["forward"], json!(carry.forwards()[j]));
        assert_eq!(row["carry_source"], source(carry.sources()[j]));
        assert_eq!(row["quoted_strike_range"], json!(e.quoted_strike_range()));
        if surface.spec().is_futures_style_margin() {
            assert!((row["discount_factor"].as_f64().unwrap() - 1.).abs() < 1e-8);
            assert!((row["prepaid_forward"].as_f64().unwrap() - e.forward()).abs() < 1e-6);
        } else {
            assert_eq!(row["discount_factor"], json!(e.discount_factor()));
            assert_eq!(row["prepaid_forward"], json!(e.prepaid_forward()));
        }
        let step = carry.dividends().map(|events| {
            let event = events.iter().find(|d| d.latest == e.maturity());
            event.map_or(0., |d| d.present_value)
        });
        assert_eq!(row["dividend_pv_step"], json!(step));
        let b: Vec<f64> = serde_json::from_value(row["breakpoints"].clone())?;
        let c: Vec<f64> = serde_json::from_value(row["controls"].clone())?;
        let field = |key: &str| row[key].as_f64().unwrap();
        let price = e.pricer().normalized();
        let n = b.len() - 1;
        assert!(n > 1);
        assert_eq!(c.len(), b.len() + 2);
        let left = field("left_tail_put") * 0.8_f64.powf(field("left_tail_alpha"));
        let right = c[n + 2] * (-field("right_tail_lambda") * (1.2 * b[n] - b[n])).exp();
        assert!((price.european_price(OptionKind::Put, 0.8 * b[0])? - left).abs() < 1e-12);
        assert!((price.european_price(OptionKind::Call, 1.2 * b[n])? - right).abs() < 1e-12);
        // At each interior knot only three cubic basis functions contribute.
        for i in 1..n {
            let (lo, x, hi) = (b[i - 1], b[i], b[i + 1]);
            let a = (hi - x).powi(2) / ((hi - lo) * (hi - b[i.saturating_sub(2)]));
            let d = (x - lo).powi(2) / ((hi - lo) * (b[(i + 2).min(n)] - lo));
            let call = a * c[i] + (1. - a - d) * c[i + 1] + d * c[i + 2];
            assert!((price.european_price(OptionKind::Call, x)? - call).abs() < 1e-12);
        }
        assert!(e.distribution().quantile(0.5).is_some());
        let delivery = e.delivery();
        if let Some(t) = previous.insert(delivery, e.maturity()) {
            let mid = t.midpoint(e.maturity());
            if delivery.is_some() {
                let query = CarryQuery {
                    delivery,
                    ..Default::default()
                };
                surface.interpolate_expiry_with(mid, query)?;
            } else if !surface.spec().is_futures() {
                surface.interpolate_expiry(mid)?;
            }
        }
    }
    assert_eq!(bytes, serde_json::to_vec(&SurfaceSnapshot::from(&surface))?);
    let mut changed = chain.clone();
    let quotes = &mut changed.expiries[0].quotes;
    *quotes.iter_mut().find_map(|q| q.ask.as_mut()).unwrap() += chain.tick;
    let mut anchored = config;
    anchored.spline.anchor_weight = 1.;
    let engine = Engine::new(anchored)?;
    let reference = engine.fit_anchored(&changed, &surface)?;
    let expected = reference.surface.to_snapshot();
    assert_ne!(expected, engine.fit(&changed)?.surface.to_snapshot());
    for restored in [
        Surface::try_from(cold)?,
        Surface::from_snapshot(serde_json::from_slice(&bytes)?)?,
    ] {
        assert_eq!(bytes, serde_json::to_vec(&restored.to_snapshot())?);
        let actual = engine.fit_anchored(&changed, &restored)?.surface;
        assert_eq!(expected, actual.to_snapshot());
        *checked += compare(&surface, &restored, &chain)?;
    }
    Ok(wire)
}

fn compare(a: &Surface, b: &Surface, chain: &OptionChain) -> Check<usize> {
    macro_rules! same {
        ($left:expr, $right:expr; |$x:ident| $($query:expr),+ $(,)?) => {
            $(assert_eq!({ let $x = &$left; $query }, { let $x = &$right; $query }, stringify!($query));)+
        };
    }
    same!(a, b; |s| s.spec(), s.quote_selection(), s.maturities());
    same!(a.carry(), b.carry(); |c| c.spot(), c.forwards(), c.discount_factors(),
        c.prepaid_forwards(), c.zero_rates(), c.implied_yields(), c.dividends(),
        c.sources(), c.labels(), c.deliveries());
    let mut previous = std::collections::HashMap::new();
    if !a.spec().is_futures() && a.carry().spot().is_some() {
        previous.insert(None, 0_f64);
    }
    for (e, r) in a.expiries().zip(b.expiries()) {
        let k = e.forward();
        let contracts = [(Call, k), (Put, 1.02 * k)];
        same!(e, r; |x| x.price(Call, k)?, x.prices(&contracts)?, x.european_price(Put, k)?,
            x.early_exercise_premium(Put, k)?, x.pricer().with_min_tree_steps(300)?.prices(&contracts)?,
            x.iv(k)?, x.iv_smoothed(1.2 * k)?, x.total_variance(k)?, x.quoted_strike_range(), x.atm_iv());
        same!(e.distribution(), r.distribution(); |d| d.density(k), d.cdf(k), d.prob_above(k),
            d.prob_between(k, 1.1 * k), d.quantile(0.75), d.quoted_mass(), d.condition(..k)?.mean()?,
            d.mean()?, d.moments()?, d.mode()?);
        let delivery = e.delivery();
        let prev = previous
            .insert(delivery, e.maturity())
            .filter(|_| delivery.is_some() || !a.spec().is_futures());
        let query = CarryQuery {
            delivery,
            ..Default::default()
        };
        let midpoint = prev.map(|p| p.midpoint(e.maturity()));
        for t in [e.maturity()].into_iter().chain(midpoint) {
            same!(a, b; |s| s.carry().interpolate_with(t, query)?,
                s.interpolate_expiry_with(t, query)?.european_price(Call, k)?,
                s.interpolate_expiry_with(t, query)?.distribution().cdf(k));
        }
    }
    let discrete = CarryQuery {
        delivery: None,
        dividends: DividendPolicy::DiscreteAtEstimatedTime,
    };
    let mut count = 0;
    for event in a.carry().dividends().unwrap_or_default() {
        count += 1;
        let mid = event.estimated_time.to_bits();
        for t in [mid - 1, mid, mid + 1].map(f64::from_bits) {
            same!(a, b; |s| s.carry().interpolate_with(t, discrete)?,
                s.interpolate_expiry_with(t, discrete)?.european_price(Call, a.carry().forwards()[0])?);
        }
    }
    same!(a, b; |s| audit_surface(s, Some(chain), 1e-6, 1e-4)?, score_quotes(s, chain, 0.)?);
    Ok(count)
}

#[test]
fn every_fixture_survives_memory_and_json_round_trips() -> Check {
    let manifest: Value = serde_json::from_str(include_str!("../../fixtures/manifest.json"))?;
    let mut checked = 0;
    for entry in manifest["fixtures"].as_array().unwrap() {
        let name = entry["file"].as_str().unwrap();
        check_round_trip(fixture(name), &mut checked).map_err(|err| format!("{name}: {err:?}"))?;
    }
    assert!(checked > 0, "no discrete dividend events checked");
    let mut inverse = fixture("syn_crypto_inverse_pure.json");
    inverse.spot_ref = None;
    round_trip(inverse)?;
    Ok(())
}

#[test]
fn futures_delivery_rules_and_publication_weights() -> Check {
    for (exercise, premium) in [(American, Upfront), (European, FuturesStyle)] {
        let spec = ContractSpec::linear_futures(exercise, premium);
        let mut books = Vec::new();
        for name in [Some("A"), Some("B"), None].into_iter().cycle().take(6) {
            let fallback = exercise == American && name == Some("A");
            let strike = if fallback { 99. } else { 101. };
            let t = (books.len() + 1) as f64 / 4.;
            let mut e = ExpiryQuotes::new(t, vec![Quote::call(strike, 4., 4.1)]);
            e.delivery = name.map(str::to_owned);
            e.public_forward = Some(name.map_or(98. + t, |_| 100.));
            books.push(e);
        }
        let wire = round_trip(OptionChain::new(spec, 0.01, books))?;
        for j in 0..6 {
            let all = exercise == American && j % 3 == 0;
            let rule = if all { "all" } else { "otm_only" };
            assert_eq!(wire["expiries"][j]["quote_selection"], rule);
        }
    }

    let mut chain = fixture("syn_futures_style_margin.json");
    chain.expiries[0].public_forward = Some(100.);
    chain.expiries[1].public_forward = None;
    let wire = round_trip(chain)?;
    let weight = |j: usize| wire["expiries"][j]["carry_source"].get("public_forward_weight");
    assert_eq!(weight(0), Some(&json!(0.)));
    assert_eq!(weight(1), Some(&Value::Null));
    Ok(())
}

#[cfg(target_pointer_width = "64")]
#[test]
fn native_counts_above_u32_round_trip() -> Check {
    let steps = u32::MAX as usize + 1;
    let mut config = FitConfig::default();
    config.american.min_tree_steps = steps;
    let fit = unfold_with(&fixture("ext_bimodal_event.json"), &config)?;
    let snapshot = fit.surface.to_snapshot();
    let value = serde_json::to_value(&snapshot)?;
    assert_eq!(value["default_min_tree_steps"], json!(steps));
    assert_eq!(serde_json::from_value::<SurfaceSnapshot>(value)?, snapshot);
    let restored = Surface::from_snapshot(snapshot)?;
    let exported = serde_json::to_value(restored.to_snapshot())?;
    assert_eq!(exported["default_min_tree_steps"], json!(steps));
    Ok(())
}
