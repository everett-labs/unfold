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

//! Surface snapshot serialization, schema validation and round-trip invariants.

use std::fs;

use serde_json::Value;
use serde_json::json;
use tests_integration::TestResult;
use tests_integration::fixtures_dir;
use tests_integration::load_fixture;
use unfold_core::CarryQuery;
use unfold_core::CarrySource;
use unfold_core::ContractSpec;
use unfold_core::DividendPolicy;
use unfold_core::Engine;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::QuoteSelection;
use unfold_core::Surface;
use unfold_core::SurfaceSnapshot;
use unfold_core::audit_surface;
use unfold_core::score_quotes;
use unfold_core::unfold;
use unfold_core::unfold_with;

#[test]
fn schema_v1() -> TestResult {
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

fn round_trip(chain: OptionChain) -> TestResult<Value> {
    check_round_trip(chain, &mut 0)
}

fn check_round_trip(chain: OptionChain, checked: &mut usize) -> TestResult<Value> {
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

fn compare(a: &Surface, b: &Surface, chain: &OptionChain) -> TestResult<usize> {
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
fn every_fixture_survives_memory_and_json_round_trips() -> TestResult {
    let manifest: Value = serde_json::from_slice(&fs::read(fixtures_dir().join("manifest.json"))?)?;
    let mut checked = 0;
    for entry in manifest["fixtures"].as_array().unwrap() {
        let file = entry["file"].as_str().unwrap();
        let name = file.strip_suffix(".json").unwrap_or(file);
        check_round_trip(load_fixture(name), &mut checked)
            .map_err(|err| format!("{file}: {err:?}"))?;
    }
    assert!(checked > 0, "no discrete dividend events checked");
    let mut inverse = load_fixture("syn_crypto_inverse_pure");
    inverse.spot_ref = None;
    round_trip(inverse)?;
    Ok(())
}

#[test]
fn futures_delivery_rules_and_publication_weights() -> TestResult {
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

    let mut chain = load_fixture("syn_futures_style_margin");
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
fn native_counts_above_u32_round_trip() -> TestResult {
    let steps = u32::MAX as usize + 1;
    let mut config = FitConfig::default();
    config.american.min_tree_steps = steps;
    let fit = unfold_with(&load_fixture("ext_bimodal_event"), &config)?;
    let snapshot = fit.surface.to_snapshot();
    let value = serde_json::to_value(&snapshot)?;
    assert_eq!(value["default_min_tree_steps"], json!(steps));
    assert_eq!(serde_json::from_value::<SurfaceSnapshot>(value)?, snapshot);
    let restored = Surface::from_snapshot(snapshot)?;
    let mut value = serde_json::to_value(restored.to_snapshot())?;
    assert_eq!(value["default_min_tree_steps"], json!(steps));
    value["expiries"][0]["carry_source"]["parity_pairs"] = json!(steps);
    assert_eq!(serde_json::to_value(restore(&value)?.to_snapshot())?, value);
    Ok(())
}

fn interleaved() -> OptionChain {
    let books = [Some("A"), Some("B"), None, Some("A"), Some("B"), None]
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            let strike = if name == Some("A") { 99. } else { 101. };
            let mut e = ExpiryQuotes::new((i + 1) as f64 / 4., vec![Quote::call(strike, 4., 4.1)]);
            e.delivery = name.map(str::to_owned);
            e.public_forward = Some(if name.is_none() {
                98. + i as f64 / 4.
            } else {
                100.
            });
            e
        })
        .collect();
    OptionChain::new(ContractSpec::linear_futures(American, Upfront), 0.01, books)
}

fn wire(chain: OptionChain) -> Value {
    let snapshot = unfold(&chain).unwrap().surface.to_snapshot();
    let value = serde_json::to_value(snapshot).unwrap();
    restore(&value).unwrap();
    value
}

fn restore(value: &Value) -> unfold_core::Result<Surface> {
    Surface::from_snapshot(serde_json::from_value(value.clone()).unwrap())
}

#[track_caller]
fn reject(value: &Value) {
    assert_eq!(restore(value).unwrap_err().kind(), ErrorKind::InvalidInput);
}

#[track_caller]
fn reject_fields(valid: &Value, changes: &[(&str, Value)]) {
    for (path, value) in changes {
        let mut bad = valid.clone();
        *bad.pointer_mut(path).unwrap() = value.clone();
        assert_eq!(
            restore(&bad).err().map(|e| e.kind()),
            Some(ErrorKind::InvalidInput),
            "{path} = {value}"
        );
    }
}

#[test]
fn strict_wire_format_and_optional_fields() {
    let chain = interleaved();
    assert_eq!(
        unfold(&chain).unwrap().surface.quote_selection(),
        QuoteSelection::ContractDefault
    );
    let mut value = wire(chain);
    assert_eq!(value.get("spot"), Some(&Value::Null));
    value.as_object_mut().unwrap().remove("spot");
    let row = value["expiries"][2].as_object_mut().unwrap();
    for field in ["label", "delivery", "dividend_pv_step"] {
        assert_eq!(row.remove(field), Some(Value::Null));
    }
    row.insert("carry_source".into(), json!({"kind":"spot_reference"}));
    restore(&value).unwrap();
    for path in ["", "/expiries/2", "/expiries/2/carry_source"] {
        let mut bad = value.clone();
        bad.pointer_mut(path).unwrap()["parity_pairs"] = json!(5);
        assert!(serde_json::from_value::<SurfaceSnapshot>(bad).is_err());
    }
    value["version"] = json!(u64::from(u32::MAX) + 1);
    assert!(serde_json::from_value::<SurfaceSnapshot>(value).is_err());
}

#[test]
fn validate_header_and_spot_carry() {
    let mut value = wire(load_fixture("ext_bimodal_event"));
    value["expiries"][0]["label"] = json!("first");
    let first = value["expiries"][0]["maturity"].as_f64().unwrap();
    let spot = value["spot"].as_f64().unwrap();
    restore(&value).unwrap();
    reject_fields(
        &value,
        &[
            ("/version", json!(0)),
            ("/version", json!(2)),
            ("/default_min_tree_steps", json!(0)),
            ("/default_min_tree_steps", json!(1)),
            ("/solver_tol", json!(0)),
            ("/solver_tol", json!(-1)),
            ("/expiries", json!([])),
            ("/expiries/0/maturity", json!(0)),
            ("/expiries/1/maturity", json!(first / 2.)),
            ("/expiries/1/maturity", json!(first)),
            ("/expiries/1/maturity", json!(first + 5e-13)),
            ("/expiries/1/label", json!("first")),
            ("/expiries/0/label", json!(" ")),
            ("/expiries/0/delivery", json!("A")),
            ("/spot", Value::Null),
            ("/spot", json!(0)),
            ("/expiries/0/discount_factor", Value::Null),
            ("/expiries/0/prepaid_forward", Value::Null),
            ("/expiries/0/dividend_pv_step", Value::Null),
            ("/expiries/0/dividend_pv_step", json!(-1)),
            ("/expiries/0/forward", json!(1)),
            ("/expiries/0/carry_source/public_forward_weight", json!(1)),
            ("/expiries/0/carry_source", json!({"kind":"spot_reference"})),
        ],
    );
    let mut rows = Vec::new();
    for j in 1..=257 {
        let mut row = value["expiries"][0].clone();
        row["label"] = Value::Null;
        row["maturity"] = json!(j);
        rows.push(row);
    }
    let mut many = value.clone();
    many["expiries"] = Value::Array(rows);
    reject(&many);
    many["expiries"].as_array_mut().unwrap().pop();
    restore(&many).unwrap();

    value["expiries"][0]["dividend_pv_step"] = json!(spot / 2.);
    value["expiries"][1]["dividend_pv_step"] = json!(spot / 2.);
    reject(&value);
    value["expiries"][1]["dividend_pv_step"] = json!(spot / 2. - 0.01);
    restore(&value).unwrap();
}

#[test]
fn published_dividends_survive_decimal_rounding() {
    let mut value = wire(load_fixture("syn_american_discrete_div"));
    let threshold = 5e-4 * value["spot"].as_f64().unwrap();
    let below = f64::from_bits(threshold.to_bits() - 1);
    value["expiries"][0]["dividend_pv_step"] = json!(below);
    let surface =
        Surface::from_snapshot(serde_json::from_str(&value.to_string()).unwrap()).unwrap();
    assert_eq!(
        surface.carry().dividends().unwrap()[0]
            .present_value
            .to_bits(),
        below.to_bits()
    );
}

#[test]
fn daily_margin_needs_explicit_style_and_uniform_selection() {
    let mut value = wire(load_fixture("syn_futures_style_margin"));
    reject_fields(&value, &[("/expiries/0/quote_selection", json!("all"))]);
    value["spec"]
        .as_object_mut()
        .unwrap()
        .remove("premium_style");
    assert!(serde_json::from_value::<SurfaceSnapshot>(value).is_err());
}

#[test]
fn inverse_fill_sources_follow_anchor_positions() {
    let mut value = wire(load_fixture("syn_crypto_inverse_pure"));
    let set = |v: &mut Value, rows: [(&str, f64); 3]| {
        for (i, (kind, forward)) in rows.into_iter().enumerate() {
            let row = &mut v["expiries"][i];
            row["maturity"] = json!(i + 1);
            row["forward"] = json!(forward);
            row["carry_source"]["kind"] = json!(kind);
        }
    };
    let flat = ("flat_extrapolation", 100.);
    set(&mut value, [flat, ("inverse_parity", 100.), flat]);
    restore(&value).unwrap();
    reject_fields(
        &value,
        &[
            ("/expiries/0/forward", json!(10.)),
            ("/expiries/2/forward", json!(1000.)),
            ("/expiries/0/carry_source/kind", json!("interpolated")),
            ("/expiries/2/carry_source/kind", json!("interpolated")),
            ("/expiries/1/carry_source/kind", json!("flat_extrapolation")),
        ],
    );
    // The middle expiry is halfway in time, so its forward is the geometric mean.
    set(
        &mut value,
        [
            ("public_forward", 10.),
            ("interpolated", 100.),
            ("inverse_parity", 1000.),
        ],
    );
    restore(&value).unwrap();
    reject_fields(
        &value,
        &[
            ("/expiries/1/carry_source/kind", json!("flat_extrapolation")),
            ("/expiries/1/forward", json!(100.0000002)),
        ],
    );
}

#[test]
fn futures_spot_fallback_is_per_delivery_and_uses_one_price() {
    let source = json!({"kind":"spot_reference"});
    let mut v = wire(interleaved());
    v["expiries"][0]["carry_source"] = source.clone();
    reject(&v);
    v["expiries"][3]["carry_source"] = source.clone();
    restore(&v).unwrap();

    let mut v = wire(load_fixture("syn_futures_style_margin"));
    for row in v["expiries"].as_array_mut().unwrap() {
        row["carry_source"] = source.clone();
    }
    reject(&v);
    for row in v["expiries"].as_array_mut().unwrap() {
        linear(row, 80., 1.);
    }
    linear(&mut v["expiries"][2], 80. * (1. + 0.99e-9), 1.);
    restore(&v).unwrap();
    linear(&mut v["expiries"][2], 80. * (1. + 2e-9), 1.);
    reject(&v);
}

#[test]
fn contract_specific_fields_and_shared_delivery() {
    let inverse = wire(load_fixture("syn_crypto_inverse_pure"));
    reject_fields(
        &inverse,
        &[
            ("/expiries/0/quote_selection", json!("all")),
            ("/expiries/0/discount_factor", json!(1)),
            ("/expiries/0/prepaid_forward", json!(1)),
            ("/expiries/0/dividend_pv_step", json!(0)),
            (
                "/expiries/0/carry_source",
                json!({"kind":"joint_fit","parity_pairs":0}),
            ),
        ],
    );
    let mut reference = inverse;
    let spot = reference["spot"].as_f64().unwrap();
    for row in reference["expiries"].as_array_mut().unwrap() {
        row["carry_source"] = json!({"kind":"spot_reference"});
        row["forward"] = json!(spot);
    }
    restore(&reference).unwrap();
    reject_fields(
        &reference,
        &[
            ("/spot", Value::Null),
            ("/expiries/0/forward", json!(spot * (1. + 2e-9))),
            ("/expiries/1/carry_source/kind", json!("inverse_parity")),
        ],
    );
    reference["expiries"][0]["forward"] = json!(spot * (1. + 0.99e-9));
    restore(&reference).unwrap();
    let mut futures = wire(interleaved());
    assert_ne!(
        futures["expiries"][0]["quote_selection"],
        futures["expiries"][1]["quote_selection"]
    );
    reject_fields(
        &futures,
        &[(
            "/expiries/3/quote_selection",
            futures["expiries"][1]["quote_selection"].clone(),
        )],
    );
    reject_fields(
        &futures,
        &[
            ("/spot", json!(100)),
            ("/expiries/2/delivery", json!(" ")),
            ("/expiries/0/dividend_pv_step", json!(0)),
            ("/expiries/0/prepaid_forward", Value::Null),
            ("/expiries/0/discount_factor", Value::Null),
            ("/expiries/0/carry_source", json!({"kind":"inverse_parity"})),
            ("/expiries/0/carry_source/public_forward_weight", json!(-1)),
        ],
    );
    let row = &mut futures["expiries"][0];
    row["carry_source"] = json!({"kind":"joint_fit","parity_pairs":0});
    let absent = restore(&futures).unwrap();
    futures["expiries"][0]["carry_source"]["public_forward_weight"] = json!(0.);
    let zero = restore(&futures).unwrap();
    assert_ne!(zero.carry().sources()[0], absent.carry().sources()[0]);
    assert_eq!(
        serde_json::to_value(zero.to_snapshot()).unwrap()["expiries"][0]["carry_source"]["public_forward_weight"],
        json!(0.)
    );
    let row = &mut futures["expiries"][0];
    row["forward"] = json!(101.);
    row["prepaid_forward"] = json!(101. * row["discount_factor"].as_f64().unwrap());
    reject(&futures);
    futures["expiries"][0]["delivery"] = Value::Null;
    restore(&futures).unwrap();
}

#[test]
fn finite_inputs_must_also_produce_usable_interpolation() {
    let mut chain = load_fixture("syn_crypto_inverse_pure");
    chain.spot_ref = Some(1e-305);
    let fit = unfold(&chain).unwrap();
    assert!(fit.audit.unwrap().passed);
    let snapshot = fit.surface.to_snapshot();
    let restored = Surface::from_snapshot(snapshot.clone()).unwrap();
    assert_eq!(restored.to_snapshot(), snapshot);

    let mut v = triangle();
    v["spot"] = json!(1e300);
    let row = &mut v["expiries"][0];
    row["maturity"] = json!(1.);
    row["dividend_pv_step"] = json!(0.);
    for f in [5.1e-24, 1e-200] {
        linear(&mut v["expiries"][0], f, 1.);
        let surface = restore(&v).unwrap();
        let near = surface.carry().interpolate(1. - f64::EPSILON / 2.).unwrap();
        assert!((near.forward / f - 1.).abs() < 1e-12);
        assert_eq!(near.prepaid_forward, Some(near.forward));
    }

    // Inverse carry has no discount rate that could independently overflow.
    let mut inverse = wire(load_fixture("syn_crypto_inverse_pure"));
    inverse["expiries"][0]["maturity"] = json!(1e-320);
    reject(&inverse);
    inverse["expiries"][0]["maturity"] = json!(1e-200);
    restore(&inverse).unwrap();
}

#[test]
fn spline_structure() {
    let value = wire(load_fixture("ext_bimodal_event"));
    reject_fields(
        &value,
        &[
            ("/expiries/0/width", json!(0)),
            ("/expiries/0/width", json!(200)),
            ("/expiries/0/quoted_strike_range", json!([2, 1])),
            ("/expiries/0/quoted_strike_range", json!([0, 1])),
            ("/expiries/0/breakpoints/0", json!(0)),
            (
                "/expiries/0/breakpoints/1",
                value["expiries"][0]["breakpoints"][0].clone(),
            ),
            ("/expiries/0/controls", json!([])),
            ("/expiries/0/left_tail_alpha", json!(1)),
            ("/expiries/0/right_tail_lambda", json!(0)),
        ],
    );
}

#[test]
fn delivery_accepts_equal_or_nested_tails_only() -> TestResult {
    let mut value = wire(interleaved());
    // Reuse the same curve on both dates to model the legacy shared joins.
    for key in [
        "breakpoints",
        "controls",
        "left_tail_put",
        "left_tail_alpha",
        "right_tail_lambda",
    ] {
        value["expiries"][3][key] = value["expiries"][0][key].clone();
    }
    restore(&value)?;
    let last = value["expiries"][3]["breakpoints"]
        .as_array()
        .unwrap()
        .len()
        - 1;
    // One representable step leaves each individual curve safe to restore.
    // Change just the later date in delivery A, skipping intervening books.
    for (key, increasing) in [
        ("breakpoints/0", false),
        (&format!("breakpoints/{last}"), true),
        ("left_tail_alpha", false),
        ("right_tail_lambda", false),
    ] {
        let path = format!("/expiries/3/{key}");
        let bits = value.pointer(&path).unwrap().as_f64().unwrap().to_bits();
        let down = json!(f64::from_bits(bits - 1));
        let up = json!(f64::from_bits(bits + 1));
        let (valid, reversed) = if increasing { (up, down) } else { (down, up) };
        reject_fields(&value, &[(&path, reversed)]);
        *value.pointer_mut(&path).unwrap() = valid;
        restore(&value)?;
    }
    Ok(())
}

fn triangle() -> Value {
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

#[test]
fn mode_distinguishes_tail_limits_from_join_values() -> TestResult {
    let mut value = triangle();
    let early = &mut value["expiries"][0];
    early["right_tail_lambda"] = json!(16.);
    early["controls"][6] = json!(1e-9);
    early["left_tail_alpha"] = json!(4.);
    early["left_tail_put"] = json!(1e-9);
    let t = early["maturity"].as_f64().unwrap();
    let mut late = early.clone();
    late["label"] = Value::Null;
    late["maturity"] = json!(2. * t);
    late["breakpoints"][4] = json!(2.);
    late["controls"][6] = json!(0.);
    value["expiries"].as_array_mut().unwrap().push(late);
    let surface = restore(&value)?;
    // The variance clock rounds back to the first expiry just above t.
    for dist in [
        surface.expiry(0).unwrap().distribution(),
        surface
            .interpolate_expiry(f64::from_bits(t.to_bits() + 1))?
            .distribution(),
        surface.interpolate_expiry(1.5 * t)?.distribution(),
    ] {
        let dist = dist.normalized();
        // Both wings rise toward the spline but drop at the join itself.
        let right = dist.condition(1.75..)?;
        assert!(right.density(1.751) > right.density(1.75));
        assert_eq!(right.mode()?, None);
        assert_eq!(right.log_returns().mode()?, None);
        let left = dist.condition(..=0.25)?;
        assert!(left.density(0.249) > left.density(0.25));
        assert_eq!(left.mode()?, None);
        assert_eq!(dist.condition(1.751..)?.mode()?, Some(1.751));
        assert_eq!(dist.condition(..=0.249)?.mode()?, Some(0.249));
        assert_eq!(dist.mode()?, Some(1.));
    }

    // Immediately below the last expiry the clock rounds to its upper endpoint.
    let last = surface.interpolate_expiry(f64::from_bits((2. * t).to_bits() - 1))?;
    assert_eq!(
        last.distribution()
            .normalized()
            .condition(..=0.25)?
            .mode()?,
        None
    );

    // A slower decay puts the spline value above the right-hand limit.
    for row in value["expiries"].as_array_mut().unwrap() {
        row["right_tail_lambda"] = json!(4.);
    }
    let surface = restore(&value)?;
    let dist = surface
        .interpolate_expiry(1.5 * t)?
        .distribution()
        .normalized();
    let right = dist.condition(1.75..)?;
    assert!(right.density(1.75) > right.density(1.751));
    assert_eq!(right.mode()?, Some(1.75));
    assert_eq!(
        dist.condition((std::ops::Bound::Excluded(1.75), std::ops::Bound::Unbounded))?
            .mode()?,
        None
    );
    Ok(())
}

#[test]
fn blended_mode_follows_both_exponential_wings() -> TestResult {
    let mut value = triangle();
    let early = &mut value["expiries"][0];
    early["right_tail_lambda"] = json!(0.4);
    early["controls"][6] = json!(1e-9);
    let t = early["maturity"].as_f64().unwrap();
    let mut late = early.clone();
    late["label"] = Value::Null;
    late["maturity"] = json!(2. * t);
    late["breakpoints"][4] = json!(2.);
    late["right_tail_lambda"] = json!(0.04);
    late["controls"][6] = json!(2e-8);
    value["expiries"].as_array_mut().unwrap().push(late);
    let surface = restore(&value)?;
    let dist = surface
        .interpolate_expiry(1.5 * t)?
        .distribution()
        .normalized();
    // The full view crosses the mixed spline/tail interval. In log units
    // each wing contributes a peak, and conditioning can exclude the first.
    assert_eq!(dist.mode()?, Some(1.));
    for start in [2.1, 15.] {
        let tail = dist.condition(start..)?.log_returns();
        let mode = tail.mode()?.unwrap();
        let peak = (0..=4096)
            .map(|i| tail.density((start + i as f64 / 100.).ln()))
            .fold(0., f64::max);
        assert!(tail.density(mode) >= peak);
    }

    // Only the later wing remains. Its single peak at 1/rate can be excluded.
    value["expiries"][0]["controls"][6] = json!(0.);
    let surface = restore(&value)?;
    let tail = surface
        .interpolate_expiry(1.5 * t)?
        .distribution()
        .normalized();
    assert_eq!(
        tail.condition(3.0..)?.log_returns().mode()?,
        Some(25_f64.ln())
    );
    assert_eq!(
        tail.condition((std::ops::Bound::Excluded(25.), std::ops::Bound::Unbounded))?
            .log_returns()
            .mode()?,
        None
    );
    Ok(())
}

#[test]
fn tiny_rising_density_has_finite_tail_quantiles() -> TestResult {
    let mut value = triangle();
    // Lift the first flat span slightly, keeping its left density zero.
    value["expiries"][0]["controls"][2] = json!(5. / 12. - 1e-15);
    value["expiries"][0]["controls"][3] = json!(1.6e-14);
    let surface = restore(&value)?;
    let dist = surface.expiry(0).unwrap().distribution().normalized();
    assert_eq!(dist.density(0.25), 0.);
    let mass = dist.prob_between(0.25, 0.5);
    assert!(0. < mass && mass < 1e-13);
    let rising = dist.condition(0.25..=0.5)?;
    for view in [dist, rising] {
        let [a, b] = [f64::from_bits(1), 1e-320].map(|p| view.quantile(p).unwrap());
        assert!(0.25 <= a && a <= b && b < 0.5);
    }
    assert_eq!(rising.quantile(0.25), Some(0.375));
    Ok(())
}

#[test]
fn reverse_quantiles_approach_a_zero_density_endpoint() -> TestResult {
    let surface = restore(&triangle())?;
    let dist = surface.expiry(0).unwrap().distribution().normalized();
    let falling = dist.condition(1.0..=1.5)?;
    assert_eq!(falling.density(1.5), 0.);
    let [a, b] = [1. - f64::EPSILON, 1. - f64::EPSILON / 2.].map(|p| falling.quantile(p).unwrap());
    assert!(1. < a && a < b && b < 1.5);
    assert!((b - (1.5 - 0.5 * (f64::EPSILON / 2.).sqrt())).abs() <= f64::EPSILON);
    Ok(())
}

#[test]
fn each_join_limit_can_independently_reject_a_discontinuity() {
    // At the left join (1/4), a put increment p changes slope by 4αp
    // and density by 16α(α-1)p. Vary α so just one limit is crossed.
    let mut value = triangle();
    for (alpha, limit) in [(2., 1e-6), (3., 1e-5 / 12.), (4., 1e-4 / 192.)] {
        value["expiries"][0]["left_tail_alpha"] = json!(alpha);
        value["expiries"][0]["left_tail_put"] = json!(0.99 * limit);
        restore(&value).unwrap();
        value["expiries"][0]["left_tail_put"] = json!(1.01 * limit);
        reject(&value);
    }
}

#[test]
fn reject_torn_or_negative_curves_but_keep_solver_residuals() {
    let mut value = triangle();
    value["expiries"][0]["left_tail_put"] = json!(-1e-15);
    restore(&value).unwrap();
    reject_fields(
        &value,
        &[
            ("/expiries/0/left_tail_alpha", json!(1.5)),
            ("/expiries/0/left_tail_put", json!(0.0002)),
            ("/expiries/0/controls", json!(vec![0.; 7])),
            ("/expiries/0/controls/3", json!(0.3)),
        ],
    );
    // Removing one empty outer span leaves a sound triangle but too few breakpoints.
    let mut short = value.clone();
    short["expiries"][0]["breakpoints"] = json!([0.5, 1., 1.5, 1.75]);
    short["expiries"][0]["controls"] = json!([0.5, 1. / 3., 0., 0., 0., 0.]);
    reject(&short);
    for shift in [-10., 2.] {
        let mut bad = value.clone();
        for c in bad["expiries"][0]["controls"].as_array_mut().unwrap() {
            *c = json!(c.as_f64().unwrap() + shift);
        }
        reject(&bad);
    }
    // Moving the first control one ULP above intrinsic across a three-ULP
    // span gives initial slope -2 and integrated mass 2, despite tiny price error.
    let u = f64::EPSILON / 2.;
    let row = &mut value["expiries"][0];
    row["breakpoints"] = json!([0.5, 0.5 + 3. * u, 1., 1.5, 2.]);
    row["left_tail_put"] = json!(0.);
    row["controls"] = json!([0.5 + u, 0.5 - u, 0.5 - u - 1. / 6., 0., 0., 0., 0.]);
    reject(&value);
}

#[test]
fn adjacent_header_and_width_limits() {
    let mut value = wire(load_fixture("ext_bimodal_event"));
    value["default_min_tree_steps"] = json!(2);
    value["expiries"][0]["maturity"] = json!(1e-12);
    value["expiries"][1]["maturity"] = json!(f64::from_bits(2e-12_f64.to_bits() + 1));
    let width = f64::MAX.ln() / 4.;
    value["expiries"][0]["width"] = json!(width);
    restore(&value).unwrap();
    reject_fields(
        &value,
        &[
            ("/default_min_tree_steps", json!(1)),
            ("/expiries/1/maturity", json!(2e-12)),
            (
                "/expiries/0/width",
                json!(f64::from_bits(width.to_bits() + 1)),
            ),
        ],
    );
}

#[test]
fn margin_discounts_allow_solver_noise_only() {
    let mut value = wire(load_fixture("syn_futures_style_margin"));
    value["expiries"].as_array_mut().unwrap().truncate(1);
    linear(&mut value["expiries"][0], 100., 1. - 1e-10);
    assert_eq!(
        serde_json::to_value(restore(&value).unwrap().to_snapshot()).unwrap(),
        value
    );
    linear(&mut value["expiries"][0], 100., 0.5);
    reject(&value);
}

#[test]
fn tiny_right_premium_does_not_overflow_density() {
    let mut value = triangle();
    let row = &mut value["expiries"][0];
    row["controls"][6] = json!(1e-320);
    row["right_tail_lambda"] = json!(1e155);
    let surface = restore(&value).unwrap();
    let density = surface.expiry(0).unwrap().distribution().normalized();
    let right = 1.75;
    for x in [right + 1., right * 2.] {
        assert_eq!(density.density(x), 0.);
    }
}

#[test]
fn discrete_yield_must_fit_on_both_sides_of_the_jump() {
    let mut v = triangle();
    v["spot"] = json!(1.);
    let row = &mut v["expiries"][0];
    linear(row, 1e-6, 1.);
    row["maturity"] = json!(1e-307);
    row["dividend_pv_step"] = json!(0.);
    restore(&v).unwrap();
    v["expiries"][0]["dividend_pv_step"] = json!(0.9);
    reject(&v);
    v["expiries"][0]["maturity"] = json!(2e-307);
    restore(&v).unwrap();
}

#[test]
fn discrete_midpoint_must_retain_a_positive_forward() {
    let mut value = wire(load_fixture("ext_bimodal_event"));
    value["spot"] = json!(100.);
    for row in value["expiries"].as_array_mut().unwrap() {
        linear(row, 1e-200, 1.);
        row["dividend_pv_step"] = json!(0.);
    }
    restore(&value).unwrap();
    value["expiries"][1]["dividend_pv_step"] = json!(1.);
    reject(&value);
    linear(&mut value["expiries"][0], 1., 1.);
    restore(&value).unwrap();
}

#[test]
fn dividend_validation_follows_the_representable_midpoint() {
    let mut v = wire(load_fixture("ext_bimodal_event"));
    v["spot"] = json!(100.);
    let rows = v["expiries"].as_array_mut().unwrap();
    rows.truncate(2);
    // Here a single ulp exceeds the absolute maturity deduplication tolerance.
    let start = 8192_f64;
    let ulp = start * f64::EPSILON;
    for (row, step) in rows.iter_mut().zip([0., 1.]) {
        linear(row, 1e-180, 1.);
        row["maturity"] = json!(start + step * ulp);
        row["dividend_pv_step"] = json!(step);
    }
    let surface = restore(&v).unwrap();
    let carry = surface.carry();
    let time = carry.dividends().unwrap()[0].estimated_time;
    assert_eq!(carry.interpolate(time).unwrap().forward, 1e-180);
    // One more ulp makes the underflowing post-dividend query reachable.
    v["expiries"][1]["maturity"] = json!(start + 2. * ulp);
    reject(&v);
    // Three ulps round the jump to two thirds, so the post-step forward fits.
    v["expiries"][1]["maturity"] = json!(start + 3. * ulp);
    let surface = restore(&v).unwrap();
    let query = CarryQuery {
        delivery: None,
        dividends: DividendPolicy::DiscreteAtEstimatedTime,
    };
    let point = surface
        .carry()
        .interpolate_with(start + 2. * ulp, query)
        .unwrap();
    assert!((point.forward / 1e-300 - 1.).abs() < 1e-12);
}

#[test]
fn finite_variances_can_still_overflow_cubic_slopes() {
    let mut value = wire(load_fixture("syn_crypto_inverse_pure"));
    for (i, t) in [1., 2., 1e100].into_iter().enumerate() {
        value["expiries"][i]["maturity"] = json!(t);
    }
    restore(&value).unwrap();
    reject_fields(&value, &[("/expiries/2/maturity", json!(1e308))]);
}

#[test]
fn valid_density_still_requires_breakpoints_on_both_sides_of_forward() {
    // A linear density falling to zero on the right matches a quadratic put
    // on the left. Its length sqrt(3) makes the mean exactly one.
    let mut value = triangle();
    let row = &mut value["expiries"][0];
    let length = 3_f64.sqrt();
    let p = 1. / (2. + length);
    row["left_tail_put"] = json!(p);
    row["breakpoints"] = json!([0., 0.25, 0.5, 0.75, 1.].map(|u| 1. + length * u));
    // Cubic call p*(1-u)^3 on four equal spans.
    row["controls"] = json!([p, 0.75 * p, 0.375 * p, 0.09375 * p, 0., 0., 0.]);
    reject(&value);
    value["expiries"][0]["breakpoints"][0] = json!(1. - f64::EPSILON);
    restore(&value).unwrap();

    // Mirror the ramp on [0.5,1]. Match its price, slope and density
    // to an exponential call at one. The put is p*u^3.
    let row = &mut value["expiries"][0];
    let rate = 2. * 6_f64.sqrt();
    let p = 1. / (rate + 6.);
    row["breakpoints"] = json!([0.5, 0.625, 0.75, 0.875, 1.]);
    row["left_tail_put"] = json!(0.);
    row["right_tail_lambda"] = json!(rate);
    row["controls"] = json!([
        0.5,
        11. / 24.,
        0.375,
        0.25 + 0.09375 * p,
        0.125 + 0.375 * p,
        1. / 24. + 0.75 * p,
        p
    ]);
    reject(&value);
    value["expiries"][0]["breakpoints"][4] = json!(1. + f64::EPSILON);
    restore(&value).unwrap();
}

fn linear(row: &mut Value, forward: f64, discount: f64) {
    row["forward"] = json!(forward);
    row["discount_factor"] = json!(discount);
    row["prepaid_forward"] = json!(forward * discount);
}

#[test]
fn physical_strikes_and_density_must_fit_in_f64() {
    let mut v = triangle();
    v["spot"] = json!(1.);
    for forward in [f64::from_bits(1), 1e-308, 1.79e308] {
        linear(&mut v["expiries"][0], forward, 1.);
        reject(&v);
    }
    for forward in [2e-308, 1e308] {
        linear(&mut v["expiries"][0], forward, 1.);
        restore(&v).unwrap();
    }
}

#[test]
fn subnormal_discount_preserves_log_forward_and_listed_rates() {
    let mut v = triangle();
    v["spot"] = json!(1.);
    let row = &mut v["expiries"][0];
    row["maturity"] = json!(1.);
    row["dividend_pv_step"] = json!(0.);
    let forward = 1e307_f64;
    let discount = f64::from_bits(1);
    linear(row, forward, discount);
    let surface = restore(&v).unwrap();
    let carry = surface.carry();
    let t = 0.9995;
    let near = carry.interpolate(t).unwrap();
    let listed = carry.interpolate(1.).unwrap();
    assert!((near.forward / forward.powf(t) - 1.).abs() < 1e-12);
    for point in [near, listed] {
        assert!((point.zero_rate.unwrap() + discount.ln()).abs() < 1e-12);
        assert!((point.implied_yield.unwrap() + (forward * discount).ln()).abs() < 1e-12);
    }
}

#[test]
fn dividend_cash_discounts_back_to_the_published_step() {
    let mut v = triangle();
    v["spot"] = json!(100.);
    let row = &mut v["expiries"][0];
    row["maturity"] = json!(1.);
    linear(row, 180., 0.5);
    row["dividend_pv_step"] = json!(10.);
    let surface = restore(&v).unwrap();
    let carry = surface.carry();
    let [event] = carry.dividends().unwrap() else {
        panic!("expected one dividend");
    };
    assert_eq!(event.estimated_time, 0.5);
    let discount = carry.interpolate(0.5).unwrap().discount_factor.unwrap();
    assert!((event.estimated_cash - 10. / 0.5_f64.sqrt()).abs() < 1e-12);
    assert!((event.estimated_cash * discount - 10.).abs() < 1e-12);
}

#[test]
fn published_dividend_cash_must_be_representable() {
    let mut v = triangle();
    v["spot"] = json!(1.);
    let row = &mut v["expiries"][0];
    row["maturity"] = json!(1.);
    row["dividend_pv_step"] = json!(f64::from_bits(1));
    linear(row, 1., 1.);
    restore(&v).unwrap();
    // A positive step must not round to zero cash.
    linear(&mut v["expiries"][0], 1., 9.);
    reject(&v);
}

#[test]
fn dividend_cash_overflow_rejects_an_otherwise_finite_snapshot() {
    let mut v = wire(load_fixture("ext_bimodal_event"));
    v["spot"] = json!(1.);
    let unit = f64::from_bits(1);
    let rows = v["expiries"].as_array_mut().unwrap();
    rows.truncate(2);
    linear(&mut rows[0], 1e306, unit);
    rows[0]["dividend_pv_step"] = json!(0.);
    rows[1]["dividend_pv_step"] = json!(1e-15);
    // The midpoint rounds to two units, so the cash fits.
    linear(&mut rows[1], 1e306, 3. * unit);
    restore(&v).unwrap();
    // Now it rounds to one unit. The log-space forward still fits,
    // but the cash needed to recover the step at that discount does not.
    linear(&mut v["expiries"][1], 1e306, 2. * unit);
    reject(&v);
}

#[test]
fn pre_dividend_forward_must_stay_finite() {
    let mut v = wire(load_fixture("ext_bimodal_event"));
    v["spot"] = json!(1.);
    let with_discount = |mut v: Value, d: f64| {
        for (i, pv) in [0., 0.5].into_iter().enumerate() {
            let row = &mut v["expiries"][i];
            linear(row, 1e307, d);
            row["dividend_pv_step"] = json!(pv);
        }
        v
    };
    reject(&with_discount(v.clone(), 2e-309));
    restore(&with_discount(v, 3e-309)).unwrap();
}

#[test]
fn interleaved_discount_must_keep_delivery_prepaid_finite() {
    let mut v = wire(interleaved());
    let rows = v["expiries"].as_array_mut().unwrap();
    rows.truncate(4);
    for i in [0, 3] {
        linear(&mut rows[i], 1e307, 1.);
    }
    linear(&mut rows[1], 1., 20.);
    reject(&v);
    linear(&mut v["expiries"][1], 1., 15.);
    restore(&v).unwrap();
}
