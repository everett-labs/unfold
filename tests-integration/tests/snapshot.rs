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
use std::ops::Bound::Excluded;
use std::ops::Bound::Included;
use std::ops::Bound::Unbounded;

use approx::assert_abs_diff_eq;
use serde_json::Value;
use serde_json::json;
use tests_integration::TestResult;
use tests_integration::fixtures_dir;
use tests_integration::load_fixture;
use unfold_core::CarryQuery;
use unfold_core::CarrySource;
use unfold_core::ContractSpec;
use unfold_core::Distribution;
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
fn delivery_accepts_equal_or_nested_tails_only() -> unfold_core::Result<()> {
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

fn triangle_pair() -> (Value, f64) {
    let mut value = triangle();
    let mut late = value["expiries"][0].clone();
    let t = late["maturity"].as_f64().unwrap();
    late["label"] = Value::Null;
    late["maturity"] = json!(2. * t);
    late["breakpoints"][4] = json!(2.);
    value["expiries"].as_array_mut().unwrap().push(late);
    (value, t)
}

fn normalized_at(surface: &Surface, t: f64) -> unfold_core::Result<Distribution<'_>> {
    Ok(surface.interpolate_expiry(t)?.distribution().normalized())
}

#[test]
fn mode_distinguishes_tail_limits_from_join_values() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    for row in value["expiries"].as_array_mut().unwrap() {
        row["right_tail_lambda"] = json!(16.);
        row["left_tail_alpha"] = json!(4.);
        row["left_tail_put"] = json!(1e-9);
    }
    value["expiries"][0]["controls"][6] = json!(1e-9);
    let surface = restore(&value)?;
    // The variance clock rounds to each endpoint just inside the interval.
    for time in [t, f64::from_bits(t.to_bits() + 1), 1.5 * t] {
        let dist = normalized_at(&surface, time)?;
        // Both wings rise toward the spline but drop at the join itself.
        let right = dist.condition(1.75..)?;
        assert!(right.density(1.751) > right.density(1.75), "{right:?}");
        assert_eq!(right.mode()?, None);
        assert_eq!(right.log_returns().mode()?, None);
        let left = dist.condition(..=0.25)?;
        assert!(left.density(0.249) > left.density(0.25), "{left:?}");
        assert_eq!(left.mode()?, None);
        assert_eq!(dist.condition(1.751..)?.mode()?, Some(1.751));
        assert_eq!(dist.condition(..=0.249)?.mode()?, Some(0.249));
        assert_eq!(dist.mode()?, Some(1.));
    }

    let last = normalized_at(&surface, f64::from_bits((2. * t).to_bits() - 1))?;
    assert_eq!(last.condition(..=0.25)?.mode()?, None);

    // A closed bound just below the join can have the same rounded log.
    let join = f64::from_bits(0.25_f64.to_bits() - 1);
    let high = f64::from_bits(join.to_bits() - 1);
    let mut shifted = value.clone();
    for row in shifted["expiries"].as_array_mut().unwrap() {
        row["breakpoints"][0] = json!(join);
    }
    let shifted = restore(&shifted)?;
    for time in [t, 1.5 * t] {
        let dist = normalized_at(&shifted, time)?;
        assert_eq!(dist.condition(..=high)?.mode()?, Some(high));
        assert_eq!(dist.condition(..high)?.mode()?, None);
    }

    // A slower decay puts the spline value above the right-hand limit.
    for row in value["expiries"].as_array_mut().unwrap() {
        row["right_tail_lambda"] = json!(4.);
    }
    let surface = restore(&value)?;
    for time in [t, 1.5 * t] {
        let dist = normalized_at(&surface, time)?;
        let right = dist.condition(1.75..)?;
        assert!(right.density(1.75) > right.density(1.751), "{right:?}");
        assert_eq!(right.mode()?, Some(1.75));
        assert_eq!(dist.condition((Excluded(1.75), Unbounded))?.mode()?, None);
    }
    Ok(())
}

#[test]
fn tiny_power_premiums_preserve_the_zero_limit_and_finite_peaks() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    for (alpha, put) in [(1. + f64::EPSILON, 1e-320), (1.01, 1e-315)] {
        for row in value["expiries"].as_array_mut().unwrap() {
            row["left_tail_alpha"] = json!(alpha);
            row["left_tail_put"] = json!(put);
        }
        let surface = restore(&value)?;
        for time in [t, 1.5 * t] {
            let dist = normalized_at(&surface, time)?;
            assert_eq!(dist.mode()?, None);
            let low = 1e-317;
            assert!(dist.density(low) < dist.density(1.), "{alpha}");
            assert_eq!(dist.condition(low..)?.mode()?, Some(1.));
            // Even a wing with vanishing integrated mass can beat the very
            // start of the rising spline when the central peak is removed.
            let first = f64::from_bits(1);
            assert_eq!(dist.condition(first..=0.5 + 1e-13)?.mode()?, Some(first));
        }
    }
    // Only the rising early wing contributes representable mass here.
    value["expiries"][0]["left_tail_alpha"] = json!(3.);
    value["expiries"][0]["left_tail_put"] = json!(1e-9);
    value["expiries"][1]["left_tail_alpha"] = json!(1.5);
    value["expiries"][1]["left_tail_put"] = json!(1e-320);
    let surface = restore(&value)?;
    let left = normalized_at(&surface, 1.5 * t)?.condition(..=1e-16)?;
    assert_eq!(left.mode()?, None);
    Ok(())
}

fn power_pair(weight: f64, alpha: f64, late_alpha: f64) -> unfold_core::Result<Surface> {
    let (mut value, _) = triangle_pair();
    value["spot"] = json!(100.);
    for (i, w, a) in [(0, weight, alpha), (1, 0.5, late_alpha)] {
        let row = &mut value["expiries"][i];
        linear(row, 100., 1.);
        row["maturity"] = json!(0.5 * (i + 1) as f64);
        // Match the power at b, taper its density to zero over h,
        // then put the remaining mass m in a triangle on [0.25, 3.5].
        let (b, h) = (0.01, 0.002);
        let put = w * b / a;
        let m = 1. - w - h * w * (a - 1.) / (2. * b);
        let c0 = 1. - b + put;
        let c1 = c0 - (1. - w) * h / 3.;
        let c2 = c1 - m * (0.25 - b) / 3.;
        let c3 = m * (3.5 - b - h) / 3.;
        let peak = b + 3. * (c2 - c3) / m;
        row["breakpoints"] = json!([b, b + h, 0.25, peak, 3.5]);
        row["controls"] = json!([c0, c1, c2, c3, 0., 0., 0.]);
        row["left_tail_alpha"] = json!(a);
        row["left_tail_put"] = json!(put);
    }
    restore(&value)
}

#[test]
fn tiny_blend_weights_preserve_divergent_power_limits() -> unfold_core::Result<()> {
    let surface = power_pair(0.28, 1.0001, 1.0001)?;
    let dist = normalized_at(&surface, f64::from_bits(0.5_f64.to_bits() + 1))?;
    // Dividing the late weight by the average density rounds it to zero.
    let high = 2e-309;
    assert_eq!(dist.condition(..=high)?.mode()?, None);
    assert_eq!(dist.condition(1e-320..=high)?.mode()?, Some(1e-320));
    Ok(())
}

#[test]
fn narrow_power_intervals_keep_the_increasing_endpoint() -> unfold_core::Result<()> {
    for (weight, alpha, time, low, high) in [
        (0.25, 2.05, 0.5 + 1e-15, 1e-295, 1e-294),
        (0.5, 2.01, 0.75, 1e-309, 3e-309),
    ] {
        let surface = power_pair(weight, alpha, 2.)?;
        let dist = normalized_at(&surface, time)?;
        // The early density increases strictly and the late one is flat.
        assert!(dist.density(low) < dist.density(high), "{time}");
        assert_eq!(dist.condition(low..=high)?.mode()?, Some(high));
        // The flat wing can hide the increase in rounded endpoint heights.
        let upper = 1e-200 * (1. + 2e-13);
        let narrow = normalized_at(&surface, 0.75)?.condition(1e-200..=upper)?;
        assert_eq!(narrow.mode()?, Some(upper));
    }
    Ok(())
}

#[test]
fn opposing_power_wings_keep_the_dominant_slope_on_short_intervals() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    let a = 0.1;
    let b = a * (1. + 1e-14);
    for (early, late, peak) in [
        ((2. + 1e-12, 1e-7), (1.5, 1e-300), b),
        ((3., 1e-300), (2. - 1e-12, 1e-7), a),
    ] {
        for (i, (alpha, put)) in [early, late].into_iter().enumerate() {
            value["expiries"][i]["left_tail_alpha"] = json!(alpha);
            value["expiries"][i]["left_tail_put"] = json!(put);
        }
        let surface = restore(&value)?;
        let d = normalized_at(&surface, 1.5 * t)?;
        assert_eq!(d.condition(a..=b)?.mode()?, Some(peak));
        let open = if peak == b {
            d.condition(a..b)?
        } else {
            d.condition((Excluded(a), Included(b)))?
        };
        assert_eq!(open.mode()?, None);
    }
    Ok(())
}

#[test]
fn tiny_opposing_slopes_retain_their_relative_size() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    // Over [2, 4] one density falls to zero and the other rises from zero.
    for row in value["expiries"].as_array_mut().unwrap() {
        row["breakpoints"] = json!([0.25, 0.5, 1., 1.5, 2., 4.]);
        row["controls"].as_array_mut().unwrap().push(json!(0.));
    }
    let rows = &mut value["expiries"];
    rows[0]["controls"][4] = json!(7.5e-300);
    rows[1]["controls"][7] = json!(4e-300);
    let base = restore(&value)?;
    let d = normalized_at(&base, 1.5 * t)?;
    let ratio = d.density(2.) / d.density(4.);
    // At x = 1/8 the powers' slopes balance at a premium ratio of
    // 16 (x / 0.25)^(3/2) times the ratio of the clock weights.
    let rows = &mut value["expiries"];
    rows[0]["left_tail_alpha"] = json!(3.);
    rows[0]["left_tail_put"] = json!(1e-290);
    rows[1]["left_tail_alpha"] = json!(1.5);
    let balance = 16. * 0.5_f64.powf(1.5) * ratio * 1e-290;
    for sign in [-1., 1.] {
        value["expiries"][1]["controls"][7] = json!(4e-300 * ratio * (1. + sign * 1e-14));
        value["expiries"][1]["left_tail_put"] = json!(balance * (1. - sign * 5e-14));
        let surface = restore(&value)?;
        let d = normalized_at(&surface, 1.5 * t)?;
        for (a, b) in [(2.1, 2.11), (0.125, 0.125 * (1. + 1e-14))] {
            let peak = if sign > 0. { b } else { a };
            assert_eq!(d.condition(a..=b)?.mode()?, Some(peak), "{sign} {a}");
        }
    }
    Ok(())
}

#[test]
fn a_flat_spline_preserves_an_underflowing_power_slope() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    let rows = &mut value["expiries"];
    rows[0]["left_tail_alpha"] = json!(401.);
    rows[0]["left_tail_put"] = json!(1e-250);
    // Equal second differences give a constant positive density up to 1/2.
    let u = 2_f64.powi(-32);
    rows[1]["breakpoints"][0] = json!(0.125);
    rows[1]["controls"] = json!([0.875 + 9. * u, 0.75, 11. / 24., 77. * u, 0., 0., 0.]);
    let surface = restore(&value)?;
    let d = normalized_at(&surface, 1.5 * t)?;
    assert_eq!(d.condition(0.13..=0.14)?.mode()?, Some(0.14));
    assert_eq!(d.condition(0.13..0.14)?.mode()?, None);

    for row in value["expiries"].as_array_mut().unwrap() {
        row["left_tail_alpha"] = json!(1. + f64::EPSILON);
    }
    value["expiries"][0]["left_tail_put"] = json!(f64::from_bits(1));
    let surface = restore(&value)?;
    let d = normalized_at(&surface, 1.5 * t)?;
    assert_eq!(d.condition(0.13..=0.14)?.mode()?, Some(0.13));
    assert_eq!(d.condition((Excluded(0.13), Included(0.14)))?.mode()?, None);
    Ok(())
}

#[test]
fn a_log_spline_vertex_survives_a_tiny_lower_bound() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    for row in value["expiries"].as_array_mut().unwrap() {
        row["breakpoints"][0] = json!(1e-170);
        row["controls"] = json!([1. + 1e-8, 5. / 6., 0.5, 0., 0., 0., 0.]);
    }
    let surface = restore(&value)?;
    let d = normalized_at(&surface, 1.5 * t)?;
    // The line falls to zero at 1/2, so x times the density peaks at 1/4.
    for start in [1e-170, 0.1] {
        let mode = d.condition(start..=0.4)?.log_returns().mode()?.unwrap();
        assert_abs_diff_eq!(mode.exp(), 0.25, epsilon = 1e-8);
    }
    Ok(())
}

#[test]
fn a_steep_power_wing_keeps_the_log_peak_of_a_falling_line() -> unfold_core::Result<()> {
    let (mut value, _) = triangle_pair();
    let rows = &mut value["expiries"];
    rows[0]["maturity"] = json!(0.5);
    rows[0]["breakpoints"] = json!([0.45, 0.6, 1., 1.4, 1.75]);
    rows[0]["controls"] = json!([0.55, 0.5, 0.95 / 3., 0., 0., 0., 0.]);
    rows[1]["maturity"] = json!(1.);
    rows[1]["breakpoints"][0] = json!(1e-170);
    rows[1]["controls"] = json!([1. + 1e-8, 5. / 6., 0.5, 0., 0., 0., 0.]);
    // The slope turns back up near the join, after the line's log peak.
    // At the larger exponent the inflection rounds onto the join itself.
    for (alpha, put) in [(51., 8.5e-13), (1e18, 4.5e-59)] {
        value["expiries"][0]["left_tail_alpha"] = json!(alpha);
        value["expiries"][0]["left_tail_put"] = json!(put);
        let surface = restore(&value)?;
        let d = normalized_at(&surface, 0.75)?;
        for span in [
            d.condition(1e-170..=0.449)?,
            d.condition(..=0.45)?,
            d.condition(..0.45)?,
        ] {
            let log = span.log_returns();
            let mode = log.mode()?.unwrap();
            assert_abs_diff_eq!(mode.exp(), 0.25, epsilon = 1e-8);
            assert!(log.density(mode) > log.density(0.449_f64.ln()), "{mode}");
        }
    }

    // exp(ln(B)) overshoots this smaller join by two representable steps.
    // Set the initial call slope to -(1 + 1e-13) so the density falls to
    // zero over a short first span and its log peak is halfway across.
    let b = 1e-6;
    let rows = &mut value["expiries"];
    rows[0]["breakpoints"][0] = json!(b);
    let c1 = 1. - b - (0.6 - b) / 3.;
    rows[0]["controls"] = json!([1. - b, c1, (1.4 - b) / 3., 0., 0., 0., 0.]);
    rows[0]["left_tail_alpha"] = json!(1e18);
    rows[0]["left_tail_put"] = json!(b * 1e-58);
    let c = 1. - b / 2.;
    let width = 3. * (1. - c) / (1. + 1e-13);
    rows[1]["breakpoints"] = json!([1e-170, width, 0.5, 1., 1.5, 2.]);
    rows[1]["controls"] = json!([1., c, c - 1. / 6., c - 0.5, 0., 0., 0., 0.]);
    let surface = restore(&value)?;
    let log = normalized_at(&surface, 0.75)?.condition(..b)?.log_returns();
    assert_abs_diff_eq!(log.mode()?.unwrap().exp(), width / 2., epsilon = 1e-13);
    Ok(())
}

#[test]
fn an_underflowing_price_is_not_a_mode() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    value["spot"] = json!(1e-250);
    let rows = &mut value["expiries"];
    linear(&mut rows[0], 1e-250, 1.);
    linear(&mut rows[1], 1e-150, 1.);
    rows[1]["breakpoints"][0] = json!(1e-140);
    rows[1]["controls"] = json!([1. + 1e-8, 5. / 6., 0.5, 0., 0., 0., 0.]);
    let surface = restore(&value)?;
    let d = surface.interpolate_expiry(1.5 * t)?.distribution();
    let left = d.condition(..1e-201)?;
    assert_eq!(left.normalized().mode()?, Some(1e-140));
    assert_eq!(left.mode()?, None);
    Ok(())
}

#[test]
fn a_power_wing_and_a_falling_spline_can_peak_between_joins() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    // Move the joins along the intrinsic line. Lift only the late first
    // control to add a density that falls linearly to zero at 1/2.
    let rows = &mut value["expiries"];
    rows[0]["breakpoints"][0] = json!(0.375);
    rows[0]["controls"] = json!([0.625, 7. / 12., 0.375, 0., 0., 0., 0.]);
    rows[0]["left_tail_alpha"] = json!(2.5);
    rows[1]["breakpoints"][0] = json!(0.125);
    rows[1]["controls"] = json!([0.875 + 4.5e-9, 0.75, 11. / 24., 0., 0., 0., 0.]);
    for (put, log) in [(1e-8, false), (1e-9, true)] {
        value["expiries"][0]["left_tail_put"] = json!(put);
        let surface = restore(&value)?;
        let span = normalized_at(&surface, 1.5 * t)?.condition(0.15..=0.35)?;
        let view = if log { span.log_returns() } else { span };
        let mode = view.mode()?.unwrap();
        let x = if log { mode.exp() } else { mode };
        assert!(0.15 < x && x < 0.35, "{log} {x}");
        for i in 150..=350 {
            let u = f64::from(i) / 1000.;
            let y = if log { u.ln() } else { u };
            assert!(view.density(mode) >= view.density(y), "{log} {x} {u}");
        }
    }
    Ok(())
}

// Late premium that cancels the early wing's log-density slope at x
// for triangle_pair's joins and an early premium of 1e-9.
fn balanced_premium(early: f64, k: f64, h: f64, x: f64) -> f64 {
    1e-9 * early / (1. - early) * (k / h).powi(2) * (k * x - 1.) / (1. - h * x)
        * (h * (x - 2.) - k * (x - 1.75)).exp()
}

#[test]
fn a_rounded_valley_cannot_win_an_endpoint_tie() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    value["expiries"][0]["controls"][6] = json!(1e-9);
    let base = restore(&value)?;
    let early = normalized_at(&base, 1.5 * t)?.density(1.8) / normalized_at(&base, t)?.density(1.8);
    value["expiries"][1]["controls"][6] = json!(1e-9);
    let surface = restore(&value)?;
    let d = normalized_at(&surface, 1.5 * t)?;
    // At distance u from the join, balance -4³ exp(-4u) against 6/(1/2)³.
    let valley = 1.75 + (64. * early / (48. * (1. - early))).ln() / 4.;
    let (a, b) = (valley - 5e-10, valley + 1e-9);
    assert_eq!(d.condition((Excluded(a), Excluded(b)))?.mode()?, None);
    assert_eq!(d.condition((Excluded(a), Included(b)))?.mode()?, Some(b));

    // Balance the log slopes again between two widely separated peaks.
    let (k, h, x) = (4_f64, 0.04, 4.5);
    let premium = balanced_premium(early, k, h, x);
    value["expiries"][1]["right_tail_lambda"] = json!(h);
    value["expiries"][1]["controls"][6] = json!(premium);
    let surface = restore(&value)?;
    let d = normalized_at(&surface, 1.5 * t)?;
    let open = d.condition((Excluded(x - 1e-9), Excluded(x + 1e-9)))?;
    assert_eq!(open.log_returns().mode()?, None);
    Ok(())
}

#[test]
fn an_exponential_and_a_rising_spline_peak_between_joins() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    for row in value["expiries"].as_array_mut().unwrap() {
        row["right_tail_lambda"] = json!(0.56);
    }
    value["expiries"][0]["controls"][6] = json!(1e-9);
    value["expiries"][1]["controls"][6] = json!(1e-13);
    let surface = restore(&value)?;
    let span = normalized_at(&surface, 1.5 * t)?
        .condition(1.76..=1.99)?
        .log_returns();
    let mode = span.mode()?.unwrap();
    // The rising line moves the peak past the exponential's own maximum.
    assert!(1. / 0.56 < mode.exp() && mode.exp() < 1.99, "{mode}");
    for i in 176..=199 {
        let x = (f64::from(i) / 100.).ln();
        assert!(span.density(mode) >= span.density(x), "{mode} {x}");
    }
    Ok(())
}

#[test]
fn blended_mode_follows_both_exponential_wings() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    let rows = &mut value["expiries"];
    rows[0]["right_tail_lambda"] = json!(0.4);
    rows[0]["controls"][6] = json!(1e-9);
    rows[1]["right_tail_lambda"] = json!(0.04);
    rows[1]["controls"][6] = json!(2e-8);
    let surface = restore(&value)?;
    let dist = normalized_at(&surface, 1.5 * t)?;
    // The full view crosses the mixed spline/tail interval. In log units
    // each wing contributes a peak, and conditioning can exclude the first.
    assert_eq!(dist.mode()?, Some(1.));
    for start in [2.1, 15.] {
        let tail = dist.condition(start..)?.log_returns();
        let mode = tail.mode()?.unwrap();
        // Reconditioning through the peak can put the root in the last ULP.
        let closed = dist.condition(start..=mode.exp())?.log_returns();
        assert_abs_diff_eq!(closed.mode()?.unwrap(), mode, epsilon = 1e-12);
        let peak = (0..=4096)
            .map(|i| tail.density((start + i as f64 / 100.).ln()))
            .fold(0., f64::max);
        assert!(tail.density(mode) >= peak, "{start} {mode} {peak}");
    }

    // Only the later wing remains. Its single peak at 1/rate can be excluded.
    value["expiries"][0]["controls"][6] = json!(0.);
    let surface = restore(&value)?;
    let tail = normalized_at(&surface, 1.5 * t)?.condition(3.0..)?;
    let open = tail.condition((Excluded(25.), Unbounded))?;
    assert_eq!(tail.log_returns().mode()?, Some(25_f64.ln()));
    assert_eq!(open.log_returns().mode()?, None);
    Ok(())
}

fn exponential_pair(fast: f64, slow: f64) -> unfold_core::Result<(Surface, f64)> {
    let (mut value, t) = triangle_pair();
    let rows = &mut value["expiries"];
    rows[0]["right_tail_lambda"] = json!(fast);
    rows[0]["controls"][6] = json!(1e-9);
    rows[1]["right_tail_lambda"] = json!(slow);
    for i in 4..=6 {
        rows[1]["controls"][i] = json!(1e-9);
    }
    Ok((restore(&value)?, t))
}

#[test]
fn blended_log_mode_reaches_the_distant_slow_wing_peak() -> unfold_core::Result<()> {
    let (surface, t) = exponential_pair(0.4, 1e-18)?;
    let dist = normalized_at(&surface, 1.5 * t)?;
    let unbounded = dist.condition(150.0..)?.log_returns().mode()?;
    let bounded = dist.condition(150.0..=2e18)?.log_returns().mode()?;
    assert_eq!([unbounded, bounded], [Some(1e18_f64.ln()); 2]);
    Ok(())
}

#[test]
fn blended_log_mode_finds_the_closed_peak_beyond_a_valley() -> unfold_core::Result<()> {
    let (surface, t) = exponential_pair(40.0, 0.04)?;
    let dist = normalized_at(&surface, 1.5 * t)?;
    let tail = dist.condition(2.1..=25.0)?.log_returns();
    assert_eq!(tail.mode()?, Some(25.0_f64.ln()));
    Ok(())
}

#[test]
fn blended_log_mode_keeps_the_closed_peak_before_a_valley() -> unfold_core::Result<()> {
    // The slow wing's slope underflows at the fast peak but is positive
    // at the far endpoint, where the fast wing has vanished.
    let (surface, t) = exponential_pair(0.4, 1e-180)?;
    let dist = normalized_at(&surface, 1.5 * t)?;
    let tail = dist.condition(2.5..=1e179)?.log_returns();
    assert_eq!(tail.mode()?, Some(2.5_f64.ln()));
    Ok(())
}

#[test]
fn a_peak_between_adjacent_ratios_keeps_the_attained_side() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    let a = 1.75_f64;
    let b = f64::from_bits(a.to_bits() + 1);
    // The slow wing moves the peak just past the fast wing's join.
    for (i, rate, premium) in [(0, 1. / a, 1e-9), (1, 0.1, 2.5e-24)] {
        let row = &mut value["expiries"][i];
        row["right_tail_lambda"] = json!(rate);
        for j in 4..=6 {
            row["controls"][j] = json!(premium);
        }
    }
    let surface = restore(&value)?;
    let d = normalized_at(&surface, 1.5 * t)?;
    assert!(d.density(a) < d.density(b), "{a} {b}");
    for span in [d.condition(a..=2.)?, d.condition(a..)?, d.condition(a..=b)?] {
        assert_eq!(span.log_returns().mode()?, Some(b.ln()));
    }
    assert_eq!(d.condition(a..b)?.log_returns().mode()?, None);

    // Move both joins below the bracket so either endpoint can be attained.
    for row in value["expiries"].as_array_mut().unwrap() {
        row["breakpoints"][4] = json!(1.625);
    }
    let surface = restore(&value)?;
    let d = normalized_at(&surface, 1.5 * t)?;
    for (low, high, mode) in [
        (Included(a), Included(b), Some(a.ln())),
        (Included(a), Excluded(b), Some(a.ln())),
        (Excluded(a), Included(b), Some(b.ln())),
        (Excluded(a), Excluded(b), None),
    ] {
        assert_eq!(d.condition((low, high))?.log_returns().mode()?, mode);
    }
    Ok(())
}

#[test]
fn identical_triangles_keep_an_excluded_log_vertex_excluded() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    for end in [1.715, 1.83] {
        // Keep the mean at one. On the falling span x times the density
        // peaks exactly halfway from zero to the end of the triangle.
        let m = 2.5 - end;
        let peak = end / 2.;
        for row in value["expiries"].as_array_mut().unwrap() {
            row["breakpoints"] = json!([0.25, 0.5, m, end, 2.]);
            row["controls"][2] = json!((end - 0.25) / 3.);
        }
        let surface = restore(&value)?;
        for time in [t, 1.5 * t] {
            let d = normalized_at(&surface, time)?;
            let span = if end == 1.715 {
                d.condition((Excluded(peak), Included(end)))?
            } else {
                d.condition(m..peak)?
            };
            assert_eq!(span.log_returns().mode()?, None, "{end} {time}");
        }
    }
    Ok(())
}

#[test]
fn a_rounded_spline_vertex_stays_near_the_excluded_endpoint() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    // On [a, 2a] the early density falls linearly to zero, so its log
    // peak is at a. A tiny rising line shifts it inside by less than half a ULP.
    let a = 2_f64;
    for row in value["expiries"].as_array_mut().unwrap() {
        row["breakpoints"] = json!([0.25, 0.5, 1., 1.5, a, 2. * a]);
        row["controls"].as_array_mut().unwrap().push(json!(0.));
    }
    let scale = 2_f64.powi(-33);
    value["expiries"][0]["controls"][4] = json!(7.5 * scale);
    value["expiries"][1]["controls"][7] = json!(scale * f64::EPSILON);
    let surface = restore(&value)?;
    let span = normalized_at(&surface, 1.5 * t)?.condition((Excluded(a), Included(2. * a)))?;
    let next = f64::from_bits(a.to_bits() + 1);
    assert_eq!(span.log_returns().mode()?, Some(next.ln()));
    Ok(())
}

#[test]
fn balanced_exponentials_keep_the_peak_where_two_modes_coalesce() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    // At this rate ratio the two turning points of the slope ratio coincide.
    // Balance the opposite slopes there, then straddle that premium by a few ULPs.
    let k = 0.25;
    let h = k * (3. - 2. * 2_f64.sqrt());
    let x = (1. / k + 1. / h) / 2.;
    let rows = &mut value["expiries"];
    rows[0]["right_tail_lambda"] = json!(k);
    rows[0]["controls"][6] = json!(1e-9);
    rows[1]["right_tail_lambda"] = json!(h);
    // Measure the clock weight with only the early wing active.
    let base = restore(&value)?;
    let early = normalized_at(&base, 1.5 * t)?.density(x) / normalized_at(&base, t)?.density(x);
    let premium = balanced_premium(early, k, h, x);
    for bits in premium.to_bits() - 12..=premium.to_bits() + 12 {
        value["expiries"][1]["controls"][6] = json!(f64::from_bits(bits));
        let surface = restore(&value)?;
        let tail = normalized_at(&surface, 1.5 * t)?
            .condition(2.1..)?
            .log_returns();
        assert_abs_diff_eq!(tail.mode()?.unwrap().exp(), x, epsilon = 0.01);
    }
    Ok(())
}

#[test]
fn fitted_modes_require_the_displayed_join_to_reach_the_spline() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    // Keep the forward unchanged through carry interpolation.
    let forward = 1.5;
    value["spot"] = json!(forward);
    // Both outer spans peak against an empty tail. Converting through
    // price rounds outward on both sides, through log only on the left.
    let left = 0.35_f64;
    let right = 1.75 + 2. * f64::EPSILON;
    for row in value["expiries"].as_array_mut().unwrap() {
        linear(row, forward, 1.);
        row["breakpoints"] = json!([left, 0.5, 1., 1.5, right]);
        row["controls"] = json!([
            1. - left + 1e-9,
            1. - (2. * left + 0.5) / 3.,
            1. - (left + 1.5) / 3.,
            2e-9,
            1e-9,
            0.,
            0.
        ]);
    }
    let surface = restore(&value)?;
    for time in [t, 1.5 * t] {
        let d = surface.interpolate_expiry(time)?.distribution();
        let low = d.condition(..0.4 * forward)?;
        let high = d.condition(1.6 * forward..)?;
        assert_eq!(low.normalized().mode()?, Some(left));
        assert_eq!(high.normalized().mode()?, Some(right));
        assert_eq!(low.density(left * forward), 0.);
        assert_eq!(high.density(right * forward), 0.);
        assert_eq!(high.log_returns().mode()?, Some(right.ln()));
        assert_eq!(low.log_returns().mode()?, None);
        assert_eq!(low.mode()?, None);
        assert_eq!(high.mode()?, None);
    }

    // Match the power wing to the spline at the left peak. Rounding
    // one step into the wing now preserves the displayed maximum.
    let height = normalized_at(&surface, t)?.density(left);
    for row in value["expiries"].as_array_mut().unwrap() {
        row["left_tail_alpha"] = json!(3.);
        row["left_tail_put"] = json!(height * left * left / 6.);
    }
    let surface = restore(&value)?;
    for time in [t, 1.5 * t] {
        let d = surface.interpolate_expiry(time)?.distribution();
        let low = d.condition(..0.4 * forward)?;
        assert_eq!(
            [low.mode()?, low.log_returns().mode()?],
            [Some(left * forward), Some(left.ln())]
        );
    }
    Ok(())
}

#[test]
fn a_contracted_interior_knot_can_round_onto_an_empty_tail() -> unfold_core::Result<()> {
    let mut value = triangle();
    let row = &mut value["expiries"][0];
    let t = row["maturity"].as_f64().unwrap();
    // Split the triangle into equal peaks at 0.5 and 1.5. Contraction
    // favors the right peak, which rounds to the first ratio above one.
    row["controls"][3] = json!(5. / 24.);
    let surface = restore(&value)?;
    let at = |s: f64| normalized_at(&surface, t * s.powi(2));
    let ratio = 1. + f64::EPSILON;
    let inside = at(2. * f64::EPSILON)?;
    assert!(inside.density(ratio) > 0., "{inside:?}");
    assert_eq!(inside.mode()?, Some(ratio));
    let outside = at(2.62e-16)?;
    assert_eq!(outside.density(ratio), 0.);
    assert_eq!(outside.mode()?, None);
    Ok(())
}

#[test]
fn a_log_interior_knot_can_round_onto_an_empty_tail() -> unfold_core::Result<()> {
    let mut value = triangle();
    let peak = 100_f64;
    let mut at = |last: f64| -> unfold_core::Result<_> {
        let row = &mut value["expiries"][0];
        row["breakpoints"] = json!([0.25, 0.5, 1., 1.5, peak, last]);
        // Equal call slopes give zero density at 1.5. The density rises
        // to 100 and falls to zero at the last knot.
        let scale = 2_f64.powi(-32);
        let c4 = (last - 1.) * scale;
        let c3 = c4 + (peak - 0.5) * scale;
        row["controls"] = json!([0.75, 2. / 3., 5. / 12., c3, c4, 0., 0., 0.]);
        let surface = restore(&value)?;
        let d = surface.expiry(0).unwrap().distribution().normalized();
        let log = d.condition(2.0..)?.log_returns();
        Ok((log.mode()?, log.density(peak.ln())))
    };
    // The log round trip moves 100 three ULPs to the right.
    let (mode, density) = at(f64::from_bits(peak.to_bits() + 4))?;
    assert!(density > 0., "{density}");
    assert_eq!(mode, Some(peak.ln()));
    assert_eq!(at(f64::from_bits(peak.to_bits() + 2))?, (None, 0.));
    Ok(())
}

#[test]
fn interior_log_vertex_must_stay_inside_the_final_span() -> unfold_core::Result<()> {
    let mut value = triangle();
    let last = f64::from_bits(100.0_f64.to_bits() + 2);
    let width = last - 1.5;
    let mut at = |vertex: f64| -> unfold_core::Result<_> {
        // For a line proportional to 2 * vertex - x, the log density
        // peaks at vertex. Integrate twice from zero call and slope at last.
        let r = (2. * vertex - last) / (2. * vertex - 1.5);
        let c4 = (last - 1.) * width * r / 6.;
        let c3 = c4 + (last - 0.5) * (last - 1. + width * r) / 6.;
        let scale = 2_f64.powi(-32);
        let row = &mut value["expiries"][0];
        row["breakpoints"][4] = json!(last);
        row["controls"][3] = json!(scale * c3);
        row["controls"][4] = json!(scale * c4);
        let surface = restore(&value)?;
        let d = surface.expiry(0).unwrap().distribution().normalized();
        let log = d.condition(2.0..)?.log_returns();
        Ok((log.mode()?, log.density(vertex.ln())))
    };
    // The log of 100 maps back beyond the last knot, two ULPs above 100.
    assert_eq!(at(100.)?, (None, 0.));
    let (mode, density) = at(99.)?;
    assert_abs_diff_eq!(mode.unwrap(), 99_f64.ln(), epsilon = 1e-14);
    assert!(density > 0., "{density}");
    Ok(())
}

#[test]
fn interior_contracted_vertex_must_stay_inside_the_first_span() -> unfold_core::Result<()> {
    let mut value = triangle();
    let row = &mut value["expiries"][0];
    let t = row["maturity"].as_f64().unwrap();
    // Set the first two slope increments in a 1:0.3 ratio. With knot
    // widths 0.25 and 0.75 the density falls to a tenth of its initial
    // value. Shortening the second width puts the vertex one ULP past 0.25.
    let c0 = 0.75 + 1e-8;
    let c1 = 2. / 3.;
    let c2 = c1 - 0.25 + f64::EPSILON;
    let slope = -1. + 0.3 * (12. * (c0 - c1) - 1.);
    let c3 = c2 + slope * 1.25 / 3.;
    row["breakpoints"][2] = json!(1. - 3. * f64::EPSILON);
    row["controls"] = json!([c0, c1, c2, c3, 0., 0., 0.]);
    let surface = restore(&value)?;
    let first = |s: f64| normalized_at(&surface, t * s.powi(2))?.condition(..0.9);
    assert_eq!(first(0.1)?.mode()?, None);
    let inside = first(0.099)?;
    let mode = inside.mode()?.unwrap();
    assert!(inside.density(mode) > 0., "{mode}");
    Ok(())
}

#[test]
fn a_continuous_right_peak_survives_rounding_into_the_wing() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    // Both price and log round one step beyond this join.
    let forward = 1.2;
    value["spot"] = json!(forward);
    let join = f64::from_bits(3.5_f64.to_bits() + 5);
    // The final span rises from zero to the exponential density 8² p.
    let p = 2_f64.powi(-42);
    let width = join - 1.5;
    let slope = 8. * p + width * 32. * p;
    let c5 = p + width * 8. * p / 3.;
    let c4 = c5 + (join - 1.) * slope / 3.;
    let c3 = c4 + (join - 0.5) * slope / 3.;
    for row in value["expiries"].as_array_mut().unwrap() {
        linear(row, forward, 1.);
        row["breakpoints"][4] = json!(join);
        row["right_tail_lambda"] = json!(8.);
        row["controls"] = json!([0.75, 2. / 3., 5. / 12., c3, c4, c5, p]);
    }
    let surface = restore(&value)?;
    for time in [t, 1.5 * t] {
        let d = surface.interpolate_expiry(time)?.distribution();
        let tail = d.condition(1.6 * forward..)?;
        assert_eq!(
            [tail.mode()?, tail.log_returns().mode()?],
            [Some(join * forward), Some(join.ln())]
        );
    }
    Ok(())
}

#[test]
fn an_open_left_plateau_precedes_a_tied_isolated_peak() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    let forward = 0.7;
    value["spot"] = json!(forward);
    // Knot densities [1, 1, 0, 0, 1, 0]. The power wing is just below
    // the plateau, so rounding the first knot outward opens its left end.
    let left = 3. / 8.;
    for row in value["expiries"].as_array_mut().unwrap() {
        linear(row, forward, 1.);
        row["breakpoints"] = json!([left, 3. / 4., 9. / 8., 33. / 16., 37. / 16., 41. / 16.]);
        row["controls"] = json!([
            83. / 128.,
            35. / 64.,
            25. / 64.,
            1. / 4.,
            23. / 192.,
            0.,
            0.,
            0.
        ]);
        row["left_tail_alpha"] = json!(3.);
        row["left_tail_put"] = json!(3. / 128. - 1e-9);
    }
    let surface = restore(&value)?;
    for time in [t, 1.5 * t] {
        let d = surface.interpolate_expiry(time)?.distribution();
        assert_eq!(d.normalized().mode()?, Some(left));
        assert_eq!(d.condition(forward..)?.mode()?, Some(37. / 16. * forward));
        let open = d.condition((Excluded(left * forward), Unbounded))?;
        assert_eq!([d.mode()?, open.mode()?], [None, None]);
    }
    Ok(())
}

#[test]
fn a_blended_log_peak_can_round_across_both_joins() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    let peak = 1000_f64;
    let join = f64::from_bits(peak.to_bits() - 1);
    // The exponential's log peak is one step past the empty spline.
    // Converting it to log and back lands on the spline instead.
    for row in value["expiries"].as_array_mut().unwrap() {
        row["breakpoints"][4] = json!(join);
        row["right_tail_lambda"] = json!(peak.recip());
        for i in 3..=6 {
            row["controls"][i] = json!(1e-9);
        }
    }
    let surface = restore(&value)?;
    let log = normalized_at(&surface, 1.5 * t)?
        .condition(999.0..=1001.0)?
        .log_returns();
    let next = f64::from_bits(peak.ln().to_bits() + 1);
    assert_eq!(log.density(peak.ln()), 0.);
    assert!(log.density(next) > 0., "{log:?}");
    assert_eq!(log.mode()?, None);

    // Extend just the later spline to the peak. Its rising density
    // adds to the early exponential at the later join.
    let late = &mut value["expiries"][1];
    late["breakpoints"][4] = json!(peak);
    for (i, p) in (3..=6).zip([2e-9, 1e-9, 0., 0.]) {
        late["controls"][i] = json!(p);
    }
    let surface = restore(&value)?;
    let d = normalized_at(&surface, 1.5 * t)?.condition(999.0..=1001.0)?;
    let log = d.log_returns();
    assert!(log.density(peak.ln()) < d.density(peak) * peak, "{log:?}");
    assert_eq!(d.mode()?, Some(peak));
    assert_eq!(log.mode()?, None);
    Ok(())
}

#[test]
fn rounded_heights_preserve_monotone_spline_and_wing_modes() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    for row in value["expiries"].as_array_mut().unwrap() {
        row["controls"][0] = json!(0.75 + 1e-9);
        row["controls"][3] = json!(2.5e-8);
        row["right_tail_lambda"] = json!(1e-16);
    }
    value["expiries"][0]["controls"][6] = json!(1e-9);
    let surface = restore(&value)?;
    // Adjacent heights tie after scaling at the first pair of strikes
    // and already during clipping at the second.
    for time in [t, 1.5 * t] {
        let dist = normalized_at(&surface, time)?;
        for a in [0.253_f64, 0.49] {
            let b = f64::from_bits(a.to_bits() + 1);
            assert_eq!(dist.condition(a..=b)?.mode()?, Some(b));
            assert_eq!(dist.condition(a..b)?.mode()?, None);
        }
    }
    // A strictly falling exponential plus the later zero-density line.
    let dist = normalized_at(&surface, 1.5 * t)?;
    let open = dist.condition((Excluded(1.8), Included(1.9)))?;
    assert_eq!(open.mode()?, None);

    // A gently falling line still falls after a small contraction, even
    // when its clipped heights would round to the same value.
    value["expiries"][0]["controls"][0] = json!(0.75 + 2e-9);
    value["expiries"][0]["controls"][3] = json!(2.99e-8);
    let surface = restore(&value)?;
    let short = normalized_at(&surface, t * 0.999_f64.powi(2))?;
    assert_eq!(short.condition(0.35..=0.35 + 1e-15)?.mode()?, Some(0.35));
    Ok(())
}

#[test]
fn a_continuous_exponential_join_keeps_its_log_mode() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    let join = 3.5;
    let p = 1e-13;
    for row in value["expiries"].as_array_mut().unwrap() {
        row["breakpoints"][4] = json!(join);
        row["right_tail_lambda"] = json!(9.);
        // Three times the control differences divided by knot widths 3, 2.5, 2
        // gives slopes (-90, -90, -9) * p. Density rises from zero to 9² * p,
        // exactly matching the decreasing exponential at the join.
        for (i, factor) in (3..=6).zip([172., 82., 7., 1.]) {
            row["controls"][i] = json!(factor * p);
        }
    }
    let surface = restore(&value)?;
    // Check unequal weights as well. Rounding at the midpoint can hide
    // a difference between the spline height and the exponential limit.
    for time in [t, 1.25 * t, 1.5 * t, 1.75 * t] {
        let tail = normalized_at(&surface, time)?.condition(join..)?;
        assert_eq!(tail.mode()?, Some(join));
        assert_eq!(tail.log_returns().mode()?, Some(join.ln()));
    }
    Ok(())
}

#[test]
fn log_peak_just_past_a_join_beats_the_tail_limit() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    let peak = f64::from_bits(2_f64.to_bits() + 6);
    // The empty earlier wing has a nominal peak inside the interval.
    value["expiries"][0]["right_tail_lambda"] = json!(1. / f64::from_bits(peak.to_bits() - 2));
    let late = &mut value["expiries"][1];
    late["right_tail_lambda"] = json!(1. / peak);
    for i in 4..=6 {
        late["controls"][i] = json!(1e-9);
    }
    let surface = restore(&value)?;
    for time in [1.5 * t, 2. * t] {
        let dist = normalized_at(&surface, time)?;
        let closed = dist.condition(2.0..=peak)?.log_returns();
        assert_eq!(closed.mode()?, Some(peak.ln()));
        assert_eq!(dist.condition(2.0..peak)?.log_returns().mode()?, None);
    }
    Ok(())
}

#[test]
fn contracted_joins_keep_the_density_on_the_owned_side() -> unfold_core::Result<()> {
    let mut value = triangle();
    let row = &mut value["expiries"][0];
    let t = row["maturity"].as_f64().unwrap();
    row["right_tail_lambda"] = json!(16.);
    for i in 4..=6 {
        row["controls"][i] = json!(1e-9);
    }
    for (fraction, mut lo, mut hi) in [(0.25, 1.28_f64, 1.4_f64), (0.05, 0.7, 0.8)] {
        if fraction == 0.05 {
            value["expiries"][0]["controls"][0] = json!(0.75 + 5e-7);
        }
        let surface = restore(&value)?;
        let d = normalized_at(&surface, fraction * t)?;
        // Isolate the jump from zero to the decreasing branch in displayed units.
        let end = hi;
        while hi.to_bits() - lo.to_bits() > 1 {
            let mid = f64::from_bits((lo.to_bits() + hi.to_bits()) / 2);
            if d.density(mid) == 0. {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        assert_eq!(d.density(lo), 0.);
        assert!(d.density(hi) > d.density(end), "{fraction} {hi}");
        assert_eq!(d.condition(lo..=end)?.mode()?, None, "{fraction}");
        assert_eq!(d.condition(hi..=end)?.mode()?, Some(hi));
    }
    Ok(())
}

#[test]
fn a_contracted_right_join_can_round_onto_an_empty_tail() -> unfold_core::Result<()> {
    let mut value = triangle();
    value["spot"] = json!(3.);
    let row = &mut value["expiries"][0];
    linear(row, 3., 1.);
    row["maturity"] = json!(0.5);
    row["controls"][3] = json!(2e-9);
    row["controls"][4] = json!(1e-9);
    let surface = restore(&value)?;
    let fraction = 0.01098_f64;
    let expiry = surface.interpolate_expiry(0.5 * fraction)?;
    let low = 1.55_f64.powf(fraction.sqrt());
    let price = expiry.distribution().condition(low * expiry.forward()..)?;
    let ratio = expiry.distribution().normalized().condition(low..)?;
    // Inside the rising span the closed upper endpoint still wins.
    let high = 1.68_f64.powf(fraction.sqrt());
    assert_eq!(ratio.condition(..=high)?.mode()?, Some(high));
    for view in [ratio, price, ratio.log_returns()] {
        assert_eq!(view.mode()?, None, "{view:?}");
    }
    Ok(())
}

#[test]
fn a_contracted_wing_owns_the_join_before_an_empty_span() -> unfold_core::Result<()> {
    let mut value = triangle();
    let row = &mut value["expiries"][0];
    let t = row["maturity"].as_f64().unwrap();
    row["breakpoints"] = json!([0.25, 0.625, 1., 1.375, 1.75]);
    row["controls"] = json!([0.75, 0.625, 0.375, 0., 0., 0., 0.]);
    row["left_tail_alpha"] = json!(101.);
    row["left_tail_put"] = json!(1e-11);
    let surface = restore(&value)?;
    // Rounding the join upward places it on the empty spline instead.
    let rounded = normalized_at(&surface, t * 0.2501)?.condition(..0.7)?;
    assert_eq!(rounded.mode()?, None);
    assert_eq!(rounded.log_returns().mode()?, None);
    // Inside the rising wing, only a closed upper bound attains the peak.
    let log = rounded.log_returns();
    let high = 0.49_f64.ln();
    assert_eq!(log.condition(..=high)?.mode()?, Some(high));
    assert_eq!(log.condition(..high)?.mode()?, None);

    for fraction in [0.25_f64, 0.6] {
        let d = normalized_at(&surface, t * fraction)?;
        // Find the last positive density before the empty span. At 0.6
        // this ratio and its predecessor have the same rounded logarithm.
        let (mut join, mut empty) = (0.3_f64, 0.6_f64);
        while empty.to_bits() - join.to_bits() > 1 {
            let mid = f64::from_bits((join.to_bits() + empty.to_bits()) / 2);
            if d.density(mid) > 0. {
                join = mid;
            } else {
                empty = mid;
            }
        }
        assert_eq!(d.condition(..0.6)?.mode()?, Some(join));
        let prev = f64::from_bits(join.to_bits() - 1);
        let end = join * (0.625_f64 / 0.25 + 1e-9).powf(fraction.sqrt());
        assert!(
            d.density(join) > d.density(end) && d.density(end) > 0.,
            "{join} {end}"
        );
        assert_eq!(d.condition(join..=end)?.mode()?, Some(join));
        assert_eq!(
            d.condition((Excluded(join), Included(end)))?.mode()?,
            Some(end)
        );
        assert_eq!(
            d.condition((Excluded(prev), Included(end)))?.mode()?,
            Some(join)
        );
    }

    // Converting the join to price and back can change which side owns it.
    value["spot"] = json!(3.);
    linear(&mut value["expiries"][0], 3., 1.);
    value["expiries"][0]["maturity"] = json!(0.5);
    let surface = restore(&value)?;
    let wing = |fraction| {
        surface
            .interpolate_expiry(0.5 * fraction)?
            .distribution()
            .condition(..0.7 * 3.)
    };
    let d = wing(0.366)?;
    assert!(d.normalized().mode()?.is_some(), "{d:?}");
    assert_eq!(d.mode()?, None);
    // Two steps above sqrt(0.074), the price rounds back onto the wing.
    let scale = f64::from_bits(0.074_f64.sqrt().to_bits() + 2);
    let d = wing(scale * scale)?;
    assert_eq!(d.normalized().mode()?, None);
    let price = d.mode()?.unwrap();
    assert!(d.density(price) > 0., "{price}");
    assert_eq!(d.density(f64::from_bits(price.to_bits() + 1)), 0.);
    Ok(())
}

#[test]
fn a_rounded_power_join_cannot_displace_the_contracted_spline_peak() -> unfold_core::Result<()> {
    let mut value = triangle();
    let row = &mut value["expiries"][0];
    let t = row["maturity"].as_f64().unwrap();
    row["left_tail_alpha"] = json!(101.);
    row["left_tail_put"] = json!(1e-11);
    let surface = restore(&value)?;
    let log = normalized_at(&surface, t * 1e-34)?.log_returns();
    // The triangle peaks at one, strictly above its geometric mean.
    let mode = log.mode()?.unwrap();
    assert!(mode > 0., "{mode}");

    // The upper bound lies inside the rising wing but rounds to the
    // same ratio as the join. Its inclusion still decides the log mode.
    let log = normalized_at(&surface, t * 2.5e-33)?.log_returns();
    let high = -1e-16;
    assert!(log.density(high) > 0., "{high}");
    assert_eq!(log.condition(..=high)?.mode()?, Some(high));
    assert_eq!(log.condition(..high)?.mode()?, None);
    Ok(())
}

#[test]
fn a_falling_span_keeps_its_last_positive_mode_candidate() -> unfold_core::Result<()> {
    let mut value = triangle();
    let row = &mut value["expiries"][0];
    // The last interior point and the end of the ramp have the same
    // rounded distance from its apex. A much smaller tail follows.
    let apex = 0.375 - f64::EPSILON;
    let end = 2.5_f64;
    row["breakpoints"] = json!([0.0625, 0.125, apex, end, 3.]);
    row["controls"] = json!([15. / 16., 11. / 12., 13. / 16., 0., 0., 0., 1e-20]);
    let surface = restore(&value)?;
    let dist = surface.expiry(0).unwrap().distribution().normalized();
    let last = f64::from_bits(end.to_bits() - 1);
    assert_eq!(dist.condition(last..)?.mode()?, Some(last));
    Ok(())
}

#[test]
fn wide_spline_spans_preserve_the_direction_of_density() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    let c = 1e-260 * 1e140 / 6.;
    for row in value["expiries"].as_array_mut().unwrap() {
        row["breakpoints"][4] = json!(1e70);
        row["controls"] = json!([0.75, 2. / 3., 5. / 12., 2. * c, c, 0., 0.]);
    }
    let surface = restore(&value)?;
    for time in [t, 1.5 * t] {
        let d = normalized_at(&surface, time)?;
        assert_eq!(d.condition(1.6..=1e70)?.mode()?, Some(1e70));
        assert_eq!(d.condition(1.6..1e70)?.mode()?, None);
    }
    // Pair a very slow exponential with a falling line of subnormal slope.
    let rows = &mut value["expiries"];
    rows[0]["breakpoints"][4] = json!(1.75);
    rows[0]["controls"] = json!([0.75, 2. / 3., 5. / 12., 0., 0., 0., 1e-9]);
    rows[1]["controls"][4] = json!(0.);
    for row in rows.as_array_mut().unwrap() {
        row["right_tail_lambda"] = json!(1e-180);
    }
    let surface = restore(&value)?;
    let d = normalized_at(&surface, 1.5 * t)?;
    let open = d.condition((Excluded(1.8), Included(1e70)))?;
    assert_eq!(open.mode()?, None);
    Ok(())
}

#[test]
fn a_nonincreasing_join_cannot_replace_an_excluded_peak() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    let alpha = 2. - 1e-12;
    let join = 0.25_f64;
    for row in value["expiries"].as_array_mut().unwrap() {
        row["controls"][0] = json!(0.75 + 1e-8);
        row["left_tail_alpha"] = json!(alpha);
    }
    let density = normalized_at(&restore(&value)?, t)?.density(join);
    let put = density * join * join / (alpha * (alpha - 1.));
    for row in value["expiries"].as_array_mut().unwrap() {
        row["left_tail_put"] = json!(put);
    }
    let surface = restore(&value)?;
    let prev = f64::from_bits(join.to_bits() - 1);
    for time in [t, 1.5 * t] {
        let d = normalized_at(&surface, time)?;
        let open = d.condition((Excluded(prev), Included(join)))?;
        assert_eq!(open.mode()?, None);
        assert_eq!(d.condition(prev..=join)?.mode()?, Some(prev));
    }
    Ok(())
}

#[test]
fn a_rounded_exponential_product_does_not_create_a_second_peak() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    let rate = 0.1018_f64;
    for row in value["expiries"].as_array_mut().unwrap() {
        row["right_tail_lambda"] = json!(rate);
        row["controls"][6] = json!(1e-9);
    }
    let surface = restore(&value)?;
    let d = normalized_at(&surface, 1.5 * t)?;
    let peak = rate.recip();
    let next = f64::from_bits(peak.to_bits() + 1);
    let open = d.condition((Excluded(peak), Included(next)))?;
    assert_eq!(open.log_returns().mode()?, None);
    Ok(())
}

#[test]
fn a_contracted_mode_must_fit_in_the_displayed_units() -> unfold_core::Result<()> {
    let mut value = triangle();
    value["spot"] = json!(1e10);
    let row = &mut value["expiries"][0];
    linear(row, 1e10, 1.);
    row["maturity"] = json!(1.);
    row["breakpoints"] = json!([0.125, 0.25, 0.5, 0.75, 0.875, 1.25]);
    let (c1, c2) = (1. / 3. + 0.5, 5. / 24. + 0.5);
    row["controls"] = json!([0.875, c1, c2, 0.5, 0.5, 0.5, 0.5, 0.5]);
    row["right_tail_lambda"] = json!(1e-305);
    let surface = restore(&value)?;
    let expiry = surface.interpolate_expiry(0.99_f64.powi(2))?;
    let tail = expiry.distribution().condition(3e10..)?;
    let ratio = tail.normalized().mode()?.unwrap();
    assert!(ratio.is_finite() && ratio > f64::MAX / 1e10, "{ratio}");
    assert_eq!(tail.mode()?, None);
    Ok(())
}

#[test]
fn contraction_preserves_a_remote_exponential_peak() -> unfold_core::Result<()> {
    let mut value = triangle();
    let row = &mut value["expiries"][0];
    row["maturity"] = json!(1.);
    row["right_tail_lambda"] = json!(1e-180);
    for i in 4..=6 {
        row["controls"][i] = json!(1e-9);
    }
    let surface = restore(&value)?;
    let tail = normalized_at(&surface, 0.81)?.condition(3.0..)?;
    // In original strike units the two peaks are at (1-s)/rate and
    // 1/rate. Taking their ratio cancels the contraction's recentering.
    let linear = tail.mode()?.unwrap();
    let log = tail.log_returns().mode()?.unwrap();
    assert_abs_diff_eq!(linear.ln() - log, 0.9 * 0.1_f64.ln(), epsilon = 1e-12);
    Ok(())
}

#[test]
fn a_log_peak_rounding_back_onto_an_empty_spline_is_unattained() -> unfold_core::Result<()> {
    let mut value = triangle();
    let row = &mut value["expiries"][0];
    let join = 3.25_f64;
    let peak = f64::from_bits(join.to_bits() + 1);
    row["breakpoints"][4] = json!(join);
    row["right_tail_lambda"] = json!(1. / peak);
    for i in 4..=6 {
        row["controls"][i] = json!(1e-9);
    }
    let surface = restore(&value)?;
    let dist = surface.expiry(0).unwrap().distribution().normalized();
    // The first ratio inside the wing has the same log as the empty knot.
    let log = dist.condition(2.0..)?.log_returns();
    assert_eq!(log.density(peak.ln()), 0.);
    assert_eq!(log.mode()?, None);
    assert_eq!(
        dist.condition(peak..)?.log_returns().mode()?,
        Some(peak.ln())
    );
    Ok(())
}

#[test]
fn interior_contracted_exponential_peaks_must_reach_the_tail() -> unfold_core::Result<()> {
    let mut value = triangle();
    let row = &mut value["expiries"][0];
    let t = row["maturity"].as_f64().unwrap();
    let join = 3.25_f64;
    row["breakpoints"][4] = json!(join);
    for i in 3..=6 {
        row["controls"][i] = json!(1e-9);
    }
    let mut with_rate = |rate: f64| {
        value["expiries"][0]["right_tail_lambda"] = json!(rate);
        restore(&value)
    };
    // At s = 0.5 the two rates put the normalized and log peaks at
    // the same original strike. Only the first step maps back to the knot.
    for steps in [1, 8] {
        let peak = f64::from_bits(join.to_bits() + steps);
        let linear = with_rate(0.5 / peak)?;
        let log = with_rate(1. / peak)?;
        let linear = normalized_at(&linear, t * 0.25)?.condition(1.5..)?;
        let log = normalized_at(&log, t * 0.25)?
            .condition(1.5..)?
            .log_returns();
        if steps == 1 {
            assert_eq!([linear.mode()?, log.mode()?], [None, None]);
        } else {
            for view in [linear, log] {
                let mode = view.mode()?.unwrap();
                assert!(view.density(mode) > 0., "{view:?} {mode}");
            }
        }
    }
    Ok(())
}

#[test]
fn remote_exponential_modes_survive_density_underflow() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    // The surviving wing has normal mass but rate squared rounds to zero.
    // Even evaluating the empty, steeper wing at the peak overflows rate * x.
    value["expiries"][0]["right_tail_lambda"] = json!(1e150);
    value["expiries"][1]["right_tail_lambda"] = json!(1e-180);
    for i in 4..=6 {
        value["expiries"][1]["controls"][i] = json!(1e-9);
    }
    let surface = restore(&value)?;
    for expiry in [1.5 * t, f64::from_bits((2. * t).to_bits() - 1), 2. * t] {
        let dist = normalized_at(&surface, expiry)?;
        // Flat final controls give zero spline density at the open tail join.
        assert_eq!(dist.condition(2.0..)?.mode()?, None);
        // Decay across the interval rounds to one, but the wing still falls.
        let open = dist.condition((Excluded(3.), Included(1e80)))?;
        assert_eq!(open.mode()?, None);
        let tail = dist.condition(3.0..)?;
        assert_eq!(tail.mode()?, Some(3.));
        assert_abs_diff_eq!(tail.log_returns().mode()?.unwrap(), 1e180_f64.ln());
    }
    // A reciprocal rate beyond f64 must not erase the main spline peak.
    value["expiries"][1]["right_tail_lambda"] = json!(1e-310);
    let surface = restore(&value)?;
    for expiry in [1.5 * t, 2. * t] {
        let log = normalized_at(&surface, expiry)?.log_returns();
        assert_eq!(log.mode()?, Some(0.));
    }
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
