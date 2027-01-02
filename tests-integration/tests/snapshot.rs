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

use std::collections::HashMap;
use std::fs;

use serde_json::Value;
use serde_json::json;
use tests_integration::TestResult;
use tests_integration::audited_fit;
use tests_integration::fixtures_dir;
use tests_integration::load_fixture;
use tests_integration::snapshot::linear;
use tests_integration::snapshot::reject;
use tests_integration::snapshot::reject_fields;
use tests_integration::snapshot::restore;
use tests_integration::snapshot::rows;
use tests_integration::snapshot::triangle;
use tests_integration::snapshot::triangle_snapshot;
use tests_integration::snapshot::wire;
use unfold_core::CarryQuery;
use unfold_core::CarrySource;
use unfold_core::ContractSpec;
use unfold_core::DividendPolicy;
use unfold_core::Engine;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::Expiry;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::QuoteSelection;
use unfold_core::Result;
use unfold_core::Surface;
use unfold_core::SurfaceSnapshot;
use unfold_core::audit_surface;
use unfold_core::score_quotes;
use unfold_core::unfold;
use unfold_core::unfold_with;

const DISCRETE: CarryQuery<'static> = CarryQuery {
    delivery: None,
    dividends: DividendPolicy::DiscreteAtEstimatedTime,
};

// Apply each replacement in isolation, including multiple values for the same JSON pointer.
macro_rules! reject_each {
    ($wire:expr; $($path:literal => $($value:expr),+);+ $(;)?) => {
        $(reject_fields(&$wire, &[$(($path, json!($value))),+]);)+
    };
}

fn reject_extra_fields(value: &Value, paths: &[&str], field: &str) {
    for path in paths {
        let mut bad = value.clone();
        bad.pointer_mut(path).unwrap()[field] = json!(5);
        assert!(
            serde_json::from_value::<SurfaceSnapshot>(bad).is_err(),
            "{path}/{field}"
        );
    }
}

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
    reject_extra_fields(
        &wire,
        &["", "/expiries/0", joint, "/expiries/1/carry_source"],
        "extra",
    );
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

fn check_wire_expiry<'a>(
    surface: &'a Surface,
    j: usize,
    e: Expiry<'a>,
    row: &Value,
    previous: &mut HashMap<Option<&'a str>, f64>,
) -> TestResult {
    let carry = surface.carry();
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
    assert!((price.european_price(Put, 0.8 * b[0])? - left).abs() < 1e-12);
    assert!((price.european_price(Call, 1.2 * b[n])? - right).abs() < 1e-12);
    // At each interior knot only three cubic basis functions contribute.
    for i in 1..n {
        let (lo, x, hi) = (b[i - 1], b[i], b[i + 1]);
        let a = (hi - x).powi(2) / ((hi - lo) * (hi - b[i.saturating_sub(2)]));
        let d = (x - lo).powi(2) / ((hi - lo) * (b[(i + 2).min(n)] - lo));
        let call = a * c[i] + (1. - a - d) * c[i + 1] + d * c[i + 2];
        assert!((price.european_price(Call, x)? - call).abs() < 1e-12);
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
    Ok(())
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
    let mut previous = HashMap::new();
    for (j, e) in surface.expiries().enumerate() {
        check_wire_expiry(&surface, j, e, &rows[j], &mut previous)?;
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

macro_rules! assert_same {
    ($left:expr, $right:expr; |$x:ident| $($query:expr),+ $(,)?) => {
        $(assert_eq!({ let $x = &$left; $query }, { let $x = &$right; $query }, stringify!($query));)+
    };
}

fn compare_expiry(e: Expiry<'_>, r: Expiry<'_>) -> TestResult {
    let k = e.forward();
    let contracts = [(Call, k), (Put, 1.02 * k)];
    assert_same!(e, r; |x| x.price(Call, k)?, x.prices(&contracts)?, x.european_price(Put, k)?,
        x.early_exercise_premium(Put, k)?, x.pricer().with_min_tree_steps(300)?.prices(&contracts)?,
        x.iv(k)?, x.iv_smoothed(1.2 * k)?, x.total_variance(k)?, x.quoted_strike_range(), x.atm_iv());
    assert_same!(e.distribution(), r.distribution(); |d| d.density(k), d.cdf(k), d.prob_above(k),
        d.prob_between(k, 1.1 * k), d.quantile(0.75), d.quoted_mass(), d.condition(..k)?.mean()?,
        d.mean()?, d.moments()?, d.mode()?);
    Ok(())
}

fn compare_discrete_dividends(a: &Surface, b: &Surface) -> TestResult<usize> {
    let events = a.carry().dividends().unwrap_or_default();
    for event in events {
        let mid = event.estimated_time.to_bits();
        for t in [mid - 1, mid, mid + 1].map(f64::from_bits) {
            assert_same!(a, b; |s| s.carry().interpolate_with(t, DISCRETE)?,
                s.interpolate_expiry_with(t, DISCRETE)?.european_price(Call, a.carry().forwards()[0])?);
        }
    }
    Ok(events.len())
}

fn compare(a: &Surface, b: &Surface, chain: &OptionChain) -> TestResult<usize> {
    assert_same!(a, b; |s| s.spec(), s.quote_selection(), s.maturities());
    assert_same!(a.carry(), b.carry(); |c| c.spot(), c.forwards(), c.discount_factors(),
        c.prepaid_forwards(), c.zero_rates(), c.implied_yields(), c.dividends(),
        c.sources(), c.labels(), c.deliveries());
    let mut previous = HashMap::new();
    if !a.spec().is_futures() && a.carry().spot().is_some() {
        previous.insert(None, 0_f64);
    }
    for (e, r) in a.expiries().zip(b.expiries()) {
        compare_expiry(e, r)?;
        let k = e.forward();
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
            assert_same!(a, b; |s| s.carry().interpolate_with(t, query)?,
                s.interpolate_expiry_with(t, query)?.european_price(Call, k)?,
                s.interpolate_expiry_with(t, query)?.distribution().cdf(k));
        }
    }
    let count = compare_discrete_dividends(a, b)?;
    assert_same!(a, b; |s| audit_surface(s, Some(chain), 1e-6, 1e-4)?, score_quotes(s, chain, 0.)?);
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

fn interleaved() -> OptionChain {
    let spec = ContractSpec::linear_futures(American, Upfront);
    interleaved_futures(spec, |t| 98. + t - 0.25)
}

fn interleaved_futures(spec: ContractSpec, unnamed_forward: impl Fn(f64) -> f64) -> OptionChain {
    let mut books = Vec::new();
    for name in [Some("A"), Some("B"), None, Some("A"), Some("B"), None] {
        let t = (books.len() + 1) as f64 / 4.;
        let fallback = spec.exercise() == American && name == Some("A");
        let strike = if fallback { 99. } else { 101. };
        let mut e = ExpiryQuotes::new(t, vec![Quote::call(strike, 4., 4.1)]);
        e.delivery = name.map(str::to_owned);
        e.public_forward = Some(if name.is_none() {
            unnamed_forward(t)
        } else {
            100.
        });
        books.push(e);
    }
    OptionChain::new(spec, 0.01, books)
}

#[test]
fn futures_delivery_rules_and_publication_weights() -> TestResult {
    for (exercise, premium) in [(American, Upfront), (European, FuturesStyle)] {
        let spec = ContractSpec::linear_futures(exercise, premium);
        let wire = round_trip(interleaved_futures(spec, |t| 98. + t))?;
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

#[test]
fn american_snapshot_bounds_tree_steps_before_pricing() -> TestResult {
    let mut value = triangle();
    value["spec"]["exercise"] = json!(American);
    value["default_min_tree_steps"] = json!(4_096);
    let surface = restore(&value)?;
    assert_eq!(serde_json::to_value(surface.to_snapshot())?, value);
    let expiry = surface.expiry(0).unwrap();
    expiry.price(Put, expiry.forward())?;
    let audit = audit_surface(&surface, None, 1e-6, 1e-4)?;
    assert!(audit.passed, "{audit:?}");
    reject_each!(value;
        "/default_min_tree_steps" => 4_097, 794_154_521_512_425_u64;
    );
    Ok(())
}

#[cfg(target_pointer_width = "64")]
#[test]
fn parity_pair_counts_above_u32_round_trip() -> TestResult {
    let mut value = wire(load_fixture("ext_bimodal_event"));
    value["expiries"][0]["carry_source"]["parity_pairs"] = json!(u32::MAX as usize + 1);
    assert_eq!(serde_json::to_value(restore(&value)?.to_snapshot())?, value);
    Ok(())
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
    reject_extra_fields(
        &value,
        &["", "/expiries/2", "/expiries/2/carry_source"],
        "parity_pairs",
    );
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
    reject_each!(value;
        "/version" => 0, 2;
        "/default_min_tree_steps" => 0, 1;
        "/solver_tol" => 0, -1;
        "/expiries" => json!([]);
        "/expiries/0/maturity" => 0;
        "/expiries/1/maturity" => first / 2., first, first + 5e-13;
        "/expiries/1/label" => "first";
        "/expiries/0/label" => " ";
        "/expiries/0/delivery" => "A";
        "/spot" => Value::Null, 0;
        "/expiries/0/discount_factor" => Value::Null;
        "/expiries/0/prepaid_forward" => Value::Null;
        "/expiries/0/dividend_pv_step" => Value::Null, -1;
        "/expiries/0/forward" => 1;
        "/expiries/0/carry_source/public_forward_weight" => 1;
        "/expiries/0/carry_source" => json!({"kind":"spot_reference"});
    );
    let mut many = value.clone();
    many["expiries"] = json!(vec![&value["expiries"][0]; 257]);
    for (j, row) in rows(&mut many).iter_mut().enumerate() {
        row["label"] = Value::Null;
        row["maturity"] = json!(j + 1);
    }
    reject(&many);
    many["expiries"].as_array_mut().unwrap().pop();
    restore(&many).unwrap();

    for row in &mut rows(&mut value)[..2] {
        row["dividend_pv_step"] = json!(spot / 2.);
    }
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
    let published = surface.carry().dividends().unwrap()[0].present_value;
    assert_eq!(published.to_bits(), below.to_bits());
}

#[test]
fn daily_margin_needs_explicit_style_and_uniform_selection() {
    let mut value = wire(load_fixture("syn_futures_style_margin"));
    reject_fields(&value, &[("/expiries/0/quote_selection", json!("all"))]);
    let spec = value["spec"].as_object_mut().unwrap();
    spec.remove("premium_style");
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
    reject_each!(value;
        "/expiries/0/forward" => 10.;
        "/expiries/2/forward" => 1000.;
        "/expiries/0/carry_source/kind" => "interpolated";
        "/expiries/2/carry_source/kind" => "interpolated";
        "/expiries/1/carry_source/kind" => "flat_extrapolation";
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
    reject_each!(value;
        "/expiries/1/carry_source/kind" => "flat_extrapolation";
        "/expiries/1/forward" => 100.0000002;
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
    for row in rows(&mut v) {
        row["carry_source"] = source.clone();
    }
    reject(&v);
    for row in rows(&mut v) {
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
    reject_each!(inverse;
        "/expiries/0/quote_selection" => "all";
        "/expiries/0/discount_factor" => 1;
        "/expiries/0/prepaid_forward" => 1;
        "/expiries/0/dividend_pv_step" => 0;
        "/expiries/0/carry_source" => json!({"kind":"joint_fit","parity_pairs":0});
    );
    let mut reference = inverse;
    let spot = reference["spot"].as_f64().unwrap();
    for row in rows(&mut reference) {
        row["carry_source"] = json!({"kind":"spot_reference"});
        row["forward"] = json!(spot);
    }
    restore(&reference).unwrap();
    reject_each!(reference;
        "/spot" => Value::Null;
        "/expiries/0/forward" => spot * (1. + 2e-9);
        "/expiries/1/carry_source/kind" => "inverse_parity";
    );
    reference["expiries"][0]["forward"] = json!(spot * (1. + 0.99e-9));
    restore(&reference).unwrap();
    let mut futures = wire(interleaved());
    let other = &futures["expiries"][1]["quote_selection"];
    assert_ne!(futures["expiries"][0]["quote_selection"], *other);
    reject_each!(futures;
        "/expiries/3/quote_selection" => other;
        "/spot" => 100;
        "/expiries/2/delivery" => " ";
        "/expiries/0/dividend_pv_step" => 0;
        "/expiries/0/prepaid_forward" => Value::Null;
        "/expiries/0/discount_factor" => Value::Null;
        "/expiries/0/carry_source" => json!({"kind":"inverse_parity"});
        "/expiries/0/carry_source/public_forward_weight" => -1;
    );
    let row = &mut futures["expiries"][0];
    row["carry_source"] = json!({"kind":"joint_fit","parity_pairs":0});
    let absent = restore(&futures).unwrap();
    futures["expiries"][0]["carry_source"]["public_forward_weight"] = json!(0.);
    let zero = restore(&futures).unwrap();
    assert_ne!(zero.carry().sources()[0], absent.carry().sources()[0]);
    let published = serde_json::to_value(zero.to_snapshot()).unwrap();
    assert_eq!(
        published["expiries"][0]["carry_source"]["public_forward_weight"],
        json!(0.)
    );
    let row = &mut rows(&mut futures)[0];
    let discount = row["discount_factor"].as_f64().unwrap();
    linear(row, 101., discount);
    reject(&futures);
    futures["expiries"][0]["delivery"] = Value::Null;
    restore(&futures).unwrap();
}

#[test]
fn finite_inputs_must_also_produce_usable_interpolation() -> Result<()> {
    let mut chain = load_fixture("syn_crypto_inverse_pure");
    chain.spot_ref = Some(1e-305);
    let snapshot = audited_fit(&chain)?.surface.to_snapshot();
    let restored = Surface::from_snapshot(snapshot.clone())?;
    assert_eq!(restored.to_snapshot(), snapshot);

    for f in [5.1e-24, 1e-200] {
        let surface = restore(&linear_triangle(1e300, 1., f, 1., 0.))?;
        let near = surface.carry().interpolate(1. - f64::EPSILON / 2.)?;
        assert!((near.forward / f - 1.).abs() < 1e-12);
        assert_eq!(near.prepaid_forward, Some(near.forward));
    }

    // With no discount rate in inverse carry, the variance clock must remain
    // usable even when the first expiry's annualized variance overflows.
    let mut inverse = wire(load_fixture("syn_crypto_inverse_pure"));
    for t in [1e-320, 1e-200] {
        inverse["expiries"][0]["maturity"] = json!(t);
        let surface = restore(&inverse)?;
        let times = surface.maturities();
        let mid = surface.interpolate_expiry(times[0].midpoint(times[1]))?;
        let w = mid.atm_total_variance()?;
        assert!(
            w.is_some_and(|v| v.is_finite() && v > 0.),
            "first maturity = {t:e}, midpoint ATM variance = {w:?}"
        );
    }
    Ok(())
}

#[test]
fn spline_structure() {
    let value = wire(load_fixture("ext_bimodal_event"));
    reject_each!(value;
        "/expiries/0/width" => 0, 200;
        "/expiries/0/quoted_strike_range" => [2, 1], [0, 1];
        "/expiries/0/breakpoints/0" => 0;
        "/expiries/0/breakpoints/1" => value["expiries"][0]["breakpoints"][0];
        "/expiries/0/controls" => json!([]);
        "/expiries/0/left_tail_alpha" => 1;
        "/expiries/0/right_tail_lambda" => 0;
    );
}

#[test]
fn delivery_accepts_equal_or_nested_tails_only() -> Result<()> {
    let mut value = wire(interleaved());
    // Reuse the same curve on both dates to model the legacy shared joins.
    let fields = [
        "breakpoints",
        "controls",
        "left_tail_put",
        "left_tail_alpha",
        "right_tail_lambda",
    ];
    for key in fields {
        value["expiries"][3][key] = value["expiries"][0][key].clone();
    }
    restore(&value)?;
    let knots = value["expiries"][3]["breakpoints"].as_array().unwrap();
    let last = knots.len() - 1;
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

#[test]
fn tiny_rising_density_has_finite_tail_quantiles() -> Result<()> {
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
fn reverse_quantiles_approach_a_zero_density_endpoint() -> Result<()> {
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
    reject_each!(value;
        "/expiries/0/left_tail_alpha" => 1.5;
        "/expiries/0/left_tail_put" => 0.0002;
        "/expiries/0/controls" => vec![0.; 7];
        "/expiries/0/controls/3" => 0.3;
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

// These cases use the same geometry and quoted range as the unmodified triangle.
fn linear_triangle(spot: f64, t: f64, f: f64, d: f64, step: f64) -> Value {
    let mut v = triangle_snapshot(f, d, spot, [80., 120.]);
    let row = &mut rows(&mut v)[0];
    row["maturity"] = json!(t);
    row["dividend_pv_step"] = json!(step);
    v
}

#[test]
fn adjacent_header_width_and_interpolation_limits() -> TestResult {
    let mut value = wire(load_fixture("ext_bimodal_event"));
    value["default_min_tree_steps"] = json!(2);
    value["expiries"][0]["maturity"] = json!(1e-12);
    value["expiries"][1]["maturity"] = json!(f64::from_bits(2e-12_f64.to_bits() + 1));
    let width = f64::MAX.ln() / 4.;
    value["expiries"][0]["width"] = json!(width);
    restore(&value)?;
    reject_each!(value;
        "/default_min_tree_steps" => 1;
        "/expiries/1/maturity" => 2e-12;
        "/expiries/0/width" => f64::from_bits(width.to_bits() + 1);
    );

    // A tiny margin discount residual survives a round trip.
    let mut value = wire(load_fixture("syn_futures_style_margin"));
    value["expiries"].as_array_mut().unwrap().truncate(1);
    linear(&mut value["expiries"][0], 100., 1. - 1e-10);
    assert_eq!(serde_json::to_value(restore(&value)?.to_snapshot())?, value);
    linear(&mut value["expiries"][0], 100., 0.5);
    reject(&value);

    // Finite variances can still overflow cubic slopes.
    let mut value = wire(load_fixture("syn_crypto_inverse_pure"));
    for (row, t) in rows(&mut value).iter_mut().zip([1., 2., 1e100]) {
        row["maturity"] = json!(t);
    }
    restore(&value)?;
    reject_fields(&value, &[("/expiries/2/maturity", json!(1e308))]);

    // An intervening delivery sets the discount used to interpolate the first.
    let mut v = wire(interleaved());
    let rows = v["expiries"].as_array_mut().unwrap();
    rows.truncate(4);
    for i in [0, 3] {
        linear(&mut rows[i], 1e307, 1.);
    }
    linear(&mut rows[1], 1., 20.);
    reject(&v);
    linear(&mut v["expiries"][1], 1., 15.);
    restore(&v)?;
    Ok(())
}

#[test]
fn density_and_physical_strike_limits() -> Result<()> {
    // A tiny premium offsets the extreme exponential decay rate.
    let mut value = triangle();
    let row = &mut rows(&mut value)[0];
    row["controls"][6] = json!(1e-320);
    row["right_tail_lambda"] = json!(1e155);
    let surface = restore(&value)?;
    let density = surface.expiry(0).unwrap().distribution().normalized();
    let right = 1.75;
    for x in [right + 1., right * 2.] {
        assert_eq!(density.density(x), 0.);
    }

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
    restore(&value)?;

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
    restore(&value)?;

    let physical = |f| linear_triangle(1., 0.5, f, 1., 0.);
    for forward in [f64::from_bits(1), 1e-308, 1.79e308] {
        reject(&physical(forward));
    }
    for forward in [2e-308, 1e308] {
        restore(&physical(forward))?;
    }

    // Scaling the triangle changes its raw peak to 2 * mass while its
    // normalized peak stays at 2. Place the forward between the two limits.
    for mass in [1. - 1e-6, 1. + 1e-6] {
        let mut value = physical(1.);
        let row = &mut rows(&mut value)[0];
        // A lighter triangle needs a right shift to cover intrinsic.
        let shift = if mass < 1. { 0.75 * (1. - mass) } else { 0. };
        for knot in row["breakpoints"].as_array_mut().unwrap() {
            *knot = json!(knot.as_f64().unwrap() + shift);
        }
        for control in row["controls"].as_array_mut().unwrap() {
            *control = json!(control.as_f64().unwrap() * mass);
        }
        let between = (1. + mass) / f64::MAX;
        linear(row, between, 1.);
        reject(&value);
        let safe = (2. * mass.max(1.) + 1e-6) / f64::MAX;
        linear(&mut value["expiries"][0], safe, 1.);
        let surface = restore(&value)?;
        let dist = surface.expiry(0).unwrap().distribution();
        let peak = dist.density(safe * (1. + shift));
        assert!(peak.is_finite() && peak > 0., "mass={mass}, peak={peak}");
    }
    Ok(())
}

#[test]
fn discrete_yields_and_forwards_must_fit_at_representable_jump_times() -> Result<()> {
    // Yield on each side of the jump must fit.
    let mut v = linear_triangle(1., 1e-307, 1e-6, 1., 0.);
    restore(&v)?;
    v["expiries"][0]["dividend_pv_step"] = json!(0.9);
    reject(&v);
    v["expiries"][0]["maturity"] = json!(2e-307);
    restore(&v)?;

    // The post-dividend midpoint needs a strictly positive forward.
    let base = wire(load_fixture("ext_bimodal_event"));
    let mut value = base.clone();
    value["spot"] = json!(100.);
    let mut v = value.clone();
    for row in rows(&mut value) {
        linear(row, 1e-200, 1.);
        row["dividend_pv_step"] = json!(0.);
    }
    restore(&value)?;
    value["expiries"][1]["dividend_pv_step"] = json!(1.);
    reject(&value);
    linear(&mut value["expiries"][0], 1., 1.);
    restore(&value)?;

    let pair = v["expiries"].as_array_mut().unwrap();
    pair.truncate(2);
    // Here a single ulp exceeds the absolute maturity deduplication tolerance.
    let start = 8192_f64;
    let ulp = start * f64::EPSILON;
    for (row, step) in pair.iter_mut().zip([0., 1.]) {
        linear(row, 1e-180, 1.);
        row["maturity"] = json!(start + step * ulp);
        row["dividend_pv_step"] = json!(step);
    }
    let surface = restore(&v)?;
    let carry = surface.carry();
    let time = carry.dividends().unwrap()[0].estimated_time;
    assert_eq!(carry.interpolate(time)?.forward, 1e-180);
    // One more ulp makes the underflowing post-dividend query reachable.
    v["expiries"][1]["maturity"] = json!(start + 2. * ulp);
    reject(&v);
    // Three ulps round the jump to two thirds, so the post-step forward fits.
    v["expiries"][1]["maturity"] = json!(start + 3. * ulp);
    let surface = restore(&v)?;
    let carry = surface.carry();
    let point = carry.interpolate_with(start + 2. * ulp, DISCRETE)?;
    assert!((point.forward / 1e-300 - 1.).abs() < 1e-12);

    // With a tiny discount the pre-dividend forward can instead overflow.
    let mut value = base;
    value["spot"] = json!(1.);
    for (row, pv) in rows(&mut value).iter_mut().zip([0., 0.5]) {
        linear(row, 1e307, 2e-309);
        row["dividend_pv_step"] = json!(pv);
    }
    reject(&value);
    for row in &mut rows(&mut value)[..2] {
        linear(row, 1e307, 3e-309);
    }
    restore(&value)?;
    Ok(())
}

#[test]
fn extreme_discounts_preserve_rates_and_require_representable_cash() -> Result<()> {
    let (forward, discount) = (1e307_f64, f64::from_bits(1));
    let v = linear_triangle(1., 1., forward, discount, 0.);
    let surface = restore(&v)?;
    let carry = surface.carry();
    let t = 0.9995;
    let near = carry.interpolate(t)?;
    let listed = carry.interpolate(1.)?;
    assert!((near.forward / forward.powf(t) - 1.).abs() < 1e-12);
    for point in [near, listed] {
        assert!((point.zero_rate.unwrap() + discount.ln()).abs() < 1e-12);
        assert!((point.implied_yield.unwrap() + (forward * discount).ln()).abs() < 1e-12);
    }

    // Cash discounts back to the published step at the midpoint.
    let v = linear_triangle(100., 1., 180., 0.5, 10.);
    let surface = restore(&v)?;
    let carry = surface.carry();
    let [event] = carry.dividends().unwrap() else {
        panic!("expected one dividend");
    };
    assert_eq!(event.estimated_time, 0.5);
    let discount = carry.interpolate(0.5)?.discount_factor.unwrap();
    assert!((event.estimated_cash - 10. / 0.5_f64.sqrt()).abs() < 1e-12);
    assert!((event.estimated_cash * discount - 10.).abs() < 1e-12);

    let unit = f64::from_bits(1);
    let mut v = linear_triangle(1., 1., 1., 1., unit);
    restore(&v)?;
    // A positive step must not round to zero cash.
    linear(&mut v["expiries"][0], 1., 9.);
    reject(&v);

    let mut v = wire(load_fixture("ext_bimodal_event"));
    v["spot"] = json!(1.);
    let rows = v["expiries"].as_array_mut().unwrap();
    rows.truncate(2);
    linear(&mut rows[0], 1e306, unit);
    rows[0]["dividend_pv_step"] = json!(0.);
    rows[1]["dividend_pv_step"] = json!(1e-15);
    // The midpoint rounds to two units, so the cash fits.
    linear(&mut rows[1], 1e306, 3. * unit);
    restore(&v)?;
    // Now it rounds to one unit. The log-space forward still fits,
    // but the cash needed to recover the step at that discount does not.
    linear(&mut v["expiries"][1], 1e306, 2. * unit);
    reject(&v);
    Ok(())
}
