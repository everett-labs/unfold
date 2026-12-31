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

//! Input, configuration, contract specification and serialization validation.

use std::time::Duration;

use approx::abs_diff_eq;
use approx::assert_abs_diff_eq;
use tests_integration::load_fixture;
use tests_integration::reference_call;
use unfold_core::ContractSpec;
use unfold_core::Diagnostics;
use unfold_core::Engine;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::Expiry;
use unfold_core::ExpiryQuotes;
use unfold_core::Fit;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind;
use unfold_core::OptionKind::Call;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::Result;
use unfold_core::SettlementKind::Inverse;
use unfold_core::SettlementKind::Linear;
use unfold_core::SolverStatus;
use unfold_core::Timing;
use unfold_core::UnderlyingKind::Futures;
use unfold_core::UnderlyingKind::Spot;
use unfold_core::audit_surface;
use unfold_core::config::AmericanConfig;
use unfold_core::config::CarryConfig;
use unfold_core::config::SplineConfig;
use unfold_core::score_quotes;
use unfold_core::unfold;
use unfold_core::unfold_with;

fn assert_invalid_config(cfg: &FitConfig, field: &str) {
    let err = cfg.validate().expect_err(field);
    assert_eq!(err.kind(), ErrorKind::InvalidInput, "{field}: {err}");
}

fn check_float(field: &str, get: fn(&mut FitConfig) -> &mut f64, zero_allowed: bool) {
    let mut cfg = FitConfig::default();
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        *get(&mut cfg) = value;
        assert_invalid_config(&cfg, field);
    }
    *get(&mut cfg) = 0.0;
    if zero_allowed {
        cfg.validate().expect(field);
    } else {
        assert_invalid_config(&cfg, field);
    }
}

fn assert_same_fit(chain: &OptionChain, changed: &OptionChain) -> (Fit, Fit) {
    let base = unfold(chain).expect("original fit");
    let other = unfold(changed).expect("modified fit");
    let (a, b) = (base.surface.carry(), other.surface.carry());
    assert_eq!(a.forwards(), b.forwards());
    assert_eq!(a.discount_factors(), b.discount_factors());
    assert_eq!(a.spot(), b.spot());
    assert_eq!(a.sources(), b.sources());
    assert_eq!(a.dividends(), b.dividends());
    assert_eq!(base.diagnostics.quote_fit, other.diagnostics.quote_fit);
    let pairs = base.surface.expiries().zip(other.surface.expiries());
    assert_eq!(pairs.len(), chain.expiries.len());
    let mut expiries: Vec<_> = chain.expiries.iter().collect();
    expiries.sort_by(|a, b| a.maturity.total_cmp(&b.maturity));
    for (expiry, (a, b)) in expiries.into_iter().zip(pairs) {
        let contracts: Vec<_> = expiry.quotes.iter().map(|r| (r.kind, r.strike)).collect();
        assert_eq!(
            a.prices(&contracts).expect("original prices"),
            b.prices(&contracts).expect("modified prices")
        );
    }
    (base, other)
}

fn european_futures_chain(forward: f64, tick: f64, quotes: Vec<Quote>) -> OptionChain {
    let mut expiry = ExpiryQuotes::new(1.0, quotes);
    expiry.public_forward = Some(forward);
    let spec = ContractSpec::linear_futures(European, FuturesStyle);
    OptionChain::new(spec, tick, vec![expiry])
}

#[test]
fn fixture_bid_ask_prices_survive_import() {
    let mut total = 0;
    let mut ask_only = 0;
    for (name, rows, missing_bids) in [
        ("ext_5min_0dte", 174, 5),
        ("ext_bimodal_event", 148, 3),
        ("ext_crash_250iv", 193, 64),
        ("ext_limit_up_fut", 138, 0),
        ("ext_short_squeeze", 181, 7),
        ("ext_ultra_low_vol", 173, 15),
        ("syn_american_discrete_div", 227, 5),
        ("syn_crypto_inverse_pure", 122, 0),
        ("syn_dirty_parity_and_poison", 34, 7),
        ("syn_futures_style_margin", 125, 2),
    ] {
        let chain = load_fixture(name);
        let quotes: Vec<_> = chain.expiries.iter().flat_map(|e| &e.quotes).collect();
        assert_eq!(quotes.len(), rows, "{name}");
        assert!(quotes.iter().all(|q| q.ask.is_some()), "{name}");
        let missing = quotes.iter().filter(|r| r.bid.is_none()).count();
        assert_eq!(missing, missing_bids, "{name}");
        total += quotes.len();
        ask_only += missing;
    }
    println!("Imported {total} quotes, {ask_only} ask-only");
}

#[test]
fn reversed_expiries_preserve_forwards_and_prices() -> Result<()> {
    let mut chain = load_fixture("syn_american_discrete_div");
    let base = unfold(&chain)?.surface;
    chain.expiries.reverse();
    let reversed = unfold(&chain)?.surface;
    assert!(reversed.maturities().windows(2).all(|t| t[0] < t[1]));
    assert_eq!(base.maturities(), reversed.maturities());
    assert_eq!(base.carry().labels(), reversed.carry().labels());
    let mut max_diff = 0.0_f64;
    for (j, (a, b)) in base.expiries().zip(reversed.expiries()).enumerate() {
        let f = a.forward();
        assert!(abs_diff_eq!(f, b.forward(), epsilon = 1e-6), "expiry {j}");
        for k in [0.9 * f, f, 1.1 * f] {
            let original = a.european_price(Call, k)?;
            let reordered = b.european_price(Call, k)?;
            assert!(
                abs_diff_eq!(original, reordered, epsilon = 0.01 * chain.tick),
                "expiry {j}, K={k}, original={original}, reordered={reordered}"
            );
            max_diff = max_diff.max((original - reordered).abs());
        }
    }
    assert_eq!(max_diff, 0.0);
    println!("Reversed expiries, max price change = {max_diff:.3e}");
    Ok(())
}

#[test]
fn diagnostics_match_quote_evaluation_and_skip_unused_stages() -> Result<()> {
    let chain = load_fixture("ext_bimodal_event");
    let cfg = FitConfig {
        run_audit: false,
        ..FitConfig::default()
    };
    let fit = unfold_with(&chain, &cfg)?;
    let d = &fit.diagnostics;
    assert_eq!(d.quote_fit, score_quotes(&fit.surface, &chain, 1e-4)?);
    assert_eq!(d.american_iterations, 0);
    let t = d.timing;
    assert_eq!(t.early_exercise, Duration::ZERO);
    assert_eq!(t.audit, Duration::ZERO);
    assert!(t.total >= t.prepare + t.carry + t.probe + t.spline + t.quote_fit);
    let json = serde_json::to_value(d).expect("serialize diagnostics");
    assert_eq!(
        json["quote_fit"]["inside_spread_pct"],
        d.quote_fit.inside_spread_pct
    );
    assert_eq!(json["american_iterations"], 0);
    assert_eq!(json["timing"]["audit_ms"], 0.0);
    assert!(json.get("total_ms").is_none());
    assert!(json.get("inside_pct").is_none());
    let decoded: Diagnostics = serde_json::from_value(json).expect("deserialize diagnostics");
    assert_eq!(&decoded, d);
    Ok(())
}

#[test]
fn timing_json_uses_fractional_milliseconds() {
    let timing = Timing {
        total: Duration::from_nanos(1_234_567_890),
        prepare: Duration::from_nanos(1),
        carry: Duration::from_micros(2),
        probe: Duration::from_micros(3),
        spline: Duration::from_micros(4),
        early_exercise: Duration::from_micros(5),
        audit: Duration::from_micros(6),
        quote_fit: Duration::from_micros(7),
    };
    let mut json = serde_json::json!({
        "total_ms": 1234.56789,
        "prepare_ms": 0.000001,
        "carry_ms": 0.002,
        "probe_ms": 0.003,
        "spline_ms": 0.004,
        "early_exercise_ms": 0.005,
        "audit_ms": 0.006,
        "quote_fit_ms": 0.007,
    });
    assert_eq!(serde_json::to_value(timing).expect("encode timing"), json);
    let decoded: Timing = serde_json::from_str(&json.to_string()).expect("decode timing");
    assert_eq!(decoded, timing);
    for bad in [-1.0, f64::MAX] {
        json["total_ms"] = bad.into();
        assert!(serde_json::from_value::<Timing>(json.clone()).is_err());
    }
}

#[test]
fn solver_status_preserves_json_names() {
    for (status, name) in [
        (SolverStatus::Solved, "Solved"),
        (SolverStatus::AlmostSolved, "AlmostSolved"),
    ] {
        let encoded = serde_json::to_value(status).expect("encode solver status");
        assert_eq!(encoded, name);
        assert_eq!(
            serde_json::from_value::<SolverStatus>(encoded).expect("decode solver status"),
            status
        );
    }
}

#[test]
fn mixed_ticks_in_quote_fit() -> Result<()> {
    let mut chain = load_fixture("ext_bimodal_event");
    let surface = unfold(&chain)?.surface;
    // Both model prices miss the bid by 0.02, or 2 ticks and 0.4 ticks respectively.
    chain.expiries.truncate(1);
    chain.expiries[0].quotes.truncate(2);
    let expiry = surface.expiry(0).expect("first fitted expiry");
    for (row, tick) in chain.expiries[0].quotes.iter_mut().zip([0.01, 0.05]) {
        row.tick = Some(tick);
        let bid = expiry.european_price(row.kind, row.strike)? + 0.02;
        row.bid = Some(bid);
        row.ask = Some(bid + tick);
    }
    let metrics = score_quotes(&surface, &chain, 0.0)?;
    assert_eq!(metrics.n_evaluated_quotes, 2);
    assert_eq!(metrics.within_one_tick_pct, 50.0);
    assert_abs_diff_eq!(metrics.mean_outside_ticks, 1.2, epsilon = 1e-10);
    assert_abs_diff_eq!(metrics.max_outside_ticks, 2.0, epsilon = 1e-10);
    Ok(())
}

#[test]
fn validation_rejects_malformed_inputs_and_configs() {
    let base = load_fixture("syn_american_discrete_div");

    // A zero tree size must return InvalidInput instead of panicking.
    let mut cfg = FitConfig::default();
    cfg.american.min_tree_steps = 0;
    let err = unfold_with(&base, &cfg).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    // Non-positive tail parameters must return InvalidInput
    let mut cfg = FitConfig::default();
    cfg.spline.right_tail_lambda = Some(0.0);
    let err = unfold_with(&base, &cfg).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    let mut cfg = FitConfig::default();
    cfg.spline.left_tail_alpha = Some(1.0);
    let err = unfold_with(&base, &cfg).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
}

#[test]
fn spline_config_validates_bounds() {
    check_float(
        "spline.noise_floor_vp",
        |c| &mut c.spline.noise_floor_vp,
        true,
    );
    check_float("spline.tenor_smooth", |c| &mut c.spline.tenor_smooth, true);
    check_float(
        "spline.density_smooth",
        |c| &mut c.spline.density_smooth,
        true,
    );
    check_float(
        "spline.anchor_weight",
        |c| &mut c.spline.anchor_weight,
        true,
    );
    check_float("spline.solver_tol", |c| &mut c.spline.solver_tol, false);

    let mut cfg = FitConfig::default();
    cfg.spline.left_tail_alpha = Some(1.0 + f64::EPSILON);
    cfg.spline.right_tail_lambda = Some(0.5);
    cfg.spline.max_cal_refinements = 0;
    cfg.validate().unwrap();
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        cfg.spline.left_tail_alpha = Some(value);
        assert_invalid_config(&cfg, "spline.left_tail_alpha");
        cfg.spline.left_tail_alpha = None;
        cfg.spline.right_tail_lambda = Some(value);
        assert_invalid_config(&cfg, "spline.right_tail_lambda");
        cfg.spline.right_tail_lambda = None;
    }
}

#[test]
fn config_errors_reach_the_caller() {
    let chain = load_fixture("syn_american_discrete_div");
    let check = |cfg: &FitConfig, nested: unfold_core::Result<()>| {
        let expected = nested.unwrap_err();
        for err in [
            Engine::new(cfg.clone()).unwrap_err(),
            unfold_with(&chain, cfg).unwrap_err(),
        ] {
            assert_eq!(err.kind(), ErrorKind::InvalidInput);
            assert_eq!(err.message(), expected.message());
        }
        println!("{expected}");
    };

    let mut cfg = FitConfig::default();
    cfg.carry.max_rate = 0.0;
    check(&cfg, cfg.carry.validate());

    let mut cfg = FitConfig::default();
    cfg.american.max_iterations = 0;
    check(&cfg, cfg.american.validate());

    let mut cfg = FitConfig::default();
    cfg.spline.noise_floor_vp = -1.0;
    check(&cfg, cfg.spline.validate());
}

#[test]
fn config_defaults_are_valid() {
    let cfg = FitConfig::default();
    cfg.validate().unwrap();
    assert!(!cfg.carry.allow_negative_rates);
    assert_eq!(cfg.carry.max_rate, 0.15);
    assert_eq!(cfg.american.max_iterations, 60);
    assert_eq!(cfg.american.tolerance_ticks, 0.1);
    assert_eq!(cfg.american.min_tree_steps, 75);
    assert_eq!(cfg.spline.max_intervals, 48);
    assert!(cfg.run_audit);
}

#[test]
fn config_overrides_reach_the_fit() -> Result<()> {
    let chain = load_fixture("syn_american_discrete_div");
    let cfg = FitConfig {
        carry: CarryConfig {
            allow_negative_rates: true,
            max_rate: 0.025,
        },
        american: AmericanConfig {
            // Both selection and the cash refit need a pair of updates.
            max_iterations: 4,
            tolerance_ticks: f64::MAX,
            ..AmericanConfig::default()
        },
        ..FitConfig::default()
    };
    let fit = unfold_with(&chain, &cfg)?;
    assert_eq!(fit.diagnostics.american_iterations, 4);
    let rates = fit.surface.carry().zero_rates().unwrap();
    assert!(rates.iter().all(|&r| r <= 0.025 + 1e-8));
    // Verify `allow_negative_rates` reaches the solver on a negative-rate book.
    let neg_quotes = [90., 95., 100., 105., 110.]
        .into_iter()
        .flat_map(|k| {
            let d = (0.02_f64 * 0.5).exp();
            let f = 100. / d;
            let call = 100. * reference_call(k / f, 0.2_f64.powi(2) * 0.5);
            let put = call - d * (f - k);
            [
                Quote::call(k, call - 0.01, call + 0.01),
                Quote::put(k, put - 0.01, put + 0.01),
            ]
        })
        .collect();
    let neg_chain = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![ExpiryQuotes::new(0.5, neg_quotes)],
    );
    let clamped = unfold(&neg_chain)?;
    assert!(clamped.surface.carry().zero_rates().unwrap()[0] >= -1e-8);
    let allowed = unfold_with(&neg_chain, &cfg)?;
    assert!(allowed.surface.carry().zero_rates().unwrap()[0] < -0.01);

    // A higher noise floor should soften a small bump in a tight book.
    let tick = 0.001;
    let quotes = (0..=12)
        .map(|i| {
            let k = 100.0 + 5.0 * f64::from(i);
            let bump = if k == 110.0 { 0.04 } else { 0.0 };
            let mid = 100.0 * reference_call(k / 100.0, 0.04) + bump;
            Quote::call(k, mid - tick, mid + tick)
        })
        .collect();
    let tight = european_futures_chain(100.0, tick, quotes);
    let price = |noise_floor_vp| -> Result<f64> {
        let cfg = FitConfig {
            spline: SplineConfig {
                noise_floor_vp,
                ..Default::default()
            },
            ..Default::default()
        };
        let fit = unfold_with(&tight, &cfg)?;
        assert!(fit.audit.unwrap().passed);
        fit.surface.expiry(0).unwrap().price(Call, 110.0)
    };
    assert!(price(0.0)? > price(0.1)? + tick);
    Ok(())
}

#[test]
fn config_counts_and_tolerances_validate_bounds() {
    check_float(
        "american.tolerance_ticks",
        |c| &mut c.american.tolerance_ticks,
        false,
    );
    check_float("carry.max_rate", |c| &mut c.carry.max_rate, false);
    let mut cfg = FitConfig::default();
    cfg.american.max_iterations = 1;
    cfg.american.min_tree_steps = 2;
    cfg.spline.max_intervals = 8;
    cfg.american.tolerance_ticks = f64::MIN_POSITIVE;
    cfg.validate().unwrap();
    for n in [0, usize::MAX] {
        cfg.american.max_iterations = n;
        assert_invalid_config(&cfg, "american.max_iterations");
    }
    cfg.american.max_iterations = 1;
    cfg.american.min_tree_steps = 4_096;
    cfg.validate().unwrap();
    for n in [1, 4_097, usize::MAX] {
        cfg.american.min_tree_steps = n;
        assert_invalid_config(&cfg, "american.min_tree_steps");
    }
    cfg.american.min_tree_steps = 2;
    cfg.spline.max_intervals = 4_096;
    cfg.validate().unwrap();
    for n in [7, 4_097, usize::MAX] {
        cfg.spline.max_intervals = n;
        assert_invalid_config(&cfg, "spline.max_intervals");
    }
}

#[test]
fn invalid_quotes_are_rejected_at_original_input_location() {
    let mut chain = load_fixture("syn_american_discrete_div");
    chain.expiries.reverse();
    unfold(&chain).unwrap();
    for (bid, ask) in [
        (None, None),
        (Some(f64::NAN), Some(1.0)),
        (Some(1.0), Some(f64::INFINITY)),
        (Some(-1.0), None),
        (Some(0.0), Some(1.0)),
        (None, Some(0.0)),
        (Some(1.1), Some(1.0)),
    ] {
        let q = &mut chain.expiries[1].quotes[2];
        q.bid = bid;
        q.ask = ask;
        let err = unfold(&chain).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        assert!(err.message().contains("expiries[1].quotes[2]"));
    }
    for bad in [f64::NAN, f64::INFINITY, -1.0, 0.0] {
        let mut c = load_fixture("ext_bimodal_event");
        c.expiries[0].quotes[0].tick = Some(bad);
        assert_eq!(c.validate().unwrap_err().kind(), ErrorKind::InvalidInput);
        c.expiries[0].quotes[0].tick = None;
        c.expiries[0].quotes[0].strike = bad;
        assert_eq!(c.validate().unwrap_err().kind(), ErrorKind::InvalidInput);
    }
}

#[test]
fn expiry_and_contract_uniqueness_is_enforced() {
    let base = load_fixture("syn_crypto_inverse_pure");
    let reject =
        |c: OptionChain| assert_eq!(c.validate().unwrap_err().kind(), ErrorKind::InvalidInput);
    for t in [
        0.0,
        f64::NAN,
        base.expiries[0].maturity,
        base.expiries[0].maturity + 5e-13,
    ] {
        let mut c = base.clone();
        c.expiries[1].maturity = t;
        reject(c);
    }
    for label in [Some(" ".into()), base.expiries[0].label.clone()] {
        let mut c = base.clone();
        c.expiries[1].label = label;
        reject(c);
    }
    let mut c = base.clone();
    c.expiries[1].public_forward = Some(f64::NAN);
    reject(c);
    let mut c = base.clone();
    c.expiries[1].quotes.clear();
    reject(c);
    let mut c = base;
    let mut quote = c.expiries[0].quotes[0].clone();
    quote.label = Some("different label".into());
    c.expiries[0].quotes.push(quote);
    reject(c);
}

#[test]
fn explicit_bid_ask_prices_round_trip_through_json() {
    let mut q = Quote::call(100.0, 1.0, 1.0);
    q.tick = Some(0.005);
    let c = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![ExpiryQuotes::new(
            0.5,
            vec![
                q,
                Quote::put(100.0, 1.0, 1.1),
                Quote::bid_only(OptionKind::Put, 105.0, 5.0),
                Quote::ask_only(OptionKind::Call, 105.0, 0.2),
            ],
        )],
    );
    c.validate().unwrap();
    let json = serde_json::to_value(&c).unwrap();
    let quotes = &json["expiries"][0]["quotes"];
    assert_eq!(quotes[0]["kind"], "call");
    assert_eq!(quotes[1]["kind"], "put");
    assert!(quotes[2]["ask"].is_null());
    assert!(quotes[3]["bid"].is_null());
    let restored: OptionChain = serde_json::from_value(json).unwrap();
    assert_eq!(restored.expiries, c.expiries);
}

#[test]
fn unlabelled_expiries_and_inherited_ticks_preserve_fit() {
    let base = load_fixture("syn_american_discrete_div");
    let mut c = base.clone();
    for e in &mut c.expiries {
        e.label = None;
        for q in &mut e.quotes {
            q.tick = Some(base.tick);
        }
    }
    c.tick = 10.0 * base.tick;
    let (orig, out) = assert_same_fit(&base, &c);
    assert_eq!(orig.audit, out.audit);
    assert!(out.surface.expiries().all(|e| e.label().is_none()));
    assert!(out.audit.unwrap().passed);

    // Even an unmatched expiry contributes to the chain-wide tick floor,
    // while a smaller unused default does not until a quote inherits it.
    let refined_tick = 0.5 * base.tick;
    let smaller_default = 0.4 * base.tick;
    c.tick = smaller_default;
    c.expiries[1].maturity *= 0.5;
    c.expiries[1].quotes.last_mut().unwrap().tick = Some(refined_tick);
    let calendar_tol = |input: &OptionChain| {
        audit_surface(&out.surface, Some(input), 1e-6, 0.0)
            .unwrap()
            .american_calendar
            .unwrap()
    };
    let calendar = calendar_tol(&c);
    assert!(calendar.checked_pairs > 0);
    assert!(0.75 * smaller_default > 2e-5 * out.surface.carry().spot().unwrap());
    assert_eq!(calendar.tolerance, 0.75 * refined_tick);

    c.expiries[1].quotes.last_mut().unwrap().tick = None;
    assert_eq!(calendar_tol(&c).tolerance, 0.75 * smaller_default);
}

#[test]
fn engine_rejects_inactive_and_incompatible_anchors() {
    let chain = load_fixture("ext_bimodal_event");
    let anchor = unfold(&chain).unwrap().surface;
    let err = Engine::default().fit_anchored(&chain, &anchor).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    let mut cfg = FitConfig::default();
    cfg.spline.anchor_weight = 1.0;
    let engine = Engine::new(cfg).unwrap();
    engine.fit_anchored(&chain, &anchor).unwrap();
    let futures = load_fixture("syn_futures_style_margin");
    let err = engine.fit_anchored(&futures, &anchor).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
}

#[test]
fn skipped_audit_returns_none() {
    let base = load_fixture("ext_bimodal_event");
    let cfg = FitConfig {
        run_audit: false,
        ..FitConfig::default()
    };
    let out = unfold_with(&base, &cfg).expect("fit with run_audit=false");
    assert!(out.audit.is_none());
}

#[test]
fn json_does_not_turn_an_invalid_bid_into_an_ask_only_quote() {
    let mut quote = Quote::ask_only(Call, 100.0, 1.1);
    assert!(serde_json::to_string(&quote).is_ok());
    quote.bid = Some(f64::NAN);
    assert!(serde_json::to_string(&quote).is_err());
}

#[test]
fn quote_fit_tolerates_rounding_but_requires_matching_spreads() -> Result<()> {
    let mut chain = load_fixture("ext_bimodal_event");
    chain.expiries.truncate(1);
    chain.expiries[0].maturity = 90.0 / 365.0;
    let fit = unfold(&chain)?;
    chain.expiries[0].maturity = 90.0 * (1.0 / 365.0);
    assert_eq!(
        score_quotes(&fit.surface, &chain, 1e-4)?,
        fit.diagnostics.quote_fit
    );

    chain.expiries[0].maturity = 91.0 / 365.0;
    let err = score_quotes(&fit.surface, &chain, 1e-4).expect_err("different maturity");
    assert_eq!(err.kind(), ErrorKind::InsufficientQuotes);
    Ok(())
}

#[test]
fn expiry_access_uses_fitted_order_and_exact_labels() {
    let mut chain = load_fixture("syn_crypto_inverse_pure");
    chain.expiries[0].label = Some("Z".into());
    chain.expiries[1].label = None;
    chain.expiries[2].label = Some("A".into());
    chain.expiries.reverse();
    let surface = unfold(&chain).unwrap().surface;

    let mut expiries = surface.expiries();
    assert_eq!(expiries.len(), 3);
    let first: Expiry<'_> = expiries.next().unwrap();
    assert_eq!(first.label(), Some("Z"));
    assert_eq!(first.maturity(), chain.expiries[2].maturity);
    assert_eq!(expiries.next_back().unwrap().label(), Some("A"));
    assert_eq!(expiries.len(), 1);
    assert_eq!(expiries.next().unwrap().label(), None);
    assert!(expiries.next().is_none());

    assert_eq!(surface.expiry(0).unwrap().forward(), first.forward());
    assert_eq!(surface.expiry(1).unwrap().label(), None);
    let last = surface.expiry_by_label("A").unwrap();
    assert_eq!(last.maturity(), chain.expiries[0].maturity);
    assert_eq!(last.forward(), surface.expiry(2).unwrap().forward());
    assert!(surface.expiry(3).is_none());
    assert!(surface.expiry(usize::MAX).is_none());
    for label in ["", "a", " A", "missing"] {
        assert!(surface.expiry_by_label(label).is_none());
    }
}

#[test]
fn duplicate_labels_across_expiries_preserve_american_premiums() {
    let chain = load_fixture("syn_american_discrete_div");
    let mut changed = chain.clone();
    let label = "AMDIV-2028-06-16-150.3-P";
    let short = changed
        .expiries
        .iter_mut()
        .flat_map(|e| &mut e.quotes)
        .find(|q| q.label.as_deref() == Some("AMDIV-2026-12-24-101.8-P"))
        .unwrap();
    short.label = Some(label.into());
    assert_eq!(
        changed
            .expiries
            .iter()
            .flat_map(|e| &e.quotes)
            .filter(|q| q.label.as_deref() == Some(label))
            .count(),
        2
    );
    assert_same_fit(&chain, &changed);
}

#[test]
fn missing_labels_keep_outliers_local_to_the_quote() {
    let chain = load_fixture("syn_dirty_parity_and_poison");
    let mut changed = chain.clone();
    for row in changed.expiries.iter_mut().flat_map(|e| &mut e.quotes) {
        row.label = None;
    }
    assert_same_fit(&chain, &changed);
}

#[test]
fn published_forward_is_rejected_on_linear_spot() {
    let mut chain = load_fixture("ext_bimodal_event");
    chain.expiries[0].public_forward = Some(100.0);
    assert_eq!(
        chain.validate().unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn minimal_json_parses_without_optional_fields() {
    let json = r#"{
        "spec": {"exercise":"european","underlying":"spot","settlement":"linear"},
        "tick":0.01,
        "expiries":[{"maturity":0.25,"quotes":[{"strike":100,"kind":"put","ask":2.0}]}]
    }"#;
    let chain: OptionChain = serde_json::from_str(json).unwrap();
    chain.validate().unwrap();
    assert_eq!(chain.spec.premium_style(), Upfront);
    assert_eq!(
        chain.expiries[0].quotes[0],
        Quote::ask_only(OptionKind::Put, 100.0, 2.0)
    );
    let typo = json.replace("ask", "asks");
    assert!(serde_json::from_str::<OptionChain>(&typo).is_err());
}

#[test]
fn bid_and_ask_presence_is_independent_of_option_kind() {
    assert!(Quote::call(100.0, 1.0, 1.1).has_bid_and_ask());
    assert!(Quote::put(100.0, 1.0, 1.1).has_bid_and_ask());
    for kind in [OptionKind::Call, OptionKind::Put] {
        assert!(!Quote::bid_only(kind, 100.0, 1.0).has_bid_and_ask());
        assert!(!Quote::ask_only(kind, 100.0, 1.1).has_bid_and_ask());
    }
}

#[test]
fn contract_spec_validates_all_combinations() {
    let check = |exercise, underlying, settlement, premium_style| {
        let terms = (exercise, underlying, settlement, premium_style);
        let supported = matches!(
            terms,
            (_, Spot, Linear, Upfront)
                | (European, Spot, Inverse, Upfront)
                | (_, Futures, Linear, _)
        );
        let json = serde_json::json!({
            "exercise": exercise,
            "underlying": underlying,
            "settlement": settlement,
            "premium_style": premium_style,
        });
        let built = ContractSpec::try_new(exercise, underlying, settlement, premium_style);
        let parsed = serde_json::from_value::<ContractSpec>(json.clone());
        assert_eq!(built.is_ok(), supported, "{terms:?}");
        assert_eq!(parsed.is_ok(), supported, "{terms:?}");
        if supported {
            let spec = built.unwrap();
            assert_eq!(spec, parsed.unwrap());
            assert_eq!(serde_json::to_value(spec).unwrap(), json);
            assert_eq!(
                (
                    spec.exercise(),
                    spec.underlying(),
                    spec.settlement(),
                    spec.premium_style()
                ),
                terms
            );
        } else {
            let err = built.unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidInput);
        }
        println!("{terms:?} supported={supported}");
    };

    for exercise in [European, American] {
        for underlying in [Spot, Futures] {
            for settlement in [Linear, Inverse] {
                for premium_style in [Upfront, FuturesStyle] {
                    check(exercise, underlying, settlement, premium_style);
                }
            }
        }
    }
}

#[test]
fn contract_spec_constructors_set_expected_fields() {
    for exercise in [European, American] {
        assert_eq!(
            ContractSpec::linear_spot(exercise),
            ContractSpec::try_new(exercise, Spot, Linear, Upfront).unwrap()
        );
        for premium in [Upfront, FuturesStyle] {
            assert_eq!(
                ContractSpec::linear_futures(exercise, premium),
                ContractSpec::try_new(exercise, Futures, Linear, premium).unwrap()
            );
        }
    }
    assert_eq!(
        ContractSpec::inverse_spot(),
        ContractSpec::try_new(European, Spot, Inverse, Upfront).unwrap()
    );
    assert_eq!(ContractSpec::default(), ContractSpec::linear_spot(European));
}

#[test]
fn contract_spec_is_checked_when_reading_a_chain() {
    let mut chain = serde_json::to_value(OptionChain::new(
        ContractSpec::inverse_spot(),
        0.01,
        vec![ExpiryQuotes::new(0.25, vec![Quote::call(100.0, 0.1, 0.2)])],
    ))
    .unwrap();
    serde_json::from_value::<OptionChain>(chain.clone()).unwrap();
    chain["spec"]["exercise"] = "american".into();
    assert!(serde_json::from_value::<OptionChain>(chain).is_err());
}

#[test]
fn contract_spec_rejects_obsolete_quote_policy() {
    let mut spec = serde_json::to_value(ContractSpec::linear_spot(European)).unwrap();
    assert!(spec.get("quote_side").is_none());
    spec["quote_side"] = "otm".into();
    assert!(serde_json::from_value::<ContractSpec>(spec).is_err());
}
