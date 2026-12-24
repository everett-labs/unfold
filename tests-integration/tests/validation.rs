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

//! Input/config validation, contract boundary, and regression tests for `unfold-core`.

use std::fs;
use std::path::Path;
use std::time::Duration;

use approx::abs_diff_eq;
use approx::assert_abs_diff_eq;
use approx::assert_abs_diff_ne;
use serde::Deserialize;
use tests_integration::reference_call;
use unfold_core::AuditReport;
use unfold_core::CarryPoint;
use unfold_core::CarryQuery;
use unfold_core::CarrySource;
use unfold_core::ContractSpec;
use unfold_core::Diagnostics;
use unfold_core::DividendPolicy;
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
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::QuoteSelection;
use unfold_core::Result;
use unfold_core::SettlementKind::Inverse;
use unfold_core::SettlementKind::Linear;
use unfold_core::SolverStatus;
use unfold_core::Surface;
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

#[derive(Deserialize)]
struct FixtureInputOnly {
    input: OptionChain,
}

fn load_fixture(name: &str) -> OptionChain {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("fixtures")
        .join(format!("{}.json", name.to_ascii_lowercase()));
    let raw = fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {p:?}: {e}"));
    let fx: FixtureInputOnly = serde_json::from_str(&raw).expect("parse fixture");
    fx.input
}

#[test]
fn test_fixture_bid_ask_prices_survive_import() {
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
fn test_reversed_expiries_preserve_forwards_and_prices() -> Result<()> {
    let mut chain = load_fixture("SYN_AMERICAN_DISCRETE_DIV");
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
fn test_mixed_ticks_in_quote_fit() -> Result<()> {
    let mut chain = load_fixture("EXT_BIMODAL_EVENT");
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
fn test_american_batch_preserves_order_and_repeated_contracts() -> Result<()> {
    let chain = load_fixture("SYN_AMERICAN_DISCRETE_DIV");
    let surface = unfold(&chain)?.surface;
    let contracts = [(Put, 105.0), (Call, 90.0), (Call, 105.0), (Put, 105.0)];
    for expiry in surface.expiries() {
        let prices = expiry.prices(&contracts)?;
        assert_eq!(prices.len(), contracts.len());
        assert!(expiry.prices(&[])?.is_empty());
        for ((kind, k), price) in contracts.into_iter().zip(prices) {
            assert_eq!(price, expiry.price(kind, k)?);
            let european = expiry.european_price(kind, k)?;
            assert!(price >= european);
            assert_eq!(price - european, expiry.early_exercise_premium(kind, k)?);
        }
    }
    Ok(())
}

#[test]
fn price_queries_validate_strikes_before_exercise_adjustments() -> Result<()> {
    for name in ["EXT_BIMODAL_EVENT", "SYN_AMERICAN_DISCRETE_DIV"] {
        let fit = unfold(&load_fixture(name))?;
        let expiry = fit.surface.expiry(0).expect("first fitted expiry");
        for k in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_invalid_query(expiry.price(Put, k));
            assert_invalid_query(expiry.european_price(Call, k));
            assert_invalid_query(expiry.early_exercise_premium(Put, k));
        }

        let scale = expiry.prepaid_forward().expect("upfront linear contract");
        assert_eq!(expiry.european_price(Call, 0.0)?, scale);
        assert_eq!(expiry.price(Put, 0.0)?, 0.0);

        let f = expiry.forward();
        let batch = [(Call, f), (Put, f), (Call, f)];
        assert_eq!(expiry.prices(&batch)?.len(), batch.len());
        for (index, strike) in [(1, -1.0), (2, f64::NAN)] {
            let mut invalid = batch;
            invalid[index].1 = strike;
            assert_invalid_query(expiry.prices(&invalid));
        }

        // Batch pricing promises the zero-based index of the first invalid contract.
        let invalid = [(Call, f), (Put, -1.0), (Call, f64::NAN)];
        let err = expiry.prices(&invalid).expect_err("invalid strikes");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        assert!(err.message().contains("contracts[1]"), "{err}");
    }
    Ok(())
}

#[track_caller]
fn assert_invalid_query<T: std::fmt::Debug>(query: Result<T>) {
    let err = query.expect_err("invalid query input");
    assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
}

#[test]
fn pricer_validates_the_active_strike_coordinate() -> Result<()> {
    let fit = unfold(&load_fixture("SYN_AMERICAN_DISCRETE_DIV"))?;
    let expiry = fit.surface.expiry(0).expect("first fitted expiry");
    let p = expiry.pricer();
    let norm = p.normalized();
    let log = p.log_moneyness();

    assert_eq!(norm.european_price(Call, 0.0)?, 1.0);
    assert_invalid_query(norm.price(Put, -1.0));
    assert_invalid_query(norm.early_exercise_premium(Call, f64::NAN));
    assert_eq!(log.price(Call, 0.0)?, norm.price(Call, 1.0)?);
    assert_eq!(log.price(Put, -1.0)?, norm.price(Put, (-1.0_f64).exp())?);
    // The ratio is finite, but converting it to a strike for the tree overflows.
    assert_invalid_query(norm.price(Put, f64::MAX));
    assert_invalid_query(log.early_exercise_premium(Call, 709.0));
    // Both finite endpoints map outside the representable positive range of K/F.
    for x in [-750.0, 710.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert_invalid_query(log.european_price(Call, x));
        assert_invalid_query(log.prices(&[(Call, -1.0), (Put, x)]));
    }
    Ok(())
}

#[test]
fn pricer_inherits_fit_steps_and_overrides_only_its_own_tree() -> Result<()> {
    const VIEW_TOL: f64 = 1e-11;

    // A published forward and unpaired OTM quotes keep carry independent of
    // the tree. Reprice the ITM side, where early exercise matters more.
    let quotes = vec![
        Quote::put(90.0, 0.70, 0.72),
        Quote::put(95.0, 1.88, 1.90),
        Quote::call(105.0, 2.05, 2.07),
        Quote::call(110.0, 0.94, 0.96),
    ];
    let mut slice = ExpiryQuotes::new(0.05, quotes);
    slice.public_forward = Some(100.0);
    let chain = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        0.01,
        vec![slice],
    );
    let mut cfg = FitConfig::default();
    cfg.american.min_tree_steps = 2;
    let fit = unfold_with(&chain, &cfg)?;
    let expiry = fit.surface.expiry(0).expect("coarse fit");
    let contracts = [(Call, 90.0), (Put, 110.0)];
    let original = expiry.prices(&contracts)?;
    let inherited = expiry.pricer().with_min_tree_steps(2)?;
    assert_eq!(original, inherited.prices(&contracts)?);

    cfg.american.min_tree_steps = 300;
    let fine = unfold_with(&chain, &cfg)?;
    let reference = fine
        .surface
        .expiry(0)
        .expect("fine fit")
        .prices(&contracts)?;
    let pricer = expiry.pricer().with_min_tree_steps(300)?;
    let norm = pricer.normalized();
    let log = pricer.log_moneyness();
    let refined_log = expiry.pricer().log_moneyness().with_min_tree_steps(300)?;
    let (kind, k) = contracts[0];
    let x = k / expiry.forward();
    assert_abs_diff_eq!(
        norm.price(kind, x)?,
        log.price(kind, x.ln())?,
        epsilon = VIEW_TOL
    );
    let repriced = pricer.prices(&contracts)?;
    // Refitting also adjusts the spline, so allow a tenth of a tick.
    assert_abs_diff_eq!(repriced, reference, epsilon = chain.tick / 10.0);
    let scale = expiry.prepaid_forward().expect("upfront futures contract");
    for (i, (kind, k)) in contracts.into_iter().enumerate() {
        let price = repriced[i];
        let coarse_error = (original[i] - reference[i]).abs();
        let refined_error = (price - reference[i]).abs();
        assert!(refined_error < coarse_error, "{kind:?} K={k}");
        let x = k / expiry.forward();
        assert_abs_diff_eq!(norm.price(kind, x)?, price / scale, epsilon = VIEW_TOL);
        assert_abs_diff_eq!(log.price(kind, x.ln())?, price / scale, epsilon = VIEW_TOL);
        let european = expiry.european_price(kind, k)?;
        assert_eq!(pricer.european_price(kind, k)?, european);
        assert_eq!(pricer.price(kind, k)?, price);
        let premium = pricer.early_exercise_premium(kind, k)?;
        assert_eq!(premium, price - european);
        assert!(premium > 0.0);
        assert_abs_diff_eq!(
            refined_log.early_exercise_premium(kind, x.ln())?,
            premium / scale,
            epsilon = VIEW_TOL
        );
        let iv = expiry.iv(k)?.expect("active strike has a strict IV");
        let call = reference_call(x, iv * iv * expiry.maturity());
        let normalized = match kind {
            Call => call,
            Put => call + x - 1.0,
        };
        let black = scale * normalized;
        assert_abs_diff_eq!(european, black, epsilon = 1e-8);
    }
    assert_eq!(expiry.prices(&contracts)?, original);
    for steps in [0, 1, usize::MAX] {
        let error = expiry.pricer().with_min_tree_steps(steps).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
    Ok(())
}

#[test]
fn normalized_pricing_uses_contract_specific_premium_units() -> Result<()> {
    for name in [
        "ext_bimodal_event",
        "syn_american_discrete_div",
        "ext_limit_up_fut",
        "syn_futures_style_margin",
        "syn_crypto_inverse_pure",
    ] {
        let chain = load_fixture(name);
        let fit = unfold(&chain)?;
        for expiry in fit.surface.expiries() {
            let f = expiry.forward();
            let scale = if chain.spec.is_inverse() {
                1.0
            } else if chain.spec.is_futures_style_margin() {
                f
            } else {
                f * expiry.discount_factor().expect("upfront linear discount")
            };
            let p = expiry.pricer();
            let norm = p.normalized();
            let log = p.log_moneyness();
            let switched = log.normalized();
            for (kind, x) in [(Call, 0.9_f64), (Call, 1.0), (Put, 1.05)] {
                let k = x * f;
                let price = p.price(kind, k)? / scale;
                let european = p.european_price(kind, k)? / scale;
                let premium = p.early_exercise_premium(kind, k)? / scale;
                assert_eq!(switched.price(kind, x)?, norm.price(kind, x)?);
                for (view, value) in [(&norm, x), (&log, x.ln())] {
                    assert!(
                        abs_diff_eq!(view.price(kind, value)?, price, epsilon = 1e-10),
                        "{name}"
                    );
                    assert_abs_diff_eq!(
                        view.european_price(kind, value)?,
                        european,
                        epsilon = 1e-10
                    );
                    assert_abs_diff_eq!(
                        view.early_exercise_premium(kind, value)?,
                        premium,
                        epsilon = 1e-10
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn normalized_batches_preserve_tree_overrides_and_contract_order() -> Result<()> {
    const VIEW_TOL: f64 = 1e-11;

    let fit = unfold(&load_fixture("syn_american_discrete_div"))?;
    let expiry = fit
        .surface
        .expiry_by_label("2027-01-29")
        .expect("listed expiry");
    let scale = expiry.prepaid_forward().expect("linear spot contract");
    let contracts = [(Put, 105.0), (Call, 95.0), (Put, 105.0)];
    let ratios = contracts.map(|(kind, k)| (kind, k / expiry.forward()));
    let logs = ratios.map(|(kind, x)| (kind, x.ln()));
    let original = expiry.prices(&contracts)?;
    let coarse = expiry.pricer().with_min_tree_steps(2)?;
    let expected: Vec<_> = coarse
        .prices(&contracts)?
        .into_iter()
        .map(|price| price / scale)
        .collect();
    // The call must distinguish the trees at the precision used for the views.
    let original_call = original[1] / scale;
    assert!(expected[1].is_finite() && original_call.is_finite());
    assert_abs_diff_ne!(expected[1], original_call, epsilon = VIEW_TOL);
    assert_abs_diff_eq!(
        coarse.normalized().prices(&ratios)?,
        expected,
        epsilon = VIEW_TOL
    );
    assert_abs_diff_eq!(
        coarse.log_moneyness().prices(&logs)?,
        expected,
        epsilon = VIEW_TOL
    );
    assert_eq!(expiry.prices(&contracts)?, original);
    Ok(())
}

#[test]
fn european_contracts_have_zero_exercise_premium() -> Result<()> {
    for name in [
        "EXT_BIMODAL_EVENT",
        "SYN_CRYPTO_INVERSE_PURE",
        "SYN_FUTURES_STYLE_MARGIN",
    ] {
        let fit = unfold(&load_fixture(name))?;
        for expiry in fit.surface.expiries() {
            let k = expiry.forward();
            let contracts = [(Call, k), (Put, k)];
            let pricer = expiry.pricer().with_min_tree_steps(300)?;
            assert_eq!(pricer.prices(&contracts)?, expiry.prices(&contracts)?);
            for (kind, k) in contracts {
                assert_eq!(expiry.price(kind, k)?, expiry.european_price(kind, k)?);
                assert_eq!(expiry.early_exercise_premium(kind, k)?, 0.0);
            }
        }
    }
    Ok(())
}

#[test]
fn low_inverse_call_does_not_displace_clean_neighbours() -> Result<()> {
    let clean = load_fixture("SYN_CRYPTO_INVERSE_PURE");
    let mut poisoned = clean.clone();
    let target = poisoned.expiries[1]
        .quotes
        .iter_mut()
        .find(|q| q.kind == Call && q.strike == 51_000.0)
        .unwrap();
    let tick = target.tick.unwrap_or(clean.tick);
    let low = 0.55 * (target.bid.unwrap() + target.ask.unwrap()) / 2.0;
    target.bid = Some(low - tick);
    target.ask = Some(low + tick);

    let fit = unfold(&poisoned)?;
    assert!(fit.audit.as_ref().is_some_and(|a| a.passed));
    let expiry = fit.surface.expiry(1).unwrap();
    for quote in &clean.expiries[1].quotes {
        let price = expiry.price(quote.kind, quote.strike)?;
        let tick = quote.tick.unwrap_or(clean.tick);
        let range = quote.bid.unwrap() - tick..=quote.ask.unwrap() + tick;
        assert!(
            range.contains(&price),
            "{quote:?}: {price} outside {range:?}"
        );
    }
    Ok(())
}

// Compare IVs in volatility points at 31 fixed clean strikes, even when carry moves.
fn iv_shifts(clean: Expiry<'_>, before: Expiry<'_>, after: Expiry<'_>) -> Result<(f64, f64)> {
    let width = clean.atm_total_variance().unwrap().sqrt();
    assert!(width.is_finite() && width > 0.0);
    let mut shifts = [0.0; 31];
    for (i, step) in (-15..=15).enumerate() {
        let k = clean.forward() * (f64::from(step) * width / 10.0).exp();
        shifts[i] = 100.0 * (after.iv(k)?.unwrap() - before.iv(k)?.unwrap()).abs();
        assert!(shifts[i].is_finite());
    }
    shifts.sort_by(f64::total_cmp);
    Ok((shifts[15], shifts[30]))
}

fn audited_surface(chain: &OptionChain) -> Result<Surface> {
    let fit = unfold(chain)?;
    assert!(fit.audit.as_ref().is_some_and(|a| a.passed));
    Ok(fit.surface)
}

#[test]
fn an_isolated_high_inverse_quote_stays_local_across_expiries() -> Result<()> {
    let input = load_fixture("SYN_CRYPTO_INVERSE_PURE");
    let base = audited_surface(&input)?;
    // Hold carry fixed in the second run to isolate the spline's response.
    let mut pinned = input.clone();
    assert_eq!(pinned.expiries.len(), base.carry().forwards().len());
    for (slice, &f) in pinned.expiries.iter_mut().zip(base.carry().forwards()) {
        slice.public_forward = Some(f);
    }
    for (chain, clean, fixed) in [
        (&input, base, false),
        (&pinned, audited_surface(&pinned)?, true),
    ] {
        for (kind, strike) in [(Put, 46_000.0), (Call, 53_500.0)] {
            let mut removed = chain.clone();
            let quotes = &mut removed.expiries[1].quotes;
            let i = quotes
                .iter()
                .position(|q| q.kind == kind && q.strike == strike)
                .unwrap();
            let q = quotes.remove(i);
            let without = audited_surface(&removed)?;
            let tick = q.tick.unwrap_or(chain.tick);
            let mid = 1.45 * (q.bid.unwrap() + q.ask.unwrap()) / 2.0 + 3.0 * tick;
            let mut raised = chain.clone();
            raised.expiries[1].quotes[i].bid = Some(mid - tick);
            raised.expiries[1].quotes[i].ask = Some(mid + tick);
            let poisoned = audited_surface(&raised)?;
            let price = poisoned.expiry(1).unwrap().price(kind, strike)?;
            assert!(price < mid - tick);
            assert!((q.bid.unwrap() - tick..=q.ask.unwrap() + tick).contains(&price));

            // Score every untouched OTM contract, then just the affected expiry.
            let global = score_quotes(&poisoned, &removed, 0.0)?;
            removed.expiries = vec![removed.expiries.swap_remove(1)];
            let local = score_quotes(&poisoned, &removed, 0.0)?;
            assert_eq!(
                (global.n_evaluated_quotes, local.n_evaluated_quotes),
                (52, 22)
            );
            assert_eq!(global.within_one_tick_pct, 100.0);
            assert_eq!(local.within_one_tick_pct, 100.0);

            for j in 0..3 {
                let base = clean.expiry(j).unwrap();
                let fitted = poisoned.expiry(j).unwrap();
                let (vs_clean, _) = iv_shifts(base, base, fitted)?;
                let (vs_removed, _) = iv_shifts(base, without.expiry(j).unwrap(), fitted)?;
                let limit = if j == 1 { 0.05 } else { 0.01 };
                let removal_limit = if fixed { 0.001 } else { limit };
                assert!(
                    abs_diff_eq!(vs_clean, 0.0, epsilon = limit)
                        && abs_diff_eq!(vs_removed, 0.0, epsilon = removal_limit),
                    "{kind:?} K={strike}, fixed={fixed}, expiry {j}: {vs_clean} vp vs clean, {vs_removed} vp vs removal"
                );
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum QuoteChange {
    High,
    Low,
    Missing,
}

fn changed_chain(
    chain: &OptionChain,
    change: QuoteChange,
    legs: &[(OptionKind, f64)],
) -> OptionChain {
    let mut input = chain.clone();
    let quotes = &mut input.expiries[1].quotes;
    for &(kind, strike) in legs {
        let i = quotes
            .iter()
            .position(|q| (q.kind, q.strike) == (kind, strike))
            .unwrap();
        let q = &mut quotes[i];
        let mid = (q.bid.unwrap() + q.ask.unwrap()) / 2.0;
        let tick = q.tick.unwrap_or(chain.tick);
        let bad = match change {
            QuoteChange::High => 1.45 * mid + 3.0 * tick,
            QuoteChange::Low => 0.55 * mid,
            QuoteChange::Missing => {
                quotes.remove(i);
                continue;
            }
        };
        q.bid = Some(bad - tick);
        q.ask = Some(bad + tick);
    }
    input
}

fn check_carry(chain: &OptionChain, clean: &Surface, changed: &Surface) {
    let before = clean.expiry(1).unwrap();
    let after = changed.expiry(1).unwrap();
    let tolerance = 10.0 * chain.tick;
    assert_abs_diff_eq!(after.forward(), before.forward(), epsilon = tolerance);
    assert_abs_diff_eq!(
        after.discount_factor().unwrap(),
        before.discount_factor().unwrap(),
        epsilon = 0.001
    );
    if chain.spec.is_american() {
        let dividend = |s: &Surface| {
            let [event] = s.carry().dividends().unwrap() else {
                panic!("expected a single dividend");
            };
            assert_eq!(
                (event.earliest, event.latest),
                (chain.expiries[0].maturity, chain.expiries[1].maturity)
            );
            event.present_value
        };
        assert_abs_diff_eq!(dividend(changed), dividend(clean), epsilon = tolerance);
    }
}

fn check_quote_recovery(
    chain: &OptionChain,
    change: QuoteChange,
    legs: &[(OptionKind, f64)],
) -> Result<Surface> {
    let mut input = changed_chain(chain, change, legs);
    let surface = audited_surface(&input)?;

    input.expiries[1]
        .quotes
        .retain(|q| !legs.contains(&(q.kind, q.strike)));
    let global = score_quotes(&surface, &input, 1e-4)?;
    input.expiries = vec![input.expiries.swap_remove(1)];
    let local = score_quotes(&surface, &input, 1e-4)?;
    assert!(
        local.within_one_tick_pct >= 95.0 && global.within_one_tick_pct >= 95.0,
        "{change:?} {legs:?}: local {local:?}, global {global:?}"
    );

    // Require both original legs at each affected strike, including held-out calls.
    input.expiries[0] = chain.expiries[1].clone();
    input.expiries[0]
        .quotes
        .retain(|q| legs.iter().any(|&(_, k)| q.strike == k));
    let pairs = score_quotes(&surface, &input, 1e-4)?;
    assert_eq!(pairs.n_evaluated_quotes, 2 * legs.len());
    assert_eq!(
        pairs.within_one_tick_pct, 100.0,
        "{change:?} {legs:?}: {pairs:?}"
    );
    Ok(surface)
}

fn check_change(
    chain: &OptionChain,
    clean: &Surface,
    change: QuoteChange,
    legs: &[(OptionKind, f64)],
) -> Result<()> {
    let surface = check_quote_recovery(chain, change, legs)?;
    let before = clean.expiry(1).unwrap();
    let after = surface.expiry(1).unwrap();
    let (median, max) = iv_shifts(before, before, after)?;
    assert!(
        median <= 0.35 && max <= 1.25,
        "{change:?} {legs:?}: median {median} vp, max {max} vp"
    );
    check_carry(chain, clean, &surface);
    Ok(())
}

#[test]
fn missing_american_calls_preserve_the_dividend_and_remaining_quotes() -> Result<()> {
    let chain = load_fixture("SYN_AMERICAN_DISCRETE_DIV");
    let clean = audited_surface(&chain)?;
    let [dividend] = clean.carry().dividends().unwrap() else {
        panic!("expected one discrete dividend");
    };
    // This approximate independent check replaces the unconverged 0.39 snapshot.
    // Interpolate the strike where raw call and put mids
    // agree. Extrapolate the next window's forward drift back over the
    // payment window. Near-ATM exercise and quote rounding limit precision.
    let crossing = |book: &ExpiryQuotes| {
        let mid = |q: &Quote| Some(q.bid?.midpoint(q.ask?));
        let mut gaps = book
            .quotes
            .iter()
            .filter(|q| q.kind == Call)
            .filter_map(|call| {
                let put = book
                    .quotes
                    .iter()
                    .find(|q| q.kind == Put && q.strike == call.strike)?;
                Some((call.strike, mid(call)? - mid(put)?))
            })
            .collect::<Vec<_>>();
        gaps.sort_by(|a, b| a.0.total_cmp(&b.0));
        let &[(a, x), (b, y)] = gaps
            .windows(2)
            .find(|w| w[0].1 >= 0. && w[1].1 < 0.)
            .unwrap()
        else {
            unreachable!()
        };
        a + x * (b - a) / (x - y)
    };
    let [first, second, third, ..] = &chain.expiries[..] else {
        panic!("missing payment window")
    };
    let drift = (crossing(third) - crossing(second)) / (third.maturity - second.maturity);
    let implied = crossing(first) - crossing(second) + drift * (second.maturity - first.maturity);
    assert_abs_diff_eq!(dividend.estimated_cash, implied, epsilon = 3. * chain.tick);
    assert!((first.maturity..second.maturity).contains(&dividend.estimated_time));
    for strike in [101.5, 104.9, 108.5] {
        check_change(&chain, &clean, QuoteChange::Missing, &[(Call, strike)])?;
    }
    Ok(())
}

#[test]
fn bad_american_quotes_do_not_move_the_dividend_or_opposite_leg() -> Result<()> {
    use QuoteChange::High;
    use QuoteChange::Low;
    let chain = load_fixture("SYN_AMERICAN_DISCRETE_DIV");
    let clean = audited_surface(&chain)?;
    check_change(&chain, &clean, High, &[(Call, 101.5)])?;
    check_change(&chain, &clean, Low, &[(Put, 98.1)])?;
    check_change(&chain, &clean, High, &[(Put, 91.8), (Call, 104.9)])?;
    // Two calls bias parity in the same direction, so their errors cannot cancel.
    let raised = changed_chain(&chain, High, &[(Call, 101.5), (Call, 108.5)]);
    check_carry(&chain, &clean, &audited_surface(&raised)?);
    Ok(())
}

#[test]
fn adjacent_high_american_calls_cannot_displace_their_neighbours() -> Result<()> {
    let chain = load_fixture("SYN_AMERICAN_DISCRETE_DIV");
    check_quote_recovery(&chain, QuoteChange::High, &[(Call, 101.5), (Call, 104.9)])?;
    Ok(())
}

#[test]
fn upfront_american_fit_ignores_only_deep_itm_prices() -> Result<()> {
    // No call/put pairs: changing a price cannot move the published
    // forward through parity. Keep the strikes fixed across each edit.
    let tick = 0.01;
    let atm = 3.99;
    let response = |style, kind, k, quote_selection| -> Result<f64> {
        let price = |shift| {
            let bid = 5.65 + shift;
            let quote = if kind == Call {
                Quote::call
            } else {
                Quote::put
            };
            let quotes = vec![
                Quote::put(90., 0.69, 0.71),
                Quote::call(100., atm - tick, atm + tick),
                Quote::call(110., 0.94, 0.96),
                quote(k, bid, bid + tick),
            ];
            let mut expiry = ExpiryQuotes::new(0.25, quotes);
            expiry.public_forward = Some(100.);
            let spec = ContractSpec::linear_futures(American, style);
            let input = OptionChain::new(spec, tick, vec![expiry]);
            let config = FitConfig {
                quote_selection,
                ..Default::default()
            };
            let fit = unfold_with(&input, &config)?;
            assert!(fit.audit.unwrap().passed);
            let fitted = fit.surface.expiry(0).unwrap();
            assert_abs_diff_eq!(fitted.price(Call, 100.)?, atm, epsilon = 2. * tick);
            fitted.price(kind, k)
        };
        Ok(price(0.10)? - price(0.)?)
    };
    for (kind, near, deep) in [(Call, 97.01, 96.99), (Put, 102.99, 103.01)] {
        for style in [Upfront, FuturesStyle] {
            for strike in [near, deep] {
                let movement = |selection| response(style, kind, strike, selection);
                for selection in [QuoteSelection::All, QuoteSelection::ContractDefault] {
                    if style == Upfront && strike == deep {
                        assert_eq!(movement(selection)?, 0.);
                    } else {
                        assert_abs_diff_eq!(movement(selection)?, 0.10, epsilon = tick);
                    }
                }
                assert_eq!(movement(QuoteSelection::OtmOnly)?, 0.);
            }
        }
    }
    Ok(())
}

#[test]
fn lone_american_substitutes_must_respect_surviving_otm_quotes() -> Result<()> {
    let spec = ContractSpec::linear_futures(American, FuturesStyle);
    let fit_price = |quote_selection, kind, bid| -> Result<f64> {
        let cfg = FitConfig {
            quote_selection,
            ..Default::default()
        };
        let quotes = match kind {
            Put => vec![
                Quote::call(115.0, 1.0, 1.01),
                Quote::call(105.0, 3.0, 3.01),
                Quote::put(110.0, bid, bid + 0.01),
                // C108 alone would allow P110 at 13.50. C105 rules it out.
                Quote::call(108.0, 1.5, 4.0),
            ],
            Call => vec![
                Quote::put(85.0, 1.0, 1.01),
                Quote::put(95.0, 3.0, 3.01),
                Quote::call(90.0, bid, bid + 0.01),
            ],
        };
        let target = quotes[2].strike;
        let mut expiry = ExpiryQuotes::new(0.25, quotes);
        expiry.public_forward = Some(100.0);
        let input = OptionChain::new(spec, 0.01, vec![expiry]);
        let fit = unfold_with(&input, &cfg)?;
        assert!(fit.audit.unwrap().passed);
        let pricer = fit.surface.expiry(0).unwrap().pricer();
        for q in &input.expiries[0].quotes[..2] {
            let price = pricer.price(q.kind, q.strike)?;
            let range = q.bid.unwrap() - input.tick..=q.ask.unwrap() + input.tick;
            assert!(range.contains(&price), "{q:?} moved to {price}");
        }
        pricer.price(kind, target)
    };
    for quote_selection in [QuoteSelection::All, QuoteSelection::ContractDefault] {
        let price = |kind, bid| fit_price(quote_selection, kind, bid);
        // At zero rates the ITM side is worth its OTM opposite plus ten.
        for (kind, high) in [(Put, 13.50), (Call, 14.00)] {
            assert!(price(kind, 10.60)? > 10.61);
            assert!(price(kind, high)? < high);
            assert_abs_diff_eq!(price(kind, 11.50)?, 11.505, epsilon = 0.015);
            assert_abs_diff_eq!(price(kind, 11.75)?, 11.755, epsilon = 0.015);
        }
    }
    Ok(())
}

#[test]
fn bad_european_quotes_do_not_shift_the_forward_or_nearby_prices() -> Result<()> {
    use QuoteChange::High;
    use QuoteChange::Low;
    let chain = load_fixture("EXT_ULTRA_LOW_VOL");
    let clean = audited_surface(&chain)?;
    let check = |change, legs: &[_]| check_change(&chain, &clean, change, legs);
    for strike in [1.0926, 1.0966] {
        check(Low, &[(Put, strike)])?;
    }
    check(High, &[(Put, 1.0652), (Put, 1.0926), (Call, 1.1249)])?;
    check(Low, &[(Put, 1.0808), (Put, 1.0887), (Put, 1.0966)])
}

// No published forward. Each pair implies F = 100 minus the shift on its put.
fn parity_chain(strikes: &[f64], terms: impl Fn(f64) -> (f64, f64)) -> OptionChain {
    let mut quotes = Vec::new();
    for &k in strikes {
        let (half, shift) = terms(k);
        let call = 100.0 * reference_call(k / 100.0, 0.04);
        let put = call + k - 100.0 + shift;
        quotes.push(Quote::call(k, call - half, call + half));
        quotes.push(Quote::put(k, put - half, put + half));
    }
    let spec = ContractSpec::linear_futures(European, FuturesStyle);
    OptionChain::new(spec, 0.01, vec![ExpiryQuotes::new(1.0, quotes)])
}

fn check_clean_pairs(chain: &OptionChain, clean_strikes: &[f64]) -> Result<f64> {
    let surface = audited_surface(chain)?;
    let expiry = surface.expiry(0).unwrap();
    assert_abs_diff_eq!(expiry.forward(), 100.0, epsilon = chain.tick);
    let clean = chain.expiries[0]
        .quotes
        .iter()
        .filter(|q| clean_strikes.contains(&q.strike));
    assert_eq!(clean.clone().count(), 2 * clean_strikes.len());
    for q in clean {
        let price = expiry.price(q.kind, q.strike)?;
        assert!((q.bid.unwrap() - chain.tick..=q.ask.unwrap() + chain.tick).contains(&price));
    }
    Ok(expiry.forward())
}

fn displaced_put_chain(clean: &[f64], displaced: &[f64]) -> OptionChain {
    let mut strikes = [clean, displaced].concat();
    strikes.sort_by(f64::total_cmp);
    parity_chain(&strikes, |k| {
        if displaced.contains(&k) {
            (0.01, 0.13)
        } else {
            (0.03, 0.0)
        }
    })
}

#[test]
fn three_displaced_itm_puts_cannot_overrule_four_clean_pairs() -> Result<()> {
    // The three tight pairs permit at most 99.89. The four wider pairs agree on 100.
    let clean = &[80.0, 85.0, 90.0, 95.0];
    let chain = displaced_put_chain(clean, &[105.0, 110.0, 115.0]);
    for spec in [chain.spec, ContractSpec::linear_spot(European)] {
        let mut input = OptionChain {
            spec,
            ..chain.clone()
        };
        let f = check_clean_pairs(&input, clean)?;
        input.expiries[0].quotes.reverse();
        let reversed = check_clean_pairs(&input, clean)?;
        assert_abs_diff_eq!(reversed, f, epsilon = 0.01 * chain.tick);
    }
    Ok(())
}

#[test]
fn two_displaced_puts_on_opposite_sides_cannot_overrule_the_majority() -> Result<()> {
    // The tight pairs straddle the centre, but only two strikes support their forward.
    let clean = &[80.0, 85.0, 95.0, 105.0, 115.0];
    let chain = displaced_put_chain(clean, &[90.0, 110.0]);
    check_clean_pairs(&chain, clean)?;
    let surface = audited_surface(&chain)?;
    let expiry = surface.expiry(0).unwrap();
    assert_abs_diff_eq!(expiry.forward(), 100.0, epsilon = chain.tick);
    assert_eq!(retained_pairs(expiry), clean.len());
    // OTM-only sees the shifted put at 90 without its opposite call.
    // Supply both legs to the fit to check recovery from the disagreement.
    let cfg = FitConfig {
        quote_selection: QuoteSelection::All,
        ..Default::default()
    };
    let fit = unfold_with(&chain, &cfg)?;
    assert!(fit.audit.unwrap().passed);
    let mut unaffected = chain.clone();
    unaffected.expiries[0]
        .quotes
        .retain(|q| q.kind == Call || clean.contains(&q.strike));
    let score = score_quotes(&fit.surface, &unaffected, 0.0)?;
    assert_eq!(score.n_evaluated_quotes, 2 * clean.len() + 2);
    assert_eq!(score.within_one_tick_pct, 100.0);
    Ok(())
}

#[test]
fn a_tight_cluster_cannot_borrow_discount_freedom_from_distant_strikes() -> Result<()> {
    // All spreads are equal. Only the last three strikes are tightly spaced,
    // and their puts are nine ticks high.
    let strikes = [80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 110.10, 110.20];
    let chain = OptionChain {
        spec: ContractSpec::linear_spot(European),
        ..parity_chain(&strikes, |k| (0.01, if k >= 110.0 { 0.09 } else { 0.0 }))
    };
    check_clean_pairs(&chain, &strikes[..6])?;
    Ok(())
}

#[test]
fn a_tight_pair_inside_wide_spreads_still_pins_the_forward() -> Result<()> {
    const SOLVER_TOL: f64 = 1e-5;
    let tight_pair = |strike, shift| {
        move |k| {
            if k == strike {
                (0.005, shift)
            } else {
                (0.05, 0.0)
            }
        }
    };
    // The tight pair permits [99.91, 99.93] inside the others' [99.90, 100.10].
    // A separate tight pair at 110 only permits [100.49, 100.51].
    let strikes = [85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0];
    for strikes in [&strikes[1..5], &strikes[1..6], &strikes[..]] {
        let chain = parity_chain(strikes, |k| match k {
            110.0 | 115.0 => (0.005, -0.50),
            _ => tight_pair(105.0, 0.08)(k),
        });
        let f = audited_surface(&chain)?.expiry(0).unwrap().forward();
        assert!((99.91..=99.93).contains(&f), "{f}");
    }

    // At K = 90 the spread still covers the tight pair at 105, but rules out
    // a competing tight pair at 110. The three wide midpoints alone favour 110.
    let chain = parity_chain(&[90.0, 95.0, 100.0, 105.0, 110.0], |k| match k {
        90.0 => (0.05, 0.09),
        105.0 => (0.005, 0.09),
        110.0 => (0.005, -0.05),
        _ => (0.05, 0.0),
    });
    let f = audited_surface(&chain)?.expiry(0).unwrap().forward();
    assert!(
        (99.90 - SOLVER_TOL..=99.92 + SOLVER_TOL).contains(&f),
        "{f}"
    );

    // A wider K = 105 still belongs to the only four-way overlap, even
    // though the midpoint of the three other wide pairs is outside it.
    let chain = parity_chain(&[90.0, 95.0, 100.0, 105.0, 110.0], |k| match k {
        105.0 => (0.05, -0.18),
        110.0 => (0.005, 0.20),
        _ => (0.05, 0.0),
    });
    let f = audited_surface(&chain)?.expiry(0).unwrap().forward();
    assert!(
        (100.08 - SOLVER_TOL..=100.10 + SOLVER_TOL).contains(&f),
        "{f}"
    );

    // On spot, D = 1 would reject K = 110. A = 98.11 and D = 0.98 fit the first
    // five pairs. K = 115 requires an offset of at most -0.17 at D = 1,
    // below the first four pairs' -0.10 floor, and lowering D widens the gap.
    let strikes = [90.0, 93.0, 96.0, 99.0, 110.0, 115.0];
    for strikes in [&strikes[..5], &strikes[..]] {
        let mut spot = parity_chain(strikes, |k| match k {
            115.0 => (0.005, 0.18),
            _ => tight_pair(110.0, -0.31)(k),
        });
        spot.spec = ContractSpec::linear_spot(European);
        spot.spot_ref = Some(100.0);
        let surface = audited_surface(&spot)?;
        let expiry = surface.expiry(0).unwrap();
        let parity = |k| expiry.prepaid_forward().unwrap() - expiry.discount_factor().unwrap() * k;
        for &k in &strikes[..4] {
            assert_abs_diff_eq!(parity(k), 100.0 - k, epsilon = 0.10 + SOLVER_TOL);
        }
        assert_abs_diff_eq!(parity(110.0), -9.69, epsilon = 0.01 + SOLVER_TOL);
    }
    Ok(())
}

#[test]
fn losing_a_parity_majority_by_a_fraction_of_a_tick_keeps_the_forward_close() -> Result<()> {
    // At D = 1 the first two pairs allow [99.90, 100.10]. Move the third
    // just past their edge, leaving a much tighter fourth pair 39 ticks away.
    // Mirror the move for upfront premiums so lowering D only widens the gap.
    for (style, sign) in [(FuturesStyle, 1.0), (Upfront, -1.0)] {
        let forward = |gap: f64| -> Result<f64> {
            let mut chain = parity_chain(&[90.0, 95.0, 105.0, 110.0], |k| match k {
                105.0 => (0.05, -sign * (0.20 + gap)),
                110.0 => (0.005, -sign * 0.50),
                _ => (0.05, 0.0),
            });
            chain.spec = ContractSpec::linear_futures(European, style);
            Ok(audited_surface(&chain)?.expiry(0).unwrap().forward())
        };
        let edge = 100.0 + sign * 0.10;
        // The spread-only pilot can stall at a 0.3-tick gap.
        for gap in [-0.0001, 0.0001, 0.003] {
            assert_abs_diff_eq!(forward(gap)?, edge, epsilon = 0.01);
        }
        // Two ticks apart, the tight quote regains its full influence.
        assert_abs_diff_eq!(forward(0.02)?, 100.0 + sign * 0.50, epsilon = 0.02);
    }
    // Swapping which tight group is closer must not flip the forward,
    // whether the competing overlaps have three of four or five of seven.
    let competing = |strikes: &[f64], miss: f64, delta: f64| -> Result<f64> {
        let chain = parity_chain(strikes, |k| match k {
            100.0 | 105.0 => (0.005, 0.11 + miss),
            110.0 | 115.0 => (0.005, -0.11 - miss - delta),
            _ => (0.05, 0.0),
        });
        Ok(audited_surface(&chain)?.expiry(0).unwrap().forward())
    };
    let four = [90.0, 95.0, 105.0, 110.0];
    let seven = [85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0];
    for (strikes, miss) in [(&four[..], 0.01), (&seven[..], 0.0001)] {
        assert_abs_diff_eq!(
            competing(strikes, miss, -0.00005)?,
            competing(strikes, miss, 0.0001)?,
            epsilon = 0.01
        );
    }
    Ok(())
}

#[test]
fn american_pairs_without_a_dividend_keep_the_clean_majority() -> Result<()> {
    // The outside strikes agree on F = 100 at zero rates. Sharing the
    // middle put's three-tick error equally would move F by a full tick.
    let mut chain = parity_chain(&[95.0, 100.0, 105.0], |k| {
        (0.0, if k == 100.0 { 0.03 } else { 0.0 })
    });
    chain.spec = ContractSpec::linear_spot(American);
    chain.spot_ref = Some(100.0);
    let surface = audited_surface(&chain)?;
    assert!(surface.carry().dividends().unwrap().is_empty());
    let f = surface.expiry(0).unwrap().forward();
    assert_abs_diff_eq!(f, 100.0, epsilon = 0.5 * chain.tick);
    Ok(())
}

#[test]
fn sparse_parity_limits_the_influence_of_a_remote_pair() -> Result<()> {
    // The pairs imply 100 and 100 + shift. Small disagreements should be
    // shared proportionally, while a distant quote can pull only a few ticks.
    let shifted = |shift: f64| {
        parity_chain(&[100.0, 120.0], |k| {
            (0.0, if k == 120.0 { -shift } else { 0.0 })
        })
    };
    let clean = shifted(0.0);
    let tick = clean.tick;
    let base = audited_surface(&clean)?.expiry(0).unwrap().forward();
    for sign in [-1.0, 1.0] {
        let movement = |shift| -> Result<f64> {
            let surface = audited_surface(&shifted(sign * shift))?;
            Ok(sign * (surface.expiry(0).unwrap().forward() - base))
        };
        let small = movement(tick)?;
        assert!((0.25 * tick..=0.75 * tick).contains(&small), "{small}");
        let doubled = movement(2.0 * tick)?;
        assert_abs_diff_eq!(doubled, 2.0 * small, epsilon = 0.1 * tick);
        let limit = movement(1.0)?;
        assert!((doubled..=4.0 * tick).contains(&limit), "{limit}");
        assert_abs_diff_eq!(movement(5.0)?, limit, epsilon = 0.1 * tick);
    }
    Ok(())
}

#[test]
fn sparse_parity_needs_corroboration_before_dismissing_a_pair() -> Result<()> {
    // Raising the ITM put affects carry in both modes. All also feeds the
    // changing put directly into the smile alongside its untouched call.
    let shifted = |shift| {
        parity_chain(&[90.0, 95.0, 105.0, 110.0], |k| {
            (0.01, if k == 105.0 { shift } else { 0.0 })
        })
    };
    let chain = shifted(0.0);
    let tick = chain.tick;
    // Cross four ticks of overlap and three more ticks of outright conflict.
    let half_ticks = 14;
    let shift = f64::from(half_ticks) * tick / 2.0;
    for quote_selection in [QuoteSelection::OtmOnly, QuoteSelection::All] {
        let cfg = FitConfig {
            quote_selection,
            ..FitConfig::default()
        };
        let fit = |input: &OptionChain| -> Result<Surface> {
            let fit = unfold_with(input, &cfg)?;
            assert!(fit.audit.as_ref().is_some_and(|audit| audit.passed));
            Ok(fit.surface)
        };
        let clean = fit(&chain)?;
        let base = clean.expiry(0).unwrap();
        let mut previous = clean.clone();
        // Bisect only large changes, down to 1/64 tick. A discontinuity
        // will still breach the same limits on the smallest interval.
        let mut pending: Vec<_> = (1..=half_ticks).rev().map(|i| i * 32).collect();
        let mut last = 0;
        while let Some(step) = pending.pop() {
            let amount = f64::from(step) * tick / 64.0;
            let next = fit(&shifted(amount))?;
            let before = previous.expiry(0).unwrap();
            let after = next.expiry(0).unwrap();
            let (_, jump) = iv_shifts(base, before, after)?;
            let movement = (after.forward() - before.forward()).abs();
            if step - last > 1 && (jump >= 0.35 || movement > tick) {
                pending.extend([step, (last + step) / 2]);
                continue;
            }
            assert!(jump < 0.35, "{quote_selection:?} shift {amount}: {jump} vp");
            assert!(
                movement <= tick,
                "{quote_selection:?} shift {amount}: {movement}"
            );
            previous = next;
            last = step;
        }
        assert_abs_diff_eq!(previous.expiry(0).unwrap().forward(), 100.0, epsilon = tick);
    }
    // Remove the unshifted put at 110. With only three pairs the same conflict must still move F.
    let mut sparse = shifted(shift);
    sparse.expiries[0]
        .quotes
        .retain(|q| (q.kind, q.strike) != (Put, 110.0));
    let f = audited_surface(&sparse)?.expiry(0).unwrap().forward();
    assert!((100.0 - shift..100.0 - tick).contains(&f), "{f}");
    Ok(())
}

fn european_futures_chain(forward: f64, tick: f64, quotes: Vec<Quote>) -> OptionChain {
    let mut expiry = ExpiryQuotes::new(1.0, quotes);
    expiry.public_forward = Some(forward);
    let spec = ContractSpec::linear_futures(European, FuturesStyle);
    OptionChain::new(spec, tick, vec![expiry])
}

fn max_price_gap(actual: &[f64], reference: &[f64]) -> f64 {
    assert!(!actual.is_empty() && actual.len() == reference.len());
    actual
        .iter()
        .zip(reference)
        .map(|(&a, &b)| {
            assert!(a.is_finite() && b.is_finite());
            (a - b).abs()
        })
        .fold(0.0, f64::max)
}

#[test]
fn a_coarser_tick_limits_the_influence_of_a_conflicting_put() -> Result<()> {
    let mut input = european_futures_chain(
        100.0,
        0.01,
        vec![
            Quote::put(98.0, 3.21, 3.22),
            Quote::put(99.0, 3.00, 3.01),
            Quote::put(99.5, 2.80, 2.81),
            Quote::call(100.0, 1.50, 1.51),
        ],
    );
    let prices = |chain: &OptionChain| -> Result<Vec<f64>> {
        let fit = unfold(chain)?;
        assert!(fit.audit.unwrap().passed);
        fit.surface
            .expiry(0)
            .unwrap()
            .prices(&[(Put, 98.0), (Call, 100.0)])
    };
    // All four quotes conflict. A coarse P99 should pull its neighbours
    // materially less than a tight P99, measured against removing only P99.
    let tight = prices(&input)?;
    input.expiries[0].quotes[1].tick = Some(0.25);
    let coarse = prices(&input)?;
    input.expiries[0].quotes.remove(1);
    let without = prices(&input)?;
    let pull = max_price_gap(&tight, &without);
    assert!(pull > input.tick);
    assert!(max_price_gap(&coarse, &without) < 0.1 * pull);
    Ok(())
}

#[test]
fn widespread_conflicts_do_not_displace_a_clean_later_expiry() -> Result<()> {
    // Two thirds of the short calls disagree. The longer expiry shares the
    // delivery but has calendar slack and a consistent decreasing convex book.
    let expiry = |maturity, variance, shifts: [f64; 3]| {
        let calls = (0..13)
            .map(|i| {
                let x = i as f64;
                let bid = 100.0 * reference_call(1.0 + x / 100.0, variance) - 0.02 + shifts[i % 3];
                Quote::call(100.0 + x, bid, bid + 0.04)
            })
            .collect();
        let mut e = ExpiryQuotes::new(maturity, calls);
        e.delivery = Some("same-future".into());
        e.public_forward = Some(100.0);
        e
    };
    let spec = ContractSpec::linear_futures(European, FuturesStyle);
    let near = expiry(1.0, 0.04, [0.0, 0.70, -0.70]);
    let far = expiry(2.0, 0.08, [0.0; 3]);
    let input = OptionChain::new(spec, 0.01, vec![near, far]);
    let fit = unfold(&input)?;
    let audit = fit.audit.unwrap();
    assert!(audit.passed && audit.calendar.unwrap().checked_pairs == 1);
    let later = fit.surface.expiry(1).unwrap();
    for q in &input.expiries[1].quotes {
        let price = later.price(Call, q.strike)?;
        assert!(
            (q.bid.unwrap() - input.tick..=q.ask.unwrap() + input.tick).contains(&price),
            "{q:?} moved to {price}"
        );
    }
    Ok(())
}

#[test]
fn wide_spread_does_not_hide_a_low_inner_ask() -> Result<()> {
    for (kind, step) in [(Call, 1.0), (Put, -1.0)] {
        let quote = match kind {
            Call => Quote::call,
            Put => Quote::put,
        };
        // The first ask crosses the next tight bid. A wide spread sits
        // between them. The unaffected outer quotes follow a single smile.
        let forward = 100.0 - 2.0 * step;
        let mid = |k: f64| {
            let c = forward * reference_call(k / forward, 0.01);
            if kind == Call { c } else { c + k - forward }
        };
        let low = mid(100.0 + 2.0 * step) - 0.10;
        let mut quotes = vec![
            quote(100.0, low - 0.01, low),
            quote(100.0 + step, low - 0.01, mid(100.0 + step) + 0.10),
        ];
        for i in 2..=6 {
            let k = 100.0 + f64::from(i) * step;
            quotes.push(quote(k, mid(k) - 0.005, mid(k) + 0.005));
        }
        let chain = european_futures_chain(forward, 1.0 / 16.0, quotes);
        let fit = unfold(&chain)?;
        assert!(fit.audit.as_ref().is_some_and(|a| a.passed));
        let expiry = fit.surface.expiry(0).unwrap();
        assert!(expiry.price(kind, 100.0)? > low, "{kind:?}");
        for q in &chain.expiries[0].quotes[1..] {
            let price = expiry.price(kind, q.strike)?;
            let range = q.bid.unwrap() - chain.tick..=q.ask.unwrap() + chain.tick;
            assert!(range.contains(&price), "{q:?}: {price} outside {range:?}");
        }
    }
    Ok(())
}

#[test]
fn uneven_strikes_do_not_amplify_a_sub_tick_bid_into_an_outlier() -> Result<()> {
    // The middle bid is 0.8 ticks above the chord, but extrapolating to 105
    // makes the same discrepancy look like a two-tick shortfall.
    let quotes = [
        Quote::call(100.0, 10.00, 10.01),
        Quote::call(102.0, 9.03, 9.04),
        Quote::call(105.0, 7.53, 7.54),
        Quote::call(106.0, 7.10, 7.11),
    ];
    let fit = unfold(&european_futures_chain(100.0, 0.01, quotes[..3].to_vec()))?;
    assert!(fit.audit.as_ref().is_some_and(|a| a.passed));
    assert_eq!(fit.diagnostics.quote_fit.n_evaluated_quotes, 3);
    assert_eq!(fit.diagnostics.quote_fit.within_one_tick_pct, 100.0);

    let chain = european_futures_chain(100.0, 0.01, quotes.into());
    let fit = unfold(&chain)?;
    assert!(fit.audit.as_ref().is_some_and(|a| a.passed));
    assert_eq!(fit.diagnostics.quote_fit.n_evaluated_quotes, 4);
    assert!(fit.diagnostics.quote_fit.max_outside_ticks <= 2.0);

    // Isolate screening from the cost of fitting the sharp bend at 105.
    let mut cfg = FitConfig::default();
    cfg.spline.density_smooth = 0.0;
    let fit = unfold_with(&chain, &cfg)?;
    assert!(fit.audit.as_ref().is_some_and(|a| a.passed));
    assert_eq!(fit.diagnostics.quote_fit.n_evaluated_quotes, 4);
    assert_eq!(fit.diagnostics.quote_fit.within_one_tick_pct, 100.0);
    Ok(())
}

#[test]
fn a_lone_low_quote_does_not_displace_the_opposite_side() -> Result<()> {
    for (lone, step) in [
        (Quote::put(99.0, 9.30, 9.31), 1.0),
        (Quote::call(101.0, 9.30, 9.31), -1.0),
    ] {
        let quote = match lone.kind {
            Put => Quote::call,
            Call => Quote::put,
        };
        let quotes = vec![
            lone,
            quote(100.0, 10.00, 10.01),
            quote(100.0 + step, 9.50, 9.51),
            quote(100.0 + 2.0 * step, 9.00, 9.01),
            quote(100.0 + 3.0 * step, 8.50, 8.51),
        ];
        let chain = european_futures_chain(100.0, 0.01, quotes);
        // Include the ATM put as well as the ATM call in this symmetric test.
        let config = FitConfig {
            quote_selection: QuoteSelection::All,
            ..FitConfig::default()
        };
        let fit = unfold_with(&chain, &config)?;
        assert!(fit.audit.as_ref().is_some_and(|a| a.passed));
        let expiry = fit.surface.expiry(0).unwrap();
        // Fitting the lone quote 20 ticks below the line forces a compromise
        // at the forward. Limit how far it can pull the rest of the curve.
        for q in &chain.expiries[0].quotes[1..] {
            let price = expiry.price(q.kind, q.strike)?;
            let tolerance = if q.strike == 100.0 { 12.0 } else { 6.0 } * chain.tick;
            let range = q.bid.unwrap() - tolerance..=q.ask.unwrap() + tolerance;
            assert!(range.contains(&price), "{q:?}: {price} outside {range:?}");
        }
    }
    Ok(())
}

#[test]
fn american_dividend_put_remains_in_the_fit() -> Result<()> {
    let chain = load_fixture("syn_american_discrete_div");
    let config = FitConfig {
        quote_selection: QuoteSelection::OtmOnly,
        ..Default::default()
    };
    let mut raised = chain.clone();
    let put = raised
        .expiries
        .last_mut()
        .unwrap()
        .quotes
        .iter_mut()
        .find(|q| q.kind == Put && q.strike == 104.1)
        .unwrap();
    *put.bid.as_mut().unwrap() += 0.10;
    *put.ask.as_mut().unwrap() += 0.10;
    let price = |input: &OptionChain| {
        let fit = unfold_with(input, &config)?;
        assert!(fit.audit.unwrap().passed);
        let expiry = fit.surface.expiry_by_label("2028-06-16").unwrap();
        assert!(104.1 < expiry.forward());
        expiry.price(Put, 104.1)
    };
    // A dropped quote cannot transmit an upward edit to the surface.
    let response = price(&raised)? - price(&chain)?;
    assert!(response > 0.1 * chain.tick && response < 0.10, "{response}");
    Ok(())
}

#[test]
fn american_futures_use_the_forward_for_immediate_exercise() -> Result<()> {
    for (name, premium_style) in [
        ("SYN_FUTURES_STYLE_MARGIN", FuturesStyle),
        ("EXT_LIMIT_UP_FUT", Upfront),
    ] {
        let mut chain = load_fixture(name);
        chain.spec = ContractSpec::linear_futures(American, premium_style);
        let fit = unfold(&chain)?;
        assert_eq!(fit.surface.expiries().len(), chain.expiries.len());
        for expiry in fit.surface.expiries() {
            let f = expiry.forward();
            if premium_style == Upfront {
                assert!(expiry.zero_rate().expect("upfront rate") > 0.0);
                // At zero strike the discounted European call falls below immediate exercise.
                let k = 0.0;
                let floor = (f - k).abs();
                assert!(expiry.european_price(Call, k)? < floor);
                assert!(expiry.price(Call, k)? >= floor);
                assert!(expiry.early_exercise_premium(Call, k)? > 0.0);
            }
            let scale = expiry.prepaid_forward().unwrap_or(f);
            let normalized = expiry.pricer().normalized();
            let contracts = [(Call, 0.9 * f), (Put, 1.1 * f)];
            let prices = expiry.prices(&contracts)?;
            assert_eq!(prices.len(), contracts.len());
            for ((kind, k), price) in contracts.into_iter().zip(prices) {
                assert!(price >= (f - k).abs());
                assert_eq!(price, expiry.price(kind, k)?);
                assert_abs_diff_eq!(
                    normalized.price(kind, k / f)?,
                    price / scale,
                    epsilon = 1e-10
                );
                let european = expiry.european_price(kind, k)?;
                let premium = expiry.early_exercise_premium(kind, k)?;
                assert_eq!(price - european, premium);
                if premium_style == Upfront {
                    assert!(price > european && premium > 0.0, "{kind:?} K={k}");
                } else {
                    assert!(
                        abs_diff_eq!(premium, 0.0, epsilon = 1e-10 * f),
                        "{kind:?} K={k}: premium={premium}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn quoted_mass_uses_only_selected_spreads_in_every_coordinate() -> Result<()> {
    // 115 / 100 * 100 rounds away from the listed strike.
    let mut book = ExpiryQuotes::new(
        0.25,
        vec![
            Quote::ask_only(Call, 150., 0.1),
            Quote::call(115., 0.3, 0.4),
            // Exercise covers the bid, but the listed quote is still two-sided.
            Quote::call(98., 2., 5.1),
            Quote::call(105., 1.9, 2.),
        ],
    );
    book.public_forward = Some(100.);
    let mut chain = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        0.01,
        vec![book],
    );
    let check = |chain: &OptionChain, quote_selection, lo, count| -> Result<()> {
        let cfg = FitConfig {
            quote_selection,
            ..FitConfig::default()
        };
        let fit = unfold_with(chain, &cfg)?;
        assert_eq!(fit.diagnostics.quote_fit.n_evaluated_quotes, count);
        assert_eq!(
            score_quotes(&fit.surface, chain, 1e-4)?,
            fit.diagnostics.quote_fit
        );
        let expiry = fit.surface.expiry(0).unwrap();
        assert_eq!(expiry.quoted_strike_range(), Some((lo, 115.)));
        let price = expiry.distribution();
        let expected = price.cdf(115.) - price.cdf(lo);
        assert!(expected > 0. && price.cdf(150.) > price.cdf(115.));
        assert!(price.cdf(lo) > price.cdf(70.));
        for dist in [price, price.normalized(), price.log_returns()] {
            assert_abs_diff_eq!(dist.quoted_mass().unwrap(), expected, epsilon = 1e-12);
        }
        Ok(())
    };
    check(&chain, QuoteSelection::OtmOnly, 105., 2)?;
    check(&chain, QuoteSelection::All, 98., 3)?;

    // Even a bid far above neighboring call bounds leaves a listed spread.
    for bid in [6.5, 25.] {
        let mut extended = chain.clone();
        extended.expiries[0]
            .quotes
            .push(Quote::call(95., bid, bid + 0.1));
        for selection in [QuoteSelection::OtmOnly, QuoteSelection::ContractDefault] {
            check(&extended, selection, 105., 2)?;
        }
        check(&extended, QuoteSelection::All, 95., 4)?;
    }

    chain.expiries[0]
        .quotes
        .extend([Quote::put(90., 0.7, 0.8), Quote::ask_only(Put, 70., 0.1)]);
    check(&chain, QuoteSelection::OtmOnly, 90., 3)
}

#[test]
fn american_quoted_mass_keeps_listed_strikes_when_carry_moves() -> Result<()> {
    let (lo, hi) = (85., 115.);
    let mut chain = parity_chain(&[lo, 95., 100., 105., hi], |_| (0.01, 0.));
    chain.spec = ContractSpec::linear_futures(American, Upfront);
    let published = 105.;
    chain.expiries[0].public_forward = Some(published);

    let fit = unfold(&chain)?;
    let expiry = fit.surface.expiry(0).unwrap();
    assert!(fit.diagnostics.american_iterations > 0);
    assert!((expiry.forward() - published).abs() > chain.tick);
    assert_eq!(expiry.quoted_strike_range(), Some((lo, hi)));
    let price = expiry.distribution();
    let expected = price.prob_between(lo, hi);
    assert!(expected > 0. && expected < 1.);
    assert_abs_diff_eq!(price.quoted_mass().unwrap(), expected, epsilon = 1e-12);
    Ok(())
}

#[test]
fn quoted_mass_distinguishes_a_single_strike_from_an_unquoted_span() -> Result<()> {
    let book = |time, quotes| {
        let mut expiry = ExpiryQuotes::new(time, quotes);
        expiry.public_forward = Some(100.);
        expiry.delivery = Some("shared".into());
        expiry
    };
    let chain = OptionChain::new(
        ContractSpec::linear_futures(European, FuturesStyle),
        0.01,
        vec![
            book(0.25, vec![Quote::call(100., 3.9, 4.1)]),
            book(
                0.5,
                vec![
                    Quote::ask_only(Call, 110., 3.),
                    Quote::bid_only(Put, 90., 1.),
                ],
            ),
        ],
    );
    let fit = unfold(&chain)?;
    let near = fit.surface.expiry(0).unwrap();
    let far = fit.surface.expiry(1).unwrap();
    assert_eq!(near.quoted_strike_range(), Some((100., 100.)));
    assert_eq!(near.distribution().quoted_mass(), Some(0.));
    assert_eq!(far.quoted_strike_range(), None);
    assert_eq!(far.distribution().quoted_mass(), None);
    Ok(())
}

#[test]
fn distribution_coordinates_preserve_events_and_transform_density() {
    let surface = unfold(&load_fixture("syn_american_discrete_div"))
        .expect("fit")
        .surface;
    for expiry in surface.expiries() {
        let price = expiry.distribution();
        let norm = price.normalized();
        let log = norm.log_returns();
        let f = expiry.forward();
        for x in [0.8_f64, 0.98, 1.0, 1.05, 1.25] {
            let k = x * f;
            let r = x.ln();
            assert_eq!(norm.cdf(x), log.normalized().cdf(x));
            assert_abs_diff_eq!(price.cdf(k), norm.cdf(x), epsilon = 1e-12);
            assert_abs_diff_eq!(price.prob_above(k), log.prob_above(r), epsilon = 1e-12);
            assert_abs_diff_eq!(price.density(k) * f, norm.density(x), epsilon = 1e-10);
            assert_abs_diff_eq!(price.density(k) * k, log.density(r), epsilon = 1e-10);
        }
        for p in [0.1, 0.5, 0.9] {
            let x = norm.quantile(p).expect("interior probability");
            assert_eq!(price.quantile(p), Some(x * f));
            assert_eq!(log.quantile(p), Some(x.ln()));
        }
    }
}

#[test]
fn distribution_inverts_both_wings() {
    for name in [
        "ext_crash_250iv",
        "ext_bimodal_event",
        "ext_5min_0dte",
        "syn_crypto_inverse_pure",
    ] {
        let surface = unfold(&load_fixture(name)).expect("fit").surface;
        for expiry in surface.expiries() {
            let dist = expiry.distribution().normalized();
            let mut previous = 0.0;
            for p in [
                1e-12,
                1e-6,
                0.01,
                0.1,
                0.5,
                0.9,
                0.99,
                1.0 - 1e-6,
                1.0 - 1e-12,
            ] {
                let x = dist.quantile(p).expect("interior probability");
                assert!(x > previous);
                assert_abs_diff_eq!(dist.cdf(x), p, epsilon = 1e-11);
                previous = x;
            }
            let lo = dist.quantile(0.1).expect("tenth percentile");
            let hi = dist.quantile(0.9).expect("ninetieth percentile");
            assert_abs_diff_eq!(dist.prob_between(lo, hi), 0.8, epsilon = 1e-11);
        }
    }
}

#[test]
fn distribution_endpoints() {
    let surface = unfold(&load_fixture("ext_crash_250iv"))
        .expect("fit")
        .surface;
    let dist = surface
        .expiries()
        .next_back()
        .expect("listed expiry")
        .distribution()
        .normalized();
    for p in [-1.0, 0.0, 1.0, 2.0, f64::NAN, f64::INFINITY] {
        assert_eq!(dist.quantile(p), None);
    }
    assert!(dist.cdf(f64::NAN).is_nan());
    assert!(dist.density(f64::NAN).is_nan());
    assert!(dist.prob_between(0.2, f64::NAN).is_nan());
    assert_eq!(dist.prob_between(1.2, 0.8), 0.0);
    assert_eq!(dist.prob_between(0.8, 0.8), 0.0);
    assert_eq!(dist.prob_between(0.0, f64::INFINITY), 1.0);
    assert_eq!(dist.density(-1.0), 0.0);
    assert_eq!(dist.cdf(0.0), 0.0);
    assert_eq!(dist.log_returns().cdf(0.0), dist.cdf(1.0));
    assert_eq!(dist.log_returns().density(1000.0), 0.0);
}

#[test]
fn test_inverse_parity_and_strike_density_moments() -> Result<()> {
    let chain = load_fixture("SYN_CRYPTO_INVERSE_PURE");
    let surface = unfold(&chain)?.surface;
    for (j, expiry) in surface.expiries().enumerate() {
        let f = expiry.forward();
        let dist = expiry.distribution();
        for k in [0.8 * f, f, 1.2 * f] {
            let call = expiry.european_price(Call, k)?;
            let put = expiry.european_price(Put, k)?;
            assert_abs_diff_eq!(call - put, 1.0 - k / f, epsilon = 1e-12);
        }
        // Integrate the public strike density independently on a log-strike grid.
        // Under the quote-currency forward measure, E[K / F] = 1.
        let mut mass = 0.0;
        let mut mean = 0.0;
        let step = 0.0001;
        for i in -80_000..80_000 {
            let k = f * ((f64::from(i) + 0.5) * step).exp();
            let weight = dist.density(k) * k * step;
            assert!(weight >= 0.0);
            mass += weight;
            mean += weight * k / f;
        }
        println!("Inverse expiry {j}, mass={mass:.8}, mean/F={mean:.8}");
        assert_abs_diff_eq!(mass, 1.0, epsilon = 1e-5);
        assert_abs_diff_eq!(mean, 1.0, epsilon = 1e-5);
    }
    Ok(())
}

#[test]
fn test_validation_rejects_malformed_inputs_and_configs() {
    let base = load_fixture("SYN_AMERICAN_DISCRETE_DIV");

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

#[test]
fn test_config_spline() {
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
fn test_config_errors_reach_the_caller() {
    let chain = load_fixture("SYN_AMERICAN_DISCRETE_DIV");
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
fn test_config_defaults() {
    let cfg = FitConfig::default();
    cfg.validate().unwrap();
    assert!(!cfg.carry.allow_negative_rates);
    assert_eq!(cfg.carry.max_rate, 0.15);
    assert_eq!(cfg.american.max_iterations, 40);
    assert_eq!(cfg.american.tolerance_ticks, 0.1);
    assert_eq!(cfg.american.min_tree_steps, 75);
    assert_eq!(cfg.spline.max_intervals, 48);
    assert!(cfg.run_audit);
}

#[test]
fn test_config_overrides_reach_the_fit() -> Result<()> {
    let chain = load_fixture("SYN_AMERICAN_DISCRETE_DIV");
    let cfg = FitConfig {
        carry: CarryConfig {
            allow_negative_rates: true,
            max_rate: 0.025,
        },
        american: AmericanConfig {
            max_iterations: 2,
            tolerance_ticks: f64::MAX,
            ..AmericanConfig::default()
        },
        ..FitConfig::default()
    };
    let fit = unfold_with(&chain, &cfg)?;
    assert_eq!(fit.diagnostics.american_iterations, 2);
    let rates = fit.surface.carry().zero_rates().unwrap();
    assert!(rates.iter().any(|&r| r < 0.0));
    assert!(rates.iter().all(|&r| r <= 0.025 + 1e-8));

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
fn test_config_counts_and_tolerances() {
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
    for n in [1, usize::MAX] {
        cfg.american.min_tree_steps = n;
        assert_invalid_config(&cfg, "american.min_tree_steps");
    }
    cfg.american.min_tree_steps = 2;
    for n in [7, usize::MAX] {
        cfg.spline.max_intervals = n;
        assert_invalid_config(&cfg, "spline.max_intervals");
    }
}

#[test]
fn test_reject_invalid_quotes_at_original_input_location() {
    let mut chain = load_fixture("SYN_AMERICAN_DISCRETE_DIV");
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
        let mut c = load_fixture("EXT_BIMODAL_EVENT");
        c.expiries[0].quotes[0].tick = Some(bad);
        assert_eq!(c.validate().unwrap_err().kind(), ErrorKind::InvalidInput);
        c.expiries[0].quotes[0].tick = None;
        c.expiries[0].quotes[0].strike = bad;
        assert_eq!(c.validate().unwrap_err().kind(), ErrorKind::InvalidInput);
    }
}

#[test]
fn test_expiry_and_contract_uniqueness() {
    let base = load_fixture("SYN_CRYPTO_INVERSE_PURE");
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
fn test_explicit_bid_ask_prices_and_json_round_trip() {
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
fn test_unlabelled_expiries_and_inherited_ticks_preserve_fit() {
    let base = load_fixture("SYN_AMERICAN_DISCRETE_DIV");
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

fn assert_unused_default(mut chain: OptionChain, new_tick: f64) -> Fit {
    for q in chain.expiries.iter_mut().flat_map(|e| &mut e.quotes) {
        q.tick.get_or_insert(chain.tick);
    }
    let mut changed = chain.clone();
    changed.tick = new_tick;
    let (base, other) = assert_same_fit(&chain, &changed);
    assert_eq!(base.audit, other.audit);
    base
}

#[test]
fn explicit_ticks_override_default_in_linear_parity() {
    let quotes = vec![
        Quote::call(100.0, 2.98, 3.02),
        Quote::put(100.0, 2.98, 3.02),
        Quote::call(105.0, 1.00, 1.10),
        Quote::put(105.0, 5.90, 6.00),
    ];
    let spec = ContractSpec::linear_futures(European, FuturesStyle);
    let chain = OptionChain::new(spec, 0.01, vec![ExpiryQuotes::new(0.25, quotes)]);
    assert_unused_default(chain, 0.10);

    // Neither group has a majority. Coarsening a shifted pair or refining
    // a clean one should pull the fit toward 100, even with three coarse pairs.
    for (shift, tick, strike, replacement) in [(0.24, 0.01, 105.0, 0.10), (0.60, 0.10, 95.0, 0.01)]
    {
        let distance_to_100 = |override_tick| {
            let mut split = parity_chain(&[95.0, 98.0, 102.0, 105.0], |k| {
                (0.01, if k > 100.0 { shift } else { 0.0 })
            });
            for q in &mut split.expiries[0].quotes {
                q.tick = Some(if q.strike == strike {
                    override_tick
                } else {
                    tick
                });
            }
            let fit = assert_unused_default(split, 0.10);
            (fit.surface.carry().forwards()[0] - 100.0).abs()
        };
        assert!(distance_to_100(replacement) + 0.01 < distance_to_100(tick));
    }
}

#[test]
fn parity_screens_use_the_tick_of_the_in_the_money_leg() -> Result<()> {
    let retained = |itm, otm| -> Result<usize> {
        let mut expiry = paired_expiry(
            0.05,
            &[
                (95.0, [4.75; 2], [0.125; 2]),
                (100.0, [1.5; 2], [1.5; 2]),
                (105.0, [0.125; 2], [4.75; 2]),
            ],
        );
        expiry.public_forward = Some(100.);
        let ticks = [itm, otm, 0.01, 0.01, otm, itm];
        for (q, tick) in expiry.quotes.iter_mut().zip(ticks) {
            q.tick = Some(tick);
        }
        let spec = ContractSpec::linear_futures(European, FuturesStyle);
        let fit = unfold(&OptionChain::new(spec, 0.01, vec![expiry]))?;
        Ok(retained_pairs(fit.surface.expiry(0).unwrap()))
    };
    // Both wings miss intrinsic by exactly two coarse ticks. The ATM pair always stays.
    let (fine, coarse) = (0.0625, 0.125);
    assert_eq!(retained(coarse, fine)?, 3);
    assert_eq!(retained(fine, coarse)?, 1);

    // Only the ITM call is rich. A coarse tick reduces its pull on carry.
    let forward = |tick| -> Result<f64> {
        let mut expiry = paired_expiry(
            0.05,
            &[
                (95., [5.5; 2], [0.125; 2]),
                (100., [1., 2.], [1., 2.]),
                (105., [0.125; 2], [5.01, 5.8]),
            ],
        );
        expiry.quotes[0].tick = Some(tick);
        let input = OptionChain::new(ContractSpec::linear_spot(American), 0.01, vec![expiry]);
        Ok(unfold(&input)?.surface.expiry(0).unwrap().forward())
    };
    assert!(forward(0.01)? > forward(1.)? + 0.1);
    Ok(())
}

#[test]
fn explicit_ticks_override_default_in_inverse_parity() {
    let fit = |shift, call_tick, put_tick| {
        let mut quotes = vec![
            Quote::call(100.0, 0.02995, 0.03005),
            Quote::put(100.0, 0.02995, 0.03005),
            Quote::call(105.0, 0.0098, 0.0102),
            Quote::put(105.0, 0.05975 + shift, 0.06015 + shift),
        ];
        quotes[0].tick = Some(call_tick);
        quotes[1].tick = Some(put_tick);
        let expiry = ExpiryQuotes::new(0.25, quotes);
        let chain = OptionChain::new(ContractSpec::inverse_spot(), 0.0001, vec![expiry]);
        assert_unused_default(chain, 0.0005)
    };
    let (fine, coarse) = (0.0001, 0.0009);
    // The wider pair first overlaps the ATM pair, then contradicts it.
    fit(0.0, fine, fine);
    let uniform = fit(0.001, fine, fine);
    let put = fit(0.001, fine, coarse);
    let call = fit(0.001, coarse, fine);
    // A coarser ATM pair gives K=105 more weight. Only parity uses the
    // sum of the two ticks, while repricing can depend on the individual leg.
    assert!(put.surface.carry().forwards()[0] < uniform.surface.carry().forwards()[0]);
    assert_eq!(
        put.surface.carry().forwards(),
        call.surface.carry().forwards()
    );
}

#[test]
fn test_engine_rejects_inactive_and_incompatible_anchors() {
    let chain = load_fixture("EXT_BIMODAL_EVENT");
    let anchor = unfold(&chain).unwrap().surface;
    let err = Engine::default().fit_anchored(&chain, &anchor).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    let mut cfg = FitConfig::default();
    cfg.spline.anchor_weight = 1.0;
    let engine = Engine::new(cfg).unwrap();
    engine.fit_anchored(&chain, &anchor).unwrap();
    let futures = load_fixture("SYN_FUTURES_STYLE_MARGIN");
    let err = engine.fit_anchored(&futures, &anchor).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
}

#[test]
fn test_skipped_audit_returns_none() {
    let base = load_fixture("EXT_BIMODAL_EVENT");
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
    let mut chain = load_fixture("EXT_BIMODAL_EVENT");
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
fn standalone_checks_reject_bad_quotes_before_scoring_or_counting_pairs() -> Result<()> {
    for name in ["EXT_BIMODAL_EVENT", "SYN_AMERICAN_DISCRETE_DIV"] {
        let mut chain = load_fixture(name);
        let fit = unfold(&chain)?;
        assert_eq!(
            score_quotes(&fit.surface, &chain, 1e-4)?,
            fit.diagnostics.quote_fit
        );
        assert_eq!(
            audit_surface(&fit.surface, Some(&chain), 1e-6, 1e-3)?,
            fit.audit.expect("audit enabled by default")
        );

        let assert_rejected = |input: &OptionChain| {
            assert_invalid_query(score_quotes(&fit.surface, input, 0.0));
            assert_invalid_query(audit_surface(&fit.surface, Some(input), 1e-6, 1e-3));
        };

        // A crossed spread at a valid strike can pass downstream pricing and pair counting.
        let quote = &mut chain.expiries[0].quotes[0];
        quote.bid = Some(2.0);
        quote.ask = Some(1.0);
        assert_rejected(&chain);

        // Identical NaN bits across expiries used to count as a shared strike.
        for expiry in &mut chain.expiries {
            expiry.quotes = vec![Quote::put(f64::NAN, 1000.0, 1001.0)];
        }
        assert_rejected(&chain);
    }
    Ok(())
}

#[test]
fn standalone_checks_validate_tolerances_and_contract_conventions() -> Result<()> {
    let mut chain = load_fixture("EXT_BIMODAL_EVENT");
    let surface = unfold(&chain)?.surface;
    for tol in [-1.0, f64::NAN, f64::INFINITY] {
        assert_invalid_query(score_quotes(&surface, &chain, tol));
        assert_invalid_query(audit_surface(&surface, None, tol, 0.0));
        assert_invalid_query(audit_surface(&surface, None, 0.0, tol));
    }
    chain.spec = ContractSpec::linear_spot(American);
    assert_invalid_query(score_quotes(&surface, &chain, 0.0));
    assert_invalid_query(audit_surface(&surface, Some(&chain), 0.0, 0.0));
    Ok(())
}

#[test]
fn butterfly_audit_is_idempotent_on_the_default_fit() -> Result<()> {
    let chain = load_fixture("ext_5min_0dte");
    let fit = unfold(&chain)?;
    let report = fit.audit.expect("default audit");
    assert!(report.passed);
    assert!(report.shape.max_butterfly_violation <= report.shape.tolerance);
    assert!(report.distribution.min_density >= 0.0);

    let repeated = audit_surface(&fit.surface, Some(&chain), report.shape.tolerance, 0.0)?;
    assert_eq!(repeated, report);
    Ok(())
}

#[test]
fn butterfly_audit_passes_after_calendar_refinement() -> Result<()> {
    let mut chain = load_fixture("ext_5min_0dte");
    // Invert the last two smiles to force crossings between knots.
    let [_, near, far] = chain.expiries.as_mut_slice() else {
        unreachable!()
    };
    std::mem::swap(&mut near.quotes, &mut far.quotes);
    let mut cfg = FitConfig::default();
    // Compare the unrefined surface to the default certified fit.
    let tol = 1e-7;
    cfg.spline.max_cal_refinements = 0;
    let fit = unfold_with(&chain, &cfg)?;
    let unrefined = audit_surface(&fit.surface, Some(&chain), tol, 0.0)?;
    assert!(!unrefined.passed);
    assert!(unrefined.shape.passed);
    assert!(unrefined.distribution.passed);
    let calendar = unrefined.calendar.expect("unrefined calendar");
    assert_eq!(calendar.passed, Some(false));
    assert!(calendar.max_violation.expect("maximum violation") > tol);

    let fit = unfold(&chain)?;
    let refined = audit_surface(&fit.surface, Some(&chain), tol, 0.0)?;
    assert!(refined.passed);
    assert!(refined.shape.passed);
    let calendar = refined.calendar.expect("refined calendar");
    assert_eq!(calendar.passed, Some(true));
    assert!(calendar.max_violation.expect("maximum violation") <= tol);
    Ok(())
}

#[test]
fn butterfly_audit_passes_after_two_american_iterations() -> Result<()> {
    let mut chain = load_fixture("ext_5min_0dte");
    chain.spec = ContractSpec::linear_spot(American);
    let mut cfg = FitConfig::default();
    cfg.american.max_iterations = 2;
    cfg.american.tolerance_ticks = f64::MAX;
    let fit = unfold_with(&chain, &cfg)?;
    assert_eq!(fit.diagnostics.american_iterations, 2);
    let report = fit.audit.expect("audit");
    assert!(report.shape.passed && report.distribution.passed);
    assert!(report.shape.max_butterfly_violation <= report.shape.tolerance);
    Ok(())
}

#[test]
fn audit_reports_the_tolerance_used_by_each_check()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let fit = unfold(&load_fixture("ext_bimodal_event"))?;
    let tol = 2e-7;
    let report = audit_surface(&fit.surface, None, tol, 0.05)?;
    let shape = report.shape;
    let dist = report.distribution;
    let calendar = report.calendar.ok_or("missing calendar")?;

    assert!(shape.passed && dist.passed && calendar.passed == Some(true));
    assert!(shape.all_finite);
    assert_eq!(shape.tolerance, tol);
    assert!(shape.min_slope >= -1.0 - tol && shape.max_slope <= tol);
    assert!(shape.max_butterfly_violation <= tol);
    assert!(dist.min_density >= 0.0);
    assert_eq!(dist.tolerance, 1e-4);
    assert!(dist.max_mass_error <= dist.tolerance && dist.max_mean_error <= dist.tolerance);
    assert_eq!(calendar.tolerance, tol);
    assert!(calendar.max_violation.ok_or("missing maximum violation")? <= tol);
    assert_eq!(calendar.skipped_pairs, 0);
    Ok(())
}

#[test]
fn calendar_checks_follow_expiry_count_and_contract_spec()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut single = load_fixture("syn_american_discrete_div");
    single.expiries.truncate(1);
    let report = unfold(&single)?.audit.ok_or("missing audit")?;
    assert!(report.calendar.is_none());
    assert!(report.american_calendar.is_none());

    let mut futures = load_fixture("syn_futures_style_margin");
    futures.spec = ContractSpec::linear_futures(American, FuturesStyle);
    for chain in [load_fixture("ext_bimodal_event"), futures] {
        let report = unfold(&chain)?.audit.ok_or("missing audit")?;
        let check = report.calendar.ok_or("missing calendar")?;
        if chain.spec.is_futures() {
            assert_eq!((check.passed, check.max_violation), (None, None));
            assert_eq!((check.checked_pairs, check.skipped_pairs), (0, 2));
        } else {
            assert_eq!(check.passed, Some(true));
            assert_eq!((check.checked_pairs, check.skipped_pairs), (1, 0));
        }
        assert!(report.american_calendar.is_none());
    }
    Ok(())
}

fn disjoint_american_chain(early_forward: f64, later_forward: f64) -> OptionChain {
    // With the same total variance, increasing the forward pushes the
    // later put below the earlier one. The grids start disjoint.
    let tick = 0.01;
    let expiry = |time, forward: f64, start: i32| {
        let mut quotes = Vec::new();
        for index in 0..=10 {
            let k = f64::from(start + 4 * index);
            let call = 100. * reference_call(k / forward, 0.15_f64.powi(2));
            let put = call - 100. * (1. - k / forward);
            // A quoted American midpoint must cover exercise today even
            // when the European generator discounts a deep put below it.
            let call = call.max(100. - k);
            let put = put.max(k - 100.);
            quotes.push(Quote::call(k, call - tick, call + tick));
            quotes.push(Quote::put(k, put - tick, put + tick));
        }
        ExpiryQuotes::new(time, quotes)
    };
    let mut chain = OptionChain::new(
        ContractSpec::linear_spot(American),
        tick,
        vec![
            expiry(0.25, early_forward, 80),
            expiry(0.5, later_forward, 81),
        ],
    );
    chain.spot_ref = Some(100.);
    chain
}

#[test]
fn american_calendar_refines_nearly_tied_prices_before_passing() -> Result<()> {
    let mut chain = disjoint_american_chain(100., 104.);
    // The default update budget must remain available through repeated certification.
    let separate = unfold(&chain)?.surface;
    let strike = 99.;
    let gap = |surface: &Surface| -> Result<f64> {
        let refined = |index| -> Result<f64> {
            let expiry = surface.expiry(index).unwrap();
            let price = |steps| {
                expiry
                    .pricer()
                    .with_min_tree_steps(steps)?
                    .price(Put, strike)
            };
            Ok(price(200)?.midpoint(price(201)?))
        };
        Ok(refined(0)? - refined(1)?)
    };
    for expiry in &mut chain.expiries {
        expiry.quotes.push(Quote::ask_only(Call, strike, 100.));
    }
    let tolerance = 0.75 * chain.tick;
    assert!(gap(&separate)? > tolerance);
    let before = audit_surface(&separate, Some(&chain), 1e-6, 1e-3)?
        .american_calendar
        .expect("spot calendar");
    assert_eq!(before.passed, Some(false));
    assert_eq!(before.worst.unwrap().kind, Put);
    let fit = unfold(&chain)?;
    assert!(gap(&fit.surface)? <= tolerance);
    assert_eq!(
        fit.audit.unwrap().american_calendar.unwrap().passed,
        Some(true)
    );
    Ok(())
}

#[test]
fn american_calendar_reprices_the_unquoted_right_on_the_final_surface() -> Result<()> {
    let mut chain = disjoint_american_chain(100., 103.);
    let separate = unfold(&chain)?.surface;

    // A nonbinding call ask creates a shared strike. The put is still
    // unquoted, but it must now pass the same fixed-strike check.
    for expiry in &mut chain.expiries {
        expiry.quotes.push(Quote::ask_only(Call, 110., 100.));
    }
    let before = audit_surface(&separate, Some(&chain), 1e-6, 1e-3)?
        .american_calendar
        .expect("spot calendar");
    assert_eq!(before.passed, Some(false));
    assert_eq!(before.worst.expect("inverted put").kind, Put);

    let fit = unfold(&chain)?;
    let after = fit
        .audit
        .expect("audit")
        .american_calendar
        .expect("spot calendar");
    assert_eq!(after.passed, Some(true));
    let config = FitConfig {
        run_audit: false,
        ..Default::default()
    };
    let unchecked = unfold_with(&chain, &config)?;
    for (a, b) in fit.surface.expiries().zip(unchecked.surface.expiries()) {
        assert_eq!(a.price(Put, 110.)?, b.price(Put, 110.)?);
    }
    Ok(())
}

#[test]
fn american_calendar_distinguishes_partial_coverage_from_no_comparisons() -> Result<()> {
    let mut chain = load_fixture("syn_american_discrete_div");
    let fit = unfold(&chain)?;
    let report = fit.audit.expect("audit");
    assert_eq!(
        report.calendar.expect("normalized calendar").checked_pairs,
        4
    );
    let calendar = report.american_calendar.expect("American calendar");
    // Only the last pair shares a strike (77.2). Each strike checks both calls and puts.
    assert_eq!((calendar.checked_pairs, calendar.total_pairs), (1, 4));
    assert_eq!(calendar.comparisons, 2);
    assert_eq!(calendar.tolerance, 0.75 * chain.tick);
    assert_eq!(calendar.max_violation, Some(0.0));
    assert_eq!(calendar.passed, Some(true));
    assert!(report.passed);

    for expiry in &mut chain.expiries {
        expiry.quotes.retain(|q| q.strike != 77.2);
    }
    for input in [None, Some(&chain)] {
        let report = audit_surface(&fit.surface, input, 1e-6, 0.05)?;
        let calendar = report.american_calendar.as_ref().expect("applicable check");
        assert_eq!((calendar.checked_pairs, calendar.total_pairs), (0, 4));
        assert_eq!(calendar.comparisons, 0);
        assert_eq!(calendar.tolerance, 0.05);
        assert_eq!(calendar.passed, None);
        assert_eq!(calendar.max_violation, None);
        assert!(calendar.worst.is_none());
        assert!(report.passed);

        let json = serde_json::to_value(&report).expect("encode audit");
        assert_eq!(
            json["american_calendar"].get("passed"),
            Some(&serde_json::Value::Null)
        );
        assert_eq!(
            serde_json::from_value::<AuditReport>(json).expect("decode audit"),
            report
        );
    }
    Ok(())
}

#[test]
fn expiry_access_uses_fitted_order_and_exact_labels() {
    let mut chain = load_fixture("SYN_CRYPTO_INVERSE_PURE");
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
fn interpolation_preserves_listed_carry_columns() -> Result<()> {
    let mut named = load_fixture("SYN_FUTURES_STYLE_MARGIN");
    for (j, expiry) in named.expiries.iter_mut().enumerate() {
        expiry.delivery = Some(format!("future-{j}"));
    }
    let mut without_spot = load_fixture("SYN_CRYPTO_INVERSE_PURE");
    without_spot.spot_ref = None;
    for chain in [
        load_fixture("SYN_AMERICAN_DISCRETE_DIV"),
        load_fixture("SYN_CRYPTO_INVERSE_PURE"),
        without_spot,
        load_fixture("EXT_LIMIT_UP_FUT"),
        named,
    ] {
        let fit = unfold(&chain)?;
        let curve = fit.surface.carry();
        for (j, &maturity) in curve.maturities().iter().enumerate() {
            let expected = CarryPoint {
                maturity,
                forward: curve.forwards()[j],
                discount_factor: curve.discount_factors().map(|d| d[j]),
                prepaid_forward: curve.prepaid_forwards().map(|a| a[j]),
                zero_rate: curve.zero_rates().map(|r| r[j]),
                implied_yield: curve.implied_yields().map(|q| q[j]),
            };
            let listed = fit.surface.expiry(j).unwrap();
            let view = fit.surface.interpolate_expiry_with(
                maturity,
                CarryQuery {
                    delivery: listed.delivery(),
                    ..Default::default()
                },
            )?;
            assert_eq!(view.carry(), expected);
            let actual = view.distribution();
            let reference = listed.distribution();
            for k in [
                0.,
                0.7 * listed.forward(),
                listed.forward(),
                1.2 * listed.forward(),
            ] {
                for kind in [Call, Put] {
                    assert_eq!(
                        view.european_price(kind, k)?,
                        listed.european_price(kind, k)?
                    );
                }
                if k > 0. {
                    assert_eq!(view.iv(k)?, listed.iv(k)?);
                }
                assert_eq!(actual.density(k), reference.density(k));
                assert_eq!(actual.cdf(k), reference.cdf(k));
            }
            assert_eq!(actual.quantile(0.8), reference.quantile(0.8));
            assert_eq!(actual.mean()?, reference.mean()?);
            assert_eq!(actual.moments()?, reference.moments()?);
            assert_eq!(actual.mode()?, reference.mode()?);
            assert_eq!(actual.quoted_mass(), reference.quoted_mass());
            for dividends in [
                DividendPolicy::Smooth,
                DividendPolicy::DiscreteAtEstimatedTime,
            ] {
                let query = CarryQuery {
                    delivery: curve.deliveries()[j].as_deref(),
                    dividends,
                };
                assert_eq!(curve.interpolate_with(maturity, query)?, expected);
            }
        }
    }
    Ok(())
}

#[test]
fn single_inverse_expiry_contracts_only_with_supplied_spot() -> Result<()> {
    let mut chain = load_fixture("SYN_CRYPTO_INVERSE_PURE");
    chain.expiries.truncate(1);
    let surface = unfold(&chain)?.surface;
    let t = surface.maturities()[0];
    surface.interpolate_expiry(t)?;
    surface.interpolate_expiry(t - 1e-13)?;
    let short = surface.interpolate_expiry(t / 2.)?;
    let f = short.forward();
    assert!(short.european_price(Call, f)? > 0.);
    assert_abs_diff_eq!(
        short.european_price(Call, 0.9 * f)? - short.european_price(Put, 0.9 * f)?,
        0.1,
        epsilon = 1e-14
    );
    assert_eq!(
        surface.interpolate_expiry(t + 1e-13).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    chain.spot_ref = None;
    let surface = unfold(&chain)?.surface;
    surface.interpolate_expiry(t)?;
    for maturity in [t - 1e-13, t / 2.] {
        assert_eq!(
            surface.interpolate_expiry(maturity).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    Ok(())
}

#[test]
fn inverse_blend_keeps_coin_premiums_at_fixed_moneyness() -> Result<()> {
    let mut chain = load_fixture("SYN_CRYPTO_INVERSE_PURE");
    chain.expiries.truncate(2);
    let surface = unfold(&chain)?.surface;
    let lo = surface.expiry(0).unwrap();
    let hi = surface.expiry(1).unwrap();
    let mid = surface.interpolate_expiry((lo.maturity() + hi.maturity()) / 2.)?;
    for kind in [Call, Put] {
        let a = lo.european_price(kind, 0.97 * lo.forward())?;
        let b = hi.european_price(kind, 0.97 * hi.forward())?;
        assert_abs_diff_eq!(
            mid.european_price(kind, 0.97 * mid.forward())?,
            (a + b) / 2.,
            epsilon = 1e-12
        );
    }
    Ok(())
}

#[test]
fn inverse_interpolation_needs_spot_only_before_first_expiry() -> Result<()> {
    let mut chain = load_fixture("SYN_CRYPTO_INVERSE_PURE");
    let fit = unfold(&chain)?;
    let curve = fit.surface.carry();
    let t = curve.maturities()[0];
    let first = curve.forwards()[0];
    let short = curve.interpolate(t / 2.0)?;
    assert_abs_diff_eq!(
        short.forward,
        (curve.spot().unwrap() * first).sqrt(),
        epsilon = 1e-9
    );
    chain.spot_ref = None;
    let fit = unfold(&chain)?;
    let curve = fit.surface.carry();
    assert_eq!(
        curve.interpolate(t / 2.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let mid = (t + curve.maturities()[1]) / 2.0;
    assert_abs_diff_eq!(
        curve.interpolate(mid)?.forward,
        (curve.forwards()[0] * curve.forwards()[1]).sqrt(),
        epsilon = 1e-9
    );
    Ok(())
}

#[test]
fn spot_interpolation_anchors_at_spot_and_steps_only_at_the_dividend_midpoint() -> Result<()> {
    let fit = unfold(&load_fixture("SYN_AMERICAN_DISCRETE_DIV"))?;
    let curve = fit.surface.carry();
    let last = *curve.maturities().last().unwrap();
    for t in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -1.0,
        0.0,
        last + 0.01,
    ] {
        assert_eq!(
            fit.surface.interpolate_expiry(t).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            curve.interpolate(t).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    let named = CarryQuery {
        delivery: Some("A"),
        ..Default::default()
    };
    assert_eq!(
        curve.interpolate_with(last, named).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let spot = curve.spot().unwrap();
    let short = curve.interpolate(1e-18)?;
    assert_abs_diff_eq!(
        short.zero_rate.unwrap(),
        curve.zero_rates().unwrap()[0],
        epsilon = 1e-14
    );
    assert_abs_diff_eq!(
        short.implied_yield.unwrap(),
        curve.implied_yields().unwrap()[0],
        epsilon = 1e-14
    );
    assert_abs_diff_eq!(short.forward, spot, epsilon = 1e-7);
    assert_abs_diff_eq!(short.discount_factor.unwrap(), 1.0, epsilon = 1e-9);

    let event = curve.dividends().unwrap()[0];
    let mid = event.estimated_time;
    let a = curve.prepaid_forwards().unwrap();
    let d = curve.discount_factors().unwrap();
    let smooth = curve.interpolate(mid)?;
    let prepaid = (a[0] * a[1]).sqrt();
    let discount = (d[0] * d[1]).sqrt();
    assert_abs_diff_eq!(smooth.prepaid_forward.unwrap(), prepaid, epsilon = 1e-10);
    assert_abs_diff_eq!(smooth.forward, prepaid / discount, epsilon = 1e-10);
    assert_abs_diff_eq!(
        smooth.zero_rate.unwrap(),
        -discount.ln() / mid,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        smooth.implied_yield.unwrap(),
        -(prepaid / spot).ln() / mid,
        epsilon = 1e-12
    );

    let query = CarryQuery {
        dividends: DividendPolicy::DiscreteAtEstimatedTime,
        ..Default::default()
    };
    let discrete = |t| {
        curve
            .interpolate_with(t, query)
            .unwrap()
            .prepaid_forward
            .unwrap()
    };
    let stepped = fit.surface.interpolate_expiry_with(mid, query)?;
    assert_eq!(stepped.carry(), curve.interpolate_with(mid, query)?);
    assert_eq!(stepped.european_price(Call, 0.)?, discrete(mid));
    assert_ne!(
        stepped.forward(),
        fit.surface.interpolate_expiry(mid)?.forward()
    );
    let short = curve.maturities()[0] / 2.;
    assert_eq!(
        fit.surface.interpolate_expiry(short)?.carry(),
        curve.interpolate(short)?
    );
    let before = discrete(mid - 1e-12);
    let after = discrete(mid);
    assert!(after > 0.0);
    assert_abs_diff_eq!(before - after, event.present_value, epsilon = 1e-8);
    assert_abs_diff_eq!(before / a[0], a[1] / after, epsilon = 1e-10);
    assert_abs_diff_eq!(discrete(event.earliest + 1e-12), a[0], epsilon = 1e-8);
    assert_abs_diff_eq!(discrete(event.latest - 1e-12), a[1], epsilon = 1e-8);
    Ok(())
}

#[test]
fn carry_columns_follow_contract_and_maturity_order() {
    for (name, has_discount, has_yield, has_spot) in [
        ("EXT_BIMODAL_EVENT", true, true, true),
        ("EXT_LIMIT_UP_FUT", true, false, false),
        ("SYN_FUTURES_STYLE_MARGIN", false, false, false),
        ("SYN_CRYPTO_INVERSE_PURE", false, false, true),
    ] {
        let mut chain = load_fixture(name);
        chain.expiries.reverse();
        let fit = unfold(&chain).unwrap();
        let curve = fit.surface.carry();
        let n = chain.expiries.len();
        assert_eq!(curve.maturities(), fit.surface.maturities());
        assert_eq!(fit.surface.expiries().len(), n);
        assert_eq!(curve.forwards().len(), n);
        assert_eq!(curve.sources().len(), n);
        assert_eq!(curve.spot().is_some(), has_spot);
        assert_eq!(curve.discount_factors().is_some(), has_discount);
        assert_eq!(curve.prepaid_forwards().is_some(), has_discount);
        assert_eq!(curve.zero_rates().is_some(), has_discount);
        assert_eq!(curve.implied_yields().is_some(), has_yield);
        assert_eq!(curve.dividends().is_some(), has_yield);
        for (j, e) in chain.expiries.iter().rev().enumerate() {
            let expiry = fit.surface.expiry(j).unwrap();
            assert_eq!(expiry.label(), e.label.as_deref());
            assert_eq!(expiry.maturity(), e.maturity);
            assert_eq!(expiry.forward(), curve.forwards()[j]);
            assert_eq!(
                expiry.discount_factor(),
                curve.discount_factors().map(|d| d[j])
            );
            assert_eq!(
                expiry.prepaid_forward(),
                curve.prepaid_forwards().map(|a| a[j])
            );
            assert_eq!(expiry.zero_rate(), curve.zero_rates().map(|r| r[j]));
            assert_eq!(expiry.implied_yield(), curve.implied_yields().map(|q| q[j]));
            assert_eq!(expiry.carry_source(), curve.sources()[j]);
            if let Some(d) = curve.discount_factors() {
                let a = curve.prepaid_forwards().unwrap()[j];
                assert_eq!(curve.forwards()[j], a / d[j]);
                assert_eq!(curve.zero_rates().unwrap()[j], -d[j].ln() / e.maturity);
                if let Some(q) = curve.implied_yields() {
                    let ratio = (-q[j] * e.maturity).exp();
                    assert_abs_diff_eq!(ratio, a / curve.spot().unwrap(), epsilon = 1e-14);
                }
            }
        }
    }
}

#[test]
fn upfront_european_futures_keep_and_reprice_discounted_itm_pairs() -> Result<()> {
    let mut quotes = Vec::new();
    for k in [95.0, 100.0, 105.0] {
        let call = 95.0 * reference_call(k / 100.0, 0.03_f64.powi(2));
        let put = call - 0.95 * (100.0 - k);
        quotes.push(Quote::call(k, call - 0.005, call + 0.005));
        quotes.push(Quote::put(k, put - 0.005, put + 0.005));
    }
    let mut expiry = ExpiryQuotes::new(1.0, quotes);
    expiry.public_forward = Some(100.0);
    let mut chain = OptionChain::new(
        ContractSpec::linear_futures(European, Upfront),
        0.01,
        vec![expiry],
    );
    let fit = unfold(&chain)?;
    let fitted = fit.surface.expiry(0).unwrap();
    assert!(matches!(
        fit.surface.carry().sources(),
        [CarrySource::JointFit {
            parity_pairs: 3,
            public_forward_weight,
        }] if public_forward_weight.is_some_and(|w| w.is_finite() && w > 0.0)
    ));
    assert_abs_diff_eq!(fitted.forward(), 100.0, epsilon = 1e-5);
    assert_abs_diff_eq!(fitted.discount_factor().unwrap(), 0.95, epsilon = 0.002);
    for quote in &chain.expiries[0].quotes {
        let (bid, ask) = (quote.bid.unwrap(), quote.ask.unwrap());
        if (quote.kind, quote.strike) == (Call, 95.0) || (quote.kind, quote.strike) == (Put, 105.0)
        {
            assert!(ask < 5.0 - 2.0 * chain.tick);
        }
        let price = fitted.price(quote.kind, quote.strike)?;
        assert!(
            (bid - chain.tick..=ask + chain.tick).contains(&price),
            "{quote:?}: {price}"
        );
    }

    // Tightening the rate cap, immediate exercise or D = 1 raises the floor
    // above both ITM asks. The ATM pair prevents the all-rejected fallback.
    for (exercise, style, max_rate) in [
        (European, Upfront, 0.01),
        (American, Upfront, 0.15),
        (European, FuturesStyle, 0.15),
    ] {
        chain.spec = ContractSpec::linear_futures(exercise, style);
        let mut cfg = FitConfig::default();
        cfg.carry.max_rate = max_rate;
        let fit = unfold_with(&chain, &cfg)?;
        assert!(matches!(
            fit.surface.carry().sources(),
            [CarrySource::JointFit {
                parity_pairs: 1,
                ..
            }]
        ));
    }
    Ok(())
}

fn paired_expiry(time: f64, pairs: &[(f64, [f64; 2], [f64; 2])]) -> ExpiryQuotes {
    let mut quotes = Vec::new();
    for &(k, [call_bid, call_ask], [put_bid, put_ask]) in pairs {
        quotes.push(Quote::call(k, call_bid, call_ask));
        quotes.push(Quote::put(k, put_bid, put_ask));
    }
    ExpiryQuotes::new(time, quotes)
}

fn retained_pairs(expiry: Expiry<'_>) -> usize {
    match expiry.carry_source() {
        CarrySource::JointFit { parity_pairs, .. } => parity_pairs,
        other => panic!("expected joint fit, got {other:?}"),
    }
}

fn check_spreads(chain: &OptionChain, clean: &[usize], noise: f64) -> Result<Surface> {
    let surface = audited_surface(chain)?;
    assert_eq!(clean.len(), chain.expiries.len());
    let tolerance = noise + 0.01 * chain.tick;
    for (i, &count) in clean.iter().enumerate() {
        let expiry = surface.expiry(i).unwrap();
        assert!(expiry.forward() > 0.0);
        let discount = expiry.discount_factor().unwrap_or(1.0);
        // Each fixture lists clean pairs first, followed by any outlier.
        for pair in chain.expiries[i].quotes[..2 * count].chunks_exact(2) {
            let (call, put) = (&pair[0], &pair[1]);
            let gap = discount * (expiry.forward() - call.strike);
            let lower = call.bid.unwrap() - put.ask.unwrap() - tolerance;
            let upper = call.ask.unwrap() - put.bid.unwrap() + tolerance;
            assert!((lower..=upper).contains(&gap), "{call:?} {put:?} gap={gap}");
        }
    }
    Ok(surface)
}

#[test]
fn long_dated_spreads_can_support_a_positive_forward_when_midpoints_do_not() -> Result<()> {
    let spec = ContractSpec::linear_spot(European);
    let long = |pairs: &[_]| paired_expiry(10.0, pairs);
    let shallow = long(&[
        (140.0, [9.70, 10.10], [45.90, 46.30]),
        (140.5, [9.68, 10.08], [45.98, 46.38]),
    ]);
    // F = 10, D = 0.30 fits both spreads, even alongside a short expiry at F = 3.
    let discounted =
        |put100, put110| long(&[(100.0, [0.99, 1.01], put100), (110.0, [0.89, 0.91], put110)]);
    let narrow = discounted([27.99, 28.01], [30.89, 30.91]);
    let short = paired_expiry(1.0, &[(3.0, [0.50; 2], [0.50; 2])]);
    let combined = vec![short, discounted([27.99, 28.81], [30.09, 30.91])];
    // The same line just touches all three spreads here.
    let touching = long(&[
        (100.0, [0.95, 0.96], [27.96, 28.15]),
        (101.0, [0.94, 0.95], [28.23, 28.24]),
        (102.0, [0.91, 0.92], [28.52, 28.53]),
    ]);
    let chain = |expiries| OptionChain::new(spec, 0.01, expiries);
    check_spreads(&chain(vec![shallow]), &[2], 0.0)?;
    check_spreads(&chain(vec![narrow]), &[2], 0.0)?;
    check_spreads(&chain(combined), &[1, 2], 0.0)?;
    check_spreads(&chain(vec![touching]), &[3], 0.0)?;
    Ok(())
}

#[test]
fn long_dated_discount_cap_applies_across_independent_futures() -> Result<()> {
    // The five-year pairs pin D = 0.5, capping the ten-year prepaid forward at 0.5 * 100 - 49 = 1.
    let five = [(6.0, [1.00; 2], [1.00; 2]), (10.0, [0.50; 2], [2.50; 2])];
    let ten = [
        (100.0, [0.50; 2], [49.50; 2]),
        (101.0, [0.49; 2], [49.99; 2]),
        (102.0, [0.48; 2], [50.48, 50.88]),
    ];
    let mut short = paired_expiry(5.0, &five);
    let mut long = paired_expiry(10.0, &ten);
    short.delivery = Some("A".into());
    long.delivery = Some("B".into());
    let spec = ContractSpec::linear_futures(European, Upfront);
    let chain = OptionChain::new(spec, 0.01, vec![short, long]);
    let surface = check_spreads(&chain, &[2, 3], 0.0)?;
    let long = surface.expiry(1).unwrap();
    assert!(long.discount_factor().unwrap() <= 0.50 + 1e-4);
    assert!(long.prepaid_forward().unwrap() <= 1.0 + chain.tick);
    Ok(())
}

#[test]
fn long_dated_parity_survives_a_bad_endpoint_call() -> Result<()> {
    let raised = [
        (140.0, 10.00, 46.00),
        (141.0, 9.80, 46.70),
        (142.0, 9.61, 47.41),
        (143.0, 1.45 * 9.43 + 0.03, 48.13),
    ];
    let false_atm = |put110| {
        [
            (100.0, 1.00, 31.00),
            (110.0, 0.90, put110),
            (120.0, 0.81, 38.31),
            (130.0, 42.00, 42.00),
        ]
    };
    let spec = ContractSpec::linear_spot(European);
    let tick = 0.01;
    // For point quotes the middle put misses the clean line by one tick.
    for (pairs, forward, discount, half_width, noise, retained) in [
        (raised, 100.0, 0.90, tick, 0.0, 3..=3),
        (false_atm(34.65), 20.0, 0.375, tick, 0.0, 3..=3),
        (false_atm(34.66), 20.0, 0.375, 0.0, tick, 3..=4),
    ] {
        let spread = |p: f64| [p - half_width, p + half_width];
        let quotes = pairs.map(|(k, c, p)| (k, spread(c), spread(p)));
        let chain = OptionChain::new(spec, tick, vec![paired_expiry(10.0, &quotes)]);
        let surface = check_spreads(&chain, &[3], noise)?;
        let expiry = surface.expiry(0).unwrap();
        assert!(retained.contains(&retained_pairs(expiry)));
        let tolerance = tick.max(noise / discount);
        assert_abs_diff_eq!(expiry.forward(), forward, epsilon = tolerance);
        assert_abs_diff_eq!(expiry.discount_factor().unwrap(), discount, epsilon = 0.002);
    }
    Ok(())
}

#[test]
fn impossible_parity_needs_an_anchor_on_the_same_delivery() -> Result<()> {
    let futures = ContractSpec::linear_futures(European, FuturesStyle);
    for spec in [ContractSpec::linear_spot(European), futures] {
        for spot_ref in [None, Some(1.0)] {
            let chain = |put| {
                let expiry = paired_expiry(0.05, &[(1.0, [0.01; 2], [put; 2])]);
                let mut input = OptionChain::new(spec, 0.01, vec![expiry]);
                input.spot_ref = spot_ref;
                input
            };
            // Even at D = 1 the first two puts imply F <= 0. The last permits F = 0.02.
            for put in [1.01, 1.02] {
                let err = unfold(&chain(put)).unwrap_err();
                assert_eq!(err.kind(), ErrorKind::InsufficientQuotes);
            }
            check_spreads(&chain(0.99), &[1], 0.0)?;
        }
    }

    // A rejected point pair must leave the wider anchor on the same future intact.
    let mut short = paired_expiry(0.5, &[(100.0, [4.95, 5.05], [4.95, 5.05])]);
    let mut long = paired_expiry(1.0, &[(150.0, [1.0; 2], [151.01; 2])]);
    short.delivery = Some("A".into());
    long.delivery = short.delivery.clone();
    let shared = OptionChain::new(futures, 0.01, vec![short, long]);
    let surface = check_spreads(&shared, &[1, 0], 0.0)?;
    assert_eq!(retained_pairs(surface.expiry(1).unwrap()), 0);
    let forwards = surface.carry().forwards();
    assert_abs_diff_eq!(forwards, &[100.0; 2][..], epsilon = shared.tick);
    Ok(())
}

#[test]
fn distant_strikes_do_not_disable_a_clean_discounted_publication() -> Result<()> {
    let spec = ContractSpec::linear_futures(European, Upfront);
    let chain = |strikes: &[f64], published| {
        let mut quotes = Vec::new();
        for &k in strikes {
            let call = 70.0 * reference_call(k / 100.0, 0.04);
            let put = call - 0.70 * (100.0 - k);
            // This one bad call pushes the preliminary discount to 1.
            let call = call + if k == 86.0 { 1.0 } else { 0.0 };
            quotes.push(Quote::call(k, call - 0.005, call + 0.005));
            quotes.push(Quote::put(k, put - 0.005, put + 0.005));
        }
        let mut slice = ExpiryQuotes::new(6.0, quotes);
        slice.public_forward = Some(published);
        OptionChain::new(spec, 0.01, vec![slice])
    };
    let mut clean = chain(&[94.0, 95.0, 116.5, 117.0, 117.5, 118.0, 119.0], 100.0);
    let distant = chain(&[86.0, 86.5, 87.0, 87.5], 100.0);
    // Removing the opposite legs gives the full publication weight.
    let mut unpaired = clean.clone();
    unpaired.expiries[0]
        .quotes
        .retain(|q| (q.kind == Call) == (q.strike > 100.0));
    let published = audited_surface(&unpaired)?;
    let CarrySource::JointFit {
        parity_pairs: 0,
        public_forward_weight: Some(weight),
    } = published.expiry(0).unwrap().carry_source()
    else {
        panic!("missing publication");
    };
    assert!(weight > 0.0);
    for (input, parity_pairs) in [(&clean, 2), (&distant, 3)] {
        let surface = audited_surface(input)?;
        let expiry = surface.expiry(0).unwrap();
        assert_abs_diff_eq!(expiry.forward(), 100.0, epsilon = input.tick);
        assert_abs_diff_eq!(expiry.discount_factor().unwrap(), 0.70, epsilon = 0.002);
        assert_eq!(
            expiry.carry_source(),
            CarrySource::JointFit {
                parity_pairs,
                public_forward_weight: Some(weight),
            }
        );
    }
    // No legal discount can reconcile the two near strikes with this publication.
    clean.expiries[0].public_forward = Some(107.0);
    assert!(matches!(
        audited_surface(&clean)?.expiry(0).unwrap().carry_source(),
        CarrySource::JointFit {
            parity_pairs: 2,
            public_forward_weight: Some(0.0),
        }
    ));
    Ok(())
}

#[test]
fn an_atm_point_pair_cannot_reprice_discount_on_a_subtick_forward_move() -> Result<()> {
    let fit = |forward| {
        let quotes = vec![
            Quote::call(100.0, 10.0, 10.0),
            Quote::put(100.0, 10.0, 10.0),
        ];
        let mut slice = ExpiryQuotes::new(6.0, quotes);
        slice.public_forward = Some(forward);
        let spec = ContractSpec::linear_futures(European, Upfront);
        audited_surface(&OptionChain::new(spec, 0.01, vec![slice]))
    };
    let atm = fit(100.0)?;
    let base = atm.expiry(0).unwrap();
    for forward in [99.9999, 100.0001] {
        let shifted = fit(forward)?;
        let fitted = shifted.expiry(0).unwrap();
        assert_abs_diff_eq!(
            fitted.discount_factor().unwrap(),
            base.discount_factor().unwrap(),
            epsilon = 1e-4
        );
        assert_abs_diff_eq!(fitted.forward(), base.forward(), epsilon = 1e-4);
    }
    Ok(())
}

#[test]
fn futures_style_parity_keeps_full_public_forward_weight_at_long_tenors() -> Result<()> {
    let mut expiries = Vec::new();
    for t in [1.0, 10.0, 30.0] {
        let mut quotes = Vec::new();
        for k in [92.5, 93.0, 107.0, 107.5] {
            let call = 100.0 * reference_call(k / 100.0, 0.04 * t);
            let put = call - (100.0 - k);
            quotes.push(Quote::call(k, call - 0.005, call + 0.005));
            quotes.push(Quote::put(k, put - 0.005, put + 0.005));
        }
        let mut expiry = ExpiryQuotes::new(t, quotes);
        expiry.public_forward = Some(100.0);
        expiries.push(expiry);
    }
    let chain = OptionChain::new(
        ContractSpec::linear_futures(European, FuturesStyle),
        0.01,
        expiries,
    );
    let fit = unfold(&chain)?;
    let carry = fit.surface.carry();
    assert_eq!(carry.maturities(), &[1.0, 10.0, 30.0]);
    let first = carry.sources()[0];
    assert!(matches!(
        first,
        CarrySource::JointFit {
            parity_pairs: 4,
            public_forward_weight: Some(w),
        } if w.is_finite() && w > 0.0
    ));
    assert_eq!(carry.sources(), &[first; 3]);
    assert_abs_diff_eq!(carry.forwards(), &[100.0; 3][..], epsilon = 1e-5);
    Ok(())
}

#[test]
fn futures_sources_distinguish_active_and_disabled_anchors() {
    let mut chain = load_fixture("SYN_FUTURES_STYLE_MARGIN");
    chain.expiries[1].public_forward = None;
    chain.expiries[2].public_forward = Some(120.0);
    let fit = unfold(&chain).unwrap();
    for (j, source) in fit.surface.carry().sources().iter().enumerate() {
        let CarrySource::JointFit {
            parity_pairs,
            public_forward_weight,
        } = *source
        else {
            panic!("expected joint fit for futures");
        };
        assert!(parity_pairs > 0);
        match j {
            0 => assert!(public_forward_weight.unwrap() > 0.0),
            1 => assert_eq!(public_forward_weight, None),
            _ => assert_eq!(public_forward_weight, Some(0.0)),
        }
    }
}

#[test]
fn inverse_sources_distinguish_missing_data_fallbacks() {
    let mut chain = load_fixture("SYN_CRYPTO_INVERSE_PURE");
    for e in &mut chain.expiries {
        e.quotes.retain(|q| q.kind == OptionKind::Call);
    }
    let fit = unfold(&chain).unwrap();
    let curve = fit.surface.carry();
    assert_eq!(curve.spot(), chain.spot_ref);
    assert_eq!(curve.forwards(), &[chain.spot_ref.unwrap(); 3]);
    assert_eq!(curve.sources(), &[CarrySource::SpotReference; 3]);

    chain.spot_ref = None;
    chain.expiries[0].public_forward = Some(50_000.0);
    chain.expiries[2].public_forward = Some(51_000.0);
    let fit = unfold(&chain).unwrap();
    let curve = fit.surface.carry();
    assert_eq!(curve.spot(), None);
    assert_eq!(
        curve.sources(),
        &[
            CarrySource::PublicForward,
            CarrySource::Interpolated,
            CarrySource::PublicForward
        ]
    );
    let t = curve.maturities();
    let w = (t[1] - t[0]) / (t[2] - t[0]);
    assert_abs_diff_eq!(
        curve.forwards()[1],
        50_000.0 * 1.02_f64.powf(w),
        epsilon = 1e-8
    );

    chain.expiries[0].public_forward = None;
    let fit = unfold(&chain).unwrap();
    assert_eq!(
        fit.surface.carry().sources(),
        &[
            CarrySource::FlatExtrapolation,
            CarrySource::FlatExtrapolation,
            CarrySource::PublicForward
        ]
    );
}

#[test]
fn test_inverse_partial_public_forward_uses_parity_for_missing_expiries() {
    let mut chain = load_fixture("SYN_CRYPTO_INVERSE_PURE");
    let base_out = unfold(&chain).expect("baseline inverse fit");
    let f_base = base_out.surface.carry().forwards();

    // Supply public_forward ONLY on expiry 0
    chain.expiries[0].public_forward = Some(f_base[0]);
    let mixed_out = unfold(&chain).expect("mixed inverse fit");
    let f_mixed = mixed_out.surface.carry().forwards();
    assert_eq!(
        mixed_out.surface.carry().sources(),
        &[
            CarrySource::PublicForward,
            CarrySource::InverseParity,
            CarrySource::InverseParity
        ]
    );

    // Later expiries must still match parity forwards (NOT flat-extrapolated to f_base[0])
    for j in 0..f_base.len() {
        let rel = (f_mixed[j] - f_base[j]).abs() / f_base[j];
        assert!(
            rel < 1e-4,
            "expiry {j}: mixed F={} diverged from parity F={}",
            f_mixed[j],
            f_base[j]
        );
    }
}

#[test]
fn implied_dividends_are_events_within_maturity_windows() {
    let fit = unfold(&load_fixture("SYN_AMERICAN_DISCRETE_DIV")).unwrap();
    let carry = fit.surface.carry();
    assert_eq!(carry.maturities().len(), 5);
    let [event] = carry.dividends().unwrap() else {
        panic!("expected one discrete dividend");
    };
    assert_eq!(event.earliest, carry.maturities()[0]);
    assert_eq!(event.latest, carry.maturities()[1]);
    let midpoint = 0.5 * (event.earliest + event.latest);
    assert_abs_diff_eq!(event.estimated_time, midpoint, epsilon = 1e-12);
    let prepaid = carry.prepaid_forwards().unwrap();
    assert!(event.present_value > 0.0);
    assert!(event.present_value < prepaid[0] - prepaid[1]);
    let d = carry.discount_factors().unwrap();
    let midpoint_discount = (d[0] * d[1]).sqrt();
    assert_abs_diff_eq!(
        event.estimated_cash * midpoint_discount,
        event.present_value,
        epsilon = 1e-12
    );
}

fn dividend_expiry(t: f64, prepaid: f64, rate: f64, tick: f64, count: usize) -> ExpiryQuotes {
    let discount = (-rate * t).exp();
    let forward = prepaid / discount;
    let mut quotes = Vec::new();
    for &k in &[90.0, 95.0, 100.0, 105.0, 110.0][..count] {
        let call = prepaid * reference_call(k / forward, 0.2_f64.powi(2) * t);
        let put = call - discount * (forward - k);
        quotes.push(Quote::call(k, call - tick / 2.0, call + tick / 2.0));
        quotes.push(Quote::put(k, put - tick / 2.0, put + tick / 2.0));
    }
    ExpiryQuotes::new(t, quotes)
}

#[test]
fn discrete_interpolation_tracks_first_and_separated_payments() -> Result<()> {
    // A single American expiry anchors spot independently of the parity pair.
    let expiry = ExpiryQuotes::new(
        0.05,
        vec![Quote::call(100., 2.99, 3.01), Quote::put(100., 5.99, 6.01)],
    );
    let mut single = OptionChain::new(ContractSpec::linear_spot(American), 0.01, vec![expiry]);
    single.spot_ref = Some(100.);
    let tick = 0.01;
    let expiries = [(30., 100.), (37., 98.), (90., 98.), (97., 96.)]
        .map(|(days, prepaid)| dividend_expiry(days / 365., prepaid, 0.04, tick, 5));
    let separated = OptionChain::new(ContractSpec::linear_spot(European), tick, expiries.into());
    let query = CarryQuery {
        dividends: DividendPolicy::DiscreteAtEstimatedTime,
        ..Default::default()
    };
    let fit = unfold(&separated)?;
    let curve = fit.surface.carry();
    let gap = (curve.maturities()[1] + curve.maturities()[2]) / 2.;
    assert_eq!(curve.interpolate_with(gap, query)?, curve.interpolate(gap)?);

    let first = unfold(&single)?;
    for (curve, windows) in [(first.surface.carry(), &[0][..]), (curve, &[1, 3][..])] {
        let events = curve.dividends().unwrap();
        assert_eq!(events.len(), windows.len(), "{events:?}");
        let discrete = |t| {
            curve
                .interpolate_with(t, query)
                .unwrap()
                .prepaid_forward
                .unwrap()
        };
        let a = curve.prepaid_forwards().unwrap();
        for (event, &hi) in events.iter().zip(windows) {
            let start = event.earliest;
            let end = curve.maturities()[hi];
            assert_eq!(event.latest, end);
            let left = if hi == 0 {
                curve.spot().unwrap()
            } else {
                a[hi - 1]
            };
            let right = a[hi];
            let mid = event.estimated_time;
            let before = discrete(mid - 1e-12);
            let after = discrete(mid);
            assert_abs_diff_eq!(before - after, event.present_value, epsilon = 1e-8);
            assert_abs_diff_eq!(
                discrete((start + mid) / 2.),
                (left * before).sqrt(),
                epsilon = 1e-8
            );
            assert_abs_diff_eq!(
                discrete((mid + end) / 2.),
                (after * right).sqrt(),
                epsilon = 1e-8
            );
        }
    }
    Ok(())
}

#[test]
fn european_spot_parity_recovers_known_dividend_pv() -> Result<()> {
    let spot = 100.0;
    let rate = 0.04_f64;
    // Weekly expiries bracket the payment tightly enough to distinguish it from continuous yield.
    let (t0, t1) = (90.0 / 365.0, 97.0 / 365.0);
    let div_cash = 2.0;
    let div_pv = div_cash * (-rate * 0.5 * (t0 + t1)).exp();
    let tick = 0.01;
    // The same dividend must survive with only three pairs as well as five.
    for count in [3, 5] {
        let fit = |pv: f64| {
            let spec = ContractSpec::linear_spot(European);
            let slices = vec![
                dividend_expiry(t0, spot, rate, tick, count),
                dividend_expiry(t1, spot - pv, rate, tick, count),
            ];
            audited_surface(&OptionChain::new(spec, tick, slices))
        };
        let with_dividend = fit(div_pv)?;
        let [event] = with_dividend.carry().dividends().unwrap() else {
            panic!("expected one discrete dividend");
        };
        assert_eq!((event.earliest, event.latest), (t0, t1));
        assert_abs_diff_eq!(event.present_value, div_pv, epsilon = tick);
        assert!(fit(0.0)?.carry().dividends().unwrap().is_empty());
    }
    Ok(())
}

#[test]
fn empty_dividend_schedule_is_distinct_from_an_inapplicable_one() {
    let spot = unfold(&load_fixture("EXT_BIMODAL_EVENT")).unwrap();
    assert!(spot.surface.carry().dividends().unwrap().is_empty());
    for name in [
        "EXT_LIMIT_UP_FUT",
        "SYN_FUTURES_STYLE_MARGIN",
        "SYN_CRYPTO_INVERSE_PURE",
    ] {
        assert!(
            unfold(&load_fixture(name))
                .unwrap()
                .surface
                .carry()
                .dividends()
                .is_none()
        );
    }
}

#[test]
fn test_expiry_iv_strict_inversion() -> Result<()> {
    let chain = load_fixture("EXT_BIMODAL_EVENT");
    let out = unfold(&chain)?;
    let expiry = out.surface.expiry(0).expect("first fitted expiry");
    let pricer = expiry.pricer().normalized();
    let f0 = expiry.forward();
    let t0 = expiry.maturity();
    assert_eq!(expiry.atm_iv(), expiry.iv(f0)?);

    let mut round_trips = 0;
    for mult in [0.75, 0.85, 0.95, 1.0, 1.05, 1.15, 1.30] {
        let k = f0 * mult;
        let c_surf = pricer.european_price(Call, mult)?;
        let iv = expiry.iv(k)?;
        if (0.85..=1.15).contains(&mult) {
            assert!(iv.is_some(), "missing IV at active strike K={k}");
        }
        if let Some(iv) = iv {
            assert!(iv.is_finite() && iv > 0.0, "invalid IV {iv} at K={k}");
            let c_rt = reference_call(mult, iv * iv * t0);
            assert!(
                abs_diff_eq!(c_rt, c_surf, epsilon = 1e-9),
                "mult={mult}: round-trip mismatch c_rt={c_rt} vs c_surf={c_surf}"
            );
            round_trips += 1;
        }
        // Smoothed IV always remains finite and positive
        let iv_sm = expiry.iv_smoothed(k)?;
        assert!(iv_sm.is_finite() && iv_sm > 0.0);
    }
    assert!(
        round_trips >= 5,
        "expected at least five Black-76 round trips, got {round_trips}"
    );
    Ok(())
}

#[test]
fn total_variance_reprices_european_equivalents_across_expiries() -> Result<()> {
    for name in [
        "EXT_BIMODAL_EVENT",
        "SYN_AMERICAN_DISCRETE_DIV",
        "SYN_CRYPTO_INVERSE_PURE",
    ] {
        let surface = unfold(&load_fixture(name))?.surface;
        for expiry in surface.expiries() {
            let f = expiry.forward();
            let pricer = expiry.pricer().normalized();
            assert_eq!(expiry.atm_total_variance(), expiry.total_variance(f)?);
            for x in [0.95, 1.0, 1.05] {
                let k = f * x;
                let iv = expiry.iv(k)?.expect("active strike IV");
                let w = expiry.total_variance(k)?.expect("active strike variance");
                assert_eq!(w, iv * iv * expiry.maturity());
                let price = reference_call(x, w);
                assert!(
                    abs_diff_eq!(price, pricer.european_price(Call, x)?, epsilon = 1e-9),
                    "{name}, K={k}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn volatility_queries_distinguish_invalid_strikes_from_unavailable_iv() -> Result<()> {
    let fit = unfold(&load_fixture("SYN_AMERICAN_DISCRETE_DIV"))?;
    let expiry = fit
        .surface
        .expiry_by_label("2027-01-29")
        .expect("listed expiry");
    for strike in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_invalid_query(expiry.iv(strike));
        assert_invalid_query(expiry.iv_smoothed(strike));
        assert_invalid_query(expiry.total_variance(strike));
    }

    // The remote wing has zero time value but still admits a smoothed IV.
    let far = expiry.forward() * 1e6;
    assert!(expiry.iv_smoothed(far)?.is_finite());
    assert_eq!(expiry.iv(far)?, None);
    assert_eq!(expiry.total_variance(far)?, None);
    Ok(())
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

#[test]
fn test_duplicate_labels_across_expiries_preserve_american_premiums() {
    let chain = load_fixture("SYN_AMERICAN_DISCRETE_DIV");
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
fn test_missing_labels_keep_outliers_local_to_the_quote() {
    let chain = load_fixture("SYN_DIRTY_PARITY_AND_POISON");
    let mut changed = chain.clone();
    for row in changed.expiries.iter_mut().flat_map(|e| &mut e.quotes) {
        row.label = None;
    }
    assert_same_fit(&chain, &changed);
}

#[test]
fn test_one_sided_quotes_do_not_create_parity_pairs() {
    let chain = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![ExpiryQuotes::new(
            0.25,
            vec![
                Quote::ask_only(OptionKind::Call, 100.0, 2.5),
                Quote::bid_only(OptionKind::Put, 100.0, 2.0),
            ],
        )],
    );
    chain.validate().unwrap();
    assert_eq!(
        unfold(&chain).unwrap_err().kind(),
        ErrorKind::InsufficientQuotes
    );
}

#[test]
fn test_one_sided_quotes_act_as_price_bounds_and_skip_scoring() -> Result<()> {
    let strike = 102.5;
    let mut quotes = Vec::new();
    for k in [90.0, 95.0, 100.0, 105.0, 110.0] {
        let call = 100.0 * reference_call(k / 100.0, 0.01);
        let put = call - (100.0 - k);
        quotes.push(Quote::call(k, call - 0.05, call + 0.05));
        quotes.push(Quote::put(k, put - 0.05, put + 0.05));
    }
    let two_sided = quotes.len();
    let chain = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![ExpiryQuotes::new(0.25, quotes)],
    );
    let price = |extra: Option<Quote>| -> Result<f64> {
        let mut input = chain.clone();
        input.expiries[0].quotes.extend(extra);
        let fit = unfold(&input)?;
        assert!(fit.audit.expect("audit").passed);
        assert_eq!(fit.diagnostics.quote_fit.n_evaluated_quotes, two_sided);
        let expiry = fit.surface.expiry(0).expect("fitted expiry");
        let call = expiry.european_price(Call, strike)?;
        assert!(call.is_finite());
        Ok(call)
    };

    let baseline = price(None)?;
    let high = baseline + 5.0 * chain.tick;
    let low = baseline - 5.0 * chain.tick;
    let bid = price(Some(Quote::bid_only(Call, strike, high)))?;
    let ask = price(Some(Quote::ask_only(Call, strike, low)))?;
    assert_abs_diff_ne!(bid, baseline, epsilon = chain.tick);
    assert_abs_diff_ne!(ask, baseline, epsilon = chain.tick);
    assert_abs_diff_eq!(bid, high, epsilon = chain.tick);
    assert_abs_diff_eq!(ask, low, epsilon = chain.tick);

    // Nonbinding quotes should leave the fit within a fraction of a tick.
    for quote in [
        Quote::bid_only(Call, strike, low),
        Quote::ask_only(Call, strike, high),
    ] {
        assert_abs_diff_eq!(price(Some(quote))?, baseline, epsilon = 0.25 * chain.tick);
    }
    Ok(())
}

#[test]
fn test_reject_published_forward_on_linear_spot() {
    let mut chain = load_fixture("EXT_BIMODAL_EVENT");
    chain.expiries[0].public_forward = Some(100.0);
    assert_eq!(
        chain.validate().unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn test_minimal_json_without_optional_fields() {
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
fn test_bid_and_ask_presence_is_independent_of_option_kind() {
    assert!(Quote::call(100.0, 1.0, 1.1).has_bid_and_ask());
    assert!(Quote::put(100.0, 1.0, 1.1).has_bid_and_ask());
    for kind in [OptionKind::Call, OptionKind::Put] {
        assert!(!Quote::bid_only(kind, 100.0, 1.0).has_bid_and_ask());
        assert!(!Quote::ask_only(kind, 100.0, 1.1).has_bid_and_ask());
    }
}

#[test]
fn test_quote_selection_rejects_all_for_inverse() {
    let chain = load_fixture("SYN_CRYPTO_INVERSE_PURE");
    let mut cfg = FitConfig {
        quote_selection: QuoteSelection::OtmOnly,
        ..FitConfig::default()
    };
    unfold_with(&chain, &cfg).unwrap();
    cfg.quote_selection = QuoteSelection::All;
    let err = unfold_with(&chain, &cfg).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
}

#[test]
fn test_quote_selection_controls_whether_an_itm_call_moves_the_fit() -> Result<()> {
    // The pairs anchor the forward at 100. The 95 call has no put to affect carry.
    let chain = |shift| {
        let quotes = vec![
            Quote::call(90.0, 10.99, 11.01),
            Quote::put(90.0, 0.99, 1.01),
            Quote::call(95.0, 6.99 + shift, 7.01 + shift),
            Quote::call(100.0, 3.99, 4.01),
            Quote::put(100.0, 3.99, 4.01),
            Quote::call(110.0, 0.99, 1.01),
            Quote::put(110.0, 10.99, 11.01),
        ];
        OptionChain::new(
            ContractSpec::linear_spot(European),
            0.01,
            vec![ExpiryQuotes::new(0.25, quotes)],
        )
    };
    let shift = 0.25;
    let price_change = |quote_selection| -> Result<f64> {
        let cfg = FitConfig {
            quote_selection,
            ..FitConfig::default()
        };
        let before = unfold_with(&chain(0.0), &cfg)?.surface;
        let after = unfold_with(&chain(shift), &cfg)?.surface;
        let a = before.expiry(0).unwrap();
        let b = after.expiry(0).unwrap();
        assert!(a.forward() > 95.0);
        assert_eq!(a.forward(), b.forward());
        assert_eq!(a.discount_factor().unwrap(), b.discount_factor().unwrap());
        Ok(b.european_price(Call, 95.0)? - a.european_price(Call, 95.0)?)
    };
    assert_eq!(price_change(QuoteSelection::OtmOnly)?, 0.0);
    assert!(price_change(QuoteSelection::All)? > shift / 2.0);
    Ok(())
}

#[test]
fn test_quote_selection_preserves_european_carry_and_drives_evaluation() -> Result<()> {
    for name in [
        "EXT_BIMODAL_EVENT",
        "SYN_FUTURES_STYLE_MARGIN",
        "SYN_AMERICAN_DISCRETE_DIV",
        "EXT_LIMIT_UP_FUT",
    ] {
        let chain = load_fixture(name);
        let (all, n_all) = check_quote_selection(name, &chain, QuoteSelection::All)?;
        let (otm, n_otm) = check_quote_selection(name, &chain, QuoteSelection::OtmOnly)?;
        assert!(n_otm > 0 && n_otm < n_all, "{name}");
        // Only American contracts feed the fitted exercise premiums back into carry.
        if chain.spec.exercise() == European {
            assert_eq!(all.carry().forwards(), otm.carry().forwards(), "{name}");
            assert_eq!(
                all.carry().discount_factors(),
                otm.carry().discount_factors(),
                "{name}"
            );
        }
        println!("{name} evaluated quotes: All={n_all}, OtmOnly={n_otm}");
    }
    Ok(())
}

fn check_quote_selection(
    name: &str,
    chain: &OptionChain,
    quote_selection: QuoteSelection,
) -> Result<(Surface, usize)> {
    let cfg = FitConfig {
        quote_selection,
        ..FitConfig::default()
    };
    let fit = unfold_with(chain, &cfg)?;
    let surface = &fit.surface;
    assert_eq!(surface.quote_selection(), quote_selection, "{name}");
    assert_eq!(surface.n_expiries(), chain.expiries.len());

    let expected = chain
        .expiries
        .iter()
        .zip(surface.expiries())
        .map(|(input, expiry)| {
            assert_eq!(input.maturity, expiry.maturity());
            count_qualifying_quotes(&input.quotes, expiry.forward(), quote_selection)
        })
        .sum();
    assert_eq!(
        fit.diagnostics.quote_fit.n_evaluated_quotes, expected,
        "{name} {quote_selection:?}"
    );
    assert_eq!(
        score_quotes(surface, chain, 0.0)?.n_evaluated_quotes,
        expected,
        "{name} {quote_selection:?}"
    );
    Ok((fit.surface, expected))
}

fn count_qualifying_quotes(quotes: &[Quote], forward: f64, selection: QuoteSelection) -> usize {
    let cutoff = forward * (1.0 - 1e-12);
    quotes
        .iter()
        .filter(|q| q.bid.is_some() && q.ask.is_some())
        .filter(|q| {
            selection == QuoteSelection::All
                || match q.kind {
                    Call => q.strike >= cutoff,
                    Put => q.strike < cutoff,
                }
        })
        .count()
}

#[test]
fn test_contract_spec_all_combinations() {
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
fn test_contract_spec_constructors() {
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
fn test_contract_spec_checked_when_reading_a_chain() {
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
fn test_contract_spec_rejects_obsolete_quote_policy() {
    let mut spec = serde_json::to_value(ContractSpec::linear_spot(European)).unwrap();
    assert!(spec.get("quote_side").is_none());
    spec["quote_side"] = "otm".into();
    assert!(serde_json::from_value::<ContractSpec>(spec).is_err());
}

#[test]
fn otm_selection_changes_legs_at_the_atm_tolerance() -> Result<()> {
    let chain = parity_chain(&[95.0, 100.0, 105.0], |_| (0.01, 0.0));
    let surface = audited_surface(&chain)?;
    let forward = surface.expiry(0).unwrap().forward();
    for (distance, selected) in [(2e-12, Put), (0.5e-12, Call)] {
        let k = forward * (1.0 - distance);
        let mut snapshot = chain.clone();
        // The selected side and the unaffected call are in spread. The
        // opposite side is deliberately far from the fitted price.
        let (c, p) = if selected == Call {
            (1.0, 99.0)
        } else {
            (99.0, 1.0)
        };
        snapshot.expiries[0].quotes = vec![
            Quote::call(k, c, c + 10.0),
            Quote::put(k, p, p + 10.0),
            Quote::call(105.0, 1.0, 10.0),
        ];
        let score = score_quotes(&surface, &snapshot, 0.0)?;
        assert_eq!(score.n_evaluated_quotes, 2);
        assert_eq!(score.inside_spread_pct, 100.0);
    }
    Ok(())
}

#[test]
fn excluded_put_cannot_move_the_otm_grid() -> Result<()> {
    let mut slice = ExpiryQuotes::new(0.25, vec![Quote::call(100., 3.95, 4.05)]);
    slice.public_forward = Some(100.);
    let mut chain = OptionChain::new(
        ContractSpec::linear_futures(European, FuturesStyle),
        0.01,
        vec![slice],
    );
    let price = |chain: &OptionChain| -> Result<f64> {
        let surface = unfold(chain)?.surface;
        surface.expiry(0).unwrap().price(Call, 115.)
    };
    let reference = price(&chain)?;
    for quote in [
        Quote::ask_only(Put, 120., 20.10),
        Quote::put(120., 20., 20.10),
        // Reach past the original right join even without a bid.
        Quote::ask_only(Put, 200., 100.10),
    ] {
        chain.expiries[0].quotes.push(quote);
        assert_eq!(price(&chain)?, reference);
        chain.expiries[0].quotes.pop();
    }
    Ok(())
}

#[test]
fn a_maturity_with_only_excluded_quotes_uses_the_same_delivery() -> Result<()> {
    let fit = |strike: f64, tick| -> Result<Surface> {
        let mut put = Quote::ask_only(Put, strike, strike - 100. + 0.1);
        put.tick = Some(tick);
        let mut expiries = vec![
            ExpiryQuotes::new(0.25, vec![Quote::call(100., 3.95, 4.05)]),
            ExpiryQuotes::new(0.5, vec![put]),
        ];
        for e in &mut expiries {
            e.public_forward = Some(100.);
            e.delivery = Some("A".into());
        }
        let chain = OptionChain::new(
            ContractSpec::linear_futures(European, FuturesStyle),
            0.01,
            expiries,
        );
        Ok(unfold(&chain)?.surface)
    };
    let a = fit(120., 0.01)?;
    let b = fit(200., 0.001)?;
    for j in 0..2 {
        let price = |s: &Surface| s.expiry(j).unwrap().price(Call, 115.);
        assert_eq!(price(&a)?, price(&b)?);
    }
    Ok(())
}

#[test]
fn american_put_keeps_earlier_exercise_dates_between_tree_nodes() -> Result<()> {
    let surface = unfold(&disjoint_american_chain(99., 104.))?.surface;
    let near = surface.expiry(0).unwrap();
    let far = surface.expiry(1).unwrap();
    let strike = 200.;
    let earlier = near.discount_factor().unwrap() * (strike - near.forward());
    // A put already benefits from exercising at the earlier maturity,
    // even using only its forward and no optionality.
    assert!(earlier > strike - surface.carry().spot().unwrap());
    for steps in [75, 200, 201] {
        let pricer = far.pricer().with_min_tree_steps(steps)?;
        let price = pricer.price(Put, strike)?;
        let normalized = pricer.normalized().price(Put, strike / far.forward())?;
        assert_abs_diff_eq!(
            normalized * far.prepaid_forward().unwrap(),
            price,
            epsilon = 1e-10
        );
        assert!(
            price + 1e-10 >= earlier,
            "{steps} steps: {price} < {earlier}"
        );
    }
    Ok(())
}

#[test]
fn american_fit_requires_at_least_two_updates() -> Result<()> {
    let chain = load_fixture("syn_american_discrete_div");
    let mut cfg = FitConfig::default();
    cfg.american.tolerance_ticks = f64::MAX;
    cfg.american.max_iterations = 1;
    assert_eq!(
        unfold_with(&chain, &cfg).unwrap_err().kind(),
        ErrorKind::SolverFailure
    );
    cfg.american.max_iterations = 2;
    let fit = unfold_with(&chain, &cfg)?;
    assert_eq!(fit.diagnostics.american_iterations, 2);
    Ok(())
}

#[test]
fn american_exercise_boundary_preserves_midpoint_continuity_and_the_control() -> Result<()> {
    for (kind, k) in [(Call, 98.), (Put, 102.)] {
        let fit = |bid| -> Result<_> {
            let mut expiry = ExpiryQuotes::new(
                0.25,
                vec![
                    Quote::put(92., 0.3, 0.4),
                    Quote::call(100., 1.9, 2.1),
                    Quote::call(108., 0.3, 0.4),
                    match kind {
                        Call => Quote::call(k, bid, 3.5),
                        Put => Quote::put(k, bid, 3.5),
                    },
                ],
            );
            expiry.public_forward = Some(100.);
            let chain = OptionChain::new(
                ContractSpec::linear_futures(American, Upfront),
                0.01,
                vec![expiry],
            );
            let config = FitConfig {
                quote_selection: QuoteSelection::All,
                ..Default::default()
            };
            let fit = unfold_with(&chain, &config)?;
            let e = fit.surface.expiry(0).unwrap();
            assert_abs_diff_eq!(e.forward(), 100., epsilon = 1e-6);
            Ok((e.price(kind, k)?, e.price(Call, 100.)?))
        };
        let (at, control) = fit(2.)?;
        for bid in [1.999, 2.001] {
            let (price, atm) = fit(bid)?;
            assert_abs_diff_eq!(price, at, epsilon = 0.01);
            assert_abs_diff_eq!(atm, control, epsilon = 0.01);
        }
        assert!(fit(3.)?.0 > at + 0.01);
    }
    Ok(())
}

#[test]
fn unpaired_futures_sides_preserve_the_spot_reference() -> Result<()> {
    for side in [Quote::ask_only, Quote::bid_only] {
        let mut input = OptionChain::new(
            ContractSpec::linear_futures(American, Upfront),
            0.01,
            vec![ExpiryQuotes::new(
                0.25,
                vec![
                    Quote::call(100., 3.9, 4.1),
                    side(Call, 102., 3.),
                    side(Put, 102., 5.),
                ],
            )],
        );
        input.spot_ref = Some(100.);
        let fit = unfold(&input)?;
        assert_eq!(fit.surface.carry().sources(), &[CarrySource::SpotReference]);
        assert_eq!(fit.surface.carry().forwards(), &[100.]);
    }
    Ok(())
}

#[test]
fn isolated_american_spot_respects_paired_asks_without_an_external_reference() -> Result<()> {
    let book = paired_expiry(
        90. / 365.,
        &[
            (90., [10.55, 10.65], [0.65, 0.75]),
            (95., [6.77, 6.87], [1.82, 1.92]),
            (100., [3.90, 4.00], [3.90, 4.00]),
            (105., [1.99, 2.09], [6.94, 7.04]),
            (110., [0.89, 0.99], [10.79, 10.89]),
        ],
    );
    let mut chain = OptionChain::new(ContractSpec::linear_spot(American), 0.01, vec![book]);
    let spot = unfold(&chain)?.surface.carry().spot().unwrap();
    assert!((110. - 10.89 - chain.tick..=90. + 10.65 + chain.tick).contains(&spot));
    // This unpaired deep call contradicts every reasonable spot estimate.
    chain.expiries[0].quotes.push(Quote::call(80., 15.9, 16.));
    let changed = unfold(&chain)?.surface.carry().spot().unwrap();
    assert_abs_diff_eq!(changed, spot, epsilon = chain.tick);
    Ok(())
}

#[test]
fn short_american_wings_keep_invertible_time_value_with_only_offers() -> Result<()> {
    let tick = 0.001;
    let time = 7. / 365.;
    let mut quotes = Vec::new();
    for strike in (50..=150).step_by(10) {
        let k = f64::from(strike);
        let call = 100. * reference_call(k / 100., 0.2_f64.powi(2) * time);
        for (kind, mid) in [(Call, call), (Put, call + (k - 100.))] {
            quotes.push(if mid <= tick {
                Quote::ask_only(kind, k, tick)
            } else {
                match kind {
                    Call => Quote::call(k, mid - tick, mid + tick),
                    Put => Quote::put(k, mid - tick, mid + tick),
                }
            });
        }
    }
    let chain = OptionChain::new(
        ContractSpec::linear_futures(American, FuturesStyle),
        tick,
        vec![ExpiryQuotes::new(time, quotes)],
    );
    let surface = unfold(&chain)?.surface;
    let expiry = surface.expiry(0).unwrap();
    for strike in 50..=150 {
        assert!(
            expiry
                .iv(f64::from(strike))?
                .is_some_and(|iv| iv.is_finite() && iv > 0.),
            "strike {strike}"
        );
    }
    Ok(())
}

#[test]
fn american_isolated_spot_keeps_its_anchor_at_exercise() -> Result<()> {
    let fit = |put| {
        let mut input = OptionChain::new(
            ContractSpec::linear_spot(American),
            0.01,
            vec![ExpiryQuotes::new(
                0.25,
                vec![
                    Quote::call(100., 3.9, 4.1),
                    Quote::put(95., 1.9, 2.1),
                    Quote::call(110., 0.01, 0.02),
                    Quote::put(110., put, put),
                ],
            )],
        );
        input.spot_ref = Some(100.);
        unfold(&input)
    };
    let at = fit(10.)?;
    assert_eq!(at.surface.carry().spot(), Some(100.));
    let a = at.surface.expiry(0).unwrap();
    assert_eq!(retained_pairs(a), 1);
    for put in [9.99, 10.01] {
        let other = fit(put)?;
        assert_eq!(other.surface.carry().spot(), Some(100.));
        let b = other.surface.expiry(0).unwrap();
        assert_abs_diff_eq!(a.forward(), b.forward(), epsilon = 0.02);
        assert_abs_diff_eq!(a.price(Put, 110.)?, b.price(Put, 110.)?, epsilon = 0.02);
        assert_abs_diff_eq!(a.price(Put, 95.)?, b.price(Put, 95.)?, epsilon = 0.01);
    }
    Ok(())
}

#[test]
fn american_spot_uses_complementary_bounds_across_expiries() -> Result<()> {
    let book = |t, call, put| ExpiryQuotes::new(t, vec![call, put, Quote::call(102., 4., 4.1)]);
    let fit = |call: Quote, put: Quote| {
        let books = [0.25, 0.5].map(|t| book(t, call.clone(), put.clone()));
        let mut input = OptionChain::new(ContractSpec::linear_spot(American), 0.01, books.into());
        input.spot_ref = Some(100.);
        unfold(&input)
    };
    let lower = fit(
        Quote::bid_only(Call, 100., 5.),
        Quote::ask_only(Put, 100., 4.),
    )?;
    let upper = fit(
        Quote::ask_only(Call, 100., 4.),
        Quote::bid_only(Put, 100., 5.),
    )?;
    for j in 0..2 {
        let a = lower.surface.expiry(j).unwrap();
        let b = upper.surface.expiry(j).unwrap();
        assert!(a.forward() >= 101. - 0.01);
        assert!(b.forward() <= 99. + 0.01);
        assert_eq!(retained_pairs(a), 1);
        assert_eq!(retained_pairs(b), 1);
    }
    assert_eq!(
        fit(
            Quote::bid_only(Call, 100., 5.),
            Quote::bid_only(Put, 100., 4.)
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InsufficientQuotes
    );
    Ok(())
}

#[test]
fn american_publication_distinguishes_bounds_from_centres() -> Result<()> {
    let fit_style = |style, mut quotes: Vec<Quote>, published| -> Result<(f64, f64)> {
        let run = |quotes| -> Result<_> {
            let mut book = ExpiryQuotes::new(0.25, quotes);
            book.public_forward = Some(published);
            let spec = ContractSpec::linear_futures(style, Upfront);
            let surface = unfold(&OptionChain::new(spec, 0.01, vec![book]))?.surface;
            let expiry = surface.expiry(0).unwrap();
            let CarrySource::JointFit {
                public_forward_weight: Some(weight),
                ..
            } = expiry.carry_source()
            else {
                panic!("missing publication");
            };
            Ok((weight, expiry.forward()))
        };
        let result = run(quotes.clone())?;
        quotes.reverse();
        let reversed = run(quotes)?;
        assert_eq!(result.0, reversed.0);
        assert_abs_diff_eq!(result.1, reversed.1, epsilon = 0.01);
        Ok(result)
    };
    let fit = |quotes, published| fit_style(American, quotes, published);
    let pair = |k: f64, forward: f64, half: f64| {
        let call = 5. + 0.5 * (forward - k);
        let put = call + k - forward;
        [
            Quote::call(k, call - half, call + half),
            Quote::put(k, put - half, put + half),
        ]
    };
    let lower = |k, f| {
        [
            Quote::bid_only(Call, k, 6. + f - k),
            Quote::ask_only(Put, k, 6.),
        ]
    };
    let clean = |k: i32| pair(k.into(), 100., 0.01);
    let centres: Vec<_> = (98..=102).flat_map(clean).collect();
    let (full, forward) = fit(centres.clone(), 100.)?;
    assert!(full > 0.);
    assert_abs_diff_eq!(forward, 100., epsilon = 0.01);
    // Two stale centres at 104 cannot overrule seven clean pairs at 100.
    let mut mixed: Vec<_> = (97..=103).flat_map(clean).collect();
    mixed.extend([104., 105.].into_iter().flat_map(|k| pair(k, 104., 0.01)));
    for style in [European, American] {
        assert_eq!(fit_style(style, mixed.clone(), 100.)?.0, full);
    }
    for count in [0, 6, 12] {
        let mut quotes = centres.clone();
        quotes.extend((0..count).flat_map(|i| lower(92. + 0.5 * f64::from(i), 96.)));
        let (weight, forward) = fit(quotes, 105.)?;
        assert_eq!(weight, 0.);
        assert_abs_diff_eq!(forward, 100., epsilon = 0.01);
    }
    // Broad centres admit 96.5, but independent lower bounds require 100.
    let mut broad: Vec<_> = (98..=102)
        .flat_map(|k| pair(k.into(), 100., 1.81))
        .collect();
    broad.extend((92..98).flat_map(|k| lower(k.into(), 100.)));
    assert_eq!(fit(broad, 96.5)?.0, 0.);
    // With fewer than two centres, both lower edges survive completion.
    for (edge, complete) in [(lower(100., 100.), false), (clean(100), true)] {
        let mut quotes = vec![Quote::call(103., 4., 4.1), Quote::put(97., 4., 4.1)];
        quotes.extend(lower(99., 100.));
        quotes.extend([
            Quote::ask_only(Call, 101., 5.1),
            Quote::bid_only(Put, 101., 6.),
        ]);
        quotes.extend(edge);
        quotes.extend((90..94).flat_map(|k| lower(k.into(), 94.)));
        assert_eq!(fit(quotes.clone(), 95.)?.0, 0.);
        quotes.extend([Quote::call(95., 5., 5.1), Quote::put(95., 5., 5.1)]);
        let weight = fit(quotes, 95.)?.0;
        if complete {
            // Two centres now split between 95 and 100.
            assert!(weight > 0. && weight < full);
        } else {
            assert_eq!(weight, 0.);
        }
    }
    let mut outliers = vec![Quote::call(100., 5., 5.1)];
    outliers.extend(lower(99., 105.));
    outliers.extend([
        Quote::ask_only(Call, 101., 6.),
        Quote::bid_only(Put, 101., 12.),
    ]);
    assert_eq!(fit(outliers, 100.)?.0, full);
    Ok(())
}

#[test]
fn american_lower_bound_constrains_futures_with_a_spot_reference() -> Result<()> {
    let mut input = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        0.01,
        vec![ExpiryQuotes::new(
            0.25,
            vec![
                Quote::bid_only(Call, 100., 7.),
                Quote::ask_only(Put, 100., 4.),
                Quote::call(102., 4., 4.1),
            ],
        )],
    );
    input.spot_ref = Some(100.);
    let fit = unfold(&input)?;
    let e = fit.surface.expiry(0).unwrap();
    assert_eq!(retained_pairs(e), 1);
    assert!(e.forward() >= 103. - input.tick, "{}", e.forward());
    // The only two-sided quote is now ITM. An explicit OTM restriction
    // must still reject the book even though the default can price it.
    let otm = FitConfig {
        quote_selection: QuoteSelection::OtmOnly,
        ..FitConfig::default()
    };
    assert_eq!(
        unfold_with(&input, &otm).unwrap_err().kind(),
        ErrorKind::InsufficientQuotes
    );
    input.expiries[0].quotes = vec![
        Quote::ask_only(Call, 100., 4.),
        Quote::bid_only(Put, 100., 7.),
        Quote::put(98., 4., 4.1),
    ];
    let mirrored = unfold(&input)?;
    let put = mirrored.surface.expiry(0).unwrap();
    assert_eq!(retained_pairs(put), 1);
    assert!(put.forward() <= 97. + input.tick);
    Ok(())
}

#[test]
fn american_wing_margin_fits_a_tiny_left_join() -> Result<()> {
    let strike = 0.0001;
    let mut book = ExpiryQuotes::new(
        0.25,
        vec![
            Quote::call(100., 3.9, 4.1),
            Quote::call(105., 1.9, 2.1),
            Quote::ask_only(Put, strike, 0.01),
        ],
    );
    book.public_forward = Some(100.);
    let mut input = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        10000.,
        vec![book],
    );
    let fit = unfold(&input)?;
    assert!(fit.audit.unwrap().passed);
    assert!(fit.surface.expiry(0).unwrap().price(Put, strike)? <= strike);

    // Include a second listed put just inside the wing, where time value is resolvable.
    let inner = 2. * strike;
    input.expiries[0]
        .quotes
        .push(Quote::ask_only(Put, inner, 0.01));
    let extended = unfold(&input)?;
    let e = extended.surface.expiry(0).unwrap();
    let price = e.price(Put, inner)?;
    assert!(price > 0. && price <= inner, "{price}");
    assert!(e.iv(inner)?.is_some_and(|iv| iv.is_finite() && iv > 0.));
    assert!(extended.audit.unwrap().passed);
    Ok(())
}

// Independent CRR rollback of the ex-dividend stock, including both
// exercise opportunities immediately before and after the cash payment.
fn dividend_book(payment: f64) -> OptionChain {
    let rate = -0.9875_f64.ln() / 0.375;
    let dt = 1_f64 / 400.;
    let u = (0.07 * dt.sqrt()).exp();
    let d = 1. / u;
    let disc = (-rate * dt).exp();
    let prob = (1. / disc - d) / (u - d);
    let expiry = |n: usize| {
        let cash = |i: usize| {
            if i <= 150 {
                payment * disc.powi(150 - i as i32)
            } else {
                0.
            }
        };
        let stock = 100. - cash(0);
        let price = |kind: OptionKind, k: f64| {
            let mut values = vec![0.; n + 1];
            for i in (0..=n).rev() {
                let mut node = stock * d.powi(i as i32);
                for j in 0..=i {
                    let cont = if i == n {
                        0.
                    } else {
                        disc * (prob * values[j + 1] + (1. - prob) * values[j])
                    };
                    let s = if i == 150 && kind == Put {
                        node
                    } else {
                        node + cash(i)
                    };
                    values[j] = cont.max(match kind {
                        Call => s - k,
                        Put => k - s,
                    });
                    node *= u * u;
                }
            }
            values[0]
        };
        let mut quotes = Vec::new();
        for k in (80..=120).step_by(2).map(f64::from) {
            for kind in [Call, Put] {
                let mid = price(kind, k);
                // Keep a tight central put as a control for changes in the wing.
                let width = if n == 200 && k == 98. && kind == Put {
                    0.01
                } else {
                    0.1
                };
                let make = if kind == Call {
                    Quote::call
                } else {
                    Quote::put
                };
                quotes.push(if mid <= width {
                    Quote::ask_only(kind, k, mid + width)
                } else {
                    make(k, mid - width, mid + width)
                });
            }
        }
        ExpiryQuotes::new(n as f64 * dt, quotes)
    };
    let mut chain = OptionChain::new(
        ContractSpec::linear_spot(American),
        0.01,
        [100, 200, 300].map(expiry).into(),
    );
    chain.spot_ref = Some(100.);
    chain
}

#[test]
fn stale_american_wing_quotes_need_support_from_adjacent_strikes() -> Result<()> {
    let payment = 1.70;
    let chain = dividend_book(payment);
    let tick = chain.tick;
    let check = |input: &OptionChain| -> Result<Surface> {
        let fit = unfold(input)?;
        let carry = fit.surface.carry();
        let events = carry.dividends().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].estimated_time, 0.375);
        assert_abs_diff_eq!(events[0].estimated_cash, payment, epsilon = tick);
        assert_abs_diff_eq!(carry.spot().unwrap(), 100., epsilon = tick);
        let rate = -0.9875_f64.ln() / 0.375;
        for expiry in fit.surface.expiries() {
            let t = expiry.maturity();
            let pv = if t > 0.375 { payment * 0.9875 } else { 0. };
            assert_abs_diff_eq!(
                expiry.forward(),
                (100. - pv) * (rate * t).exp(),
                epsilon = tick
            );
            assert_abs_diff_eq!(
                expiry.discount_factor().unwrap(),
                (-rate * t).exp(),
                epsilon = tick / 100.
            );
        }
        Ok(fit.surface)
    };
    let center = |s: &Surface| s.expiry(1).unwrap().price(Put, 98.);
    let reference = center(&check(&chain)?)?;
    for (expiry, strike, bid, ask, supported) in [
        // A bid touching exercise cannot hide the next informative vertical,
        // even when this weak interval alone would contradict the discount.
        (1, 82., 17.9999999, 20.20, true),
        (1, 82., 18., 20.20, true),
        (1, 82., 18.0000001, 20.20, true),
        (1, 82., 18.0000001, 18.20, true),
        // The expected 20.0125 lies inside both inserted spreads.
        (1, 81., 19.9125, 20.1125, true),
        (1, 81., 19.9325, 20.1325, true),
        // Move the entire vertical interval past the discounted strike gap.
        (1, 81., 20.2125, 20.4125, false),
        (1, 82., 19.225, 19.425, false),
        // Later quotes can confirm or contradict the plateau at 21.
        (2, 80., 20.92, 21.12, true),
        (2, 80., 21.20, 21.40, false),
    ] {
        let mut book = chain.clone();
        let quotes = &mut book.expiries[expiry].quotes;
        if strike == 81. {
            quotes.push(Quote::ask_only(Put, strike, 0.10));
        }
        quotes.retain(|q| q.kind != Call || q.strike != strike);
        quotes.push(Quote::call(strike, bid, ask));
        for _ in 0..2 {
            let surface = if supported {
                check(&book)?
            } else {
                let surface = unfold(&book)?.surface;
                assert!(surface.carry().dividends().unwrap().is_empty());
                surface
            };
            assert_abs_diff_eq!(center(&surface)?, reference, epsilon = tick);
            for expiry in &mut book.expiries {
                expiry.quotes.reverse();
            }
        }
    }
    Ok(())
}

fn check_dividend_book(mut book: OptionChain, reference: &Surface) -> Result<()> {
    for _ in 0..2 {
        let surface = unfold(&book)?.surface;
        let events = surface.carry().dividends().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].estimated_time, 0.375);
        assert_abs_diff_eq!(events[0].estimated_cash, 1.70, epsilon = book.tick);
        for (a, b) in reference.expiries().zip(surface.expiries()) {
            assert_abs_diff_eq!(a.forward(), b.forward(), epsilon = book.tick);
        }
        for expiry in &mut book.expiries {
            expiry.quotes.reverse();
        }
    }
    Ok(())
}

#[test]
fn missing_otm_offers_preserve_american_exercise_evidence() -> Result<()> {
    let chain = dividend_book(1.70);
    let reference = unfold(&chain)?.surface;
    for (kind, strikes) in [(Put, 80. ..=90.), (Call, 110. ..=120.)] {
        for j in 0..3 {
            let mut book = chain.clone();
            let quotes = &mut book.expiries[j].quotes;
            quotes.retain(|q| q.kind != kind || !strikes.contains(&q.strike) || q.bid.is_some());
            assert!(quotes.len() < chain.expiries[j].quotes.len());
            check_dividend_book(book, &reference)?;
        }
        // A live opposite bid precludes the plateau.
        let mut book = chain.clone();
        let strike = if kind == Put { 80. } else { 118. };
        book.expiries[0]
            .quotes
            .retain(|q| q.kind == kind || q.strike == strike || (q.strike - 100.).abs() < 5.);
        let control = unfold(&book)?.surface;
        assert_eq!(control.carry().dividends().unwrap().len(), 1);
        let other = book.expiries[2]
            .quotes
            .iter_mut()
            .find(|q| q.kind == kind && q.strike == strike)
            .unwrap();
        other.bid = Some(chain.tick);
        let blocked = unfold(&book)?.surface;
        assert!(blocked.carry().dividends().unwrap().is_empty());
    }
    Ok(())
}

#[test]
fn exercise_onset_is_continuous_across_the_later_bid() -> Result<()> {
    let mut chain = dividend_book(1.70);
    // Only the outer deep call remains in the first book. An inner plateau
    // would otherwise conceal a discontinuity at the outer strike.
    chain.expiries[0]
        .quotes
        .retain(|q| q.kind != Call || q.strike == 80. || q.strike >= 96.);
    let outer = |book: &ExpiryQuotes| {
        book.quotes
            .iter()
            .position(|q| q.strike == 80. && q.kind == Call)
            .unwrap()
    };
    let bid = chain.expiries[1].quotes[outer(&chain.expiries[1])]
        .bid
        .unwrap();
    let i = outer(&chain.expiries[0]);
    let mut fit = |mid| {
        chain.expiries[0].quotes[i] = Quote::call(80., mid - 0.1, mid + 0.1);
        unfold(&chain)
    };
    let left = fit(bid - 1e-7)?;
    let right = fit(bid + 1e-7)?;
    let (a, b) = (left.surface.carry(), right.surface.carry());
    let cash = |curve: &unfold_core::CarryCurve| {
        let events = curve.dividends().unwrap();
        assert_eq!(events.len(), 1);
        events[0].estimated_cash
    };
    assert_abs_diff_eq!(cash(a), cash(b), epsilon = 1e-4);
    for (x, y) in a.forwards().iter().zip(b.forwards()) {
        assert_abs_diff_eq!(x, y, epsilon = 1e-4);
    }
    Ok(())
}

#[test]
fn one_sided_wing_subdivision_preserves_the_central_fit() -> Result<()> {
    // Stress inconsistent wings against a tight, flat central book. Subdividing
    // a wing vertical adds no information about the central strike spacing.
    let fit = |count: usize, before: f64| {
        let inner = 21. - 2. * 0.9875;
        let books = [0.25, 0.5, 0.75].map(|t| {
            let mut book = ExpiryQuotes::new(t, vec![]);
            for k in [96., 98., 100., 102., 104.] {
                let call = 100. * reference_call(k / 100., 0.15_f64.powi(2) * t);
                let put = call + k - 100.;
                book.quotes.extend([
                    Quote::call(k, call - 0.01, call + 0.01),
                    Quote::put(k, put - 0.01, put + 0.01),
                ]);
            }
            if t == 0.5 {
                for i in 1..=count {
                    let distance = 2. * i as f64 / (count + 1) as f64;
                    let k = 80. + distance;
                    let mid = 21. - 0.9875 * distance;
                    book.quotes.extend([
                        Quote::call(k, mid - 0.1, mid + 0.1),
                        Quote::ask_only(Put, k, 2.),
                    ]);
                }
            }
            let outer = if t == 0.25 { before } else { 21. };
            for (k, mid) in [(80., outer), (82., inner), (118., inner), (120., outer)] {
                let (itm, otm) = if k < 100. {
                    (Quote::call(k, mid - 0.1, mid + 0.1), Put)
                } else {
                    (Quote::put(k, mid - 0.1, mid + 0.1), Call)
                };
                book.quotes.extend([itm, Quote::ask_only(otm, k, 2.)]);
            }
            book
        });
        let mut input = OptionChain::new(ContractSpec::linear_spot(American), 0.01, books.into());
        input.spot_ref = Some(100.);
        unfold(&input)
    };
    // With no rise in either outer price there is no payment signal.
    let flat = fit(1, 21.)?.surface;
    assert!(flat.carry().dividends().unwrap().is_empty());
    let sparse = fit(0, 20.5)?.surface;
    let payments = sparse.carry().dividends().unwrap();
    assert!(!payments.is_empty());
    for count in [1, 12, 19, 50] {
        let dense = fit(count, 20.5)?.surface;
        let events = dense.carry().dividends().unwrap();
        assert_eq!(events.len(), payments.len());
        for (a, b) in payments.iter().zip(events) {
            assert_eq!(a.estimated_time, b.estimated_time);
            assert_abs_diff_eq!(a.estimated_cash, b.estimated_cash, epsilon = 0.01);
        }
        for (a, b) in sparse.expiries().zip(dense.expiries()) {
            assert_abs_diff_eq!(a.forward(), b.forward(), epsilon = 0.01);
            assert_abs_diff_eq!(a.price(Call, 100.)?, b.price(Call, 100.)?, epsilon = 0.01);
        }
    }
    Ok(())
}

#[test]
fn uninformative_outer_listings_preserve_the_dividend() -> Result<()> {
    let chain = dividend_book(1.70);
    let reference = unfold(&chain)?.surface;
    check_dividend_book(chain.clone(), &reference)?;
    let central = |s: &Surface| s.expiry(1).unwrap().price(Put, 98.);
    for bid in [22.375, 22.70, 22.80, 22.90, 23.30] {
        let mut book = chain.clone();
        for (j, expiry) in book.expiries.iter_mut().enumerate() {
            let lo = if j == 0 { 22.05 } else { bid };
            expiry.quotes.extend([
                Quote::call(78., lo, lo + 1.20),
                Quote::ask_only(Put, 78., 0.10),
            ]);
        }
        let surface = unfold(&book)?.surface;
        assert_abs_diff_eq!(
            central(&surface)?,
            central(&reference)?,
            epsilon = chain.tick
        );
        if bid == 23.30 {
            assert!(surface.carry().dividends().unwrap().is_empty());
        } else {
            check_dividend_book(book, &reference)?;
        }
    }
    for (otm, strike) in [(Put, 78.), (Call, 122.)] {
        let itm = if otm == Put { Quote::call } else { Quote::put };
        // Completing the match, then nudging its bid above intrinsic,
        // adds no meaningful evidence about the payment.
        for (count, bid) in [(2, 22.), (3, 22.), (3, 22.0000001)] {
            let mut book = chain.clone();
            for (i, expiry) in book.expiries.iter_mut().take(count).enumerate() {
                let bid = if i == 0 { 22. } else { bid };
                expiry
                    .quotes
                    .extend([itm(strike, bid, 24.), Quote::ask_only(otm, strike, 0.10)]);
            }
            check_dividend_book(book, &reference)?;
        }
    }
    Ok(())
}
