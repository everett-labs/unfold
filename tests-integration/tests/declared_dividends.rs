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

//! Black-box integration tests for declared discrete cash dividends on linear American spot chains.

use serde_json::json;
use tests_integration::assert_audit_passed;
use tests_integration::assert_close;
use tests_integration::assert_invalid_query;
use tests_integration::scale_chain;
use tests_integration::snapshot::reject;
use tests_integration::snapshot::reject_fields;
use tests_integration::snapshot::wire;
use tests_integration::spot::DT;
use tests_integration::spot::RATE;
use tests_integration::spot::spot_book;
use tests_integration::spot::spot_book_at_rate;
use tests_integration::widen_quotes;
use unfold_core::CarryQuery;
use unfold_core::ContractSpec;
use unfold_core::DeclaredDividend;
use unfold_core::DividendPolicy;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::Fit;
use unfold_core::FitConfig;
use unfold_core::ImpliedDividend;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::QuoteSelection;
use unfold_core::RatePoint;
use unfold_core::Result;
use unfold_core::Surface;
use unfold_core::unfold;
use unfold_core::unfold_with;

fn single_event(fit: &Fit) -> &ImpliedDividend {
    let events = fit.surface.carry().dividends().unwrap();
    assert_eq!(events.len(), 1, "{events:?}");
    &events[0]
}

fn minimal_expiry(maturity: f64) -> ExpiryQuotes {
    ExpiryQuotes::new(
        maturity,
        vec![
            Quote::call(95., 7.0, 7.2),
            Quote::put(95., 2.0, 2.2),
            Quote::call(100., 4.0, 4.2),
            Quote::put(100., 4.0, 4.2),
            Quote::call(105., 2.0, 2.2),
            Quote::put(105., 7.0, 7.2),
        ],
    )
}

fn assert_declared_dividend_serde(spec: ContractSpec, base_expiries: &[ExpiryQuotes]) {
    let empty_chain = OptionChain::new(spec, 0.01, base_expiries.to_vec());
    assert!(json!(empty_chain).get("declared_dividends").is_none());
    // Missing, null and empty reference arrays are fit-tested in properties/invariance.
    let date_only_json = serde_json::to_string(&DeclaredDividend::date_only(0.47)).unwrap();
    assert!(!date_only_json.contains("amount"));
    assert_eq!(
        serde_json::from_str::<DeclaredDividend>(&date_only_json).unwrap(),
        DeclaredDividend::date_only(0.47)
    );
    assert_eq!(
        serde_json::from_str::<DeclaredDividend>(r#"{"ex_time": 0.47, "amount": null}"#).unwrap(),
        DeclaredDividend::date_only(0.47)
    );
    let cash_json = serde_json::to_string(&DeclaredDividend::cash(0.47, 1.25)).unwrap();
    assert_eq!(
        serde_json::from_str::<DeclaredDividend>(&cash_json).unwrap(),
        DeclaredDividend::cash(0.47, 1.25)
    );
    assert!(serde_json::from_str::<DeclaredDividend>(r#"{"ex_time": 0.47, "extra": 1}"#).is_err());
    for bad in [
        DeclaredDividend::date_only(f64::NAN),
        DeclaredDividend::date_only(f64::INFINITY),
        DeclaredDividend::cash(0.47, f64::NAN),
        DeclaredDividend::cash(0.47, f64::INFINITY),
    ] {
        assert!(serde_json::to_string(&bad).is_err());
    }
}

#[test]
fn declared_dividends_validation_serde_and_order_invariance() -> Result<()> {
    let base_expiries = vec![minimal_expiry(0.25), minimal_expiry(0.50)];

    // Empty declared_dividends is accepted on every contract spec.
    for spec in [
        ContractSpec::linear_spot(American),
        ContractSpec::linear_spot(European),
        ContractSpec::linear_futures(European, Upfront),
        ContractSpec::linear_futures(American, Upfront),
        ContractSpec::linear_futures(European, FuturesStyle),
        ContractSpec::linear_futures(American, FuturesStyle),
        ContractSpec::inverse_spot(),
    ] {
        let mut chain = OptionChain::new(spec, 0.01, base_expiries.clone());
        if spec.is_inverse() {
            for e in &mut chain.expiries {
                e.public_forward = Some(100.);
            }
        }
        chain.validate()?;

        // Non-empty declared_dividends is accepted ONLY on linear American spot.
        chain.declared_dividends = vec![DeclaredDividend::date_only(0.10)];
        if spec == ContractSpec::linear_spot(American) {
            chain.validate()?;
        } else {
            let err = chain.validate().unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidInput, "{spec:?}");
        }
    }

    // Invalid ex_time, boundary proximity, beyond-last-expiry, and duplicate-window cases.
    let spec = ContractSpec::linear_spot(American);
    let validate = |divs| {
        let mut chain = OptionChain::new(spec, 0.01, base_expiries.clone());
        chain.declared_dividends = divs;
        chain.validate()
    };
    let date = DeclaredDividend::date_only;
    for t in [
        0.,
        -0.10,
        1e-9,
        f64::NAN,
        f64::INFINITY,
        0.25,
        0.25 - 5e-13,
        0.25 + 5e-13,
        0.50,
        0.50 - 5e-13,
        0.50 + 5e-13,
        0.50 + 1e-6,
        30.,
    ] {
        assert_invalid_query(validate(vec![date(t)]));
    }
    for (a, b) in [(0.30, 0.30), (0.28, 0.45), (0.05, 0.20)] {
        assert_invalid_query(validate(vec![date(a), date(b)]));
    }
    for amount in [0., -0.5, f64::NAN, f64::INFINITY] {
        assert_invalid_query(validate(vec![DeclaredDividend::cash(0.1, amount)]));
    }
    for t in [2e-9, 0.25 - 1e-11, 0.25 + 1e-11, 0.50 - 1e-11] {
        validate(vec![date(t)])?;
    }
    validate(vec![date(0.10), date(0.47)])?;
    validate(vec![DeclaredDividend::cash(0.47, 1.25)])?;

    // 0DTE first expiry (T_0 <= 1e-9): rejects a dividend in (0, T_0) while accepting (T_0, T_1).
    let mut zero_dte =
        OptionChain::new(spec, 0.01, vec![minimal_expiry(1e-9), minimal_expiry(0.25)]);
    zero_dte.declared_dividends = vec![DeclaredDividend::date_only(5e-10)];
    assert_invalid_query(zero_dte.validate());
    zero_dte.declared_dividends = vec![DeclaredDividend::date_only(0.10)];
    zero_dte.validate()?;

    // Serde compatibility: omitted, null, [], unknown fields, and non-finite rejection on
    // serialize.
    assert_declared_dividend_serde(spec, &base_expiries);

    // Out-of-order expiries + out-of-order declared_dividends preserve caller-index diagnostics
    // on collision and produce bit-identical fits when valid.
    let mut unsorted_collision =
        OptionChain::new(spec, 0.01, vec![minimal_expiry(0.50), minimal_expiry(0.25)]);
    unsorted_collision.declared_dividends = vec![
        DeclaredDividend::date_only(0.47),
        DeclaredDividend::date_only(0.10),
        DeclaredDividend::date_only(0.30),
    ];
    let err = unsorted_collision.validate().unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    let msg = err.message();
    assert!(
        msg.contains("declared_dividends[0]") && msg.contains("declared_dividends[2]"),
        "{msg}"
    );

    let mut ordered = spot_book(&[200, 400, 600], &[(160, 1.5), (376, 1.5)], 0.0);
    ordered.declared_dividends = vec![
        DeclaredDividend::date_only(160. * DT),
        DeclaredDividend::cash(376. * DT, 1.5),
    ];
    let mut shuffled = ordered.clone();
    shuffled.expiries.reverse();
    shuffled.declared_dividends.reverse();
    let a = unfold(&ordered)?.surface;
    let b = unfold(&shuffled)?.surface;
    assert_eq!(a.carry().forwards(), b.carry().forwards());
    assert_eq!(a.carry().discount_factors(), b.carry().discount_factors());
    assert_eq!(a.carry().dividends(), b.carry().dividends());
    Ok(())
}

#[test]
fn declared_date_recovers_off_midpoint_american_dividend() -> Result<()> {
    // Cover window 0 late (0.035 in (0, 0.04)) plus window 1 late (0.47) and early (0.28).
    let cases = [
        ([32_usize, 200, 400, 600], 28_usize, 2.5, 0.0, 0.04),
        ([200, 400, 600, 800], 376, 2.0, 0.25, 0.50),
        ([200, 400, 600, 800], 224, 2.0, 0.25, 0.50),
    ];
    for (steps, ex_step, cash, earliest, latest) in cases {
        let ex_time = ex_step as f64 * DT;
        let midpoint = 0.5 * (earliest + latest);
        let true_pv = cash * (-RATE * ex_time).exp();
        let baseline_chain = spot_book(&steps, &[(ex_step, cash)], 0.0);
        let baseline = unfold(&baseline_chain)?;
        let baseline_events = baseline.surface.carry().dividends().unwrap();
        assert!(
            baseline_events
                .iter()
                .all(|e| (e.estimated_time - ex_time).abs() > 0.5 * (ex_time - midpoint).abs()),
            "baseline without declared date should place dividends at window midpoints"
        );

        let mut declared_chain = baseline_chain.clone();
        declared_chain.declared_dividends = vec![DeclaredDividend::date_only(ex_time)];
        let fit = unfold(&declared_chain)?;
        assert_audit_passed(&fit);

        let event = single_event(&fit);
        assert_eq!(event.estimated_time, ex_time);
        assert_close(event.earliest, earliest, 1e-12);
        assert_close(event.latest, latest, 1e-12);
        assert_close(event.estimated_cash, cash, 0.05);
        assert_close(event.present_value, true_pv, 0.05);
        let before = baseline.diagnostics.quote_fit;
        let after = fit.diagnostics.quote_fit;
        assert_eq!(after.within_one_tick_pct, 100.);
        assert!(
            after.inside_spread_pct > before.inside_spread_pct,
            "{ex_time} {after:?}"
        );
        assert!(
            after.max_outside_price < before.max_outside_price,
            "{ex_time} {after:?}"
        );
    }
    Ok(())
}

#[test]
fn off_midpoint_discrete_interpolation_and_snapshot_round_trip() -> Result<()> {
    let steps = [200, 400, 600, 800];
    let ex_step = 376_usize; // 0.47 in (0.25, 0.50)
    let ex_time = ex_step as f64 * DT;
    let mut chain = spot_book(&steps, &[(ex_step, 2.0)], 0.0);
    chain.declared_dividends = vec![DeclaredDividend::date_only(ex_time)];
    let fit = unfold(&chain)?;
    assert_audit_passed(&fit);

    let carry = fit.surface.carry();
    let [event] = carry.dividends().unwrap() else {
        panic!("expected one dividend");
    };
    assert_eq!(event.estimated_time, ex_time);

    let discrete = CarryQuery {
        delivery: None,
        dividends: DividendPolicy::DiscreteAtEstimatedTime,
    };
    let prepaid = |t| {
        carry
            .interpolate_with(t, discrete)
            .unwrap()
            .prepaid_forward
            .unwrap()
    };
    // No jump at the old window midpoint 0.375.
    assert!((prepaid(0.375 - 1e-6) - prepaid(0.375 + 1e-6)).abs() < 1e-4);
    // Exact right-continuous jump of size event.present_value at ex_time = 0.47.
    let before = prepaid(ex_time - 1e-9);
    let at = prepaid(ex_time);
    let after = prepaid(ex_time + 1e-9);
    assert_close(before - at, event.present_value, 1e-5);
    assert!((at - after).abs() < 1e-5);

    // Snapshot preserves off-midpoint ex_time only on the affected window and round-trips exactly.
    let snap = fit.surface.to_snapshot();
    let json = serde_json::to_string(&snap).unwrap();
    let value: serde_json::Value = serde_json::from_str(&json).unwrap();
    let rows = value["expiries"].as_array().unwrap();
    assert!(rows[0].get("dividend_ex_time").is_none());
    assert_eq!(rows[1]["dividend_ex_time"], json!(ex_time));
    assert!(rows[2].get("dividend_ex_time").is_none());
    assert!(rows[3].get("dividend_ex_time").is_none());

    let restored = Surface::from_snapshot(serde_json::from_str(&json).unwrap())?;
    assert_eq!(restored.carry().dividends(), carry.dividends());
    for t in [0.30, 0.375, ex_time - 1e-6, ex_time, ex_time + 1e-6, 0.49] {
        assert_eq!(
            restored.carry().interpolate_with(t, discrete)?,
            carry.interpolate_with(t, discrete)?
        );
    }
    for (orig, copy) in fit.surface.expiries().zip(restored.expiries()) {
        for kind in [Call, Put] {
            for k in [90., 100., 110.] {
                assert_close(orig.price(kind, k)?, copy.price(kind, k)?, 1e-12);
            }
        }
    }

    // Midpoint-dividend surfaces omit dividend_ex_time completely (wire backwards compatibility),
    // and an explicit midpoint dividend_ex_time restores cleanly and normalizes back to omitted.
    let midpoint_fit = unfold(&spot_book(&steps, &[(300, 2.0)], 0.0))?;
    let midpoint_json = serde_json::to_string(&midpoint_fit.surface.to_snapshot()).unwrap();
    assert!(!midpoint_json.contains("dividend_ex_time"));
    let mut explicit_mid: serde_json::Value = serde_json::from_str(&midpoint_json).unwrap();
    explicit_mid["expiries"][1]["dividend_ex_time"] = json!(0.375);
    let restored_mid = Surface::from_snapshot(serde_json::from_value(explicit_mid).unwrap())?;
    assert_eq!(
        restored_mid.carry().dividends().unwrap()[0].estimated_time,
        0.375
    );
    assert!(
        !serde_json::to_string(&restored_mid.to_snapshot())
            .unwrap()
            .contains("dividend_ex_time")
    );

    // Snapshot validation rejects invalid dividend_ex_time values.
    let mut zero = value.clone();
    zero["expiries"][0]["dividend_ex_time"] = json!(0.10);
    reject(&zero);
    // Both ends of the positive-PV window are open, with a tolerance.
    for t in [
        0.,
        -0.1,
        1e-9,
        0.20,
        0.25,
        0.25 + 5e-13,
        0.50 - 5e-13,
        0.50,
        0.60,
    ] {
        reject_fields(&value, &[("/expiries/1/dividend_ex_time", json!(t))]);
    }
    // 3. European linear spot, futures, and inverse snapshots reject dividend_ex_time.
    let mut euro_spot_val = value.clone();
    euro_spot_val["spec"]["exercise"] = json!("european");
    reject(&euro_spot_val);

    for spec in [
        ContractSpec::linear_futures(European, Upfront),
        ContractSpec::linear_futures(American, FuturesStyle),
        ContractSpec::inverse_spot(),
    ] {
        let mut expiry = minimal_expiry(0.5);
        expiry.public_forward = Some(100.);
        let mut chain = OptionChain::new(spec, 0.01, vec![expiry]);
        chain.spot_ref = Some(100.);
        if spec.is_inverse() {
            chain.tick = 0.0001;
            for q in &mut chain.expiries[0].quotes {
                q.bid = q.bid.map(|b| b / 100.);
                q.ask = q.ask.map(|a| a / 100.);
            }
        }
        let mut bad = wire(chain);
        bad["expiries"][0]["dividend_ex_time"] = json!(0.25);
        reject(&bad);
    }
    Ok(())
}

#[test]
fn near_threshold_cash_is_pruned_or_retained_independently_of_input_order() -> Result<()> {
    // Zero rates make the two cash amounts straddle the PV threshold exactly.
    let steps = [80, 160, 240, 320];
    let (real, small, skipped) = (120, 200, 280);
    for (amount, keep) in [(0.049, false), (0.051, true)] {
        let mut chain = spot_book_at_rate(&steps, &[(real, 2.), (small, amount)], 0., 0.);
        widen_quotes(&mut chain, 0.08);
        chain.spot_ref = Some(100.);
        chain.rate_curve = vec![RatePoint::new(0.05, 0.), RatePoint::new(1., 0.)];
        chain.declared_dividends = vec![
            DeclaredDividend::cash(real as f64 * DT, 2.),
            DeclaredDividend::cash(small as f64 * DT, amount),
            DeclaredDividend::cash(skipped as f64 * DT, 0.03),
        ];
        let fit = unfold(&chain)?;
        assert_audit_passed(&fit);
        let events = fit.surface.carry().dividends().unwrap();
        assert_eq!(
            events.len(),
            if keep { 2 } else { 1 },
            "{amount}: {events:?}"
        );
        assert_eq!(events[0].estimated_time, real as f64 * DT);
        assert_close(events[0].present_value, 2., 0.05);
        if keep {
            assert_eq!(events[1].estimated_time, small as f64 * DT);
            assert!(events[1].present_value > 0.05, "{events:?}");
            assert_close(events[1].present_value, amount, 0.001);
        }

        chain.expiries.reverse();
        chain.declared_dividends.reverse();
        let reversed = unfold(&chain)?;
        assert_audit_passed(&reversed);
        assert_eq!(reversed.surface.carry().dividends().unwrap(), events);
    }
    Ok(())
}

#[test]
fn cash_prior_anchors_wide_spread_dividend_within_quotes() -> Result<()> {
    let true_cash = 1.0;
    // Cover both an interior off-midpoint window (j = 1) and a front window (j = 0) with spot_ref.
    for (steps, ex_step, spot_ref) in [
        ([200_usize, 400, 600, 800], 376_usize, None),
        ([32, 200, 400, 600], 28, Some(100.0)),
    ] {
        let ex_time = ex_step as f64 * DT;
        let true_pv = true_cash * (-RATE * ex_time).exp();

        let mut wide_chain = spot_book(&steps, &[(ex_step, true_cash)], 0.0);
        wide_chain.spot_ref = spot_ref;
        widen_quotes(&mut wide_chain, 0.40);

        let mut date_only_chain = wide_chain.clone();
        date_only_chain.declared_dividends = vec![DeclaredDividend::date_only(ex_time)];
        let date_only_fit = unfold(&date_only_chain)?;
        let date_only_pv = date_only_fit
            .surface
            .carry()
            .dividends()
            .unwrap()
            .first()
            .map_or(0.0, |e| e.present_value);

        let mut cash_chain = wide_chain.clone();
        cash_chain.declared_dividends = vec![DeclaredDividend::cash(ex_time, true_cash)];
        if ex_step == 376 {
            budget_fit(&cash_chain)?;
        }
        let cash_fit = unfold(&cash_chain)?;
        assert_audit_passed(&cash_fit);

        let event = single_event(&cash_fit);
        assert_eq!(event.estimated_time, ex_time);
        let cash_err = (event.present_value - true_pv).abs();
        let date_only_err = (date_only_pv - true_pv).abs();
        assert!(
            cash_err < 0.25 && cash_err < 0.30 * date_only_err,
            "ex_time={ex_time}: cash_pv={} (err={cash_err:.4}) vs date_only_pv={date_only_pv} (err={date_only_err:.4}), true_pv={true_pv:.4}",
            event.present_value
        );
        assert_eq!(
            cash_fit.diagnostics.quote_fit.inside_spread_pct, 100.0,
            "ex_time={ex_time}: wide-spread cash prior must stay inside executable spreads: {:?}",
            cash_fit.diagnostics.quote_fit
        );
    }
    Ok(())
}

#[test]
fn tight_quotes_override_wrong_declared_cash_amount() -> Result<()> {
    let steps = [200, 400, 600, 800];
    let ex_step = 376_usize; // 0.47 in (0.25, 0.50)
    let ex_time = ex_step as f64 * DT;

    for (actual, prior) in [(1.5, 1.5), (1., 2.)] {
        let mut chain = spot_book(&steps, &[(ex_step, actual)], 0.);
        chain.declared_dividends = vec![DeclaredDividend::cash(ex_time, prior)];
        budget_fit(&chain)?;
        if actual == prior {
            chain.rate_curve = vec![RatePoint::new(0.25, RATE), RatePoint::new(1., RATE)];
            budget_fit(&chain)?;
        }
    }
    // Cover overestimated (2x), underestimated (0.25x), and raised (true 2.0 vs declared 1.0) cash
    // on tight quotes where the market endogenously identifies the discrete dividend.
    for (true_cash, declared_cash) in [(2.0, 4.0), (2.0, 0.5), (2.0, 1.0)] {
        let true_pv = true_cash * (-RATE * ex_time).exp();
        let mut chain = spot_book(&steps, &[(ex_step, true_cash)], 0.0);
        chain.declared_dividends = vec![DeclaredDividend::cash(ex_time, declared_cash)];
        let fit = unfold(&chain)?;
        assert_audit_passed(&fit);

        let event = single_event(&fit);
        assert_eq!(event.estimated_time, ex_time);
        assert_close(event.present_value, true_pv, 0.05);
        assert_eq!(
            fit.diagnostics.quote_fit.within_one_tick_pct, 100.0,
            "true={true_cash}, declared={declared_cash}: {:?}",
            fit.diagnostics.quote_fit
        );
        assert!(
            fit.diagnostics.quote_fit.inside_spread_pct >= 85.0,
            "true={true_cash}, declared={declared_cash}: {:?}",
            fit.diagnostics.quote_fit
        );
    }
    Ok(())
}

#[test]
fn decoys_do_not_create_dividends_or_degrade_coverage() -> Result<()> {
    let regular = &[200, 400, 600, 800][..];
    for (steps, t, spot) in [
        (regular, 0.47, None),
        (regular, 0.47, Some(100.)),
        (&[32, 200, 400, 600], 0.035, None),
        (&[32, 200], 0.035, Some(100.)),
        (regular, 0.10, None),
        (regular, 0.10, Some(100.)),
    ] {
        for q in [0., 0.025] {
            let mut chain = spot_book(steps, &[], q);
            chain.spot_ref = spot;
            chain.declared_dividends = vec![DeclaredDividend::cash(t, 1.)];
            let fit = check_decoy(&chain, &FitConfig::default())?;
            assert!(
                fit.diagnostics.quote_fit.inside_spread_pct >= 98.,
                "{t} {q}"
            );
            if t == 0.47 && spot.is_none() {
                chain.declared_dividends = vec![DeclaredDividend::date_only(t)];
                let fit = check_decoy(&chain, &FitConfig::default())?;
                assert!(fit.diagnostics.quote_fit.inside_spread_pct >= 98.);
                let snap = fit.surface.to_snapshot();
                assert!(!json!(snap).to_string().contains("dividend_ex_time"));
                Surface::from_snapshot(snap)?;
            }
        }
    }
    for (t, spot, negative) in [
        (0.28, None, false),
        (0.10, Some(100.), false),
        (0.28, None, true),
    ] {
        let mut chain = spot_book(&[200, 400, 600], &[], 0.025);
        widen_quotes(&mut chain, 0.05);
        chain.spot_ref = spot;
        chain.declared_dividends = vec![DeclaredDividend::cash(t, 0.25)];
        let mut cfg = FitConfig::default();
        cfg.carry.allow_negative_rates = negative;
        check_decoy(&chain, &cfg)?;
    }
    let mut otm = spot_book(regular, &[], 0.);
    otm.declared_dividends = vec![DeclaredDividend::cash(376. * DT, 1.)];
    budget_fit(&otm)?;
    check_decoy(
        &otm,
        &FitConfig {
            quote_selection: QuoteSelection::OtmOnly,
            ..Default::default()
        },
    )?;
    let mut long = spot_book(&[120, 240, 400, 560, 720, 880], &[], 0.);
    widen_quotes(&mut long, 0.1);
    long.declared_dividends = vec![DeclaredDividend::cash(280. * DT, 1.)];
    check_decoy(&long, &FitConfig::default())?;
    Ok(())
}

fn check_decoy(chain: &OptionChain, config: &FitConfig) -> Result<Fit> {
    let fit = unfold_with(chain, config)?;
    assert_audit_passed(&fit);
    assert!(
        fit.surface.carry().dividends().unwrap().is_empty(),
        "{:?}",
        chain.declared_dividends
    );
    Ok(fit)
}

fn budget_fit(chain: &OptionChain) -> Result<()> {
    let mut cfg = FitConfig::default();
    cfg.american.max_iterations = 30;
    let fit = unfold_with(chain, &cfg)?;
    assert_audit_passed(&fit);
    assert!(
        fit.diagnostics.american_iterations <= 25,
        "{:?}",
        chain.declared_dividends
    );
    Ok(())
}

#[test]
fn extreme_and_capped_declared_cash_never_corrupts_spot_or_overflows() -> Result<()> {
    let steps = [200, 400, 600, 800];
    let ex_step = 376_usize;
    let ex_time = ex_step as f64 * DT;
    let true_pv = 2.0 * (-RATE * ex_time).exp();

    // 1. Huge declared amount (50.0, exceeding dividend cap) on tight book is overridden.
    let mut tight = spot_book(&steps, &[(ex_step, 2.0)], 0.0);
    tight.declared_dividends = vec![DeclaredDividend::cash(ex_time, 50.0)];
    let tight_fit = unfold(&tight)?;
    assert_audit_passed(&tight_fit);
    let event = single_event(&tight_fit);
    assert_close(event.present_value, true_pv, 0.05);

    // 2. Huge declared amount on an unpaired/wide front window with spot_ref = None
    // keeps pilot spot clean and passes audit without corruption.
    let mut wide_front = spot_book(&[32, 200, 400, 600], &[(28, 1.0)], 0.0);
    widen_quotes(&mut wide_front, 0.40);
    wide_front.expiries[0].quotes.retain(|q| q.kind == Call);
    wide_front.declared_dividends = vec![DeclaredDividend::cash(28. * DT, 50.0)];
    let wide_front_fit = unfold(&wide_front)?;
    assert_audit_passed(&wide_front_fit);
    let fitted_spot = wide_front_fit.surface.carry().spot().unwrap();
    assert!(
        fitted_spot.is_finite() && fitted_spot < 120.0,
        "capped front cash prior must not corrupt spot: spot={fitted_spot}"
    );

    // 3. Overflowing cash * d_ex (1e308 with allow_negative_rates = true) stays finite.
    let mut huge = spot_book(&steps, &[(ex_step, 2.0)], 0.0);
    huge.declared_dividends = vec![DeclaredDividend::cash(ex_time, 1e308)];
    let mut neg_cfg = FitConfig::default();
    neg_cfg.carry.allow_negative_rates = true;
    let huge_fit = unfold_with(&huge, &neg_cfg)?;
    assert_audit_passed(&huge_fit);
    let huge_event = single_event(&huge_fit);
    assert_close(huge_event.present_value, true_pv, 0.10);
    Ok(())
}

#[test]
fn multi_div_otm_only_and_long_term_cash_priors() -> Result<()> {
    // 2. Multi-dividend: 1 real late-window dividend (0.47) + 1 adjacent skipped cash (0.60).
    let steps = [200, 400, 600, 800];
    let ex_real = 376_usize;
    let ex_real_t = ex_real as f64 * DT;
    let mut multi = spot_book(&steps, &[(ex_real, 2.0)], 0.0);
    multi.declared_dividends = vec![
        DeclaredDividend::cash(ex_real_t, 2.0),
        DeclaredDividend::cash(0.60, 1.0),
    ];
    let multi_fit = unfold(&multi)?;
    assert_audit_passed(&multi_fit);
    let real_ev = single_event(&multi_fit);
    assert_eq!(real_ev.estimated_time, ex_real_t);
    assert_close(real_ev.present_value, 2.0 * (-RATE * ex_real_t).exp(), 0.05);

    // 3. QuoteSelection::OtmOnly with wrong and skipped declared cash amounts.
    let otm_cfg = FitConfig {
        quote_selection: QuoteSelection::OtmOnly,
        ..Default::default()
    };
    let mut otm_wrong = spot_book(&steps, &[(ex_real, 2.0)], 0.0);
    otm_wrong.declared_dividends = vec![DeclaredDividend::cash(ex_real_t, 4.0)];
    let otm_wrong_fit = unfold_with(&otm_wrong, &otm_cfg)?;
    assert_audit_passed(&otm_wrong_fit);
    let otm_ev = single_event(&otm_wrong_fit);
    assert_close(otm_ev.present_value, 2.0 * (-RATE * ex_real_t).exp(), 0.05);

    // 4. 6-expiry (n > 5) chain with wider spreads (!supported_term, width 0.40 > 0.25):
    // real and skipped declared cash both converge cleanly without infeasible constraints.
    let long_steps = [120, 240, 400, 560, 720, 880];
    let long_ex = 280_usize; // 0.35 (off-midpoint in (0.30, 0.50))
    let long_ex_t = long_ex as f64 * DT;
    let mut long_real = spot_book(&long_steps, &[(long_ex, 1.5)], 0.0);
    widen_quotes(&mut long_real, 0.10);
    long_real.declared_dividends = vec![DeclaredDividend::cash(long_ex_t, 1.5)];
    let long_real_fit = unfold(&long_real)?;
    assert_audit_passed(&long_real_fit);
    let long_ev = single_event(&long_real_fit);
    assert_eq!(long_ev.estimated_time, long_ex_t);
    assert!(
        long_ev.present_value > 1.0 && long_ev.present_value < 1.65,
        "6-expiry !supported_term pv={} out of expected range",
        long_ev.present_value
    );
    assert_eq!(long_real_fit.diagnostics.quote_fit.inside_spread_pct, 100.0);

    Ok(())
}

#[test]
fn wide_low_price_cash_decoy_preserves_executable_coverage() -> Result<()> {
    // Low-price ($18) wide-spread (half_spread = $0.15) 5-expiry zero-dividend chain
    // with a 5.5% ($1.00) cash decoy must never force quotes outside executable spreads.
    let steps = [120, 240, 400, 560, 720];
    let mut base = scale_chain(spot_book(&steps, &[], 0.), 0.18);
    base.spot_ref = Some(18.);
    base.tick = 0.01; // The low-price book still trades in cents.
    widen_quotes(&mut base, 0.15);

    let baseline = unfold(&base)?;
    assert_audit_passed(&baseline);
    let baseline_cov = baseline.diagnostics.quote_fit.inside_spread_pct;

    let mut decoy = base.clone();
    decoy.declared_dividends = vec![DeclaredDividend::cash(0.28, 1.00)];
    let fit = unfold(&decoy)?;
    assert_audit_passed(&fit);
    let decoy_cov = fit.diagnostics.quote_fit.inside_spread_pct;
    assert!(
        decoy_cov >= baseline_cov - 1.0,
        "wide low-price decoy degraded coverage: decoy={decoy_cov:.2}% vs baseline={baseline_cov:.2}%, divs={:?}",
        fit.surface.carry().dividends()
    );
    Ok(())
}
