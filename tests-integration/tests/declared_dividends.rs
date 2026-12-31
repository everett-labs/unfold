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

use approx::assert_abs_diff_eq;
use tests_integration::assert_audit_passed;
use tests_integration::spot::DT;
use tests_integration::spot::RATE;
use tests_integration::spot::spot_book;
use tests_integration::spot::spot_book_at_rate;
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
use unfold_core::SurfaceSnapshot;
use unfold_core::unfold;
use unfold_core::unfold_with;

fn check_audit(fit: &Fit) {
    let audit = fit.audit.as_ref().unwrap();
    assert!(audit.passed, "{audit:?}");
    if let Some(cal) = audit.calendar {
        if cal.checked_pairs > 0 {
            assert_eq!(cal.passed, Some(true), "{audit:?}");
        }
    }
    if let Some(am_cal) = &audit.american_calendar {
        if am_cal.comparisons > 0 {
            assert_eq!(am_cal.passed, Some(true), "{audit:?}");
        }
    }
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
    let serialized = serde_json::to_string(&empty_chain).unwrap();
    assert!(!serialized.contains("declared_dividends"));
    let from_omitted: OptionChain = serde_json::from_str(&serialized).unwrap();
    assert!(from_omitted.declared_dividends.is_empty());

    let mut as_value: serde_json::Value = serde_json::from_str(&serialized).unwrap();
    for empty_val in [serde_json::Value::Null, serde_json::json!([])] {
        as_value
            .as_object_mut()
            .unwrap()
            .insert("declared_dividends".into(), empty_val);
        let decoded: OptionChain = serde_json::from_value(as_value.clone()).unwrap();
        assert!(decoded.declared_dividends.is_empty());
    }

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
    let invalid_cases: Vec<Vec<DeclaredDividend>> = vec![
        vec![DeclaredDividend::date_only(0.0)],
        vec![DeclaredDividend::date_only(-0.10)],
        vec![DeclaredDividend::date_only(1e-9)],
        vec![DeclaredDividend::date_only(f64::NAN)],
        vec![DeclaredDividend::date_only(f64::INFINITY)],
        vec![DeclaredDividend::date_only(0.25)],
        vec![DeclaredDividend::date_only(0.25 - 5e-13)],
        vec![DeclaredDividend::date_only(0.25 + 5e-13)],
        vec![DeclaredDividend::date_only(0.50)],
        vec![DeclaredDividend::date_only(0.50 - 5e-13)],
        vec![DeclaredDividend::date_only(0.50 + 5e-13)],
        vec![DeclaredDividend::date_only(0.50 + 1e-6)],
        vec![DeclaredDividend::date_only(30.0)],
        vec![
            DeclaredDividend::date_only(0.30),
            DeclaredDividend::date_only(0.30),
        ],
        vec![
            DeclaredDividend::date_only(0.28),
            DeclaredDividend::date_only(0.45),
        ],
        vec![
            DeclaredDividend::date_only(0.05),
            DeclaredDividend::date_only(0.20),
        ],
        vec![DeclaredDividend::cash(0.10, 0.0)],
        vec![DeclaredDividend::cash(0.10, -0.5)],
        vec![DeclaredDividend::cash(0.10, f64::NAN)],
        vec![DeclaredDividend::cash(0.10, f64::INFINITY)],
    ];
    for divs in invalid_cases {
        let mut chain = OptionChain::new(spec, 0.01, base_expiries.clone());
        chain.declared_dividends = divs.clone();
        let err = chain.validate().unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput, "{divs:?}");
    }

    // Paired positive counterparts just inside valid bounds pass validation.
    for valid_divs in [
        vec![DeclaredDividend::date_only(2e-9)],
        vec![DeclaredDividend::date_only(0.25 - 1e-11)],
        vec![DeclaredDividend::date_only(0.25 + 1e-11)],
        vec![DeclaredDividend::date_only(0.50 - 1e-11)],
        vec![
            DeclaredDividend::date_only(0.10),
            DeclaredDividend::date_only(0.47),
        ],
        vec![DeclaredDividend::cash(0.47, 1.25)],
    ] {
        let mut chain = OptionChain::new(spec, 0.01, base_expiries.clone());
        chain.declared_dividends = valid_divs;
        chain.validate()?;
    }

    // 0DTE first expiry (T_0 <= 1e-9): rejects a dividend in (0, T_0) while accepting (T_0, T_1).
    let mut zero_dte =
        OptionChain::new(spec, 0.01, vec![minimal_expiry(1e-9), minimal_expiry(0.25)]);
    zero_dte.declared_dividends = vec![DeclaredDividend::date_only(5e-10)];
    assert_eq!(
        zero_dte.validate().unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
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
    let fit_a = unfold(&ordered)?;
    let fit_b = unfold(&shuffled)?;
    assert_eq!(
        fit_a.surface.carry().forwards(),
        fit_b.surface.carry().forwards()
    );
    assert_eq!(
        fit_a.surface.carry().discount_factors(),
        fit_b.surface.carry().discount_factors()
    );
    assert_eq!(
        fit_a.surface.carry().dividends(),
        fit_b.surface.carry().dividends()
    );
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
        check_audit(&fit);

        let [event] = fit.surface.carry().dividends().unwrap() else {
            panic!(
                "expected single recovered dividend at ex_time={ex_time}, got {:?}",
                fit.surface.carry().dividends()
            );
        };
        assert_eq!(event.estimated_time, ex_time);
        assert_abs_diff_eq!(event.earliest, earliest, epsilon = 1e-12);
        assert_abs_diff_eq!(event.latest, latest, epsilon = 1e-12);
        assert_abs_diff_eq!(event.estimated_cash, cash, epsilon = 0.05);
        assert_abs_diff_eq!(event.present_value, true_pv, epsilon = 0.05);
        assert_eq!(
            fit.diagnostics.quote_fit.within_one_tick_pct, 100.0,
            "ex_time={ex_time}: quote_fit={:?} vs baseline={:?}",
            fit.diagnostics.quote_fit, baseline.diagnostics.quote_fit
        );
        assert!(
            fit.diagnostics.quote_fit.inside_spread_pct
                > baseline.diagnostics.quote_fit.inside_spread_pct,
            "ex_time={ex_time}: declared coverage {} did not improve over baseline {}",
            fit.diagnostics.quote_fit.inside_spread_pct,
            baseline.diagnostics.quote_fit.inside_spread_pct
        );
        assert!(
            fit.diagnostics.quote_fit.max_outside_price
                < baseline.diagnostics.quote_fit.max_outside_price,
            "ex_time={ex_time}: declared max_outside_price {} did not improve over baseline {}",
            fit.diagnostics.quote_fit.max_outside_price,
            baseline.diagnostics.quote_fit.max_outside_price
        );
    }
    Ok(())
}

#[test]
fn date_only_decoy_never_fabricates_dividends_on_zero_dividend_chains() -> Result<()> {
    let steps = [200, 400, 600, 800];
    // Test both zero continuous yield and non-zero continuous borrow yield.
    for yield_rate in [0.0, 0.025] {
        let mut chain = spot_book(&steps, &[], yield_rate);
        chain.declared_dividends = vec![DeclaredDividend::date_only(0.47)];
        let fit = unfold(&chain)?;
        check_audit(&fit);
        assert!(
            fit.surface.carry().dividends().unwrap().is_empty(),
            "yield_rate={yield_rate}: fabricated dividends {:?}",
            fit.surface.carry().dividends()
        );
        assert!(
            fit.diagnostics.quote_fit.inside_spread_pct >= 98.0,
            "yield_rate={yield_rate}: inside_spread_pct={}",
            fit.diagnostics.quote_fit.inside_spread_pct
        );
        // Zero-PV snapshot must never emit dividend_ex_time and must round-trip cleanly.
        let snap = fit.surface.to_snapshot();
        assert!(
            !serde_json::to_string(&snap)
                .unwrap()
                .contains("dividend_ex_time")
        );
        Surface::from_snapshot(snap)?;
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
    check_audit(&fit);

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
    assert_abs_diff_eq!(before - at, event.present_value, epsilon = 1e-5);
    assert!((at - after).abs() < 1e-5);

    // Snapshot preserves off-midpoint ex_time only on the affected window and round-trips exactly.
    let snap = fit.surface.to_snapshot();
    let json = serde_json::to_string(&snap).unwrap();
    let value: serde_json::Value = serde_json::from_str(&json).unwrap();
    let rows = value["expiries"].as_array().unwrap();
    assert!(rows[0].get("dividend_ex_time").is_none());
    assert_eq!(rows[1]["dividend_ex_time"], serde_json::json!(ex_time));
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
                assert_abs_diff_eq!(orig.price(kind, k)?, copy.price(kind, k)?, epsilon = 1e-12);
            }
        }
    }

    // Midpoint-dividend surfaces omit dividend_ex_time completely (wire backwards compatibility),
    // and an explicit midpoint dividend_ex_time restores cleanly and normalizes back to omitted.
    let midpoint_fit = unfold(&spot_book(&steps, &[(300, 2.0)], 0.0))?;
    let midpoint_json = serde_json::to_string(&midpoint_fit.surface.to_snapshot()).unwrap();
    assert!(!midpoint_json.contains("dividend_ex_time"));
    let mut explicit_mid: serde_json::Value = serde_json::from_str(&midpoint_json).unwrap();
    explicit_mid["expiries"][1]["dividend_ex_time"] = serde_json::json!(0.375);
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
    let reject_snapshot = |mut v: serde_json::Value| {
        let decoded: SurfaceSnapshot = serde_json::from_value(v.take()).unwrap();
        let err = Surface::from_snapshot(decoded).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    };
    // 1. Zero-PV window cannot carry dividend_ex_time.
    let mut on_zero = value.clone();
    on_zero["expiries"][0]["dividend_ex_time"] = serde_json::json!(0.10);
    reject_snapshot(on_zero);
    // 2. Out-of-window or boundary ex_time on positive-PV window (window 1 is (0.25, 0.50)).
    for bad_t in [
        0.0,
        -0.1,
        1e-9,
        0.20,
        0.25,
        0.25 + 5e-13,
        0.50 - 5e-13,
        0.50,
        0.60,
    ] {
        let mut bad = value.clone();
        bad["expiries"][1]["dividend_ex_time"] = serde_json::json!(bad_t);
        reject_snapshot(bad);
    }
    // 3. European linear spot, futures, and inverse snapshots reject dividend_ex_time.
    let mut euro_spot_val = value.clone();
    euro_spot_val["spec"]["exercise"] = serde_json::json!("european");
    reject_snapshot(euro_spot_val);

    let fut_expiry = {
        let mut e = minimal_expiry(0.50);
        e.public_forward = Some(100.);
        e
    };
    let inv_expiry = {
        let mut e = ExpiryQuotes::new(
            0.50,
            vec![
                Quote::call(95., 0.070, 0.072),
                Quote::put(95., 0.020, 0.022),
                Quote::call(100., 0.040, 0.042),
                Quote::put(100., 0.040, 0.042),
                Quote::call(105., 0.020, 0.022),
                Quote::put(105., 0.070, 0.072),
            ],
        );
        e.public_forward = Some(100.);
        e
    };
    for (spec, tick, expiry) in [
        (
            ContractSpec::linear_futures(European, Upfront),
            0.01,
            fut_expiry.clone(),
        ),
        (
            ContractSpec::linear_futures(American, FuturesStyle),
            0.01,
            fut_expiry,
        ),
        (ContractSpec::inverse_spot(), 0.0001, inv_expiry),
    ] {
        let mut non_spot = OptionChain::new(spec, tick, vec![expiry]);
        non_spot.spot_ref = Some(100.);
        let mut non_spot_val =
            serde_json::to_value(unfold(&non_spot)?.surface.to_snapshot()).unwrap();
        non_spot_val["expiries"][0]["dividend_ex_time"] = serde_json::json!(0.25);
        reject_snapshot(non_spot_val);
    }

    Ok(())
}

fn widen_spreads(chain: &mut OptionChain, half_spread: f64) {
    for expiry in &mut chain.expiries {
        for q in &mut expiry.quotes {
            if let (Some(b), Some(a)) = (q.bid, q.ask) {
                let mid = b.midpoint(a);
                q.bid = (mid > half_spread + 0.005).then_some(mid - half_spread);
                q.ask = Some(mid + half_spread);
            } else if let Some(a) = q.ask {
                q.ask = Some(a + half_spread);
            }
        }
    }
}

#[test]
fn near_threshold_cash_is_pruned_or_retained_independently_of_input_order() -> Result<()> {
    // Zero rates make the two cash amounts straddle the PV threshold exactly.
    let steps = [80, 160, 240, 320];
    let (real, small, skipped) = (120, 200, 280);
    for (amount, keep) in [(0.049, false), (0.051, true)] {
        let mut chain = spot_book_at_rate(&steps, &[(real, 2.), (small, amount)], 0., 0.);
        widen_spreads(&mut chain, 0.08);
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
        assert_abs_diff_eq!(events[0].present_value, 2., epsilon = 0.05);
        if keep {
            assert_eq!(events[1].estimated_time, small as f64 * DT);
            assert!(events[1].present_value > 0.05, "{events:?}");
            assert_abs_diff_eq!(events[1].present_value, amount, epsilon = 0.001);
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
        widen_spreads(&mut wide_chain, 0.40);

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
        let cash_fit = unfold(&cash_chain)?;
        check_audit(&cash_fit);

        let [event] = cash_fit.surface.carry().dividends().unwrap() else {
            panic!(
                "expected single anchored dividend at ex_time={ex_time}, got {:?}",
                cash_fit.surface.carry().dividends()
            );
        };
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

    // Cover overestimated (2x), underestimated (0.25x), and raised (true 2.0 vs declared 1.0) cash
    // on tight quotes where the market endogenously identifies the discrete dividend.
    for (true_cash, declared_cash) in [(2.0, 4.0), (2.0, 0.5), (2.0, 1.0)] {
        let true_pv = true_cash * (-RATE * ex_time).exp();
        let mut chain = spot_book(&steps, &[(ex_step, true_cash)], 0.0);
        chain.declared_dividends = vec![DeclaredDividend::cash(ex_time, declared_cash)];
        let fit = unfold(&chain)?;
        check_audit(&fit);

        let [event] = fit.surface.carry().dividends().unwrap() else {
            panic!(
                "true={true_cash}, declared={declared_cash}: expected 1 dividend, got {:?}",
                fit.surface.carry().dividends()
            );
        };
        assert_eq!(event.estimated_time, ex_time);
        assert_abs_diff_eq!(event.present_value, true_pv, epsilon = 0.05);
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
fn cash_decoy_never_fabricates_dividends_on_skipped_or_borrow_chains() -> Result<()> {
    let cases: &[(&[usize], f64, Option<f64>)] = &[
        // Mid-window cancelled dividend on 4-expiry chains (no spot_ref and with spot_ref).
        (&[200, 400, 600, 800], 0.47, None),
        (&[200, 400, 600, 800], 0.47, Some(100.0)),
        // Front-window (window 0) cancelled dividend on short-front and longer-front chains.
        (&[32, 200, 400, 600], 0.035, None),
        (&[32, 200], 0.035, Some(100.0)),
        (&[200, 400, 600, 800], 0.10, None),
        (&[200, 400, 600, 800], 0.10, Some(100.0)),
    ];
    for &(steps, decoy_ex, spot_ref) in cases {
        for yield_rate in [0.0, 0.025] {
            let mut chain = spot_book(steps, &[], yield_rate);
            chain.spot_ref = spot_ref;
            chain.declared_dividends = vec![DeclaredDividend::cash(decoy_ex, 1.0)];
            let fit = unfold(&chain)?;
            check_audit(&fit);
            assert!(
                fit.surface.carry().dividends().unwrap().is_empty(),
                "steps={steps:?}, decoy={decoy_ex}, spot_ref={spot_ref:?}, q={yield_rate}: fabricated {:?}",
                fit.surface.carry().dividends()
            );
            assert!(
                fit.diagnostics.quote_fit.inside_spread_pct >= 98.0,
                "steps={steps:?}, decoy={decoy_ex}, spot_ref={spot_ref:?}, q={yield_rate}: {:?}",
                fit.diagnostics.quote_fit
            );
        }
    }
    Ok(())
}

#[test]
fn declared_cash_fits_converge_within_tight_iteration_budget() -> Result<()> {
    let steps = [200, 400, 600, 800];
    let ex_step = 376_usize;
    let ex_time = ex_step as f64 * DT;
    let mut cfg = FitConfig::default();
    cfg.american.max_iterations = 30;

    let mut correct = spot_book(&steps, &[(ex_step, 1.5)], 0.0);
    correct.declared_dividends = vec![DeclaredDividend::cash(ex_time, 1.5)];

    let mut wrong = spot_book(&steps, &[(ex_step, 1.0)], 0.0);
    wrong.declared_dividends = vec![DeclaredDividend::cash(ex_time, 2.0)];

    let mut skipped = spot_book(&steps, &[], 0.0);
    skipped.declared_dividends = vec![DeclaredDividend::cash(ex_time, 1.0)];

    let mut wide = spot_book(&steps, &[(ex_step, 1.0)], 0.0);
    widen_spreads(&mut wide, 0.40);
    wide.declared_dividends = vec![DeclaredDividend::cash(ex_time, 1.0)];

    let mut with_rates = spot_book(&steps, &[(ex_step, 1.5)], 0.0);
    with_rates.declared_dividends = vec![DeclaredDividend::cash(ex_time, 1.5)];
    with_rates.rate_curve = vec![RatePoint::new(0.25, RATE), RatePoint::new(1.0, RATE)];

    for (label, chain) in [
        ("correct", correct),
        ("wrong", wrong),
        ("skipped", skipped),
        ("wide", wide),
        ("with_rates", with_rates),
    ] {
        let fit = unfold_with(&chain, &cfg)?;
        check_audit(&fit);
        assert!(
            fit.diagnostics.american_iterations <= 25,
            "{label}: american_iterations={} exceeded headroom target 25",
            fit.diagnostics.american_iterations
        );
    }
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
    check_audit(&tight_fit);
    let [event] = tight_fit.surface.carry().dividends().unwrap() else {
        panic!(
            "expected 1 dividend, got {:?}",
            tight_fit.surface.carry().dividends()
        );
    };
    assert_abs_diff_eq!(event.present_value, true_pv, epsilon = 0.05);

    // 2. Huge declared amount on an unpaired/wide front window with spot_ref = None
    // keeps pilot spot clean and passes audit without corruption.
    let mut wide_front = spot_book(&[32, 200, 400, 600], &[(28, 1.0)], 0.0);
    widen_spreads(&mut wide_front, 0.40);
    wide_front.expiries[0].quotes.retain(|q| q.kind == Call);
    wide_front.declared_dividends = vec![DeclaredDividend::cash(28. * DT, 50.0)];
    let wide_front_fit = unfold(&wide_front)?;
    check_audit(&wide_front_fit);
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
    check_audit(&huge_fit);
    let [huge_event] = huge_fit.surface.carry().dividends().unwrap() else {
        panic!(
            "expected 1 dividend, got {:?}",
            huge_fit.surface.carry().dividends()
        );
    };
    assert_abs_diff_eq!(huge_event.present_value, true_pv, epsilon = 0.10);
    Ok(())
}

#[test]
fn moderately_tight_borrow_multi_div_otm_only_and_long_term_cash_priors() -> Result<()> {
    // 1. Moderately tight (half_spread = 0.05) continuous-borrow (q = 2.5%) chain with
    // small cash decoy (0.25): 3-expiry interior, front window j = 0, and negative rates.
    for (steps, ex_time, spot_ref, allow_neg) in [
        (&[200_usize, 400, 600][..], 0.28, None, false),
        (&[200, 400, 600][..], 0.10, Some(100.0), false),
        (&[200, 400, 600][..], 0.28, None, true),
    ] {
        let mut borrow = spot_book(steps, &[], 0.025);
        widen_spreads(&mut borrow, 0.05);
        borrow.spot_ref = spot_ref;
        borrow.declared_dividends = vec![DeclaredDividend::cash(ex_time, 0.25)];
        let mut cfg = FitConfig::default();
        cfg.carry.allow_negative_rates = allow_neg;
        let fit = unfold_with(&borrow, &cfg)?;
        check_audit(&fit);
        assert!(
            fit.surface.carry().dividends().unwrap().is_empty(),
            "steps={steps:?} ex={ex_time} spot_ref={spot_ref:?} neg={allow_neg}: fabricated {:?}",
            fit.surface.carry().dividends()
        );
    }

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
    check_audit(&multi_fit);
    let [real_ev] = multi_fit.surface.carry().dividends().unwrap() else {
        panic!(
            "expected only the 1 real dividend, got {:?}",
            multi_fit.surface.carry().dividends()
        );
    };
    assert_eq!(real_ev.estimated_time, ex_real_t);
    assert_abs_diff_eq!(
        real_ev.present_value,
        2.0 * (-RATE * ex_real_t).exp(),
        epsilon = 0.05
    );

    // 3. QuoteSelection::OtmOnly with wrong and skipped declared cash amounts.
    let otm_cfg = FitConfig {
        quote_selection: QuoteSelection::OtmOnly,
        ..Default::default()
    };
    let mut otm_wrong = spot_book(&steps, &[(ex_real, 2.0)], 0.0);
    otm_wrong.declared_dividends = vec![DeclaredDividend::cash(ex_real_t, 4.0)];
    let otm_wrong_fit = unfold_with(&otm_wrong, &otm_cfg)?;
    check_audit(&otm_wrong_fit);
    let [otm_ev] = otm_wrong_fit.surface.carry().dividends().unwrap() else {
        panic!(
            "OtmOnly wrong-amount expected 1 dividend, got {:?}",
            otm_wrong_fit.surface.carry().dividends()
        );
    };
    assert_abs_diff_eq!(
        otm_ev.present_value,
        2.0 * (-RATE * ex_real_t).exp(),
        epsilon = 0.05
    );

    let mut otm_skip = spot_book(&steps, &[], 0.0);
    otm_skip.declared_dividends = vec![DeclaredDividend::cash(ex_real_t, 1.0)];
    let otm_skip_fit = unfold_with(&otm_skip, &otm_cfg)?;
    check_audit(&otm_skip_fit);
    assert!(otm_skip_fit.surface.carry().dividends().unwrap().is_empty());

    // 4. 6-expiry (n > 5) chain with wider spreads (!supported_term, width 0.40 > 0.25):
    // real and skipped declared cash both converge cleanly without infeasible constraints.
    let long_steps = [120, 240, 400, 560, 720, 880];
    let long_ex = 280_usize; // 0.35 (off-midpoint in (0.30, 0.50))
    let long_ex_t = long_ex as f64 * DT;
    let mut long_real = spot_book(&long_steps, &[(long_ex, 1.5)], 0.0);
    widen_spreads(&mut long_real, 0.10);
    long_real.declared_dividends = vec![DeclaredDividend::cash(long_ex_t, 1.5)];
    let long_real_fit = unfold(&long_real)?;
    check_audit(&long_real_fit);
    let [long_ev] = long_real_fit.surface.carry().dividends().unwrap() else {
        panic!(
            "6-expiry real cash expected 1 dividend, got {:?}",
            long_real_fit.surface.carry().dividends()
        );
    };
    assert_eq!(long_ev.estimated_time, long_ex_t);
    assert!(
        long_ev.present_value > 1.0 && long_ev.present_value < 1.65,
        "6-expiry !supported_term pv={} out of expected range",
        long_ev.present_value
    );
    assert_eq!(long_real_fit.diagnostics.quote_fit.inside_spread_pct, 100.0);

    let mut long_skip = spot_book(&long_steps, &[], 0.0);
    widen_spreads(&mut long_skip, 0.10);
    long_skip.declared_dividends = vec![DeclaredDividend::cash(long_ex_t, 1.0)];
    let long_skip_fit = unfold(&long_skip)?;
    check_audit(&long_skip_fit);
    assert!(
        long_skip_fit
            .surface
            .carry()
            .dividends()
            .unwrap()
            .is_empty()
    );

    Ok(())
}

#[test]
fn wide_low_price_cash_decoy_preserves_executable_coverage() -> Result<()> {
    // Low-price ($18) wide-spread (half_spread = $0.15) 5-expiry zero-dividend chain
    // with a 5.5% ($1.00) cash decoy must never force quotes outside executable spreads.
    let steps = [120, 240, 400, 560, 720];
    let scale = 0.18;
    let mut base = spot_book(&steps, &[], 0.0);
    base.spot_ref = Some(18.0);
    for expiry in &mut base.expiries {
        for q in &mut expiry.quotes {
            q.strike *= scale;
            q.bid = q.bid.map(|v| v * scale);
            q.ask = q.ask.map(|v| v * scale);
        }
    }
    widen_spreads(&mut base, 0.15);

    let baseline = unfold(&base)?;
    check_audit(&baseline);
    let baseline_cov = baseline.diagnostics.quote_fit.inside_spread_pct;

    let mut decoy = base.clone();
    decoy.declared_dividends = vec![DeclaredDividend::cash(0.28, 1.00)];
    let fit = unfold(&decoy)?;
    check_audit(&fit);
    let decoy_cov = fit.diagnostics.quote_fit.inside_spread_pct;
    assert!(
        decoy_cov >= baseline_cov - 1.0,
        "wide low-price decoy degraded coverage: decoy={decoy_cov:.2}% vs baseline={baseline_cov:.2}%, divs={:?}",
        fit.surface.carry().dividends()
    );
    Ok(())
}
