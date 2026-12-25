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

#[path = "support/spot.rs"]
mod spot;

use approx::assert_abs_diff_eq;
use spot::DT;
use spot::RATE;
use spot::spot_book;
use unfold_core::CarryQuery;
use unfold_core::ContractSpec;
use unfold_core::DeclaredDividend;
use unfold_core::DividendPolicy;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::Fit;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::Result;
use unfold_core::Surface;
use unfold_core::SurfaceSnapshot;
use unfold_core::unfold;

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
    let empty_chain = OptionChain::new(spec, 0.01, base_expiries.clone());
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
    assert_eq!(
        serde_json::from_str::<DeclaredDividend>(&date_only_json).unwrap(),
        DeclaredDividend::date_only(0.47)
    );
    assert!(serde_json::from_str::<DeclaredDividend>(r#"{"ex_time": 0.47, "extra": 1}"#).is_err());
    for bad in [
        DeclaredDividend::date_only(f64::NAN),
        DeclaredDividend::date_only(f64::INFINITY),
    ] {
        assert!(serde_json::to_string(&bad).is_err());
    }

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
        DeclaredDividend::date_only(376. * DT),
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
