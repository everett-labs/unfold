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

//! Black-box integration tests for static calibration confidence diagnostics.

use tests_integration::assert_audit_passed;
use tests_integration::assert_confidence_invariants;
use tests_integration::load_fixture;
use tests_integration::reference_call;
use tests_integration::spot::DT;
use tests_integration::spot::RATE;
use tests_integration::spot::spot_book;
use unfold_core::CalibrationConfidence;
use unfold_core::ConfidenceLevel;
use unfold_core::ConfidenceReason;
use unfold_core::ContractSpec;
use unfold_core::DeclaredDividend;
use unfold_core::Diagnostics;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::RatePoint;
use unfold_core::Result;
use unfold_core::unfold;

fn european_expiry(
    maturity: f64,
    spot: f64,
    rate: f64,
    vol: f64,
    strikes: &[f64],
    half_spread: f64,
) -> ExpiryQuotes {
    let discount = (-rate * maturity).exp();
    let forward = spot / discount;
    let variance = vol * vol * maturity;
    let mut quotes = Vec::with_capacity(2 * strikes.len());
    for &strike in strikes {
        let call = discount * forward * reference_call(strike / forward, variance);
        let put = (call - discount * (forward - strike)).max(0.0);
        quotes.push(if call > half_spread + 1e-4 {
            Quote::call(strike, call - half_spread, call + half_spread)
        } else {
            Quote::ask_only(Call, strike, (call + half_spread).max(0.01))
        });
        quotes.push(if put > half_spread + 1e-4 {
            Quote::put(strike, put - half_spread, put + half_spread)
        } else {
            Quote::ask_only(Put, strike, (put + half_spread).max(0.01))
        });
    }
    ExpiryQuotes::new(maturity, quotes)
}

fn clean_european_spot_chain() -> OptionChain {
    let strikes: Vec<f64> = (84..=116).step_by(2).map(f64::from).collect();
    OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![
            european_expiry(0.25, 100.0, RATE, 0.20, &strikes, 0.01),
            european_expiry(0.50, 100.0, RATE, 0.20, &strikes, 0.01),
        ],
    )
}

#[test]
fn clean_chains_across_contract_types_report_informational() -> Result<()> {
    let chains = [
        ("european_spot", clean_european_spot_chain()),
        (
            "american_spot",
            spot_book(&[100, 220, 360], &[(160, 1.50)], 0.0),
        ),
        ("futures_margin", load_fixture("syn_futures_style_margin")),
        ("inverse_spot", load_fixture("syn_crypto_inverse_pure")),
    ];

    for (name, chain) in chains {
        let fit = unfold(&chain)?;
        assert_audit_passed(&fit);
        let conf = &fit.diagnostics.confidence;
        assert_confidence_invariants(conf);
        assert_eq!(
            conf.level,
            ConfidenceLevel::Informational,
            "{name}: {conf:?}"
        );
        assert!(conf.reasons.is_empty(), "{name}: {conf:?}");
        assert!(conf.weak_forwards.is_empty(), "{name}: {conf:?}");
        assert!(conf.weak_discounts.is_empty(), "{name}: {conf:?}");
        assert!(conf.rate_disagreement.is_empty(), "{name}: {conf:?}");
        assert_eq!(conf.max_rate_gap_bp, None, "{name}: {conf:?}");
        assert!(conf.dividend_disagreement.is_empty(), "{name}: {conf:?}");
        assert_eq!(conf.max_dividend_gap_ticks, None, "{name}: {conf:?}");
        assert_eq!(conf.suspect_strike, None, "{name}: {conf:?}");
        assert_eq!(conf.sensitivity, None, "{name}: {conf:?}");
    }
    Ok(())
}

#[test]
fn sparse_parity_flags_weak_carry_while_staying_informational() -> Result<()> {
    // Only one wide ATM pair plus two wing quotes yields info < 2 and leverage < 2.
    let sparse_quotes = vec![
        Quote::put(90.0, 0.50, 0.70),
        Quote::call(100.0, 4.00, 4.80),
        Quote::put(100.0, 3.60, 4.40),
        Quote::call(110.0, 0.90, 1.10),
    ];

    let spot_chain = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![ExpiryQuotes::new(0.25, sparse_quotes.clone())],
    );
    let spot_conf = &unfold(&spot_chain)?.diagnostics.confidence;
    assert_confidence_invariants(spot_conf);
    assert_eq!(
        spot_conf.level,
        ConfidenceLevel::Informational,
        "{spot_conf:?}"
    );
    assert_eq!(spot_conf.weak_forwards, vec![0], "{spot_conf:?}");
    assert_eq!(spot_conf.weak_discounts, vec![0], "{spot_conf:?}");
    assert!(spot_conf.reasons.contains(&ConfidenceReason::WeakForward));
    assert!(spot_conf.reasons.contains(&ConfidenceReason::WeakDiscount));

    // Supplying public_forward on upfront futures clears weak_forwards but keeps weak_discounts.
    let mut upfront_expiry = ExpiryQuotes::new(0.25, sparse_quotes.clone());
    upfront_expiry.public_forward = Some(100.4);
    let upfront_fut = OptionChain::new(
        ContractSpec::linear_futures(European, Upfront),
        0.01,
        vec![upfront_expiry],
    );
    let upfront_conf = &unfold(&upfront_fut)?.diagnostics.confidence;
    assert_confidence_invariants(upfront_conf);
    assert_eq!(
        upfront_conf.level,
        ConfidenceLevel::Informational,
        "{upfront_conf:?}"
    );
    assert!(upfront_conf.weak_forwards.is_empty(), "{upfront_conf:?}");
    assert_eq!(upfront_conf.weak_discounts, vec![0], "{upfront_conf:?}");
    assert!(
        !upfront_conf
            .reasons
            .contains(&ConfidenceReason::WeakForward)
    );
    assert!(
        upfront_conf
            .reasons
            .contains(&ConfidenceReason::WeakDiscount)
    );

    // Futures-style margining has no discount curve, so weak_discounts stays empty.
    let mut margin_no_pub = ExpiryQuotes::new(0.25, sparse_quotes.clone());
    margin_no_pub.public_forward = None;
    let margin_conf = &unfold(&OptionChain::new(
        ContractSpec::linear_futures(European, FuturesStyle),
        0.01,
        vec![margin_no_pub],
    ))?
    .diagnostics
    .confidence;
    assert_confidence_invariants(margin_conf);
    assert_eq!(margin_conf.weak_forwards, vec![0], "{margin_conf:?}");
    assert!(margin_conf.weak_discounts.is_empty(), "{margin_conf:?}");
    assert!(
        !margin_conf
            .reasons
            .contains(&ConfidenceReason::WeakDiscount)
    );

    let mut margin_with_pub = ExpiryQuotes::new(0.25, sparse_quotes);
    margin_with_pub.public_forward = Some(100.4);
    let margin_pub_conf = &unfold(&OptionChain::new(
        ContractSpec::linear_futures(European, FuturesStyle),
        0.01,
        vec![margin_with_pub],
    ))?
    .diagnostics
    .confidence;
    assert_confidence_invariants(margin_pub_conf);
    assert!(
        margin_pub_conf.weak_forwards.is_empty(),
        "{margin_pub_conf:?}"
    );
    assert!(
        margin_pub_conf.weak_discounts.is_empty(),
        "{margin_pub_conf:?}"
    );
    assert!(margin_pub_conf.reasons.is_empty(), "{margin_pub_conf:?}");
    Ok(())
}

#[test]
fn external_rate_curve_disagreement_escalates_by_severity() -> Result<()> {
    let base_chains = [
        ("european_spot", clean_european_spot_chain()),
        ("american_spot", spot_book(&[120, 280], &[], 0.0)),
    ];

    for (name, base) in base_chains {
        // Positive control: matching 4% curve stays Informational with small rate gap.
        let mut matched = base.clone();
        matched.rate_curve = vec![RatePoint::new(0.25, RATE), RatePoint::new(0.50, RATE)];
        let matched_conf = &unfold(&matched)?.diagnostics.confidence;
        assert_confidence_invariants(matched_conf);
        assert_eq!(
            matched_conf.level,
            ConfidenceLevel::Informational,
            "{name}: {matched_conf:?}"
        );
        assert!(
            matched_conf.rate_disagreement.is_empty(),
            "{name}: {matched_conf:?}"
        );
        assert!(
            !matched_conf
                .reasons
                .contains(&ConfidenceReason::RateDisagreement)
        );
        let gap = matched_conf
            .max_rate_gap_bp
            .expect("rate_curve populates max_rate_gap_bp");
        assert!(gap < 25.0, "{name}: expected < 25 bp, got {gap}");

        // Mild offset (+60 bp): flags RateDisagreement but stays Informational.
        let mut mild = base.clone();
        mild.rate_curve = vec![
            RatePoint::new(0.25, RATE + 0.006),
            RatePoint::new(0.50, RATE + 0.006),
        ];
        let mild_conf = &unfold(&mild)?.diagnostics.confidence;
        assert_confidence_invariants(mild_conf);
        assert_eq!(
            mild_conf.level,
            ConfidenceLevel::Informational,
            "{name}: {mild_conf:?}"
        );
        assert!(
            !mild_conf.rate_disagreement.is_empty(),
            "{name}: {mild_conf:?}"
        );
        assert!(
            mild_conf
                .reasons
                .contains(&ConfidenceReason::RateDisagreement)
        );
        let mild_gap = mild_conf.max_rate_gap_bp.unwrap();
        assert!(mild_gap > 25.0 && mild_gap < 200.0, "{name}: {mild_conf:?}");

        // Severe offset (+350 bp): escalates to Investigate on well-identified quotes.
        let mut severe = base.clone();
        severe.rate_curve = vec![
            RatePoint::new(0.25, RATE + 0.035),
            RatePoint::new(0.50, RATE + 0.035),
        ];
        let severe_conf = &unfold(&severe)?.diagnostics.confidence;
        assert_confidence_invariants(severe_conf);
        assert_eq!(
            severe_conf.level,
            ConfidenceLevel::Investigate,
            "{name}: {severe_conf:?}"
        );
        assert!(
            !severe_conf.rate_disagreement.is_empty(),
            "{name}: {severe_conf:?}"
        );
        assert!(
            severe_conf
                .reasons
                .contains(&ConfidenceReason::RateDisagreement)
        );
        let severe_gap = severe_conf.max_rate_gap_bp.unwrap();
        assert!(severe_gap >= 200.0, "{name}: {severe_conf:?}");
    }

    // Out-of-bounds rate curve (> max_rate 15%) escalates even on a weak-discount expiry.
    let mut sparse_oob = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![ExpiryQuotes::new(
            0.25,
            vec![
                Quote::put(90.0, 0.50, 0.70),
                Quote::call(100.0, 4.00, 4.80),
                Quote::put(100.0, 3.60, 4.40),
                Quote::call(110.0, 0.90, 1.10),
            ],
        )],
    );
    sparse_oob.rate_curve = vec![RatePoint::new(0.25, 0.20)];
    let oob_conf = &unfold(&sparse_oob)?.diagnostics.confidence;
    assert_confidence_invariants(oob_conf);
    assert_eq!(oob_conf.weak_discounts, vec![0], "{oob_conf:?}");
    assert_eq!(oob_conf.level, ConfidenceLevel::Investigate, "{oob_conf:?}");
    assert!(
        oob_conf
            .reasons
            .contains(&ConfidenceReason::RateDisagreement)
    );
    assert!(oob_conf.max_rate_gap_bp.unwrap() >= 200.0, "{oob_conf:?}");

    // Negative control: an in-bounds rate curve with >= 200 bp gap ONLY on weak-discount
    // expiries stays Informational instead of escalating to Investigate.
    let mut weak_in_bounds = load_fixture("syn_american_discrete_div");
    weak_in_bounds.rate_curve = vec![RatePoint::new(0.10, 0.12), RatePoint::new(1.00, 0.12)];
    let weak_conf = &unfold(&weak_in_bounds)?.diagnostics.confidence;
    assert_confidence_invariants(weak_conf);
    assert_eq!(
        weak_conf.level,
        ConfidenceLevel::Informational,
        "{weak_conf:?}"
    );
    assert!(weak_conf.reasons.contains(&ConfidenceReason::WeakDiscount));
    assert!(
        weak_conf
            .reasons
            .contains(&ConfidenceReason::RateDisagreement)
    );
    assert!(weak_conf.max_rate_gap_bp.unwrap() >= 200.0, "{weak_conf:?}");
    Ok(())
}

#[test]
fn declared_dividend_amount_disagreement_flags_and_escalates() -> Result<()> {
    let steps = [200, 400, 600, 800];
    let ex_time = 376.0 * DT;
    let div_chain = spot_book(&steps, &[(376, 2.0)], 0.0);

    // Accurate declared cash amount agrees with fitted dividend PV.
    let mut accurate = div_chain.clone();
    accurate.declared_dividends = vec![DeclaredDividend::cash(ex_time, 2.0)];
    let acc_conf = &unfold(&accurate)?.diagnostics.confidence;
    assert_confidence_invariants(acc_conf);
    assert_eq!(
        acc_conf.level,
        ConfidenceLevel::Informational,
        "{acc_conf:?}"
    );
    assert!(acc_conf.dividend_disagreement.is_empty(), "{acc_conf:?}");
    assert!(
        !acc_conf
            .reasons
            .contains(&ConfidenceReason::DividendDisagreement)
    );
    let acc_gap = acc_conf
        .max_dividend_gap_ticks
        .expect("cash dividend populates max_dividend_gap_ticks");
    assert!(acc_gap < 10.0, "{acc_conf:?}");

    // Date-only declaration omits amount, so max_dividend_gap_ticks remains None.
    let mut date_only = div_chain.clone();
    date_only.declared_dividends = vec![DeclaredDividend::date_only(ex_time)];
    let date_conf = &unfold(&date_only)?.diagnostics.confidence;
    assert_confidence_invariants(date_conf);
    assert_eq!(
        date_conf.level,
        ConfidenceLevel::Informational,
        "{date_conf:?}"
    );
    assert!(date_conf.dividend_disagreement.is_empty(), "{date_conf:?}");
    assert_eq!(date_conf.max_dividend_gap_ticks, None, "{date_conf:?}");

    // Mild declared cash offset flags DividendDisagreement while staying Informational.
    let mut mild_cash = div_chain.clone();
    mild_cash.declared_dividends = vec![DeclaredDividend::cash(ex_time, 1.80)];
    let mild_conf = &unfold(&mild_cash)?.diagnostics.confidence;
    assert_confidence_invariants(mild_conf);
    assert_eq!(
        mild_conf.level,
        ConfidenceLevel::Informational,
        "{mild_conf:?}"
    );
    assert_eq!(mild_conf.dividend_disagreement, vec![1], "{mild_conf:?}");
    assert!(
        mild_conf
            .reasons
            .contains(&ConfidenceReason::DividendDisagreement)
    );
    assert!(
        mild_conf.max_dividend_gap_ticks.unwrap() > 10.0,
        "{mild_conf:?}"
    );

    // Severely wrong declared cash amount on dividend chain escalates to Investigate.
    let mut wrong_cash = div_chain;
    wrong_cash.declared_dividends = vec![DeclaredDividend::cash(ex_time, 0.50)];
    let wrong_conf = &unfold(&wrong_cash)?.diagnostics.confidence;
    assert_confidence_invariants(wrong_conf);
    assert_eq!(
        wrong_conf.level,
        ConfidenceLevel::Investigate,
        "{wrong_conf:?}"
    );
    assert_eq!(wrong_conf.dividend_disagreement, vec![1], "{wrong_conf:?}");
    assert!(
        wrong_conf
            .reasons
            .contains(&ConfidenceReason::DividendDisagreement)
    );
    assert!(
        wrong_conf.max_dividend_gap_ticks.unwrap() > 50.0,
        "{wrong_conf:?}"
    );

    // Fake declared dividend on a non-dividend chain escalates to Investigate.
    let mut fake_div = spot_book(&steps, &[], 0.0);
    fake_div.declared_dividends = vec![DeclaredDividend::cash(ex_time, 1.50)];
    let fake_conf = &unfold(&fake_div)?.diagnostics.confidence;
    assert_confidence_invariants(fake_conf);
    assert_eq!(
        fake_conf.level,
        ConfidenceLevel::Investigate,
        "{fake_conf:?}"
    );
    assert_eq!(fake_conf.dividend_disagreement, vec![1], "{fake_conf:?}");
    assert!(
        fake_conf
            .reasons
            .contains(&ConfidenceReason::DividendDisagreement)
    );
    assert!(
        fake_conf.max_dividend_gap_ticks.unwrap() > 50.0,
        "{fake_conf:?}"
    );
    Ok(())
}

#[test]
fn diagnostics_confidence_serde_round_trip_and_legacy_defaults() -> Result<()> {
    let mut chain = clean_european_spot_chain();
    chain.rate_curve = vec![
        RatePoint::new(0.25, RATE + 0.04),
        RatePoint::new(0.50, RATE + 0.04),
    ];

    let fit = unfold(&chain)?;
    let diag = &fit.diagnostics;
    assert_eq!(diag.confidence.level, ConfidenceLevel::Investigate);
    assert!(diag.confidence.max_rate_gap_bp.is_some());
    assert_eq!(diag.confidence.suspect_strike, None);
    assert_eq!(diag.confidence.sensitivity, None);

    let value = serde_json::to_value(diag).expect("serialize diagnostics");
    let conf_json = value
        .get("confidence")
        .expect("confidence object present in JSON");
    assert_eq!(conf_json["level"], "investigate");
    // Option::None fields serialize explicitly as JSON null rather than being omitted.
    assert!(
        conf_json
            .get("max_dividend_gap_ticks")
            .is_some_and(serde_json::Value::is_null)
    );
    assert!(
        conf_json
            .get("suspect_strike")
            .is_some_and(serde_json::Value::is_null)
    );
    assert!(
        conf_json
            .get("sensitivity")
            .is_some_and(serde_json::Value::is_null)
    );

    let round_tripped: Diagnostics =
        serde_json::from_value(value.clone()).expect("round-trip diagnostics");
    assert_eq!(&round_tripped, diag);

    // Legacy Diagnostics JSON without the "confidence" field decodes to default Informational.
    let mut legacy = value;
    legacy
        .as_object_mut()
        .expect("diagnostics JSON object")
        .remove("confidence");
    let decoded_legacy: Diagnostics =
        serde_json::from_value(legacy).expect("deserialize legacy diagnostics");
    assert_eq!(decoded_legacy.confidence, CalibrationConfidence::default());
    assert_eq!(
        decoded_legacy.confidence.level,
        ConfidenceLevel::Informational
    );
    Ok(())
}
