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
use unfold_core::CarrySource;
use unfold_core::ConfidenceLevel;
use unfold_core::ConfidenceReason;
use unfold_core::ContractSpec;
use unfold_core::DeclaredDividend;
use unfold_core::Diagnostics;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::RatePoint;
use unfold_core::Result;
use unfold_core::unfold;
use unfold_core::unfold_with;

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
fn only_an_active_public_forward_clears_weak_forward() -> Result<()> {
    // Both wide pairs imply 100 but lie outside the parity screen for a disabled publication.
    let quotes = vec![
        Quote::call(90.0, 10.5, 11.5),
        Quote::put(90.0, 0.5, 1.5),
        Quote::call(110.0, 0.5, 1.5),
        Quote::put(110.0, 10.5, 11.5),
    ];
    let mut chain = OptionChain::new(
        ContractSpec::linear_futures(European, FuturesStyle),
        0.01,
        vec![ExpiryQuotes::new(0.25, quotes)],
    );
    chain.spot_ref = Some(101.0);
    chain.expiries[0].public_forward = Some(100.0);
    let accepted = unfold(&chain)?;
    assert!(matches!(
        accepted.surface.carry().sources()[0],
        CarrySource::JointFit { public_forward_weight: Some(w), .. } if w > 0.0
    ));
    let conf = &accepted.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert!(conf.weak_forwards.is_empty());
    assert!(!conf.reasons.contains(&ConfidenceReason::WeakForward));

    chain.expiries[0].public_forward = Some(120.0);
    let rejected = unfold(&chain)?;
    assert_eq!(
        rejected.surface.carry().sources(),
        &[CarrySource::SpotReference]
    );
    let conf = &rejected.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.weak_forwards, [0]);
    assert!(conf.reasons.contains(&ConfidenceReason::WeakForward));

    // A single ATM pair restores the joint fit but leaves the publication disabled.
    chain.expiries[0]
        .quotes
        .extend(parity_expiry(&[(100.0, 4.0)]).quotes);
    let disabled = unfold(&chain)?;
    assert!(matches!(
        disabled.surface.carry().sources()[0],
        CarrySource::JointFit {
            public_forward_weight: Some(0.0),
            ..
        }
    ));
    let conf = &disabled.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.weak_forwards, [0]);
    assert!(conf.reasons.contains(&ConfidenceReason::WeakForward));
    Ok(())
}

#[test]
fn screened_tight_pairs_cannot_clear_weak_forward_on_spot_fallback() -> Result<()> {
    // Both tight pairs imply 100 and would each contribute a full unit of information.
    let mut chain = OptionChain::new(
        ContractSpec::linear_futures(European, FuturesStyle),
        0.01,
        vec![parity_expiry(&[(90.0, 11.0), (110.0, 1.0)])],
    );
    chain.spot_ref = Some(101.0);
    chain.expiries[0].public_forward = Some(100.0);
    let accepted = unfold(&chain)?;
    let conf = &accepted.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert!(conf.weak_forwards.is_empty());
    assert!(!conf.reasons.contains(&ConfidenceReason::WeakForward));

    chain.expiries[0].public_forward = Some(120.0);
    let rejected = unfold(&chain)?;
    let carry = rejected.surface.carry();
    assert_eq!(carry.sources(), &[CarrySource::SpotReference]);
    assert_eq!(carry.forwards(), &[101.0]);
    let conf = &rejected.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.weak_forwards, [0]);
    assert!(conf.reasons.contains(&ConfidenceReason::WeakForward));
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

    // Short-tenor negative control: an in-bounds rate curve with >= 200 bp annualized gap on a
    // weak-discount short expiry (|Δr| * T < 0.01) stays Informational instead of escalating.
    let short_maturity = 0.05;
    let mut weak_short = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![european_expiry(
            short_maturity,
            100.0,
            0.01,
            0.50,
            &[85.0, 100.0, 115.0],
            0.04,
        )],
    );
    weak_short.rate_curve = vec![RatePoint::new(short_maturity, 0.14)];
    let weak_short_conf = &unfold(&weak_short)?.diagnostics.confidence;
    assert_confidence_invariants(weak_short_conf);
    assert_eq!(
        weak_short_conf.weak_discounts,
        vec![0],
        "{weak_short_conf:?}"
    );
    assert_eq!(
        weak_short_conf.level,
        ConfidenceLevel::Informational,
        "{weak_short_conf:?}"
    );
    assert!(
        weak_short_conf
            .reasons
            .contains(&ConfidenceReason::WeakDiscount)
    );
    assert!(
        weak_short_conf
            .reasons
            .contains(&ConfidenceReason::RateDisagreement)
    );
    let short_gap_bp = weak_short_conf.max_rate_gap_bp.unwrap();
    assert!(short_gap_bp >= 200.0, "{weak_short_conf:?}");
    assert!(
        (short_gap_bp * 1e-4) * short_maturity < 0.01,
        "expected sub-100bp log-discount gap on short expiry: {weak_short_conf:?}"
    );

    // Long-tenor positive control: on `syn_american_discrete_div` with an in-bounds 12% curve,
    // every expiry with >= 200 bp rate gap has weak discount leverage, yet the long expiry's
    // log-discount discrepancy (|Δr| * T >= 0.01) still escalates to Investigate.
    let mut weak_long = load_fixture("syn_american_discrete_div");
    weak_long.rate_curve = vec![RatePoint::new(0.10, 0.12), RatePoint::new(1.00, 0.12)];
    let weak_long_fit = unfold(&weak_long)?;
    let weak_long_conf = &weak_long_fit.diagnostics.confidence;
    assert_confidence_invariants(weak_long_conf);
    for (index, expiry) in weak_long_fit.surface.expiries().enumerate() {
        let gap = (expiry.zero_rate().unwrap() - 0.12).abs();
        if !weak_long_conf.weak_discounts.contains(&index) {
            assert!(
                gap < 0.02,
                "non-weak expiry {index} should not independently trigger severe rate gap: {gap}"
            );
        }
    }
    assert_eq!(
        weak_long_conf.level,
        ConfidenceLevel::Investigate,
        "{weak_long_conf:?}"
    );
    assert!(
        weak_long_conf
            .reasons
            .contains(&ConfidenceReason::WeakDiscount)
    );
    assert!(
        weak_long_conf
            .reasons
            .contains(&ConfidenceReason::RateDisagreement)
    );
    assert!(
        weak_long_conf.max_rate_gap_bp.unwrap() >= 200.0,
        "{weak_long_conf:?}"
    );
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

#[test]
fn raw_quote_contradiction_identifies_poisoned_atm_strike_and_ignores_far_wing_decoy() -> Result<()>
{
    let euro_strikes: Vec<f64> = (78..=122).step_by(2).map(f64::from).collect();
    let euro_single = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![european_expiry(
            0.25,
            100.0,
            RATE,
            0.20,
            &euro_strikes,
            0.01,
        )],
    );
    let american_multi = spot_book(&[100, 220], &[], 0.0);

    for (name, base, atm_strike, decoy_strike) in [
        ("european_single", euro_single, 100.0, 120.0),
        ("american_multi", american_multi, 100.0, 114.0),
    ] {
        // Clean baseline has no suspect strike.
        let clean_conf = &unfold(&base)?.diagnostics.confidence;
        assert_confidence_invariants(clean_conf);
        assert_eq!(
            clean_conf.level,
            ConfidenceLevel::Informational,
            "{name}: {clean_conf:?}"
        );
        assert_eq!(clean_conf.suspect_strike, None, "{name}: {clean_conf:?}");

        // Poisoned near-ATM call flags Investigate + QuoteConflict at the exact strike.
        let mut poisoned = base.clone();
        let target = poisoned.expiries[0]
            .quotes
            .iter_mut()
            .find(|quote| quote.kind == Call && quote.strike == atm_strike)
            .expect("ATM call quote");
        target.bid = Some(target.bid.unwrap() + 2.50);
        target.ask = Some(target.ask.unwrap() + 2.50);
        let poisoned_conf = &unfold(&poisoned)?.diagnostics.confidence;
        assert_confidence_invariants(poisoned_conf);
        assert_eq!(
            poisoned_conf.level,
            ConfidenceLevel::Investigate,
            "{name}: {poisoned_conf:?}"
        );
        assert!(
            poisoned_conf
                .reasons
                .contains(&ConfidenceReason::QuoteConflict)
        );
        let suspect = poisoned_conf
            .suspect_strike
            .expect("poisoned ATM strike should be flagged");
        assert_eq!(suspect.expiry_index, 0, "{name}: {suspect:?}");
        assert_eq!(suspect.strike, atm_strike, "{name}: {suspect:?}");
        assert!(
            suspect.score >= 2.0 && suspect.score.is_finite(),
            "{name}: {suspect:?}"
        );

        // Far-wing decoy contradiction outside 1 ATM straddle does NOT trigger QuoteConflict.
        let mut decoy = base;
        let wing = decoy.expiries[0]
            .quotes
            .iter_mut()
            .find(|quote| quote.kind == Call && quote.strike == decoy_strike)
            .expect("far-wing call quote");
        wing.bid = Some(wing.bid.unwrap_or(0.05) + 2.50);
        wing.ask = Some(wing.ask.unwrap() + 2.50);
        let decoy_conf = &unfold(&decoy)?.diagnostics.confidence;
        assert_confidence_invariants(decoy_conf);
        assert_eq!(
            decoy_conf.level,
            ConfidenceLevel::Informational,
            "{name}: {decoy_conf:?}"
        );
        assert_eq!(decoy_conf.suspect_strike, None, "{name}: {decoy_conf:?}");
        assert!(
            !decoy_conf
                .reasons
                .contains(&ConfidenceReason::QuoteConflict)
        );
    }

    // Inverse spot also detects a poisoned near-ATM quote via inverse vertical/parity bounds.
    let mut inverse = load_fixture("syn_crypto_inverse_pure");
    let inv_fit = unfold(&inverse)?;
    let front_forward = inv_fit.surface.expiry(0).unwrap().forward();
    let inv_atm = inverse.expiries[0]
        .quotes
        .iter()
        .filter(|quote| quote.kind == Call && quote.has_bid_and_ask())
        .min_by(|first, second| {
            (first.strike - front_forward)
                .abs()
                .total_cmp(&(second.strike - front_forward).abs())
        })
        .expect("inverse ATM call")
        .strike;
    let inv_call = inverse.expiries[0]
        .quotes
        .iter_mut()
        .find(|quote| quote.kind == Call && quote.strike == inv_atm)
        .unwrap();
    inv_call.bid = Some(inv_call.bid.unwrap() + 0.05);
    inv_call.ask = Some(inv_call.ask.unwrap() + 0.05);
    let inv_conf = &unfold(&inverse)?.diagnostics.confidence;
    assert_confidence_invariants(inv_conf);
    assert_eq!(inv_conf.level, ConfidenceLevel::Investigate, "{inv_conf:?}");
    assert!(inv_conf.reasons.contains(&ConfidenceReason::QuoteConflict));
    let inv_suspect = inv_conf.suspect_strike.expect("inverse suspect strike");
    assert_eq!(inv_suspect.expiry_index, 0, "{inv_suspect:?}");
    assert_eq!(inv_suspect.strike, inv_atm, "{inv_suspect:?}");
    assert!(inv_suspect.score >= 2.0, "{inv_suspect:?}");
    Ok(())
}

#[test]
fn sparse_concentration_requires_supporting_expiries_and_reports_zero_score() -> Result<()> {
    let strikes: Vec<f64> = (90..=110).step_by(2).map(f64::from).collect();
    let rich_front = european_expiry(0.25, 100.0, RATE, 0.20, &strikes, 0.01);
    let rich_back = european_expiry(0.75, 100.0, RATE, 0.20, &strikes, 0.01);
    // Single live pair at strike 112: call is cheaper with width >= midpoint (ask >= 3 * bid),
    // while put bid exceeds call ask.
    let thin_middle = ExpiryQuotes::new(
        0.50,
        vec![
            Quote::put(95.0, 2.60, 2.70),
            Quote::call(112.0, 0.50, 2.00),
            Quote::put(112.0, 11.20, 11.40),
        ],
    );

    // With 2 other expiries having >= 3 pairs, sparse concentration is actionable.
    let three_exp = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![rich_front.clone(), thin_middle.clone(), rich_back],
    );
    let conf = &unfold(&three_exp)?.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, ConfidenceLevel::Investigate, "{conf:?}");
    assert!(conf.reasons.contains(&ConfidenceReason::QuoteConflict));
    let suspect = conf.suspect_strike.expect("thin expiry suspect");
    assert_eq!(suspect.expiry_index, 1, "{suspect:?}");
    assert_eq!(suspect.strike, 112.0, "{suspect:?}");
    assert_eq!(suspect.score, 0.0, "{suspect:?}");

    // With only 1 other expiry having >= 3 pairs, the guardrail suppresses QuoteConflict.
    let two_exp = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![rich_front, thin_middle],
    );
    let conf_two = &unfold(&two_exp)?.diagnostics.confidence;
    assert_confidence_invariants(conf_two);
    assert_eq!(
        conf_two.level,
        ConfidenceLevel::Informational,
        "{conf_two:?}"
    );
    assert_eq!(conf_two.suspect_strike, None, "{conf_two:?}");
    assert!(!conf_two.reasons.contains(&ConfidenceReason::QuoteConflict));
    Ok(())
}

#[test]
fn negative_rate_clean_chain_stays_informational() -> Result<()> {
    // At r = -0.05 and T = 4..5y, D(T) = exp(+0.20..0.25) > 1.2, so vertical slopes exceed 1.0
    // legally and must not trigger false QuoteConflict flags.
    let strikes: Vec<f64> = (64..=104).step_by(2).map(f64::from).collect();
    let chain = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![
            european_expiry(4.0, 100.0, -0.05, 0.08, &strikes, 0.01),
            european_expiry(5.0, 100.0, -0.05, 0.08, &strikes, 0.01),
        ],
    );
    let mut cfg = FitConfig::default();
    cfg.carry.allow_negative_rates = true;
    let fit = unfold_with(&chain, &cfg)?;
    assert_audit_passed(&fit);
    let conf = &fit.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, ConfidenceLevel::Informational, "{conf:?}");
    assert_eq!(conf.suspect_strike, None, "{conf:?}");
    assert!(!conf.reasons.contains(&ConfidenceReason::QuoteConflict));
    Ok(())
}

#[test]
fn far_wing_decoy_in_earlier_expiry_does_not_mask_actionable_atm_conflict() -> Result<()> {
    let strikes: Vec<f64> = (78..=122).step_by(2).map(f64::from).collect();
    let mut chain = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![
            european_expiry(0.25, 100.0, RATE, 0.20, &strikes, 0.01),
            european_expiry(0.50, 100.0, RATE, 0.20, &strikes, 0.01),
        ],
    );
    // Huge non-actionable far-wing decoy in expiry 0 (outside 1 ATM straddle).
    let decoy = chain.expiries[0]
        .quotes
        .iter_mut()
        .find(|quote| quote.kind == Call && quote.strike == 120.0)
        .expect("expiry 0 far-wing call");
    decoy.bid = Some(decoy.bid.unwrap_or(0.05) + 8.0);
    decoy.ask = Some(decoy.ask.unwrap() + 8.0);

    // Smaller actionable ATM conflict in expiry 1 must still be detected.
    let target = chain.expiries[1]
        .quotes
        .iter_mut()
        .find(|quote| quote.kind == Call && quote.strike == 102.0)
        .expect("expiry 1 ATM call");
    target.bid = Some(target.bid.unwrap() + 2.5);
    target.ask = Some(target.ask.unwrap() + 2.5);

    let conf = &unfold(&chain)?.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, ConfidenceLevel::Investigate, "{conf:?}");
    assert!(conf.reasons.contains(&ConfidenceReason::QuoteConflict));
    let suspect = conf
        .suspect_strike
        .expect("expiry 1 ATM conflict should not be masked by expiry 0 decoy");
    assert_eq!(suspect.expiry_index, 1, "{suspect:?}");
    assert_eq!(suspect.strike, 102.0, "{suspect:?}");
    assert!(suspect.score >= 2.0, "{suspect:?}");
    Ok(())
}

#[test]
fn adjusted_strike_spacing_does_not_amplify_chord_noise_or_hide_cheap_ask() -> Result<()> {
    // Include an adjusted strike 95.05 beside 95.0 so (95.05 - 100) / (95 - 100) = 0.99.
    // Rounding quotes to 1-tick increments can leave a sub-tick (< 0.5 tick) chord rounding
    // discrepancy between 95.0 and 95.05 that would be amplified 100x by 1 / (1 - weight) at 100.
    let strikes = [
        80.0, 85.0, 90.0, 95.0, 95.05, 100.0, 105.0, 110.0, 115.0, 120.0,
    ];
    let quantized_expiry = |maturity: f64| {
        let tick = 0.01_f64;
        let discount = (-RATE * maturity).exp();
        let forward = 100.0 / discount;
        let variance = 0.20_f64.powi(2) * maturity;
        let mut quotes = Vec::with_capacity(2 * strikes.len());
        for &strike in &strikes {
            let call = discount * forward * reference_call(strike / forward, variance);
            let put = (call - discount * (forward - strike)).max(0.0);
            for (kind, fair) in [(Call, call), (Put, put)] {
                // Simulate 1-tick wide quotes rounded to the tick grid, nudging 95.05 bid up and
                // 95.0 ask to nearest tick to reproduce real tick-quantization rounding.
                let (bid, ask) = if kind == Call && strike == 95.05 {
                    let rounded = (fair / tick).ceil() * tick;
                    (rounded, rounded + tick)
                } else if kind == Call && strike == 95.0 {
                    let rounded = (fair / tick).round() * tick;
                    (rounded - tick, rounded)
                } else {
                    let mid = (fair / tick).round() * tick;
                    (mid - tick, mid + tick)
                };
                quotes.push(if bid >= tick {
                    if kind == Call {
                        Quote::call(strike, bid, ask)
                    } else {
                        Quote::put(strike, bid, ask)
                    }
                } else {
                    Quote::ask_only(kind, strike, ask.max(tick))
                });
            }
        }
        ExpiryQuotes::new(maturity, quotes)
    };

    let clean = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![quantized_expiry(0.25), quantized_expiry(0.50)],
    );
    // Confirm the sub-tick chord discrepancy is genuinely present at expiry 0 (the old
    // 1 / (1 - weight) formula amplified this into a > 20-unit false alarm at K = 100).
    let find_call = |strike: f64| {
        clean.expiries[0]
            .quotes
            .iter()
            .find(|quote| quote.kind == Call && quote.strike == strike)
            .unwrap()
    };
    let weight = (95.05 - 100.0) / (95.0 - 100.0);
    let raw_gap = find_call(95.05).bid.unwrap()
        - weight * find_call(95.0).ask.unwrap()
        - (1.0 - weight) * find_call(100.0).ask.unwrap();
    assert!(
        raw_gap > 0.0 && raw_gap < 0.01,
        "expected sub-tick quantization gap, got {raw_gap}"
    );

    let clean_fit = unfold(&clean)?;
    assert_audit_passed(&clean_fit);
    assert_eq!(clean_fit.diagnostics.quote_fit.within_one_tick_pct, 100.0);
    let clean_conf = &clean_fit.diagnostics.confidence;
    assert_confidence_invariants(clean_conf);
    assert_eq!(
        clean_conf.level,
        ConfidenceLevel::Informational,
        "{clean_conf:?}"
    );
    assert_eq!(clean_conf.suspect_strike, None, "{clean_conf:?}");
    assert!(
        !clean_conf
            .reasons
            .contains(&ConfidenceReason::QuoteConflict)
    );

    // Positive control: a genuinely cheap ask at K = 100.0 on the exact same adjusted-strike
    // chain must still be caught by scanning past 95.0 to the real outer chord anchor.
    let mut cheap_ask = clean;
    let target = cheap_ask.expiries[0]
        .quotes
        .iter_mut()
        .find(|quote| quote.kind == Put && quote.strike == 100.0)
        .expect("K=100 put quote");
    target.bid = Some(target.bid.unwrap() - 1.50);
    target.ask = Some(target.ask.unwrap() - 1.50);
    let cheap_conf = &unfold(&cheap_ask)?.diagnostics.confidence;
    assert_confidence_invariants(cheap_conf);
    assert_eq!(
        cheap_conf.level,
        ConfidenceLevel::Investigate,
        "{cheap_conf:?}"
    );
    assert!(
        cheap_conf
            .reasons
            .contains(&ConfidenceReason::QuoteConflict)
    );
    let suspect = cheap_conf
        .suspect_strike
        .expect("cheap K=100 put ask should still be flagged");
    assert_eq!(suspect.expiry_index, 0, "{suspect:?}");
    assert_eq!(suspect.strike, 100.0, "{suspect:?}");
    assert!(suspect.score >= 2.0, "{suspect:?}");
    Ok(())
}

// Clean mids satisfy C - P = 100 - K. Changing just one leg leaves the other as a parity reference.
const NINE_STRIKES: [(f64, f64); 9] = [
    (80.0, 20.25),
    (85.0, 15.5),
    (90.0, 11.0),
    (95.0, 7.0),
    (100.0, 4.0),
    (105.0, 2.0),
    (110.0, 1.0),
    (115.0, 0.5),
    (120.0, 0.25),
];

fn parity_expiry(book: &[(f64, f64)]) -> ExpiryQuotes {
    let mut quotes = Vec::with_capacity(2 * book.len());
    for &(strike, call) in book {
        let put = call + strike - 100.0;
        quotes.push(Quote::call(strike, call - 0.01, call + 0.01));
        quotes.push(Quote::put(strike, put - 0.01, put + 0.01));
    }
    ExpiryQuotes::new(0.25, quotes)
}

fn replace_front_quote(chain: &mut OptionChain, replacement: Quote) {
    let target = chain.expiries[0]
        .quotes
        .iter_mut()
        .find(|quote| quote.strike == replacement.strike && quote.kind == replacement.kind)
        .expect("front quote");
    *target = replacement;
}

// A second spot expiry lets interior neighbors pass the single-expiry bracket guard.
fn two_expiry_spot_chain(book: &[(f64, f64)]) -> OptionChain {
    let strikes = book.iter().map(|&(strike, _)| strike).collect::<Vec<_>>();
    let back = european_expiry(0.50, 100.0, 0.0, 0.25, &strikes, 0.01);
    OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![parity_expiry(book), back],
    )
}

fn check_center_conflicts(chain: OptionChain) -> Result<()> {
    let spec = chain.spec;
    let clean = unfold(&chain)?;
    assert_audit_passed(&clean);
    let conf = &clean.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(
        conf.level,
        ConfidenceLevel::Informational,
        "{spec:?} {conf:?}"
    );
    assert!(!conf.reasons.contains(&ConfidenceReason::QuoteConflict));
    assert_eq!(conf.suspect_strike, None);
    assert_eq!(conf.sensitivity, None);

    // On the uniform grid 5.0 puts the center bid 0.48 above its chord, while
    // 2.5 puts the neighboring bids 0.23 above chords anchored at the center.
    // Widen only the poisoned leg by one tick in each direction of the price error.
    for (bid, ask) in [(4.99, 5.01), (2.49, 2.51), (4.98, 5.01), (2.49, 2.52)] {
        for quote in [Quote::call(100.0, bid, ask), Quote::put(100.0, bid, ask)] {
            let kind = quote.kind;
            let mut poisoned = chain.clone();
            replace_front_quote(&mut poisoned, quote);
            let fit = unfold(&poisoned)?;
            assert_audit_passed(&fit);
            let conf = &fit.diagnostics.confidence;
            assert_confidence_invariants(conf);
            assert!(
                conf.level >= ConfidenceLevel::Investigate,
                "{spec:?} {kind:?} {bid}/{ask}: {conf:?}"
            );
            assert!(conf.reasons.contains(&ConfidenceReason::QuoteConflict));
            let suspect = conf.suspect_strike.expect("poisoned center");
            assert_eq!(suspect.expiry_index, 0);
            assert_eq!(
                suspect.strike, 100.0,
                "{spec:?} {kind:?} {bid}/{ask}: {conf:?}"
            );
            assert!(suspect.score >= 2.0, "{suspect:?}");
            if spec.is_american() {
                assert!(conf.sensitivity.is_some(), "{spec:?} {conf:?}");
            } else {
                assert_eq!(conf.level, ConfidenceLevel::Investigate, "{conf:?}");
                assert_eq!(conf.sensitivity, None);
            }
        }
    }
    Ok(())
}

#[test]
fn five_strike_conflict_outranks_non_actionable_neighbors() -> Result<()> {
    // Only the center has two live pairs on each side, so a ranking inversion hides the conflict.
    let mut asymmetric = NINE_STRIKES;
    asymmetric[5] = (103.0, 2.8);
    for book in [NINE_STRIKES, asymmetric] {
        for spec in [
            ContractSpec::linear_futures(European, FuturesStyle),
            ContractSpec::linear_futures(American, Upfront),
            ContractSpec::linear_spot(American),
        ] {
            check_center_conflicts(OptionChain::new(
                spec,
                0.01,
                vec![parity_expiry(&book[2..7])],
            ))?;
        }
    }
    Ok(())
}

#[test]
fn stronger_put_wing_conflict_does_not_mask_atm_call() -> Result<()> {
    let mut chain = OptionChain::new(
        ContractSpec::linear_futures(European, FuturesStyle),
        0.01,
        vec![parity_expiry(&NINE_STRIKES[2..7])],
    );
    replace_front_quote(&mut chain, Quote::put(110.0, 12.99, 13.01));
    let wing = &unfold(&chain)?.diagnostics.confidence;
    assert_confidence_invariants(wing);
    assert_eq!(wing.level, ConfidenceLevel::Informational);
    assert!(!wing.reasons.contains(&ConfidenceReason::QuoteConflict));
    assert_eq!(wing.suspect_strike, None);

    replace_front_quote(&mut chain, Quote::call(100.0, 4.99, 5.01));
    let both = &unfold(&chain)?.diagnostics.confidence;
    assert_confidence_invariants(both);
    assert_eq!(both.level, ConfidenceLevel::Investigate);
    assert!(both.reasons.contains(&ConfidenceReason::QuoteConflict));
    assert_eq!(both.suspect_strike.map(|s| s.strike), Some(100.0));
    Ok(())
}

#[test]
fn nine_strike_conflict_outranks_actionable_neighbors() -> Result<()> {
    let mut asymmetric = NINE_STRIKES;
    asymmetric[5] = (103.0, 2.8);
    for book in [NINE_STRIKES, asymmetric] {
        check_center_conflicts(two_expiry_spot_chain(&book))?;
    }
    Ok(())
}

#[test]
fn vertical_conflicts_without_parity_need_multiple_peers_or_a_larger_gap() -> Result<()> {
    // With exact parity, the score is the executable gap in two-tick units.
    // Only K=100 has two live strikes on either side. K=110 can corroborate K=105.
    for (call_105, call_110, expected) in [
        (4.05, 4.05, None),      // 1.5, two peers
        (4.07, 4.00, None),      // 2.5, one peer
        (4.07, 4.07, Some(2.5)), // 2.5, two peers
        (4.09, 4.00, Some(3.5)), // 3.5, one peer
    ] {
        let book = [
            (90.0, 11.0),
            (95.0, 7.0),
            (100.0, 4.0),
            (105.0, call_105),
            (110.0, call_110),
        ];
        let chain = two_expiry_spot_chain(&book);
        let conf = &unfold(&chain)?.diagnostics.confidence;
        assert_confidence_invariants(conf);
        assert_eq!(
            conf.reasons.contains(&ConfidenceReason::QuoteConflict),
            expected.is_some(),
            "{conf:?}"
        );
        assert_eq!(
            conf.suspect_strike.map(|s| s.strike),
            expected.map(|_| 100.0)
        );
        if let Some(score) = expected {
            assert!(
                (conf.suspect_strike.unwrap().score - score).abs() < 1e-10,
                "{conf:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn wide_wing_conflict_does_not_implicate_tight_interior_strike() -> Result<()> {
    let book = [
        (80.0, 20.25),
        (85.0, 15.50),
        (90.0, 11.00),
        (95.0, 7.00),
        (100.0, 4.00),
        (106.0, 1.80),
        (114.0, 0.60),
        (116.0, 0.40),
    ];
    let base = two_expiry_spot_chain(&book);
    for wing in [
        Quote::call(114.0, 3.08, 3.12),
        Quote::bid_only(Call, 114.0, 3.08),
        Quote::bid_only(Call, 114.0, 2.30),
    ] {
        let mut chain = base.clone();
        if wing.ask.is_none() {
            // Without a live pair at 114, keep two live strikes beyond 106.
            // Only the number of broken verticals distinguishes the tied scores.
            chain.expiries[0]
                .quotes
                .extend(parity_expiry(&[(118.0, 0.25)]).quotes);
        }
        replace_front_quote(&mut chain, wing);
        let conf = &unfold(&chain)?.diagnostics.confidence;
        assert_confidence_invariants(conf);
        assert_eq!(conf.level, ConfidenceLevel::Informational, "{conf:?}");
        assert!(!conf.reasons.contains(&ConfidenceReason::QuoteConflict));
        assert_eq!(conf.suspect_strike, None);
    }
    Ok(())
}

#[test]
fn dense_adjusted_strikes_do_not_amplify_tick_rounding() -> Result<()> {
    // Round the call bid and put ask at 100, and the opposite edges elsewhere.
    // The bid at 100 then clears the 98.006–105.01 chord by only 0.00643.
    let forward = 100.012;
    let tick = 0.01_f64;
    let mut quotes = Vec::new();
    for strike in [
        98.006, 98.007, 98.008, 98.009, 98.010, 100.0, 101.01, 103.01, 105.01,
    ] {
        let call = 4.006 - 0.5 * (strike - 100.0);
        let put = call + strike - forward;
        let c = (call / tick).round() * tick;
        let p = (put / tick).round() * tick;
        if strike == 100.0 {
            quotes.push(Quote::call(strike, c, c + tick));
            quotes.push(Quote::put(strike, p - tick, p));
        } else {
            quotes.push(Quote::call(strike, c - tick, c));
            quotes.push(Quote::put(strike, p, p + tick));
        }
    }
    let mut expiry = ExpiryQuotes::new(0.25, quotes);
    expiry.public_forward = Some(forward);
    let mut chain = OptionChain::new(
        ContractSpec::linear_futures(European, FuturesStyle),
        tick,
        vec![expiry],
    );
    let conf = &unfold(&chain)?.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, ConfidenceLevel::Informational, "{conf:?}");
    assert!(!conf.reasons.contains(&ConfidenceReason::QuoteConflict));
    assert_eq!(conf.suspect_strike, None);

    // The same grid should still identify a real bid ten ticks higher.
    replace_front_quote(&mut chain, Quote::call(100.0, 4.11, 4.12));
    let conf = &unfold(&chain)?.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert!(
        conf.reasons.contains(&ConfidenceReason::QuoteConflict),
        "{conf:?}"
    );
    assert_eq!(conf.suspect_strike.map(|s| s.strike), Some(100.0));
    Ok(())
}
