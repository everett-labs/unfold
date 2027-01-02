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

use approx::assert_abs_diff_eq;
use tests_integration::assert_audit_passed;
use tests_integration::assert_confidence_invariants;
use tests_integration::assert_confidence_state;
use tests_integration::audited_fit;
use tests_integration::european_expiry;
use tests_integration::load_fixture;
use tests_integration::published_expiry;
use tests_integration::quote_side;
use tests_integration::reference_call;
use tests_integration::shift_quote;
use tests_integration::spot::DT;
use tests_integration::spot::RATE;
use tests_integration::spot::spot_book;
use unfold_core::CalibrationConfidence;
use unfold_core::CarrySource;
use unfold_core::ConfidenceLevel::Informational;
use unfold_core::ConfidenceLevel::Investigate;
use unfold_core::ConfidenceReason::DividendDisagreement;
use unfold_core::ConfidenceReason::QuoteConflict;
use unfold_core::ConfidenceReason::RateDisagreement;
use unfold_core::ConfidenceReason::WeakDiscount;
use unfold_core::ConfidenceReason::WeakForward;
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

const MARGIN: ContractSpec = ContractSpec::linear_futures(European, FuturesStyle);

fn spot_expiry(t: f64, strikes: &[f64]) -> ExpiryQuotes {
    let f = 100. / (-RATE * t).exp();
    european_expiry(t, f, RATE, 0.20, strikes, 0.01, 0.)
}

fn european_spot(expiries: Vec<ExpiryQuotes>) -> OptionChain {
    OptionChain::new(ContractSpec::linear_spot(European), 0.01, expiries)
}

fn clean_european_spot_chain() -> OptionChain {
    let strikes: Vec<_> = (84..=116).step_by(2).map(f64::from).collect();
    european_spot(vec![
        spot_expiry(0.25, &strikes),
        spot_expiry(0.5, &strikes),
    ])
}

#[track_caller]
fn assert_no_conflict(conf: &CalibrationConfidence) {
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, Informational, "{conf:?}");
    assert!(!conf.reasons.contains(&QuoteConflict), "{conf:?}");
    assert_eq!(conf.suspect_strike, None, "{conf:?}");
}

#[track_caller]
fn assert_suspect(conf: &CalibrationConfidence, index: usize, strike: f64) {
    assert_confidence_invariants(conf);
    assert!(conf.reasons.contains(&QuoteConflict), "{conf:?}");
    let suspect = conf.suspect_strike.unwrap();
    assert_eq!(suspect.expiry_index, index, "{suspect:?}");
    assert_eq!(suspect.strike, strike, "{suspect:?}");
    assert!(suspect.score >= 2., "{suspect:?}");
}

#[track_caller]
fn assert_conflict(chain: &OptionChain, index: usize, strike: f64) -> Result<()> {
    let conf = &unfold(chain)?.diagnostics.confidence;
    assert_eq!(conf.level, Investigate, "{conf:?}");
    assert_suspect(conf, index, strike);
    Ok(())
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
        let fit = audited_fit(&chain)?;
        let conf = &fit.diagnostics.confidence;
        assert_confidence_state(conf, Informational, &[]);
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

fn sparse_chain(spec: ContractSpec, forward: Option<f64>) -> OptionChain {
    // Only one wide ATM pair plus two wing quotes yields info < 2 and leverage < 2.
    let sparse_quotes = vec![
        Quote::put(90.0, 0.50, 0.70),
        Quote::call(100.0, 4.00, 4.80),
        Quote::put(100.0, 3.60, 4.40),
        Quote::call(110.0, 0.90, 1.10),
    ];

    let mut e = ExpiryQuotes::new(0.25, sparse_quotes);
    e.public_forward = forward;
    OptionChain::new(spec, 0.01, vec![e])
}

#[test]
fn sparse_parity_flags_weak_carry_while_staying_informational() -> Result<()> {
    // A publication clears forward weakness. Daily margin needs no discount curve.
    let spot = ContractSpec::linear_spot(European);
    let upfront = ContractSpec::linear_futures(European, Upfront);
    for (spec, forward, reasons) in [
        (spot, None, &[WeakForward, WeakDiscount][..]),
        (upfront, Some(100.4), &[WeakDiscount]),
        (MARGIN, None, &[WeakForward]),
        (MARGIN, Some(100.4), &[]),
    ] {
        let conf = &unfold(&sparse_chain(spec, forward))?.diagnostics.confidence;
        assert_confidence_state(conf, Informational, reasons);
        let indices = |reason| {
            if reasons.contains(&reason) {
                &[0][..]
            } else {
                &[]
            }
        };
        assert_eq!(conf.weak_forwards, indices(WeakForward), "{conf:?}");
        assert_eq!(conf.weak_discounts, indices(WeakDiscount), "{conf:?}");
    }
    Ok(())
}

fn assert_forward_status(conf: &CalibrationConfidence, weak: &[usize]) {
    assert_confidence_invariants(conf);
    assert_eq!(conf.weak_forwards, weak, "{conf:?}");
    assert_eq!(
        conf.reasons.contains(&WeakForward),
        !weak.is_empty(),
        "{conf:?}"
    );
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
    let mut chain = OptionChain::new(MARGIN, 0.01, vec![ExpiryQuotes::new(0.25, quotes)]);
    chain.spot_ref = Some(101.0);
    chain.expiries[0].public_forward = Some(100.0);
    let accepted = unfold(&chain)?;
    assert!(matches!(
        accepted.surface.carry().sources()[0],
        CarrySource::JointFit { public_forward_weight: Some(w), .. } if w > 0.0
    ));
    assert_forward_status(&accepted.diagnostics.confidence, &[]);

    chain.expiries[0].public_forward = Some(120.0);
    let rejected = unfold(&chain)?;
    assert_eq!(
        rejected.surface.carry().sources(),
        &[CarrySource::SpotReference]
    );

    assert_forward_status(&rejected.diagnostics.confidence, &[0]);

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
    assert_forward_status(&disabled.diagnostics.confidence, &[0]);
    Ok(())
}

#[test]
fn screened_tight_pairs_cannot_clear_weak_forward_on_spot_fallback() -> Result<()> {
    // Both tight pairs imply 100 and would each contribute a full unit of information.
    let mut chain = OptionChain::new(
        MARGIN,
        0.01,
        vec![parity_expiry(&[(90.0, 11.0), (110.0, 1.0)])],
    );
    chain.spot_ref = Some(101.0);
    chain.expiries[0].public_forward = Some(100.0);
    let accepted = unfold(&chain)?;
    assert_forward_status(&accepted.diagnostics.confidence, &[]);

    chain.expiries[0].public_forward = Some(120.0);
    let rejected = unfold(&chain)?;
    let carry = rejected.surface.carry();
    assert_eq!(carry.sources(), &[CarrySource::SpotReference]);
    assert_eq!(carry.forwards(), &[101.0]);
    assert_forward_status(&rejected.diagnostics.confidence, &[0]);
    Ok(())
}

fn assert_rate_offset_regimes(name: &str, base: &OptionChain) -> Result<()> {
    // The matching curve stays informational. Both offsets flag disagreement,
    // but only the severe one escalates.
    for (offset, level, range) in [
        (0., Informational, 0.0..25.),
        (0.006, Informational, 25.0..200.),
        (0.035, Investigate, 200.0..f64::INFINITY),
    ] {
        let mut chain = base.clone();
        chain.rate_curve = [0.25, 0.50]
            .map(|t| RatePoint::new(t, RATE + offset))
            .into();
        let fit = unfold(&chain)?;
        if offset == 0. && name == "american_cash" {
            assert_eq!(fit.surface.carry().dividends().unwrap().len(), 1);
        }
        let conf = &fit.diagnostics.confidence;
        assert_confidence_invariants(conf);
        assert_eq!(conf.level, level, "{name} {conf:?}");
        assert_eq!(
            conf.rate_disagreement.is_empty(),
            offset == 0.,
            "{name} {conf:?}"
        );
        assert_eq!(
            conf.reasons.contains(&RateDisagreement),
            offset != 0.,
            "{name} {conf:?}"
        );
        assert!(
            range.contains(&conf.max_rate_gap_bp.unwrap()),
            "{name} {conf:?}"
        );
    }
    Ok(())
}

#[test]
fn external_rate_curve_disagreement_escalates_by_severity() -> Result<()> {
    let base_chains = [
        ("european_spot", clean_european_spot_chain()),
        ("american_spot", spot_book(&[120, 280], &[], 0.0)),
        (
            "american_cash",
            spot_book(&[120, 280, 440, 600], &[(360, 1.)], 0.0),
        ),
    ];

    for (name, base) in base_chains {
        assert_rate_offset_regimes(name, &base)?;
    }

    // Out-of-bounds rate curve (> max_rate 15%) escalates even on a weak-discount expiry.
    let mut sparse_oob = sparse_chain(ContractSpec::linear_spot(European), None);
    sparse_oob.rate_curve = vec![RatePoint::new(0.25, 0.20)];
    let oob_conf = &unfold(&sparse_oob)?.diagnostics.confidence;
    assert_confidence_invariants(oob_conf);
    assert_eq!(oob_conf.weak_discounts, vec![0], "{oob_conf:?}");
    assert_eq!(oob_conf.level, Investigate, "{oob_conf:?}");

    assert!(oob_conf.reasons.contains(&RateDisagreement));
    assert!(oob_conf.max_rate_gap_bp.unwrap() >= 200.0, "{oob_conf:?}");

    // Keep the in-bounds curve and the sparse parity book fixed. A single weak discount
    // isolates the log-discount threshold from escalation at any other expiry.
    for (maturity, expected_level) in [(0.05, Informational), (0.25, Investigate)] {
        let f = 100. / (-0.01_f64 * maturity).exp();
        let expiry = european_expiry(maturity, f, 0.01, 0.50, &[85., 100., 115.], 0.04, 0.);
        let mut chain = european_spot(vec![expiry]);
        chain.rate_curve = vec![RatePoint::new(maturity, 0.14)];
        let fit = audited_fit(&chain)?;
        let conf = &fit.diagnostics.confidence;
        assert_confidence_invariants(conf);
        assert_eq!(conf.weak_discounts, [0], "{maturity}: {conf:?}");
        assert_eq!(conf.rate_disagreement, [0], "{maturity}: {conf:?}");
        assert!(conf.reasons.contains(&WeakDiscount));
        assert!(conf.reasons.contains(&RateDisagreement));
        assert_eq!(conf.suspect_strike, None, "{maturity}: {conf:?}");
        let fitted_rate = fit.surface.carry().zero_rates().unwrap()[0];
        let rate_gap = (fitted_rate - chain.rate_curve[0].zero_rate).abs();
        assert!(rate_gap >= 0.02, "{maturity}: {conf:?}");
        assert_abs_diff_eq!(
            conf.max_rate_gap_bp.unwrap(),
            rate_gap * 1e4,
            epsilon = 1e-9
        );
        let log_discount_gap = rate_gap * maturity;
        assert_eq!(
            log_discount_gap >= 0.01,
            expected_level == Investigate,
            "{maturity}: {log_discount_gap} log-discount gap"
        );
        assert_eq!(conf.level, expected_level, "{maturity}: {conf:?}");
    }
    Ok(())
}

#[test]
fn declared_dividend_amount_disagreement_flags_and_escalates() -> Result<()> {
    let steps = [200, 400, 600, 800];
    let ex_time = 376.0 * DT;

    let genuine = spot_book(&steps, &[(376, 2.)], 0.);
    let no_cash = spot_book(&steps, &[], 0.);
    let cash = |amount| DeclaredDividend::cash(ex_time, amount);
    let date_only = DeclaredDividend::date_only(ex_time);
    // A correct declaration matches within ten ticks. A mild mismatch stays informational.
    for (book, declaration, level, threshold) in [
        (&genuine, cash(2.), Informational, None),
        (&genuine, date_only, Informational, None),
        (&genuine, cash(1.80), Informational, Some(10.)),
        (&genuine, cash(0.50), Investigate, Some(50.)),
        (&no_cash, cash(1.50), Investigate, Some(50.)),
    ] {
        let mut chain = book.clone();
        chain.declared_dividends = vec![declaration];
        let conf = &unfold(&chain)?.diagnostics.confidence;
        let gap = conf.max_dividend_gap_ticks;
        if let Some(min_gap) = threshold {
            assert_confidence_state(conf, level, &[DividendDisagreement]);
            assert_eq!(conf.dividend_disagreement, [1], "{conf:?}");
            assert!(gap.unwrap() > min_gap, "{conf:?}");
        } else {
            assert_confidence_state(conf, level, &[]);
            assert!(conf.dividend_disagreement.is_empty(), "{conf:?}");
            if declaration.amount.is_some() {
                assert!(gap.unwrap() < 10., "{conf:?}");
            } else {
                assert_eq!(gap, None, "{conf:?}");
            }
        }
    }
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
    assert_eq!(diag.confidence.level, Investigate);
    assert!(diag.confidence.max_rate_gap_bp.is_some());
    assert_eq!(diag.confidence.suspect_strike, None);
    assert_eq!(diag.confidence.sensitivity, None);

    let value = serde_json::to_value(diag).expect("serialize diagnostics");
    let conf_json = value
        .get("confidence")
        .expect("confidence object present in JSON");
    assert_eq!(conf_json["level"], "investigate");
    // Option::None fields serialize explicitly as JSON null rather than being omitted.
    for key in ["max_dividend_gap_ticks", "suspect_strike", "sensitivity"] {
        assert!(
            conf_json.get(key).is_some_and(serde_json::Value::is_null),
            "{key}"
        );
    }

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
    assert_eq!(decoded_legacy.confidence.level, Informational);
    Ok(())
}

// The far-wing call may be ask-only. Supply the same decoy bid in that case.
fn shift_decoy(expiry: &mut ExpiryQuotes, strike: f64, shift: f64) {
    let call = expiry
        .quotes
        .iter_mut()
        .find(|q| q.kind == Call && q.strike == strike)
        .unwrap();
    call.bid = Some(call.bid.unwrap_or(0.05) + shift);
    call.ask = Some(call.ask.unwrap() + shift);
}

#[test]
fn raw_quote_contradiction_identifies_poisoned_atm_strike_and_ignores_far_wing_decoy() -> Result<()>
{
    let euro_strikes: Vec<f64> = (78..=122).step_by(2).map(f64::from).collect();
    let euro_single = european_spot(vec![spot_expiry(0.25, &euro_strikes)]);
    let american_multi = spot_book(&[100, 220], &[], 0.0);

    for (base, decoy_strike) in [(euro_single, 120.), (american_multi, 114.)] {
        assert_no_conflict(&unfold(&base)?.diagnostics.confidence);
        let mut poisoned = base.clone();
        shift_quote(&mut poisoned.expiries[0], Call, 100., 2.50);
        assert_conflict(&poisoned, 0, 100.)?;
        let mut decoy = base;
        shift_decoy(&mut decoy.expiries[0], decoy_strike, 2.50);
        assert_no_conflict(&unfold(&decoy)?.diagnostics.confidence);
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

    shift_quote(&mut inverse.expiries[0], Call, inv_atm, 0.05);
    assert_conflict(&inverse, 0, inv_atm)
}

#[test]
fn sparse_concentration_requires_supporting_expiries_and_reports_zero_score() -> Result<()> {
    let strikes: Vec<f64> = (90..=110).step_by(2).map(f64::from).collect();
    let rich_front = spot_expiry(0.25, &strikes);
    let rich_back = spot_expiry(0.75, &strikes);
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
    let three_exp = european_spot(vec![rich_front.clone(), thin_middle.clone(), rich_back]);
    let conf = &unfold(&three_exp)?.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, Investigate, "{conf:?}");
    assert!(conf.reasons.contains(&QuoteConflict));
    let suspect = conf.suspect_strike.expect("thin expiry suspect");
    assert_eq!(suspect.expiry_index, 1, "{suspect:?}");
    assert_eq!(suspect.strike, 112.0, "{suspect:?}");
    assert_eq!(suspect.score, 0.0, "{suspect:?}");

    // With only 1 other expiry having >= 3 pairs, the guardrail suppresses QuoteConflict.
    let two_exp = european_spot(vec![rich_front, thin_middle]);
    assert_no_conflict(&unfold(&two_exp)?.diagnostics.confidence);
    Ok(())
}

#[test]
fn negative_rate_clean_chain_stays_informational() -> Result<()> {
    // At r = -0.05 and T = 4..5y, D(T) = exp(+0.20..0.25) > 1.2, so vertical slopes exceed 1.0
    // legally and must not trigger false QuoteConflict flags.
    let strikes: Vec<f64> = (64..=104).step_by(2).map(f64::from).collect();
    let rows = [4., 5.].map(|t| {
        let f = 100. / (0.05_f64 * t).exp();
        european_expiry(t, f, -0.05, 0.08, &strikes, 0.01, 0.)
    });
    let chain = european_spot(rows.into());
    let mut cfg = FitConfig::default();
    cfg.carry.allow_negative_rates = true;
    let fit = unfold_with(&chain, &cfg)?;
    assert_audit_passed(&fit);
    assert_no_conflict(&fit.diagnostics.confidence);
    Ok(())
}

#[test]
fn far_wing_decoy_in_earlier_expiry_does_not_mask_actionable_atm_conflict() -> Result<()> {
    let strikes: Vec<f64> = (78..=122).step_by(2).map(f64::from).collect();

    let mut chain = european_spot(vec![
        spot_expiry(0.25, &strikes),
        spot_expiry(0.50, &strikes),
    ]);
    shift_decoy(&mut chain.expiries[0], 120., 8.);
    shift_quote(&mut chain.expiries[1], Call, 102., 2.5);
    assert_conflict(&chain, 1, 102.)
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
                quotes.push(quote_side(
                    kind,
                    strike,
                    (bid >= tick).then_some(bid),
                    Some(ask.max(tick)),
                ));
            }
        }
        ExpiryQuotes::new(maturity, quotes)
    };

    let clean = european_spot(vec![quantized_expiry(0.25), quantized_expiry(0.50)]);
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

    let clean_fit = audited_fit(&clean)?;
    assert_eq!(clean_fit.diagnostics.quote_fit.within_one_tick_pct, 100.0);
    assert_no_conflict(&clean_fit.diagnostics.confidence);

    // Positive control: a genuinely cheap ask at K = 100.0 on the exact same adjusted-strike
    // chain must still be caught by scanning past 95.0 to the real outer chord anchor.
    let mut cheap_ask = clean;
    shift_quote(&mut cheap_ask.expiries[0], Put, 100., -1.50);
    assert_conflict(&cheap_ask, 0, 100.)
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
    let back = european_expiry(0.50, 100., 0., 0.25, &strikes, 0.01, 0.);
    european_spot(vec![parity_expiry(book), back])
}

fn check_center_conflicts(chain: OptionChain) -> Result<()> {
    let spec = chain.spec;
    let clean = audited_fit(&chain)?;
    let conf = &clean.diagnostics.confidence;
    assert_no_conflict(conf);
    assert_eq!(conf.sensitivity, None);

    // On the uniform grid 5.0 puts the center bid 0.48 above its chord, while
    // 2.5 puts the neighboring bids 0.23 above chords anchored at the center.
    // Widen only the poisoned leg by one tick in each direction of the price error.
    for (bid, ask) in [(4.99, 5.01), (2.49, 2.51), (4.98, 5.01), (2.49, 2.52)] {
        for quote in [Quote::call(100.0, bid, ask), Quote::put(100.0, bid, ask)] {
            let kind = quote.kind;
            let mut poisoned = chain.clone();
            replace_front_quote(&mut poisoned, quote);
            let fit = audited_fit(&poisoned)?;
            let conf = &fit.diagnostics.confidence;
            assert!(
                conf.level >= Investigate,
                "{spec:?} {kind:?} {bid}/{ask}: {conf:?}"
            );

            assert_suspect(conf, 0, 100.);
            if spec.is_american() {
                assert!(conf.sensitivity.is_some(), "{spec:?} {conf:?}");
            } else {
                assert_eq!(conf.level, Investigate, "{conf:?}");
                assert_eq!(conf.sensitivity, None);
            }
        }
    }
    Ok(())
}

#[test]
fn center_conflict_outranks_neighbors_on_five_and_nine_strike_grids() -> Result<()> {
    // On the five-strike grid only the center has two live pairs on each side.
    let mut asymmetric = NINE_STRIKES;
    asymmetric[5] = (103.0, 2.8);
    for book in [NINE_STRIKES, asymmetric] {
        // With nine strikes, interior neighbors can be actionable as well.
        check_center_conflicts(two_expiry_spot_chain(&book))?;
        for spec in [
            MARGIN,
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
    let mut chain = OptionChain::new(MARGIN, 0.01, vec![parity_expiry(&NINE_STRIKES[2..7])]);
    replace_front_quote(&mut chain, Quote::put(110.0, 12.99, 13.01));
    let wing = &unfold(&chain)?.diagnostics.confidence;
    assert_no_conflict(wing);

    replace_front_quote(&mut chain, Quote::call(100.0, 4.99, 5.01));
    let both = &unfold(&chain)?.diagnostics.confidence;
    assert_confidence_invariants(both);
    assert_eq!(both.level, Investigate);
    assert!(both.reasons.contains(&QuoteConflict));
    assert_eq!(both.suspect_strike.map(|s| s.strike), Some(100.0));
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
            conf.reasons.contains(&QuoteConflict),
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
        assert_no_conflict(conf);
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
    let expiry = published_expiry(0.25, forward, None, quotes);
    let mut chain = OptionChain::new(MARGIN, tick, vec![expiry]);
    let conf = &unfold(&chain)?.diagnostics.confidence;
    assert_no_conflict(conf);

    // The same grid should still identify a real bid ten ticks higher.
    replace_front_quote(&mut chain, Quote::call(100.0, 4.11, 4.12));
    let conf = &unfold(&chain)?.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert!(conf.reasons.contains(&QuoteConflict), "{conf:?}");
    assert_eq!(conf.suspect_strike.map(|s| s.strike), Some(100.0));
    Ok(())
}
