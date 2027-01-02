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

//! Black-box integration tests for on-demand American counterfactual confidence diagnostics.

use approx::assert_abs_diff_eq;
use tests_integration::assert_confidence_invariants;
use tests_integration::assert_confidence_state;
use tests_integration::audited_fit;
use tests_integration::european_expiry;
use tests_integration::shift_quote;
use tests_integration::spot::RATE;
use tests_integration::spot::spot_book;
use tests_integration::spot::spot_book_with_escrow;
use unfold_core::CalibrationConfidence;
use unfold_core::CarryCurve;
use unfold_core::ConfidenceLevel::Informational;
use unfold_core::ConfidenceLevel::Investigate;
use unfold_core::ConfidenceLevel::Unresolved;
use unfold_core::ConfidenceReason::CompetingCarryModel;
use unfold_core::ConfidenceReason::ExcessiveStrikeInfluence;
use unfold_core::ConfidenceReason::IncompleteCheck;
use unfold_core::ConfidenceReason::QuoteConflict;
use unfold_core::ContractSpec;
use unfold_core::DeclaredDividend;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Result;
use unfold_core::score_quotes;
use unfold_core::unfold;
use unfold_core::unfold_with;

fn narrow_book(expiry: &mut ExpiryQuotes) {
    expiry
        .quotes
        .retain(|q| matches!(q.strike as i64, 96 | 98 | 100 | 102 | 104));
}

// Widen the other strikes to leave a stale tight pair at K=100 dominating carry.
fn widen_wings(expiry: &mut ExpiryQuotes, tick: f64) {
    for q in expiry.quotes.iter_mut().filter(|q| q.strike != 100.) {
        if let (Some(bid), Some(ask)) = (q.bid, q.ask) {
            q.bid = Some((bid - 0.25).max(tick));
            q.ask = Some(ask + 0.25);
        }
    }
}

fn poison_pair(expiry: &mut ExpiryQuotes, tick: f64) {
    for q in expiry.quotes.iter_mut().filter(|q| q.strike == 100.) {
        let shift = if q.kind == Call { 0.45 } else { -0.45 };
        q.bid = Some((q.bid.unwrap() + shift).max(tick));
        q.ask = Some((q.ask.unwrap() + shift).max(tick));
    }
}

fn european_equivalent(chain: &OptionChain) -> OptionChain {
    let mut euro = chain.clone();
    euro.spec = ContractSpec::linear_spot(European);
    euro
}

fn stale_tight_atm_chain() -> (OptionChain, OptionChain) {
    let mut base = spot_book(&[100, 220], &[], 0.);
    for expiry in &mut base.expiries {
        narrow_book(expiry);
    }
    widen_wings(&mut base.expiries[0], base.tick);
    let mut poisoned = base.clone();
    poison_pair(&mut poisoned.expiries[0], poisoned.tick);
    (base, poisoned)
}

fn smooth_drop_chain() -> OptionChain {
    // Four-expiry American spot chain whose forward drops across window 1 without discrete
    // call early-exercise behavior, making discrete dividend and smooth carry compete.
    let strikes: Vec<f64> = (84..=116).step_by(2).map(f64::from).collect();

    let rows = [
        (0.125, 100.50),
        (0.250, 99.60),
        (0.375, 100.10),
        (0.500, 100.60),
    ]
    .map(|(t, f)| {
        let mut e = european_expiry(t, f, RATE, 0.20, &strikes, 0.005, 0.);
        for q in &mut e.quotes {
            q.bid = q.bid.filter(|&bid| bid > 0.01);
        }
        e
    });
    OptionChain::new(ContractSpec::linear_spot(American), 0.01, rows.into())
}

fn assert_material_sensitivity(conf: &CalibrationConfidence, index: usize) {
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, Unresolved, "{conf:?}");
    assert!(conf.reasons.contains(&ExcessiveStrikeInfluence), "{conf:?}");
    let suspect = conf.suspect_strike.unwrap();
    assert_eq!(suspect.expiry_index, index, "{conf:?}");
    assert_eq!(suspect.strike, 100., "{conf:?}");
    let sensitivity = conf.sensitivity.expect("counterfactual sensitivity ran");
    assert!(
        sensitivity.unstable_dividends
            || sensitivity.discount_bp >= 10.0
            || sensitivity.forward_ticks.max(sensitivity.spot_ticks) >= 5.0,
        "expected material shift for Unresolved: {sensitivity:?}"
    );
}

#[test]
fn severe_american_poisoned_quote_escalates_to_unresolved_while_clean_and_european_do_not()
-> Result<()> {
    let (base, poisoned) = stale_tight_atm_chain();

    // Positive control: clean American chain stays Informational with no counterfactual refit.
    let clean_fit = audited_fit(&base)?;
    let clean_conf = &clean_fit.diagnostics.confidence;
    assert_confidence_invariants(clean_conf);
    assert_eq!(clean_conf.level, Informational, "{clean_conf:?}");
    assert!(
        !clean_conf.reasons.contains(&QuoteConflict),
        "{clean_conf:?}"
    );
    assert_eq!(clean_conf.suspect_strike, None);
    assert_eq!(clean_conf.sensitivity, None);

    // Poisoned stale-tight near-ATM pair shifts carry materially when deleted -> Unresolved.
    let fit = audited_fit(&poisoned)?;
    let conf = &fit.diagnostics.confidence;
    assert_material_sensitivity(conf, 0);
    assert!(conf.reasons.contains(&QuoteConflict), "{conf:?}");
    assert!(conf.suspect_strike.unwrap().score >= 2., "{conf:?}");

    // European control with the exact same poisoned quotes stays Investigate with no refit.
    let euro_conf = &unfold(&european_equivalent(&poisoned))?
        .diagnostics
        .confidence;
    assert_confidence_invariants(euro_conf);
    assert_eq!(euro_conf.level, Investigate, "{euro_conf:?}");
    assert!(euro_conf.reasons.contains(&QuoteConflict));
    assert!(!euro_conf.reasons.contains(&ExcessiveStrikeInfluence));
    assert_eq!(euro_conf.sensitivity, None, "{euro_conf:?}");
    Ok(())
}

#[test]
fn benign_american_quote_conflict_runs_counterfactual_without_escalating_to_unresolved()
-> Result<()> {
    // Dense 17-strike American chain absorbs a single local ATM conflict without moving carry
    // past the unresolved threshold.
    let mut poisoned = spot_book(&[100, 220], &[], 0.0);
    shift_quote(&mut poisoned.expiries[0], Call, 100.0, 2.50);

    let fit = audited_fit(&poisoned)?;
    let conf = &fit.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, Investigate, "{conf:?}");
    assert!(conf.reasons.contains(&QuoteConflict));
    let suspect = conf.suspect_strike.expect("suspect strike populated");
    assert_eq!(suspect.expiry_index, 0);
    assert_eq!(suspect.strike, 100.0);
    let sensitivity = conf
        .sensitivity
        .expect("American suspect must trigger counterfactual refit");
    assert!(
        !sensitivity.unstable_dividends
            && sensitivity.discount_bp < 10.0
            && sensitivity.forward_ticks < 5.0
            && sensitivity.spot_ticks < 5.0,
        "expected sub-unresolved carry sensitivity: {sensitivity:?}"
    );
    Ok(())
}

#[test]
fn second_ranked_material_suspect_supersedes_stronger_benign_conflict() -> Result<()> {
    // Expiry 0 has a dense 17-strike book with a huge (+3.0) single-call typo that the solver
    // robustly downweights (high conflict score, benign carry shift). Expiry 1 has a sparser
    // book with a smaller stale-tight pair shift (lower conflict score, material carry shift).
    let mut chain = spot_book(&[100, 220], &[], 0.0);
    shift_quote(&mut chain.expiries[0], Call, 100.0, 3.00);

    narrow_book(&mut chain.expiries[1]);
    widen_wings(&mut chain.expiries[1], chain.tick);
    poison_pair(&mut chain.expiries[1], chain.tick);

    // Static control: European ranking (no counterfactuals) puts expiry 0 first.
    let static_suspect = unfold(&european_equivalent(&chain))?
        .diagnostics
        .confidence
        .suspect_strike
        .expect("static top suspect");
    assert_eq!(static_suspect.expiry_index, 0, "{static_suspect:?}");

    let fit = audited_fit(&chain)?;
    let conf = &fit.diagnostics.confidence;
    assert_material_sensitivity(conf, 1);
    Ok(())
}

#[test]
fn disabled_audit_skips_counterfactual_and_flags_incomplete_check_only_when_triggered() -> Result<()>
{
    let clean = spot_book(&[100, 220], &[], 0.0);
    let mut poisoned = clean.clone();
    shift_quote(&mut poisoned.expiries[0], Call, 100.0, 2.50);

    let cfg = FitConfig {
        run_audit: false,
        ..Default::default()
    };

    // Triggered American chain with run_audit = false records IncompleteCheck and no sensitivity.
    let fit = unfold_with(&poisoned, &cfg)?;
    assert!(fit.audit.is_none());
    let conf = &fit.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, Investigate, "{conf:?}");
    assert!(conf.reasons.contains(&QuoteConflict));
    assert!(conf.reasons.contains(&IncompleteCheck));
    assert_eq!(conf.sensitivity, None, "{conf:?}");

    // Negative control: clean American chain with run_audit = false stays Informational.
    let clean_fit = unfold_with(&clean, &cfg)?;
    assert!(clean_fit.audit.is_none());
    let clean_conf = &clean_fit.diagnostics.confidence;
    assert_confidence_invariants(clean_conf);
    assert_eq!(clean_conf.level, Informational, "{clean_conf:?}");
    assert!(!clean_conf.reasons.contains(&IncompleteCheck));
    assert_eq!(clean_conf.sensitivity, None);
    Ok(())
}

#[test]
fn american_futures_poisoned_quote_reports_zero_spot_and_dividend_sensitivity() -> Result<()> {
    let strikes: Vec<f64> = (90..=110).step_by(2).map(f64::from).collect();

    // European prices on an American contract isolate the counterfactual path.
    let rows = [0.25, 0.5].map(|t| {
        let mut expiry = european_expiry(t, 100., RATE, 0.22, &strikes, 0.01, 0.);
        expiry.delivery = Some("M1".into());
        for q in &mut expiry.quotes {
            q.bid = Some(q.bid.unwrap_or_default().max(0.01));
        }
        expiry
    });
    let mut chain = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        0.01,
        rows.into(),
    );
    shift_quote(&mut chain.expiries[0], Call, 100.0, 2.50);

    let fit = audited_fit(&chain)?;
    let conf = &fit.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert!(conf.reasons.contains(&QuoteConflict));
    let sensitivity = conf
        .sensitivity
        .expect("American futures suspect must run counterfactual");
    assert_eq!(sensitivity.spot_ticks, 0.0, "{sensitivity:?}");
    assert_eq!(sensitivity.dividend_ticks, 0.0, "{sensitivity:?}");
    assert!(!sensitivity.unstable_dividends, "{sensitivity:?}");
    Ok(())
}

#[test]
fn counterfactual_checks_never_mutate_or_replace_fitted_surface_or_quote_fit() -> Result<()> {
    let (_, poisoned) = stale_tight_atm_chain();

    let fit = audited_fit(&poisoned)?;
    let conf = &fit.diagnostics.confidence;
    assert_eq!(conf.level, Unresolved, "{conf:?}");
    let sensitivity = conf.sensitivity.expect("counterfactual sensitivity");

    // Re-score the returned surface against the full poisoned chain: diagnostics.quote_fit must
    // match the full-chain fit, not a dropped-strike counterfactual surface.
    let rescored = score_quotes(&fit.surface, &poisoned, 1e-4)?;
    assert_eq!(fit.diagnostics.quote_fit, rescored);

    // Manually fit the strike-deleted chain and verify the returned surface stayed distinct
    // from the counterfactual surface by the reported forward sensitivity.
    let mut without_suspect = poisoned.clone();
    without_suspect.expiries[0]
        .quotes
        .retain(|quote| quote.strike != 100.0);
    let alt_fit = unfold(&without_suspect)?;
    let max_forward_diff_ticks = fit
        .surface
        .carry()
        .forwards()
        .iter()
        .zip(alt_fit.surface.carry().forwards())
        .map(|(left, right)| (left - right).abs() / poisoned.tick)
        .fold(0.0_f64, f64::max);
    assert_abs_diff_eq!(
        max_forward_diff_ticks,
        sensitivity.forward_ticks,
        epsilon = 1e-9
    );
    assert!(
        max_forward_diff_ticks >= 5.0
            || sensitivity.spot_ticks >= 5.0
            || sensitivity.discount_bp >= 10.0,
        "expected returned surface to remain distinct from deleted-strike refit: {sensitivity:?}"
    );
    Ok(())
}

#[test]
fn competing_carry_model_check_distinguishes_genuine_declared_and_ambiguous_dividends() -> Result<()>
{
    let genuine = spot_book(&[100, 200, 300, 400], &[(160, 2.)], 0.);
    let ambiguous = smooth_drop_chain();
    let mut declared = ambiguous.clone();
    declared.declared_dividends = vec![DeclaredDividend::date_only(0.1875)];
    for (chain, level) in [
        (genuine, Informational),
        (ambiguous, Unresolved),
        (declared, Informational),
    ] {
        let fit = audited_fit(&chain)?;
        let conf = &fit.diagnostics.confidence;
        // Only the unexplained forward drop should trigger a competing model.
        if level == Unresolved {
            assert_confidence_state(conf, level, &[CompetingCarryModel]);
            let sensitivity = conf.sensitivity.unwrap();
            assert!(sensitivity.unstable_dividends, "{sensitivity:?}");
            assert!(sensitivity.dividend_ticks > 0., "{sensitivity:?}");
        } else {
            assert_confidence_state(conf, level, &[]);
            assert_eq!(conf.sensitivity, None, "{conf:?}");
        }
    }
    Ok(())
}

#[test]
fn simultaneous_benign_conflict_and_competing_carry_merge_sensitivity_across_paths() -> Result<()> {
    // The local call conflict triggers a strike deletion alongside the no-payment refit.
    let mut combined = smooth_drop_chain();
    shift_quote(&mut combined.expiries[3], Call, 100.0, 2.50);

    let fit = audited_fit(&combined)?;
    let conf = &fit.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, Unresolved, "{conf:?}");
    assert!(conf.reasons.contains(&QuoteConflict));
    assert!(conf.reasons.contains(&CompetingCarryModel), "{conf:?}");
    assert!(!conf.reasons.contains(&IncompleteCheck), "{conf:?}");
    let suspect = conf.suspect_strike.expect("local call conflict");
    assert_eq!(suspect.expiry_index, 3);
    assert_eq!(suspect.strike, 100.0);

    let mut without_suspect = combined.clone();
    without_suspect.expiries[suspect.expiry_index]
        .quotes
        .retain(|quote| quote.strike != suspect.strike);
    let deletion = audited_fit(&without_suspect)?;
    let base = fit.surface.carry();
    let reduced = deletion.surface.carry();
    assert_eq!(base.maturities(), reduced.maturities());

    // Dividend schedules omit empty windows. Compare PVs on the common maturity grid,
    // including windows that appear or disappear when the strike is removed.
    let window_pv = |carry: &CarryCurve, maturity: f64| {
        carry
            .dividends()
            .unwrap()
            .iter()
            .filter(|dividend| dividend.latest == maturity)
            .map(|dividend| dividend.present_value)
            .sum::<f64>()
    };
    let mut deletion_dividend_ticks = 0.0_f64;
    let mut no_payment_dividend_ticks = 0.0_f64;
    for &maturity in base.maturities() {
        let base_pv = window_pv(base, maturity);
        let reduced_pv = window_pv(reduced, maturity);
        deletion_dividend_ticks =
            deletion_dividend_ticks.max((base_pv - reduced_pv).abs() / combined.tick);
        no_payment_dividend_ticks = no_payment_dividend_ticks.max(base_pv.abs() / combined.tick);
    }
    let sensitivity = conf.sensitivity.expect("merged sensitivity");
    assert!(
        no_payment_dividend_ticks > 0.0,
        "expected an active dividend window"
    );
    assert!(sensitivity.unstable_dividends, "{sensitivity:?}");
    assert_abs_diff_eq!(
        sensitivity.dividend_ticks,
        deletion_dividend_ticks.max(no_payment_dividend_ticks),
        epsilon = 1e-9
    );

    // Only the deletion surface can be reconstructed publicly. Every component must
    // retain its deletion shift and at least one must reflect the competing model.
    let max_shift = |original: &[f64], alternative: &[f64]| {
        assert_eq!(original.len(), alternative.len());
        (0..original.len())
            .map(|index| (original[index] - alternative[index]).abs())
            .fold(0.0_f64, f64::max)
    };
    let deletion_forward_ticks = max_shift(base.forwards(), reduced.forwards()) / combined.tick;
    let deletion_spot_ticks =
        (base.spot().unwrap() - reduced.spot().unwrap()).abs() / combined.tick;
    let deletion_discount_bp = max_shift(
        base.discount_factors().unwrap(),
        reduced.discount_factors().unwrap(),
    ) * 1e4;
    let shifts = [
        (sensitivity.forward_ticks, deletion_forward_ticks),
        (sensitivity.spot_ticks, deletion_spot_ticks),
        (sensitivity.discount_bp, deletion_discount_bp),
        (sensitivity.dividend_ticks, deletion_dividend_ticks),
    ];
    // The deletion moves the discount by more than ten basis points.
    // The no-payment fit supplies the materially larger dividend shift.
    assert!(deletion_discount_bp > 10., "{shifts:?}");
    assert_abs_diff_eq!(
        sensitivity.discount_bp,
        deletion_discount_bp,
        epsilon = 1e-9
    );
    assert!(
        no_payment_dividend_ticks > deletion_dividend_ticks + 1.,
        "{shifts:?}"
    );
    assert!(
        shifts
            .iter()
            .all(|&(merged, deleted)| merged + 1e-9 >= deleted),
        "{shifts:?}"
    );
    Ok(())
}

#[test]
fn competing_carry_model_confirms_genuine_dividend_when_supported_across_strikes() -> Result<()> {
    // Upward-sloping interest rates (1% on [0, 0.25], 10% forward rate on [0.25, 0.50]) plus a
    // genuine 1.00 discrete dividend at T = 0.22 make the raw forward drop under-explained by
    // the median tail drift (triggering Path B), while multi-strike American call early-exercise
    // evidence confirms the payment even after deleting the strongest supporting strike.
    // No tree interval straddles the rate change and the dividend precedes it.
    let chain = spot_book_with_escrow(
        &[100, 200, 300, 400],
        &[(176, 1.)],
        0.,
        |start, _| if start < 0.25 { 0.01 } else { 0.10 },
        |_| (84..=116).step_by(2).map(f64::from),
        |factor, n| (0..n).fold(1., |d, _| d * factor),
    );

    let fit = audited_fit(&chain)?;
    let conf = &fit.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, Investigate, "{conf:?}");
    assert!(conf.reasons.contains(&CompetingCarryModel), "{conf:?}");
    assert!(!conf.reasons.contains(&IncompleteCheck), "{conf:?}");
    let sensitivity = conf
        .sensitivity
        .expect("CompetingCarryModel check populates sensitivity");
    assert!(sensitivity.unstable_dividends, "{sensitivity:?}");
    assert!(sensitivity.dividend_ticks > 1.0, "{sensitivity:?}");
    Ok(())
}
