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
use tests_integration::assert_audit_passed;
use tests_integration::assert_confidence_invariants;
use tests_integration::reference_call;
use tests_integration::spot::RATE;
use tests_integration::spot::spot_book;
use unfold_core::CarryCurve;
use unfold_core::ConfidenceLevel;
use unfold_core::ConfidenceReason;
use unfold_core::ContractSpec;
use unfold_core::DeclaredDividend;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::Result;
use unfold_core::score_quotes;
use unfold_core::unfold;
use unfold_core::unfold_with;

fn filter_strikes(mut chain: OptionChain, keep: impl Fn(f64) -> bool) -> OptionChain {
    for expiry in &mut chain.expiries {
        expiry.quotes.retain(|quote| keep(quote.strike));
    }
    chain
}

fn poison_call(chain: &mut OptionChain, expiry_idx: usize, strike: f64, shift: f64) {
    let quote = chain.expiries[expiry_idx]
        .quotes
        .iter_mut()
        .find(|quote| quote.kind == Call && quote.strike == strike)
        .expect("target call quote");
    quote.bid = Some(quote.bid.unwrap() + shift);
    quote.ask = Some(quote.ask.unwrap() + shift);
}

fn poison_pair(
    chain: &mut OptionChain,
    expiry_idx: usize,
    strike: f64,
    call_shift: f64,
    put_shift: f64,
) {
    for quote in &mut chain.expiries[expiry_idx].quotes {
        if quote.strike != strike {
            continue;
        }
        let shift = if quote.kind == Call {
            call_shift
        } else {
            put_shift
        };
        quote.bid = Some((quote.bid.unwrap() + shift).max(chain.tick));
        quote.ask = Some((quote.ask.unwrap() + shift).max(chain.tick));
    }
}

fn widen_non_target_spreads(
    chain: &mut OptionChain,
    expiry_idx: usize,
    keep_tight_strike: f64,
    extra_half_spread: f64,
) {
    for quote in &mut chain.expiries[expiry_idx].quotes {
        if quote.strike == keep_tight_strike {
            continue;
        }
        if let (Some(bid), Some(ask)) = (quote.bid, quote.ask) {
            quote.bid = Some((bid - extra_half_spread).max(chain.tick));
            quote.ask = Some(ask + extra_half_spread);
        }
    }
}

fn european_equivalent(chain: &OptionChain) -> OptionChain {
    let mut euro = chain.clone();
    euro.spec = ContractSpec::linear_spot(European);
    euro
}

fn stale_tight_atm_chain() -> (OptionChain, OptionChain) {
    // Five closely spaced pairs per expiry; widening the other strikes on expiry 0 simulates a
    // stale tight quote pair at K=100 that dominates inverse-variance weighting and drags carry.
    let mut base = filter_strikes(spot_book(&[100, 220], &[], 0.0), |strike| {
        matches!(strike as i64, 96 | 98 | 100 | 102 | 104)
    });
    widen_non_target_spreads(&mut base, 0, 100.0, 0.25);

    let mut poisoned = base.clone();
    poison_pair(&mut poisoned, 0, 100.0, 0.45, -0.45);
    (base, poisoned)
}

fn smooth_drop_chain() -> OptionChain {
    // Four-expiry American spot chain whose forward drops across window 1 without discrete
    // call early-exercise behavior, making discrete dividend and smooth carry compete.
    let strikes: Vec<f64> = (84..=116).step_by(2).map(f64::from).collect();
    let smooth_drop_expiry = |maturity: f64, forward: f64| {
        let discount = (-RATE * maturity).exp();
        let total_var = 0.20_f64.powi(2) * maturity;
        let mut quotes = Vec::with_capacity(2 * strikes.len());
        for &strike in &strikes {
            let call = discount * forward * reference_call(strike / forward, total_var);
            let put = (call - discount * (forward - strike)).max(0.0);
            quotes.push(if call > 0.015 {
                Quote::call(strike, call - 0.005, call + 0.005)
            } else {
                Quote::ask_only(Call, strike, (call + 0.005).max(0.01))
            });
            quotes.push(if put > 0.015 {
                Quote::put(strike, put - 0.005, put + 0.005)
            } else {
                Quote::ask_only(Put, strike, (put + 0.005).max(0.01))
            });
        }
        ExpiryQuotes::new(maturity, quotes)
    };
    OptionChain::new(
        ContractSpec::linear_spot(American),
        0.01,
        vec![
            smooth_drop_expiry(0.125, 100.50),
            smooth_drop_expiry(0.250, 99.60),
            smooth_drop_expiry(0.375, 100.10),
            smooth_drop_expiry(0.500, 100.60),
        ],
    )
}

#[test]
fn severe_american_poisoned_quote_escalates_to_unresolved_while_clean_and_european_do_not()
-> Result<()> {
    let (base, poisoned) = stale_tight_atm_chain();

    // Positive control: clean American chain stays Informational with no counterfactual refit.
    let clean_fit = unfold(&base)?;
    assert_audit_passed(&clean_fit);
    let clean_conf = &clean_fit.diagnostics.confidence;
    assert_confidence_invariants(clean_conf);
    assert_eq!(clean_conf.level, ConfidenceLevel::Informational);
    assert!(
        !clean_conf
            .reasons
            .contains(&ConfidenceReason::QuoteConflict),
        "{clean_conf:?}"
    );
    assert_eq!(clean_conf.suspect_strike, None);
    assert_eq!(clean_conf.sensitivity, None);

    // Poisoned stale-tight near-ATM pair shifts carry materially when deleted -> Unresolved.
    let fit = unfold(&poisoned)?;
    assert_audit_passed(&fit);
    let conf = &fit.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, ConfidenceLevel::Unresolved, "{conf:?}");
    assert!(conf.reasons.contains(&ConfidenceReason::QuoteConflict));
    assert!(
        conf.reasons
            .contains(&ConfidenceReason::ExcessiveStrikeInfluence)
    );
    let suspect = conf.suspect_strike.expect("suspect strike populated");
    assert_eq!(suspect.expiry_index, 0);
    assert_eq!(suspect.strike, 100.0);
    assert!(suspect.score >= 2.0, "{suspect:?}");
    let sensitivity = conf.sensitivity.expect("counterfactual sensitivity ran");
    assert!(
        sensitivity.unstable_dividends
            || sensitivity.discount_bp >= 10.0
            || sensitivity.forward_ticks.max(sensitivity.spot_ticks) >= 5.0,
        "expected material shift for Unresolved: {sensitivity:?}"
    );

    // European control with the exact same poisoned quotes stays Investigate with no refit.
    let euro_conf = &unfold(&european_equivalent(&poisoned))?
        .diagnostics
        .confidence;
    assert_confidence_invariants(euro_conf);
    assert_eq!(
        euro_conf.level,
        ConfidenceLevel::Investigate,
        "{euro_conf:?}"
    );
    assert!(euro_conf.reasons.contains(&ConfidenceReason::QuoteConflict));
    assert!(
        !euro_conf
            .reasons
            .contains(&ConfidenceReason::ExcessiveStrikeInfluence)
    );
    assert_eq!(euro_conf.sensitivity, None, "{euro_conf:?}");
    Ok(())
}

#[test]
fn benign_american_quote_conflict_runs_counterfactual_without_escalating_to_unresolved()
-> Result<()> {
    // Dense 17-strike American chain absorbs a single local ATM conflict without moving carry
    // past the unresolved threshold.
    let mut poisoned = spot_book(&[100, 220], &[], 0.0);
    poison_call(&mut poisoned, 0, 100.0, 2.50);

    let fit = unfold(&poisoned)?;
    assert_audit_passed(&fit);
    let conf = &fit.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, ConfidenceLevel::Investigate, "{conf:?}");
    assert!(conf.reasons.contains(&ConfidenceReason::QuoteConflict));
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
    poison_call(&mut chain, 0, 100.0, 3.00);
    chain.expiries[1]
        .quotes
        .retain(|quote| matches!(quote.strike as i64, 96 | 98 | 100 | 102 | 104));
    widen_non_target_spreads(&mut chain, 1, 100.0, 0.25);
    poison_pair(&mut chain, 1, 100.0, 0.45, -0.45);

    // Static control: European ranking (no counterfactuals) puts expiry 0 first.
    let static_suspect = unfold(&european_equivalent(&chain))?
        .diagnostics
        .confidence
        .suspect_strike
        .expect("static top suspect");
    assert_eq!(static_suspect.expiry_index, 0, "{static_suspect:?}");

    let fit = unfold(&chain)?;
    assert_audit_passed(&fit);
    let conf = &fit.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, ConfidenceLevel::Unresolved, "{conf:?}");
    assert!(
        conf.reasons
            .contains(&ConfidenceReason::ExcessiveStrikeInfluence)
    );
    let suspect = conf.suspect_strike.expect("winning material suspect");
    assert_eq!(
        suspect.expiry_index, 1,
        "material second candidate should replace benign first candidate: {conf:?}"
    );
    assert_eq!(suspect.strike, 100.0);
    let sensitivity = conf.sensitivity.expect("counterfactual sensitivity");
    assert!(
        sensitivity.unstable_dividends
            || sensitivity.discount_bp >= 10.0
            || sensitivity.forward_ticks.max(sensitivity.spot_ticks) >= 5.0,
        "{sensitivity:?}"
    );
    Ok(())
}

#[test]
fn disabled_audit_skips_counterfactual_and_flags_incomplete_check_only_when_triggered() -> Result<()>
{
    let clean = spot_book(&[100, 220], &[], 0.0);
    let mut poisoned = clean.clone();
    poison_call(&mut poisoned, 0, 100.0, 2.50);

    let cfg = FitConfig {
        run_audit: false,
        ..Default::default()
    };

    // Triggered American chain with run_audit = false records IncompleteCheck and no sensitivity.
    let fit = unfold_with(&poisoned, &cfg)?;
    assert!(fit.audit.is_none());
    let conf = &fit.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, ConfidenceLevel::Investigate, "{conf:?}");
    assert!(conf.reasons.contains(&ConfidenceReason::QuoteConflict));
    assert!(conf.reasons.contains(&ConfidenceReason::IncompleteCheck));
    assert_eq!(conf.sensitivity, None, "{conf:?}");

    // Negative control: clean American chain with run_audit = false stays Informational.
    let clean_fit = unfold_with(&clean, &cfg)?;
    assert!(clean_fit.audit.is_none());
    let clean_conf = &clean_fit.diagnostics.confidence;
    assert_confidence_invariants(clean_conf);
    assert_eq!(
        clean_conf.level,
        ConfidenceLevel::Informational,
        "{clean_conf:?}"
    );
    assert!(
        !clean_conf
            .reasons
            .contains(&ConfidenceReason::IncompleteCheck)
    );
    assert_eq!(clean_conf.sensitivity, None);
    Ok(())
}

#[test]
fn american_futures_poisoned_quote_reports_zero_spot_and_dividend_sensitivity() -> Result<()> {
    let strikes: Vec<f64> = (90..=110).step_by(2).map(f64::from).collect();
    let make_expiry = |maturity: f64, forward: f64| {
        let discount = (-RATE * maturity).exp();
        let total_var = 0.22_f64.powi(2) * maturity;
        let mut quotes = Vec::with_capacity(2 * strikes.len());
        for &strike in &strikes {
            let call = discount * forward * reference_call(strike / forward, total_var);
            let put = (call - discount * (forward - strike)).max(0.0);
            quotes.push(Quote::call(strike, (call - 0.01).max(0.01), call + 0.01));
            quotes.push(Quote::put(strike, (put - 0.01).max(0.01), put + 0.01));
        }
        let mut expiry = ExpiryQuotes::new(maturity, quotes);
        expiry.delivery = Some("M1".to_string());
        expiry
    };
    let mut chain = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        0.01,
        vec![make_expiry(0.25, 100.0), make_expiry(0.50, 100.0)],
    );
    poison_call(&mut chain, 0, 100.0, 2.50);

    let fit = unfold(&chain)?;
    assert_audit_passed(&fit);
    let conf = &fit.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert!(conf.reasons.contains(&ConfidenceReason::QuoteConflict));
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

    let fit = unfold(&poisoned)?;
    assert_audit_passed(&fit);
    let conf = &fit.diagnostics.confidence;
    assert_eq!(conf.level, ConfidenceLevel::Unresolved, "{conf:?}");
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
    // 1. Clean 4-expiry chain with a strong genuine discrete dividend stays Informational.
    let genuine = spot_book(&[100, 200, 300, 400], &[(160, 2.0)], 0.0);
    let genuine_fit = unfold(&genuine)?;
    assert_audit_passed(&genuine_fit);
    let genuine_conf = &genuine_fit.diagnostics.confidence;
    assert_confidence_invariants(genuine_conf);
    assert_eq!(
        genuine_conf.level,
        ConfidenceLevel::Informational,
        "{genuine_conf:?}"
    );
    assert!(
        !genuine_conf
            .reasons
            .contains(&ConfidenceReason::CompetingCarryModel)
    );
    assert_eq!(genuine_conf.sensitivity, None);

    // 2. Ambiguous 4-expiry chain with a forward drop at expiry 1 but no discrete-dividend
    // call early-exercise jump triggers CompetingCarryModel and short-circuits to Unresolved
    // without reporting IncompleteCheck.
    let mut competing = smooth_drop_chain();
    let comp_fit = unfold(&competing)?;
    assert_audit_passed(&comp_fit);
    let comp_conf = &comp_fit.diagnostics.confidence;
    assert_confidence_invariants(comp_conf);
    assert_eq!(
        comp_conf.level,
        ConfidenceLevel::Unresolved,
        "{comp_conf:?}"
    );
    assert!(
        comp_conf
            .reasons
            .contains(&ConfidenceReason::CompetingCarryModel)
    );
    assert!(
        !comp_conf
            .reasons
            .contains(&ConfidenceReason::IncompleteCheck)
    );
    let comp_sensitivity = comp_conf
        .sensitivity
        .expect("competing carry check populates sensitivity");
    assert!(comp_sensitivity.unstable_dividends, "{comp_sensitivity:?}");
    assert!(
        comp_sensitivity.dividend_ticks > 0.0,
        "{comp_sensitivity:?}"
    );

    // 3. Explicitly declaring the dividend window suppresses CompetingCarryModel on the exact
    // same chain.
    competing.declared_dividends = vec![DeclaredDividend::date_only(0.1875)];
    let decl_fit = unfold(&competing)?;
    assert_audit_passed(&decl_fit);
    let decl_conf = &decl_fit.diagnostics.confidence;
    assert_confidence_invariants(decl_conf);
    assert_eq!(
        decl_conf.level,
        ConfidenceLevel::Informational,
        "{decl_conf:?}"
    );
    assert!(
        !decl_conf
            .reasons
            .contains(&ConfidenceReason::CompetingCarryModel),
        "declared dividend must not spuriously trigger CompetingCarryModel: {decl_conf:?}"
    );
    assert_eq!(decl_conf.sensitivity, None, "{decl_conf:?}");
    Ok(())
}

#[test]
fn simultaneous_benign_conflict_and_competing_carry_merge_sensitivity_across_paths() -> Result<()> {
    // The local call conflict triggers a strike deletion alongside the no-payment refit.
    let mut combined = smooth_drop_chain();
    poison_call(&mut combined, 3, 100.0, 2.50);

    let fit = unfold(&combined)?;
    assert_audit_passed(&fit);
    let conf = &fit.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, ConfidenceLevel::Unresolved, "{conf:?}");
    assert!(conf.reasons.contains(&ConfidenceReason::QuoteConflict));
    assert!(
        conf.reasons
            .contains(&ConfidenceReason::CompetingCarryModel)
    );

    assert!(
        !conf.reasons.contains(&ConfidenceReason::IncompleteCheck),
        "{conf:?}"
    );
    let suspect = conf.suspect_strike.expect("local call conflict");
    assert_eq!(suspect.expiry_index, 3);
    assert_eq!(suspect.strike, 100.0);

    let mut without_suspect = combined.clone();
    without_suspect.expiries[suspect.expiry_index]
        .quotes
        .retain(|quote| quote.strike != suspect.strike);
    let deletion = unfold(&without_suspect)?;
    assert_audit_passed(&deletion);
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
    let steps = [100usize, 200, 300, 400];
    let dt_base = 1.0 / 800.0;
    let ex_step = 176usize;
    let div_amount = 1.00_f64;

    let rate_at = |step: usize, sub: usize| {
        if step < 200 * sub { 0.01 } else { 0.10 }
    };
    let build_expiry = |&n_steps: &usize| {
        let sub = 400_usize.div_ceil(n_steps);
        let total = n_steps * sub;
        let dt = dt_base / sub as f64;
        let up = (0.20 * dt.sqrt()).exp();
        let ex_idx = ex_step * sub;
        let mut disc = vec![0.0_f64; total.max(ex_idx)];
        for (i, d_step) in disc.iter_mut().enumerate() {
            *d_step = (-rate_at(i, sub) * dt).exp();
        }
        let cash_at = |i: usize| {
            if ex_idx < i {
                return 0.0;
            }
            let mut df = 1.0;
            for &d_step in &disc[i..ex_idx] {
                df *= d_step;
            }
            div_amount * df
        };
        let initial = 100.0 - cash_at(0);
        let mut quotes = Vec::new();
        for strike in (84..=116).step_by(2).map(f64::from) {
            for (kind, sign) in [(Call, 1.0), (Put, -1.0)] {
                let mut values = vec![0.0; total + 2];
                for i in (0..=total).rev() {
                    let mut node = initial * up.powi(-(i as i32));
                    let escrow = cash_at(i + usize::from(kind == Put));
                    let d_step = if i < total { disc[i] } else { 1.0 };
                    let prob = if i < total {
                        ((rate_at(i, sub) * dt).exp() - up.recip()) / (up - up.recip())
                    } else {
                        0.5
                    };
                    for j in 0..=i {
                        let hold = d_step * ((1.0 - prob) * values[j] + prob * values[j + 1]);
                        values[j] = hold.max(sign * (node + escrow - strike));
                        node *= up * up;
                    }
                }
                let mut quote = Quote::ask_only(kind, strike, values[0] + 0.005);
                quote.bid = (values[0] > 0.005).then_some(values[0] - 0.005);
                quotes.push(quote);
            }
        }
        ExpiryQuotes::new(n_steps as f64 * dt_base, quotes)
    };
    let chain = OptionChain::new(
        ContractSpec::linear_spot(American),
        0.01,
        steps.iter().map(build_expiry).collect(),
    );

    let fit = unfold(&chain)?;
    assert_audit_passed(&fit);
    let conf = &fit.diagnostics.confidence;
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, ConfidenceLevel::Investigate, "{conf:?}");
    assert!(
        conf.reasons
            .contains(&ConfidenceReason::CompetingCarryModel),
        "{conf:?}"
    );
    assert!(
        !conf.reasons.contains(&ConfidenceReason::IncompleteCheck),
        "{conf:?}"
    );
    let sensitivity = conf
        .sensitivity
        .expect("CompetingCarryModel check populates sensitivity");
    assert!(sensitivity.unstable_dividends, "{sensitivity:?}");
    assert!(sensitivity.dividend_ticks > 1.0, "{sensitivity:?}");
    Ok(())
}
