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

//! Input expiry index attribution on validation, carry and solver failures.

use unfold_core::ContractSpec;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::PremiumStyle;
use unfold_core::Quote;
use unfold_core::unfold;
use unfold_core::unfold_with;

fn futures() -> OptionChain {
    let expiries = [(1., "A"), (0.75, "B"), (0.5, "A"), (0.25, "B")]
        .into_iter()
        .map(|(t, id)| {
            let mid = 8. * f64::sqrt(t);
            let mut expiry = ExpiryQuotes::new(t, vec![Quote::call(100., mid - 0.1, mid + 0.1)]);
            expiry.delivery = Some(id.into());
            expiry.public_forward = Some(100.);
            expiry
        })
        .collect();
    OptionChain::new(
        ContractSpec::linear_futures(ExerciseStyle::European, PremiumStyle::FuturesStyle),
        0.01,
        expiries,
    )
}

fn check_recovery(mut chain: OptionChain, config: &FitConfig, kind: ErrorKind, expected: &[usize]) {
    let err = unfold_with(&chain, config).expect_err("fit should fail");
    assert_eq!(err.kind(), kind, "{err:?}");
    assert_eq!(err.expiry_indices(), expected, "{err:?}");
    for &index in err.expiry_indices().iter().rev() {
        chain.expiries.remove(index);
    }
    unfold_with(&chain, config).unwrap();
}

#[test]
fn validation_identifies_original_rows_and_both_sides_of_conflicts() {
    let mut chain = futures();
    chain.expiries[1].quotes[0].strike = 0.;
    check_recovery(chain, &FitConfig::default(), ErrorKind::InvalidInput, &[1]);

    let mut chain = futures();
    chain.expiries[2].maturity = 1. - f64::EPSILON;
    check_recovery(
        chain,
        &FitConfig::default(),
        ErrorKind::InvalidInput,
        &[0, 2],
    );

    let mut chain = futures();
    chain.expiries[0].label = Some("same".into());
    chain.expiries[3].label = Some("same".into());
    assert_eq!(chain.validate().unwrap_err().expiry_indices(), &[0, 3]);
    chain.expiries[3].label = Some("  ".into());
    assert_eq!(chain.validate().unwrap_err().expiry_indices(), &[3]);
}

#[test]
fn missing_forward_and_missing_midpoints_identify_only_the_affected_delivery() {
    let mut chain = futures();
    for i in [0, 2] {
        chain.expiries[i].public_forward = None;
    }
    check_recovery(
        chain,
        &FitConfig::default(),
        ErrorKind::InsufficientQuotes,
        &[0, 2],
    );

    let mut chain = futures();
    for i in [1, 3] {
        chain.expiries[i].quotes = vec![Quote::ask_only(Call, 100., 5.)];
    }
    check_recovery(
        chain,
        &FitConfig::default(),
        ErrorKind::InsufficientQuotes,
        &[1, 3],
    );
}

#[test]
fn impossible_pair_leaves_the_other_expiry_on_the_same_delivery_usable() {
    let mut chain = futures();
    chain.expiries.truncate(3);
    chain.spot_ref = Some(100.);
    for i in [0, 2] {
        chain.expiries[i].public_forward = None;
    }
    // The put bid exceeds strike plus call ask. Only this expiry needs
    // a better anchor; the other expiry on A can still use spot.
    chain.expiries[0].quotes.push(Quote::put(100., 110., 111.));
    check_recovery(
        chain,
        &FitConfig::default(),
        ErrorKind::InsufficientQuotes,
        &[0],
    );
}

#[test]
fn nonfinite_spline_program_data_follows_the_bad_quote_in_either_input_order() {
    let mut chain = futures();
    chain.expiries.drain(1..3);
    for expiry in &mut chain.expiries {
        expiry.delivery = None;
    }
    chain.expiries[0].quotes[0].tick = Some(1e-307);
    let config = FitConfig::default();
    check_recovery(chain.clone(), &config, ErrorKind::SolverFailure, &[0]);
    chain.expiries.reverse();
    check_recovery(chain, &config, ErrorKind::SolverFailure, &[1]);
}

#[test]
fn unnamed_future_reports_the_same_input_position_in_the_cause_and_indices() {
    let mut chain = futures();
    chain.expiries.drain(1..3);
    for expiry in &mut chain.expiries {
        expiry.delivery = None;
    }
    chain.expiries[0].public_forward = None;

    let err = unfold(&chain).expect_err("the longer future lacks a forward");
    assert_eq!(err.kind(), ErrorKind::InsufficientQuotes);
    assert_eq!(err.expiry_indices(), &[0]);
    let causes = format!("{err:?}");
    assert!(causes.contains("expiry 0"), "{causes}");
    assert!(!causes.contains("expiry 1"), "{causes}");
}

#[test]
fn invalid_extrapolated_width_identifies_only_the_outlying_expiry() {
    let mut chain = futures();
    // Extrapolating the short expiry's volatility to a much later,
    // one-sided expiry puts only that width outside the usable range.
    chain.expiries[0].maturity = 1e6;
    chain.expiries[0].quotes = vec![Quote::ask_only(Call, 100., 5.)];
    check_recovery(chain, &FitConfig::default(), ErrorKind::InvalidInput, &[0]);
}

#[test]
fn probe_failure_survives_stage_context_and_maturity_sorting() {
    let mut chain = futures();
    let mut config = FitConfig::default();
    config.spline.noise_floor_vp = 0.;
    // With no spread or noise floor, scaling by the tick overflows.
    let quote = &mut chain.expiries[0].quotes[0];
    quote.tick = Some(f64::MIN_POSITIVE);
    quote.ask = quote.bid;
    check_recovery(chain, &config, ErrorKind::SolverFailure, &[0]);
}

#[test]
fn chain_wide_and_query_errors_have_no_expiry_indices() {
    let mut chain = futures();
    let fit = unfold(&chain).unwrap();
    let err = fit.surface.expiry(0).unwrap().price(Call, -1.).unwrap_err();
    assert!(err.expiry_indices().is_empty());
    chain.spec = ContractSpec::default();
    for expiry in &mut chain.expiries {
        expiry.delivery = None;
        expiry.public_forward = None;
    }
    let err = unfold(&chain).expect_err("spot needs paired quotes");
    assert_eq!(err.kind(), ErrorKind::InsufficientQuotes);
    assert!(err.expiry_indices().is_empty());
    chain.tick = 0.;
    assert!(chain.validate().unwrap_err().expiry_indices().is_empty());
    chain.tick = 0.01;
    chain.expiries.clear();
    assert!(chain.validate().unwrap_err().expiry_indices().is_empty());
}
