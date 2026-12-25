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

//! Standalone surface audits, quote scoring and butterfly/calendar checks.

use approx::assert_abs_diff_eq;
use tests_integration::load_fixture;
use tests_integration::reference_call;
use unfold_core::AuditReport;
use unfold_core::ContractSpec;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::Quote;
use unfold_core::Result;
use unfold_core::Surface;
use unfold_core::audit_surface;
use unfold_core::score_quotes;
use unfold_core::unfold;
use unfold_core::unfold_with;

#[track_caller]
fn assert_invalid_query<T: std::fmt::Debug>(query: Result<T>) {
    let err = query.expect_err("invalid query input");
    assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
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
fn standalone_checks_reject_bad_quotes_before_scoring_or_counting_pairs() -> Result<()> {
    for name in ["ext_bimodal_event", "syn_american_discrete_div"] {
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
    let mut chain = load_fixture("ext_bimodal_event");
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
