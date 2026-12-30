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
use tests_integration::TestResult;
use tests_integration::assert_audit_passed;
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
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::RatePoint;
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

fn disjoint_american_chain(early_forward: f64, later_forward: f64, tick: f64) -> OptionChain {
    // With the same total variance, increasing the forward pushes the
    // later put below the earlier one. The grids start disjoint.
    let expiry = |time, forward: f64, start: i32| {
        let mut quotes = Vec::new();
        for index in 0..=10 {
            let k = f64::from(start + 4 * index);
            let call = 100. * reference_call(k / forward, 0.15_f64.powi(2));
            let put = call - 100. * (1. - k / forward);
            // Retain pairs whose midpoints both cover exercise. Clipping a
            // single leg would break parity and the common variance premise.
            if call < 100. - k || put < k - 100. {
                continue;
            }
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

    // Unlike zero, a positive limit requires certification. The first
    // correction moves the crossing and leaves another peak to resolve.
    cfg.spline.max_cal_refinements = 1;
    let err = unfold_with(&chain, &cfg).expect_err("calendar still crosses after one correction");
    assert_eq!(err.kind(), ErrorKind::SolverFailure, "{err}");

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
    let mut chain = disjoint_american_chain(100., 104., 0.01);
    // The default update budget must remain available through repeated certification.
    let separate = unfold(&chain)?.surface;
    let strike = 99.;
    let gap = |surface: &Surface, n| -> Result<f64> {
        let refined = |index| -> Result<f64> {
            let expiry = surface.expiry(index).unwrap();
            let price = |steps| {
                expiry
                    .pricer()
                    .with_min_tree_steps(steps)?
                    .price(Put, strike)
            };
            Ok(price(n)?.midpoint(price(n + 1)?))
        };
        Ok(refined(0)? - refined(1)?)
    };
    for expiry in &mut chain.expiries {
        expiry.quotes.push(Quote::ask_only(Call, strike, 100.));
    }
    let tolerance = 0.75 * chain.tick;
    let (low, high) = (gap(&separate, 200)?, gap(&separate, 400)?);
    assert!(high > low && low > tolerance, "gaps {low}, {high}");
    let audit = |limit| -> Result<_> {
        Ok(audit_surface(&separate, Some(&chain), 1e-6, limit)?
            .american_calendar
            .expect("spot calendar"))
    };
    // Only the doubled grid sees a violation at the intermediate limit.
    let between = audit(low.midpoint(high))?;
    assert_eq!(between.passed, Some(false), "{between:?}");
    assert_eq!(between.max_violation, Some(high));
    assert_eq!(audit(high)?.passed, Some(true));
    let before = audit(1e-3)?;
    assert_eq!(before.passed, Some(false));
    assert_eq!(before.worst.unwrap().kind, Put);
    let fit = unfold(&chain)?;
    assert!(gap(&fit.surface, 200)?.max(gap(&fit.surface, 400)?) <= tolerance);
    assert_eq!(
        fit.audit.unwrap().american_calendar.unwrap().passed,
        Some(true)
    );
    Ok(())
}

#[test]
fn american_calendar_reprices_the_unquoted_right_on_the_final_surface() -> Result<()> {
    let mut chain = disjoint_american_chain(100., 103., 0.01);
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
    let surface = unfold(&disjoint_american_chain(99., 104., 0.01))?.surface;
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

// The later smile gains ATM variance but little on the left wing. With
// rising rates the unlisted ITM call can invert even with ordered normalized calls.
fn skewed_futures(skew: f64) -> OptionChain {
    let (f, tick) = (50., 0.01);
    let book = |t, width: f64, slope: f64| {
        let quotes = (-4..=4)
            .map(|i| {
                let k = f + 2.5 * f64::from(i);
                let variance = (width + slope * (k / f - 1.)).powi(2);
                let call = f * reference_call(k / f, variance);
                if k < f {
                    let put = call + k - f;
                    Quote::put(k, put - tick, put + tick)
                } else {
                    Quote::call(k, call - tick, call + tick)
                }
            })
            .collect();
        let mut e = ExpiryQuotes::new(t, quotes);
        e.delivery = Some("A".into());
        e.public_forward = Some(f);
        e
    };
    let mut chain = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        tick,
        vec![book(0.25, 0.15, 0.), book(1., 0.18, skew)],
    );
    chain.rate_curve = vec![RatePoint::new(0.25, 0.), RatePoint::new(1., 0.05)];
    chain
}

fn other_delivery(t: f64, f: f64, tick: f64) -> ExpiryQuotes {
    let mid = f * 0.2 * t;
    let mut call = Quote::call(f, mid - tick, mid + tick);
    call.tick = Some(tick);
    let mut e = ExpiryQuotes::new(t, vec![call]);
    e.delivery = Some("B".into());
    e.public_forward = Some(f);
    e
}

#[test]
fn fixed_strike_refinement_clears_inversions_in_either_quote_order() -> Result<()> {
    // Equal total variances and a rising forward invert the unquoted spot put.
    let mut spot = disjoint_american_chain(100., 112., 0.02);
    for expiry in &mut spot.expiries {
        expiry.quotes.push(Quote::ask_only(Call, 102., 100.));
    }
    // The intervening delivery tightens the tick for the skewed outer pair.
    let mut futures = skewed_futures(0.194);
    futures.expiries.insert(1, other_delivery(0.5, 25., 0.004));

    for (mut chain, right) in [(spot, Put), (futures, Call)] {
        let mut cfg = FitConfig::default();
        cfg.spline.max_cal_refinements = 0;
        let unchecked = unfold_with(&chain, &cfg)?;
        let before = unchecked.audit.unwrap().american_calendar.unwrap();
        assert_eq!(before.passed, Some(false), "{before:?}");
        assert_eq!(before.worst.unwrap().kind, right);

        let fit = unfold(&chain)?;
        assert_audit_passed(&fit);
        for expiry in &mut chain.expiries {
            expiry.quotes.reverse();
        }
        let reversed = unfold(&chain)?;
        assert_audit_passed(&reversed);
        let far = chain.expiries.len() - 1;
        let calendar = fit.audit.unwrap().american_calendar.unwrap();
        assert_eq!(calendar.passed, Some(true), "{calendar:?}");
        let mut comparisons = 0;
        for quote in &chain.expiries[0].quotes {
            let k = quote.strike;
            if !chain.expiries[far].quotes.iter().any(|q| q.strike == k) {
                continue;
            }
            for kind in [Call, Put] {
                // Reprice both rights independently of the audit's cached trees.
                let price = |surface: &Surface, j| -> Result<f64> {
                    let slice = surface.expiry(j).unwrap();
                    let at = |n| slice.pricer().with_min_tree_steps(n)?.price(kind, k);
                    Ok(at(400)?.midpoint(at(401)?))
                };
                let near = price(&fit.surface, 0)?;
                let later = price(&fit.surface, far)?;
                assert!(
                    near <= later + calendar.tolerance,
                    "{kind:?} K={k}: {near} vs {later}, {calendar:?}"
                );
                assert_abs_diff_eq!(near, price(&reversed.surface, 0)?, epsilon = 1e-7);
                assert_abs_diff_eq!(later, price(&reversed.surface, far)?, epsilon = 1e-7);
                comparisons += 1;
            }
        }
        assert_eq!(comparisons, before.comparisons);
    }
    Ok(())
}

#[test]
fn interleaved_futures_certify_the_unquoted_right_and_preserve_snapshot_verdicts() -> TestResult {
    let mut chain = skewed_futures(0.14);
    let mut other = other_delivery(0.5, 5000., 0.25);
    // A real shared strike with a much more expensive intervening call.
    let mut ask = Quote::ask_only(Call, 40., 5000.);
    ask.tick = Some(0.25);
    other.quotes.push(ask);
    chain.expiries.insert(1, other);
    let mut cfg = FitConfig::default();
    cfg.spline.max_cal_refinements = 0;
    let raw = unfold_with(&chain, &cfg)?;
    let restored = Surface::from_snapshot(raw.surface.to_snapshot())?;
    let before = audit_surface(&restored, Some(&chain), 1e-6, 1e-3)?;
    assert_eq!(raw.audit.as_ref(), Some(&before));
    assert!(
        !before.passed && before.shape.passed && before.distribution.passed,
        "{before:?}"
    );
    assert_eq!(before.calendar.unwrap().passed, Some(true));
    let check = before.american_calendar.unwrap();
    assert_eq!(
        (check.total_pairs, check.checked_pairs, check.comparisons),
        (1, 1, 18)
    );
    assert_eq!(check.passed, Some(false));
    assert_abs_diff_eq!(check.tolerance, 0.005, epsilon = 1e-10);
    let worst = check.worst.unwrap();
    assert_eq!((worst.expiry_lo_index, worst.expiry_hi_index), (0, 2));
    assert_eq!((worst.strike, worst.kind), (40., Call));
    assert!(
        worst.inversion > check.tolerance && worst.inversion < 0.1,
        "{worst:?}"
    );
    let at_limit = audit_surface(&restored, Some(&chain), 1e-6, worst.inversion)?;
    assert!(at_limit.passed, "{at_limit:?}");

    let fit = unfold(&chain)?;
    let after = audit_surface(&fit.surface, Some(&chain), 1e-6, 1e-3)?;
    assert!(after.passed, "{after:?}");
    let calendar = after.american_calendar.as_ref().unwrap();
    assert_eq!(calendar.passed, Some(true));
    assert_eq!((calendar.total_pairs, calendar.checked_pairs), (1, 1));
    let call = |j| fit.surface.expiry(j).unwrap().price(Call, 40.);
    assert!(
        call(1)? > call(2)? + 1000.,
        "intervening call must invert across deliveries"
    );
    assert_eq!(fit.audit.as_ref(), Some(&after));
    let restored = Surface::from_snapshot(fit.surface.to_snapshot())?;
    assert_eq!(audit_surface(&restored, Some(&chain), 1e-6, 1e-3)?, after);

    // Change only the delivery assignment on the failing snapshot and chain.
    let mut snapshot = serde_json::to_value(raw.surface.to_snapshot())?;
    snapshot["expiries"][2]["delivery"] = "C".into();
    chain.expiries[2].delivery = Some("C".into());
    let separate = Surface::from_snapshot(serde_json::from_value(snapshot)?)?;
    let independent = audit_surface(&separate, Some(&chain), 1e-6, 1e-3)?;
    assert!(independent.passed, "{independent:?}");
    assert!(independent.american_calendar.is_none());
    Ok(())
}

#[test]
fn futures_blocks_honor_the_global_tick_and_only_comparable_forward_scales() -> Result<()> {
    let mut input = skewed_futures(0.135);
    input.expiries.push(other_delivery(0.5, 25., 0.01));
    // A cheap singleton does not tighten the scale for delivery A.
    let check = unfold(&input)?.audit.unwrap().american_calendar.unwrap();
    assert_abs_diff_eq!(check.tolerance, 0.005, epsilon = 1e-10);
    assert_eq!(check.passed, Some(true));
    assert!(check.max_violation.unwrap() > 0.0025, "{check:?}");

    let mut fine = input.clone();
    fine.expiries[2].quotes[0].tick = Some(0.002);
    input.expiries.push(other_delivery(0.75, 25., 0.01));
    // Either a finer tick or a second expiry on B now forces A to clear the gap.
    for (chain, limit) in [(fine, 0.0015), (input, 0.0025)] {
        let mut cfg = FitConfig::default();
        cfg.spline.max_cal_refinements = 0;
        let raw = unfold_with(&chain, &cfg)?
            .audit
            .unwrap()
            .american_calendar
            .unwrap();
        assert_eq!(raw.passed, Some(false));
        assert_eq!(raw.worst.unwrap().expiry_lo_index, 0);
        let audit = unfold(&chain)?.audit.unwrap();
        assert!(audit.passed, "{audit:?}");
        let check = audit.american_calendar.unwrap();
        assert_abs_diff_eq!(check.tolerance, limit, epsilon = 1e-10);
        assert_eq!(check.passed, Some(true));
    }
    Ok(())
}

#[test]
fn futures_calendar_requires_shared_strikes_on_the_matching_delivery() -> Result<()> {
    let chain = skewed_futures(0.14);
    let mut cfg = FitConfig::default();
    cfg.spline.max_cal_refinements = 0;
    let surface = unfold_with(&chain, &cfg)?.surface;
    let full = audit_surface(&surface, Some(&chain), 1e-6, 1e-3)?;
    assert_eq!(full.american_calendar.unwrap().passed, Some(false));

    let mut mismatch = chain.clone();
    mismatch.expiries[1].delivery = Some("B".into());
    let mut disjoint = chain;
    disjoint.expiries[0].quotes.retain(|q| q.strike < 50.);
    disjoint.expiries[1].quotes.retain(|q| q.strike >= 50.);
    for input in [None, Some(&mismatch), Some(&disjoint)] {
        let audit = audit_surface(&surface, input, 1e-6, 1e-3)?;
        assert!(audit.passed, "{audit:?}");
        let check = audit.american_calendar.unwrap();
        assert_eq!(
            (check.total_pairs, check.checked_pairs, check.comparisons),
            (1, 0, 0)
        );
        assert_eq!((check.passed, check.max_violation), (None, None));
        assert!(check.worst.is_none());
    }
    Ok(())
}

fn tightening_futures() -> OptionChain {
    let mut input = skewed_futures(0.135);
    // The two-sided parity evidence lets B's shared forward move down as
    // exercise is repriced. A's small gap then exceeds the merged tolerance.
    for t in [1.25, 1.5] {
        let put = 1.5 * t;
        let call = put + 9.5;
        let mut e = ExpiryQuotes::new(
            t,
            vec![
                Quote::call(27.5, call - 0.01, call + 0.01),
                Quote::put(27.5, put - 0.01, put + 0.01),
            ],
        );
        e.delivery = Some("B".into());
        input.expiries.push(e);
    }
    input
}

#[test]
fn fitted_forward_can_tighten_another_delivery_after_the_first_solve() -> Result<()> {
    let baseline = unfold(&skewed_futures(0.135))?;
    let alone = baseline.audit.unwrap().american_calendar.unwrap();
    assert_eq!(alone.passed, Some(true));
    assert_abs_diff_eq!(alone.tolerance, 0.005, epsilon = 1e-10);
    let gap = alone.max_violation.unwrap();
    assert!(gap > 0. && gap <= alone.tolerance, "{alone:?}");

    let input = tightening_futures();
    let mut other = input.clone();
    other.expiries.drain(..2);
    let second = unfold(&other)?;
    let first_pass = baseline
        .diagnostics
        .american_iterations
        .max(second.diagnostics.american_iterations);
    let final_limit = second.audit.unwrap().american_calendar.unwrap().tolerance;
    assert!(
        final_limit < gap,
        "initial gap {gap} must exceed {final_limit}"
    );
    let mut short = FitConfig::default();
    // A must solve twice. Leave it one update for a retry that needs at
    // least two, while still allowing B to finish its independent pass.
    short.american.max_iterations = baseline.diagnostics.american_iterations + 1;
    assert!(
        short.american.max_iterations >= first_pass,
        "first pass needs {first_pass}"
    );
    let error = unfold_with(&input, &short).expect_err("too few updates to recertify A");
    assert_eq!(error.kind(), ErrorKind::SolverFailure);
    assert_eq!(error.expiry_indices(), &[0, 1]);

    let cfg = FitConfig {
        run_audit: false,
        ..Default::default()
    };
    let fit = unfold_with(&input, &cfg)?;
    let report = audit_surface(&fit.surface, Some(&input), 1e-6, 1e-3)?;
    assert!(report.passed, "{report:?}");
    let calendar = report.american_calendar.unwrap();
    assert_eq!((calendar.checked_pairs, calendar.passed), (2, Some(true)));
    assert!(calendar.tolerance < gap, "{alone:?} vs {calendar:?}");
    assert!(
        fit.diagnostics.american_iterations > first_pass,
        "the tighter calendar must require additional updates"
    );
    Ok(())
}

#[test]
fn recertification_preserves_an_expensive_delivery_and_its_budget() -> Result<()> {
    let mut input = tightening_futures();
    let mut slow = ExpiryQuotes::new(
        2.,
        vec![Quote::call(60., 42.99, 43.01), Quote::put(60., 2.99, 3.01)],
    );
    slow.delivery = Some("C".into());
    let mut cfg = FitConfig::default();
    // Isolate C's fit from monotone discount bounds propagated from A and B.
    cfg.carry.allow_negative_rates = true;
    let budget = 7;
    cfg.american.max_iterations = budget;
    let mut single = input.clone();
    single.expiries = vec![slow.clone()];
    let reference = unfold_with(&single, &cfg)?;
    let used = reference.diagnostics.american_iterations;
    assert!(
        used > budget / 2,
        "independent delivery used {used} of {budget} updates"
    );

    input.expiries.push(slow);
    let fit = unfold_with(&input, &cfg)?;
    let report = audit_surface(&fit.surface, Some(&input), 1e-6, 1e-3)?;
    assert_eq!(fit.audit.as_ref(), Some(&report));
    assert!(report.passed, "{report:?}");
    assert_eq!(report.american_calendar.unwrap().checked_pairs, 2);
    let total = fit.diagnostics.american_iterations;
    assert!(
        (used..=budget).contains(&total),
        "reported {total} updates with budget {budget}"
    );
    assert_abs_diff_eq!(
        fit.surface.expiry(4).unwrap().price(Call, 60.)?,
        reference.surface.expiry(0).unwrap().price(Call, 60.)?,
        epsilon = 1e-8
    );
    Ok(())
}

#[test]
fn later_delivery_uses_the_tighter_forward_in_the_same_pass() -> Result<()> {
    let mut input = skewed_futures(0.135);
    let alone = unfold(&input)?.audit.unwrap().american_calendar.unwrap();
    // Two separated parity strikes identify B's rate, so B solves first
    // despite its later maturities. A can certify in one pass, but not two.
    for t in [1.25, 1.5] {
        let p = 1.5 * t;
        let mut expiry = ExpiryQuotes::new(
            t,
            vec![
                Quote::call(27.5, p + 10.09, p + 10.11),
                Quote::put(27.5, p - 0.01, p + 0.01),
                Quote::call(39., p - 0.61, p - 0.59),
                Quote::put(39., p + 0.74, p + 0.76),
            ],
        );
        expiry.delivery = Some("B".into());
        input.expiries.push(expiry);
    }
    let mut cfg = FitConfig::default();
    cfg.american.max_iterations = 5;
    let fit = unfold_with(&input, &cfg)?;
    let report = fit.audit.unwrap();
    assert!(report.passed, "{report:?}");
    let check = report.american_calendar.unwrap();
    assert_eq!((check.checked_pairs, check.passed), (2, Some(true)));
    assert!(
        alone.max_violation.unwrap() > check.tolerance,
        "{alone:?} vs {check:?}"
    );
    Ok(())
}
