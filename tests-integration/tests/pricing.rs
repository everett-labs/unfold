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

//! Option pricing views, batch queries, implied volatility and total variance.

use std::fmt::Debug;

use approx::abs_diff_eq;
use approx::assert_abs_diff_eq;
use approx::assert_abs_diff_ne;
use tests_integration::assert_audit_passed;
use tests_integration::load_fixture;
use tests_integration::reference_call;
use unfold_core::ContractSpec;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::RatePoint;
use unfold_core::Result;
use unfold_core::Surface;
use unfold_core::audit_surface;
use unfold_core::unfold;
use unfold_core::unfold_with;

#[track_caller]
fn assert_invalid_query<T: Debug>(query: Result<T>) {
    let err = query.expect_err("invalid query input");
    assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
}

#[test]
fn american_batch_preserves_order_and_repeated_contracts() -> Result<()> {
    let chain = load_fixture("syn_american_discrete_div");
    let surface = unfold(&chain)?.surface;
    let contracts = [(Put, 105.0), (Call, 90.0), (Call, 105.0), (Put, 105.0)];
    for expiry in surface.expiries() {
        let prices = expiry.prices(&contracts)?;
        assert_eq!(prices.len(), contracts.len());
        assert!(expiry.prices(&[])?.is_empty());
        for ((kind, k), price) in contracts.into_iter().zip(prices) {
            assert_eq!(price, expiry.price(kind, k)?);
            let european = expiry.european_price(kind, k)?;
            assert!(price >= european);
            assert_eq!(price - european, expiry.early_exercise_premium(kind, k)?);
        }
    }
    Ok(())
}

#[test]
fn price_queries_validate_strikes_before_exercise_adjustments() -> Result<()> {
    for name in ["ext_bimodal_event", "syn_american_discrete_div"] {
        let fit = unfold(&load_fixture(name))?;
        let expiry = fit.surface.expiry(0).expect("first fitted expiry");
        for k in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_invalid_query(expiry.price(Put, k));
            assert_invalid_query(expiry.european_price(Call, k));
            assert_invalid_query(expiry.early_exercise_premium(Put, k));
        }

        let scale = expiry.prepaid_forward().expect("upfront linear contract");
        assert_eq!(expiry.european_price(Call, 0.0)?, scale);
        assert_eq!(expiry.price(Put, 0.0)?, 0.0);

        let f = expiry.forward();
        let batch = [(Call, f), (Put, f), (Call, f)];
        assert_eq!(expiry.prices(&batch)?.len(), batch.len());
        for (index, strike) in [(1, -1.0), (2, f64::NAN)] {
            let mut invalid = batch;
            invalid[index].1 = strike;
            assert_invalid_query(expiry.prices(&invalid));
        }

        // Batch pricing promises the zero-based index of the first invalid contract.
        let invalid = [(Call, f), (Put, -1.0), (Call, f64::NAN)];
        let err = expiry.prices(&invalid).expect_err("invalid strikes");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        assert!(err.message().contains("contracts[1]"), "{err}");
    }
    Ok(())
}

#[test]
fn pricer_validates_the_active_strike_coordinate() -> Result<()> {
    let fit = unfold(&load_fixture("syn_american_discrete_div"))?;
    let expiry = fit.surface.expiry(0).expect("first fitted expiry");
    let p = expiry.pricer();
    let norm = p.normalized();
    let log = p.log_moneyness();

    assert_eq!(norm.european_price(Call, 0.0)?, 1.0);
    assert_invalid_query(norm.price(Put, -1.0));
    assert_invalid_query(norm.early_exercise_premium(Call, f64::NAN));
    assert_eq!(log.price(Call, 0.0)?, norm.price(Call, 1.0)?);
    assert_eq!(log.price(Put, -1.0)?, norm.price(Put, (-1.0_f64).exp())?);
    // The ratio is finite, but converting it to a strike for the tree overflows.
    assert_invalid_query(norm.price(Put, f64::MAX));
    assert_invalid_query(log.early_exercise_premium(Call, 709.0));
    // Both finite endpoints map outside the representable positive range of K/F.
    for x in [-750.0, 710.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert_invalid_query(log.european_price(Call, x));
        assert_invalid_query(log.prices(&[(Call, -1.0), (Put, x)]));
    }
    Ok(())
}

#[test]
fn pricer_inherits_fit_steps_and_overrides_only_its_own_tree() -> Result<()> {
    const VIEW_TOL: f64 = 1e-11;

    // A published forward and unpaired OTM quotes keep carry independent of
    // the tree. Reprice the ITM side, where early exercise matters more.
    let quotes = vec![
        Quote::put(90.0, 0.70, 0.72),
        Quote::put(95.0, 1.88, 1.90),
        Quote::call(105.0, 2.05, 2.07),
        Quote::call(110.0, 0.94, 0.96),
    ];
    let mut slice = ExpiryQuotes::new(0.05, quotes);
    slice.public_forward = Some(100.0);
    let chain = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        0.01,
        vec![slice],
    );
    let mut cfg = FitConfig::default();
    cfg.american.min_tree_steps = 2;
    let fit = unfold_with(&chain, &cfg)?;
    let expiry = fit.surface.expiry(0).expect("coarse fit");
    let contracts = [(Call, 90.0), (Put, 110.0)];
    let original = expiry.prices(&contracts)?;
    let inherited = expiry.pricer().with_min_tree_steps(2)?;
    assert_eq!(original, inherited.prices(&contracts)?);

    cfg.american.min_tree_steps = 300;
    let fine = unfold_with(&chain, &cfg)?;
    let reference = fine
        .surface
        .expiry(0)
        .expect("fine fit")
        .prices(&contracts)?;
    let pricer = expiry.pricer().with_min_tree_steps(300)?;
    let norm = pricer.normalized();
    let log = pricer.log_moneyness();
    let refined_log = expiry.pricer().log_moneyness().with_min_tree_steps(300)?;
    let (kind, k) = contracts[0];
    let x = k / expiry.forward();
    assert_abs_diff_eq!(
        norm.price(kind, x)?,
        log.price(kind, x.ln())?,
        epsilon = VIEW_TOL
    );
    let repriced = pricer.prices(&contracts)?;
    // Refitting also adjusts the spline, so allow a tenth of a tick.
    assert_abs_diff_eq!(repriced, reference, epsilon = chain.tick / 10.0);
    let scale = expiry.prepaid_forward().expect("upfront futures contract");
    for (i, (kind, k)) in contracts.into_iter().enumerate() {
        let price = repriced[i];
        let coarse_error = (original[i] - reference[i]).abs();
        let refined_error = (price - reference[i]).abs();
        assert!(refined_error < coarse_error, "{kind:?} K={k}");
        let x = k / expiry.forward();
        assert_abs_diff_eq!(norm.price(kind, x)?, price / scale, epsilon = VIEW_TOL);
        assert_abs_diff_eq!(log.price(kind, x.ln())?, price / scale, epsilon = VIEW_TOL);
        let european = expiry.european_price(kind, k)?;
        assert_eq!(pricer.european_price(kind, k)?, european);
        assert_eq!(pricer.price(kind, k)?, price);
        let premium = pricer.early_exercise_premium(kind, k)?;
        assert_eq!(premium, price - european);
        assert!(premium > 0.0);
        assert_abs_diff_eq!(
            refined_log.early_exercise_premium(kind, x.ln())?,
            premium / scale,
            epsilon = VIEW_TOL
        );
        let iv = expiry.iv(k)?.expect("active strike has a strict IV");
        let call = reference_call(x, iv * iv * expiry.maturity());
        let normalized = match kind {
            Call => call,
            Put => call + x - 1.0,
        };
        let black = scale * normalized;
        assert_abs_diff_eq!(european, black, epsilon = 1e-8);
    }
    assert_eq!(expiry.prices(&contracts)?, original);
    expiry.pricer().with_min_tree_steps(4_096)?;
    for steps in [0, 1, 4_097, usize::MAX] {
        assert_invalid_query(expiry.pricer().with_min_tree_steps(steps));
    }
    Ok(())
}

#[test]
fn normalized_pricing_uses_contract_specific_premium_units() -> Result<()> {
    for name in [
        "ext_bimodal_event",
        "syn_american_discrete_div",
        "ext_limit_up_fut",
        "syn_futures_style_margin",
        "syn_crypto_inverse_pure",
    ] {
        let chain = load_fixture(name);
        let fit = unfold(&chain)?;
        for expiry in fit.surface.expiries() {
            let f = expiry.forward();
            let scale = if chain.spec.is_inverse() {
                1.0
            } else if chain.spec.is_futures_style_margin() {
                f
            } else {
                f * expiry.discount_factor().expect("upfront linear discount")
            };
            let p = expiry.pricer();
            let norm = p.normalized();
            let log = p.log_moneyness();
            let switched = log.normalized();
            for (kind, x) in [(Call, 0.9_f64), (Call, 1.0), (Put, 1.05)] {
                let k = x * f;
                let price = p.price(kind, k)? / scale;
                let european = p.european_price(kind, k)? / scale;
                let premium = p.early_exercise_premium(kind, k)? / scale;
                assert_eq!(switched.price(kind, x)?, norm.price(kind, x)?);
                for (view, value) in [(&norm, x), (&log, x.ln())] {
                    assert!(
                        abs_diff_eq!(view.price(kind, value)?, price, epsilon = 1e-10),
                        "{name}"
                    );
                    assert_abs_diff_eq!(
                        view.european_price(kind, value)?,
                        european,
                        epsilon = 1e-10
                    );
                    assert_abs_diff_eq!(
                        view.early_exercise_premium(kind, value)?,
                        premium,
                        epsilon = 1e-10
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn normalized_batches_preserve_tree_overrides_and_contract_order() -> Result<()> {
    const VIEW_TOL: f64 = 1e-11;

    let fit = unfold(&load_fixture("syn_american_discrete_div"))?;
    let expiry = fit
        .surface
        .expiry_by_label("2027-01-29")
        .expect("listed expiry");
    let scale = expiry.prepaid_forward().expect("linear spot contract");
    let contracts = [(Put, 105.0), (Call, 95.0), (Put, 105.0)];
    let ratios = contracts.map(|(kind, k)| (kind, k / expiry.forward()));
    let logs = ratios.map(|(kind, x)| (kind, x.ln()));
    let original = expiry.prices(&contracts)?;
    let coarse = expiry.pricer().with_min_tree_steps(2)?;
    let expected: Vec<_> = coarse
        .prices(&contracts)?
        .into_iter()
        .map(|price| price / scale)
        .collect();
    // The call must distinguish the trees at the precision used for the views.
    let original_call = original[1] / scale;
    assert!(expected[1].is_finite() && original_call.is_finite());
    assert_abs_diff_ne!(expected[1], original_call, epsilon = VIEW_TOL);
    assert_abs_diff_eq!(
        coarse.normalized().prices(&ratios)?,
        expected,
        epsilon = VIEW_TOL
    );
    assert_abs_diff_eq!(
        coarse.log_moneyness().prices(&logs)?,
        expected,
        epsilon = VIEW_TOL
    );
    assert_eq!(expiry.prices(&contracts)?, original);
    Ok(())
}

#[test]
fn european_contracts_have_zero_exercise_premium() -> Result<()> {
    for name in [
        "ext_bimodal_event",
        "syn_crypto_inverse_pure",
        "syn_futures_style_margin",
    ] {
        let fit = unfold(&load_fixture(name))?;
        for expiry in fit.surface.expiries() {
            let k = expiry.forward();
            let contracts = [(Call, k), (Put, k)];
            let pricer = expiry.pricer().with_min_tree_steps(300)?;
            assert_eq!(pricer.prices(&contracts)?, expiry.prices(&contracts)?);
            for (kind, k) in contracts {
                assert_eq!(expiry.price(kind, k)?, expiry.european_price(kind, k)?);
                assert_eq!(expiry.early_exercise_premium(kind, k)?, 0.0);
            }
        }
    }
    Ok(())
}

#[test]
fn expiry_iv_strictly_inverts_fitted_prices() -> Result<()> {
    let chain = load_fixture("ext_bimodal_event");
    let out = unfold(&chain)?;
    let expiry = out.surface.expiry(0).expect("first fitted expiry");
    let pricer = expiry.pricer().normalized();
    let f0 = expiry.forward();
    let t0 = expiry.maturity();
    assert_eq!(expiry.atm_iv(), expiry.iv(f0)?);

    let mut round_trips = 0;
    for mult in [0.75, 0.85, 0.95, 1.0, 1.05, 1.15, 1.30] {
        let k = f0 * mult;
        let c_surf = pricer.european_price(Call, mult)?;
        let iv = expiry.iv(k)?;
        if (0.85..=1.15).contains(&mult) {
            assert!(iv.is_some(), "missing IV at active strike K={k}");
        }
        if let Some(iv) = iv {
            assert!(iv.is_finite() && iv > 0.0, "invalid IV {iv} at K={k}");
            let c_rt = reference_call(mult, iv * iv * t0);
            assert!(
                abs_diff_eq!(c_rt, c_surf, epsilon = 1e-9),
                "mult={mult}: round-trip mismatch c_rt={c_rt} vs c_surf={c_surf}"
            );
            round_trips += 1;
        }
        // Smoothed IV always remains finite and positive
        let iv_sm = expiry.iv_smoothed(k)?;
        assert!(iv_sm.is_finite() && iv_sm > 0.0);
    }
    assert!(
        round_trips >= 5,
        "expected at least five Black-76 round trips, got {round_trips}"
    );
    Ok(())
}

#[test]
fn total_variance_reprices_european_equivalents_across_expiries() -> Result<()> {
    for name in [
        "ext_bimodal_event",
        "syn_american_discrete_div",
        "syn_crypto_inverse_pure",
    ] {
        let surface = unfold(&load_fixture(name))?.surface;
        for expiry in surface.expiries() {
            let f = expiry.forward();
            let pricer = expiry.pricer().normalized();
            assert_eq!(expiry.atm_total_variance(), expiry.total_variance(f)?);
            for x in [0.95, 1.0, 1.05] {
                let k = f * x;
                let iv = expiry.iv(k)?.expect("active strike IV");
                let w = expiry.total_variance(k)?.expect("active strike variance");
                assert_eq!(w, iv * iv * expiry.maturity());
                let price = reference_call(x, w);
                assert!(
                    abs_diff_eq!(price, pricer.european_price(Call, x)?, epsilon = 1e-9),
                    "{name}, K={k}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn subnormal_maturity_preserves_total_variance_through_snapshot_restore() -> Result<()> {
    let spec = ContractSpec::linear_futures(European, Upfront);
    let forward = 9.99;
    let mut book = ExpiryQuotes::new(1.4e-309, vec![Quote::call(forward, 3.88, 3.883)]);
    book.public_forward = Some(forward);
    let chain = OptionChain::new(spec, 0.001, vec![book]);
    let fit = unfold_with(&chain, &FitConfig::default())?;
    assert_audit_passed(&fit);
    let restored = Surface::from_snapshot(fit.surface.to_snapshot())?;
    let audit = audit_surface(&restored, Some(&chain), 1e-6, 1e-3)?;
    assert!(audit.passed, "{audit:?}");

    for surface in [&fit.surface, &restored] {
        let expiry = surface.expiry(0).expect("listed expiry");
        let w = expiry
            .total_variance(expiry.forward())?
            .expect("ATM variance");
        assert!(w.is_finite() && w > 0., "ATM variance = {w}");
        assert_eq!(expiry.atm_total_variance(), Some(w));
        let view = surface.interpolate_expiry(expiry.maturity())?;
        assert_eq!(view.atm_total_variance()?, Some(w));
        let call = expiry.pricer().normalized().european_price(Call, 1.)?;
        assert_abs_diff_eq!(reference_call(1., w), call, epsilon = 1e-9);
    }
    Ok(())
}

#[test]
fn volatility_queries_distinguish_invalid_strikes_from_unavailable_iv() -> Result<()> {
    let fit = unfold(&load_fixture("syn_american_discrete_div"))?;
    let expiry = fit
        .surface
        .expiry_by_label("2027-01-29")
        .expect("listed expiry");
    for strike in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_invalid_query(expiry.iv(strike));
        assert_invalid_query(expiry.iv_smoothed(strike));
        assert_invalid_query(expiry.total_variance(strike));
    }

    // The remote wing has zero time value but still admits a smoothed IV.
    let far = expiry.forward() * 1e6;
    assert!(expiry.iv_smoothed(far)?.is_finite());
    assert_eq!(expiry.iv(far)?, None);
    assert_eq!(expiry.total_variance(far)?, None);
    Ok(())
}

#[test]
fn negative_zero_strike_matches_positive_zero_on_american_dividend_chains() -> Result<()> {
    let surface = unfold(&load_fixture("syn_american_discrete_div"))?.surface;
    for expiry in surface.expiries() {
        let pricer = expiry.pricer();
        let norm = pricer.normalized();
        for kind in [Call, Put] {
            assert_eq!(pricer.price(kind, -0.0)?, pricer.price(kind, 0.0)?);
            assert_eq!(
                pricer.european_price(kind, -0.0)?,
                pricer.european_price(kind, 0.0)?
            );
            assert_eq!(
                pricer.early_exercise_premium(kind, -0.0)?,
                pricer.early_exercise_premium(kind, 0.0)?
            );
            assert_eq!(norm.price(kind, -0.0)?, norm.price(kind, 0.0)?);
            assert!(pricer.price(kind, -0.0)?.is_finite());
        }
        assert_eq!(
            pricer.prices(&[(Call, -0.0), (Put, -0.0)])?,
            pricer.prices(&[(Call, 0.0), (Put, 0.0)])?
        );
    }
    Ok(())
}

#[test]
fn american_pricer_preserves_exercise_premium_at_max_tree_steps() -> Result<()> {
    // At forward = 1e270 (ln(F) ~ 621.7), T = 1.0, sigma = 1.5:
    // - 200 steps stays well below f64::MAX (621.7 + 199 * 1.5 / sqrt(200) ~ 642.8 < 709.78),
    // - 4096 steps overflows f64::MAX on an unscaled lattice (621.7 + 4081 * 1.5 / 64 ~ 717.3 >
    //   709.78).
    // Scaled rollback must preserve the full American early-exercise premium for both calls and
    // puts.
    let maturity = 1.0_f64;
    let rate = 0.05_f64;
    let forward = 1e270_f64;
    let discount = (-rate * maturity).exp();
    let sigma = 1.5_f64;
    let w = sigma * sigma * maturity;
    let mut quotes = Vec::new();
    for m in [0.6, 0.8, 1.0, 1.25, 1.6] {
        let k = m * forward;
        let c = discount * forward * reference_call(m, w);
        let p = c + discount * (k - forward);
        quotes.push(Quote::call(k, c, c * 1.04));
        quotes.push(Quote::put(k, p, p * 1.04));
    }
    let mut slice = ExpiryQuotes::new(maturity, quotes);
    slice.public_forward = Some(forward);
    let mut chain = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        forward * 1e-4,
        vec![slice],
    );
    chain.rate_curve = vec![RatePoint::new(maturity, rate)];
    let surface = unfold(&chain)?.surface;
    let expiry = surface.expiry(0).expect("fitted expiry");
    let fitted_sigma = expiry.iv_smoothed(forward)?;
    assert!(
        forward.ln() + 4_081.0 * fitted_sigma.min(5.0) * (maturity / 4_096.0).sqrt() > 710.0,
        "expected unscaled f64::MAX overflow at 4096 steps, got sigma={fitted_sigma}"
    );
    let reference = expiry.pricer().with_min_tree_steps(200)?;
    let max_steps = expiry.pricer().with_min_tree_steps(4_096)?;
    for kind in [Call, Put] {
        let p_ref = reference.price(kind, forward)?;
        let p_max = max_steps.price(kind, forward)?;
        let prem_ref = reference.early_exercise_premium(kind, forward)?;
        let prem_max = max_steps.early_exercise_premium(kind, forward)?;
        assert!(p_max.is_finite() && prem_max.is_finite());
        assert!(
            prem_ref > 1e-3 * forward && prem_max > 1e-3 * forward,
            "{kind:?} prem_ref={prem_ref:e} prem_max={prem_max:e}"
        );
        assert_abs_diff_eq!(p_max / forward, p_ref / forward, epsilon = 1e-3);
    }
    Ok(())
}
