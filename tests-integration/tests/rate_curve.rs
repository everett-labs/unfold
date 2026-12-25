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

use approx::assert_abs_diff_eq;
use tests_integration::reference_call;
use unfold_core::ExerciseStyle::*;
use unfold_core::OptionKind::*;
use unfold_core::PremiumStyle::*;
use unfold_core::*;

fn check_audit(fit: &Fit) {
    let audit = fit.audit.as_ref().unwrap();
    assert!(audit.passed, "{audit:?}");
    if let Some(cal) = audit.calendar {
        if cal.checked_pairs > 0 {
            assert_eq!(cal.passed, Some(true), "{audit:?}");
        }
    }
}

fn european_expiry(
    t: f64,
    forward: f64,
    rate: f64,
    vol: f64,
    strikes: &[f64],
    half_spread: f64,
    skew_per_strike: f64,
) -> ExpiryQuotes {
    let d = (-rate * t).exp();
    let var = vol * vol * t;
    let mut quotes = Vec::with_capacity(2 * strikes.len());
    for &k in strikes {
        let call = d * forward * reference_call(k / forward, var);
        let put = (call - d * (forward - k)).max(0.0);
        // Optional parity skew inside the spread to simulate noisy short-end quotes.
        let bias = skew_per_strike * (k - forward);
        let c_mid = call + 0.5 * bias;
        let p_mid = put - 0.5 * bias;
        quotes.push(if c_mid > half_spread + 1e-4 {
            Quote::call(k, c_mid - half_spread, c_mid + half_spread)
        } else {
            Quote::ask_only(Call, k, (c_mid + half_spread).max(0.01))
        });
        quotes.push(if p_mid > half_spread + 1e-4 {
            Quote::put(k, p_mid - half_spread, p_mid + half_spread)
        } else {
            Quote::ask_only(Put, k, (p_mid + half_spread).max(0.01))
        });
    }
    ExpiryQuotes::new(t, quotes)
}

#[test]
fn rate_curve_validation_and_serde_round_trip() -> Result<()> {
    let strikes = [90., 95., 100., 105., 110.];
    let base_expiry = european_expiry(0.5, 100., 0.04, 0.20, &strikes, 0.02, 0.0);

    // Non-discount specs reject a non-empty rate curve.
    for spec in [
        ContractSpec::linear_futures(European, FuturesStyle),
        ContractSpec::linear_futures(American, FuturesStyle),
        ContractSpec::inverse_spot(),
    ] {
        let mut chain = OptionChain::new(spec, 0.01, vec![base_expiry.clone()]);
        if spec.is_inverse() {
            chain.expiries[0].public_forward = Some(100.);
        }
        chain.rate_curve = vec![RatePoint::new(0.5, 0.04)];
        let err = chain.validate().unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }

    // Invalid maturities, non-finite rates, extreme discount overflow/underflow, and duplicates.
    let spec = ContractSpec::linear_spot(European);
    let invalid_curves: Vec<Vec<RatePoint>> = vec![
        vec![RatePoint::new(0.0, 0.04)],
        vec![RatePoint::new(-0.25, 0.04)],
        vec![RatePoint::new(f64::NAN, 0.04)],
        vec![RatePoint::new(f64::INFINITY, 0.04)],
        vec![RatePoint::new(0.5, f64::NAN)],
        vec![RatePoint::new(0.5, f64::INFINITY)],
        vec![RatePoint::new(0.5, f64::NEG_INFINITY)],
        vec![RatePoint::new(1.0, 1e5)],
        vec![RatePoint::new(1.0, -1e5)],
        vec![RatePoint::from_discount(0.5, 0.0)],
        vec![RatePoint::from_discount(0.5, -0.98)],
        vec![RatePoint::new(0.5, 0.04), RatePoint::new(0.5, 0.045)],
        vec![
            RatePoint::new(0.5, 0.04),
            RatePoint::new(0.5 + 5e-13, 0.045),
        ],
    ];
    for curve in invalid_curves {
        let mut chain = OptionChain::new(spec, 0.01, vec![base_expiry.clone()]);
        chain.rate_curve = curve;
        let err = chain.validate().unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }

    // Just outside duplicate tolerance passes validation, as does from_discount round-trip.
    let mut valid_chain = OptionChain::new(spec, 0.01, vec![base_expiry.clone()]);
    let p_disc = RatePoint::from_discount(0.5, (-0.04_f64 * 0.5).exp());
    assert_abs_diff_eq!(p_disc.zero_rate, 0.04, epsilon = 1e-14);
    valid_chain.rate_curve = vec![p_disc, RatePoint::new(0.5 + 1e-11, 0.041)];
    valid_chain.validate()?;

    // JSON serde omits empty rate_curve and treats omitted, null, and [] equivalently.
    let empty_chain = OptionChain::new(spec, 0.01, vec![base_expiry.clone()]);
    let serialized = serde_json::to_string(&empty_chain).unwrap();
    assert!(!serialized.contains("rate_curve"));
    let from_omitted: OptionChain = serde_json::from_str(&serialized).unwrap();
    assert!(from_omitted.rate_curve.is_empty());

    let mut as_value: serde_json::Value = serde_json::from_str(&serialized).unwrap();
    as_value
        .as_object_mut()
        .unwrap()
        .insert("rate_curve".into(), serde_json::Value::Null);
    let from_null: OptionChain = serde_json::from_value(as_value.clone()).unwrap();
    assert!(from_null.rate_curve.is_empty());

    as_value
        .as_object_mut()
        .unwrap()
        .insert("rate_curve".into(), serde_json::json!([]));
    let from_empty_arr: OptionChain = serde_json::from_value(as_value).unwrap();
    assert!(from_empty_arr.rate_curve.is_empty());

    // Non-empty rate_curve round-trips through JSON and rejects non-finite values on serialize.
    let mut non_empty = OptionChain::new(spec, 0.01, vec![base_expiry]);
    non_empty.rate_curve = vec![RatePoint::new(0.25, 0.04), RatePoint::new(1.0, 0.045)];
    let json = serde_json::to_string(&non_empty).unwrap();
    let decoded: OptionChain = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded.rate_curve, non_empty.rate_curve);
    for bad in [
        RatePoint::new(f64::NAN, 0.04),
        RatePoint::new(f64::INFINITY, 0.04),
        RatePoint::new(0.5, f64::NAN),
        RatePoint::new(0.5, f64::NEG_INFINITY),
    ] {
        assert!(serde_json::to_string(&bad).is_err());
    }

    // Unsorted rate_curve points produce identical fits to sorted points.
    let mut sorted = OptionChain::new(
        spec,
        0.01,
        vec![
            european_expiry(0.1, 100.4, 0.04, 0.20, &strikes, 0.05, 0.0),
            european_expiry(0.5, 102.0, 0.045, 0.20, &strikes, 0.05, 0.0),
            european_expiry(1.0, 105.0, 0.05, 0.20, &strikes, 0.05, 0.0),
        ],
    );
    sorted.rate_curve = vec![
        RatePoint::new(0.1, 0.04),
        RatePoint::new(0.5, 0.045),
        RatePoint::new(1.0, 0.05),
    ];
    let mut unsorted = sorted.clone();
    unsorted.rate_curve.reverse();
    let fit_sorted = unfold(&sorted)?;
    let fit_unsorted = unfold(&unsorted)?;
    assert_eq!(
        fit_sorted.surface.carry().forwards(),
        fit_unsorted.surface.carry().forwards()
    );
    assert_eq!(
        fit_sorted.surface.carry().discount_factors(),
        fit_unsorted.surface.carry().discount_factors()
    );
    Ok(())
}

#[test]
fn rate_curve_stabilizes_european_noisy_short_end() -> Result<()> {
    let strikes = [90., 95., 100., 105., 110.];

    // 1. European spot: wide spreads with continuous dividend yield (forward drift != r), so
    //    reference-free carry drifts away from the true funding rate.
    {
        let spot_rate: f64 = 0.06;
        let q_yield: f64 = 0.04;
        let mut chain = OptionChain::new(
            ContractSpec::linear_spot(European),
            0.01,
            vec![
                european_expiry(
                    0.04,
                    100. * ((spot_rate - q_yield) * 0.04).exp(),
                    spot_rate,
                    0.40,
                    &strikes,
                    0.40,
                    -0.005,
                ),
                european_expiry(
                    0.50,
                    100. * ((spot_rate - q_yield) * 0.50).exp(),
                    spot_rate,
                    0.40,
                    &strikes,
                    0.40,
                    -0.025,
                ),
            ],
        );
        let without = unfold(&chain)?;
        chain.rate_curve = vec![
            RatePoint::new(0.02, spot_rate),
            RatePoint::new(0.50, spot_rate),
        ];
        let with = unfold(&chain)?;
        check_audit(&with);
        let err_without = (without.surface.carry().zero_rates().unwrap()[0] - spot_rate).abs();
        let err_with = (with.surface.carry().zero_rates().unwrap()[0] - spot_rate).abs();
        assert!(
            err_without > 0.02,
            "expected noisy short-end error, got {err_without}"
        );
        assert!(
            err_with < 0.006 && err_with < err_without * 0.35,
            "European spot short rate did not stabilize: {err_without} -> {err_with}"
        );
        assert!(with.diagnostics.quote_fit.inside_spread_pct >= 95.0);
    }

    // 2. European upfront futures: wide noisy short-end tenor where parity midpoints drift low.
    {
        let fut_rate = 0.06;
        let mut e0 = european_expiry(0.04, 100., fut_rate, 0.40, &strikes, 0.35, -0.002);
        let mut e1 = european_expiry(0.50, 100., fut_rate, 0.40, &strikes, 0.35, 0.025);
        e0.delivery = Some("M1".into());
        e1.delivery = Some("M1".into());
        let mut chain = OptionChain::new(
            ContractSpec::linear_futures(European, Upfront),
            0.01,
            vec![e0, e1],
        );
        let without = unfold(&chain)?;
        chain.rate_curve = vec![
            RatePoint::new(0.02, fut_rate),
            RatePoint::new(0.50, fut_rate),
        ];
        let with = unfold(&chain)?;
        check_audit(&with);
        let err_without = (without.surface.carry().zero_rates().unwrap()[0] - fut_rate).abs();
        let err_with = (with.surface.carry().zero_rates().unwrap()[0] - fut_rate).abs();
        assert!(
            err_without > 0.015,
            "expected noisy short-end error, got {err_without}"
        );
        assert!(
            err_with < 0.006 && err_with < err_without * 0.4,
            "European futures short rate did not stabilize: {err_without} -> {err_with}"
        );
        assert!(with.diagnostics.quote_fit.inside_spread_pct >= 95.0);
    }

    Ok(())
}

#[test]
fn wrong_rate_curve_cannot_overpower_tight_european_books() -> Result<()> {
    let strikes: Vec<f64> = (84..=116).step_by(4).map(f64::from).collect();
    let true_rate = 0.04;

    // Cover both without-basis (1-, 2-expiry) and with-basis (4-expiry) regimes.
    for times in [
        &[0.50_f64][..],
        &[0.50, 1.00][..],
        &[0.25, 0.50, 0.75, 1.00][..],
    ] {
        let chains = vec![
            (
                "european_spot",
                OptionChain::new(
                    ContractSpec::linear_spot(European),
                    0.01,
                    times
                        .iter()
                        .map(|&t| {
                            european_expiry(
                                t,
                                100. * (true_rate * t).exp(),
                                true_rate,
                                0.20,
                                &strikes,
                                0.01,
                                0.0,
                            )
                        })
                        .collect(),
                ),
                times
                    .iter()
                    .map(|&t| 100. * (true_rate * t).exp())
                    .collect::<Vec<_>>(),
            ),
            (
                "european_futures",
                OptionChain::new(
                    ContractSpec::linear_futures(European, Upfront),
                    0.01,
                    times
                        .iter()
                        .map(|&t| {
                            let mut e =
                                european_expiry(t, 100., true_rate, 0.20, &strikes, 0.01, 0.0);
                            e.delivery = Some("A".into());
                            e
                        })
                        .collect(),
                ),
                vec![100.; times.len()],
            ),
        ];

        for (name, base, true_forwards) in chains {
            for wrong_rate in [true_rate + 0.02, true_rate - 0.02] {
                let mut chain = base.clone();
                chain.rate_curve = vec![
                    RatePoint::new(0.25, wrong_rate),
                    RatePoint::new(1.0, wrong_rate),
                ];
                let fit = unfold(&chain)?;
                check_audit(&fit);
                assert!(
                    fit.diagnostics.quote_fit.inside_spread_pct >= 95.0,
                    "{name} (n={}) @ {wrong_rate}: inside={}",
                    times.len(),
                    fit.diagnostics.quote_fit.inside_spread_pct
                );
                let rates = fit.surface.carry().zero_rates().unwrap();
                let forwards = fit.surface.carry().forwards();
                for (j, (&r, (&f, &f_true))) in rates
                    .iter()
                    .zip(forwards.iter().zip(&true_forwards))
                    .enumerate()
                {
                    assert!(
                        (r - true_rate).abs() < 0.005,
                        "{name}[{j}] (n={}) @ wrong={wrong_rate}: rate {r} displaced from {true_rate}",
                        times.len()
                    );
                    assert!(
                        (f - f_true).abs() < 0.05,
                        "{name}[{j}] (n={}) @ wrong={wrong_rate}: forward {f} displaced from {f_true}",
                        times.len()
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn rate_curve_respects_european_carry_config_bounds() -> Result<()> {
    let strikes = [90., 95., 100., 105., 110.];
    let make_chain = || {
        OptionChain::new(
            ContractSpec::linear_spot(European),
            0.01,
            vec![
                european_expiry(0.25, 100., 0.0, 0.20, &strikes, 0.20, 0.0),
                european_expiry(0.75, 100., 0.0, 0.20, &strikes, 0.20, 0.0),
            ],
        )
    };

    // Negative rate curve with allow_negative_rates = false must keep D <= 1 and monotone.
    let cfg_nonneg = FitConfig::default();
    assert!(!cfg_nonneg.carry.allow_negative_rates);
    let mut chain = make_chain();
    chain.rate_curve = vec![RatePoint::new(0.25, -0.03), RatePoint::new(1.0, -0.03)];
    let fit = unfold_with(&chain, &cfg_nonneg)?;
    check_audit(&fit);
    let d = fit.surface.carry().discount_factors().unwrap();
    assert!(d.iter().all(|&v| v <= 1.0 + 1e-12), "discounts={d:?}");
    assert!(
        d.windows(2).all(|w| w[0] >= w[1] - 1e-12),
        "discounts={d:?}"
    );

    // Rate curve above max_rate must stay within max_rate.
    let mut cfg_capped = FitConfig::default();
    cfg_capped.carry.max_rate = 0.08;
    let mut chain = make_chain();
    chain.rate_curve = vec![RatePoint::new(0.25, 0.25), RatePoint::new(1.0, 0.25)];
    let fit = unfold_with(&chain, &cfg_capped)?;
    check_audit(&fit);
    let rates = fit.surface.carry().zero_rates().unwrap();
    assert!(
        rates.iter().all(|&r| r <= cfg_capped.carry.max_rate + 1e-6),
        "rates={rates:?}"
    );

    // Paired positive counterpart: allow_negative_rates = true accepts a negative rate_curve
    // and anchors noisy wide books to negative zero rates (D > 1).
    let mut cfg_neg = FitConfig::default();
    cfg_neg.carry.allow_negative_rates = true;
    let mut chain = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![
            european_expiry(0.25, 100., -0.025, 0.30, &strikes, 0.30, 0.0),
            european_expiry(0.75, 100., -0.025, 0.30, &strikes, 0.30, 0.0),
        ],
    );
    chain.rate_curve = vec![RatePoint::new(0.25, -0.025), RatePoint::new(1.0, -0.025)];
    let fit = unfold_with(&chain, &cfg_neg)?;
    check_audit(&fit);
    let d = fit.surface.carry().discount_factors().unwrap();
    let rates = fit.surface.carry().zero_rates().unwrap();
    assert!(d.iter().all(|&v| v > 1.0), "expected D > 1, got {d:?}");
    assert!(
        rates.iter().all(|&r| (r + 0.025).abs() < 0.008),
        "expected negative rates near -2.5%, got {rates:?}"
    );
    Ok(())
}
