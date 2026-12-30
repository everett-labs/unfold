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

//! External discount rate curve validation and carry-prior integration tests.

use approx::assert_abs_diff_eq;
use tests_integration::assert_audit_passed;
use tests_integration::reference_american_futures;
use tests_integration::reference_call;
use tests_integration::spot::DT;
use tests_integration::spot::RATE;
use tests_integration::spot::spot_book;
use tests_integration::spot::spot_book_at_rate;
use unfold_core::ConfidenceLevel;
use unfold_core::ConfidenceReason;
use unfold_core::ContractSpec;
use unfold_core::DeclaredDividend;
use unfold_core::Engine;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::Fit;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::QuoteSelection;
use unfold_core::RatePoint;
use unfold_core::Result;
use unfold_core::unfold;
use unfold_core::unfold_with;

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

fn american_futures_expiry(
    delivery: &str,
    level: f64,
    rate: f64,
    steps: usize,
    half_spread: f64,
) -> ExpiryQuotes {
    const DT: f64 = 1. / 800.;
    let mut quotes = Vec::new();
    for k in (-8..=8).map(|i| level + 2. * f64::from(i)) {
        for kind in [Call, Put] {
            let mid = reference_american_futures(kind, level, k, rate, 0.20, DT, steps);
            quotes.push(if mid > half_spread + 1e-4 {
                if kind == Call {
                    Quote::call(k, mid - half_spread, mid + half_spread)
                } else {
                    Quote::put(k, mid - half_spread, mid + half_spread)
                }
            } else {
                Quote::ask_only(kind, k, (mid + half_spread).max(0.01))
            });
        }
    }
    let mut expiry = ExpiryQuotes::new(steps as f64 * DT, quotes);
    expiry.delivery = Some(delivery.into());
    expiry
}

fn widen_quotes(chain: &mut OptionChain, half_spread: f64) {
    for expiry in &mut chain.expiries {
        for q in &mut expiry.quotes {
            if let (Some(b), Some(a)) = (q.bid, q.ask) {
                let mid = b.midpoint(a);
                if mid > half_spread + 0.01 {
                    q.bid = Some(mid - half_spread);
                    q.ask = Some(mid + half_spread);
                } else {
                    q.bid = None;
                    q.ask = Some((mid + half_spread).max(0.01));
                }
            }
        }
    }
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
        assert_audit_passed(&with);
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
        assert_audit_passed(&with);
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
                assert_audit_passed(&fit);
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
    assert_audit_passed(&fit);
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
    assert_audit_passed(&fit);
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
    assert_audit_passed(&fit);
    let d = fit.surface.carry().discount_factors().unwrap();
    let rates = fit.surface.carry().zero_rates().unwrap();
    assert!(d.iter().all(|&v| v > 1.0), "expected D > 1, got {d:?}");
    assert!(
        rates.iter().all(|&r| (r + 0.025).abs() < 0.008),
        "expected negative rates near -2.5%, got {rates:?}"
    );
    Ok(())
}

#[test]
fn rate_curve_stabilizes_american_noisy_short_end() -> Result<()> {
    // 1. American upfront futures: short published tenor with wide spreads where reference-free
    //    falls back to the midpoint of [0%, 6%] (3%) instead of the true 5.5% curve.
    {
        let am_rate = 0.055;
        let mut e0 = american_futures_expiry("F1", 100., am_rate, 32, 0.35);
        let mut e1 = american_futures_expiry("F1", 100., am_rate, 240, 0.35);
        e0.public_forward = Some(100.);
        e1.public_forward = Some(100.);
        let mut chain = OptionChain::new(
            ContractSpec::linear_futures(American, Upfront),
            0.01,
            vec![e0, e1],
        );
        let without = unfold(&chain)?;
        chain.rate_curve = vec![RatePoint::new(0.04, am_rate), RatePoint::new(0.5, am_rate)];
        let with = unfold(&chain)?;
        assert_audit_passed(&with);
        let err_without = (without.surface.carry().zero_rates().unwrap()[0] - am_rate).abs();
        let err_with = (with.surface.carry().zero_rates().unwrap()[0] - am_rate).abs();
        assert!(
            err_without > 0.015,
            "expected fallback error, got {err_without}"
        );
        assert!(
            err_with < 0.006 && err_with < err_without * 0.4,
            "American futures short rate did not stabilize: {err_without} -> {err_with}"
        );
        assert!(with.diagnostics.quote_fit.inside_spread_pct >= 95.0);
    }

    // 2. American spot: wide short-end book with noisy parity skew inside spreads.
    {
        let mut chain = spot_book(&[32, 240, 480], &[], 0.035);
        for (j, expiry) in chain.expiries.iter_mut().enumerate() {
            let skew = if j == 0 { 0.008 } else { 0.018 };
            for q in &mut expiry.quotes {
                if let (Some(b), Some(a)) = (q.bid, q.ask) {
                    let mid = b.midpoint(a);
                    let sign = if q.kind == Call { 1.0 } else { -1.0 };
                    let shifted = mid + 0.5 * sign * skew * (q.strike - 100.0);
                    if shifted > 0.36 {
                        q.bid = Some(shifted - 0.35);
                        q.ask = Some(shifted + 0.35);
                    } else {
                        q.bid = None;
                        q.ask = Some((shifted + 0.35).max(0.01));
                    }
                }
            }
        }
        let without = unfold(&chain)?;
        chain.rate_curve = vec![RatePoint::new(0.04, RATE), RatePoint::new(0.6, RATE)];
        let with = unfold(&chain)?;
        assert_audit_passed(&with);
        let err_without = (without.surface.carry().zero_rates().unwrap()[0] - RATE).abs();
        let err_with = (with.surface.carry().zero_rates().unwrap()[0] - RATE).abs();
        assert!(
            err_without > 0.015,
            "expected noisy American spot error, got {err_without}"
        );
        assert!(
            err_with < 0.006 && err_with < err_without * 0.4,
            "American spot short rate did not stabilize: {err_without} -> {err_with}"
        );
        assert!(with.diagnostics.quote_fit.inside_spread_pct >= 95.0);
    }

    Ok(())
}

#[test]
fn rate_curve_anchors_sparse_unanchored_american_spot() -> Result<()> {
    // High continuous dividend yield makes forward drift near zero (r - q = 0.5%),
    // so an unanchored wide book cannot separate funding rate from yield without a curve.
    let mut chain = spot_book(&[80, 160, 240, 360, 520, 720], &[], 0.035);
    chain.spot_ref = None;
    for expiry in &mut chain.expiries {
        expiry.quotes.retain(|q| {
            let k = q.strike;
            (k - 90.).abs() < 1e-6 || (k - 100.).abs() < 1e-6 || (k - 110.).abs() < 1e-6
        });
    }
    widen_quotes(&mut chain, 0.50);

    let without = unfold(&chain)?;
    chain.rate_curve = vec![RatePoint::new(0.1, RATE), RatePoint::new(1.0, RATE)];
    let with = unfold(&chain)?;
    assert_audit_passed(&with);
    let max_err = |fit: &Fit| {
        fit.surface
            .carry()
            .zero_rates()
            .unwrap()
            .iter()
            .map(|&r| (r - RATE).abs())
            .fold(0.0_f64, f64::max)
    };
    let err_without = max_err(&without);
    let err_with = max_err(&with);
    assert!(
        err_without > 0.015,
        "expected unanchored error, got {err_without}"
    );
    assert!(
        err_with < 0.008 && err_with < err_without * 0.5,
        "unanchored American spot did not improve: {err_without} -> {err_with}"
    );
    Ok(())
}

#[test]
fn wrong_rate_curve_cannot_overpower_tight_american_books() -> Result<()> {
    let true_rate = 0.04;

    // Cover both without-basis (1-, 2-expiry) and with-basis (4-expiry) regimes.
    for steps in [&[400usize][..], &[400, 800][..], &[200, 400, 600, 800][..]] {
        let spot_forwards: Vec<f64> = steps
            .iter()
            .map(|&s| 100. * (true_rate * s as f64 * DT).exp())
            .collect();
        let chains = vec![
            (
                "american_futures",
                OptionChain::new(
                    ContractSpec::linear_futures(American, Upfront),
                    0.01,
                    steps
                        .iter()
                        .map(|&s| american_futures_expiry("A", 100., true_rate, s, 0.01))
                        .collect(),
                ),
                vec![100.; steps.len()],
            ),
            (
                "american_spot",
                {
                    let mut chain = spot_book(steps, &[], 0.0);
                    if steps.len() == 1 {
                        chain.spot_ref = Some(100.0);
                    }
                    chain
                },
                spot_forwards,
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
                assert_audit_passed(&fit);
                assert!(
                    fit.diagnostics.quote_fit.inside_spread_pct >= 95.0,
                    "{name} (n={}) @ {wrong_rate}: inside={}",
                    steps.len(),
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
                        steps.len()
                    );
                    assert!(
                        (f - f_true).abs() < 0.05,
                        "{name}[{j}] (n={}) @ wrong={wrong_rate}: forward {f} displaced from {f_true}",
                        steps.len()
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn rate_curve_respects_american_carry_config_bounds() -> Result<()> {
    let make_wide_spot = || {
        // Widen spreads so extreme external curves genuinely press against
        // CarryConfig bounds rather than being held away by tight 1-cent spreads.
        let mut chain = spot_book(&[160, 320, 480], &[], 0.04);
        widen_quotes(&mut chain, 0.45);
        chain
    };
    let make_chains = || {
        vec![
            OptionChain::new(
                ContractSpec::linear_futures(American, Upfront),
                0.01,
                vec![
                    american_futures_expiry("A", 100., 0.01, 200, 0.20),
                    american_futures_expiry("A", 100., 0.01, 400, 0.20),
                ],
            ),
            make_wide_spot(),
        ]
    };

    // Negative rate curve with allow_negative_rates = false must keep D <= 1 and monotone.
    let cfg_nonneg = FitConfig::default();
    assert!(!cfg_nonneg.carry.allow_negative_rates);
    for mut chain in make_chains() {
        chain.rate_curve = vec![RatePoint::new(0.25, -0.03), RatePoint::new(1.0, -0.03)];
        let fit = unfold_with(&chain, &cfg_nonneg)?;
        assert_audit_passed(&fit);
        let d = fit.surface.carry().discount_factors().unwrap();
        assert!(d.iter().all(|&v| v <= 1.0 + 1e-12), "discounts={d:?}");
        assert!(
            d.windows(2).all(|w| w[0] >= w[1] - 1e-12),
            "discounts={d:?}"
        );
    }

    // Rate curve above max_rate must stay within max_rate.
    let mut cfg_capped = FitConfig::default();
    cfg_capped.carry.max_rate = 0.08;
    for mut chain in make_chains() {
        chain.rate_curve = vec![RatePoint::new(0.25, 0.25), RatePoint::new(1.0, 0.25)];
        let fit = unfold_with(&chain, &cfg_capped)?;
        assert_audit_passed(&fit);
        let rates = fit.surface.carry().zero_rates().unwrap();
        assert!(
            rates.iter().all(|&r| r <= cfg_capped.carry.max_rate + 1e-6),
            "rates={rates:?}"
        );
    }

    // Paired positive counterpart: allow_negative_rates = true accepts a negative rate_curve
    // on both wide American futures and the exact same wide American spot chain (confirming
    // the allow_negative_rates = false clamp above was genuinely binding).
    let mut cfg_neg = FitConfig::default();
    cfg_neg.carry.allow_negative_rates = true;
    {
        let mut fut = OptionChain::new(
            ContractSpec::linear_futures(American, Upfront),
            0.01,
            vec![
                american_futures_expiry("A", 100., -0.025, 200, 0.30),
                american_futures_expiry("A", 100., -0.025, 400, 0.30),
            ],
        );
        fut.rate_curve = vec![RatePoint::new(0.25, -0.025), RatePoint::new(1.0, -0.025)];
        let fit = unfold_with(&fut, &cfg_neg)?;
        assert_audit_passed(&fit);
        let d = fit.surface.carry().discount_factors().unwrap();
        let rates = fit.surface.carry().zero_rates().unwrap();
        assert!(d.iter().all(|&v| v > 1.0), "expected D > 1, got {d:?}");
        assert!(
            rates.iter().all(|&r| (r + 0.025).abs() < 0.008),
            "expected negative futures rates near -2.5%, got {rates:?}"
        );
    }
    {
        let mut spot_neg = make_wide_spot();
        spot_neg.rate_curve = vec![RatePoint::new(0.25, -0.03), RatePoint::new(1.0, -0.03)];
        let fit = unfold_with(&spot_neg, &cfg_neg)?;
        assert_audit_passed(&fit);
        let d = fit.surface.carry().discount_factors().unwrap();
        let rates = fit.surface.carry().zero_rates().unwrap();
        assert!(d.iter().all(|&v| v > 1.0), "expected spot D > 1, got {d:?}");
        assert!(
            rates.iter().all(|&r| r < -0.005),
            "expected negative American spot rates < -0.5%, got {rates:?}"
        );
    }
    Ok(())
}

#[test]
fn american_spot_with_discrete_dividends_preserves_cash_schedule() -> Result<()> {
    // Two discrete cash dividends at window midpoints inside a 4-expiry American spot chain.
    let payments = [(160, 2.0), (500, 2.5)];
    let base = spot_book(&[80, 240, 400, 600], &payments, 0.0);
    let expected_total_pv: f64 = payments
        .iter()
        .map(|&(step, amt)| amt * (-RATE * step as f64 * DT).exp())
        .sum();
    // Check both sides wherever quoted, including the ask-only wing.
    let check_spreads = |chain: &OptionChain, fit: &Fit| -> Result<()> {
        assert!(
            fit.diagnostics.quote_fit.inside_spread_pct >= 93.,
            "{:?}",
            fit.diagnostics.quote_fit
        );
        for (index, expiry) in chain.expiries.iter().enumerate() {
            let pricer = fit.surface.expiry(index).unwrap().pricer();
            for quote in &expiry.quotes {
                let price = pricer.price(quote.kind, quote.strike)?;
                let half_tick = 0.5 * quote.tick.unwrap_or(chain.tick);
                assert!(
                    quote.bid.is_none_or(|bid| price >= bid - half_tick)
                        && quote.ask.is_none_or(|ask| price <= ask + half_tick),
                    "curve={:?}[{index}]: price={price} outside half-tick tolerance for {quote:?}",
                    chain.rate_curve
                );
            }
        }
        Ok(())
    };
    let baseline = unfold(&base)?;
    assert_audit_passed(&baseline);
    check_spreads(&base, &baseline)?;

    for curve_rate in [RATE, RATE + 0.02, RATE - 0.02] {
        let mut chain = base.clone();
        chain.rate_curve = vec![
            RatePoint::new(0.1, curve_rate),
            RatePoint::new(0.75, curve_rate),
        ];
        let fit = unfold(&chain)?;
        assert_audit_passed(&fit);
        check_spreads(&chain, &fit)?;
        let divs = fit.surface.carry().dividends().unwrap();
        assert_eq!(
            divs.len(),
            2,
            "curve={curve_rate}: expected 2 dividends, got {divs:?}"
        );
        let total_pv: f64 = divs.iter().map(|d| d.present_value).sum();
        assert!(
            (total_pv - expected_total_pv).abs() < 0.15,
            "curve={curve_rate}: total_pv={total_pv} vs expected {expected_total_pv}"
        );
        for (j, (&r, &r_base)) in fit
            .surface
            .carry()
            .zero_rates()
            .unwrap()
            .iter()
            .zip(baseline.surface.carry().zero_rates().unwrap())
            .enumerate()
        {
            assert!(
                (r - r_base).abs() < 0.005,
                "curve={curve_rate}[{j}]: rate={r} displaced from baseline {r_base}"
            );
        }
    }
    Ok(())
}

#[test]
fn multi_delivery_american_futures_stabilizes_and_resists_wrong_curve() -> Result<()> {
    let true_rate = 0.05;

    // 1. Accurate rate_curve stabilizes a noisy/wide front delivery alongside later deliveries.
    {
        let mut e0 = american_futures_expiry("A", 100., true_rate, 32, 0.35);
        e0.public_forward = Some(100.0);
        let mut e1 = american_futures_expiry("B", 105., true_rate, 200, 0.35);
        e1.public_forward = Some(105.0);
        let mut e2 = american_futures_expiry("C", 110., true_rate, 400, 0.35);
        e2.public_forward = Some(110.0);
        let mut chain = OptionChain::new(
            ContractSpec::linear_futures(American, Upfront),
            0.01,
            vec![e0, e1, e2],
        );
        let without = unfold(&chain)?;
        chain.rate_curve = vec![
            RatePoint::new(0.04, true_rate),
            RatePoint::new(0.50, true_rate),
        ];
        let with = unfold(&chain)?;
        assert_audit_passed(&with);
        let err_without = (without.surface.carry().zero_rates().unwrap()[0] - true_rate).abs();
        let err_with = (with.surface.carry().zero_rates().unwrap()[0] - true_rate).abs();
        assert!(
            err_without > 0.012,
            "expected fallback error, got {err_without}"
        );
        assert!(
            err_with < 0.006 && err_with < err_without * 0.5,
            "multi-delivery front rate did not stabilize: {err_without} -> {err_with}"
        );
    }

    // 2. Four tight deliveries resist a uniform ±200bp shifted curve via chain-wide shared basis.
    {
        let base = OptionChain::new(
            ContractSpec::linear_futures(American, Upfront),
            0.01,
            vec![
                american_futures_expiry("A", 100., true_rate, 200, 0.01),
                american_futures_expiry("B", 105., true_rate, 400, 0.01),
                american_futures_expiry("C", 110., true_rate, 600, 0.01),
                american_futures_expiry("D", 115., true_rate, 800, 0.01),
            ],
        );
        for wrong_rate in [true_rate + 0.02, true_rate - 0.02] {
            let mut chain = base.clone();
            chain.rate_curve = vec![
                RatePoint::new(0.25, wrong_rate),
                RatePoint::new(1.0, wrong_rate),
            ];
            let fit = unfold(&chain)?;
            assert_audit_passed(&fit);
            assert!(
                fit.diagnostics.quote_fit.inside_spread_pct >= 95.0,
                "multi-delivery @ {wrong_rate}: inside={}",
                fit.diagnostics.quote_fit.inside_spread_pct
            );
            for (j, &r) in fit.surface.carry().zero_rates().unwrap().iter().enumerate() {
                assert!(
                    (r - true_rate).abs() < 0.005,
                    "delivery[{j}] @ {wrong_rate}: rate={r} displaced from {true_rate}"
                );
            }
        }
    }

    // 3. Three tight deliveries + one wide noisy front delivery: Pass 1 measures the unbiased
    //    American rate offset and Pass 2 anchors the noisy front delivery to the shifted curve
    //    (zero false shift on an exact 5% curve, and follows ~5% instead of collapsing to 3% or 7%
    //    on ±200bp wrong curves).
    {
        let mut front = american_futures_expiry("A", 100., true_rate, 48, 0.35);
        front.public_forward = Some(100.0);
        let base = OptionChain::new(
            ContractSpec::linear_futures(American, Upfront),
            0.01,
            vec![
                front,
                american_futures_expiry("B", 105., true_rate, 400, 0.01),
                american_futures_expiry("C", 110., true_rate, 600, 0.01),
                american_futures_expiry("D", 115., true_rate, 800, 0.01),
            ],
        );
        for curve_rate in [true_rate, true_rate + 0.02, true_rate - 0.02] {
            let mut chain = base.clone();
            chain.rate_curve = vec![
                RatePoint::new(0.06, curve_rate),
                RatePoint::new(1.0, curve_rate),
            ];
            let fit = unfold(&chain)?;
            assert_audit_passed(&fit);
            assert!(
                fit.diagnostics.quote_fit.inside_spread_pct >= 95.0,
                "mixed multi-delivery @ {curve_rate}: inside={}",
                fit.diagnostics.quote_fit.inside_spread_pct
            );
            let rates = fit.surface.carry().zero_rates().unwrap();
            assert!(
                (rates[0] - true_rate).abs() < 0.008,
                "noisy front delivery @ curve={curve_rate}: rate={} drifted from {true_rate}",
                rates[0]
            );
            for (j, &r) in rates.iter().enumerate().skip(1) {
                assert!(
                    (r - true_rate).abs() < 0.005,
                    "tight delivery[{j}] @ curve={curve_rate}: rate={r} displaced from {true_rate}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn liquid_seven_dte_american_spot_keeps_rate_curve_stabilization() -> Result<()> {
    // Build a dense 35-strike tight 7DTE expiry alongside two longer expiries.
    let mut chain = spot_book(&[15, 240, 480], &[], 0.0);
    let t_7d = 15.0 * DT;
    let steps = 400usize;
    let dt = t_7d / steps as f64;
    let up = (0.20 * dt.sqrt()).exp();
    let discount = (-RATE * dt).exp();
    let p = ((RATE * dt).exp() - up.recip()) / (up - up.recip());
    let mut reference_prices = Vec::with_capacity(70);
    for k in (83..=117).map(f64::from) {
        for (kind, sign) in [(Call, 1.0), (Put, -1.0)] {
            let mut values = vec![0.0; steps + 2];
            for i in (0..=steps).rev() {
                let mut node = 100.0 * up.powi(-(i as i32));
                for j in 0..=i {
                    let hold = discount * ((1.0 - p) * values[j] + p * values[j + 1]);
                    values[j] = hold.max(sign * (node - k));
                    node *= up * up;
                }
            }
            reference_prices.push((kind, sign, k, values[0]));
        }
    }

    // Reverse the parity tilt at fixed spread and fair value. A liquid short expiry
    // should still benefit from the curve in either direction.
    for slope in [-0.0012, 0.0012] {
        let mut dense_quotes = Vec::with_capacity(reference_prices.len());
        for &(kind, sign, k, fair) in &reference_prices {
            let half = 0.02;
            let shift = 0.5 * sign * slope * (k - 100.0);
            assert!(shift.abs() < half);
            let mid = fair + shift;
            dense_quotes.push(if mid > half + 1e-4 {
                if kind == Call {
                    Quote::call(k, mid - half, mid + half)
                } else {
                    Quote::put(k, mid - half, mid + half)
                }
            } else {
                Quote::ask_only(kind, k, (mid + half).max(0.01))
            });
        }
        chain.expiries[0] = ExpiryQuotes::new(t_7d, dense_quotes);
        chain.rate_curve.clear();
        let without = unfold(&chain)?;
        assert_audit_passed(&without);
        chain.rate_curve = vec![RatePoint::new(t_7d, RATE), RatePoint::new(0.6, RATE)];
        let with = unfold(&chain)?;
        assert_audit_passed(&with);

        let r_without = without.surface.carry().zero_rates().unwrap()[0];
        let r_with = with.surface.carry().zero_rates().unwrap()[0];
        let err_without = (r_without - RATE).abs();
        let err_with = (r_with - RATE).abs();
        assert!(
            err_with < 0.012 && err_with < err_without * 0.6,
            "dense tight 7DTE American spot (slope={slope}) did not stabilize: {err_without} -> {err_with} (r={r_with})"
        );
        assert!(
            with.diagnostics.quote_fit.inside_spread_pct >= 95.0,
            "inside={}",
            with.diagnostics.quote_fit.inside_spread_pct
        );
    }
    Ok(())
}

#[test]
fn anchored_refit_with_american_rate_curve_tracks_anchor_and_curve() -> Result<()> {
    let mut clean = spot_book(&[32, 240, 480], &[], 0.035);
    widen_quotes(&mut clean, 0.02);
    clean.rate_curve = vec![RatePoint::new(0.04, RATE), RatePoint::new(0.6, RATE)];
    let mut cfg = FitConfig::default();
    cfg.spline.anchor_weight = 1e4;
    let engine = Engine::new(cfg)?;
    let anchor = engine.fit(&clean)?;

    // A constant parity shift moves prepaid. Doubling the mild strike
    // tilt also perturbs the discount identified by the parity slope.
    for (slope, parity_shift) in [(-0.015, 0.0), (0.0, -0.10), (0.0, 0.10), (-0.03, 0.0)] {
        let mut perturbed = clean.clone();
        for q in &mut perturbed.expiries[0].quotes {
            if let (Some(b), Some(a)) = (q.bid, q.ask) {
                let mid = b.midpoint(a);
                let sign = if q.kind == Call { 1.0 } else { -1.0 };
                let parity = parity_shift + slope * (q.strike - 100.0);
                let bump = 0.08 + 0.5 * sign * parity;
                assert!(bump.abs() < 0.35);
                let bumped = mid + bump;
                if bumped > 0.36 {
                    q.bid = Some(bumped - 0.35);
                    q.ask = Some(bumped + 0.35);
                } else {
                    q.bid = None;
                    q.ask = Some((bumped + 0.35).max(0.01));
                }
            } else if let Some(a) = q.ask {
                q.ask = Some(a + 0.35);
            }
        }
        let mut perturbed_without_curve = perturbed.clone();
        perturbed_without_curve.rate_curve.clear();

        let unanchored = unfold(&perturbed)?;
        let anchored_without_curve =
            engine.fit_anchored(&perturbed_without_curve, &anchor.surface)?;
        let anchored = engine.fit_anchored(&perturbed, &anchor.surface)?;
        assert_audit_passed(&anchored_without_curve);
        assert_audit_passed(&anchored);
        assert!(
            anchored.diagnostics.quote_fit.inside_spread_pct >= 95.0,
            "inside={}",
            anchored.diagnostics.quote_fit.inside_spread_pct
        );

        // Anchor pulls the perturbed short-end smile back toward the clean anchor surface.
        let anchor_atm = anchor.surface.expiry(0).unwrap().atm_iv().unwrap();
        let unanchored_atm = unanchored.surface.expiry(0).unwrap().atm_iv().unwrap();
        let anchored_atm = anchored.surface.expiry(0).unwrap().atm_iv().unwrap();
        assert!(
            (anchored_atm - anchor_atm).abs() < (unanchored_atm - anchor_atm).abs() - 1e-3,
            "anchored refit did not track anchor smile: anchor={anchor_atm}, unanchored={unanchored_atm}, anchored={anchored_atm}"
        );
        let err_without =
            (anchored_without_curve.surface.carry().zero_rates().unwrap()[0] - RATE).abs();
        let err_with = (anchored.surface.carry().zero_rates().unwrap()[0] - RATE).abs();
        assert!(
            err_with < 0.006,
            "parity shift={parity_shift}: rate error={err_with}"
        );
        if slope == -0.015 {
            // Allow at most five basis points of deterioration on the benign book.
            assert!(
                err_with <= err_without + 0.0005,
                "anchored rate deteriorated with rate_curve: {err_without} -> {err_with}"
            );
        } else {
            if slope != 0. {
                assert!(err_without > 0.01, "inactive parity tilt: {err_without}");
            }
            assert!(
                err_with < err_without * 0.5,
                "anchored rate did not stabilize at parity shift {parity_shift}: {err_without} -> {err_with}"
            );
        }
    }
    Ok(())
}

fn assert_same_discount_and_prices(a: &Fit, b: &Fit, j: usize, strikes: &[f64]) -> Result<()> {
    assert_abs_diff_eq!(
        a.surface.carry().discount_factors().unwrap()[j],
        b.surface.carry().discount_factors().unwrap()[j],
        epsilon = 1e-12
    );
    let a = a.surface.expiry(j).unwrap();
    let b = b.surface.expiry(j).unwrap();
    for &k in strikes {
        assert_abs_diff_eq!(a.price(Call, k)?, b.price(Call, k)?, epsilon = 1e-9);
    }
    Ok(())
}

#[test]
fn single_and_multi_delivery_unpaired_american_futures_pin_external_curve() -> Result<()> {
    let spec = ContractSpec::linear_futures(American, Upfront);
    let unpaired_otm_calls = |delivery: &str, level: f64, rate: f64, years: f64| {
        let steps = (years * 200.0).round() as usize;
        let dt = years / steps as f64;
        let quotes = [0.0, 4.0, 8.0, 12.0, 16.0]
            .into_iter()
            .map(|offset| {
                let k = level + offset;
                let mid = reference_american_futures(Call, level, k, rate, 0.20, dt, steps);
                Quote::call(k, (mid - 0.05).max(0.01), mid + 0.05)
            })
            .collect();
        let mut expiry = ExpiryQuotes::new(years, quotes);
        expiry.delivery = Some(delivery.into());
        expiry.public_forward = Some(level);
        expiry
    };

    // Steep 2% -> 5% external curve on a single delivery with two unpaired expiries:
    // without Pass-2 curve pinning, initial carry-QP curvature pulls 1Y/2Y ~48bp off.
    let delivery_a = vec![
        unpaired_otm_calls("A", 100.0, 0.02, 1.0),
        unpaired_otm_calls("A", 100.0, 0.05, 2.0),
    ];
    let curve = vec![RatePoint::new(1.0, 0.02), RatePoint::new(2.0, 0.05)];

    let mut single_chain = OptionChain::new(spec, 0.01, delivery_a.clone());
    single_chain.rate_curve = curve.clone();
    let single = unfold(&single_chain)?;
    assert_audit_passed(&single);

    let single_rates = single.surface.carry().zero_rates().unwrap();
    assert_abs_diff_eq!(single_rates[0], 0.02, epsilon = 1e-9);
    assert_abs_diff_eq!(single_rates[1], 0.05, epsilon = 1e-9);

    // Appending an independent unpaired 3Y delivery B must leave delivery A identical.
    let mut multi_expiries = delivery_a.clone();
    multi_expiries.push(unpaired_otm_calls("B", 105.0, 0.05, 3.0));
    let mut multi_chain = OptionChain::new(spec, 0.01, multi_expiries);
    multi_chain.rate_curve = curve;
    let multi = unfold(&multi_chain)?;
    assert_audit_passed(&multi);

    let strikes = [100., 104., 108., 112., 116.];
    for j in 0..2 {
        assert_abs_diff_eq!(
            single.surface.expiry(j).unwrap().forward(),
            multi.surface.expiry(j).unwrap().forward(),
            epsilon = 1e-12
        );
        assert_same_discount_and_prices(&single, &multi, j, &strikes)?;
    }

    // Tight front parity identifies A as a whole. Its unpaired back expiry
    // keeps the initial carry estimate in both the single- and multi-delivery fits.
    let tight = american_futures_expiry("A", 100., 0.04, 800, 0.01);
    single_chain.expiries[0] = tight.clone();
    multi_chain.expiries[0] = tight;
    let mixed = unfold(&single_chain)?;
    let extended = unfold(&multi_chain)?;
    assert_audit_passed(&mixed);
    assert_audit_passed(&extended);
    let back = mixed.surface.carry().zero_rates().unwrap()[1];
    let extended_back = extended.surface.carry().zero_rates().unwrap()[1];
    assert!(
        (back - 0.05).abs() > 1e-4,
        "back rate pinned to curve: {back}"
    );
    assert_abs_diff_eq!(back, extended_back, epsilon = 1e-9);
    assert_same_discount_and_prices(&mixed, &extended, 1, &strikes)?;

    // Inverted external curve on a single delivery still enforces discount monotonicity.
    let mut inverted_chain = OptionChain::new(spec, 0.01, delivery_a.clone());
    inverted_chain.rate_curve = vec![RatePoint::new(1.0, 0.05), RatePoint::new(2.0, 0.02)];
    let inverted = unfold(&inverted_chain)?;
    assert_audit_passed(&inverted);
    let inv_d = inverted.surface.carry().discount_factors().unwrap();
    assert_abs_diff_eq!(inv_d[0], (-0.05_f64).exp(), epsilon = 1e-9);
    assert_abs_diff_eq!(inv_d[1], inv_d[0], epsilon = 1e-9);

    // Negative and extreme external curves on a single delivery clamp to legal bounds.
    for (curve_rate, expected_rate) in [(-0.03, 0.0), (0.50, 0.06)] {
        let mut clamped_chain = OptionChain::new(spec, 0.01, delivery_a.clone());
        clamped_chain.rate_curve = vec![
            RatePoint::new(1.0, curve_rate),
            RatePoint::new(2.0, curve_rate),
        ];
        let clamped = unfold(&clamped_chain)?;
        assert_audit_passed(&clamped);
        let rates = clamped.surface.carry().zero_rates().unwrap();
        assert_abs_diff_eq!(rates[0], expected_rate, epsilon = 1e-9);
        assert_abs_diff_eq!(rates[1], expected_rate, epsilon = 1e-9);
    }

    // Negative external curve with explicit opt-in pins to negative zero rates cleanly.
    let mut neg_cfg = FitConfig::default();
    neg_cfg.carry.allow_negative_rates = true;
    let mut neg_chain = OptionChain::new(
        spec,
        0.01,
        vec![
            unpaired_otm_calls("A", 100.0, -0.02, 1.0),
            unpaired_otm_calls("A", 100.0, -0.03, 2.0),
        ],
    );
    neg_chain.rate_curve = vec![RatePoint::new(1.0, -0.02), RatePoint::new(2.0, -0.03)];
    let neg = unfold_with(&neg_chain, &neg_cfg)?;
    assert_audit_passed(&neg);
    let neg_r = neg.surface.carry().zero_rates().unwrap();
    assert_abs_diff_eq!(neg_r[0], -0.02, epsilon = 1e-9);
    assert_abs_diff_eq!(neg_r[1], -0.03, epsilon = 1e-9);

    Ok(())
}

#[test]
fn excluded_and_unreliable_futures_ticks_leave_funding_unchanged() -> Result<()> {
    let t = 0.1;
    let forward = 100.;
    let quote = |kind, k, half: f64| {
        let mid = reference_american_futures(kind, forward, k, 0.02, 0.25, t / 200., 200);
        let mut q = Quote::ask_only(kind, k, mid + half);
        q.bid = Some((mid - half).max(0.05));
        q
    };
    let mut expiry = ExpiryQuotes::new(
        t,
        vec![
            quote(Put, 92., 0.25),
            quote(Put, 96., 0.25),
            quote(Call, 100., 0.25),
            quote(Call, 108., 0.05),
            quote(Put, 108., 0.05),
            quote(Call, 112., 0.25),
        ],
    );
    expiry.public_forward = Some(forward);
    let mut chain = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        0.25,
        vec![expiry],
    );
    chain.rate_curve = vec![RatePoint::new(t, 0.055)];
    let mut with_itm = chain.clone();
    let mut itm = quote(Call, 80., 0.25);
    itm.tick = Some(0.01);
    with_itm.expiries[0].quotes.push(itm);
    let mut fine = chain.clone();
    fine.expiries[0].quotes[0].tick = Some(0.01);

    for quote_selection in [
        QuoteSelection::OtmOnly,
        QuoteSelection::ContractDefault,
        QuoteSelection::All,
    ] {
        let cfg = FitConfig {
            quote_selection,
            ..Default::default()
        };
        let baseline = unfold_with(&chain, &cfg)?;
        let rejected = unfold_with(&with_itm, &cfg)?;
        let selected = unfold_with(&fine, &cfg)?;
        for fit in [&baseline, &rejected, &selected] {
            assert_audit_passed(fit);
        }
        let rate = |fit: &Fit| fit.surface.carry().zero_rates().unwrap()[0];
        if quote_selection == QuoteSelection::OtmOnly {
            assert_abs_diff_eq!(rate(&rejected), rate(&baseline), epsilon = 1e-10);
            assert_same_discount_and_prices(
                &baseline,
                &rejected,
                0,
                &[92., 96., 100., 108., 112.],
            )?;
        } else {
            // Under ContractDefault/All, the zero-reliability ITM quote stays in the
            // listed convergence check (Step::verify), which can add one polish iteration
            // (~1e-6 drift) while keeping the funding prior invariant (vs >50bp shift).
            assert_abs_diff_eq!(rate(&rejected), rate(&baseline), epsilon = 1e-4);
            let a = baseline.surface.expiry(0).unwrap();
            let b = rejected.surface.expiry(0).unwrap();
            for &k in &[92., 96., 100., 108., 112.] {
                assert_abs_diff_eq!(a.price(Call, k)?, b.price(Call, k)?, epsilon = 1e-4);
            }
        }
        // A reliable fine tick reduces the deadband from 250bp to 25bp.
        assert!(
            rate(&selected) > rate(&baseline) + 0.005,
            "{quote_selection:?}: coarse={}, fine={}",
            rate(&baseline),
            rate(&selected)
        );
    }
    Ok(())
}

#[test]
fn unanchored_single_expiry_recovers_declared_dividend_from_exercise() -> Result<()> {
    let ex = 2. * DT;
    for rate in [0., RATE] {
        let mut chain = spot_book_at_rate(&[40], &[(2, 1.5)], 0., rate);
        assert!(chain.spot_ref.is_none());
        for declaration in [
            DeclaredDividend::cash(ex, 1.5),
            DeclaredDividend::date_only(ex),
        ] {
            chain.declared_dividends = vec![declaration];
            for allow_negative in [false, true] {
                let mut cfg = FitConfig::default();
                cfg.carry.allow_negative_rates = allow_negative;
                let fit = unfold_with(&chain, &cfg)?;
                assert_audit_passed(&fit);
                let carry = fit.surface.carry();
                let events = carry.dividends().unwrap();
                assert_eq!(events.len(), 1, "{rate} {allow_negative} {declaration:?}");
                assert_eq!(events[0].estimated_time, ex);
                assert_abs_diff_eq!(events[0].estimated_cash, 1.5, epsilon = chain.tick);
                assert_abs_diff_eq!(carry.spot().unwrap(), 100., epsilon = chain.tick);
                let score = &fit.diagnostics.quote_fit;
                assert!(score.max_outside_ticks < 1., "{score:?}");
            }
        }
    }
    Ok(())
}

#[test]
fn unanchored_single_expiry_rejects_cash_without_exercise_evidence() -> Result<()> {
    for rate in [0., RATE] {
        for yield_rate in [0., 0.025] {
            for allow_negative in [false, true] {
                let mut cfg = FitConfig::default();
                cfg.carry.allow_negative_rates = allow_negative;
                let mut chain = spot_book_at_rate(&[40], &[], yield_rate, rate);
                let baseline = unfold_with(&chain, &cfg)?;
                assert_audit_passed(&baseline);
                assert!(baseline.surface.carry().dividends().unwrap().is_empty());
                for cash in [1.5, 15.] {
                    chain.declared_dividends = vec![DeclaredDividend::cash(2. * DT, cash)];
                    let fit = unfold_with(&chain, &cfg)?;
                    assert_audit_passed(&fit);
                    assert!(fit.surface.carry().dividends().unwrap().is_empty());
                    assert_same_discount_and_prices(&baseline, &fit, 0, &[84., 100., 116.])?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn unanchored_single_expiry_rejects_wide_spread_time_value() -> Result<()> {
    let strikes = (0..=16).map(|i| 92.5 + f64::from(i)).collect::<Vec<_>>();
    // With no carry, American and European prices coincide.
    let expiry = european_expiry(0.05, 100., 0., 0.30, &strikes, 0.25, 0.);
    let chain = OptionChain::new(ContractSpec::linear_spot(American), 0.01, vec![expiry]);
    assert_no_front_dividend(chain, &FitConfig::default())
}

#[test]
fn unanchored_single_expiry_rejects_continuous_yield_at_negative_rates() -> Result<()> {
    let chain = spot_book_at_rate(&[40], &[], 0.03, -0.01);
    let mut cfg = FitConfig::default();
    cfg.carry.allow_negative_rates = true;
    cfg.carry.max_rate = 0.03;
    assert_no_front_dividend(chain, &cfg)
}

fn assert_no_front_dividend(mut chain: OptionChain, cfg: &FitConfig) -> Result<()> {
    assert!(chain.spot_ref.is_none());
    let baseline = unfold_with(&chain, cfg)?;
    assert_audit_passed(&baseline);
    assert!(baseline.surface.carry().dividends().unwrap().is_empty());
    let ex = 2. * DT;
    for declaration in [
        DeclaredDividend::date_only(ex),
        DeclaredDividend::cash(ex, 0.30),
        DeclaredDividend::cash(ex, 1.5),
    ] {
        chain.declared_dividends = vec![declaration];
        let fit = unfold_with(&chain, cfg)?;
        assert_audit_passed(&fit);
        let events = fit.surface.carry().dividends().unwrap();
        assert!(events.is_empty(), "{declaration:?}: {events:?}");
        assert_eq!(fit.diagnostics.quote_fit.max_outside_ticks, 0.);
        assert_same_discount_and_prices(&baseline, &fit, 0, &[94., 100., 106.])?;
    }
    Ok(())
}

#[test]
fn otm_only_excluded_tick_preserves_declared_spot_dividend_decision() -> Result<()> {
    let mut chain = spot_book(&[40], &[(10, 0.9)], 0.);
    // Remove deep call exercise evidence so only the declaration can open the cash window.
    chain.expiries[0]
        .quotes
        .retain(|q| q.strike >= 98. || q.kind == Put);
    chain.spot_ref = Some(100.);
    chain.tick = 0.25;
    chain.declared_dividends = vec![DeclaredDividend::cash(10. * DT, 0.9)];
    let cfg = FitConfig {
        quote_selection: QuoteSelection::OtmOnly,
        ..Default::default()
    };
    let baseline = unfold_with(&chain, &cfg)?;

    let mut with_itm = chain.clone();
    let mut itm = Quote::call(80., 19.75, 20.25);
    itm.tick = Some(0.01);
    with_itm.expiries[0].quotes.push(itm);
    let excluded = unfold_with(&with_itm, &cfg)?;

    // Four coarse ticks exceed the payment. A fine tick on an admitted put resolves it.
    chain.expiries[0]
        .quotes
        .iter_mut()
        .find(|q| q.kind == Put && q.strike == 96.)
        .unwrap()
        .tick = Some(0.01);
    let selected = unfold_with(&chain, &cfg)?;
    for fit in [&baseline, &excluded, &selected] {
        assert_audit_passed(fit);
    }
    assert_eq!(baseline.surface.carry().dividends().unwrap().len(), 0);
    assert_eq!(excluded.surface.carry().dividends().unwrap().len(), 0);
    assert_same_discount_and_prices(&baseline, &excluded, 0, &[96., 100., 104.])?;
    let base = &baseline.diagnostics.confidence;
    let with_itm = &excluded.diagnostics.confidence;
    assert_eq!(base.level, ConfidenceLevel::Informational);
    assert!(
        base.reasons
            .contains(&ConfidenceReason::DividendDisagreement)
    );
    assert_eq!(with_itm.level, base.level);
    assert_eq!(with_itm.reasons, base.reasons);
    // The public gap still uses the minimum tick across the entire chain.
    assert_abs_diff_eq!(
        with_itm.max_dividend_gap_ticks.unwrap() * 0.01,
        base.max_dividend_gap_ticks.unwrap() * chain.tick,
        epsilon = 1e-10
    );
    let dividends = selected.surface.carry().dividends().unwrap();
    assert_eq!(dividends.len(), 1);
    assert_abs_diff_eq!(dividends[0].estimated_cash, 0.9, epsilon = 0.02);
    Ok(())
}

#[test]
fn unpaired_deep_itm_tick_cannot_escalate_dividend_disagreement() -> Result<()> {
    let mut chain = spot_book(&[40], &[], 0.);
    chain.spot_ref = Some(100.);
    chain.tick = 0.25;
    chain.declared_dividends = vec![DeclaredDividend::cash(10. * DT, 0.9)];
    let mut with_itm = chain.clone();
    let mut itm = Quote::call(80., 19.75, 20.25);
    itm.tick = Some(0.01);
    with_itm.expiries[0].quotes.push(itm);

    for quote_selection in [QuoteSelection::ContractDefault, QuoteSelection::All] {
        let cfg = FitConfig {
            quote_selection,
            ..Default::default()
        };
        for book in [&chain, &with_itm] {
            let fit = unfold_with(book, &cfg)?;
            assert_audit_passed(&fit);
            let conf = &fit.diagnostics.confidence;
            assert_eq!(conf.dividend_disagreement, [0]);
            assert_eq!(
                conf.level,
                ConfidenceLevel::Informational,
                "{quote_selection:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn otm_only_excluded_spreads_cannot_mask_dividend_disagreement() -> Result<()> {
    let mut chain = spot_book(&[40], &[], 0.);
    chain.spot_ref = Some(100.);
    chain.declared_dividends = vec![DeclaredDividend::cash(10. * DT, 0.9)];
    let cfg = FitConfig {
        quote_selection: QuoteSelection::OtmOnly,
        ..Default::default()
    };
    let mut with_itm = chain.clone();
    // Shallow unpaired ITM calls outnumber the live spreads near the forward.
    with_itm.expiries[0]
        .quotes
        .extend((1..=32).map(|i| Quote::call(98. + f64::from(i) * 0.01, 2.5, 3.5)));
    for book in [&chain, &with_itm] {
        let fit = unfold_with(book, &cfg)?;
        assert_audit_passed(&fit);
        let conf = &fit.diagnostics.confidence;
        assert_eq!(conf.dividend_disagreement, [0]);
        assert_eq!(conf.level, ConfidenceLevel::Investigate);
    }
    Ok(())
}

#[test]
fn otm_only_selected_tick_escalates_unsupported_dividend() -> Result<()> {
    // With no actual payment, the declaration stays wrong even at finer resolution.
    let mut chain = spot_book(&[40], &[], 0.);
    chain.expiries[0]
        .quotes
        .retain(|q| q.kind != Call || q.strike != 96.);
    chain.spot_ref = Some(100.);
    chain.tick = 0.25;
    chain.declared_dividends = vec![DeclaredDividend::cash(10. * DT, 0.9)];
    let cfg = FitConfig {
        quote_selection: QuoteSelection::OtmOnly,
        ..Default::default()
    };
    let coarse = unfold_with(&chain, &cfg)?;
    assert_audit_passed(&coarse);
    let base = &coarse.diagnostics.confidence;
    assert_eq!(base.dividend_disagreement, [0]);
    assert_eq!(base.level, ConfidenceLevel::Informational);
    // The unpaired OTM put and the ITM call in a live pair both count.
    for (kind, strike) in [(Put, 96.), (Call, 98.)] {
        let mut selected = chain.clone();
        selected.expiries[0]
            .quotes
            .iter_mut()
            .find(|q| q.kind == kind && q.strike == strike)
            .unwrap()
            .tick = Some(0.01);
        let fine = unfold_with(&selected, &cfg)?;
        assert_audit_passed(&fine);
        let conf = &fine.diagnostics.confidence;
        assert_eq!(conf.dividend_disagreement, [0]);
        assert_eq!(conf.reasons, base.reasons);
        assert_eq!(
            conf.level,
            ConfidenceLevel::Investigate,
            "{kind:?} {strike}"
        );
    }
    Ok(())
}
