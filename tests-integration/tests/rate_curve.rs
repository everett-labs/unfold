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
use serde_json::json;
use tests_integration::american_upfront_expiry;
use tests_integration::assert_audit_passed;
use tests_integration::audited_fit;
use tests_integration::european_expiry;
use tests_integration::fit_selected;
use tests_integration::quote_mid;
use tests_integration::reference_american_futures;
use tests_integration::reference_american_spot;
use tests_integration::spot::DT;
use tests_integration::spot::RATE;
use tests_integration::spot::spot_book;
use tests_integration::spot::spot_book_at_rate;
use unfold_core::ConfidenceLevel::Informational;
use unfold_core::ConfidenceLevel::Investigate;
use unfold_core::ConfidenceReason::DividendDisagreement;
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
use unfold_core::OptionKind;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::QuoteSelection;
use unfold_core::QuoteSelection::OtmOnly;
use unfold_core::RatePoint;
use unfold_core::Result;
use unfold_core::unfold;
use unfold_core::unfold_with;

const UPFRONT: ContractSpec = ContractSpec::linear_futures(American, Upfront);

fn flat_curve([start, end]: [f64; 2], rate: f64) -> Vec<RatePoint> {
    vec![RatePoint::new(start, rate), RatePoint::new(end, rate)]
}

fn zero_rates(fit: &Fit) -> &[f64] {
    fit.surface.carry().zero_rates().unwrap()
}

// Leave lone offers untouched. Only two-sided quotes supply a parity midpoint.
fn skew_and_widen(expiry: &mut ExpiryQuotes, half: f64, shift: impl Fn(&Quote) -> f64) {
    for q in &mut expiry.quotes {
        if let (Some(b), Some(a)) = (q.bid, q.ask) {
            let mid = b.midpoint(a) + shift(q);
            q.bid = (mid > half + 0.01).then_some(mid - half);
            q.ask = Some((mid + half).max(0.01));
        }
    }
}

fn widen_pairs(chain: &mut OptionChain, half: f64) {
    for expiry in &mut chain.expiries {
        skew_and_widen(expiry, half, |_| 0.);
    }
}

fn assert_inside(fit: &Fit) {
    let inside = fit.diagnostics.quote_fit.inside_spread_pct;
    assert!(inside >= 95., "inside={inside}");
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
    for value in [serde_json::Value::Null, json!([])] {
        as_value["rate_curve"] = value;
        let decoded: OptionChain = serde_json::from_value(as_value.clone()).unwrap();
        assert!(decoded.rate_curve.is_empty());
    }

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
    let a = fit_sorted.surface.carry();
    let b = fit_unsorted.surface.carry();
    assert_eq!(a.forwards(), b.forwards());
    assert_eq!(a.discount_factors(), b.discount_factors());
    Ok(())
}

fn short_error(fit: &Fit, rate: f64) -> f64 {
    (zero_rates(fit)[0] - rate).abs()
}

fn assert_short_rate_stabilizes(
    mut chain: OptionChain,
    range: [f64; 2],
    rate: f64,
    min_error: f64,
    ratio: f64,
) -> Result<Fit> {
    let without = unfold(&chain)?;
    chain.rate_curve = flat_curve(range, rate);
    let with = audited_fit(&chain)?;
    let (before, after) = (short_error(&without, rate), short_error(&with, rate));
    let spec = chain.spec;
    assert!(
        before > min_error,
        "{spec:?} expected noisy short rate, error={before}"
    );
    assert!(
        after < 0.006 && after < before * ratio,
        "{spec:?} short rate error {before} -> {after}"
    );
    Ok(with)
}

#[test]
fn rate_curve_stabilizes_noisy_short_end() -> Result<()> {
    // European spot has continuous yield, while upfront futures share a flat forward.
    let strikes = [90., 95., 100., 105., 110.];
    let rate = 0.06;
    let spot = ContractSpec::linear_spot(European);
    let futures = ContractSpec::linear_futures(European, Upfront);
    for (spec, half, skews, min_error, ratio) in [
        (spot, 0.40, [-0.005, -0.025], 0.02, 0.35),
        (futures, 0.35, [-0.002, 0.025], 0.015, 0.4),
    ] {
        let expiries = [0.04_f64, 0.50]
            .into_iter()
            .zip(skews)
            .map(|(t, skew)| {
                let f = if spec.is_futures() {
                    100.
                } else {
                    100. * ((rate - 0.04) * t).exp()
                };
                let mut e = european_expiry(t, f, rate, 0.40, &strikes, half, skew);
                e.delivery = spec.is_futures().then(|| "M1".into());
                e
            })
            .collect();
        let chain = OptionChain::new(spec, 0.01, expiries);
        let fit = assert_short_rate_stabilizes(chain, [0.02, 0.50], rate, min_error, ratio)?;
        assert_inside(&fit);
    }

    // Wide published American futures fall back to 3% without a curve.
    let expiries = [32, 240].map(|n| {
        let mut e = american_upfront_expiry("F1", 100., 0.055, n, 0.20, 0.35, 1e-4);
        e.public_forward = Some(100.);
        e
    });
    let chain = OptionChain::new(UPFRONT, 0.01, expiries.into());
    let fit = assert_short_rate_stabilizes(chain, [0.04, 0.50], 0.055, 0.015, 0.4)?;
    assert_inside(&fit);

    // Noisy American spot parity stays inside the widened spreads.
    let mut chain = spot_book(&[32, 240, 480], &[], 0.035);
    for (e, skew) in chain.expiries.iter_mut().zip([0.008, 0.018, 0.018]) {
        skew_and_widen(e, 0.35, |q| {
            let sign = if q.kind == Call { 1. } else { -1. };
            0.5 * sign * skew * (q.strike - 100.)
        });
    }
    let fit = assert_short_rate_stabilizes(chain, [0.04, 0.6], RATE, 0.015, 0.4)?;
    assert_inside(&fit);
    Ok(())
}

fn tight_chain(spec: ContractSpec, steps: &[usize]) -> OptionChain {
    if spec == ContractSpec::linear_spot(American) {
        let mut chain = spot_book(steps, &[], 0.);
        chain.spot_ref = (steps.len() == 1).then_some(100.);
        return chain;
    }
    let strikes: Vec<_> = (84..=116).step_by(4).map(f64::from).collect();
    let expiries = steps
        .iter()
        .map(|&n| {
            if spec.is_american() {
                return american_upfront_expiry("A", 100., RATE, n, 0.20, 0.01, 1e-4);
            }
            let t = n as f64 * DT;
            let f = if spec.is_futures() {
                100.
            } else {
                100. * (RATE * t).exp()
            };
            let mut e = european_expiry(t, f, RATE, 0.20, &strikes, 0.01, 0.);
            e.delivery = spec.is_futures().then(|| "A".into());
            e
        })
        .collect();
    OptionChain::new(spec, 0.01, expiries)
}

#[test]
fn wrong_rate_curve_cannot_overpower_tight_books() -> Result<()> {
    // Cover both without-basis (1-, 2-expiry) and with-basis (4-expiry) regimes.
    for steps in [&[400usize][..], &[400, 800], &[200, 400, 600, 800]] {
        for spec in [
            ContractSpec::linear_spot(European),
            ContractSpec::linear_futures(European, Upfront),
            ContractSpec::linear_spot(American),
            UPFRONT,
        ] {
            let mut chain = tight_chain(spec, steps);
            for wrong in [RATE + 0.02, RATE - 0.02] {
                chain.rate_curve = flat_curve([0.25, 1.], wrong);
                let fit = audited_fit(&chain)?;
                assert_inside(&fit);
                let carry = fit.surface.carry();
                for (j, &step) in steps.iter().enumerate() {
                    let r = carry.zero_rates().unwrap()[j];
                    let f = carry.forwards()[j];
                    let expected = if spec.is_futures() {
                        100.
                    } else {
                        100. * (RATE * step as f64 * DT).exp()
                    };
                    let ctx = (spec, steps, j, wrong);
                    assert!((r - RATE).abs() < 0.005, "{ctx:?} displaced rate {r}");
                    assert!(
                        (f - expected).abs() < 0.05,
                        "{ctx:?} forward {f} vs {expected}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn rate_curve_respects_carry_config_bounds() -> Result<()> {
    // Widen spreads so the external curve can press against the configured bounds.
    let mut spot = spot_book(&[160, 320, 480], &[], 0.04);
    widen_pairs(&mut spot, 0.45);
    let euro = |rate, vol| {
        let strikes = [90., 95., 100., 105., 110.];
        let rows = [0.25, 0.75].map(|t| european_expiry(t, 100., rate, vol, &strikes, vol, 0.));
        OptionChain::new(ContractSpec::linear_spot(European), 0.01, rows.into())
    };
    let futures = |rate, half| {
        let rows =
            [200, 400].map(|n| american_upfront_expiry("A", 100., rate, n, 0.20, half, 1e-4));
        OptionChain::new(UPFRONT, 0.01, rows.into())
    };
    let cfg = FitConfig::default();
    assert!(!cfg.carry.allow_negative_rates);
    let mut capped = FitConfig::default();
    capped.carry.max_rate = 0.08;
    for mut chain in [euro(0., 0.2), futures(0.01, 0.2), spot.clone()] {
        chain.rate_curve = flat_curve([0.25, 1.], -0.03);
        let fit = unfold_with(&chain, &cfg)?;
        assert_audit_passed(&fit);
        let d = fit.surface.carry().discount_factors().unwrap();
        assert!(d.iter().all(|&v| v <= 1. + 1e-12), "discounts={d:?}");
        assert!(
            d.windows(2).all(|w| w[0] >= w[1] - 1e-12),
            "discounts={d:?}"
        );

        chain.rate_curve = flat_curve([0.25, 1.], 0.25);
        let fit = unfold_with(&chain, &capped)?;
        assert_audit_passed(&fit);
        let rates = zero_rates(&fit);
        assert!(
            rates.iter().all(|&r| r <= capped.carry.max_rate + 1e-6),
            "rates={rates:?}"
        );
    }
    // Negative-rate opt-in must also move the very same wide American spot book.
    let mut negative = cfg;
    negative.carry.allow_negative_rates = true;
    for (mut chain, rate) in [
        (euro(-0.025, 0.3), -0.025),
        (futures(-0.025, 0.3), -0.025),
        (spot, -0.03),
    ] {
        chain.rate_curve = flat_curve([0.25, 1.], rate);
        let fit = unfold_with(&chain, &negative)?;
        assert_audit_passed(&fit);
        let carry = fit.surface.carry();
        let d = carry.discount_factors().unwrap();
        assert!(d.iter().all(|&v| v > 1.), "discounts={d:?}");
        let rates = carry.zero_rates().unwrap();
        if chain.spec == ContractSpec::linear_spot(American) {
            assert!(rates.iter().all(|&r| r < -0.005), "rates={rates:?}");
        } else {
            assert!(
                rates.iter().all(|&r| (r + 0.025).abs() < 0.008),
                "rates={rates:?}"
            );
        }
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
    widen_pairs(&mut chain, 0.50);

    let without = unfold(&chain)?;
    chain.rate_curve = flat_curve([0.1, 1.0], RATE);
    let with = audited_fit(&chain)?;
    let max_err = |fit: &Fit| {
        zero_rates(fit)
            .iter()
            .map(|r| (r - RATE).abs())
            .fold(0_f64, f64::max)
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
        let quotes = fit.diagnostics.quote_fit;
        assert!(quotes.inside_spread_pct >= 93., "{quotes:?}");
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
    let baseline = audited_fit(&base)?;
    check_spreads(&base, &baseline)?;

    for curve_rate in [RATE, RATE + 0.02, RATE - 0.02] {
        let mut chain = base.clone();
        chain.rate_curve = flat_curve([0.1, 0.75], curve_rate);
        let fit = audited_fit(&chain)?;
        check_spreads(&chain, &fit)?;
        let divs = fit.surface.carry().dividends().unwrap();
        assert_eq!(divs.len(), 2, "curve={curve_rate} {divs:?}");
        let total_pv: f64 = divs.iter().map(|d| d.present_value).sum();
        assert!(
            (total_pv - expected_total_pv).abs() < 0.15,
            "curve={curve_rate}: total_pv={total_pv} vs expected {expected_total_pv}"
        );
        let rates = zero_rates(&fit);
        for (j, (&r, &r_base)) in rates.iter().zip(zero_rates(&baseline)).enumerate() {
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
    let spec = UPFRONT;
    let published = |delivery: &str, level, steps| {
        let mut book = american_upfront_expiry(delivery, level, true_rate, steps, 0.20, 0.35, 1e-4);
        book.public_forward = Some(level);
        book
    };
    let wide = vec![
        published("A", 100., 32),
        published("B", 105., 200),
        published("C", 110., 400),
    ];
    let chain = OptionChain::new(spec, 0.01, wide);
    assert_short_rate_stabilizes(chain, [0.04, 0.50], true_rate, 0.012, 0.5)?;

    // Three tight deliveries anchor the front, even when it is wide and published.
    let tight =
        |name: &str, level, n| american_upfront_expiry(name, level, true_rate, n, 0.20, 0.01, 1e-4);
    let wrong = [true_rate + 0.02, true_rate - 0.02];
    let mixed = [true_rate, wrong[0], wrong[1]];
    for (front, curves, tolerance) in [
        (tight("A", 100., 200), wrong.as_slice(), 0.005),
        (published("A", 100., 48), mixed.as_slice(), 0.008),
    ] {
        let first = front.maturity;
        let rows = vec![
            front,
            tight("B", 105., 400),
            tight("C", 110., 600),
            tight("D", 115., 800),
        ];
        let mut chain = OptionChain::new(spec, 0.01, rows);
        for &rate in curves {
            chain.rate_curve = flat_curve([first, 1.], rate);
            let fit = audited_fit(&chain)?;
            assert_inside(&fit);
            let rates = zero_rates(&fit);
            assert!(
                (rates[0] - true_rate).abs() < tolerance,
                "{rate} front {rates:?}"
            );
            for &r in &rates[1..] {
                assert!((r - true_rate).abs() < 0.005, "{rate} tight {rates:?}");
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
    let mut reference_prices = Vec::with_capacity(70);
    for k in (83..=117).map(f64::from) {
        for (kind, sign) in [(Call, 1.0), (Put, -1.0)] {
            let fair = reference_american_spot(kind, 100., k, RATE, 0.20, dt, steps);
            reference_prices.push((kind, sign, k, fair));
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
            let mut q = quote_mid(kind, k, mid, half, 0.01);
            q.bid = q.bid.filter(|_| mid > half + 1e-4);
            dense_quotes.push(q);
        }
        chain.expiries[0] = ExpiryQuotes::new(t_7d, dense_quotes);
        chain.rate_curve.clear();
        let without = audited_fit(&chain)?;
        chain.rate_curve = flat_curve([t_7d, 0.6], RATE);
        let with = audited_fit(&chain)?;

        let (before, after) = (short_error(&without, RATE), short_error(&with, RATE));
        assert!(
            after < 0.012 && after < before * 0.6,
            "slope={slope}: {before} -> {after}"
        );
        assert_inside(&with);
    }
    Ok(())
}

#[test]
fn anchored_refit_with_american_rate_curve_tracks_anchor_and_curve() -> Result<()> {
    let mut clean = spot_book(&[32, 240, 480], &[], 0.035);
    widen_pairs(&mut clean, 0.02);
    clean.rate_curve = flat_curve([0.04, 0.6], RATE);
    let mut cfg = FitConfig::default();
    cfg.spline.anchor_weight = 1e4;
    let engine = Engine::new(cfg)?;
    let anchor = engine.fit(&clean)?;

    // A constant parity shift moves prepaid. Doubling the mild strike
    // tilt also perturbs the discount identified by the parity slope.
    for (slope, parity_shift) in [(-0.015, 0.0), (0.0, -0.10), (0.0, 0.10), (-0.03, 0.0)] {
        let mut perturbed = clean.clone();

        // Include lone offers in this perturbation, even though they lack parity midpoints.
        let front = &mut perturbed.expiries[0];
        for q in &mut front.quotes {
            if q.bid.is_none() {
                q.ask = q.ask.map(|ask| ask + 0.35);
            }
        }
        skew_and_widen(front, 0.35, |q| {
            let sign = if q.kind == Call { 1.0 } else { -1.0 };
            let parity = parity_shift + slope * (q.strike - 100.0);
            let bump = 0.08 + 0.5 * sign * parity;
            assert!(bump.abs() < 0.35);
            bump
        });
        let mut perturbed_without_curve = perturbed.clone();
        perturbed_without_curve.rate_curve.clear();

        let unanchored = unfold(&perturbed)?;
        let anchored_without_curve =
            engine.fit_anchored(&perturbed_without_curve, &anchor.surface)?;
        let anchored = engine.fit_anchored(&perturbed, &anchor.surface)?;
        assert_audit_passed(&anchored_without_curve);
        assert_audit_passed(&anchored);
        assert_inside(&anchored);

        // Anchor pulls the perturbed short-end smile back toward the clean anchor surface.
        let anchor_atm = anchor.surface.expiry(0).unwrap().atm_iv().unwrap();
        let unanchored_atm = unanchored.surface.expiry(0).unwrap().atm_iv().unwrap();
        let anchored_atm = anchored.surface.expiry(0).unwrap().atm_iv().unwrap();
        assert!(
            (anchored_atm - anchor_atm).abs() < (unanchored_atm - anchor_atm).abs() - 1e-3,
            "anchored refit did not track anchor smile: anchor={anchor_atm}, unanchored={unanchored_atm}, anchored={anchored_atm}"
        );
        let err_without = (zero_rates(&anchored_without_curve)[0] - RATE).abs();
        let err_with = (zero_rates(&anchored)[0] - RATE).abs();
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
    let spec = UPFRONT;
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
    let unpaired = |r1, r2| {
        let rows = vec![
            unpaired_otm_calls("A", 100., r1, 1.),
            unpaired_otm_calls("A", 100., r2, 2.),
        ];
        let mut chain = OptionChain::new(spec, 0.01, rows);
        chain.rate_curve = vec![RatePoint::new(1., r1), RatePoint::new(2., r2)];
        chain
    };
    let mut single_chain = unpaired(0.02, 0.05);
    let base = single_chain.clone();
    let single = audited_fit(&single_chain)?;

    let single_rates = zero_rates(&single);
    assert_abs_diff_eq!(single_rates[0], 0.02, epsilon = 1e-9);
    assert_abs_diff_eq!(single_rates[1], 0.05, epsilon = 1e-9);

    // Appending an independent unpaired 3Y delivery B must leave delivery A identical.
    let mut multi_chain = base.clone();
    multi_chain
        .expiries
        .push(unpaired_otm_calls("B", 105., 0.05, 3.));
    let multi = audited_fit(&multi_chain)?;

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
    let tight = american_upfront_expiry("A", 100., 0.04, 800, 0.20, 0.01, 1e-4);
    single_chain.expiries[0] = tight.clone();
    multi_chain.expiries[0] = tight;
    let mixed = audited_fit(&single_chain)?;
    let extended = audited_fit(&multi_chain)?;
    let back = zero_rates(&mixed)[1];
    let extended_back = zero_rates(&extended)[1];
    assert!(
        (back - 0.05).abs() > 1e-4,
        "back rate pinned to curve: {back}"
    );
    assert_abs_diff_eq!(back, extended_back, epsilon = 1e-9);
    assert_same_discount_and_prices(&mixed, &extended, 1, &strikes)?;

    // Inverted external curve on a single delivery still enforces discount monotonicity.
    let mut inverted_chain = base.clone();
    inverted_chain.rate_curve = vec![RatePoint::new(1.0, 0.05), RatePoint::new(2.0, 0.02)];
    let inverted = audited_fit(&inverted_chain)?;
    let inv_d = inverted.surface.carry().discount_factors().unwrap();
    assert_abs_diff_eq!(inv_d[0], (-0.05_f64).exp(), epsilon = 1e-9);
    assert_abs_diff_eq!(inv_d[1], inv_d[0], epsilon = 1e-9);

    // Negative and extreme external curves on a single delivery clamp to legal bounds.
    for (curve_rate, expected_rate) in [(-0.03, 0.0), (0.50, 0.06)] {
        let mut clamped_chain = base.clone();
        clamped_chain.rate_curve = flat_curve([1.0, 2.0], curve_rate);
        let clamped = audited_fit(&clamped_chain)?;
        let rates = zero_rates(&clamped);
        assert_abs_diff_eq!(rates[0], expected_rate, epsilon = 1e-9);
        assert_abs_diff_eq!(rates[1], expected_rate, epsilon = 1e-9);
    }

    // Negative external curve with explicit opt-in pins to negative zero rates cleanly.
    let mut neg_cfg = FitConfig::default();
    neg_cfg.carry.allow_negative_rates = true;
    let neg_chain = unpaired(-0.02, -0.03);
    let neg = unfold_with(&neg_chain, &neg_cfg)?;
    assert_audit_passed(&neg);
    let neg_r = zero_rates(&neg);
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
    let mut chain = OptionChain::new(UPFRONT, 0.25, vec![expiry]);
    chain.rate_curve = vec![RatePoint::new(t, 0.055)];
    let mut with_itm = chain.clone();
    let mut itm = quote(Call, 80., 0.25);
    itm.tick = Some(0.01);
    with_itm.expiries[0].quotes.push(itm);
    let fine = fine_tick(&chain, Put, 92.);
    let strikes = [92., 96., 100., 108., 112.];

    for quote_selection in [
        OtmOnly,
        QuoteSelection::ContractDefault,
        QuoteSelection::All,
    ] {
        let baseline = fit_selected(&chain, quote_selection)?;
        let rejected = fit_selected(&with_itm, quote_selection)?;
        let selected = fit_selected(&fine, quote_selection)?;
        let rate = |fit: &Fit| zero_rates(fit)[0];
        if quote_selection == OtmOnly {
            assert_abs_diff_eq!(rate(&rejected), rate(&baseline), epsilon = 1e-10);
            assert_same_discount_and_prices(&baseline, &rejected, 0, &strikes)?;
        } else {
            // Under ContractDefault/All, the zero-reliability ITM quote stays in the
            // listed convergence check (Step::verify), which can add one polish iteration
            // (~1e-6 drift) while keeping the funding prior invariant (vs >50bp shift).
            assert_abs_diff_eq!(rate(&rejected), rate(&baseline), epsilon = 1e-4);
            let a = baseline.surface.expiry(0).unwrap();
            let b = rejected.surface.expiry(0).unwrap();
            for &k in &strikes {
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
    let ex = 2. * DT;
    let declarations = [
        DeclaredDividend::cash(ex, 1.5),
        DeclaredDividend::cash(ex, 15.),
    ];
    for rate in [0., RATE] {
        for yield_rate in [0., 0.025] {
            let chain = spot_book_at_rate(&[40], &[], yield_rate, rate);
            for allow_negative in [false, true] {
                let mut cfg = FitConfig::default();
                cfg.carry.allow_negative_rates = allow_negative;
                let probes = [84., 100., 116.];
                assert_no_front_dividend(chain.clone(), &cfg, &declarations, &probes, false)?;
            }
        }
    }

    let declarations = [
        DeclaredDividend::date_only(ex),
        DeclaredDividend::cash(ex, 0.30),
        DeclaredDividend::cash(ex, 1.5),
    ];
    let probes = [94., 100., 106.];
    // A wide spread can mimic exercise evidence.
    let strikes = (0..=16).map(|i| 92.5 + f64::from(i)).collect::<Vec<_>>();
    // With no carry, American and European prices coincide.
    let expiry = european_expiry(0.05, 100., 0., 0.30, &strikes, 0.25, 0.);
    let chain = OptionChain::new(ContractSpec::linear_spot(American), 0.01, vec![expiry]);
    assert_no_front_dividend(chain, &FitConfig::default(), &declarations, &probes, true)?;

    // Continuous yield at negative rates must also stay cash-free.
    let chain = spot_book_at_rate(&[40], &[], 0.03, -0.01);
    let mut cfg = FitConfig::default();
    cfg.carry.allow_negative_rates = true;
    cfg.carry.max_rate = 0.03;
    assert_no_front_dividend(chain, &cfg, &declarations, &probes, true)
}

fn assert_no_front_dividend(
    mut chain: OptionChain,
    cfg: &FitConfig,
    declarations: &[DeclaredDividend],
    strikes: &[f64],
    require_inside: bool,
) -> Result<()> {
    assert!(chain.spot_ref.is_none());
    let baseline = unfold_with(&chain, cfg)?;
    assert_audit_passed(&baseline);
    assert!(baseline.surface.carry().dividends().unwrap().is_empty());

    for &declaration in declarations {
        chain.declared_dividends = vec![declaration];
        let fit = unfold_with(&chain, cfg)?;
        assert_audit_passed(&fit);
        let events = fit.surface.carry().dividends().unwrap();
        assert!(events.is_empty(), "{declaration:?}: {events:?}");

        if require_inside {
            assert_eq!(fit.diagnostics.quote_fit.max_outside_ticks, 0.);
        }
        assert_same_discount_and_prices(&baseline, &fit, 0, strikes)?;
    }
    Ok(())
}

fn declared_spot(payments: &[(usize, f64)], tick: f64) -> OptionChain {
    let mut chain = spot_book(&[40], payments, 0.);
    chain.spot_ref = Some(100.);
    chain.tick = tick;
    chain.declared_dividends = vec![DeclaredDividend::cash(10. * DT, 0.9)];
    chain
}

fn add_deep_call(chain: &OptionChain) -> OptionChain {
    let mut with_itm = chain.clone();
    let mut itm = Quote::call(80., 19.75, 20.25);
    itm.tick = Some(0.01);
    with_itm.expiries[0].quotes.push(itm);
    with_itm
}

fn fine_tick(chain: &OptionChain, kind: OptionKind, strike: f64) -> OptionChain {
    let mut fine = chain.clone();
    let quote = fine.expiries[0]
        .quotes
        .iter_mut()
        .find(|q| q.kind == kind && q.strike == strike)
        .unwrap();
    quote.tick = Some(0.01);
    fine
}

#[test]
fn otm_only_excluded_tick_preserves_declared_spot_dividend_decision() -> Result<()> {
    let mut chain = declared_spot(&[(10, 0.9)], 0.25);
    // Remove deep call exercise evidence so only the declaration can open the cash window.
    chain.expiries[0]
        .quotes
        .retain(|q| q.strike >= 98. || q.kind == Put);

    let baseline = fit_selected(&chain, OtmOnly)?;
    let excluded = fit_selected(&add_deep_call(&chain), OtmOnly)?;
    // Four coarse ticks exceed the payment. A fine tick on an admitted put resolves it.
    let selected = fit_selected(&fine_tick(&chain, Put, 96.), OtmOnly)?;
    assert_eq!(baseline.surface.carry().dividends().unwrap().len(), 0);
    assert_eq!(excluded.surface.carry().dividends().unwrap().len(), 0);
    assert_same_discount_and_prices(&baseline, &excluded, 0, &[96., 100., 104.])?;
    let base = &baseline.diagnostics.confidence;
    let with_itm = &excluded.diagnostics.confidence;
    assert_eq!(base.level, Informational);
    assert!(base.reasons.contains(&DividendDisagreement));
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
    let chain = declared_spot(&[], 0.25);
    let with_itm = add_deep_call(&chain);
    for quote_selection in [QuoteSelection::ContractDefault, QuoteSelection::All] {
        for book in [&chain, &with_itm] {
            let fit = fit_selected(book, quote_selection)?;
            let conf = &fit.diagnostics.confidence;
            assert_eq!(conf.dividend_disagreement, [0]);
            assert_eq!(conf.level, Informational, "{quote_selection:?}");
        }
    }
    Ok(())
}

#[test]
fn otm_only_excluded_spreads_cannot_mask_dividend_disagreement() -> Result<()> {
    let chain = declared_spot(&[], 0.01);
    let mut with_itm = chain.clone();
    // Shallow unpaired ITM calls outnumber the live spreads near the forward.
    with_itm.expiries[0]
        .quotes
        .extend((1..=32).map(|i| Quote::call(98. + f64::from(i) * 0.01, 2.5, 3.5)));
    for book in [&chain, &with_itm] {
        let fit = fit_selected(book, OtmOnly)?;
        let conf = &fit.diagnostics.confidence;
        assert_eq!(conf.dividend_disagreement, [0]);
        assert_eq!(conf.level, Investigate);
    }
    Ok(())
}

#[test]
fn otm_only_selected_tick_escalates_unsupported_dividend() -> Result<()> {
    // With no actual payment, the declaration stays wrong even at finer resolution.
    let mut chain = declared_spot(&[], 0.25);
    chain.expiries[0]
        .quotes
        .retain(|q| q.kind != Call || q.strike != 96.);

    let coarse = fit_selected(&chain, OtmOnly)?;
    let base = &coarse.diagnostics.confidence;
    assert_eq!(base.dividend_disagreement, [0]);
    assert_eq!(base.level, Informational);
    // The unpaired OTM put and the ITM call in a live pair both count.
    for (kind, strike) in [(Put, 96.), (Call, 98.)] {
        let fine = fit_selected(&fine_tick(&chain, kind, strike), OtmOnly)?;
        let conf = &fine.diagnostics.confidence;
        assert_eq!(conf.dividend_disagreement, [0]);
        assert_eq!(conf.reasons, base.reasons);
        assert_eq!(conf.level, Investigate, "{kind:?} {strike}");
    }
    Ok(())
}
