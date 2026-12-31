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

//! American spot chains distinguish recurring cash payments from continuous carry and funding.

use approx::assert_abs_diff_eq;
use tests_integration::assert_audit_passed;
use tests_integration::spot::DT;
use tests_integration::spot::RATE;
use tests_integration::spot::spot_book;
use tests_integration::spot::spot_book_at_rate;
use tests_integration::spot::spot_book_with_rates;
use tests_integration::spot::spot_book_with_strikes;
use unfold_core::ConfidenceLevel;
use unfold_core::ConfidenceReason;
use unfold_core::DeclaredDividend;
use unfold_core::Fit;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Put;
use unfold_core::RatePoint;
use unfold_core::unfold;
use unfold_core::unfold_with;

const WEEKS: [usize; 12] = [16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192];
const YEAR: [usize; 9] = [40, 80, 120, 160, 240, 320, 400, 600, 800];
const TWO_YEARS: [usize; 9] = [40, 80, 160, 240, 400, 600, 800, 1200, 1600];

fn check_confidence(fit: &Fit) {
    assert_audit_passed(fit);
    let confidence = &fit.diagnostics.confidence;
    assert_ne!(
        confidence.level,
        ConfidenceLevel::Unresolved,
        "{confidence:?}"
    );
}

fn check_payments(chain: &OptionChain, payments: &[(usize, f64)]) -> unfold_core::Result<()> {
    let fit = unfold(chain)?;
    check_confidence(&fit);
    let carry = fit.surface.carry();
    let events = carry.dividends().unwrap();
    assert_eq!(events.len(), payments.len(), "{events:?}");
    for (event, &(step, cash)) in events.iter().zip(payments) {
        let ex = step as f64 * DT;
        assert!(
            event.earliest < ex && ex < event.latest,
            "{event:?} at {ex}"
        );
        assert_abs_diff_eq!(
            event.present_value,
            cash * (-RATE * ex).exp(),
            epsilon = 3. * chain.tick
        );
    }

    // With no continuous yield, adding back the fitted cash should leave spot
    // flat, including the first expiry after each payment.
    let mut previous = 100.;
    for (j, e) in chain.expiries.iter().enumerate() {
        let paid: f64 = events
            .iter()
            .filter(|event| event.latest <= e.maturity)
            .map(|e| e.present_value)
            .sum();
        let adjusted = carry.prepaid_forwards().unwrap()[j] + paid;
        assert_abs_diff_eq!(adjusted, 100., epsilon = 6. * chain.tick);
        assert_abs_diff_eq!(adjusted, previous, epsilon = 2. * chain.tick);
        previous = adjusted;
    }
    Ok(())
}

#[test]
fn anchored_weeklies_recover_monthly_cash_without_a_rate_curve() -> unfold_core::Result<()> {
    let payments = [(56, 0.35), (120, 0.35), (184, 0.35)];
    let mut chain = spot_book(&WEEKS, &payments, 0.);
    chain.spot_ref = Some(100.);
    check_payments(&chain, &payments)
}

#[test]
fn anchored_front_window_recovers_modest_dividend_with_call_exercise_evidence()
-> unfold_core::Result<()> {
    // A 0.25% front-expiry dividend sits below 0.30% of spot (common on
    // monthly bond ETFs and quarterly equity ETFs) yet leaves clear deep-ITM
    // call exercise evidence above the prepaid forward.
    let steps = [16, 32, 48, 64, 80, 128, 192, 256, 320, 384];
    let payments = [(4, 0.25), (96, 0.30), (224, 0.30)];
    let mut chain = spot_book_with_strikes(
        &steps,
        &payments,
        0.,
        |_, _| RATE,
        |_| [86., 90., 94., 95., 96., 98., 100., 102., 104., 108., 112.],
    );
    chain.spot_ref = Some(100.);
    chain.rate_curve = vec![RatePoint::new(1., RATE)];
    let fit = unfold(&chain)?;
    check_confidence(&fit);
    let events = fit.surface.carry().dividends().unwrap();
    assert_eq!(events.len(), payments.len(), "{events:?}");
    for (event, (step, cash)) in events.iter().zip(payments) {
        let ex = step as f64 * DT;
        assert!(
            event.earliest < ex && ex < event.latest,
            "{event:?} at {ex}"
        );
        assert_abs_diff_eq!(
            event.present_value,
            cash * (-RATE * ex).exp(),
            epsilon = 4. * chain.tick
        );
    }

    // Negative controls:
    // 1. A slightly stale spot reference on a zero-dividend multi-expiry book with two-sided
    //    deep-ITM pairs whose call mids match spot_ref purely from discounting (r*K*t) must be
    //    rejected by the parity-excess check.
    let mut stale = spot_book_with_strikes(
        &[40, 160, 320, 480],
        &[],
        0.,
        |_, _| 0.05,
        |_| [90., 91., 95., 100., 105., 110., 115.],
    );
    stale.spot_ref = Some(100.24);
    let stale_fit = unfold(&stale)?;
    check_confidence(&stale_fit);
    assert!(
        stale_fit.surface.carry().dividends().unwrap().is_empty(),
        "{:?}",
        stale_fit.surface.carry().dividends()
    );

    // 2. A single-expiry continuous-yield book with q > r produces genuine call early exercise
    //    inside (0.10%, 0.30%] of spot; the stricter single-expiry front floor must keep it
    //    cash-free.
    let mut single = spot_book_with_strikes(
        &[40],
        &[],
        0.05,
        |_, _| 0.01,
        |_| [89., 90., 91., 92., 96., 100., 104., 108., 112.],
    );
    single.spot_ref = Some(100.);
    let single_fit = unfold(&single)?;
    check_confidence(&single_fit);
    assert!(
        single_fit.surface.carry().dividends().unwrap().is_empty(),
        "{:?}",
        single_fit.surface.carry().dividends()
    );
    Ok(())
}

#[test]
fn anchored_term_recovers_quarterly_cash_with_and_without_ex_dates() -> unfold_core::Result<()> {
    // Two-sided wings throughout, with weekly expiries giving way to monthly ones.
    let steps = [48, 64, 80, 96, 160, 224, 288, 352, 416, 480];
    let payments = [(56, 0.65), (256, 0.65), (448, 0.65)];
    let mut chain = spot_book(&steps, &payments, 0.);
    chain.spot_ref = Some(100.);
    chain.rate_curve = vec![RatePoint::new(1., RATE)];
    check_payments(&chain, &payments)?;
    chain.declared_dividends = payments
        .iter()
        .map(|&(step, _)| DeclaredDividend::date_only(step as f64 * DT))
        .collect();
    check_payments(&chain, &payments)
}

fn check_continuous(chain: &OptionChain, fit: &Fit, rate: impl Fn(f64) -> f64, yield_rate: f64) {
    check_carry(chain, fit, rate, yield_rate, 0.001);
}

fn check_carry(
    chain: &OptionChain,
    fit: &Fit,
    rate: impl Fn(f64) -> f64,
    yield_rate: f64,
    yield_tol: f64,
) {
    check_confidence(fit);
    let confidence = &fit.diagnostics.confidence;
    assert!(
        !confidence
            .reasons
            .contains(&ConfidenceReason::RateDisagreement),
        "{confidence:?}"
    );
    let carry = fit.surface.carry();
    let events = carry.dividends().unwrap();
    assert!(events.is_empty(), "{events:?}");
    for (j, e) in chain.expiries.iter().enumerate() {
        let t = e.maturity;
        assert_abs_diff_eq!(carry.zero_rates().unwrap()[j], rate(t), epsilon = 0.0025);
        // Allow two ticks of price noise plus the annual yield error.
        assert_abs_diff_eq!(
            carry.prepaid_forwards().unwrap()[j],
            100. * (-yield_rate * t).exp(),
            epsilon = 2. * chain.tick + 100. * yield_tol * t
        );
    }
}

#[test]
fn anchored_weeklies_preserve_continuous_yield_and_rising_rates() -> unfold_core::Result<()> {
    let yield_rate = 0.025;
    // For a linear zero rate r(t) = b + m*t, the interval rate is b + m*(s+t).
    let rate = |t: f64| 0.03 + 0.05 * t;
    let mut chain = spot_book_with_rates(&WEEKS, &[], yield_rate, |s, t| rate(s + t), |_| 100.);
    chain.spot_ref = Some(100.);
    chain.rate_curve = chain
        .expiries
        .iter()
        .map(|e| RatePoint::new(e.maturity, rate(e.maturity)))
        .collect();
    check_continuous(&chain, &unfold(&chain)?, rate, yield_rate);
    Ok(())
}

fn funding_book(
    steps: &[usize],
    payments: &[(usize, f64)],
    integral: impl Fn(f64) -> f64,
) -> OptionChain {
    let forward = |s, t| (integral(t) - integral(s)) / (t - s);
    let mut chain = spot_book_with_rates(steps, payments, 0., forward, |_| 100.);
    chain.spot_ref = Some(100.);
    chain.rate_curve = chain
        .expiries
        .iter()
        .map(|e| RatePoint::new(e.maturity, integral(e.maturity) / e.maturity))
        .collect();
    chain
}

fn widen(chain: &mut OptionChain, spread: f64) {
    // Widen the one-tick quotes symmetrically around the original tree prices.
    for expiry in &mut chain.expiries {
        for quote in &mut expiry.quotes {
            let price = quote.ask.unwrap() - chain.tick / 2.;
            quote.bid = (price > spread / 2.).then_some(price - spread / 2.);
            quote.ask = Some(price + spread / 2.);
        }
    }
}

fn check_funding_mismatch(mut chain: OptionChain, spread: f64) -> unfold_core::Result<Fit> {
    widen(&mut chain, spread);
    let fit = unfold(&chain)?;
    check_confidence(&fit);
    let events = fit.surface.carry().dividends().unwrap();
    assert!(events.is_empty(), "{events:?}");
    let quotes = fit.diagnostics.quote_fit;
    assert!(quotes.max_outside_ticks <= 1., "{quotes:?}");
    Ok(fit)
}

#[test]
fn intraday_front_preserves_a_flat_basis_and_continuous_yield() -> unfold_core::Result<()> {
    let mut chain = spot_book_at_rate(&[1, 16, 32, 48, 64, 80, 96, 112], &[], 0.02, 0.05);
    chain.spot_ref = Some(100.);
    chain.rate_curve = vec![RatePoint::new(1., 0.01)];
    let fit = unfold(&chain)?;
    assert_audit_passed(&fit);
    let carry = fit.surface.carry();
    let events = carry.dividends().unwrap();
    assert!(events.is_empty(), "{events:?}");
    // A parallel shift can change the level, but a sub-day first interval
    // must not introduce a kink relative to the following weekly expiry.
    for curve in [carry.zero_rates().unwrap(), carry.implied_yields().unwrap()] {
        assert_abs_diff_eq!(curve[0], curve[1], epsilon = 0.001);
    }
    Ok(())
}

#[test]
fn unanchored_weeklies_converge_with_wide_spreads_and_stale_funding() -> unfold_core::Result<()> {
    let mut chain = spot_book_at_rate(&WEEKS, &[], 0., 0.05);
    chain.rate_curve = vec![RatePoint::new(1., 0.01)];
    let fit = check_funding_mismatch(chain, 0.30)?;
    let iterations = fit.diagnostics.american_iterations;
    assert!(iterations < 20, "{iterations} iterations");
    Ok(())
}

#[test]
fn stale_funding_levels_leave_the_market_rate_visible() -> unfold_core::Result<()> {
    for (stale, spread) in [
        (0.02, 0.10),
        (0.045, 0.10),
        (0.055, 0.10),
        (0.08, 0.10),
        (0.02, 0.15),
        (0.08, 0.15),
    ] {
        let mut chain = funding_book(&YEAR, &[], |t| 0.05 * t);
        chain.rate_curve = vec![RatePoint::new(1., stale)];
        let fit = check_funding_mismatch(chain, spread)?;
        let rates = fit.surface.carry().zero_rates().unwrap();
        assert_abs_diff_eq!(*rates.last().unwrap(), 0.05, epsilon = 0.0025);
        let confidence = &fit.diagnostics.confidence;
        if (stale - 0.05).abs() > 0.01 {
            assert_eq!(
                confidence.level,
                ConfidenceLevel::Investigate,
                "{confidence:?}"
            );
        }
        assert!(
            confidence
                .reasons
                .contains(&ConfidenceReason::RateDisagreement),
            "{confidence:?}"
        );
    }
    Ok(())
}

#[test]
fn weekly_funding_cut_preserves_quotes_and_cash_windows() -> unfold_core::Result<()> {
    let steps = [8, 24, 40, 56, 72, 88, 104, 152, 216, 280];
    // Short-interval funding dips below a flat reference curve must attenuate
    // with parity precision rather than pulling liquid quotes outside spread
    // or distorting cash windows.
    let default_budget = FitConfig::default().american.max_iterations;
    for (cut, payments) in [(0.035, &[][..]), (0.045, &[(48, 0.30), (184, 0.30)][..])] {
        let integral = |t: f64| 0.055 * t - cut * (t - 24. * DT).clamp(0., 32. * DT);
        let mut chain = funding_book(&steps, payments, integral);
        chain.rate_curve = vec![RatePoint::new(1., 0.055)];
        let fit = unfold(&chain)?;
        check_confidence(&fit);
        assert!(
            fit.diagnostics.american_iterations <= default_budget,
            "{payments:?} {:?}",
            fit.diagnostics
        );
        let quotes = fit.diagnostics.quote_fit;
        assert!(quotes.max_outside_ticks <= 1., "{payments:?} {quotes:?}");
        let carry = fit.surface.carry();
        let events = carry.dividends().unwrap();
        assert_eq!(events.len(), payments.len(), "{payments:?} {events:?}");
        for (event, &(step, amount)) in events.iter().zip(payments) {
            let ex = step as f64 * DT;
            assert!(event.earliest < ex && ex < event.latest, "{event:?}");
            assert_abs_diff_eq!(
                event.present_value,
                amount * (-integral(ex)).exp(),
                epsilon = 4. * chain.tick
            );
        }
    }
    Ok(())
}

#[test]
fn flat_reference_does_not_turn_a_funding_jump_into_cash() -> unfold_core::Result<()> {
    for flat in [0.04, 0.05] {
        let mut chain = funding_book(&YEAR, &[], |t| 0.02 * t + 0.06 * t.min(0.25));
        chain.rate_curve = vec![RatePoint::new(1., flat)];
        let fit = check_funding_mismatch(chain, 0.10)?;
        let rates = fit.surface.carry().zero_rates().unwrap();
        assert_abs_diff_eq!(*rates.last().unwrap(), 0.035, epsilon = 0.0025);
    }
    Ok(())
}

#[test]
fn smooth_inversion_does_not_create_late_cash() -> unfold_core::Result<()> {
    for reference in [vec![], vec![RatePoint::new(1., 0.04)]] {
        let mut chain = funding_book(&YEAR, &[], |t| (0.053 - 0.012 * t) * t);
        chain.rate_curve = reference;
        let fit = check_funding_mismatch(chain, 0.04)?;
        let rates = fit.surface.carry().zero_rates().unwrap();
        assert_abs_diff_eq!(*rates.last().unwrap(), 0.041, epsilon = 0.0025);
    }
    Ok(())
}

#[test]
fn flat_reference_preserves_a_two_year_rise_in_funding() -> unfold_core::Result<()> {
    let mut chain = funding_book(&TWO_YEARS, &[], |t| (0.02 + 0.025 * t) * t);
    for change in [0., 1e-12, 0.0001] {
        chain.rate_curve = vec![
            RatePoint::new(0.25, 0.04),
            RatePoint::new(2., 0.04 + change),
        ];
        let fit = check_funding_mismatch(chain.clone(), 0.04)?;
        let rates = fit.surface.carry().zero_rates().unwrap();
        assert_abs_diff_eq!(*rates.last().unwrap(), 0.07, epsilon = 0.0025);
    }
    Ok(())
}

#[test]
fn increasing_reference_discounts_do_not_displace_flat_market_rates() -> unfold_core::Result<()> {
    let mut chain = funding_book(&YEAR, &[], |t| 0.04 * t);
    chain.rate_curve = vec![
        RatePoint::new(0.25, 0.08),
        RatePoint::new(0.50, 0.03),
        RatePoint::new(1., 0.04),
    ];
    let fit = check_funding_mismatch(chain, 0.10)?;
    let rates = fit.surface.carry().zero_rates().unwrap();
    assert_abs_diff_eq!(*rates.last().unwrap(), 0.04, epsilon = 0.0025);
    Ok(())
}

#[test]
fn rising_funding_curves_preserve_zero_yield() -> unfold_core::Result<()> {
    let rising = |t: f64| 0.042 * t + 0.032 * (-3. * t).exp_m1() / 3.;
    let steep = |t: f64| (0.03 + 0.05 * t) * t;
    for integral in [rising as fn(f64) -> f64, steep] {
        let mut chain = funding_book(&YEAR, &[], integral);
        let rate = |t| integral(t) / t;
        for supplied in [true, false] {
            if !supplied {
                chain.rate_curve.clear();
            }
            let fit = unfold(&chain)?;
            check_continuous(&chain, &fit, rate, 0.);
            let quotes = fit.diagnostics.quote_fit;
            assert!(quotes.max_outside_ticks <= 1., "{quotes:?}");
        }
    }
    Ok(())
}

#[test]
fn inverted_funding_does_not_create_cash_with_or_without_a_curve() -> unfold_core::Result<()> {
    // The instantaneous rate falls from 8% to 2% between listed expiries.
    let integral = |t: f64| 0.02 * t + 0.06 * t.min(0.25);
    let rate = |t| integral(t) / t;
    let mut chain = funding_book(&YEAR, &[], integral);
    check_continuous(&chain, &unfold(&chain)?, rate, 0.);
    chain.rate_curve.clear();
    check_continuous(&chain, &unfold(&chain)?, rate, 0.);
    chain.spot_ref = None;
    check_continuous(&chain, &unfold(&chain)?, rate, 0.);
    chain.rate_curve = vec![
        RatePoint::new(0.1, 0.02),
        RatePoint::new(0.5, 0.04),
        RatePoint::new(1., 0.06),
    ];
    let fit = check_funding_mismatch(chain, 0.04)?;
    let rates = fit.surface.carry().zero_rates().unwrap();
    assert_abs_diff_eq!(*rates.last().unwrap(), rate(1.), epsilon = 0.0025);
    Ok(())
}

#[test]
fn continuous_yield_can_exceed_the_funding_rate_cap() -> unfold_core::Result<()> {
    for (steps, spot, q, cap) in [
        (&YEAR, Some(100.), 0.25, 0.15),
        (&TWO_YEARS, None, 0.15, 0.05),
    ] {
        // Keep strikes centered on the nearest listed strike to the true forward.
        let center = |t: f64| 2. * (50. * ((RATE - q) * t).exp()).round();
        let mut chain = spot_book_with_rates(steps, &[], q, |_, _| RATE, center);
        chain.spot_ref = spot;
        chain.rate_curve = vec![RatePoint::new(1., RATE)];
        let mut cfg = FitConfig::default();
        cfg.carry.max_rate = cap;
        let fit = unfold_with(&chain, &cfg)?;
        // At the default exercise resolution use the same annual tolerance
        // for both rates. A caller can request finer pricing for tighter carry.
        check_carry(&chain, &fit, |_| RATE, q, 0.0025);
        for expiry in fit.surface.expiries() {
            let pricer = expiry
                .pricer()
                .with_min_tree_steps(cfg.american.min_tree_steps)?;
            let strike = expiry.forward();
            assert_eq!(expiry.price(Put, strike)?, pricer.price(Put, strike)?);
        }
        cfg.american.min_tree_steps = 300;
        check_continuous(&chain, &unfold_with(&chain, &cfg)?, |_| RATE, q);
    }
    Ok(())
}

#[test]
fn tight_pairs_near_spot_give_little_discount_leverage() -> unfold_core::Result<()> {
    for (wing, spacing) in [(8, 0.5), (6, 1.), (10, 0.5)] {
        let mut chain = spot_book_with_strikes(
            &YEAR,
            &[],
            0.,
            |_, _| 0.05,
            |_| (-wing..=wing).map(move |i| 100. + spacing * f64::from(i)),
        );
        chain.spot_ref = Some(100.);
        let fit = unfold(&chain)?;
        check_confidence(&fit);
        let events = fit.surface.carry().dividends().unwrap();
        assert!(events.is_empty(), "{events:?}");
        let iterations = fit.diagnostics.american_iterations;
        assert!(iterations < 20, "{iterations} iterations");
        let quotes = fit.diagnostics.quote_fit;
        assert!(quotes.max_outside_ticks <= 1., "{quotes:?}");
    }
    Ok(())
}

fn check_cash_at_five_percent(
    steps: &[usize],
    payments: &[(usize, f64)],
) -> unfold_core::Result<()> {
    let rate = 0.05;
    let mut chain = spot_book_at_rate(steps, payments, 0., rate);
    chain.spot_ref = Some(100.);
    chain.rate_curve = vec![RatePoint::new(1., rate)];
    widen(&mut chain, 0.02);
    let fit = unfold(&chain)?;
    check_confidence(&fit);
    let quotes = fit.diagnostics.quote_fit;
    assert!(quotes.max_outside_ticks <= 1., "{quotes:?}");
    let carry = fit.surface.carry();
    for &r in carry.zero_rates().unwrap() {
        assert_abs_diff_eq!(r, rate, epsilon = 0.0025);
    }
    let events = carry.dividends().unwrap();
    assert_eq!(events.len(), payments.len(), "{events:?}");
    for (event, &(step, amount)) in events.iter().zip(payments) {
        let ex = step as f64 * DT;
        assert!(
            event.earliest < ex && ex < event.latest,
            "{event:?} at {ex}"
        );
        assert_abs_diff_eq!(
            event.present_value,
            amount * (-rate * ex).exp(),
            epsilon = 3. * chain.tick
        );
    }
    Ok(())
}

#[test]
fn exact_funding_preserves_payments_smaller_than_interest_accrual() -> unfold_core::Result<()> {
    let monthly = [64, 128, 192, 256, 320, 384, 448, 512, 640, 800];
    check_cash_at_five_percent(
        &monthly,
        &[(96, 0.40), (288, 0.40), (480, 0.40), (720, 0.40)],
    )?;
    check_cash_at_five_percent(&YEAR, &[(200, 0.45), (360, 0.45), (500, 0.45)])
}

#[test]
fn adjacent_windows_recover_unequal_cash_after_a_hike_or_a_long_gap() -> unfold_core::Result<()> {
    let long_gap = [40, 80, 120, 160, 240, 320, 400, 800];
    check_cash_at_five_percent(&long_gap, &[(140, 0.65), (360, 0.65), (600, 1.30)])?;
    check_cash_at_five_percent(&YEAR, &[(140, 0.65), (360, 0.65), (500, 1.20)])
}

#[test]
fn recurring_cash_survives_exact_and_infeasible_funding_curves() -> unfold_core::Result<()> {
    // Undeclared ex-dates are estimated at the midpoint of each expiry window.
    let payments = [(140, 0.65), (360, 0.65), (500, 0.65)];
    for rate in [RATE, 0.05] {
        let mut chain = spot_book_with_rates(&YEAR, &payments, 0., |_, _| rate, |_| 100.);
        chain.spot_ref = Some(100.);
        widen(&mut chain, 0.02);
        for points in [
            &[][..],
            &[(1., rate)][..],
            &[(0.25, 0.08), (0.50, 0.03), (0.75, 0.07), (1.0, 0.02)][..],
            &[(0.25, 0.30), (0.50, 0.10), (1.0, 0.25)][..],
        ] {
            chain.rate_curve = points.iter().map(|&(t, r)| RatePoint::new(t, r)).collect();
            let fit = unfold(&chain)?;
            check_confidence(&fit);
            let quotes = fit.diagnostics.quote_fit;
            assert!(quotes.max_outside_ticks <= 1., "{quotes:?}");
            let events = fit.surface.carry().dividends().unwrap();
            assert_eq!(events.len(), payments.len(), "{events:?}");
            for &r in fit.surface.carry().zero_rates().unwrap() {
                assert_abs_diff_eq!(r, rate, epsilon = 0.0025);
            }
            for (event, (step, amount)) in events.iter().zip(payments) {
                let ex = step as f64 * DT;
                assert!(event.earliest < ex && ex < event.latest, "{event:?}");
                assert_abs_diff_eq!(
                    event.present_value,
                    amount * (-rate * ex).exp(),
                    epsilon = 3. * chain.tick
                );
            }
        }
    }
    Ok(())
}

#[test]
fn inverted_funding_after_one_payment_does_not_create_more_cash() -> unfold_core::Result<()> {
    let steps = [32, 64, 96, 128, 160, 200, 400, 600, 800];
    let integral = |t: f64| 0.02 * t + 0.06 * t.min(0.25);
    for q in [0., 0.02] {
        let mut chain = spot_book_with_rates(
            &steps,
            &[(48, 0.65)],
            q,
            |s, t| (integral(t) - integral(s)) / (t - s),
            |_| 100.,
        );
        chain.spot_ref = Some(100.);
        for supplied in [false, true] {
            if supplied {
                chain.rate_curve = chain
                    .expiries
                    .iter()
                    .map(|e| RatePoint::new(e.maturity, integral(e.maturity) / e.maturity))
                    .collect();
            }
            let fit = unfold(&chain)?;
            check_confidence(&fit);
            let events = fit.surface.carry().dividends().unwrap();
            assert_eq!(events.len(), 1, "{events:?}");
            let ex = 48. * DT;
            assert!(
                events[0].earliest < ex && ex < events[0].latest,
                "{events:?}"
            );
            assert_abs_diff_eq!(
                events[0].present_value,
                0.65 * (-integral(ex)).exp(),
                epsilon = 2. * chain.tick
            );
            let quotes = fit.diagnostics.quote_fit;
            assert!(quotes.max_outside_ticks <= 1., "{quotes:?}");
            let confidence = &fit.diagnostics.confidence;
            assert!(
                !confidence
                    .reasons
                    .contains(&ConfidenceReason::RateDisagreement),
                "{confidence:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn a_funding_cut_after_two_payments_does_not_create_later_cash() -> unfold_core::Result<()> {
    let payments = [(140, 0.50), (200, 0.50)];
    let integral = |t: f64| 0.02 * t + 0.06 * t.min(0.50);
    let mut chain = funding_book(&YEAR, &payments, integral);
    widen(&mut chain, 0.02);
    let fit = unfold(&chain)?;
    check_confidence(&fit);
    let quotes = fit.diagnostics.quote_fit;
    assert!(quotes.max_outside_ticks <= 1., "{quotes:?}");
    let carry = fit.surface.carry();
    let events = carry.dividends().unwrap();
    assert_eq!(events.len(), payments.len(), "{events:?}");
    for (event, (step, amount)) in events.iter().zip(payments) {
        let ex = step as f64 * DT;
        assert!(event.earliest < ex && ex < event.latest, "{event:?}");
        assert_abs_diff_eq!(
            event.present_value,
            amount * (-integral(ex)).exp(),
            epsilon = 2. * chain.tick
        );
    }
    for (&t, &r) in carry.maturities().iter().zip(carry.zero_rates().unwrap()) {
        assert_abs_diff_eq!(r, integral(t) / t, epsilon = 0.001);
    }
    Ok(())
}

#[test]
fn steep_funding_preserves_the_first_cash_window() -> unfold_core::Result<()> {
    let rate = |t: f64| 0.01 + 0.035 * t;
    for steps in [[500, 700, 1000], [120, 1000, 1400]] {
        let payments = steps.map(|step| (step, 0.80));
        let mut chain = funding_book(&TWO_YEARS, &payments, |t| rate(t) * t);
        widen(&mut chain, 0.02);
        let fit = unfold(&chain)?;
        check_confidence(&fit);
        let quotes = fit.diagnostics.quote_fit;
        assert!(quotes.max_outside_ticks <= 1., "{steps:?} {quotes:?}");
        let carry = fit.surface.carry();
        let events = carry.dividends().unwrap();
        // Rising financing can mask the later payments in long windows.
        // The first payment is supported and every published window must be real.
        assert!(!events.is_empty(), "{steps:?} {events:?}");
        let first = steps[0] as f64 * DT;
        assert!(
            events[0].earliest < first && first < events[0].latest,
            "{steps:?} {events:?}"
        );
        assert_abs_diff_eq!(
            events[0].present_value,
            0.80 * (-rate(first) * first).exp(),
            epsilon = 0.10
        );
        for event in events {
            assert!(
                steps.iter().any(|&step| {
                    let ex = step as f64 * DT;
                    event.earliest < ex && ex < event.latest
                }),
                "{steps:?} {event:?}"
            );
        }
        for (&t, &r) in carry
            .maturities()
            .iter()
            .zip(carry.zero_rates().unwrap())
            .take_while(|(t, _)| **t <= 0.50)
        {
            assert_abs_diff_eq!(r, rate(t), epsilon = 0.0025);
        }
    }
    Ok(())
}

#[test]
fn rising_rates_with_recurring_payments_resist_reference_mismatch() -> unfold_core::Result<()> {
    let rate = |t| 0.01 + 0.035 * t;
    let payments = [(120, 0.80), (500, 0.80), (1000, 0.80)];
    let mut chain = spot_book_with_rates(&TWO_YEARS, &payments, 0., |s, t| rate(s + t), |_| 100.);
    chain.spot_ref = Some(100.);
    widen(&mut chain, 0.04);
    let exact = chain
        .expiries
        .iter()
        .map(|e| RatePoint::new(e.maturity, rate(e.maturity)))
        .collect();
    for reference in [
        exact,
        vec![RatePoint::new(1., 0.04)],
        vec![RatePoint::new(1., 0.10)],
        vec![],
    ] {
        chain.rate_curve = reference;
        let fit = unfold(&chain)?;
        check_confidence(&fit);
        let carry = fit.surface.carry();
        let events = carry.dividends().unwrap();
        // The first two payments have supported expiry windows. A third
        // falls in the six-month gap where rising funding masks the drop.
        assert!((2..=3).contains(&events.len()), "{events:?}");
        for (event, (step, amount)) in events.iter().zip(payments) {
            let ex = step as f64 * DT;
            assert!(event.earliest < ex && ex < event.latest, "{event:?}");
            assert_abs_diff_eq!(
                event.present_value,
                amount * (-rate(ex) * ex).exp(),
                epsilon = 0.10
            );
        }
        let quotes = fit.diagnostics.quote_fit;
        assert!(quotes.max_outside_ticks <= 1., "{quotes:?}");
        let rates = carry.zero_rates().unwrap();
        assert_abs_diff_eq!(*rates.last().unwrap(), rate(2.), epsilon = 0.0025);
        if chain.rate_curve.len() == TWO_YEARS.len() {
            for (t, r) in carry.maturities().iter().zip(rates) {
                assert_abs_diff_eq!(*r, rate(*t), epsilon = 0.0025);
            }
        }
    }
    Ok(())
}

#[test]
fn unanchored_cash_and_yield_converge_with_stale_funding() -> unfold_core::Result<()> {
    let payments = [(140, 0.65), (360, 0.65), (560, 0.65)];
    let mut chain = spot_book(&YEAR, &payments, 0.025);
    chain.rate_curve = vec![RatePoint::new(1., 0.10)];
    widen(&mut chain, 0.05);
    let fit = unfold(&chain)?;
    check_confidence(&fit);
    let events = fit.surface.carry().dividends().unwrap();
    assert_eq!(events.len(), payments.len(), "{events:?}");
    let quotes = fit.diagnostics.quote_fit;
    assert!(quotes.max_outside_ticks <= 1., "{quotes:?}");
    Ok(())
}

#[test]
fn late_growth_does_not_erase_earlier_payments() -> unfold_core::Result<()> {
    let payments = [60, 120, 200, 320, 500, 700, 1000, 1400].map(|step| (step, 0.65));
    let mut chain = funding_book(&TWO_YEARS, &payments, |t| 0.06 * t);
    widen(&mut chain, 0.02);
    let fit = unfold(&chain)?;
    check_confidence(&fit);
    // In the longer back windows, interest alone exceeds the payment.
    // Those windows cannot establish the drift before the first four drops.
    let events = fit.surface.carry().dividends().unwrap();
    assert!(events.len() >= 4, "{events:?}");
    for (event, (step, cash)) in events[..4].iter().zip(payments) {
        let ex = step as f64 * DT;
        assert!(
            event.earliest < ex && ex < event.latest,
            "{event:?} at {ex}"
        );
        assert_abs_diff_eq!(
            event.present_value,
            cash * (-0.06 * ex).exp(),
            epsilon = 0.12
        );
    }
    let quotes = fit.diagnostics.quote_fit;
    assert!(quotes.max_outside_ticks <= 1., "{quotes:?}");
    Ok(())
}

#[test]
fn funding_cut_preserves_a_late_declared_or_inferred_payment() -> unfold_core::Result<()> {
    let integral = |t: f64| 0.02 * t + 0.06 * t.min(0.25);
    let ex = 700. * DT;
    for supplied in [false, true] {
        let mut chain = funding_book(&YEAR, &[(700, 1.20)], integral);
        widen(&mut chain, 0.02);
        if !supplied {
            chain.rate_curve.clear();
        }
        for declared in [false, true] {
            if declared {
                chain.declared_dividends = vec![DeclaredDividend::cash(ex, 1.20)];
            }
            let fit = unfold(&chain)?;
            check_confidence(&fit);
            let events = fit.surface.carry().dividends().unwrap();
            assert_eq!(events.len(), 1, "{events:?}");
            assert!(
                events[0].earliest <= ex && ex <= events[0].latest,
                "{events:?}"
            );
            assert_abs_diff_eq!(
                events[0].present_value,
                1.20 * (-integral(ex)).exp(),
                epsilon = 0.04
            );
            let quotes = fit.diagnostics.quote_fit;
            assert!(quotes.max_outside_ticks <= 1., "{quotes:?}");
        }
    }
    Ok(())
}

#[test]
fn declining_funding_preserves_recurring_cash_through_maturity() -> unfold_core::Result<()> {
    let integral = |t: f64| 0.038 * t + 0.006 * t.min(0.50) + 0.010 * t.min(0.25);
    let payments = [140, 360, 500, 700].map(|step| (step, 0.45));
    for supplied in [false, true] {
        let mut chain = funding_book(&YEAR, &payments, integral);
        widen(&mut chain, 0.02);
        if !supplied {
            chain.rate_curve.clear();
        }
        let fit = unfold(&chain)?;
        check_confidence(&fit);
        let events = fit.surface.carry().dividends().unwrap();
        assert_eq!(events.len(), payments.len(), "{events:?}");
        for (event, (step, cash)) in events.iter().zip(payments) {
            let ex = step as f64 * DT;
            assert!(
                event.earliest < ex && ex < event.latest,
                "{event:?} at {ex}"
            );
            assert_abs_diff_eq!(
                event.present_value,
                cash * (-integral(ex)).exp(),
                epsilon = 0.04
            );
        }
        let quotes = fit.diagnostics.quote_fit;
        assert!(quotes.max_outside_ticks <= 1., "{quotes:?}");
    }
    Ok(())
}

#[test]
fn wide_quotes_preserve_a_single_payment_and_smooth_yield() -> unfold_core::Result<()> {
    let steps = [80, 160, 240, 320, 400, 480, 560, 640, 720, 800];
    let (step, amount) = (360, 0.65);
    let rate = 0.05;
    let yield_rate = 0.02;
    let mut chain = spot_book_at_rate(&steps, &[(step, amount)], yield_rate, rate);
    chain.spot_ref = Some(100.);
    chain.rate_curve = vec![RatePoint::new(1., rate)];
    widen(&mut chain, 0.20);
    let fit = unfold(&chain)?;
    check_confidence(&fit);
    let carry = fit.surface.carry();
    let events = carry.dividends().unwrap();
    assert_eq!(events.len(), 1, "{events:?}");
    let event = &events[0];
    let ex = step as f64 * DT;
    assert!(event.earliest < ex && ex < event.latest, "{event:?}");
    assert_abs_diff_eq!(
        event.present_value,
        amount * (-rate * ex).exp(),
        epsilon = 5. * chain.tick
    );

    // Remove the escrowed cash before the payment. At constant yield the
    // remaining stock value decays exponentially across the entire term.
    let prepaid = carry.prepaid_forwards().unwrap();
    let decay = (-yield_rate * steps[0] as f64 * DT).exp();
    let pv = event.present_value;
    let mut previous = 100. - pv;
    for (j, &expiry) in steps.iter().enumerate() {
        let stock = prepaid[j] - if expiry < step { pv } else { 0. };
        assert_abs_diff_eq!(stock, previous * decay, epsilon = 3. * chain.tick);
        previous = stock;
    }
    Ok(())
}

#[test]
fn widening_spreads_preserves_funding_with_both_cash_and_yield() -> unfold_core::Result<()> {
    let payments = [140, 360, 500].map(|step| (step, 0.65));
    for spread in [0.12, 0.13, 0.15, 0.20, 0.25] {
        let mut chain = spot_book_at_rate(&YEAR, &payments, 0.02, 0.05);
        chain.spot_ref = Some(100.);
        chain.rate_curve = vec![RatePoint::new(1., 0.05)];
        widen(&mut chain, spread);
        let fit = unfold(&chain)?;
        check_confidence(&fit);
        let carry = fit.surface.carry();
        let events = carry.dividends().unwrap();
        assert_eq!(events.len(), payments.len(), "{spread}: {events:?}");
        for &rate in carry.zero_rates().unwrap() {
            assert_abs_diff_eq!(rate, 0.05, epsilon = 0.004);
        }
        let quotes = fit.diagnostics.quote_fit;
        assert!(quotes.max_outside_ticks <= 1., "{spread}: {quotes:?}");
    }
    Ok(())
}

#[test]
fn stale_funding_cannot_displace_cash_across_the_spread_boundary() -> unfold_core::Result<()> {
    let payments = [140, 360, 500].map(|step| (step, 0.65));
    for q in [0., 0.02] {
        for spread in [0.12, 0.13, 0.15, 0.20] {
            let mut chain = spot_book_at_rate(&YEAR, &payments, q, 0.05);
            chain.spot_ref = Some(100.);
            widen(&mut chain, spread);
            for stale in [0.07, 0.08, 0.10] {
                chain.rate_curve = vec![RatePoint::new(1., stale)];
                let fit = unfold(&chain)?;
                assert_audit_passed(&fit);
                let case = (q, spread, stale);
                let quotes = fit.diagnostics.quote_fit;
                assert!(quotes.max_outside_ticks <= 1., "{case:?} {quotes:?}");
                let events = fit.surface.carry().dividends().unwrap();
                assert_eq!(events.len(), payments.len(), "{case:?} {events:?}");
                let confidence = &fit.diagnostics.confidence;
                assert_eq!(
                    confidence.level,
                    ConfidenceLevel::Investigate,
                    "{case:?} {confidence:?}"
                );
                assert!(
                    confidence
                        .reasons
                        .contains(&ConfidenceReason::RateDisagreement),
                    "{case:?} {confidence:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn smooth_funding_declines_with_wider_quotes_do_not_create_cash() -> unfold_core::Result<()> {
    // Apply the exponential decline to both the zero rate and the
    // instantaneous forward rate. Each function returns the rate integral.
    let curves: [fn(f64) -> f64; 4] = [
        |t| (0.06 - 0.02 * t) * t,
        |t| (0.07 - 0.03 * t) * t,
        |t| (0.02 + 0.06 * (-3. * t).exp()) * t,
        |t| 0.02 * t - 0.02 * (-3. * t).exp_m1(),
    ];
    for integral in curves {
        for spread in [0.06, 0.08, 0.10, 0.12] {
            let mut chain = funding_book(&YEAR, &[], integral);
            chain.rate_curve.clear();
            check_funding_mismatch(chain, spread)?;
        }
    }
    Ok(())
}

#[test]
fn a_cash_free_front_window_preserves_subsequent_payments() -> unfold_core::Result<()> {
    for (rate, cash, visible) in [(0.06, 0.65, 3), (0.05, 1., 4)] {
        let payments = [120, 200, 320, 500, 700, 1000].map(|step| (step, cash));
        let mut chain = funding_book(&TWO_YEARS, &payments, |t| rate * t);
        widen(&mut chain, 0.02);
        let fit = unfold(&chain)?;
        check_confidence(&fit);
        let carry = fit.surface.carry();
        let events = carry.dividends().unwrap();
        // Longer windows can hide cash under interest accrual.
        assert!(events.len() >= visible, "{rate} {events:?}");
        for (event, (step, amount)) in events[..visible].iter().zip(payments) {
            let ex = step as f64 * DT;
            assert!(
                event.earliest < ex && ex < event.latest,
                "{event:?} at {ex}"
            );
            assert_abs_diff_eq!(
                event.present_value,
                amount * (-rate * ex).exp(),
                epsilon = 0.08
            );
        }
        for &r in carry.zero_rates().unwrap() {
            assert_abs_diff_eq!(r, rate, epsilon = 0.004);
        }
        let quotes = fit.diagnostics.quote_fit;
        assert!(quotes.max_outside_ticks <= 1.5, "{rate} {quotes:?}");
    }
    Ok(())
}

#[test]
fn unpaired_back_expiries_retain_funding_and_fit_listed_rights() -> unfold_core::Result<()> {
    for (first, slope) in [(7, 0.), (8, 0.), (3, 0.), (3, 0.05)] {
        let rate = |t| if slope == 0. { 0.05 } else { 0.03 + slope * t };
        let mut chain = funding_book(&YEAR, &[], |t| rate(t) * t);
        widen(&mut chain, 0.02);
        for expiry in &mut chain.expiries[first..] {
            if first == 3 {
                expiry.quotes.retain(|q| q.kind != Put);
            } else {
                for put in expiry.quotes.iter_mut().filter(|q| q.kind == Put) {
                    put.bid = None;
                }
            }
        }
        let fit = unfold(&chain)?;
        check_confidence(&fit);
        let carry = fit.surface.carry();
        let events = carry.dividends().unwrap();
        assert!(events.is_empty(), "{first} {events:?}");
        for (&t, &r) in carry.maturities().iter().zip(carry.zero_rates().unwrap()) {
            assert_abs_diff_eq!(r, rate(t), epsilon = 0.004);
        }
        let quotes = fit.diagnostics.quote_fit;
        assert!(
            quotes.max_outside_ticks <= 1.5,
            "{first} {slope} {quotes:?}"
        );
    }

    let payments = [140, 360, 500].map(|step| (step, 0.65));
    let mut chain = funding_book(&YEAR, &payments, |t| 0.05 * t);
    widen(&mut chain, 0.02);
    chain.rate_curve = vec![RatePoint::new(1., 0.08)];
    for expiry in &mut chain.expiries[3..] {
        expiry.quotes.retain(|q| q.kind != Put);
    }
    let fit = unfold(&chain)?;
    check_confidence(&fit);
    let quotes = fit.diagnostics.quote_fit;
    assert!(quotes.max_outside_ticks <= 2.5, "{quotes:?}");
    // Only the front expiries have parity evidence against stale funding.
    for &r in &fit.surface.carry().zero_rates().unwrap()[..3] {
        assert_abs_diff_eq!(r, 0.05, epsilon = 0.004);
    }
    let reasons = &fit.diagnostics.confidence.reasons;
    assert!(
        reasons.contains(&ConfidenceReason::RateDisagreement),
        "{reasons:?}"
    );
    Ok(())
}
