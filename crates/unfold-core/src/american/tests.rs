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

//! American screening and pricing checks on fixture and tree-generated chains.

use std::fs;
use std::path::Path;

use approx::abs_diff_eq;
use approx::assert_abs_diff_eq;

use super::ExerciseTree;
use super::TreeInputs;
use super::TreeMarket;
use crate::ContractSpec;
use crate::ExerciseStyle::American;
use crate::ExpiryQuotes;
use crate::FitConfig;
use crate::OptionChain;
use crate::OptionKind;
use crate::PremiumStyle::Upfront;
use crate::Quote;
use crate::black::black_price;
use crate::carry::CashDividend;
use crate::carry::TreeSchedule;
use crate::market::CalibrationQuotes;
use crate::prices::ExercisePremiums;
use crate::unfold;
use crate::unfold_with;

/// Reconstruct the actual screen for each of the last two passes. The tree
/// uses the new carry with the previous (unrefined) surface's volatility.
fn check_screen(input: &OptionChain, kind: OptionKind, strike: f64) -> crate::Result<()> {
    let chain = input.prepare()?;
    let j = chain.expiries.len() - 1;
    let target = chain
        .expiry_rows()
        .nth(j)
        .unwrap()
        .find(|&i| {
            let row = &chain.rows[i];
            row.kind == kind && row.strike == strike
        })
        .unwrap();
    let mut config = FitConfig::default();
    config.spline.max_cal_refinements = 0;
    config.american.max_iterations = 1;
    let mut previous = unfold_with(input, &config)?.surface;
    for pass in 2..=3 {
        config.american.max_iterations = pass;
        let fit = unfold_with(input, &config)?;
        assert_eq!(fit.diagnostics.american_iterations, pass);
        assert!(fit.audit.unwrap().passed);
        let carry = fit.surface.carry();
        let market = TreeMarket::new(carry, &previous);
        let mut premiums = Vec::new();
        for (expiry, rows) in chain.expiry_rows().enumerate() {
            let tree = market.for_expiry(expiry, config.american.min_tree_steps);
            for i in rows {
                let row = &chain.rows[i];
                let iv = previous.exercise_iv(expiry, row.strike);
                premiums.push(tree.price(row.kind, row.strike, iv).premium());
            }
        }
        let quotes = CalibrationQuotes::new(&chain, carry, ExercisePremiums::Stripped(&premiums));
        assert!(kind.is_otm(strike / carry.f[j]));
        assert!(
            !quotes.outliers.rows.contains(&target),
            "pass {pass}: {kind:?} {strike}"
        );
        previous = fit.surface;
    }
    Ok(())
}

#[test]
fn dividend_put_survives_both_adjusted_screens() -> crate::Result<()> {
    #[derive(serde::Deserialize)]
    struct Fixture {
        input: OptionChain,
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join("syn_american_discrete_div.json");
    let data = fs::read(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let fixture: Fixture =
        serde_json::from_slice(&data).unwrap_or_else(|e| panic!("parse {path:?}: {e}"));
    check_screen(&fixture.input, OptionKind::Put, 104.1)
}

#[test]
fn american_calls_survive_mixed_chords_with_fitted_carry() -> crate::Result<()> {
    for (spec, q, start, step, tick, target) in [
        (
            ContractSpec::linear_futures(American, Upfront),
            0.05,
            95.0,
            0.25,
            0.0005,
            100.0,
        ),
        // The estimated spot forward is about 104.32 instead of 105.13.
        // C104 supports C105 even though the parity conversion of P104 does not.
        (
            ContractSpec::linear_spot(American),
            0.0,
            80.0,
            1.0,
            0.01,
            105.0,
        ),
    ] {
        let tree = TreeInputs {
            underlying: 100.0,
            forward: 100.0 * (0.05_f64 - q).exp(),
            maturity: 1.0,
            rate: 0.05,
            yield_rate: q,
            dividends: Vec::new(),
            schedule: None,
            variance_clock: None,
            steps: 600,
        }
        .prepare();
        let mut quotes = Vec::new();
        for i in 0..=40 {
            let k = start + step * f64::from(i);
            let bid = |kind| (tree.price(kind, k, 0.2).american / tick).floor() * tick;
            let call = bid(OptionKind::Call);
            let put = bid(OptionKind::Put);
            quotes.push(Quote::call(k, call, call + tick));
            quotes.push(Quote::put(k, put, put + tick));
        }
        let mut expiry = ExpiryQuotes::new(1.0, quotes);
        expiry.public_forward = spec.is_futures().then_some(100.0);
        let mut chain = OptionChain::new(spec, tick, vec![expiry]);
        chain.spot_ref = (!spec.is_futures()).then_some(100.0);
        check_screen(&chain, OptionKind::Call, target)?;

        if !spec.is_futures() {
            // Widen C104 until it overlaps parity-converted P104. Its unchanged
            // ask must still support C105 on both premium-adjusted passes.
            let c104 = chain.expiries[0]
                .quotes
                .iter()
                .position(|q| q.kind == OptionKind::Call && q.strike == 104.0)
                .unwrap();
            *chain.expiries[0].quotes[c104].bid.as_mut().unwrap() -= 0.10;
            check_screen(&chain, OptionKind::Call, target)?;

            // Losing the bid removes C104 from carry pairs but leaves its ask intact.
            chain.expiries[0].quotes[c104].bid = None;
            assert_eq!(chain.expiries[0].quotes[c104].ask, Some(8.48));
            check_screen(&chain, OptionKind::Call, target)?;
        }
    }
    Ok(())
}

/// Generate the same strike on both sides, widening the in-the-money leg.
fn quoted_pair(
    tree: &ExerciseTree,
    strike: f64,
    sigma: f64,
    tick: f64,
    otm_cap: f64,
    itm_half_spread: f64,
) -> [Quote; 2] {
    [OptionKind::Call, OptionKind::Put].map(|kind| {
        let price = tree.price(kind, strike, sigma).american;
        let otm = match kind {
            OptionKind::Call => strike >= tree.forward,
            OptionKind::Put => strike < tree.forward,
        };
        let half_spread = if otm {
            (0.015 * price).clamp(0.05, otm_cap)
        } else {
            itm_half_spread
        };
        let bid = (price - half_spread).max(tick);
        let ask = price + half_spread;
        match kind {
            OptionKind::Call => Quote::call(strike, bid, ask),
            OptionKind::Put => Quote::put(strike, bid, ask),
        }
    })
}

#[test]
fn test_american_deep_itm_put_no_calendar_ratchet() -> crate::Result<()> {
    let s0 = 100.0_f64;
    let r = 0.05_f64;
    let q = 0.008_f64;
    let tick = 0.01_f64;

    // Two long-dated expiries with downward equity skew and overlapping deep-ITM puts (K > 1.1*F).
    // Freezing exercise premiums on deep-ITM puts in the calendar constraints creates a ratchet
    // pushing far-expiry OTM calls far above their market asks.
    let expiries = [
        ("2027-09-30", 0.80_f64, 0.16_f64),
        ("2029-01-19", 2.10_f64, 0.18_f64),
    ];
    let mut groups = Vec::new();
    for (exp, t, atm_vol) in expiries {
        let mut quotes = Vec::new();
        let f = s0 * ((r - q) * t).exp();
        let tree = TreeInputs {
            underlying: s0,
            forward: f,
            maturity: t,
            rate: r,
            yield_rate: q,
            dividends: Vec::new(),
            schedule: None,
            variance_clock: None,
            steps: 120,
        }
        .prepare();
        for ki in (75..=145).step_by(5) {
            let k = ki as f64;
            let lk = (k / f).ln();
            let sigma = (atm_vol - 0.18 * lk + 0.06 * lk * lk).clamp(0.11, 0.45);
            quotes.extend(quoted_pair(&tree, k, sigma, tick, 0.40, 0.50));
        }
        let mut expiry = ExpiryQuotes::new(t, quotes);
        expiry.label = Some(exp.into());
        groups.push(expiry);
    }
    let mut chain = OptionChain::new(ContractSpec::linear_spot(American), tick, groups);
    chain.spot_ref = Some(s0);

    let out = unfold(&chain)?;
    let audit = out.audit.as_ref().expect("audit report");
    assert!(audit.passed, "audit failed: {audit:?}");
    let calendar = audit.american_calendar.as_ref().expect("American calendar");
    assert_eq!((calendar.checked_pairs, calendar.total_pairs), (1, 1));
    assert_eq!(calendar.comparisons, 30); // 15 strikes, both calls and puts.
    assert_eq!(calendar.passed, Some(true));

    // Far-expiry OTM calls at K=120..140 must not be ratcheted above their market asks.
    let surf = &out.surface;
    let j = 1usize;
    let far_calls: Vec<&Quote> = chain.expiries[j]
        .quotes
        .iter()
        .filter(|row| row.kind == OptionKind::Call && row.strike >= 120.0 && row.strike <= 140.0)
        .collect();
    let contracts: Vec<_> = far_calls.iter().map(|row| (row.kind, row.strike)).collect();
    let model_px = surf
        .expiry(j)
        .expect("second fitted expiry")
        .prices(&contracts)?;
    for (row, px) in far_calls.iter().zip(model_px) {
        let ask = row
            .ask
            .expect("synthetic quotes have both a bid and an ask");
        let overshoot = (px - ask).max(0.0);
        assert!(
            overshoot <= 0.05,
            "K={} call ratcheted above ask: model={px:.3} > ask={ask:.3} (overshoot={overshoot:.3})",
            row.strike
        );
    }
    Ok(())
}

#[test]
fn test_american_long_itm_put_immune_to_short_wing_skew() -> crate::Result<()> {
    let s0 = 350.0_f64;
    let r = 0.05_f64;
    let q = 0.003_f64;
    let tick = 0.01_f64;

    // Short-dated expiries carry steep right-wing call skew (like a bullion/commodity ETF),
    // while the 2Y expiry has a nearly flat ~25% smile. A fixed-strike variance clock would
    // feed the short-dated far-wing IV (~60%) into the front of the 2Y tree, inflating deep-ITM
    // American puts above their market ask. An ATM variance clock limits that distortion.
    let expiries = [
        ("2026-12-24", 0.04_f64, 0.26_f64, 1.30_f64),
        ("2027-01-22", 0.12_f64, 0.26_f64, 0.70_f64),
        ("2027-06-18", 0.52_f64, 0.25_f64, 0.20_f64),
        ("2029-01-19", 2.10_f64, 0.25_f64, 0.03_f64),
    ];
    let mut groups = Vec::new();
    for (exp, t, atm_vol, right_skew) in expiries {
        let mut quotes = Vec::new();
        let f = s0 * ((r - q) * t).exp();
        let tree = TreeInputs {
            underlying: s0,
            forward: f,
            maturity: t,
            rate: r,
            yield_rate: q,
            dividends: Vec::new(),
            schedule: None,
            variance_clock: None,
            steps: 150,
        }
        .prepare();
        for ki in (280..=490).step_by(10) {
            let k = ki as f64;
            let lk = (k / f).ln();
            let sigma = (atm_vol + right_skew * lk.max(0.0) + 0.12 * lk * lk).clamp(0.18, 0.75);
            quotes.extend(quoted_pair(&tree, k, sigma, tick, 0.50, 1.00));
        }
        let mut expiry = ExpiryQuotes::new(t, quotes);
        expiry.label = Some(exp.into());
        groups.push(expiry);
    }
    let mut chain = OptionChain::new(ContractSpec::linear_spot(American), tick, groups);
    chain.spot_ref = Some(s0);

    let out = unfold(&chain)?;
    let audit = out.audit.as_ref().expect("audit report");
    assert!(audit.passed, "audit failed: {audit:?}");

    let surf = &out.surface;
    let j = expiries.len() - 1;
    let deep_puts: Vec<&Quote> = chain.expiries[j]
        .quotes
        .iter()
        .filter(|row| row.kind == OptionKind::Put && row.strike >= 440.0)
        .collect();
    let contracts: Vec<_> = deep_puts.iter().map(|row| (row.kind, row.strike)).collect();
    let model_px = surf
        .expiry(j)
        .expect("last fitted expiry")
        .pricer()
        .with_min_tree_steps(150)?
        .prices(&contracts)?;
    for (row, px) in deep_puts.iter().zip(model_px) {
        let ask = row
            .ask
            .expect("synthetic quotes have both a bid and an ask");
        let overshoot = (px - ask).max(0.0);
        assert!(
            overshoot <= 0.15,
            "K={} deep-ITM put inflated above ask: model={px:.3} > ask={ask:.3} (overshoot={overshoot:.3})",
            row.strike
        );
    }
    Ok(())
}

const TREE_SPOT: f64 = 100.0;

#[test]
fn escrow_and_exercise_use_the_same_cash_flows() {
    let tree = dividend_tree(&[(0.25, 2.0), (0.60, 3.0)], 0.05, None);
    let discount = |t: f64| (-0.05 * t).exp();
    let escrow = 100.0 - 2.0 * discount(0.25) - 3.0 * discount(0.60);

    // The deep call exercises before the first drop, the put after the last.
    let call = tree.price(OptionKind::Call, 60.0, 0.01).american;
    let put = tree.price(OptionKind::Put, 130.0, 0.01).american;
    assert_abs_diff_eq!(call, 100.0 - 60.0 * discount(0.25), epsilon = 1e-8);
    assert_abs_diff_eq!(put, 130.0 * discount(0.60) - escrow, epsilon = 1e-8);
}

#[test]
fn equal_variance_steps_need_not_take_equal_calendar_time() {
    let times = [0.0, 0.25, 1.0];
    let variances = [0.0, 0.02, 0.04];
    let put = |tree: ExerciseTree| tree.price(OptionKind::Put, 100.0, 0.2);
    let uniform = put(dividend_tree(&[], 0.05, None));
    let early = put(dividend_tree(&[], 0.05, Some((&times, &variances))));
    assert!(early.premium().value() > uniform.premium().value() + 0.01);

    // Move the half-variance date to midyear, carrying the discount curve
    // with it. Even the shorter final interval must spend one step's variance.
    let stretched = [0.0, 0.5, 1.0];
    let log_discounts = times.iter().map(|t| -0.05 * t).collect();
    let schedule = TreeSchedule::zero_yield_for_test(&stretched, log_discounts, TREE_SPOT);
    let rescaled = put(spot_tree(&[], &schedule, Some((&stretched, &variances)), 4));
    assert_abs_diff_eq!(early.american, rescaled.american, epsilon = 1e-10);
}

fn dividend_tree(
    payments: &[(f64, f64)],
    rate: f64,
    variance_clock: Option<(&[f64], &[f64])>,
) -> ExerciseTree {
    let times = variance_clock.map_or(&[0.0, 1.0][..], |(times, _)| times);
    let log_discounts = times.iter().map(|t| -rate * t).collect();
    let schedule = TreeSchedule::zero_yield_for_test(times, log_discounts, TREE_SPOT);
    spot_tree(payments, &schedule, variance_clock, 4)
}

fn spot_tree(
    payments: &[(f64, f64)],
    schedule: &TreeSchedule<'_>,
    variance_clock: Option<(&[f64], &[f64])>,
    steps: usize,
) -> ExerciseTree {
    let pv: f64 = payments
        .iter()
        .map(|&(t, cash)| cash * schedule.discount(t))
        .sum();
    let discount = schedule.discount(1.0);
    TreeInputs {
        underlying: TREE_SPOT,
        forward: (TREE_SPOT - pv) / discount,
        maturity: 1.0,
        rate: -discount.ln(),
        yield_rate: 0.0,
        dividends: payments
            .iter()
            .map(|&(time, amount)| CashDividend { time, amount })
            .collect(),
        schedule: Some(schedule),
        variance_clock,
        steps,
    }
    .prepare()
}

#[test]
fn node_exercise_captures_the_entire_drop_on_both_clocks() {
    let clock = Some((&[0.0, 0.25, 1.0][..], &[0.0, 0.02, 0.04][..]));
    // Include the node that starts analytic continuation.
    for (clock, time) in [(None, 0.25), (None, 0.75), (clock, 0.125), (clock, 0.625)] {
        for offset in [-5e-13, 0.0, 5e-13] {
            let tree = dividend_tree(&[(time + offset, 20.0)], 0.1, clock);

            // At low volatility both strikes exercise in every state at the
            // jump. The call receives the dividend, the put delivers ex-cash.
            let discount = (-0.1 * time).exp();
            let call = tree.price(OptionKind::Call, 60.0, 0.01).american;
            let put = tree.price(OptionKind::Put, 130.0, 0.01).american;
            assert!(
                abs_diff_eq!(call, 100.0 - 60.0 * discount, epsilon = 1e-8),
                "{time}: {call}"
            );
            assert!(
                abs_diff_eq!(put, 150.0 * discount - 100.0, epsilon = 1e-8),
                "{time}: {put}"
            );
        }
    }
}

#[test]
fn coincident_dividends_price_as_one_payment() {
    for (a, b) in [(0.25 - 5e-13, 0.25 + 5e-13), (0.41, 0.41)] {
        for rate in [0.0, 0.05] {
            let split = dividend_tree(&[(a, 8.0), (b, 12.0), (0.6, 2.0)], rate, None);
            let combined = dividend_tree(&[(a, 20.0), (0.6, 2.0)], rate, None);
            for kind in [OptionKind::Call, OptionKind::Put] {
                for strike in [80.0, 100.0, 110.0] {
                    let price = |tree: &ExerciseTree| tree.price(kind, strike, 0.3).american;
                    assert!(
                        abs_diff_eq!(price(&split), price(&combined), epsilon = 1e-10),
                        "t={a}, r={rate}, {kind:?} K={strike}"
                    );
                }
            }
        }
    }
}

#[test]
fn late_dividend_prices_respect_parity_and_converge() {
    let payments = [(0.8, 8.0), (0.9, 12.0)];
    let rate = 0.1;
    let schedule = TreeSchedule::zero_yield_for_test(&[0.0, 1.0], vec![0.0, -rate], TREE_SPOT);
    let trees = [4, 200, 400].map(|steps| spot_tree(&payments, &schedule, None, steps));
    let discount = |t: f64| (-rate * t).exp();
    let escrow = TREE_SPOT - 8.0 * discount(0.8) - 12.0 * discount(0.9);
    let forward = escrow / discount(1.0);

    // At low volatility the deep call captures both dividends and the put
    // exercises after the last drop. Escrow uses the original payment dates.
    let expected_call = TREE_SPOT - 60.0 * discount(0.8);
    let expected_put = 130.0 * discount(0.9) - escrow;
    let [(call, put), fine, finer] = trees.each_ref().map(|tree| {
        let call = tree.price(OptionKind::Call, 60.0, 0.01).american;
        let put = tree.price(OptionKind::Put, 130.0, 0.01).american;
        (call, put)
    });
    for (call, put) in [fine, finer] {
        assert_abs_diff_eq!(call, expected_call, epsilon = 1e-8);
        assert_abs_diff_eq!(put, expected_put, epsilon = 1e-8);
    }

    // Allow errors in either direction up to the simple interest on the
    // strike between the start of the last quarter and the exercise date.
    let budget = |strike: f64, time: f64| strike * rate * (time - 0.75);
    assert_abs_diff_eq!(call, expected_call, epsilon = budget(60.0, 0.8));
    assert_abs_diff_eq!(put, expected_put, epsilon = budget(130.0, 0.9));

    // Both deep puts exercise just after the last drop. Their spread gives
    // the exercise discount even if the tree moves that date. At expiry the
    // supplied forward alone would reproduce the correct escrow.
    let higher_put = trees[0].price(OptionKind::Put, 150.0, 0.01).american;
    let exercise_discount = (higher_put - put) / (150.0 - 130.0);
    assert!(
        exercise_discount - discount(1.0) > 1e-8,
        "{exercise_discount}"
    );
    let implied_escrow = 130.0 * exercise_discount - put;
    assert_abs_diff_eq!(implied_escrow, escrow, epsilon = 1e-8);

    for strike in [90.0, 110.0] {
        let [coarse, fine, finer] = trees.each_ref().map(|tree| {
            let price = |kind| {
                let p = tree.price(kind, strike, 0.3);
                let european = black_price(kind, forward, strike, 1.0, 0.3, discount(1.0));
                assert!(p.american + 1e-10 >= european);
                assert!(p.american >= kind.intrinsic(TREE_SPOT, strike));
                (p.american, p.american - p.premium().value())
            };
            let (call, european_call) = price(OptionKind::Call);
            let (put, european_put) = price(OptionKind::Put);
            let parity = escrow - strike * discount(1.0);
            assert_abs_diff_eq!(european_call - european_put, parity, epsilon = 1e-10);
            [call, put]
        });
        let tolerance = budget(strike, 0.9);
        assert!(
            abs_diff_eq!(coarse, fine, epsilon = tolerance),
            "K={strike}: coarse={coarse:?}, fine={fine:?}"
        );
        assert!(
            abs_diff_eq!(fine, finer, epsilon = 0.02),
            "K={strike}: fine={fine:?}, finer={finer:?}"
        );
    }
}

#[test]
fn distinct_off_grid_dates_remain_separate_around_a_node() {
    let day = 1.0 / 365.0;
    let schedule = TreeSchedule::zero_yield_for_test(&[0.0, 1.0], vec![0.0, -0.05], TREE_SPOT);
    let tree = |payments: &[(f64, f64)]| spot_tree(payments, &schedule, None, 100);
    let split = tree(&[(0.25 - day, 4.0), (0.25 + day, 4.0)]);
    let combined = tree(&[(0.25, 8.0)]);
    // Splitting the payment advances call exercise and delays put exercise
    // by one day. Bound the lost interest by discounting to maturity and today.
    for (kind, strike) in [(OptionKind::Call, 60.0), (OptionKind::Put, 130.0)] {
        let price = |tree: &ExerciseTree| tree.price(kind, strike, 0.01).american;
        let loss = price(&combined) - price(&split);
        let interest = strike * 0.05 * day;
        assert!((interest * (-0.05_f64).exp()..interest).contains(&loss));
    }
}

#[test]
fn ordinary_off_grid_exercise_uses_partial_step_carry() {
    let tree = dividend_tree(&[(0.4, 20.0)], 0.1, None);
    let call = tree.price(OptionKind::Call, 60.0, 0.01).american;
    let put = tree.price(OptionKind::Put, 130.0, 0.01).american;
    let discount = (-0.04_f64).exp();
    assert_abs_diff_eq!(call, 100.0 - 60.0 * discount, epsilon = 1e-8);
    assert_abs_diff_eq!(put, 150.0 * discount - 100.0, epsilon = 1e-8);

    let plain = dividend_tree(&[], 0.1, None);
    assert!(plain.price(OptionKind::Call, 100.0, 0.2).premium().value() < 1e-10);
}
