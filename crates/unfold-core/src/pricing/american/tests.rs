// Copyright 2027 Everett Labs Developers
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

//! American pricing checks on tree-generated chains.

mod tangent;

use std::array;
use std::f64::consts::TAU;

use approx::abs_diff_eq;
use approx::assert_abs_diff_eq;
use unfold_pricing::american::CashDividend;
use unfold_pricing::american::DriftModel;
use unfold_pricing::american::ExerciseTree;
use unfold_pricing::american::TreeInputs;
use unfold_pricing::black::normalized_call_from_w;

use crate::CarryQuery;
use crate::ContractSpec;
use crate::DividendPolicy;
use crate::ExerciseStyle::American;
use crate::ExpiryQuotes;
use crate::FitConfig;
use crate::OptionChain;
use crate::OptionKind;
use crate::PremiumStyle::Upfront;
use crate::Quote;
use crate::Surface;
use crate::calibrate::AmericanSolver;
use crate::ir::carry::Carry;
use crate::ir::spline::CallSpline;
use crate::parity::CarryConfig;
use crate::parity::ParitySolver;
use crate::pricing::american::TreeMarket;
use crate::pricing::american::cash_flows_before;
use crate::pricing::american::tree_dividends;
use crate::pricing::american::tree_schedule;
use crate::pricing::black::black_price;
use crate::pricing::carry::published_dividend_schedule;
use crate::pricing::clock::ExerciseGridMode;
use crate::pricing::clock::ExerciseGridMode::Refined;
use crate::pricing::clock::ExerciseGridMode::Uniform;
use crate::query::carry::interpolate;
use crate::query::carry::interpolate_with;
use crate::support::testing::carry_row;
use crate::support::testing::load_fixture;
use crate::support::testing::test_carry;
use crate::unfold;
use crate::unfold_with;

const NEAR: f64 = 0.25;
const FAR: f64 = 1.0;
const VARIANCE: f64 = 0.20;

fn pricing_tree(
    surface: &Surface,
    index: usize,
    min_tree_steps: usize,
    mode: ExerciseGridMode,
) -> ExerciseTree {
    let mut pricing = *surface.view();
    pricing.min_tree_steps = min_tree_steps;
    pricing.mode = mode;
    TreeMarket::pricing_tree(pricing, index)
}

fn delivery_carry<const N: usize>(forward: f64, times: [f64; N], discounts: [f64; N]) -> Carry {
    let rows = times
        .into_iter()
        .zip(discounts)
        .map(|(t, d)| {
            let mut row = carry_row(t, forward, d, None, None);
            row.delivery = Some("A");
            row
        })
        .collect::<Vec<_>>();
    test_carry(ContractSpec::linear_futures(American, Upfront), None, &rows).unwrap()
}

fn futures_surface(near_rate: f64, far_rate: f64, increment: f64) -> Surface {
    fixed_delivery(
        [NEAR, FAR],
        [near_rate, far_rate],
        [VARIANCE, VARIANCE + increment],
    )
}

fn uniform_curve(w: f64) -> CallSpline {
    // Uniform density on [1-h, 1+h] gives an ATM call of h/4.
    let h = 4.0 * normalized_call_from_w(1.0, w);
    CallSpline::from_pieces(
        vec![1.0 - h, 1.0 + h],
        vec![[h, -2.0 * h, h, 0.0]],
        0.0,
        0.0,
        2.0,
        4.0,
    )
}

fn fixed_delivery<const N: usize>(
    times: [f64; N],
    rates: [f64; N],
    variances: [f64; N],
) -> Surface {
    let spec = ContractSpec::linear_futures(American, Upfront);
    let books = times.map(|t| {
        let mut book = ExpiryQuotes::new(t, vec![Quote::call(100., 17., 18.)]);
        book.public_forward = Some(100.);
        book.delivery = Some("A".into());
        book
    });
    let chain = OptionChain::new(spec, 0.01, books.into());
    let curves = variances.map(uniform_curve);
    let discounts = array::from_fn(|i| (-rates[i] * times[i]).exp());
    Surface::from_test_curves(&chain, curves.into(), 1e-9)
        .with_carry(delivery_carry(100., times, discounts))
}

// With no further variance and positive interest after the near date,
// all remaining time value is realized by exercising no later than NEAR.
fn near_binomial(kind: OptionKind, rate: f64, n: usize) -> f64 {
    let up = (VARIANCE / n as f64).sqrt().exp();
    let p = 1.0 / (1.0 + up);
    let discount = (-rate * NEAR / n as f64).exp();
    let mut values = vec![0.0; n + 2];
    for level in (0..=n).rev() {
        let mut f = 100.0 * up.powi(-(level as i32));
        for j in 0..=level {
            let hold = discount * (p * values[j + 1] + (1.0 - p) * values[j]);
            values[j] = hold.max(kind.intrinsic(f, 100.0));
            f *= up * up;
        }
    }
    values[0]
}

fn check_flat_calendar(near_rate: f64) {
    let surface = futures_surface(near_rate, 0.05, 0.0);
    for kind in [OptionKind::Call, OptionKind::Put] {
        let reference =
            near_binomial(kind, near_rate, 4096).midpoint(near_binomial(kind, near_rate, 4097));
        for steps in [75, 200, 201] {
            for refine in [Uniform, Refined] {
                let [near, far] = [0, 1].map(|j| {
                    let tree = pricing_tree(&surface, j, steps, refine);
                    tree.price(kind.pricing(), 100., (VARIANCE / tree.maturity).sqrt())
                        .american
                });
                let context = format!(
                    "{kind:?} rate={near_rate} steps={steps} refined={refine:?} near={near} far={far} reference={reference}"
                );
                assert!(far >= near, "{context}");
                assert!(abs_diff_eq!(near, reference, epsilon = 0.01), "{context}");
                assert!(abs_diff_eq!(far, reference, epsilon = 0.01), "{context}");
            }
        }
    }
}

#[test]
fn rising_rates_preserve_the_near_futures_exercise_right() {
    check_flat_calendar(0.0);
}

#[test]
fn flat_rates_preserve_futures_prices_when_variance_stops() {
    check_flat_calendar(0.05);
}

#[test]
fn futures_exercise_survives_both_sides_of_the_final_step() {
    // At 200 steps a coarse interval spends about 0.001 variance.
    for increment in [0.0001, 0.0015] {
        let surface = futures_surface(0.05, 0.14, increment);
        let near = pricing_tree(&surface, 0, 200, Refined);
        let far = pricing_tree(&surface, 1, 200, Refined);
        for kind in [OptionKind::Call, OptionKind::Put] {
            let near_price = near.price(kind.pricing(), 100., (VARIANCE / NEAR).sqrt());
            assert!(
                near_price.premium().value() > 0.,
                "{kind:?} increment={increment}"
            );
            let a = near_price.american;
            let b = far
                .price(kind.pricing(), 100., ((VARIANCE + increment) / FAR).sqrt())
                .american;
            assert!(b >= a, "{kind:?} increment={increment} near={a} far={b}");
        }
    }
}

#[test]
fn futures_keep_the_value_of_an_intermediate_discount_peak() {
    // The two-year peak exceeds the step discount bound. The one-year peak
    // falls between ordinary nodes before the final analytic interval.
    for (peak, end, w) in [(2., 3., VARIANCE), (1., 4., VARIANCE + 0.004)] {
        let surface = fixed_delivery(
            [NEAR, peak, end],
            [0., -0.04, 0.05],
            [VARIANCE, VARIANCE, w],
        );
        for refine in [Uniform, Refined] {
            let tree = pricing_tree(&surface, 2, 75, refine);
            for kind in [OptionKind::Call, OptionKind::Put] {
                let price = tree.price(kind.pricing(), 100., (w / end).sqrt()).american;
                let bound = black_price(kind, 100., 100., 1., VARIANCE.sqrt(), (0.04 * peak).exp());
                // The strictly increasing clock separates equal variances by 1e-9.
                assert!(
                    price + 1e-6 >= bound,
                    "{kind:?} peak={peak} refined={refine:?} price={price} bound={bound}"
                );
            }
        }
    }
    // Hold the dates and clock fixed and remove only the off-grid discount peak.
    for rate in [-0.04, 0.] {
        let w = VARIANCE + 0.004;
        let surface = fixed_delivery([NEAR, 1., 4.], [0., rate, 0.05], [VARIANCE, VARIANCE, w]);
        for kind in [OptionKind::Call, OptionKind::Put] {
            let [coarse, refined] = [Uniform, Refined].map(|refine| {
                pricing_tree(&surface, 2, 75, refine)
                    .price(kind.pricing(), 100., (w / 4.).sqrt())
                    .american
            });
            let context = format!("{kind:?} rate={rate} coarse={coarse} refined={refined}");
            let tick = 0.01;
            if rate < 0. {
                assert!(refined > coarse + tick, "{context}");
            } else {
                assert!(abs_diff_eq!(refined, coarse, epsilon = tick), "{context}");
            }
        }
    }
}

#[test]
fn negative_rates_guarantee_discounted_intrinsic_on_the_same_delivery() {
    let surface = futures_surface(-0.04, 0.05, 0.08);
    let tree = pricing_tree(&surface, 1, 75, Uniform);
    for (kind, k) in [(OptionKind::Call, 50.0), (OptionKind::Put, 150.0)] {
        let price = tree.price(kind.pricing(), k, 0.01).american;
        let bound = (0.04 * NEAR).exp() * 50.0;
        assert!(price >= bound, "{kind:?} K={k} price={price} bound={bound}");
    }
}

#[test]
fn american_calls_keep_their_price_when_a_nearby_bid_disappears() -> crate::Result<()> {
    let check_call = |chain: &OptionChain, target| -> crate::Result<()> {
        let quote = chain.expiries[0]
            .quotes
            .iter()
            .find(|q| q.kind == OptionKind::Call && q.strike == target)
            .unwrap();
        let config = FitConfig::default();
        let fit = unfold_with(chain, &config)?;
        assert!(fit.audit.unwrap().passed);
        let expiry = fit.surface.expiry(0).unwrap();
        let price = expiry.price(OptionKind::Call, target)?;
        // The generating tree has 600 steps. Account for quote noise
        // in price units using the upper bound on Black vega.
        let noise =
            expiry.forward() * (expiry.maturity() / TAU).sqrt() * config.spline.noise_floor_vp
                / 100.0;
        let tolerance = chain.tick.hypot(noise);
        assert!(
            (quote.bid.unwrap() - tolerance..=quote.ask.unwrap() + tolerance).contains(&price),
            "{quote:?} priced at {price}"
        );
        Ok(())
    };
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
            drift: if spec.is_futures() {
                DriftModel::Futures {
                    discount_schedule: None,
                }
            } else {
                DriftModel::ContinuousSpot
            },
            variance_clock: None,
            steps: 600,
        }
        .prepare();
        let mut quotes = Vec::new();
        for i in 0..=40 {
            let k = start + step * f64::from(i);
            let bid = |kind: OptionKind| {
                (tree.price(kind.pricing(), k, 0.2).american / tick).floor() * tick
            };
            let call = bid(OptionKind::Call);
            let put = bid(OptionKind::Put);
            quotes.push(Quote::call(k, call, call + tick));
            quotes.push(Quote::put(k, put, put + tick));
        }
        let mut expiry = ExpiryQuotes::new(1.0, quotes);
        expiry.public_forward = spec.is_futures().then_some(100.0);
        let mut chain = OptionChain::new(spec, tick, vec![expiry]);
        chain.spot_ref = (!spec.is_futures()).then_some(100.0);
        check_call(&chain, target)?;

        if !spec.is_futures() {
            // Widen C104 until it overlaps parity-converted P104. Its unchanged
            // ask must still support C105 after convergence.
            let c104 = chain.expiries[0]
                .quotes
                .iter()
                .position(|q| q.kind == OptionKind::Call && q.strike == 104.0)
                .unwrap();
            *chain.expiries[0].quotes[c104].bid.as_mut().unwrap() -= 0.10;
            check_call(&chain, target)?;

            // Losing the bid removes the lower parity bound but leaves its ask intact.
            chain.expiries[0].quotes[c104].bid = None;
            check_call(&chain, target)?;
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
        let price = tree.price(kind.pricing(), strike, sigma).american;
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
fn american_deep_itm_put_no_calendar_ratchet() -> crate::Result<()> {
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
            drift: DriftModel::ContinuousSpot,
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
fn american_long_itm_put_immune_to_short_wing_skew() -> crate::Result<()> {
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
            drift: DriftModel::ContinuousSpot,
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

#[test]
fn low_volatility_dividend_wings_survive_wide_spreads() -> crate::Result<()> {
    let mut expiries = Vec::new();
    let rate = 0.03_f64;
    let payment = 1.5;
    let ex_date = 0.375;
    let pv = payment * (-rate * ex_date).exp();
    for t in [0.25, 0.5, 0.75] {
        let prepaid = if t > ex_date { 100. - pv } else { 100. };
        let tree = TreeInputs {
            underlying: 100.,
            forward: prepaid * (rate * t).exp(),
            maturity: t,
            rate,
            yield_rate: 0.,
            dividends: if t > ex_date {
                vec![CashDividend {
                    time: ex_date,
                    amount: payment,
                }]
            } else {
                vec![]
            },
            drift: DriftModel::ContinuousSpot,
            variance_clock: None,
            steps: 400,
        }
        .prepare();
        let mut quotes = Vec::new();
        for k in (82..=118).step_by(2).map(f64::from) {
            for kind in [OptionKind::Call, OptionKind::Put] {
                let price = tree.price(kind.pricing(), k, 0.09).american;
                let make = match kind {
                    OptionKind::Call => Quote::call,
                    OptionKind::Put => Quote::put,
                };
                quotes.push(if price > 0.1 {
                    make(k, price - 0.1, price + 0.1)
                } else {
                    Quote::ask_only(kind, k, price + 0.1)
                });
            }
        }
        expiries.push(ExpiryQuotes::new(t, quotes));
    }
    let mut chain = OptionChain::new(ContractSpec::linear_spot(American), 0.01, expiries);
    chain.spot_ref = Some(100.);
    let fit = unfold(&chain)?;
    let [event] = fit.surface.carry().dividends().unwrap() else {
        panic!("expected one dividend")
    };
    assert_eq!(event.estimated_time, ex_date);
    assert_abs_diff_eq!(event.estimated_cash, payment, epsilon = 5. * chain.tick);
    // A farther strike listed for only one expiry supplies no information
    // about the exercise date of the existing quotes.
    let mut extended = chain.clone();
    extended.expiries[1].quotes.extend([
        Quote::call(80., 20.8, 21.),
        Quote::ask_only(OptionKind::Put, 80., 0.1),
    ]);
    let extended = unfold(&extended)?;
    let [same] = extended.surface.carry().dividends().unwrap() else {
        panic!("lost the payment window")
    };
    assert_eq!(same.estimated_time, ex_date);
    assert_abs_diff_eq!(same.estimated_cash, payment, epsilon = 5. * chain.tick);
    for (expiry, book) in fit.surface.expiries().zip(&chain.expiries) {
        let p = expiry.pricer();
        for i in 328..=472 {
            let k = f64::from(i) / 4.;
            assert!(
                expiry.iv(k)?.is_some_and(|v| v.is_finite() && v > 0.),
                "missing IV at {k}"
            );
            let kind = if k < expiry.forward() {
                OptionKind::Put
            } else {
                OptionKind::Call
            };
            assert!(p.european_price(kind, k)? > 0.);
        }
        let independent = expiry.pricer().with_min_tree_steps(400)?;
        for q in &book.quotes {
            let price = independent.price(q.kind, q.strike)?;
            assert_abs_diff_eq!(price, p.price(q.kind, q.strike)?, epsilon = chain.tick);
            assert!(
                price <= q.ask.unwrap() + chain.tick
                    && q.bid.is_none_or(|bid| price >= bid - chain.tick),
                "{q:?} repriced at {price}"
            );
        }
    }
    check_spot_consistency(&chain, &fit)
}

#[test]
fn american_convergence_respects_a_single_finer_contract_tick() -> crate::Result<()> {
    let mut chain = load_fixture("syn_american_discrete_div");
    // Unpaired and deep ITM, this put affects verification without supplying a smile target.
    let last = chain.expiries.len() - 1;
    chain.expiries[last]
        .quotes
        .push(Quote::ask_only(OptionKind::Put, 200., 110.));
    let check = |chain: &OptionChain| -> crate::Result<crate::Fit> {
        let fit = unfold(chain)?;
        check_spot_consistency(chain, &fit)?;
        assert!(!fit.surface.carry().dividends().unwrap().is_empty());
        check_spread_errors(chain, &fit.surface, 6. * chain.tick, 0.1 * chain.tick)?;
        Ok(fit)
    };
    let coarse = check(&chain)?;
    let coarse_calendar = coarse.audit.unwrap().american_calendar.unwrap();
    let coarse_spot = coarse.surface.carry().spot().unwrap();
    assert!(0.75 * chain.tick > 2e-5 * coarse_spot);
    assert_abs_diff_eq!(
        coarse_calendar.tolerance,
        0.75 * chain.tick,
        epsilon = 1e-12
    );

    let fine_tick = 0.0001;
    chain.expiries[last].quotes.last_mut().unwrap().tick = Some(fine_tick);
    let fine = check(&chain)?;
    let fine_calendar = fine.audit.unwrap().american_calendar.unwrap();
    let spot = fine.surface.carry().spot().unwrap();
    assert!(fine_calendar.comparisons > 0);
    assert_eq!(fine_calendar.passed, Some(true));
    assert!(0.75 * fine_tick < 2e-5 * spot);
    assert_abs_diff_eq!(fine_calendar.tolerance, 2e-5 * spot, epsilon = 1e-12);
    assert!(fine_calendar.tolerance < coarse_calendar.tolerance);

    let expiry = fine.surface.expiry(last).unwrap();
    let put = expiry.price(OptionKind::Put, 200.)?;
    assert!(put <= 110. && put >= 200. - spot - 1e-10 * (spot + 200.));
    let independent = expiry.pricer().with_min_tree_steps(400)?;
    assert_abs_diff_eq!(
        put,
        independent.price(OptionKind::Put, 200.)?,
        epsilon = fine_tick
    );
    Ok(())
}

#[test]
fn inverted_calendar_reprices_consistently_after_coupled_correction() -> crate::Result<()> {
    // Equal total variance on disjoint grids inverts the put calendar.
    let expiry = |t, forward, first| {
        let mut quotes = Vec::new();
        for i in 0..=10 {
            let k = f64::from(first + 4 * i);
            for kind in [OptionKind::Call, OptionKind::Put] {
                let price = black_price(kind, forward, k, 1., 0.15, 100. / forward)
                    .max(kind.intrinsic(100., k));
                let make = if kind == OptionKind::Call {
                    Quote::call
                } else {
                    Quote::put
                };
                quotes.push(make(k, price - 0.01, price + 0.01));
            }
        }
        ExpiryQuotes::new(t, quotes)
    };
    let mut chain = OptionChain::new(
        ContractSpec::linear_spot(American),
        0.01,
        vec![expiry(0.25, 99., 80), expiry(0.5, 104., 81)],
    );
    chain.spot_ref = Some(100.);
    let fit = unfold(&chain)?;
    let calendar = fit
        .audit
        .as_ref()
        .unwrap()
        .american_calendar
        .as_ref()
        .unwrap();
    assert_eq!(calendar.comparisons, 0);
    let carry = fit.surface.carry();
    // Keep the far book close to its generating carry.
    assert_abs_diff_eq!(carry.spot().unwrap(), 100., epsilon = 2.);
    assert_abs_diff_eq!(carry.forwards()[1], 104., epsilon = 5.);
    assert_abs_diff_eq!(
        carry.discount_factors().unwrap()[1],
        100. / 104.,
        epsilon = 0.06
    );
    // The infeasible near discount (100/99 ≈ 1.01) and inverted puts force a
    // max miss around 3.15–3.25. Bound both max and mean to reject degenerate fits.
    check_spread_errors(&chain, &fit.surface, 3.6, 0.85)?;
    for (expiry, book) in fit.surface.expiries().zip(&chain.expiries) {
        let pricer = expiry.pricer();
        let even = expiry.pricer().with_min_tree_steps(400)?;
        let odd = expiry.pricer().with_min_tree_steps(401)?;
        for q in &book.quotes {
            let price = pricer.price(q.kind, q.strike)?;
            let reference = even
                .price(q.kind, q.strike)?
                .midpoint(odd.price(q.kind, q.strike)?);
            assert_abs_diff_eq!(price, reference, epsilon = 3. * chain.tick);
        }
    }
    check_spot_consistency(&chain, &fit)
}

fn check_spread_errors(
    chain: &OptionChain,
    surface: &crate::Surface,
    max_miss: f64,
    mean_miss: f64,
) -> crate::Result<()> {
    let mut total = 0.;
    let mut count = 0;
    for (expiry, book) in surface.expiries().zip(&chain.expiries) {
        assert_eq!(expiry.maturity(), book.maturity);
        let pricer = expiry.pricer();
        for q in &book.quotes {
            let price = pricer.price(q.kind, q.strike)?;
            let miss = (q.bid.unwrap_or(0.) - price)
                .max(price - q.ask.unwrap_or(f64::INFINITY))
                .max(0.);
            assert!(miss <= max_miss, "{q:?} repriced at {price}");
            total += miss;
            count += 1;
        }
    }
    let mean = total / f64::from(count);
    assert!(mean <= mean_miss, "mean spread miss {mean}");
    Ok(())
}

fn check_calendar_audit(audit: &crate::AuditReport, strikes: &[Vec<f64>]) {
    assert_eq!(
        audit.calendar.expect("multi-expiry calendar").passed,
        Some(true)
    );
    let calendar = audit
        .american_calendar
        .as_ref()
        .expect("multi-expiry calendar");
    assert!(calendar.tolerance.is_finite() && calendar.tolerance > 0.);
    // Each shared strike contributes both a call and a put comparison.
    let expected_shared_comparisons: usize = strikes
        .windows(2)
        .map(|pair| 2 * pair[0].iter().filter(|k| pair[1].contains(k)).count())
        .sum();
    assert_eq!(calendar.comparisons, expected_shared_comparisons);
    assert_eq!(
        calendar.passed,
        (expected_shared_comparisons > 0).then_some(true)
    );
}

fn check_expiry_strikes(
    pricer: crate::Pricer<'_>,
    spot: f64,
    discount: f64,
    prepaid: f64,
    strikes: &[f64],
) -> crate::Result<()> {
    for &k in strikes {
        let call = pricer.european_price(OptionKind::Call, k)?;
        let put = pricer.european_price(OptionKind::Put, k)?;
        assert_abs_diff_eq!(
            call - put,
            prepaid - discount * k,
            epsilon = 1e-8 * (spot + k)
        );
        for (kind, european, bound) in [(OptionKind::Call, call, spot), (OptionKind::Put, put, k)] {
            assert!(european.is_finite() && european >= 0.);
            let american = pricer.price(kind, k)?;
            let premium = pricer.early_exercise_premium(kind, k)?;
            assert!(american.is_finite() && premium.is_finite());
            let eps = 1e-12 * (spot + k);
            assert_abs_diff_eq!(american - european, premium, epsilon = eps);
            assert!(premium >= -eps);
            assert!(american >= kind.intrinsic(spot, k) - 1e-10 * (spot + k));
            assert!(american <= bound + 1e-10 * bound);
        }
    }
    Ok(())
}

fn check_spot_consistency(chain: &OptionChain, fit: &crate::Fit) -> crate::Result<()> {
    let surface = &fit.surface;
    let stored = fit.audit.as_ref().expect("default fit runs audit");
    let audit = crate::audit_surface(surface, Some(chain), 1e-6, 1e-3)?;
    assert_eq!(stored, &audit);
    assert!(audit.passed, "{audit:?}");

    let mut books: Vec<_> = chain.expiries.iter().collect();
    books.sort_by(|a, b| a.maturity.total_cmp(&b.maturity));
    assert_eq!(surface.expiries().len(), books.len());
    let carry = surface.view().carry;
    let spot = carry.spot.expect("spot carry");
    assert!(spot.is_finite() && spot > 0.);
    let strikes: Vec<_> = books
        .iter()
        .map(|book| {
            let mut strikes: Vec<_> = book.quotes.iter().map(|q| q.strike).collect();
            strikes.sort_by(f64::total_cmp);
            strikes.dedup();
            assert!(!strikes.is_empty());
            strikes
        })
        .collect();
    if books.len() > 1 {
        check_calendar_audit(&audit, &strikes);
    }

    for (j, (expiry, book)) in surface.expiries().zip(&books).enumerate() {
        assert_eq!(expiry.maturity(), book.maturity);
        let discount = carry.discount_factors().unwrap()[j];
        let prepaid = carry.prepaid_forwards().unwrap()[j];
        assert!(discount > 0. && discount <= 1. + 1e-12);
        assert!(prepaid > 0.);
        assert_abs_diff_eq!(prepaid, expiry.forward() * discount, epsilon = 1e-9 * spot);
        let published: f64 = carry
            .dividends()
            .unwrap()
            .iter()
            .filter(|e| e.latest <= book.maturity)
            .map(|e| e.present_value)
            .sum();
        // The tree combines published cash payments with residual continuous carry.
        let (yield_rate, dividends) = tree_dividends(carry, j);
        let mut tree_pv = 0.;
        for dividend in dividends {
            tree_pv +=
                dividend.amount * interpolate(carry, dividend.time)?.discount_factor.unwrap();
        }
        assert_abs_diff_eq!(tree_pv, published, epsilon = 1e-9 * spot);
        assert_abs_diff_eq!(
            prepaid,
            spot * (-yield_rate * book.maturity).exp() - published,
            epsilon = 1e-9 * spot
        );
        check_expiry_strikes(expiry.pricer(), spot, discount, prepaid, &strikes[j])?;
    }
    Ok(())
}

#[test]
fn tree_reuses_published_cash_flows_across_gaps() {
    let schedule = published_dividend_schedule(
        &[0.25, 0.50, 0.75, 1.0],
        &[0.98, 0.96, 0.94, 0.92],
        vec![0.98_f64.sqrt(), 0.0, 2. * (0.96_f64 * 0.94).sqrt(), 0.0],
        vec![None; 4],
    )
    .unwrap();
    let all = cash_flows_before(&schedule, 1.0);
    assert_eq!(all.len(), 2);
    assert_eq!(cash_flows_before(&schedule, 0.25), all[..1]);
    assert_eq!(cash_flows_before(&schedule, 0.50), all[..1]);
    assert_eq!(cash_flows_before(&schedule, 0.75), all);
}

#[test]
fn american_carry_preserves_yields_and_scales_tree_prices_exactly() -> crate::Result<()> {
    let books = [0.25, 0.75]
        .map(|t| ExpiryQuotes::new(t, vec![Quote::call(100., 4., 5.), Quote::put(100., 4., 5.)]));
    let mut input = OptionChain::new(ContractSpec::linear_spot(American), 0.01, books.into());
    input.spot_ref = Some(100.);
    input.declared_dividends = vec![crate::DeclaredDividend::date_only(0.4)];
    let chain = input.prepare()?;
    let seed = ParitySolver::new(&CarryConfig::default()).estimate(&chain)?;
    let trial = |scale| {
        AmericanSolver::trial_carry(
            &seed,
            &chain,
            100. * scale,
            vec![99. * scale, 96. * scale],
            vec![1., 1.],
            vec![0., 2. * scale],
        )
    };
    let base = trial(1.)?;
    let times = [0., 0.25, 0.75];
    let tree = tree_schedule(&base, &times);
    for scale in [1. / 128., 1024.] {
        let scaled = trial(scale)?;
        let scaled_tree = tree_schedule(&scaled, &times);
        for t in [0., 0.1, 0.25, 0.4, 0.75] {
            assert_eq!(
                scaled_tree.prepaid_with_dividends(t),
                scale * tree.prepaid_with_dividends(t),
                "scale={scale}, t={t}"
            );
        }
        assert_eq!(
            scaled.implied_yields().unwrap(),
            base.implied_yields().unwrap()
        );
        assert_eq!(tree_dividends(&scaled, 1).0, tree_dividends(&base, 1).0);
        for dividends in [
            DividendPolicy::Smooth,
            DividendPolicy::DiscreteAtEstimatedTime,
        ] {
            let query = CarryQuery {
                delivery: None,
                dividends,
            };
            assert_eq!(
                interpolate_with(&scaled, 0.4, query)?
                    .implied_yield
                    .unwrap(),
                interpolate_with(&base, 0.4, query)?.implied_yield.unwrap(),
                "scale={scale}, dividends={dividends:?}"
            );
        }
    }

    // The final prepaid is finite even though its ratio to spot overflows.
    let extreme = AmericanSolver::trial_carry(
        &seed,
        &chain,
        0.25,
        vec![0.25, 1e308],
        vec![1.; 2],
        vec![0.; 2],
    )?;
    let tree = tree_schedule(&extreme, &times);
    for (t, expected) in [(0.25, 0.25), (0.5, 5e153), (0.75, 1e308)] {
        approx::assert_relative_eq!(
            tree.prepaid_with_dividends(t),
            expected,
            max_relative = 1e-12
        );
    }

    for spot in [2., 2_f64.powi(-30)] {
        let flat = AmericanSolver::trial_carry(
            &seed,
            &chain,
            spot,
            vec![f64::MAX / 2.; 2],
            vec![2.; 2],
            vec![0.; 2],
        )?;
        let midpoint = tree_schedule(&flat, &times).prepaid_with_dividends(0.5);
        assert!(midpoint.is_finite(), "spot={spot}, midpoint={midpoint}");
        approx::assert_relative_eq!(midpoint, f64::MAX, max_relative = 1e-12);
    }
    Ok(())
}

#[test]
fn tree_discounts_follow_the_restored_exponential_curve_across_gaps() -> crate::Result<()> {
    let times = [0., 1., 3., 4.];
    for base in [0.5_f64, 1e-70] {
        let discount = |t| base.powf(t);
        let rows = [(1., 90., 10.), (3., 90., 0.), (4., 85., 5.)]
            .map(|(t, a, pv)| carry_row(t, a / discount(t), discount(t), Some(pv), None));
        let curve = test_carry(ContractSpec::linear_spot(American), Some(100.), &rows)?;
        let tree = tree_schedule(&curve, &times);
        for t in [0.5, 1., 1.5, 3., 3.5, 4.] {
            approx::assert_relative_eq!(
                tree.discount(t),
                discount(t),
                epsilon = 0.,
                max_relative = 1e-12
            );
        }
    }
    Ok(())
}
