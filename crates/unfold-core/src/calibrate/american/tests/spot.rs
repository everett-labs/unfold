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

use crate::ContractSpec;
use crate::ErrorKind::SolverFailure;
use crate::ExerciseStyle::American;
use crate::ExpiryQuotes;
use crate::OptionChain;
use crate::OptionKind::Call;
use crate::OptionKind::Put;
use crate::Quote;
use crate::QuoteSelection;
use crate::Surface;
use crate::audit_surface;
use crate::calibrate::american::AmericanFit;
use crate::calibrate::american::AmericanSolver;
use crate::calibrate::american::CashPolicy;
use crate::engine::FitConfig;
use crate::engine::Pipeline;
use crate::parity::ParitySolver;
use crate::pricing::black::black_price;
use crate::support::error::Result;
use crate::support::testing::CrrMarket as Market;
use crate::support::testing::american_spot;
use crate::support::testing::american_spot_chain_at_rate as chain_at_rate;
use crate::support::testing::audited;
use crate::support::testing::cash_error;
use crate::support::testing::check_prices;
use crate::support::testing::exercise_plateau_chain;
use crate::support::testing::paired_expiry;
use crate::support::testing::quoted;
use crate::support::testing::spread;
use crate::support::testing::widen;

const SPOT: ContractSpec = ContractSpec::linear_spot(American);
const TIMES: &[f64] = &[0.1, 0.3, 0.5, 0.8];

fn no_cash(surface: &Surface) {
    let events = surface.carry().dividends().unwrap();
    assert!(events.is_empty(), "{events:?}");
}

fn check_cash(surface: &Surface, window: (f64, f64), expected: f64, tolerance: f64) {
    let events = surface.carry().dividends().unwrap();
    let [event] = events else {
        panic!("expected one payment: {events:?}")
    };
    assert_eq!((event.earliest, event.latest), window);
    assert!(
        (event.estimated_cash - expected).abs() < tolerance,
        "{event:?}"
    );
}

fn check_mode(expiry: &crate::Expiry<'_>, left: f64, width: f64) {
    let grid: Vec<_> = (0..=200)
        .map(|i| left + width * f64::from(i) / 200.)
        .collect();
    let pdf = expiry.distribution().densities(&grid);
    let peak = pdf.iter().copied().fold(0_f64, f64::max);
    let modes = pdf
        .windows(3)
        .filter(|w| w[1] > w[0] && w[1] >= w[2] && w[1] > 1e-4 * peak)
        .count();
    assert_eq!(modes, 1, "density on {left}..{}", left + width);
}

fn chain(times: &[f64], q: f64, cash: &[(f64, f64)]) -> OptionChain {
    chain_at_rate(times, q, cash, 0.05)
}

fn fit_american_spot(input: &OptionChain, cfg: &FitConfig) -> Result<Surface> {
    fit_american_spot_with_passes(input, cfg).map(|(surface, _)| surface)
}

fn fit_american_spot_with_passes(input: &OptionChain, cfg: &FitConfig) -> Result<(Surface, usize)> {
    let pipeline = Pipeline::new(cfg);
    let american = pipeline.american_config();
    let listed = input.prepare()?;
    let screened = ParitySolver::new(&cfg.carry).screen_american(&listed, cfg.quote_selection)?;
    assert_eq!(listed.spec, ContractSpec::linear_spot(American));
    let rule = cfg.quote_selection.resolve(listed.spec)?;
    let selection = vec![rule; listed.expiries.len()];
    let AmericanFit {
        surface, passes, ..
    } = AmericanSolver::new(&american).fit(
        &listed,
        &screened.working,
        pipeline.american_seed(&screened),
        &selection,
        None,
        CashPolicy::Joint,
    )?;
    let surface = Surface::from_test_fit(surface, cfg.american.min_tree_steps);
    let audit = audit_surface(&surface, Some(input), 1e-4, 0.)?;
    assert!(audit.passed, "{audit:?}");
    if input.expiries.len() > 1 {
        assert_eq!(audit.american_calendar.unwrap().passed, Some(true));
    }
    assert!(passes <= cfg.american.max_iterations);
    Ok((surface, passes))
}

fn neighbors(input: &OptionChain, clean: &Surface, fit: &Surface) -> Result<()> {
    let (a, b) = (clean.carry(), fit.carry());
    assert!(b.dividends().unwrap().is_empty());
    assert!((a.spot().unwrap() - b.spot().unwrap()).abs() < 0.002);
    for (j, e) in input.expiries.iter().enumerate() {
        assert!((a.forwards()[j] - b.forwards()[j]).abs() < 0.002);
        assert!(
            (a.discount_factors().unwrap()[j] - b.discount_factors().unwrap()[j]).abs() < 0.0002
        );
        let left = clean.expiry(j).unwrap().pricer();
        let right = fit.expiry(j).unwrap().pricer();
        for q in &e.quotes {
            let diff = left.price(q.kind, q.strike)? - right.price(q.kind, q.strike)?;
            assert!(diff.abs() < 0.002, "{j} {q:?}: {diff}");
        }
    }
    Ok(())
}

#[test]
fn stale_wings_cannot_convert_continuous_yield_to_cash() -> Result<()> {
    let cfg = FitConfig::default();
    let input = chain(TIMES, 0.03, &[]);
    let clean = fit_american_spot(&input, &cfg)?;
    check_prices(&input, &clean)?;
    no_cash(&clean);
    let mut stale = input.clone();
    for e in &mut stale.expiries {
        e.quotes
            .extend([Quote::call(80., 19.8, 19.82), Quote::put(120., 19.8, 19.82)]);
    }
    let fit = fit_american_spot(&stale, &cfg)?;
    neighbors(&input, &clean, &fit)?;
    for j in 0..TIMES.len() {
        assert_eq!(
            fit.expiry(j).unwrap().quoted_strike_range(),
            Some((80., 120.))
        );
    }
    let cash = fit_american_spot(&chain(TIMES, 0., &[(0.2, 5.)]), &cfg)?;
    let events = cash.carry().dividends().unwrap();
    assert_eq!(events.len(), 1, "{events:?}");
    assert_eq!((events[0].earliest, events[0].latest), (0.1, 0.3));
    assert!((events[0].present_value - 5. * (-0.05_f64 * 0.2).exp()).abs() < 0.1);
    Ok(())
}

#[test]
fn short_books_distinguish_negative_drift_from_cash() -> Result<()> {
    let cfg = FitConfig::default();
    for n in [2, 3] {
        let smooth = chain(&TIMES[..n], 0.07, &[]);
        let fit = fit_american_spot(&smooth, &cfg)?;
        no_cash(&fit);
        check_prices(&smooth, &fit)?;
        let discrete = chain(&TIMES[..n], 0., &[(0.2, 4.)]);
        let fit = fit_american_spot(&discrete, &cfg)?;
        assert!(cash_error(&fit) < 0.1);
        check_prices(&discrete, &fit)?;
    }
    Ok(())
}

#[test]
fn wide_calls_cannot_move_the_forward_box_off_spot() -> Result<()> {
    let mut quotes = vec![];
    for (k, bid) in [(99., 4.), (100., 3.), (101., 2.)] {
        quotes.extend([Quote::call(k, bid, bid + 42.), Quote::put(k, 2.99, 3.01)]);
    }
    let input = american_spot(100., vec![ExpiryQuotes::new(0.1, quotes)]);
    let fit = fit_american_spot(&input, &FitConfig::default())?;
    let carry = fit.carry();
    assert!((carry.spot().unwrap() - 100.).abs() < 0.1, "{carry:?}");
    assert!(carry.prepaid_forwards().unwrap()[0] <= (0.02_f64 * 0.1).exp() * carry.spot().unwrap());
    assert!((carry.forwards()[0] - 100.).abs() < 1.);
    Ok(())
}

#[test]
fn wide_put_midpoints_cannot_override_sparse_tight_pairs() -> Result<()> {
    let mut quotes = vec![];
    for k in [75., 85.] {
        quotes.extend([
            Quote::call(k, 100.01 - k, 100.03 - k),
            Quote::put(k, 0.01, 0.03),
        ]);
    }
    // Put bids admit parity at 100, while their midpoints imply 79.
    for k in 98..=104 {
        let k = f64::from(k);
        let call = 3. - 0.5 * (k - 100.);
        let put = call + k - 100.;
        quotes.extend([
            Quote::call(k, call - 0.01, call + 0.01),
            Quote::put(k, put, put + 42.),
        ]);
    }
    let input = american_spot(100., vec![ExpiryQuotes::new(0.1, quotes)]);
    let fit = fit_american_spot(&input, &FitConfig::default())?;
    let carry = fit.carry();
    assert!((carry.forwards()[0] - 100.).abs() < 1., "{carry:?}");
    Ok(())
}

#[test]
fn exercise_wings_require_persistence_on_both_sides() -> Result<()> {
    let mut input = exercise_plateau_chain(1., 3.);
    let cfg = FitConfig::default();
    let fit = fit_american_spot(&input, &cfg)?;
    let carry = fit.carry();
    let events = carry.dividends().unwrap();
    assert_eq!(events.len(), 1, "{carry:?}");
    assert!((events[0].present_value - 2.).abs() < 0.1, "{carry:?}");
    assert!((carry.interpolate(0.375)?.discount_factor.unwrap() - 0.99).abs() < 0.002);
    // A bare ITM wing is excluded by explicit OTM selection. Executable
    // opposite offers restore the same exercise evidence on both wings.
    let otm = FitConfig {
        quote_selection: QuoteSelection::OtmOnly,
        ..cfg.clone()
    };
    let excluded = crate::unfold_with(&input, &otm)?;
    no_cash(&excluded.surface);
    let mut paired = input.clone();
    for expiry in &mut paired.expiries {
        for k in [80., 90.] {
            expiry.quotes.push(Quote::ask_only(Put, k, 1.));
            expiry.quotes.push(Quote::ask_only(Call, 200. - k, 1.));
        }
    }
    let restored = crate::unfold_with(&paired, &otm)?;
    let restored_events = restored.surface.carry().dividends().unwrap();
    assert_eq!(restored_events.len(), 1);
    assert!((restored_events[0].present_value - 2.).abs() < 0.1);
    let later = input.expiries[2]
        .quotes
        .iter_mut()
        .find(|q| q.strike == 120.)
        .unwrap();
    *later = Quote::put(120., 21.29, 21.31);
    assert!(
        fit_american_spot(&input, &cfg)?
            .carry()
            .dividends()
            .unwrap()
            .is_empty()
    );
    Ok(())
}

#[test]
fn two_cash_windows_survive_a_negative_median_slope() -> Result<()> {
    let times = &[0.1, 0.3, 0.5, 0.7];
    let cfg = FitConfig::default();
    for (times, cash) in [
        (times, [(0.2, 3.), (0.6, 3.)]),
        (times, [(0.2, 3.), (0.6, 2.)]),
        // Short windows keep financing below the smaller payment.
        (&[0.01, 0.03, 0.05, 0.07], [(0.02, 0.4), (0.06, 3.)]),
    ] {
        let input = chain(times, 0., &cash);
        let fit = fit_american_spot(&input, &cfg)?;
        let events = fit.carry().dividends().unwrap();
        assert_eq!(events.len(), 2, "{events:?}");
        for ((j, (t, amount)), event) in [1, 3].into_iter().zip(cash).zip(events) {
            assert_eq!((event.earliest, event.latest), (times[j - 1], times[j]));
            assert!(
                (event.present_value - amount * (-0.05 * t).exp()).abs() < 0.05,
                "{events:?}"
            );
        }
        check_prices(&input, &fit)?;
    }
    let smooth = chain(times, 0.12, &[]);
    let fit = fit_american_spot(&smooth, &cfg)?;
    no_cash(&fit);
    check_prices(&smooth, &fit)
}

#[test]
fn wide_puts_cannot_establish_front_exercise() -> Result<()> {
    let mut input = chain(&[0.1], 0.11, &[]);
    // Hold call prices 100 ticks above exercise and widen only the puts.
    for half_width in [0.01, 1.] {
        for q in &mut input.expiries[0].quotes {
            if q.strike < 97. {
                *q = match q.kind {
                    Call => Quote::call(q.strike, 100.99 - q.strike, 101.01 - q.strike),
                    Put => Quote::put(q.strike, 1.01 - half_width, 1.01 + half_width),
                };
            }
        }
        let fit = fit_american_spot(&input, &FitConfig::default())?;
        no_cash(&fit);
    }
    let front = chain_at_rate(&[0.1, 0.3], 0., &[(0.05, 3.)], 0.);
    let fit = fit_american_spot(&front, &FitConfig::default())?;
    let events = fit.carry().dividends().unwrap();
    assert_eq!(events.len(), 1, "{events:?}");
    assert_eq!((events[0].earliest, events[0].latest), (0., 0.1));
    assert!((events[0].present_value - 3.).abs() < 0.05, "{events:?}");
    Ok(())
}

#[test]
fn spot_inference_negative_rates_and_otm_selection() -> Result<()> {
    for (rate, spot_ref, policy) in [
        (0.05, None, QuoteSelection::ContractDefault),
        (-0.02, Some(100.), QuoteSelection::ContractDefault),
        (0.05, Some(100.), QuoteSelection::OtmOnly),
    ] {
        let mut input = chain_at_rate(&[0.1, 0.3], 0., &[], rate);
        input.spot_ref = spot_ref;
        let mut cfg = FitConfig {
            quote_selection: policy,
            ..Default::default()
        };
        cfg.carry.allow_negative_rates = rate < 0.;
        let fit = fit_american_spot(&input, &cfg)?;
        assert_eq!(
            fit.quote_selection() == QuoteSelection::OtmOnly,
            policy == QuoteSelection::OtmOnly
        );
        let carry = fit.carry();
        assert!(carry.dividends().unwrap().is_empty());
        assert!((carry.spot().unwrap() - 100.).abs() < 0.1, "{carry:?}");
        for (j, &t) in carry.maturities().iter().enumerate() {
            assert!(
                (carry.forwards()[j] - 100. * (rate * t).exp()).abs() < 0.1,
                "{carry:?}"
            );
            assert!(
                (carry.discount_factors().unwrap()[j] - (-rate * t).exp()).abs() < 0.002,
                "{carry:?}"
            );
        }
        if policy == QuoteSelection::OtmOnly {
            let mut decoys = input.clone();
            let pricer = fit.expiry(0).unwrap().pricer();
            for (kind, k) in [(Call, 99.), (Put, 103.)] {
                let mid = pricer.price(kind, k)? + 0.03;
                decoys.expiries[0]
                    .quotes
                    .push(quoted(kind, k, mid - 0.005, mid + 0.005));
            }
            let filtered = fit_american_spot(&decoys, &cfg)?;
            assert_eq!(fit.to_snapshot(), filtered.to_snapshot());
            cfg.quote_selection = QuoteSelection::All;
            let clean = fit_american_spot(&input, &cfg)?;
            let moved = fit_american_spot(&decoys, &cfg)?;
            for (kind, k) in [(Call, 99.), (Put, 103.)] {
                let diff = moved.expiry(0).unwrap().pricer().price(kind, k)?
                    - clean.expiry(0).unwrap().pricer().price(kind, k)?;
                assert!(diff > 0.0005, "{kind:?} {diff}");
            }
        }
        check_prices(&input, &fit)?;
    }
    Ok(())
}

#[test]
fn wide_reference_cannot_turn_continuous_yield_into_cash() -> Result<()> {
    let mut input = chain(&TIMES[..3], 0.10, &[]);
    // Raise only asks so every original executable interval remains covered.
    for q in &mut input.expiries[2].quotes {
        if q.kind == Call {
            *q.ask.as_mut().unwrap() += 4.;
        }
    }
    let mut cfg = FitConfig::default();
    let (fit, passes) = fit_american_spot_with_passes(&input, &cfg)?;
    no_cash(&fit);
    assert!(passes >= 4);
    cfg.american.max_iterations = passes - 1;
    assert!(fit_american_spot(&input, &cfg).is_err_and(|e| e.kind() == SolverFailure));
    Ok(())
}

#[test]
fn wide_front_cannot_supply_drift_for_a_later_cash_window() -> Result<()> {
    let mut smooth = chain(&TIMES[..3], 0.10, &[]);
    // Every original quote is still executable, but the front call midpoints
    // now imply a rise instead of the continuous decline in the tight books.
    for q in &mut smooth.expiries[0].quotes {
        if q.kind == Call {
            *q.ask.as_mut().unwrap() += 4.;
        }
    }
    let fit = crate::unfold(&smooth)?;
    no_cash(&fit.surface);

    let discrete = chain(&TIMES[..2], 0., &[(0.2, 4.)]);
    let fit = crate::unfold(&discrete)?;
    check_cash(&fit.surface, (0.1, 0.3), 4., 0.1);
    Ok(())
}

#[test]
fn dividend_smaller_than_interest_accrual_survives_wide_leaps() -> Result<()> {
    // A quarterly dividend smaller than interest accrual (H = 0.70 < r*F*dt = 1.25)
    // raises the raw forward across the ex-date, while wide far-LEAPS spreads
    // leave the tail expiries unsupported.
    let times = [0.1, 0.35, 0.6, 0.85, 1.5, 2.5];
    let widen_leaps = |input: &mut OptionChain| {
        input.spot_ref = None;
        widen(&mut input.expiries[4..], 1.5, input.tick);
    };
    let mut discrete = chain(&times, 0., &[(0.225, 0.70)]);
    widen_leaps(&mut discrete);
    check_cash(&audited(&discrete)?, (0.1, 0.35), 0.70, 0.15);
    let mut smooth = chain(&times, 0.015, &[]);
    widen_leaps(&mut smooth);
    no_cash(&audited(&smooth)?);
    Ok(())
}

#[test]
fn periodic_monthly_dividends_bypass_smooth_chord_veto() -> Result<()> {
    // Small periodic cash payments (0.35% per month) produce a sawtooth around
    // the endpoint chord with amplitude < 0.3% of spot.
    let times = [0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.65, 1.0];
    let payments = [(0.10, 0.35), (0.18, 0.35), (0.26, 0.35)];
    let mut discrete = chain(&times, 0., &payments);
    discrete.spot_ref = None;
    let surface = audited(&discrete)?;
    let events = surface.carry().dividends().unwrap();
    assert_eq!(events.len(), 3, "{events:?}");
    let total_pv: f64 = events.iter().map(|e| e.present_value).sum();
    let expected_pv: f64 = payments
        .iter()
        .map(|&(t, amt)| amt * (-0.05 * t).exp())
        .sum();
    assert!(
        (total_pv - expected_pv).abs() < 0.18,
        "total_pv={total_pv} expected={expected_pv} events={events:?}"
    );

    let mut smooth = chain(&times, 0.035, &[]);
    smooth.spot_ref = None;
    no_cash(&audited(&smooth)?);
    Ok(())
}

#[test]
fn mid_price_chain_with_ten_cent_spreads_recovers_dividend() -> Result<()> {
    // Routine $0.10 two-sided spreads on a $55 underlying have pair width
    // 0.141 > 0.002 * 55 = 0.11 and must still detect genuine cash events
    // without falsely firing on continuous yield.
    let build = |q_yield: f64, cash: &[(f64, f64)]| {
        let market = Market {
            spot: 55.,
            rate: 0.05,
            yield_rate: q_yield,
            sigma: 0.22,
            cash,
        };
        let expiries = market.expiries(TIMES, (47..=63).map(f64::from), 0.05, 0.10);
        OptionChain::new(SPOT, 0.01, expiries)
    };
    let discrete = audited(&build(0., &[(0.2, 0.60)]))?;
    check_cash(&discrete, (0.1, 0.3), 0.60, 0.12);
    no_cash(&audited(&build(0.02, &[]))?);
    Ok(())
}

#[test]
fn unanchored_front_window_recovers_dividend_without_spot_ref() -> Result<()> {
    // Without spot_ref, opposite deep-ITM exercise plateaus (K + C vs K - P)
    // identify a cash payment before the first listed expiry.
    let build = |q_yield: f64, cash: &[(f64, f64)]| {
        let market = Market {
            spot: 100.,
            rate: 0.03,
            yield_rate: q_yield,
            sigma: 0.18,
            cash,
        };
        let expiries = market.expiries(
            &[0.02, 0.25, 0.50],
            (80..=120).step_by(2).map(f64::from),
            0.005,
            0.01,
        );
        OptionChain::new(SPOT, 0.01, expiries)
    };
    let discrete = audited(&build(0., &[(0.01, 2.50)]))?;
    check_cash(&discrete, (0., 0.02), 2.50, 0.20);
    assert!((discrete.carry().spot().unwrap() - 100.).abs() < 0.20);
    no_cash(&audited(&build(0.05, &[]))?);
    Ok(())
}

#[test]
fn unanchored_noisy_multi_expiry_term_keeps_smooth_discounts() -> Result<()> {
    // Dense unanchored books with noisy parity midpoints must keep strictly
    // decreasing, smooth discounts rather than stair-stepping against d[j] <= d[j-1].
    let times = [0.05, 0.10, 0.15, 0.25, 0.40, 0.60, 0.85, 1.10];
    let rate = 0.045;
    let mut input = chain_at_rate(&times, 0., &[], rate);
    input.spot_ref = None;
    for (j, expiry) in input.expiries.iter_mut().enumerate() {
        let tilt = if j % 2 == 0 { 0.06 } else { -0.06 };
        for q in &mut expiry.quotes {
            if let (Some(b), Some(a)) = (q.bid, q.ask) {
                let mid = b.midpoint(a);
                let shift = if q.kind == Call {
                    tilt * (q.strike - 100.) / 12.
                } else {
                    0.
                };
                let shifted = (mid + shift).max(0.05);
                q.bid = Some((shifted - 0.04).max(0.01));
                q.ask = Some(shifted + 0.04);
            }
        }
    }
    let surface = audited(&input)?;
    let d = surface.carry().discount_factors().unwrap();
    for (j, &t) in times.iter().enumerate() {
        let expected = (-rate * t).exp();
        assert!(
            (d[j] - expected).abs() < 0.015,
            "expiry {j} t={t}: d={} expected={expected}",
            d[j]
        );
        if j > 0 {
            assert!(
                d[j] < d[j - 1] - 1e-4,
                "flat stair-step discount plateau at expiry {j}: {d:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn near_zero_dte_wide_itm_call_does_not_spike_atm_iv() -> Result<()> {
    // Near-0DTE unanchored expiry with ask-only OTM quotes paired against a
    // 20-tick wide ITM call whose midpoint disagrees with F - K + P_ask while
    // its bid/ask bracket contains the true price.
    let times = [1. / 8760., 0.05, 0.10, 0.25, 0.50, 0.75];
    let rate: f64 = 0.04;
    let sigma = 0.30;
    let expiries = times
        .iter()
        .enumerate()
        .map(|(j, &t)| {
            let d = (-rate * t).exp();
            let f = 100. / d;
            let mut quotes = vec![];
            if j == 0 {
                for k in (96..=104).map(f64::from) {
                    let c = black_price(Call, f, k, t, sigma, d);
                    let p = black_price(Put, f, k, t, sigma, d);
                    if k == 99. {
                        // 20-tick wide ITM call: bracket contains true price,
                        // midpoint is +0.08 above true value.
                        quotes.push(Quote::call(k, (c - 0.02).max(0.01), c + 0.18));
                        quotes.push(Quote::ask_only(Put, k, p + 0.01));
                    } else if (k - 100.).abs() <= 1. {
                        quotes.push(Quote::call(k, (c - 0.01).max(0.01), c + 0.01));
                        quotes.push(Quote::put(k, (p - 0.01).max(0.01), p + 0.01));
                    } else if k < 100. {
                        quotes.push(Quote::ask_only(Put, k, p + 0.01));
                        quotes.push(Quote::call(k, (c - 0.05).max(0.01), c + 0.15));
                    } else {
                        quotes.push(Quote::ask_only(Call, k, c + 0.01));
                        quotes.push(Quote::put(k, (p - 0.05).max(0.01), p + 0.15));
                    }
                }
            } else {
                return paired_expiry(t, (88..=112).step_by(2).map(f64::from), |kind, k| {
                    spread(kind, k, black_price(kind, f, k, t, sigma, d), 0.01, 0.)
                });
            }
            ExpiryQuotes::new(t, quotes)
        })
        .collect();
    let input = OptionChain::new(SPOT, 0.01, expiries);
    let surface = audited(&input)?;
    let front = surface.expiry(0).unwrap();
    let atm_iv = front.iv(front.forward())?.expect("front ATM IV");
    assert!(
        (atm_iv - sigma).abs() < 0.15,
        "near-0DTE ATM IV spiked to {atm_iv} (expected ~{sigma})"
    );
    check_mode(&front, 96., 8.);
    Ok(())
}

#[test]
fn wide_spread_long_leaps_keep_accurate_forward_and_unimodal_density() -> Result<()> {
    // Unanchored long-term book whose far expiries have >2% spreads on every
    // strike: parity crossing must still use those pairs rather than falling
    // back to a distorted seed forward that pulls the tail forward down.
    let times = [0.05, 0.15, 0.30, 0.55, 1.00, 1.50, 2.00];
    let market = Market {
        spot: 70.,
        rate: 0.045,
        yield_rate: 0.,
        sigma: 0.25,
        cash: &[],
    };
    let expiries = times
        .iter()
        .enumerate()
        .map(|(j, &t)| {
            let wide = j >= 5;
            paired_expiry(t, (46..=98).step_by(2).map(f64::from), |kind, k| {
                let v = market.price(kind, k, t);
                let half = if wide { 0.03 * k } else { 0.02 };
                let skew = if wide && k < 66. { 0.015 * k } else { 0. };
                let (b, a) = match kind {
                    Call => (v - half - skew, v + half),
                    Put => (v - half, v + half + skew),
                };
                if b > 0.02 {
                    quoted(kind, k, b, a)
                } else {
                    Quote::ask_only(kind, k, a.max(0.05))
                }
            })
        })
        .collect();
    let input = OptionChain::new(SPOT, 0.01, expiries);
    let surface = audited(&input)?;
    let last = surface.expiry(times.len() - 1).unwrap();
    let expected_d = (-market.rate * 2.00).exp();
    let expected_f = market.spot / expected_d;
    assert!(
        (last.forward() - expected_f).abs() < 0.75,
        "far forward drifted: got {} expected ~{expected_f}",
        last.forward()
    );
    assert!(
        (last.discount_factor().unwrap() - expected_d).abs() < 0.015,
        "far discount drifted: got {:?} expected ~{expected_d}",
        last.discount_factor()
    );
    for q in &input.expiries[times.len() - 1].quotes {
        let p = last.price(q.kind, q.strike)?;
        assert!(
            q.bid.is_none_or(|b| p >= b - 0.05) && q.ask.is_none_or(|a| p <= a + 0.05),
            "wide-LEAPS quote outside spread: {q:?} fitted={p}"
        );
    }
    check_mode(&last, 46., 52.);
    Ok(())
}

#[test]
fn tight_long_dated_puts_next_to_wide_neighbors_stay_inside_spread() -> Result<()> {
    // When early expiries imply a slightly lower seed rate than the true long
    // rate, tight long-dated ITM puts initially show larger standardized misses
    // than wide neighbors. Updating weights per iterate lets those tight quotes
    // recover full influence and pull the long discount into the market spread.
    let times = [0.05, 0.15, 0.30, 0.50, 0.80, 1.20, 1.80, 2.40];
    let market = Market {
        spot: 260.,
        rate: 0.050,
        yield_rate: 0.,
        sigma: 0.32,
        cash: &[],
    };
    let expiries = times
        .iter()
        .enumerate()
        .map(|(j, &t)| {
            let long_dated = j >= 6;
            // Lower short-end rate so the seed median underestimates long-end r.
            let local = Market {
                rate: if j < 4 { 0.030 } else { market.rate },
                ..market
            };
            paired_expiry(t, (180..=360).step_by(10).map(f64::from), |kind, k| {
                let half = match kind {
                    _ if !long_dated => 0.05,
                    Put if k == 310. || k == 320. => 0.30,
                    Put if k >= 280. => 2.50,
                    _ => 0.60,
                };
                spread(kind, k, local.price(kind, k, t), half, 0.02)
            })
        })
        .collect();
    let input = OptionChain::new(SPOT, 0.01, expiries);
    let surface = audited(&input)?;
    let mut max_tight_miss = 0_f64;
    for j in [6, 7] {
        let slice = surface.expiry(j).unwrap();
        for q in &input.expiries[j].quotes {
            if q.kind == Put && (q.strike == 310. || q.strike == 320.) {
                let p = slice.price(Put, q.strike)?;
                let out = q
                    .bid
                    .map_or(0., |b| (b - p).max(0.))
                    .max(q.ask.map_or(0., |a| (p - a).max(0.)));
                max_tight_miss = max_tight_miss.max(out);
            }
        }
    }
    assert!(
        max_tight_miss <= 0.05,
        "tight long-dated ITM puts drifted {max_tight_miss:.4} outside spread"
    );
    Ok(())
}

#[test]
fn ultra_liquid_high_spot_and_wide_expiry_resists_wrong_rate_curve() -> Result<()> {
    // A curve off by 200 bp must not displace a wide back expiry behind three liquid books.
    let market = Market {
        spot: 5000.0,
        rate: 0.04,
        yield_rate: 0.0,
        sigma: 0.18,
        cash: &[],
    };
    let book = |t, start, step, half| {
        paired_expiry(t, (start..=5600).step_by(step).map(f64::from), |kind, k| {
            spread(kind, k, market.price(kind, k, t), half, 0.05)
        })
    };
    let mut expiries = [0.25, 0.50, 0.75].map(|t| book(t, 4400, 50, 0.05)).to_vec();
    expiries.push(book(1.25, 4800, 100, 25.));
    let mut base_input = OptionChain::new(SPOT, 0.05, expiries);
    base_input.spot_ref = Some(market.spot);
    let baseline = crate::unfold(&base_input)?;
    assert!(baseline.audit.as_ref().unwrap().passed);
    let base_inside = baseline.diagnostics.quote_fit.inside_spread_pct;
    let base_rates = baseline.surface.carry().zero_rates().unwrap();

    for wrong_rate in [0.06, 0.02] {
        let mut input = base_input.clone();
        input.rate_curve = [0.25, 1.25]
            .map(|t| crate::RatePoint::new(t, wrong_rate))
            .into();
        let fit = crate::unfold(&input)?;
        assert!(fit.audit.as_ref().unwrap().passed);
        let inside = fit.diagnostics.quote_fit.inside_spread_pct;
        assert!(
            inside >= base_inside - 1.,
            "rate {wrong_rate}: {inside} vs {base_inside}"
        );
        let rates = fit.surface.carry().zero_rates().unwrap();
        for &r in &rates[..3] {
            assert!(
                (r - market.rate).abs() < 0.002,
                "rate {wrong_rate}: {rates:?}"
            );
        }
        let shift = rates[3] - base_rates[3];
        assert!(shift.abs() < 0.0035, "rate {wrong_rate}: {shift}");
    }
    Ok(())
}

#[test]
fn discrete_dividend_spot_converges_cleanly_under_shifted_rate_curves() -> Result<()> {
    // Multi-expiry American spot chain with discrete cash dividends under ±200bp
    // shifted rate curves exercises FundingPrior freezing and basis_move damping
    // across both Select and Debias stages.
    let times = [0.10, 0.35, 0.60, 0.85, 1.50, 2.50];
    let true_rate = 0.05;
    let cash = [(0.225, 2.5), (0.725, 2.5)];
    let market = Market {
        spot: 100.0,
        rate: true_rate,
        yield_rate: 0.0,
        sigma: 0.20,
        cash: &cash,
    };
    let expiries = times
        .map(|t| {
            paired_expiry(t, (79..=127).step_by(3).map(f64::from), |kind, k| {
                spread(kind, k, market.price(kind, k, t), 0.01, 0.01)
            })
        })
        .into();
    let mut input = american_spot(market.spot, expiries);
    let cfg = FitConfig::default();
    let (base, passes) = fit_american_spot_with_passes(&input, &cfg)?;
    assert!(passes <= 25, "{passes} passes");
    assert_eq!(base.carry().dividends().unwrap().len(), 2);
    for shift in [-0.02, 0.02] {
        let curve = |t| crate::RatePoint::new(t, true_rate + shift);
        input.rate_curve = vec![curve(times[0]), curve(*times.last().unwrap())];
        let (surface, passes) = fit_american_spot_with_passes(&input, &cfg)?;
        assert!(passes <= 32, "shift {shift}: {passes} passes");
        let carry = surface.carry();
        let events = carry.dividends().unwrap();
        assert_eq!(events.len(), 2, "{events:?}");
        for (event, &(ex, amount)) in events.iter().zip(&cash) {
            let pv = amount * (-true_rate * ex).exp();
            assert!((event.present_value - pv).abs() < 0.05, "{event:?} vs {pv}");
        }
        for &rate in carry.zero_rates().unwrap().iter() {
            assert!(
                (rate - true_rate).abs() < 0.002,
                "shift {shift}: rate {rate}"
            );
        }
    }
    Ok(())
}

#[test]
fn sparse_unanchored_wings_converge_across_an_exercise_switch() -> Result<()> {
    // Tighten the long chain to resolve the stopping switch in the
    // last expiry's upper-wing put at the first down node.
    let years = [0.79, 1.24, 1.83, 2.35, 2.89, 3.47, 4.03, 4.61];
    let minutes = [6.9, 15., 37., 85., 160., 318.].map(|m| m / (365. * 1440.));
    for (spot, tick, sigma, times, spacing, tol) in [
        (24352., 4.346, 0.119, &years[..], 0.1, 0.001),
        (20224., 0.256, 0.39, &minutes[..], 0.001, 0.1),
    ] {
        let half = tick * 3.;
        let market = Market {
            spot,
            rate: 0.04,
            yield_rate: 0.02,
            sigma,
            cash: &[],
        };
        let strikes = [-4, -3, -2, -1, 1, 2, 3, 4]
            .into_iter()
            .map(|i| spot * (1. + spacing * f64::from(i)));
        let expiries = market.expiries(times, strikes, half, half);
        let input = OptionChain::new(SPOT, tick, expiries);
        let mut cfg = FitConfig::default();
        cfg.american.tolerance_ticks = tol;
        fit_american_spot(&input, &cfg)?;
    }
    Ok(())
}
