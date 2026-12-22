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

//! Public contract, price recovery and arbitrage checks for direct American fits.

use approx::assert_abs_diff_eq;
use tests_integration::reference_call;
use unfold_core::AmericanSolver;
use unfold_core::CarrySource;
use unfold_core::ContractSpec;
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
use unfold_core::Result;
use unfold_core::config::AmericanSolver::Direct;
use unfold_core::config::AmericanSolver::Stripped;
use unfold_core::score_quotes;
use unfold_core::unfold;
use unfold_core::unfold_with;

fn direct() -> FitConfig {
    let mut cfg = FitConfig::default();
    cfg.american.solver = Direct;
    cfg.american.min_tree_steps = 120;
    cfg
}

#[test]
fn solver_choice_preserves_validation_and_european_fits() -> Result<()> {
    assert_eq!(
        FitConfig::default().american.solver,
        AmericanSolver::Stripped
    );
    for solver in [Stripped, Direct] {
        let mut cfg = FitConfig::default();
        cfg.american.solver = solver;
        cfg.american.min_tree_steps = 2;
        Engine::new(cfg.clone())?;
        cfg.american.min_tree_steps = 1;
        assert!(matches!(Engine::new(cfg), Err(e) if e.kind() == ErrorKind::InvalidInput));
    }
    let mut linear = skewed_futures();
    linear.spec = ContractSpec::linear_futures(European, FuturesStyle);
    let mut inverse = linear.clone();
    inverse.spec = ContractSpec::inverse_spot();
    inverse.tick /= 100.;
    for expiry in &mut inverse.expiries {
        expiry.delivery = None;
        for quote in &mut expiry.quotes {
            *quote.bid.as_mut().unwrap() /= 100.;
            *quote.ask.as_mut().unwrap() /= 100.;
        }
    }
    for chain in [linear, inverse] {
        let base = unfold(&chain)?;
        let mut cfg = FitConfig::default();
        cfg.american.solver = Direct;
        let fit = unfold_with(&chain, &cfg)?;
        assert_eq!(fit.surface.to_snapshot(), base.surface.to_snapshot());
        assert_eq!(fit.diagnostics.quote_fit, base.diagnostics.quote_fit);
        assert_eq!(fit.diagnostics.american_iterations, 0);
    }
    Ok(())
}

// Independent binomial rollback with a cash dividend at 3/8 year. The
// discounted ex-dividend stock is a martingale, as is the futures price.
fn book(
    steps: usize,
    delivery: Option<&str>,
    level: f64,
    dividend: f64,
    spread: f64,
) -> ExpiryQuotes {
    book_at_rate(steps, delivery, level, dividend, spread, 0.03, 2.)
}

fn book_at_rate(
    steps: usize,
    delivery: Option<&str>,
    level: f64,
    dividend: f64,
    spread: f64,
    rate: f64,
    spacing: f64,
) -> ExpiryQuotes {
    const DT: f64 = 1. / 800.;
    const EX: usize = 300;
    let discount = (-rate * DT).exp();
    let up = (0.09 * DT.sqrt()).exp();
    let p = 1. / (1. + up);
    let pv = if steps < EX {
        0.
    } else {
        dividend * discount.powi(EX as i32)
    };
    let price = |strike: f64, sign: f64| {
        let mut values = vec![0.; steps + 2];
        for n in (0..=steps).rev() {
            let growth = if delivery.is_some() {
                1.
            } else {
                discount.powi(-(n as i32))
            };
            let mut stock = (level - pv) * growth * up.powi(-(n as i32));
            // Exercise a call before the payment and a put after it.
            let cash = if n < EX || (n == EX && sign > 0.) {
                pv * growth
            } else {
                0.
            };
            for i in 0..=n {
                let hold = discount * ((1. - p) * values[i] + p * values[i + 1]);
                values[i] = hold.max(sign * (stock + cash - strike));
                stock *= up * up;
            }
        }
        values[0]
    };
    let mut quotes = Vec::new();
    let wing = (16. / spacing) as i32;
    for offset in -wing..=wing {
        let k = level + spacing * f64::from(offset);
        for (kind, sign) in [(Call, 1.), (Put, -1.)] {
            let mid = price(k, sign);
            let quote = match kind {
                Call => Quote::call,
                Put => Quote::put,
            };
            quotes.push(if mid <= spread {
                Quote::ask_only(kind, k, mid + spread)
            } else {
                quote(k, mid - spread, mid + spread)
            });
        }
    }
    let mut e = ExpiryQuotes::new(steps as f64 * DT, quotes);
    e.delivery = delivery.map(str::to_owned);
    e
}

fn spot(dividend: f64, spread: f64) -> OptionChain {
    let expiries = [100, 200, 400, 500, 600].map(|n| book(n, None, 100., dividend, spread));
    let mut chain = OptionChain::new(ContractSpec::linear_spot(American), 0.01, expiries.into());
    chain.spot_ref = Some(100.);
    chain
}

fn check_prices(chain: &OptionChain, fit: &Fit) -> Result<()> {
    let audit = fit.audit.as_ref().unwrap();
    assert!(
        audit.passed && audit.shape.passed && audit.distribution.passed,
        "{audit:?}"
    );
    assert!(audit.distribution.min_density >= 0.);
    assert_eq!(
        audit.calendar.and_then(|c| c.passed),
        (chain.expiries.len() > 1).then_some(true)
    );
    assert!(fit.diagnostics.american_iterations > 0);
    assert_eq!(fit.surface.expiries().len(), chain.expiries.len());
    for (expiry, input) in fit.surface.expiries().zip(&chain.expiries) {
        let exercise = if chain.spec.is_futures() {
            expiry.forward()
        } else {
            fit.surface.carry().spot().unwrap()
        };
        for q in &input.quotes {
            let intrinsic = match q.kind {
                Call => exercise - q.strike,
                Put => q.strike - exercise,
            };
            let price = expiry.price(q.kind, q.strike)?;
            assert!(price.is_finite() && price >= intrinsic.max(0.) - 1e-10);
        }
    }
    Ok(())
}

fn check_quality(fit: &Fit) {
    let score = fit.diagnostics.quote_fit;
    assert!(
        score.inside_spread_pct >= 95. && score.within_one_tick_pct >= 99.,
        "{score:?}"
    );
}

#[test]
fn spot_recovers_cash_and_orders_both_rights_across_exercise_dates() -> Result<()> {
    let cfg = direct();
    for (cash, spread) in [(0., 0.01), (1.5, 0.1)] {
        let chain = spot(cash, spread);
        let fit = unfold_with(&chain, &cfg)?;
        check_prices(&chain, &fit)?;
        check_quality(&fit);
        let first = fit.surface.expiry(0).unwrap();
        assert!(first.price(Put, 116.)? - first.european_price(Put, 116.)? > 10. * chain.tick);
        let audit = fit.audit.as_ref().unwrap();
        let calendar = audit.calendar.unwrap();
        assert_eq!((calendar.checked_pairs, calendar.passed), (4, Some(true)));
        let fixed = audit.american_calendar.as_ref().unwrap();
        assert_eq!(
            (fixed.checked_pairs, fixed.comparisons, fixed.passed),
            (4, chain.expiries[0].quotes.len() * 4, Some(true))
        );
        for (j, expiry) in chain.expiries.iter().enumerate().take(4) {
            let lo = fit.surface.expiry(j).unwrap();
            let hi = fit.surface.expiry(j + 1).unwrap();
            for q in &expiry.quotes {
                assert!(
                    lo.price(q.kind, q.strike)? <= hi.price(q.kind, q.strike)? + fixed.tolerance
                );
            }
        }
        let events = fit.surface.carry().dividends().unwrap();
        if cash == 0. {
            assert!(events.is_empty());
        } else {
            let [event] = events else {
                panic!("expected one cash dividend, got {events:?}")
            };
            assert_eq!((event.earliest, event.latest), (0.25, 0.5));
            assert_abs_diff_eq!(event.estimated_cash, cash, epsilon = 5. * chain.tick);
        }
    }
    Ok(())
}

#[test]
fn dense_spot_book_keeps_the_payment_and_scores_the_accepted_surface() -> Result<()> {
    // 1,290 distinct quotes across linked expiries exercise the warm probes.
    let expiries =
        [100, 200, 400, 500, 600].map(|n| book_at_rate(n, None, 100., 1.5, 0.1, 0.03, 0.25));
    let mut chain = OptionChain::new(ContractSpec::linear_spot(American), 0.01, expiries.into());
    chain.spot_ref = Some(100.);
    let mut cfg = direct();
    cfg.american.min_tree_steps = 20;
    let fit = unfold_with(&chain, &cfg)?;
    check_prices(&chain, &fit)?;
    let fixed = fit
        .audit
        .as_ref()
        .unwrap()
        .american_calendar
        .as_ref()
        .unwrap();
    assert_eq!((fixed.checked_pairs, fixed.passed), (4, Some(true)));
    assert_eq!(
        fit.diagnostics.quote_fit,
        score_quotes(&fit.surface, &chain, 1e-4)?
    );
    let events = fit.surface.carry().dividends().unwrap();
    let [event] = events else {
        panic!("expected one cash dividend, got {events:?}")
    };
    assert_eq!((event.earliest, event.latest), (0.25, 0.5));
    assert_abs_diff_eq!(event.estimated_cash, 1.5, epsilon = 0.1);
    Ok(())
}

#[test]
fn interleaved_futures_preserve_carry_and_prices_under_quote_permutation() -> Result<()> {
    let cfg = direct();
    let mut chain = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        0.01,
        vec![
            book(200, Some("A"), 100., 0., 0.03),
            book(300, Some("B"), 120., 0., 0.03),
            book(400, Some("A"), 100., 0., 0.03),
        ],
    );
    let fit = unfold_with(&chain, &cfg)?;
    check_prices(&chain, &fit)?;
    check_quality(&fit);
    let calendar = fit.audit.unwrap().calendar.unwrap();
    assert_eq!(
        (
            calendar.checked_pairs,
            calendar.skipped_pairs,
            calendar.passed
        ),
        (1, 2, Some(true))
    );
    for e in &mut chain.expiries {
        e.quotes.reverse();
    }
    let reordered = unfold_with(&chain, &cfg)?;
    for (j, level) in [100., 120., 100.].into_iter().enumerate() {
        let a = fit.surface.expiry(j).unwrap();
        let b = reordered.surface.expiry(j).unwrap();
        assert_abs_diff_eq!(a.forward(), level, epsilon = chain.tick);
        assert_abs_diff_eq!(a.forward(), b.forward(), epsilon = 1e-7);
        assert_abs_diff_eq!(
            a.discount_factor().unwrap(),
            b.discount_factor().unwrap(),
            epsilon = 1e-7
        );
        for q in &chain.expiries[j].quotes {
            assert_abs_diff_eq!(
                a.price(q.kind, q.strike)?,
                b.price(q.kind, q.strike)?,
                epsilon = 1e-6
            );
        }
    }
    Ok(())
}

fn skewed_futures() -> OptionChain {
    let expiry = |t| {
        let mut quotes = Vec::new();
        for k in (50..=140).step_by(3).map(f64::from) {
            // A crash component leaves the mean futures price at 100.
            let call = 13. * reference_call(k / 65., 0.45 * 0.45 * t)
                + 87. * reference_call(k / 108.75, 0.18 * 0.18 * t);
            let put = call + k - 100.;
            let width = 0.01 + 0.01 * call.min(put);
            quotes.push(Quote::call(k, call - width, call + width));
            quotes.push(Quote::put(k, put - width, put + width));
        }
        let mut e = ExpiryQuotes::new(t, quotes);
        e.delivery = Some("A".into());
        e
    };
    OptionChain::new(
        ContractSpec::linear_futures(American, FuturesStyle),
        0.01,
        vec![expiry(0.5), expiry(0.75)],
    )
}

#[test]
fn steep_left_wing_survives_anchoring_and_scores_the_original_spreads() -> Result<()> {
    let mut cfg = direct();
    cfg.spline.anchor_weight = 1e4;
    let engine = Engine::new(cfg.clone())?;
    let mut chain = skewed_futures();
    let clean = engine.fit(&chain)?;
    check_prices(&chain, &clean)?;
    let quality = clean.diagnostics.quote_fit;
    assert!(
        quality.inside_spread_pct >= 90. && quality.within_one_tick_pct >= 90.,
        "{quality:?}"
    );
    let front = clean.surface.expiry(0).unwrap();
    assert!(front.iv(50.)?.unwrap() > 1.5 * front.iv(100.)?.unwrap());
    // Drop the lower wing, retaining one impossible bid at the edge.
    let quotes = &mut chain.expiries[0].quotes;
    quotes.retain(|q| q.strike >= 86. || q.strike == 50.);
    quotes[1] = Quote::put(50., 55., 56.);
    let plain = engine.fit(&chain)?;

    let fit = engine.fit_anchored(&chain, &clean.surface)?;
    check_prices(&chain, &fit)?;
    let reference = front.price(Put, 65.)?;
    let anchored = fit.surface.expiry(0).unwrap().price(Put, 65.)?;
    let unanchored = plain.surface.expiry(0).unwrap().price(Put, 65.)?;
    assert!(
        (anchored - reference).abs() + chain.tick < (unanchored - reference).abs(),
        "{reference} {anchored} {unanchored}"
    );
    let score = score_quotes(&fit.surface, &chain, 1e-4)?;
    assert_eq!(fit.diagnostics.quote_fit, score);
    assert!(score.max_outside_price >= 5.);
    Ok(())
}

#[test]
fn direct_fails_when_the_iteration_budget_runs_out() -> Result<()> {
    let chain = skewed_futures();
    let mut cfg = direct();
    cfg.american.max_iterations = 1;
    assert_eq!(
        unfold_with(&chain, &cfg).unwrap_err().kind(),
        ErrorKind::SolverFailure
    );
    cfg.american.max_iterations = FitConfig::default().american.max_iterations;
    unfold_with(&chain, &cfg)?;
    Ok(())
}

#[test]
fn nonpositive_crossings_cannot_poison_the_spot_seed() {
    let broken = |t, excess| {
        let quotes = [90., 95., 100., 105., 110.]
            .into_iter()
            .flat_map(|k| {
                let put = k + excess;
                [
                    Quote::call(k, 0.99, 1.01),
                    Quote::put(k, put - 0.01, put + 0.01),
                ]
            })
            .collect();
        ExpiryQuotes::new(t, quotes)
    };
    let mut chain = OptionChain::new(
        ContractSpec::linear_spot(American),
        0.01,
        vec![
            broken(0.25, 11.),
            broken(0.5, 21.),
            book(600, None, 100., 0., 0.01),
        ],
    );
    chain.spot_ref = Some(100.);
    match unfold_with(&chain, &direct()) {
        Ok(fit) => assert!(fit.audit.unwrap().passed),
        Err(e) => assert!(
            matches!(
                e.kind(),
                ErrorKind::SolverFailure | ErrorKind::InsufficientQuotes
            ),
            "{e:?}"
        ),
    }
}

#[test]
fn clean_expiries_recover_from_negative_front_crossings() -> Result<()> {
    let mut chain = spot(0., 0.01);
    // Inflated put asks make every paired midpoint imply a negative
    // crossing, but leave the true prices inside the quoted spreads.
    for q in &mut chain.expiries[0].quotes {
        if q.kind == Put {
            q.ask = Some(250.);
        }
    }
    let mut cfg = direct();
    cfg.american.min_tree_steps = 20;
    let fit = unfold_with(&chain, &cfg)?;
    check_prices(&chain, &fit)?;
    let carry = fit.surface.carry();
    assert!(carry.spot().is_some_and(|s| s.is_finite() && s > 0.));
    for &value in carry
        .forwards()
        .iter()
        .chain(carry.discount_factors().unwrap())
    {
        assert!(value.is_finite() && value > 0.);
    }
    Ok(())
}

// Two lower-strike asks cap the call at 3. The rejection allowance is
// four ticks plus the two-tick spread, so the boundary is 3.06.
fn vertical(t: f64, bid: f64, ordinary: bool) -> ExpiryQuotes {
    let mut quotes = vec![
        Quote::ask_only(Call, 98., 3.),
        Quote::call(99., 2.98, 3.),
        Quote::call(100., bid, bid + 0.02),
        Quote::put(100., 2.99, 3.01),
    ];
    if ordinary {
        quotes.push(Quote::put(99., 1.98, 2.));
    }
    let mut expiry = ExpiryQuotes::new(t, quotes);
    expiry.delivery = Some("A".into());
    expiry
}

#[test]
fn unrelated_delivery_cannot_screen_a_single_expiry() -> Result<()> {
    let mut chain = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        0.01,
        vec![vertical(0.25, 3.07, false)],
    );
    let cfg = direct();
    let alone = unfold_with(&chain, &cfg)?;
    chain.expiries.push(book(400, Some("B"), 120., 0., 0.03));
    let combined = unfold_with(&chain, &cfg)?;
    let a = alone.surface.expiry(0).unwrap();
    let b = combined.surface.expiry(0).unwrap();
    assert_abs_diff_eq!(a.forward(), b.forward(), epsilon = 1e-7);
    assert_abs_diff_eq!(
        a.discount_factor().unwrap(),
        b.discount_factor().unwrap(),
        epsilon = 1e-7
    );
    for q in &chain.expiries[0].quotes {
        assert_abs_diff_eq!(
            a.price(q.kind, q.strike)?,
            b.price(q.kind, q.strike)?,
            epsilon = 1e-6
        );
    }
    Ok(())
}

#[test]
fn vertical_screen_removes_only_bids_beyond_the_allowance() -> Result<()> {
    let fit = |bid, ordinary| {
        let chain = OptionChain::new(
            ContractSpec::linear_futures(American, FuturesStyle),
            0.01,
            vec![vertical(0.25, bid, ordinary), vertical(0.5, bid, ordinary)],
        );
        unfold_with(&chain, &direct())
    };
    for (bid, ordinary, expected) in [(3.05, false, 1), (3.05, true, 2), (3.07, true, 1)] {
        let fitted = fit(bid, ordinary)?;
        assert_eq!(
            fitted.surface.carry().sources(),
            &[CarrySource::JointFit {
                parity_pairs: expected,
                public_forward_weight: None,
            }; 2]
        );
    }
    assert_eq!(
        fit(3.07, false).unwrap_err().kind(),
        ErrorKind::InsufficientQuotes
    );
    Ok(())
}

#[test]
fn negative_rates_require_opt_in() -> Result<()> {
    let expiries = [200, 400, 600].map(|n| book_at_rate(n, None, 100., 0., 0.01, -0.03, 2.));
    let mut chain = OptionChain::new(ContractSpec::linear_spot(American), 0.01, expiries.into());
    chain.spot_ref = Some(100.);
    for allowed in [false, true] {
        let mut cfg = direct();
        cfg.carry.allow_negative_rates = allowed;
        let fit = unfold_with(&chain, &cfg)?;
        check_prices(&chain, &fit)?;
        let mut previous = 1.;
        for expiry in fit.surface.expiries() {
            let d = expiry.discount_factor().unwrap();
            assert!(
                if allowed { d > previous } else { d <= previous },
                "{previous} -> {d}"
            );
            previous = d;
        }
    }
    Ok(())
}

#[test]
fn single_spot_expiry_needs_no_calendar_refinement_or_reference() -> Result<()> {
    let mut cfg = direct();
    cfg.spline.max_cal_refinements = 0;
    let mut chain = OptionChain::new(
        ContractSpec::linear_spot(American),
        0.01,
        vec![book(200, None, 100., 0., 0.01)],
    );
    for reference in [Some(100.), None] {
        chain.spot_ref = reference;
        let fit = unfold_with(&chain, &cfg)?;
        check_prices(&chain, &fit)?;
        check_quality(&fit);
    }
    chain.spot_ref = Some(100.);
    chain.expiries.push(book(400, None, 100., 0., 0.01));
    let fit = unfold_with(&chain, &cfg)?;
    check_prices(&chain, &fit)?;
    check_quality(&fit);
    let calendar = fit.audit.unwrap().american_calendar.unwrap();
    assert_eq!((calendar.checked_pairs, calendar.passed), (1, Some(true)));
    Ok(())
}
