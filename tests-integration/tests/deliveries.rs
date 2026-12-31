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

//! Delivery-level carry, smile and calendar regressions.

use std::f64::consts::TAU;

use approx::assert_abs_diff_eq;
use approx::assert_abs_diff_ne;
use tests_integration::TestResult;
use tests_integration::reference_american_futures;
use tests_integration::reference_call;
use unfold_core::CarryQuery;
use unfold_core::ContractSpec;
use unfold_core::Engine;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::QuoteSelection;
use unfold_core::Surface;
use unfold_core::score_quotes;
use unfold_core::unfold;
use unfold_core::unfold_with;

fn expiry(t: f64, atm: f64, delivery: Option<&str>) -> ExpiryQuotes {
    let mut e = ExpiryQuotes::new(t, Vec::new());
    e.delivery = delivery.map(str::to_owned);
    let variance = TAU * (atm / 100.0).powi(2);
    for k in [94.0, 96.0, 98.0, 100.0, 102.0, 104.0, 106.0] {
        let call = 100.0 * reference_call(k / 100.0, variance);
        let put = call + k - 100.0;
        e.quotes.push(Quote::call(k, call - 0.01, call + 0.01));
        e.quotes.push(Quote::put(k, put - 0.01, put + 0.01));
    }
    e
}

fn pair(t: f64, k: f64, bid: f64, ask: f64) -> ExpiryQuotes {
    ExpiryQuotes::new(t, vec![Quote::call(k, bid, ask), Quote::put(k, bid, ask)])
}

fn chain(expiries: Vec<ExpiryQuotes>) -> OptionChain {
    let spec = ContractSpec::linear_futures(European, FuturesStyle);
    OptionChain::new(spec, 0.01, expiries)
}

fn atm(s: &Surface, j: usize) -> TestResult<f64> {
    let e = s.expiry(j).ok_or("missing expiry")?;
    Ok(100.0 * e.pricer().normalized().european_price(Call, 1.0)?)
}

#[test]
fn independent_expiries_allow_decreasing_calls_and_fit_separate_smiles() -> TestResult {
    let mut input = chain(vec![expiry(0.25, 3.0, None), expiry(0.5, 1.5, None)]);
    let s = unfold(&input)?.surface;
    assert!(atm(&s, 0)? > atm(&s, 1)? + 1.0);

    input.expiries[1].quotes.retain(|q| q.strike != 100.0);
    let joint = atm(&unfold(&input)?.surface, 1)?;
    input.expiries.remove(0);
    let single = atm(&unfold(&input)?.surface, 0)?;
    assert_abs_diff_eq!(joint, single, epsilon = input.tick);
    Ok(())
}

#[test]
fn interleaved_expiries_share_only_their_delivery_forward_and_calendar() -> TestResult {
    let mut input = chain(vec![
        expiry(0.25, 3.0, Some("A")),
        expiry(0.5, 1.5, Some("A")),
    ]);
    input.spec = ContractSpec::linear_futures(European, Upfront);
    input.expiries[1].quotes.retain(|q| q.kind == Call);
    input.expiries.push(expiry(0.375, 1.5, Some("B")));
    let fit = unfold(&input)?;
    let s = &fit.surface;
    let check = fit.audit.and_then(|a| a.calendar).ok_or("no calendar")?;
    assert_eq!((check.checked_pairs, check.skipped_pairs), (1, 2));
    assert_eq!(check.passed, Some(true));
    let f = s.carry().forwards();
    assert_eq!(f[0], f[2]);
    assert!(atm(s, 0)? > atm(s, 1)? + 0.5);
    assert!(atm(s, 0)? <= atm(s, 2)? + 100.0 * check.tolerance);
    Ok(())
}

#[test]
fn sparse_smiles_stay_with_their_delivery() -> TestResult {
    let observed = |k, variance| {
        let mid = 100.0 * reference_call(k / 100.0, variance);
        Quote::call(k, mid - 0.01, mid + 0.01)
    };
    let slice = |t, id: &str, quote| {
        let mut e = ExpiryQuotes::new(t, vec![quote]);
        e.delivery = Some(id.into());
        e.public_forward = Some(100.0);
        e
    };
    let fit = |other| -> TestResult<Surface> {
        let missing = |t| slice(t, "A", Quote::ask_only(Call, 100.0, 20.0));
        // A's total variance falls, but the earlier wing and later ATM can coexist.
        let input = chain(vec![
            missing(0.1),
            slice(0.2, "A", observed(115.0, 0.04)),
            slice(0.3, "B", observed(100.0, other)),
            missing(0.4),
            slice(0.5, "A", observed(100.0, 0.03)),
            missing(0.6),
        ]);
        let fit = unfold(&input)?;
        assert!(fit.audit.unwrap().passed);
        for j in [1, 2, 4] {
            let q = &input.expiries[j].quotes[0];
            let mid = (q.bid.unwrap() + q.ask.unwrap()) / 2.0;
            let price = fit.surface.expiry(j).unwrap().price(Call, q.strike)?;
            assert_abs_diff_eq!(price, mid, epsilon = input.tick);
        }
        Ok(fit.surface)
    };
    let low = fit(0.01)?;
    let high = fit(0.16)?;
    for j in [0, 1, 3, 4, 5] {
        let a = low.expiry(j).unwrap();
        let b = high.expiry(j).unwrap();
        for k in [85.0, 100.0, 115.0] {
            assert_abs_diff_eq!(a.price(Call, k)?, b.price(Call, k)?, epsilon = 1e-4);
            assert_abs_diff_eq!(
                a.distribution().density(k),
                b.distribution().density(k),
                epsilon = 1e-4
            );
        }
    }
    Ok(())
}

#[test]
fn interleaved_deliveries_survive_expiry_and_quote_permutations() -> TestResult {
    let mut input = chain(vec![
        expiry(0.25, 2.0, Some("A")),
        expiry(0.375, 1.5, Some("B")),
        expiry(0.50, 3.0, Some("A")),
        expiry(0.625, 2.5, Some("B")),
    ]);
    // Shift B's strikes and forward together. Each delivery must supply
    // the missing forward at the opposite end of its calendar.
    for j in [1, 3] {
        for quote in &mut input.expiries[j].quotes {
            quote.strike += 10.0;
        }
    }
    for j in [0, 3] {
        input.expiries[j].quotes.retain(|q| q.kind == Call);
    }
    let original = unfold(&input)?.surface;
    input.expiries.reverse();
    for e in &mut input.expiries {
        e.quotes.reverse();
    }
    let fit = unfold(&input)?;
    let check = fit.audit.and_then(|a| a.calendar).ok_or("no calendar")?;
    assert_eq!((check.checked_pairs, check.skipped_pairs), (2, 3));
    assert_eq!(check.passed, Some(true));
    let expected = [
        (0.25, Some("A"), 100.0),
        (0.375, Some("B"), 110.0),
        (0.50, Some("A"), 100.0),
        (0.625, Some("B"), 110.0),
    ];
    for (j, (maturity, delivery, forward)) in expected.into_iter().enumerate() {
        let before = original.expiry(j).ok_or("missing original expiry")?;
        let after = fit.surface.expiry(j).ok_or("missing reordered expiry")?;
        for e in [before, after] {
            assert_eq!((e.maturity(), e.delivery()), (maturity, delivery));
            assert_abs_diff_eq!(e.forward(), forward, epsilon = input.tick);
        }
        let strikes = [-3.0, 0.0, 3.0].map(|offset| (Call, forward + offset));
        assert_abs_diff_eq!(
            before.prices(&strikes)?,
            after.prices(&strikes)?,
            epsilon = 1e-7
        );
    }
    Ok(())
}

#[test]
fn unrelated_price_levels_do_not_reweight_published_forwards() -> TestResult {
    let forward = |other| -> TestResult<f64> {
        let mut a = pair(0.25, 100.0, 2.985, 3.015);
        a.public_forward = Some(100.06);
        let fit = unfold(&chain(vec![a, pair(0.5, other, 2.985, 3.015)]))?;
        Ok(fit.surface.carry().forwards()[0])
    };
    let low = forward(50.0)?;
    let high = forward(200.0)?;
    assert_abs_diff_eq!(low, high, epsilon = 1e-5);
    assert!(low > 100.0, "{low}");
    Ok(())
}

#[test]
fn anchoring_and_scoring_respect_delivery_ids() -> TestResult {
    let mut cfg = FitConfig::default();
    cfg.spline.anchor_weight = 100.0;
    let engine = Engine::new(cfg)?;
    let mut rolled = pair(0.375, 100.0, 1.0, 5.0);
    rolled.delivery = Some("B".into());
    let mut next = chain(vec![rolled]);
    let price = |other| -> TestResult<f64> {
        let old = chain(vec![
            expiry(0.25, 1.5, Some("B")),
            expiry(0.375, other, Some("A")),
            expiry(0.5, 2.0, Some("B")),
            expiry(0.75, 4.0, Some("B")),
        ]);
        let previous = engine.fit(&old)?.surface;
        atm(&engine.fit_anchored(&next, &previous)?.surface, 0)
    };
    let s = engine.fit(&next)?.surface;
    let anchored = price(1.5)?;
    let unanchored = atm(&s, 0)?;
    assert!(anchored.is_finite() && unanchored.is_finite());
    assert_abs_diff_ne!(anchored, unanchored, epsilon = next.tick);
    assert_abs_diff_eq!(anchored, price(6.0)?, epsilon = next.tick);
    score_quotes(&s, &next, 0.0)?;
    next.expiries[0].delivery = Some("C".into());
    let score = score_quotes(&s, &next, 0.0);
    assert!(matches!(score, Err(e) if e.kind() == ErrorKind::InsufficientQuotes));
    Ok(())
}

#[test]
fn delivery_requires_an_anchor_and_a_valid_futures_id() -> TestResult {
    let mut input = chain(vec![expiry(0.25, 3.0, None), expiry(0.5, 1.5, Some("far"))]);
    unfold(&input)?;
    let mut unanchored = input.clone();
    unanchored.expiries[1].quotes.retain(|q| q.kind == Call);
    let err = unfold(&unanchored)
        .err()
        .ok_or("borrowed another forward")?;
    assert_eq!(err.kind(), ErrorKind::InsufficientQuotes);

    for (spec, id) in [
        (input.spec, " "),
        (ContractSpec::linear_spot(European), "A"),
        (ContractSpec::inverse_spot(), "A"),
    ] {
        input.spec = spec;
        input.expiries[1].delivery = None;
        input.validate()?;
        input.expiries[1].delivery = Some(id.into());
        let err = input.validate().err().ok_or("accepted invalid delivery")?;
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }
    Ok(())
}

#[test]
fn weekly_upfront_futures_fit_with_or_without_a_published_forward() -> TestResult {
    let weekly = |days: f64, published| {
        let t = days / 365.0;
        let d = (-0.02 * t).exp();
        let mut e = ExpiryQuotes::new(t, Vec::new());
        e.delivery = Some("A".into());
        e.public_forward = published;
        let bid = |price: f64| (price * 100.0).floor() * 0.01;
        for k in [99.75, 100.0, 100.25] {
            let call = d * 100.0 * reference_call(k / 100.0, 0.2 * 0.2 * t);
            let put = call + d * (k - 100.0);
            e.quotes.push(Quote::call(k, bid(call), bid(call) + 0.01));
            e.quotes.push(Quote::put(k, bid(put), bid(put) + 0.01));
        }
        e
    };
    let spec = ContractSpec::linear_futures(European, Upfront);
    for published in [None, Some(100.0)] {
        let expiries = vec![weekly(7.0, published), weekly(14.0, published)];
        let input = OptionChain::new(spec, 0.01, expiries);
        let fit = unfold(&input)?;
        for &f in fit.surface.carry().forwards() {
            assert_abs_diff_eq!(f, 100.0, epsilon = input.tick);
        }
    }
    Ok(())
}

#[test]
fn a_broken_wing_does_not_change_another_delivery_atm() -> TestResult {
    let slice = |t, id: &str, call| {
        let mut e = ExpiryQuotes::new(
            t,
            vec![
                Quote::put(95.0, 0.99, 1.01),
                call,
                Quote::call(105.0, 0.99, 1.01),
                Quote::call(110.0, 0.19, 0.21),
            ],
        );
        e.delivery = Some(id.into());
        e.public_forward = Some(100.0);
        e
    };
    let mut input = chain(vec![
        slice(0.25, "A", Quote::call(100.0, 3.25, 3.35)),
        slice(0.50, "B", Quote::call(100.0, 2.49, 2.51)),
    ]);
    let clean = atm(&unfold(&input)?.surface, 0)?;
    input.expiries[1].quotes[3] = Quote::call(110.0, 1.09, 1.11);
    let broken = atm(&unfold(&input)?.surface, 0)?;
    assert!(
        (3.25..=3.35).contains(&clean) && (3.25..=3.35).contains(&broken),
        "{clean} vs {broken}"
    );
    assert_abs_diff_eq!(clean, broken, epsilon = 1e-5);
    Ok(())
}

#[test]
fn unlabeled_futures_anchor_only_within_maturity_tolerance() -> TestResult {
    let mut cfg = FitConfig::default();
    cfg.spline.anchor_weight = 100.0;
    let engine = Engine::new(cfg)?;
    let old = chain(vec![expiry(0.25, 1.5, None)]);
    let previous = engine.fit(&old)?.surface;
    let compare = |offset| -> TestResult<_> {
        let next = chain(vec![
            pair(0.25 + offset, 100.0, 1.0, 5.0),
            pair(0.50, 100.0, 1.0, 5.0),
        ]);
        let plain = engine.fit(&next)?.surface;
        let anchored = engine.fit_anchored(&next, &previous)?.surface;
        assert_abs_diff_eq!(
            atm(&anchored, 1)?,
            atm(&plain, 1)?,
            epsilon = 0.25 * next.tick
        );
        Ok((atm(&anchored, 0)?, atm(&plain, 0)?))
    };
    for offset in [0.0, 5e-13] {
        let (anchored, plain) = compare(offset)?;
        assert!(
            plain - anchored > old.tick,
            "offset {offset}: {plain} vs {anchored}"
        );
    }
    let (anchored, plain) = compare(5e-12)?;
    assert_abs_diff_eq!(anchored, plain, epsilon = 1e-6);
    Ok(())
}

#[test]
fn unnamed_futures_roll_by_label_without_reusing_a_maturity() -> TestResult {
    let mut cfg = FitConfig::default();
    cfg.spline.anchor_weight = 100.0;
    let engine = Engine::new(cfg)?;
    let labeled = |mut e: ExpiryQuotes, label: &str| {
        e.label = Some(label.into());
        e
    };
    let next = chain(vec![
        labeled(pair(0.25, 100.0, 1.0, 5.0), "B"),
        labeled(pair(0.50, 100.0, 1.0, 5.0), "C"),
    ]);
    let roll = |old_b| -> TestResult<_> {
        let old = chain(vec![
            labeled(expiry(0.25, 3.0, None), "A"),
            labeled(expiry(0.50, old_b, None), "B"),
        ]);
        let previous = engine.fit(&old)?.surface;
        let surface = engine.fit_anchored(&next, &previous)?.surface;
        Ok((atm(&surface, 0)?, atm(&surface, 1)?))
    };
    let (low_b, low_c) = roll(1.5)?;
    let (high_b, high_c) = roll(4.0)?;
    let unanchored = atm(&engine.fit(&next)?.surface, 1)?;
    assert!(high_b - low_b > next.tick);
    assert_abs_diff_eq!([low_c, high_c], [unanchored; 2], epsilon = 0.25 * next.tick);
    Ok(())
}

fn american_book(delivery: &str, t: f64, f: f64, vol: f64, rate: f64) -> ExpiryQuotes {
    let mut book = ExpiryQuotes::new(t, Vec::new());
    book.delivery = Some(delivery.into());
    book.public_forward = Some(f);
    for offset in -4..=4 {
        let k = f + 2.0 * f64::from(offset);
        for kind in [Call, Put] {
            let quote = if kind == Call {
                Quote::call
            } else {
                Quote::put
            };
            let mid = reference_american_futures(kind, f, k, rate, vol, t / 400., 400);
            book.quotes.push(quote(k, mid - 0.02, mid + 0.02));
        }
    }
    book
}

fn interleaved_american_chain() -> OptionChain {
    OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        0.01,
        vec![
            american_book("A", 0.25, 100., 0.20, 0.01),
            american_book("B", 0.50, 160., 0.45, 0.055),
            american_book("A", 1.00, 100., 0.16, 0.04),
        ],
    )
}

#[test]
fn interleaving_leaves_american_delivery_prices_unchanged() -> unfold_core::Result<()> {
    let mut input = interleaved_american_chain();
    let joint = unfold(&input)?.surface;
    input.expiries.remove(1);
    let alone = unfold(&input)?.surface;
    let rates = joint.carry().zero_rates().unwrap();
    assert!(rates[1] > rates[0] + 0.01, "rates={rates:?}");
    let contracts: Vec<_> = input.expiries[0]
        .quotes
        .iter()
        .map(|q| (q.kind, q.strike))
        .collect();
    for steps in [75, 200] {
        let prices = |s: &Surface, j: usize| {
            let expiry = s.expiry(j).unwrap();
            let pricer = expiry.pricer().with_min_tree_steps(steps)?;
            pricer.prices(&contracts)
        };
        let near = prices(&joint, 0)?;
        let far = prices(&joint, 2)?;
        assert_eq!(near, prices(&alone, 0)?, "A1 at {steps} steps");
        assert_eq!(far, prices(&alone, 1)?, "A2 at {steps} steps");
        for ((q, a), b) in input.expiries[0].quotes.iter().zip(near).zip(far) {
            assert!(b >= a, "{steps} steps {q:?} near={a} far={b}");
        }
    }
    Ok(())
}

#[test]
fn american_snapshots_restore_interleaved_delivery_prices() -> unfold_core::Result<()> {
    let input = interleaved_american_chain();
    let original = unfold(&input)?.surface;
    let restored = Surface::from_snapshot(original.to_snapshot())?;
    for (j, book) in input.expiries.iter().enumerate() {
        let contracts: Vec<_> = book.quotes.iter().map(|q| (q.kind, q.strike)).collect();
        for steps in [75, 200] {
            let prices = |s: &Surface| {
                s.expiry(j)
                    .unwrap()
                    .pricer()
                    .with_min_tree_steps(steps)?
                    .prices(&contracts)
            };
            assert_eq!(
                prices(&original)?,
                prices(&restored)?,
                "expiry {j} at {steps} steps"
            );
        }
    }
    Ok(())
}

#[test]
fn standalone_futures_keep_flat_carry() -> unfold_core::Result<()> {
    let mut input = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        0.01,
        vec![american_book("A", 0.5, 100., 0.20, 0.05)],
    );
    let single = unfold(&input)?.surface;
    input.expiries[0].delivery = None;
    let unnamed = unfold(&input)?.surface;
    for kind in [Call, Put] {
        let price = single.expiry(0).unwrap().price(kind, 100.)?;
        assert_eq!(
            price,
            unnamed.expiry(0).unwrap().price(kind, 100.)?,
            "{kind:?}"
        );
        let reference = reference_american_futures(kind, 100., 100., 0.05, 0.20, 0.5 / 1600., 1600);
        assert_abs_diff_eq!(price, reference, epsilon = 0.03);
        assert!(
            price
                > single
                    .expiry(0)
                    .unwrap()
                    .pricer()
                    .european_price(kind, 100.)?,
            "{kind:?} price={price}"
        );
    }

    Ok(())
}

#[test]
fn margined_delivery_has_no_exercise_premium() -> unfold_core::Result<()> {
    let mut margin = chain(vec![
        expiry(0.25, 3., Some("A")),
        expiry(0.5, 4., Some("A")),
    ]);
    margin.spec = ContractSpec::linear_futures(American, FuturesStyle);
    let fit = unfold(&margin)?;
    let check = fit.audit.unwrap().american_calendar.unwrap();
    assert_eq!((check.total_pairs, check.checked_pairs), (1, 1));
    assert_eq!(check.passed, Some(true));
    let surface = fit.surface;
    for e in surface.expiries() {
        for k in [95., 100., 105.] {
            for kind in [Call, Put] {
                assert_abs_diff_eq!(
                    e.pricer().early_exercise_premium(kind, k)?,
                    0.,
                    epsilon = 1e-10
                );
            }
        }
    }
    Ok(())
}

#[test]
fn american_deliveries_ignore_a_conflicting_publication() -> TestResult {
    let mut a = expiry(0.25, 3., Some("A"));
    a.public_forward = Some(120.);
    let mut b = expiry(0.375, 4., Some("B"));
    for q in &mut b.quotes {
        q.strike *= 1.2;
        q.bid = q.bid.map(|v| v * 1.2);
        q.ask = q.ask.map(|v| v * 1.2);
    }
    let mut input = chain(vec![a, b, expiry(0.5, 5., Some("A"))]);
    input.spec = ContractSpec::linear_futures(unfold_core::ExerciseStyle::American, Upfront);
    for _ in 0..2 {
        let fit = unfold(&input)?;
        assert!(fit.audit.unwrap().passed);
        let carry = fit.surface.carry();
        let f = carry.forwards();
        assert_eq!(f[0], f[2]);
        assert_abs_diff_eq!(f[0], 100., epsilon = input.tick);
        assert_abs_diff_eq!(f[1], 120., epsilon = input.tick);
        assert!(matches!(
            carry.sources()[0],
            unfold_core::CarrySource::JointFit {
                public_forward_weight: Some(0.),
                ..
            }
        ));
        input.expiries.reverse();
    }
    Ok(())
}

#[test]
fn american_default_selects_and_scores_each_delivery_independently() -> TestResult {
    let spec = ContractSpec::linear_futures(American, Upfront);
    let input = |ids: &[usize]| {
        let books = ids
            .iter()
            .map(|&id| {
                let strike = if id % 2 == 0 { 99. } else { 101. };
                let mut book =
                    ExpiryQuotes::new((id + 1) as f64 / 4., vec![Quote::call(strike, 4., 4.1)]);
                book.public_forward = Some(100.);
                book.delivery = Some(id.to_string());
                book
            })
            .collect();
        OptionChain::new(spec, 0.01, books)
    };
    let otm = FitConfig {
        quote_selection: QuoteSelection::OtmOnly,
        ..FitConfig::default()
    };
    assert_eq!(
        unfold_with(&input(&[0, 1]), &otm).unwrap_err().kind(),
        ErrorKind::InsufficientQuotes
    );
    let single = (0..4)
        .map(|j| unfold(&input(&[j])))
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(single[0].surface.quote_selection(), QuoteSelection::All);
    assert_eq!(single[1].surface.quote_selection(), QuoteSelection::OtmOnly);
    for ids in [&[0, 1][..], &[1, 0], &[3, 0, 2, 1]] {
        let mut chain = input(ids);
        let fit = unfold(&chain)?;
        assert_eq!(
            fit.surface.quote_selection(),
            QuoteSelection::ContractDefault
        );
        assert_eq!(fit.diagnostics.quote_fit.n_evaluated_quotes, ids.len());
        for (j, alone) in single.iter().take(ids.len()).enumerate() {
            let joint = fit.surface.expiry(j).unwrap();
            let separate = alone.surface.expiry(0).unwrap();
            assert_abs_diff_eq!(joint.forward(), separate.forward(), epsilon = 1e-6);
            for k in [99., 100., 101.] {
                assert_abs_diff_eq!(
                    joint.price(Call, k)?,
                    separate.price(Call, k)?,
                    epsilon = chain.tick / 100.
                );
            }
        }
        // Additional ITM calls must be scored only by the deliveries using All.
        let mut expected = ids.len();
        for (i, &id) in ids.iter().enumerate() {
            chain.expiries[i].quotes.push(Quote::call(98., 50., 51.));
            if id % 2 == 0 {
                expected += 1;
            }
            let scored = score_quotes(&fit.surface, &chain, 0.)?;
            assert_eq!(scored.n_evaluated_quotes, expected);
        }
    }
    Ok(())
}

#[test]
fn default_selection_is_shared_only_within_a_delivery() -> TestResult {
    for (ids, expected) in [(["A", "B", "A", "C"], 3), (["A", "B", "D", "C"], 4)] {
        let books = ids
            .into_iter()
            .zip([99., 99., 101., 99.])
            .enumerate()
            .map(|(j, (id, k))| {
                let mut book =
                    ExpiryQuotes::new((j + 1) as f64 / 4., vec![Quote::call(k, 4., 4.1)]);
                book.delivery = Some(id.into());
                book.public_forward = Some(100.);
                book
            })
            .collect();
        let mut chain =
            OptionChain::new(ContractSpec::linear_futures(American, Upfront), 0.01, books);
        for _ in 0..2 {
            let fit = unfold(&chain)?;
            assert_eq!(
                fit.surface.quote_selection(),
                QuoteSelection::ContractDefault
            );
            assert_eq!(fit.diagnostics.quote_fit.n_evaluated_quotes, expected);
            assert_eq!(
                score_quotes(&fit.surface, &chain, 0.)?.n_evaluated_quotes,
                expected
            );
            chain.expiries.reverse();
        }
    }
    Ok(())
}

#[test]
fn deliveries_share_the_listed_zero_rate_at_short_maturities() -> TestResult {
    let t = 5e-9;
    let mut b = expiry(t, 1.5, Some("B"));
    for quote in &mut b.quotes {
        quote.bid = quote.bid.map(|v| v * 0.96);
        quote.ask = quote.ask.map(|v| v * 0.96);
    }
    let spec = ContractSpec::linear_futures(European, Upfront);
    let books = vec![
        expiry(2e-9, 2.0, Some("A")),
        b,
        expiry(0.25, 3.0, Some("A")),
    ];
    let fit = unfold(&OptionChain::new(spec, 0.01, books))?;
    let query = |id| CarryQuery {
        delivery: Some(id),
        ..Default::default()
    };
    let curve = fit.surface.carry();
    let a = curve.interpolate_with(t, query("A"))?;
    let b = curve.interpolate_with(t, query("B"))?;
    let discount = b.discount_factor.unwrap();
    assert_ne!(discount, 1.0);
    assert_eq!(a.discount_factor, b.discount_factor);
    assert_eq!(a.zero_rate, b.zero_rate);
    assert_eq!(b.zero_rate.unwrap(), -discount.ln() / t);
    Ok(())
}

fn assert_delivery_interpolation_point(
    surface: &Surface,
    query: CarryQuery<'_>,
    f: f64,
    t: f64,
    discount: f64,
) -> TestResult {
    let point = surface.carry().interpolate_with(t, query)?;
    let view = surface.interpolate_expiry_with(t, query)?;
    assert_eq!(view.delivery(), Some("A"));
    assert_eq!(view.carry(), point);
    let call = |j| {
        surface
            .expiry(j)
            .unwrap()
            .pricer()
            .normalized()
            .european_price(Call, 1.)
            .unwrap()
    };
    let w = (t - 0.25) / 0.25;
    assert_abs_diff_eq!(
        view.european_price(Call, f)?,
        f * discount * ((1. - w) * call(0) + w * call(2)),
        epsilon = 1e-10
    );
    assert_eq!(point.forward, f);
    assert_abs_diff_eq!(point.discount_factor.unwrap(), discount, epsilon = 1e-12);
    assert_abs_diff_eq!(
        point.prepaid_forward.unwrap(),
        f * discount,
        epsilon = 1e-10
    );
    assert_abs_diff_eq!(
        point.zero_rate.unwrap(),
        -discount.ln() / t,
        epsilon = 1e-12
    );
    assert_eq!(point.implied_yield, None);
    Ok(())
}

#[test]
fn carry_interpolation_respects_delivery_ranges_and_shared_discounts() -> TestResult {
    let mut input = chain(vec![
        expiry(0.25, 2.0, Some("A")),
        expiry(0.375, 1.5, Some("B")),
        expiry(0.50, 3.0, Some("A")),
    ]);
    for quote in &mut input.expiries[1].quotes {
        quote.strike += 10.0;
        quote.bid = quote.bid.map(|v| v * 0.96);
        quote.ask = quote.ask.map(|v| v * 0.96);
    }
    let query = |delivery| CarryQuery {
        delivery,
        ..Default::default()
    };
    let a = query(Some("A"));
    input.spec = ContractSpec::linear_futures(European, Upfront);
    let fit = unfold(&input)?;
    let curve = fit.surface.carry();
    for (t, name) in [
        (0.375, None),
        (0.3, None),
        (0.3, Some("B")),
        (0.5, Some("B")),
        (0.2, Some("A")),
        (0.25, Some("unknown")),
    ] {
        assert_eq!(
            fit.surface
                .interpolate_expiry_with(t, query(name))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            curve.interpolate_with(t, query(name)).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    let d = curve.discount_factors().unwrap();
    let f = curve.forwards()[0];
    assert_abs_diff_ne!(f, curve.forwards()[1], epsilon = 1.0);
    assert_abs_diff_ne!(d[0], d[1], epsilon = 0.001);
    for (t, discount) in [(0.375, d[1]), (0.3125, (d[0] * d[1]).sqrt())] {
        assert_delivery_interpolation_point(&fit.surface, a, f, t, discount)?;
    }

    input.expiries[1].delivery = None;
    let fit = unfold(&input)?;
    let curve = fit.surface.carry();
    let unnamed = curve.interpolate(0.375)?;
    let named = curve.interpolate_with(0.375, a)?;
    assert_eq!(unnamed.forward, curve.forwards()[1]);
    assert_eq!(named.forward, curve.forwards()[0]);
    assert_ne!(unnamed.forward, named.forward);
    assert_eq!(
        named.discount_factor.unwrap(),
        unnamed.discount_factor.unwrap()
    );
    assert_eq!(
        curve.interpolate(0.375 + 1e-10).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    input.expiries.remove(1);
    input.spec = ContractSpec::linear_futures(European, FuturesStyle);
    let fit = unfold(&input)?;
    let curve = fit.surface.carry();
    let point = curve.interpolate(0.375)?;
    let mid = fit.surface.interpolate_expiry(0.375)?;
    assert_eq!(mid.european_price(Call, 0.)?, point.forward);
    for kind in [Call, Put] {
        let strike = 1.02 * point.forward;
        let lo = fit
            .surface
            .expiry(0)
            .unwrap()
            .european_price(kind, strike)?;
        let hi = fit
            .surface
            .expiry(1)
            .unwrap()
            .european_price(kind, strike)?;
        assert_abs_diff_eq!(
            mid.european_price(kind, strike)?,
            (lo + hi) / 2.,
            epsilon = 1e-12
        );
    }
    assert_eq!(point.forward, curve.forwards()[0]);
    assert_eq!(
        [
            point.discount_factor,
            point.prepaid_forward,
            point.zero_rate,
            point.implied_yield
        ],
        [None; 4]
    );
    Ok(())
}
