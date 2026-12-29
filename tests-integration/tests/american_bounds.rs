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

//! American early-exercise bounds, spot/futures anchors, wing margins and dividend onset.

use approx::assert_abs_diff_eq;
use tests_integration::assert_audit_passed;
use tests_integration::reference_call;
use tests_integration::spot;
use unfold_core::CarrySource;
use unfold_core::ContractSpec;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::Expiry;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::QuoteSelection;
use unfold_core::Result;
use unfold_core::Surface;
use unfold_core::score_quotes;
use unfold_core::unfold;
use unfold_core::unfold_with;

fn paired_expiry(time: f64, pairs: &[(f64, [f64; 2], [f64; 2])]) -> ExpiryQuotes {
    let mut quotes = Vec::new();
    for &(k, [call_bid, call_ask], [put_bid, put_ask]) in pairs {
        quotes.push(Quote::call(k, call_bid, call_ask));
        quotes.push(Quote::put(k, put_bid, put_ask));
    }
    ExpiryQuotes::new(time, quotes)
}

fn retained_pairs(expiry: Expiry<'_>) -> usize {
    match expiry.carry_source() {
        CarrySource::JointFit { parity_pairs, .. } => parity_pairs,
        other => panic!("expected joint fit, got {other:?}"),
    }
}

// Independent CRR rollback of the ex-dividend stock, including both
// exercise opportunities immediately before and after the cash payment.
fn dividend_book(payment: f64) -> OptionChain {
    let rate = -0.9875_f64.ln() / 0.375;
    let dt = 1_f64 / 400.;
    let u = (0.07 * dt.sqrt()).exp();
    let d = 1. / u;
    let disc = (-rate * dt).exp();
    let prob = (1. / disc - d) / (u - d);
    let expiry = |n: usize| {
        let cash = |i: usize| {
            if i <= 150 {
                payment * disc.powi(150 - i as i32)
            } else {
                0.
            }
        };
        let stock = 100. - cash(0);
        let price = |kind: OptionKind, k: f64| {
            let mut values = vec![0.; n + 1];
            for i in (0..=n).rev() {
                let mut node = stock * d.powi(i as i32);
                for j in 0..=i {
                    let cont = if i == n {
                        0.
                    } else {
                        disc * (prob * values[j + 1] + (1. - prob) * values[j])
                    };
                    let s = if i == 150 && kind == Put {
                        node
                    } else {
                        node + cash(i)
                    };
                    values[j] = cont.max(match kind {
                        Call => s - k,
                        Put => k - s,
                    });
                    node *= u * u;
                }
            }
            values[0]
        };
        let mut quotes = Vec::new();
        for k in (80..=120).step_by(2).map(f64::from) {
            for kind in [Call, Put] {
                let mid = price(kind, k);
                // Keep a tight central put as a control for changes in the wing.
                let width = if n == 200 && k == 98. && kind == Put {
                    0.01
                } else {
                    0.1
                };
                let make = if kind == Call {
                    Quote::call
                } else {
                    Quote::put
                };
                quotes.push(if mid <= width {
                    Quote::ask_only(kind, k, mid + width)
                } else {
                    make(k, mid - width, mid + width)
                });
            }
        }
        ExpiryQuotes::new(n as f64 * dt, quotes)
    };
    let mut chain = OptionChain::new(
        ContractSpec::linear_spot(American),
        0.01,
        [100, 200, 300].map(expiry).into(),
    );
    chain.spot_ref = Some(100.);
    chain
}

fn check_dividend_book(mut book: OptionChain, reference: &Surface) -> Result<()> {
    for _ in 0..2 {
        let surface = unfold(&book)?.surface;
        let events = surface.carry().dividends().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].estimated_time, 0.375);
        assert_abs_diff_eq!(events[0].estimated_cash, 1.70, epsilon = 5. * book.tick);
        for (a, b) in reference.expiries().zip(surface.expiries()) {
            assert_abs_diff_eq!(a.forward(), b.forward(), epsilon = 5. * book.tick);
        }
        for expiry in &mut book.expiries {
            expiry.quotes.reverse();
        }
    }
    Ok(())
}

#[test]
fn american_fit_requires_at_least_two_updates() -> Result<()> {
    let chain = spot::spot_book(&[40, 200], &[], 0.02);
    let mut cfg = FitConfig::default();
    cfg.american.tolerance_ticks = f64::MAX;
    cfg.american.max_iterations = 1;
    assert_eq!(
        unfold_with(&chain, &cfg).unwrap_err().kind(),
        ErrorKind::SolverFailure
    );
    cfg.american.max_iterations = 2;
    let fit = unfold_with(&chain, &cfg)?;
    assert_eq!(fit.diagnostics.american_iterations, 2);
    Ok(())
}

#[test]
fn american_exercise_boundary_preserves_midpoint_continuity_and_the_control() -> Result<()> {
    for (kind, k) in [(Call, 98.), (Put, 102.)] {
        let fit = |bid| -> Result<_> {
            let mut expiry = ExpiryQuotes::new(
                0.25,
                vec![
                    Quote::put(92., 0.3, 0.4),
                    Quote::call(100., 1.9, 2.1),
                    Quote::call(108., 0.3, 0.4),
                    match kind {
                        Call => Quote::call(k, bid, 3.5),
                        Put => Quote::put(k, bid, 3.5),
                    },
                ],
            );
            expiry.public_forward = Some(100.);
            let chain = OptionChain::new(
                ContractSpec::linear_futures(American, Upfront),
                0.01,
                vec![expiry],
            );
            let config = FitConfig {
                quote_selection: QuoteSelection::All,
                ..Default::default()
            };
            let fit = unfold_with(&chain, &config)?;
            let e = fit.surface.expiry(0).unwrap();
            assert_abs_diff_eq!(e.forward(), 100., epsilon = 1e-6);
            Ok((e.price(kind, k)?, e.price(Call, 100.)?))
        };
        let (at, control) = fit(2.)?;
        for bid in [1.999, 2.001] {
            let (price, atm) = fit(bid)?;
            assert_abs_diff_eq!(price, at, epsilon = 0.01);
            assert_abs_diff_eq!(atm, control, epsilon = 0.01);
        }
        assert!(fit(3.)?.0 > at + 0.01);
    }
    Ok(())
}

#[test]
fn unpaired_futures_sides_preserve_the_spot_reference() -> Result<()> {
    for side in [Quote::ask_only, Quote::bid_only] {
        let mut input = OptionChain::new(
            ContractSpec::linear_futures(American, Upfront),
            0.01,
            vec![ExpiryQuotes::new(
                0.25,
                vec![
                    Quote::call(100., 3.9, 4.1),
                    side(Call, 102., 3.),
                    side(Put, 102., 5.),
                ],
            )],
        );
        input.spot_ref = Some(100.);
        let fit = unfold(&input)?;
        assert_eq!(fit.surface.carry().sources(), &[CarrySource::SpotReference]);
        assert_eq!(fit.surface.carry().forwards(), &[100.]);
    }
    Ok(())
}

#[test]
fn isolated_american_spot_respects_paired_asks_without_an_external_reference() -> Result<()> {
    let book = paired_expiry(
        90. / 365.,
        &[
            (90., [10.55, 10.65], [0.65, 0.75]),
            (95., [6.77, 6.87], [1.82, 1.92]),
            (100., [3.90, 4.00], [3.90, 4.00]),
            (105., [1.99, 2.09], [6.94, 7.04]),
            (110., [0.89, 0.99], [10.79, 10.89]),
        ],
    );
    let mut chain = OptionChain::new(ContractSpec::linear_spot(American), 0.01, vec![book]);
    let spot = unfold(&chain)?.surface.carry().spot().unwrap();
    assert!((110. - 10.89 - chain.tick..=90. + 10.65 + chain.tick).contains(&spot));
    // This unpaired deep call contradicts every reasonable spot estimate.
    chain.expiries[0].quotes.push(Quote::call(80., 15.9, 16.));
    let changed = unfold(&chain)?.surface.carry().spot().unwrap();
    assert_abs_diff_eq!(changed, spot, epsilon = chain.tick);
    Ok(())
}

#[test]
fn minute_american_spot_wings_preserve_time_value_and_calendar_order() -> Result<()> {
    // With zero carry and no dividends the Black reference also prices early exercise.
    let tick = 0.001;
    let vol = 0.2;
    let books = [1. / (365. * 24. * 60.), 7. / 365., 0.25].map(|time: f64| {
        let width = vol * time.sqrt();
        let mut quotes = Vec::new();
        for z in -2..=2 {
            let k = 100. * (f64::from(z) * width / 2.).exp();
            let call = 100. * reference_call(k / 100., width * width);
            let put = call + (k - 100.);
            quotes.push(Quote::call(k, call - tick, call + tick));
            quotes.push(Quote::put(k, put - tick, put + tick));
        }
        ExpiryQuotes::new(time, quotes)
    });
    let mut chain = OptionChain::new(ContractSpec::linear_spot(American), tick, books.into());
    chain.spot_ref = Some(100.);
    chain.expiries[0].quotes.extend([
        Quote::call(75., 24.95, 25.05),
        Quote::ask_only(Put, 75., tick),
        Quote::put(125., 24.95, 25.05),
        Quote::ask_only(Call, 125., tick),
    ]);

    let fit = unfold(&chain)?;
    assert_audit_passed(&fit);
    let audit = fit.audit.as_ref().unwrap();
    let pairs = chain.expiries.len() - 1;
    assert_eq!(audit.calendar.unwrap().checked_pairs, pairs);
    let american = audit.american_calendar.as_ref().unwrap();
    assert_eq!(american.checked_pairs, pairs);
    assert_eq!(american.passed, Some(true), "{american:?}");
    for expiry in fit.surface.expiries() {
        let pricer = expiry.pricer().normalized();
        let distribution = expiry.distribution().normalized();
        for (kind, x) in [(Put, 0.75), (Call, 1.25)] {
            let value = pricer.european_price(kind, x)?;
            let density = distribution.density(x);
            assert!(
                value > 0. && density.is_finite() && density >= 0.,
                "T={}, {kind:?} at {x}: {value}, density={density}",
                expiry.maturity()
            );
        }
        let width = vol * expiry.maturity().sqrt();
        let grid: Vec<_> = (-80..=80)
            .map(|i| (f64::from(i) * width / 10.).exp())
            .collect();
        let pdf = distribution.densities(&grid);
        let peak = pdf.iter().copied().fold(0_f64, f64::max);
        let modes = pdf
            .windows(3)
            .filter(|p| p[1] > p[0] && p[1] >= p[2] && p[1] > 1e-4 * peak)
            .count();
        assert!(
            pdf.iter().all(|d| d.is_finite() && *d >= 0.),
            "T={}, {pdf:?}",
            expiry.maturity()
        );
        assert_eq!(modes, 1, "T={}, {pdf:?}", expiry.maturity());
    }
    Ok(())
}

#[test]
fn short_american_wings_keep_invertible_time_value_with_only_offers() -> Result<()> {
    let tick = 0.001;
    let time = 7. / 365.;
    let mut quotes = Vec::new();
    for strike in (50..=150).step_by(10) {
        let k = f64::from(strike);
        let call = 100. * reference_call(k / 100., 0.2_f64.powi(2) * time);
        for (kind, mid) in [(Call, call), (Put, call + (k - 100.))] {
            quotes.push(if mid <= tick {
                Quote::ask_only(kind, k, tick)
            } else {
                match kind {
                    Call => Quote::call(k, mid - tick, mid + tick),
                    Put => Quote::put(k, mid - tick, mid + tick),
                }
            });
        }
    }
    let chain = OptionChain::new(
        ContractSpec::linear_futures(American, FuturesStyle),
        tick,
        vec![ExpiryQuotes::new(time, quotes)],
    );
    let surface = unfold(&chain)?.surface;
    let expiry = surface.expiry(0).unwrap();
    for strike in 50..=150 {
        assert!(
            expiry
                .iv(f64::from(strike))?
                .is_some_and(|iv| iv.is_finite() && iv > 0.),
            "strike {strike}"
        );
    }
    Ok(())
}

#[test]
fn american_isolated_spot_keeps_its_anchor_at_exercise() -> Result<()> {
    let fit = |put| {
        let mut input = OptionChain::new(
            ContractSpec::linear_spot(American),
            0.01,
            vec![ExpiryQuotes::new(
                0.25,
                vec![
                    Quote::call(100., 3.9, 4.1),
                    Quote::put(95., 1.9, 2.1),
                    Quote::call(110., 0.01, 0.02),
                    Quote::put(110., put, put),
                ],
            )],
        );
        input.spot_ref = Some(100.);
        unfold(&input)
    };
    let at = fit(10.)?;
    assert_eq!(at.surface.carry().spot(), Some(100.));
    let a = at.surface.expiry(0).unwrap();
    assert_eq!(retained_pairs(a), 1);
    for put in [9.99, 10.01] {
        let other = fit(put)?;
        assert_eq!(other.surface.carry().spot(), Some(100.));
        let b = other.surface.expiry(0).unwrap();
        assert_abs_diff_eq!(a.forward(), b.forward(), epsilon = 0.02);
        assert_abs_diff_eq!(a.price(Put, 110.)?, b.price(Put, 110.)?, epsilon = 0.02);
        assert_abs_diff_eq!(a.price(Put, 95.)?, b.price(Put, 95.)?, epsilon = 0.01);
    }
    Ok(())
}

#[test]
fn american_spot_uses_complementary_bounds_across_expiries() -> Result<()> {
    let book = |t, call, put| ExpiryQuotes::new(t, vec![call, put, Quote::call(102., 4., 4.1)]);
    let fit = |call: Quote, put: Quote| {
        let books = [0.25, 0.5].map(|t| book(t, call.clone(), put.clone()));
        let mut input = OptionChain::new(ContractSpec::linear_spot(American), 0.01, books.into());
        input.spot_ref = Some(100.);
        unfold(&input)
    };
    let lower = fit(
        Quote::bid_only(Call, 100., 5.),
        Quote::ask_only(Put, 100., 4.),
    )?;
    let upper = fit(
        Quote::ask_only(Call, 100., 4.),
        Quote::bid_only(Put, 100., 5.),
    )?;
    for j in 0..2 {
        let a = lower.surface.expiry(j).unwrap();
        let b = upper.surface.expiry(j).unwrap();
        assert!(a.forward() >= 101. - 0.01);
        assert!(b.forward() <= 99. + 0.01);
        assert_eq!(retained_pairs(a), 1);
        assert_eq!(retained_pairs(b), 1);
    }
    assert_eq!(
        fit(
            Quote::bid_only(Call, 100., 5.),
            Quote::bid_only(Put, 100., 4.)
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InsufficientQuotes
    );
    Ok(())
}

#[test]
fn american_publication_distinguishes_bounds_from_centres() -> Result<()> {
    let fit_style = |style, mut quotes: Vec<Quote>, published| -> Result<(f64, f64)> {
        let run = |quotes| -> Result<_> {
            let mut book = ExpiryQuotes::new(0.25, quotes);
            book.public_forward = Some(published);
            let spec = ContractSpec::linear_futures(style, Upfront);
            let surface = unfold(&OptionChain::new(spec, 0.01, vec![book]))?.surface;
            let expiry = surface.expiry(0).unwrap();
            let CarrySource::JointFit {
                public_forward_weight: Some(weight),
                ..
            } = expiry.carry_source()
            else {
                panic!("missing publication");
            };
            Ok((weight, expiry.forward()))
        };
        let result = run(quotes.clone())?;
        quotes.reverse();
        let reversed = run(quotes)?;
        assert_eq!(result.0, reversed.0);
        assert_abs_diff_eq!(result.1, reversed.1, epsilon = 0.01);
        Ok(result)
    };
    let fit = |quotes, published| fit_style(American, quotes, published);
    let pair = |k: f64, forward: f64, half: f64| {
        let call = 5. + 0.5 * (forward - k);
        let put = call + k - forward;
        [
            Quote::call(k, call - half, call + half),
            Quote::put(k, put - half, put + half),
        ]
    };
    let lower = |k, f| {
        [
            Quote::bid_only(Call, k, 6. + f - k),
            Quote::ask_only(Put, k, 6.),
        ]
    };
    let clean = |k: i32| pair(k.into(), 100., 0.01);
    let centres: Vec<_> = (98..=102).flat_map(clean).collect();
    let (full, forward) = fit(centres.clone(), 100.)?;
    assert!(full > 0.);
    assert_abs_diff_eq!(forward, 100., epsilon = 0.01);
    // Two stale centres at 104 cannot overrule seven clean pairs at 100.
    let mut mixed: Vec<_> = (97..=103).flat_map(clean).collect();
    mixed.extend([104., 105.].into_iter().flat_map(|k| pair(k, 104., 0.01)));
    for style in [European, American] {
        assert_eq!(fit_style(style, mixed.clone(), 100.)?.0, full);
    }
    for count in [0, 6, 12] {
        let mut quotes = centres.clone();
        quotes.extend((0..count).flat_map(|i| lower(92. + 0.5 * f64::from(i), 96.)));
        let (weight, forward) = fit(quotes, 105.)?;
        assert_eq!(weight, 0.);
        assert_abs_diff_eq!(forward, 100., epsilon = 0.01);
    }
    // Broad centres admit 96.5, but independent lower bounds require 100.
    let mut broad: Vec<_> = (98..=102)
        .flat_map(|k| pair(k.into(), 100., 1.81))
        .collect();
    broad.extend((92..98).flat_map(|k| lower(k.into(), 100.)));
    assert_eq!(fit(broad, 96.5)?.0, 0.);
    // With fewer than two centres, both lower edges survive completion.
    for (edge, complete) in [(lower(100., 100.), false), (clean(100), true)] {
        let mut quotes = vec![Quote::call(103., 4., 4.1), Quote::put(97., 4., 4.1)];
        quotes.extend(lower(99., 100.));
        quotes.extend([
            Quote::ask_only(Call, 101., 5.1),
            Quote::bid_only(Put, 101., 6.),
        ]);
        quotes.extend(edge);
        quotes.extend((90..94).flat_map(|k| lower(k.into(), 94.)));
        assert_eq!(fit(quotes.clone(), 95.)?.0, 0.);
        quotes.extend([Quote::call(95., 5., 5.1), Quote::put(95., 5., 5.1)]);
        let weight = fit(quotes, 95.)?.0;
        if complete {
            // Two centres now split between 95 and 100.
            assert!(weight > 0. && weight < full);
        } else {
            assert_eq!(weight, 0.);
        }
    }
    let mut outliers = vec![Quote::call(100., 5., 5.1)];
    outliers.extend(lower(99., 105.));
    outliers.extend([
        Quote::ask_only(Call, 101., 6.),
        Quote::bid_only(Put, 101., 12.),
    ]);
    assert_eq!(fit(outliers, 100.)?.0, full);
    Ok(())
}

#[test]
fn american_lower_bound_constrains_futures_with_a_spot_reference() -> Result<()> {
    let mut input = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        0.01,
        vec![ExpiryQuotes::new(
            0.25,
            vec![
                Quote::bid_only(Call, 100., 5.5),
                Quote::ask_only(Put, 100., 2.5),
                Quote::call(102., 4., 4.1),
            ],
        )],
    );
    input.spot_ref = Some(100.);
    let fit = unfold(&input)?;
    let e = fit.surface.expiry(0).unwrap();
    assert_eq!(retained_pairs(e), 1);
    assert!(e.forward() >= 103. - input.tick, "{}", e.forward());
    // The only two-sided quote is now ITM. An explicit OTM restriction
    // must still reject the book even though the default can price it.
    let otm = FitConfig {
        quote_selection: QuoteSelection::OtmOnly,
        ..FitConfig::default()
    };
    assert_eq!(
        unfold_with(&input, &otm).unwrap_err().kind(),
        ErrorKind::InsufficientQuotes
    );
    input.expiries[0].quotes = vec![
        Quote::ask_only(Call, 100., 2.5),
        Quote::bid_only(Put, 100., 5.5),
        Quote::put(98., 4., 4.1),
    ];
    let mirrored = unfold(&input)?;
    let put = mirrored.surface.expiry(0).unwrap();
    assert_eq!(retained_pairs(put), 1);
    assert!(put.forward() <= 97. + input.tick);
    Ok(())
}

#[test]
fn american_wing_margin_fits_a_tiny_left_join() -> Result<()> {
    let strike = 0.0001;
    let mut book = ExpiryQuotes::new(
        0.25,
        vec![
            Quote::call(100., 3.9, 4.1),
            Quote::call(105., 1.9, 2.1),
            Quote::ask_only(Put, strike, 0.01),
        ],
    );
    book.public_forward = Some(100.);
    let mut input = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        10000.,
        vec![book],
    );
    let fit = unfold(&input)?;
    assert!(fit.audit.unwrap().passed);
    assert!(fit.surface.expiry(0).unwrap().price(Put, strike)? <= strike);

    // Include a second listed put just inside the wing, where time value is resolvable.
    let inner = 2. * strike;
    input.expiries[0]
        .quotes
        .push(Quote::ask_only(Put, inner, 0.01));
    let extended = unfold(&input)?;
    let e = extended.surface.expiry(0).unwrap();
    let price = e.price(Put, inner)?;
    assert!(price > 0. && price <= inner, "{price}");
    assert!(e.iv(inner)?.is_some_and(|iv| iv.is_finite() && iv > 0.));
    assert!(extended.audit.unwrap().passed);
    Ok(())
}

#[test]
fn stale_american_wing_quotes_need_support_from_adjacent_strikes() -> Result<()> {
    let payment = 1.70;
    let chain = dividend_book(payment);
    let tick = chain.tick;
    let check = |input: &OptionChain| -> Result<Surface> {
        let fit = unfold(input)?;
        let carry = fit.surface.carry();
        let events = carry.dividends().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].estimated_time, 0.375);
        assert_abs_diff_eq!(events[0].estimated_cash, payment, epsilon = 0.10);
        assert_abs_diff_eq!(carry.spot().unwrap(), 100., epsilon = tick);
        let rate = -0.9875_f64.ln() / 0.375;
        for expiry in fit.surface.expiries() {
            let t = expiry.maturity();
            let pv = if t > 0.375 { payment * 0.9875 } else { 0. };
            assert_abs_diff_eq!(
                expiry.forward(),
                (100. - pv) * (rate * t).exp(),
                epsilon = 0.10
            );
            assert_abs_diff_eq!(
                expiry.discount_factor().unwrap(),
                (-rate * t).exp(),
                epsilon = 0.006
            );
        }
        Ok(fit.surface)
    };
    let center = |s: &Surface| s.expiry(1).unwrap().price(Put, 98.);
    let reference = center(&check(&chain)?)?;
    for (expiry, strike, bid, ask, supported) in [
        // A bid touching exercise cannot hide the next informative vertical,
        // even when this weak interval alone would contradict the discount.
        (1, 82., 17.9999999, 20.20, true),
        (1, 82., 18., 20.20, true),
        (1, 82., 18.0000001, 20.20, true),
        (1, 82., 18.0000001, 18.20, true),
        // The expected 20.0125 lies inside both inserted spreads.
        (1, 81., 19.9125, 20.1125, true),
        (1, 81., 19.9325, 20.1325, true),
        // Move the entire vertical interval past the discounted strike gap.
        (1, 81., 20.2125, 20.4125, false),
        (1, 82., 19.225, 19.425, false),
        // Later quotes can confirm or contradict the plateau at 21.
        (2, 80., 20.92, 21.12, true),
        (2, 80., 21.20, 21.40, false),
    ] {
        let mut book = chain.clone();
        let quotes = &mut book.expiries[expiry].quotes;
        if strike == 81. {
            quotes.push(Quote::ask_only(Put, strike, 0.10));
        }
        quotes.retain(|q| q.kind != Call || q.strike != strike);
        quotes.push(Quote::call(strike, bid, ask));
        for _ in 0..2 {
            let surface = if supported {
                check(&book)?
            } else {
                let surface = unfold(&book)?.surface;
                assert!(surface.carry().dividends().unwrap().is_empty());
                surface
            };
            assert_abs_diff_eq!(center(&surface)?, reference, epsilon = 3. * tick);
            for expiry in &mut book.expiries {
                expiry.quotes.reverse();
            }
        }
    }
    Ok(())
}

#[test]
fn missing_otm_offers_preserve_american_exercise_evidence() -> Result<()> {
    let chain = dividend_book(1.70);
    let reference = unfold(&chain)?.surface;
    for (kind, strikes) in [(Put, 80. ..=90.), (Call, 110. ..=120.)] {
        for j in 0..3 {
            let mut book = chain.clone();
            let quotes = &mut book.expiries[j].quotes;
            quotes.retain(|q| q.kind != kind || !strikes.contains(&q.strike) || q.bid.is_some());
            assert!(quotes.len() < chain.expiries[j].quotes.len());
            check_dividend_book(book, &reference)?;
        }
        // A live opposite bid precludes the plateau.
        let mut book = chain.clone();
        let strike = if kind == Put { 80. } else { 118. };
        book.expiries[0]
            .quotes
            .retain(|q| q.kind == kind || q.strike == strike || (q.strike - 100.).abs() < 5.);
        let control = unfold(&book)?.surface;
        assert_eq!(control.carry().dividends().unwrap().len(), 1);
        let other = book.expiries[2]
            .quotes
            .iter_mut()
            .find(|q| q.kind == kind && q.strike == strike)
            .unwrap();
        other.bid = Some(chain.tick);
        let blocked = unfold(&book)?.surface;
        assert!(blocked.carry().dividends().unwrap().is_empty());
    }
    Ok(())
}

#[test]
fn exercise_onset_is_continuous_across_the_later_bid() -> Result<()> {
    let mut chain = dividend_book(1.70);
    // Only the outer deep call remains in the first book. An inner plateau
    // would otherwise conceal a discontinuity at the outer strike.
    chain.expiries[0]
        .quotes
        .retain(|q| q.kind != Call || q.strike == 80. || q.strike >= 96.);
    let outer = |book: &ExpiryQuotes| {
        book.quotes
            .iter()
            .position(|q| q.strike == 80. && q.kind == Call)
            .unwrap()
    };
    let bid = chain.expiries[1].quotes[outer(&chain.expiries[1])]
        .bid
        .unwrap();
    let i = outer(&chain.expiries[0]);
    let mut fit = |mid| {
        chain.expiries[0].quotes[i] = Quote::call(80., mid - 0.1, mid + 0.1);
        unfold(&chain)
    };
    let left = fit(bid - 1e-7)?;
    let right = fit(bid + 1e-7)?;
    let (a, b) = (left.surface.carry(), right.surface.carry());
    let cash = |curve: &unfold_core::CarryCurve| {
        let events = curve.dividends().unwrap();
        assert_eq!(events.len(), 1);
        events[0].estimated_cash
    };
    assert_abs_diff_eq!(cash(a), cash(b), epsilon = 1e-4);
    for (x, y) in a.forwards().iter().zip(b.forwards()) {
        assert_abs_diff_eq!(x, y, epsilon = 1e-4);
    }
    Ok(())
}

#[test]
fn uninformative_outer_listings_preserve_the_dividend() -> Result<()> {
    let chain = dividend_book(1.70);
    let reference = unfold(&chain)?.surface;
    check_dividend_book(chain.clone(), &reference)?;
    let central = |s: &Surface| s.expiry(1).unwrap().price(Put, 98.);
    for bid in [22.375, 22.70, 22.80, 22.90, 23.30] {
        let mut book = chain.clone();
        for (j, expiry) in book.expiries.iter_mut().enumerate() {
            let lo = if j == 0 { 22.05 } else { bid };
            expiry.quotes.extend([
                Quote::call(78., lo, lo + 1.20),
                Quote::ask_only(Put, 78., 0.10),
            ]);
        }
        let surface = unfold(&book)?.surface;
        assert_abs_diff_eq!(
            central(&surface)?,
            central(&reference)?,
            epsilon = 3. * chain.tick
        );
        if bid == 23.30 {
            assert!(surface.carry().dividends().unwrap().is_empty());
        } else {
            check_dividend_book(book, &reference)?;
        }
    }
    for (otm, strike) in [(Put, 78.), (Call, 122.)] {
        let itm = if otm == Put { Quote::call } else { Quote::put };
        // Completing the match, then nudging its bid above intrinsic,
        // adds no meaningful evidence about the payment.
        for (count, bid) in [(2, 22.), (3, 22.), (3, 22.0000001)] {
            let mut book = chain.clone();
            for (i, expiry) in book.expiries.iter_mut().take(count).enumerate() {
                let bid = if i == 0 { 22. } else { bid };
                expiry
                    .quotes
                    .extend([itm(strike, bid, 24.), Quote::ask_only(otm, strike, 0.10)]);
            }
            check_dividend_book(book, &reference)?;
        }
    }
    Ok(())
}

#[test]
fn refined_american_surface_preserves_smooth_prices_across_step_parity_and_snapshot() -> Result<()>
{
    let chain = dividend_book(1.70);
    let fit = unfold(&chain)?;
    let audit = fit.audit.as_ref().expect("default fit runs audit");
    assert!(audit.passed, "{audit:?}");
    let restored = Surface::from_snapshot(fit.surface.to_snapshot())?;
    assert_eq!(
        score_quotes(&fit.surface, &chain, 1e-4)?,
        fit.diagnostics.quote_fit
    );
    assert_eq!(
        score_quotes(&restored, &chain, 1e-4)?,
        fit.diagnostics.quote_fit
    );

    for (orig, copy) in fit.surface.expiries().zip(restored.expiries()) {
        let p75 = orig.pricer();
        let p76 = orig.pricer().with_min_tree_steps(76)?;
        let copy75 = copy.pricer();
        let copy76 = copy.pricer().with_min_tree_steps(76)?;
        for kind in [Call, Put] {
            let mut max_parity_gap = 0.0_f64;
            for i in 0..=40 {
                let k = 80.0 + f64::from(i);
                let v75 = p75.price(kind, k)?;
                let v76 = p76.price(kind, k)?;
                assert_eq!(v75.to_bits(), copy75.price(kind, k)?.to_bits());
                assert_eq!(v76.to_bits(), copy76.price(kind, k)?.to_bits());
                assert_eq!(
                    p75.early_exercise_premium(kind, k)?.to_bits(),
                    copy75.early_exercise_premium(kind, k)?.to_bits()
                );
                max_parity_gap = max_parity_gap.max((v75 - v76).abs());
            }
            let limit = match kind {
                Put => 0.004,
                Call => chain.tick,
            };
            assert!(
                max_parity_gap <= limit,
                "T={} {kind:?}: 75/76 parity gap {max_parity_gap:.5} > {limit}",
                orig.maturity()
            );
        }
    }
    Ok(())
}
