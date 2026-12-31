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

//! Put-call parity estimation, carry sources, discount caps and tick weighting.

use approx::assert_abs_diff_eq;
use tests_integration::load_fixture;
use tests_integration::reference_call;
use tests_integration::spot;
use unfold_core::CarrySource;
use unfold_core::ContractSpec;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::Expiry;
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
use unfold_core::RatePoint;
use unfold_core::Result;
use unfold_core::Surface;
use unfold_core::score_quotes;
use unfold_core::unfold;
use unfold_core::unfold_with;

// Compare IVs in volatility points at 31 fixed clean strikes, even when carry moves.
fn iv_shifts(clean: Expiry<'_>, before: Expiry<'_>, after: Expiry<'_>) -> Result<(f64, f64)> {
    let width = clean.atm_total_variance().unwrap().sqrt();
    assert!(width.is_finite() && width > 0.0);
    let mut shifts = [0.0; 31];
    for (i, step) in (-15..=15).enumerate() {
        let k = clean.forward() * (f64::from(step) * width / 10.0).exp();
        shifts[i] = 100.0 * (after.iv(k)?.unwrap() - before.iv(k)?.unwrap()).abs();
        assert!(shifts[i].is_finite());
    }
    shifts.sort_by(f64::total_cmp);
    Ok((shifts[15], shifts[30]))
}

fn audited_surface(chain: &OptionChain) -> Result<Surface> {
    let fit = unfold(chain)?;
    assert!(fit.audit.as_ref().is_some_and(|a| a.passed));
    Ok(fit.surface)
}

// No published forward. Each pair implies F = 100 minus the shift on its put.
fn parity_chain(strikes: &[f64], terms: impl Fn(f64) -> (f64, f64)) -> OptionChain {
    let mut quotes = Vec::new();
    for &k in strikes {
        let (half, shift) = terms(k);
        let call = 100.0 * reference_call(k / 100.0, 0.04);
        let put = call + k - 100.0 + shift;
        quotes.push(Quote::call(k, call - half, call + half));
        quotes.push(Quote::put(k, put - half, put + half));
    }
    let spec = ContractSpec::linear_futures(European, FuturesStyle);
    OptionChain::new(spec, 0.01, vec![ExpiryQuotes::new(1.0, quotes)])
}

fn check_clean_pairs(chain: &OptionChain, clean_strikes: &[f64]) -> Result<f64> {
    let surface = audited_surface(chain)?;
    let expiry = surface.expiry(0).unwrap();
    assert_abs_diff_eq!(expiry.forward(), 100.0, epsilon = chain.tick);
    let clean = chain.expiries[0]
        .quotes
        .iter()
        .filter(|q| clean_strikes.contains(&q.strike));
    assert_eq!(clean.clone().count(), 2 * clean_strikes.len());
    for q in clean {
        let price = expiry.price(q.kind, q.strike)?;
        assert!((q.bid.unwrap() - chain.tick..=q.ask.unwrap() + chain.tick).contains(&price));
    }
    Ok(expiry.forward())
}

fn displaced_put_chain(clean: &[f64], displaced: &[f64]) -> OptionChain {
    let mut strikes = [clean, displaced].concat();
    strikes.sort_by(f64::total_cmp);
    parity_chain(&strikes, |k| {
        if displaced.contains(&k) {
            (0.01, 0.13)
        } else {
            (0.03, 0.0)
        }
    })
}

fn assert_same_fit(chain: &OptionChain, changed: &OptionChain) -> (Fit, Fit) {
    let base = unfold(chain).expect("original fit");
    let other = unfold(changed).expect("modified fit");
    let (a, b) = (base.surface.carry(), other.surface.carry());
    assert_eq!(a.forwards(), b.forwards());
    assert_eq!(a.discount_factors(), b.discount_factors());
    assert_eq!(a.spot(), b.spot());
    assert_eq!(a.sources(), b.sources());
    assert_eq!(a.dividends(), b.dividends());
    assert_eq!(base.diagnostics.quote_fit, other.diagnostics.quote_fit);
    let pairs = base.surface.expiries().zip(other.surface.expiries());
    assert_eq!(pairs.len(), chain.expiries.len());
    let mut expiries: Vec<_> = chain.expiries.iter().collect();
    expiries.sort_by(|a, b| a.maturity.total_cmp(&b.maturity));
    for (expiry, (a, b)) in expiries.into_iter().zip(pairs) {
        let contracts: Vec<_> = expiry.quotes.iter().map(|r| (r.kind, r.strike)).collect();
        assert_eq!(
            a.prices(&contracts).expect("original prices"),
            b.prices(&contracts).expect("modified prices")
        );
    }
    (base, other)
}

fn assert_unused_default(mut chain: OptionChain, new_tick: f64) -> Fit {
    for q in chain.expiries.iter_mut().flat_map(|e| &mut e.quotes) {
        q.tick.get_or_insert(chain.tick);
    }
    let mut changed = chain.clone();
    changed.tick = new_tick;
    let (base, other) = assert_same_fit(&chain, &changed);
    assert_eq!(base.audit, other.audit);
    base
}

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

fn check_spreads(chain: &OptionChain, clean: &[usize], noise: f64) -> Result<Surface> {
    let surface = audited_surface(chain)?;
    assert_eq!(clean.len(), chain.expiries.len());
    let tolerance = noise + 0.01 * chain.tick;
    for (i, &count) in clean.iter().enumerate() {
        let expiry = surface.expiry(i).unwrap();
        assert!(expiry.forward() > 0.0);
        let discount = expiry.discount_factor().unwrap_or(1.0);
        // Each fixture lists clean pairs first, followed by any outlier.
        for pair in chain.expiries[i].quotes[..2 * count].chunks_exact(2) {
            let (call, put) = (&pair[0], &pair[1]);
            let gap = discount * (expiry.forward() - call.strike);
            let lower = call.bid.unwrap() - put.ask.unwrap() - tolerance;
            let upper = call.ask.unwrap() - put.bid.unwrap() + tolerance;
            assert!((lower..=upper).contains(&gap), "{call:?} {put:?} gap={gap}");
        }
    }
    Ok(surface)
}

#[test]
fn three_displaced_itm_puts_cannot_overrule_four_clean_pairs() -> Result<()> {
    // The three tight pairs permit at most 99.89. The four wider pairs agree on 100.
    let clean = &[80.0, 85.0, 90.0, 95.0];
    let chain = displaced_put_chain(clean, &[105.0, 110.0, 115.0]);
    for spec in [chain.spec, ContractSpec::linear_spot(European)] {
        let mut input = OptionChain {
            spec,
            ..chain.clone()
        };
        let f = check_clean_pairs(&input, clean)?;
        input.expiries[0].quotes.reverse();
        let reversed = check_clean_pairs(&input, clean)?;
        assert_abs_diff_eq!(reversed, f, epsilon = 0.01 * chain.tick);
    }
    Ok(())
}

#[test]
fn two_displaced_puts_on_opposite_sides_cannot_overrule_the_majority() -> Result<()> {
    // The tight pairs straddle the centre, but only two strikes support their forward.
    let clean = &[80.0, 85.0, 95.0, 105.0, 115.0];
    let chain = displaced_put_chain(clean, &[90.0, 110.0]);
    check_clean_pairs(&chain, clean)?;
    let surface = audited_surface(&chain)?;
    let expiry = surface.expiry(0).unwrap();
    assert_abs_diff_eq!(expiry.forward(), 100.0, epsilon = chain.tick);
    assert_eq!(retained_pairs(expiry), clean.len());
    // OTM-only sees the shifted put at 90 without its opposite call.
    // Supply both legs to the fit to check recovery from the disagreement.
    let cfg = FitConfig {
        quote_selection: QuoteSelection::All,
        ..Default::default()
    };
    let fit = unfold_with(&chain, &cfg)?;
    assert!(fit.audit.unwrap().passed);
    let mut unaffected = chain.clone();
    unaffected.expiries[0]
        .quotes
        .retain(|q| q.kind == Call || clean.contains(&q.strike));
    let score = score_quotes(&fit.surface, &unaffected, 0.0)?;
    assert_eq!(score.n_evaluated_quotes, 2 * clean.len() + 2);
    assert_eq!(score.within_one_tick_pct, 100.0);
    Ok(())
}

#[test]
fn a_tight_cluster_cannot_borrow_discount_freedom_from_distant_strikes() -> Result<()> {
    // All spreads are equal. Only the last three strikes are tightly spaced,
    // and their puts are nine ticks high.
    let strikes = [80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 110.10, 110.20];
    let chain = OptionChain {
        spec: ContractSpec::linear_spot(European),
        ..parity_chain(&strikes, |k| (0.01, if k >= 110.0 { 0.09 } else { 0.0 }))
    };
    check_clean_pairs(&chain, &strikes[..6])?;
    Ok(())
}

#[test]
fn a_tight_pair_inside_wide_spreads_still_pins_the_forward() -> Result<()> {
    const SOLVER_TOL: f64 = 1e-5;
    let tight_pair = |strike, shift| {
        move |k| {
            if k == strike {
                (0.005, shift)
            } else {
                (0.05, 0.0)
            }
        }
    };
    // The tight pair permits [99.91, 99.93] inside the others' [99.90, 100.10].
    // A separate tight pair at 110 only permits [100.49, 100.51].
    let strikes = [85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0];
    for strikes in [&strikes[1..5], &strikes[1..6], &strikes[..]] {
        let chain = parity_chain(strikes, |k| match k {
            110.0 | 115.0 => (0.005, -0.50),
            _ => tight_pair(105.0, 0.08)(k),
        });
        let f = audited_surface(&chain)?.expiry(0).unwrap().forward();
        assert!((99.91..=99.93).contains(&f), "{f}");
    }

    // At K = 90 the spread still covers the tight pair at 105, but rules out
    // a competing tight pair at 110. The three wide midpoints alone favour 110.
    let chain = parity_chain(&[90.0, 95.0, 100.0, 105.0, 110.0], |k| match k {
        90.0 => (0.05, 0.09),
        105.0 => (0.005, 0.09),
        110.0 => (0.005, -0.05),
        _ => (0.05, 0.0),
    });
    let f = audited_surface(&chain)?.expiry(0).unwrap().forward();
    assert!(
        (99.90 - SOLVER_TOL..=99.92 + SOLVER_TOL).contains(&f),
        "{f}"
    );

    // A wider K = 105 still belongs to the only four-way overlap, even
    // though the midpoint of the three other wide pairs is outside it.
    let chain = parity_chain(&[90.0, 95.0, 100.0, 105.0, 110.0], |k| match k {
        105.0 => (0.05, -0.18),
        110.0 => (0.005, 0.20),
        _ => (0.05, 0.0),
    });
    let f = audited_surface(&chain)?.expiry(0).unwrap().forward();
    assert!(
        (100.08 - SOLVER_TOL..=100.10 + SOLVER_TOL).contains(&f),
        "{f}"
    );

    // On spot, D = 1 would reject K = 110. A = 98.11 and D = 0.98 fit the first
    // five pairs. K = 115 requires an offset of at most -0.17 at D = 1,
    // below the first four pairs' -0.10 floor, and lowering D widens the gap.
    let strikes = [90.0, 93.0, 96.0, 99.0, 110.0, 115.0];
    for strikes in [&strikes[..5], &strikes[..]] {
        let mut spot = parity_chain(strikes, |k| match k {
            115.0 => (0.005, 0.18),
            _ => tight_pair(110.0, -0.31)(k),
        });
        spot.spec = ContractSpec::linear_spot(European);
        spot.spot_ref = Some(100.0);
        let surface = audited_surface(&spot)?;
        let expiry = surface.expiry(0).unwrap();
        let parity = |k| expiry.prepaid_forward().unwrap() - expiry.discount_factor().unwrap() * k;
        for &k in &strikes[..4] {
            assert_abs_diff_eq!(parity(k), 100.0 - k, epsilon = 0.10 + SOLVER_TOL);
        }
        assert_abs_diff_eq!(parity(110.0), -9.69, epsilon = 0.01 + SOLVER_TOL);
    }
    Ok(())
}

#[test]
fn losing_a_parity_majority_by_a_fraction_of_a_tick_keeps_the_forward_close() -> Result<()> {
    // At D = 1 the first two pairs allow [99.90, 100.10]. Move the third
    // just past their edge, leaving a much tighter fourth pair 39 ticks away.
    // Mirror the move for upfront premiums so lowering D only widens the gap.
    for (style, sign) in [(FuturesStyle, 1.0), (Upfront, -1.0)] {
        let forward = |gap: f64| -> Result<f64> {
            let mut chain = parity_chain(&[90.0, 95.0, 105.0, 110.0], |k| match k {
                105.0 => (0.05, -sign * (0.20 + gap)),
                110.0 => (0.005, -sign * 0.50),
                _ => (0.05, 0.0),
            });
            chain.spec = ContractSpec::linear_futures(European, style);
            Ok(audited_surface(&chain)?.expiry(0).unwrap().forward())
        };
        let edge = 100.0 + sign * 0.10;
        // The spread-only pilot can stall at a 0.3-tick gap.
        for gap in [-0.0001, 0.0001, 0.003] {
            assert_abs_diff_eq!(forward(gap)?, edge, epsilon = 0.01);
        }
        // Two ticks apart, the tight quote regains its full influence.
        assert_abs_diff_eq!(forward(0.02)?, 100.0 + sign * 0.50, epsilon = 0.02);
    }
    // Swapping which tight group is closer must not flip the forward,
    // whether the competing overlaps have three of four or five of seven.
    let competing = |strikes: &[f64], miss: f64, delta: f64| -> Result<f64> {
        let chain = parity_chain(strikes, |k| match k {
            100.0 | 105.0 => (0.005, 0.11 + miss),
            110.0 | 115.0 => (0.005, -0.11 - miss - delta),
            _ => (0.05, 0.0),
        });
        Ok(audited_surface(&chain)?.expiry(0).unwrap().forward())
    };
    let four = [90.0, 95.0, 105.0, 110.0];
    let seven = [85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0];
    for (strikes, miss) in [(&four[..], 0.01), (&seven[..], 0.0001)] {
        assert_abs_diff_eq!(
            competing(strikes, miss, -0.00005)?,
            competing(strikes, miss, 0.0001)?,
            epsilon = 0.01
        );
    }
    Ok(())
}

#[test]
fn american_pairs_without_a_dividend_keep_the_clean_majority() -> Result<()> {
    // The outside strikes agree on F = 100 at zero rates. Sharing the
    // middle put's three-tick error equally would move F by a full tick.
    let mut chain = parity_chain(&[95.0, 100.0, 105.0], |k| {
        (0.0, if k == 100.0 { 0.03 } else { 0.0 })
    });
    chain.spec = ContractSpec::linear_spot(American);
    chain.spot_ref = Some(100.0);
    let surface = audited_surface(&chain)?;
    assert!(surface.carry().dividends().unwrap().is_empty());
    let f = surface.expiry(0).unwrap().forward();
    assert_abs_diff_eq!(f, 100.0, epsilon = 0.5 * chain.tick);
    Ok(())
}

#[test]
fn sparse_parity_limits_the_influence_of_a_remote_pair() -> Result<()> {
    // The pairs imply 100 and 100 + shift. Small disagreements should be
    // shared proportionally, while a distant quote can pull only a few ticks.
    let shifted = |shift: f64| {
        parity_chain(&[100.0, 120.0], |k| {
            (0.0, if k == 120.0 { -shift } else { 0.0 })
        })
    };
    let clean = shifted(0.0);
    let tick = clean.tick;
    let base = audited_surface(&clean)?.expiry(0).unwrap().forward();
    for sign in [-1.0, 1.0] {
        let movement = |shift| -> Result<f64> {
            let surface = audited_surface(&shifted(sign * shift))?;
            Ok(sign * (surface.expiry(0).unwrap().forward() - base))
        };
        let small = movement(tick)?;
        assert!((0.25 * tick..=0.75 * tick).contains(&small), "{small}");
        let doubled = movement(2.0 * tick)?;
        assert_abs_diff_eq!(doubled, 2.0 * small, epsilon = 0.1 * tick);
        let limit = movement(1.0)?;
        assert!((doubled..=4.0 * tick).contains(&limit), "{limit}");
        assert_abs_diff_eq!(movement(5.0)?, limit, epsilon = 0.1 * tick);
    }
    Ok(())
}

#[test]
fn sparse_parity_needs_corroboration_before_dismissing_a_pair() -> Result<()> {
    // Raising the ITM put affects carry in both modes. All also feeds the
    // changing put directly into the smile alongside its untouched call.
    let shifted = |shift| {
        parity_chain(&[90.0, 95.0, 105.0, 110.0], |k| {
            (0.01, if k == 105.0 { shift } else { 0.0 })
        })
    };
    let chain = shifted(0.0);
    let tick = chain.tick;
    // Cross four ticks of overlap and three more ticks of outright conflict.
    let half_ticks = 14;
    let shift = f64::from(half_ticks) * tick / 2.0;
    for quote_selection in [QuoteSelection::OtmOnly, QuoteSelection::All] {
        let cfg = FitConfig {
            quote_selection,
            ..FitConfig::default()
        };
        let fit = |input: &OptionChain| -> Result<Surface> {
            let fit = unfold_with(input, &cfg)?;
            assert!(fit.audit.as_ref().is_some_and(|audit| audit.passed));
            Ok(fit.surface)
        };
        let clean = fit(&chain)?;
        let base = clean.expiry(0).unwrap();
        let mut previous = clean.clone();
        // Bisect only large changes, down to 1/64 tick. A discontinuity
        // will still breach the same limits on the smallest interval.
        let mut pending: Vec<_> = (1..=half_ticks).rev().map(|i| i * 32).collect();
        let mut last = 0;
        while let Some(step) = pending.pop() {
            let amount = f64::from(step) * tick / 64.0;
            let next = fit(&shifted(amount))?;
            let before = previous.expiry(0).unwrap();
            let after = next.expiry(0).unwrap();
            let (_, jump) = iv_shifts(base, before, after)?;
            let movement = (after.forward() - before.forward()).abs();
            if step - last > 1 && (jump >= 0.35 || movement > tick) {
                pending.extend([step, (last + step) / 2]);
                continue;
            }
            assert!(jump < 0.35, "{quote_selection:?} shift {amount}: {jump} vp");
            assert!(
                movement <= tick,
                "{quote_selection:?} shift {amount}: {movement}"
            );
            previous = next;
            last = step;
        }
        assert_abs_diff_eq!(previous.expiry(0).unwrap().forward(), 100.0, epsilon = tick);
    }
    // Remove the unshifted put at 110. With only three pairs the same conflict must still move F.
    let mut sparse = shifted(shift);
    sparse.expiries[0]
        .quotes
        .retain(|q| (q.kind, q.strike) != (Put, 110.0));
    let f = audited_surface(&sparse)?.expiry(0).unwrap().forward();
    assert!((100.0 - shift..100.0 - tick).contains(&f), "{f}");
    Ok(())
}

#[test]
fn explicit_ticks_override_default_in_linear_parity() {
    let quotes = vec![
        Quote::call(100.0, 2.98, 3.02),
        Quote::put(100.0, 2.98, 3.02),
        Quote::call(105.0, 1.00, 1.10),
        Quote::put(105.0, 5.90, 6.00),
    ];
    let spec = ContractSpec::linear_futures(European, FuturesStyle);
    let chain = OptionChain::new(spec, 0.01, vec![ExpiryQuotes::new(0.25, quotes)]);
    assert_unused_default(chain, 0.10);

    // Neither group has a majority. Coarsening a shifted pair or refining
    // a clean one should pull the fit toward 100, even with three coarse pairs.
    for (shift, tick, strike, replacement) in [(0.24, 0.01, 105.0, 0.10), (0.60, 0.10, 95.0, 0.01)]
    {
        let distance_to_100 = |override_tick| {
            let mut split = parity_chain(&[95.0, 98.0, 102.0, 105.0], |k| {
                (0.01, if k > 100.0 { shift } else { 0.0 })
            });
            for q in &mut split.expiries[0].quotes {
                q.tick = Some(if q.strike == strike {
                    override_tick
                } else {
                    tick
                });
            }
            let fit = assert_unused_default(split, 0.10);
            (fit.surface.carry().forwards()[0] - 100.0).abs()
        };
        assert!(distance_to_100(replacement) + 0.01 < distance_to_100(tick));
    }
}

#[test]
fn parity_screens_use_the_tick_of_the_in_the_money_leg() -> Result<()> {
    let retained = |itm, otm| -> Result<usize> {
        let mut expiry = paired_expiry(
            0.05,
            &[
                (95.0, [4.75; 2], [0.125; 2]),
                (100.0, [1.5; 2], [1.5; 2]),
                (105.0, [0.125; 2], [4.75; 2]),
            ],
        );
        expiry.public_forward = Some(100.);
        let ticks = [itm, otm, 0.01, 0.01, otm, itm];
        for (q, tick) in expiry.quotes.iter_mut().zip(ticks) {
            q.tick = Some(tick);
        }
        let spec = ContractSpec::linear_futures(European, FuturesStyle);
        let fit = unfold(&OptionChain::new(spec, 0.01, vec![expiry]))?;
        Ok(retained_pairs(fit.surface.expiry(0).unwrap()))
    };
    // Both wings miss intrinsic by exactly two coarse ticks. The ATM pair always stays.
    let (fine, coarse) = (0.0625, 0.125);
    assert_eq!(retained(coarse, fine)?, 3);
    assert_eq!(retained(fine, coarse)?, 1);

    // The near-ATM ITM call remains inside the vertical and butterfly bounds.
    // Its pull on the fitted forward should fall when it quotes in coarser ticks.
    let clean = spot::spot_book(&[40, 200], &[], 0.);
    let forward = |tick, shift| -> Result<f64> {
        let mut input = clean.clone();
        let call = input.expiries[0]
            .quotes
            .iter_mut()
            .find(|q| q.kind == Call && q.strike == 100.)
            .unwrap();
        call.tick = Some(tick);
        *call.bid.as_mut().unwrap() += shift;
        *call.ask.as_mut().unwrap() += shift;
        Ok(unfold(&input)?.surface.expiry(0).unwrap().forward())
    };
    let displacement = |tick| -> Result<f64> { Ok(forward(tick, 0.05)? - forward(tick, 0.)?) };
    let fine = displacement(0.01)?;
    let coarse = displacement(0.10)?;
    assert!(fine > coarse.abs(), "fine {fine}, coarse {coarse}");
    Ok(())
}

#[test]
fn explicit_ticks_override_default_in_inverse_parity() {
    let fit = |shift, call_tick, put_tick| {
        let mut quotes = vec![
            Quote::call(100.0, 0.02995, 0.03005),
            Quote::put(100.0, 0.02995, 0.03005),
            Quote::call(105.0, 0.0098, 0.0102),
            Quote::put(105.0, 0.05975 + shift, 0.06015 + shift),
        ];
        quotes[0].tick = Some(call_tick);
        quotes[1].tick = Some(put_tick);
        let expiry = ExpiryQuotes::new(0.25, quotes);
        let chain = OptionChain::new(ContractSpec::inverse_spot(), 0.0001, vec![expiry]);
        assert_unused_default(chain, 0.0005)
    };
    let (fine, coarse) = (0.0001, 0.0009);
    // The wider pair first overlaps the ATM pair, then contradicts it.
    fit(0.0, fine, fine);
    let uniform = fit(0.001, fine, fine);
    let put = fit(0.001, fine, coarse);
    let call = fit(0.001, coarse, fine);
    // A coarser ATM pair gives K=105 more weight. Only parity uses the
    // sum of the two ticks, while repricing can depend on the individual leg.
    assert!(put.surface.carry().forwards()[0] < uniform.surface.carry().forwards()[0]);
    assert_eq!(
        put.surface.carry().forwards(),
        call.surface.carry().forwards()
    );
}

#[test]
fn upfront_european_futures_keep_and_reprice_discounted_itm_pairs() -> Result<()> {
    let mut quotes = Vec::new();
    for k in [95.0, 100.0, 105.0] {
        let call = 95.0 * reference_call(k / 100.0, 0.03_f64.powi(2));
        let put = call - 0.95 * (100.0 - k);
        quotes.push(Quote::call(k, call - 0.005, call + 0.005));
        quotes.push(Quote::put(k, put - 0.005, put + 0.005));
    }
    let mut expiry = ExpiryQuotes::new(1.0, quotes);
    expiry.public_forward = Some(100.0);
    let mut chain = OptionChain::new(
        ContractSpec::linear_futures(European, Upfront),
        0.01,
        vec![expiry],
    );
    let fit = unfold(&chain)?;
    let fitted = fit.surface.expiry(0).unwrap();
    assert!(matches!(
        fit.surface.carry().sources(),
        [CarrySource::JointFit {
            parity_pairs: 3,
            public_forward_weight,
        }] if public_forward_weight.is_some_and(|w| w.is_finite() && w > 0.0)
    ));
    assert_abs_diff_eq!(fitted.forward(), 100.0, epsilon = 1e-5);
    assert_abs_diff_eq!(fitted.discount_factor().unwrap(), 0.95, epsilon = 0.002);
    for quote in &chain.expiries[0].quotes {
        let (bid, ask) = (quote.bid.unwrap(), quote.ask.unwrap());
        if (quote.kind, quote.strike) == (Call, 95.0) || (quote.kind, quote.strike) == (Put, 105.0)
        {
            assert!(ask < 5.0 - 2.0 * chain.tick);
        }
        let price = fitted.price(quote.kind, quote.strike)?;
        assert!(
            (bid - chain.tick..=ask + chain.tick).contains(&price),
            "{quote:?}: {price}"
        );
    }

    // Tightening the rate cap, immediate exercise or D = 1 raises the floor
    // above both ITM asks. The ATM pair prevents the all-rejected fallback.
    for (exercise, style, max_rate) in [
        (European, Upfront, 0.01),
        (American, Upfront, 0.15),
        (European, FuturesStyle, 0.15),
    ] {
        chain.spec = ContractSpec::linear_futures(exercise, style);
        let mut cfg = FitConfig::default();
        cfg.carry.max_rate = max_rate;
        let fit = unfold_with(&chain, &cfg)?;
        assert!(matches!(
            fit.surface.carry().sources(),
            [CarrySource::JointFit {
                parity_pairs: 1,
                ..
            }]
        ));
    }
    Ok(())
}

#[test]
fn long_dated_spreads_can_support_a_positive_forward_when_midpoints_do_not() -> Result<()> {
    let spec = ContractSpec::linear_spot(European);
    let long = |pairs: &[_]| paired_expiry(10.0, pairs);
    let shallow = long(&[
        (140.0, [9.70, 10.10], [45.90, 46.30]),
        (140.5, [9.68, 10.08], [45.98, 46.38]),
    ]);
    // F = 10, D = 0.30 fits both spreads, even alongside a short expiry at F = 3.
    let discounted =
        |put100, put110| long(&[(100.0, [0.99, 1.01], put100), (110.0, [0.89, 0.91], put110)]);
    let narrow = discounted([27.99, 28.01], [30.89, 30.91]);
    let short = paired_expiry(1.0, &[(3.0, [0.50; 2], [0.50; 2])]);
    let combined = vec![short, discounted([27.99, 28.81], [30.09, 30.91])];
    // The same line just touches all three spreads here.
    let touching = long(&[
        (100.0, [0.95, 0.96], [27.96, 28.15]),
        (101.0, [0.94, 0.95], [28.23, 28.24]),
        (102.0, [0.91, 0.92], [28.52, 28.53]),
    ]);
    let chain = |expiries| OptionChain::new(spec, 0.01, expiries);
    check_spreads(&chain(vec![shallow]), &[2], 0.0)?;
    check_spreads(&chain(vec![narrow]), &[2], 0.0)?;
    check_spreads(&chain(combined), &[1, 2], 0.0)?;
    check_spreads(&chain(vec![touching]), &[3], 0.0)?;
    Ok(())
}

#[test]
fn long_dated_discount_cap_applies_across_independent_futures() -> Result<()> {
    // The five-year pairs pin D = 0.5, capping the ten-year prepaid forward at 0.5 * 100 - 49 = 1.
    let five = [(6.0, [1.00; 2], [1.00; 2]), (10.0, [0.50; 2], [2.50; 2])];
    let ten = [
        (100.0, [0.50; 2], [49.50; 2]),
        (101.0, [0.49; 2], [49.99; 2]),
        (102.0, [0.48; 2], [50.48, 50.88]),
    ];
    let mut short = paired_expiry(5.0, &five);
    let mut long = paired_expiry(10.0, &ten);
    short.delivery = Some("A".into());
    long.delivery = Some("B".into());
    let spec = ContractSpec::linear_futures(European, Upfront);
    let chain = OptionChain::new(spec, 0.01, vec![short, long]);
    let surface = check_spreads(&chain, &[2, 3], 0.0)?;
    let long = surface.expiry(1).unwrap();
    assert!(long.discount_factor().unwrap() <= 0.50 + 1e-4);
    assert!(long.prepaid_forward().unwrap() <= 1.0 + chain.tick);
    Ok(())
}

#[test]
fn long_dated_parity_survives_a_bad_endpoint_call() -> Result<()> {
    let raised = [
        (140.0, 10.00, 46.00),
        (141.0, 9.80, 46.70),
        (142.0, 9.61, 47.41),
        (143.0, 1.45 * 9.43 + 0.03, 48.13),
    ];
    let false_atm = |put110| {
        [
            (100.0, 1.00, 31.00),
            (110.0, 0.90, put110),
            (120.0, 0.81, 38.31),
            (130.0, 42.00, 42.00),
        ]
    };
    let spec = ContractSpec::linear_spot(European);
    let tick = 0.01;
    // For point quotes the middle put misses the clean line by one tick.
    for (pairs, forward, discount, half_width, noise, retained) in [
        (raised, 100.0, 0.90, tick, 0.0, 3..=3),
        (false_atm(34.65), 20.0, 0.375, tick, 0.0, 3..=3),
        (false_atm(34.66), 20.0, 0.375, 0.0, tick, 3..=4),
    ] {
        let spread = |p: f64| [p - half_width, p + half_width];
        let quotes = pairs.map(|(k, c, p)| (k, spread(c), spread(p)));
        let chain = OptionChain::new(spec, tick, vec![paired_expiry(10.0, &quotes)]);
        let surface = check_spreads(&chain, &[3], noise)?;
        let expiry = surface.expiry(0).unwrap();
        assert!(retained.contains(&retained_pairs(expiry)));
        let tolerance = tick.max(noise / discount);
        assert_abs_diff_eq!(expiry.forward(), forward, epsilon = tolerance);
        assert_abs_diff_eq!(expiry.discount_factor().unwrap(), discount, epsilon = 0.002);
    }
    Ok(())
}

#[test]
fn impossible_parity_needs_an_anchor_on_the_same_delivery() -> Result<()> {
    let futures = ContractSpec::linear_futures(European, FuturesStyle);
    for spec in [ContractSpec::linear_spot(European), futures] {
        for spot_ref in [None, Some(1.0)] {
            let chain = |put| {
                let expiry = paired_expiry(0.05, &[(1.0, [0.01; 2], [put; 2])]);
                let mut input = OptionChain::new(spec, 0.01, vec![expiry]);
                input.spot_ref = spot_ref;
                input
            };
            // Even at D = 1 the first two puts imply F <= 0. The last permits F = 0.02.
            for put in [1.01, 1.02] {
                let err = unfold(&chain(put)).unwrap_err();
                assert_eq!(err.kind(), ErrorKind::InsufficientQuotes);
            }
            check_spreads(&chain(0.99), &[1], 0.0)?;
        }
    }

    // A rejected point pair must leave the wider anchor on the same future intact.
    let mut short = paired_expiry(0.5, &[(100.0, [4.95, 5.05], [4.95, 5.05])]);
    let mut long = paired_expiry(1.0, &[(150.0, [1.0; 2], [151.01; 2])]);
    short.delivery = Some("A".into());
    long.delivery = short.delivery.clone();
    let shared = OptionChain::new(futures, 0.01, vec![short, long]);
    let surface = check_spreads(&shared, &[1, 0], 0.0)?;
    assert_eq!(retained_pairs(surface.expiry(1).unwrap()), 0);
    let forwards = surface.carry().forwards();
    assert_abs_diff_eq!(forwards, &[100.0; 2][..], epsilon = shared.tick);
    Ok(())
}

#[test]
fn distant_strikes_do_not_disable_a_clean_discounted_publication() -> Result<()> {
    let spec = ContractSpec::linear_futures(European, Upfront);
    let chain = |strikes: &[f64], published| {
        let mut quotes = Vec::new();
        for &k in strikes {
            let call = 70.0 * reference_call(k / 100.0, 0.04);
            let put = call - 0.70 * (100.0 - k);
            // This one bad call pushes the preliminary discount to 1.
            let call = call + if k == 86.0 { 1.0 } else { 0.0 };
            quotes.push(Quote::call(k, call - 0.005, call + 0.005));
            quotes.push(Quote::put(k, put - 0.005, put + 0.005));
        }
        let mut slice = ExpiryQuotes::new(6.0, quotes);
        slice.public_forward = Some(published);
        OptionChain::new(spec, 0.01, vec![slice])
    };
    let mut clean = chain(&[94.0, 95.0, 116.5, 117.0, 117.5, 118.0, 119.0], 100.0);
    let distant = chain(&[86.0, 86.5, 87.0, 87.5], 100.0);
    // Removing the opposite legs gives the full publication weight.
    let mut unpaired = clean.clone();
    unpaired.expiries[0]
        .quotes
        .retain(|q| (q.kind == Call) == (q.strike > 100.0));
    let published = audited_surface(&unpaired)?;
    let CarrySource::JointFit {
        parity_pairs: 0,
        public_forward_weight: Some(weight),
    } = published.expiry(0).unwrap().carry_source()
    else {
        panic!("missing publication");
    };
    assert!(weight > 0.0);
    for (input, parity_pairs) in [(&clean, 2), (&distant, 3)] {
        let surface = audited_surface(input)?;
        let expiry = surface.expiry(0).unwrap();
        assert_abs_diff_eq!(expiry.forward(), 100.0, epsilon = input.tick);
        assert_abs_diff_eq!(expiry.discount_factor().unwrap(), 0.70, epsilon = 0.002);
        assert_eq!(
            expiry.carry_source(),
            CarrySource::JointFit {
                parity_pairs,
                public_forward_weight: Some(weight),
            }
        );
    }
    // No legal discount can reconcile the two near strikes with this publication.
    clean.expiries[0].public_forward = Some(107.0);
    assert!(matches!(
        audited_surface(&clean)?.expiry(0).unwrap().carry_source(),
        CarrySource::JointFit {
            parity_pairs: 2,
            public_forward_weight: Some(0.0),
        }
    ));
    Ok(())
}

#[test]
fn an_atm_point_pair_cannot_reprice_discount_on_a_subtick_forward_move() -> Result<()> {
    let fit = |forward| {
        let quotes = vec![
            Quote::call(100.0, 10.0, 10.0),
            Quote::put(100.0, 10.0, 10.0),
        ];
        let mut slice = ExpiryQuotes::new(6.0, quotes);
        slice.public_forward = Some(forward);
        let spec = ContractSpec::linear_futures(European, Upfront);
        audited_surface(&OptionChain::new(spec, 0.01, vec![slice]))
    };
    let atm = fit(100.0)?;
    let base = atm.expiry(0).unwrap();
    for forward in [99.9999, 100.0001] {
        let shifted = fit(forward)?;
        let fitted = shifted.expiry(0).unwrap();
        assert_abs_diff_eq!(
            fitted.discount_factor().unwrap(),
            base.discount_factor().unwrap(),
            epsilon = 1e-4
        );
        assert_abs_diff_eq!(fitted.forward(), base.forward(), epsilon = 1e-4);
    }
    Ok(())
}

#[test]
fn futures_style_parity_keeps_full_public_forward_weight_at_long_tenors() -> Result<()> {
    let mut expiries = Vec::new();
    for t in [1.0, 10.0, 30.0] {
        let mut quotes = Vec::new();
        for k in [92.5, 93.0, 107.0, 107.5] {
            let call = 100.0 * reference_call(k / 100.0, 0.04 * t);
            let put = call - (100.0 - k);
            quotes.push(Quote::call(k, call - 0.005, call + 0.005));
            quotes.push(Quote::put(k, put - 0.005, put + 0.005));
        }
        let mut expiry = ExpiryQuotes::new(t, quotes);
        expiry.public_forward = Some(100.0);
        expiries.push(expiry);
    }
    let chain = OptionChain::new(
        ContractSpec::linear_futures(European, FuturesStyle),
        0.01,
        expiries,
    );
    let fit = unfold(&chain)?;
    let carry = fit.surface.carry();
    assert_eq!(carry.maturities(), &[1.0, 10.0, 30.0]);
    let first = carry.sources()[0];
    assert!(matches!(
        first,
        CarrySource::JointFit {
            parity_pairs: 4,
            public_forward_weight: Some(w),
        } if w.is_finite() && w > 0.0
    ));
    assert_eq!(carry.sources(), &[first; 3]);
    assert_abs_diff_eq!(carry.forwards(), &[100.0; 3][..], epsilon = 1e-5);
    Ok(())
}

#[test]
fn futures_sources_distinguish_active_and_disabled_anchors() {
    let mut chain = load_fixture("syn_futures_style_margin");
    chain.expiries[1].public_forward = None;
    chain.expiries[2].public_forward = Some(120.0);
    let fit = unfold(&chain).unwrap();
    for (j, source) in fit.surface.carry().sources().iter().enumerate() {
        let CarrySource::JointFit {
            parity_pairs,
            public_forward_weight,
        } = *source
        else {
            panic!("expected joint fit for futures");
        };
        assert!(parity_pairs > 0);
        match j {
            0 => assert!(public_forward_weight.unwrap() > 0.0),
            1 => assert_eq!(public_forward_weight, None),
            _ => assert_eq!(public_forward_weight, Some(0.0)),
        }
    }
}

#[test]
fn inverse_sources_distinguish_missing_data_fallbacks() {
    let mut chain = load_fixture("syn_crypto_inverse_pure");
    for e in &mut chain.expiries {
        e.quotes.retain(|q| q.kind == OptionKind::Call);
    }
    let fit = unfold(&chain).unwrap();
    let curve = fit.surface.carry();
    assert_eq!(curve.spot(), chain.spot_ref);
    assert_eq!(curve.forwards(), &[chain.spot_ref.unwrap(); 3]);
    assert_eq!(curve.sources(), &[CarrySource::SpotReference; 3]);

    chain.spot_ref = None;
    chain.expiries[0].public_forward = Some(50_000.0);
    chain.expiries[2].public_forward = Some(51_000.0);
    let fit = unfold(&chain).unwrap();
    let curve = fit.surface.carry();
    assert_eq!(curve.spot(), None);
    assert_eq!(
        curve.sources(),
        &[
            CarrySource::PublicForward,
            CarrySource::Interpolated,
            CarrySource::PublicForward
        ]
    );
    let t = curve.maturities();
    let w = (t[1] - t[0]) / (t[2] - t[0]);
    assert_abs_diff_eq!(
        curve.forwards()[1],
        50_000.0 * 1.02_f64.powf(w),
        epsilon = 1e-8
    );

    chain.expiries[0].public_forward = None;
    let fit = unfold(&chain).unwrap();
    assert_eq!(
        fit.surface.carry().sources(),
        &[
            CarrySource::FlatExtrapolation,
            CarrySource::FlatExtrapolation,
            CarrySource::PublicForward
        ]
    );
}

#[test]
fn inverse_partial_public_forward_uses_parity_for_missing_expiries() {
    let mut chain = load_fixture("syn_crypto_inverse_pure");
    let base_out = unfold(&chain).expect("baseline inverse fit");
    let f_base = base_out.surface.carry().forwards();

    // Supply public_forward ONLY on expiry 0
    chain.expiries[0].public_forward = Some(f_base[0]);
    let mixed_out = unfold(&chain).expect("mixed inverse fit");
    let f_mixed = mixed_out.surface.carry().forwards();
    assert_eq!(
        mixed_out.surface.carry().sources(),
        &[
            CarrySource::PublicForward,
            CarrySource::InverseParity,
            CarrySource::InverseParity
        ]
    );

    // Later expiries must still match parity forwards (NOT flat-extrapolated to f_base[0])
    for j in 0..f_base.len() {
        let rel = (f_mixed[j] - f_base[j]).abs() / f_base[j];
        assert!(
            rel < 1e-4,
            "expiry {j}: mixed F={} diverged from parity F={}",
            f_mixed[j],
            f_base[j]
        );
    }
}

#[test]
fn negative_rate_long_maturity_chains_keep_finite_carry_and_bounds() -> Result<()> {
    let maturity = 15_000.0;
    let mut cfg = FitConfig::default();
    cfg.carry.allow_negative_rates = true;

    // Three strikes centered at public_forward = 100 hit distance == 0.0 with
    // bounds.1 == +inf (exp(0.05 * 15_000)) in DiscountScreen::implied_discounts.
    let make_quotes = |d: f64| {
        [95.0, 100.0, 105.0]
            .into_iter()
            .flat_map(|k| {
                let c = d * 100.0 * reference_call(k / 100.0, 0.25);
                let p = c - d * (100.0 - k);
                [
                    Quote::call(k, (c - 0.05).max(0.01), c + 0.05),
                    Quote::put(k, (p - 0.05).max(0.01), p + 0.05),
                ]
            })
            .collect::<Vec<_>>()
    };

    let mut fut_expiry = ExpiryQuotes::new(maturity, make_quotes(1.0));
    fut_expiry.public_forward = Some(100.0);
    let fut_chain = OptionChain::new(
        ContractSpec::linear_futures(European, Upfront),
        0.01,
        vec![fut_expiry],
    );
    let fut_fit = unfold_with(&fut_chain, &cfg)?;
    let fut_carry = fut_fit.surface.carry();
    assert!(
        fut_carry
            .forwards()
            .iter()
            .all(|f| f.is_finite() && *f > 0.0)
    );
    assert!(
        fut_carry
            .zero_rates()
            .is_some_and(|r| r.iter().all(|v| v.is_finite()))
    );
    Surface::from_snapshot(fut_fit.surface.to_snapshot())?;

    // American chains with allow_negative_rates = true at t = 15_000 exercise
    // infinite bounds.1 in DiscountScreen uncertainty, rate_curve fallback, and
    // book monotonicity screening.
    let mut am_chain = OptionChain::new(
        ContractSpec::linear_spot(American),
        0.01,
        vec![ExpiryQuotes::new(maturity, make_quotes(1.0))],
    );
    am_chain.spot_ref = Some(100.0);
    am_chain.rate_curve = vec![RatePoint::new(1.0, -0.05)];
    let am_fit = unfold_with(&am_chain, &cfg)?;
    let am_carry = am_fit.surface.carry();
    assert!(
        am_carry
            .forwards()
            .iter()
            .all(|f| f.is_finite() && *f > 0.0)
    );
    assert!(
        am_carry
            .zero_rates()
            .is_some_and(|r| r.iter().all(|v| v.is_finite()))
    );
    Surface::from_snapshot(am_fit.surface.to_snapshot())?;

    // Single-pair American chain forces the points.len() < 2 rate_curve fallback
    // in DiscountScreen::new when flat extrapolation overflows c.discount(15_000).
    let mut single_pair_chain = OptionChain::new(
        ContractSpec::linear_spot(American),
        0.01,
        vec![ExpiryQuotes::new(
            maturity,
            vec![
                Quote::put(95.0, 4.95, 5.05),
                Quote::call(100.0, 9.95, 10.05),
                Quote::put(100.0, 9.95, 10.05),
                Quote::call(105.0, 4.95, 5.05),
            ],
        )],
    );
    single_pair_chain.spot_ref = Some(100.0);
    single_pair_chain.rate_curve = vec![RatePoint::new(1.0, -0.05)];
    let single_fit = unfold_with(&single_pair_chain, &cfg)?;
    assert!(
        single_fit
            .surface
            .carry()
            .zero_rates()
            .is_some_and(|r| r.iter().all(|v| v.is_finite()))
    );
    Surface::from_snapshot(single_fit.surface.to_snapshot())?;
    Ok(())
}

#[test]
fn long_maturity_spot_and_shared_delivery_futures_keep_finite_carry_qp() -> Result<()> {
    let spot_quotes = vec![
        Quote::call(90.0, 15.0, 15.2),
        Quote::put(90.0, 5.0, 5.2),
        Quote::call(100.0, 10.0, 10.2),
        Quote::put(100.0, 10.0, 10.2),
        Quote::call(110.0, 6.0, 6.2),
        Quote::put(110.0, 16.0, 16.2),
    ];
    let mut spot_chain = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![ExpiryQuotes::new(40_000.0, spot_quotes)],
    );
    spot_chain.spot_ref = Some(100.0);
    let spot_fit = unfold(&spot_chain)?;
    assert!(
        spot_fit
            .surface
            .carry()
            .zero_rates()
            .is_some_and(|r| r.iter().all(|v| v.is_finite()))
    );
    Surface::from_snapshot(spot_fit.surface.to_snapshot())?;

    // Two expiries on one delivery where futures_discount_prior(40_000) underflows to 0
    // even though max_rate = 1e-5 keeps legal discounts near exp(-0.4).
    let make_expiry = |t: f64, d: f64, v: f64| {
        let mut quotes = Vec::new();
        for k in [90.0, 100.0, 110.0] {
            let c = d * 100.0 * reference_call(k / 100.0, v);
            let p = c - d * (100.0 - k);
            quotes.push(Quote::call(k, (c - 0.05).max(0.01), c + 0.05));
            quotes.push(Quote::put(k, (p - 0.05).max(0.01), p + 0.05));
        }
        let mut expiry = ExpiryQuotes::new(t, quotes);
        expiry.delivery = Some("D1".into());
        expiry
    };
    let fut_chain = OptionChain::new(
        ContractSpec::linear_futures(European, Upfront),
        0.01,
        vec![
            make_expiry(1.0, (-1e-5_f64).exp(), 0.25),
            make_expiry(40_000.0, (-0.4_f64).exp(), 0.45),
        ],
    );
    let mut cfg = FitConfig::default();
    cfg.carry.max_rate = 1e-5;
    let fut_fit = unfold_with(&fut_chain, &cfg)?;
    let carry = fut_fit.surface.carry();
    assert_abs_diff_eq!(carry.forwards()[0], carry.forwards()[1], epsilon = 1e-6);
    assert!(
        carry
            .zero_rates()
            .is_some_and(|r| r.iter().all(|v| v.is_finite()))
    );
    Surface::from_snapshot(fut_fit.surface.to_snapshot())?;
    Ok(())
}

#[test]
fn tiny_maturity_carry_never_leaks_infinite_rates() -> Result<()> {
    let make_chain = |maturity: f64, spot_ref: f64| {
        let quotes = vec![
            Quote::call(95.0, 10.0, 10.2),
            Quote::put(95.0, 5.0, 5.2),
            Quote::call(100.0, 7.5, 7.7),
            Quote::put(100.0, 7.5, 7.7),
            Quote::call(105.0, 5.5, 5.7),
            Quote::put(105.0, 10.5, 10.7),
        ];
        // American linear spot pins S0 = spot_ref, so an inconsistent spot_ref
        // makes log(S0 / F) / maturity overflow deterministically on subnormal T.
        let mut chain = OptionChain::new(
            ContractSpec::linear_spot(American),
            0.01,
            vec![ExpiryQuotes::new(maturity, quotes)],
        );
        chain.spot_ref = Some(spot_ref);
        chain
    };

    let err = unfold(&make_chain(1e-316, 105.0)).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::SolverFailure);

    // Matching spot stays finite, clamps the discount factor to the zero-rate
    // ceiling on subnormal maturity, and round-trips cleanly.
    let fit = unfold(&make_chain(1e-308, 100.0))?;
    let carry = fit.surface.carry();
    assert_eq!(carry.zero_rates(), Some(&[0.0][..]));
    assert!(
        carry
            .implied_yields()
            .is_some_and(|q| q.iter().all(|v| v.is_finite()))
    );
    assert!(carry.interpolate(1e-308).is_ok());
    Surface::from_snapshot(fit.surface.to_snapshot())?;
    Ok(())
}

#[test]
fn inverse_parity_recovers_forwards_above_one_trillion() -> Result<()> {
    let forward = 1e13;
    let quotes: Vec<_> = [0.9, 1.0, 1.1]
        .into_iter()
        .flat_map(|m| {
            let k = m * forward;
            let call = reference_call(m, 0.30);
            let put = call - (1.0 - m);
            [
                Quote::call(k, (call - 1e-4).max(1e-5), call + 1e-4),
                Quote::put(k, (put - 1e-4).max(1e-5), put + 1e-4),
            ]
        })
        .collect();
    let chain = OptionChain::new(
        ContractSpec::inverse_spot(),
        1e-5,
        vec![ExpiryQuotes::new(0.5, quotes)],
    );
    let fit = unfold(&chain)?;
    let carry = fit.surface.carry();
    assert_eq!(carry.sources(), &[CarrySource::InverseParity]);
    let rel = (carry.forwards()[0] - forward).abs() / forward;
    assert!(
        rel < 1e-3,
        "got F={}, expected {forward}",
        carry.forwards()[0]
    );
    Surface::from_snapshot(fit.surface.to_snapshot())?;
    Ok(())
}
