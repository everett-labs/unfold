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

//! Numerical scale, contract conventions and outliers in synthetic quote books.

use tests_integration::harness::Rng;
use tests_integration::harness::Stream;
use tests_integration::harness::SynthParams;
use tests_integration::harness::assert_fit_invariants;
use tests_integration::harness::assert_invalid;
use tests_integration::harness::build_deterministic_chain;
use tests_integration::harness::build_synthetic_chain;
use tests_integration::harness::check_adversarial_fit;
use tests_integration::harness::checked;
use unfold_core::ContractSpec;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::FitConfig;
use unfold_core::OptionKind;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::QuoteSelection;
use unfold_core::config::CarryConfig;
use unfold_core::unfold_with;

use crate::case;
use crate::property_case_count;

fn extreme_params(rng: &mut Rng) -> (SynthParams, bool) {
    let spec = *rng.choose(&[
        ContractSpec::linear_spot(European),
        ContractSpec::linear_spot(American),
        ContractSpec::linear_futures(European, Upfront),
        ContractSpec::linear_futures(American, Upfront),
        ContractSpec::linear_futures(European, FuturesStyle),
        ContractSpec::linear_futures(American, FuturesStyle),
        ContractSpec::inverse_spot(),
    ]);
    let count = rng.range_usize(1, 13);
    let spacing = rng.range_usize(0, 4);
    let mut maturities: Vec<_> = (0..count)
        .map(|i| match spacing {
            0 => rng.log_uniform(1e-5, 1e-3),
            1 => rng.range_f64(0.5, 5.0),
            2 if i == 0 => rng.log_uniform(2e-5, 2e-3),
            2 => rng.log_uniform(5e-3, 5.0),
            _ => rng.log_uniform(0.015, 2.0),
        })
        .collect();
    maturities.sort_by(f64::total_cmp);
    for j in 1..count {
        if maturities[j] <= maturities[j - 1] + 1e-6 {
            maturities[j] = maturities[j - 1] + rng.log_uniform(1e-5, 0.05);
        }
    }

    let spot = rng.log_uniform(0.05, 100_000.0);
    let tick = if spec.is_inverse() {
        rng.log_uniform(1e-6, 1e-2)
    } else if rng.bool_p(0.65) {
        (spot * rng.log_uniform(1e-5, 2e-3)).clamp(1e-6, 50.0)
    } else {
        rng.log_uniform(1e-6, 50.0)
    };
    let allow_negative_rates = rng.bool_p(0.45);
    let r = rng.range_f64(if allow_negative_rates { -0.04 } else { 0.0 }, 0.12);
    let q = rng.range_f64(0.0, 0.04);
    let base_vol = rng.log_uniform(0.08, 1.10);

    // Independent deliveries, consecutive groups or interleaved groups.
    let groups = rng.range_usize(1, count.min(4) + 1);
    let layout = rng.range_usize(0, 3);
    let forwards: Vec<_> = (0..groups)
        .map(|j| spot * (1.0 + 0.02 * (j as f64 - 0.5) + rng.range_f64(-0.01, 0.01)))
        .collect();
    let (deliveries, delivery_forwards) = (0..count)
        .map(|j| {
            let group = match layout {
                0 => return (None, spot * (1.0 + rng.range_f64(-0.03, 0.03))),
                1 => j * groups / count,
                _ => j % groups,
            };
            (Some(format!("delivery-{group}")), forwards[group])
        })
        .unzip();

    let mut divs = Vec::new();
    if !spec.is_futures() && !spec.is_inverse() && count >= 2 && rng.bool_p(0.4) {
        let j = rng.range_usize(1, count);
        let time = 0.5 * (maturities[j - 1] + maturities[j]);
        divs.push((time, spot * rng.range_f64(0.003, 0.025)));
    }
    let params = SynthParams {
        spot,
        tick,
        r,
        q,
        base_vol,
        deliveries,
        delivery_forwards,
        divs,
        n_strikes: rng.range_usize(7, 19),
        drop_side_prob: if rng.bool_p(0.6) {
            rng.range_f64(0.05, 0.45)
        } else {
            0.0
        },
        half_spread_ticks: rng.range_f64(0.5, 4.0),
        rel_half_spread: rng.range_f64(0.002, 0.02),
        include_spot_ref: rng.bool_p(0.55),
        include_public_forward: rng.bool_p(0.65),
        ..SynthParams::new(spec, maturities)
    };
    (params, allow_negative_rates)
}

#[test]
fn extreme_scale_chains_preserve_invariants() {
    for i in 0..property_case_count(25) {
        let (mut rng, ctx) = case(Stream::ExtremeScale, i);
        let (params, allow_negative_rates) = extreme_params(&mut rng);
        let mut chain = build_synthetic_chain(&params, &mut rng).chain;
        for expiry in &mut chain.expiries {
            rng.shuffle(&mut expiry.quotes);
        }
        rng.shuffle(&mut chain.expiries);
        let config = FitConfig {
            quote_selection: *rng.choose(&[
                QuoteSelection::ContractDefault,
                QuoteSelection::All,
                QuoteSelection::OtmOnly,
            ]),
            carry: CarryConfig {
                allow_negative_rates,
                max_rate: rng.range_f64(0.08, 0.25),
            },
            ..FitConfig::default()
        };
        if chain.spec.is_inverse() && config.quote_selection == QuoteSelection::All {
            assert_invalid(unfold_with(&chain, &config), &ctx);
        } else {
            check_adversarial_fit(&chain, &config, &ctx);
        }
    }
    let (_, ctx) = case(Stream::ExtremeScale, usize::MAX);

    // Check both selections on the same liquid inverse book, even in a short run.
    let params = SynthParams::new(ContractSpec::inverse_spot(), vec![0.1, 0.4]);
    let chain = build_deterministic_chain(&params).chain;
    let mut config = FitConfig::default();
    let fit = checked(unfold_with(&chain, &config), &ctx);
    assert_fit_invariants(&chain, &config, &fit, true, &ctx);
    config.quote_selection = QuoteSelection::All;
    assert_invalid(unfold_with(&chain, &config), &ctx);
}

fn poison_quotes(
    quotes: &mut [Quote],
    forward: f64,
    params: &SynthParams,
    mode: usize,
    rng: &mut Rng,
    ctx: &str,
) {
    let spot = params.spot;
    let tick = params.tick;
    assert!(quotes.len() >= 2, "{ctx} insufficient quotes for outliers");
    let index = rng.range_usize(0, quotes.len());
    match mode {
        0 | 3 => {
            // Raise one bid or a pair of adjacent quotes, keeping both spreads valid.
            let (width, bump) = if mode == 0 {
                (1, rng.range_f64(15.0, 80.0) * tick + 0.03 * spot)
            } else {
                (2, rng.range_f64(10.0, 50.0) * tick + 0.02 * spot)
            };
            let start = index.min(quotes.len() - width);
            for quote in &mut quotes[start..start + width] {
                let bid = quote.ask.or(quote.bid).unwrap_or(tick) + bump;
                quote.bid = Some(bid);
                quote.ask = Some(bid + 2.0 * tick);
            }
        }
        1 => {
            let penny = rng.range_f64(1.0, 3.0) * tick;
            quotes[index].bid = Some(penny);
            quotes[index].ask = Some(penny + tick);
        }
        2 => {
            // A stale deep in-the-money quote can give a false parity signal.
            let intrinsic = |q: &Quote| match q.kind {
                OptionKind::Call => forward - q.strike,
                OptionKind::Put => q.strike - forward,
            };
            let quote = quotes
                .iter_mut()
                .max_by(|a, b| intrinsic(a).total_cmp(&intrinsic(b)))
                .unwrap_or_else(|| panic!("{ctx} missing wing"));
            let shift = rng.range_f64(0.02, 0.08) * spot * if rng.bool_p(0.5) { 1.0 } else { -1.0 };
            let mid = 0.5 * (quote.bid.unwrap_or(tick) + quote.ask.unwrap_or(tick));
            let stale = (mid + shift).max(3.0 * tick);
            quote.bid = Some(stale - tick);
            quote.ask = Some(stale + tick);
        }
        4 => {
            quotes[index].bid = None;
            quotes[index].ask = Some(tick);
        }
        _ => {
            quotes[index].bid = Some(tick);
            quotes[index].ask = Some(spot * rng.range_f64(0.1, 0.5));
        }
    }
}

#[test]
fn poisoned_quote_books_preserve_invariants() {
    let config = FitConfig::default();
    for i in 0..property_case_count(25) {
        let (mut rng, ctx) = case(Stream::Poison, i);
        let spec = *rng.choose(&[
            ContractSpec::linear_spot(American),
            ContractSpec::linear_spot(American),
            ContractSpec::linear_futures(American, Upfront),
            ContractSpec::linear_spot(European),
            ContractSpec::linear_futures(European, Upfront),
        ]);
        let spot = 100.0 * rng.log_uniform(0.5, 4.0);
        let tick = if spot > 200.0 { 0.05 } else { 0.01 };
        let r = rng.range_f64(0.02, 0.07);
        let base_vol = rng.range_f64(0.18, 0.45);
        let count = rng.range_usize(3, 7);
        let maturities: Vec<_> = (1..=count).map(|j| j as f64 * 0.12 + 0.03).collect();
        let divs = if !spec.is_futures() && !rng.bool_p(0.75) {
            vec![(0.5 * (maturities[1] + maturities[2]), 0.01 * spot)]
        } else {
            vec![]
        };
        let params = SynthParams {
            spot,
            tick,
            r,
            base_vol,
            deliveries: (0..count)
                .map(|j| Some(format!("delivery-{}", j / 2)))
                .collect(),
            delivery_forwards: (0..count)
                .map(|j| spot * (1.0 + 0.01 * (j / 2) as f64))
                .collect(),
            divs,
            n_strikes: 15,
            half_spread_ticks: rng.range_f64(1.0, 2.5),
            rel_half_spread: 0.004,
            include_spot_ref: !spec.is_futures() && rng.bool_p(0.7),
            include_public_forward: spec.is_futures() && rng.bool_p(0.6),
            crr_steps: 180,
            ..SynthParams::new(spec, maturities)
        };
        let mut book = build_synthetic_chain(&params, &mut rng);
        for j in 0..rng.range_usize(1, 4) {
            let expiry = rng.range_usize(0, count);
            let mode = if j == 0 { i % 6 } else { rng.range_usize(0, 6) };
            poison_quotes(
                &mut book.chain.expiries[expiry].quotes,
                book.true_forwards[expiry],
                &params,
                mode,
                &mut rng,
                &ctx,
            );
        }
        check_adversarial_fit(&book.chain, &config, &ctx);

        // Isolate the crossing by changing only one side of a previously valid book.
        let quotes = &mut book.chain.expiries[rng.range_usize(0, count)].quotes;
        let index = rng.range_usize(0, quotes.len());
        let quote = &mut quotes[index];
        let ask = quote.ask.unwrap_or_else(|| panic!("{ctx} missing ask"));
        quote.bid = Some(ask + rng.range_f64(1.0, 20.0) * tick);
        assert_invalid(unfold_with(&book.chain, &config), &ctx);
    }
    let (_, ctx) = case(Stream::Poison, usize::MAX);
    for exercise in [European, American] {
        let params = SynthParams::new(ContractSpec::linear_spot(exercise), vec![0.15, 0.35, 0.6]);
        let mut chain = build_deterministic_chain(&params).chain;
        let clean = checked(unfold_with(&chain, &config), &ctx);
        assert_fit_invariants(&chain, &config, &clean, false, &ctx);
        // One stale call, displaced by 300 ticks. Check all other strikes,
        // including both neighbors, in the original premium units.
        let stale = &mut chain.expiries[1].quotes[12];
        let strike = stale.strike;
        stale.bid = stale.bid.map(|p| p + 3.0);
        stale.ask = stale.ask.map(|p| p + 3.0);
        let poisoned = checked(unfold_with(&chain, &config), &ctx);
        assert_fit_invariants(&chain, &config, &poisoned, true, &ctx);
        for (i, (a, b)) in clean
            .surface
            .expiries()
            .zip(poisoned.surface.expiries())
            .enumerate()
        {
            assert!(
                (a.forward() - b.forward()).abs() < 0.25,
                "{ctx} forward {i}"
            );
            assert!(
                (a.discount_factor().expect(&ctx) - b.discount_factor().expect(&ctx)).abs() < 0.003,
                "{ctx} discount {i}"
            );
            let (a, b) = (a.pricer(), b.pricer());
            for q in &chain.expiries[i].quotes {
                if i == 1 && q.strike == strike {
                    continue;
                }
                let x = checked(a.price(q.kind, q.strike), &ctx);
                let y = checked(b.price(q.kind, q.strike), &ctx);
                assert!((x - y).abs() < 0.30, "{ctx} {q:?} {x} vs {y}");
            }
        }
    }
}
