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

//! Distribution shape, sparse quote influence and strike order.

use serde::Deserialize;
use tests_integration::reference_call;
use unfold_core::ContractSpec;
use unfold_core::ExerciseStyle::European;
use unfold_core::Expiry;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::Quote;
use unfold_core::QuoteSelection;
use unfold_core::Result;
use unfold_core::Surface;
use unfold_core::score_quotes;
use unfold_core::unfold;
use unfold_core::unfold_with;

#[derive(Deserialize)]
struct Fixture {
    input: OptionChain,
}

fn book(quotes: Vec<Quote>, tick: f64) -> OptionChain {
    let mut expiry = ExpiryQuotes::new(0.25, quotes);
    expiry.public_forward = Some(100.0);
    let spec = ContractSpec::linear_futures(European, FuturesStyle);
    OptionChain::new(spec, tick, vec![expiry])
}

fn fit(chain: &OptionChain) -> Result<Surface> {
    let fit = unfold(chain)?;
    assert!(fit.audit.unwrap().passed);
    Ok(fit.surface)
}

// Count substantial peaks over the quoted region, including between strikes.
fn modes(expiry: Expiry<'_>) -> usize {
    let density = expiry.distribution();
    let samples = (0..=480)
        .map(|i| density.density(76.0 + 0.1 * f64::from(i)))
        .collect::<Vec<_>>();
    let peak = samples.iter().copied().fold(0.0_f64, f64::max);
    samples
        .windows(3)
        .filter(|w| w[0] < w[1] && w[1] >= w[2] && w[1] > 0.05 * peak)
        .count()
}

#[test]
fn put_wing_alone_leaves_room_for_the_peak_below_the_forward() -> Result<()> {
    // These puts come from a single lognormal distribution. Its mode
    // lies between the highest quoted strike and the forward, where a
    // rule requiring the density to decay away from 100 would erase it.
    let tick = 0.01;
    let variance = 0.60 * 0.60 * 0.25;
    let quotes = (50..=75)
        .step_by(5)
        .map(|i| {
            let k = f64::from(i);
            let put = 100.0 * reference_call(k / 100.0, variance) + k - 100.0;
            Quote::put(k, put - tick, put + tick)
        })
        .collect();
    let fit = unfold(&book(quotes, tick))?;
    assert!(fit.audit.unwrap().passed);
    assert_eq!(fit.diagnostics.quote_fit.within_one_tick_pct, 100.0);
    let dist = fit.surface.expiry(0).unwrap().distribution();
    let mode = 100.0 * (-1.5 * variance).exp();
    assert!(dist.density(dist.mode()?.unwrap()) >= dist.density(mode));
    assert!(dist.density(mode) > dist.density(75.0));
    assert!(dist.density(mode) > dist.density(100.0));
    Ok(())
}

// The put and call wings meet at 5 with the same call slope (-0.15)
// after parity. The call at twice the forward still costs 0.625.
fn heavy_right_wing() -> OptionChain {
    let tick = 0.005;
    let quotes = (75..=200)
        .step_by(5)
        .map(|i| {
            let k = f64::from(i);
            let x = k / 100.0;
            if k < 100.0 {
                let put = 5.0 * x.powi(17);
                Quote::put(k, put - tick, put + tick)
            } else {
                let call = 5.0 * x.powi(-3);
                Quote::call(k, call - tick, call + tick)
            }
        })
        .collect();
    book(quotes, tick)
}

#[test]
fn a_heavy_call_wing_keeps_outer_bids_without_a_density_rebound() -> Result<()> {
    let chain = heavy_right_wing();
    let surface = fit(&chain)?;
    let expiry = surface.expiry(0).unwrap();
    for q in chain.expiries[0].quotes.iter().rev().take(8) {
        let k = q.strike;
        let price = expiry.european_price(Call, k)?;
        let bid = q.bid.unwrap();
        assert!(price + chain.tick >= bid, "K={k}: {price} vs {bid}");
    }

    // Follow the density from the quoted wing through the unquoted
    // interval and into the analytic tail. A local trough can hide a
    // second peak even when the two endpoints look well ordered.
    // Allow at most a 1% rise from any earlier low.
    let dist = expiry.distribution();
    let mut low = dist.density(180.0);
    for i in 361..=500 {
        let k = f64::from(i) / 2.0;
        let density = dist.density(k);
        assert!(density > 0.0, "K={k}: {density}");
        assert!(density <= 1.01 * low, "K={k}: {low} -> {density}");
        low = low.min(density);
    }
    Ok(())
}

// Both strikes are beyond the quoted wing. Taking the ratio removes
// the fitted level at the join and isolates the decay over half a forward.
fn tail_price_ratio(surface: &Surface) -> Result<f64> {
    let expiry = surface.expiry(0).unwrap();
    Ok(expiry.european_price(Call, 300.0)? / expiry.european_price(Call, 250.0)?)
}

#[test]
fn only_five_or_more_outer_calls_with_falling_prices_relax_the_tail() -> Result<()> {
    // Hold the ATM width and last strike fixed while changing only the wing.
    let tick = 0.01;
    let ratio = |outer: &[Quote]| -> Result<f64> {
        // Body calls must neither count toward five nor invalidate the outer sample.
        let mut quotes = (85..=105)
            .step_by(2)
            .map(|i| {
                let k = f64::from(i);
                let call = 100.0 * reference_call(k / 100.0, 0.3 * 0.3);
                let mid = call - (100.0 - k).max(0.0);
                let quote = if k < 100.0 { Quote::put } else { Quote::call };
                quote(k, mid - tick, mid + tick)
            })
            .collect::<Vec<_>>();
        quotes.extend_from_slice(outer);
        // Admit ITM puts so the parity control reaches the tail estimator.
        let cfg = FitConfig {
            quote_selection: QuoteSelection::All,
            ..FitConfig::default()
        };
        let fit = unfold_with(&book(quotes, tick), &cfg)?;
        assert!(fit.audit.unwrap().passed);
        tail_price_ratio(&fit.surface)
    };
    let strikes = [160.0, 170.0, 180.0, 190.0, 200.0];
    let falling = strikes.map(|k: f64| {
        let call = 10.0 * (100.0 / k).powi(3);
        Quote::call(k, call - tick, call + tick)
    });
    let reference = ratio(&falling[1..])?;
    let relaxed = ratio(&falling)?;
    assert!(reference < 0.3 && relaxed > 0.4, "{reference} -> {relaxed}");

    let unchanged = |wing: &[Quote]| -> Result<()> {
        let actual = ratio(wing)?;
        assert!((actual - reference).abs() < 1e-6, "{wing:?}: {actual}");
        Ok(())
    };
    // Straddle the inverse-strike boundary without relying on exact log rounding.
    // Even when most spreads overlap, a sufficiently steep decline still counts.
    let wide_wing = |elasticity: f64| {
        strikes.map(|k| {
            let call = 2.0 * (160.0 / k).powf(elasticity);
            Quote::call(k, 0.85 * call, 1.15 * call)
        })
    };
    unchanged(&wide_wing(0.99))?;
    let slow = ratio(&wide_wing(1.01))?;
    let faster = ratio(&wide_wing(1.8))?;
    assert!(
        slow > faster && faster > relaxed,
        "{slow} > {faster} > {relaxed}"
    );

    // Neither a one-sided quote nor a parity-equivalent put supplies a fifth call.
    let first = &falling[0];
    let bid = first.bid.unwrap();
    let ask = first.ask.unwrap();
    for fifth in [
        Quote::ask_only(Call, 160.0, ask),
        Quote::bid_only(Call, 160.0, bid),
        Quote::put(160.0, bid + 60.0, ask + 60.0),
    ] {
        let mut wing = falling.clone();
        wing[0] = fifth;
        unchanged(&wing)?;
    }

    // Faster decay is evidence against relaxing the reference.
    unchanged(&strikes.map(|k| {
        let call = (160.0 / k).powi(12);
        Quote::call(k, call - tick, call + tick)
    }))?;

    // A single flat price fits every spread. Raising the second ask by
    // one tick makes six of ten midpoint slopes negative without changing that.
    for raised in 0..=2 {
        let mut wing = strikes.map(|k| Quote::call(k, 1.0, 4.0));
        for q in &mut wing[..raised] {
            q.ask = Some(4.0 + tick);
        }
        unchanged(&wing)?;
    }
    unchanged(&strikes.map(|k| Quote::call(k, 1.0, 4.0 + (k - 160.0) / 40.0)))?;
    Ok(())
}

#[test]
fn an_explicit_decay_rate_overrides_a_slower_quoted_wing() -> Result<()> {
    let chain = heavy_right_wing();
    let mut cfg = FitConfig::default();
    let rate = 2.5;
    cfg.spline.right_tail_lambda = Some(rate);
    let fit = unfold_with(&chain, &cfg)?;
    assert!(fit.audit.unwrap().passed);
    let ratio = tail_price_ratio(&fit.surface)?;
    assert!((ratio - (-0.5 * rate).exp()).abs() < 1e-9, "{ratio}");
    Ok(())
}

#[test]
fn one_stale_outer_ask_cannot_flatten_the_call_tail() -> Result<()> {
    let mut chain = heavy_right_wing();
    let clean = tail_price_ratio(&fit(&chain)?)?;
    // Keep the clean price inside the spread but lift the midpoint
    // above every other outer call, reversing the endpoint slope.
    chain.expiries[0].quotes.last_mut().unwrap().ask = Some(5.0);
    let stressed = tail_price_ratio(&fit(&chain)?)?;
    assert!((0.4..0.65).contains(&clean), "{clean}");
    assert!((stressed - clean).abs() < 0.01, "{clean} -> {stressed}");
    Ok(())
}

#[test]
fn a_fine_tick_kink_does_not_split_a_single_peak() -> Result<()> {
    // A 0.115 volatility point bump costs five ticks at 110. The midpoints
    // still admit a decreasing convex call curve across the entire grid.
    let tick = 0.003;
    let mut calls = Vec::new();
    let quotes = (-16..=16)
        .map(|i| {
            let k = 100.0 + 1.25 * f64::from(i);
            let iv: f64 = if k == 110.0 { 0.20115 } else { 0.20 };
            let c = 100.0 * reference_call(k / 100.0, iv * iv * 0.25);
            calls.push(c);
            let mid = c - (100.0 - k).max(0.0);
            let quote = if k < 100.0 { Quote::put } else { Quote::call };
            quote(k, mid - tick / 2.0, mid + tick / 2.0)
        })
        .collect();
    assert!(
        calls
            .windows(3)
            .all(|w| w[0] > w[1] && w[0] + w[2] > 2.0 * w[1])
    );
    let surface = fit(&book(quotes, tick))?;
    let expiry = surface.expiry(0).unwrap();
    assert_eq!(modes(expiry), 1);
    for k in [100.0, 108.75, 110.0, 111.25] {
        let iv = expiry.iv(k)?.unwrap();
        assert!((iv - 0.20).abs() < 0.001, "K={k}: IV {iv}");
    }
    Ok(())
}

#[test]
fn a_stale_quote_inside_the_convex_bounds_does_not_create_an_event() -> Result<()> {
    // A convex curve can still sit inside every spread. Set all clean
    // prices to their asks and take the stale bid at the unpaired strike.
    let t = 90.0 / 365.0;
    let half = 0.25;
    let mut quotes = Vec::new();
    let mut witness = Vec::new();
    for i in 0..10 {
        let k = 82.0 + 4.0 * f64::from(i);
        let call = 100.0 * reference_call(k / 100.0, 0.25 * 0.25 * t);
        quotes.push(Quote::call(k, call - half, call + half));
        if k == 102.0 {
            witness.push(call + 0.70 - half);
        } else {
            let put = call + k - 100.0;
            quotes.push(Quote::put(k, put - half, put + half));
            witness.push(call + half);
        }
    }
    assert!(
        witness
            .windows(3)
            .all(|w| w[0] > w[1] && w[0] + w[2] >= 2.0 * w[1])
    );
    let spec = ContractSpec::linear_spot(European);
    let mut chain = OptionChain::new(spec, 0.01, vec![ExpiryQuotes::new(t, quotes)]);
    chain.spot_ref = Some(100.0);
    let clean = fit(&chain)?;
    let call = chain.expiries[0]
        .quotes
        .iter_mut()
        .find(|q| q.strike == 102.0)
        .unwrap();
    *call.bid.as_mut().unwrap() += 0.70;
    *call.ask.as_mut().unwrap() += 0.70;
    let stale_bid = call.bid.unwrap();
    let stressed = fit(&chain)?;
    let before = clean.expiry(0).unwrap();
    let after = stressed.expiry(0).unwrap();
    assert_eq!(modes(before), 1);
    assert_eq!(modes(after), 1);
    assert!(after.european_price(Call, 102.0)? < stale_bid);
    let shift = (after.atm_iv().unwrap() - before.atm_iv().unwrap()).abs();
    assert!(shift < 0.01, "ATM IV moved by {} points", shift * 100.0);
    chain.expiries[0].quotes.retain(|q| q.strike != 102.0);
    let score = score_quotes(&stressed, &chain, 0.0)?;
    assert_eq!(score.n_evaluated_quotes, 18);
    assert_eq!(score.within_one_tick_pct, 100.0);
    Ok(())
}

#[test]
fn standalone_curvature_needs_three_nearby_reliable_strikes() -> Result<()> {
    let tick = 0.001;
    let tight = |k, mid| Quote::call(k, mid - tick, mid + tick);
    let left = Quote::put(98.0, 2.96 - tick, 2.96 + tick);
    let atm = tight(100.0, 3.94);
    let standalone = |quotes: Vec<Quote>| -> Result<Surface> {
        let count = quotes.len();
        let result = unfold(&book(quotes, tick))?;
        assert!(result.audit.unwrap().passed);
        assert_eq!(result.diagnostics.quote_fit.n_evaluated_quotes, count);
        Ok(result.surface)
    };
    // The ATM premium implies a width near 10%. The gap to 123 exceeds two widths.
    for quotes in [
        vec![atm.clone()],
        vec![left.clone(), atm.clone()],
        vec![left.clone(), atm.clone(), tight(123.0, 0.078)],
    ] {
        let surface = standalone(quotes)?;
        assert_eq!(modes(surface.expiry(0).unwrap()), 1);
    }

    // With a tight third quote the butterfly costs 0.24, against about 0.16
    // for a lognormal with the same ATM premium. Preserve most of the excess.
    let close = vec![left.clone(), atm.clone(), tight(102.0, 3.16)];
    let surface = standalone(close)?;
    let expiry = surface.expiry(0).unwrap();
    let call = |k| expiry.european_price(Call, k);
    let butterfly = call(98.0)? - 2.0 * call(100.0)? + call(102.0)?;
    assert!(butterfly > 0.20, "butterfly={butterfly}");

    // With a wide third quote the bid starts at the half-spread. Tick and
    // vega add less than one tick to the noise, so raising the bid crosses it.
    let wide = |bid| {
        let right = Quote::call(102.0, bid, 4.74);
        standalone(vec![left.clone(), atm.clone(), right])
    };
    let before = wide(1.58)?;
    let after = wide(1.58 + tick)?;
    let a = before.expiry(0).unwrap();
    let b = after.expiry(0).unwrap();
    assert_eq!(modes(a), 1);
    assert_eq!(modes(b), 1);
    for k in 76..=124 {
        let shift = a.european_price(Call, k.into())? - b.european_price(Call, k.into())?;
        assert!(shift.abs() <= tick, "K={k}, shift={shift}");
    }
    Ok(())
}

fn sparse_calendar() -> OptionChain {
    let tick = 0.001;
    let slice = |time: f64, strikes: &[f64], bump: f64| {
        let quotes = strikes
            .iter()
            .enumerate()
            .map(|(i, &k)| {
                let call = 100.0 * reference_call(k / 100.0, 0.20 * 0.20 * time);
                let noise = if i % 2 == 0 { bump } else { -bump };
                let mid = call - (100.0 - k).max(0.0) + noise;
                let quote = if k < 100.0 { Quote::put } else { Quote::call };
                quote(k, mid - tick, mid + tick)
            })
            .collect();
        let mut expiry = ExpiryQuotes::new(time, quotes);
        expiry.delivery = Some("A".into());
        expiry.public_forward = Some(100.0);
        expiry
    };
    // Alternating marks on the middle expiry preserve convexity but imply very different
    // prices for adjacent butterflies. Neither liquid neighbor has a second peak.
    let dense = (80..=120).step_by(2).map(f64::from).collect::<Vec<_>>();
    let expiries = vec![
        slice(0.20, &dense, 0.0),
        slice(0.25, &[97.0, 99.0, 101.0, 103.0], 0.008),
        slice(0.30, &dense, 0.0),
    ];
    let spec = ContractSpec::linear_futures(European, FuturesStyle);
    OptionChain::new(spec, tick, expiries)
}

#[test]
fn sparse_quotes_between_liquid_expiries_do_not_split_the_density() -> Result<()> {
    let surface = fit(&sparse_calendar())?;
    for i in 0..3 {
        assert_eq!(modes(surface.expiry(i).unwrap()), 1, "expiry={i}");
    }
    let expiry = surface.expiry(1).unwrap();
    assert!((expiry.atm_iv().unwrap() - 0.20).abs() < 0.001);
    Ok(())
}

#[test]
fn wide_wing_quotes_do_not_split_a_sparse_density() -> Result<()> {
    let mut chain = sparse_calendar();
    // All seven wide spreads contain the reference price and add no detail near the forward.
    let quotes = &mut chain.expiries[1].quotes;
    for k in [72.0, 73.0, 74.0] {
        quotes.push(Quote::put(k, chain.tick, 1.0));
    }
    for k in [134.0, 135.0, 136.0, 137.0] {
        quotes.push(Quote::call(k, chain.tick, 1.0));
    }
    let surface = fit(&chain)?;
    assert_eq!(modes(surface.expiry(1).unwrap()), 1);
    Ok(())
}

#[test]
fn disabling_density_smoothing_keeps_sparse_prices_within_one_tick() -> Result<()> {
    let chain = sparse_calendar();
    let smoothed = fit(&chain)?;
    let mut cfg = FitConfig::default();
    cfg.spline.density_smooth = 0.0;
    let unsmoothed = unfold_with(&chain, &cfg)?;
    assert!(unsmoothed.audit.unwrap().passed);

    assert_eq!(modes(smoothed.expiry(1).unwrap()), 1);
    let sparse = OptionChain::new(chain.spec, chain.tick, vec![chain.expiries[1].clone()]);
    let off = score_quotes(&unsmoothed.surface, &sparse, 0.0)?;
    assert_eq!(off.n_evaluated_quotes, 4);
    assert!(off.max_outside_ticks <= 1.0, "{off:?}");
    Ok(())
}

#[test]
fn four_event_strikes_retain_the_dip_between_the_peaks() -> Result<()> {
    let Fixture { mut input } =
        serde_json::from_str(include_str!("../../fixtures/ext_bimodal_event.json")).unwrap();
    let strikes = [87.0, 96.0, 105.0, 114.0];
    let quotes = &mut input.expiries[0].quotes;
    quotes.retain(|q| strikes.contains(&q.strike));
    for k in strikes {
        assert!(quotes.iter().any(|q| q.strike == k), "missing K={k}");
    }
    let surface = fit(&input)?;
    let expiry = surface.expiry(0).unwrap();
    let dist = expiry.distribution();
    assert_eq!(modes(expiry), 2);
    assert!(dist.density(86.0).min(dist.density(114.0)) > 1.2 * dist.density(100.0));
    Ok(())
}

#[test]
fn event_quotes_keep_both_peaks_even_on_a_sparse_grid() -> Result<()> {
    let Fixture { mut input } =
        serde_json::from_str(include_str!("../../fixtures/ext_bimodal_event.json")).unwrap();
    for sparse in [false, true] {
        if sparse {
            let quotes = &mut input.expiries[0].quotes;
            quotes.retain(|q| (q.strike - 72.0) % 6.0 == 0.0);
            let mut strikes = quotes.iter().map(|q| q.strike).collect::<Vec<_>>();
            strikes.sort_by(f64::total_cmp);
            strikes.dedup();
            assert_eq!(strikes.len(), 10);
        }
        let fit = unfold(&input)?;
        assert!(fit.audit.unwrap().passed);
        let expiry = fit.surface.expiry(0).unwrap();
        let dist = expiry.distribution();
        assert_eq!(modes(expiry), 2, "sparse={sparse}");
        let peak = dist.density(dist.mode()?.unwrap());
        for i in 0..=480 {
            assert!(peak >= dist.density(76. + 0.1 * f64::from(i)));
        }
        for k in [86.0, 114.0] {
            assert!(
                dist.density(k) > 2.0 * dist.density(100.0),
                "K={k}, sparse={sparse}"
            );
        }
        for slice in &input.expiries {
            let one = OptionChain::new(input.spec, input.tick, vec![slice.clone()]);
            let score = score_quotes(&fit.surface, &one, 1e-4)?;
            assert!(
                score.within_one_tick_pct >= 95.0,
                "sparse={sparse}: {score:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn swapping_adjacent_quotes_preserves_all_short_dated_prices() -> Result<()> {
    let Fixture { mut input } =
        serde_json::from_str(include_str!("../../fixtures/ext_5min_0dte.json")).unwrap();
    let original = fit(&input)?;
    input.expiries[0].quotes.swap(17, 18);
    let reordered = fit(&input)?;
    for (j, slice) in input.expiries.iter().enumerate() {
        let a = original.expiry(j).unwrap().pricer();
        let b = reordered.expiry(j).unwrap().pricer();
        for q in &slice.quotes {
            let before = a.european_price(q.kind, q.strike)?;
            let after = b.european_price(q.kind, q.strike)?;
            assert!(
                (before - after).abs() < 0.01 * q.tick.unwrap_or(input.tick),
                "{q:?}: {before} -> {after}"
            );
        }
    }
    Ok(())
}

#[test]
fn short_dated_wings_can_price_at_zero_without_losing_nearby_time_value() -> Result<()> {
    let Fixture { input } =
        serde_json::from_str(include_str!("../../fixtures/ext_5min_0dte.json")).unwrap();
    let surface = fit(&input)?;
    let expiry = surface.expiry(0).unwrap();
    let pricer = expiry.pricer();
    let normalized = pricer.normalized();
    for (kind, sign) in [(Put, -1.0), (Call, 1.0)] {
        let near = pricer.european_price(kind, expiry.forward() * (1.0 + sign * 0.005))?;
        assert!(near > input.tick);
        // Exercise the spline and both analytic tails. Subtracting intrinsic
        // from a deep ITM call can lose the last bit of a nearly worthless put.
        for i in 1..=500 {
            let x = 1.0 + sign * f64::from(i) / 1000.0;
            let price = pricer.european_price(kind, x * expiry.forward())?;
            let ratio = normalized.european_price(kind, x)?;
            assert!(price >= 0.0 && ratio >= 0.0, "{kind:?} at {x}");
        }
        let far = expiry.forward() * (1.0 + sign * 0.5);
        assert!(pricer.european_price(kind, far)? < input.tick);
    }
    Ok(())
}

#[test]
fn fine_ticks_on_a_large_spot_leave_both_wings_nonnegative() -> Result<()> {
    let quotes = vec![
        Quote::call(98_000.0, 1999.99, 2000.0),
        Quote::call(99_000.0, 1000.0, 1000.01),
        Quote::call(100_000.0, 104.40, 104.41),
        Quote::put(100_000.0, 104.40, 104.41),
        Quote::put(101_000.0, 1000.0, 1000.01),
        Quote::put(102_000.0, 1999.99, 2000.0),
    ];
    let expiry = ExpiryQuotes::new(1.0 / 365.0, quotes);
    let mut chain = OptionChain::new(ContractSpec::linear_spot(European), 0.01, vec![expiry]);
    chain.spot_ref = Some(100_000.0);
    let fit = unfold(&chain)?;
    let audit = fit.audit.unwrap();
    assert!(audit.passed && audit.distribution.min_density >= 0.0);
    let expiry = fit.surface.expiry(0).unwrap();
    let dist = expiry.distribution();
    let pricer = expiry.pricer();
    assert!((104.39..=104.42).contains(&pricer.price(Call, 100_000.0)?));
    for i in 50..=200 {
        let strike = 1000.0 * f64::from(i);
        assert!(pricer.price(Call, strike)? >= 0.0);
        assert!(pricer.price(Put, strike)? >= 0.0);
        assert!(dist.density(strike) >= 0.0);
        assert!((0.0..=1.0).contains(&dist.cdf(strike)));
        assert!((0.0..=1.0).contains(&dist.prob_above(strike)));
    }
    Ok(())
}

#[test]
fn a_wide_wing_interval_keeps_time_value_nonnegative_between_quotes_and_tail() -> Result<()> {
    // The analytic tail can be within price tolerance while a small
    // negative curvature on the approach to it pushes calls below zero.
    let forward = 100.1;
    let tick = 0.005;
    let near = forward / 100.0;
    let far = forward / 50.0;
    let atm = 104.40 * forward / 100_000.0;
    let quotes = vec![
        Quote::call(forward - far, far - tick, far),
        Quote::call(forward - near, near, near + tick),
        Quote::call(forward, atm, atm + tick),
        Quote::put(forward, atm, atm + tick),
        Quote::put(forward + near, near, near + tick),
        Quote::put(forward + far, far - tick, far),
    ];
    let expiry = ExpiryQuotes::new(0.25 / 365.0, quotes);
    let mut chain = OptionChain::new(ContractSpec::linear_spot(European), tick, vec![expiry]);
    chain.spot_ref = Some(100.0);
    let surface = fit(&chain)?;
    let pricer = surface.expiry(0).unwrap().pricer();
    let at_last_quote = pricer.price(Call, forward + far)?;
    let beyond = pricer.price(Call, forward + far + near)?;
    assert!(at_last_quote >= beyond && beyond >= 0.0);
    Ok(())
}

// Shift a lognormal to give it a lower bound while keeping the forward at 100.
fn shifted_quotes(floor: f64, width: f64, tick: f64) -> Vec<Quote> {
    let scale = 100.0 - floor;
    (20..=92)
        .map(|i| {
            let k = 2.5 * f64::from(i);
            let price = if k <= floor {
                0.0
            } else {
                let call = scale * reference_call((k - floor) / scale, width * width);
                call - (100.0 - k).max(0.0)
            };
            let kind = if k < 100.0 { Put } else { Call };
            if price <= 2.5 * tick {
                Quote::ask_only(kind, k, price + 2.0 * tick)
            } else {
                let quote = if kind == Put { Quote::put } else { Quote::call };
                quote(k, price - 2.0 * tick, price + 2.0 * tick)
            }
        })
        .collect()
}

fn assert_left_puts(expiry: Expiry<'_>, quotes: &[Quote], tick: f64) -> Result<()> {
    let puts = quotes.iter().filter(|q| q.kind == Put && q.strike < 100.0);
    assert!(puts.clone().any(|q| q.bid.is_none()));
    assert!(puts.clone().any(|q| q.bid.is_some()));
    for q in puts {
        let price = expiry.european_price(Put, q.strike)?;
        let ask = q.ask.unwrap();
        assert!(
            price <= ask + tick,
            "K={} price {price}, ask {ask}",
            q.strike
        );
    }
    Ok(())
}

#[test]
fn a_bounded_left_tail_respects_put_asks_across_the_first_live_bid() -> Result<()> {
    let tick = 0.05;
    let chain = book(shifted_quotes(75.0, 0.9, tick), tick);
    let surface = fit(&chain)?;
    let expiry = surface.expiry(0).unwrap();
    assert_eq!(modes(expiry), 1);
    assert_left_puts(expiry, &chain.expiries[0].quotes, tick)
}

#[test]
fn positive_skew_term_structure_keeps_far_right_shoulder_unimodal() -> Result<()> {
    // Both expiries share one lower bound and a constant volatility.
    // The far expiry has a longer right shoulder but still only one peak.
    let tick = 0.05;
    let expiries = [0.25_f64, 1.0]
        .into_iter()
        .map(|time| {
            let quotes = shifted_quotes(87.5, 1.1 * time.sqrt(), tick);
            let mut expiry = ExpiryQuotes::new(time, quotes);
            expiry.delivery = Some("A".into());
            expiry.public_forward = Some(100.0);
            expiry
        })
        .collect();
    let spec = ContractSpec::linear_futures(European, FuturesStyle);
    let chain = OptionChain::new(spec, tick, expiries);
    let surface = fit(&chain)?;
    let far = surface.expiry(1).unwrap();
    assert_eq!(modes(far), 1);
    assert_left_puts(far, &chain.expiries[1].quotes, tick)
}

#[test]
fn single_corrupt_left_ask_cannot_collapse_local_smoothing() -> Result<()> {
    let tick = 0.001;
    let clean = (52..=192)
        .step_by(4)
        .filter(|&k| k != 56)
        .map(|k| {
            let k = f64::from(k);
            let mid = 100.0 * reference_call(k / 100.0, 0.3 * 0.3) - (100.0 - k).max(0.0);
            let quote = if k < 100.0 { Quote::put } else { Quote::call };
            quote(k, mid - 3.0 * tick, mid + 3.0 * tick)
        })
        .collect::<Vec<_>>();
    let fit_with = |bad: &[Quote]| -> Result<Surface> {
        let mut quotes = clean.clone();
        quotes.extend_from_slice(bad);
        let cfg = FitConfig {
            quote_selection: QuoteSelection::All,
            ..FitConfig::default()
        };
        let result = unfold_with(&book(quotes, tick), &cfg)?;
        assert!(result.audit.unwrap().passed);
        let expiry = result.surface.expiry(0).unwrap();
        assert_eq!(modes(expiry), 1);
        for q in &clean[..2] {
            let price = expiry.european_price(Put, q.strike)?;
            assert!(
                (q.bid.unwrap()..=q.ask.unwrap()).contains(&price),
                "{q:?}: {price}"
            );
        }
        Ok(result.surface)
    };
    fit_with(&[])?;
    // A call imposes the same bad price constraint by parity, without a put
    // ask to suggest that the left wing has narrowed.
    let control = fit_with(&[Quote::ask_only(Call, 56.0, 44.0 + tick)])?;
    let bad = Quote::ask_only(Put, 56.0, tick);
    let single = fit_with(std::slice::from_ref(&bad))?;
    let p = |s: &Surface| s.expiry(0).unwrap().european_price(Put, 56.0);
    let shift = (p(&control)? - p(&single)?).abs();
    assert!(shift < 1e-8, "K=56 shift={shift}");

    // Duplicate contracts are invalid. Distinct listed strikes can still
    // round to the same normalized strike and must count only once.
    let f = single.expiry(0).unwrap().forward();
    let twin = f64::from_bits(56.0_f64.to_bits() + 1);
    assert_eq!(56.0 / f, twin / f);
    fit_with(&[bad, Quote::ask_only(Put, twin, tick)])?;
    Ok(())
}

#[test]
fn bounded_left_tail_is_invariant_to_quote_order_and_respects_density_smooth_zero() -> Result<()> {
    let tick = 0.05;
    let mut chain = book(shifted_quotes(75.0, 0.9, tick), tick);
    let prices = |chain: &OptionChain, cfg: &FitConfig| -> Result<Vec<f64>> {
        let result = unfold_with(chain, cfg)?;
        assert!(result.audit.unwrap().passed);
        let expiry = result.surface.expiry(0).unwrap();
        (50..=230)
            .map(|k| expiry.european_price(if k < 100 { Put } else { Call }, f64::from(k)))
            .collect()
    };
    let mut cfg = FitConfig::default();
    let original = prices(&chain, &cfg)?;
    chain.expiries[0].quotes.reverse();
    assert_eq!(original, prices(&chain, &cfg)?);

    // Hold the tail law fixed and express every put as a parity-equivalent call.
    // Only the put book provides left-wing evidence for local smoothing.
    cfg.quote_selection = QuoteSelection::All;
    cfg.spline.left_tail_alpha = Some(10.0);
    cfg.spline.density_smooth = 0.0;
    let off = prices(&chain, &cfg)?;
    for q in &mut chain.expiries[0].quotes {
        if q.kind == Put {
            let intrinsic = 100.0 - q.strike;
            q.kind = Call;
            q.bid = q.bid.map(|p| p + intrinsic);
            q.ask = q.ask.map(|p| p + intrinsic);
        }
    }
    let control = prices(&chain, &cfg)?;
    for (k, (a, b)) in (50..=230).zip(off.iter().zip(control)) {
        assert!((a - b).abs() < 1e-8, "K={k}: {a} vs {b}");
    }
    Ok(())
}
