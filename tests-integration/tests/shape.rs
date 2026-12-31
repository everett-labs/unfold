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

use std::slice;

use approx::assert_abs_diff_eq;
use tests_integration::assert_audit_passed;
use tests_integration::load_fixture;
use tests_integration::reference_call;
use unfold_core::ContractSpec;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::Expiry;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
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

    // A one-sided quote, a parity-equivalent put or a near-duplicate
    // strike cannot supply an independent fifth call.
    let first = &falling[0];
    let bid = first.bid.unwrap();
    let ask = first.ask.unwrap();
    let mut repeated = falling[1].clone();
    repeated.strike -= 1e-12;
    for fifth in [
        Quote::ask_only(Call, 160.0, ask),
        Quote::bid_only(Call, 160.0, bid),
        Quote::put(160.0, bid + 60.0, ask + 60.0),
        repeated,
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
fn two_independent_bids_beyond_the_last_call_spread_bound_decay() -> Result<()> {
    // Both bids halve the last ask every 30 strike units. Keep the
    // outermost strike fixed while removing the corroborating bid.
    let ratio = |extra: Option<Quote>| -> Result<f64> {
        let mut quotes = vec![
            Quote::call(100., 7.99, 8.01),
            Quote::call(110., 4.39, 4.41),
            Quote::call(120., 2.99, 3.01),
            Quote::call(150., 1.99, 2.),
            Quote::bid_only(Call, 210., 0.5),
        ];
        quotes.extend(extra);
        tail_price_ratio(&fit(&book(quotes, 0.01))?)
    };
    let single = ratio(None)?;
    let repeated = ratio(Some(Quote::bid_only(Call, 210. - 1e-12, 0.5)))?;
    let supported = ratio(Some(Quote::bid_only(Call, 180., 1.)))?;
    assert_abs_diff_eq!(single, repeated, epsilon = 1e-8);
    assert!(single < supported, "{single} vs {supported}");
    assert_abs_diff_eq!(supported, 0.5_f64.powf(50. / 30.), epsilon = 1e-8);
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
fn a_remote_call_ask_does_not_distort_short_american_spot_prices() -> Result<()> {
    // The last interval spans many exponential decay lengths. A tiny
    // endpoint premium can otherwise force a large interior control.
    let expiry = |t: f64| {
        let mut quotes = Vec::new();
        for k in 90..=110 {
            let k = f64::from(k);
            let call = 100. * reference_call(k / 100., 0.25 * t);
            let put = call + k - 100.;
            if call > 0.015 {
                quotes.push(Quote::call(k, call - 0.005, call + 0.005));
            }
            if put > 0.015 {
                quotes.push(Quote::put(k, put - 0.005, put + 0.005));
            }
        }
        ExpiryQuotes::new(t, quotes)
    };
    let mut near = expiry(0.0004);
    near.quotes.push(Quote::ask_only(Call, 2000., 0.01));
    let mut chain = OptionChain::new(
        ContractSpec::linear_spot(American),
        0.01,
        vec![near, expiry(0.25)],
    );
    chain.spot_ref = Some(100.);
    let fit = unfold(&chain)?;
    assert_audit_passed(&fit);
    let outside = fit.diagnostics.quote_fit.max_outside_ticks;
    assert!(outside < 1., "{outside} ticks outside the spread");
    Ok(())
}

#[test]
fn a_narrow_unquoted_front_expiry_can_share_an_american_futures_tree() -> Result<()> {
    // The unpaired ITM ask supplies no continuation price. Only the
    // later expiry anchors prices in this delivery.
    let mut near = ExpiryQuotes::new(0.0001, vec![Quote::ask_only(Put, 125., 25.01)]);
    let mut later = ExpiryQuotes::new(0.01, vec![Quote::call(100., 0.099, 0.101)]);
    for expiry in [&mut near, &mut later] {
        expiry.delivery = Some("A".into());
        expiry.public_forward = Some(100.);
    }
    let chain = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        0.001,
        vec![near, later],
    );
    let fit = unfold(&chain)?;
    assert_audit_passed(&fit);
    let front = fit.surface.expiry(0).unwrap().european_price(Call, 100.)?;
    let back = fit.surface.expiry(1).unwrap().european_price(Call, 100.)?;
    assert!(0. <= front && front <= back, "{front} vs {back}");
    assert_abs_diff_eq!(back, 0.1, epsilon = 0.001);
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
    // for a lognormal with the same ATM premium. Preserve most of the excess,
    // and keep stronger genuine butterflies growing monotonically rather than
    // collapsing back toward the lognormal probe.
    let mut prev_butterfly = 0.0;
    for (p98, c102, min_bfly) in [(2.96, 3.16, 0.20), (3.045, 3.245, 0.35), (3.17, 3.37, 0.55)] {
        let surface = standalone(vec![
            Quote::put(98.0, p98 - tick, p98 + tick),
            atm.clone(),
            tight(102.0, c102),
        ])?;
        let expiry = surface.expiry(0).unwrap();
        let call = |k| expiry.european_price(Call, k);
        let butterfly = call(98.0)? - 2.0 * call(100.0)? + call(102.0)?;
        assert!(
            butterfly > min_bfly && butterfly > prev_butterfly,
            "p98={p98}, c102={c102}: butterfly={butterfly} vs min={min_bfly}, prev={prev_butterfly}"
        );
        prev_butterfly = butterfly;
    }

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

#[test]
fn standalone_normal_spread_book_fits_a_consistent_atm_quote_edit() -> Result<()> {
    // Five call-put pairs with normal 0.10-wide spreads (noise / signal ≈ 1.04).
    // Raising the ATM call while removing the conflicting put ask must be fitted
    // inside the edited spread rather than frozen by sparse smoothing.
    let mut quotes = vec![
        Quote::call(90.0, 10.55, 10.65),
        Quote::put(90.0, 0.65, 0.75),
        Quote::call(95.0, 6.77, 6.87),
        Quote::put(95.0, 1.82, 1.92),
        Quote::call(100.0, 3.90, 4.00),
        Quote::put(100.0, 3.90, 4.00),
        Quote::call(105.0, 1.99, 2.09),
        Quote::put(105.0, 6.94, 7.04),
        Quote::call(110.0, 0.89, 0.99),
        Quote::put(110.0, 10.79, 10.89),
    ];
    let spec = ContractSpec::linear_spot(European);
    let base = fit(&OptionChain::new(
        spec,
        0.01,
        vec![ExpiryQuotes::new(90.0 / 365.0, quotes.clone())],
    ))?;
    quotes[4] = Quote::call(100.0, 4.30, 4.40);
    quotes[5].ask = None;
    let edited = fit(&OptionChain::new(
        spec,
        0.01,
        vec![ExpiryQuotes::new(90.0 / 365.0, quotes.clone())],
    ))?;
    let e0 = base.expiry(0).unwrap();
    let e1 = edited.expiry(0).unwrap();
    let fitted = e1.european_price(Call, 100.0)?;
    assert!((4.30..=4.40).contains(&fitted), "fitted={fitted}");
    assert!(e1.european_price(Call, 102.5)? > e0.european_price(Call, 102.5)?);
    assert!(e1.iv(102.5)?.unwrap() > e0.iv(102.5)?.unwrap());

    // Replacing the absent put ask with a zero-information wide ask must stay
    // inside the edited spread rather than discontinuously diluting the
    // strike's price discrepancy.
    let fit_with_put_ask = |ask: f64| -> Result<f64> {
        let mut wide = quotes.clone();
        wide[5].ask = Some(ask);
        let surface = fit(&OptionChain::new(
            spec,
            0.01,
            vec![ExpiryQuotes::new(90.0 / 365.0, wide)],
        ))?;
        surface.expiry(0).unwrap().european_price(Call, 100.0)
    };
    let wide_fitted = fit_with_put_ask(100.0)?;
    let very_wide_fitted = fit_with_put_ask(1000.0)?;
    assert!(
        (4.30..=4.40).contains(&wide_fitted) && (4.30..=4.40).contains(&very_wide_fitted),
        "wide_fitted={wide_fitted}, very_wide_fitted={very_wide_fitted}"
    );
    assert!(
        (very_wide_fitted - wide_fitted).abs() < 0.001,
        "wide opposite leg should vary smoothly with ask: {wide_fitted} -> {very_wide_fitted}"
    );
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
    let mut input = load_fixture("ext_bimodal_event");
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
    let mut input = load_fixture("ext_bimodal_event");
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
    let mut input = load_fixture("ext_5min_0dte");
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
    let input = load_fixture("ext_5min_0dte");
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
    let single = fit_with(slice::from_ref(&bad))?;
    let p = |s: &Surface| s.expiry(0).unwrap().european_price(Put, 56.0);
    let shift = (p(&control)? - p(&single)?).abs();
    assert!(shift < 1e-8, "K=56 shift={shift}");

    // Duplicate contracts are invalid. Distinct listed strikes can still
    // round to the same normalized strike and must count only once.
    let f = single.expiry(0).unwrap().forward();
    let bits = 56.0_f64.to_bits();
    let (k1, k2) = (0..4)
        .map(|i| (f64::from_bits(bits + i), f64::from_bits(bits + i + 1)))
        .find(|&(a, b)| a / f == b / f)
        .expect("adjacent strikes near 56 share a normalized strike");
    assert_ne!(k1, k2);
    assert_eq!(k1 / f, k2 / f);
    fit_with(&[
        Quote::ask_only(Put, k1, tick),
        Quote::ask_only(Put, k2, tick),
    ])?;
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

// Count substantial peaks over an expiry's own distribution support so narrow
// short-dated distributions are never under-sampled.
fn adaptive_modes(dist: &unfold_core::Distribution<'_>, width: f64) -> usize {
    const GRID: usize = 4096;

    let q_lo = dist.quantile(1e-4).filter(|&v| v > 0.0 && v.is_finite());
    let q_hi = dist
        .quantile(1.0 - 1e-4)
        .filter(|&v| v > 0.0 && v.is_finite());
    let u_lo = q_lo
        .map(f64::ln)
        .unwrap_or(-6.0 * width)
        .min(-6.0 * width)
        .max(-12.0);
    let u_hi = q_hi
        .map(f64::ln)
        .unwrap_or(6.0 * width)
        .max(6.0 * width)
        .min(12.0);
    let ys: Vec<f64> = (0..GRID)
        .map(|i| {
            let u = u_lo + (u_hi - u_lo) * (i as f64 / (GRID - 1) as f64);
            dist.density(u.exp())
        })
        .collect();
    let peak = ys.iter().copied().fold(0.0_f64, f64::max);
    if peak <= 0.0 {
        return 0;
    }
    ys.windows(3)
        .filter(|w| w[0] < w[1] && w[1] >= w[2] && w[1] > 0.05 * peak)
        .count()
}

fn synthetic_inverse_expiry(
    maturity: f64,
    forward: f64,
    sigma: f64,
    tick: f64,
    strikes: &[f64],
    jitter_ticks: f64,
    half_spread_ticks: f64,
) -> ExpiryQuotes {
    let variance = sigma * sigma * maturity;
    let base_calls: Vec<f64> = strikes
        .iter()
        .map(|&k| reference_call(k / forward, variance))
        .collect();
    let mut calls = base_calls.clone();
    if jitter_ticks > 0.0 {
        let d2 = |idx: usize| -> f64 {
            if idx == 0 || idx + 1 >= base_calls.len() {
                0.0
            } else {
                (base_calls[idx - 1] - 2.0 * base_calls[idx] + base_calls[idx + 1]).max(0.0)
            }
        };
        for i in 1..strikes.len().saturating_sub(1) {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let local_min = d2(i - 1).min(d2(i)).min(d2(i + 1));
            let safe = (0.20 * local_min / tick).max(0.0);
            calls[i] = (base_calls[i] + sign * jitter_ticks.min(safe) * tick).max(0.0);
        }
    }
    assert!(
        calls
            .windows(3)
            .all(|w| w[0] >= w[1] && w[0] - 2.0 * w[1] + w[2] >= -1e-15),
        "synthetic calls must remain non-increasing and convex"
    );
    let central: Vec<f64> = strikes
        .iter()
        .zip(&calls)
        .filter(|&(&k, _)| (0.94 * forward..=1.06 * forward).contains(&k))
        .map(|(_, &c)| c)
        .collect();
    assert!(
        central
            .windows(3)
            .all(|w| w[0] > w[1] && w[0] - 2.0 * w[1] + w[2] > 0.0),
        "central synthetic calls must remain strictly decreasing and convex"
    );
    let half = half_spread_ticks * tick;
    let mut quotes = Vec::with_capacity(2 * strikes.len());
    for (&k, &call) in strikes.iter().zip(&calls) {
        let put = (call - (1.0 - k / forward)).max(0.0);
        for (kind, mid) in [(Call, call), (Put, put)] {
            quotes.push(Quote {
                strike: k,
                kind,
                bid: (mid > half + 1e-9).then_some(mid - half),
                ask: Some((mid + half).max(tick)),
                tick: None,
                label: None,
            });
        }
    }
    let mut expiry = ExpiryQuotes::new(maturity, quotes);
    expiry.public_forward = Some(forward);
    expiry
}

#[test]
fn standalone_short_dated_inverse_chain_stays_unimodal_across_sparse_strikes() -> Result<()> {
    let forward = 50_000.0;
    let tick = 0.0001;
    let sigma = 0.60;
    let t0 = 0.5 / 365.0;
    let strikes: Vec<f64> = (44_000..=56_000).step_by(500).map(f64::from).collect();
    let nearest = [50_000.0, 49_500.0, 50_500.0, 49_000.0, 51_000.0, 48_500.0];

    for (case_tick, jitter, half_spread, ks) in [
        (tick, 0.0, 0.5, &[1usize, 2, 3, 4, 5, 6][..]),
        (1e-5, 0.0, 0.5, &[3usize][..]),
        (tick, 0.5, 1.5, &[1usize, 2, 3, 4, 5, 6][..]),
    ] {
        let full =
            synthetic_inverse_expiry(t0, forward, sigma, case_tick, &strikes, jitter, half_spread);
        for &k in ks {
            let mut expiry = full.clone();
            expiry.quotes.retain(|q| nearest[..k].contains(&q.strike));
            let chain = OptionChain::new(ContractSpec::inverse_spot(), case_tick, vec![expiry]);
            let result = unfold(&chain)?;
            assert!(result.audit.unwrap().passed);
            assert_eq!(
                result.diagnostics.quote_fit.within_one_tick_pct, 100.0,
                "tick={case_tick}, jitter={jitter}, k={k}"
            );
            let e = result.surface.expiry(0).unwrap();
            let width = e.atm_total_variance().map(f64::sqrt).unwrap();
            assert_eq!(
                adaptive_modes(&e.distribution().normalized(), width),
                1,
                "tick={case_tick}, jitter={jitter}, half_spread={half_spread}, k={k}"
            );
        }
    }

    // Sub-tick alternating jitter with ask-only outer wings on k = 4 must also stay unimodal.
    let mut aow = synthetic_inverse_expiry(t0, forward, sigma, tick, &strikes, 0.5, 0.5);
    for q in &mut aow.quotes {
        if !nearest[..4].contains(&q.strike) {
            q.bid = None;
        }
    }
    let chain = OptionChain::new(ContractSpec::inverse_spot(), tick, vec![aow]);
    let result = unfold(&chain)?;
    assert!(result.audit.unwrap().passed);
    assert_eq!(result.diagnostics.quote_fit.within_one_tick_pct, 100.0);
    let e = result.surface.expiry(0).unwrap();
    let width = e.atm_total_variance().map(f64::sqrt).unwrap();
    assert_eq!(
        adaptive_modes(&e.distribution().normalized(), width),
        1,
        "standalone sub-tick jitter k=4 with ask-only wings"
    );
    Ok(())
}

#[test]
fn stale_and_wide_outliers_do_not_split_a_sparse_standalone_density() -> Result<()> {
    let forward = 50_000.0;
    let sigma = 0.60;
    let t0 = 0.5 / 365.0;
    let var = sigma * sigma * t0;
    let base_strikes = [49_500.0, 50_000.0, 50_500.0];
    let c51 = reference_call(51_000.0 / forward, var);
    let p49 = reference_call(49_000.0 / forward, var) - (1.0 - 49_000.0 / forward);

    // Tick-quantized short-dated standalone book (tick = 0.0001): stale wing
    // calls/puts and a single corrupt parity leg must keep a single mode.
    let coarse_tick = 0.0001;
    let coarse_base =
        synthetic_inverse_expiry(t0, forward, sigma, coarse_tick, &base_strikes, 0.0, 0.5);
    let coarse_clean = OptionChain::new(
        ContractSpec::inverse_spot(),
        coarse_tick,
        vec![coarse_base.clone()],
    );
    for (label, extra, check_rejected_clean) in [
        (
            "coarse stale call +15t",
            Quote::call(51_000.0, c51 + 14.5 * coarse_tick, c51 + 15.5 * coarse_tick),
            false,
        ),
        (
            "coarse stale call +50t",
            Quote::call(51_000.0, c51 + 49.5 * coarse_tick, c51 + 50.5 * coarse_tick),
            false,
        ),
        (
            "coarse rejected call +500t",
            Quote::call(
                51_000.0,
                c51 + 499.5 * coarse_tick,
                c51 + 500.5 * coarse_tick,
            ),
            true,
        ),
        (
            "coarse stale put +50t",
            Quote::put(49_000.0, p49 + 49.5 * coarse_tick, p49 + 50.5 * coarse_tick),
            false,
        ),
        (
            "coarse rejected put +500t",
            Quote::put(
                49_000.0,
                p49 + 499.5 * coarse_tick,
                p49 + 500.5 * coarse_tick,
            ),
            true,
        ),
    ] {
        let mut expiry = coarse_base.clone();
        expiry.quotes.push(extra.clone());
        let chain = OptionChain::new(ContractSpec::inverse_spot(), coarse_tick, vec![expiry]);
        let result = unfold(&chain)?;
        assert!(result.audit.unwrap().passed, "{label}");
        let e = result.surface.expiry(0).unwrap();
        let width = e.atm_total_variance().map(f64::sqrt).unwrap();
        assert_eq!(
            adaptive_modes(&e.distribution().normalized(), width),
            1,
            "{label}"
        );
        if check_rejected_clean {
            let fitted = e.european_price(extra.kind, extra.strike)?;
            assert!(
                fitted < extra.bid.unwrap(),
                "{label}: fitted={fitted} >= bid={:?}",
                extra.bid
            );
            let clean_score = score_quotes(&result.surface, &coarse_clean, 0.0)?;
            assert_eq!(clean_score.within_one_tick_pct, 100.0, "{label}");
        }
    }
    // Single corrupt ITM parity put (+15t at 50,500) must leave the density unimodal.
    let mut corrupt_parity = coarse_base.clone();
    let put_505 = corrupt_parity
        .quotes
        .iter_mut()
        .find(|q| q.strike == 50_500.0 && q.kind == Put)
        .unwrap();
    *put_505.bid.as_mut().unwrap() += 15.0 * coarse_tick;
    *put_505.ask.as_mut().unwrap() += 15.0 * coarse_tick;
    let res = unfold(&OptionChain::new(
        ContractSpec::inverse_spot(),
        coarse_tick,
        vec![corrupt_parity],
    ))?;
    assert!(res.audit.unwrap().passed);
    let e = res.surface.expiry(0).unwrap();
    assert_eq!(
        adaptive_modes(
            &e.distribution().normalized(),
            e.atm_total_variance().map(f64::sqrt).unwrap()
        ),
        1,
        "coarse corrupt parity put +15t"
    );

    // Fine-tick standalone book (tick = 1e-5): a genuinely rejected stale call
    // (+2000t) and a wide unretained stale call (noise / signal > 4) must both
    // stay unimodal and preserve 100% of clean strikes within one tick.
    let fine_tick = 1e-5;
    let fine_base =
        synthetic_inverse_expiry(t0, forward, sigma, fine_tick, &base_strikes, 0.0, 0.5);
    let fine_clean = OptionChain::new(
        ContractSpec::inverse_spot(),
        fine_tick,
        vec![fine_base.clone()],
    );
    for (label, outlier, expect_below_bid) in [
        (
            "fine rejected call +2000t",
            Quote::call(51_000.0, c51 + 1999.5 * fine_tick, c51 + 2000.5 * fine_tick),
            true,
        ),
        (
            "fine wide unretained call",
            Quote::call(51_000.0, c51 + 0.0005, c51 + 0.0015),
            false,
        ),
    ] {
        let mut expiry = fine_base.clone();
        expiry.quotes.push(outlier.clone());
        let chain = OptionChain::new(ContractSpec::inverse_spot(), fine_tick, vec![expiry]);
        let result = unfold(&chain)?;
        assert!(result.audit.unwrap().passed, "{label}");
        let e = result.surface.expiry(0).unwrap();
        let width = e.atm_total_variance().map(f64::sqrt).unwrap();
        assert_eq!(
            adaptive_modes(&e.distribution().normalized(), width),
            1,
            "{label}"
        );
        if expect_below_bid {
            assert!(
                e.european_price(Call, 51_000.0)? < outlier.bid.unwrap(),
                "{label}: outlier was not rejected"
            );
        }
        let clean_score = score_quotes(&result.surface, &fine_clean, 0.0)?;
        assert_eq!(
            clean_score.within_one_tick_pct, 100.0,
            "{label}: {clean_score:?}"
        );
    }
    Ok(())
}

#[test]
fn unquoted_wings_decay_without_sawtooth_oscillation_when_smoothing_is_off() -> Result<()> {
    let forward = 50_000.0;
    let tick = 0.0001;
    let sigma = 0.60;
    let t0 = 0.5 / 365.0;
    let strikes = [49_500.0, 50_000.0, 50_500.0];
    let expiry = synthetic_inverse_expiry(t0, forward, sigma, tick, &strikes, 0.0, 0.5);
    let chain = OptionChain::new(ContractSpec::inverse_spot(), tick, vec![expiry]);
    let mut cfg = FitConfig::default();
    cfg.spline.density_smooth = 0.0;
    let result = unfold_with(&chain, &cfg)?;
    assert!(result.audit.unwrap().passed);
    assert_eq!(result.diagnostics.quote_fit.within_one_tick_pct, 100.0);

    let e = result.surface.expiry(0).unwrap();
    let width = e.atm_total_variance().map(f64::sqrt).unwrap();
    let dist = e.distribution().normalized();
    let peak = dist.density(1.0);
    // Outside the quoted span [0.99, 1.01], the wing prior must not admit
    // alternating knot-to-knot sawtooth rebounds.
    for (start, end) in [
        (50_500.0 / forward, (6.0 * width).exp()),
        (49_500.0 / forward, (-6.0 * width).exp()),
    ] {
        let mut low = dist.density(start);
        for i in 1..=1000 {
            let u = start.ln() + (end.ln() - start.ln()) * (f64::from(i) / 1000.0);
            let d = dist.density(u.exp());
            assert!(
                d <= low + 0.002 * peak,
                "wing sawtooth rebound at x={:.6}: {low} -> {d} (peak={peak})",
                u.exp()
            );
            low = low.min(d);
        }
    }
    Ok(())
}

// Guard the coupled short-dated inverse front expiry with ask-only wings and
// intermediate-horizon interpolation against losing sparse calendar smoothing.
#[test]
fn coupled_short_dated_inverse_front_with_ask_only_wings_stays_unimodal_including_interpolation()
-> Result<()> {
    let (forward, tick, sigma) = (50_000.0, 0.0001, 0.60);
    let (t0, t1, t2) = (0.5 / 365.0, 1.5 / 365.0, 7.0 / 365.0);
    let grid = |lo: i32, hi: i32| -> Vec<f64> { (lo..=hi).step_by(500).map(f64::from).collect() };
    let front_full =
        synthetic_inverse_expiry(t0, forward, sigma, tick, &grid(44_000, 56_000), 0.5, 1.5);
    let e1 = synthetic_inverse_expiry(t1, forward, sigma, tick, &grid(40_000, 60_000), 0.0, 1.0);
    let e2 = synthetic_inverse_expiry(t2, forward, sigma, tick, &grid(30_000, 75_000), 0.0, 1.0);
    let nearest = [50_000.0, 49_500.0, 50_500.0, 49_000.0, 51_000.0, 48_500.0];

    for k in [0usize, 1, 2, 3, 4, 6] {
        let mut front = front_full.clone();
        for q in &mut front.quotes {
            if !nearest[..k].contains(&q.strike) {
                q.bid = None;
            }
        }
        let chain = OptionChain::new(
            ContractSpec::inverse_spot(),
            tick,
            vec![front, e1.clone(), e2.clone()],
        );
        let result = unfold(&chain)?;
        assert!(result.audit.unwrap().passed, "k={k}");
        assert!(
            result.diagnostics.quote_fit.within_one_tick_pct >= 99.0,
            "k={k}: {:?}",
            result.diagnostics.quote_fit
        );
        let (f0, f1) = (
            result.surface.expiry(0).unwrap(),
            result.surface.expiry(1).unwrap(),
        );
        let (w0, w1) = (
            f0.atm_total_variance().map(f64::sqrt).unwrap(),
            f1.atm_total_variance().map(f64::sqrt).unwrap(),
        );
        assert_eq!(
            adaptive_modes(&f0.distribution().normalized(), w0),
            1,
            "front k={k}"
        );
        let interp = result.surface.interpolate_expiry(0.5 * (t0 + t1))?;
        assert_eq!(
            adaptive_modes(
                &interp.distribution().normalized(),
                (0.5 * (w0 * w0 + w1 * w1)).sqrt(),
            ),
            1,
            "mid k={k}"
        );
    }
    Ok(())
}

// Independent CRR binomial pricer for American spot options.
fn crr_american_spot_price(
    kind: unfold_core::OptionKind,
    spot: f64,
    strike: f64,
    maturity: f64,
    rate: f64,
    sigma: f64,
) -> f64 {
    let steps = 250usize;
    let dt = maturity / steps as f64;
    let up = (sigma * dt.sqrt()).exp();
    let down = up.recip();
    let disc = (-rate * dt).exp();
    let p = ((rate * dt).exp() - down) / (up - down);
    let sign = if kind == Call { 1.0 } else { -1.0 };
    let mut values = vec![0.0; steps + 1];
    let mut node = spot * down.powi(steps as i32);
    for v in &mut values {
        *v = (sign * (node - strike)).max(0.0);
        node *= up * up;
    }
    for i in (0..steps).rev() {
        let mut s = spot * down.powi(i as i32);
        for j in 0..=i {
            let hold = disc * ((1.0 - p) * values[j] + p * values[j + 1]);
            values[j] = hold.max(sign * (s - strike));
            s *= up * up;
        }
    }
    values[0]
}

// Independent CRR binomial pricer for upfront American futures options.
fn crr_american_futures_price(
    kind: unfold_core::OptionKind,
    forward: f64,
    strike: f64,
    maturity: f64,
    rate: f64,
    sigma: f64,
) -> f64 {
    let steps = 250usize;
    let dt = maturity / steps as f64;
    let up = (sigma * dt.sqrt()).exp();
    let down = up.recip();
    let disc = (-rate * dt).exp();
    let p = 1.0 / (1.0 + up);
    let sign = if kind == Call { 1.0 } else { -1.0 };
    let mut values = vec![0.0; steps + 1];
    let mut node = forward * down.powi(steps as i32);
    for v in &mut values {
        *v = (sign * (node - strike)).max(0.0);
        node *= up * up;
    }
    for i in (0..steps).rev() {
        let mut f = forward * down.powi(i as i32);
        for j in 0..=i {
            let hold = disc * ((1.0 - p) * values[j] + p * values[j + 1]);
            values[j] = hold.max(sign * (f - strike));
            f *= up * up;
        }
    }
    values[0]
}

// Arbitrage-free American price under a 50/50 martingale binary jump immediately
// after valuation followed by CRR diffusion on each branch.
fn bimodal_american_spot_price(
    kind: unfold_core::OptionKind,
    spot: f64,
    strike: f64,
    maturity: f64,
    rate: f64,
    jump: f64,
    branch_vol: f64,
) -> f64 {
    let sign = if kind == Call { 1.0 } else { -1.0 };
    let up = crr_american_spot_price(
        kind,
        spot * (1.0 + jump),
        strike,
        maturity,
        rate,
        branch_vol,
    );
    let dn = crr_american_spot_price(
        kind,
        spot * (1.0 - jump),
        strike,
        maturity,
        rate,
        branch_vol,
    );
    (0.5 * (up + dn)).max(sign * (spot - strike))
}

fn crr_american_expiry(
    maturity: f64,
    strikes: &[f64],
    half_spread: f64,
    bump: f64,
    price: impl Fn(unfold_core::OptionKind, f64) -> f64,
) -> ExpiryQuotes {
    let tick = 0.01;
    let mut quotes = Vec::with_capacity(2 * strikes.len());
    for (idx, &k) in strikes.iter().enumerate() {
        let shift = if idx % 2 == 0 { bump } else { -bump };
        for kind in [Call, Put] {
            let mid = (price(kind, k) + shift).max(0.0);
            if mid > half_spread + tick {
                let make = if kind == Call {
                    Quote::call
                } else {
                    Quote::put
                };
                quotes.push(make(k, mid - half_spread, mid + half_spread));
            } else {
                quotes.push(Quote::ask_only(kind, k, (mid + half_spread).max(tick)));
            }
        }
    }
    ExpiryQuotes::new(maturity, quotes)
}

#[test]
fn sparse_american_expiries_stay_unimodal_and_respect_density_smooth_zero() -> Result<()> {
    let (rate, sigma, tick) = (0.04, 0.25, 0.01);
    let dense: Vec<f64> = (70..=135).step_by(5).map(f64::from).collect();
    // Sparse expiry with wide unquoted gaps (e.g. 75->95 and 105->130) plus small
    // convexity-preserving quote jitter that splits the density without smoothing.
    let sparse_strikes = [75.0, 95.0, 100.0, 105.0, 130.0];
    let crr_slice = |t: f64, strikes: &[f64], half: f64, bump: f64| {
        crr_american_expiry(t, strikes, half, bump, |kind, k| {
            crr_american_spot_price(kind, 100.0, k, t, rate, sigma)
        })
    };

    // 1. Coupled multi-expiry American spot chain with a sparse middle expiry.
    let coupled = {
        let mut chain = OptionChain::new(
            ContractSpec::linear_spot(American),
            tick,
            vec![
                crr_slice(0.20, &dense, 0.02, 0.0),
                crr_slice(0.40, &sparse_strikes, 0.02, 0.01),
                crr_slice(0.60, &dense, 0.02, 0.0),
            ],
        );
        chain.spot_ref = Some(100.0);
        chain
    };
    let smoothed = unfold(&coupled)?;
    assert_audit_passed(&smoothed);
    let mid_smoothed = smoothed.surface.expiry(1).unwrap();
    let w_mid = mid_smoothed.atm_total_variance().map(f64::sqrt).unwrap();
    assert_eq!(
        adaptive_modes(&mid_smoothed.distribution().normalized(), w_mid),
        1,
        "coupled sparse American spot expiry should stay unimodal"
    );
    // Density across the wide unquoted right gap [105, 130] must not collapse to 0.
    let mid_dist = mid_smoothed.distribution();
    let mid_peak = mid_dist.density(mid_dist.mode()?.unwrap());
    assert!(
        mid_dist.density(117.5) > 0.15 * mid_peak,
        "coupled sparse gap collapsed: d(117.5)={} vs peak={mid_peak}",
        mid_dist.density(117.5)
    );

    // Positive/negative control: disabling density_smooth turns off sparse smoothing
    // on American chains as well, fitting the jittered sparse quotes tightly and
    // letting the unsmoothed density fracture into multiple modes.
    let mut off_cfg = FitConfig::default();
    off_cfg.spline.density_smooth = 0.0;
    let unsmoothed = unfold_with(&coupled, &off_cfg)?;
    assert_audit_passed(&unsmoothed);
    let mid_unsmoothed = unsmoothed.surface.expiry(1).unwrap();
    let unsmoothed_modes = adaptive_modes(
        &mid_unsmoothed.distribution().normalized(),
        mid_unsmoothed.atm_total_variance().map(f64::sqrt).unwrap(),
    );
    assert!(
        unsmoothed_modes > 1,
        "expected density_smooth=0.0 control to lose unimodality, got {unsmoothed_modes}"
    );
    let sparse_only = OptionChain::new(coupled.spec, tick, vec![coupled.expiries[1].clone()]);
    let off_score = score_quotes(&unsmoothed.surface, &sparse_only, 0.0)?;
    assert!(off_score.max_outside_ticks <= 1.0, "{off_score:?}");

    // 2. Standalone single-expiry American spot chain with wide gaps and small
    // convexity-preserving quote noise stays unimodal under default smoothing,
    // while disabling density_smooth fractures it into multiple peaks.
    let mut standalone_spot = OptionChain::new(
        ContractSpec::linear_spot(American),
        tick,
        vec![crr_slice(0.40, &sparse_strikes, 0.01, 0.02)],
    );
    standalone_spot.spot_ref = Some(100.0);
    let standalone_fit = unfold(&standalone_spot)?;
    assert_audit_passed(&standalone_fit);
    let standalone_expiry = standalone_fit.surface.expiry(0).unwrap();
    let w_standalone = standalone_expiry
        .atm_total_variance()
        .map(f64::sqrt)
        .unwrap();
    assert_eq!(
        adaptive_modes(&standalone_expiry.distribution().normalized(), w_standalone),
        1,
        "standalone sparse American spot expiry should stay unimodal"
    );
    let s_dist = standalone_expiry.distribution();
    let s_peak = s_dist.density(s_dist.mode()?.unwrap());
    assert!(
        s_dist.density(117.5) > 0.15 * s_peak,
        "standalone sparse gap collapsed: d(117.5)={} vs peak={s_peak}",
        s_dist.density(117.5)
    );
    let standalone_off = unfold_with(&standalone_spot, &off_cfg)?;
    assert_audit_passed(&standalone_off);
    let standalone_off_e = standalone_off.surface.expiry(0).unwrap();
    let standalone_off_modes = adaptive_modes(
        &standalone_off_e.distribution().normalized(),
        standalone_off_e
            .atm_total_variance()
            .map(f64::sqrt)
            .unwrap(),
    );
    assert!(
        standalone_off_modes > 1,
        "expected standalone density_smooth=0.0 control to lose unimodality, got {standalone_off_modes}"
    );

    // 3. Standalone upfront American futures expiry with positive interest rate,
    // wide gaps, and small quote jitter stays unimodal and fills the gap under
    // default smoothing, while density_smooth=0.0 fractures it.
    let fut_quotes: Vec<Quote> = sparse_strikes
        .iter()
        .enumerate()
        .map(|(idx, &k)| {
            let kind = if k < 100.0 { Put } else { Call };
            let shift = if idx % 2 == 0 { 0.02 } else { -0.02 };
            let mid =
                (crr_american_futures_price(kind, 100.0, k, 0.40, rate, sigma) + shift).max(0.02);
            let make = if kind == Call {
                Quote::call
            } else {
                Quote::put
            };
            make(k, mid - 0.01, mid + 0.01)
        })
        .collect();
    let mut fut_expiry = ExpiryQuotes::new(0.40, fut_quotes);
    fut_expiry.public_forward = Some(100.0);
    let fut_chain = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        tick,
        vec![fut_expiry],
    );
    let fut_fit = unfold(&fut_chain)?;
    assert_audit_passed(&fut_fit);
    let fut_e = fut_fit.surface.expiry(0).unwrap();
    let w_fut = fut_e.atm_total_variance().map(f64::sqrt).unwrap();
    assert_eq!(
        adaptive_modes(&fut_e.distribution().normalized(), w_fut),
        1,
        "standalone sparse upfront American futures expiry should stay unimodal"
    );
    let fut_dist = fut_e.distribution();
    let fut_peak = fut_dist.density(fut_dist.mode()?.unwrap());
    assert!(
        fut_dist.density(117.5) > 0.15 * fut_peak,
        "upfront futures sparse gap collapsed: d(117.5)={} vs peak={fut_peak}",
        fut_dist.density(117.5)
    );
    let fut_off = unfold_with(&fut_chain, &off_cfg)?;
    assert_audit_passed(&fut_off);
    let fut_off_e = fut_off.surface.expiry(0).unwrap();
    let fut_off_modes = adaptive_modes(
        &fut_off_e.distribution().normalized(),
        fut_off_e.atm_total_variance().map(f64::sqrt).unwrap(),
    );
    assert!(
        fut_off_modes > 1,
        "expected upfront futures density_smooth=0.0 control to lose unimodality, got {fut_off_modes}"
    );
    Ok(())
}

#[test]
fn standalone_sparse_american_keeps_smoothing_with_clean_near_itm_put() -> Result<()> {
    let (rate, sigma, t, tick) = (0.06_f64, 0.25_f64, 0.40_f64, 0.01_f64);
    let mut off_cfg = FitConfig::default();
    off_cfg.spline.density_smooth = 0.0;

    // 1. Standalone American spot (F ≈ 102.43) with a clean lone 2.5% ITM put
    // at K = 105 whose real early-exercise premium exceeds its bid-ask noise.
    let spot_f = 100.0 * (rate * t).exp();
    let spot_disc = (-rate * t).exp();
    let near_itm_spot_k = 105.0;
    assert!(
        (near_itm_spot_k / spot_f - 1.0) > 0.02 && (near_itm_spot_k / spot_f - 1.0) < 0.03,
        "expected ~2.5% ITM put relative to spot forward {spot_f}"
    );
    let eur_spot_put =
        spot_disc * spot_f * reference_call(near_itm_spot_k / spot_f, sigma * sigma * t)
            - spot_disc * (spot_f - near_itm_spot_k);
    let am_spot_put = crr_american_spot_price(Put, 100.0, near_itm_spot_k, t, rate, sigma);
    assert!(
        am_spot_put - eur_spot_put > 0.04,
        "expected meaningful spot EEP on near-ITM put, got {}",
        am_spot_put - eur_spot_put
    );
    let mut spot_expiry =
        crr_american_expiry(t, &[75.0, 95.0, 100.0, 130.0], 0.01, 0.015, |kind, k| {
            crr_american_spot_price(kind, 100.0, k, t, rate, sigma)
        });
    spot_expiry.quotes.push(Quote::put(
        near_itm_spot_k,
        am_spot_put - 0.01,
        am_spot_put + 0.01,
    ));
    let mut spot_chain = OptionChain::new(
        ContractSpec::linear_spot(American),
        tick,
        vec![spot_expiry.clone()],
    );
    spot_chain.spot_ref = Some(100.0);
    let spot_fit = unfold(&spot_chain)?;
    assert_audit_passed(&spot_fit);
    let spot_e = spot_fit.surface.expiry(0).unwrap();
    let spot_w = spot_e.atm_total_variance().map(f64::sqrt).unwrap();
    assert_eq!(
        adaptive_modes(&spot_e.distribution().normalized(), spot_w),
        1,
        "clean near-ITM put EEP must not disable standalone American spot smoothing"
    );
    let spot_dist = spot_e.distribution();
    let spot_peak = spot_dist.density(spot_dist.mode()?.unwrap());
    assert!(
        spot_dist.density(117.5) > 0.15 * spot_peak,
        "spot gap collapsed with near-ITM put: d(117.5)={} vs peak={spot_peak}",
        spot_dist.density(117.5)
    );
    let spot_off = unfold_with(&spot_chain, &off_cfg)?;
    assert_audit_passed(&spot_off);
    let spot_off_e = spot_off.surface.expiry(0).unwrap();
    assert!(
        adaptive_modes(
            &spot_off_e.distribution().normalized(),
            spot_off_e.atm_total_variance().map(f64::sqrt).unwrap(),
        ) > 1,
        "expected density_smooth=0.0 control with near-ITM put to lose unimodality"
    );

    // Adding an ask-only opposite call at the same 2.5% ITM strike must not
    // cause a step jump on American spot (`All`).
    let am_spot_call = crr_american_spot_price(Call, 100.0, near_itm_spot_k, t, rate, sigma);
    spot_expiry
        .quotes
        .push(Quote::ask_only(Call, near_itm_spot_k, am_spot_call + 0.05));
    let mut with_opp =
        OptionChain::new(ContractSpec::linear_spot(American), tick, vec![spot_expiry]);
    with_opp.spot_ref = Some(100.0);
    let with_opp_fit = unfold(&with_opp)?;
    assert_audit_passed(&with_opp_fit);
    let with_opp_e = with_opp_fit.surface.expiry(0).unwrap();
    assert_eq!(
        adaptive_modes(
            &with_opp_e.distribution().normalized(),
            with_opp_e.atm_total_variance().map(f64::sqrt).unwrap(),
        ),
        1
    );
    for &k in &[90.0, 100.0, near_itm_spot_k, 110.0, 117.5] {
        let a = spot_e.price(Put, k)?;
        let b = with_opp_e.price(Put, k)?;
        assert!(
            (a - b).abs() <= tick,
            "ask-only opposite call jumped Put({k}) from {a} to {b}"
        );
    }

    // 2. Standalone upfront American futures (F = 100) with a clean lone 2.5% ITM put.
    let near_itm_fut_k = 102.5;
    let eur_fut_put = spot_disc * 100.0 * reference_call(near_itm_fut_k / 100.0, sigma * sigma * t)
        - spot_disc * (100.0 - near_itm_fut_k);
    let am_fut_put = crr_american_futures_price(Put, 100.0, near_itm_fut_k, t, rate, sigma);
    assert!(
        am_fut_put - eur_fut_put > 0.04,
        "expected meaningful futures EEP on near-ITM put, got {}",
        am_fut_put - eur_fut_put
    );
    let mut fut_quotes: Vec<Quote> = [75.0, 95.0, 100.0, 105.0, 130.0]
        .iter()
        .enumerate()
        .map(|(idx, &k)| {
            let kind = if k < 100.0 { Put } else { Call };
            let shift = if idx % 2 == 0 { 0.015 } else { -0.015 };
            let mid =
                (crr_american_futures_price(kind, 100.0, k, t, rate, sigma) + shift).max(0.02);
            let make = if kind == Call {
                Quote::call
            } else {
                Quote::put
            };
            make(k, mid - 0.01, mid + 0.01)
        })
        .collect();
    fut_quotes.push(Quote::put(
        near_itm_fut_k,
        am_fut_put - 0.01,
        am_fut_put + 0.01,
    ));
    let mut fut_expiry = ExpiryQuotes::new(t, fut_quotes);
    fut_expiry.public_forward = Some(100.0);
    let fut_chain = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        tick,
        vec![fut_expiry],
    );
    let fut_fit = unfold(&fut_chain)?;
    assert_audit_passed(&fut_fit);
    let fut_e = fut_fit.surface.expiry(0).unwrap();
    assert_eq!(
        adaptive_modes(
            &fut_e.distribution().normalized(),
            fut_e.atm_total_variance().map(f64::sqrt).unwrap(),
        ),
        1,
        "clean near-ITM put EEP must not disable standalone upfront American futures smoothing"
    );
    let fut_dist = fut_e.distribution();
    let fut_peak = fut_dist.density(fut_dist.mode()?.unwrap());
    assert!(
        fut_dist.density(117.5) > 0.15 * fut_peak,
        "upfront futures gap collapsed with near-ITM put: d(117.5)={} vs peak={fut_peak}",
        fut_dist.density(117.5)
    );
    let fut_off = unfold_with(&fut_chain, &off_cfg)?;
    assert_audit_passed(&fut_off);
    let fut_off_e = fut_off.surface.expiry(0).unwrap();
    assert!(
        adaptive_modes(
            &fut_off_e.distribution().normalized(),
            fut_off_e.atm_total_variance().map(f64::sqrt).unwrap(),
        ) > 1,
        "expected upfront futures density_smooth=0.0 control with near-ITM put to lose unimodality"
    );
    Ok(())
}

#[test]
fn daily_american_futures_ignores_stale_deep_itm_call() -> Result<()> {
    let (sigma, t, tick) = (0.25, 0.25, 0.01);
    let strikes = [80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 120.0];
    let base_quotes: Vec<Quote> = strikes
        .iter()
        .map(|&k| {
            let kind = if k < 100.0 { Put } else { Call };
            // Daily-margined American futures have zero interest-rate carry on premium.
            let mid = crr_american_futures_price(kind, 100.0, k, t, 0.0, sigma);
            let make = if kind == Call {
                Quote::call
            } else {
                Quote::put
            };
            make(k, (mid - 0.02).max(tick), mid + 0.02)
        })
        .collect();
    let build = |extra: Option<Quote>| {
        let mut quotes = base_quotes.clone();
        if let Some(q) = extra {
            quotes.push(q);
        }
        let mut expiry = ExpiryQuotes::new(t, quotes);
        expiry.public_forward = Some(100.0);
        OptionChain::new(
            ContractSpec::linear_futures(American, FuturesStyle),
            tick,
            vec![expiry],
        )
    };
    let clean = unfold(&build(None))?;
    assert_audit_passed(&clean);
    let clean_e = clean.surface.expiry(0).unwrap();

    for (label, stale) in [
        (
            "stale one-sided deep ITM bid",
            Quote::bid_only(Call, 50.0, 52.0),
        ),
        (
            "stale one-sided deep ITM ask",
            Quote::ask_only(Call, 50.0, 49.5),
        ),
        (
            "stale two-sided deep ITM call",
            Quote::call(50.0, 52.0, 53.0),
        ),
    ] {
        let fit = unfold(&build(Some(stale)))?;
        assert_audit_passed(&fit);
        let e = fit.surface.expiry(0).unwrap();
        let w = e.atm_total_variance().map(f64::sqrt).unwrap();
        assert_eq!(
            adaptive_modes(&e.distribution().normalized(), w),
            1,
            "{label}"
        );
        for &k in &strikes {
            let kind = if k < 100.0 { Put } else { Call };
            let a = clean_e.price(kind, k)?;
            let b = e.price(kind, k)?;
            assert!(
                (a - b).abs() <= 2.0 * tick,
                "{label}: K={k} shifted from {a} to {b}"
            );
        }
    }
    Ok(())
}

#[test]
fn bimodal_american_event_preserves_both_peaks_on_dense_and_sparse_grids() -> Result<()> {
    let (rate, branch_vol, tick) = (0.01, 0.12, 0.01);
    let jump = 0.15;
    let dense_strikes: Vec<f64> = (74..=130).step_by(2).map(f64::from).collect();
    let sparse_strikes = [78.0, 86.0, 94.0, 102.0, 110.0, 118.0, 126.0];
    let later_strikes: Vec<f64> = (70..=134).step_by(4).map(f64::from).collect();
    let event_slice = |t: f64, vol: f64, strikes: &[f64]| {
        crr_american_expiry(t, strikes, 0.02, 0.0, |kind, k| {
            bimodal_american_spot_price(kind, 100.0, k, t, rate, jump, vol)
        })
    };

    for (label, coupled, strikes) in [
        ("standalone dense", false, dense_strikes.as_slice()),
        ("standalone sparse", false, sparse_strikes.as_slice()),
        ("coupled sparse", true, sparse_strikes.as_slice()),
    ] {
        let mut expiries = vec![event_slice(0.25, branch_vol, strikes)];
        if coupled {
            expiries.push(event_slice(0.50, 0.15, &later_strikes));
        }
        let mut chain = OptionChain::new(ContractSpec::linear_spot(American), tick, expiries);
        chain.spot_ref = Some(100.0);
        let result = unfold(&chain)?;
        assert_audit_passed(&result);
        let e = result.surface.expiry(0).unwrap();
        let w = e.atm_total_variance().map(f64::sqrt).unwrap();
        assert_eq!(
            adaptive_modes(&e.distribution().normalized(), w),
            2,
            "{label}: bimodal American event should retain both peaks"
        );
        let dist = e.distribution();
        let f = e.forward();
        assert!(
            dist.density(0.85 * f).min(dist.density(1.15 * f)) > 1.5 * dist.density(f),
            "{label}: lost central dip: left={}, mid={}, right={}",
            dist.density(0.85 * f),
            dist.density(f),
            dist.density(1.15 * f)
        );
        // Check OTM quotes (unaffected by the early-jump vs diffusion EEP model gap
        // on deep ITM puts) stay tightly fitted within one tick.
        for q in &chain.expiries[0].quotes {
            let is_otm = (q.kind == Put && q.strike < f) || (q.kind == Call && q.strike >= f);
            if let (true, Some(bid), Some(ask)) = (is_otm, q.bid, q.ask) {
                let price = e.price(q.kind, q.strike)?;
                assert!(
                    (bid - tick..=ask + tick).contains(&price),
                    "{label} {q:?}: price={price}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn steep_smile_keeps_its_shallow_outer_puts_inside_the_spread() -> Result<()> {
    let tick = 0.005;
    // Convex puts flatten in log price toward the edge. Match both value
    // and slope at the forward to a decreasing exponential call.
    let expiry = |days: f64, atm: f64, power: f64| {
        let mut quotes = Vec::new();
        for k in [30., 34., 42., 50., 55., 75., 80., 85., 90., 95., 100.] {
            let x: f64 = k / 100.;
            let put = atm * (0.35 * x.powf(power) + 0.65 * x.powi(7));
            quotes.push(Quote::put(k, put - tick, put + tick));
        }
        let decay = 100. / atm - (0.35 * power + 0.65 * 7.);
        for k in [105., 110., 115., 120., 130., 140., 150., 160.] {
            let call = atm * (-decay * (k / 100. - 1.)).exp();
            quotes.push(Quote::call(k, call - tick, call + tick));
        }
        let mut expiry = ExpiryQuotes::new(days / 365., quotes);
        expiry.public_forward = Some(100.);
        expiry.delivery = Some("D".into());
        expiry
    };
    let spec = ContractSpec::linear_futures(European, FuturesStyle);
    let chain = OptionChain::new(
        spec,
        tick,
        vec![
            expiry(21., 7., 3.5),
            expiry(50., 9., 2.3),
            expiry(75., 10., 2.25),
            expiry(106., 11., 2.2),
            expiry(288., 14., 2.1),
        ],
    );
    let surface = fit(&chain)?;
    for (j, book) in chain.expiries.iter().enumerate() {
        let e = surface.expiry(j).unwrap();
        for q in &book.quotes[..2] {
            let put = e.european_price(Put, q.strike)?;
            assert!(
                q.bid.unwrap() < put && put < q.ask.unwrap(),
                "expiry {j}: {q:?} priced at {put}"
            );
        }
    }
    // The near puts decay more rapidly. Adding the shallow long wing
    // must preserve that rate even outside the listed strikes.
    let short = fit(&OptionChain::new(
        spec,
        tick,
        vec![chain.expiries[0].clone()],
    ))?;
    let ratio = |s: &Surface| -> Result<f64> {
        let e = s.expiry(0).unwrap();
        Ok(e.european_price(Put, 15.)? / e.european_price(Put, 20.)?)
    };
    assert_abs_diff_eq!(
        ratio(&surface)?,
        ratio(&short)?,
        epsilon = f64::EPSILON.sqrt()
    );
    Ok(())
}

#[test]
fn inverse_chain_keeps_shallow_outer_puts_and_short_variance() -> Result<()> {
    let tick = 0.0001;
    let forward = 100.;
    let spec = ContractSpec::inverse_spot();
    let short_vol = 0.625;
    let short = synthetic_inverse_expiry(
        21. / 365.,
        forward,
        short_vol,
        tick,
        &(65..=145).step_by(2).map(f64::from).collect::<Vec<_>>(),
        0.,
        1.,
    );
    let solo = fit(&OptionChain::new(spec, tick, vec![short.clone()]))?;
    let mut expiries = vec![short];
    // Three sparse puts specify two log-price slopes. The much denser
    // body steepens toward the forward. Match put and call slopes
    // by parity there so the join carries no atom.
    let put_slope = 0.62;
    for (days, width, [a, b, c], [s, t]) in [
        (50., 0.27, [0.338_f64, 0.474, 0.575], [2.49, 2.79]),
        (78., 0.33, [0.406, 0.542, 0.609], [2.75, 3.06]),
        (106., 0.38, [0.336, 0.542, 0.609], [2.52, 2.96]),
        (197., 0.50, [0.334, 0.542, 0.609], [2.39, 2.58]),
        (288., 0.60, [0.265, 0.474, 0.677], [2.18, 2.40]),
    ] {
        let atm = reference_call(1., width * width);
        // A quadratic in log strike matches both secants. Continue it
        // smoothly with a cubic term above c to reach P'(1) = 0.62.
        let quadratic = (t - s) / (c / a).ln();
        let linear = t + quadratic * (c / b).ln();
        let z = -c.ln();
        let cubic = (put_slope / atm - linear - 2. * quadratic * z) / (3. * z * z);
        let log_put = |u: f64| linear * u + quadratic * u * u + cubic * u.max(0.).powi(3);
        let put = |x: f64| atm * (log_put((x / c).ln()) - log_put(z)).exp();
        let mut quotes = [a, b, c]
            .into_iter()
            .chain((70..=100).step_by(2).map(|i| f64::from(i) / 100.))
            .map(|x| {
                let mid = put(x);
                Quote::put(forward * x, mid - tick, mid + tick)
            })
            .collect::<Vec<_>>();
        for i in (105..=200).step_by(5) {
            let x = f64::from(i) / 100.;
            let call = atm * ((put_slope - 1.) * (x - 1.) / atm).exp();
            quotes.push(Quote::call(forward * x, call - tick, call + tick));
        }
        let mut expiry = ExpiryQuotes::new(days / 365., quotes);
        expiry.public_forward = Some(forward);
        expiries.push(expiry);
    }
    let chain = OptionChain::new(spec, tick, expiries);
    let surface = fit(&chain)?;
    let variance = |surface: &Surface| -> Result<f64> {
        Ok(surface.expiry(0).unwrap().model_free_variance()?.variance)
    };
    let before = variance(&solo)?;
    let after = variance(&surface)?;
    // The short lognormal slice has known annualized variance. Check
    // both its level and its stability under calendar coupling to 0.1%.
    let expected = short_vol * short_vol;
    assert!(
        (before / expected - 1.).abs() < 0.001,
        "21D variance {before}"
    );
    assert!(
        (after / before - 1.).abs() < 0.001,
        "21D variance {before} -> {after}"
    );
    for (j, book) in chain.expiries.iter().enumerate().skip(1) {
        let e = surface.expiry(j).unwrap();
        for q in &book.quotes[..3] {
            let p = e.european_price(Put, q.strike)?;
            assert!(
                q.bid.unwrap() < p && p < q.ask.unwrap(),
                "expiry {j}: {q:?} priced at {p}"
            );
        }
    }
    Ok(())
}
