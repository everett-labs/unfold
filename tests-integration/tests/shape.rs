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

use tests_integration::adaptive_modes;
use tests_integration::assert_audit_passed;
use tests_integration::assert_close;
use tests_integration::assert_unimodal;
use tests_integration::audited_fit;
use tests_integration::audited_surface;
use tests_integration::density_peaks;
use tests_integration::load_fixture;
use tests_integration::paired_expiry;
use tests_integration::published_expiry;
use tests_integration::quote_mid;
use tests_integration::quote_side;
use tests_integration::reference_american_futures;
use tests_integration::reference_call;
use tests_integration::shift_quote;
use tests_integration::shifted_quotes;
use tests_integration::spot::rollback_from;
use tests_integration::undiscounted_expiry;
use unfold_core::ContractSpec;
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

const MARGIN: ContractSpec = ContractSpec::linear_futures(European, FuturesStyle);
const UPFRONT: ContractSpec = ContractSpec::linear_futures(American, Upfront);

fn book(quotes: Vec<Quote>, tick: f64) -> OptionChain {
    let expiry = published_expiry(0.25, 100.0, None, quotes);
    OptionChain::new(MARGIN, tick, vec![expiry])
}

fn otm(k: f64) -> OptionKind {
    if k < 100. { Put } else { Call }
}

fn otm_quote(k: f64, call: f64, shift: f64, half: f64) -> Quote {
    let mid = call - (100. - k).max(0.) + shift;
    quote_side(otm(k), k, Some(mid - half), Some(mid + half))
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
    let fit = audited_fit(&book(quotes, tick))?;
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
            let power = if k < 100. { 17 } else { -3 };
            let mid = 5. * (k / 100.).powi(power);
            quote_mid(otm(k), k, mid, tick, 0.)
        })
        .collect();
    book(quotes, tick)
}

#[test]
fn a_heavy_call_wing_keeps_outer_bids_without_a_density_rebound() -> Result<()> {
    let chain = heavy_right_wing();
    let surface = audited_surface(&chain)?;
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
                otm_quote(k, call, 0., tick)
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
        tail_price_ratio(&audited_surface(&book(quotes, 0.01))?)
    };
    let single = ratio(None)?;
    let repeated = ratio(Some(Quote::bid_only(Call, 210. - 1e-12, 0.5)))?;
    let supported = ratio(Some(Quote::bid_only(Call, 180., 1.)))?;
    assert_close(single, repeated, 1e-8);
    assert!(single < supported, "{single} vs {supported}");
    assert_close(supported, 0.5_f64.powf(50. / 30.), 1e-8);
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
    let clean = tail_price_ratio(&audited_surface(&chain)?)?;
    // Keep the clean price inside the spread but lift the midpoint
    // above every other outer call, reversing the endpoint slope.
    chain.expiries[0].quotes.last_mut().unwrap().ask = Some(5.0);
    let stressed = tail_price_ratio(&audited_surface(&chain)?)?;
    assert!((0.4..0.65).contains(&clean), "{clean}");
    assert!((stressed - clean).abs() < 0.01, "{clean} -> {stressed}");
    Ok(())
}

#[test]
fn a_remote_call_ask_does_not_distort_short_american_spot_prices() -> Result<()> {
    // The last interval spans many exponential decay lengths. A tiny
    // endpoint premium can otherwise force a large interior control.
    let expiry = |t| undiscounted_expiry(t, 0.5, 90..=110, 0.005, 0.015);
    let mut near = expiry(0.0004);
    near.quotes.push(Quote::ask_only(Call, 2000., 0.01));
    let chain = spot_chain(vec![near, expiry(0.25)]);
    let fit = audited_fit(&chain)?;
    let outside = fit.diagnostics.quote_fit.max_outside_ticks;
    assert!(outside < 1., "{outside} ticks outside the spread");
    Ok(())
}

#[test]
fn a_narrow_unquoted_front_expiry_can_share_an_american_futures_tree() -> Result<()> {
    // The unpaired ITM ask supplies no continuation price. Only the
    // later expiry anchors prices in this delivery.
    let slice = |t, q| published_expiry(t, 100., Some("A"), vec![q]);
    let near = slice(0.0001, Quote::ask_only(Put, 125., 25.01));
    let later = slice(0.01, Quote::call(100., 0.099, 0.101));
    let chain = OptionChain::new(UPFRONT, 0.001, vec![near, later]);
    let fit = audited_fit(&chain)?;
    let front = fit.surface.expiry(0).unwrap().european_price(Call, 100.)?;
    let back = fit.surface.expiry(1).unwrap().european_price(Call, 100.)?;
    assert!(0. <= front && front <= back, "{front} vs {back}");
    assert_close(back, 0.1, 0.001);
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
            otm_quote(k, c, 0., tick / 2.)
        })
        .collect();
    assert!(
        calls
            .windows(3)
            .all(|w| w[0] > w[1] && w[0] + w[2] > 2.0 * w[1])
    );
    let surface = audited_surface(&book(quotes, tick))?;
    let expiry = surface.expiry(0).unwrap();
    assert_unimodal(expiry, "single expiry");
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
    let clean = audited_surface(&chain)?;
    shift_quote(&mut chain.expiries[0], Call, 102., 0.70);
    let quotes = &chain.expiries[0].quotes;
    let stale_bid = quotes
        .iter()
        .find(|q| q.strike == 102.)
        .unwrap()
        .bid
        .unwrap();
    let stressed = audited_surface(&chain)?;
    let before = clean.expiry(0).unwrap();
    let after = stressed.expiry(0).unwrap();
    assert_unimodal(before, "clean book");
    assert_unimodal(after, "stale bid");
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
        let result = audited_fit(&book(quotes, tick))?;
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
        assert_unimodal(
            surface.expiry(0).unwrap(),
            "insufficient neighboring strikes",
        );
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
    assert_unimodal(a, "original bid");
    assert_unimodal(b, "bid raised by one tick");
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
    let expiry = paired_expiry(
        90. / 365.,
        &[
            (90., [10.55, 10.65], [0.65, 0.75]),
            (95., [6.77, 6.87], [1.82, 1.92]),
            (100., [3.90, 4.00], [3.90, 4.00]),
            (105., [1.99, 2.09], [6.94, 7.04]),
            (110., [0.89, 0.99], [10.79, 10.89]),
        ],
    );
    let mut chain = OptionChain::new(ContractSpec::linear_spot(European), 0.01, vec![expiry]);
    let base = audited_surface(&chain)?;
    chain.expiries[0].quotes[4] = Quote::call(100., 4.30, 4.40);
    chain.expiries[0].quotes[5].ask = None;
    let edited = audited_surface(&chain)?;
    let e0 = base.expiry(0).unwrap();
    let e1 = edited.expiry(0).unwrap();
    let fitted = e1.european_price(Call, 100.0)?;
    assert!((4.30..=4.40).contains(&fitted), "fitted={fitted}");
    assert!(e1.european_price(Call, 102.5)? > e0.european_price(Call, 102.5)?);
    assert!(e1.iv(102.5)?.unwrap() > e0.iv(102.5)?.unwrap());

    // Replacing the absent put ask with a zero-information wide ask must stay
    // inside the edited spread rather than discontinuously diluting the
    // strike's price discrepancy.
    let mut with_ask = |ask| -> Result<f64> {
        chain.expiries[0].quotes[5].ask = Some(ask);
        let surface = audited_surface(&chain)?;
        let call = surface.expiry(0).unwrap().european_price(Call, 100.)?;
        assert!((4.30..=4.40).contains(&call), "ask={ask}, fitted={call}");
        Ok(call)
    };
    let wide = with_ask(100.)?;
    let wider = with_ask(1000.)?;
    assert!(
        (wider - wide).abs() < 0.001,
        "wide put asks: {wide} -> {wider}"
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
                otm_quote(k, call, noise, tick)
            })
            .collect();
        published_expiry(time, 100.0, Some("A"), quotes)
    };
    // Alternating marks on the middle expiry preserve convexity but imply very different
    // prices for adjacent butterflies. Neither liquid neighbor has a second peak.
    let dense = (80..=120).step_by(2).map(f64::from).collect::<Vec<_>>();
    let expiries = vec![
        slice(0.20, &dense, 0.0),
        slice(0.25, &[97.0, 99.0, 101.0, 103.0], 0.008),
        slice(0.30, &dense, 0.0),
    ];
    OptionChain::new(MARGIN, tick, expiries)
}

#[test]
fn sparse_quotes_between_liquid_expiries_do_not_split_the_density() -> Result<()> {
    let surface = audited_surface(&sparse_calendar())?;
    for i in 0..3 {
        assert_unimodal(surface.expiry(i).unwrap(), &format!("expiry={i}"));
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
    let surface = audited_surface(&chain)?;
    assert_unimodal(surface.expiry(1).unwrap(), "wide wing quotes");
    Ok(())
}

#[test]
fn disabling_density_smoothing_keeps_sparse_prices_within_one_tick() -> Result<()> {
    let chain = sparse_calendar();
    let smoothed = audited_surface(&chain)?;
    let mut cfg = FitConfig::default();
    cfg.spline.density_smooth = 0.0;
    let unsmoothed = unfold_with(&chain, &cfg)?;
    assert!(unsmoothed.audit.unwrap().passed);

    assert_unimodal(smoothed.expiry(1).unwrap(), "smoothed sparse expiry");
    let sparse = OptionChain::new(chain.spec, chain.tick, vec![chain.expiries[1].clone()]);
    let off = score_quotes(&unsmoothed.surface, &sparse, 0.0)?;
    assert_eq!(off.n_evaluated_quotes, 4);
    assert!(off.max_outside_ticks <= 1.0, "{off:?}");
    Ok(())
}

#[test]
fn event_quotes_keep_both_peaks_even_on_a_sparse_grid() -> Result<()> {
    let full = load_fixture("ext_bimodal_event");
    let mut sparse = full.clone();
    let quotes = &mut sparse.expiries[0].quotes;
    quotes.retain(|q| (q.strike - 72.) % 6. == 0.);
    let mut strikes: Vec<_> = quotes.iter().map(|q| q.strike).collect();
    strikes.sort_by(f64::total_cmp);
    strikes.dedup();
    assert_eq!(strikes.len(), 10);

    let mut four = full.clone();
    let keep = [87., 96., 105., 114.];
    let quotes = &mut four.expiries[0].quotes;
    quotes.retain(|q| keep.contains(&q.strike));
    for k in keep {
        assert!(quotes.iter().any(|q| q.strike == k), "missing K={k}");
    }
    for (input, only_four) in [(full, false), (sparse, false), (four, true)] {
        let n = input.expiries[0].quotes.len();
        let surface = audited_surface(&input)?;
        let dist = surface.expiry(0).unwrap().distribution();
        let samples: Vec<_> = (0..=480)
            .map(|i| dist.density(76. + 0.1 * f64::from(i)))
            .collect();
        assert_eq!(density_peaks(&samples, 0.05), 2, "{n} quotes");
        if only_four {
            assert!(dist.density(86.).min(dist.density(114.)) > 1.2 * dist.density(100.));
            continue;
        }
        let peak = dist.density(dist.mode()?.unwrap());
        assert!(samples.iter().all(|&d| peak >= d), "{n} quotes");
        for k in [86., 114.] {
            assert!(
                dist.density(k) > 2. * dist.density(100.),
                "K={k}, {n} quotes"
            );
        }
        for slice in &input.expiries {
            let one = OptionChain::new(input.spec, input.tick, vec![slice.clone()]);
            let score = score_quotes(&surface, &one, 1e-4)?;
            assert!(score.within_one_tick_pct >= 95., "{n} quotes: {score:?}");
        }
    }
    Ok(())
}

#[test]
fn swapping_adjacent_quotes_preserves_all_short_dated_prices() -> Result<()> {
    let mut input = load_fixture("ext_5min_0dte");
    let original = audited_surface(&input)?;
    input.expiries[0].quotes.swap(17, 18);
    let reordered = audited_surface(&input)?;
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
    let surface = audited_surface(&input)?;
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
    let surface = audited_surface(&chain)?;
    let pricer = surface.expiry(0).unwrap().pricer();
    let at_last_quote = pricer.price(Call, forward + far)?;
    let beyond = pricer.price(Call, forward + far + near)?;
    assert!(at_last_quote >= beyond && beyond >= 0.0);
    Ok(())
}

fn assert_left_puts(expiry: Expiry<'_>, quotes: &[Quote], tick: f64) -> Result<()> {
    let puts = quotes.iter().filter(|q| q.kind == Put && q.strike < 100.0);
    assert!(puts.clone().any(|q| q.bid.is_none()));
    assert!(puts.clone().any(|q| q.bid.is_some()));
    for q in puts {
        let price = expiry.european_price(Put, q.strike)?;
        let ask = q.ask.unwrap();
        assert!(price <= ask + tick, "{q:?} priced at {price}");
    }
    Ok(())
}

#[test]
fn a_bounded_left_tail_respects_put_asks_across_the_first_live_bid() -> Result<()> {
    let tick = 0.05;
    let chain = book(shifted_quotes(75.0, 0.9, tick), tick);
    let surface = audited_surface(&chain)?;
    let expiry = surface.expiry(0).unwrap();
    assert_unimodal(expiry, "single expiry");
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
            published_expiry(time, 100.0, Some("A"), quotes)
        })
        .collect();
    let chain = OptionChain::new(MARGIN, tick, expiries);
    let surface = audited_surface(&chain)?;
    let far = surface.expiry(1).unwrap();
    assert_unimodal(far, "far");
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
            let call = 100. * reference_call(k / 100., 0.3 * 0.3);
            otm_quote(k, call, 0., 3. * tick)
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
        assert_unimodal(expiry, "single expiry");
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
    let twin = [
        f64::from_bits(56.0_f64.to_bits() + 1),
        f64::from_bits(56.0_f64.to_bits() - 1),
    ]
    .into_iter()
    .find(|&k| k / f == 56.0 / f)
    .expect("adjacent strike rounds to the same normalized strike");
    assert_ne!(twin, 56.0);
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

fn fitted_modes(expiry: Expiry<'_>) -> usize {
    adaptive_modes(
        expiry.distribution().normalized(),
        expiry.atm_total_variance().unwrap().sqrt(),
    )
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
    let curvature = |w: &[f64]| w[0] - 2. * w[1] + w[2];
    let mut calls = base_calls.clone();
    if jitter_ticks > 0. {
        // Bound alternating jitter by neighboring butterflies, treating missing ones as zero.
        let mut butterflies = vec![0.; strikes.len()];
        for (i, w) in base_calls.windows(3).enumerate() {
            butterflies[i + 1] = curvature(w).max(0.);
        }
        for (i, w) in butterflies.windows(3).enumerate() {
            let sign = if i % 2 == 0 { -1. } else { 1. };
            let safe = 0.20 * w[0].min(w[1]).min(w[2]) / tick;
            calls[i + 1] = (base_calls[i + 1] + sign * jitter_ticks.min(safe) * tick).max(0.);
        }
    }
    let convex = |w: &[f64]| w[0] >= w[1] && curvature(w) >= -1e-15;
    assert!(calls.windows(3).all(convex), "non-convex calls {calls:?}");
    let lo = strikes.partition_point(|&k| k < 0.94 * forward);
    let hi = strikes.partition_point(|&k| k <= 1.06 * forward);
    let strict = |w: &[f64]| w[0] > w[1] && curvature(w) > 0.;
    assert!(
        calls[lo..hi].windows(3).all(strict),
        "central calls {calls:?}"
    );
    let half = half_spread_ticks * tick;
    let mut quotes = Vec::with_capacity(2 * strikes.len());
    for (&k, &call) in strikes.iter().zip(&calls) {
        let put = (call - (1.0 - k / forward)).max(0.0);
        for (kind, mid) in [(Call, call), (Put, put)] {
            let mut quote = quote_mid(kind, k, mid, half, tick);
            quote.bid = quote.bid.filter(|_| mid > half + 1e-9);
            quotes.push(quote);
        }
    }
    published_expiry(maturity, forward, None, quotes)
}

const NEAREST: [f64; 6] = [50_000., 49_500., 50_500., 49_000., 51_000., 48_500.];

fn ask_only_wings(expiry: &mut ExpiryQuotes, k: usize) {
    for q in &mut expiry.quotes {
        if !NEAREST[..k].contains(&q.strike) {
            q.bid = None;
        }
    }
}

#[test]
fn standalone_short_dated_inverse_chain_stays_unimodal_across_sparse_strikes() -> Result<()> {
    let forward = 50_000.0;
    let tick = 0.0001;
    let sigma = 0.60;
    let t0 = 0.5 / 365.0;
    let strikes: Vec<f64> = (44_000..=56_000).step_by(500).map(f64::from).collect();

    let check = |expiry, tick, ctx: &str| -> Result<()> {
        let chain = OptionChain::new(ContractSpec::inverse_spot(), tick, vec![expiry]);
        let fit = audited_fit(&chain)?;
        assert_eq!(fit.diagnostics.quote_fit.within_one_tick_pct, 100., "{ctx}");
        assert_eq!(fitted_modes(fit.surface.expiry(0).unwrap()), 1, "{ctx}");
        Ok(())
    };
    for (case_tick, jitter, half_spread, ks) in [
        (tick, 0.0, 0.5, &[1usize, 2, 3, 4, 5, 6][..]),
        (1e-5, 0.0, 0.5, &[3usize][..]),
        (tick, 0.5, 1.5, &[1usize, 2, 3, 4, 5, 6][..]),
    ] {
        let full =
            synthetic_inverse_expiry(t0, forward, sigma, case_tick, &strikes, jitter, half_spread);
        for &k in ks {
            let mut expiry = full.clone();
            expiry.quotes.retain(|q| NEAREST[..k].contains(&q.strike));
            let ctx =
                format!("tick={case_tick}, jitter={jitter}, half_spread={half_spread}, k={k}");
            check(expiry, case_tick, &ctx)?;
        }
    }

    // Sub-tick alternating jitter with ask-only outer wings on k = 4 must also stay unimodal.
    let mut aow = synthetic_inverse_expiry(t0, forward, sigma, tick, &strikes, 0.5, 0.5);
    ask_only_wings(&mut aow, 4);
    check(aow, tick, "k=4, sub-tick jitter with ask-only wings")
}

fn sparse_inverse(tick: f64) -> OptionChain {
    let strikes = [49_500., 50_000., 50_500.];
    let e = synthetic_inverse_expiry(0.5 / 365., 50_000., 0.60, tick, &strikes, 0., 0.5);
    OptionChain::new(ContractSpec::inverse_spot(), tick, vec![e])
}

#[test]
fn stale_and_wide_outliers_do_not_split_a_sparse_standalone_density() -> Result<()> {
    let forward = 50_000.;
    let var = 0.60 * 0.60 * (0.5 / 365.);
    let c51 = reference_call(51_000.0 / forward, var);
    let p49 = reference_call(49_000.0 / forward, var) - (1.0 - 49_000.0 / forward);

    // Rejected wings must price below bid. Even a wide, unretained
    // quote must leave the fine-tick book within one tick.
    let check = |clean: &OptionChain, extra: Quote| -> Result<Surface> {
        let mut chain = clean.clone();
        chain.expiries[0].quotes.push(extra.clone());
        let surface = audited_surface(&chain)?;
        assert_eq!(fitted_modes(surface.expiry(0).unwrap()), 1, "{extra:?}");
        Ok(surface)
    };
    let coarse = sparse_inverse(0.0001);
    let fine = sparse_inverse(1e-5);
    let score_clean = |surface: &Surface, book: &OptionChain| -> Result<()> {
        let score = score_quotes(surface, book, 0.)?;
        assert_eq!(score.within_one_tick_pct, 100., "{score:?}");
        Ok(())
    };
    for (book, kind, ticks, rejected) in [
        (&coarse, Call, 15., false),
        (&coarse, Call, 50., false),
        (&coarse, Call, 500., true),
        (&coarse, Put, 50., false),
        (&coarse, Put, 500., true),
        (&fine, Call, 2000., true),
    ] {
        let (k, mid) = match kind {
            Call => (51_000., c51),
            Put => (49_000., p49),
        };
        let side = |offset| mid + (ticks + offset) * book.tick;
        let quote = quote_side(kind, k, Some(side(-0.5)), Some(side(0.5)));
        let surface = check(book, quote)?;
        if rejected {
            let price = surface.expiry(0).unwrap().european_price(kind, k)?;
            assert!(price < side(-0.5), "{kind:?} +{ticks} ticks: price {price}");
            score_clean(&surface, book)?;
        }
    }
    let wide = Quote::call(51_000., c51 + 0.0005, c51 + 0.0015);
    score_clean(&check(&fine, wide)?, &fine)?;

    let mut corrupt = coarse;
    shift_quote(&mut corrupt.expiries[0], Put, 50_500., 15. * corrupt.tick);
    let surface = audited_surface(&corrupt)?;
    assert_eq!(
        fitted_modes(surface.expiry(0).unwrap()),
        1,
        "corrupt ITM parity put +15t"
    );
    Ok(())
}

#[test]
fn unquoted_wings_decay_without_sawtooth_oscillation_when_smoothing_is_off() -> Result<()> {
    let forward = 50_000.0;
    let chain = sparse_inverse(0.0001);
    let mut cfg = FitConfig::default();
    cfg.spline.density_smooth = 0.0;
    let result = unfold_with(&chain, &cfg)?;
    assert!(result.audit.unwrap().passed);
    assert_eq!(result.diagnostics.quote_fit.within_one_tick_pct, 100.0);

    let e = result.surface.expiry(0).unwrap();
    let width = e.atm_total_variance().unwrap().sqrt();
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

    for k in [0usize, 1, 2, 3, 4, 6] {
        let mut front = front_full.clone();
        ask_only_wings(&mut front, k);
        let chain = OptionChain::new(
            ContractSpec::inverse_spot(),
            tick,
            vec![front, e1.clone(), e2.clone()],
        );
        let result = audited_fit(&chain)?;
        let score = result.diagnostics.quote_fit;
        assert!(score.within_one_tick_pct >= 99., "k={k}: {score:?}");
        let front = result.surface.expiry(0).unwrap();
        let w0 = front.atm_total_variance().unwrap().sqrt();
        let next = result.surface.expiry(1).unwrap();
        let w1 = next.atm_total_variance().unwrap().sqrt();
        let modes = adaptive_modes(front.distribution().normalized(), w0);
        assert_eq!(modes, 1, "front k={k}");
        let interp = result.surface.interpolate_expiry(0.5 * (t0 + t1))?;
        let width = (0.5 * (w0 * w0 + w1 * w1)).sqrt();
        let modes = adaptive_modes(interp.distribution().normalized(), width);
        assert_eq!(modes, 1, "mid k={k}");
    }
    Ok(())
}

const SPARSE: [f64; 5] = [75., 95., 100., 105., 130.];

fn spot_chain(expiries: Vec<ExpiryQuotes>) -> OptionChain {
    let mut chain = OptionChain::new(ContractSpec::linear_spot(American), 0.01, expiries);
    chain.spot_ref = Some(100.);
    chain
}

fn sparse_futures(rate: f64, bump: f64) -> OptionChain {
    let quotes = SPARSE
        .into_iter()
        .enumerate()
        .map(|(i, k)| {
            let shift = if i % 2 == 0 { bump } else { -bump };
            let mid = reference_american_futures(otm(k), 100., k, rate, 0.25, 0.40 / 250., 250);
            quote_mid(otm(k), k, (mid + shift).max(0.02), 0.01, 0.)
        })
        .collect();
    let expiry = published_expiry(0.40, 100., None, quotes);
    OptionChain::new(UPFRONT, 0.01, vec![expiry])
}

fn spot_price(kind: OptionKind, s: f64, k: f64, rate: f64, vol: f64, t: f64) -> f64 {
    let dt = t / 250.;
    let up = (vol * dt.sqrt()).exp();
    let down = up.recip();
    let p = ((rate * dt).exp() - down) / (up - down);
    let lowest = |i: usize| s * down.powi(i as i32);
    rollback_from(kind, k, up, 250, lowest, |_| ((-rate * dt).exp(), p, 0.))
}

fn crr_american_expiry(
    maturity: f64,
    strikes: &[f64],
    half_spread: f64,
    bump: f64,
    price: impl Fn(OptionKind, f64) -> f64,
) -> ExpiryQuotes {
    let tick = 0.01;
    let mut quotes = Vec::with_capacity(2 * strikes.len());
    for (idx, &k) in strikes.iter().enumerate() {
        let shift = if idx % 2 == 0 { bump } else { -bump };
        for kind in [Call, Put] {
            let mid = (price(kind, k) + shift).max(0.0);
            let mut quote = quote_mid(kind, k, mid, half_spread, tick);
            quote.bid = quote.bid.filter(|_| mid > half_spread + tick);
            quotes.push(quote);
        }
    }
    ExpiryQuotes::new(maturity, quotes)
}

// The default fit must fill the unquoted gap while disabling smoothing
// must let the small alternating quote errors split the density.
#[track_caller]
fn assert_sparse_unimodal_with_control(
    chain: &OptionChain,
    idx: usize,
    gap_k: f64,
) -> Result<Surface> {
    let surface = audited_surface(chain)?;
    let e = surface.expiry(idx).unwrap();
    assert_eq!(fitted_modes(e), 1, "{:?} expiry {idx}", chain.spec);
    let dist = e.distribution();
    let peak = dist.density(dist.mode()?.unwrap());
    let gap = dist.density(gap_k);
    assert!(gap > 0.15 * peak, "K={gap_k}: density {gap} vs peak {peak}");

    let mut off = FitConfig::default();
    off.spline.density_smooth = 0.;
    let control = unfold_with(chain, &off)?;
    assert_audit_passed(&control);
    let modes = fitted_modes(control.surface.expiry(idx).unwrap());
    assert!(
        modes > 1,
        "{:?} unsmoothed expiry {idx}: {modes} modes",
        chain.spec
    );
    if chain.expiries.len() > 1 {
        let sparse = OptionChain::new(chain.spec, chain.tick, vec![chain.expiries[idx].clone()]);
        let score = score_quotes(&control.surface, &sparse, 0.)?;
        assert!(score.max_outside_ticks <= 1., "{score:?}");
    }
    Ok(surface)
}

#[test]
fn sparse_american_expiries_stay_unimodal_and_respect_density_smooth_zero() -> Result<()> {
    let dense: Vec<_> = (70..=135).step_by(5).map(f64::from).collect();
    let slice = |t, strikes: &[f64], half, bump| {
        crr_american_expiry(t, strikes, half, bump, |kind, k| {
            spot_price(kind, 100., k, 0.04, 0.25, t)
        })
    };
    let coupled = spot_chain(vec![
        slice(0.20, &dense, 0.02, 0.),
        slice(0.40, &SPARSE, 0.02, 0.01),
        slice(0.60, &dense, 0.02, 0.),
    ]);
    let standalone = spot_chain(vec![slice(0.40, &SPARSE, 0.01, 0.02)]);
    assert_sparse_unimodal_with_control(&coupled, 1, 117.5)?;
    assert_sparse_unimodal_with_control(&standalone, 0, 117.5)?;
    assert_sparse_unimodal_with_control(&sparse_futures(0.04, 0.02), 0, 117.5)?;
    Ok(())
}

#[test]
fn standalone_sparse_american_keeps_smoothing_with_clean_near_itm_put() -> Result<()> {
    let (rate, sigma, t, tick) = (0.06_f64, 0.25, 0.40, 0.01);
    let spot_f = 100. * (rate * t).exp();
    let price = |kind, k| spot_price(kind, 100., k, rate, sigma, t);
    let spot = crr_american_expiry(t, &[75., 95., 100., 130.], tick, 0.015, price);
    // For each contract the lone put is about 2.5% ITM. Its genuine
    // early-exercise premium exceeds the spread noise.
    let with_put = |mut chain: OptionChain, f: f64, k: f64, american: f64| -> Result<_> {
        let discount = (-rate * t).exp();
        let european = discount * f * reference_call(k / f, sigma * sigma * t) - discount * (f - k);
        assert!(
            american - european > 0.04,
            "K={k}: {american} vs {european}"
        );
        chain.expiries[0]
            .quotes
            .push(Quote::put(k, american - tick, american + tick));
        let surface = assert_sparse_unimodal_with_control(&chain, 0, 117.5)?;
        Ok((chain, surface))
    };
    let k = 105.;
    let itm = k / spot_f - 1.;
    assert!(itm > 0.02 && itm < 0.03, "K={k} vs spot forward {spot_f}");
    let (mut chain, before) = with_put(spot_chain(vec![spot]), spot_f, k, price(Put, k))?;

    // Adding an ask-only opposite call must not cause a step jump on spot.
    chain.expiries[0]
        .quotes
        .push(Quote::ask_only(Call, k, price(Call, k) + 0.05));
    let after = audited_surface(&chain)?;
    let e = after.expiry(0).unwrap();
    assert_eq!(fitted_modes(e), 1);
    for strike in [90., 100., k, 110., 117.5] {
        let a = before.expiry(0).unwrap().price(Put, strike)?;
        let b = e.price(Put, strike)?;
        assert!(
            (a - b).abs() <= tick,
            "ask-only call moved Put({strike}) from {a} to {b}"
        );
    }

    let put = reference_american_futures(Put, 100., 102.5, rate, sigma, t / 250., 250);
    with_put(sparse_futures(rate, 0.015), 100., 102.5, put)?;
    Ok(())
}

#[test]
fn daily_american_futures_ignores_stale_deep_itm_call() -> Result<()> {
    let (sigma, t, tick) = (0.25, 0.25, 0.01);
    let strikes = [80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 120.0];
    let base_quotes: Vec<Quote> = strikes
        .iter()
        .map(|&k| {
            let kind = otm(k);
            // Daily-margined American futures have zero interest-rate carry on premium.
            let mid = reference_american_futures(kind, 100.0, k, 0.0, sigma, t / 250.0, 250);
            quote_side(kind, k, Some((mid - 0.02).max(tick)), Some(mid + 0.02))
        })
        .collect();
    let expiry = published_expiry(t, 100., None, base_quotes);
    let clean = OptionChain::new(
        ContractSpec::linear_futures(American, FuturesStyle),
        tick,
        vec![expiry],
    );
    let surface = audited_surface(&clean)?;
    let clean_e = surface.expiry(0).unwrap();
    for stale in [
        Quote::bid_only(Call, 50., 52.),
        Quote::ask_only(Call, 50., 49.5),
        Quote::call(50., 52., 53.),
    ] {
        let mut changed = clean.clone();
        changed.expiries[0].quotes.push(stale.clone());
        let fitted = audited_surface(&changed)?;
        let e = fitted.expiry(0).unwrap();
        assert_eq!(fitted_modes(e), 1, "{stale:?}");
        for &k in &strikes {
            let kind = otm(k);
            let a = clean_e.price(kind, k)?;
            let b = e.price(kind, k)?;
            assert!(
                (a - b).abs() <= 2. * tick,
                "{stale:?}: K={k} shifted from {a} to {b}"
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
            // An immediate 50/50 martingale jump followed by CRR diffusion.
            let branch = |s| spot_price(kind, s, k, rate, vol, t);
            let hold = 0.5 * (branch(100. * (1. + jump)) + branch(100. * (1. - jump)));
            let sign = if kind == Call { 1. } else { -1. };
            hold.max(sign * (100. - k))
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
        let chain = spot_chain(expiries);
        let surface = audited_surface(&chain)?;
        let e = surface.expiry(0).unwrap();
        assert_eq!(fitted_modes(e), 2, "{label}");
        let dist = e.distribution();
        let f = e.forward();
        let [left, mid, right] = [0.85 * f, f, 1.15 * f].map(|k| dist.density(k));
        assert!(
            left.min(right) > 1.5 * mid,
            "{label}: peaks {left}, {right} vs {mid}"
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

fn assert_outer_puts(e: Expiry<'_>, quotes: &[Quote]) -> Result<()> {
    for q in quotes {
        let put = e.european_price(Put, q.strike)?;
        assert!(
            q.bid.unwrap() < put && put < q.ask.unwrap(),
            "{q:?} priced at {put}"
        );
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
        published_expiry(days / 365., 100., Some("D"), quotes)
    };
    let expiries = vec![
        expiry(21., 7., 3.5),
        expiry(50., 9., 2.3),
        expiry(75., 10., 2.25),
        expiry(106., 11., 2.2),
        expiry(288., 14., 2.1),
    ];
    let chain = OptionChain::new(MARGIN, tick, expiries);
    let surface = audited_surface(&chain)?;
    for (j, book) in chain.expiries.iter().enumerate() {
        assert_outer_puts(surface.expiry(j).unwrap(), &book.quotes[..2])?;
    }
    // The near puts decay more rapidly. Adding the shallow long wing
    // must preserve that rate even outside the listed strikes.
    let front = OptionChain::new(MARGIN, tick, vec![chain.expiries[0].clone()]);
    let short = audited_surface(&front)?;
    let ratio = |s: &Surface| -> Result<f64> {
        let e = s.expiry(0).unwrap();
        Ok(e.european_price(Put, 15.)? / e.european_price(Put, 20.)?)
    };
    assert_close(ratio(&surface)?, ratio(&short)?, f64::EPSILON.sqrt());
    Ok(())
}

#[test]
fn inverse_chain_keeps_shallow_outer_puts_and_short_variance() -> Result<()> {
    let tick = 0.0001;
    let forward = 100.;
    let spec = ContractSpec::inverse_spot();
    let short_vol = 0.625;
    let strikes: Vec<_> = (65..=145).step_by(2).map(f64::from).collect();
    let short = synthetic_inverse_expiry(21. / 365., forward, short_vol, tick, &strikes, 0., 1.);
    let solo = audited_surface(&OptionChain::new(spec, tick, vec![short.clone()]))?;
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
        let expiry = published_expiry(days / 365., forward, None, quotes);
        expiries.push(expiry);
    }
    let chain = OptionChain::new(spec, tick, expiries);
    let surface = audited_surface(&chain)?;
    let variance = |surface: &Surface| -> Result<f64> {
        Ok(surface.expiry(0).unwrap().model_free_variance()?.variance)
    };
    let before = variance(&solo)?;
    let after = variance(&surface)?;
    // The short lognormal slice has known annualized variance. Check
    // both its level and its stability under calendar coupling to 0.1%.
    for (actual, expected) in [(before, short_vol * short_vol), (after, before)] {
        assert!(
            (actual / expected - 1.).abs() < 0.001,
            "21D variance {actual} vs {expected}"
        );
    }
    for (j, book) in chain.expiries.iter().enumerate().skip(1) {
        assert_outer_puts(surface.expiry(j).unwrap(), &book.quotes[..3])?;
    }
    Ok(())
}
