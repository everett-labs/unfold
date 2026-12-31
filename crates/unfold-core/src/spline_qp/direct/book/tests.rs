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

use super::*;
use crate::ContractSpec;
use crate::ExerciseStyle::American;
use crate::ExpiryQuotes;
use crate::OptionChain;
use crate::OptionKind::Call;
use crate::OptionKind::Put;
use crate::PremiumStyle::FuturesStyle;
use crate::PremiumStyle::Upfront;
use crate::Quote;
use crate::QuoteSelection::All;
use crate::QuoteSelection::OtmOnly;
use crate::carry::estimate_carry;
use crate::spline_qp::direct::tests::spot::chain_at_rate;

fn input(style: crate::PremiumStyle, tick: f64, quotes: Vec<Quote>) -> OptionChain {
    let mut expiry = ExpiryQuotes::new(1., quotes);
    expiry.public_forward = Some(100.);
    let spec = ContractSpec::linear_futures(American, style);
    OptionChain::new(spec, tick, vec![expiry])
}

fn spot_book(spot: f64, wings: [Vec<Quote>; 2]) -> OptionChain {
    let expiries = [0.25, 0.5]
        .into_iter()
        .zip(wings)
        .map(|(t, mut quotes)| {
            quotes.extend([Quote::call(100., 3.99, 4.), Quote::put(100., 3.99, 4.)]);
            ExpiryQuotes::new(t, quotes)
        })
        .collect();
    let mut data = OptionChain::new(ContractSpec::linear_spot(American), 0.01, expiries);
    data.spot_ref = Some(spot);
    data
}

fn assert_reference(data: &OptionChain, expected: Option<f64>) -> Result<()> {
    let chain = data.prepare()?;
    for quote_selection in [All, OtmOnly] {
        let cfg = DirectConfig {
            quote_selection,
            ..DirectConfig::default()
        };
        let (book, _) = prepare(&chain, &cfg)?;
        assert_eq!(book.spot_ref, expected, "{quote_selection:?} {data:?}");
    }
    Ok(())
}

#[test]
fn unpaired_exercise_breaches_must_exceed_two_local_ticks_on_the_same_right() -> Result<()> {
    for (sign, first, mut second) in [
        (
            1.,
            Quote::call(80., 19.99, 20.),
            Quote::call(90., 9.875, 10.),
        ),
        (
            -1.,
            Quote::put(120., 19.99, 20.),
            Quote::put(110., 9.875, 10.),
        ),
    ] {
        second.tick = Some(0.125);
        let mut data = spot_book(100. + sign * 0.25, [vec![first], vec![second.clone()]]);
        assert_reference(&data, data.spot_ref)?;
        data.spot_ref = Some(100. + sign * 0.375);
        assert_reference(&data, None)?;
        data.expiries.truncate(1);
        data.expiries[0].quotes.push(second);
        assert_reference(&data, data.spot_ref)?;
    }
    Ok(())
}

#[test]
fn penny_tick_exercise_breaches_must_exceed_two_basis_points_of_spot() -> Result<()> {
    let spot = 700.;
    for (bps, expected) in [(1.5, Some(spot)), (3., None)] {
        let expiries = [(0.25, 600.), (0.5, 650.)].map(|(t, k)| {
            let ask = spot - k - spot * bps / 10_000.;
            let quotes = vec![
                Quote::call(k, ask - 0.01, ask),
                Quote::call(spot, 3.99, 4.),
                Quote::put(spot, 3.99, 4.),
            ];
            ExpiryQuotes::new(t, quotes)
        });
        let mut data = OptionChain::new(ContractSpec::linear_spot(American), 0.01, expiries.into());
        data.spot_ref = Some(spot);
        assert_reference(&data, expected)?;
    }
    Ok(())
}

#[test]
fn repeated_strikes_opposite_rights_and_one_sided_asks_cannot_corroborate() -> Result<()> {
    let call = Quote::call(80., 18.99, 19.);
    for other in [
        call.clone(),
        Quote::put(110., 8.99, 9.),
        Quote::ask_only(Call, 90., 9.),
    ] {
        let data = spot_book(100., [vec![call.clone()], vec![other]]);
        assert_reference(&data, data.spot_ref)?;
    }
    Ok(())
}

#[test]
fn screened_vertical_and_butterfly_violations_cannot_refute_spot() -> Result<()> {
    let wings = vec![Quote::call(80., 18.99, 19.), Quote::call(90., 8.99, 9.)];
    let data = spot_book(100., [wings, vec![]]);
    assert_reference(&data, None)?;
    // Either pair of asks removes the bid at 80, leaving just one live breach.
    for witnesses in [[(85., 11.), (87., 10.)], [(78., 19.125), (82., 17.125)]] {
        let mut quotes = data.clone();
        quotes.expiries[0]
            .quotes
            .extend(witnesses.map(|(k, a)| Quote::ask_only(Call, k, a)));
        assert_reference(&quotes, data.spot_ref)?;
    }
    Ok(())
}

#[test]
fn synchronized_spot_survives_front_cash_yield_and_rate_changes() -> Result<()> {
    let times = [0.1, 0.5];
    let mut rising = chain_at_rate(&times[..1], 0., &[], 0.01);
    rising
        .expiries
        .extend(chain_at_rate(&times[1..], 0., &[], 0.06).expiries);
    for data in [
        rising,
        chain_at_rate(&times, 0., &[(0.05, 3.)], 0.04),
        chain_at_rate(&times, 0.08, &[], 0.04),
        chain_at_rate(&times, 0., &[], -0.02),
    ] {
        let mut cfg = DirectConfig::default();
        cfg.carry.allow_negative_rates = true;
        let chain = data.prepare()?;
        let (book, _) = prepare(&chain, &cfg)?;
        assert_eq!(book.spot_ref, Some(100.), "{data:?}");
    }
    Ok(())
}

#[test]
fn contrast_needs_six_pairs_and_finds_adjacent_outliers_in_either_order() -> Result<()> {
    let mut quotes = vec![];
    for k in [95., 97., 99., 101., 103., 105.] {
        let c = 108. - k + if k == 99. || k == 101. { 0.5 } else { 0. };
        quotes.extend([
            Quote::call(k, c - 0.01, c + 0.01),
            Quote::put(k, 7.99, 8.01),
        ]);
    }
    for n in [5, 6] {
        let mut data = OptionChain::new(
            ContractSpec::linear_spot(American),
            0.01,
            vec![ExpiryQuotes::new(0.5, quotes[..2 * n].to_vec())],
        );
        let scores = contrast(&data.prepare()?, 0);
        let rows = &mut data.expiries[0].quotes;
        assert_eq!(scores.len(), rows.len());
        for (q, &score) in rows.iter().zip(&scores) {
            assert_eq!(
                score.score > 0.,
                n == 6 && (q.strike == 99. || q.strike == 101.),
                "{scores:?}"
            );
        }
        rows.reverse();
        assert!(contrast(&data.prepare()?, 0).iter().rev().eq(&scores));
    }
    Ok(())
}

#[test]
fn screen_only_drops_bids_strictly_above_two_buffered_bounds() -> Result<()> {
    let rejected = |bid, asks: &[(f64, f64)], negative| -> Result<bool> {
        let call = Quote::call(100., bid, bid + 0.25);
        let mut quotes = vec![call, Quote::put(100., 5., 5.25)];
        quotes.extend(asks.iter().map(|&(k, a)| Quote::ask_only(Call, k, a)));
        let data = input(Upfront, 0.125, quotes);
        let chain = data.prepare()?;
        let mut cfg = DirectConfig::default();
        cfg.carry.allow_negative_rates = negative;
        let (book, _) = prepare(&chain, &cfg)?;
        assert_eq!(chain.rows[0].bid.unwrap().value(), bid);
        let prices = |r: &Row| (r.bid.map(|p| p.value()), r.ask.map(|p| p.value()));
        assert_eq!(prices(&book.rows[0]).1, Some(bid + 0.25));
        assert_eq!(book.rows.len(), chain.rows.len());
        for (row, original) in book.rows[1..].iter().zip(&chain.rows[1..]) {
            assert_eq!(prices(row), prices(original));
        }
        Ok(book.rows[0].bid.is_none())
    };
    // Four ticks and the quoted width allow 0.75 above either bound.
    let chord = [(98., 6.), (102., 4.)];
    assert!(!rejected(5.75, &chord, false)?);
    assert!(rejected(5.875, &chord, false)?);
    let vertical = [(98., 5.), (96., 6.)];
    assert!(!rejected(6.75, &vertical, false)?);
    assert!(rejected(6.875, &vertical, false)?);
    assert!(!rejected(6.875, &vertical[..1], false)?);
    // Both asks imply 12 at unit discount. The 1y upper bound permits 12.51.
    let steep = [(110., 2.), (111., 1.)];
    assert!(!rejected(13.25, &steep, true)?);
    assert!(rejected(13.375, &steep, true)?);
    assert!(rejected(13.25, &steep, false)?);
    Ok(())
}

#[test]
fn only_a_tradable_pair_admits_the_itm_ask_for_otm_screening() -> Result<()> {
    let cfg = DirectConfig {
        quote_selection: OtmOnly,
        ..DirectConfig::default()
    };
    for (put, survives) in [
        (Quote::ask_only(Put, 99., 3.), true),
        (Quote::bid_only(Put, 99., 3.), false),
    ] {
        let quotes = vec![
            Quote::ask_only(Call, 99., 4.),
            put,
            Quote::call(101., 5., 5.1),
            Quote::ask_only(Call, 103., 4.),
        ];
        let data = input(Upfront, 0.01, quotes.clone());
        let chain = data.prepare()?;
        let (book, _) = prepare(&chain, &cfg)?;
        assert_eq!(book.rows[2].bid.is_some(), survives);
        let margined = input(FuturesStyle, 0.01, quotes);
        let chain = margined.prepare()?;
        let unscreened = estimate_carry(&chain, &cfg.carry)?;
        let (book, carry) = prepare(&chain, &cfg)?;
        assert_eq!(book.rows[2].bid.unwrap().value(), 5.);
        assert_eq!(carry.interpolate(1.)?, unscreened.interpolate(1.)?);
    }
    Ok(())
}

#[test]
fn spot_screening_is_invariant_to_quote_order() -> Result<()> {
    // Put(98) has an impossible bid and shares strike 98 with Call(98).
    // Call(100) fails its chord against (Call(98), Call(102)) only while
    // Call(98) still reads as paired. Screening must evaluate every row
    // against the unmutated book so quote order cannot change the outcome.
    let mut quotes = vec![
        Quote::put(96., 1., 1.02),
        Quote::put(98., 10., 10.02),
        Quote::call(98., 4., 4.02),
        Quote::put(100., 3., 3.02),
        Quote::call(100., 3.60, 3.62),
        Quote::call(102., 2., 2.02),
        Quote::put(102., 4., 4.02),
    ];
    let cfg = DirectConfig::default();
    let run = |quotes: Vec<Quote>| -> Result<Vec<_>> {
        let mut data = OptionChain::new(
            ContractSpec::linear_spot(American),
            0.01,
            vec![ExpiryQuotes::new(0.5, quotes)],
        );
        data.spot_ref = Some(100.);
        let chain = data.prepare()?;
        let (book, _) = prepare(&chain, &cfg)?;
        let mut rows: Vec<_> = book
            .rows
            .iter()
            .map(|r| {
                (
                    r.kind,
                    r.strike,
                    r.bid.map(|p| p.value()),
                    r.ask.map(|p| p.value()),
                )
            })
            .collect();
        rows.sort_by(|a, b| {
            a.1.total_cmp(&b.1)
                .then_with(|| (a.0 == Put).cmp(&(b.0 == Put)))
        });
        Ok(rows)
    };
    let forward = run(quotes.clone())?;
    quotes.reverse();
    let reversed = run(quotes)?;
    assert_eq!(forward, reversed);
    for &(kind, strike, bid, _) in &forward {
        let dropped = (kind == Put && strike == 98.) || (kind == Call && strike == 100.);
        assert_eq!(bid.is_none(), dropped, "{kind:?} {strike}: {forward:?}");
    }
    Ok(())
}

fn pilot() -> Result<Surface> {
    let quotes = vec![Quote::call(100., 3.95, 4.05)];
    Ok(crate::unfold(&input(Upfront, 0.01, quotes))?.surface)
}

fn weights(pilot: &Surface, tick: f64, quotes: Vec<Quote>) -> Result<Vec<f64>> {
    let data = input(Upfront, tick, quotes);
    let chain = data.prepare()?;
    let cfg = SplineConfig {
        noise_floor_vp: 0.,
        ..SplineConfig::default()
    };
    reliability(&chain, &cfg, pilot, &vec![true; chain.rows.len()], &[])
}

#[test]
fn unpaired_itm_quotes_need_a_conflicting_opposite_vertical() -> Result<()> {
    let pilot = pilot()?;
    let pricer = pilot.expiry(0).unwrap().pricer();
    for (kind, k) in [(Call, 99.), (Put, 101.)] {
        type Spread = fn(f64, f64, f64) -> Quote;

        let p = pricer.price(kind, k)?;
        let (itm, opposite): (Spread, Spread) = match kind {
            Call => (Quote::call, Quote::put),
            Put => (Quote::put, Quote::call),
        };
        let target = itm(k, p - 0.01, p + 0.01);
        assert_eq!(weights(&pilot, 0.01, vec![target.clone()])?, [1.]);
        let weight = |mid: f64| -> Result<f64> {
            let other = opposite(100., mid - 0.01, mid + 0.01);
            Ok(weights(&pilot, 0.01, vec![target.clone(), other])?[0])
        };
        assert_eq!(weight(p - 0.5)?, 1.);
        assert!(weight(p + 10.)? < 0.1);
    }
    Ok(())
}

#[test]
fn adjacent_misses_retain_relative_weight_even_when_tick_ratios_overflow() -> Result<()> {
    let pilot = pilot()?;
    let pricer = pilot.expiry(0).unwrap().pricer();
    let bid = |k| -> Result<Quote> { Ok(Quote::bid_only(Call, k, pricer.price(Call, k)? + 1.)) };
    let quotes = vec![bid(101.)?, bid(102.)?, bid(103.)?];
    for (tick, expected) in [(1e-308, 9. / 13.), (1e-310, 9. / 13.), (1., 8.5 / 9.5)] {
        let w = weights(&pilot, tick, quotes.clone())?;
        assert_eq!(w.len(), 3);
        assert!(w.iter().all(|&value| (value - expected).abs() < 1e-12));
    }
    Ok(())
}

#[test]
fn parity_only_penalizes_the_rich_leg_outside_three_scales() -> Result<()> {
    let quotes = vec![Quote::call(100., 3.95, 4.05)];
    let cfg = crate::FitConfig {
        quote_selection: crate::QuoteSelection::All,
        ..crate::FitConfig::default()
    };
    let pilot = crate::unfold_with(&input(Upfront, 0.01, quotes), &cfg)?.surface;
    let pricer = pilot.expiry(0).unwrap().pricer();
    let pairs = |extra| -> Result<Vec<Quote>> {
        let mut quotes = vec![];
        for k in [100., 80., 88., 99., 101.] {
            let shared = if k <= 88. { 0.10 } else { 0. };
            let c = pricer.price(Call, k)? + shared + if k == 100. { extra } else { 0. };
            let p = pricer.price(Put, k)? + shared;
            quotes.push(Quote::call(k, c - 0.05, c + 0.05));
            quotes.push(Quote::put(k, p - 0.05, p + 0.05));
        }
        Ok(quotes)
    };
    // At strike 100, three scales are about 0.1082 with a one-cent tick.
    let inside = weights(&pilot, 0.01, pairs(0.107)?)?;
    let mut quotes = pairs(0.109)?;
    let outside = weights(&pilot, 0.01, quotes.clone())?;
    assert!(inside[0] > 0.8 && outside[0] < 0.3);
    assert_eq!(outside[1], 1.);
    assert!(outside[2..].iter().all(|&w| w > 0.8));
    assert!(weights(&pilot, 0.01, quotes[..8].to_vec())?[0] > 0.8);
    quotes.reverse();
    let shuffled = weights(&pilot, 0.01, quotes)?;
    assert!(shuffled.iter().rev().eq(&outside));

    // A wide call spread contains the pilot. Its midpoint must not
    // turn a one-tick put miss into a large parity penalty.
    let c = pricer.price(Call, 100.)?;
    let p = pricer.price(Put, 100.)?;
    let mut quotes = vec![
        Quote::call(100., c - 0.01, c + 0.41),
        Quote::put(100., p + 0.01, p + 0.03),
    ];
    for k in [96., 98., 102., 104.] {
        let c = pricer.price(Call, k)?;
        let p = pricer.price(Put, k)?;
        quotes.push(Quote::call(k, c - 0.01, c + 0.01));
        quotes.push(Quote::put(k, p - 0.01, p + 0.01));
    }
    let wide = weights(&pilot, 0.01, quotes)?;
    assert_eq!(wide[0], 1.);
    assert!(wide[1] > 0.8, "{wide:?}");
    Ok(())
}

#[test]
fn dynamic_weights_apply_opposite_before_wide_gain_and_preserve_local_downweight() -> Result<()> {
    let pilot = pilot()?;
    let pricer = pilot.expiry(0).unwrap().pricer();
    let carry = pilot.carry();
    // 1. Conflicting unpaired ITM call (opposite_weight << 1) must be
    // attenuated before transfer_wide rather than amplified by 97x first.
    let c99 = pricer.price(Call, 99.)?;
    let p100 = pricer.price(Put, 100.)?;
    let data = input(
        Upfront,
        0.01,
        vec![
            Quote::call(99., c99 - 0.5, c99 + 0.5),
            Quote::put(100., p100 + 9.5, p100 + 10.5),
        ],
    );
    let chain = data.prepare()?;
    let scores = contrast(&chain, 0);
    let priced = vec![(0, c99, 0.5), (1, p100, 0.5)];
    let w = dynamic_expiry_weights(&chain, 0, &pilot, false, &scores, &priced, (carry, 0.));
    // Without opposite_weight before transfer_wide, conf = 1 -> gain = 97
    // -> weight ~ 7.2 and center_scale ~ 1e-4.
    assert!(
        w[0].0 < 0.2 && w[0].1 > 0.2,
        "expected opposite conflict attenuated before wide transfer, got {:?}",
        w[0]
    );

    // 2. Contrast with fraction < 0.25 must multiply (by 1.0), never clobbering
    // prior local-residual downweighting on a locally outlying put.
    let mut quotes = vec![];
    for k in [94., 96., 98., 100., 102., 104., 106.] {
        let c = pricer.price(Call, k)? + if k == 100. { 2.0 } else { 0. };
        let p = pricer.price(Put, k)? + if k == 100. { 0.15 } else { 0. };
        quotes.push(Quote::call(k, c - 0.01, c + 0.01));
        quotes.push(Quote::put(k, p - 0.01, p + 0.01));
    }
    let data = input(Upfront, 0.01, quotes);
    let chain = data.prepare()?;
    let scores = contrast(&chain, 0);
    assert!(scores[6].score > 3., "expected high contrast score");
    let priced = (0..chain.rows.len())
        .map(|i| {
            let r = &chain.rows[i];
            let v = pricer.price(r.kind, r.strike).unwrap();
            (i, v, 0.01_f64.hypot(0.01))
        })
        .collect::<Vec<_>>();
    let w = dynamic_expiry_weights(&chain, 0, &pilot, false, &scores, &priced, (carry, 0.));
    // Put at K=100 has local miss ~0.14 / 0.014 = 10 -> local weight ~ 0.06 << 1.
    assert!(w[7].0 < 0.2, "contrast clobbered local weight: {:?}", w[7]);

    // 3. Subnormal tick must never produce NaN in level^2 / (level^2 + support).
    let tiny_input = input(
        Upfront,
        1e-310,
        vec![Quote::call(100., c99 - 0.01, c99 + 0.01)],
    );
    let tiny = tiny_input.prepare()?;
    let scores = contrast(&tiny, 0);
    let w = dynamic_expiry_weights(
        &tiny,
        0,
        &pilot,
        false,
        &scores,
        &[(0, c99, 0.01)],
        (carry, 1.),
    );
    assert!(w[0].0.is_finite() && w[0].1.is_finite() && w[0].2.is_finite());
    Ok(())
}

#[test]
fn supporting_slopes_distinguish_touches_from_crosses() -> Result<()> {
    let crossed = |bid, quotes: &[(f64, f64)]| -> Result<bool> {
        let mut rows = vec![Quote::put(95., bid, bid + 1.)];
        rows.extend(quotes.iter().map(|&(k, a)| Quote::ask_only(Put, k, a)));
        let data = input(Upfront, 0.01, rows);
        let chain = data.prepare()?;
        Ok(crossed_bid(&chain.rows[0], chain.rows.iter(), 1.))
    };
    // Non-adjacent witnesses, including equality at the chord.
    let asks = [(90., 1.), (94., 10.), (100., 5.)];
    assert!(!crossed(3., &asks)?);
    assert!(crossed(3.01, &asks)?);
    assert!(crossed(2., &[(100., 1.)])?);
    assert!(!crossed(2., &[(90., 1.)])?);
    Ok(())
}

#[test]
fn impossible_one_sided_asks_cannot_remove_their_bid_witnesses() -> Result<()> {
    for n in [1, 2] {
        let mut quotes = vec![
            Quote::ask_only(Call, 90., 0.01),
            Quote::ask_only(Call, 92., 0.01),
        ];
        quotes.extend(
            [94., 96.][..n]
                .iter()
                .map(|&k| Quote::call(k, 101. - k, 101.02 - k)),
        );
        let data = input(Upfront, 0.01, quotes);
        let book = screened(data.prepare()?, &CarryConfig::default(), |_| true);
        assert!(book.rows[..2].iter().all(|r| r.ask.is_none() == (n == 2)));
        if n == 2 {
            assert!(book.rows[2..].iter().all(|r| r.raw_spread().is_some()));
        }
    }
    Ok(())
}

#[test]
fn one_sided_penny_asks_are_screened_without_dropping_paired_bids() -> Result<()> {
    let ref_surface = pilot()?;
    let pricer = ref_surface.expiry(0).unwrap().pricer();
    let mut base_quotes = Vec::new();
    for k in (88..=112).step_by(4).map(f64::from) {
        let call = pricer.price(Call, k)?;
        let put = pricer.price(Put, k)?;
        base_quotes.push(Quote::call(k, (call - 0.02).max(0.01), call + 0.02));
        base_quotes.push(Quote::put(k, (put - 0.02).max(0.01), put + 0.02));
    }
    // Legitimate far-OTM offer beyond live bids must survive screening.
    base_quotes.push(Quote::ask_only(Call, 145.0, 0.02));
    let mut clean_chain = OptionChain::new(
        ContractSpec::linear_spot(American),
        0.01,
        vec![ExpiryQuotes::new(0.5, base_quotes.clone())],
    );
    clean_chain.spot_ref = Some(100.0);
    let clean_fit = crate::unfold(&clean_chain)?;
    let clean_fwd = clean_fit.surface.expiry(0).unwrap().forward();

    // Inject two impossible one-sided penny asks inside the live bid wing.
    let mut poisoned_quotes = base_quotes;
    poisoned_quotes.push(Quote::ask_only(Call, 94.0, 0.01));
    poisoned_quotes.push(Quote::ask_only(Call, 102.0, 0.01));
    let cfg = DirectConfig::default();
    for reverse in [false, true] {
        let mut quotes = poisoned_quotes.clone();
        if reverse {
            quotes.reverse();
        }
        let mut chain = OptionChain::new(
            ContractSpec::linear_spot(American),
            0.01,
            vec![ExpiryQuotes::new(0.5, quotes)],
        );
        chain.spot_ref = Some(100.0);
        let prepared = chain.prepare()?;
        let (book, _) = prepare(&prepared, &cfg)?;
        // All 7 two-sided parity pairs survive, both poisoned penny asks are cleared,
        // and the legitimate far-OTM ask at 145 survives.
        assert_eq!(book.pairs[0].len(), 7);
        for r in &book.rows {
            if r.strike == 94.0 || r.strike == 102.0 {
                assert!(r.ask.is_none(), "poisoned ask survived at k={}", r.strike);
            } else if r.strike == 145.0 {
                assert!(r.ask.is_some(), "legitimate OTM ask dropped at 145");
            }
        }
        let fit = crate::unfold(&chain)?;
        assert!(fit.audit.as_ref().unwrap().passed, "{:?}", fit.audit);
        approx::assert_abs_diff_eq!(
            fit.surface.expiry(0).unwrap().forward(),
            clean_fwd,
            epsilon = 0.05
        );
    }
    Ok(())
}

#[test]
fn american_deep_itm_puts_with_ask_only_calls_get_zero_contrast() -> Result<()> {
    // Clean American spot chain with r = 5%, T = 1.0: deep ITM puts carry large
    // early-exercise premium e_P >> 0, so a one-sided (call ask, put bid) pair at
    // K = 140..150 deviates far from linear European ATM parity and must NOT be
    // falsely flagged by contrast().
    let (spot, rate, vol, t) = (100.0, 0.05, 0.25, 1.0);
    let steps = 200usize;
    let dt = t / steps as f64;
    let up = (vol * dt.sqrt()).exp();
    let disc = (-rate * dt).exp();
    let p = ((rate * dt).exp() - up.recip()) / (up - up.recip());
    let crr = |sign: f64, k: f64| {
        let mut vals = vec![0.0; steps + 2];
        for i in (0..=steps).rev() {
            let mut s = spot * up.powi(-(i as i32));
            for j in 0..=i {
                let hold = if i == steps {
                    0.0
                } else {
                    disc * ((1.0 - p) * vals[j] + p * vals[j + 1])
                };
                vals[j] = hold.max(sign * (s - k));
                s *= up * up;
            }
        }
        vals[0]
    };
    let mut quotes = Vec::new();
    for k in (80..=120).step_by(5).map(f64::from) {
        let c = crr(1.0, k);
        let put = crr(-1.0, k);
        quotes.push(Quote::call(k, c - 0.02, c + 0.02));
        quotes.push(Quote::put(k, put - 0.02, put + 0.02));
    }
    for k in [140.0, 150.0] {
        let c = crr(1.0, k);
        let put = crr(-1.0, k);
        quotes.push(Quote::ask_only(Call, k, c + 0.02));
        quotes.push(Quote::put(k, put - 0.02, put + 0.02));
    }
    let mut chain = OptionChain::new(
        ContractSpec::linear_spot(American),
        0.01,
        vec![ExpiryQuotes::new(t, quotes)],
    );
    chain.spot_ref = Some(spot);
    let prepared = chain.prepare()?;
    let scores = contrast(&prepared, 0);
    for (row, score) in prepared.rows.iter().zip(&scores) {
        if row.strike >= 140.0 {
            assert_eq!(
                *score,
                Contrast::default(),
                "false contrast on clean deep-ITM American wing at k={}: {score:?}",
                row.strike
            );
        }
    }
    let fit = crate::unfold(&chain)?;
    assert!(fit.audit.as_ref().unwrap().passed, "{:?}", fit.audit);
    assert_eq!(
        fit.diagnostics.quote_fit.inside_spread_pct, 100.0,
        "{:?}",
        fit.diagnostics.quote_fit
    );
    Ok(())
}
