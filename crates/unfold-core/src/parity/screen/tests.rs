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
use crate::query::carry::interpolate;
use crate::support::testing::CALL_PILOT;
use crate::support::testing::american_futures as input;
use crate::support::testing::american_spot;
use crate::support::testing::american_spot_chain_at_rate;
use crate::support::testing::audited;
use crate::support::testing::paired_expiry;
use crate::support::testing::quoted;

fn single_spot(quotes: Vec<Quote>) -> OptionChain {
    american_spot(100., vec![ExpiryQuotes::new(0.5, quotes)])
}

fn spot_screen<'a>(chain: &'a PreparedChain<'a>) -> Result<ScreenedCarry<'a>> {
    let screened = ParitySolver::new(&CarryConfig::default())
        .screen_american(chain, QuoteSelection::ContractDefault)?;
    screened.working.assert_consistent();
    Ok(screened)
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
    american_spot(spot, expiries)
}

fn assert_reference(data: &OptionChain, expected: Option<f64>) -> Result<()> {
    let chain = data.prepare()?;
    let carry_cfg = CarryConfig::default();
    for quote_selection in [All, OtmOnly] {
        let screened = ParitySolver::new(&carry_cfg).screen_american(&chain, quote_selection)?;
        screened.working.assert_consistent();
        assert_eq!(
            screened.working.spot_ref, expected,
            "{quote_selection:?} {data:?}"
        );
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
        let data = american_spot(spot, expiries.into());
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
    let mut rising = american_spot_chain_at_rate(&times[..1], 0., &[], 0.01);
    rising
        .expiries
        .extend(american_spot_chain_at_rate(&times[1..], 0., &[], 0.06).expiries);
    for data in [
        rising,
        american_spot_chain_at_rate(&times, 0., &[(0.05, 3.)], 0.04),
        american_spot_chain_at_rate(&times, 0.08, &[], 0.04),
        american_spot_chain_at_rate(&times, 0., &[], -0.02),
    ] {
        let carry_cfg = CarryConfig {
            allow_negative_rates: true,
            ..CarryConfig::default()
        };
        let chain = data.prepare()?;
        let screened = ParitySolver::new(&carry_cfg)
            .screen_american(&chain, QuoteSelection::ContractDefault)?;
        assert_eq!(screened.working.spot_ref, Some(100.), "{data:?}");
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
        let carry_cfg = CarryConfig {
            allow_negative_rates: negative,
            ..CarryConfig::default()
        };
        let book = ParitySolver::new(&carry_cfg)
            .screen_american(&chain, QuoteSelection::ContractDefault)?
            .working;
        assert_eq!(chain.rows[0].bid.unwrap().0, bid);
        let prices = |r: &Row| (r.bid.map(|p| p.0), r.ask.map(|p| p.0));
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
    let carry_cfg = CarryConfig::default();
    let solver = ParitySolver::new(&carry_cfg);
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
        let book = solver.screen_american(&chain, OtmOnly)?.working;
        assert_eq!(book.rows[2].bid.is_some(), survives);
        let margined = input(FuturesStyle, 0.01, quotes);
        let chain = margined.prepare()?;
        let unscreened = solver.estimate(&chain)?;
        let ScreenedCarry {
            working: book,
            carry,
            ..
        } = solver.screen_american(&chain, OtmOnly)?;
        assert_eq!(book.rows[2].bid.unwrap().0, 5.);
        assert_eq!(interpolate(&carry, 1.)?, interpolate(&unscreened, 1.)?);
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
    let run = |quotes| -> Result<Vec<_>> {
        let data = single_spot(quotes);
        let chain = data.prepare()?;
        let book = spot_screen(&chain)?.working;
        let mut rows: Vec<_> = book
            .rows
            .iter()
            .map(|r| (r.kind, r.strike, r.bid.map(|p| p.0), r.ask.map(|p| p.0)))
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
        let book = screened(data.prepare()?, &CarryConfig::default(), |_| true)?;
        assert!(book.rows[..2].iter().all(|r| r.ask.is_none() == (n == 2)));
        if n == 2 {
            assert!(book.rows[2..].iter().all(|r| r.raw_spread().is_some()));
        }
    }
    Ok(())
}

#[test]
fn one_sided_penny_asks_are_screened_without_dropping_paired_bids() -> Result<()> {
    let pricer = CALL_PILOT.expiry(0).unwrap().pricer();
    let mut base_quotes = paired_expiry(0.5, (88..=112).step_by(4).map(f64::from), |kind, k| {
        let v = pricer.price(kind, k).unwrap();
        quoted(kind, k, (v - 0.02).max(0.01), v + 0.02)
    })
    .quotes;
    // Legitimate far-OTM offer beyond live bids must survive screening.
    base_quotes.push(Quote::ask_only(Call, 145.0, 0.02));
    let clean_fit = crate::unfold(&single_spot(base_quotes.clone()))?;
    let clean_fwd = clean_fit.surface.expiry(0).unwrap().forward();

    // Inject two impossible one-sided penny asks inside the live bid wing.
    for k in [94., 102.] {
        base_quotes.push(Quote::ask_only(Call, k, 0.01));
    }
    for _ in 0..2 {
        let chain = single_spot(base_quotes.clone());
        base_quotes.reverse();
        let prepared = chain.prepare()?;
        let book = spot_screen(&prepared)?.working;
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
        let surface = audited(&chain)?;
        let forward = surface.expiry(0).unwrap().forward();
        approx::assert_abs_diff_eq!(forward, clean_fwd, epsilon = 0.05);
    }
    Ok(())
}

#[test]
fn extreme_scale_screening_preserves_bounds_and_avoids_chord_cancellation() -> Result<()> {
    // Screening thresholds must stay scale-invariant across [1e-295, 1e307]
    // without overflow or subnormal loss.
    let cfg = CarryConfig {
        allow_negative_rates: true,
        max_rate: 0.05,
    };
    let max_d = 0.5_f64.exp();
    for scale in [1e-295, 1e307] {
        let tick = 0.1 * scale;
        let k = scale;
        let width = 0.05 * scale;
        let slack = 4.0 * tick + width;
        let bound = 0.2 * scale + max_d * 0.02 * scale;
        for (bid, expected_dropped) in [(bound + 0.5 * slack, false), (bound + 1.5 * slack, true)] {
            let quotes = vec![
                Quote::call(k, bid, bid + width),
                Quote::ask_only(Call, k + 0.01 * scale, 0.2 * scale),
                Quote::ask_only(Call, k + 0.02 * scale, 0.2 * scale),
            ];
            let mut chain = OptionChain::new(
                ContractSpec::linear_futures(American, Upfront),
                tick,
                vec![ExpiryQuotes::new(10.0, quotes)],
            );
            chain.expiries[0].public_forward = Some(scale);
            let book = screened(chain.prepare()?, &cfg, |_| true)?;
            let dropped = book
                .rows
                .iter()
                .find(|r| r.strike == k)
                .unwrap()
                .bid
                .is_none();
            assert_eq!(
                dropped, expected_dropped,
                "bid screen scale={scale:e} bid={bid:e}"
            );
        }

        let rich_bid = 1.2 * scale;
        let lower_bound = rich_bid - max_d * 0.02 * scale;
        for (ask, expected_dropped) in [(lower_bound, false), (0.1 * scale, true)] {
            let quotes = vec![
                Quote::ask_only(Call, k, ask),
                Quote::call(k - 0.01 * scale, rich_bid, rich_bid + tick),
                Quote::call(k - 0.02 * scale, rich_bid, rich_bid + tick),
            ];
            let mut chain = OptionChain::new(
                ContractSpec::linear_futures(American, Upfront),
                tick,
                vec![ExpiryQuotes::new(10.0, quotes)],
            );
            chain.expiries[0].public_forward = Some(scale);
            let book = screened(chain.prepare()?, &cfg, |_| true)?;
            let dropped = book
                .rows
                .iter()
                .find(|r| r.strike == k)
                .unwrap()
                .ask
                .is_none();
            assert_eq!(
                dropped, expected_dropped,
                "ask screen scale={scale:e} ask={ask:e}"
            );
        }
    }

    // Wide-span chord: a = 1e-200, k = 2e-200, b = 1e200 with asks p = 1e-200, q = 1e200
    // has true chord value 2e-200. Naive `(k - a) / (b - a)` underflows to 0.0, giving
    // a spurious chord of 1e-200 that would falsely reject a valid bid at 1.5e-200.
    let valid_bid = Quote::put(2e-200, 1.5e-200, 1.51e-200);
    let left = Quote::ask_only(Put, 1e-200, 1e-200);
    let right = Quote::ask_only(Put, 1e200, 1e200);
    let chain = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        1e-203,
        vec![ExpiryQuotes::new(1.0, vec![left, valid_bid, right])],
    );
    let book = screened(chain.prepare()?, &CarryConfig::default(), |_| true)?;
    let surviving = book
        .rows
        .iter()
        .find(|r| r.strike == 2e-200)
        .unwrap()
        .bid
        .is_some();
    assert!(surviving, "valid bid falsely dropped by underflowing chord");

    // Near-right-endpoint chord with p >> q: a = 1e-20, k = 1 - 2^-53, b = 1, p = 2^53, q = 0.5
    // has true chord value 1.5. Subtraction `q - p` loses `q`, giving 1.0 and falsely dropping bid
    // = 1.4.
    let near_b = 1.0 - 0.5 * f64::EPSILON;
    let p_huge = (1_u64 << 53) as f64;
    let chain = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        0.01,
        vec![ExpiryQuotes::new(
            1.0,
            vec![
                Quote::ask_only(Call, 1e-20, p_huge),
                Quote::call(near_b, 1.4, 1.41),
                Quote::ask_only(Call, 1.0, 0.5),
            ],
        )],
    );
    let book = screened(chain.prepare()?, &CarryConfig::default(), |_| true)?;
    let surviving = book
        .rows
        .iter()
        .find(|r| r.strike == near_b)
        .unwrap()
        .bid
        .is_some();
    assert!(
        surviving,
        "valid bid near right endpoint falsely dropped by chord cancellation"
    );
    Ok(())
}
