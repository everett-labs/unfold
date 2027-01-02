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

//! Direct American spot and futures joint-fit integration tests.

use std::array;
use std::mem;

use tests_integration::adaptive_modes;
use tests_integration::american_upfront_expiry;
use tests_integration::assert_audit_passed;
use tests_integration::assert_close;
use tests_integration::audited_fit;
use tests_integration::audited_surface;
use tests_integration::density_peaks;
use tests_integration::fit_selected;
use tests_integration::published_expiry;
use tests_integration::quote_side;
use tests_integration::reference_american_spot;
use tests_integration::reference_call;
use tests_integration::retained_pairs;
use tests_integration::shift_quote;
use tests_integration::shifted_quotes;
use tests_integration::spot::DT;
use tests_integration::spot::RATE;
use tests_integration::spot::spot_book;
use unfold_core::ContractSpec;
use unfold_core::Engine;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::American;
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
use unfold_core::QuoteSelection::All;
use unfold_core::QuoteSelection::ContractDefault;
use unfold_core::QuoteSelection::OtmOnly;
use unfold_core::Result;
use unfold_core::audit_surface;
use unfold_core::score_quotes;
use unfold_core::unfold;
use unfold_core::unfold_with;

const DAILY: ContractSpec = ContractSpec::linear_futures(American, FuturesStyle);
const UPFRONT: ContractSpec = ContractSpec::linear_futures(American, Upfront);

fn expiry((id, level, r): (&str, f64, f64), steps: usize) -> ExpiryQuotes {
    american_upfront_expiry(id, level, r, steps, 0.09, 0.03, 0.)
}

fn published(spec: ContractSpec, tick: f64, quotes: Vec<Quote>) -> OptionChain {
    let expiry = published_expiry(0.25, 100., None, quotes);
    OptionChain::new(spec, tick, vec![expiry])
}

fn upfront(rate: f64, middle: (&str, f64, f64)) -> OptionChain {
    let outer = ("A", 100., rate);
    let expiries = vec![expiry(outer, 200), expiry(middle, 300), expiry(outer, 400)];
    OptionChain::new(UPFRONT, 0.01, expiries)
}

#[test]
fn four_year_discount_error_costs_at_most_one_tick_at_the_outer_strikes() -> Result<()> {
    let chain = OptionChain::new(UPFRONT, 0.01, vec![expiry(("A", 100., 0.03), 4 * 800)]);
    let fit = unfold(&chain)?;
    let d = fit.surface.expiry(0).unwrap().discount_factor().unwrap();
    assert_close(d, (-0.03_f64 * 4.).exp(), chain.tick / 16.);
    Ok(())
}

fn rescored_fit(chain: &OptionChain) -> Result<Fit> {
    let fit = audited_fit(chain)?;
    let fresh = score_quotes(&fit.surface, chain, 1e-4)?;
    assert_eq!(fit.diagnostics.quote_fit, fresh);
    Ok(fit)
}

#[test]
fn interleaved_deliveries_recover_carry_and_prices_in_either_quote_order() -> Result<()> {
    let mut chain = upfront(0.03, ("B", 120., 0.03));
    let original = rescored_fit(&chain)?;
    let calendar = original.audit.unwrap().calendar.unwrap();
    assert_eq!((calendar.checked_pairs, calendar.skipped_pairs), (1, 2));
    let score = original.diagnostics.quote_fit;
    assert!(score.inside_spread_pct >= 95. && score.within_one_tick_pct >= 99.);
    for e in &mut chain.expiries {
        e.quotes.reverse();
    }
    let reversed = rescored_fit(&chain)?;
    for (j, level) in [100., 120., 100.].into_iter().enumerate() {
        let a = original.surface.expiry(j).unwrap();
        let b = reversed.surface.expiry(j).unwrap();
        assert_close(a.forward(), level, chain.tick);
        assert_close(a.forward(), b.forward(), 1e-7);
        let d = a.discount_factor().unwrap();
        let expected = (-0.03 * chain.expiries[j].maturity).exp();
        assert_close(d, b.discount_factor().unwrap(), 1e-7);
        for q in &chain.expiries[j].quotes {
            assert!(((d - expected) * (level - q.strike)).abs() <= chain.tick);
            let sign = if q.kind == Call { 1. } else { -1. };
            let price = a.price(q.kind, q.strike)?;
            assert!(price >= (sign * (a.forward() - q.strike)).max(0.) - 1e-10);
            assert_close(price, b.price(q.kind, q.strike)?, 1e-6);
        }
    }
    Ok(())
}

#[test]
fn parity_moves_shared_forward_with_a_published_calls_only_expiry() -> Result<()> {
    let mut near = ExpiryQuotes::new(0.25, vec![]);
    let mut far = ExpiryQuotes::new(0.375, vec![]);
    far.public_forward = Some(100.08);
    for e in [&mut near, &mut far] {
        e.delivery = Some("A".into());
        for k in (90..=110).step_by(2).map(f64::from) {
            let call = 100. * reference_call(k / 100., 0.04 * e.maturity);
            e.quotes.push(Quote::call(k, call - 0.05, call + 0.05));
            if e.public_forward.is_none() {
                let put = call + k - 100.;
                e.quotes.push(Quote::put(k, put - 0.05, put + 0.05));
            }
        }
    }
    let chain = OptionChain::new(UPFRONT, 0.01, vec![near, far]);
    let surface = audited_surface(&chain)?;
    let carry = surface.carry();
    let f = carry.forwards();
    assert_close(f[0], 100., 2. * chain.tick);
    assert_eq!(f[0], f[1]);
    let d = carry.discount_factors().unwrap();
    assert!(1. >= d[0] && d[0] >= d[1] && d[1] >= (-0.06_f64 * 0.375).exp());
    Ok(())
}

#[test]
fn negative_rates_require_opt_in_with_one_or_multiple_deliveries() -> Result<()> {
    for (rate, id, level) in [(-0.03, "A", 100.), (0.03, "B", 120.)] {
        let chain = upfront(rate, (id, level, -0.03));
        for allowed in [false, true] {
            let mut cfg = FitConfig::default();
            cfg.carry.allow_negative_rates = allowed;
            let fit = unfold_with(&chain, &cfg)?;
            assert_audit_passed(&fit);
            let d = fit.surface.carry().discount_factors().unwrap();
            for (&discount, r) in d.iter().zip([rate, -0.03, rate]) {
                assert_eq!(discount > 1., allowed && r < 0.);
            }
            if !allowed {
                assert!(d.is_sorted_by(|a, b| a >= b));
            }
        }
    }
    Ok(())
}

#[test]
fn negative_rates_preserve_steep_verticals_and_screen_an_impossible_bid() -> Result<()> {
    // With negative rates, waiting until expiry dominates early exercise.
    let discount = 1.10;
    let tick = 0.01;
    let prices = |k| {
        let call = discount * 100. * reference_call(k / 100., 0.01);
        [call, call + discount * (k - 100.)]
    };
    let strikes = (80..=120).step_by(5).map(f64::from);
    let mut cfg = FitConfig::default();
    cfg.carry.allow_negative_rates = true;
    // C80 exceeds both C85 + 5 and C90 + 10. Raising the opposite wing's
    // outer put by two points violates even the discounted vertical bound.
    for (shift, expected) in [(0., 9), (2., 8)] {
        let mut quotes = vec![];
        for k in strikes.clone() {
            let [call, put] = prices(k);
            let put = if k == 120. { put + shift } else { put };
            quotes.push(Quote::call(k, call - tick, call + tick));
            quotes.push(Quote::put(k, put - tick, put + tick));
        }
        let chain = OptionChain::new(UPFRONT, tick, vec![ExpiryQuotes::new(2., quotes)]);
        let fit = unfold_with(&chain, &cfg)?;
        let slice = fit.surface.expiry(0).unwrap();
        assert_eq!(retained_pairs(slice), expected);
        for k in strikes.clone() {
            for (kind, price) in [Call, Put].into_iter().zip(prices(k)) {
                assert_close(slice.price(kind, k)?, price, tick);
            }
        }
    }
    Ok(())
}

#[test]
fn bounded_left_tail_respects_put_asks_through_the_first_live_bid() -> Result<()> {
    // #147. A shifted lognormal with floor 75 has a narrower left wing than ATM.
    let tick = 0.05;
    let chain = published(DAILY, tick, shifted_quotes(75., 0.9, tick));
    let surface = audited_surface(&chain)?;
    let front = surface.expiry(0).unwrap();
    let puts = &chain.expiries[0].quotes;
    let first = puts.iter().position(|q| q.bid.is_some()).unwrap();
    assert!(first > 0 && puts[first].kind == Put);
    let (last, atm) = (&puts[first - 1], front.total_variance(100.)?.unwrap());
    let flat = 100. * reference_call(last.strike / 100., atm) + last.strike - 100.;
    assert!(flat > last.ask.unwrap());
    for q in &puts[..=first] {
        assert!(front.price(Put, q.strike)? <= q.ask.unwrap(), "{q:?}");
    }
    Ok(())
}

fn skewed(left_vol: f64) -> OptionChain {
    let expiry = |t| {
        let mut quotes = vec![];
        for k in (50..=140).step_by(3).map(f64::from) {
            let call = 13. * reference_call(k / 65., left_vol * left_vol * t)
                + 87. * reference_call(k / 108.75, 0.18 * 0.18 * t);
            let put = call + k - 100.;
            let w = 0.01 + 0.01 * call.min(put);
            quotes.push(Quote::call(k, call - w, call + w));
            quotes.push(Quote::put(k, put - w, put + w));
        }
        let mut e = ExpiryQuotes::new(t, quotes);
        e.delivery = Some("A".into());
        e
    };
    OptionChain::new(DAILY, 0.01, vec![expiry(0.5), expiry(0.75)])
}

#[test]
fn anchoring_recovers_missing_put_prices() -> Result<()> {
    let mut cfg = FitConfig::default();
    cfg.spline.anchor_weight = 1e4;
    let engine = Engine::new(cfg)?;
    let price = |fit: &Fit| fit.surface.expiry(0).unwrap().price(Put, 65.);
    let mut chain = skewed(0.45);
    chain.expiries[0].quotes.retain(|q| q.strike >= 86.);
    let anchored_prices = |left_vol| -> Result<_> {
        let anchor = engine.fit(&skewed(left_vol))?;
        let anchored = engine.fit_anchored(&chain, &anchor.surface)?;
        assert_audit_passed(&anchored);
        Ok((price(&anchor)?, price(&anchored)?))
    };
    let (low_target, low) = anchored_prices(0.35)?;
    let (high_target, high) = anchored_prices(0.55)?;
    assert!(high > low + 2. * chain.tick, "{high} vs {low}");
    assert!((low - low_target).abs() < (low - high_target).abs());
    assert!((high - high_target).abs() < (high - low_target).abs());
    Ok(())
}

fn swap_front_quotes(chain: &mut OptionChain) {
    let (front, later) = chain.expiries.split_at_mut(1);
    mem::swap(&mut front[0].quotes, &mut later[0].quotes);
}

#[test]
fn calendar_refinements_are_optional() -> Result<()> {
    let mut chain = skewed(0.45);
    swap_front_quotes(&mut chain);
    let mut cfg = FitConfig::default();
    let tol = 1e-7;
    let default_limit = cfg.spline.max_cal_refinements;
    for limit in [0, default_limit] {
        cfg.spline.max_cal_refinements = limit;
        let fit = unfold_with(&chain, &cfg)?;
        let score = fit.diagnostics.quote_fit;
        assert!(score.n_evaluated_quotes > 0 && score.mean_outside_ticks.is_finite());
        for expiry in fit.surface.expiries() {
            assert!(expiry.price(Call, expiry.forward())?.is_finite());
        }
        let audit = audit_surface(&fit.surface, Some(&chain), tol, 0.)?;
        let calendar = audit.calendar.unwrap();
        assert_eq!(calendar.checked_pairs, 1);
        let violation = calendar.max_violation.unwrap();
        assert!(violation.is_finite());
        assert_eq!(calendar.passed, Some(violation <= tol));
        if limit == default_limit {
            assert!(violation <= tol);
        }
    }
    Ok(())
}

#[test]
fn one_pass_cannot_certify_convergence() -> Result<()> {
    let chain = skewed(0.45);
    assert_insufficient_budget(&chain, &mut FitConfig::default(), &[1]);
    unfold(&chain)?;
    Ok(())
}

// Measure discount drift as a price change at the outermost strike.
#[track_caller]
fn assert_stable(
    a: Expiry<'_>,
    b: Expiry<'_>,
    contracts: impl Iterator<Item = (OptionKind, f64)>,
    tol: f64,
) -> Result<()> {
    assert_close(a.forward(), b.forward(), tol);
    let drift = a.discount_factor().unwrap() - b.discount_factor().unwrap();
    assert!(drift.abs() * 16. <= tol, "discount drift {drift}");
    for (kind, k) in contracts {
        let delta = b.price(kind, k)? - a.price(kind, k)?;
        assert!(delta.abs() <= tol, "{kind:?} at {k} moved by {delta}");
    }
    Ok(())
}

fn check_stability(clean: &Fit, changed: &Fit, excluded: &[f64], tol: f64) -> Result<()> {
    // Include the entire initial grid even when screening removed a quote.
    let grid = (84..=116)
        .step_by(2)
        .map(f64::from)
        .flat_map(|k| [(Call, k), (Put, k)])
        .filter(|(kind, k)| *kind != Call || !excluded.contains(k));
    let a = clean.surface.expiry(0).unwrap();
    assert_stable(a, changed.surface.expiry(0).unwrap(), grid, tol)
}

fn single_upfront() -> OptionChain {
    OptionChain::new(UPFRONT, 0.01, vec![expiry(("A", 100., 0.03), 400)])
}

fn quote_index(chain: &OptionChain, kind: OptionKind, strike: f64) -> usize {
    let matches = |q: &Quote| q.kind == kind && q.strike == strike;
    chain.expiries[0].quotes.iter().position(matches).unwrap()
}

fn shifted_calls(chain: &OptionChain, strikes: &[f64], shift: f64, bid_only: bool) -> OptionChain {
    let mut changed = chain.clone();
    for &k in strikes {
        let q = &mut changed.expiries[0].quotes[quote_index(chain, Call, k)];
        q.bid = Some(q.bid.unwrap() + shift);
        q.ask = (!bid_only).then(|| q.ask.unwrap() + shift);
    }
    changed
}

// The fixture has equally spaced strikes. Check the shifted asks, including
// any shifted neighbor, before allowing either bid screen any tolerance.
fn assert_below_bounds(chain: &OptionChain, kind: OptionKind, strikes: &[f64]) {
    let quotes = &chain.expiries[0].quotes;
    let sign = if kind == Call { 1. } else { -1. };
    let leg = |k| &quotes[quote_index(chain, kind, k)];
    for &k in strikes {
        let bid = leg(k).bid.unwrap();
        let chord = (leg(k - 2.).ask.unwrap() + leg(k + 2.).ask.unwrap()) / 2.;
        assert!(bid < chord, "{kind:?} {k} bid {bid} reaches chord {chord}");
        // Unit slope gives the tightest vertical bound. Check every ask,
        // even though screening needs two independent violations.
        for q in quotes.iter().filter(|q| q.kind == kind && q.strike != k) {
            let gap = sign * (q.strike - k);
            let bound = q.ask.unwrap() + gap.max(0.);
            assert!(bid < bound, "{kind:?} {k} bid {bid} vs {q:?}");
        }
    }
}

#[test]
fn upfront_rich_calls_leave_carry_and_neighbors_intact() -> Result<()> {
    let chain = single_upfront();
    for selection in [ContractDefault, All] {
        let clean = fit_selected(&chain, selection)?;
        let check = |changed: &OptionChain, strikes: &[f64]| {
            let fit = fit_selected(changed, selection)?;
            check_stability(&clean, &fit, strikes, chain.tick)
        };
        for strikes in [&[98.][..], &[98., 100.]] {
            let changed = shifted_calls(&chain, strikes, 0.15, false);
            assert_below_bounds(&changed, Call, strikes);
            check(&changed, strikes)?;
            check(&shifted_calls(&chain, strikes, 1., false), strikes)?;
        }
        for bid_only in [true, false] {
            check(&shifted_calls(&chain, &[86.], 1., bid_only), &[86.])?;
        }
    }
    Ok(())
}

#[test]
fn upfront_unpaired_itm_call_moves_the_fit_only_when_consistent_with_neighbors() -> Result<()> {
    // Only a consistent shift inside 3% ITM should move the fit.
    let unpaired = |k| {
        let mut chain = single_upfront();
        chain.expiries[0]
            .quotes
            .retain(|q| q.kind != Put || q.strike != k);
        chain
    };
    let near = unpaired(98.);
    let deep = unpaired(96.);
    let stale = shifted_calls(&near, &[98.], 0.15, false);
    assert_below_bounds(&stale, Call, &[98.]);
    for selection in [ContractDefault, All] {
        let fit = |book: &OptionChain| fit_selected(book, selection);
        let clean = fit(&near)?;
        let valid = fit(&shifted_calls(&near, &[98.], 0.06, false))?;
        let price = |f: &Fit| f.surface.expiry(0).unwrap().price(Call, 98.);
        assert!(price(&valid)? > price(&clean)? + near.tick, "{selection:?}");
        for changed in [&stale, &shifted_calls(&near, &[98.], 1., false)] {
            check_stability(&clean, &fit(changed)?, &[98.], near.tick)?;
        }
        let shifted = shifted_calls(&deep, &[96.], 0.06, false);
        check_stability(&fit(&deep)?, &fit(&shifted)?, &[], deep.tick)?;
    }
    Ok(())
}

#[test]
fn screening_the_only_otm_bid_matches_ask_only_in_either_quote_order() -> Result<()> {
    let mut manual = single_upfront();
    let expiry = &mut manual.expiries[0];
    expiry.public_forward = Some(100.);
    expiry.quotes.retain(|q| match q.kind {
        Call => q.strike < 100.,
        Put => q.strike > 106.,
    });
    let itm_count = expiry.quotes.len();
    for (k, ask) in [(102., 2.), (104., 1.5), (106., 4.01)] {
        expiry.quotes.push(Quote::ask_only(Call, k, ask));
    }
    let mut chain = manual.clone();
    let baseline = unfold(&manual)?;
    chain.expiries[0].quotes.last_mut().unwrap().bid = Some(4.);
    for _ in 0..2 {
        let fit = rescored_fit(&chain)?;
        assert_eq!(fit.diagnostics.quote_fit.n_evaluated_quotes, itm_count + 1);
        // After screening, the default must still admit the ITM spreads.
        let manual_score = score_quotes(&fit.surface, &manual, 0.)?;
        assert_eq!(manual_score.n_evaluated_quotes, itm_count);
        check_stability(&baseline, &fit, &[], 1e-7)?;
        chain.expiries[0].quotes.reverse();
    }
    Ok(())
}

#[test]
fn upfront_otm_only_ignores_extra_unpaired_itm_strikes() -> Result<()> {
    let clean = single_upfront();
    let stale = shifted_calls(&clean, &[86.], 1., false);

    // Excluded quotes must neither set the tick nor undo bid screening on the second pass.
    for mut chain in [clean, stale] {
        let baseline = fit_selected(&chain, OtmOnly)?;
        let quotes = &mut chain.expiries[0].quotes;
        for offset in (3..=17).step_by(2).map(f64::from) {
            let bid = offset + 3.;
            let mut call = Quote::call(100. - offset, bid, bid + 0.01);
            call.tick = Some(1e-6);
            quotes.extend([call, Quote::put(100. + offset, bid, bid + 0.01)]);
        }
        quotes.push(Quote::bid_only(Call, 80., 22.));
        check_stability(&baseline, &fit_selected(&chain, OtmOnly)?, &[], 1e-7)?;
    }
    Ok(())
}

#[test]
fn otm_only_rescreens_bids_after_each_pair_breaks() -> Result<()> {
    let price = |mut quotes: Vec<Quote>, c101| {
        quotes.extend([
            Quote::ask_only(Call, 96., 6.),
            Quote::put(96., 1.9, 2.),
            c101,
            Quote::ask_only(Call, 103., 2.5),
        ]);
        let fit = fit_selected(&published(UPFRONT, 0.01, quotes), OtmOnly)?;
        fit.surface.expiry(0).unwrap().price(Call, 101.)
    };
    // C98 loses its bid on the pair-only pass, even without extra unpaired rows.
    let mut paired = vec![
        Quote::call(98., 10., 10.01),
        Quote::ask_only(Put, 98., 3.),
        Quote::ask_only(Put, 101., 5.),
        Quote::ask_only(Put, 103., 5.5),
    ];
    let call = || Quote::call(101., 4., 4.01);
    let baseline = price(paired.clone(), call())?;
    paired.push(Quote::bid_only(Call, 80., 22.));
    assert_close(baseline, price(paired, call())?, 1e-7);

    // P97 exposes P98 only on the next pass. Losing its pair excludes C98,
    // exposing C101 above the chord between C96 and C103.
    let later = vec![
        Quote::ask_only(Call, 98., 10.),
        Quote::put(98., 10., 10.01),
        Quote::ask_only(Put, 97., 3.),
    ];
    let manual = price(later.clone(), Quote::ask_only(Call, 101., 4.01))?;
    assert_close(manual, price(later, call())?, 1e-7);
    Ok(())
}

#[test]
fn daily_otm_only_excludes_a_one_sided_itm_leg_at_a_live_strike() -> Result<()> {
    let quotes = vec![
        Quote::call(100., 3.95, 4.05),
        Quote::call(104., 2.25, 2.35),
        Quote::call(108., 1.15, 1.25),
    ];
    let mut chain = published(DAILY, 0.01, quotes);
    let baseline = fit_selected(&chain, OtmOnly)?;
    // This ask would cap the 104 call far below its bid if admitted via parity.
    let mut put = Quote::ask_only(Put, 104., 4.1);
    put.tick = Some(1e-6);
    chain.expiries[0].quotes.push(put);
    let changed = fit_selected(&chain, OtmOnly)?;
    let a = baseline.surface.expiry(0).unwrap();
    let b = changed.surface.expiry(0).unwrap();
    assert_close(a.forward(), b.forward(), 1e-7);
    assert!(b.price(Call, 104.)? >= 2.25 - chain.tick);
    for k in [100., 104., 108.] {
        assert_close(a.price(Call, k)?, b.price(Call, k)?, 1e-7);
    }
    Ok(())
}

const PAYMENTS: [(usize, f64); 2] = [(150, 2.), (350, 1.25)];

fn check_spot(
    input: &OptionChain,
    fit: &Fit,
    payments: &[(usize, f64)],
    yield_rate: f64,
) -> Result<()> {
    assert_audit_passed(fit);
    let audit = fit.audit.as_ref().unwrap();
    let american = audit.american_calendar.as_ref().unwrap();
    let expiries = &input.expiries;
    let pairs = expiries.len() - 1;
    assert_eq!(audit.calendar.unwrap().checked_pairs, pairs);
    assert_eq!(american.checked_pairs, pairs);
    assert_eq!(american.passed, Some(true));
    let carry = fit.surface.carry();
    let tick = input.tick;
    assert_close(carry.spot().unwrap(), 100., tick);
    let events = carry.dividends().unwrap();
    assert_eq!(events.len(), payments.len());
    let pv = |n: usize, amount: f64| amount * (-RATE * n as f64 * DT).exp();
    for (event, &(n, cash)) in events.iter().zip(payments) {
        let j = expiries.partition_point(|e| e.maturity < n as f64 * DT);
        assert_eq!(event.earliest, expiries[j - 1].maturity);
        assert_eq!(event.latest, expiries[j].maturity);
        assert_close(event.present_value, pv(n, cash), 5. * tick);
        assert_close(event.estimated_cash, cash, 5. * tick);
    }
    // Discount errors cost 16 times as much at the outer strikes.
    let (f_ticks, d_ticks) = if payments.is_empty() {
        (1., 1.)
    } else {
        (5., 8.)
    };
    for (j, e) in expiries.iter().enumerate() {
        let slice = fit.surface.expiry(j).unwrap();
        let t = e.maturity;
        let d = (-RATE * t).exp();
        let paid = payments.iter().filter(|&&(n, _)| n as f64 * DT < t);
        let cash = paid.map(|&(n, amount)| pv(n, amount)).sum::<f64>();
        let f = (100. * (-yield_rate * t).exp() - cash) / d;
        assert_close(slice.forward(), f, f_ticks * tick);
        let drift = (slice.discount_factor().unwrap() - d).abs();
        assert!(drift * 16. <= d_ticks * tick, "expiry {j}: drift {drift}");
        for q in &e.quotes {
            let price = slice.price(q.kind, q.strike)?;
            assert!(
                q.bid.is_none_or(|b| price >= b - tick) && price <= q.ask.unwrap() + tick,
                "{j} {q:?} {price}"
            );
        }
    }
    Ok(())
}

fn same_spot_prices(input: &OptionChain, first: &Fit, second: &Fit, tol: f64) -> Result<()> {
    let (a, b) = (&first.surface, &second.surface);
    assert_close(a.carry().spot().unwrap(), b.carry().spot().unwrap(), tol);
    for (j, e) in input.expiries.iter().enumerate() {
        let contracts = e.quotes.iter().map(|q| (q.kind, q.strike));
        assert_stable(a.expiry(j).unwrap(), b.expiry(j).unwrap(), contracts, tol)?;
    }
    Ok(())
}

#[test]
fn spot_recovers_distinct_payments_in_either_order() -> Result<()> {
    for payments in [&PAYMENTS[..1], &PAYMENTS[..]] {
        let chain = spot_book(&[100, 200, 300, 400, 500], payments, 0.);
        let fit = unfold(&chain)?;
        check_spot(&chain, &fit, payments, 0.)?;
        let mut reversed = chain.clone();
        reversed.expiries.reverse();
        for e in &mut reversed.expiries {
            e.quotes.reverse();
        }
        let other = unfold(&reversed)?;
        check_spot(&chain, &other, payments, 0.)?;
        same_spot_prices(&chain, &fit, &other, 1e-6)?;
    }
    Ok(())
}

#[test]
fn spot_chain_with_an_early_dividend_converges_within_the_default_budget() -> Result<()> {
    // Calls at all eight later expiries can exercise just before the same payment.
    let steps: [usize; 10] = array::from_fn(|i| (i + 1) * 40);
    let payments = [(100, 2.)];
    let chain = spot_book(&steps, &payments, 0.);
    check_spot(&chain, &unfold(&chain)?, &payments, 0.)
}

#[test]
fn spot_discount_reversals_settle_while_refitting_cash() -> Result<()> {
    let payments = [(200, 1.)];
    let mut chain = spot_book(&[150, 250, 350], &payments, 0.);
    chain.spot_ref = Some(100.);
    check_spot(&chain, &unfold(&chain)?, &payments, 0.)
}

#[test]
fn spot_rich_wings_cannot_turn_yield_into_cash() -> Result<()> {
    let chain = spot_book(&[100, 200, 300, 400], &[], 0.02);
    let clean = unfold(&chain)?;
    check_spot(&chain, &clean, &[], 0.02)?;
    let mut stale = chain.clone();
    for e in &mut stale.expiries {
        e.quotes
            .extend([Quote::call(80., 24., 24.01), Quote::put(120., 24., 24.01)]);
    }
    let fit = unfold(&stale)?;
    check_spot(&chain, &fit, &[], 0.02)?;
    same_spot_prices(&chain, &clean, &fit, chain.tick)
}

#[test]
fn spot_local_outliers_preserve_the_opposite_leg_and_neighbours() -> Result<()> {
    let chain = spot_book(&[40, 200], &[], 0.);
    for policy in [ContractDefault, All] {
        let clean = fit_selected(&chain, policy)?;
        check_spot(&chain, &clean, &[], 0.)?;
        let mut impossible = chain.clone();
        impossible.expiries[0]
            .quotes
            .push(Quote::call(120., 2., 2.02));
        let range = |fit: &Fit| fit.surface.expiry(0).unwrap().quoted_strike_range();
        let screened = fit_selected(&impossible, policy)?;
        assert_eq!(range(&screened), Some((84., 120.)));
        same_spot_prices(&chain, &clean, &screened, chain.tick / 5.)?;

        let mut cases = vec![(Call, &[100.][..]), (Put, &[100.][..])];
        if policy == ContractDefault {
            cases.push((Call, &[98., 100.]));
        }
        for (kind, strikes) in cases {
            let mut changed = chain.clone();
            for &k in strikes {
                shift_quote(&mut changed.expiries[0], kind, k, 0.15);
            }
            assert_below_bounds(&changed, kind, strikes);
            let fit = fit_selected(&changed, policy)?;
            assert_eq!(range(&fit), Some((84., 116.)));
            if strikes.len() == 1 {
                check_spot(&chain, &fit, &[], 0.)?;
                same_spot_prices(&chain, &clean, &fit, chain.tick / 5.)?;
            } else {
                same_spot_prices(&chain, &clean, &fit, 2. * chain.tick)?;
            }
            changed.expiries[0].quotes.reverse();
            let reversed = fit_selected(&changed, policy)?;
            same_spot_prices(&chain, &fit, &reversed, 1e-6)?;
        }
    }
    Ok(())
}

#[test]
fn spot_steep_front_passes_both_calendars() -> Result<()> {
    let mut chain = spot_book(&[2, 4, 200], &[], 0.);
    check_spot(&chain, &unfold(&chain)?, &[], 0.)?;
    swap_front_quotes(&mut chain);
    let fit = audited_fit(&chain)?;
    let american = fit.audit.unwrap().american_calendar.unwrap();
    assert_eq!(american.checked_pairs, 2);
    assert_eq!(american.passed, Some(true));
    Ok(())
}

fn assert_insufficient_budget(chain: &OptionChain, cfg: &mut FitConfig, limits: &[usize]) {
    for &limit in limits {
        cfg.american.max_iterations = limit;
        let err = unfold_with(chain, cfg).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::SolverFailure, "limit {limit}");
    }
}

#[test]
fn spot_budget_must_allow_convergence() -> Result<()> {
    for (payments, yield_rate) in [(&[][..], 0.02), (&PAYMENTS[..1], 0.)] {
        let chain = spot_book(&[100, 200, 300], payments, yield_rate);
        let mut cfg = FitConfig::default();
        let passes = unfold(&chain)?.diagnostics.american_iterations;
        assert_insufficient_budget(&chain, &mut cfg, &[1, passes - 1]);
        cfg.american.max_iterations = passes;
        check_spot(&chain, &unfold_with(&chain, &cfg)?, payments, yield_rate)?;
    }
    // With loose tolerance two passes can select the cash window. That
    // preliminary result must never escape when the refit cannot finish.
    let chain = spot_book(&[100, 200, 300], &PAYMENTS[..1], 0.);
    let mut cfg = FitConfig::default();
    cfg.american.tolerance_ticks = f64::MAX;
    assert_insufficient_budget(&chain, &mut cfg, &[2, 3]);
    cfg.american.max_iterations = 4;
    let fit = unfold_with(&chain, &cfg)?;
    assert_eq!(fit.surface.carry().dividends().unwrap().len(), 1);
    Ok(())
}

#[test]
fn spot_otm_only_excludes_active_unpaired_itm_quotes() -> Result<()> {
    let mut clean = spot_book(&[200, 400], &[], 0.);
    // The outer call extends the scored range. Both near-ATM legs can
    // independently move the smile when admitted.
    let mut decoys = vec![Quote::call(82., 20., 20.01)];
    let active = [(Call, 100.), (Put, 102.)];
    for (kind, k) in active {
        shift_quote(&mut clean.expiries[0], kind, k, 0.04);
        let i = quote_index(&clean, kind, k);
        decoys.push(clean.expiries[0].quotes.remove(i));
    }
    clean.expiries[0]
        .quotes
        .retain(|q| ![100., 102.].contains(&q.strike));
    let mut changed = clean.clone();
    changed.expiries[0].quotes.extend(decoys);
    let pairs = 15 + 17;
    for (policy, count, lo) in [(OtmOnly, pairs, 84.), (All, 2 * pairs + 3, 82.)] {
        let baseline = fit_selected(&clean, policy)?;
        let fit = fit_selected(&changed, policy)?;
        let a = baseline.surface.expiry(0).unwrap();
        let b = fit.surface.expiry(0).unwrap();
        assert_eq!(fit.diagnostics.quote_fit.n_evaluated_quotes, count);
        let fresh = score_quotes(&fit.surface, &changed, 0.)?;
        assert_eq!(fresh.n_evaluated_quotes, count);
        assert_eq!(b.quoted_strike_range(), Some((lo, 116.)));
        if policy == OtmOnly {
            assert_eq!(baseline.surface.to_snapshot(), fit.surface.to_snapshot());
        } else {
            for (kind, k) in active {
                let diff = b.price(kind, k)? - a.price(kind, k)?;
                assert!(diff > clean.tick, "{kind:?} diff {diff}");
            }
        }
    }
    Ok(())
}

fn assert_single_peak(e: Expiry<'_>, start: f64, span: f64) {
    let grid: Vec<_> = (0..=200)
        .map(|i| start + span * f64::from(i) / 200.)
        .collect();
    let pdf = e.distribution().densities(&grid);
    assert_eq!(density_peaks(&pdf, 1e-4), 1);
    let width = e.atm_total_variance().unwrap().sqrt();
    assert_eq!(adaptive_modes(e.distribution().normalized(), width), 1);
}

#[test]
fn upfront_futures_tight_otm_resists_wide_and_unpaired_deep_itm_skew() -> Result<()> {
    // Keep the four-tick ATM and OTM quotes. Remove OTM legs at 90 and 110
    // and shift the remaining deep-ITM legs up by 0.80. Other ITM quotes
    // span 500 ticks and have midpoints biased upward by 2.40.
    let base = single_upfront();
    let tick = base.tick;
    let mut quotes = vec![];
    for q in &base.expiries[0].quotes {
        let Some(bid) = q.bid else {
            quotes.push(q.clone());
            continue;
        };
        let mid = bid.midpoint(q.ask.unwrap());
        let k = q.strike;
        let unpaired = k == 90. || k == 110.;
        let otm = if q.kind == Call { k > 100. } else { k < 100. };
        let (bid, ask) = if k == 100. {
            (mid - 2. * tick, mid + 2. * tick)
        } else if otm {
            if unpaired {
                continue;
            }
            ((mid - 2. * tick).max(tick), mid + 2. * tick)
        } else if unpaired {
            let rich = mid + 0.80;
            (rich - 0.02, rich + 0.02)
        } else {
            let lo = (mid - 0.10).max(tick);
            (lo, lo + 5.)
        };
        quotes.push(quote_side(q.kind, k, Some(bid), Some(ask)));
    }
    let chain = OptionChain::new(UPFRONT, tick, vec![ExpiryQuotes::new(0.5, quotes)]);
    let surface = audited_surface(&chain)?;
    let slice = surface.expiry(0).unwrap();
    assert_close(slice.forward(), 100., 3. * tick);
    for q in &chain.expiries[0].quotes {
        let (Some(bid), Some(ask)) = (q.bid, q.ask) else {
            continue;
        };
        let width = ask - bid;
        if width <= 4. * tick + 1e-12 && q.strike != 90. && q.strike != 110. {
            let price = slice.price(q.kind, q.strike)?;
            assert!(
                price >= bid - tick && price <= ask + tick,
                "tight OTM quote {q:?} missed with price={price}"
            );
        }
    }
    assert_single_peak(slice, 84., 32.);
    Ok(())
}

#[test]
fn spot_wide_long_expiry_early_exercise_does_not_pull_discount_to_one() -> Result<()> {
    // Early exercise on deep-ITM puts biases the raw two-year parity slope above one.
    let (r, vol) = (0.04_f64, 0.16_f64);

    let spec = [
        (0.50, 0.01_f64, 84..=118, 2_usize),
        (1.00, 0.01, 80..=128, 4),
        (2.00, 3.00, 75..=155, 5),
    ];
    let last = spec.len() - 1;
    let mut expiries = Vec::with_capacity(spec.len());
    let mut far_pairs = Vec::new();
    for (idx, (t, half, range, step)) in spec.into_iter().enumerate() {
        let mut quotes = Vec::new();
        for k in range.step_by(step).map(f64::from) {
            let prices = [Call, Put].map(|kind| {
                let mid = reference_american_spot(kind, 100., k, r, vol, t / 400., 400);
                let spread = half.min(0.4 * mid).max(0.01);
                let (bid, ask) = ((mid - spread).max(0.01), mid + spread);
                quotes.push(quote_side(kind, k, Some(bid), Some(ask)));
                (bid.midpoint(ask), ask - bid)
            });
            if idx == last {
                let [(c, cw), (p, pw)] = prices;
                far_pairs.push((k, c - p, cw + pw));
            }
        }
        expiries.push(ExpiryQuotes::new(t, quotes));
    }

    let true_d = (-r * 2.0).exp();
    let true_f = 100. * (r * 2.0).exp();
    let median = |mut xs: Vec<f64>| {
        xs.sort_by(f64::total_cmp);
        xs[xs.len() / 2]
    };
    let width = median(far_pairs.iter().map(|p| p.2 / true_f).collect());
    assert!(width > 0.01, "relative spread {width}");
    let mut slopes = Vec::new();
    for a in &far_pairs {
        for b in &far_pairs {
            if b.0 - a.0 > 0.1 * true_f {
                slopes.push((a.1 - b.1) / (b.0 - a.0));
            }
        }
    }
    let raw_slope = median(slopes);
    assert!(
        raw_slope > 1.,
        "raw American slope {raw_slope} vs D={true_d}"
    );

    let chain = OptionChain::new(ContractSpec::linear_spot(American), 0.01, expiries);
    let fit = audited_fit(&chain)?;

    let far = fit.surface.expiry(last).unwrap();
    let d = far.discount_factor().unwrap();
    let f = far.forward();
    assert!(
        (d - true_d).abs() < 0.01,
        "D={d} vs {true_d}, slope={raw_slope}"
    );
    assert!((f - true_f).abs() < 1., "F={f} vs {true_f}");
    assert_eq!(fit.diagnostics.quote_fit.inside_spread_pct, 100.);
    assert_single_peak(far, 65., 95.);
    Ok(())
}
