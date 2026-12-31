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

use approx::assert_abs_diff_eq;
use tests_integration::assert_audit_passed;
use tests_integration::reference_american_futures;
use tests_integration::reference_call;
use tests_integration::spot::DT;
use tests_integration::spot::RATE;
use tests_integration::spot::spot_book;
use unfold_core::CarrySource;
use unfold_core::ContractSpec;
use unfold_core::Engine;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::American;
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

// Independent binomial rollback with zero futures drift and exercise at every node.
fn expiry((id, level, r): (&str, f64, f64), steps: usize) -> ExpiryQuotes {
    const DT: f64 = 1. / 800.;
    let mut quotes = vec![];
    for k in (-8..=8).map(|i| level + 2. * f64::from(i)) {
        for kind in [Call, Put] {
            let value = reference_american_futures(kind, level, k, r, 0.09, DT, steps);
            let mut q = Quote::ask_only(kind, k, value + 0.03);
            q.bid = (value > 0.03).then_some(value - 0.03);
            quotes.push(q);
        }
    }
    let mut e = ExpiryQuotes::new(steps as f64 * DT, quotes);
    e.delivery = Some(id.into());
    e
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
    assert_abs_diff_eq!(d, (-0.03_f64 * 4.).exp(), epsilon = chain.tick / 16.);
    Ok(())
}

#[test]
fn interleaved_deliveries_recover_carry_and_prices_in_either_quote_order() -> Result<()> {
    let mut chain = upfront(0.03, ("B", 120., 0.03));
    let fit = unfold(&chain)?;
    assert_audit_passed(&fit);
    let calendar = fit.audit.unwrap().calendar.unwrap();
    assert_eq!((calendar.checked_pairs, calendar.skipped_pairs), (1, 2));
    let score = score_quotes(&fit.surface, &chain, 1e-4)?;
    assert_eq!(fit.diagnostics.quote_fit, score);
    assert!(score.inside_spread_pct >= 95. && score.within_one_tick_pct >= 99.);
    for e in &mut chain.expiries {
        e.quotes.reverse();
    }
    let reversed = unfold(&chain)?;
    assert_audit_passed(&reversed);
    let fresh = score_quotes(&reversed.surface, &chain, 1e-4)?;
    assert_eq!(reversed.diagnostics.quote_fit, fresh);
    for (j, level) in [100., 120., 100.].into_iter().enumerate() {
        let a = fit.surface.expiry(j).unwrap();
        let b = reversed.surface.expiry(j).unwrap();
        assert_abs_diff_eq!(a.forward(), level, epsilon = chain.tick);
        assert_abs_diff_eq!(a.forward(), b.forward(), epsilon = 1e-7);
        let d = a.discount_factor().unwrap();
        let expected = (-0.03 * chain.expiries[j].maturity).exp();
        assert_abs_diff_eq!(d, b.discount_factor().unwrap(), epsilon = 1e-7);
        for q in &chain.expiries[j].quotes {
            assert!(((d - expected) * (level - q.strike)).abs() <= chain.tick);
            let sign = if q.kind == Call { 1. } else { -1. };
            let price = a.price(q.kind, q.strike)?;
            assert!(price >= (sign * (a.forward() - q.strike)).max(0.) - 1e-10);
            assert_abs_diff_eq!(price, b.price(q.kind, q.strike)?, epsilon = 1e-6);
        }
    }
    Ok(())
}

#[test]
fn parity_moves_shared_forward_with_a_published_calls_only_expiry() -> Result<()> {
    let expiry = |t, published: bool| {
        let mut quotes = vec![];
        for k in (90..=110).step_by(2).map(f64::from) {
            let call = 100. * reference_call(k / 100., 0.04 * t);
            quotes.push(Quote::call(k, call - 0.05, call + 0.05));
            if !published {
                let put = call + k - 100.;
                quotes.push(Quote::put(k, put - 0.05, put + 0.05));
            }
        }
        let mut e = ExpiryQuotes::new(t, quotes);
        e.delivery = Some("A".into());
        e.public_forward = published.then_some(100.08);
        e
    };
    let books = vec![expiry(0.25, false), expiry(0.375, true)];
    let chain = OptionChain::new(UPFRONT, 0.01, books);
    let fit = unfold(&chain)?;
    assert_audit_passed(&fit);
    let carry = fit.surface.carry();
    let f = carry.forwards();
    assert_abs_diff_eq!(f[0], 100., epsilon = 2. * chain.tick);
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
        let CarrySource::JointFit { parity_pairs, .. } = slice.carry_source() else {
            panic!("expected joint fit");
        };
        assert_eq!(parity_pairs, expected);
        for k in strikes.clone() {
            for (kind, price) in [Call, Put].into_iter().zip(prices(k)) {
                assert_abs_diff_eq!(slice.price(kind, k)?, price, epsilon = tick);
            }
        }
    }
    Ok(())
}

#[test]
fn bounded_left_tail_respects_put_asks_through_the_first_live_bid() -> Result<()> {
    // #147. A shifted lognormal with floor 75 has a narrower left wing than ATM.
    let tick = 0.05;
    let mut quotes = vec![];
    for k in (20..=92).map(|i| 2.5 * f64::from(i)) {
        let price = if k <= 75. {
            0.
        } else {
            25. * reference_call((k - 75.) / 25., 0.9 * 0.9) - (100. - k).max(0.)
        };
        let kind = if k < 100. { Put } else { Call };
        let mut q = Quote::ask_only(kind, k, price + 2. * tick);
        q.bid = (price > 2.5 * tick).then_some(price - 2. * tick);
        quotes.push(q);
    }
    let mut expiry = ExpiryQuotes::new(0.25, quotes);
    expiry.public_forward = Some(100.);
    let chain = OptionChain::new(DAILY, tick, vec![expiry]);
    let fit = unfold(&chain)?;
    assert!(fit.audit.unwrap().passed);
    let front = fit.surface.expiry(0).unwrap();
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

#[test]
fn calendar_refinements_are_optional() -> Result<()> {
    let mut chain = skewed(0.45);
    let (near, far) = chain.expiries.split_at_mut(1);
    mem::swap(&mut near[0].quotes, &mut far[0].quotes);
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
    let mut cfg = FitConfig::default();
    cfg.american.max_iterations = 1;
    assert!(matches!(unfold_with(&chain, &cfg), Err(e) if e.kind() == ErrorKind::SolverFailure));
    unfold(&chain)?;
    Ok(())
}

fn check_stability(clean: &Fit, changed: &Fit, excluded: &[f64], tolerance: f64) -> Result<()> {
    assert!(changed.audit.as_ref().unwrap().passed);
    let a = clean.surface.expiry(0).unwrap();
    let b = changed.surface.expiry(0).unwrap();
    assert_abs_diff_eq!(a.forward(), b.forward(), epsilon = tolerance);
    // Express discount drift as a price change at the outermost strike.
    let dd = b.discount_factor().unwrap() - a.discount_factor().unwrap();
    assert!(
        dd.abs() * 16. <= tolerance,
        "{excluded:?} moved discount by {dd}"
    );
    for k in (84..=116).step_by(2).map(f64::from) {
        for kind in [Call, Put] {
            if kind == Call && excluded.contains(&k) {
                continue;
            }
            let delta = b.price(kind, k)? - a.price(kind, k)?;
            assert!(
                delta.abs() <= tolerance,
                "{excluded:?} moved {kind:?} at {k} by {delta}"
            );
        }
    }
    Ok(())
}

fn single_upfront() -> OptionChain {
    OptionChain::new(UPFRONT, 0.01, vec![expiry(("A", 100., 0.03), 400)])
}

fn fit_selected(chain: &OptionChain, quote_selection: QuoteSelection) -> Result<Fit> {
    let cfg = FitConfig {
        quote_selection,
        ..Default::default()
    };
    let fit = unfold_with(chain, &cfg)?;
    assert!(fit.audit.as_ref().unwrap().passed);
    Ok(fit)
}

fn quote_index(chain: &OptionChain, kind: OptionKind, strike: f64) -> usize {
    chain.expiries[0]
        .quotes
        .iter()
        .position(|q| q.kind == kind && q.strike == strike)
        .unwrap()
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
    let leg = |k| &quotes[quote_index(chain, kind, k)];
    for &k in strikes {
        let bid = leg(k).bid.unwrap();
        let chord = (leg(k - 2.).ask.unwrap() + leg(k + 2.).ask.unwrap()) / 2.;
        assert!(bid < chord, "{kind:?} {k} bid {bid} reaches chord {chord}");
        // Unit slope gives the tightest vertical bound. Check every ask,
        // even though screening needs two independent violations.
        for q in quotes.iter().filter(|q| q.kind == kind && q.strike != k) {
            let gap = if kind == Call {
                q.strike - k
            } else {
                k - q.strike
            };
            let bound = q.ask.unwrap() + gap.max(0.);
            assert!(
                bid < bound,
                "{kind:?} {k} bid {bid} reaches bound from {q:?}"
            );
        }
    }
}

#[test]
fn upfront_rich_calls_leave_carry_and_neighbors_intact() -> Result<()> {
    let chain = single_upfront();
    for selection in [ContractDefault, All] {
        let clean = fit_selected(&chain, selection)?;
        let check = |changed: &OptionChain, strikes: &[f64]| {
            check_stability(
                &clean,
                &fit_selected(changed, selection)?,
                strikes,
                chain.tick,
            )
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
    // Within 3% ITM (K = 98), an unpaired call moves the fit when consistent
    // with neighbors and is rejected when stale. Beyond 3% ITM (K = 96), an
    // unpaired deep-ITM call is zeroed out even for a small consistent shift.
    let mut near = single_upfront();
    near.expiries[0]
        .quotes
        .retain(|q| q.kind != Put || q.strike != 98.);
    let price = |fit: &Fit| fit.surface.expiry(0).unwrap().price(Call, 98.);
    let shifted = |shift| shifted_calls(&near, &[98.], shift, false);
    let valid = shifted(0.06);
    let stale = shifted(0.15);
    assert_below_bounds(&stale, Call, &[98.]);
    let large = shifted(1.);

    let mut deep = single_upfront();
    deep.expiries[0]
        .quotes
        .retain(|q| q.kind != Put || q.strike != 96.);
    let deep_valid = shifted_calls(&deep, &[96.], 0.06, false);

    for selection in [ContractDefault, All] {
        let clean = fit_selected(&near, selection)?;
        assert!(
            price(&fit_selected(&valid, selection)?)? > price(&clean)? + near.tick,
            "{selection:?}"
        );
        for changed in [&stale, &large] {
            check_stability(
                &clean,
                &fit_selected(changed, selection)?,
                &[98.],
                near.tick,
            )?;
        }
        let deep_clean = fit_selected(&deep, selection)?;
        check_stability(
            &deep_clean,
            &fit_selected(&deep_valid, selection)?,
            &[],
            deep.tick,
        )?;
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
    expiry.quotes.extend([
        Quote::ask_only(Call, 102., 2.),
        Quote::ask_only(Call, 104., 1.5),
    ]);
    expiry.quotes.push(Quote::ask_only(Call, 106., 4.01));
    let mut chain = manual.clone();
    let baseline = unfold(&manual)?;
    chain.expiries[0].quotes.last_mut().unwrap().bid = Some(4.);
    for _ in 0..2 {
        let fit = unfold(&chain)?;
        assert_eq!(fit.diagnostics.quote_fit.n_evaluated_quotes, itm_count + 1);
        let fresh = score_quotes(&fit.surface, &chain, 1e-4)?;
        assert_eq!(fit.diagnostics.quote_fit, fresh);
        // After screening, the default must still admit the ITM spreads.
        assert_eq!(
            score_quotes(&fit.surface, &manual, 0.)?.n_evaluated_quotes,
            itm_count
        );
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
        let mut expiry = ExpiryQuotes::new(0.25, quotes);
        expiry.public_forward = Some(100.);
        let chain = OptionChain::new(UPFRONT, 0.01, vec![expiry]);
        fit_selected(&chain, OtmOnly)?
            .surface
            .expiry(0)
            .unwrap()
            .price(Call, 101.)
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
    assert_abs_diff_eq!(baseline, price(paired, call())?, epsilon = 1e-7);

    // P97 exposes P98 only on the next pass. Losing its pair excludes C98,
    // exposing C101 above the chord between C96 and C103.
    let later = vec![
        Quote::ask_only(Call, 98., 10.),
        Quote::put(98., 10., 10.01),
        Quote::ask_only(Put, 97., 3.),
    ];
    let manual = price(later.clone(), Quote::ask_only(Call, 101., 4.01))?;
    assert_abs_diff_eq!(manual, price(later, call())?, epsilon = 1e-7);
    Ok(())
}

#[test]
fn daily_otm_only_excludes_a_one_sided_itm_leg_at_a_live_strike() -> Result<()> {
    let mut expiry = ExpiryQuotes::new(
        0.25,
        vec![
            Quote::call(100., 3.95, 4.05),
            Quote::call(104., 2.25, 2.35),
            Quote::call(108., 1.15, 1.25),
        ],
    );
    expiry.public_forward = Some(100.);
    let mut chain = OptionChain::new(DAILY, 0.01, vec![expiry]);
    let baseline = fit_selected(&chain, OtmOnly)?;
    // This ask would cap the 104 call far below its bid if admitted via parity.
    let mut put = Quote::ask_only(Put, 104., 4.1);
    put.tick = Some(1e-6);
    chain.expiries[0].quotes.push(put);
    let changed = fit_selected(&chain, OtmOnly)?;
    let a = baseline.surface.expiry(0).unwrap();
    let b = changed.surface.expiry(0).unwrap();
    assert_abs_diff_eq!(a.forward(), b.forward(), epsilon = 1e-7);
    assert!(b.price(Call, 104.)? >= 2.25 - chain.tick);
    for k in [100., 104., 108.] {
        assert_abs_diff_eq!(a.price(Call, k)?, b.price(Call, k)?, epsilon = 1e-7);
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
    let pairs = input.expiries.len() - 1;
    assert_eq!(audit.calendar.unwrap().checked_pairs, pairs);
    assert_eq!(american.checked_pairs, pairs);
    assert_eq!(american.passed, Some(true));
    let carry = fit.surface.carry();
    let tick = input.tick;
    assert_abs_diff_eq!(carry.spot().unwrap(), 100., epsilon = tick);
    let events = carry.dividends().unwrap();
    assert_eq!(events.len(), payments.len());
    let pv = |n: usize, amount: f64| amount * (-RATE * n as f64 * DT).exp();
    for (event, &(n, cash)) in events.iter().zip(payments) {
        let j = input
            .expiries
            .partition_point(|e| e.maturity < n as f64 * DT);
        assert_eq!(
            (event.earliest, event.latest),
            (input.expiries[j - 1].maturity, input.expiries[j].maturity)
        );
        assert_abs_diff_eq!(event.present_value, pv(n, cash), epsilon = 5. * tick);
        assert_abs_diff_eq!(event.estimated_cash, cash, epsilon = 5. * tick);
    }
    for (j, e) in input.expiries.iter().enumerate() {
        let slice = fit.surface.expiry(j).unwrap();
        let t = e.maturity;
        let d = (-RATE * t).exp();
        let paid = payments
            .iter()
            .filter(|&&(n, _)| n as f64 * DT < t)
            .map(|&(n, cash)| pv(n, cash))
            .sum::<f64>();
        let f = (100. * (-yield_rate * t).exp() - paid) / d;
        // Price the discount error across the 16-point half-width.
        // Cash and financing are harder to separate after early exercise.
        let budget = if payments.is_empty() { tick } else { 5. * tick };
        assert_abs_diff_eq!(slice.forward(), f, epsilon = budget);
        let discount_error = (slice.discount_factor().unwrap() - d).abs();
        assert!(discount_error * 16. <= if payments.is_empty() { tick } else { 8. * tick });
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
    assert_abs_diff_eq!(
        first.surface.carry().spot().unwrap(),
        second.surface.carry().spot().unwrap(),
        epsilon = tol
    );
    for (j, e) in input.expiries.iter().enumerate() {
        let a = first.surface.expiry(j).unwrap();
        let b = second.surface.expiry(j).unwrap();
        assert_abs_diff_eq!(a.forward(), b.forward(), epsilon = tol);
        assert_abs_diff_eq!(
            a.discount_factor().unwrap(),
            b.discount_factor().unwrap(),
            epsilon = tol / 16.
        );
        for q in &e.quotes {
            assert_abs_diff_eq!(
                a.price(q.kind, q.strike)?,
                b.price(q.kind, q.strike)?,
                epsilon = tol
            );
        }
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
    let fit = unfold(&chain)?;
    check_spot(&chain, &fit, &payments, 0.)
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
        let screened = fit_selected(&impossible, policy)?;
        assert_eq!(
            screened.surface.expiry(0).unwrap().quoted_strike_range(),
            Some((84., 120.))
        );
        same_spot_prices(&chain, &clean, &screened, chain.tick / 5.)?;

        for kind in [Call, Put] {
            let subsets: &[&[f64]] = if policy == ContractDefault && kind == Call {
                &[&[100.], &[98., 100.]]
            } else {
                &[&[100.]]
            };
            for &strikes in subsets {
                let mut changed = chain.clone();
                for &k in strikes {
                    let q = &mut changed.expiries[0].quotes[quote_index(&chain, kind, k)];
                    *q.bid.as_mut().unwrap() += 0.15;
                    *q.ask.as_mut().unwrap() += 0.15;
                }
                assert_below_bounds(&changed, kind, strikes);
                let fit = fit_selected(&changed, policy)?;
                assert_eq!(
                    fit.surface.expiry(0).unwrap().quoted_strike_range(),
                    Some((84., 116.))
                );
                if strikes.len() == 1 {
                    check_spot(&chain, &fit, &[], 0.)?;
                    same_spot_prices(&chain, &clean, &fit, chain.tick / 5.)?;
                } else {
                    assert_audit_passed(&fit);
                    same_spot_prices(&chain, &clean, &fit, 2. * chain.tick)?;
                }
                changed.expiries[0].quotes.reverse();
                let reversed = fit_selected(&changed, policy)?;
                same_spot_prices(&chain, &fit, &reversed, 1e-6)?;
            }
        }
    }
    Ok(())
}

#[test]
fn spot_steep_front_passes_both_calendars() -> Result<()> {
    let mut chain = spot_book(&[2, 4, 200], &[], 0.);
    check_spot(&chain, &unfold(&chain)?, &[], 0.)?;
    let (front, later) = chain.expiries.split_at_mut(1);
    mem::swap(&mut front[0].quotes, &mut later[0].quotes);
    let fit = unfold(&chain)?;
    assert_audit_passed(&fit);
    let american = fit.audit.unwrap().american_calendar.unwrap();
    assert_eq!(american.checked_pairs, 2);
    assert_eq!(american.passed, Some(true));
    Ok(())
}

#[test]
fn spot_budget_must_allow_convergence() -> Result<()> {
    for (payments, yield_rate) in [(&[][..], 0.02), (&PAYMENTS[..1], 0.)] {
        let chain = spot_book(&[100, 200, 300], payments, yield_rate);
        let mut cfg = FitConfig::default();
        let passes = unfold(&chain)?.diagnostics.american_iterations;
        for limit in [1, passes - 1] {
            cfg.american.max_iterations = limit;
            assert_eq!(
                unfold_with(&chain, &cfg).unwrap_err().kind(),
                ErrorKind::SolverFailure
            );
        }
        cfg.american.max_iterations = passes;
        check_spot(&chain, &unfold_with(&chain, &cfg)?, payments, yield_rate)?;
    }
    // With loose tolerance two passes can select the cash window. That
    // preliminary result must never escape when the refit cannot finish.
    let chain = spot_book(&[100, 200, 300], &PAYMENTS[..1], 0.);
    let mut cfg = FitConfig::default();
    cfg.american.tolerance_ticks = f64::MAX;
    for limit in [2, 3] {
        cfg.american.max_iterations = limit;
        assert_eq!(
            unfold_with(&chain, &cfg).unwrap_err().kind(),
            ErrorKind::SolverFailure
        );
    }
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
    for (kind, k) in [(Call, 100.), (Put, 102.)] {
        let i = quote_index(&clean, kind, k);
        let mut q = clean.expiries[0].quotes.remove(i);
        *q.bid.as_mut().unwrap() += 0.04;
        *q.ask.as_mut().unwrap() += 0.04;
        decoys.push(q);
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
        assert_eq!(
            score_quotes(&fit.surface, &changed, 0.)?.n_evaluated_quotes,
            count
        );
        assert_eq!(b.quoted_strike_range(), Some((lo, 116.)));
        if policy == OtmOnly {
            assert_eq!(baseline.surface.to_snapshot(), fit.surface.to_snapshot());
        } else {
            for (kind, k) in [(Call, 100.), (Put, 102.)] {
                let diff = b.price(kind, k)? - a.price(kind, k)?;
                assert!(diff > clean.tick, "{kind:?} diff {diff}");
            }
        }
    }
    Ok(())
}

#[test]
fn upfront_futures_tight_otm_resists_wide_and_unpaired_deep_itm_skew() -> Result<()> {
    // Upfront American futures chain with tight 4-tick OTM quotes, a tight ATM
    // pair, 500-tick wide paired ITM quotes with skewed midpoints, and unpaired
    // >3% deep-ITM quotes shifted well above fair value.
    let base = single_upfront();
    let tick = base.tick;
    let mut quotes = vec![];
    for q in &base.expiries[0].quotes {
        let Some(bid) = q.bid else {
            quotes.push(q.clone());
            continue;
        };
        let mid = bid.midpoint(q.ask.unwrap());
        let otm = match q.kind {
            Call => q.strike >= 100.,
            Put => q.strike <= 100.,
        };
        if q.strike == 100. {
            quotes.push(if q.kind == Call {
                Quote::call(q.strike, mid - 2. * tick, mid + 2. * tick)
            } else {
                Quote::put(q.strike, mid - 2. * tick, mid + 2. * tick)
            });
        } else if otm {
            // Keep tight 4-tick OTM quotes across both wings, except drop the
            // opposite OTM leg at 90 and 110 so those deep-ITM quotes are unpaired.
            if q.strike == 90. || q.strike == 110. {
                continue;
            }
            quotes.push(if q.kind == Call {
                Quote::call(q.strike, (mid - 2. * tick).max(tick), mid + 2. * tick)
            } else {
                Quote::put(q.strike, (mid - 2. * tick).max(tick), mid + 2. * tick)
            });
        } else if q.strike == 90. || q.strike == 110. {
            // Unpaired deep-ITM quotes (>3% ITM) shifted rich by +0.80.
            let rich = mid + 0.80;
            quotes.push(if q.kind == Call {
                Quote::call(q.strike, rich - 0.02, rich + 0.02)
            } else {
                Quote::put(q.strike, rich - 0.02, rich + 0.02)
            });
        } else {
            // Paired ITM quotes: 500 ticks ($5.00) wide with midpoint skewed +$2.40.
            let lo = (mid - 0.10).max(tick);
            let hi = lo + 5.00;
            quotes.push(if q.kind == Call {
                Quote::call(q.strike, lo, hi)
            } else {
                Quote::put(q.strike, lo, hi)
            });
        }
    }
    let chain = OptionChain::new(UPFRONT, tick, vec![ExpiryQuotes::new(0.5, quotes)]);
    let fit = unfold(&chain)?;
    assert!(fit.audit.as_ref().unwrap().passed);
    let slice = fit.surface.expiry(0).unwrap();
    assert_abs_diff_eq!(slice.forward(), 100., epsilon = 3. * tick);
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
    let grid: Vec<f64> = (0..=200).map(|i| 84. + 32. * f64::from(i) / 200.).collect();
    let pdf = slice.distribution().densities(&grid);
    let peak = pdf.iter().copied().fold(0_f64, f64::max);
    let modes = pdf
        .windows(3)
        .filter(|w| w[1] > w[0] && w[1] >= w[2] && w[1] > 1e-4 * peak)
        .count();
    assert_eq!(modes, 1, "expected unimodal futures density, got {modes}");
    Ok(())
}

#[test]
fn spot_wide_long_expiry_early_exercise_does_not_pull_discount_to_one() -> Result<()> {
    // American spot chain with r = 0.04, zero dividends, tight near/mid expiries,
    // and a wide-spread 2-year expiry whose deep-ITM puts bias the raw American
    // -(C - P) secant slope above 1.0 even though true D = exp(-0.08) ~ 0.9231.
    let (r, vol) = (0.04_f64, 0.16_f64);
    let price_crr = |t: f64, kind: OptionKind, k: f64| -> f64 {
        let n = 400_usize;
        let dt = t / n as f64;
        let up = (vol * dt.sqrt()).exp();
        let disc = (-r * dt).exp();
        let p = ((r * dt).exp() - up.recip()) / (up - up.recip());
        let sign = if kind == Call { 1. } else { -1. };
        let mut v = vec![0.; n + 2];
        for i in (0..=n).rev() {
            let mut s = 100. * up.powi(-(i as i32));
            for j in 0..=i {
                let hold = disc * ((1. - p) * v[j] + p * v[j + 1]);
                v[j] = hold.max(sign * (s - k));
                s *= up * up;
            }
        }
        v[0]
    };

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
            let c = price_crr(t, Call, k);
            let p = price_crr(t, Put, k);
            let ch = half.min(0.4 * c).max(0.01);
            let ph = half.min(0.4 * p).max(0.01);
            let c_bid = (c - ch).max(0.01);
            let p_bid = (p - ph).max(0.01);
            quotes.push(Quote::call(k, c_bid, c + ch));
            quotes.push(Quote::put(k, p_bid, p + ph));
            if idx == last {
                let c_mid = c_bid.midpoint(c + ch);
                let p_mid = p_bid.midpoint(p + ph);
                far_pairs.push((k, c_mid - p_mid, (c + ch - c_bid) + (p + ph - p_bid)));
            }
        }
        expiries.push(ExpiryQuotes::new(t, quotes));
    }

    // Prove the far expiry has wide pair spreads (> 1% of F) and raw American
    // -(C - P) secant slope > 1.0 due to deep-ITM put early exercise.
    let true_d = (-r * 2.0).exp();
    let true_f = 100. * (r * 2.0).exp();
    let mut widths: Vec<f64> = far_pairs.iter().map(|p| p.2 / true_f).collect();
    widths.sort_by(f64::total_cmp);
    assert!(
        widths[widths.len() / 2] > 0.01,
        "expected wide far spreads > 1% of F"
    );
    let mut slopes = Vec::new();
    for a in &far_pairs {
        for b in &far_pairs {
            if b.0 - a.0 > 0.1 * true_f {
                slopes.push((a.1 - b.1) / (b.0 - a.0));
            }
        }
    }
    slopes.sort_by(f64::total_cmp);
    let raw_slope = slopes[slopes.len() / 2];
    assert!(
        raw_slope > 1.0,
        "expected raw American -(C - P) slope > 1.0 (true D={true_d:.4}), got {raw_slope:.4}"
    );

    let chain = OptionChain::new(ContractSpec::linear_spot(American), 0.01, expiries);
    let fit = unfold(&chain)?;
    assert_audit_passed(&fit);

    let far = fit.surface.expiry(last).unwrap();
    let d_far = far.discount_factor().unwrap();
    let f_far = far.forward();
    assert!(
        (d_far - true_d).abs() < 0.01,
        "far discount pulled away from true {true_d:.4}: got {d_far:.4} (raw_slope={raw_slope:.4})"
    );
    assert!(
        (f_far - true_f).abs() < 1.0,
        "far forward distorted from true {true_f:.2}: got {f_far:.2}"
    );
    assert_eq!(fit.diagnostics.quote_fit.inside_spread_pct, 100.);
    let grid: Vec<f64> = (0..=200).map(|i| 65. + 95. * f64::from(i) / 200.).collect();
    let pdf = far.distribution().densities(&grid);
    let peak = pdf.iter().copied().fold(0_f64, f64::max);
    let modes = pdf
        .windows(3)
        .filter(|w| w[1] > w[0] && w[1] >= w[2] && w[1] > 1e-4 * peak)
        .count();
    assert_eq!(
        modes, 1,
        "expected unimodal far-expiry density, got {modes}"
    );
    Ok(())
}
