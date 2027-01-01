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

use approx::assert_abs_diff_eq;
use approx::assert_relative_eq;

use super::*;
use crate::ContractSpec;
use crate::ExerciseStyle::European;
use crate::ExpiryQuotes;
use crate::OptionChain;
use crate::Quote;
use crate::pricing::black::normalized_call_from_w;
use crate::query::expiry::listed_expiry;
use crate::support::numerics::norm_cdf;
use crate::unfold;

#[test]
fn one_bad_put_does_not_steer_a_curved_wing() -> Result<()> {
    // The log-price slope is 5 + 2 log(K/F). A single stale price
    // anywhere on the wing must leave its outer slope intact.
    let tick = 0.001;
    for stale in [None, Some(30), Some(35), Some(45)] {
        let quotes = (30..=150)
            .step_by(5)
            .map(|k| {
                let x = f64::from(k) / 100.;
                if k < 100 {
                    let put = 10. * x.powf(5. + x.ln());
                    let mid = if stale == Some(k) { put * 1.5 } else { put };
                    Quote::put(100. * x, mid - tick, mid + tick)
                } else {
                    let call = 10. * (-5. * (x - 1.)).exp();
                    Quote::call(100. * x, call - tick, call + tick)
                }
            })
            .collect();
        let mut expiry = ExpiryQuotes::new(0.25, quotes);
        expiry.public_forward = Some(100.);
        let chain = OptionChain::new(
            ContractSpec::linear_futures(European, crate::PremiumStyle::FuturesStyle),
            tick,
            vec![expiry],
        );
        let fit = unfold(&chain)?;
        assert!(
            fit.audit.as_ref().unwrap().passed,
            "{stale:?}: {:?}",
            fit.audit
        );
        // Compare prices beyond the join so the fitted level cancels.
        let e = listed_expiry(fit.surface.view(), 0).unwrap();
        let ratio = e.european_price(crate::OptionKind::Put, 15.)?
            / e.european_price(crate::OptionKind::Put, 20.)?;
        let expected = 0.75_f64.powf(5. + 2. * 0.3_f64.ln());
        assert_abs_diff_eq!(ratio, expected, epsilon = 1e-8);
    }
    Ok(())
}

#[test]
fn smile_refinement_preserves_order_and_respects_the_interval_budget() {
    // The first strike coincides with a knot one representable step from
    // its neighbour. The other two strikes target consecutive knots.
    let tiny = f64::from_bits(1);
    let knots = vec![tiny, 2. * tiny, 4. * tiny, 0.5, 0.75, 1., 1.25, 1.5, 2.];
    let strikes = [2. * tiny, 0.74, 1.01].map(f64::ln);
    let refined = resolve_smile(knots.clone(), &strikes, 11);
    assert_eq!(refined.len(), knots.len() + 2, "{refined:?}");
    assert!(refined.windows(2).all(|p| p[0] < p[1]), "{refined:?}");
    assert_eq!(refined.first(), knots.first());
    assert_eq!(refined.last(), knots.last());

    let isolated = &strikes[1..];
    assert_eq!(resolve_smile(knots.clone(), isolated, 9), knots);
    assert_eq!(resolve_smile(knots.clone(), isolated, 10).len(), 11);
    // Occupied adjacent cells already have local resolution.
    let adjacent = [0.74_f64, 0.76].map(f64::ln);
    assert_eq!(resolve_smile(knots.clone(), &adjacent, 10), knots);
}

#[test]
fn separated_wing_needs_resolution_in_the_body() {
    let active = [-0.4, -0.06, -0.04, -0.02, -0.01, 0.01, 0.02, 0.04, 0.06];
    let w = 0.03;
    assert!(coarse_body(w, &active));
    assert!(!coarse_body(w, &active[1..]));
    let knots = breakpoints(-0.6, 0.45, w, &active, 48, true);
    assert_eq!(knots.len(), 49);
    assert!(knots.windows(2).all(|p| p[0] < p[1]), "{knots:?}");
    assert!(
        knots
            .windows(2)
            .filter(|p| p[0].ln().abs() < 2. * w)
            .all(|p| (p[1] / p[0]).ln() < 0.5 * w),
        "{knots:?}"
    );
    // Coarse refinement respects caller-configured max_intervals rather than
    // hardcoding the default budget.
    assert_eq!(breakpoints(-0.6, 0.45, w, &active, 64, true).len(), 65);
    assert_eq!(breakpoints(-0.6, 0.45, w, &active, 24, true).len(), 25);
}

#[test]
fn sparse_skew_uses_outer_puts_even_when_the_third_strike_is_in_the_body() -> Result<()> {
    // log(P) is quadratic in log(K/F). Two strikes identify a secant,
    // three identify the derivative at the outermost quoted strike.
    let tick = 0.001;
    let strikes = [0.45_f64, 0.70, 0.90, 0.97];
    for n in 2..=4 {
        let puts = strikes[..n].iter().map(|&x| {
            let put = 10. * x.powf(4. + x.ln());
            Quote::put(100. * x, put - tick, put + tick)
        });
        let calls = (100..=140).step_by(5).map(|k| {
            let call = 10. * (-6. * (f64::from(k) / 100. - 1.)).exp();
            Quote::call(f64::from(k), call - tick, call + tick)
        });
        let mut expiry = ExpiryQuotes::new(0.25, puts.chain(calls).collect());
        expiry.public_forward = Some(100.);
        let chain = OptionChain::new(
            ContractSpec::linear_futures(European, crate::PremiumStyle::FuturesStyle),
            tick,
            vec![expiry],
        );
        let fit = unfold(&chain)?;
        assert!(
            fit.audit.as_ref().unwrap().passed,
            "{n} puts: {:?}",
            fit.audit
        );
        let expected = if n == 2 {
            4. + strikes[0].ln() + strikes[1].ln()
        } else {
            4. + 2. * strikes[0].ln()
        };
        assert_abs_diff_eq!(
            fit.surface.view().curve(0).tails().0,
            expected,
            epsilon = 1e-8
        );
    }
    Ok(())
}

#[test]
fn a_cheaper_outer_put_does_not_relax_flat_smile_decay() -> Result<()> {
    // Keep the body at 25% while shifting both puts below it. A lower
    // price level alone is no evidence of a shallower wing.
    let power = |outer_vol, inner_vol| -> Result<f64> {
        let strikes = [100., 102., 104., 106., 108., 110., 112., 114.];
        let mut expiry = make_expiry(0.25, 1., 0.001, &strikes);
        expiry
            .quotes
            .extend(make_expiry(inner_vol, 1., 0.001, &[80.]).quotes);
        expiry
            .quotes
            .extend(make_expiry(outer_vol, 1., 0.001, &[65.]).quotes);
        expiry.public_forward = Some(100.);
        let chain = OptionChain::new(
            ContractSpec::linear_futures(European, crate::PremiumStyle::FuturesStyle),
            0.001,
            vec![expiry],
        );
        let fit = unfold(&chain)?;
        assert!(fit.audit.as_ref().unwrap().passed, "{:?}", fit.audit);
        Ok(fit.surface.view().curve(0).tails().0)
    };
    let flat = power(0.25, 0.25)?;
    for (outer, inner) in [(0.24, 0.25), (0.24, 0.24), (0.23, 0.24)] {
        assert_relative_eq!(power(outer, inner)?, flat, max_relative = 1e-8);
    }
    let dearer = power(0.26, 0.25)?;
    assert!(dearer < flat, "{dearer} vs {flat}");
    Ok(())
}

#[test]
fn quoted_tail_slopes_are_invariant_to_currency_units() -> crate::Result<()> {
    // Keep the outermost strike fixed so only the second bid can slow decay.
    let tails = |unit: f64, both_bids: bool| -> crate::Result<(f64, f64)> {
        let tick = 0.001 * unit;
        let mut quotes = Vec::new();
        for k in (70..=160).step_by(5) {
            let x = f64::from(k) / 100.;
            let strike = f64::from(k) * unit;
            quotes.push(if k < 100 {
                let mid = 8. * x.powi(6) * unit;
                Quote::put(strike, mid - tick, mid + tick)
            } else {
                let mid = 8. * x.powi(-6) * unit;
                Quote::call(strike, mid - tick, mid + tick)
            });
        }
        let bid = |k, price| Quote::bid_only(crate::OptionKind::Call, k * unit, price * unit);
        if both_bids {
            quotes.push(bid(190., 0.30));
        }
        quotes.push(bid(220., 0.20));
        let mut expiry = ExpiryQuotes::new(1., quotes);
        expiry.public_forward = Some(100. * unit);
        let chain = OptionChain::new(
            ContractSpec::linear_futures(European, crate::PremiumStyle::FuturesStyle),
            tick,
            vec![expiry],
        );
        Ok(unfold(&chain)?.surface.view().curve(0).tails())
    };
    let spreads = tails(1., false)?;
    let bids = tails(1., true)?;
    assert!(bids.1 < spreads.1, "{bids:?} vs {spreads:?}");
    for unit in [2_f64.powi(-7), 2_f64.powi(10)] {
        assert_eq!(tails(unit, false)?, spreads, "spreads, unit={unit}");
        assert_eq!(tails(unit, true)?, bids, "bids, unit={unit}");
    }
    Ok(())
}

#[test]
fn a_fifth_call_spread_cannot_override_two_slower_outer_bids() -> Result<()> {
    // The spreads follow K^-8. Beyond the last ask, each 30 strike
    // units halve the bid, implying slower exponential decay.
    let rate = |count, both_bids| -> Result<f64> {
        let tick = 0.0001;
        let body = [100., 102., 104., 106., 108., 110., 112., 114.];
        let mut expiry = make_expiry(0.18, 1., tick, &body);
        for i in 0..count {
            let k = 180. - 10. * f64::from(i);
            let mid = (0.05 - tick) * (180. / k).powi(8);
            expiry.quotes.push(Quote::call(k, mid - tick, mid + tick));
        }
        if both_bids {
            expiry
                .quotes
                .push(Quote::bid_only(crate::OptionKind::Call, 210., 0.025));
        }
        expiry
            .quotes
            .push(Quote::bid_only(crate::OptionKind::Call, 240., 0.0125));
        expiry.public_forward = Some(100.);
        let chain = OptionChain::new(
            ContractSpec::linear_futures(European, crate::PremiumStyle::FuturesStyle),
            tick,
            vec![expiry],
        );
        let fit = unfold(&chain)?;
        assert!(fit.audit.as_ref().unwrap().passed, "{:?}", fit.audit);
        Ok(fit.surface.view().curve(0).tails().1)
    };
    let bound = 2_f64.ln() / 0.3;
    let spreads = rate(5, false)?;
    assert!(spreads > bound, "{spreads} vs {bound}");
    for count in [4, 5] {
        assert_abs_diff_eq!(rate(count, true)?, bound, epsilon = 1e-8);
    }
    Ok(())
}

#[test]
fn two_independent_put_strikes_are_needed_to_broaden_a_sparse_tail() -> Result<()> {
    let tick = 0.001;
    let power = |strikes: &[f64]| -> Result<f64> {
        let mut expiry = make_expiry(0.3, 1., tick, strikes);
        // Eight closer calls set the reference width independently of the puts.
        let body = (100..=114).step_by(2).map(f64::from).collect::<Vec<_>>();
        expiry
            .quotes
            .extend(make_expiry(0.2, 1., tick, &body).quotes);
        expiry.public_forward = Some(100.);
        let chain = OptionChain::new(
            ContractSpec::linear_futures(European, crate::PremiumStyle::FuturesStyle),
            tick,
            vec![expiry],
        );
        let fit = unfold(&chain)?;
        assert!(fit.audit.as_ref().unwrap().passed, "{:?}", fit.audit);
        Ok(fit.surface.view().curve(0).tails().0)
    };
    let single = power(&[60.])?;
    let repeated = power(&[60., 60. + 1e-12])?;
    let independent = power(&[60., 65.])?;
    assert_relative_eq!(repeated, single, max_relative = 1e-8);
    assert!(independent < single, "{independent} vs {single}");
    Ok(())
}

fn make_expiry(vol: f64, maturity: f64, half: f64, strikes: &[f64]) -> ExpiryQuotes {
    let f = 100.0;
    let var = vol * vol * maturity;
    let mut quotes = Vec::with_capacity(2 * strikes.len());
    for &k in strikes {
        let x = k / f;
        let call = f * normalized_call_from_w(x, var);
        let put = call - (f - k);
        if call > half + 0.01 {
            quotes.push(Quote::call(k, call - half, call + half));
        }
        if put > half + 0.01 {
            quotes.push(Quote::put(k, put - half, put + half));
        }
    }
    ExpiryQuotes::new(maturity, quotes)
}

#[test]
fn sparse_later_expiry_inherits_joins_and_can_steepen_earlier_tails() -> Result<()> {
    // Only the first expiry quotes both wings. The later one estimates
    // decay at the inherited joins, farther out than the observed slopes.
    let strikes = [
        55., 60., 65., 70., 75., 80., 85., 90., 95., 100., 105., 110., 115., 120., 125., 130.,
        135., 140., 145., 150., 155., 160.,
    ];
    let mut chain = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.001,
        vec![make_expiry(0.2, 1., 0.001, &strikes)],
    );
    let standalone = unfold(&chain)?;
    let (power, rate) = standalone.surface.view().curve(0).tails();
    chain
        .expiries
        .push(make_expiry(0.2, 1.1, 0.001, &[95., 100., 105.]));
    let fit = unfold(&chain)?;
    assert!(fit.audit.as_ref().unwrap().passed, "{:?}", fit.audit);
    let near = fit.surface.view().curve(0);
    let far = fit.surface.view().curve(1);
    assert_eq!(near.breaks().first(), far.breaks().first());
    assert_eq!(near.breaks().last(), far.breaks().last());
    assert!(
        far.tails().0 > power && far.tails().1 > rate,
        "{:?} vs {:?}",
        far.tails(),
        (power, rate)
    );
    assert_eq!(near.tails(), far.tails());
    Ok(())
}

// The quoted call wing follows K^-6. Recover its elasticity from two
// extrapolated prices so the fitted level cancels.
fn check_outer_calls(spread: impl Fn(f64, f64) -> (f64, f64)) -> Result<()> {
    let quotes = (100..=180)
        .map(|strike| {
            let k = f64::from(strike);
            let mid = 6. * (100. / k).powi(6);
            let (bid, ask) = spread(k, mid);
            Quote::call(k, bid, ask)
        })
        .collect();
    let mut expiry = ExpiryQuotes::new(1., quotes);
    expiry.public_forward = Some(100.);
    let chain = OptionChain::new(
        ContractSpec::linear_futures(European, crate::PremiumStyle::FuturesStyle),
        0.001,
        vec![expiry],
    );
    let fit = unfold(&chain)?;
    assert!(fit.audit.as_ref().unwrap().passed, "{:?}", fit.audit);
    let e = listed_expiry(fit.surface.view(), 0).unwrap();
    let join = 1.8 * 0.14_f64.exp();
    let price = |strike| e.european_price(crate::OptionKind::Call, strike);
    let rate = (price(220.)? / price(240.)?).ln() / 0.2;
    assert_relative_eq!(rate, 6. / join, max_relative = 1e-8);
    for quote in chain.expiries[0].quotes.iter().rev().take(8) {
        let fitted = price(quote.strike)?;
        let spread = quote.bid.unwrap()..=quote.ask.unwrap();
        assert!(spread.contains(&fitted), "{quote:?}, price={fitted}");
    }
    Ok(())
}

#[test]
fn overlapping_outer_calls_recover_decay_from_separated_spreads() -> Result<()> {
    for plateau_ask in [None, Some(0.30), Some(0.60)] {
        check_outer_calls(|k, mid| match plateau_ask {
            Some(ask) if k > 172. => (0.12, ask),
            _ => (mid - 0.001, mid + 0.001),
        })?;
    }
    Ok(())
}

#[test]
fn inflated_outer_ask_does_not_skip_separated_call_window() -> Result<()> {
    // The second ask separates within 32 strikes. Widening past that
    // window would mix in the steeper inner smile.
    check_outer_calls(|k, mid| {
        if k == 180. {
            (0.12, 1.20)
        } else if k > 172. {
            (0.12, 0.30)
        } else {
            let price = if k < 149. {
                mid * (149. / k).powi(2)
            } else {
                mid
            };
            (price - 0.001, price + 0.001)
        }
    })
}

#[test]
fn later_expiry_without_selected_quotes_cannot_steepen_observed_tails() -> Result<()> {
    let strikes = (50..=160).step_by(5).map(f64::from).collect::<Vec<_>>();
    let mut near = make_expiry(0.3, 1., 0.001, &strikes);
    near.delivery = Some("A".into());
    near.public_forward = Some(100.);
    let mut chain = OptionChain::new(
        ContractSpec::linear_futures(European, crate::PremiumStyle::FuturesStyle),
        0.001,
        vec![near],
    );
    let standalone = unfold(&chain)?;
    let mut empty = ExpiryQuotes::new(
        1.01,
        vec![Quote::ask_only(crate::OptionKind::Put, 180., 80.1)],
    );
    empty.delivery = Some("A".into());
    empty.public_forward = Some(100.);
    chain.expiries.push(empty);
    let joint = unfold(&chain)?;
    assert!(joint.audit.as_ref().unwrap().passed, "{:?}", joint.audit);
    let (power, rate) = standalone.surface.view().curve(0).tails();
    let (new_power, new_rate) = joint.surface.view().curve(0).tails();
    assert_abs_diff_eq!(power, new_power, epsilon = f64::EPSILON.sqrt());
    assert_abs_diff_eq!(rate, new_rate, epsilon = f64::EPSILON.sqrt());
    Ok(())
}

fn quoted_then_empty(vol: f64, near: f64, far: f64) -> OptionChain {
    let strikes = (94..=106).map(f64::from).collect::<Vec<_>>();
    let mut quoted = make_expiry(vol, near, 0.001, &strikes);
    let mut empty = ExpiryQuotes::new(
        far,
        vec![Quote::ask_only(crate::OptionKind::Put, 180., 80.1)],
    );
    for expiry in [&mut quoted, &mut empty] {
        expiry.delivery = Some("A".into());
        expiry.public_forward = Some(100.);
    }
    OptionChain::new(
        ContractSpec::linear_futures(European, crate::PremiumStyle::FuturesStyle),
        0.001,
        vec![quoted, empty],
    )
}

#[test]
fn later_expiry_without_selected_quotes_broadens_tails_to_its_own_width() -> Result<()> {
    let vol = 0.3;
    let maturity = 2.;
    let chain = quoted_then_empty(vol, 0.01, maturity);
    let fit = unfold(&chain)?;
    assert!(fit.audit.as_ref().unwrap().passed, "{:?}", fit.audit);
    let (near_power, near_rate) = fit.surface.view().curve(0).tails();
    let far = fit.surface.view().curve(1);
    let (far_power, far_rate) = far.tails();
    assert!(far_power < near_power, "{far_power} vs {near_power}");
    assert!(far_rate < near_rate, "{far_rate} vs {near_rate}");

    // Match the flat Black price derivatives at the actual far joins.
    let width = vol * maturity.sqrt();
    let d2 = |x: f64| -x.ln() / width - width / 2.;
    let left = far.breaks()[0];
    let right = *far.breaks().last().unwrap();
    let put_slope = norm_cdf(-d2(left));
    let call_decay = norm_cdf(d2(right));
    let put = left * put_slope - norm_cdf(-d2(left) - width);
    let call = norm_cdf(d2(right) + width) - right * call_decay;
    // Allow for recovering the short volatility from quote midpoints.
    assert_relative_eq!(far_power, left * put_slope / put, max_relative = 1e-6);
    assert_relative_eq!(far_rate, call_decay / call, max_relative = 1e-6);
    Ok(())
}

#[test]
fn tail_elasticity_matches_black_when_the_shifted_exponential_overflows() {
    // Rounded from N(-z) / (N(-z) - exp(k) N(-z - width)) evaluated
    // with the standard normal CDF at 130 decimal digits of precision.
    for (k, width, expected) in [
        (600., 20., 2.003_731_488_594_38),
        (384., 12., 3.172_046_938_271_68),
    ] {
        let elasticity = tail_elasticity(k, width);
        assert!(
            elasticity.is_finite() && elasticity > 1.,
            "k={k}, width={width}, elasticity={elasticity}"
        );
        assert_relative_eq!(elasticity, expected, max_relative = 1e-13);
    }
    // The excess over one is about 1.2e-104, so the result rounds to one.
    assert_eq!(tail_elasticity(500., 60.), 1.);
}

#[test]
fn later_expiry_without_selected_quotes_handles_extreme_extrapolated_width() -> Result<()> {
    // Total width grows from 0.08 to 80, where the Black put approaches
    // the strike and both tail slopes reach their estimation floors.
    let fit = unfold(&quoted_then_empty(80., 1e-6, 1.))?;
    assert!(fit.audit.as_ref().unwrap().passed, "{:?}", fit.audit);
    assert_eq!(fit.surface.view().curve(1).tails(), (2., 2.));
    Ok(())
}

#[test]
fn empty_first_expiry_uses_its_own_width_and_respects_explicit_tails() -> Result<()> {
    let mut empty = ExpiryQuotes::new(
        0.25,
        vec![Quote::ask_only(crate::OptionKind::Put, 180., 80.1)],
    );
    let strikes = (50..=160).step_by(5).map(f64::from).collect::<Vec<_>>();
    let mut quoted = make_expiry(0.3, 1., 0.001, &strikes);
    for expiry in [&mut empty, &mut quoted] {
        expiry.delivery = Some("A".into());
        expiry.public_forward = Some(100.);
    }
    let chain = OptionChain::new(
        ContractSpec::linear_futures(European, crate::PremiumStyle::FuturesStyle),
        0.001,
        vec![empty, quoted],
    );
    let fit = unfold(&chain)?;
    assert!(fit.audit.as_ref().unwrap().passed, "{:?}", fit.audit);
    let near = fit.surface.view().curve(0);
    let far = fit.surface.view().curve(1);
    assert!(
        near.breaks()[0] > far.breaks()[0] && near.breaks().last() < far.breaks().last(),
        "{:?} vs {:?}",
        near.breaks(),
        far.breaks()
    );
    assert!(
        near.tails().0 > far.tails().0 && near.tails().1 > far.tails().1,
        "{:?} vs {:?}",
        near.tails(),
        far.tails()
    );

    // Explicit values below the reference estimation bounds apply to both.
    let mut cfg = crate::FitConfig::default();
    cfg.spline.left_tail_alpha = Some(1.75);
    cfg.spline.right_tail_lambda = Some(0.75);
    let fixed = crate::unfold_with(&chain, &cfg)?;
    for i in 0..2 {
        assert_eq!(fixed.surface.view().curve(i).tails(), (1.75, 0.75));
    }
    Ok(())
}

#[test]
fn overflowing_join_identifies_the_expiry_that_extended_the_wing() {
    let mut expiry = ExpiryQuotes::new(1., vec![Quote::call(1., 0.09, 0.11)]);
    expiry.public_forward = Some(1.);
    expiry.delivery = Some("A".into());
    let mut earlier = expiry.clone();
    earlier.maturity = 0.5;
    earlier
        .quotes
        .push(Quote::ask_only(crate::OptionKind::Call, f64::MAX, 0.01));
    let chain = OptionChain::new(
        ContractSpec::linear_futures(European, crate::PremiumStyle::FuturesStyle),
        0.001,
        vec![expiry, earlier],
    );
    let err = unfold(&chain).unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::InvalidInput, "{err:?}");
    assert_eq!(err.expiry_indices(), &[1], "{err:?}");
}

#[test]
fn high_vol_leaps_extends_left_join_past_mode_while_keeping_bounded_modes() -> Result<()> {
    // Shared delivery with a razor-sharp 3.6-day expiry and a 2Y high-vol LEAPS
    // (w = 1.05 * sqrt(2) ~ 1.485, lognormal mode at -1.5 * w^2 ~ -3.31).
    let short_strikes = [94., 96., 98., 100., 102., 104., 106.];
    let leaps_strikes = [
        5., 10., 15., 20., 30., 40., 50., 60., 75., 90., 100., 115., 130., 150., 180., 220.,
    ];
    let chain = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![
            make_expiry(0.30, 0.01, 0.02, &short_strikes),
            make_expiry(1.05, 2.0, 0.10, &leaps_strikes),
        ],
    );
    let fit = unfold(&chain)?;
    assert!(fit.audit.as_ref().unwrap().passed, "{:?}", fit.audit);

    // Adding a wide, shallow long expiry must leave the short expiry's
    // joins and decay intact, including the variance contributed by both wings.
    let short_only = unfold(&OptionChain::new(
        chain.spec,
        chain.tick,
        vec![chain.expiries[0].clone()],
    ))?;
    assert!(
        short_only.audit.as_ref().unwrap().passed,
        "{:?}",
        short_only.audit
    );
    let near = fit.surface.view().curve(0);
    let far = fit.surface.view().curve(1);
    let standalone = short_only.surface.view().curve(0);
    assert_eq!(near.breaks().first(), standalone.breaks().first());
    assert_eq!(near.breaks().last(), standalone.breaks().last());
    assert_eq!(near.tails(), standalone.tails());
    assert!(
        near.tails().0 > far.tails().0 && near.tails().1 > far.tails().1,
        "{:?} vs {:?}",
        near.tails(),
        far.tails()
    );
    let variance = fit
        .surface
        .expiry(0)
        .unwrap()
        .model_free_variance()?
        .variance;
    let baseline = short_only
        .surface
        .expiry(0)
        .unwrap()
        .model_free_variance()?
        .variance;
    assert_relative_eq!(variance, baseline, max_relative = 0.01);

    // Default tail exponent stays >= 2 so density remains bounded at 0+ and
    // every expiry in the shared delivery keeps a well-defined mode.
    let (power, _) = fit.surface.view().curve(1).tails();
    assert!(power >= 2.0, "default left power dropped below 2: {power}");
    for j in 0..2 {
        let mode = listed_expiry(fit.surface.view(), j)
            .unwrap()
            .distribution()
            .mode()?;
        assert!(
            mode.is_some(),
            "expiry {j} lost its distribution mode under shared high-vol delivery"
        );
    }

    // Left join extends past the high-vol lognormal mode exp(-1.5 * w^2) so
    // the spline resolves the left mode instead of truncating it into the tail.
    let w_leaps = 1.05 * 2.0_f64.sqrt();
    let left_join = fit.surface.view().curve(1).breaks()[0];
    assert!(
        left_join < (-1.5 * w_leaps * w_leaps).exp(),
        "left join {left_join} did not clear lognormal mode {}",
        (-1.5 * w_leaps * w_leaps).exp()
    );
    let mut unsmoothed = crate::FitConfig::default();
    unsmoothed.spline.density_smooth = 0.0;
    let clean_fit = crate::unfold_with(&chain, &unsmoothed)?;
    assert!(
        clean_fit.audit.as_ref().unwrap().passed,
        "{:?}",
        clean_fit.audit
    );
    assert_eq!(
        clean_fit.diagnostics.quote_fit.inside_spread_pct, 100.0,
        "{:?}",
        clean_fit.diagnostics.quote_fit
    );
    Ok(())
}
