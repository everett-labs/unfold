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

//! Quote screening, outlier containment, one-sided bounds and quote selection policies.

use approx::abs_diff_eq;
use approx::assert_abs_diff_eq;
use approx::assert_abs_diff_ne;
use tests_integration::load_fixture;
use tests_integration::reference_call;
use unfold_core::ContractSpec;
use unfold_core::ErrorKind;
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

#[derive(Clone, Copy, Debug)]
enum QuoteChange {
    High,
    Low,
    Missing,
}

fn changed_chain(
    chain: &OptionChain,
    change: QuoteChange,
    legs: &[(OptionKind, f64)],
) -> OptionChain {
    let mut input = chain.clone();
    let quotes = &mut input.expiries[1].quotes;
    for &(kind, strike) in legs {
        let i = quotes
            .iter()
            .position(|q| (q.kind, q.strike) == (kind, strike))
            .unwrap();
        let q = &mut quotes[i];
        let mid = (q.bid.unwrap() + q.ask.unwrap()) / 2.0;
        let tick = q.tick.unwrap_or(chain.tick);
        let bad = match change {
            QuoteChange::High => 1.45 * mid + 3.0 * tick,
            QuoteChange::Low => 0.55 * mid,
            QuoteChange::Missing => {
                quotes.remove(i);
                continue;
            }
        };
        q.bid = Some(bad - tick);
        q.ask = Some(bad + tick);
    }
    input
}

fn check_carry(chain: &OptionChain, clean: &Surface, changed: &Surface) {
    let before = clean.expiry(1).unwrap();
    let after = changed.expiry(1).unwrap();
    let tolerance = 10.0 * chain.tick;
    assert_abs_diff_eq!(after.forward(), before.forward(), epsilon = tolerance);
    assert_abs_diff_eq!(
        after.discount_factor().unwrap(),
        before.discount_factor().unwrap(),
        epsilon = 0.001
    );
    if chain.spec.is_american() {
        let dividend = |s: &Surface| {
            let [event] = s.carry().dividends().unwrap() else {
                panic!("expected a single dividend");
            };
            assert_eq!(
                (event.earliest, event.latest),
                (chain.expiries[0].maturity, chain.expiries[1].maturity)
            );
            event.present_value
        };
        assert_abs_diff_eq!(dividend(changed), dividend(clean), epsilon = tolerance);
    }
}

fn check_quote_recovery(
    chain: &OptionChain,
    change: QuoteChange,
    legs: &[(OptionKind, f64)],
) -> Result<Surface> {
    let mut input = changed_chain(chain, change, legs);
    let surface = audited_surface(&input)?;

    input.expiries[1]
        .quotes
        .retain(|q| !legs.contains(&(q.kind, q.strike)));
    let global = score_quotes(&surface, &input, 1e-4)?;
    input.expiries = vec![input.expiries.swap_remove(1)];
    let local = score_quotes(&surface, &input, 1e-4)?;
    assert!(
        local.within_one_tick_pct >= 89.0 && global.within_one_tick_pct >= 95.0,
        "{change:?} {legs:?}: local {local:?}, global {global:?}"
    );

    // Require both original legs at each affected strike, including held-out calls.
    input.expiries[0] = chain.expiries[1].clone();
    input.expiries[0]
        .quotes
        .retain(|q| legs.iter().any(|&(_, k)| q.strike == k));
    let pairs = score_quotes(&surface, &input, 1e-4)?;
    assert_eq!(pairs.n_evaluated_quotes, 2 * legs.len());
    assert_eq!(
        pairs.within_one_tick_pct, 100.0,
        "{change:?} {legs:?}: {pairs:?}"
    );
    Ok(surface)
}

fn check_change(
    chain: &OptionChain,
    clean: &Surface,
    change: QuoteChange,
    legs: &[(OptionKind, f64)],
) -> Result<()> {
    let surface = check_quote_recovery(chain, change, legs)?;
    let before = clean.expiry(1).unwrap();
    let after = surface.expiry(1).unwrap();
    let (median, max) = iv_shifts(before, before, after)?;
    assert!(
        median <= 0.35 && max <= 1.25,
        "{change:?} {legs:?}: median {median} vp, max {max} vp"
    );
    check_carry(chain, clean, &surface);
    Ok(())
}

fn european_futures_chain(forward: f64, tick: f64, quotes: Vec<Quote>) -> OptionChain {
    let mut expiry = ExpiryQuotes::new(1.0, quotes);
    expiry.public_forward = Some(forward);
    let spec = ContractSpec::linear_futures(European, FuturesStyle);
    OptionChain::new(spec, tick, vec![expiry])
}

fn max_price_gap(actual: &[f64], reference: &[f64]) -> f64 {
    assert!(!actual.is_empty() && actual.len() == reference.len());
    actual
        .iter()
        .zip(reference)
        .map(|(&a, &b)| {
            assert!(a.is_finite() && b.is_finite());
            (a - b).abs()
        })
        .fold(0.0, f64::max)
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

fn check_quote_selection(
    name: &str,
    chain: &OptionChain,
    quote_selection: QuoteSelection,
) -> Result<(Surface, usize)> {
    let cfg = FitConfig {
        quote_selection,
        ..FitConfig::default()
    };
    let fit = unfold_with(chain, &cfg)?;
    let surface = &fit.surface;
    assert_eq!(surface.quote_selection(), quote_selection, "{name}");
    assert_eq!(surface.n_expiries(), chain.expiries.len());

    let expected = chain
        .expiries
        .iter()
        .zip(surface.expiries())
        .map(|(input, expiry)| {
            assert_eq!(input.maturity, expiry.maturity());
            count_qualifying_quotes(&input.quotes, expiry.forward(), quote_selection)
        })
        .sum();
    assert_eq!(
        fit.diagnostics.quote_fit.n_evaluated_quotes, expected,
        "{name} {quote_selection:?}"
    );
    assert_eq!(
        score_quotes(surface, chain, 0.0)?.n_evaluated_quotes,
        expected,
        "{name} {quote_selection:?}"
    );
    Ok((fit.surface, expected))
}

fn count_qualifying_quotes(quotes: &[Quote], forward: f64, selection: QuoteSelection) -> usize {
    let cutoff = forward * (1.0 - 1e-12);
    quotes
        .iter()
        .filter(|q| q.bid.is_some() && q.ask.is_some())
        .filter(|q| {
            selection == QuoteSelection::All
                || match q.kind {
                    Call => q.strike >= cutoff,
                    Put => q.strike < cutoff,
                }
        })
        .count()
}

#[test]
fn low_inverse_call_does_not_displace_clean_neighbours() -> Result<()> {
    let clean = load_fixture("syn_crypto_inverse_pure");
    let mut poisoned = clean.clone();
    let target = poisoned.expiries[1]
        .quotes
        .iter_mut()
        .find(|q| q.kind == Call && q.strike == 51_000.0)
        .unwrap();
    let tick = target.tick.unwrap_or(clean.tick);
    let low = 0.55 * (target.bid.unwrap() + target.ask.unwrap()) / 2.0;
    target.bid = Some(low - tick);
    target.ask = Some(low + tick);

    let fit = unfold(&poisoned)?;
    assert!(fit.audit.as_ref().is_some_and(|a| a.passed));
    let expiry = fit.surface.expiry(1).unwrap();
    for quote in &clean.expiries[1].quotes {
        let price = expiry.price(quote.kind, quote.strike)?;
        let tick = quote.tick.unwrap_or(clean.tick);
        let range = quote.bid.unwrap() - tick..=quote.ask.unwrap() + tick;
        assert!(
            range.contains(&price),
            "{quote:?}: {price} outside {range:?}"
        );
    }
    Ok(())
}

#[test]
fn an_isolated_high_inverse_quote_stays_local_across_expiries() -> Result<()> {
    let input = load_fixture("syn_crypto_inverse_pure");
    let base = audited_surface(&input)?;
    // Hold carry fixed in the second run to isolate the spline's response.
    let mut pinned = input.clone();
    assert_eq!(pinned.expiries.len(), base.carry().forwards().len());
    for (slice, &f) in pinned.expiries.iter_mut().zip(base.carry().forwards()) {
        slice.public_forward = Some(f);
    }
    for (chain, clean, fixed) in [
        (&input, base, false),
        (&pinned, audited_surface(&pinned)?, true),
    ] {
        for (kind, strike) in [(Put, 46_000.0), (Call, 53_500.0)] {
            let mut removed = chain.clone();
            let quotes = &mut removed.expiries[1].quotes;
            let i = quotes
                .iter()
                .position(|q| q.kind == kind && q.strike == strike)
                .unwrap();
            let q = quotes.remove(i);
            let without = audited_surface(&removed)?;
            let tick = q.tick.unwrap_or(chain.tick);
            let mid = 1.45 * (q.bid.unwrap() + q.ask.unwrap()) / 2.0 + 3.0 * tick;
            let mut raised = chain.clone();
            raised.expiries[1].quotes[i].bid = Some(mid - tick);
            raised.expiries[1].quotes[i].ask = Some(mid + tick);
            let poisoned = audited_surface(&raised)?;
            let price = poisoned.expiry(1).unwrap().price(kind, strike)?;
            assert!(price < mid - tick);
            assert!((q.bid.unwrap() - tick..=q.ask.unwrap() + tick).contains(&price));

            // Score every untouched OTM contract, then just the affected expiry.
            let global = score_quotes(&poisoned, &removed, 0.0)?;
            removed.expiries = vec![removed.expiries.swap_remove(1)];
            let local = score_quotes(&poisoned, &removed, 0.0)?;
            assert_eq!(
                (global.n_evaluated_quotes, local.n_evaluated_quotes),
                (52, 22)
            );
            assert_eq!(global.within_one_tick_pct, 100.0);
            assert_eq!(local.within_one_tick_pct, 100.0);

            for j in 0..3 {
                let base = clean.expiry(j).unwrap();
                let fitted = poisoned.expiry(j).unwrap();
                let (vs_clean, _) = iv_shifts(base, base, fitted)?;
                let (vs_removed, _) = iv_shifts(base, without.expiry(j).unwrap(), fitted)?;
                let limit = if j == 1 { 0.05 } else { 0.01 };
                let removal_limit = if fixed { 0.001 } else { limit };
                assert!(
                    abs_diff_eq!(vs_clean, 0.0, epsilon = limit)
                        && abs_diff_eq!(vs_removed, 0.0, epsilon = removal_limit),
                    "{kind:?} K={strike}, fixed={fixed}, expiry {j}: {vs_clean} vp vs clean, {vs_removed} vp vs removal"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn missing_american_calls_preserve_the_dividend_and_remaining_quotes() -> Result<()> {
    let chain = load_fixture("syn_american_discrete_div");
    let clean = audited_surface(&chain)?;
    let [dividend] = clean.carry().dividends().unwrap() else {
        panic!("expected one discrete dividend");
    };
    let [first, second, ..] = &chain.expiries[..] else {
        panic!("missing payment window")
    };
    assert!(
        (0.1..5.0).contains(&dividend.estimated_cash),
        "unexpected cash dividend: {}",
        dividend.estimated_cash
    );
    assert!((first.maturity..second.maturity).contains(&dividend.estimated_time));
    for strike in [101.5, 104.9, 108.5] {
        check_change(&chain, &clean, QuoteChange::Missing, &[(Call, strike)])?;
    }
    Ok(())
}

#[test]
fn bad_american_quotes_do_not_move_the_dividend_or_opposite_leg() -> Result<()> {
    use QuoteChange::High;
    use QuoteChange::Low;
    let chain = load_fixture("syn_american_discrete_div");
    let clean = audited_surface(&chain)?;
    check_change(&chain, &clean, High, &[(Call, 101.5)])?;
    check_change(&chain, &clean, Low, &[(Put, 98.1)])?;
    check_change(&chain, &clean, High, &[(Put, 91.8), (Call, 104.9)])?;
    // Two calls bias parity in the same direction, so their errors cannot cancel.
    let raised = changed_chain(&chain, High, &[(Call, 101.5), (Call, 108.5)]);
    check_carry(&chain, &clean, &audited_surface(&raised)?);
    Ok(())
}

#[test]
fn adjacent_high_american_calls_cannot_displace_their_neighbours() -> Result<()> {
    let chain = load_fixture("syn_american_discrete_div");
    check_quote_recovery(&chain, QuoteChange::High, &[(Call, 101.5), (Call, 104.9)])?;
    Ok(())
}

#[test]
fn upfront_american_fit_ignores_only_deep_itm_prices() -> Result<()> {
    // No call/put pairs: changing a price cannot move the published
    // forward through parity. Keep the strikes fixed across each edit.
    let tick = 0.01;
    let atm = 3.99;
    let response = |style, kind, k, quote_selection| -> Result<f64> {
        let price = |shift| {
            let bid = 5.65 + shift;
            let quote = if kind == Call {
                Quote::call
            } else {
                Quote::put
            };
            let quotes = vec![
                Quote::put(90., 0.69, 0.71),
                Quote::call(100., atm - tick, atm + tick),
                Quote::call(110., 0.94, 0.96),
                quote(k, bid, bid + tick),
            ];
            let mut expiry = ExpiryQuotes::new(0.25, quotes);
            expiry.public_forward = Some(100.);
            let spec = ContractSpec::linear_futures(American, style);
            let input = OptionChain::new(spec, tick, vec![expiry]);
            let config = FitConfig {
                quote_selection,
                ..Default::default()
            };
            let fit = unfold_with(&input, &config)?;
            assert!(fit.audit.unwrap().passed);
            let fitted = fit.surface.expiry(0).unwrap();
            assert_abs_diff_eq!(fitted.price(Call, 100.)?, atm, epsilon = 2. * tick);
            fitted.price(kind, k)
        };
        Ok(price(0.10)? - price(0.)?)
    };
    for (kind, near, deep) in [(Call, 97.01, 96.99), (Put, 102.99, 103.01)] {
        for style in [Upfront, FuturesStyle] {
            for strike in [near, deep] {
                let movement = |selection| response(style, kind, strike, selection);
                for selection in [QuoteSelection::All, QuoteSelection::ContractDefault] {
                    if style == Upfront && strike == deep {
                        assert_eq!(movement(selection)?, 0.);
                    } else {
                        assert_abs_diff_eq!(movement(selection)?, 0.10, epsilon = tick);
                    }
                }
                assert_eq!(movement(QuoteSelection::OtmOnly)?, 0.);
            }
        }
    }
    Ok(())
}

#[test]
fn lone_american_substitutes_must_respect_surviving_otm_quotes() -> Result<()> {
    let spec = ContractSpec::linear_futures(American, FuturesStyle);
    let fit_price = |quote_selection, kind, bid| -> Result<f64> {
        let cfg = FitConfig {
            quote_selection,
            ..Default::default()
        };
        let quotes = match kind {
            Put => vec![
                Quote::call(115.0, 1.0, 1.01),
                Quote::call(105.0, 3.0, 3.01),
                Quote::put(110.0, bid, bid + 0.01),
                // C108 alone would allow P110 at 13.50. C105 rules it out.
                Quote::call(108.0, 1.5, 4.0),
            ],
            Call => vec![
                Quote::put(85.0, 1.0, 1.01),
                Quote::put(95.0, 3.0, 3.01),
                Quote::call(90.0, bid, bid + 0.01),
            ],
        };
        let target = quotes[2].strike;
        let mut expiry = ExpiryQuotes::new(0.25, quotes);
        expiry.public_forward = Some(100.0);
        let input = OptionChain::new(spec, 0.01, vec![expiry]);
        let fit = unfold_with(&input, &cfg)?;
        assert!(fit.audit.unwrap().passed);
        let pricer = fit.surface.expiry(0).unwrap().pricer();
        for q in &input.expiries[0].quotes[..2] {
            let price = pricer.price(q.kind, q.strike)?;
            let range = q.bid.unwrap() - input.tick..=q.ask.unwrap() + input.tick;
            assert!(range.contains(&price), "{q:?} moved to {price}");
        }
        pricer.price(kind, target)
    };
    for quote_selection in [QuoteSelection::All, QuoteSelection::ContractDefault] {
        let price = |kind, bid| fit_price(quote_selection, kind, bid);
        // At zero rates the ITM side is worth its OTM opposite plus ten.
        for (kind, high) in [(Put, 13.50), (Call, 14.00)] {
            assert!(price(kind, 10.60)? > 10.61);
            assert!(price(kind, high)? < high);
            assert_abs_diff_eq!(price(kind, 11.50)?, 11.505, epsilon = 0.015);
            assert_abs_diff_eq!(price(kind, 11.75)?, 11.755, epsilon = 0.015);
        }
    }
    Ok(())
}

#[test]
fn bad_european_quotes_do_not_shift_the_forward_or_nearby_prices() -> Result<()> {
    use QuoteChange::High;
    use QuoteChange::Low;
    let chain = load_fixture("ext_ultra_low_vol");
    let clean = audited_surface(&chain)?;
    let check = |change, legs: &[_]| check_change(&chain, &clean, change, legs);
    for strike in [1.0926, 1.0966] {
        check(Low, &[(Put, strike)])?;
    }
    check(High, &[(Put, 1.0652), (Put, 1.0926), (Call, 1.1249)])?;
    check(Low, &[(Put, 1.0808), (Put, 1.0887), (Put, 1.0966)])
}

#[test]
fn a_coarser_tick_limits_the_influence_of_a_conflicting_put() -> Result<()> {
    let mut input = european_futures_chain(
        100.0,
        0.01,
        vec![
            Quote::put(98.0, 3.21, 3.22),
            Quote::put(99.0, 3.00, 3.01),
            Quote::put(99.5, 2.80, 2.81),
            Quote::call(100.0, 1.50, 1.51),
        ],
    );
    let prices = |chain: &OptionChain| -> Result<Vec<f64>> {
        let fit = unfold(chain)?;
        assert!(fit.audit.unwrap().passed);
        fit.surface
            .expiry(0)
            .unwrap()
            .prices(&[(Put, 98.0), (Call, 100.0)])
    };
    // All four quotes conflict. A coarse P99 should pull its neighbours
    // materially less than a tight P99, measured against removing only P99.
    let tight = prices(&input)?;
    input.expiries[0].quotes[1].tick = Some(0.25);
    let coarse = prices(&input)?;
    input.expiries[0].quotes.remove(1);
    let without = prices(&input)?;
    let pull = max_price_gap(&tight, &without);
    assert!(pull > input.tick);
    assert!(max_price_gap(&coarse, &without) < 0.1 * pull);
    Ok(())
}

#[test]
fn widespread_conflicts_do_not_displace_a_clean_later_expiry() -> Result<()> {
    // Two thirds of the short calls disagree. The longer expiry shares the
    // delivery but has calendar slack and a consistent decreasing convex book.
    let expiry = |maturity, variance, shifts: [f64; 3]| {
        let calls = (0..13)
            .map(|i| {
                let x = i as f64;
                let bid = 100.0 * reference_call(1.0 + x / 100.0, variance) - 0.02 + shifts[i % 3];
                Quote::call(100.0 + x, bid, bid + 0.04)
            })
            .collect();
        let mut e = ExpiryQuotes::new(maturity, calls);
        e.delivery = Some("same-future".into());
        e.public_forward = Some(100.0);
        e
    };
    let spec = ContractSpec::linear_futures(European, FuturesStyle);
    let near = expiry(1.0, 0.04, [0.0, 0.70, -0.70]);
    let far = expiry(2.0, 0.08, [0.0; 3]);
    let input = OptionChain::new(spec, 0.01, vec![near, far]);
    let fit = unfold(&input)?;
    let audit = fit.audit.unwrap();
    assert!(audit.passed && audit.calendar.unwrap().checked_pairs == 1);
    let later = fit.surface.expiry(1).unwrap();
    for q in &input.expiries[1].quotes {
        let price = later.price(Call, q.strike)?;
        assert!(
            (q.bid.unwrap() - input.tick..=q.ask.unwrap() + input.tick).contains(&price),
            "{q:?} moved to {price}"
        );
    }
    Ok(())
}

#[test]
fn wide_spread_does_not_hide_a_low_inner_ask() -> Result<()> {
    for (kind, step) in [(Call, 1.0), (Put, -1.0)] {
        let quote = match kind {
            Call => Quote::call,
            Put => Quote::put,
        };
        // The first ask crosses the next tight bid. A wide spread sits
        // between them. The unaffected outer quotes follow a single smile.
        let forward = 100.0 - 2.0 * step;
        let mid = |k: f64| {
            let c = forward * reference_call(k / forward, 0.01);
            if kind == Call { c } else { c + k - forward }
        };
        let low = mid(100.0 + 2.0 * step) - 0.10;
        let mut quotes = vec![
            quote(100.0, low - 0.01, low),
            quote(100.0 + step, low - 0.01, mid(100.0 + step) + 0.10),
        ];
        for i in 2..=6 {
            let k = 100.0 + f64::from(i) * step;
            quotes.push(quote(k, mid(k) - 0.005, mid(k) + 0.005));
        }
        let chain = european_futures_chain(forward, 1.0 / 16.0, quotes);
        let fit = unfold(&chain)?;
        assert!(fit.audit.as_ref().is_some_and(|a| a.passed));
        let expiry = fit.surface.expiry(0).unwrap();
        assert!(expiry.price(kind, 100.0)? > low, "{kind:?}");
        for q in &chain.expiries[0].quotes[1..] {
            let price = expiry.price(kind, q.strike)?;
            let range = q.bid.unwrap() - chain.tick..=q.ask.unwrap() + chain.tick;
            assert!(range.contains(&price), "{q:?}: {price} outside {range:?}");
        }
    }
    Ok(())
}

#[test]
fn uneven_strikes_do_not_amplify_a_sub_tick_bid_into_an_outlier() -> Result<()> {
    // The middle bid is 0.8 ticks above the chord, but extrapolating to 105
    // makes the same discrepancy look like a two-tick shortfall.
    let quotes = [
        Quote::call(100.0, 10.00, 10.01),
        Quote::call(102.0, 9.03, 9.04),
        Quote::call(105.0, 7.53, 7.54),
        Quote::call(106.0, 7.10, 7.11),
    ];
    let fit = unfold(&european_futures_chain(100.0, 0.01, quotes[..3].to_vec()))?;
    assert!(fit.audit.as_ref().is_some_and(|a| a.passed));
    assert_eq!(fit.diagnostics.quote_fit.n_evaluated_quotes, 3);
    assert_eq!(fit.diagnostics.quote_fit.within_one_tick_pct, 100.0);

    let chain = european_futures_chain(100.0, 0.01, quotes.into());
    let fit = unfold(&chain)?;
    assert!(fit.audit.as_ref().is_some_and(|a| a.passed));
    assert_eq!(fit.diagnostics.quote_fit.n_evaluated_quotes, 4);
    assert!(fit.diagnostics.quote_fit.max_outside_ticks <= 2.0);

    // Isolate screening from the cost of fitting the sharp bend at 105.
    let mut cfg = FitConfig::default();
    cfg.spline.density_smooth = 0.0;
    let fit = unfold_with(&chain, &cfg)?;
    assert!(fit.audit.as_ref().is_some_and(|a| a.passed));
    assert_eq!(fit.diagnostics.quote_fit.n_evaluated_quotes, 4);
    assert_eq!(fit.diagnostics.quote_fit.within_one_tick_pct, 100.0);
    Ok(())
}

#[test]
fn a_lone_low_quote_does_not_displace_the_opposite_side() -> Result<()> {
    for (lone, step) in [
        (Quote::put(99.0, 9.30, 9.31), 1.0),
        (Quote::call(101.0, 9.30, 9.31), -1.0),
    ] {
        let quote = match lone.kind {
            Put => Quote::call,
            Call => Quote::put,
        };
        let quotes = vec![
            lone,
            quote(100.0, 10.00, 10.01),
            quote(100.0 + step, 9.50, 9.51),
            quote(100.0 + 2.0 * step, 9.00, 9.01),
            quote(100.0 + 3.0 * step, 8.50, 8.51),
        ];
        let chain = european_futures_chain(100.0, 0.01, quotes);
        // Include the ATM put as well as the ATM call in this symmetric test.
        let config = FitConfig {
            quote_selection: QuoteSelection::All,
            ..FitConfig::default()
        };
        let fit = unfold_with(&chain, &config)?;
        assert!(fit.audit.as_ref().is_some_and(|a| a.passed));
        let expiry = fit.surface.expiry(0).unwrap();
        // Fitting the lone quote 20 ticks below the line forces a compromise
        // at the forward. Limit how far it can pull the rest of the curve.
        for q in &chain.expiries[0].quotes[1..] {
            let price = expiry.price(q.kind, q.strike)?;
            let tolerance = if q.strike == 100.0 { 12.0 } else { 6.0 } * chain.tick;
            let range = q.bid.unwrap() - tolerance..=q.ask.unwrap() + tolerance;
            assert!(range.contains(&price), "{q:?}: {price} outside {range:?}");
        }
    }
    Ok(())
}

#[test]
fn american_dividend_put_remains_in_the_fit() -> Result<()> {
    let chain = load_fixture("syn_american_discrete_div");
    let config = FitConfig {
        quote_selection: QuoteSelection::OtmOnly,
        ..Default::default()
    };
    let mut raised = chain.clone();
    let put = raised
        .expiries
        .last_mut()
        .unwrap()
        .quotes
        .iter_mut()
        .find(|q| q.kind == Put && q.strike == 104.1)
        .unwrap();
    *put.bid.as_mut().unwrap() += 0.10;
    *put.ask.as_mut().unwrap() += 0.10;
    let price = |input: &OptionChain| {
        let fit = unfold_with(input, &config)?;
        assert!(fit.audit.unwrap().passed);
        let expiry = fit.surface.expiry_by_label("2028-06-16").unwrap();
        assert!(104.1 < expiry.forward());
        expiry.price(Put, 104.1)
    };
    // A dropped quote cannot transmit an upward edit to the surface.
    let response = price(&raised)? - price(&chain)?;
    assert!(response > 0.1 * chain.tick && response < 0.10, "{response}");
    Ok(())
}

#[test]
fn american_futures_use_the_forward_for_immediate_exercise() -> Result<()> {
    for (name, premium_style) in [
        ("syn_futures_style_margin", FuturesStyle),
        ("ext_limit_up_fut", Upfront),
    ] {
        let mut chain = load_fixture(name);
        chain.spec = ContractSpec::linear_futures(American, premium_style);
        let fit = unfold(&chain)?;
        assert_eq!(fit.surface.expiries().len(), chain.expiries.len());
        for expiry in fit.surface.expiries() {
            let f = expiry.forward();
            if premium_style == Upfront {
                assert!(expiry.zero_rate().expect("upfront rate") > 0.0);
                // At zero strike the discounted European call falls below immediate exercise.
                let k = 0.0;
                let floor = (f - k).abs();
                assert!(expiry.european_price(Call, k)? < floor);
                assert!(expiry.price(Call, k)? >= floor);
                assert!(expiry.early_exercise_premium(Call, k)? > 0.0);
            }
            let scale = expiry.prepaid_forward().unwrap_or(f);
            let normalized = expiry.pricer().normalized();
            let contracts = [(Call, 0.9 * f), (Put, 1.1 * f)];
            let prices = expiry.prices(&contracts)?;
            assert_eq!(prices.len(), contracts.len());
            for ((kind, k), price) in contracts.into_iter().zip(prices) {
                assert!(price >= (f - k).abs());
                assert_eq!(price, expiry.price(kind, k)?);
                assert_abs_diff_eq!(
                    normalized.price(kind, k / f)?,
                    price / scale,
                    epsilon = 1e-10
                );
                let european = expiry.european_price(kind, k)?;
                let premium = expiry.early_exercise_premium(kind, k)?;
                assert_eq!(price - european, premium);
                if premium_style == Upfront {
                    assert!(price > european && premium > 0.0, "{kind:?} K={k}");
                } else {
                    assert!(
                        abs_diff_eq!(premium, 0.0, epsilon = 1e-10 * f),
                        "{kind:?} K={k}: premium={premium}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn one_sided_quotes_do_not_create_parity_pairs() {
    let chain = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![ExpiryQuotes::new(
            0.25,
            vec![
                Quote::ask_only(OptionKind::Call, 100.0, 2.5),
                Quote::bid_only(OptionKind::Put, 100.0, 2.0),
            ],
        )],
    );
    chain.validate().unwrap();
    assert_eq!(
        unfold(&chain).unwrap_err().kind(),
        ErrorKind::InsufficientQuotes
    );
}

#[test]
fn one_sided_quotes_act_as_price_bounds_and_skip_scoring() -> Result<()> {
    let strike = 102.5;
    let mut quotes = Vec::new();
    for k in [90.0, 95.0, 100.0, 105.0, 110.0] {
        let call = 100.0 * reference_call(k / 100.0, 0.01);
        let put = call - (100.0 - k);
        quotes.push(Quote::call(k, call - 0.05, call + 0.05));
        quotes.push(Quote::put(k, put - 0.05, put + 0.05));
    }
    let two_sided = quotes.len();
    let chain = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![ExpiryQuotes::new(0.25, quotes)],
    );
    let price = |extra: Option<Quote>| -> Result<f64> {
        let mut input = chain.clone();
        input.expiries[0].quotes.extend(extra);
        let fit = unfold(&input)?;
        assert!(fit.audit.expect("audit").passed);
        assert_eq!(fit.diagnostics.quote_fit.n_evaluated_quotes, two_sided);
        let expiry = fit.surface.expiry(0).expect("fitted expiry");
        let call = expiry.european_price(Call, strike)?;
        assert!(call.is_finite());
        Ok(call)
    };

    let baseline = price(None)?;
    let high = baseline + 5.0 * chain.tick;
    let low = baseline - 5.0 * chain.tick;
    let bid = price(Some(Quote::bid_only(Call, strike, high)))?;
    let ask = price(Some(Quote::ask_only(Call, strike, low)))?;
    assert_abs_diff_ne!(bid, baseline, epsilon = chain.tick);
    assert_abs_diff_ne!(ask, baseline, epsilon = chain.tick);
    assert_abs_diff_eq!(bid, high, epsilon = chain.tick);
    assert_abs_diff_eq!(ask, low, epsilon = chain.tick);

    // Nonbinding quotes should leave the fit within a fraction of a tick.
    for quote in [
        Quote::bid_only(Call, strike, low),
        Quote::ask_only(Call, strike, high),
    ] {
        assert_abs_diff_eq!(price(Some(quote))?, baseline, epsilon = 0.25 * chain.tick);
    }
    Ok(())
}

#[test]
fn quote_selection_rejects_all_for_inverse() {
    let chain = load_fixture("syn_crypto_inverse_pure");
    let mut cfg = FitConfig {
        quote_selection: QuoteSelection::OtmOnly,
        ..FitConfig::default()
    };
    unfold_with(&chain, &cfg).unwrap();
    cfg.quote_selection = QuoteSelection::All;
    let err = unfold_with(&chain, &cfg).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
}

#[test]
fn quote_selection_controls_whether_an_itm_call_moves_the_fit() -> Result<()> {
    // The pairs anchor the forward at 100. The 95 call has no put to affect carry.
    let chain = |shift| {
        let quotes = vec![
            Quote::call(90.0, 10.99, 11.01),
            Quote::put(90.0, 0.99, 1.01),
            Quote::call(95.0, 6.99 + shift, 7.01 + shift),
            Quote::call(100.0, 3.99, 4.01),
            Quote::put(100.0, 3.99, 4.01),
            Quote::call(110.0, 0.99, 1.01),
            Quote::put(110.0, 10.99, 11.01),
        ];
        OptionChain::new(
            ContractSpec::linear_spot(European),
            0.01,
            vec![ExpiryQuotes::new(0.25, quotes)],
        )
    };
    let shift = 0.25;
    let price_change = |quote_selection| -> Result<f64> {
        let cfg = FitConfig {
            quote_selection,
            ..FitConfig::default()
        };
        let before = unfold_with(&chain(0.0), &cfg)?.surface;
        let after = unfold_with(&chain(shift), &cfg)?.surface;
        let a = before.expiry(0).unwrap();
        let b = after.expiry(0).unwrap();
        assert!(a.forward() > 95.0);
        assert_eq!(a.forward(), b.forward());
        assert_eq!(a.discount_factor().unwrap(), b.discount_factor().unwrap());
        Ok(b.european_price(Call, 95.0)? - a.european_price(Call, 95.0)?)
    };
    assert_eq!(price_change(QuoteSelection::OtmOnly)?, 0.0);
    assert!(price_change(QuoteSelection::All)? > shift / 2.0);
    Ok(())
}

#[test]
fn quote_selection_preserves_european_carry_and_drives_evaluation() -> Result<()> {
    for name in [
        "ext_bimodal_event",
        "syn_futures_style_margin",
        "syn_american_discrete_div",
        "ext_limit_up_fut",
    ] {
        let chain = load_fixture(name);
        let (all, n_all) = check_quote_selection(name, &chain, QuoteSelection::All)?;
        let (otm, n_otm) = check_quote_selection(name, &chain, QuoteSelection::OtmOnly)?;
        assert!(n_otm > 0 && n_otm < n_all, "{name}");
        // Only American contracts feed the fitted exercise premiums back into carry.
        if chain.spec.exercise() == European {
            assert_eq!(all.carry().forwards(), otm.carry().forwards(), "{name}");
            assert_eq!(
                all.carry().discount_factors(),
                otm.carry().discount_factors(),
                "{name}"
            );
        }
        println!("{name} evaluated quotes: All={n_all}, OtmOnly={n_otm}");
    }
    Ok(())
}

#[test]
fn otm_selection_changes_legs_at_the_atm_tolerance() -> Result<()> {
    let chain = parity_chain(&[95.0, 100.0, 105.0], |_| (0.01, 0.0));
    let surface = audited_surface(&chain)?;
    let forward = surface.expiry(0).unwrap().forward();
    for (distance, selected) in [(2e-12, Put), (0.5e-12, Call)] {
        let k = forward * (1.0 - distance);
        let mut snapshot = chain.clone();
        // The selected side and the unaffected call are in spread. The
        // opposite side is deliberately far from the fitted price.
        let (c, p) = if selected == Call {
            (1.0, 99.0)
        } else {
            (99.0, 1.0)
        };
        snapshot.expiries[0].quotes = vec![
            Quote::call(k, c, c + 10.0),
            Quote::put(k, p, p + 10.0),
            Quote::call(105.0, 1.0, 10.0),
        ];
        let score = score_quotes(&surface, &snapshot, 0.0)?;
        assert_eq!(score.n_evaluated_quotes, 2);
        assert_eq!(score.inside_spread_pct, 100.0);
    }
    Ok(())
}

#[test]
fn excluded_put_cannot_move_the_otm_grid() -> Result<()> {
    let mut slice = ExpiryQuotes::new(0.25, vec![Quote::call(100., 3.95, 4.05)]);
    slice.public_forward = Some(100.);
    let mut chain = OptionChain::new(
        ContractSpec::linear_futures(European, FuturesStyle),
        0.01,
        vec![slice],
    );
    let price = |chain: &OptionChain| -> Result<f64> {
        let surface = unfold(chain)?.surface;
        surface.expiry(0).unwrap().price(Call, 115.)
    };
    let reference = price(&chain)?;
    for quote in [
        Quote::ask_only(Put, 120., 20.10),
        Quote::put(120., 20., 20.10),
        // Reach past the original right join even without a bid.
        Quote::ask_only(Put, 200., 100.10),
    ] {
        chain.expiries[0].quotes.push(quote);
        assert_eq!(price(&chain)?, reference);
        chain.expiries[0].quotes.pop();
    }
    Ok(())
}

#[test]
fn a_maturity_with_only_excluded_quotes_uses_the_same_delivery() -> Result<()> {
    let fit = |strike: f64, tick| -> Result<Surface> {
        let mut put = Quote::ask_only(Put, strike, strike - 100. + 0.1);
        put.tick = Some(tick);
        let mut expiries = vec![
            ExpiryQuotes::new(0.25, vec![Quote::call(100., 3.95, 4.05)]),
            ExpiryQuotes::new(0.5, vec![put]),
        ];
        for e in &mut expiries {
            e.public_forward = Some(100.);
            e.delivery = Some("A".into());
        }
        let chain = OptionChain::new(
            ContractSpec::linear_futures(European, FuturesStyle),
            0.01,
            expiries,
        );
        Ok(unfold(&chain)?.surface)
    };
    let a = fit(120., 0.01)?;
    let b = fit(200., 0.001)?;
    for j in 0..2 {
        let price = |s: &Surface| s.expiry(j).unwrap().price(Call, 115.);
        assert_eq!(price(&a)?, price(&b)?);
    }
    Ok(())
}
