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

//! Workspace integration test harness for `unfold-core`.

pub mod harness;
pub mod snapshot;
pub mod spot;

use std::error::Error;
use std::f64::consts::SQRT_2;
use std::fs;
use std::ops::RangeInclusive;
use std::path::Path;
use std::path::PathBuf;

use serde::Deserialize;
use unfold_core::CalibrationConfidence;
use unfold_core::CarrySource;
use unfold_core::ConfidenceLevel;
use unfold_core::ConfidenceReason;
use unfold_core::ContractSpec;
use unfold_core::ExerciseStyle::European;
use unfold_core::Expiry;
use unfold_core::ExpiryQuotes;
use unfold_core::Fit;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::Quote;
use unfold_core::QuoteSelection;
use unfold_core::Surface;
use unfold_core::unfold;
use unfold_core::unfold_with;

/// Convenience result alias for integration tests that mix error types.
pub type TestResult<T = ()> = Result<T, Box<dyn Error>>;

/// Path to the workspace `fixtures/` directory.
pub fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tests-integration has workspace root parent")
        .join("fixtures")
}

/// Load the input [`OptionChain`] for a named fixture under `fixtures/{name}.json`.
pub fn load_fixture(name: &str) -> OptionChain {
    #[derive(Deserialize)]
    struct FixtureFile {
        input: OptionChain,
    }

    let path = fixtures_dir().join(format!("{name}.json"));
    let bytes = fs::read(&path)
        .unwrap_or_else(|err| panic!("failed to read fixture {}: {err}", path.display()));
    let fixture: FixtureFile = serde_json::from_slice(&bytes)
        .unwrap_or_else(|err| panic!("failed to parse fixture {}: {err}", path.display()));
    fixture.input
}

/// Assert that a fit's audit passed, including European and American calendar checks when checked.
#[track_caller]
pub fn assert_audit_passed(fit: &Fit) {
    let audit = fit.audit.as_ref().expect("fit should include an audit");
    assert!(audit.passed, "{audit:?}");
    if let Some(cal) = audit.calendar.filter(|c| c.checked_pairs > 0) {
        assert_eq!(cal.passed, Some(true), "{audit:?}");
    }
    if let Some(cal) = audit
        .american_calendar
        .as_ref()
        .filter(|c| c.comparisons > 0)
    {
        assert_eq!(cal.passed, Some(true), "{audit:?}");
    }
}

/// Fit a chain and check the full audit, including calendar comparisons.
#[track_caller]
pub fn audited_fit(chain: &OptionChain) -> unfold_core::Result<Fit> {
    let fit = unfold(chain)?;
    assert_audit_passed(&fit);
    Ok(fit)
}

/// Check the full audit after fitting with an explicit quote policy.
#[track_caller]
pub fn fit_selected(
    chain: &OptionChain,
    quote_selection: QuoteSelection,
) -> unfold_core::Result<Fit> {
    let cfg = FitConfig {
        quote_selection,
        ..Default::default()
    };
    let fit = unfold_with(chain, &cfg)?;
    assert_audit_passed(&fit);
    Ok(fit)
}

#[track_caller]
pub fn audited_surface(chain: &OptionChain) -> unfold_core::Result<Surface> {
    Ok(audited_fit(chain)?.surface)
}

#[track_caller]
pub fn assert_invalid_query<T>(query: unfold_core::Result<T>) {
    harness::assert_invalid(query, "invalid query")
}

#[track_caller]
pub fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "{actual} vs {expected} (absolute tolerance {tol})"
    );
}

// Absolute tolerance would silently accept a zero for deep-wing derivatives.
#[track_caller]
pub fn check_relative(actual: f64, expected: f64, tolerance: f64) {
    approx::assert_relative_eq!(actual, expected, epsilon = 0., max_relative = tolerance);
}

pub fn quote_side(kind: OptionKind, strike: f64, bid: Option<f64>, ask: Option<f64>) -> Quote {
    Quote {
        kind,
        strike,
        bid,
        ask,
        tick: None,
        label: None,
    }
}

/// Omit nonpositive bids and floor the offer at the supplied tick.
pub fn quote_mid(kind: OptionKind, k: f64, mid: f64, half: f64, tick: f64) -> Quote {
    quote_side(
        kind,
        k,
        (mid > half).then_some(mid - half),
        Some((mid + half).max(tick)),
    )
}

/// Widen two-sided quotes around their midpoint and move lone offers out by the same amount.
pub fn widen_quotes(chain: &mut OptionChain, half: f64) {
    for q in chain.expiries.iter_mut().flat_map(|e| &mut e.quotes) {
        if let Some(ask) = q.ask {
            let mid = q.bid.map_or(ask, |b| b.midpoint(ask));
            q.bid = q
                .bid
                .and_then(|_| (mid > half + 0.005).then_some(mid - half));
            q.ask = Some(mid + half);
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Shock {
    High,
    Low,
}

pub fn poison_quote(q: &mut Quote, default_tick: f64, shock: Shock) {
    let tick = q.tick.unwrap_or(default_tick);
    let mid = (q.bid.unwrap() + q.ask.unwrap()) / 2.;
    let bad = match shock {
        Shock::High => 1.45 * mid + 3. * tick,
        Shock::Low => 0.55 * mid,
    };
    q.bid = Some(bad - tick);
    q.ask = Some(bad + tick);
}

/// Translate a two-sided quote without changing its spread.
#[track_caller]
pub fn shift_quote(expiry: &mut ExpiryQuotes, kind: OptionKind, strike: f64, shift: f64) {
    let quote = expiry
        .quotes
        .iter_mut()
        .find(|q| q.kind == kind && q.strike == strike)
        .unwrap();
    quote.bid = Some(quote.bid.unwrap() + shift);
    quote.ask = Some(quote.ask.unwrap() + shift);
}

/// Assert that two chains produce identical carry, quote-fit diagnostics, and contract prices.
#[track_caller]
pub fn assert_same_fit(chain: &OptionChain, changed: &OptionChain) -> (Fit, Fit) {
    let base = unfold(chain).expect("original fit");
    let other = unfold(changed).expect("modified fit");
    let (a, b) = (base.surface.carry(), other.surface.carry());
    assert_eq!(a.forwards(), b.forwards());
    assert_eq!(a.discount_factors(), b.discount_factors());
    assert_eq!(a.spot(), b.spot());
    assert_eq!(a.sources(), b.sources());
    assert_eq!(a.dividends(), b.dividends());
    assert_eq!(base.diagnostics.quote_fit, other.diagnostics.quote_fit);
    let pairs = base.surface.expiries().zip(other.surface.expiries());
    assert_eq!(pairs.len(), chain.expiries.len());
    let mut expiries: Vec<_> = chain.expiries.iter().collect();
    expiries.sort_by(|a, b| a.maturity.total_cmp(&b.maturity));
    for (expiry, (a, b)) in expiries.into_iter().zip(pairs) {
        let contracts: Vec<_> = expiry.quotes.iter().map(|r| (r.kind, r.strike)).collect();
        assert_eq!(
            a.prices(&contracts).expect("original prices"),
            b.prices(&contracts).expect("modified prices")
        );
    }
    (base, other)
}

/// Compare IVs in volatility points at 31 fixed clean strikes, returning `(median, max)`.
pub fn iv_shifts(
    clean: Expiry<'_>,
    before: Expiry<'_>,
    after: Expiry<'_>,
) -> unfold_core::Result<(f64, f64)> {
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

/// Build an expiry from `(strike, [call_bid, call_ask], [put_bid, put_ask])` tuples.
pub fn paired_expiry(time: f64, pairs: &[(f64, [f64; 2], [f64; 2])]) -> ExpiryQuotes {
    let mut quotes = Vec::new();
    for &(k, [call_bid, call_ask], [put_bid, put_ask]) in pairs {
        quotes.push(Quote::call(k, call_bid, call_ask));
        quotes.push(Quote::put(k, put_bid, put_ask));
    }
    ExpiryQuotes::new(time, quotes)
}

/// Return the number of parity pairs retained by a joint-fit carry solution.
#[track_caller]
pub fn retained_pairs(expiry: Expiry<'_>) -> usize {
    match expiry.carry_source() {
        CarrySource::JointFit { parity_pairs, .. } => parity_pairs,
        other => panic!("expected joint fit, got {other:?}"),
    }
}

/// Single-expiry European futures chain with no published forward; each pair implies `F = 100 -
/// shift`.
pub fn parity_chain(strikes: &[f64], terms: impl Fn(f64) -> (f64, f64)) -> OptionChain {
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

/// Published forward with an optional named futures delivery.
pub fn published_expiry(
    t: f64,
    forward: f64,
    delivery: Option<&str>,
    quotes: Vec<Quote>,
) -> ExpiryQuotes {
    let mut expiry = ExpiryQuotes::new(t, quotes);
    expiry.public_forward = Some(forward);
    expiry.delivery = delivery.map(Into::into);
    expiry
}

/// Single-expiry European futures-style chain at `T = 1.0` with a published forward.
pub fn european_futures_chain(forward: f64, tick: f64, quotes: Vec<Quote>) -> OptionChain {
    let expiry = published_expiry(1., forward, None, quotes);
    let spec = ContractSpec::linear_futures(European, FuturesStyle);
    OptionChain::new(spec, tick, vec![expiry])
}

/// Synthetic European call/put expiry around Black-76 mid prices with an optional
/// linear parity skew `skew_per_strike * (K - F)` split symmetrically between call and put.
pub fn european_expiry(
    maturity: f64,
    forward: f64,
    rate: f64,
    vol: f64,
    strikes: &[f64],
    half_spread: f64,
    skew_per_strike: f64,
) -> ExpiryQuotes {
    let discount = (-rate * maturity).exp();
    let variance = vol * vol * maturity;
    let mut quotes = Vec::with_capacity(2 * strikes.len());
    for &strike in strikes {
        let call = discount * forward * reference_call(strike / forward, variance);
        let put = (call - discount * (forward - strike)).max(0.0);
        let bias = skew_per_strike * (strike - forward);
        for (kind, mid) in [(Call, call + 0.5 * bias), (Put, put - 0.5 * bias)] {
            let mut q = quote_mid(kind, strike, mid, half_spread, 0.01);
            q.bid = q.bid.filter(|_| mid > half_spread + 1e-4);
            quotes.push(q);
        }
    }
    ExpiryQuotes::new(maturity, quotes)
}

/// Shift a lognormal to give it a lower bound while keeping the forward at 100.
pub fn shifted_quotes(floor: f64, width: f64, tick: f64) -> Vec<Quote> {
    let scale = 100. - floor;
    (20..=92)
        .map(|i| {
            let k = 2.5 * f64::from(i);
            let price = if k <= floor {
                0.
            } else {
                scale * reference_call((k - floor) / scale, width * width) - (100. - k).max(0.)
            };
            let kind = if k < 100. { Put } else { Call };
            let bid = (price > 2.5 * tick).then_some(price - 2. * tick);
            quote_side(kind, k, bid, Some(price + 2. * tick))
        })
        .collect()
}

/// Black pairs on a unit-spaced grid at zero rates. Preserve the original
/// call + strike - forward evaluation order for tight put spreads.
pub fn undiscounted_expiry(
    t: f64,
    vol: f64,
    strikes: RangeInclusive<i32>,
    half: f64,
    minimum: f64,
) -> ExpiryQuotes {
    let mut quotes = Vec::new();
    for k in strikes.map(f64::from) {
        let call = 100. * reference_call(k / 100., vol * vol * t);
        for (kind, mid) in [(Call, call), (Put, call + k - 100.)] {
            if mid > minimum {
                quotes.push(quote_mid(kind, k, mid, half, 0.));
            }
        }
    }
    ExpiryQuotes::new(t, quotes)
}

/// Rescale price-denominated fields of a chain by `scale` (preserving coin-denominated inverse
/// quotes).
pub fn scale_chain(mut chain: OptionChain, scale: f64) -> OptionChain {
    let premium = if chain.spec.is_inverse() { 1.0 } else { scale };
    chain.tick *= premium;
    chain.spot_ref = chain.spot_ref.map(|s| s * scale);
    for dividend in &mut chain.declared_dividends {
        dividend.amount = dividend.amount.map(|cash| cash * scale);
    }
    for expiry in &mut chain.expiries {
        expiry.public_forward = expiry.public_forward.map(|f| f * scale);
        for quote in &mut expiry.quotes {
            quote.strike *= scale;
            quote.bid = quote.bid.map(|price| price * premium);
            quote.ask = quote.ask.map(|price| price * premium);
            quote.tick = quote.tick.map(|tick| tick * premium);
        }
    }
    chain
}

/// Assert ordering, finiteness, and non-negativity invariants on [`CalibrationConfidence`].
pub fn assert_confidence_invariants(conf: &CalibrationConfidence) {
    check_confidence(conf, usize::MAX, "confidence")
}

fn check_confidence(conf: &CalibrationConfidence, n: usize, ctx: &str) {
    assert!(conf.reasons.windows(2).all(|w| w[0] < w[1]), "{conf:?}");
    for indices in [
        &conf.weak_forwards,
        &conf.weak_discounts,
        &conf.rate_disagreement,
        &conf.dividend_disagreement,
    ] {
        assert!(indices.windows(2).all(|w| w[0] < w[1]), "{ctx} {conf:?}");
        assert!(indices.iter().all(|&i| i < n), "{ctx} {conf:?}");
    }
    let nonnegative = |v: f64| assert!(v.is_finite() && v >= 0., "{ctx} {conf:?}");
    for gap in [conf.max_rate_gap_bp, conf.max_dividend_gap_ticks]
        .into_iter()
        .flatten()
    {
        nonnegative(gap);
    }
    if let Some(s) = conf.suspect_strike {
        assert!(s.expiry_index < n, "{ctx} {conf:?}");
        assert!(s.strike.is_finite() && s.strike > 0., "{ctx} {conf:?}");
        nonnegative(s.score);
    }
    if let Some(s) = conf.sensitivity {
        for v in [
            s.forward_ticks,
            s.spot_ticks,
            s.discount_bp,
            s.dividend_ticks,
        ] {
            nonnegative(v);
        }
    }
}

/// Independent Black-76 reference for generating quotes and checking IV round trips.
/// Prices are in units of the prepaid forward, with `x = K/F` and `w = IV² T`.
pub fn reference_call(x: f64, w: f64) -> f64 {
    assert!(x.is_finite() && x > 0.0 && w.is_finite() && w >= 0.0);
    if w == 0.0 {
        return (1.0 - x).max(0.0);
    }
    let cdf = |z: f64| 0.5 * libm::erfc(-z / SQRT_2);
    let d1 = (0.5 * w - x.ln()) / w.sqrt();
    cdf(d1) - x * cdf(d1 - w.sqrt())
}

/// Independent binomial rollback for upfront American options on driftless futures.
pub fn reference_american_futures(
    kind: OptionKind,
    level: f64,
    strike: f64,
    rate: f64,
    vol: f64,
    dt: f64,
    steps: usize,
) -> f64 {
    let up = (vol * dt.sqrt()).exp();
    spot::rollback(kind, strike, level, up, steps, |_| {
        ((-rate * dt).exp(), 1. / (1. + up), 0.)
    })
}

/// Constant-rate American spot tree without dividends.
pub fn reference_american_spot(
    kind: OptionKind,
    spot: f64,
    strike: f64,
    rate: f64,
    vol: f64,
    dt: f64,
    steps: usize,
) -> f64 {
    let up = (vol * dt.sqrt()).exp();
    let p = ((rate * dt).exp() - up.recip()) / (up - up.recip());
    spot::rollback(kind, strike, spot, up, steps, |_| {
        ((-rate * dt).exp(), p, 0.)
    })
}

/// Paired strikes on a shifted two-unit grid. Daily margin needs no exercise tree.
/// For upfront premiums supply the annual rate and number of CRR steps.
pub fn american_futures_expiry(
    delivery: &str,
    t: f64,
    f: f64,
    vol: f64,
    upfront: Option<(f64, usize)>,
    shift: f64,
) -> ExpiryQuotes {
    let mut book = ExpiryQuotes::new(t, Vec::new());
    book.delivery = Some(delivery.into());
    book.public_forward = Some(f);
    for offset in -4..=4 {
        let k = f + (2. * f64::from(offset) + shift);
        for kind in [Call, Put] {
            let mid = match upfront {
                Some((rate, n)) => {
                    reference_american_futures(kind, f, k, rate, vol, t / n as f64, n)
                }
                None => harness::black76(kind, f, k, 1., vol * t.sqrt()),
            };
            book.quotes.push(quote_mid(kind, k, mid, 0.02, 0.));
        }
    }
    book
}

/// Seventeen parity pairs with no published forward, priced on the common spot time grid.
pub fn american_upfront_expiry(
    delivery: &str,
    level: f64,
    rate: f64,
    steps: usize,
    vol: f64,
    half: f64,
    bid_pad: f64,
) -> ExpiryQuotes {
    let mut expiry = ExpiryQuotes::new(steps as f64 * spot::DT, vec![]);
    expiry.delivery = Some(delivery.into());
    for k in (-8..=8).map(|i| level + 2. * f64::from(i)) {
        for kind in [Call, Put] {
            let mid = reference_american_futures(kind, level, k, rate, vol, spot::DT, steps);
            let mut q = quote_mid(kind, k, mid, half, 0.01);
            q.bid = q.bid.filter(|_| mid > half + bid_pad);
            expiry.quotes.push(q);
        }
    }
    expiry
}

/// Signed Black forward delta for normalized strike and total standard deviation.
pub fn black_delta(kind: OptionKind, x: f64, s: f64) -> f64 {
    let sign = if kind == Call { 1. } else { -1. };
    sign * 0.5 * libm::erfc(sign * (x.ln() / s - 0.5 * s) / SQRT_2)
}

#[track_caller]
pub fn assert_confidence_state(
    conf: &CalibrationConfidence,
    level: ConfidenceLevel,
    reasons: &[ConfidenceReason],
) {
    assert_confidence_invariants(conf);
    assert_eq!(conf.level, level, "{conf:?}");
    assert_eq!(conf.reasons, reasons, "{conf:?}");
}

pub fn density_peaks(samples: &[f64], threshold: f64) -> usize {
    let peak = samples.iter().copied().fold(0.0_f64, f64::max);
    samples
        .windows(3)
        .filter(|w| w[0] < w[1] && w[1] >= w[2] && w[1] > threshold * peak)
        .count()
}

/// Sample log strikes over both the central 99.98% mass and six ATM widths.
/// This keeps the grid fine enough to resolve narrow short-dated densities.
pub fn adaptive_modes(dist: unfold_core::Distribution<'_>, width: f64) -> usize {
    let bound = |p: f64, fallback: f64| {
        dist.quantile(p)
            .filter(|&x| x > 0. && x.is_finite())
            .map_or(fallback, f64::ln)
    };
    let span = 6. * width;
    let lo = bound(1e-4, -span).min(-span).max(-12.);
    let hi = bound(1. - 1e-4, span).max(span).min(12.);
    let samples: Vec<_> = (0..=4095)
        .map(|i| {
            let u = lo + (hi - lo) * (f64::from(i) / 4095.);
            dist.density(u.exp())
        })
        .collect();
    density_peaks(&samples, 0.05)
}

pub fn assert_unimodal(expiry: Expiry<'_>, ctx: &str) {
    let dist = expiry.distribution();
    let samples: Vec<_> = (0..=480)
        .map(|i| dist.density(76. + 0.1 * f64::from(i)))
        .collect();
    assert_eq!(density_peaks(&samples, 0.05), 1, "{ctx}");
}
