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
use std::fmt::Debug;
use std::fs;
use std::path::Path;
use std::path::PathBuf;

use serde::Deserialize;
use unfold_core::CalibrationConfidence;
use unfold_core::CarrySource;
use unfold_core::ContractSpec;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::European;
use unfold_core::Expiry;
use unfold_core::ExpiryQuotes;
use unfold_core::Fit;
use unfold_core::OptionChain;
use unfold_core::OptionKind;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::Quote;
use unfold_core::Surface;
use unfold_core::unfold;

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
    if let Some(cal) = audit.calendar {
        if cal.checked_pairs > 0 {
            assert_eq!(cal.passed, Some(true), "{audit:?}");
        }
    }
    if let Some(am_cal) = &audit.american_calendar {
        if am_cal.comparisons > 0 {
            assert_eq!(am_cal.passed, Some(true), "{audit:?}");
        }
    }
}

/// Fit `chain`, assert its audit passed, and return the resulting [`Surface`].
#[track_caller]
pub fn audited_surface(chain: &OptionChain) -> unfold_core::Result<Surface> {
    let fit = unfold(chain)?;
    assert_audit_passed(&fit);
    Ok(fit.surface)
}

/// Assert that a query rejected invalid input with [`ErrorKind::InvalidInput`].
#[track_caller]
pub fn assert_invalid_query<T: Debug>(query: unfold_core::Result<T>) {
    let err = query.expect_err("invalid query input");
    assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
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

/// Single-expiry European futures-style chain at `T = 1.0` with a published forward.
pub fn european_futures_chain(forward: f64, tick: f64, quotes: Vec<Quote>) -> OptionChain {
    let mut expiry = ExpiryQuotes::new(1.0, quotes);
    expiry.public_forward = Some(forward);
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
        let call_mid = call + 0.5 * bias;
        let put_mid = put - 0.5 * bias;
        quotes.push(if call_mid > half_spread + 1e-4 {
            Quote::call(strike, call_mid - half_spread, call_mid + half_spread)
        } else {
            Quote::ask_only(Call, strike, (call_mid + half_spread).max(0.01))
        });
        quotes.push(if put_mid > half_spread + 1e-4 {
            Quote::put(strike, put_mid - half_spread, put_mid + half_spread)
        } else {
            Quote::ask_only(Put, strike, (put_mid + half_spread).max(0.01))
        });
    }
    ExpiryQuotes::new(maturity, quotes)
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
    assert!(conf.reasons.windows(2).all(|w| w[0] < w[1]), "{conf:?}");
    for indices in [
        &conf.weak_forwards,
        &conf.weak_discounts,
        &conf.rate_disagreement,
        &conf.dividend_disagreement,
    ] {
        assert!(indices.windows(2).all(|w| w[0] < w[1]), "{conf:?}");
    }
    if let Some(gap) = conf.max_rate_gap_bp {
        assert!(gap.is_finite() && gap >= 0.0, "{conf:?}");
    }
    if let Some(gap) = conf.max_dividend_gap_ticks {
        assert!(gap.is_finite() && gap >= 0.0, "{conf:?}");
    }
    if let Some(suspect) = conf.suspect_strike {
        assert!(
            suspect.strike.is_finite() && suspect.strike > 0.0,
            "{conf:?}"
        );
        assert!(
            suspect.score.is_finite() && suspect.score >= 0.0,
            "{conf:?}"
        );
    }
    if let Some(sensitivity) = conf.sensitivity {
        for value in [
            sensitivity.forward_ticks,
            sensitivity.spot_ticks,
            sensitivity.discount_bp,
            sensitivity.dividend_ticks,
        ] {
            assert!(value.is_finite() && value >= 0.0, "{conf:?}");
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
    let sign = if kind == OptionKind::Call { 1. } else { -1. };
    let up = (vol * dt.sqrt()).exp();
    let p = 1. / (1. + up);
    let discount = (-rate * dt).exp();
    let mut values = vec![0.; steps + 2];
    for n in (0..=steps).rev() {
        let mut f = level * up.powi(-(n as i32));
        for i in 0..=n {
            let hold = discount * ((1. - p) * values[i] + p * values[i + 1]);
            values[i] = hold.max(sign * (f - strike));
            f *= up * up;
        }
    }
    values[0]
}
