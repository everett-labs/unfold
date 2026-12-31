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

//! Reproducible sampling, synthetic option chains and invariant checks for integration tests.

use std::collections::BTreeSet;
use std::f64::consts::FRAC_1_SQRT_2;
use std::fmt::Debug;
use std::panic::catch_unwind;

use unfold_core::AuditReport;
use unfold_core::CarryCurve;
use unfold_core::CarryQuery;
use unfold_core::ContractSpec;
use unfold_core::DeclaredDividend;
use unfold_core::DividendPolicy;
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
use unfold_core::Quote;
use unfold_core::Surface;
use unfold_core::audit_surface;
use unfold_core::score_quotes;
use unfold_core::unfold_with;

// Stable discriminants keep replay independent of the number of cases in other tests.
pub enum Stream {
    ExtremeScale = 1,
    Poison = 2,
    Rates = 3,
    Dividends = 4,
    Permutation = 5,
    Scale = 6,
    EmptyReferences = 7,
    RoundTrip = 8,
    Anchors = 11,
    Distribution = 14,
    Greeks = 15,
    Deliveries = 16,
    Confidence = 17,
    Tails = 18,
}

/// Generate a reproducible property case and its replay context.
pub fn case_with_offset(stream: Stream, idx: usize, offset: u64) -> (Rng, String) {
    let seed = Rng::case_seed(stream as u64, idx as u64) ^ offset;
    let ctx = format!("case_idx={idx} seed={seed} UNFOLD_PROP_SEED={offset}");
    (Rng::from_seed(seed), ctx)
}

#[track_caller]
pub fn checked<T, E: Debug>(result: Result<T, E>, ctx: &str) -> T {
    match result {
        Ok(value) => value,
        Err(err) => panic!("{ctx} {err:?}"),
    }
}

/// SplitMix64 with a separate stream for each group of cases.
pub struct Rng {
    state: u64,
}

impl Rng {
    const STEP: u64 = 0x9e37_79b9_7f4a_7c15;
    const MULTIPLIER: u64 = 0xbf58_476d_1ce4_e5b9;

    pub fn from_seed(seed: u64) -> Self {
        Self { state: seed }
    }

    fn mix(mut x: u64) -> u64 {
        x = (x ^ (x >> 30)).wrapping_mul(Self::MULTIPLIER);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    fn case_seed(stream: u64, idx: u64) -> u64 {
        Self::mix(
            stream
                .wrapping_mul(Self::STEP)
                .wrapping_add(idx.wrapping_mul(Self::MULTIPLIER))
                ^ 0xd1b5_4a32_d192_ed03,
        )
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(Self::STEP);
        Self::mix(self.state)
    }

    fn f64_01(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
    }

    pub fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64_01()
    }

    pub fn log_uniform(&mut self, lo: f64, hi: f64) -> f64 {
        self.range_f64(lo.ln(), hi.ln()).exp()
    }

    pub fn range_usize(&mut self, lo: usize, end: usize) -> usize {
        lo + (self.next_u64() % (end - lo) as u64) as usize
    }

    pub fn bool_p(&mut self, p: f64) -> bool {
        self.f64_01() < p
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            slice.swap(i, self.range_usize(0, i + 1));
        }
    }

    pub fn choose<'a, T>(&mut self, slice: &'a [T]) -> &'a T {
        &slice[self.range_usize(0, slice.len())]
    }
}

pub struct SynthParams {
    pub spec: ContractSpec,
    pub spot: f64,
    pub tick: f64,
    pub r: f64,
    pub q: f64,
    pub base_vol: f64,
    pub maturities: Vec<f64>,
    pub deliveries: Vec<Option<String>>,
    pub delivery_forwards: Vec<f64>,
    pub divs: Vec<(f64, f64)>,
    pub n_strikes: usize,
    pub half_spread_ticks: f64,
    pub rel_half_spread: f64,
    pub include_spot_ref: bool,
    pub include_public_forward: bool,
    pub drop_side_prob: f64,
    pub crr_steps: usize,
}

impl SynthParams {
    pub fn new(spec: ContractSpec, maturities: Vec<f64>) -> Self {
        Self {
            spec,
            maturities,
            spot: 100.0,
            tick: if spec.is_inverse() { 0.0005 } else { 0.01 },
            r: 0.04,
            q: 0.0,
            base_vol: 0.25,
            deliveries: vec![],
            delivery_forwards: vec![],
            divs: vec![],
            n_strikes: 13,
            half_spread_ticks: 1.5,
            rel_half_spread: 0.003,
            include_spot_ref: !spec.is_futures(),
            include_public_forward: spec.is_futures() || spec.is_inverse(),
            drop_side_prob: 0.0,
            crr_steps: 120,
        }
    }

    fn dividend_pv(&self, time: f64, maturity: f64) -> f64 {
        self.divs
            .iter()
            .filter(|&&(ex, _)| ex > time + 1e-12 && ex < maturity)
            .map(|&(ex, cash)| cash * (-self.r * (ex - time)).exp())
            .sum()
    }

    fn forward(&self, j: usize, t: f64, discount: f64) -> f64 {
        if self.spec.is_futures() {
            self.delivery_forwards[j]
        } else if self.spec.is_inverse() {
            self.spot * ((self.r - self.q) * t).exp()
        } else {
            let prepaid = self.spot * (-self.q * t).exp() - self.dividend_pv(0.0, t);
            prepaid / discount
        }
    }

    fn quote(
        &self,
        kind: OptionKind,
        strike: f64,
        mid: f64,
        near_atm: bool,
        rng: Option<&mut Rng>,
    ) -> Quote {
        let tick = self.tick;
        let half = (self.half_spread_ticks * tick).max(self.rel_half_spread * mid);
        let ask = ((mid + half) / tick).ceil() * tick;
        let bid = (mid >= 0.5 * tick).then(|| ((mid - half) / tick).floor().max(1.0) * tick);
        let mut quote = Quote {
            strike,
            kind,
            bid,
            ask: Some(ask),
            tick: None,
            label: None,
        };
        if !near_atm && self.drop_side_prob > 0.0 {
            let rng = rng.expect("random quote thinning requires an RNG");
            if rng.bool_p(self.drop_side_prob) {
                if rng.bool_p(0.5) || bid.is_none() {
                    quote.bid = None;
                } else {
                    quote.ask = None;
                }
            }
        }
        quote
    }
}

pub struct SynthGroundTruth {
    pub chain: OptionChain,
    pub true_forwards: Vec<f64>,
}

/// Roll back exercise values on a recombining CRR tree. Discrete cash is
/// escrowed, so the stochastic component excludes outstanding dividends.
struct Tree {
    discount: f64,
    probability: f64,
    levels: Vec<Vec<f64>>,
}

impl Tree {
    fn new(params: &SynthParams, forward: f64, vol: f64, t: f64) -> Self {
        let steps = params.crr_steps;
        let dt = t / steps as f64;
        let up = (vol * dt.sqrt()).exp();
        let down = 1.0 / up;
        let (initial, growth) = if params.spec.is_futures() {
            (forward, 1.0)
        } else {
            (
                params.spot - params.dividend_pv(0.0, t),
                ((params.r - params.q) * dt).exp(),
            )
        };
        let probability = ((growth - down) / (up - down)).clamp(1e-9, 1.0 - 1e-9);
        let levels = (0..=steps)
            .map(|i| {
                let remaining = params.dividend_pv(i as f64 * dt, t);
                (0..=i)
                    .map(|j| initial * up.powi(j as i32) * down.powi((i - j) as i32) + remaining)
                    .collect()
            })
            .collect();
        Self {
            discount: (-params.r * dt).exp(),
            probability,
            levels,
        }
    }

    fn price(&self, kind: OptionKind, strike: f64) -> f64 {
        let sign = if kind == Call { 1.0 } else { -1.0 };
        let p = self.probability;
        let mut values = vec![0.0; self.levels.len() + 1];
        for row in self.levels.iter().rev() {
            for (j, underlying) in row.iter().enumerate() {
                let hold = self.discount * (p * values[j + 1] + (1.0 - p) * values[j]);
                values[j] = hold.max(sign * (underlying - strike));
            }
        }
        values[0]
    }
}

pub fn black76(kind: OptionKind, forward: f64, strike: f64, discount: f64, std_dev: f64) -> f64 {
    let cdf = |z: f64| 0.5 * libm::erfc(-z * FRAC_1_SQRT_2);
    let d1 = (forward / strike).ln() / std_dev + 0.5 * std_dev;
    let call = discount * (forward * cdf(d1) - strike * cdf(d1 - std_dev));
    match kind {
        Call => call,
        Put => call - discount * (forward - strike),
    }
}

pub fn build_synthetic_chain(params: &SynthParams, rng: &mut Rng) -> SynthGroundTruth {
    build_chain(params, Some(rng))
}

/// Build a synthetic chain without randomly dropping quote sides.
pub fn build_deterministic_chain(params: &SynthParams) -> SynthGroundTruth {
    assert_eq!(params.drop_side_prob, 0.0);
    build_chain(params, None)
}

fn build_chain(params: &SynthParams, mut rng: Option<&mut Rng>) -> SynthGroundTruth {
    let spec = params.spec;
    let mut true_forwards = Vec::new();
    let mut expiries = Vec::new();
    for (j, &t) in params.maturities.iter().enumerate() {
        let vol = params.base_vol * (1.0 + 0.05 * (j as f64 * 0.3).sin());
        let discount = if spec.is_futures_style_margin() {
            1.0
        } else {
            (-params.r * t).exp()
        };
        let forward = params.forward(j, t, discount);
        true_forwards.push(forward);
        // Daily margining makes early exercise unnecessary on a driftless delivery.
        let tree = (spec.is_american() && !spec.is_futures_style_margin())
            .then(|| Tree::new(params, forward, vol, t));
        let std_dev = vol * t.sqrt();
        let width = std_dev.clamp(0.03, 0.85);
        let lo = (-2.2 * width).exp().clamp(0.25, 0.92).ln();
        let hi = (2.2 * width).exp().clamp(1.08, 3.2).ln();
        let step = (forward * 0.005).max(1e-6);
        let mut previous = 0.0;
        let mut quotes = Vec::new();
        for i in 0..params.n_strikes {
            let fraction = i as f64 / (params.n_strikes - 1) as f64;
            let raw = forward * (lo + fraction * (hi - lo)).exp();
            let strike = (raw / step).round() * step;
            if strike == previous {
                continue;
            }
            previous = strike;
            let near_atm = (strike / forward - 1.0).abs() < 0.15 * width.max(0.15);
            for kind in [Call, Put] {
                let mid = if let Some(tree) = &tree {
                    tree.price(kind, strike)
                } else if spec.is_inverse() {
                    black76(kind, 1.0, strike / forward, 1.0, std_dev)
                } else {
                    black76(kind, forward, strike, discount, std_dev)
                };
                if mid > 0.0 && mid.is_finite() {
                    quotes.push(params.quote(kind, strike, mid, near_atm, rng.as_deref_mut()));
                }
            }
        }
        let mut expiry = ExpiryQuotes::new(t, quotes);
        expiry.label = Some(format!("expiry-{j}"));
        if spec.is_futures() {
            expiry.delivery = params.deliveries[j].clone();
        }
        if params.include_public_forward && (spec.is_futures() || spec.is_inverse()) {
            expiry.public_forward = Some(forward);
        }
        expiries.push(expiry);
    }
    let mut chain = OptionChain::new(spec, params.tick, expiries);
    chain.spot_ref = params.include_spot_ref.then_some(params.spot);
    SynthGroundTruth {
        chain,
        true_forwards,
    }
}

/// A liquid American spot book with a visible payment away from the window midpoint.
pub fn dividend_chain() -> OptionChain {
    let mut params = SynthParams::new(
        ContractSpec::linear_spot(American),
        vec![0.10, 0.25, 0.50, 0.85],
    );
    params.divs = vec![(0.16, 1.2)];
    let mut chain = build_deterministic_chain(&params).chain;
    chain.declared_dividends = vec![DeclaredDividend::cash(0.16, 1.2)];
    chain
}

/// Four-expiry synthetic parameters with alternating deliveries for anchored-refit tests.
pub fn anchor_book(spec: ContractSpec, spot: f64, r: f64) -> SynthParams {
    SynthParams {
        spot,
        r,
        deliveries: ["A", "B", "A", "B"].map(|name| Some(name.into())).into(),
        delivery_forwards: vec![spot, spot * 1.02, spot, spot * 1.02],
        ..SynthParams::new(spec, vec![0.10, 0.25, 0.50, 0.85])
    }
}

#[track_caller]
pub fn assert_invalid<T>(result: unfold_core::Result<T>, ctx: &str) {
    assert_eq!(
        result.err().map(|e| e.kind()),
        Some(ErrorKind::InvalidInput),
        "{ctx}"
    );
}

/// A sparse or inconsistent book may be unsolvable. Check every published fit.
pub fn check_adversarial_fit(chain: &OptionChain, config: &FitConfig, ctx: &str) -> bool {
    checked(chain.validate(), ctx);
    match unfold_with(chain, config) {
        Ok(fit) => {
            assert_fit_invariants(chain, config, &fit, true, ctx);
            true
        }
        Err(err) => {
            assert!(
                matches!(
                    err.kind(),
                    ErrorKind::SolverFailure | ErrorKind::InsufficientQuotes
                ),
                "{ctx} {err:?}"
            );
            false
        }
    }
}

pub fn assert_confidence(fit: &Fit, ctx: &str) {
    let confidence = &fit.diagnostics.confidence;
    catch_unwind(|| crate::assert_confidence_invariants(confidence))
        .unwrap_or_else(|_| panic!("{ctx} invalid confidence {confidence:?}"));
    let n = fit.surface.n_expiries();
    for indices in [
        &confidence.weak_forwards,
        &confidence.weak_discounts,
        &confidence.rate_disagreement,
        &confidence.dividend_disagreement,
    ] {
        assert!(indices.iter().all(|&i| i < n), "{ctx} {confidence:?}");
    }
    assert!(
        confidence.suspect_strike.is_none_or(|s| s.expiry_index < n),
        "{ctx} {confidence:?}"
    );
}

// Mirror the engine's shape and fixed-strike calendar defaults. The audit
// itself applies the price-scale and tick floors.
pub fn audit(surface: &Surface, chain: Option<&OptionChain>, ctx: &str) -> AuditReport {
    checked(audit_surface(surface, chain, 1e-6, 1e-3), ctx)
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

// Count comparable expiries and distinct common strikes directly from the input,
// independent of the fitted delivery groups and the audit's own coverage counters.
fn assert_calendar(chain: &OptionChain, audit: &AuditReport, ctx: &str) {
    let mut rows: Vec<_> = chain.expiries.iter().collect();
    rows.sort_by(|a, b| a.maturity.total_cmp(&b.maturity));
    let strikes = |row: &ExpiryQuotes| {
        row.quotes
            .iter()
            .map(|q| q.strike.to_bits())
            .collect::<BTreeSet<_>>()
    };
    let mut total = 0;
    let mut checked = 0;
    let mut common = 0;
    for (j, row) in rows.iter().enumerate() {
        if chain.spec.is_futures() && row.delivery.is_none() {
            continue;
        }
        if let Some(prev) = rows[..j].iter().rev().find(|p| p.delivery == row.delivery) {
            total += 1;
            let count = strikes(prev).intersection(&strikes(row)).count();
            checked += usize::from(count > 0);
            common += count;
        }
    }
    assert_eq!(
        audit.calendar.map(|c| c.checked_pairs),
        (rows.len() > 1).then_some(total),
        "{ctx}"
    );
    if chain.spec.is_american() && total > 0 {
        let calendar = audit.american_calendar.as_ref().expect(ctx);
        assert_eq!(calendar.total_pairs, total, "{ctx}");
        assert_eq!(calendar.checked_pairs, checked, "{ctx}");
        assert_eq!(calendar.comparisons, 2 * common, "{ctx}");
        assert_eq!(
            calendar.passed,
            (common > 0).then_some(true),
            "{ctx} {calendar:?}"
        );
        assert_eq!(calendar.max_violation.is_some(), common > 0, "{ctx}");
    } else {
        assert_eq!(audit.american_calendar, None, "{ctx}");
    }
}

pub fn assert_fit_invariants(
    chain: &OptionChain,
    config: &FitConfig,
    fit: &Fit,
    check_interp_and_dist: bool,
    ctx: &str,
) {
    let surface = &fit.surface;
    assert_confidence(fit, ctx);
    let audit = audit(surface, Some(chain), ctx);
    assert!(audit.passed && audit.shape.all_finite, "{ctx} {audit:?}");
    let dist = audit.distribution;
    assert!(
        dist.min_density.is_finite()
            && dist.min_density >= 0.0
            && dist.max_mass_error <= dist.tolerance
            && dist.max_mean_error <= dist.tolerance,
        "{ctx} {dist:?}"
    );
    assert_calendar(chain, &audit, ctx);
    if config.run_audit {
        assert_eq!(fit.audit.as_ref(), Some(&audit), "{ctx}");
    }

    assert_carry(chain, config, surface, ctx);
    let metrics = fit.diagnostics.quote_fit;
    assert!(
        metrics.n_evaluated_quotes > 0
            && [
                metrics.inside_spread_pct,
                metrics.within_one_tick_pct,
                metrics.mean_outside_ticks,
                metrics.max_outside_ticks,
                metrics.max_outside_price,
            ]
            .into_iter()
            .all(f64::is_finite),
        "{ctx} {metrics:?}"
    );

    if check_interp_and_dist {
        let n = surface.n_expiries();
        for (i, expiry) in surface.expiries().enumerate() {
            if i == 0 || i == n / 2 || i == n - 1 {
                assert_expiry(expiry, &format!("{ctx} expiry={i}"));
            }
        }
        assert_interpolation(surface, ctx);
        assert_eq!(
            checked(score_quotes(surface, chain, 1e-4), ctx),
            metrics,
            "{ctx}"
        );
    }

    checked(serde_json::to_vec(&(&fit.diagnostics, &fit.audit)), ctx);
    let snapshot = surface.to_snapshot();
    let bytes = checked(serde_json::to_vec(&snapshot), ctx);
    let decoded = checked(serde_json::from_slice(&bytes), ctx);
    assert_eq!(snapshot, decoded, "{ctx} snapshot changed in JSON");
    checked(Surface::from_snapshot(decoded), ctx);
}

fn assert_upfront_carry_columns(carry: &CarryCurve, times: &[f64], config: &FitConfig, ctx: &str) {
    let (Some(discounts), Some(prepaid), Some(rates)) = (
        carry.discount_factors(),
        carry.prepaid_forwards(),
        carry.zero_rates(),
    ) else {
        return;
    };
    let min_rate = if config.carry.allow_negative_rates {
        -0.05
    } else {
        0.0
    };
    let max_rate = config.carry.max_rate;
    for (j, &t) in times.iter().enumerate() {
        let d = discounts[j];
        let lo = (-max_rate * t).exp();
        let hi = (-min_rate * t).exp();
        assert!(
            positive(d) && d >= lo - 1e-6 && d <= hi + 1e-6,
            "{ctx} T={t} discount={d} bounds=[{lo}, {hi}]"
        );
        assert!(positive(prepaid[j]), "{ctx} T={t} prepaid={}", prepaid[j]);
        let slack = (1e-4 / t.max(1e-4)).max(1e-4);
        assert!(
            (min_rate - slack..=max_rate + slack).contains(&rates[j]),
            "{ctx} T={t} rate={}",
            rates[j]
        );
    }
    if !config.carry.allow_negative_rates {
        assert!(
            discounts.windows(2).all(|w| w[1] <= w[0] + 1e-7),
            "{ctx} {discounts:?}"
        );
    }
}

fn assert_carry_dividends(chain: &OptionChain, carry: &CarryCurve, ctx: &str) {
    for event in carry.dividends().unwrap_or_default() {
        assert!(
            event.earliest.is_finite()
                && event.latest.is_finite()
                && event.earliest < event.estimated_time
                && event.estimated_time < event.latest
                && positive(event.present_value)
                && positive(event.estimated_cash),
            "{ctx} {event:?}"
        );
        for declared in &chain.declared_dividends {
            if event.earliest < declared.ex_time && declared.ex_time < event.latest {
                assert!(
                    (event.estimated_time - declared.ex_time).abs() <= 1e-12,
                    "{ctx} {event:?} {declared:?}"
                );
            }
        }
    }
}

fn assert_carry(chain: &OptionChain, config: &FitConfig, surface: &Surface, ctx: &str) {
    let carry = surface.carry();
    let times = carry.maturities();
    assert_eq!(times.len(), chain.expiries.len(), "{ctx}");
    assert!(
        !times.is_empty() && times.iter().copied().all(positive),
        "{ctx} {times:?}"
    );
    assert!(times.windows(2).all(|w| w[0] < w[1]), "{ctx} {times:?}");
    assert_eq!(
        carry.spot().is_some(),
        !chain.spec.is_futures() && (!chain.spec.is_inverse() || chain.spot_ref.is_some()),
        "{ctx}"
    );
    if let Some(spot) = carry.spot() {
        assert!(positive(spot), "{ctx} spot={spot}");
    }
    assert_eq!(carry.forwards().len(), times.len(), "{ctx}");
    assert!(
        carry.forwards().iter().copied().all(positive),
        "{ctx} {:?}",
        carry.forwards()
    );

    let upfront = !chain.spec.is_inverse() && !chain.spec.is_futures_style_margin();
    for column in [
        carry.discount_factors(),
        carry.prepaid_forwards(),
        carry.zero_rates(),
    ] {
        assert_eq!(
            column.map(<[f64]>::len),
            upfront.then_some(times.len()),
            "{ctx}"
        );
    }
    assert_upfront_carry_columns(carry, times, config, ctx);
    if let Some(yields) = carry.implied_yields() {
        assert!(yields.iter().all(|y| y.is_finite()), "{ctx} {yields:?}");
    }
    assert_carry_dividends(chain, carry, ctx);
}

fn assert_expiry(expiry: Expiry<'_>, ctx: &str) {
    let forward = expiry.forward();
    let pricer = expiry.pricer();
    for ratio in [0.0, 0.7, 1.0, 1.3] {
        let strike = ratio * forward;
        for kind in [Call, Put] {
            let price = checked(pricer.price(kind, strike), ctx);
            let euro = checked(pricer.european_price(kind, strike), ctx);
            assert!(
                price.is_finite() && euro.is_finite() && euro >= 0.0 && price >= euro,
                "{ctx} {kind:?} K={strike} price={price} european={euro}"
            );
        }
        if strike > 0.0 {
            // A wing with negligible time value may have no invertible IV.
            let raw = checked(expiry.iv(strike), ctx);
            let smooth = checked(expiry.iv_smoothed(strike), ctx);
            assert!(
                raw.is_none_or(positive) && positive(smooth),
                "{ctx} K={strike} IV={raw:?} smoothed={smooth}"
            );
        }
    }
    let dist = expiry.distribution();
    let mut previous = 0.0;
    for ratio in [0.8, 1.0, 1.2] {
        let x = ratio * forward;
        let cdf = dist.cdf(x);
        let density = dist.density(x);
        assert!(
            (0.0..=1.0).contains(&cdf) && cdf + 1e-9 >= previous,
            "{ctx} CDF({x})={cdf} previous={previous}"
        );
        assert!(
            density.is_finite() && density >= 0.0,
            "{ctx} density({x})={density}"
        );
        previous = cdf;
    }
    let median = dist.quantile(0.5);
    assert!(
        median.is_some_and(|v| v.is_finite() && v >= 0.0),
        "{ctx} median={median:?}"
    );
    let m = checked(dist.moments(), ctx);
    assert!(
        m.mean.is_finite()
            && m.variance.is_finite()
            && m.variance >= 0.0
            && m.skewness.is_none_or(f64::is_finite)
            && m.excess_kurtosis.is_none_or(f64::is_finite),
        "{ctx} {m:?}"
    );
}

fn assert_interpolation(surface: &Surface, ctx: &str) {
    let carry = surface.carry();
    let times = carry.maturities();
    let check = |t, query| {
        let point = checked(carry.interpolate_with(t, query), ctx);
        let expiry = checked(surface.interpolate_expiry_with(t, query), ctx);
        assert!(positive(point.forward), "{ctx} {point:?}");
        assert_eq!(expiry.forward(), point.forward, "{ctx} T={t} {query:?}");
    };
    // The interpolation interval must stay on one delivery. Unnamed
    // deliveries are independent and have no interior point to sample.
    let delivery = carry.deliveries()[0].as_deref();
    if !surface.spec().is_futures() || delivery.is_some() {
        let next = surface
            .expiries()
            .skip(1)
            .find(|e| e.delivery() == delivery);
        if let Some(next) = next {
            for dividends in [
                DividendPolicy::Smooth,
                DividendPolicy::DiscreteAtEstimatedTime,
            ] {
                check(
                    times[0].midpoint(next.maturity()),
                    CarryQuery {
                        dividends,
                        delivery,
                    },
                );
            }
        }
    }
    for event in carry.dividends().unwrap_or_default() {
        let t = event.estimated_time;
        let eps = 0.5 * (t - event.earliest).min(event.latest - t).min(1e-5);
        for probe in [t - eps, t, t + eps] {
            check(
                probe,
                CarryQuery {
                    delivery: None,
                    dividends: DividendPolicy::DiscreteAtEstimatedTime,
                },
            );
        }
    }
}
