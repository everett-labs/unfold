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

//! Stability under conflicting parity quotes, isolated bad prices and small bid/ask noise.
//!
//! Clean fits must pass the audit and cover 95% of scored spreads within one tick. Every
//! perturbation must pass the audit. IV changes are in volatility points (vp), measured at
//! the same 31 strikes per expiry throughout each experiment.
//!
//! * Both-leg and ITM-only ramps span at least 2.5 and 2.0 ticks of independently measured parity
//!   conflict respectively. Consecutive fits must move by less than 0.35 vp.
//! * Simultaneous upward shocks and individual shocks in either direction must leave 95% of other
//!   spreads within a tick, both locally and globally. Median/max shifts must stay within 0.35/1.25
//!   vp. Prices must resist the shock and recover the original spread within one tick for
//!   simultaneous shocks and provably inconsistent single shocks.
//! * Each ±0.25 tick jitter seed must retain 90% coverage and keep median/max shifts within
//!   0.20/1.00 vp at every expiry.

use tests_integration::Shock;
use tests_integration::Shock::High;
use tests_integration::Shock::Low;
use tests_integration::assert_audit_passed;
use tests_integration::audited_surface;
use tests_integration::harness::Rng;
use tests_integration::iv_shifts;
use tests_integration::load_fixture;
use tests_integration::poison_quote;
use tests_integration::quote_mid;
use tests_integration::reference_call;
use unfold_core::ContractSpec;
use unfold_core::ExerciseStyle;
use unfold_core::Expiry;
use unfold_core::ExpiryQuotes;
use unfold_core::OptionChain;
use unfold_core::OptionKind;
use unfold_core::Result;
use unfold_core::Surface;
use unfold_core::config::CarryConfig;
use unfold_core::score_quotes;
use unfold_core::unfold;

fn baseline(chain: &OptionChain) -> Result<Surface> {
    let fit = unfold(chain)?;
    assert_audit_passed(&fit);
    assert!(fit.diagnostics.quote_fit.within_one_tick_pct >= 95.);
    Ok(fit.surface)
}

#[derive(Clone, Copy, Debug)]
enum RampMode {
    BothLegs,
    ItmOnly,
}

fn ramp_chain(mode: RampMode, displacement_ticks: f64) -> OptionChain {
    let t = 30.0 / 365.0;
    let tick = 0.05_f64;
    let d = (-0.03_f64 * t).exp();
    let f = 100.0 * (0.02_f64 * t).exp();
    let quotes = (0..21)
        .flat_map(|i| {
            let k = 80.0 + 2.0 * i as f64;
            let x = k / f;
            let lk = x.ln();
            let sig = 0.25 + 0.30 * (-lk).max(0.0) + 0.15 * lk * lk;
            let c = d * f * reference_call(x, sig * sig * t);
            let p = c - d * (f - k);
            let half = tick.max(0.015 * c.max(p));
            let bump = displacement_ticks * tick;
            let (dc, dp) = match mode {
                _ if !(98.0..=102.0).contains(&k) => (0.0, 0.0),
                RampMode::BothLegs => (bump / 2.0, -bump / 2.0),
                RampMode::ItmOnly if k < f => (bump, 0.0),
                RampMode::ItmOnly => (0.0, -bump),
            };
            let quote = |kind, mid| quote_mid(kind, k, mid, half, 0.);
            [
                quote(OptionKind::Call, c + dc),
                quote(OptionKind::Put, p + dp),
            ]
        })
        .collect();
    let mut chain = OptionChain::new(
        ContractSpec::linear_spot(ExerciseStyle::European),
        tick,
        vec![ExpiryQuotes::new(t, quotes)],
    );
    chain.spot_ref = Some(100.0);
    chain
}

// For each two-sided pair, C - P + K*D brackets the same prepaid forward. The gap
// between the highest lower and lowest upper bound is piecewise linear in D. Its
// minimum occurs at a discount endpoint or where two bounds on the same side meet.
// Widening every leg by one tick closes that gap by four ticks.
fn conflict_ticks(chain: &OptionChain) -> f64 {
    let expiry = &chain.expiries[0];
    let pairs: Vec<_> = expiry
        .quotes
        .chunks_exact(2)
        .filter_map(|pair| {
            let (c, p) = (&pair[0], &pair[1]);
            Some((c.strike, c.bid? - p.ask?, c.ask? - p.bid?))
        })
        .collect();
    assert_eq!(expiry.quotes.len(), 42);
    assert!(pairs.len() >= 3);
    let min_d = (-CarryConfig::default().max_rate * expiry.maturity).exp();
    let gap = |d: f64| {
        let lower = pairs
            .iter()
            .map(|&(k, lo, _)| lo + k * d)
            .fold(f64::NEG_INFINITY, f64::max);
        let upper = pairs
            .iter()
            .map(|&(k, _, hi)| hi + k * d)
            .fold(f64::INFINITY, f64::min);
        (lower - upper).max(0.0)
    };
    let mut best = gap(min_d).min(gap(1.0));
    for (i, &(k, lo, hi)) in pairs.iter().enumerate() {
        for &(other, l, h) in &pairs[..i] {
            for d in [(l - lo) / (k - other), (h - hi) / (k - other)] {
                if (min_d..=1.0).contains(&d) {
                    best = best.min(gap(d));
                }
            }
        }
    }
    best / (4.0 * chain.tick)
}

fn check_ramp(mode: RampMode) -> Result<()> {
    let chain = ramp_chain(mode, 0.);
    assert_eq!(conflict_ticks(&chain), 0.);
    let surface = baseline(&chain)?;
    let clean = surface.expiry(0).unwrap();
    let mut previous = None;
    let mut last = 0.;
    // In ITM-only mode a single leg absorbs the entire displacement.
    let (steps, increment, target) = match mode {
        RampMode::BothLegs => (320, 0.05, 2.5),
        RampMode::ItmOnly => (450, 0.03, 2.),
    };
    for step in 1..=steps {
        let chain = ramp_chain(mode, f64::from(step) * increment);
        let conflict = conflict_ticks(&chain);
        assert!(
            (last..=last + increment / 4. + 1e-10).contains(&conflict),
            "{mode:?} {step} {last} -> {conflict}"
        );
        let next = audited_surface(&chain)?;
        let (_, jump) = iv_shifts(
            clean,
            previous.as_ref().unwrap_or(&surface).expiry(0).unwrap(),
            next.expiry(0).unwrap(),
        )?;
        assert!(jump < 0.35, "{mode:?} {step} jump={jump}");
        previous = Some(next);
        last = conflict;
    }
    assert!(last >= target, "{mode:?} {last}");
    Ok(())
}

#[test]
fn conflict_ramp_stays_smooth() {
    check_ramp(RampMode::BothLegs).unwrap();
}

#[test]
fn itm_conflict_ramp_stays_smooth() {
    check_ramp(RampMode::ItmOnly).unwrap();
}
// A convex decreasing curve must admit a supporting line through each bid or
// above it, below every ask. Lower the line to the bid and intersect the allowed
// slopes. An empty intersection is a certificate, independent of the poisoned fit.
// European puts map to calls at clean carry. For American exercise only compare
// like kinds, reflecting put strikes so that both curves decrease.
fn statically_inconsistent(chain: &OptionChain, clean: Expiry<'_>) -> bool {
    let american = chain.spec.is_american();
    let f = clean.forward();
    let discount = clean.discount_factor().unwrap_or(1.0 / f); // inverse: C - P = 1 - K/F
    let bounds: Vec<_> = chain.expiries[1]
        .quotes
        .iter()
        .map(|q| {
            let (k, offset) = match q.kind {
                OptionKind::Call => (q.strike, 0.0),
                OptionKind::Put if american => (-q.strike, 0.0),
                OptionKind::Put => (q.strike, discount * (f - q.strike)),
            };
            let bid = q.bid.unwrap_or(0.0) + offset;
            let ask = q.ask.expect("fixture ask") + offset;
            (q.kind, k, bid, ask)
        })
        .collect();
    bounds.iter().any(|&(kind, k, bid, _)| {
        let mut lo = if american { -1.0 } else { -discount };
        let mut hi = 0.0_f64;
        for &(other, x, _, ask) in &bounds {
            if american && other != kind {
                continue;
            }
            if x < k {
                lo = lo.max((ask - bid) / (x - k));
            } else if x > k {
                hi = hi.min((ask - bid) / (x - k));
            } else if bid > ask {
                return true;
            }
        }
        lo > hi
    })
}

fn near_atm_otm_strikes(chain: &OptionChain, forward: f64) -> Vec<usize> {
    let quotes = &chain.expiries[1].quotes;
    let near_atm = 0.85 * forward..=1.15 * forward;
    let mut cands: Vec<_> = quotes
        .iter()
        .enumerate()
        .filter_map(|(i, q)| {
            let otm = (q.kind == OptionKind::Call) == (q.strike >= forward);
            let min_bid = 2.0 * q.tick.unwrap_or(chain.tick);
            (otm && near_atm.contains(&q.strike) && q.has_bid_and_ask() && q.bid? >= min_bid)
                .then_some(i)
        })
        .collect();
    cands.sort_by(|&a, &b| quotes[a].strike.total_cmp(&quotes[b].strike));
    cands
}

// Remove only the shocked contracts before scoring. Their opposite legs stay in the book.
fn check_shocks(
    chain: &OptionChain,
    clean: Expiry<'_>,
    indices: &[usize],
    shock: Shock,
    simultaneous: bool,
) -> Result<Option<bool>> {
    let mut input = chain.clone();
    for &i in indices {
        let q = &mut input.expiries[1].quotes[i];
        let bid = q.bid.unwrap();
        poison_quote(q, chain.tick, shock);
        if matches!(shock, Low) && (q.bid.unwrap() <= 0. || q.ask.unwrap() >= bid) {
            return Ok(None);
        }
    }
    let required = simultaneous || statically_inconsistent(&input, clean);
    let surface = audited_surface(&input)?;
    let after = surface.expiry(1).unwrap();
    assert_eq!(after.maturity(), clean.maturity());
    let (median, max) = iv_shifts(clean, clean, after)?;
    assert!(
        median <= 0.35 && max <= 1.25,
        "{indices:?} {shock:?} {median} {max}"
    );
    for &i in indices {
        let q = &chain.expiries[1].quotes[i];
        let bad = &input.expiries[1].quotes[i];
        let price = after.price(q.kind, q.strike)?;
        match shock {
            High => assert!(price < bad.bid.unwrap(), "{q:?} {price}"),
            Low => assert!(price > bad.ask.unwrap(), "{q:?} {price}"),
        }
        let miss =
            (q.bid.unwrap() - price).max(price - q.ask.unwrap()) / q.tick.unwrap_or(chain.tick);
        assert!(!required || miss <= 1.0001, "{q:?} {miss} ticks");
    }
    let mut sorted = indices.to_vec();
    sorted.sort_unstable();
    for i in sorted.into_iter().rev() {
        input.expiries[1].quotes.remove(i);
    }
    let coverage = |c: &OptionChain| score_quotes(&surface, c, 1e-4).map(|m| m.within_one_tick_pct);
    let global = coverage(&input)?;
    input.expiries = vec![input.expiries.swap_remove(1)];
    let local = coverage(&input)?;
    assert!(
        global >= 95. && local >= 95.,
        "{indices:?} {shock:?} {local} {global}"
    );
    Ok(Some(required))
}

#[test]
fn single_strike_bidirectional_poison_sweep_stays_local() -> Result<()> {
    // Two low-vol downs overlap the spread. Four more still admit a convex curve.
    for (name, picks, interior, expected) in [
        ("ext_ultra_low_vol", 3, 20, (38, 34)),
        ("syn_american_discrete_div", 2, 7, (14, 14)),
        ("syn_crypto_inverse_pure", 1, 4, (8, 8)),
    ] {
        let chain = load_fixture(name);
        let surface = baseline(&chain)?;
        let clean = surface.expiry(1).unwrap();
        assert_eq!(clean.maturity(), chain.expiries[1].maturity);
        assert!(!statically_inconsistent(&chain, clean), "{name}");
        let cands = near_atm_otm_strikes(&chain, clean.forward());
        let n = cands.len();
        assert_eq!(n, interior + 2, "{name}");
        assert!(n >= 3 * picks);
        let simultaneous: Vec<_> = (0..picks)
            .map(|i| {
                let group = &cands[i * n / picks..(i + 1) * n / picks];
                group[group.len() / 2]
            })
            .collect();
        assert_eq!(
            check_shocks(&chain, clean, &simultaneous, High, true)?,
            Some(true),
            "{name}"
        );
        let mut counts = (0, 0);
        for &i in &cands[1..n - 1] {
            for shock in [High, Low] {
                if let Some(proven) = check_shocks(&chain, clean, &[i], shock, false)? {
                    counts.0 += 1;
                    counts.1 += usize::from(proven);
                }
            }
        }
        assert_eq!(counts, expected, "{name}");
    }
    Ok(())
}

fn jitter(chain: &OptionChain, seed: u64) -> OptionChain {
    // Deterministic independent bid/ask draws in [-0.25, 0.25) ticks.
    let mut rng = Rng::from_seed(seed);
    let mut draw = || rng.range_f64(-0.25, 0.25);
    let mut perturbed = chain.clone();
    for q in perturbed.expiries.iter_mut().flat_map(|e| &mut e.quotes) {
        let tick = q.tick.unwrap_or(chain.tick);
        let (db, da) = (draw() * tick, draw() * tick);
        q.bid = q.bid.map(|bid| bid + db);
        q.ask = q.ask.map(|ask| ask + da);
    }
    perturbed
}

#[test]
fn jitter_perturbations_stay_lipschitz_stable() -> Result<()> {
    let chain = load_fixture("syn_american_discrete_div");
    let clean = baseline(&chain)?;
    assert_eq!(clean.n_expiries(), chain.expiries.len());
    for seed in 0..3 {
        let fit = unfold(&jitter(&chain, seed))?;
        assert_audit_passed(&fit);
        assert!(
            fit.diagnostics.quote_fit.within_one_tick_pct >= 90.,
            "seed={seed}"
        );
        assert_eq!(fit.surface.n_expiries(), clean.n_expiries());
        for (a, b) in clean.expiries().zip(fit.surface.expiries()) {
            assert_eq!(a.maturity(), b.maturity());
            let (median, max) = iv_shifts(a, a, b)?;
            assert!(
                median <= 0.20 && max <= 1.,
                "seed={seed} t={} {median} {max}",
                a.maturity()
            );
        }
    }
    Ok(())
}
