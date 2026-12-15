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

use std::error::Error;
use std::fs;
use std::path::Path;

use serde::Deserialize;
use tests_integration::reference_call;
use unfold_core::ContractSpec;
use unfold_core::ExerciseStyle;
use unfold_core::Expiry;
use unfold_core::ExpiryQuotes;
use unfold_core::Fit;
use unfold_core::OptionChain;
use unfold_core::OptionKind;
use unfold_core::Pricer;
use unfold_core::Quote;
use unfold_core::config::CarryConfig;
use unfold_core::evaluate_quote_fit;
use unfold_core::unfold;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;
type Grid = [f64; 31];

const SCORE_TOL_TICKS: f64 = 1e-4;

fn load_fixture(name: &str) -> TestResult<OptionChain> {
    #[derive(Deserialize)]
    struct Fixture {
        input: OptionChain,
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../fixtures")
        .join(format!("{}.json", name.to_ascii_lowercase()));
    Ok(serde_json::from_slice::<Fixture>(&fs::read(path)?)?.input)
}

fn failed<const N: usize>(checks: [(bool, &str); N]) -> String {
    checks
        .into_iter()
        .filter_map(|(ok, gate)| (!ok).then_some(gate))
        .collect::<Vec<_>>()
        .join(", ")
}

fn report(header: &str, failures: Vec<String>) {
    assert!(
        failures.is_empty(),
        "Failing rows: {}\n{header}\n{}",
        failures.len(),
        failures.join("\n")
    );
}

fn audited(fit: &Fit) -> bool {
    fit.audit.as_ref().is_some_and(|audit| audit.passed)
}

fn baseline_failures(name: &str, fit: &Fit) -> Vec<String> {
    let pct = fit.diagnostics.quote_fit.within_one_tick_pct;
    if audited(fit) && pct >= 95.0 {
        return Vec::new();
    }
    vec![format!(
        "{name} clean audit={} coverage={pct:.2}%",
        audited(fit)
    )]
}

fn active_strikes(clean: Expiry<'_>) -> TestResult<Grid> {
    let width = clean.atm_total_variance().ok_or("no ATM variance")?.sqrt();
    if !width.is_finite() || width <= 0.0 {
        return Err("invalid ATM width".into());
    }
    Ok(std::array::from_fn(|i| {
        clean.forward() * ((i as f64 - 15.0) * width / 10.0).exp()
    }))
}

fn sample_iv(expiry: Expiry<'_>, strikes: &Grid) -> TestResult<Grid> {
    let mut iv = [0.0; 31];
    for (value, &strike) in iv.iter_mut().zip(strikes) {
        *value = expiry
            .iv(strike)?
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("no finite IV at {strike}"))?
            * 100.0;
    }
    Ok(iv)
}

struct Shift {
    median: f64,
    max: f64,
}

fn shift(before: &Grid, after: &Grid) -> Shift {
    let mut delta: Grid = std::array::from_fn(|i| (after[i] - before[i]).abs());
    delta.sort_by(f64::total_cmp);
    Shift {
        median: delta[15],
        max: delta[30],
    }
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
            let quote = |kind, mid| match kind {
                _ if mid <= half => Quote::ask_only(kind, k, mid + half),
                OptionKind::Call => Quote::call(k, mid - half, mid + half),
                OptionKind::Put => Quote::put(k, mid - half, mid + half),
            };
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

fn check_ramp(mode: RampMode) -> TestResult {
    let clean = ramp_chain(mode, 0.0);
    assert_eq!(conflict_ticks(&clean), 0.0);
    let fit = unfold(&clean)?;
    let expiry = fit.surface.expiry(0).ok_or("missing ramp expiry")?;
    let strikes = active_strikes(expiry)?;
    let mut previous = Some(sample_iv(expiry, &strikes)?);
    let mut failures = baseline_failures("ramp", &fit);
    let mut last = 0.0;
    // Keep each leg's move small even while the spreads overlap. In ITM-only mode
    // a single leg absorbs the entire displacement instead of half.
    let (steps, increment, target) = match mode {
        RampMode::BothLegs => (320, 0.05, 2.5),
        RampMode::ItmOnly => (450, 0.03, 2.0),
    };
    for step in 1..=steps {
        let displacement = step as f64 * increment;
        let chain = ramp_chain(mode, displacement);
        let conflict = conflict_ticks(&chain);
        let sample = || -> TestResult<_> {
            let fit = unfold(&chain)?;
            let expiry = fit.surface.expiry(0).ok_or("missing ramp expiry")?;
            Ok((audited(&fit), sample_iv(expiry, &strikes)?))
        };
        let interval = format!("{displacement:7.2}    {last:7.4} -> {conflict:7.4}");
        if !(last..=last + increment / 4.0 + 1e-10).contains(&conflict) {
            failures.push(format!("{interval}  invalid conflict step"));
        }
        previous = match sample() {
            Ok((audit, iv)) => {
                let jump = previous
                    .as_ref()
                    .map_or(f64::NAN, |before| shift(before, &iv).max);
                let gates = failed([(audit, "audit"), (jump < 0.35, "jump")]);
                if !gates.is_empty() {
                    failures.push(format!("{interval}  {jump:>9.4}  {gates}"));
                }
                Some(iv)
            }
            Err(err) => {
                failures.push(format!("{interval}  {err}"));
                None
            }
        };
        last = conflict;
    }
    if last < target {
        failures.push(format!("{mode:?} reached only {last:.4} conflict ticks"));
    }
    report(
        "C-P bump    conflict ticks      jump (vp)  failed",
        failures,
    );
    Ok(())
}

#[test]
fn test_conflict_ramp_smoothness() -> TestResult {
    check_ramp(RampMode::BothLegs)
}

#[test]
fn test_itm_conflict_ramp_smoothness() -> TestResult {
    check_ramp(RampMode::ItmOnly)
}

#[derive(Clone, Copy, Debug)]
enum PoisonDirection {
    Up,
    Down,
}

struct Shock {
    index: usize,
    direction: PoisonDirection,
    bid: f64,
    ask: f64,
}

impl Shock {
    fn new(chain: &OptionChain, index: usize, direction: PoisonDirection) -> Option<Self> {
        let original = &chain.expiries[1].quotes[index];
        let tick = original.tick.unwrap_or(chain.tick);
        let bid = original.bid.expect("eligible bid");
        let mid = (bid + original.ask.expect("eligible ask")) / 2.0;
        let bad_mid = match direction {
            PoisonDirection::Up => 1.45 * mid + 3.0 * tick,
            PoisonDirection::Down => 0.55 * mid,
        };
        let (bad_bid, bad_ask) = (bad_mid - tick, bad_mid + tick);
        match direction {
            PoisonDirection::Down if bad_bid <= 0.0 || bad_ask >= bid => None,
            _ => Some(Self {
                index,
                direction,
                bid: bad_bid,
                ask: bad_ask,
            }),
        }
    }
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

enum Recovery {
    Required,
    Plausible,
}

struct PoisonCase {
    poisoned: OptionChain,
    shocks: Vec<Shock>,
    recovery: Recovery,
}

impl PoisonCase {
    fn single(chain: &OptionChain, expiry: Expiry<'_>, shock: Shock) -> Self {
        let shocks = vec![shock];
        let poisoned = apply_shocks(chain, &shocks);
        let recovery = if statically_inconsistent(&poisoned, expiry) {
            Recovery::Required
        } else {
            Recovery::Plausible
        };
        Self {
            poisoned,
            shocks,
            recovery,
        }
    }
}

struct PoisonBaseline<'a> {
    name: &'a str,
    chain: &'a OptionChain,
    expiry: Expiry<'a>,
    strikes: Grid,
    iv: Grid,
}

impl PoisonBaseline<'_> {
    fn run_case(&self, case: PoisonCase) -> Vec<String> {
        match self.scored_rows(case.poisoned, &case.shocks, case.recovery) {
            Ok(rows) => rows,
            Err(e) => case
                .shocks
                .iter()
                .map(|shock| {
                    let q = &self.chain.expiries[1].quotes[shock.index];
                    format!(
                        "{} {} {:?} {:?}  {e}",
                        self.name, q.strike, q.kind, shock.direction
                    )
                })
                .collect(),
        }
    }

    fn scored_rows(
        &self,
        poisoned: OptionChain,
        shocks: &[Shock],
        recovery: Recovery,
    ) -> TestResult<Vec<String>> {
        let fit = unfold(&poisoned)?;
        let expiry = fit
            .surface
            .expiry(1)
            .filter(|e| e.maturity() == self.expiry.maturity())
            .ok_or("missing poisoned expiry")?;
        let movement = shift(&self.iv, &sample_iv(expiry, &self.strikes)?);
        let (local, global) = untouched_coverage(&fit, poisoned, shocks)?;
        let score = PoisonScore {
            pricer: expiry.pricer(),
            audit: audited(&fit),
            local,
            global,
            movement,
            recovery,
        };
        Ok(shocks
            .iter()
            .filter_map(|shock| score.failure(self, shock))
            .collect())
    }
}

// Remove only the shocked contracts, keeping their opposite legs intact.
fn untouched_coverage(
    fit: &Fit,
    mut chain: OptionChain,
    shocks: &[Shock],
) -> TestResult<(f64, f64)> {
    let mut indices: Vec<_> = shocks.iter().map(|shock| shock.index).collect();
    indices.sort_unstable();
    for index in indices.into_iter().rev() {
        chain.expiries[1].quotes.remove(index);
    }
    let score = |chain: &OptionChain| {
        evaluate_quote_fit(&fit.surface, chain, SCORE_TOL_TICKS).map(|s| s.within_one_tick_pct)
    };
    let global = score(&chain)?;
    chain.expiries = vec![chain.expiries.swap_remove(1)];
    let local = score(&chain)?;
    Ok((local, global))
}

struct PoisonScore<'a> {
    pricer: Pricer<'a>,
    audit: bool,
    local: f64,
    global: f64,
    movement: Shift,
    recovery: Recovery,
}

impl PoisonScore<'_> {
    fn failure(&self, baseline: &PoisonBaseline<'_>, shock: &Shock) -> Option<String> {
        let name = baseline.name;
        let q = &baseline.chain.expiries[1].quotes[shock.index];
        let kind = format!("{:?}", q.kind);
        let direction = format!("{:?}", shock.direction);
        let key = format!("{name:<25} {:>8} {kind:4} {direction:4}", q.strike);
        let price = match self.pricer.price(q.kind, q.strike) {
            Ok(price) => price,
            Err(e) => return Some(format!("{key}  {e}")),
        };
        let resisted = match shock.direction {
            PoisonDirection::Up => price < shock.bid,
            PoisonDirection::Down => price > shock.ask,
        };
        let outside = (q.bid.unwrap() - price).max(price - q.ask.unwrap());
        let miss = outside.max(0.0) / q.tick.unwrap_or(baseline.chain.tick);
        let recovery_ok =
            matches!(self.recovery, Recovery::Plausible) || miss <= 1.0 + SCORE_TOL_TICKS;
        let gates = failed([
            (self.audit, "audit"),
            (resisted, "direction"),
            (self.local >= 95.0, "local"),
            (self.global >= 95.0, "global"),
            (self.movement.median <= 0.35, "median"),
            (self.movement.max <= 1.25, "max"),
            (recovery_ok, "recovery"),
        ]);
        (!gates.is_empty()).then(|| {
            format!(
                "{key}  {:6.2}  {:6.2}  {:6.3}  {:6.3}  {miss:8.3}  {gates}",
                self.local, self.global, self.movement.median, self.movement.max
            )
        })
    }
}

fn apply_shocks(chain: &OptionChain, shocks: &[Shock]) -> OptionChain {
    let mut poisoned = chain.clone();
    for shock in shocks {
        let q = &mut poisoned.expiries[1].quotes[shock.index];
        q.bid = Some(shock.bid);
        q.ask = Some(shock.ask);
    }
    poisoned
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

fn simultaneous_cases(
    chain: &OptionChain,
    cands: &[usize],
    expected_picks: usize,
) -> TestResult<Vec<PoisonCase>> {
    let n = cands.len();
    if n < 3 * expected_picks {
        return Err(format!("{n} eligible strikes for {expected_picks} groups").into());
    }
    let shocks: Vec<_> = (0..expected_picks)
        .map(|i| {
            let group = &cands[i * n / expected_picks..(i + 1) * n / expected_picks];
            Shock::new(chain, group[group.len() / 2], PoisonDirection::Up).unwrap()
        })
        .collect();
    Ok(vec![PoisonCase {
        poisoned: apply_shocks(chain, &shocks),
        shocks,
        recovery: Recovery::Required,
    }])
}

struct SweepSpec {
    interior: usize,
    valid: usize,
    inconsistent: usize,
}

fn sweep_cases(
    name: &str,
    chain: &OptionChain,
    expiry: Expiry<'_>,
    cands: &[usize],
    expected: SweepSpec,
) -> TestResult<(Vec<PoisonCase>, Vec<String>)> {
    let mut rows = Vec::new();
    if statically_inconsistent(chain, expiry) {
        rows.push(format!("{name} clean quotes inconsistent at clean carry"));
    }
    let n = cands.len();
    let needed = expected.interior + 2;
    if n != needed {
        return Err(format!("{n} eligible strikes, expected {needed}").into());
    }
    let cases: Vec<_> = cands[1..n - 1]
        .iter()
        .flat_map(|&i| [(i, PoisonDirection::Up), (i, PoisonDirection::Down)])
        .filter_map(|(i, direction)| Shock::new(chain, i, direction))
        .map(|shock| PoisonCase::single(chain, expiry, shock))
        .collect();
    let proofs = cases
        .iter()
        .filter(|case| matches!(case.recovery, Recovery::Required))
        .count();

    let mismatch = |kind, actual, target| {
        (actual != target).then(|| format!("{name} {actual} {kind} shocks, expected {target}"))
    };
    rows.extend(mismatch("valid", cases.len(), expected.valid));
    rows.extend(mismatch("inconsistent", proofs, expected.inconsistent));
    Ok((cases, rows))
}

type CaseBuilder<S> =
    fn(&str, &OptionChain, Expiry<'_>, &[usize], S) -> TestResult<(Vec<PoisonCase>, Vec<String>)>;

fn run_poison_fixture<S>(
    name: &str,
    expected: S,
    build: CaseBuilder<S>,
) -> TestResult<Vec<String>> {
    let chain = load_fixture(name)?;
    let fit = unfold(&chain)?;
    let expiry = fit.surface.expiry(1).ok_or("missing clean expiry")?;
    if expiry.maturity() != chain.expiries[1].maturity {
        return Err("expiry 1 maturity mismatch".into());
    }
    let strikes = active_strikes(expiry)?;
    let baseline = PoisonBaseline {
        name,
        chain: &chain,
        expiry,
        strikes,
        iv: sample_iv(expiry, &strikes)?,
    };
    let mut rows = baseline_failures(name, &fit);
    let cands = near_atm_otm_strikes(&chain, expiry.forward());
    let (cases, failures) = build(name, &chain, expiry, &cands, expected)?;
    rows.extend(failures);
    rows.extend(cases.into_iter().flat_map(|case| baseline.run_case(case)));
    Ok(rows)
}

fn check_poison<S>(fixtures: [(&str, S); 3], build: CaseBuilder<S>) {
    let mut failures = Vec::new();
    for (name, expected) in fixtures {
        match run_poison_fixture(name, expected, build) {
            Ok(rows) => failures.extend(rows),
            Err(e) => failures.push(format!("{name} clean: {e}")),
        }
    }
    report(
        "fixture                     strike kind dir   local% global%  med vp  max vp  miss (t)  failed",
        failures,
    );
}

#[test]
fn test_poison_quote_resilience() {
    let fixtures = [
        ("EXT_ULTRA_LOW_VOL", 3),
        ("SYN_AMERICAN_DISCRETE_DIV", 2),
        ("SYN_CRYPTO_INVERSE_PURE", 1),
    ];
    check_poison(fixtures, |_, chain, _, cands, picks| {
        Ok((simultaneous_cases(chain, cands, picks)?, Vec::new()))
    });
}

#[test]
fn test_poison_single_strike_bidirectional_sweep() {
    // The two invalid low-vol downs overlap their original spreads. Four other
    // downs still admit a convex curve, so only 34 of 38 require recovery.
    let fixtures = [
        (
            "EXT_ULTRA_LOW_VOL",
            SweepSpec {
                interior: 20,
                valid: 38,
                inconsistent: 34,
            },
        ),
        (
            "SYN_AMERICAN_DISCRETE_DIV",
            SweepSpec {
                interior: 7,
                valid: 14,
                inconsistent: 14,
            },
        ),
        (
            "SYN_CRYPTO_INVERSE_PURE",
            SweepSpec {
                interior: 4,
                valid: 8,
                inconsistent: 8,
            },
        ),
    ];
    check_poison(fixtures, sweep_cases);
}

fn jitter(chain: &OptionChain, seed: u64) -> OptionChain {
    // Deterministic independent bid/ask draws in [-0.25, 0.25) ticks.
    let mut state = 6364136223846793005u64
        .wrapping_mul(seed + 101)
        .wrapping_add(1);
    let mut draw = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        (unit - 0.5) * 0.5
    };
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
fn test_jitter_lipschitz_stability() -> TestResult {
    let chain = load_fixture("SYN_AMERICAN_DISCRETE_DIV")?;
    let clean = unfold(&chain)?;
    let baseline = clean
        .surface
        .expiries()
        .map(|expiry| -> TestResult<_> {
            let strikes = active_strikes(expiry)?;
            Ok((expiry.maturity(), strikes, sample_iv(expiry, &strikes)?))
        })
        .collect::<TestResult<Vec<_>>>()?;
    assert_eq!(baseline.len(), chain.expiries.len());
    let mut failures = baseline_failures("jitter", &clean);
    for seed in 0..3 {
        let fit = match unfold(&jitter(&chain, seed)) {
            Ok(fit) => fit,
            Err(e) => {
                failures.push(format!("{seed}  {e}"));
                continue;
            }
        };
        let pct = fit.diagnostics.quote_fit.within_one_tick_pct;
        let gates = failed([
            (audited(&fit), "audit"),
            (pct >= 90.0, "coverage"),
            (fit.surface.n_expiries() == baseline.len(), "expiry count"),
        ]);
        if !gates.is_empty() {
            failures.push(format!(
                "{seed:4}     all  {pct:6.2}                  {gates}"
            ));
        }
        for (j, (maturity, strikes, before)) in baseline.iter().enumerate() {
            let key = format!("{seed:4}  {j:6}  {pct:6.2}");
            let after = fit
                .surface
                .expiry(j)
                .filter(|expiry| expiry.maturity() == *maturity)
                .ok_or_else(|| "missing matching expiry".into())
                .and_then(|expiry| sample_iv(expiry, strikes));
            match after {
                Ok(iv) => {
                    let Shift { median, max } = shift(before, &iv);
                    let gates = failed([(median <= 0.20, "median"), (max <= 1.0, "max")]);
                    if !gates.is_empty() {
                        failures.push(format!("{key}  {median:6.3}  {max:6.3}  {gates}"));
                    }
                }
                Err(e) => failures.push(format!("{key}  {e}")),
            }
        }
    }
    report("seed  expiry   fit %  med vp  max vp  failed", failures);
    Ok(())
}
