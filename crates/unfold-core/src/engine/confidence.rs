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

//! Read-only calibration confidence and structural evidence diagnostics.

use std::collections::BTreeMap;
use std::panic;

use serde::Deserialize;
use serde::Serialize;

use crate::audit::AuditReport;
use crate::carry::CarryCurve;
use crate::carry::CarrySource;
use crate::carry::log_discount_between;
use crate::chain::OptionChain;
use crate::chain::OptionKind;
use crate::chain::PreparedChain;
use crate::chain::RATE_DEADBAND;
use crate::chain::Row;
use crate::chain::StrikePair;
use crate::engine::Engine;
use crate::engine::FitConfig;
use crate::prices::RawPrice;
use crate::prices::RawSpread;
use crate::spline_qp::Surface;
use crate::spline_qp::direct::CashPolicy;
use crate::spline_qp::direct::contrast_scores;
use crate::spline_qp::direct::supported_term;
use crate::statistics::median;

/// Annualized rate gap (200 bp) above which external rate-curve disagreement
/// escalates from informational to investigate.
const SEVERE_RATE_GAP: f64 = 0.02;

/// Log-discount discrepancy (`|r_fitted - r_ref| * T = 100 bp` of actual
/// discount factor) above which a `>= SEVERE_RATE_GAP` disagreement escalates
/// to investigate even when individual expiries have weak discount leverage.
const SEVERE_DISCOUNT_GAP: f64 = 0.01;

/// Summary severity for calibration confidence diagnostics.
///
/// Separate from [`AuditReport::passed`](crate::AuditReport::passed): an
/// arbitrage-free surface can still carry weak carry identification, disagree
/// with external inputs, or sit on top of conflicting raw quotes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ConfidenceLevel {
    /// No severe contradiction or instability was detected.
    #[default]
    Informational,
    /// Evidence points to a material disagreement or local quote conflict that
    /// warrants inspection.
    Investigate,
    /// Counterfactual checks could not resolve the fit's economic stability.
    Unresolved,
}

/// Machine-readable reasons contributing to [`CalibrationConfidence`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ConfidenceReason {
    /// One or more expiries fell back to spot or had weak parity evidence without an active
    /// published forward.
    WeakForward,
    /// One or more upfront linear expiries had weak strike leverage for discount estimation.
    WeakDiscount,
    /// Fitted zero rates diverged from the supplied
    /// [`OptionChain::rate_curve`](crate::OptionChain::rate_curve).
    RateDisagreement,
    /// Fitted discrete dividends diverged from declared cash amounts in
    /// [`OptionChain::declared_dividends`](crate::OptionChain::declared_dividends).
    DividendDisagreement,
    /// Raw quotes exhibited an actionable local arbitrage contradiction or sparse concentration.
    QuoteConflict,
    /// Removing a single suspect strike moved fitted carry materially.
    ExcessiveStrikeInfluence,
    /// Alternative carry or dividend structures explained the book comparably well.
    CompetingCarryModel,
    /// One or more counterfactual refits did not complete.
    IncompleteCheck,
}

/// Raw quote strike flagged for a local structural conflict or sparse concentration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SuspectStrike {
    /// Zero-based expiry index in maturity order, matching
    /// [`Surface::expiry`](crate::Surface::expiry).
    pub expiry_index: usize,
    /// Quoted strike price in chain units.
    pub strike: f64,
    /// Non-negative conflict score in tick units after accounting for spreads (`0.0` for sparse
    /// concentration).
    pub score: f64,
}

/// Carry sensitivity measured across counterfactual refits.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CounterfactualSensitivity {
    /// Maximum forward shift in chain ticks across counterfactual refits.
    pub forward_ticks: f64,
    /// Spot shift in chain ticks across counterfactual refits.
    pub spot_ticks: f64,
    /// Maximum discount-factor shift in basis points (`|ΔD| * 10_000`).
    pub discount_bp: f64,
    /// Maximum discrete dividend present-value shift in chain ticks.
    pub dividend_ticks: f64,
    /// Whether the active set of inferred dividend windows changed or any dividend PV shifted by
    /// more than one tick across refits.
    pub unstable_dividends: bool,
}

/// Economic evidence and sensitivity diagnostics for a completed [`Fit`](crate::Fit).
///
/// All expiry indices are zero-based in maturity order, matching
/// [`Surface::expiry`](crate::Surface::expiry). Every emitted floating-point
/// field is guaranteed finite and non-negative.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CalibrationConfidence {
    /// Highest severity level triggered by the active checks.
    #[serde(default)]
    pub level: ConfidenceLevel,
    /// Active reason tags in deterministic order without duplicates.
    #[serde(default)]
    pub reasons: Vec<ConfidenceReason>,
    /// Sorted maturity-order expiry indices with weak forward identification.
    #[serde(default)]
    pub weak_forwards: Vec<usize>,
    /// Sorted maturity-order expiry indices with weak discount leverage.
    #[serde(default)]
    pub weak_discounts: Vec<usize>,
    /// Sorted maturity-order expiry indices whose fitted zero rate differed from `rate_curve`
    /// beyond the built-in 25 bp deadband.
    #[serde(default)]
    pub rate_disagreement: Vec<usize>,
    /// Maximum absolute annualized rate gap in basis points across expiries, or `None` when
    /// no external `rate_curve` applies.
    #[serde(default)]
    pub max_rate_gap_bp: Option<f64>,
    /// Sorted maturity-order expiry indices whose fitted dividend PV diverged from a declared
    /// cash dividend amount.
    #[serde(default)]
    pub dividend_disagreement: Vec<usize>,
    /// Maximum absolute dividend PV gap in chain ticks across declared cash amounts, or `None`
    /// when no declared dividend specifies an amount.
    #[serde(default)]
    pub max_dividend_gap_ticks: Option<f64>,
    /// Top actionable raw-quote conflict or sparse concentration candidate, if any.
    #[serde(default)]
    pub suspect_strike: Option<SuspectStrike>,
    /// Counterfactual refit sensitivity when on-demand stability checks ran, otherwise `None`.
    #[serde(default)]
    pub sensitivity: Option<CounterfactualSensitivity>,
}

/// Internal suspect candidate retained for downstream counterfactual checks.
#[derive(Debug, Clone, Copy)]
struct Suspect {
    expiry_index: usize,
    strike: f64,
    strength: f64,
    peers: usize,
    parity: f64,
}

impl Suspect {
    fn to_public(self) -> SuspectStrike {
        SuspectStrike {
            expiry_index: self.expiry_index,
            strike: self.strike,
            score: saturating_non_neg(self.strength),
        }
    }
}

#[derive(Clone, Copy)]
enum CounterfactualJob {
    DropStrike { expiry_index: usize, strike: f64 },
    NoPayments,
}

#[derive(Clone, Copy)]
struct LivePair {
    strike: f64,
    call: RawSpread,
    put: RawSpread,
    tick: f64,
    parity_low: f64,
    parity_high: f64,
}

impl LivePair {
    fn from_spreads(strike: f64, call: RawSpread, put: RawSpread, tick: f64) -> Self {
        let diff = call.minus(put);
        Self {
            strike,
            call,
            put,
            tick,
            parity_low: diff.bid,
            parity_high: diff.ask,
        }
    }

    fn straddle_mid(self) -> f64 {
        self.call.midpoint().value() + self.put.midpoint().value()
    }
}

fn saturating_non_neg(value: f64) -> f64 {
    if value.is_nan() || value <= 0.0 {
        0.0
    } else {
        value.min(f64::MAX)
    }
}

fn live_pair_count(chain: &PreparedChain<'_>, expiry_index: usize) -> usize {
    chain.pairs[expiry_index]
        .iter()
        .filter(|pair| {
            chain.rows[pair.call].raw_spread().is_some()
                && chain.rows[pair.put].raw_spread().is_some()
        })
        .count()
}

fn live_pairs(chain: &PreparedChain<'_>, expiry_index: usize) -> Vec<LivePair> {
    chain.pairs[expiry_index]
        .iter()
        .filter_map(|pair| {
            let call = chain.rows[pair.call].raw_spread()?;
            let put = chain.rows[pair.put].raw_spread()?;
            Some(LivePair::from_spreads(
                pair.strike,
                call,
                put,
                chain.pair_tick(*pair),
            ))
        })
        .collect()
}

/// Compute read-only confidence diagnostics, running on-demand American
/// counterfactual refits when cheap structural triggers fire.
pub(crate) fn assess(
    input: &OptionChain,
    chain: &PreparedChain<'_>,
    surface: &Surface,
    audit: Option<&AuditReport>,
    cfg: &FitConfig,
    anchor: Option<&Surface>,
) -> CalibrationConfidence {
    let carry = surface.carry();
    let mut level = ConfidenceLevel::Informational;
    let mut reasons = Vec::new();

    let (weak_forwards, weak_discounts) = assess_carry_identification(chain, carry);
    if !weak_forwards.is_empty() {
        reasons.push(ConfidenceReason::WeakForward);
    }
    if !weak_discounts.is_empty() {
        reasons.push(ConfidenceReason::WeakDiscount);
    }

    let (rate_disagreement, max_rate_gap_bp, severe_rate) =
        assess_rate_disagreement(chain, carry, cfg, &weak_discounts);
    if !rate_disagreement.is_empty() {
        reasons.push(ConfidenceReason::RateDisagreement);
    }
    if severe_rate {
        level = level.max(ConfidenceLevel::Investigate);
    }

    let (dividend_disagreement, max_dividend_gap_ticks, severe_dividend) =
        assess_dividend_disagreement(chain, surface);
    if !dividend_disagreement.is_empty() {
        reasons.push(ConfidenceReason::DividendDisagreement);
    }
    if severe_dividend {
        level = level.max(ConfidenceLevel::Investigate);
    }

    let mut candidates = find_actionable_suspects(chain, carry, cfg);
    let suspect_strike = candidates.first().copied().map(Suspect::to_public);
    if suspect_strike.is_some() {
        reasons.push(ConfidenceReason::QuoteConflict);
        level = level.max(ConfidenceLevel::Investigate);
    }

    candidates.truncate(2);
    let run_smooth = smooth_candidate(chain, surface);
    let mut outcome = CounterfactualOutcome {
        level,
        reasons,
        suspect_strike,
        sensitivity: None,
    };

    if chain.spec.is_american() && (!candidates.is_empty() || run_smooth) {
        if !(cfg.run_audit && audit.is_some_and(|report| report.passed)) {
            if run_smooth {
                outcome.reasons.push(ConfidenceReason::CompetingCarryModel);
                outcome.level = outcome.level.max(ConfidenceLevel::Investigate);
            }
            outcome.reasons.push(ConfidenceReason::IncompleteCheck);
            outcome.level = outcome.level.max(ConfidenceLevel::Investigate);
        } else {
            let ctx = CounterfactualContext {
                input,
                chain,
                surface,
                cfg,
                anchor,
            };
            ctx.assess(candidates, run_smooth, &mut outcome);
        }
    }

    outcome.reasons.sort();
    outcome.reasons.dedup();

    CalibrationConfidence {
        level: outcome.level,
        reasons: outcome.reasons,
        weak_forwards,
        weak_discounts,
        rate_disagreement,
        max_rate_gap_bp,
        dividend_disagreement,
        max_dividend_gap_ticks,
        suspect_strike: outcome.suspect_strike,
        sensitivity: outcome.sensitivity,
    }
}

struct CounterfactualContext<'a> {
    input: &'a OptionChain,
    chain: &'a PreparedChain<'a>,
    surface: &'a Surface,
    cfg: &'a FitConfig,
    anchor: Option<&'a Surface>,
}

struct CounterfactualOutcome {
    level: ConfidenceLevel,
    reasons: Vec<ConfidenceReason>,
    suspect_strike: Option<SuspectStrike>,
    sensitivity: Option<CounterfactualSensitivity>,
}

impl CounterfactualContext<'_> {
    fn assess(
        &self,
        candidates: Vec<Suspect>,
        run_smooth: bool,
        outcome: &mut CounterfactualOutcome,
    ) {
        let mut jobs = Vec::with_capacity(candidates.len() + usize::from(run_smooth));
        for candidate in &candidates {
            jobs.push(CounterfactualJob::DropStrike {
                expiry_index: candidate.expiry_index,
                strike: candidate.strike,
            });
        }
        if run_smooth {
            jobs.push(CounterfactualJob::NoPayments);
        }

        let outcomes = run_parallel(&jobs, |job| match *job {
            CounterfactualJob::DropStrike {
                expiry_index,
                strike,
            } => {
                let reduced =
                    chain_without_strikes(self.input, self.chain, &[(expiry_index, strike)]);
                Engine::solve_counterfactual(&reduced, self.cfg, self.anchor, CashPolicy::Joint)
            }
            CounterfactualJob::NoPayments => Engine::solve_counterfactual(
                self.input,
                self.cfg,
                self.anchor,
                CashPolicy::NoPayments,
            ),
        });

        let mut outcomes = outcomes.into_iter();
        self.assess_deletions(candidates, &mut outcomes, outcome);
        if run_smooth {
            self.assess_smooth_carry(outcomes.next().flatten(), outcome);
        }
    }

    fn assess_deletions(
        &self,
        candidates: Vec<Suspect>,
        outcomes: &mut impl Iterator<Item = Option<Surface>>,
        outcome: &mut CounterfactualOutcome,
    ) {
        let mut best_deletion: Option<(Suspect, CounterfactualSensitivity)> = None;
        let mut incomplete = false;
        for candidate in candidates {
            let Some(alt) = outcomes.next().flatten() else {
                incomplete = true;
                continue;
            };
            let candidate_sensitivity =
                measure_sensitivity(self.surface, &alt, self.chain.min_tick());
            let better = best_deletion.is_none_or(|(_, prev)| {
                let (prev_tier, prev_mag) = sensitivity_rank(&prev);
                let (cur_tier, cur_mag) = sensitivity_rank(&candidate_sensitivity);
                cur_tier > prev_tier || (cur_tier == prev_tier && cur_mag > prev_mag)
            });
            if better {
                best_deletion = Some((candidate, candidate_sensitivity));
            }
        }

        if let Some((best_candidate, best_sensitivity)) = best_deletion {
            outcome.sensitivity = Some(best_sensitivity);
            if is_excessive(&best_sensitivity) {
                outcome.suspect_strike = Some(best_candidate.to_public());
                outcome
                    .reasons
                    .push(ConfidenceReason::ExcessiveStrikeInfluence);
            }
            if is_material(&best_sensitivity) {
                outcome.level = outcome.level.max(ConfidenceLevel::Unresolved);
            }
        }
        if incomplete {
            outcome.reasons.push(ConfidenceReason::IncompleteCheck);
        }
    }

    fn assess_smooth_carry(
        &self,
        smooth_outcome: Option<Surface>,
        outcome: &mut CounterfactualOutcome,
    ) {
        outcome.reasons.push(ConfidenceReason::CompetingCarryModel);
        outcome.level = outcome.level.max(ConfidenceLevel::Investigate);
        let Some(smooth_surface) = smooth_outcome else {
            outcome.reasons.push(ConfidenceReason::IncompleteCheck);
            return;
        };
        let smooth_sensitivity =
            measure_sensitivity(self.surface, &smooth_surface, self.chain.min_tick());
        outcome.sensitivity = Some(match outcome.sensitivity {
            Some(existing) => merge_sensitivity(existing, smooth_sensitivity),
            None => smooth_sensitivity,
        });
        let Some((cash_gain, supporter, support_count)) =
            evidence(self.chain, &smooth_surface, self.surface)
        else {
            outcome.reasons.push(ConfidenceReason::IncompleteCheck);
            return;
        };
        if cash_gain <= 0.01 || support_count < 3 {
            outcome.level = outcome.level.max(ConfidenceLevel::Unresolved);
            return;
        }
        let check_chain = chain_without_strikes(self.input, self.chain, &[supporter]);
        let Some(check_surface) =
            Engine::solve_counterfactual(&check_chain, self.cfg, self.anchor, CashPolicy::Joint)
        else {
            outcome.reasons.push(ConfidenceReason::IncompleteCheck);
            return;
        };
        let check_sensitivity =
            measure_sensitivity(self.surface, &check_surface, self.chain.min_tick());
        let has_div = check_surface
            .carry()
            .dividends()
            .is_some_and(|divs| !divs.is_empty());
        if check_sensitivity.unstable_dividends || !has_div {
            outcome.level = outcome.level.max(ConfidenceLevel::Unresolved);
        }
    }
}

fn run_parallel<J: Sync, T: Send>(jobs: &[J], work: impl Fn(&J) -> T + Sync) -> Vec<T> {
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::thread;

    let count = jobs.len();
    if count <= 1 || cfg!(target_family = "wasm") {
        return jobs.iter().map(work).collect();
    }
    let workers = thread::available_parallelism()
        .map_or(1, usize::from)
        .min(count);
    if workers <= 1 {
        return jobs.iter().map(work).collect();
    }
    let next_index = AtomicUsize::new(0);
    let run = || {
        let mut batch = Vec::new();
        loop {
            let idx = next_index.fetch_add(1, Ordering::Relaxed);
            if idx >= count {
                return batch;
            }
            batch.push((idx, work(&jobs[idx])));
        }
    };
    let mut results = thread::scope(|scope| {
        let handles = (1..workers)
            .map_while(|_| thread::Builder::new().spawn_scoped(scope, run).ok())
            .collect::<Vec<_>>();
        let mut results = run();
        for handle in handles {
            match handle.join() {
                Ok(batch) => results.extend(batch),
                Err(payload) => panic::resume_unwind(payload),
            }
        }
        results
    });
    results.sort_unstable_by_key(|entry| entry.0);
    results.into_iter().map(|(_, value)| value).collect()
}

fn chain_without_strikes(
    input: &OptionChain,
    chain: &PreparedChain<'_>,
    drops: &[(usize, f64)],
) -> OptionChain {
    let mut reduced = input.clone();
    for &(expiry_index, strike) in drops {
        let input_index = chain.expiries[expiry_index].input_index;
        reduced.expiries[input_index]
            .quotes
            .retain(|quote| quote.strike != strike);
    }
    reduced
}

fn max_abs_diff(first: &[f64], second: &[f64]) -> f64 {
    first
        .iter()
        .zip(second)
        .map(|(&left, &right)| saturating_non_neg((left - right).abs()))
        .fold(0.0_f64, f64::max)
}

fn measure_sensitivity(base: &Surface, alt: &Surface, min_tick: f64) -> CounterfactualSensitivity {
    let base_carry = base.carry();
    let alt_carry = alt.carry();
    let forward_ticks =
        saturating_non_neg(max_abs_diff(base_carry.forwards(), alt_carry.forwards()) / min_tick);
    let spot_ticks = saturating_non_neg(
        (base_carry.spot().unwrap_or(0.0) - alt_carry.spot().unwrap_or(0.0)).abs() / min_tick,
    );
    let discount_bp = saturating_non_neg(
        max_abs_diff(
            base_carry.discount_factors().unwrap_or_default(),
            alt_carry.discount_factors().unwrap_or_default(),
        ) * 1e4,
    );

    let base_divs = base_carry.dividends().unwrap_or_default();
    let alt_divs = alt_carry.dividends().unwrap_or_default();
    let mut by_window: BTreeMap<u64, (f64, f64)> = BTreeMap::new();
    for div in base_divs {
        by_window.entry(div.latest.to_bits()).or_default().0 += div.present_value;
    }
    for div in alt_divs {
        by_window.entry(div.latest.to_bits()).or_default().1 += div.present_value;
    }
    let max_div_diff = by_window
        .values()
        .map(|&(base_pv, alt_pv)| saturating_non_neg((base_pv - alt_pv).abs()))
        .fold(0.0_f64, f64::max);
    let dividend_ticks = saturating_non_neg(max_div_diff / min_tick);
    let unstable_dividends = base_divs.len() != alt_divs.len()
        || base_divs
            .iter()
            .zip(alt_divs)
            .any(|(first, second)| first.latest != second.latest)
        || dividend_ticks > 1.0;

    CounterfactualSensitivity {
        forward_ticks,
        spot_ticks,
        discount_bp,
        dividend_ticks,
        unstable_dividends,
    }
}

fn merge_sensitivity(
    first: CounterfactualSensitivity,
    second: CounterfactualSensitivity,
) -> CounterfactualSensitivity {
    CounterfactualSensitivity {
        forward_ticks: first.forward_ticks.max(second.forward_ticks),
        spot_ticks: first.spot_ticks.max(second.spot_ticks),
        discount_bp: first.discount_bp.max(second.discount_bp),
        dividend_ticks: first.dividend_ticks.max(second.dividend_ticks),
        unstable_dividends: first.unstable_dividends || second.unstable_dividends,
    }
}

fn is_excessive(sensitivity: &CounterfactualSensitivity) -> bool {
    sensitivity.unstable_dividends
        || sensitivity
            .forward_ticks
            .max(sensitivity.spot_ticks)
            .max(sensitivity.discount_bp)
            >= 1.0
}

fn is_material(sensitivity: &CounterfactualSensitivity) -> bool {
    sensitivity.unstable_dividends
        || sensitivity.discount_bp >= 10.0
        || sensitivity.forward_ticks.max(sensitivity.spot_ticks) >= 5.0
}

fn sensitivity_rank(sensitivity: &CounterfactualSensitivity) -> (u8, f64) {
    let tier = if is_material(sensitivity) {
        2
    } else if is_excessive(sensitivity) {
        1
    } else {
        0
    };
    let magnitude = sensitivity
        .forward_ticks
        .max(sensitivity.spot_ticks)
        .max(sensitivity.discount_bp)
        .max(sensitivity.dividend_ticks);
    (tier, magnitude)
}

fn smooth_candidate(chain: &PreparedChain<'_>, surface: &Surface) -> bool {
    if !chain.spec.is_american() || chain.spec.is_futures() {
        return false;
    }
    let carry = surface.carry();
    let expiry_count = chain.expiries.len();
    if expiry_count < 4 || carry.dividends().is_none_or(<[_]>::is_empty) {
        return false;
    }
    let Some(spot) = carry.spot().filter(|&val| val.is_finite() && val > 0.0) else {
        return false;
    };
    let (Some(pv_steps), Some(discounts)) = (carry.dividend_pv_steps(), carry.discount_factors())
    else {
        return false;
    };
    let has_undeclared_div = pv_steps.iter().enumerate().any(|(expiry_index, &pv)| {
        pv > 0.0 && chain.expiries[expiry_index].declared_dividend.is_none()
    });
    if !has_undeclared_div {
        return false;
    }

    let forwards = carry.forwards();
    let maturities = carry.maturities();
    if supported_term(chain, carry) {
        let mut slopes: Vec<f64> = (1..expiry_count)
            .filter_map(|idx| {
                let dt = maturities[idx] - maturities[idx - 1];
                if !dt.is_finite() || dt <= 0.0 || forwards[idx] <= 0.0 || forwards[idx - 1] <= 0.0
                {
                    return None;
                }
                let slope = (forwards[idx] / forwards[idx - 1]).ln() / dt;
                slope.is_finite().then_some(slope)
            })
            .collect();
        if !slopes.is_empty() {
            let drift = median(&mut slopes);
            let under_explained = (1..expiry_count).any(|expiry_index| {
                if pv_steps[expiry_index] <= 0.0
                    || chain.expiries[expiry_index].declared_dividend.is_some()
                {
                    return false;
                }
                let dt = maturities[expiry_index] - maturities[expiry_index - 1];
                if !dt.is_finite() || dt <= 0.0 {
                    return false;
                }
                let drop = discounts[expiry_index]
                    * (forwards[expiry_index - 1] * (drift * dt).exp() - forwards[expiry_index]);
                drop.is_finite() && 1.5 * pv_steps[expiry_index] < drop
            });
            if under_explained {
                return true;
            }
        }
    }

    let (Some(&last_maturity), Some(&last_forward)) = (maturities.last(), forwards.last()) else {
        return false;
    };
    if !last_maturity.is_finite()
        || last_maturity <= 0.0
        || !last_forward.is_finite()
        || last_forward <= 0.0
    {
        return false;
    }
    let slope = (last_forward / spot).ln() / last_maturity;
    let tolerance = 2.0 * chain.min_tick();
    slope.is_finite()
        && tolerance.is_finite()
        && (0..expiry_count).all(|expiry_index| {
            if live_pair_count(chain, expiry_index) < 3 {
                return false;
            }
            let predicted = spot * (slope * maturities[expiry_index]).exp();
            predicted.is_finite() && (forwards[expiry_index] - predicted).abs() <= tolerance
        })
}

fn evidence(
    chain: &PreparedChain<'_>,
    surface_first: &Surface,
    surface_second: &Surface,
) -> Option<(f64, (usize, f64), usize)> {
    let mut gains: BTreeMap<(usize, u64), f64> = BTreeMap::new();
    for (expiry_index, expiry) in chain.expiries.iter().enumerate() {
        let pricer_first = surface_first.expiry(expiry_index)?.pricer();
        let pricer_second = surface_second.expiry(expiry_index)?.pricer();
        for row in &chain.rows[expiry.rows.clone()] {
            let Some(spread) = row.raw_spread() else {
                continue;
            };
            let unit = row.tick.max(0.5 * spread.width());
            if !unit.is_finite() || unit <= 0.0 {
                continue;
            }
            let Ok(price_first) = pricer_first.price(row.kind, row.strike) else {
                continue;
            };
            let Ok(price_second) = pricer_second.price(row.kind, row.strike) else {
                continue;
            };
            let loss = |price: f64| {
                let outside = (spread.bid.value() - price)
                    .max(price - spread.ask.value())
                    .max(0.0)
                    / unit;
                let center = (spread.midpoint().value() - price) / unit;
                2.0 * 1.0_f64.hypot(outside).ln() + 0.02 * 1.0_f64.hypot(center).ln()
            };
            let gain = loss(price_first) - loss(price_second);
            if gain.is_finite() {
                *gains
                    .entry((expiry_index, row.strike.to_bits()))
                    .or_insert(0.0) += gain;
            }
        }
    }
    let (&(supporter_expiry, supporter_bits), &peak) =
        gains
            .iter()
            .max_by(|(first_key, first_val), (second_key, second_val)| {
                first_val
                    .total_cmp(second_val)
                    .then_with(|| second_key.cmp(first_key))
            })?;
    let support_count = gains.values().filter(|&&gain| gain > 0.01).count();
    let leave_one_out_gain = gains.values().sum::<f64>() - peak.max(0.0);
    if !leave_one_out_gain.is_finite() {
        return None;
    }
    Some((
        leave_one_out_gain,
        (supporter_expiry, f64::from_bits(supporter_bits)),
        support_count,
    ))
}

fn assess_carry_identification(
    chain: &PreparedChain<'_>,
    carry: &CarryCurve,
) -> (Vec<usize>, Vec<usize>) {
    let upfront_linear = carry.discount_factors().is_some();
    let mut weak_forwards = Vec::new();
    let mut weak_discounts = Vec::new();

    for (expiry_index, &source) in carry.sources().iter().enumerate() {
        let forward = carry.forwards()[expiry_index];
        let mut info = 0.0_f64;
        let mut leverage = 0.0_f64;

        if forward.is_finite() && forward > 0.0 {
            for pair in &chain.pairs[expiry_index] {
                let (Some(call_spread), Some(put_spread)) = (
                    chain.rows[pair.call].raw_spread(),
                    chain.rows[pair.put].raw_spread(),
                ) else {
                    continue;
                };
                let noise = (call_spread.width() + put_spread.width()).max(chain.pair_tick(*pair));
                if !noise.is_finite() || noise <= 0.0 {
                    continue;
                }
                let forward_signal = if chain.spec.is_inverse() {
                    0.01 * (pair.strike / forward)
                } else {
                    0.01 * forward
                };
                if !forward_signal.is_finite() || forward_signal <= 0.0 {
                    continue;
                }
                let weight = (forward_signal / noise).min(1.0).powi(2);
                if !weight.is_finite() {
                    continue;
                }
                info += weight;
                if upfront_linear {
                    let discount_signal = (0.01 * (pair.strike - forward)).abs();
                    if discount_signal.is_finite() {
                        let strike_leverage = (discount_signal / noise).min(1.0).powi(2);
                        if strike_leverage.is_finite() {
                            leverage += weight * strike_leverage;
                        }
                    }
                }
            }
        }

        let active_public_forward = match source {
            CarrySource::PublicForward => true,
            CarrySource::JointFit {
                public_forward_weight,
                ..
            } => public_forward_weight.is_some_and(|weight| weight > 0.0),
            _ => false,
        };
        // Screened pairs can still contribute to raw information even when carry rejected them.
        if source == CarrySource::SpotReference || (info < 2.0 && !active_public_forward) {
            weak_forwards.push(expiry_index);
        }
        if upfront_linear && leverage < 2.0 {
            weak_discounts.push(expiry_index);
        }
    }

    (weak_forwards, weak_discounts)
}

fn assess_rate_disagreement(
    chain: &PreparedChain<'_>,
    carry: &CarryCurve,
    cfg: &FitConfig,
    weak_discounts: &[usize],
) -> (Vec<usize>, Option<f64>, bool) {
    let (Some(curve), Some(discounts)) = (chain.rate_curve.as_ref(), carry.discount_factors())
    else {
        return (Vec::new(), None, false);
    };

    let mut rate_disagreement = Vec::new();
    let mut max_gap_bp = 0.0_f64;
    let mut severe = false;

    for (expiry_index, expiry) in chain.expiries.iter().enumerate() {
        let fitted_rate = -discounts[expiry_index].ln() / expiry.maturity;
        let ref_rate = curve.zero_rate(expiry.maturity);
        let gap = (fitted_rate - ref_rate).abs();
        if gap.is_nan() {
            continue;
        }
        max_gap_bp = max_gap_bp.max(saturating_non_neg(gap * 1e4));
        if gap > RATE_DEADBAND {
            rate_disagreement.push(expiry_index);
            let (min_rate, max_rate) = cfg
                .carry
                .rate_bounds(chain.spec, expiry.public_forward.is_some());
            let out_of_bounds = ref_rate < min_rate || ref_rate > max_rate;
            let material_discount_gap = gap * expiry.maturity >= SEVERE_DISCOUNT_GAP;
            if gap >= SEVERE_RATE_GAP
                && (!weak_discounts.contains(&expiry_index)
                    || out_of_bounds
                    || material_discount_gap)
            {
                severe = true;
            }
        }
    }

    (
        rate_disagreement,
        Some(saturating_non_neg(max_gap_bp)),
        severe,
    )
}

fn assess_dividend_disagreement(
    chain: &PreparedChain<'_>,
    surface: &Surface,
) -> (Vec<usize>, Option<f64>, bool) {
    let has_declared_amount = chain.expiries.iter().any(|expiry| {
        expiry
            .declared_dividend
            .and_then(|div| div.amount)
            .is_some()
    });
    if !has_declared_amount {
        return (Vec::new(), None, false);
    }
    let carry = surface.carry();
    let (Some(pv_steps), Some(discounts), Some(spot)) = (
        carry.dividend_pv_steps(),
        carry.discount_factors(),
        carry.spot(),
    ) else {
        return (Vec::new(), None, false);
    };

    let chain_tick = chain.min_tick();
    let mut dividend_disagreement = Vec::new();
    let mut max_gap_ticks = 0.0_f64;
    let mut severe = false;

    for (expiry_index, expiry) in chain.expiries.iter().enumerate() {
        let Some(declared) = expiry.declared_dividend else {
            continue;
        };
        let Some(cash_amount) = declared.amount else {
            continue;
        };
        let left_discount = expiry_index
            .checked_sub(1)
            .map_or(1.0, |prev| discounts[prev]);
        let ex_discount =
            log_discount_between(left_discount, discounts[expiry_index], declared.weight).exp();
        let target_pv = cash_amount * ex_discount;
        if !target_pv.is_finite() {
            continue;
        }
        let gap_pv = (pv_steps[expiry_index] - target_pv).abs();
        if gap_pv.is_nan() {
            continue;
        }
        max_gap_ticks = max_gap_ticks.max(saturating_non_neg(gap_pv / chain_tick));

        // Use the same evidence for tick and spread. Keep both legs of live pairs and
        // exclude unpaired deep ITM quotes that receive zero reliability in the fit.
        let rows = &chain.rows[expiry.rows.clone()];
        let forward = carry.forwards()[expiry_index];
        let selection = surface.resolved_quote_selection()[expiry_index];
        let eligible = rows.iter().filter(|row| {
            let x = row.strike / forward;
            let unpaired_deep_itm = !chain.spec.is_futures_style_margin()
                && row.opposite.is_none()
                && row.kind.is_itm_beyond(x, 0.03);
            !unpaired_deep_itm && (selection.includes(row.kind, x) || chain.has_parity_pair(row))
        });
        let local_tick = eligible
            .clone()
            .map(|row| row.tick)
            .reduce(f64::min)
            .or_else(|| rows.iter().map(|row| row.tick).reduce(f64::min))
            .unwrap_or(chain_tick);
        let local_spread = local_atm_spread(eligible, forward, local_tick);
        let deadband = (2.0 * local_tick)
            .max(0.0005 * spot)
            .max(0.05 * target_pv)
            .max(0.5 * local_spread);
        if deadband.is_finite() && gap_pv > deadband {
            dividend_disagreement.push(expiry_index);
            let severe_threshold = 3.0 * deadband;
            if severe_threshold.is_finite() && gap_pv > severe_threshold {
                severe = true;
            }
        }
    }

    (
        dividend_disagreement,
        Some(saturating_non_neg(max_gap_ticks)),
        severe,
    )
}

fn local_atm_spread<'a>(
    rows: impl Iterator<Item = &'a Row> + Clone,
    forward: f64,
    fallback_tick: f64,
) -> f64 {
    let mut near_atm: Vec<f64> = rows
        .clone()
        .filter_map(|row| {
            let spread = row.raw_spread()?;
            let width = spread.width();
            (width.is_finite() && (row.strike - forward).abs() <= 0.15 * forward).then_some(width)
        })
        .collect();
    if !near_atm.is_empty() {
        return saturating_non_neg(median(&mut near_atm));
    }
    let mut all_spreads: Vec<f64> = rows
        .filter_map(|row| row.raw_spread().map(RawSpread::width))
        .filter(|width| width.is_finite())
        .collect();
    if !all_spreads.is_empty() {
        return saturating_non_neg(median(&mut all_spreads));
    }
    saturating_non_neg(fallback_tick)
}

fn find_actionable_suspects(
    chain: &PreparedChain<'_>,
    carry: &CarryCurve,
    cfg: &FitConfig,
) -> Vec<Suspect> {
    let mut suspects = Vec::new();
    for expiry_index in 0..chain.expiries.len() {
        let live = live_pairs(chain, expiry_index);
        let forward = carry.forwards()[expiry_index];
        if let Some(candidate) = rank_expiry(chain, expiry_index, cfg, &live, forward) {
            suspects.push(candidate);
        }
    }
    suspects.sort_by(|first, second| {
        second
            .strength
            .total_cmp(&first.strength)
            .then_with(|| first.expiry_index.cmp(&second.expiry_index))
            .then_with(|| first.strike.total_cmp(&second.strike))
    });
    if suspects.is_empty() {
        if let Some(thin) = find_thin_suspect(chain, carry) {
            suspects.push(thin);
        }
    }
    suspects
}

fn excess_bid_over_ask(bid: Option<RawPrice>, ask: Option<RawPrice>, slack: f64) -> f64 {
    match (bid, ask) {
        (Some(bid_price), Some(ask_price)) => {
            saturating_non_neg(bid_price.value() - ask_price.value() - slack)
        }
        _ => 0.0,
    }
}

// Rows are strike-ordered. Inverse puts have only the monotonicity bound.
fn vertical_violation(left: &Row, right: &Row, is_inverse: bool, max_discount: f64) -> f64 {
    let (rich, cheap) = match left.kind {
        OptionKind::Call => (left, right),
        OptionKind::Put => (right, left),
    };
    let monotonicity = excess_bid_over_ask(cheap.bid, rich.ask, 0.0);
    let distance = right.strike - left.strike;
    let slope = match (is_inverse, left.kind) {
        (false, _) => excess_bid_over_ask(rich.bid, cheap.ask, max_discount * distance),
        (true, OptionKind::Call) => {
            excess_bid_over_ask(rich.bid, cheap.ask, distance / left.strike)
        }
        (true, OptionKind::Put) => 0.0,
    };
    saturating_non_neg(monotonicity.max(slope) / (left.tick + right.tick))
}

fn bracket_parity_violation(live: &[LivePair], position: usize, offset: usize) -> f64 {
    let left = &live[position - offset];
    let center = &live[position];
    let right = &live[position + offset];
    if right.strike <= left.strike {
        return 0.0;
    }
    let weight = (center.strike - left.strike) / (right.strike - left.strike);
    if !weight.is_finite() {
        return 0.0;
    }
    let interp_low = left.parity_low * (1.0 - weight) + right.parity_low * weight;
    let interp_high = left.parity_high * (1.0 - weight) + right.parity_high * weight;
    // The parity band is itself a call-minus-put spread at each strike.
    let unit = center.tick + (left.tick * (1.0 - weight) + right.tick * weight);
    let above = center.parity_low - interp_high;
    if above.is_finite() && above > 0.0 {
        return saturating_non_neg(above / unit);
    }
    let below = interp_low - center.parity_high;
    if below.is_finite() && below > 0.0 {
        return -saturating_non_neg(below / unit);
    }
    0.0
}

const NEIGHBOR_RADIUS: usize = 6;

// Executable bid/ask gaps already exclude the quoted spreads. Propagate a tick
// of rounding on each side of the trade, including the weights of a synthetic
// ask. Every participant receives the same violation, even at a tiny weight.
#[derive(Clone, Copy, Default)]
struct StructuralConflict {
    violation: f64,
    peers: usize,
}

fn structural_conflicts(
    chain: &PreparedChain<'_>,
    rows: &[usize],
    max_discount: f64,
) -> Vec<StructuralConflict> {
    let mut conflicts = vec![StructuralConflict::default(); rows.len()];
    for (pos, &index) in rows.iter().enumerate() {
        let row = &chain.rows[index];
        let start = pos.saturating_sub(NEIGHBOR_RADIUS);
        let end = (pos + 1 + NEIGHBOR_RADIUS).min(rows.len());
        for (right, &right_index) in rows.iter().enumerate().take(end).skip(pos + 1) {
            let neighbor = &chain.rows[right_index];
            let violation =
                vertical_violation(row, neighbor, chain.spec.is_inverse(), max_discount);
            if violation > 1.0 {
                for participant in [pos, right] {
                    let conflict = &mut conflicts[participant];
                    conflict.violation = conflict.violation.max(violation);
                    conflict.peers += 1;
                }
            }
        }

        let Some(bid) = row.bid else { continue };
        for (left, &left_index) in rows.iter().enumerate().take(pos).skip(start) {
            let lower = &chain.rows[left_index];
            let Some(left_ask) = lower.ask else { continue };
            for (right, &right_index) in rows.iter().enumerate().take(end).skip(pos + 1) {
                let upper = &chain.rows[right_index];
                let Some(right_ask) = upper.ask else { continue };
                let weight = (row.strike - lower.strike) / (upper.strike - lower.strike);
                let chord = left_ask.value() * (1.0 - weight) + right_ask.value() * weight;
                let gap = bid.value() - chord;
                if gap > 0.0 {
                    let unit = row.tick + (lower.tick * (1.0 - weight) + upper.tick * weight);
                    let violation = saturating_non_neg(gap / unit);
                    for participant in [left, pos, right] {
                        let conflict = &mut conflicts[participant];
                        conflict.violation = conflict.violation.max(violation);
                    }
                }
            }
        }
    }
    conflicts
}

fn rank_expiry(
    chain: &PreparedChain<'_>,
    expiry_index: usize,
    cfg: &FitConfig,
    live: &[LivePair],
    forward: f64,
) -> Option<Suspect> {
    let expiry = &chain.expiries[expiry_index];
    let is_inverse = chain.spec.is_inverse();
    let max_discount = cfg
        .carry
        .discount_bounds(chain.spec, expiry.maturity, expiry.public_forward.is_some())
        .1
        .max(1.0);
    let parity_scores = (!is_inverse).then(|| contrast_scores(chain, expiry_index));
    // Broken verticals and one-sidedness distinguish tied scores without a live pair.
    let rank = |(s, one_sided): (Suspect, bool)| (s.strength, s.peers, one_sided);
    let mut winner = None;

    for side in [OptionKind::Call, OptionKind::Put] {
        let mut best = None;
        let mut rows: Vec<usize> = expiry
            .rows
            .clone()
            .filter(|&row_index| chain.rows[row_index].kind == side)
            .collect();
        rows.sort_unstable_by(|&first, &second| {
            chain.rows[first]
                .strike
                .total_cmp(&chain.rows[second].strike)
        });

        let conflicts = structural_conflicts(chain, &rows, max_discount);
        for (row_index, conflict) in rows.into_iter().zip(conflicts) {
            let StructuralConflict { violation, peers } = conflict;
            if violation <= 1.0 {
                continue;
            }
            let strike = chain.rows[row_index].strike;
            let mut parity = parity_scores.as_ref().map_or(0.0, |scores| {
                saturating_non_neg(scores[row_index - expiry.rows.start])
            });
            if let Ok(live_pos) = live.binary_search_by(|pair| pair.strike.total_cmp(&strike)) {
                if live_pos > 0 && live_pos + 1 < live.len() {
                    let outside = bracket_parity_violation(live, live_pos, 1).abs();
                    parity = parity.max(outside);
                }
            }

            // At fixed v > 0 the score increases with parity but stays below 2v.
            let strength = saturating_non_neg(violation * (1.0 + parity / (violation + parity)));
            let candidate = Suspect {
                expiry_index,
                strike,
                strength,
                peers,
                parity,
            };
            let entry = (candidate, chain.rows[row_index].raw_spread().is_none());
            if best.is_none_or(|current| rank(entry) > rank(current)) {
                best = Some(entry);
            }
        }
        // Check only the side's winner. A rejected wing can implicate interior strikes
        // on its own side, but must not mask a conflict on the other side.
        let Some(entry @ (candidate, _)) = best else {
            continue;
        };
        if candidate.strength >= 2.0
            && is_actionable(chain, candidate, forward)
            && winner.is_none_or(|current| rank(entry) > rank(current))
        {
            winner = Some(entry);
        }
    }

    winner.map(|(suspect, _)| suspect)
}

fn find_thin_suspect(chain: &PreparedChain<'_>, carry: &CarryCurve) -> Option<Suspect> {
    if chain.spec.is_inverse() {
        return None;
    }
    for expiry_index in 0..chain.expiries.len() {
        let mut live: Vec<(StrikePair, RawSpread, RawSpread)> = chain.pairs[expiry_index]
            .iter()
            .filter_map(|&pair| {
                let call = chain.rows[pair.call].raw_spread()?;
                let put = chain.rows[pair.put].raw_spread()?;
                Some((pair, call, put))
            })
            .collect();
        if !(1..=2).contains(&live.len()) {
            continue;
        }
        live.sort_unstable_by(|first, second| {
            let diff_first = (first.1.midpoint().value() - first.2.midpoint().value()).abs();
            let diff_second = (second.1.midpoint().value() - second.2.midpoint().value()).abs();
            diff_first
                .total_cmp(&diff_second)
                .then_with(|| first.0.strike.total_cmp(&second.0.strike))
        });
        let (pair, call, put) = live[0];
        let (cheaper, other) = if call.midpoint().value() <= put.midpoint().value() {
            (call, put)
        } else {
            (put, call)
        };
        if cheaper.width() + chain.pair_tick(pair) * 1e-6 >= cheaper.midpoint().value()
            && other.bid.value() > cheaper.ask.value()
        {
            let candidate = Suspect {
                expiry_index,
                strike: pair.strike,
                strength: 0.0,
                peers: 0,
                parity: 0.0,
            };
            if is_actionable(chain, candidate, carry.forwards()[expiry_index]) {
                return Some(candidate);
            }
        }
    }
    None
}

fn is_actionable(chain: &PreparedChain<'_>, suspect: Suspect, forward: f64) -> bool {
    let group = chain.calendar.group_of(suspect.expiry_index).expiries();
    if suspect.strength == 0.0 {
        return group
            .iter()
            .filter(|&&index| index != suspect.expiry_index && live_pair_count(chain, index) >= 3)
            .count()
            >= 2;
    }

    let live = live_pairs(chain, suspect.expiry_index);
    let Ok(position) = live.binary_search_by(|pair| pair.strike.total_cmp(&suspect.strike)) else {
        return false;
    };
    let left_count = position;
    let right_count = live.len() - 1 - position;
    if left_count < 2 || right_count < 2 {
        return false;
    }

    let scale = live
        .iter()
        .enumerate()
        .filter(|&(index, _)| index != position)
        .map(|(_, pair)| pair.straddle_mid())
        .filter(|mid| mid.is_finite() && *mid > 0.0)
        .reduce(f64::min);
    let Some(scale) = scale else {
        return false;
    };
    let max_dist = if chain.spec.is_inverse() {
        scale * forward
    } else {
        scale
    };
    if !forward.is_finite() || !max_dist.is_finite() || (suspect.strike - forward).abs() > max_dist
    {
        return false;
    }

    if suspect.peers < 2 && suspect.parity < 1.0 && suspect.strength < 3.0 {
        return false;
    }

    if group.len() == 1 {
        let first_violation = bracket_parity_violation(&live, position, 1);
        let second_violation = bracket_parity_violation(&live, position, 2);
        if !((first_violation > 0.0 && second_violation > 0.0)
            || (first_violation < 0.0 && second_violation < 0.0))
        {
            return false;
        }
    }

    true
}
