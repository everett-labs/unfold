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

use serde::Deserialize;
use serde::Serialize;

use crate::carry::CarryCurve;
use crate::carry::log_discount_between;
use crate::chain::PreparedChain;
use crate::chain::RATE_DEADBAND;
use crate::engine::FitConfig;
use crate::prices::RawSpread;
use crate::spline_qp::Surface;
use crate::statistics::median;

/// Annualized rate gap (200 bp) above which external rate-curve disagreement
/// escalates from informational to investigate.
const SEVERE_RATE_GAP: f64 = 0.02;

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
    /// One or more expiries without a published forward had sparse or wide parity pairs.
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
    /// Non-negative conflict score in spread/tick units (`0.0` for sparse concentration).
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

fn saturating_non_neg(value: f64) -> f64 {
    if value.is_nan() || value <= 0.0 {
        0.0
    } else {
        value.min(f64::MAX)
    }
}

/// Compute read-only static confidence diagnostics from the prepared chain and fitted surface.
pub(crate) fn assess_static(
    chain: &PreparedChain<'_>,
    surface: &Surface,
    cfg: &FitConfig,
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
        assess_dividend_disagreement(chain, carry);
    if !dividend_disagreement.is_empty() {
        reasons.push(ConfidenceReason::DividendDisagreement);
    }
    if severe_dividend {
        level = level.max(ConfidenceLevel::Investigate);
    }

    CalibrationConfidence {
        level,
        reasons,
        weak_forwards,
        weak_discounts,
        rate_disagreement,
        max_rate_gap_bp,
        dividend_disagreement,
        max_dividend_gap_ticks,
        suspect_strike: None,
        sensitivity: None,
    }
}

fn assess_carry_identification(
    chain: &PreparedChain<'_>,
    carry: &CarryCurve,
) -> (Vec<usize>, Vec<usize>) {
    let upfront_linear = carry.discount_factors().is_some();
    let mut weak_forwards = Vec::new();
    let mut weak_discounts = Vec::new();

    for (expiry_index, expiry) in chain.expiries.iter().enumerate() {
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

        if info < 2.0 && expiry.public_forward.is_none() {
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
            if gap >= SEVERE_RATE_GAP && (!weak_discounts.contains(&expiry_index) || out_of_bounds)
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
    carry: &CarryCurve,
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

        let local_tick = chain.rows[expiry.rows.clone()]
            .iter()
            .map(|row| row.tick)
            .reduce(f64::min)
            .unwrap_or(chain_tick);
        let local_spread = local_atm_spread(
            chain,
            expiry_index,
            carry.forwards()[expiry_index],
            local_tick,
        );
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

fn local_atm_spread(
    chain: &PreparedChain<'_>,
    expiry_index: usize,
    forward: f64,
    fallback_tick: f64,
) -> f64 {
    let rows = &chain.rows[chain.expiries[expiry_index].rows.clone()];
    let mut near_atm: Vec<f64> = rows
        .iter()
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
        .iter()
        .filter_map(|row| row.raw_spread().map(RawSpread::width))
        .filter(|width| width.is_finite())
        .collect();
    if !all_spreads.is_empty() {
        return saturating_non_neg(median(&mut all_spreads));
    }
    saturating_non_neg(fallback_tick)
}
