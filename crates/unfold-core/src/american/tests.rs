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

//! Synthetic chains generated from the same tree used to estimate exercise premiums.

use super::AmericanConfig;
use super::american_eep_single;
use crate::ContractSpec;
use crate::ExerciseStyle::American;
use crate::ExpiryQuotes;
use crate::OptionChain;
use crate::OptionKind;
use crate::Quote;
use crate::unfold;

#[test]
fn american_work_limits_are_inclusive() -> crate::Result<()> {
    let mut cfg = AmericanConfig {
        max_iterations: 64,
        min_tree_steps: 4096,
        ..Default::default()
    };
    cfg.validate()?;
    for passes in [0, 65, 1_000_000_000, usize::MAX] {
        cfg.max_iterations = passes;
        assert!(cfg.validate().is_err());
    }
    cfg.max_iterations = 1;
    cfg.min_tree_steps = 2;
    cfg.validate()?;
    for steps in [1, 4097, 1_000_000_000, usize::MAX] {
        cfg.min_tree_steps = steps;
        assert!(cfg.validate().is_err());
    }
    Ok(())
}

#[test]
fn test_american_deep_itm_put_no_calendar_ratchet() -> crate::Result<()> {
    let s0 = 100.0_f64;
    let r = 0.05_f64;
    let q = 0.008_f64;
    let tick = 0.01_f64;

    // Two long-dated expiries with downward equity skew and overlapping deep-ITM puts (K > 1.1*F).
    // Freezing EEP on deep-ITM puts in constraint (3b) would create a one-way upward ratchet
    // pushing far-expiry OTM calls far above their market asks.
    let expiries = [
        ("2027-09-30", 0.80_f64, 0.16_f64),
        ("2029-01-19", 2.10_f64, 0.18_f64),
    ];
    let mut groups = Vec::new();
    for (exp, t, atm_vol) in expiries {
        let mut quotes = Vec::new();
        let f = s0 * ((r - q) * t).exp();
        for ki in (75..=145).step_by(5) {
            let k = ki as f64;
            let lk = (k / f).ln();
            let sigma = (atm_vol - 0.18 * lk + 0.06 * lk * lk).clamp(0.11, 0.45);
            for is_call in [true, false] {
                let (v_am, _, _) = american_eep_single(
                    s0,
                    k,
                    t,
                    r,
                    q,
                    sigma,
                    is_call,
                    120,
                    &[],
                    Some(f),
                    None,
                    None,
                );
                let hs = if (is_call && k >= f) || (!is_call && k < f) {
                    (0.015 * v_am).clamp(0.05, 0.40)
                } else {
                    0.50
                };
                let bid = (v_am - hs).max(tick);
                let ask = v_am + hs;
                quotes.push(if is_call {
                    Quote::call(k, bid, ask)
                } else {
                    Quote::put(k, bid, ask)
                });
            }
        }
        let mut expiry = ExpiryQuotes::new(t, quotes);
        expiry.label = Some(exp.into());
        groups.push(expiry);
    }
    let mut chain = OptionChain::new(ContractSpec::linear_spot(American), tick, groups);
    chain.spot_ref = Some(s0);

    let out = unfold(&chain)?;
    let audit = out.audit.as_ref().expect("audit report");
    assert!(audit.passed, "audit failed: {audit:?}");
    let calendar = audit.american_calendar.as_ref().expect("American calendar");
    assert_eq!((calendar.checked_pairs, calendar.total_pairs), (1, 1));
    assert_eq!(calendar.comparisons, 30); // 15 strikes, both calls and puts.
    assert_eq!(calendar.passed, Some(true));

    // Far-expiry OTM calls at K=120..140 must not be ratcheted above their market asks.
    let surf = &out.surface;
    let j = 1usize;
    let far_calls: Vec<&Quote> = chain.expiries[j]
        .quotes
        .iter()
        .filter(|row| row.kind == OptionKind::Call && row.strike >= 120.0 && row.strike <= 140.0)
        .collect();
    let contracts: Vec<_> = far_calls.iter().map(|row| (row.kind, row.strike)).collect();
    let model_px = surf
        .expiry(j)
        .expect("second fitted expiry")
        .prices(&contracts)?;
    for (row, px) in far_calls.iter().zip(model_px) {
        let ask = row
            .ask
            .expect("synthetic quotes have both a bid and an ask");
        let overshoot = (px - ask).max(0.0);
        assert!(
            overshoot <= 0.05,
            "K={} call ratcheted above ask: model={px:.3} > ask={ask:.3} (overshoot={overshoot:.3})",
            row.strike
        );
    }
    Ok(())
}

#[test]
fn test_american_long_itm_put_immune_to_short_wing_skew() -> crate::Result<()> {
    let s0 = 350.0_f64;
    let r = 0.05_f64;
    let q = 0.003_f64;
    let tick = 0.01_f64;

    // Short-dated expiries carry steep right-wing call skew (like a bullion/commodity ETF),
    // while the 2Y expiry has a nearly flat ~25% smile. A fixed-strike variance clock would
    // feed the short-dated far-wing IV (~60%) into the front of the 2Y tree, inflating deep-ITM
    // American puts above their market ask. An ATM variance clock limits that distortion.
    let expiries = [
        ("2026-12-24", 0.04_f64, 0.26_f64, 1.30_f64),
        ("2027-01-22", 0.12_f64, 0.26_f64, 0.70_f64),
        ("2027-06-18", 0.52_f64, 0.25_f64, 0.20_f64),
        ("2029-01-19", 2.10_f64, 0.25_f64, 0.03_f64),
    ];
    let mut groups = Vec::new();
    for (exp, t, atm_vol, right_skew) in expiries {
        let mut quotes = Vec::new();
        let f = s0 * ((r - q) * t).exp();
        for ki in (280..=490).step_by(10) {
            let k = ki as f64;
            let lk = (k / f).ln();
            let sigma = (atm_vol + right_skew * lk.max(0.0) + 0.12 * lk * lk).clamp(0.18, 0.75);
            for is_call in [true, false] {
                let (v_am, _, _) = american_eep_single(
                    s0,
                    k,
                    t,
                    r,
                    q,
                    sigma,
                    is_call,
                    150,
                    &[],
                    Some(f),
                    None,
                    None,
                );
                let hs = if (is_call && k >= f) || (!is_call && k < f) {
                    (0.015 * v_am).clamp(0.05, 0.50)
                } else {
                    1.00
                };
                let bid = (v_am - hs).max(tick);
                let ask = v_am + hs;
                quotes.push(if is_call {
                    Quote::call(k, bid, ask)
                } else {
                    Quote::put(k, bid, ask)
                });
            }
        }
        let mut expiry = ExpiryQuotes::new(t, quotes);
        expiry.label = Some(exp.into());
        groups.push(expiry);
    }
    let mut chain = OptionChain::new(ContractSpec::linear_spot(American), tick, groups);
    chain.spot_ref = Some(s0);

    let out = unfold(&chain)?;
    let audit = out.audit.as_ref().expect("audit report");
    assert!(audit.passed, "audit failed: {audit:?}");

    let surf = &out.surface;
    let j = expiries.len() - 1;
    let deep_puts: Vec<&Quote> = chain.expiries[j]
        .quotes
        .iter()
        .filter(|row| row.kind == OptionKind::Put && row.strike >= 440.0)
        .collect();
    let contracts: Vec<_> = deep_puts.iter().map(|row| (row.kind, row.strike)).collect();
    let model_px = surf
        .expiry(j)
        .expect("last fitted expiry")
        .pricer()
        .with_min_tree_steps(150)?
        .prices(&contracts)?;
    for (row, px) in deep_puts.iter().zip(model_px) {
        let ask = row
            .ask
            .expect("synthetic quotes have both a bid and an ask");
        let overshoot = (px - ask).max(0.0);
        assert!(
            overshoot <= 0.15,
            "K={} deep-ITM put inflated above ask: model={px:.3} > ask={ask:.3} (overshoot={overshoot:.3})",
            row.strike
        );
    }
    Ok(())
}
