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

//! Synthetic stability and robustness tests for `unfold-core`.
//!
//! Each clean baseline must fit at least 95% of scored quotes within one tick.
//! Perturbed fits must pass the audit and meet these limits:
//!   1. Conflict ramp (0 to 2 ticks): IV jumps below 0.35 vp per step and below 0.10 vp from 0.45
//!      to 0.55 ticks.
//!   2. Poison quotes (3 low-vol, 2 American, 1 inverse): fitted prices stay below every inflated
//!      bid and the remaining quotes retain 95% one-tick coverage. Active-zone IV shifts by at most
//!      0.35 vp median and 1.25 vp maximum.
//!   3. Bid/ask jitter (±0.25 tick): at least 90% one-tick coverage per seed, with mean median IV
//!      shift at most 0.20 vp and maximum shift at most 1.00 vp.

use std::fs;
use std::path::Path;
use std::path::PathBuf;

use serde::Deserialize;
use tests_integration::reference_call;
use unfold_core::ContractSpec;
use unfold_core::ExerciseStyle;
use unfold_core::ExpiryQuotes;
use unfold_core::OptionChain;
use unfold_core::OptionKind;
use unfold_core::Quote;
use unfold_core::evaluate_quote_fit;
use unfold_core::unfold;

#[derive(Deserialize)]
struct FixtureInputOnly {
    input: OptionChain,
}

fn load_fixture(name: &str) -> OptionChain {
    let p: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("fixtures")
        .join(format!("{}.json", name.to_ascii_lowercase()));
    let raw = fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {p:?}: {e}"));
    let fx: FixtureInputOnly = serde_json::from_str(&raw).expect("parse fixture");
    fx.input
}

fn active_iv_grid(surf: &unfold_core::Surface, j: usize) -> Vec<f64> {
    let expiry = surf.expiry(j).expect("fitted expiry in the active band");
    let s_atm = expiry
        .atm_total_variance()
        .expect("active-band ATM IV must invert")
        .max(1e-8)
        .sqrt();
    let fj = expiry.forward();
    (0..31)
        .map(|i| {
            let k = -1.5 * s_atm + (3.0 * s_atm) * (i as f64 / 30.0);
            expiry
                .iv(fj * k.exp())
                .expect("valid active-band strike")
                .expect("active-band IV must invert")
                * 100.0
        })
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

#[test]
fn test_conflict_ramp_smoothness() {
    let s0 = 100.0_f64;
    let r = 0.03_f64;
    let q = 0.01_f64;
    let t = 30.0 / 365.0;
    let tick = 0.05_f64;
    let d = (-r * t).exp();
    let f = s0 * ((r - q) * t).exp();

    let ks: Vec<f64> = (0..21).map(|i| 80.0 + 2.0 * i as f64).collect();
    let c_true: Vec<f64> = ks
        .iter()
        .map(|&k| {
            let x = k / f;
            let lk = x.ln();
            let sig = 0.25 + 0.30 * (-lk).max(0.0) + 0.15 * lk * lk;
            d * f * reference_call(x, sig * sig * t)
        })
        .collect();
    let p_true: Vec<f64> = ks
        .iter()
        .zip(&c_true)
        .map(|(&k, &c)| c - d * (f - k))
        .collect();

    let levels = [0.0, 0.25, 0.45, 0.55, 0.75, 1.0, 1.5, 2.0];
    let mut curves: Vec<Vec<f64>> = Vec::with_capacity(levels.len());

    for &lv in &levels {
        let mut rows = Vec::with_capacity(ks.len() * 2);
        for ((&k, &c), &p) in ks.iter().zip(&c_true).zip(&p_true) {
            let hs = tick.max(0.015 * c.max(p).max(0.5));
            let half_shift = if (k - 100.0).abs() < 2.5 {
                0.5 * lv * tick
            } else {
                0.0
            };
            let cb = (c - hs + half_shift).max(0.0);
            let ca = c + hs + half_shift;
            let pb = (p - hs - half_shift).max(0.0);
            let pa = (p + hs - half_shift).max(tick);
            rows.push(if cb > 0.0 {
                Quote::call(k, cb, ca)
            } else {
                Quote::ask_only(OptionKind::Call, k, ca)
            });
            rows.push(if pb > 0.0 {
                Quote::put(k, pb, pa)
            } else {
                Quote::ask_only(OptionKind::Put, k, pa)
            });
        }
        let mut chain = OptionChain::new(
            ContractSpec::linear_spot(ExerciseStyle::European),
            tick,
            vec![ExpiryQuotes::new(t, rows)],
        );
        chain.spot_ref = Some(s0);
        let out = unfold(&chain).expect("ramp unfold");
        if lv == 0.0 {
            let pct = out.diagnostics.quote_fit.within_one_tick_pct;
            assert!(pct >= 95.0, "clean ramp: {pct:.2}% within one tick");
        }
        assert!(
            out.audit.as_ref().is_some_and(|a| a.passed),
            "audit failed at lv={lv}: {:?}",
            out.audit
        );
        curves.push(active_iv_grid(&out.surface, 0));
    }

    let step_jumps: Vec<f64> = (0..(curves.len() - 1))
        .map(|i| {
            curves[i]
                .iter()
                .zip(&curves[i + 1])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max)
        })
        .collect();
    let max_jump = step_jumps.iter().copied().fold(0.0_f64, f64::max);
    let jump_at_half = step_jumps[2]; // 0.45t -> 0.55t
    println!(
        "PASS  Conflict Ramp (0->2t): max_jump={max_jump:.4}vp, jump@0.5t={jump_at_half:.4}vp"
    );
    assert!(max_jump < 0.35, "max_jump={max_jump:.4}vp >= 0.35");
    assert!(jump_at_half < 0.10, "jump@0.5t={jump_at_half:.4}vp >= 0.10");
}

#[test]
fn test_poison_quote_resilience() {
    for (fx_name, expected_picks) in [
        ("EXT_ULTRA_LOW_VOL", 3),
        ("SYN_AMERICAN_DISCRETE_DIV", 2),
        ("SYN_CRYPTO_INVERSE_PURE", 1),
    ] {
        let base_chain = load_fixture(fx_name);
        let base_out = unfold(&base_chain).expect("base unfold");
        assert!(base_out.audit.as_ref().is_some_and(|a| a.passed));
        let pct = base_out.diagnostics.quote_fit.within_one_tick_pct;
        assert!(pct >= 95.0, "{fx_name} clean: {pct:.2}% within one tick");

        let j = 1.min(base_out.surface.n_expiries() - 1);
        let exp = base_chain
            .expiries
            .iter()
            .position(|e| e.maturity == base_out.surface.maturities()[j])
            .unwrap();
        let fj = base_out.surface.carry().forwards()[j];
        let base_iv = active_iv_grid(&base_out.surface, j);

        let quotes = &base_chain.expiries[exp].quotes;
        let mut cands: Vec<usize> = quotes
            .iter()
            .enumerate()
            .filter_map(|(idx, r)| {
                let is_otm = (r.kind == OptionKind::Call) == (r.strike >= fj);
                if r.has_bid_and_ask()
                    && r.bid.unwrap() >= 2.0 * r.tick.unwrap_or(base_chain.tick)
                    && r.strike >= 0.85 * fj
                    && r.strike <= 1.15 * fj
                    && is_otm
                {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();
        cands.sort_by(|&a, &b| quotes[a].strike.total_cmp(&quotes[b].strike));
        cands.dedup_by_key(|idx| quotes[*idx].strike);
        // One interior strike per group leaves clean neighbours on both sides.
        let mut picks = Vec::new();
        for i in 0..expected_picks {
            let group =
                &cands[i * cands.len() / expected_picks..(i + 1) * cands.len() / expected_picks];
            if group.len() >= 3 {
                picks.push(group[group.len() / 2]);
            }
        }
        assert_eq!(
            picks.len(),
            expected_picks,
            "{fx_name}: {} eligible strikes",
            cands.len()
        );

        let mut poison_chain = base_chain.clone();
        for &idx in &picks {
            let r = &mut poison_chain.expiries[exp].quotes[idx];
            let tick = r.tick.unwrap_or(poison_chain.tick);
            let mid = 0.5 * (r.bid.unwrap() + r.ask.unwrap());
            let bad_mid = mid * 1.45 + 3.0 * tick;
            r.bid = Some((bad_mid - tick).max(tick));
            r.ask = Some(bad_mid + tick);
        }
        let p_out = unfold(&poison_chain).expect("poison unfold");
        assert!(
            p_out.audit.as_ref().is_some_and(|a| a.passed),
            "{fx_name} poison audit failed: {:?}",
            p_out.audit
        );
        let fitted = p_out.surface.expiry(j).expect("poisoned expiry");
        // Remove in descending input order so each index still identifies its quote.
        picks.sort_unstable();
        for &idx in picks.iter().rev() {
            let r = poison_chain.expiries[exp].quotes.remove(idx);
            let price = fitted
                .price(r.kind, r.strike)
                .expect("price poisoned quote");
            let bid = r.bid.unwrap();
            assert!(
                price < bid,
                "{fx_name} {:?} at {}: fitted {price} reached poisoned bid {bid}",
                r.kind,
                r.strike
            );
        }
        let pct = evaluate_quote_fit(&p_out.surface, &poison_chain, 0.0)
            .expect("score unpoisoned quotes")
            .within_one_tick_pct;
        assert!(
            pct >= 95.0,
            "{fx_name} unpoisoned: {pct:.2}% within one tick"
        );
        let p_iv = active_iv_grid(&p_out.surface, j);
        let diffs: Vec<f64> = base_iv
            .iter()
            .zip(&p_iv)
            .map(|(a, b)| (a - b).abs())
            .collect();
        let med_shift = median(diffs.clone());
        let max_shift = diffs.iter().copied().fold(0.0_f64, f64::max);
        println!(
            "PASS  Poison Resilience ({fx_name}): median={med_shift:.4}vp, max={max_shift:.4}vp"
        );
        assert!(med_shift <= 0.35, "{fx_name} med_shift={med_shift:.4}vp");
        assert!(max_shift <= 1.25, "{fx_name} max_shift={max_shift:.4}vp");
    }
}

#[test]
fn test_jitter_lipschitz_stability() {
    let base_chain = load_fixture("SYN_AMERICAN_DISCRETE_DIV");
    let base_out = unfold(&base_chain).expect("base unfold");
    let pct = base_out.diagnostics.quote_fit.within_one_tick_pct;
    assert!(
        pct >= 95.0,
        "clean jitter baseline: {pct:.2}% within one tick"
    );
    let j = 1.min(base_out.surface.n_expiries() - 1);
    let base_iv = active_iv_grid(&base_out.surface, j);

    // Deterministic LCG PRNG for reproducible +-0.25 tick micro-jitter across 3 seeds
    let mut med_sum = 0.0_f64;
    let mut max_all = 0.0_f64;
    for seed in 0..3u64 {
        let mut state = 6364136223846793005u64
            .wrapping_mul(seed + 101)
            .wrapping_add(1);
        let mut next_u = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let frac = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            (frac - 0.5) * 0.5 // [-0.25, +0.25]
        };
        let mut jittered = base_chain.clone();
        for r in jittered.expiries.iter_mut().flat_map(|e| &mut e.quotes) {
            let tick = r.tick.unwrap_or(jittered.tick);
            let db = next_u() * tick;
            let da = next_u() * tick;
            r.bid = r.bid.map(|b| b + db).filter(|b| *b > 0.0);
            r.ask = r
                .ask
                .map(|a| (a + da).max(r.bid.unwrap_or(0.0) + 0.5 * tick));
        }
        let out = unfold(&jittered).expect("jitter unfold");
        assert!(out.audit.as_ref().is_some_and(|a| a.passed));
        let pct = out.diagnostics.quote_fit.within_one_tick_pct;
        assert!(pct >= 90.0, "jitter seed {seed}: {pct:.2}% within one tick");
        let iv = active_iv_grid(&out.surface, j);
        let diffs: Vec<f64> = base_iv
            .iter()
            .zip(&iv)
            .map(|(a, b)| (a - b).abs())
            .collect();
        med_sum += median(diffs.clone());
        max_all = max_all.max(diffs.iter().copied().fold(0.0_f64, f64::max));
    }
    let med_avg = med_sum / 3.0;
    println!("PASS  Micro-Jitter Stability (+-0.25t): median={med_avg:.4}vp, max={max_all:.4}vp");
    assert!(med_avg <= 0.20, "med_avg={med_avg:.4}vp");
    assert!(max_all <= 1.00, "max_all={max_all:.4}vp");
}
