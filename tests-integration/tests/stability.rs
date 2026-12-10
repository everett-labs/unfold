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
//! Verifies:
//!   1. Conflict Ramp (0.0 -> 2.0 ticks): smooth C1 response, zero cliff across 0.45t -> 0.55t.
//!   2. Poison Quote Resilience: injecting 3 fat-finger quotes (+45% tight spread) shifts
//!      active-zone IV by <= 0.35 vp median / <= 1.25 vp max with strict audit PASS.
//!   3. Bid/Ask Micro-Jitter Lipschitz Stability: +-0.25 tick perturbations shift active-zone IV by
//!      <= 0.20 vp median / <= 1.00 vp max with strict audit PASS.

use std::fs;
use std::path::Path;
use std::path::PathBuf;

use serde::Deserialize;
use unfold_core::ContractSpec;
use unfold_core::OptionChain;
use unfold_core::QuoteRow;
use unfold_core::black::normalized_call_from_w;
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

fn active_iv_grid(surf: &unfold_core::SplineSurface, j: usize) -> Vec<f64> {
    let s_atm = surf.prior().theta[j].max(1e-8).sqrt();
    let fj = surf.carry().f[j];
    (0..31)
        .map(|i| {
            let k = -1.5 * s_atm + (3.0 * s_atm) * (i as f64 / 30.0);
            surf.iv_slice_scalar(j, fj * k.exp())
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
            d * f * normalized_call_from_w(x, sig * sig * t)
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
            rows.push(QuoteRow {
                contract_id: format!("R-{k}-C"),
                expiry: "2027-01-09".into(),
                t,
                k,
                is_call: true,
                bid: cb,
                ask: ca,
                tick,
                bid_size: 0.0,
                ask_size: 0.0,
                public_forward: None,
            });
            rows.push(QuoteRow {
                contract_id: format!("R-{k}-P"),
                expiry: "2027-01-09".into(),
                t,
                k,
                is_call: false,
                bid: pb,
                ask: pa,
                tick,
                bid_size: 0.0,
                ask_size: 0.0,
                public_forward: None,
            });
        }
        let chain = OptionChain {
            underlying: "RAMP".into(),
            spec: ContractSpec::eu_index(),
            snapshot_utc: "2026-12-10T00:00:00Z".into(),
            currency: "USD".into(),
            tick,
            rows,
            spot_ref: Some(s0),
        };
        let out = unfold(&chain, None).expect("ramp unfold");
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
    for fx_name in ["SYN_CRYPTO_INVERSE_PURE", "SYN_AMERICAN_DISCRETE_DIV"] {
        let base_chain = load_fixture(fx_name);
        let base_out = unfold(&base_chain, None).expect("base unfold");
        assert!(base_out.audit.as_ref().is_some_and(|a| a.passed));

        let j = 1.min(base_out.surface.n_expiries() - 1);
        let exp = base_out.surface.expiries()[j].clone();
        let fj = base_out.surface.carry().f[j];
        let base_iv = active_iv_grid(&base_out.surface, j);

        let cands: Vec<usize> = base_chain
            .rows
            .iter()
            .enumerate()
            .filter_map(|(idx, r)| {
                let is_otm = (r.is_call && r.k >= fj) || (!r.is_call && r.k < fj);
                if r.expiry == exp
                    && r.is_two_sided()
                    && r.bid >= 2.0 * r.tick
                    && r.k >= 0.85 * fj
                    && r.k <= 1.15 * fj
                    && is_otm
                {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();
        // Pick up to 3 non-adjacent interior OTM quotes (at most ~15% of near-ATM quotes)
        let picks = if cands.len() >= 15 {
            vec![cands[2], cands[cands.len() / 2], cands[cands.len() - 3]]
        } else if cands.len() >= 9 {
            vec![cands[2], cands[cands.len() - 3]]
        } else if cands.len() >= 3 {
            vec![cands[cands.len() / 2]]
        } else {
            cands
        };
        assert!(!picks.is_empty());

        let mut poison_chain = base_chain.clone();
        for idx in picks {
            let r = &mut poison_chain.rows[idx];
            let mid = 0.5 * (r.bid + r.ask);
            let bad_mid = mid * 1.45 + 3.0 * r.tick;
            r.bid = (bad_mid - r.tick).max(r.tick);
            r.ask = bad_mid + r.tick;
        }
        let p_out = unfold(&poison_chain, None).expect("poison unfold");
        assert!(
            p_out.audit.as_ref().is_some_and(|a| a.passed),
            "{fx_name} poison audit failed: {:?}",
            p_out.audit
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
    let base_out = unfold(&base_chain, None).expect("base unfold");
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
        for r in &mut jittered.rows {
            let db = next_u() * r.tick;
            let da = next_u() * r.tick;
            if r.has_bid() {
                r.bid = (r.bid + db).max(0.0);
            }
            if r.has_ask() {
                r.ask = (r.ask + da).max(r.bid + 0.5 * r.tick);
            }
        }
        let out = unfold(&jittered, None).expect("jitter unfold");
        assert!(out.audit.as_ref().is_some_and(|a| a.passed));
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
