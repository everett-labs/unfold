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

//! Input/config validation, contract boundary, and regression tests for `unfold-core`.

use std::fs;
use std::path::Path;

use serde::Deserialize;
use unfold_core::ContractSpec;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::QuoteRow;
use unfold_core::QuoteSide;
use unfold_core::SettlementKind;
use unfold_core::UnderlyingKind;
use unfold_core::evaluate_quote_fit;
use unfold_core::unfold;

#[derive(Deserialize)]
struct FixtureInputOnly {
    input: OptionChain,
}

fn load_fixture(name: &str) -> OptionChain {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("fixtures")
        .join(format!("{}.json", name.to_ascii_lowercase()));
    let raw = fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {p:?}: {e}"));
    let fx: FixtureInputOnly = serde_json::from_str(&raw).expect("parse fixture");
    fx.input
}

#[test]
fn test_fixture_quote_sides_survive_import() {
    let mut total = 0;
    let mut ask_only = 0;
    for (name, rows, missing_bids) in [
        ("ext_5min_0dte", 174, 5),
        ("ext_bimodal_event", 148, 3),
        ("ext_crash_250iv", 193, 64),
        ("ext_limit_up_fut", 138, 0),
        ("ext_short_squeeze", 181, 7),
        ("ext_ultra_low_vol", 173, 15),
        ("syn_american_discrete_div", 227, 5),
        ("syn_crypto_inverse_pure", 122, 0),
        ("syn_dirty_parity_and_poison", 34, 7),
        ("syn_futures_style_margin", 125, 2),
    ] {
        let chain = load_fixture(name);
        assert_eq!(chain.rows.len(), rows, "{name}");
        assert!(chain.rows.iter().all(QuoteRow::has_ask), "{name}");
        let missing = chain.rows.iter().filter(|r| !r.has_bid()).count();
        assert_eq!(missing, missing_bids, "{name}");
        total += chain.rows.len();
        ask_only += missing;
    }
    println!("Imported {total} quotes, {ask_only} ask-only");
}

#[test]
fn test_reversed_expiries_preserve_forwards_and_prices() {
    let mut chain = load_fixture("SYN_AMERICAN_DISCRETE_DIV");
    let base = unfold(&chain, None).unwrap().surface;
    chain.rows.sort_by(|a, b| b.t.total_cmp(&a.t));
    let reversed = unfold(&chain, None).unwrap().surface;
    assert!(reversed.times().windows(2).all(|t| t[0] < t[1]));
    assert_eq!(base.times(), reversed.times());
    assert_eq!(base.expiries(), reversed.expiries());
    let mut max_diff = 0.0_f64;
    for (j, &f) in base.carry().f.iter().enumerate() {
        assert!((f - reversed.carry().f[j]).abs() < 1e-6, "expiry {j}");
        for k in [0.9 * f, f, 1.1 * f] {
            let diff = (base.european_price_slice_scalar(j, k, true)
                - reversed.european_price_slice_scalar(j, k, true))
            .abs();
            assert!(diff < 0.01 * chain.tick, "expiry {j}, K={k}, diff={diff}");
            max_diff = max_diff.max(diff);
        }
    }
    println!("Reversed expiries, max price change = {max_diff:.3e}");
}

#[test]
fn test_mixed_ticks_in_quote_fit() {
    let mut chain = load_fixture("EXT_BIMODAL_EVENT");
    let surface = unfold(&chain, None).unwrap().surface;
    // Both model prices miss the bid by 0.02, or 2 ticks and 0.4 ticks respectively.
    chain.rows.truncate(2);
    for (row, tick) in chain.rows.iter_mut().zip([0.01, 0.05]) {
        assert_eq!(row.expiry, surface.expiries()[0]);
        row.tick = tick;
        row.bid = surface.european_price_slice_scalar(0, row.k, row.is_call) + 0.02;
        row.ask = row.bid + tick;
    }
    let metrics = evaluate_quote_fit(&surface, &chain, 0.0, 75);
    assert_eq!(metrics.n_two_sided, 2);
    assert_eq!(metrics.within_one_tick_pct, 50.0);
    assert!((metrics.mean_outside_ticks - 1.2).abs() < 1e-10);
    assert!((metrics.max_outside_ticks - 2.0).abs() < 1e-10);
}

#[test]
fn test_american_batch_preserves_order_and_repeated_contracts() {
    let chain = load_fixture("SYN_AMERICAN_DISCRETE_DIV");
    let surface = unfold(&chain, None).unwrap().surface;
    let contracts = [(105.0, false), (90.0, true), (105.0, true), (105.0, false)];
    for j in 0..surface.n_expiries() {
        let prices = surface.american_price_slice_batch(j, &contracts, 75);
        assert_eq!(prices.len(), contracts.len());
        for ((k, call), price) in contracts.into_iter().zip(prices) {
            let scalar = surface.american_price_slice_scalar(j, k, call, 75);
            assert!((price - scalar).abs() < 1e-10, "expiry {j}, K={k}");
            assert!(price >= surface.european_price_slice_scalar(j, k, call));
        }
    }
}

#[test]
fn test_inverse_parity_and_strike_density_moments() {
    let chain = load_fixture("SYN_CRYPTO_INVERSE_PURE");
    let surface = unfold(&chain, None).unwrap().surface;
    for (j, &f) in surface.carry().f.iter().enumerate() {
        for k in [0.8 * f, f, 1.2 * f] {
            let call = surface.european_price_slice_scalar(j, k, true);
            let put = surface.european_price_slice_scalar(j, k, false);
            assert!((call - put - (1.0 - k / f)).abs() < 1e-12);
        }
        // Integrate the public strike density independently on a log-strike grid.
        // Under the quote-currency forward measure, E[K / F] = 1.
        let mut mass = 0.0;
        let mut mean = 0.0;
        let step = 0.0001;
        for i in -80_000..80_000 {
            let k = f * ((f64::from(i) + 0.5) * step).exp();
            let weight = surface.density_at_strike_scalar(j, k) * k * step;
            assert!(weight >= 0.0);
            mass += weight;
            mean += weight * k / f;
        }
        println!("Inverse expiry {j}, mass={mass:.8}, mean/F={mean:.8}");
        assert!((mass - 1.0).abs() < 1e-5);
        assert!((mean - 1.0).abs() < 1e-5);
    }
}

#[test]
fn test_validation_rejects_malformed_inputs_and_configs() {
    let base = load_fixture("SYN_AMERICAN_DISCRETE_DIV");

    // 1. eep_tree_steps = 0 must return InvalidInput instead of panicking
    let cfg = FitConfig {
        eep_tree_steps: 0,
        ..FitConfig::default()
    };
    let err = unfold(&base, Some(cfg)).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    // 2. Non-positive tail parameters must return InvalidInput
    let mut cfg = FitConfig::default();
    cfg.qp.right_tail_lambda = Some(0.0);
    let err = unfold(&base, Some(cfg)).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    let mut cfg = FitConfig::default();
    cfg.qp.left_tail_alpha = Some(1.0);
    let err = unfold(&base, Some(cfg)).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    // 3. Unsupported inverse combinations must return InvalidInput
    let mut bad_inv_am = base.clone();
    bad_inv_am.spec = ContractSpec {
        exercise: ExerciseStyle::American,
        underlying: UnderlyingKind::Spot,
        settlement: SettlementKind::Inverse,
        quote_side: QuoteSide::Otm,
        ..ContractSpec::crypto_inverse()
    };
    assert_eq!(
        unfold(&bad_inv_am, None).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    let mut bad_inv_both = base.clone();
    bad_inv_both.spec = ContractSpec {
        quote_side: QuoteSide::Both,
        ..ContractSpec::crypto_inverse()
    };
    assert_eq!(
        unfold(&bad_inv_both, None).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // 4. Zero tick must return InvalidInput
    let mut zero_tick = base.clone();
    zero_tick.rows[0].tick = 0.0;
    assert_eq!(
        unfold(&zero_tick, None).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // 5. Conflicting T for same expiry label must return InvalidInput
    let mut conflict_t = base.clone();
    let exp0 = conflict_t.rows[0].expiry.clone();
    for r in &mut conflict_t.rows {
        if r.expiry == exp0 {
            r.t += 0.01;
            break;
        }
    }
    assert_eq!(
        unfold(&conflict_t, None).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // 6. Distinct expiry labels sharing identical T must return InvalidInput
    let mut dup_t = base.clone();
    let t0 = dup_t.rows[0].t;
    dup_t.rows.push(QuoteRow {
        contract_id: "DUP-T-C".into(),
        expiry: "DUP-EXPIRY".into(),
        t: t0,
        k: 100.0,
        is_call: true,
        bid: 1.0,
        ask: 1.1,
        tick: 0.01,
        bid_size: 1.0,
        ask_size: 1.0,
        public_forward: None,
    });
    assert_eq!(
        unfold(&dup_t, None).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // 7. Duplicate (expiry, K, is_call) rows (e.g. AM/PM or adjusted series collision) must return
    //    InvalidInput
    let mut dup_contract = base.clone();
    let mut cloned = dup_contract.rows[0].clone();
    cloned.contract_id = format!("{}-COLLISION", cloned.contract_id);
    dup_contract.rows.push(cloned);
    assert_eq!(
        unfold(&dup_contract, None).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn test_skipped_audit_returns_none() {
    let base = load_fixture("EXT_BIMODAL_EVENT");
    let cfg = FitConfig {
        run_audit: false,
        ..FitConfig::default()
    };
    let out = unfold(&base, Some(cfg)).expect("fit with run_audit=false");
    assert!(out.audit.is_none());
}

#[test]
fn test_inverse_partial_public_forward_uses_parity_for_missing_expiries() {
    let mut chain = load_fixture("SYN_CRYPTO_INVERSE_PURE");
    let base_out = unfold(&chain, None).expect("baseline inverse fit");
    let f_base = base_out.surface.carry().f.clone();

    // Supply public_forward ONLY on expiry 0
    let exp0 = base_out.surface.expiries()[0].clone();
    for r in &mut chain.rows {
        if r.expiry == exp0 {
            r.public_forward = Some(f_base[0]);
        }
    }
    let mixed_out = unfold(&chain, None).expect("mixed inverse fit");
    let f_mixed = &mixed_out.surface.carry().f;

    // Later expiries must still match parity forwards (NOT flat-extrapolated to f_base[0])
    for j in 0..f_base.len() {
        let rel = (f_mixed[j] - f_base[j]).abs() / f_base[j];
        assert!(
            rel < 1e-4,
            "expiry {j}: mixed F={} diverged from parity F={}",
            f_mixed[j],
            f_base[j]
        );
    }
}

#[test]
fn test_discrete_dividend_cash_is_expiry_invariant() {
    let chain = load_fixture("SYN_AMERICAN_DISCRETE_DIV");
    let out = unfold(&chain, None).expect("american discrete div fit");
    let carry = out.surface.carry();
    let n = out.surface.n_expiries();
    assert!(n >= 2);

    // Every later expiry must see the exact same (tau_k, cash_k) prefix for earlier events
    let full_divs = carry.discrete_dividends_up_to(n - 1, 2e-4);
    assert!(!full_divs.is_empty(), "expected at least one dividend");
    for j in 0..(n - 1) {
        let sub_divs = carry.discrete_dividends_up_to(j, 2e-4);
        for (i, &(tau, cash)) in sub_divs.iter().enumerate() {
            assert_eq!(tau, full_divs[i].0);
            assert!((cash - full_divs[i].1).abs() < 1e-12);
        }
    }
}

#[test]
fn test_iv_slice_scalar_strict_inversion() {
    let chain = load_fixture("EXT_BIMODAL_EVENT");
    let out = unfold(&chain, None).expect("bimodal fit");
    let surf = &out.surface;
    let f0 = surf.carry().f[0];
    let t0 = surf.times()[0];

    // Non-positive or non-finite strike returns None
    assert!(surf.iv_slice_scalar(0, 0.0).is_none());
    assert!(surf.iv_slice_scalar(0, -10.0).is_none());
    assert!(surf.iv_slice_scalar(0, f64::NAN).is_none());

    // Whenever iv_slice_scalar returns Some(iv), re-pricing with Black-76 matches spline price
    for mult in [0.75, 0.85, 0.95, 1.0, 1.05, 1.15, 1.30] {
        let k = f0 * mult;
        let c_surf = surf.normalized_call_slice_scalar(0, mult);
        if let Some(iv) = surf.iv_slice_scalar(0, k) {
            let c_rt = unfold_core::black::normalized_call_from_w(mult, iv * iv * t0);
            assert!(
                (c_rt - c_surf).abs() < 1e-9,
                "mult={mult}: round-trip mismatch c_rt={c_rt} vs c_surf={c_surf}"
            );
        }
        // Smoothed IV always remains finite and positive
        let iv_sm = surf.iv_smoothed_slice_scalar(0, k);
        assert!(iv_sm.is_finite() && iv_sm > 0.0);
    }
}

#[test]
fn test_american_deep_itm_put_no_calendar_ratchet() {
    use unfold_core::ContractSpec;
    use unfold_core::QuoteRow;
    use unfold_core::american::american_eep_single;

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
    let mut rows = Vec::new();
    for (exp, t, atm_vol) in expiries {
        let f = s0 * ((r - q) * t).exp();
        for ki in 75..=145 {
            if ki % 5 != 0 {
                continue;
            }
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
                rows.push(QuoteRow {
                    contract_id: format!("SYN_{exp}_{}_{ki}", if is_call { "C" } else { "P" }),
                    expiry: exp.to_string(),
                    t,
                    k,
                    is_call,
                    bid,
                    ask,
                    bid_size: 10.0,
                    ask_size: 10.0,
                    tick,
                    public_forward: None,
                });
            }
        }
    }

    let chain = OptionChain {
        underlying: "SYN_AMER_LEAP".to_string(),
        snapshot_utc: "2026-12-10T16:00:00Z".to_string(),
        currency: "USD".to_string(),
        tick,
        spec: ContractSpec::us_equity(),
        spot_ref: Some(s0),
        rows,
    };

    let out = unfold(&chain, None).expect("american LEAP fit");
    let audit = out.audit.as_ref().expect("audit report");
    assert!(audit.passed, "audit failed: {audit:?}");

    // Far-expiry OTM calls at K=120..140 must not be ratcheted above their market asks.
    let surf = &out.surface;
    let j = 1usize;
    let far_calls: Vec<&QuoteRow> = chain
        .rows
        .iter()
        .filter(|row| row.expiry == "2029-01-19" && row.is_call && row.k >= 120.0 && row.k <= 140.0)
        .collect();
    let contracts: Vec<(f64, bool)> = far_calls.iter().map(|row| (row.k, true)).collect();
    let model_px = surf.american_price_slice_batch(j, &contracts, 75);
    for (row, px) in far_calls.iter().zip(model_px) {
        let overshoot = (px - row.ask).max(0.0);
        assert!(
            overshoot <= 0.05,
            "K={} call ratcheted above ask: model={px:.3} > ask={:.3} (overshoot={overshoot:.3})",
            row.k,
            row.ask
        );
    }
}

#[test]
fn test_american_long_itm_put_immune_to_short_wing_skew() {
    use unfold_core::american::american_eep_single;

    let s0 = 350.0_f64;
    let r = 0.05_f64;
    let q = 0.003_f64;
    let tick = 0.01_f64;

    // Short-dated expiries carry steep right-wing call skew (like a bullion/commodity ETF),
    // while the 2Y expiry has a nearly flat ~25% smile. A fixed-strike variance clock would
    // feed the short-dated far-wing IV (~60%) into the front of the 2Y tree, inflating deep-ITM
    // American puts above their market ask; an ATM variance clock keeps them inside bid-ask.
    let expiries = [
        ("2026-12-24", 0.04_f64, 0.26_f64, 1.30_f64),
        ("2027-01-22", 0.12_f64, 0.26_f64, 0.70_f64),
        ("2027-06-18", 0.52_f64, 0.25_f64, 0.20_f64),
        ("2029-01-19", 2.10_f64, 0.25_f64, 0.03_f64),
    ];
    let mut rows = Vec::new();
    for (exp, t, atm_vol, right_skew) in expiries {
        let f = s0 * ((r - q) * t).exp();
        for ki in 280..=490 {
            if ki % 10 != 0 {
                continue;
            }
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
                rows.push(QuoteRow {
                    contract_id: format!("SYN_SKEW_{exp}_{}_{ki}", if is_call { "C" } else { "P" }),
                    expiry: exp.to_string(),
                    t,
                    k,
                    is_call,
                    bid,
                    ask,
                    bid_size: 10.0,
                    ask_size: 10.0,
                    tick,
                    public_forward: None,
                });
            }
        }
    }

    let chain = OptionChain {
        underlying: "SYN_AMER_SKEW".to_string(),
        snapshot_utc: "2026-12-10T16:00:00Z".to_string(),
        currency: "USD".to_string(),
        tick,
        spec: ContractSpec::us_equity(),
        spot_ref: Some(s0),
        rows,
    };

    let out = unfold(&chain, None).expect("american skew fit");
    let audit = out.audit.as_ref().expect("audit report");
    assert!(audit.passed, "audit failed: {audit:?}");

    let surf = &out.surface;
    let j = expiries.len() - 1;
    let deep_puts: Vec<&QuoteRow> = chain
        .rows
        .iter()
        .filter(|row| row.expiry == "2029-01-19" && !row.is_call && row.k >= 440.0)
        .collect();
    let contracts: Vec<(f64, bool)> = deep_puts.iter().map(|row| (row.k, false)).collect();
    let model_px = surf.american_price_slice_batch(j, &contracts, 150);
    for (row, px) in deep_puts.iter().zip(model_px) {
        let overshoot = (px - row.ask).max(0.0);
        assert!(
            overshoot <= 0.15,
            "K={} deep-ITM put inflated above ask: model={px:.3} > ask={:.3} (overshoot={overshoot:.3})",
            row.k,
            row.ask
        );
    }
}

fn assert_same_fit_when_relabelled(chain: &OptionChain, relabelled: &OptionChain) {
    let base = unfold(chain, None).expect("original fit");
    let other = unfold(relabelled, None).expect("relabelled fit");
    println!(
        "{} inside bid/ask: {:.6}% -> {:.6}%",
        chain.underlying, base.diagnostics.inside_pct, other.diagnostics.inside_pct
    );
    assert_eq!(base.surface.carry().f, other.surface.carry().f);
    assert_eq!(base.surface.carry().d, other.surface.carry().d);
    assert_eq!(base.diagnostics.inside_pct, other.diagnostics.inside_pct);
    for j in 0..base.surface.n_expiries() {
        let contracts: Vec<_> = chain
            .rows
            .iter()
            .filter(|r| r.expiry == base.surface.expiries()[j])
            .map(|r| (r.k, r.is_call))
            .collect();
        assert_eq!(
            base.surface.american_price_slice_batch(j, &contracts, 75),
            other.surface.american_price_slice_batch(j, &contracts, 75)
        );
    }
}

#[test]
fn test_duplicate_ids_across_expiries_preserve_american_premiums() {
    let chain = load_fixture("SYN_AMERICAN_DISCRETE_DIV");
    let mut changed = chain.clone();
    let short = changed
        .rows
        .iter_mut()
        .find(|r| r.contract_id == "AMDIV-2026-12-24-101.8-P")
        .unwrap();
    short.contract_id = "AMDIV-2028-06-16-150.3-P".into();
    assert_eq!(
        changed
            .rows
            .iter()
            .filter(|r| r.contract_id == "AMDIV-2028-06-16-150.3-P")
            .count(),
        2
    );
    assert_same_fit_when_relabelled(&chain, &changed);
}

#[test]
fn test_empty_ids_keep_outliers_local_to_the_quote() {
    let chain = load_fixture("SYN_DIRTY_PARITY_AND_POISON");
    let mut changed = chain.clone();
    for row in &mut changed.rows {
        row.contract_id.clear();
    }
    assert_same_fit_when_relabelled(&chain, &changed);
}
