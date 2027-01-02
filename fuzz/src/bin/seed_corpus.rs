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

use std::env;
use std::fs;
use std::io;
use std::path::Path;
use std::path::PathBuf;

use unfold_core::ContractSpec;
use unfold_core::DeclaredDividend;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::RatePoint;
use unfold_core::Surface;
use unfold_core::unfold_with;
use unfold_fuzz::synth::Market;
use unfold_fuzz::synth::SPECS;

fn snapshot(spec: ContractSpec, maturities: &[f64], divs: &[(f64, f64)], rate: f64) -> Vec<u8> {
    let spot = 100.0;
    let tick = if spec.is_inverse() { 0.0001 } else { 0.01 };
    let mut expiries = Vec::with_capacity(maturities.len());
    for (idx, &t) in maturities.iter().enumerate() {
        let pv: f64 = divs
            .iter()
            .filter(|&&(ex, _)| ex <= t)
            .map(|&(ex, c)| c * (-rate * ex).exp())
            .sum();
        let forward = if spec.is_futures() {
            spot * (1.0 + 0.01 * (idx % 2) as f64)
        } else {
            (spot - pv) * (rate * t).exp()
        };
        let market = Market {
            spec,
            spot,
            maturity: t,
            forward,
            rate,
            yield_rate: 0.0,
            dividends: divs,
        };
        let mut quotes = Vec::new();
        for k in [85., 90., 95., 100., 105., 110., 115.] {
            for kind in [Call, Put] {
                let mid = market.premium(kind, k, 0.24);
                let bid = (mid - 5.0 * tick).max(tick);
                let ask = (mid + 5.0 * tick).max(bid + tick);
                quotes.push(if kind == Call {
                    Quote::call(k, bid, ask)
                } else {
                    Quote::put(k, bid, ask)
                });
            }
        }
        let mut expiry = ExpiryQuotes::new(t, quotes);
        expiry.label = Some(format!("E{idx}"));
        if spec.is_futures() {
            expiry.delivery = Some(format!("D{}", idx % 2));
        }
        if spec.is_futures() || spec.is_inverse() {
            expiry.public_forward = Some(forward);
        }
        expiries.push(expiry);
    }
    let mut chain = OptionChain::new(spec, tick, expiries);
    if !spec.is_futures() {
        chain.spot_ref = Some(spot);
    }
    for &(ex_time, cash) in divs {
        chain
            .declared_dividends
            .push(DeclaredDividend::cash(ex_time, cash));
    }
    if !spec.is_inverse() && !spec.is_futures_style_margin() {
        for &t in maturities {
            chain.rate_curve.push(RatePoint::new(t, rate));
        }
    }
    let mut cfg = FitConfig::default();
    cfg.carry.allow_negative_rates = rate < 0.0;
    let fit = unfold_with(&chain, &cfg).expect("fit starter chain");
    let bytes = serde_json::to_vec(&fit.surface.to_snapshot()).unwrap();
    Surface::from_snapshot(serde_json::from_slice(&bytes).unwrap())
        .expect("reload starter snapshot");
    bytes
}

fn empty(dir: &Path) -> io::Result<bool> {
    fs::create_dir_all(dir)?;
    Ok(fs::read_dir(dir)?.next().is_none())
}

fn main() -> io::Result<()> {
    let root = env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("corpus"));
    let json = root.join("snapshot_json");
    if empty(&json)? {
        for (name, spec, maturities, divs, rate) in [
            (
                "european_spot",
                ContractSpec::linear_spot(European),
                &[0.1, 0.25, 0.5][..],
                &[][..],
                0.03,
            ),
            (
                "european_neg_rate",
                ContractSpec::linear_spot(European),
                &[0.1, 0.3, 0.6][..],
                &[][..],
                -0.015,
            ),
            (
                "american_spot_divs",
                ContractSpec::linear_spot(American),
                &[0.1, 0.25, 0.5][..],
                &[(0.18, 1.2), (0.4, 1.2)][..],
                0.04,
            ),
            (
                "american_futures_multi",
                ContractSpec::linear_futures(American, Upfront),
                &[0.1, 0.25, 0.5][..],
                &[][..],
                0.04,
            ),
            (
                "futures_style_margin",
                ContractSpec::linear_futures(American, FuturesStyle),
                &[0.15, 0.4][..],
                &[][..],
                0.0,
            ),
            (
                "inverse_spot",
                ContractSpec::inverse_spot(),
                &[0.1, 0.3][..],
                &[][..],
                0.0,
            ),
        ] {
            fs::write(
                json.join(format!("{name}.json")),
                snapshot(spec, maturities, divs, rate),
            )?;
        }
    }
    let structured = root.join("structured_surface");
    if empty(&structured)? {
        // Seed every byte-0 regime (0..9) with just enough sub-mode variants so
        // libFuzzer enters every deep solver regime immediately while keeping
        // initial corpus replay fast on CI runners.
        let patterns = [0_u8, 85, 170, 255, 42];
        for (regime, count) in [
            (0_u8, 5_usize),
            (1, 5),
            (2, 2),
            (3, 2),
            (4, 2),
            (5, 3),
            (6, 3),
            (7, 2),
            (8, 1),
        ] {
            for sub in 0..count {
                let pattern = patterns[sub % patterns.len()];
                let mut bytes = vec![pattern; 512];
                bytes[0] = regime;
                bytes[1] = sub as u8;
                bytes[2] = pattern.wrapping_add(regime.wrapping_mul(29));
                fs::write(structured.join(format!("r{regime}-s{sub}")), bytes)?;
            }
        }
    }
    for target in ["chain_arbitrary", "snapshot_arbitrary"] {
        let dir = root.join(target);
        if empty(&dir)? {
            for i in 0..SPECS.len() {
                // Diverse starter byte patterns unlock distinct contract, rate,
                // dividend, and anchor regimes immediately.
                for pattern in [17_u8, 85, 255] {
                    let mut bytes = vec![pattern; 512];
                    bytes[0] = i as u8;
                    bytes[1] = pattern.wrapping_add(i as u8);
                    fs::write(dir.join(format!("spec-{i}-pat-{pattern}")), bytes)?;
                }
            }
        }
    }
    Ok(())
}
