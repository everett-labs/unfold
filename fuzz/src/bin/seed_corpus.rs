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
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::Surface;
use unfold_core::unfold;
use unfold_fuzz::synth::Market;
use unfold_fuzz::synth::SPECS;

fn snapshot(spec: ContractSpec, dividend: bool) -> Vec<u8> {
    let dividends = if dividend { &[(0.1, 1.0)][..] } else { &[] };
    let market = Market {
        spec,
        spot: 100.0,
        maturity: 0.25,
        forward: if dividend { 99.0 } else { 100.0 },
        rate: 0.0,
        yield_rate: 0.0,
        dividends,
    };
    let tick = if spec.is_inverse() { 0.0001 } else { 0.01 };
    let mut quotes = Vec::new();
    for k in [90., 95., 100., 105., 110.] {
        for kind in [Call, Put] {
            let mid = market.premium(kind, k, 0.24);
            let bid = mid - 5.0 * tick;
            let ask = mid + 5.0 * tick;
            quotes.push(if kind == Call {
                Quote::call(k, bid, ask)
            } else {
                Quote::put(k, bid, ask)
            });
        }
    }
    let mut expiry = ExpiryQuotes::new(market.maturity, quotes);
    if spec.is_futures() || spec.is_inverse() {
        expiry.public_forward = Some(market.forward);
    }
    let mut chain = OptionChain::new(spec, tick, vec![expiry]);
    if !spec.is_futures() {
        chain.spot_ref = Some(market.spot);
    }
    for &(ex_time, cash) in dividends {
        chain.declared_dividends.push(DeclaredDividend {
            ex_time,
            amount: Some(cash),
        });
    }
    let fit = unfold(&chain).expect("fit starter chain");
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
        for (name, spec, dividend) in [
            ("european_spot", ContractSpec::linear_spot(European), false),
            ("american_spot", ContractSpec::linear_spot(American), true),
            (
                "american_futures",
                ContractSpec::linear_futures(American, Upfront),
                false,
            ),
            ("inverse_spot", ContractSpec::inverse_spot(), false),
        ] {
            fs::write(json.join(format!("{name}.json")), snapshot(spec, dividend))?;
        }
    }
    for target in [
        "structured_surface",
        "chain_arbitrary",
        "snapshot_arbitrary",
    ] {
        let dir = root.join(target);
        if empty(&dir)? {
            for i in 0..SPECS.len() {
                // The first byte selects a spec. Supply enough bytes for a complete quote book.
                let mut bytes = vec![17; 512];
                bytes[0] = i as u8;
                fs::write(dir.join(format!("spec-{i}")), bytes)?;
            }
        }
    }
    Ok(())
}
