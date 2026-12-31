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

#![no_main]

use arbitrary::Result;
use arbitrary::Unstructured;
use libfuzzer_sys::fuzz_target;
use unfold_core::DeclaredDividend;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::Quote;
use unfold_core::QuoteSelection;
use unfold_core::RatePoint;
use unfold_core::unfold_with;
use unfold_fuzz::oracle::verify_surface;
use unfold_fuzz::synth::arb_f64;
use unfold_fuzz::synth::arb_spec;

// Keep some complete books valid, so that mutations can reach beyond input validation.
fn edge(u: &mut Unstructured<'_>, normal: f64) -> Result<f64> {
    if u.ratio(1, 8)? {
        arb_f64(u, normal)
    } else {
        Ok(normal)
    }
}

fn quote(u: &mut Unstructured<'_>, index: usize, tick: f64) -> Result<Quote> {
    let strike = edge(u, 80.0 + 5.0 * (index / 2) as f64)?;
    let kind = if index.is_multiple_of(2) { Call } else { Put };
    let intrinsic = if kind == Call {
        100.0 - strike
    } else {
        strike - 100.0
    };
    let mid = intrinsic.max(0.0) + 4.0;
    let bid = edge(u, mid - 0.1)?;
    let ask = edge(u, mid + 0.1)?;
    let sides = u.int_in_range(0..=5)?;
    Ok(Quote {
        kind,
        strike,
        bid: (sides != 0).then_some(bid),
        ask: (sides != 1).then_some(ask),
        tick: if u.arbitrary()? {
            Some(edge(u, tick)?)
        } else {
            None
        },
        label: u.arbitrary::<bool>()?.then(|| format!("Q{index}")),
    })
}

fn generate(u: &mut Unstructured<'_>) -> Result<(OptionChain, FitConfig)> {
    let spec = arb_spec(u)?;
    let mut cfg = FitConfig {
        quote_selection: *u.choose(&[
            QuoteSelection::ContractDefault,
            QuoteSelection::All,
            QuoteSelection::OtmOnly,
        ])?,
        run_audit: u.arbitrary()?,
        ..Default::default()
    };
    cfg.carry.allow_negative_rates = u.arbitrary()?;
    cfg.carry.max_rate = if u.ratio(1, 4)? {
        arb_f64(u, 0.15)?
    } else {
        f64::from(u.int_in_range(5..=25)?) / 100.0
    };
    cfg.spline.anchor_weight = edge(u, 1.0)?;
    cfg.american.min_tree_steps = 50;
    cfg.american.max_iterations = 12;

    let mut chain = OptionChain::new(spec, edge(u, 0.01)?, vec![]);
    if u.arbitrary()? {
        chain.spot_ref = Some(edge(u, 100.0)?);
    }
    for i in 0..u.int_in_range(0..=8)? {
        let maturity = edge(u, f64::from(i + 1) / 12.0)?;
        let mut expiry = ExpiryQuotes::new(maturity, vec![]);
        if u.arbitrary()? {
            expiry.label = Some(format!("E{}", u.int_in_range(0..=8)?));
        }
        if u.ratio(1, 4)? {
            expiry.delivery = Some(format!("D{}", u.int_in_range(0..=2)?));
        }
        if u.ratio(1, 4)? {
            expiry.public_forward = Some(edge(u, 100.0)?);
        }
        for j in 0..u.int_in_range(0..=20)? {
            expiry.quotes.push(quote(u, j, chain.tick)?);
        }
        chain.expiries.push(expiry);
    }
    if u.arbitrary()? {
        for _ in 0..u.int_in_range(1..=4)? {
            chain
                .rate_curve
                .push(RatePoint::new(arb_f64(u, 0.5)?, arb_f64(u, 0.03)?));
        }
    }
    if u.arbitrary()? {
        for _ in 0..u.int_in_range(1..=4)? {
            chain.declared_dividends.push(DeclaredDividend {
                ex_time: arb_f64(u, 0.1)?,
                amount: if u.arbitrary()? {
                    Some(arb_f64(u, 1.0)?)
                } else {
                    None
                },
            });
        }
    }
    Ok((chain, cfg))
}

fuzz_target!(|data: &[u8]| {
    let Ok((chain, cfg)) = generate(&mut Unstructured::new(data)) else {
        return;
    };
    match unfold_with(&chain, &cfg) {
        Err(err) => assert!(
            err.expiry_indices()
                .iter()
                .all(|&i| i < chain.expiries.len()),
            "{err:?}"
        ),
        Ok(fit) => {
            let audit_passed = fit.audit.is_some_and(|a| a.passed);
            verify_surface(&fit.surface, Some(&chain), audit_passed, false);
        }
    }
});
