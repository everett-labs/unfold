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
use unfold_core::Engine;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::Quote;
use unfold_core::RatePoint;
use unfold_core::Surface;
use unfold_core::unfold_with;
use unfold_fuzz::oracle::verify_surface;
use unfold_fuzz::synth::Market;
use unfold_fuzz::synth::arb_spec;

fn quotes(
    u: &mut Unstructured<'_>,
    market: &Market<'_>,
    vol: f64,
    tick: f64,
) -> Result<Vec<Quote>> {
    let mut quotes = Vec::new();
    let wings = u.int_in_range(2..=7)?;
    let width = (vol * market.maturity.sqrt()).clamp(0.08, 0.8);
    let half_spread = f64::from(u.int_in_range(1..=5)?) * tick;
    for i in -wings..=wings {
        let x = f64::from(i) / f64::from(wings);
        let strike = market.forward * (x * width).exp();
        let smile = vol * (1.0 - 0.08 * x + 0.06 * x * x);
        for kind in [Call, Put] {
            let sides = u.int_in_range(0..=19)?;
            if sides == 1 {
                continue;
            }
            let mid = market.premium(kind, strike, smile);
            let spread = half_spread.max(0.003 * mid);
            let noise = if u.ratio(1, 14)? {
                u.int_in_range(-40..=40)?
            } else if u.ratio(1, 10)? {
                u.int_in_range(-6..=6)?
            } else {
                0
            };
            let center = mid / tick + f64::from(noise);
            let bid = (center - spread / tick).floor().max(1.0);
            let ask = (center + spread / tick).ceil().max(bid + 1.0);
            quotes.push(Quote {
                kind,
                strike,
                tick: None,
                label: None,
                bid: (sides != 2).then_some(bid * tick),
                ask: (sides != 3).then_some(ask * tick),
            });
        }
    }
    if !quotes.is_empty() && u.arbitrary()? {
        let offset = u.int_in_range(0..=quotes.len() - 1)?;
        quotes.rotate_left(offset);
    }
    Ok(quotes)
}

fn generate(u: &mut Unstructured<'_>) -> Result<(OptionChain, FitConfig, bool)> {
    let spec = arb_spec(u)?;
    let n_exp = u.int_in_range(1..=8)?;
    let spot = 0.2 * 500_000_f64.powf(f64::from(u.arbitrary::<u16>()?) / 65535.0);
    let relative_tick = *u.choose(&[0.0001, 0.00001, 0.0005, 0.001])?;
    let tick = if spec.is_inverse() {
        relative_tick
    } else {
        relative_tick * spot
    };
    let mut chain = OptionChain::new(spec, tick, vec![]);
    if u.arbitrary()? {
        chain.spot_ref = Some(spot);
    }

    let mut cfg = FitConfig::default();
    cfg.american.min_tree_steps = 50;
    cfg.american.max_iterations = if n_exp <= 4 {
        36
    } else if n_exp <= 6 {
        24
    } else {
        14
    };
    cfg.spline.max_intervals = 24;
    cfg.spline.max_cal_refinements = 6;
    cfg.spline.anchor_weight = 1.0;
    cfg.carry.allow_negative_rates = u.arbitrary()?;
    let min_rate = if cfg.carry.allow_negative_rates {
        -300
    } else {
        0
    };
    let base_rate = f64::from(u.int_in_range(min_rate..=800)?) / 10000.0;
    let slope = f64::from(u.int_in_range(-200..=200)?) / 10000.0;
    let yield_rate = f64::from(u.int_in_range(0..=400)?) / 10000.0;
    let curve = !spec.is_inverse() && !spec.is_futures_style_margin() && u.arbitrary()?;
    let shift = f64::from(u.int_in_range(-15..=15)?) / 10000.0;
    let base_vol = f64::from(u.int_in_range(10..=125)?) / 100.0;
    let inverted = n_exp >= 2 && u.ratio(1, 5)?;
    let anchored = u.ratio(1, if n_exp <= 5 { 3 } else { 10 })?;
    let group_size = u.int_in_range(1..=n_exp)?;
    let named = spec.is_futures() && u.arbitrary()?;
    let mut dividends = Vec::new();
    let scenario = if spec.is_american() && !spec.is_futures() {
        u.int_in_range(0..=4)?
    } else {
        0
    };
    let mut maturity = 0.0;
    for i in 0..n_exp {
        let dt = f64::from(u.int_in_range(7..=90)?) / 365.0;
        // At most one event per window, sometimes only its date is known.
        if scenario != 0 && (i == 0 || u.ratio(1, 3)?) {
            let ex_time = maturity + 0.6 * dt;
            let cash = spot * f64::from(u.int_in_range(1..=150)?) / 10000.0;
            if scenario != 4 {
                dividends.push((ex_time, cash));
            }
            if scenario >= 2 {
                let amount = match scenario {
                    3 if u.arbitrary()? => None,
                    3 => Some(cash * 1.2),
                    _ => Some(cash),
                };
                chain
                    .declared_dividends
                    .push(DeclaredDividend { ex_time, amount });
            }
        }
        maturity += dt;
        let rate = (base_rate + slope * maturity).max(f64::from(min_rate) / 10000.0);
        if curve {
            chain
                .rate_curve
                .push(RatePoint::new(maturity, rate + shift));
        }
        let group = i / group_size;
        let forward = if spec.is_futures() {
            spot * (1.0 + 0.01 * f64::from(group))
        } else {
            let pv = dividends
                .iter()
                .map(|&(ex, cash)| cash * (-rate * ex).exp())
                .sum::<f64>();
            (spot - pv) * ((rate - yield_rate) * maturity).exp()
        };
        let market = Market {
            spec,
            spot,
            forward,
            maturity,
            rate,
            yield_rate,
            dividends: &dividends,
        };
        let vol = if inverted && i == 0 {
            (base_vol * 2.4).min(2.8)
        } else {
            base_vol
        };
        let mut expiry = ExpiryQuotes::new(maturity, quotes(u, &market, vol, tick)?);
        expiry.label = Some(format!("E{i}"));
        expiry.delivery = named.then(|| format!("D{group}"));
        if (spec.is_futures() || spec.is_inverse()) && u.arbitrary()? {
            expiry.public_forward = Some(forward);
        }
        chain.expiries.push(expiry);
    }
    Ok((chain, cfg, anchored))
}

fuzz_target!(|data: &[u8]| {
    let Ok((chain, cfg, anchored)) = generate(&mut Unstructured::new(data)) else {
        return;
    };
    let fit = match unfold_with(&chain, &cfg) {
        Err(err) => {
            assert!(
                err.expiry_indices()
                    .iter()
                    .all(|&i| i < chain.expiries.len()),
                "{err:?}"
            );
            return;
        }
        Ok(fit) => fit,
    };
    let audit_passed = fit.audit.is_some_and(|a| a.passed);
    verify_surface(&fit.surface, Some(&chain), audit_passed, true);
    if anchored {
        let engine = Engine::new(cfg).expect("valid fit config");
        let mut next = chain.clone();
        for expiry in &mut next.expiries {
            for q in expiry.quotes.iter_mut().step_by(3) {
                for price in [&mut q.bid, &mut q.ask].into_iter().flatten() {
                    *price += next.tick;
                }
            }
        }
        match engine.fit_anchored(&next, &fit.surface) {
            Err(err) => assert!(
                err.expiry_indices()
                    .iter()
                    .all(|&i| i < next.expiries.len()),
                "{err:?}"
            ),
            Ok(fit2) if fit2.audit.as_ref().is_some_and(|a| a.passed) => {
                Surface::from_snapshot(fit2.surface.to_snapshot())
                    .expect("reload audited anchored surface");
            }
            Ok(_) => {}
        }
    }
});
