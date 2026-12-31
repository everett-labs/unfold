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

//! Stress the separation between malformed references and valid ones that contradict option quotes.

use tests_integration::harness::Rng;
use tests_integration::harness::Stream;
use tests_integration::harness::SynthParams;
use tests_integration::harness::assert_invalid;
use tests_integration::harness::build_synthetic_chain;
use tests_integration::harness::check_adversarial_fit;
use unfold_core::ContractSpec;
use unfold_core::DeclaredDividend;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::RatePoint;
use unfold_core::unfold_with;

use crate::case;
use crate::property_case_count;

fn rate_curve(rng: &mut Rng, true_rate: f64) -> Vec<RatePoint> {
    let count = rng.range_usize(1, 31);
    let shape = rng.range_usize(0, 5);
    let mut times: Vec<_> = (0..count).map(|_| rng.log_uniform(1e-6, 50.0)).collect();
    times.sort_by(f64::total_cmp);
    for i in 1..times.len() {
        if times[i] <= times[i - 1] + 1e-8 {
            times[i] = times[i - 1] + 1e-5;
        }
    }

    let shift = if rng.bool_p(0.5) { 0.05 } else { -0.05 };
    let mut curve = Vec::with_capacity(count);
    for (i, time) in times.into_iter().enumerate() {
        let rate = match shape {
            0 => 0.14 - 0.13 * i as f64 / (count.max(2) - 1) as f64,
            1 => [0.50, -0.50][i % 2],
            2 => rng.range_f64(-0.15, -0.005),
            3 => true_rate + shift,
            _ => rng.range_f64(-0.20, 0.35),
        };
        curve.push(RatePoint::new(time, rate));
    }
    rng.shuffle(&mut curve);
    curve
}

fn rate_book(rng: &mut Rng, index: usize) -> OptionChain {
    let spec = match index % 6 {
        2 => ContractSpec::linear_spot(European),
        3 => ContractSpec::linear_futures(American, Upfront),
        4 => ContractSpec::linear_futures(European, Upfront),
        _ => ContractSpec::linear_spot(American),
    };
    let r = rng.range_f64(0.01, 0.06);
    let wide = rng.bool_p(0.5);
    let count = if spec.is_futures() {
        4
    } else {
        rng.range_usize(2, 6)
    };
    let times = (1..=count).map(|i| i as f64 * 0.15 + 0.04).collect();
    let params = SynthParams {
        r,
        base_vol: rng.range_f64(0.18, 0.40),
        deliveries: (0..count)
            .map(|i| Some(format!("delivery-{}", i % 2)))
            .collect(),
        delivery_forwards: (0..count).map(|i| 100.0 + 2.5 * (i % 2) as f64).collect(),
        half_spread_ticks: if wide {
            rng.range_f64(10.0, 25.0)
        } else {
            rng.range_f64(1.0, 2.0)
        },
        rel_half_spread: if wide { 0.03 } else { 0.003 },
        include_spot_ref: !spec.is_futures() && rng.bool_p(0.7),
        include_public_forward: spec.is_futures() && rng.bool_p(0.7),
        crr_steps: 150,
        ..SynthParams::new(spec, times)
    };
    let mut chain = build_synthetic_chain(&params, rng).chain;
    chain.rate_curve = rate_curve(rng, r);
    chain
}

#[test]
fn adversarial_rate_curves_preserve_invariants() {
    let mut ok_count = 0;
    for i in 0..property_case_count(30) {
        let (mut rng, ctx) = case(Stream::Rates, i);
        let mut chain = rate_book(&mut rng, i);
        let mut config = FitConfig::default();
        config.carry.allow_negative_rates = rng.bool_p(0.45);
        if check_adversarial_fit(&chain, &config, &ctx) {
            ok_count += 1;
        }

        // Pair every valid curve with one invalid input, even in a one-case run.
        match i % 7 {
            0 => chain.rate_curve[0].maturity = f64::NAN,
            1 => chain.rate_curve[0].zero_rate = f64::INFINITY,
            2 => chain.rate_curve.extend([
                RatePoint::new(0.25, 0.04),
                RatePoint::new(0.25 + 5e-13, 0.045),
            ]),
            3 => chain.rate_curve[0].maturity = 0.0,
            4 => chain.rate_curve.push(RatePoint::new(10.0, -1e4)),
            5 => chain.rate_curve.push(RatePoint::new(10.0, 1e4)),
            _ => {
                chain.spec = if chain.spec.is_futures() {
                    ContractSpec::linear_futures(chain.spec.exercise(), FuturesStyle)
                } else {
                    ContractSpec::inverse_spot()
                };
            }
        }
        assert_invalid(unfold_with(&chain, &config), &ctx);
    }
    let (_, ctx) = case(Stream::Rates, 0);
    assert!(ok_count > 0, "{ctx} no adversarial rate curve solved");
}

fn dividend_book(rng: &mut Rng, index: usize) -> OptionChain {
    let r = rng.range_f64(0.02, 0.06);
    let times = vec![0.08, 0.22, 0.42, 0.72];
    let mut params = SynthParams {
        r,
        n_strikes: 15,
        half_spread_ticks: 1.0,
        rel_half_spread: 0.002,
        crr_steps: 180,
        ..SynthParams::new(ContractSpec::linear_spot(American), times)
    };
    let mut declarations = Vec::new();
    let mut curve = Vec::new();
    let t = &params.maturities;
    match index % 5 {
        0 => {
            // Keep the ex-date just inside either boundary, including the first window.
            let window = rng.range_usize(0, t.len());
            let start = if window == 0 { 0.0 } else { t[window - 1] };
            let eps = *rng.choose(&[1e-8, 1e-6]);
            let time = if rng.bool_p(0.5) {
                start + eps
            } else {
                t[window] - eps
            };
            let cash = rng.range_f64(0.5, 2.0);
            params.divs.push((time, cash));
            declarations.push(if rng.bool_p(0.5) {
                DeclaredDividend::date_only(time)
            } else {
                DeclaredDividend::cash(time, cash)
            });
        }
        1 => {
            // A wrong cash prior competes with either tight or wide spreads.
            let time = t[1] + rng.range_f64(0.01, 0.99) * (t[2] - t[1]);
            let cash = rng.range_f64(0.6, 1.8);
            params.divs.push((time, cash));
            let multiple = *rng.choose(&[0.1, 5.0]);
            declarations.push(DeclaredDividend::cash(time, cash * multiple));
            if !rng.bool_p(0.6) {
                params.half_spread_ticks = 10.0;
                params.rel_half_spread = 0.02;
            }
        }
        2 => {
            // The book already reflects cancellation of an announced payment.
            let time = t[1] + rng.range_f64(0.1, 0.9) * (t[2] - t[1]);
            declarations.push(DeclaredDividend::cash(time, rng.range_f64(0.5, 2.5)));
        }
        3 => {
            // Shuffle two declarations and supply a shifted discount curve.
            let first = t[0] + rng.range_f64(0.05, 0.95) * (t[1] - t[0]);
            let second = t[2] + rng.range_f64(0.05, 0.95) * (t[3] - t[2]);
            let first_cash = rng.range_f64(0.4, 1.5);
            let second_cash = rng.range_f64(0.4, 1.5);
            params.divs = vec![(first, first_cash), (second, second_cash)];
            let shifted = r + *rng.choose(&[0.04, -0.04]);
            curve = vec![RatePoint::new(0.05, shifted), RatePoint::new(1.0, shifted)];
            declarations.push(DeclaredDividend::cash(
                second,
                second_cash * rng.range_f64(0.8, 1.2),
            ));
            declarations.push(DeclaredDividend::date_only(first));
            rng.shuffle(&mut declarations);
        }
        _ => {
            // A date-only decoy on a book with no payment.
            let time = t[0] + rng.range_f64(0.05, 0.95) * (t[1] - t[0]);
            declarations.push(DeclaredDividend::date_only(time));
        }
    }
    params.base_vol = rng.range_f64(0.18, 0.35);
    params.include_spot_ref = rng.bool_p(0.75);
    let mut chain = build_synthetic_chain(&params, rng).chain;
    chain.declared_dividends = declarations;
    chain.rate_curve = curve;
    chain
}

#[test]
fn adversarial_dividends_preserve_invariants() {
    let config = FitConfig::default();
    let mut ok_count = 0;
    for i in 0..property_case_count(25) {
        let (mut rng, ctx) = case(Stream::Dividends, i);
        let mut chain = dividend_book(&mut rng, i);
        if check_adversarial_fit(&chain, &config, &ctx) {
            ok_count += 1;
        }

        match i % 10 {
            0 => {
                chain.declared_dividends = vec![
                    DeclaredDividend::date_only(0.15),
                    DeclaredDividend::cash(0.20, 0.50),
                ];
            }
            1 => chain.declared_dividends[0].ex_time = 0.80,
            2 => chain.declared_dividends[0].ex_time = chain.expiries[1].maturity + 5e-13,
            3 => chain.declared_dividends[0].ex_time = 1e-9,
            4 => chain.declared_dividends[0].amount = Some(0.0),
            5 => chain.declared_dividends[0].amount = Some(-0.5),
            6 => chain.declared_dividends[0].ex_time = f64::NAN,
            7 => chain.declared_dividends[0].amount = Some(f64::INFINITY),
            8 => chain.spec = ContractSpec::linear_spot(European),
            _ => chain.spec = ContractSpec::linear_futures(American, Upfront),
        }
        assert_invalid(unfold_with(&chain, &config), &ctx);
    }
    let (_, ctx) = case(Stream::Dividends, 0);
    assert!(
        ok_count > 0,
        "{ctx} no adversarial dividend schedule solved"
    );
}
