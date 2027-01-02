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

//! Independent CRR tree reference generator for American spot option chains.

use unfold_core::ContractSpec;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExpiryQuotes;
use unfold_core::OptionChain;
use unfold_core::OptionKind;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;

pub const RATE: f64 = 0.04;
pub const DT: f64 = 1. / 800.;

// Independent CRR tree on the stock net of escrowed cash. At an ex-date
// the holder can exercise either just before or just after the payment.
pub fn spot_book(steps: &[usize], payments: &[(usize, f64)], yield_rate: f64) -> OptionChain {
    spot_book_at_rate(steps, payments, yield_rate, RATE)
}

pub fn spot_book_at_rate(
    steps: &[usize],
    payments: &[(usize, f64)],
    yield_rate: f64,
    rate: f64,
) -> OptionChain {
    spot_book_with_rates(steps, payments, yield_rate, |_, _| rate, |_| 100.)
}

/// Price each tree interval at its continuously compounded forward rate.
pub fn spot_book_with_rates(
    steps: &[usize],
    payments: &[(usize, f64)],
    yield_rate: f64,
    forward_rate: impl Fn(f64, f64) -> f64,
    strike_center: impl Fn(f64) -> f64,
) -> OptionChain {
    spot_book_with_strikes(steps, payments, yield_rate, forward_rate, |t| {
        let center = strike_center(t);
        (-16..=16).step_by(2).map(move |i| center + f64::from(i))
    })
}

/// Use an explicit strike grid to vary the discount leverage of parity pairs.
pub fn spot_book_with_strikes<I: IntoIterator<Item = f64>>(
    steps: &[usize],
    payments: &[(usize, f64)],
    yield_rate: f64,
    forward_rate: impl Fn(f64, f64) -> f64,
    strikes: impl Fn(f64) -> I,
) -> OptionChain {
    spot_book_with_escrow(
        steps,
        payments,
        yield_rate,
        forward_rate,
        strikes,
        |factor, count| factor.powi(count as i32),
    )
}

/// Compound each escrowed payment at its interval rate. The compounding order
/// matters when reproducing quotes from trees that discount one step at a time.
pub fn spot_book_with_escrow<I: IntoIterator<Item = f64>>(
    steps: &[usize],
    payments: &[(usize, f64)],
    yield_rate: f64,
    forward_rate: impl Fn(f64, f64) -> f64,
    strikes: impl Fn(f64) -> I,
    compound: impl Fn(f64, usize) -> f64,
) -> OptionChain {
    let expiry = |&steps: &usize| {
        let subdivisions = 400_usize.div_ceil(steps);
        let n = steps * subdivisions;
        let dt = DT / subdivisions as f64;
        let up = (0.20 * dt.sqrt()).exp();
        let rate = |i: usize, j: usize| forward_rate(i as f64 * dt, j as f64 * dt);
        let rates = (0..n)
            .map(|i| {
                let r = rate(i, i + 1);
                let p = (((r - yield_rate) * dt).exp() - up.recip()) / (up - up.recip());
                ((-r * dt).exp(), p)
            })
            .collect::<Vec<_>>();
        let cash = |i: usize| {
            payments
                .iter()
                .filter(|&&(n, _)| n * subdivisions >= i)
                .map(|&(n, amount)| {
                    let end = n * subdivisions;
                    if i == end {
                        amount
                    } else {
                        amount * compound((-rate(i, end) * dt).exp(), end - i)
                    }
                })
                .sum::<f64>()
        };
        let initial = 100. - cash(0);

        let mut quotes = vec![];
        for k in strikes(steps as f64 * DT) {
            for kind in [Call, Put] {
                let mid = rollback(kind, k, initial, up, n, |i| {
                    let (d, p) = rates.get(i).copied().unwrap_or_default();
                    (d, p, cash(i + usize::from(kind == Put)))
                });
                quotes.push(crate::quote_mid(kind, k, mid, 0.005, 0.));
            }
        }
        ExpiryQuotes::new(steps as f64 * DT, quotes)
    };
    OptionChain::new(
        ContractSpec::linear_spot(American),
        0.01,
        steps.iter().map(expiry).collect(),
    )
}

/// Discount, risk-neutral up probability and escrowed cash at each level.
/// Calls may exercise before a payment and puts immediately after it.
pub fn rollback(
    kind: OptionKind,
    strike: f64,
    initial: f64,
    up: f64,
    steps: usize,
    level: impl Fn(usize) -> (f64, f64, f64),
) -> f64 {
    rollback_from(
        kind,
        strike,
        up,
        steps,
        |i| initial * up.powi(-(i as i32)),
        level,
    )
}

/// Specify the lowest stock node at each level to preserve the tree's
/// rounding convention (powers of the down factor or inverse powers of up).
pub fn rollback_from(
    kind: OptionKind,
    strike: f64,
    up: f64,
    steps: usize,
    lowest: impl Fn(usize) -> f64,
    level: impl Fn(usize) -> (f64, f64, f64),
) -> f64 {
    let sign = if kind == Call { 1. } else { -1. };
    let mut values = vec![0.; steps + 2];
    for i in (0..=steps).rev() {
        let (discount, p, cash) = level(i);
        let mut node = lowest(i);
        for j in 0..=i {
            let hold = discount * ((1. - p) * values[j] + p * values[j + 1]);
            values[j] = hold.max(sign * (node + cash - strike));
            node *= up * up;
        }
    }
    values[0]
}
