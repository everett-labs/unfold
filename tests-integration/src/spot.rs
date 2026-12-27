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
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::Quote;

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
    let expiry = |&steps: &usize| {
        let subdivisions = 400_usize.div_ceil(steps);
        let n = steps * subdivisions;
        let dt = DT / subdivisions as f64;
        let up = (0.20 * dt.sqrt()).exp();
        let discount = (-rate * dt).exp();
        let p = (((rate - yield_rate) * dt).exp() - up.recip()) / (up - up.recip());
        let cash = |i: usize| {
            payments
                .iter()
                .filter(|&&(n, _)| n * subdivisions >= i)
                .map(|&(n, amount)| amount * discount.powi((n * subdivisions - i) as i32))
                .sum::<f64>()
        };
        let initial = 100. - cash(0);

        let mut quotes = vec![];
        for k in (84..=116).step_by(2).map(f64::from) {
            for (kind, sign) in [(Call, 1.), (Put, -1.)] {
                let mut values = vec![0.; n + 2];
                for i in (0..=n).rev() {
                    let mut node = initial * up.powi(-(i as i32));
                    let escrow = cash(i + usize::from(kind == Put));
                    for j in 0..=i {
                        let hold = discount * ((1. - p) * values[j] + p * values[j + 1]);
                        values[j] = hold.max(sign * (node + escrow - k));
                        node *= up * up;
                    }
                }
                let mut quote = Quote::ask_only(kind, k, values[0] + 0.005);
                quote.bid = (values[0] > 0.005).then_some(values[0] - 0.005);
                quotes.push(quote);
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
