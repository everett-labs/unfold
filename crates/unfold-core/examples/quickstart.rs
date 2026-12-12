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

use unfold_core::ContractSpec;
use unfold_core::ExerciseStyle;
use unfold_core::ExpiryQuotes;
use unfold_core::OptionChain;
use unfold_core::Quote;
use unfold_core::unfold;

fn main() -> unfold_core::Result<()> {
    let quotes = vec![
        Quote::call(90.0, 10.55, 10.65),
        Quote::put(90.0, 0.65, 0.75),
        Quote::call(95.0, 6.77, 6.87),
        Quote::put(95.0, 1.82, 1.92),
        Quote::call(100.0, 3.90, 4.00),
        Quote::put(100.0, 3.90, 4.00),
        Quote::call(105.0, 1.99, 2.09),
        Quote::put(105.0, 6.94, 7.04),
        Quote::call(110.0, 0.89, 0.99),
        Quote::put(110.0, 10.79, 10.89),
    ];

    let spec = ContractSpec::linear_spot(ExerciseStyle::European);
    let tick_size = 0.01;
    let expiry = ExpiryQuotes::new(0.25, quotes);
    let chain = OptionChain::new(spec, tick_size, vec![expiry]);
    let out = unfold(&chain)?;

    for (i, expiry) in out.surface.expiries().enumerate() {
        let f = expiry.forward();
        let iv = expiry.atm_iv();
        let density = out.surface.density_at_strike_scalar(i, f);
        println!("forward={f:.2}, iv={iv:.4?}, density={density:.4}");
    }
    Ok(())
}
