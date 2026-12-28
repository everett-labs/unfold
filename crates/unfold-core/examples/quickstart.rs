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
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpectationOptions;
use unfold_core::ExpiryQuotes;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::Quote;
use unfold_core::unfold;

fn main() -> unfold_core::Result<()> {
    #[rustfmt::skip]
    let quotes = vec![
        Quote::call( 90.0, 10.55, 10.65),  Quote::put( 90.0,  0.65,  0.75),
        Quote::call( 95.0,  6.77,  6.87),  Quote::put( 95.0,  1.82,  1.92),
        Quote::call(100.0,  3.90,  4.00),  Quote::put(100.0,  3.90,  4.00),
        Quote::call(105.0,  1.99,  2.09),  Quote::put(105.0,  6.94,  7.04),
        Quote::call(110.0,  0.89,  0.99),  Quote::put(110.0, 10.79, 10.89),
    ];

    let spec = ContractSpec::linear_spot(European);
    let expiry = ExpiryQuotes::new(90.0 / 365.0, quotes);
    let chain = OptionChain::new(spec, 0.01, vec![expiry]);
    let fit = unfold(&chain)?;

    for expiry in fit.surface.expiries() {
        let f = expiry.forward();
        println!("Forward = {f:.2}");
        if let Some(rate) = expiry.zero_rate() {
            println!("Zero rate = {:.2}%", 100.0 * rate);
        }
        if let Some(iv) = expiry.atm_iv() {
            println!("ATM IV = {:.2}%", 100.0 * iv);
        }

        let k = 102.5;
        let prices = expiry.prices(&[(Call, k), (Put, k)])?;
        println!("Call and put at {k} = {prices:.2?}");
        if let Some(iv) = expiry.iv(k)? {
            println!("IV at {k} = {:.2}%", 100.0 * iv);
        }
        if let Some(variance) = expiry.total_variance(k)? {
            println!("Total variance at {k} = {variance:.5}");
        }
        if let Some(pt) = expiry.smile_at_delta(Call, 0.25)? {
            println!("25D call = K {:.2}, IV {:.2}%", pt.strike, 100.0 * pt.iv);
        }
        if let Some(bg) = expiry.black_greeks(Call, k)? {
            println!(
                "Black call Greeks at {k} = delta {:.4}, gamma {:.4}, vega {:.2}",
                bg.delta, bg.gamma, bg.vega
            );
        }
        let sg = expiry.surface_greeks(Call, k)?;
        println!(
            "Surface call Greeks at {k} = sticky delta {:.4}, gamma {:.4}",
            sg.sticky_moneyness_delta, sg.sticky_moneyness_gamma
        );
        let dg = expiry.dual_greeks(Call, k)?;
        println!(
            "Dual call Greeks at {k} = delta {:.4}, gamma {:.4}",
            dg.delta, dg.gamma
        );
        let mf = expiry.model_free_variance()?;
        println!("Model-free vol = {:.2}%", 100.0 * mf.vol());
        if let Some(share) = mf.tail_share() {
            println!("Tail share = {:.2}%", 100.0 * share);
        }

        let dist = expiry.distribution();
        println!("Density at the forward = {:.4}", dist.density(f));
        println!("P(S_T <= 90) = {:.2}%", 100.0 * dist.cdf(90.0));
        println!("P(S_T > {k}) = {:.2}%", 100.0 * dist.prob_above(k));
        let central = dist.normalized().prob_between(0.9, 1.1);
        println!("P(0.9 F < S_T <= 1.1 F) = {:.2}%", 100.0 * central);
        if let Some(median) = dist.quantile(0.50) {
            println!("Median = {median:.2}");
        }
        if let Some(mode) = dist.mode()? {
            println!("Mode = {mode:.2}");
        }
        let downside = dist.condition(..=90.0)?.mean()?;
        println!("Mean given S_T <= 90 = {downside:.2}");
        let call_payoff = dist.expectation(|s| (s - k).max(0.0))?;
        println!("Undiscounted {k} call payoff = {call_payoff:.2}");
        let opts = ExpectationOptions {
            breaks: &[100.0, 105.0],
            ..Default::default()
        };
        let spread = |s: f64| (s - 100.0).clamp(0.0, 5.0);
        let spread = dist.expectation_with(opts, spread)?;
        println!("Undiscounted 100/105 call spread = {:.2}", spread.value);
    }

    let short = fit.surface.interpolate_expiry(45.0 / 365.0)?;
    println!("45-day forward = {:.2}", short.forward());
    if let Some(pt) = short.smile_at_delta(Call, 0.25)? {
        println!(
            "45-day 25D call = K {:.2}, IV {:.2}%",
            pt.strike,
            100.0 * pt.iv
        );
    }
    println!(
        "45-day model-free vol = {:.2}%",
        100.0 * short.model_free_variance()?.vol()
    );
    Ok(())
}
