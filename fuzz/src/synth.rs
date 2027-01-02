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

use arbitrary::Result;
use arbitrary::Unstructured;
use unfold_core::ContractSpec;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::OptionKind;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;

pub const SPECS: [ContractSpec; 7] = [
    ContractSpec::linear_spot(European),
    ContractSpec::linear_spot(American),
    ContractSpec::linear_futures(European, Upfront),
    ContractSpec::linear_futures(American, Upfront),
    ContractSpec::linear_futures(European, FuturesStyle),
    ContractSpec::linear_futures(American, FuturesStyle),
    ContractSpec::inverse_spot(),
];

pub fn arb_spec(u: &mut Unstructured<'_>) -> Result<ContractSpec> {
    Ok(*u.choose(&SPECS)?)
}

pub fn arb_f64(u: &mut Unstructured<'_>, scale: f64) -> Result<f64> {
    Ok(match u.int_in_range(0..=11)? {
        0 => f64::from_bits(u.arbitrary()?),
        1 => 0.0,
        2 => -0.0,
        3 => f64::NAN,
        4 => f64::INFINITY,
        5 => 1e-309,
        6 => 1e150,
        _ => scale * (f64::from(u.arbitrary::<i16>()?) / 1000.0).exp(),
    })
}

// Approximate the Gaussian tail directly to retain small out-of-the-money premiums.
pub fn norm_cdf(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.2316419 * z);
    let poly = t
        * (0.319381530
            + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    let tail = 0.3989422804014327 * (-0.5 * z * z).exp() * poly;
    if x < 0.0 { tail } else { 1.0 - tail }
}

fn sign(kind: OptionKind) -> f64 {
    match kind {
        OptionKind::Call => 1.0,
        OptionKind::Put => -1.0,
    }
}

/// Undiscounted Black-76 premium.
pub fn black76(kind: OptionKind, f: f64, k: f64, t: f64, vol: f64) -> f64 {
    let side = sign(kind);
    let intrinsic = (side * (f - k)).max(0.0);
    let width = vol * t.sqrt();
    if width <= 0.0 || k <= 0.0 || f <= 0.0 {
        return intrinsic;
    }
    let d = (f / k).ln() / width + 0.5 * width;
    intrinsic.max(side * (f * norm_cdf(side * d) - k * norm_cdf(side * (d - width))))
}

pub struct Market<'a> {
    pub spec: ContractSpec,
    pub spot: f64,
    pub forward: f64,
    pub maturity: f64,
    pub rate: f64,
    pub yield_rate: f64,
    pub dividends: &'a [(f64, f64)],
}

impl Market<'_> {
    /// The tree evolves the ex-dividend asset. Add remaining cash back at each exercise date.
    pub fn crr_american(&self, kind: OptionKind, strike: f64, vol: f64) -> f64 {
        const N: usize = 48;
        let dt = self.maturity / N as f64;
        let discount = (-self.rate * dt).exp();
        let up = (vol * dt.sqrt()).exp();
        let down = up.recip();
        let escrow = |time: f64| {
            self.dividends
                .iter()
                .filter(|&&(ex, _)| time < ex && ex <= self.maturity)
                .map(|&(ex, amount)| amount * (-self.rate * (ex - time)).exp())
                .sum::<f64>()
        };
        let (initial, growth) = if self.spec.is_futures() {
            (self.forward, 1.0)
        } else {
            (
                self.spot - escrow(0.0),
                ((self.rate - self.yield_rate) * dt).exp(),
            )
        };
        let probability = ((growth - down) / (up - down)).clamp(0.0, 1.0);
        let mut values = [0.0; N + 2];
        for step in (0..=N).rev() {
            let cash = escrow(step as f64 * dt);
            let mut asset = initial * down.powi(step as i32);
            for i in 0..=step {
                let hold =
                    discount * ((1.0 - probability) * values[i] + probability * values[i + 1]);
                values[i] = hold.max(sign(kind) * (asset + cash - strike));
                asset *= up * up;
            }
        }
        values[0]
    }

    pub fn premium(&self, kind: OptionKind, strike: f64, vol: f64) -> f64 {
        let price = black76(kind, self.forward, strike, self.maturity, vol);
        if self.spec.is_inverse() {
            return price / self.forward;
        }
        if self.spec.is_futures_style_margin() {
            return price;
        }
        let euro = price * (-self.rate * self.maturity).exp();
        if self.spec.is_american() {
            euro.max(self.crr_american(kind, strike, vol))
        } else {
            euro
        }
    }
}
