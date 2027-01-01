// Copyright 2027 Everett Labs Developers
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

//! Crate-internal test helpers shared across unit test modules.

use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::ir::carry::CarryCurve;
use crate::ir::carry::CarrySource;
use crate::ir::contract::ContractSpec;
use crate::ir::contract::ExerciseStyle::American;
use crate::ir::contract::OptionKind;
use crate::ir::contract::OptionKind::Call;
use crate::ir::contract::OptionKind::Put;
use crate::ir::contract::ResolvedQuoteSelection;
use crate::ir::input::ExpiryQuotes;
use crate::ir::input::OptionChain;
use crate::ir::input::Quote;
use crate::snapshot::SnapshotExpiry;
use crate::support::error::Result;

pub(crate) fn load_fixture(name: &str) -> OptionChain {
    #[derive(Deserialize)]
    struct Fixture {
        input: OptionChain,
    }

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(format!("{name}.json"));
    let data = fs::read(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    serde_json::from_slice::<Fixture>(&data)
        .unwrap_or_else(|e| panic!("parse {path:?}: {e}"))
        .input
}

pub(crate) struct CrrMarket<'a> {
    pub spot: f64,
    pub rate: f64,
    pub yield_rate: f64,
    pub sigma: f64,
    pub cash: &'a [(f64, f64)],
}

impl CrrMarket<'_> {
    pub fn expiries(
        &self,
        times: &[f64],
        strikes: impl Iterator<Item = f64> + Clone,
        half: f64,
        wing: f64,
    ) -> Vec<ExpiryQuotes> {
        times
            .iter()
            .map(|&t| {
                let mut quotes = vec![];
                for k in strikes.clone() {
                    for (kind, quote) in
                        [(Call, Quote::call as fn(_, _, _) -> _), (Put, Quote::put)]
                    {
                        let v = self.price(kind, k, t);
                        quotes.push(if v > half {
                            quote(k, v - half, v + half)
                        } else {
                            Quote::ask_only(kind, k, v + wing)
                        });
                    }
                }
                ExpiryQuotes::new(t, quotes)
            })
            .collect()
    }

    // Recombining CRR tree on spot less the escrowed cash. Restore the
    // remaining cash before exercise, including at the ex-date node.
    pub fn price(&self, kind: OptionKind, k: f64, t: f64) -> f64 {
        let n = 600;
        let dt = t / n as f64;
        let u = (self.sigma * dt.sqrt()).exp();
        let d = 1. / u;
        let p = (((self.rate - self.yield_rate) * dt).exp() - d) / (u - d);
        let discount = (-self.rate * dt).exp();
        let cash = |i: usize| {
            let time = i as f64 * dt;
            self.cash
                .iter()
                .filter(|&&(ex, _)| ex <= t && ex + dt * 0.5 >= time)
                .map(|&(ex, v)| v * (-self.rate * (ex - time)).exp())
                .sum::<f64>()
        };
        let start = self.spot - cash(0);
        let mut values = vec![0.; n + 2];
        for i in (0..=n).rev() {
            let mut s = start * d.powi(i as i32);
            let remaining = cash(i);
            for l in 0..=i {
                let exercise = match kind {
                    Call => s + remaining - k,
                    Put => k - s - remaining,
                };
                let continuation = discount * (p * values[l + 1] + (1. - p) * values[l]);
                values[l] = exercise.max(continuation);
                s *= u / d;
            }
        }
        values[0]
    }
}

pub(crate) fn american_spot_chain_at_rate(
    times: &[f64],
    q: f64,
    cash: &[(f64, f64)],
    rate: f64,
) -> OptionChain {
    let market = CrrMarket {
        spot: 100.,
        rate,
        yield_rate: q,
        sigma: 0.2,
        cash,
    };
    let strikes = (88..=112).step_by(2).map(f64::from);
    let expiries = market.expiries(times, strikes, 0.005, 0.01);
    let mut input = OptionChain::new(ContractSpec::linear_spot(American), 0.01, expiries);
    input.spot_ref = Some(market.spot);
    input
}

pub(crate) type CarryRow = SnapshotExpiry<'static>;

pub(crate) fn carry_row(
    t: f64,
    f: f64,
    d: f64,
    payment_pv: Option<f64>,
    ex_time: Option<f64>,
) -> CarryRow {
    SnapshotExpiry {
        maturity: t,
        label: None,
        delivery: None,
        quote_selection: ResolvedQuoteSelection::All,
        forward: f,
        prepaid_forward: Some(f * d),
        discount_factor: Some(d),
        dividend_pv_step: payment_pv,
        dividend_ex_time: ex_time,
        source: CarrySource::JointFit {
            parity_pairs: 1,
            public_forward_weight: None,
        },
    }
}

pub(crate) fn test_carry(
    spec: ContractSpec,
    spot: Option<f64>,
    rows: &[CarryRow],
) -> Result<CarryCurve> {
    CarryCurve::from_snapshot(spec, spot, rows)
}
