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

use std::hint::black_box;

use gungraun::library_benchmark;
use gungraun::library_benchmark_group;
use gungraun::main;
use unfold_pricing::BlackInversion;
use unfold_pricing::OptionKind;
use unfold_pricing::american::CashDividend;
use unfold_pricing::american::DividendSpec;
use unfold_pricing::american::DriftModel;
use unfold_pricing::american::ExerciseFloor;
use unfold_pricing::american::ExerciseTree;
use unfold_pricing::american::SpotKnot;
use unfold_pricing::american::Tangent;
use unfold_pricing::american::TangentPrice;
use unfold_pricing::american::TreeInputs;
use unfold_pricing::american::TreePrices;
use unfold_pricing::american::TreeSchedule;

// Avoid closures inside `#[library_benchmark]` bodies: an uninlined closure's
// symbol contains `___gungraun_wrapper_mod`, which triggers Callgrind's
// `--toggle-collect` a second time and stops measurement mid-benchmark.

#[library_benchmark]
fn black_price() -> [f64; 3] {
    let (forward, maturity, sigma, discount) = black_box((100.0, 1.0, 0.2, 0.96));
    let quotes = black_box([
        (OptionKind::Call, 100.0),
        (OptionKind::Put, 75.0),
        (OptionKind::Call, 135.0),
    ]);
    let mut out = [0.0; 3];
    for i in 0..quotes.len() {
        let (kind, strike) = quotes[i];
        out[i] = unfold_pricing::black_price(kind, forward, strike, maturity, sigma, discount);
    }
    out
}

#[library_benchmark]
fn black_forward_delta() -> [f64; 3] {
    let s = black_box(0.2);
    let cases = black_box([
        (OptionKind::Call, 1.0),
        (OptionKind::Put, 0.75),
        (OptionKind::Call, 1.35),
    ]);
    let mut out = [0.0; 3];
    for i in 0..cases.len() {
        let (kind, x) = cases[i];
        out[i] = unfold_pricing::black_forward_delta(kind, x, s);
    }
    out
}

#[library_benchmark]
#[bench::ordinary([(1.0, 0.08), (1.25, 0.015)])]
#[bench::tiny([(0.5, 1e-18), (2.0, 1e-22)])]
fn implied_s_from_time_value(quotes: [(f64, f64); 2]) -> [f64; 2] {
    let mut out = [0.0; 2];
    for i in 0..quotes.len() {
        let (x, premium) = quotes[i];
        out[i] = BlackInversion::from_time_value(x, premium).width();
    }
    out
}

const STEPS: usize = 64;
const UNDERLYING: f64 = 100.0;
const MATURITY: f64 = 0.75;
const TIMES: [f64; 4] = [0.0, 0.25, 0.5, MATURITY];
const RATE: f64 = 0.04;
const STRIKE: f64 = 105.0;
const SIGMA: f64 = 0.25;
const KIND: OptionKind = OptionKind::Put;

// Each quarterly expiry closes one payment window. Adding the payments back
// leaves a flat prepaid spot curve (zero continuous yield).
const DIVIDENDS: [(f64, f64); 3] = [(0.16, 0.65), (0.41, 0.70), (0.66, 0.75)];

fn schedule() -> TreeSchedule<'static> {
    TreeSchedule {
        times: &TIMES,
        spot: UNDERLYING,
        max_prepaid: UNDERLYING,
        log_discounts: TIMES.map(|t| -RATE * t).to_vec(),
        log_prepaid: vec![0.0; TIMES.len()],
    }
}

fn spot_forward(curve: &TreeSchedule<'_>, expiry: f64) -> f64 {
    let pv: f64 = DIVIDENDS
        .into_iter()
        .filter(|&(time, _)| time < expiry)
        .map(|(time, cash)| cash * curve.discount(time))
        .sum();
    (UNDERLYING - pv) / curve.discount(expiry)
}

fn spot_tree(curve: &TreeSchedule<'_>, refined: bool) -> ExerciseTree {
    let inputs = TreeInputs {
        underlying: UNDERLYING,
        forward: spot_forward(curve, MATURITY),
        maturity: MATURITY,
        rate: RATE,
        yield_rate: 0.0,
        dividends: DIVIDENDS
            .into_iter()
            .map(|(time, amount)| CashDividend { time, amount })
            .collect(),
        drift: DriftModel::Spot(curve),
        variance_clock: None,
        min_steps: STEPS,
    };
    let tree = if refined {
        inputs.prepare_refined()
    } else {
        inputs.prepare()
    };
    tree.with_floor(ExerciseFloor {
        underlying: UNDERLYING,
        earlier: TIMES[1..TIMES.len() - 1]
            .iter()
            .map(|&t| (spot_forward(curve, t), curve.discount(t)))
            .collect(),
    })
}

fn spot_tangent() -> Tangent {
    let curve = schedule();
    let tree = spot_tree(&curve, false);
    let expiries = &TIMES[1..];
    let knots = expiries
        .iter()
        .map(|&t| SpotKnot {
            discount: curve.discount(t),
            forward: spot_forward(&curve, t),
            unfloored_prepaid: Some(UNDERLYING),
            published: true,
        })
        .collect();
    let dividends = DIVIDENDS
        .into_iter()
        .zip(expiries)
        .map(|((time, cash), &latest)| DividendSpec { time, cash, latest });
    Tangent::spot(tree, expiries.len() - 1, &curve, knots, dividends)
}

fn futures_tangent_inputs() -> (ExerciseTree, TreeSchedule<'static>) {
    let curve = schedule();
    let tree = TreeInputs {
        underlying: UNDERLYING,
        forward: UNDERLYING,
        maturity: MATURITY,
        rate: RATE,
        yield_rate: RATE,
        dividends: Vec::new(),
        drift: DriftModel::Futures {
            discount_schedule: Some(&curve),
        },
        variance_clock: None,
        min_steps: STEPS,
    }
    .prepare()
    .with_floor(ExerciseFloor {
        underlying: UNDERLYING,
        earlier: TIMES[1..TIMES.len() - 1]
            .iter()
            .map(|&t| (UNDERLYING, curve.discount(t)))
            .collect(),
    });
    (tree, curve)
}

fn futures_tangent() -> Tangent {
    let (tree, curve) = futures_tangent_inputs();
    Tangent::futures(tree, Some(&curve), curve.discount(MATURITY))
}

fn tangent_quote(tangent: Tangent) -> (Tangent, f64) {
    let tree = tangent.tree();
    let european = unfold_pricing::black_price(
        KIND,
        tree.forward(),
        STRIKE,
        MATURITY,
        SIGMA,
        tree.discount(),
    );
    (tangent, european)
}

// Gungraun evaluates arguments before measurement. Borrowing the prepared
// trees also keeps lattice destruction out of the instruction counts.
#[library_benchmark]
#[bench::uniform(&spot_tree(&schedule(), false))]
#[bench::refined(&spot_tree(&schedule(), true))]
fn exercise_tree_price(tree: &ExerciseTree) -> TreePrices {
    tree.price(black_box(KIND), black_box(STRIKE), black_box(SIGMA))
}

// Drop the built tangent and schedule in teardown so destruction stays outside
// the measured lattice-construction count.
#[library_benchmark(setup = futures_tangent_inputs, teardown = drop)]
fn futures_tangent_build(
    (tree, curve): (ExerciseTree, TreeSchedule<'static>),
) -> (Tangent, TreeSchedule<'static>) {
    let discount = curve.discount(MATURITY);
    let tangent = Tangent::futures(tree, Some(&curve), discount);
    (tangent, curve)
}

#[library_benchmark]
#[bench::scheduled_futures(&tangent_quote(futures_tangent()))]
#[bench::spot_dividends(&tangent_quote(spot_tangent()))]
fn tangent_price(quote: &(Tangent, f64)) -> TangentPrice {
    quote
        .0
        .price(
            black_box(KIND),
            black_box(STRIKE),
            black_box(SIGMA),
            quote.1,
        )
        .expect("64-step trace fits")
}

library_benchmark_group!(
    name = black,
    benchmarks = [black_price, black_forward_delta, implied_s_from_time_value]
);
library_benchmark_group!(
    name = american,
    benchmarks = [exercise_tree_price, futures_tangent_build, tangent_price]
);
main!(library_benchmark_groups = [black, american]);
