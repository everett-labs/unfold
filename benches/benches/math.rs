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
use unfold_math::Pchip;

// Avoid closures inside `#[library_benchmark]` bodies: an uninlined closure's
// symbol contains `___gungraun_wrapper_mod`, which triggers Callgrind's
// `--toggle-collect` a second time and stops measurement mid-benchmark.

#[library_benchmark]
fn norm_cdf() -> [f64; 6] {
    let xs = black_box([-0.5, 0.25, 4.0, 8.0, -4.0, -8.0]);
    let mut out = [0.0; 6];
    for i in 0..xs.len() {
        out[i] = unfold_math::norm_cdf(xs[i]);
    }
    out
}

#[library_benchmark]
fn norm_pdf() -> [f64; 4] {
    let xs = black_box([0.0, 0.75, -4.0, 8.0]);
    let mut out = [0.0; 4];
    for i in 0..xs.len() {
        out[i] = unfold_math::norm_pdf(xs[i]);
    }
    out
}

#[library_benchmark]
#[bench::below([0.25, 1.5, 2.99])]
#[bench::above([3.0, 5.0, 12.0])]
fn erfcx(xs: [f64; 3]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for i in 0..xs.len() {
        out[i] = unfold_math::erfcx(xs[i]);
    }
    out
}

#[library_benchmark]
fn norm_cdf_inv() -> [f64; 5] {
    let ps = black_box([0.35, 0.6, 1e-12, 0.999_999, 1e-310]);
    let mut out = [0.0; 5];
    for i in 0..ps.len() {
        out[i] = unfold_math::norm_cdf_inv(ps[i]);
    }
    out
}

#[library_benchmark]
fn scaled_product() -> [f64; 3] {
    let cases = black_box([
        ([0.2, 0.2, 0.5], 2.0),
        ([1.000_001, 0.999_999, 1.0], 1.0),
        ([1e250, 1e150, 0.5], 1e200),
    ]);
    let mut out = [0.0; 3];
    for i in 0..cases.len() {
        let (factors, divisor) = cases[i];
        out[i] = unfold_math::scaled_product(&factors, &[divisor]);
    }
    out
}

#[library_benchmark]
fn log_ratio() -> [f64; 3] {
    let cases = black_box([(120.0, 100.0), (1.000_000_001, 1.0), (1e250, 1e-250)]);
    let mut out = [0.0; 3];
    for i in 0..cases.len() {
        let (n, d) = cases[i];
        out[i] = unfold_math::log_ratio(n, d);
    }
    out
}

// Expiry in years and cumulative ATM variance.
const CLOCK: [(f64, f64); 12] = [
    (0.02, 0.0010),
    (0.04, 0.0019),
    (0.08, 0.0036),
    (0.12, 0.0052),
    (0.17, 0.0070),
    (0.25, 0.0100),
    (0.33, 0.0131),
    (0.50, 0.0192),
    (0.75, 0.0285),
    (1.00, 0.0386),
    (1.50, 0.0580),
    (2.00, 0.0790),
];

#[library_benchmark]
fn pchip_build() -> Option<Pchip> {
    Pchip::try_new(black_box(CLOCK))
}

fn variance_clock() -> Pchip {
    Pchip::try_new(CLOCK).expect("increasing expiry times")
}

// Borrow the prepared curve so both construction and drop occur outside the measured call.
#[library_benchmark]
#[bench::atm(&variance_clock())]
fn pchip_eval(clock: &Pchip) -> [f64; 4] {
    let ts = black_box([0.03, 0.2, 0.6, 1.25]);
    let mut out = [0.0; 4];
    for i in 0..ts.len() {
        out[i] = clock.eval(ts[i]);
    }
    out
}

const STRIKES: [f64; 16] = [
    86., 88., 90., 92., 94., 96., 98., 100., 102., 104., 106., 108., 110., 112., 114., 116.,
];
const QUOTES: [f64; 16] = [
    0.254, 0.243, 0.239, 0.225, 0.218, 0.216, 0.206, 0.201, 0.198, 0.202, 0.199, 0.204, 0.209,
    0.213, 0.216, 0.221,
];

#[library_benchmark]
fn interp_clamped() -> [f64; 4] {
    let knots = black_box(&STRIKES);
    let values = black_box(&QUOTES);
    let xs = black_box([85.0, 93.5, 101.0, 118.0]);
    let mut out = [0.0; 4];
    for i in 0..xs.len() {
        out[i] = unfold_math::interp_clamped(xs[i], knots, values);
    }
    out
}

#[library_benchmark]
fn monotone_lerp() -> [f64; 16] {
    let values = black_box(&QUOTES);
    let weight = black_box(0.4);
    let mut out = [0.0; 16];
    for i in 0..values.len() {
        out[i] = unfold_math::monotone_lerp(values[i], 0.2, weight);
    }
    out
}

#[library_benchmark]
fn median() -> f64 {
    unfold_math::median(&mut black_box(QUOTES))
}

fn weighted_quotes() -> Vec<(f64, f64)> {
    STRIKES
        .into_iter()
        .zip(QUOTES)
        .map(|(strike, quote)| (quote, 1.0 / (1.0 + (strike - 100.0).abs())))
        .collect()
}

#[library_benchmark(setup = weighted_quotes)]
fn central_half(points: Vec<(f64, f64)>) -> Option<(f64, f64)> {
    unfold_math::central_half(points)
}

library_benchmark_group!(
    name = gaussian,
    benchmarks = [norm_cdf, norm_pdf, erfcx, norm_cdf_inv]
);
library_benchmark_group!(name = arithmetic, benchmarks = [scaled_product, log_ratio]);
library_benchmark_group!(
    name = interpolation,
    benchmarks = [pchip_build, pchip_eval, interp_clamped, monotone_lerp]
);
library_benchmark_group!(name = statistics, benchmarks = [median, central_half]);
main!(library_benchmark_groups = [gaussian, arithmetic, interpolation, statistics]);
