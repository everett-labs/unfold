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

//! Check independent identities on the same fitted nodes, blend and short-end contraction.

use std::f64::consts::SQRT_2;

use serde_json::Value;
use serde_json::json;
use tests_integration::harness::Rng;
use tests_integration::harness::Stream;
use tests_integration::harness::SynthParams;
use tests_integration::harness::assert_invalid;
use tests_integration::harness::black76;
use tests_integration::harness::build_synthetic_chain;
use tests_integration::harness::checked;
use unfold_core::ContractSpec;
use unfold_core::DeltaBasis;
use unfold_core::DeltaBasis::DiscountedForward;
use unfold_core::DeltaBasis::Forward;
use unfold_core::DeltaBasis::Spot;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpectationOptions;
use unfold_core::Expiry;
use unfold_core::InterpolatedExpiry;
use unfold_core::OptionKind;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Surface;
use unfold_core::unfold;

use crate::case;
use crate::property_case_count;

#[track_caller]
fn close(a: f64, b: f64, tol: f64, ctx: &str) {
    assert!((a - b).abs() <= tol, "{ctx} {a} vs {b} tolerance={tol}");
}

fn surface(i: usize, rng: &mut Rng, ctx: &str) -> Surface {
    let specs = [
        ContractSpec::linear_spot(European),
        ContractSpec::inverse_spot(),
        ContractSpec::linear_futures(American, Upfront),
        ContractSpec::linear_futures(European, FuturesStyle),
        ContractSpec::linear_spot(American),
        ContractSpec::linear_futures(European, Upfront),
        ContractSpec::linear_futures(American, FuturesStyle),
    ];
    let spec = specs[i % specs.len()];
    let spot = rng.range_f64(65., 160.);
    let params = SynthParams {
        spot,
        base_vol: rng.range_f64(0.22, 0.38),
        r: rng.range_f64(0.015, 0.065),
        deliveries: vec![Some("A".into()); 2],
        delivery_forwards: vec![spot; 2],
        ..SynthParams::new(
            spec,
            vec![rng.range_f64(0.18, 0.3), rng.range_f64(0.55, 0.9)],
        )
    };
    let chain = build_synthetic_chain(&params, rng).chain;
    checked(unfold(&chain), ctx).surface
}

fn maturities(s: &Surface, rng: &mut Rng, ctx: &str) -> Vec<f64> {
    let mut times = s.maturities().to_vec();
    let first = times[0];
    times.push(rng.range_f64(first * 1.1, times[1] * 0.9));
    let short = first * rng.range_f64(0.4, 0.8);
    if s.spec().is_futures() {
        assert_invalid(s.interpolate_expiry(short), ctx);
    } else {
        times.push(short);
    }
    times
}

// Scale the snapshot in exact binary units to isolate integration from refitting.
fn scaled(s: &Surface, factor: f64, ctx: &str) -> Surface {
    let mut wire = checked(serde_json::to_value(s.to_snapshot()), ctx);
    let scale = |v: &mut Value| {
        if let Some(x) = v.as_f64() {
            *v = json!(factor * x);
        }
    };
    scale(&mut wire["spot"]);
    for row in wire["expiries"].as_array_mut().expect(ctx) {
        for field in ["forward", "prepaid_forward", "dividend_pv_step"] {
            scale(&mut row[field]);
        }
        for bound in row["quoted_strike_range"].as_array_mut().expect(ctx) {
            scale(bound);
        }
    }
    checked(
        Surface::from_snapshot(checked(serde_json::from_value(wire), ctx)),
        ctx,
    )
}

fn premium_unit(s: &Surface, e: InterpolatedExpiry<'_>) -> f64 {
    if s.spec().is_inverse() {
        1.
    } else {
        e.prepaid_forward().unwrap_or(e.forward())
    }
}

fn probabilities(s: &Surface, e: InterpolatedExpiry<'_>, ctx: &str) {
    let f = e.forward();
    let d = e.distribution();
    let x = d.normalized();
    close(checked(x.mean(), ctx), 1., 1e-6, ctx);
    let a = d.quantile(0.08).expect(ctx);
    let b = d.quantile(0.92).expect(ctx);
    let nested = checked(checked(d.condition(a..), ctx).condition(..b), ctx);
    let single = checked(d.condition(a..b), ctx);
    for p in [0.1, 0.3, 0.5, 0.7, 0.9] {
        let k = d.quantile(p).expect(ctx);
        let y = (k / f).ln();
        close(d.cdf(k), p, 1e-11, ctx);
        close(d.cdf(k) + d.prob_above(k), 1., 1e-12, ctx);
        close(d.log_returns().density(y), k * d.density(k), 1e-10, ctx);
        close(nested.cdf(k), single.cdf(k), 1e-12, ctx);
        close(nested.density(k), single.density(k), 1e-12, ctx);
        close(
            nested.quantile(p).expect(ctx),
            single.quantile(p).expect(ctx),
            1e-12 * f,
            ctx,
        );
    }
    for ratio in [0.967, 1.043] {
        let cuts = [ratio];
        let opts = ExpectationOptions::with_breaks(&cuts);
        let above = checked(x.expectation_with(opts, |v| f64::from(v > ratio)), ctx);
        let below = checked(x.expectation_with(opts, |v| f64::from(v <= ratio)), ctx);
        close(above.value, d.prob_above(ratio * f), 1e-10, ctx);
        close(below.value, d.cdf(ratio * f), 1e-10, ctx);
        let payoff = checked(x.expectation_with(opts, |v| (v - ratio).max(0.)), ctx);
        let call = checked(e.european_price(Call, ratio * f), ctx);
        // Distribution renormalizes density, while the fitted price keeps solver residuals.
        close(payoff.value, call / premium_unit(s, e), 1e-6, ctx);
    }
}

#[test]
fn distribution_expectation_and_variance_coherence() {
    for i in 0..property_case_count(16) {
        let (mut rng, ctx) = case(Stream::Distribution, i);
        let s = surface(i, &mut rng, &ctx);
        let factor = *rng.choose(&[0.125, 8., 64.]);
        let other = scaled(&s, factor, &ctx);
        for (j, t) in maturities(&s, &mut rng, &ctx).into_iter().enumerate() {
            let ctx = &format!("{ctx} {:?} t={t}", s.spec());
            let e = checked(s.interpolate_expiry(t), ctx);
            probabilities(&s, e, ctx);
            let full = checked(e.model_free_variance(), ctx);
            let expected = checked(
                e.distribution()
                    .normalized()
                    .expectation(|x| x - 1. - x.ln()),
                ctx,
            );
            close(t * full.variance, 2. * expected, 1e-10, ctx);
            if let Some(node) = s.expiry(j) {
                assert_eq!(node.maturity(), t, "{ctx}");
                assert_eq!(checked(node.model_free_variance(), ctx), full, "{ctx}");
                let parts = full.breakdown.expect(ctx);
                close(
                    parts.left_tail + parts.quoted + parts.right_tail,
                    full.variance,
                    1e-12,
                    ctx,
                );
                let (lo, hi) = node.quoted_strike_range().expect(ctx);
                close(
                    parts.left_tail,
                    checked(node.model_free_variance_in(..lo), ctx),
                    1e-12,
                    ctx,
                );
                close(
                    parts.right_tail,
                    checked(node.model_free_variance_in(hi..), ctx),
                    1e-12,
                    ctx,
                );
                close(
                    parts.quoted,
                    checked(node.model_free_variance_in(lo..hi), ctx),
                    1e-12,
                    ctx,
                );
            } else {
                assert!(full.breakdown.is_none(), "{ctx}");
            }
            let scaled = checked(other.interpolate_expiry(t), ctx);
            close(scaled.forward() / factor, e.forward(), 1e-12, ctx);
            close(
                checked(scaled.model_free_variance(), ctx).variance,
                full.variance,
                1e-12,
                ctx,
            );
            let mut cuts = [0.; 4].map(|_| rng.range_f64(0.65, 1.4) * e.forward());
            cuts.sort_by(f64::total_cmp);
            let mut lower = 0.;
            let mut sum = 0.;
            for upper in cuts {
                let part = checked(e.model_free_variance_in(lower..upper), ctx);
                assert!(part >= 0., "{ctx} part={part}");
                close(
                    part,
                    checked(
                        scaled.model_free_variance_in(factor * lower..factor * upper),
                        ctx,
                    ),
                    1e-12,
                    ctx,
                );
                sum += part;
                lower = upper;
            }
            sum += checked(e.model_free_variance_in(lower..), ctx);
            close(sum, full.variance, 1e-11, ctx);
        }
    }
}

// Include both knot grids for blends. Under contraction every ratio x maps
// to x^s / E[X^s], including the two wing joins.
fn interior_strikes(s: &Surface, e: InterpolatedExpiry<'_>, ctx: &str) -> [f64; 2] {
    let wire = checked(serde_json::to_value(s.to_snapshot()), ctx);
    let exponent = (e.maturity() / s.maturities()[0]).sqrt().min(1.);
    let center = if exponent < 1. {
        let first = s.expiry(0).expect(ctx).distribution().normalized();
        checked(first.expectation(|x| x.powf(exponent)), ctx)
    } else {
        1.
    };
    let mut knots = vec![0.96, 0.99, 1.01, 1.04];
    for row in wire["expiries"].as_array().expect(ctx) {
        for knot in row["breakpoints"].as_array().expect(ctx) {
            knots.push(knot.as_f64().expect(ctx).powf(exponent) / center);
        }
    }
    knots.sort_by(f64::total_cmp);
    // Central, liquid strikes on either side of the forward. The widest
    // span leaves room for both additive and reciprocal two-step bumps.
    [(0.96, 0.99), (1.01, 1.04)].map(|(lo, hi)| {
        let span = knots
            .windows(2)
            .filter(|w| w[0] >= lo && w[1] <= hi)
            .max_by(|a, b| (a[1] - a[0]).total_cmp(&(b[1] - b[0])))
            .expect(ctx);
        assert!(span[1] - span[0] > 5. * STEP, "{ctx} {span:?}");
        e.forward() * span[0].midpoint(span[1])
    })
}

const STEP: f64 = 0.0002;

fn five_point(x: f64, h: f64, price: impl Fn(f64) -> f64) -> (f64, f64) {
    let [a, b, c, d, e] = [-2., -1., 0., 1., 2.].map(|i| price(x + i * h));
    let slope = (8. * (d - b) - (e - a)) / (12. * h);
    let curvature = (16. * ((b - c) + (d - c)) - ((a - c) + (e - c))) / (12. * h * h);
    (slope, curvature)
}

struct Probe<'a> {
    expiry: InterpolatedExpiry<'a>,
    node: Option<Expiry<'a>>,
    kind: OptionKind,
    strike: f64,
    iv: f64,
    unit: f64,
    ctx: &'a str,
}

impl Probe<'_> {
    fn check_dual(&self) {
        let e = self.expiry;
        let f = e.forward();
        let g = checked(e.dual_greeks(self.kind, self.strike), self.ctx);
        if let Some(node) = self.node {
            assert_eq!(
                checked(node.dual_greeks(self.kind, self.strike), self.ctx),
                g,
                "{}",
                self.ctx
            );
        }
        let (slope, curvature) = five_point(self.strike, STEP * f, |k| {
            checked(e.european_price(self.kind, k), self.ctx)
        });
        close(g.delta, slope, 1e-8 * self.unit / f, self.ctx);
        close(g.gamma, curvature, 2e-6 * self.unit / (f * f), self.ctx);
    }

    fn check_basis(&self, s: &Surface, basis: DeltaBasis) {
        let e = self.expiry;
        let (f, t, k, kind) = (e.forward(), e.maturity(), self.strike, self.kind);
        let ctx = &format!("{} {kind:?} K={k} {basis:?}", self.ctx);
        let spec = s.spec();
        if (basis != Forward && spec.is_inverse()) || (basis == Spot && spec.is_futures()) {
            let signed = if kind == Call { 0.4 } else { -0.4 };
            assert_invalid(e.smile_at_delta_with(kind, signed, basis), ctx);
            assert_invalid(e.black_greeks_with(kind, k, basis), ctx);
            assert_invalid(e.surface_greeks_with(kind, k, basis), ctx);
            return;
        }
        let d = if basis == Forward || spec.is_futures_style_margin() {
            1.
        } else {
            e.discount_factor().expect(ctx)
        };
        let u = if basis == Spot {
            s.carry().spot().expect(ctx)
        } else {
            f
        };
        let m = d * f / u;
        let sign = if kind == Call { 1. } else { -1. };
        let delta = |strike: f64, iv: f64| {
            let vol = iv * t.sqrt();
            let d1 = (f / strike).ln() / vol + vol / 2.;
            sign * m * 0.5 * libm::erfc(-sign * d1 / SQRT_2)
        };
        let target = delta(k, self.iv);
        // These nearly flat smiles have interior, well-conditioned roots.
        let point = checked(e.smile_at_delta_with(kind, target, basis), ctx).expect(ctx);
        assert_eq!(point.basis, basis, "{ctx}");
        close(point.delta, target, 1e-9, ctx);
        close(point.delta, delta(point.strike, point.iv), 1e-13, ctx);
        close(point.strike, k, 1e-8 * f, ctx);
        close(point.iv, self.iv, 1e-8, ctx);
        for invalid in [0., -target, sign * 1.1 * m] {
            assert_invalid(e.smile_at_delta_with(kind, invalid, basis), ctx);
        }

        let g = checked(e.black_greeks_with(kind, k, basis), ctx).expect(ctx);
        assert_eq!((g.iv, g.basis), (self.iv, basis), "{ctx}");
        // Hold continuous carry rates fixed when time moves. Forward basis
        // values are undiscounted, even on a coin-settled contract.
        let price = |level: f64, vol: f64, time: f64| {
            let forward = level * (f / u).powf(time / t);
            black76(kind, forward, k, d.powf(time / t), vol * time.sqrt())
        };
        let v = self.iv;
        let derivatives = |vol| five_point(u, STEP * u, |level| price(level, vol, t));
        let (slope, gamma) = derivatives(v);
        let (vega, volga) = five_point(v, 0.001 * v, |vol| price(u, vol, t));
        let vanna = five_point(v, 0.001 * v, |vol| derivatives(vol).0).0;
        let theta = -five_point(t, 0.001 * t, |time| price(u, v, time)).0;
        close(g.delta, slope, 1e-8, ctx);
        close(
            g.premium_adjusted_delta,
            slope - price(u, v, t) / u,
            1e-8,
            ctx,
        );
        close(g.gamma, gamma, 2e-6 / u, ctx);
        close(g.vega, vega, 1e-8 * f, ctx);
        close(g.volga, volga, 2e-6 * f, ctx);
        close(g.vanna, vanna, 2e-6, ctx);
        close(g.theta, theta, 1e-8 * f, ctx);

        let sticky = checked(e.surface_greeks_with(kind, k, basis), ctx);
        if let Some(node) = self.node {
            assert_eq!(
                checked(node.smile_at_delta_with(kind, target, basis), ctx),
                Some(point),
                "{ctx}"
            );
            assert_eq!(
                checked(node.black_greeks_with(kind, k, basis), ctx),
                Some(g),
                "{ctx}"
            );
            assert_eq!(
                checked(node.surface_greeks_with(kind, k, basis), ctx),
                sticky,
                "{ctx}"
            );
        }
        let normalized = |level| checked(e.european_price(kind, k * u / level), ctx) / self.unit;
        let (slope, gamma) = five_point(u, STEP * u, |level| m * level * normalized(level));
        close(sticky.sticky_moneyness_delta, slope, 1e-8, ctx);
        close(sticky.sticky_moneyness_gamma, gamma, 2e-6 / u, ctx);
        if spec.is_inverse() {
            let coin = five_point(f, STEP * f, |level| price(level, v, t) / level);
            close(g.premium_adjusted_delta, f * coin.0, 1e-8, ctx);
            let hedge = five_point(f, STEP * f, normalized);
            close(
                sticky.sticky_moneyness_delta - normalized(f),
                f * hedge.0,
                1e-8,
                ctx,
            );
        }
    }
}

#[test]
fn delta_smile_inversion_and_greeks_consistency() {
    for i in 0..property_case_count(16) {
        let (mut rng, ctx) = case(Stream::Greeks, i);
        let s = surface(i, &mut rng, &ctx);
        for (j, t) in maturities(&s, &mut rng, &ctx).into_iter().enumerate() {
            let ctx = &format!("{ctx} {:?} t={t}", s.spec());
            let expiry = checked(s.interpolate_expiry(t), ctx);
            for strike in interior_strikes(&s, expiry, ctx) {
                let iv = checked(expiry.iv(strike), ctx).expect(ctx);
                for kind in [Call, Put] {
                    let probe = Probe {
                        expiry,
                        node: s.expiry(j),
                        kind,
                        strike,
                        iv,
                        unit: premium_unit(&s, expiry),
                        ctx,
                    };
                    probe.check_dual();
                    for basis in [Forward, DiscountedForward, Spot] {
                        probe.check_basis(&s, basis);
                    }
                }
            }
        }
    }
}
