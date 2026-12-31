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

//! Delivery boundaries, index attribution and distribution modes on nested grids.

use std::ops::Bound::Excluded;
use std::ops::Bound::Unbounded;

use serde_json::json;
use tests_integration::harness::Rng;
use tests_integration::harness::Stream;
use tests_integration::harness::SynthParams;
use tests_integration::harness::assert_confidence;
use tests_integration::harness::black76;
use tests_integration::harness::build_synthetic_chain;
use tests_integration::harness::checked;
use tests_integration::reference_american_futures;
use unfold_core::ContractSpec;
use unfold_core::DeclaredDividend;
use unfold_core::Distribution;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::RatePoint;
use unfold_core::Surface;
use unfold_core::unfold;

use crate::case;
use crate::property_case_count;

#[test]
fn same_delivery_american_futures_preserve_shared_carry_and_calendar() {
    for i in 0..property_case_count(16) {
        let (mut rng, ctx) = case(Stream::Deliveries, i);
        let style = if i % 2 == 0 { Upfront } else { FuturesStyle };
        let spec = ContractSpec::linear_futures(American, style);
        let forwards = [rng.range_f64(90., 110.), rng.range_f64(135., 155.)];
        let vol = rng.range_f64(0.22, 0.33);
        let rate = rng.range_f64(0.02, 0.05);
        // Offset the later grid by zero, two or half a spacing.
        let (shift, common) = [(0., 9), (4., 7), (1., 0)][i % 3];
        let build = |bump| {
            let rows = [0.2, 0.35, 0.65, 0.95]
                .into_iter()
                .enumerate()
                .map(|(j, t)| {
                    let f = forwards[j % 2];
                    let v = if j % 2 == 0 { vol } else { vol + bump };
                    let mut row = ExpiryQuotes::new(t, vec![]);
                    row.delivery = Some(["A", "B"][j % 2].into());
                    row.public_forward = Some(f);
                    for n in -4..=4 {
                        let k = f + (2. * f64::from(n) + if j >= 2 { shift } else { 0. });
                        for kind in [Call, Put] {
                            let mid = if style == FuturesStyle {
                                black76(kind, f, k, 1., v * t.sqrt())
                            } else {
                                reference_american_futures(kind, f, k, rate, v, t / 160., 160)
                            };
                            let quote = if kind == Call {
                                Quote::call
                            } else {
                                Quote::put
                            };
                            row.quotes.push(quote(k, mid - 0.02, mid + 0.02));
                        }
                    }
                    row
                })
                .collect();
            OptionChain::new(spec, 0.01, rows)
        };
        let chain = build(0.);
        let fit = |chain| {
            let fit = checked(unfold(chain), &ctx);
            let report = fit.audit.expect(&ctx);
            assert!(report.passed, "{ctx} {report:?}");
            let normalized = report.calendar.expect(&ctx);
            assert_eq!(
                (normalized.checked_pairs, normalized.skipped_pairs),
                (2, 3),
                "{ctx}"
            );
            assert_eq!(normalized.passed, Some(true), "{ctx}");
            let calendar = report.american_calendar.expect(&ctx);
            assert_eq!(calendar.total_pairs, 2, "{ctx}");
            assert_eq!(
                calendar.checked_pairs,
                if common > 0 { 2 } else { 0 },
                "{ctx}"
            );
            assert_eq!(calendar.comparisons, 2 * 2 * common, "{ctx}");
            assert_eq!(calendar.passed, (common > 0).then_some(true), "{ctx}");
            assert_eq!(calendar.max_violation.is_some(), common > 0, "{ctx}");
            let f = fit.surface.carry().forwards();
            assert_eq!(&f[..2], &f[2..], "{ctx}");
            assert!(f[1] - f[0] > 20., "{ctx} {f:?}");
            fit.surface
        };
        let original = fit(&chain);
        let moved = fit(&build(0.06));
        for (j, (a, b)) in original.expiries().zip(moved.expiries()).enumerate() {
            let (pa, pb) = (a.pricer(), b.pricer());
            if j % 2 == 0 {
                assert_eq!(a.forward(), b.forward(), "{ctx}");
            } else {
                assert!(
                    b.atm_iv().expect(&ctx) > a.atm_iv().expect(&ctx) + 0.03,
                    "{ctx}"
                );
            }
            for q in &chain.expiries[j].quotes {
                if style == FuturesStyle {
                    for p in [&pa, &pb] {
                        let premium = checked(p.early_exercise_premium(q.kind, q.strike), &ctx);
                        assert!(
                            (0.0..=1e-10).contains(&premium),
                            "{ctx} {q:?} premium={premium}"
                        );
                    }
                }
                if j % 2 == 0 {
                    let before = checked(pa.price(q.kind, q.strike), &ctx);
                    let after = checked(pb.price(q.kind, q.strike), &ctx);
                    assert_eq!(before, after, "{ctx} {q:?}");
                }
            }
        }
    }
}

fn permute(chain: &mut OptionChain, target: usize, rng: &mut Rng, ctx: &str) -> usize {
    let t = chain.expiries[target].maturity;
    rng.shuffle(&mut chain.expiries);
    if chain.expiries[target].maturity == t {
        chain.expiries.rotate_left(1);
    }
    for row in &mut chain.expiries {
        rng.shuffle(&mut row.quotes);
    }
    chain
        .expiries
        .iter()
        .position(|row| row.maturity == t)
        .expect(ctx)
}

#[test]
fn confidence_and_error_attribution_preserve_ordering_and_invariants() {
    for i in 0..property_case_count(20) {
        let (mut rng, ctx) = case(Stream::Confidence, i);
        let target = rng.range_usize(1, 4);
        let exercise = if i % 3 == 2 { American } else { European };
        let mut params = SynthParams::new(
            ContractSpec::linear_spot(exercise),
            vec![0.15, 0.3, 0.5, 0.8],
        );
        params.base_vol = rng.range_f64(0.2, 0.32);
        params.n_strikes = 21;
        params.tick = 0.005;
        let mut chain = build_synthetic_chain(&params, &mut rng).chain;
        let mut stale = None;
        match i % 3 {
            0 => {
                let q = &mut chain.expiries[target].quotes[20];
                stale = Some(q.strike);
                let bump = rng.range_f64(3., 4.);
                q.bid = q.bid.map(|v| v + bump);
                q.ask = q.ask.map(|v| v + bump);
            }
            1 => {
                chain.rate_curve = params
                    .maturities
                    .iter()
                    .enumerate()
                    .map(|(j, &t)| RatePoint::new(t, if j == target { 0.09 } else { params.r }))
                    .collect();
            }
            _ => {
                let ex = params.maturities[target - 1].midpoint(params.maturities[target]);
                chain.declared_dividends = vec![DeclaredDividend::cash(ex, rng.range_f64(2., 3.))];
            }
        }
        let confidence = |chain: &OptionChain| {
            let fit = checked(unfold(chain), &ctx);
            assert_confidence(&fit, &ctx);
            fit.diagnostics.confidence
        };
        let c = confidence(&chain);
        match i % 3 {
            0 => {
                let suspect = c.suspect_strike.expect(&ctx);
                assert_eq!(
                    (suspect.expiry_index, Some(suspect.strike)),
                    (target, stale),
                    "{ctx} {c:?}"
                );
            }
            1 => assert!(c.rate_disagreement.contains(&target), "{ctx} {c:?}"),
            _ => assert_eq!(c.dividend_disagreement, [target], "{ctx} {c:?}"),
        }
        let index = permute(&mut chain, target, &mut rng, &ctx);
        assert_eq!(confidence(&chain), c, "{ctx}");
        chain.expiries[index].quotes[0].strike = 0.;
        for err in [
            chain.validate().expect_err(&ctx),
            unfold(&chain).expect_err(&ctx),
        ] {
            assert_eq!(err.kind(), ErrorKind::InvalidInput, "{ctx} {err:?}");
            assert_eq!(err.expiry_indices(), [index], "{ctx} {err:?}");
        }

        // An unnamed delivery cannot borrow a forward from the other rows.
        let mut futures = SynthParams::new(
            ContractSpec::linear_futures(European, FuturesStyle),
            params.maturities,
        );
        futures.deliveries = vec![None; 4];
        futures.delivery_forwards = vec![100.; 4];
        let mut chain = build_synthetic_chain(&futures, &mut rng).chain;
        let index = permute(&mut chain, target, &mut rng, &ctx);
        chain.expiries[index].public_forward = None;
        chain.expiries[index].quotes = vec![Quote::call(100., 4., 4.1)];
        checked(chain.validate(), &ctx);
        let err = unfold(&chain).expect_err(&ctx);
        assert_eq!(err.kind(), ErrorKind::InsufficientQuotes, "{ctx} {err:?}");
        assert_eq!(err.expiry_indices(), [index], "{ctx} {err:?}");
    }
}

// The triangular density with vertices a, peak and b has mean (a+peak+b)/3.
// Extend the linear call spans to the outer joins, then lift the calls
// slightly to give both analytic wings positive mass.
fn nested_surface(rng: &mut Rng, singular: bool, ctx: &str) -> (Surface, Vec<f64>) {
    let f = rng.range_f64(40., 180.);
    let mut knots = Vec::new();
    let mut rows = Vec::new();
    for late in [false, true] {
        let (left, a, peak, right, alpha, lambda) = if late {
            (
                0.2,
                rng.range_f64(0.38, 0.45),
                rng.range_f64(0.78, 0.95),
                2.1,
                if singular {
                    rng.range_f64(1.3, 1.8)
                } else {
                    rng.range_f64(2.3, 3.0)
                },
                rng.range_f64(0.8, 2.),
            )
        } else {
            (
                0.5,
                rng.range_f64(0.68, 0.75),
                rng.range_f64(0.96, 1.05),
                1.6,
                rng.range_f64(3.5, 5.),
                rng.range_f64(3., 6.),
            )
        };
        let b = 3. - a - peak;
        let grid = [left, a, peak, b, right];
        knots.extend(grid);
        let lift = if late { 1e-9 } else { 1e-10 };
        let controls = [
            1. - left,
            1. - (2. * left + a) / 3.,
            1. - (left + a + peak) / 3.,
            0.,
            0.,
            0.,
            0.,
        ];
        rows.push(json!({
            "maturity": if late {1.} else {0.5}, "quote_selection":"all",
            "forward":f,"prepaid_forward":f,"discount_factor":1.,"dividend_pv_step":0.,
            "carry_source":{"kind":"joint_fit","parity_pairs":3},
            "width":if late {0.3} else {0.2}, "breakpoints":grid,
            "controls":controls.map(|c| c+lift),
            "left_tail_alpha":alpha,"right_tail_lambda":lambda,"left_tail_put":lift
        }));
    }
    let wire = json!({
        "version":1, "spot":f,"default_min_tree_steps":75,"solver_tol":1e-8,
        "spec":{"exercise":"european","premium_style":"upfront","settlement":"linear","underlying":"spot"},
        "expiries":rows
    });
    (
        checked(
            Surface::from_snapshot(checked(serde_json::from_value(wire), ctx)),
            ctx,
        ),
        knots,
    )
}

fn check_peak(d: Distribution<'_>, f: f64, knots: &[f64], log: bool, ctx: &str) {
    let view = if log { d.log_returns() } else { d };
    let coord = |x: f64| if log { x.ln() } else { x * f };
    // Outside the joins these wings are monotone, including in log units
    // (lambda * right > 1). Search the spline intervals independently.
    let step = 2.2 / 4096.;
    let grid = (1..=4096).map(|i| f64::from(i) * step);
    let edges = knots.iter().flat_map(|&x| [x - 1e-9, x, x + 1e-9]);
    let mut best = (0., 0.);
    for x in grid.chain(edges) {
        let h = view.density(coord(x));
        assert!(h.is_finite() && h >= 0., "{ctx} x={x} h={h}");
        if h > best.1 {
            best = (x, h);
        }
    }
    let mode = checked(view.mode(), ctx).expect(ctx);
    let x = if log { mode.exp() } else { mode / f };
    let height = view.density(mode);
    assert!(
        (x - best.0).abs() <= step && height >= best.1 * (1. - 1e-11),
        "{ctx} log={log} mode={x} height={height} grid={best:?}"
    );
}

fn remote_tails(d: Distribution<'_>, singular: bool, ctx: &str) {
    let x = d.normalized();
    let (a, b) = (1e-10, 70.);
    let left = checked(x.condition(..=a), ctx);
    let right = checked(x.condition(b..), ctx);
    for tail in [left, right] {
        for p in [0.1, 0.5, 0.9] {
            let q = tail.quantile(p).expect(ctx);
            assert!((tail.cdf(q) - p).abs() < 1e-10, "{ctx} q={q} p={p}");
        }
    }
    let open_left = checked(x.condition(..a), ctx);
    let open_right = checked(x.condition((Excluded(b), Unbounded)), ctx);
    for (closed, open, bound) in [(left, open_left, a), (right, open_right, b)] {
        assert!(closed.density(bound) > 0., "{ctx} bound={bound}");
        assert_eq!(open.density(bound), 0., "{ctx}");
        assert_eq!(checked(open.mode(), ctx), None, "{ctx}");
        assert_eq!(checked(open.log_returns().mode(), ctx), None, "{ctx}");
        assert_eq!(
            checked(closed.log_returns().mode(), ctx),
            Some(bound.ln()),
            "{ctx}"
        );
    }
    assert_eq!(checked(left.mode(), ctx), (!singular).then_some(a), "{ctx}");
    assert_eq!(checked(right.mode(), ctx), Some(b), "{ctx}");
}

#[test]
fn nested_tails_and_mode_match_independent_density_candidates() {
    for i in 0..property_case_count(20) {
        let (mut rng, ctx) = case(Stream::Tails, i);
        let singular = i % 2 == 0;
        let (s, knots) = nested_surface(&mut rng, singular, &ctx);
        for t in [0.5, rng.range_f64(0.6, 0.9), 1.] {
            let ctx = &format!("{ctx} t={t}");
            let e = checked(s.interpolate_expiry(t), ctx);
            let d = e.distribution();
            let f = e.forward();
            for &join in &[knots[0], knots[4], knots[5], knots[9]] {
                let mut previous = 0.;
                for x in [join - 1e-8, join, join + 1e-8] {
                    let k = f * x;
                    let p = d.cdf(k);
                    assert!(
                        p + 1e-13 >= previous && (p + d.prob_above(k) - 1.).abs() < 1e-12,
                        "{ctx} x={x}"
                    );
                    previous = p;
                    if x != join {
                        let h = k * d.density(k);
                        assert!(
                            (h - d.log_returns().density(x.ln())).abs() < 1e-11,
                            "{ctx} x={x}"
                        );
                    }
                }
            }
            let unbounded = singular && t > 0.5;
            if unbounded {
                // A positive-weight power wing with alpha below two has
                // infinite limiting strike density, but finite log density.
                assert_eq!(checked(d.mode(), ctx), None, "{ctx}");
                check_peak(checked(d.condition(0.1 * f..), ctx), f, &knots, false, ctx);
            } else {
                check_peak(d, f, &knots, false, ctx);
            }
            check_peak(d, f, &knots, true, ctx);
            remote_tails(d, unbounded, ctx);
        }
    }
}
