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

//! Fixed-IV Black Greeks and native strike derivatives for listed and interpolated
//! European-equivalent prices.

use approx::assert_abs_diff_eq;
use approx::assert_relative_eq;
use serde_json::Value;
use serde_json::json;
use tests_integration::TestResult;
use tests_integration::load_fixture;
use tests_integration::reference_call;
use unfold_core::CarryQuery;
use unfold_core::DeltaBasis;
use unfold_core::DeltaBasis::DiscountedForward;
use unfold_core::DeltaBasis::Forward;
use unfold_core::DeltaBasis::Spot;
use unfold_core::DividendPolicy;
use unfold_core::DualGreeks;
use unfold_core::ErrorKind;
use unfold_core::InterpolatedExpiry;
use unfold_core::OptionKind;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::Surface;
use unfold_core::unfold;

fn restore(wire: Value) -> TestResult<Surface> {
    Ok(Surface::from_snapshot(serde_json::from_value(wire)?)?)
}

fn triangle(f: f64, d: f64, spot: f64) -> TestResult<Surface> {
    restore(triangle_snapshot(f, d, spot))
}

fn triangle_snapshot(f: f64, d: f64, spot: f64) -> Value {
    json!({
        "version": 1, "spot": spot, "default_min_tree_steps": 75, "solver_tol": 1e-8,
        "spec": {"exercise":"european", "premium_style":"upfront",
                 "settlement":"linear", "underlying":"spot"},
        "expiries": [{
            "maturity": 0.5, "quote_selection": "all", "forward": f,
            "prepaid_forward": d * f, "discount_factor": d, "dividend_pv_step": 0.,
            "carry_source": {"kind":"joint_fit", "parity_pairs": 3},
            "width": 0.2, "quoted_strike_range": [0.8, 1.2],
            "breakpoints": [0.25, 0.5, 1., 1.5, 1.75],
            "controls": [0.75, 2. / 3., 5. / 12., 0., 0., 0., 0.],
            "left_tail_alpha": 2., "right_tail_lambda": 4., "left_tail_put": 0.
        }]
    })
}

fn invalid<T: std::fmt::Debug>(result: unfold_core::Result<T>) {
    assert_eq!(result.unwrap_err().kind(), ErrorKind::InvalidInput);
}

#[test]
fn contracts_validate_basis_before_iv_and_require_strictly_positive_ratios() -> TestResult {
    let tiny = f64::from_bits(1);
    let inf = f64::INFINITY;
    let bases = [Forward, DiscountedForward, Spot];
    for (name, supported) in [
        ("ext_bimodal_event", 3),
        ("ext_limit_up_fut", 2),
        ("syn_futures_style_margin", 2),
        ("syn_crypto_inverse_pure", 1),
    ] {
        let chain = load_fixture(name);
        assert!(chain.spot_ref.is_some());
        let surface = unfold(&chain)?.surface;
        for e in surface.expiries() {
            let node = surface.interpolate_expiry(e.maturity())?;
            let f = e.forward();
            let far = f * 1e100;
            assert_eq!(e.iv(far)?, None);
            assert_eq!(tiny / f, 0.);
            for k in [0., -0., -1., f64::NAN, inf, -inf, tiny] {
                invalid(e.dual_greeks(Call, k));
                invalid(node.dual_greeks(Call, k));
                for basis in bases {
                    invalid(e.black_greeks_with(Call, k, basis));
                    invalid(node.black_greeks_with(Call, k, basis));
                }
            }
            for kind in [Call, Put] {
                let g = e.dual_greeks(kind, far)?;
                assert_eq!(g, node.dual_greeks(kind, far)?);
                assert_eq!(g.gamma, 0.);
                for k in [f, far] {
                    for &basis in &bases[supported..] {
                        invalid(e.black_greeks_with(kind, k, basis));
                        invalid(node.black_greeks_with(kind, k, basis));
                    }
                    for &basis in &bases[..supported] {
                        let g = e.black_greeks_with(kind, k, basis)?;
                        assert_eq!(g, node.black_greeks_with(kind, k, basis)?);
                        assert_eq!(g.map(|g| (g.iv, g.basis)), e.iv(k)?.map(|v| (v, basis)));
                        if basis == Forward {
                            assert_eq!(g, e.black_greeks(kind, k)?);
                            assert_eq!(g, node.black_greeks(kind, k)?);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn reference_price(kind: OptionKind, f: f64, k: f64, t: f64, iv: f64, d: f64) -> f64 {
    let call = f * reference_call(k / f, iv * iv * t);
    d * match kind {
        Call => call,
        Put => call + k - f,
    }
}

fn check_black(e: InterpolatedExpiry<'_>, basis: DeltaBasis, spot: f64) -> TestResult {
    let (f, t) = (e.forward(), e.maturity());
    let k = 1.012 * f;
    let v = e.iv(k)?.unwrap();
    let d = match basis {
        Forward => 1.,
        DiscountedForward | Spot => e.discount_factor().unwrap(),
    };
    let r = -d.ln() / t;
    let (u, m, q) = match basis {
        Spot => {
            let m = e.prepaid_forward().unwrap() / spot;
            (spot, m, -m.ln() / t)
        }
        Forward | DiscountedForward => (f, d, r),
    };
    let call = e.black_greeks_with(Call, k, basis)?.unwrap();
    let put = e.black_greeks_with(Put, k, basis)?.unwrap();
    for (kind, g) in [(Call, call), (Put, put)] {
        assert_eq!((g.iv, g.basis), (v, basis));
        let price = |u: f64, v: f64, t: f64| {
            reference_price(kind, u * ((r - q) * t).exp(), k, t, v, (-r * t).exp())
        };
        let (h, b, dt) = (u * 1e-5, v * 2e-4, t * 1e-5);
        let p = price(u, v, t);
        let delta = |vol| (price(u + h, vol, t) - price(u - h, vol, t)) / (2. * h);
        let gamma = (price(u + h, v, t) - 2. * p + price(u - h, v, t)) / (h * h);
        let vega = (price(u, v + b, t) - price(u, v - b, t)) / (2. * b);
        let theta = (price(u, v, t - dt) - price(u, v, t + dt)) / (2. * dt);
        let vanna = (delta(v + b) - delta(v - b)) / (2. * b);
        let volga = (price(u, v + b, t) - 2. * p + price(u, v - b, t)) / (b * b);
        assert_abs_diff_eq!(g.delta, delta(v), epsilon = 2e-8);
        assert_abs_diff_eq!(g.premium_adjusted_delta, delta(v) - p / u, epsilon = 2e-8);
        assert_relative_eq!(g.gamma, gamma, max_relative = 1e-5);
        assert_relative_eq!(g.vega, vega, max_relative = 1e-7);
        assert_relative_eq!(g.theta, theta, max_relative = 1e-7);
        assert_abs_diff_eq!(g.vanna, vanna, epsilon = 2e-6);
        assert_abs_diff_eq!(g.volga, volga, epsilon = 2e-6 * f);
    }
    assert_abs_diff_eq!(call.delta - put.delta, m, epsilon = 1e-15);
    let adjusted = call.premium_adjusted_delta - put.premium_adjusted_delta;
    assert_abs_diff_eq!(adjusted, m * k / f, epsilon = 1e-15);
    assert_eq!((call.gamma, call.vega), (put.gamma, put.vega));
    assert_eq!((call.vanna, call.volga), (put.vanna, put.volga));
    let carry = d * (q * f - r * k);
    assert_abs_diff_eq!(call.theta - put.theta, carry, epsilon = 1e-13 * f);
    Ok(())
}

#[test]
fn fixed_iv_differences_cover_negative_rates_dividend_policies_and_short_expiries() -> TestResult {
    let negative = triangle(1., 1.1, 0.96)?;
    let surface = unfold(&load_fixture("syn_american_discrete_div"))?.surface;
    let carry = surface.carry();
    let t = carry.dividends().unwrap()[0].estimated_time;
    let at = |dividends| {
        let query = CarryQuery {
            dividends,
            delivery: None,
        };
        surface.interpolate_expiry_with(t, query)
    };
    let smooth = at(DividendPolicy::Smooth)?;
    let discrete = at(DividendPolicy::DiscreteAtEstimatedTime)?;
    assert_ne!(smooth.prepaid_forward(), discrete.prepaid_forward());
    let short = surface.interpolate_expiry(surface.maturities()[0] / 2.)?;
    for basis in [Forward, DiscountedForward, Spot] {
        check_black(negative.interpolate_expiry(0.5)?, basis, 0.96)?;
        for e in [smooth, discrete, short] {
            check_black(e, basis, carry.spot().unwrap())?;
        }
    }
    Ok(())
}

#[test]
fn margin_roundoff_affects_only_listed_and_exact_node_strike_derivatives() -> TestResult {
    let mut chain = load_fixture("syn_futures_style_margin");
    for row in &mut chain.expiries {
        row.delivery = Some("shared".into());
    }
    let surface = unfold(&chain)?.surface;
    let mut wire = serde_json::to_value(surface.to_snapshot())?;
    let d = 1. + 1e-8;
    for row in wire["expiries"].as_array_mut().unwrap() {
        row["discount_factor"] = json!(d);
        row["prepaid_forward"] = json!(d * row["forward"].as_f64().unwrap());
    }
    let restored = restore(wire)?;
    let e = restored.expiry(0).unwrap();
    let k = e.forward();
    let node = restored.interpolate_expiry(e.maturity())?;
    let mid = restored.interpolate_expiry((e.maturity() + restored.maturities()[1]) / 2.)?;
    for (view, scale) in [(node, d), (mid, 1.)] {
        let strike = view.forward() * 1.012;
        let call = check_dual(view, Call, strike, 1e-5)?;
        let put = check_dual(view, Put, strike, 1e-5)?;
        assert_abs_diff_eq!(call.delta - put.delta, -scale, epsilon = 1e-14);
    }
    for kind in [Call, Put] {
        assert_eq!(e.dual_greeks(kind, k)?, node.dual_greeks(kind, k)?);
        let mut g = e.black_greeks(kind, k)?.unwrap();
        g.basis = DiscountedForward;
        assert_eq!(e.black_greeks_with(kind, k, DiscountedForward)?, Some(g));
        assert_eq!(node.black_greeks_with(kind, k, DiscountedForward)?, Some(g));
    }
    Ok(())
}

#[test]
fn inverse_coin_hedge_at_fixed_iv_is_premium_adjusted_delta() -> TestResult {
    let surface = unfold(&load_fixture("syn_crypto_inverse_pure"))?.surface;
    let e = surface.expiry(0).unwrap();
    let f = e.forward();
    let k = 1.035 * f;
    for kind in [Call, Put] {
        let black = e.black_greeks(kind, k)?.unwrap();
        let coin = |bump| reference_price(kind, bump, k, e.maturity(), black.iv, 1.) / bump;
        let h = f * 1e-6;
        let delta = f * (coin(f + h) - coin(f - h)) / (2. * h);
        assert_abs_diff_eq!(delta, black.premium_adjusted_delta, epsilon = 1e-8);
    }
    Ok(())
}

#[test]
fn subnormal_discounts_and_extreme_forwards_preserve_representable_greeks() -> TestResult {
    let f = 1e307;
    let d = f64::from_bits(1);
    let surface = triangle(f, d, 1.)?;
    let e = surface.expiry(0).unwrap();
    let a = d * f;
    let spot = e.black_greeks_with(Call, f, Spot)?.unwrap();
    let forward = e.black_greeks(Call, f)?.unwrap();
    assert_relative_eq!(spot.gamma / a, forward.gamma * f, max_relative = 1e-14);
    assert_relative_eq!(spot.vega / a, forward.vega / f, max_relative = 1e-14);
    assert!(spot.theta.is_finite());

    let g = e.dual_greeks(Call, 0.75 * f)?;
    assert_eq!(g.delta, -d);
    assert_eq!(g.gamma, 0.);
    let huge = triangle(f, 1., f)?;
    let g = huge.expiry(0).unwrap().dual_greeks(Call, f)?;
    assert_relative_eq!(f * g.gamma, 2., max_relative = 1e-14);

    let tiny = triangle(2e-308, 2.5, 1.)?;
    let e = tiny.expiry(0).unwrap();
    invalid(e.black_greeks(Call, f64::MAX));
    invalid(e.dual_greeks(Call, f64::MAX));
    let err = e.dual_greeks(Call, e.forward()).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::SolverFailure);
    let k = e.forward();
    assert!(e.black_greeks(Call, k)?.unwrap().gamma.is_finite());
    let err = e.black_greeks_with(Call, k, DiscountedForward).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::SolverFailure);
    Ok(())
}

#[test]
fn american_tree_resolution_does_not_affect_european_equivalent_greeks() -> TestResult {
    let surface = unfold(&load_fixture("syn_american_discrete_div"))?.surface;
    let mut wire = serde_json::to_value(surface.to_snapshot())?;
    wire["default_min_tree_steps"] = json!(300);
    let restored = restore(wire)?;
    for (a, b) in surface.expiries().zip(restored.expiries()) {
        for kind in [Call, Put] {
            for x in [0.95, 1., 1.05] {
                let k = x * a.forward();
                assert_eq!(a.black_greeks(kind, k)?, b.black_greeks(kind, k)?);
                let before = a.dual_greeks(kind, k)?;
                let after = b.dual_greeks(kind, k)?;
                assert_eq!(before.delta.to_bits(), after.delta.to_bits());
                assert_eq!(before.gamma.to_bits(), after.gamma.to_bits());
            }
        }
    }
    Ok(())
}

// A five-point stencil differentiates a cubic spline span exactly in real arithmetic.
// Use relative errors even for premiums many orders below machine epsilon.
fn check_dual(
    e: InterpolatedExpiry<'_>,
    kind: OptionKind,
    k: f64,
    step: f64,
) -> TestResult<DualGreeks> {
    let g = e.dual_greeks(kind, k)?;
    let h = k * step;
    let price = |offset: f64| e.european_price(kind, k + offset * h);
    let (a, b, c, d, f) = (price(-2.)?, price(-1.)?, price(0.)?, price(1.)?, price(2.)?);
    let delta = (8. * (d - b) - (f - a)) / (12. * h);
    let gamma = (16. * ((b - c) + (d - c)) - ((a - c) + (f - c))) / (12. * h) / h;
    assert_relative_eq!(g.delta, delta, epsilon = 0., max_relative = 1e-8);
    assert_relative_eq!(g.gamma, gamma, epsilon = 0., max_relative = 2e-6);
    Ok(g)
}

#[test]
fn native_strike_derivatives_match_prices_and_put_call_parity() -> TestResult {
    for name in [
        "ext_bimodal_event",
        "ext_limit_up_fut",
        "syn_futures_style_margin",
        "syn_crypto_inverse_pure",
    ] {
        let surface = unfold(&load_fixture(name))?.surface;
        let e = surface.expiry(0).unwrap();
        let node = surface.interpolate_expiry(e.maturity())?;
        let f = e.forward();
        let premium = if surface.spec().is_inverse() {
            1.
        } else {
            e.prepaid_forward().unwrap_or(f)
        };
        // Sample both peaks of the bimodal fixture, away from its flat middle.
        for prob in [0.25, 0.75] {
            let k = e.distribution().quantile(prob).unwrap();
            let call = check_dual(node, Call, k, 1e-5)?;
            let put = check_dual(node, Put, k, 1e-5)?;
            assert_eq!(e.dual_greeks(Call, k)?, call);
            assert_eq!(e.dual_greeks(Put, k)?, put);
            assert_eq!(call.gamma, put.gamma);
            assert_relative_eq!(call.delta - put.delta, -premium / f, max_relative = 1e-13);
            if surface.spec().is_inverse() {
                let dist = e.distribution();
                assert_abs_diff_eq!(f * call.delta, -dist.prob_above(k), epsilon = 1e-7);
                assert_abs_diff_eq!(f * put.delta, dist.cdf(k), epsilon = 1e-7);
            }
        }
    }
    Ok(())
}

#[test]
fn interpolated_inverse_strike_derivatives_remain_in_coins() -> TestResult {
    let surface = unfold(&load_fixture("syn_crypto_inverse_pure"))?.surface;
    let t = surface.maturities();
    for maturity in [t[0] / 2., (t[0] + t[1]) / 2.] {
        let e = surface.interpolate_expiry(maturity)?;
        let k = 1.012 * e.forward();
        let call = check_dual(e, Call, k, 1e-4)?;
        let put = check_dual(e, Put, k, 1e-4)?;
        assert_abs_diff_eq!(e.forward() * (put.delta - call.delta), 1., epsilon = 1e-14);
    }
    Ok(())
}

#[test]
fn blended_slope_retains_the_price_effect_of_unequal_component_masses() -> TestResult {
    let mut wire = triangle_snapshot(1., 1., 1.);
    let rows = wire["expiries"].as_array_mut().unwrap();
    rows[0]["left_tail_alpha"] = json!(1.0001);
    let mut second = rows[0].clone();
    // A wider triangle with extra mass below the left join.
    second["maturity"] = json!(1.);
    second["forward"] = json!(1.25);
    second["prepaid_forward"] = json!(1.25);
    second["breakpoints"] = json!([0.25, 0.4, 1., 1.6, 1.75]);
    second["controls"] = json!([0.75, 0.7, 0.45, 0., 0., 0., 0.]);
    second["left_tail_put"] = json!(8e-7);
    rows.push(second);
    let surface = restore(wire)?;
    let mid = surface.interpolate_expiry(0.75)?;
    let k = 0.91 * mid.forward();
    let call = check_dual(mid, Call, k, 1e-3)?;
    let q = mid.distribution().prob_above(k);
    assert!((call.delta + q).abs() > 1e-7, "{call:?}, Q={q}");
    Ok(())
}

#[test]
fn singular_power_wing_accepts_positive_strikes_and_leaves_the_join_to_the_spline() -> TestResult {
    let mut wire = triangle_snapshot(1., 1., 1.);
    let row = &mut wire["expiries"][0];
    // Moving the first breakpoint along the straight portion preserves
    // the triangle, but makes the smallest strike divided by the join inexact.
    row["breakpoints"] = json!([0.3, 0.5, 1., 1.5, 1.75]);
    row["controls"] = json!([0.7, 0.7 - 0.2 / 3., 0.4, 0., 0., 0., 0.]);
    row["left_tail_alpha"] = json!(1.25);
    row["left_tail_put"] = json!(5e-7);
    let surface = restore(wire)?;
    let e = surface.expiry(0).unwrap();
    invalid(e.dual_greeks(Put, 0.));
    let g = check_dual(surface.interpolate_expiry(0.5)?, Put, 0.125, 1e-3)?;
    let x = f64::from_bits(1);
    let tiny = e.dual_greeks(Put, x)?;
    let slope = (1.25 * 5e-7 / 0.3) * (x.sqrt() / 0.3_f64.sqrt()).sqrt();
    assert_relative_eq!(tiny.delta, slope, epsilon = 0., max_relative = 1e-13);
    assert!(tiny.gamma > g.gamma && tiny.gamma.is_finite(), "{tiny:?}");
    let join = e.dual_greeks(Put, 0.3)?;
    assert_abs_diff_eq!(join.delta, 0., epsilon = 1e-14);
    assert_abs_diff_eq!(join.gamma, 0., epsilon = 1e-13);

    // At half scale the contracted CDF is proportional to sqrt(x).
    let short = surface.interpolate_expiry(0.125)?;
    let k = 0.2;
    let g = check_dual(short, Put, k, 1e-3)?;
    assert_relative_eq!(k * g.gamma, g.delta / 2., max_relative = 1e-13);
    Ok(())
}

fn exponential_wing(mut wire: Value, lambda: f64, call: f64) -> TestResult<Surface> {
    let row = &mut wire["expiries"][0];
    row["right_tail_lambda"] = json!(lambda);
    // A constant shift gives the right wing a premium without changing the spline slope.
    for c in row["controls"].as_array_mut().unwrap() {
        *c = json!(c.as_f64().unwrap() + call);
    }
    restore(wire)
}

#[test]
fn exponential_derivatives_survive_extreme_decay_rates_and_price_underflow() -> TestResult {
    let call = 5e-9;
    let slow = exponential_wing(triangle_snapshot(1., 1., 1.), 1e-300, call)?;
    let e = slow.expiry(0).unwrap();
    let g = e.dual_greeks(Call, 1e300)?;
    let expected = call / std::f64::consts::E;
    let magnitude = -g.delta * 1e300;
    assert_relative_eq!(magnitude, expected, epsilon = 0., max_relative = 1e-14);
    assert_eq!(g.gamma, 0.);

    let fast = exponential_wing(triangle_snapshot(1., 1., 1.), 1e6, 1e-17)?;
    let e = fast.expiry(0).unwrap();
    let k = 1.75 + 710. / 1e6;
    assert_eq!(e.european_price(Call, k)?, 0.);
    let g = e.dual_greeks(Call, k)?;
    let log_c = 1e-17_f64.ln() - 1e6 * (k - 1.75);
    assert_relative_eq!(g.delta, -(log_c + 1e6_f64.ln()).exp(), epsilon = 0.);
    assert_relative_eq!(g.gamma, (log_c + 1e12_f64.ln()).exp(), epsilon = 0.);
    let join = e.dual_greeks(Call, 1.75)?;
    assert_abs_diff_eq!(join.gamma, 0., epsilon = 1e-14);
    assert_abs_diff_eq!(join.delta, 0., epsilon = 1e-14);
    Ok(())
}

#[test]
fn contracted_exponential_density_survives_underflow_in_original_coordinates() -> TestResult {
    // At z near 1/lambda the original density rounds to zero. After
    // contraction x is of order sqrt(z), bringing gamma back into range.
    let surface = exponential_wing(triangle_snapshot(1., 1., 1.), 1e-180, 5e-9)?;
    let short = surface.interpolate_expiry(0.125)?;
    let k = 1e90;
    let g = check_dual(short, Call, k, 1e-3)?;
    assert!(g.gamma.is_normal() && g.gamma > 0., "{g:?}");
    let d = short.distribution();
    assert_relative_eq!(d.density(k), g.gamma, epsilon = 0., max_relative = 1e-12);
    let log_pdf = d.log_returns().density(k.ln());
    assert_relative_eq!(log_pdf, k * g.gamma, epsilon = 0., max_relative = 1e-12);
    Ok(())
}

#[test]
fn contracted_power_wing_covers_the_forward_even_at_tiny_maturities() -> TestResult {
    // Density min(x, 2-x) gives a put x³/6 below the join.
    let j: f64 = 31. / 32.;
    let put = j.powi(3) / 6.;
    let w = 2. - j;
    let mut wire = triangle_snapshot(1., 1., 1.);
    let row = &mut wire["expiries"][0];
    row["breakpoints"] = json!([j, 1., 1.25, 1.5, 2.]);
    row["controls"] = json!([1. - j + put, w * w / 6., w / 8., 1. / 16., 0., 0., 0.]);
    row["left_tail_alpha"] = json!(3.);
    row["left_tail_put"] = json!(put);
    let surface = restore(wire)?;
    let short = surface.interpolate_expiry(0.125)?;
    let mean = (4. * std::f64::consts::SQRT_2 - 2.) / 3.75;
    let end = j.sqrt() / mean;
    let x = (1. + end) / 2.;
    assert!(1. < x && x < end, "x={x}, end={end}");
    let g = check_dual(short, Put, x, 1e-3)?;
    assert_relative_eq!(g.delta, (mean * x).powi(4) / 2., max_relative = 1e-13);
    check_dual(short, Call, 1.2, 1e-3)?;

    let s = 1e-17;
    let tiny = surface.interpolate_expiry(0.5 * s * s)?;
    let g = tiny.dual_greeks(Put, 1.)?;
    // E[log Z] = 2 log 2 - 3/2, and P(Z <= z) = z²/2 on the left.
    let log_mean = 2. * std::f64::consts::LN_2 - 1.5;
    assert_relative_eq!(g.delta, (2. * log_mean).exp() / 2., max_relative = 1e-13);
    assert_relative_eq!(s * g.gamma, 2. * g.delta, max_relative = 1e-13);
    Ok(())
}

#[test]
fn contracted_density_keeps_precision_when_wing_mass_times_exponent_is_subnormal() -> TestResult {
    let mut wire = triangle_snapshot(1., 1., 1.);
    let row = &mut wire["expiries"][0];
    row["left_tail_alpha"] = json!(1.0001);
    row["left_tail_put"] = json!(1e-312);
    let surface = restore(wire)?;
    let short = surface.interpolate_expiry(0.125)?;
    let k = 1e-310;
    let expected = (short.distribution().cdf(k) / k) * (2. * (1.0001 - 1.));
    let g = short.dual_greeks(Put, k)?;
    assert!(expected > 0., "expected={expected}");
    assert_relative_eq!(g.gamma, expected, epsilon = 0., max_relative = 1e-11);
    Ok(())
}

fn tiny_inverse() -> Value {
    let mut wire = triangle_snapshot(1e-200, 1., 1e-200);
    wire["spec"]["settlement"] = json!("inverse");
    let row = &mut wire["expiries"][0];
    row["carry_source"] = json!({"kind":"inverse_parity"});
    row["quote_selection"] = json!("otm_only");
    for field in ["prepaid_forward", "discount_factor", "dividend_pv_step"] {
        row[field] = Value::Null;
    }
    wire
}

#[test]
fn inverse_exponential_wing_scales_before_price_or_density_underflows() -> TestResult {
    let call = 5e-9;
    let slow = exponential_wing(tiny_inverse(), 1e-200, call)?;
    let g = check_dual(slow.interpolate_expiry(0.5)?, Call, 1., 1e-3)?;
    let price = call / std::f64::consts::E;
    assert_relative_eq!(g.delta, -price, epsilon = 0., max_relative = 1e-14);
    assert_relative_eq!(g.gamma, price, epsilon = 0., max_relative = 1e-14);

    // At half scale x = sqrt(z) / E[sqrt(Z)]. Choose z = 1e310 so
    // lambda*z = 1 while z and the unscaled tail are both out of range.
    let extreme = exponential_wing(tiny_inverse(), 1e-310, 1e-17)?;
    let short = extreme.interpolate_expiry(0.125)?;
    let mean = (16. / 15.) * (0.5_f64.powf(2.5) + 1.5_f64.powf(2.5) - 2.);
    let k = short.forward() * 1e155 / mean;
    let g = short.dual_greeks(Call, k)?;
    let delta = -1e-127 / std::f64::consts::E;
    assert_relative_eq!(g.delta, delta, epsilon = 0., max_relative = 1e-10);
    assert_relative_eq!(g.gamma, -2. * delta / k, epsilon = 0., max_relative = 1e-10);

    let fast = exponential_wing(tiny_inverse(), 4., call)?;
    let e = fast.expiry(0).unwrap();
    let g = e.dual_greeks(Call, 201.75 * e.forward())?;
    // Split exp(-800) across two representable factors.
    let half = (-400_f64).exp();
    let delta = -4. * call * half * (half / e.forward());
    assert_relative_eq!(g.delta, delta, epsilon = 0., max_relative = 1e-12);
    assert_relative_eq!(g.gamma, -4. * delta / e.forward(), max_relative = 1e-12);
    Ok(())
}

#[test]
fn power_wing_scales_before_the_ratio_derivatives_leave_float_range() -> TestResult {
    let mut wire = triangle_snapshot(1e307, 1., 1e307);
    wire["expiries"][0]["left_tail_alpha"] = json!(1.0001);
    wire["expiries"][0]["left_tail_put"] = json!(5e-7);
    let large = restore(wire)?;
    for (t, exponent) in [(0.5, 1.0001 - 1.), (0.125, 2. * (1.0001 - 1.))] {
        let e = large.interpolate_expiry(t)?;
        let x = 1e-16 / e.forward();
        let g = e.dual_greeks(Put, 1e-16)?;
        let slope = if t == 0.5 {
            5e-7 * 1.0001 * 4. * (4. * x).powf(exponent)
        } else {
            e.distribution().cdf(1e-16)
        };
        let gamma = slope * exponent / (x * e.forward());
        assert_relative_eq!(g.gamma, gamma, max_relative = 1e-12);
    }

    let mut wire = tiny_inverse();
    wire["expiries"][0]["left_tail_alpha"] = json!(10.);
    wire["expiries"][0]["left_tail_put"] = json!(5e-8);
    let small = restore(wire)?;
    let short = small.interpolate_expiry(0.125)?;
    // The contracted power exponent is 18. Anchor the CDF where it is normal.
    let delta = short.distribution().cdf(1e-210) / short.forward() * 1e-234;
    let g = short.dual_greeks(Put, 1e-223)?;
    assert_relative_eq!(g.delta, delta, epsilon = 0., max_relative = 1e-12);
    assert_relative_eq!(g.gamma, 18. * delta / 1e-223, max_relative = 1e-12);
    let e = small.expiry(0).unwrap();
    for k in [1e-237, 1e-245] {
        let g = e.dual_greeks(Put, k)?;
        let r = 4. * (k / e.forward());
        let delta = (5e-8 * 40. / e.forward()) * r.powi(4) * r.powi(5);
        assert_relative_eq!(g.delta, delta, epsilon = 0., max_relative = 1e-12);
        assert_relative_eq!(g.gamma, 9. * delta / k, epsilon = 0., max_relative = 1e-12);
    }
    Ok(())
}

#[test]
fn tiny_conditioned_mass_does_not_collapse_the_contracted_spline_denominator() -> TestResult {
    let mut wire = triangle_snapshot(1., 1., 1.);
    let row = &mut wire["expiries"][0];
    // A flat span precedes a final cubic of height h on [64,128].
    // Together with the tail this leaves mass h * (3/64 + lambda).
    row["breakpoints"] = json!([0.25, 0.5, 1., 1.5, 1.75, 64., 128.]);
    row["controls"] = json!([0.75, 2. / 3., 5. / 12., 0., 0., 0., 0., 0., 1e-307]);
    row["right_tail_lambda"] = json!(0.2);
    let surface = restore(wire)?;
    let s = 1e-16;
    let e = surface.interpolate_expiry(0.5 * s * s)?;
    let low = 1. + f64::EPSILON;
    let high = low + f64::EPSILON;
    let d = e.distribution().condition(low..)?;
    assert_eq!(d.density(low), 0.);
    let value = d.density(high);
    assert!(value.is_normal() && value > 0., "{value}");
    let log_pdf = d.log_returns().density(high.ln());
    assert_relative_eq!(log_pdf, value * high, max_relative = 1e-13);
    Ok(())
}
