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

//! Fixed-IV, sticky-moneyness and strike derivatives of European-equivalent prices.

use std::f64::consts::PI;

use approx::assert_abs_diff_eq;
use approx::assert_relative_eq;
use serde_json::Value;
use serde_json::json;
use tests_integration::TestResult;
use tests_integration::load_fixture;
use tests_integration::reference_call;
use unfold_core::CarryQuery;
use unfold_core::ContractSpec;
use unfold_core::DeltaBasis;
use unfold_core::DeltaBasis::DiscountedForward;
use unfold_core::DeltaBasis::Forward;
use unfold_core::DeltaBasis::Spot;
use unfold_core::DividendPolicy;
use unfold_core::DualGreeks;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::InterpolatedExpiry;
use unfold_core::OptionChain;
use unfold_core::OptionKind;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::Quote;
use unfold_core::Surface;
use unfold_core::SurfaceGreeks;
use unfold_core::unfold;
use unfold_core::unfold_with;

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
                    invalid(e.surface_greeks_with(Call, k, basis));
                    invalid(node.surface_greeks_with(Call, k, basis));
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
                        // Both errors are InvalidInput. The basis error must win even at zero.
                        let err = e.surface_greeks_with(kind, k, basis).unwrap_err();
                        assert_eq!(err.kind(), ErrorKind::InvalidInput);
                        assert_eq!(*err, *e.surface_greeks_with(kind, 0., basis).unwrap_err());
                        let zero = node.surface_greeks_with(kind, 0., basis).unwrap_err();
                        assert_eq!(*err, *zero);
                        invalid(node.surface_greeks_with(kind, k, basis));
                    }
                    for &basis in &bases[..supported] {
                        let g = e.black_greeks_with(kind, k, basis)?;
                        assert_eq!(g, node.black_greeks_with(kind, k, basis)?);
                        assert_eq!(g.map(|g| (g.iv, g.basis)), e.iv(k)?.map(|v| (v, basis)));
                        let sticky = e.surface_greeks_with(kind, k, basis)?;
                        assert_eq!(sticky.basis, basis);
                        assert_eq!(sticky, node.surface_greeks_with(kind, k, basis)?);
                        if basis == Forward {
                            assert_eq!(sticky, e.surface_greeks(kind, k)?);
                            assert_eq!(sticky, node.surface_greeks(kind, k)?);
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

fn check_basis(e: InterpolatedExpiry<'_>, basis: DeltaBasis, spot: f64) -> TestResult {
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

    let call = e.surface_greeks_with(Call, k, basis)?;
    let put = e.surface_greeks_with(Put, k, basis)?;
    let diff = call.sticky_moneyness_delta - put.sticky_moneyness_delta;
    assert_abs_diff_eq!(diff, m, epsilon = 1e-14);
    assert_eq!(call.sticky_moneyness_gamma, put.sticky_moneyness_gamma);
    let fwd = e.surface_greeks(Call, k)?;
    let gamma = m * f / u * fwd.sticky_moneyness_gamma;
    let delta = m * fwd.sticky_moneyness_delta;
    check_relative(call.sticky_moneyness_delta, delta, 1e-13);
    check_relative(call.sticky_moneyness_gamma, gamma, 1e-13);
    Ok(())
}

#[test]
fn greek_bases_cover_negative_rates_dividend_policies_and_short_expiries() -> TestResult {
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
        check_basis(negative.interpolate_expiry(0.5)?, basis, 0.96)?;
        for e in [smooth, discrete, short] {
            check_basis(e, basis, carry.spot().unwrap())?;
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
        let mut sticky = e.surface_greeks(kind, k)?;
        sticky.basis = DiscountedForward;
        assert_eq!(sticky, e.surface_greeks_with(kind, k, DiscountedForward)?);
    }
    Ok(())
}

#[test]
fn inverse_coin_hedges_distinguish_fixed_iv_from_sticky_moneyness() -> TestResult {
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

        let shifted = |bump| e.european_price(kind, k * f / bump);
        let hedge = f * (shifted(f + h)? - shifted(f - h)?) / (2. * h);
        let sticky = e.surface_greeks(kind, k)?;
        let adjusted = sticky.sticky_moneyness_delta - e.european_price(kind, k)?;
        assert_abs_diff_eq!(hedge, adjusted, epsilon = 1e-8);
        assert_abs_diff_eq!(hedge, -k * e.dual_greeks(kind, k)?.delta, epsilon = 1e-8);
        assert!((hedge - delta).abs() > 1e-4, "{hedge} vs {delta}");
    }
    Ok(())
}

fn repeated_smile(surface: Surface) -> TestResult<Surface> {
    let mut wire = json!(surface.to_snapshot());
    let rows = wire["expiries"].as_array_mut().unwrap();
    let mut second = rows[0].clone();
    second["maturity"] = json!(1.);
    rows.push(second);
    restore(wire)
}

#[test]
fn blending_preserves_both_ends_of_the_discounted_greek_range() -> TestResult {
    // At the midpoint the two halves of delta each round to 1 ulp (sum 2)
    // instead of 3 ulps for the small discount. For the large one gamma is near overflow.
    for d in [f64::from_bits(5), 1e307] {
        let same = repeated_smile(triangle(1., d, 1.)?)?;
        let mid = same.interpolate_expiry(0.75)?;
        let g = mid.surface_greeks_with(Call, 1., DiscountedForward)?;
        let m = mid.discount_factor().unwrap();
        check_relative(g.sticky_moneyness_delta, m * (7. / 12.), 1e-12);
        check_relative(g.sticky_moneyness_gamma, m * 2., 1e-12);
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
    invalid(e.surface_greeks(Call, f64::MAX));
    let err = e.dual_greeks(Call, e.forward()).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::SolverFailure);
    let k = e.forward();
    assert!(e.black_greeks(Call, k)?.unwrap().gamma.is_finite());
    let err = e.black_greeks_with(Call, k, DiscountedForward).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::SolverFailure);
    let sticky = e.surface_greeks(Call, k)?;
    assert_relative_eq!(sticky.sticky_moneyness_gamma * k, 2., max_relative = 1e-14);
    let err = e
        .surface_greeks_with(Call, k, DiscountedForward)
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::SolverFailure);
    Ok(())
}

#[test]
fn american_tree_resolution_does_not_affect_european_equivalent_greeks() -> TestResult {
    let surface = unfold(&load_fixture("syn_american_discrete_div"))?.surface;
    let mut wire = serde_json::to_value(surface.to_snapshot())?;
    let bits =
        |g: SurfaceGreeks| [g.sticky_moneyness_delta, g.sticky_moneyness_gamma].map(f64::to_bits);
    wire["default_min_tree_steps"] = json!(300);
    let restored = restore(wire)?;
    for (a, b) in surface.expiries().zip(restored.expiries()) {
        for kind in [Call, Put] {
            for x in [0.95, 1., 1.05] {
                let k = x * a.forward();
                assert_eq!(a.black_greeks(kind, k)?, b.black_greeks(kind, k)?);
                let left = bits(a.surface_greeks(kind, k)?);
                assert_eq!(left, bits(b.surface_greeks(kind, k)?));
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
fn five_point(
    h: f64,
    price: impl Fn(f64) -> unfold_core::Result<f64>,
) -> unfold_core::Result<(f64, f64)> {
    let (a, b, c, d, f) = (price(-2.)?, price(-1.)?, price(0.)?, price(1.)?, price(2.)?);
    let delta = (8. * (d - b) - (f - a)) / (12. * h);
    let gamma = (16. * ((b - c) + (d - c)) - ((a - c) + (f - c))) / (12. * h) / h;
    Ok((delta, gamma))
}

// Absolute tolerance would silently accept a zero for deep-wing derivatives.
#[track_caller]
fn check_relative(actual: f64, expected: f64, tolerance: f64) {
    assert_relative_eq!(actual, expected, epsilon = 0., max_relative = tolerance);
}

// With fixed moneyness smile, changing F to a*F at fixed K gives a*V(F, K/a).
// Differentiate in a so even the largest strikes stay within range.
fn check_sticky(e: InterpolatedExpiry<'_>, kind: OptionKind, k: f64) -> unfold_core::Result<()> {
    let h = 1e-3;
    let shifted = |offset: f64| -> unfold_core::Result<f64> {
        let a = 1. + h * offset;
        Ok(a * e.european_price(kind, k / a)? / e.prepaid_forward().unwrap())
    };
    let (delta, gamma) = five_point(h, shifted)?;
    let g = e.surface_greeks(kind, k)?;
    check_relative(g.sticky_moneyness_delta, delta, 1e-8);
    check_relative(g.sticky_moneyness_gamma, gamma / e.forward(), 2e-6);
    Ok(())
}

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
    let (delta, gamma) = five_point(h, price)?;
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
fn fitted_gammas_keep_the_pricing_mass_when_density_is_normalized() -> TestResult {
    let (forward, discount, spot) = (4., 0.75, 3.5);
    let mut wire = triangle_snapshot(forward, discount, spot);
    // A uniform left wing adds mass without changing the spline curvature.
    let put = 5e-7;
    wire["expiries"][0]["left_tail_put"] = json!(put);
    let mass = 1. + 2. * put / 0.25;
    let surface = restore(wire)?;
    let e = surface.expiry(0).unwrap();
    let k = 0.75 * forward;
    // The unit triangle has height one at this strike ratio.
    let density = e.distribution().density(k);
    assert_relative_eq!(density, 1. / (mass * forward), max_relative = 1e-13);
    assert_eq!(e.distribution().condition(..)?.density(k), density);
    let gamma = discount * mass * density;
    assert_relative_eq!(e.dual_greeks(Call, k)?.gamma, gamma, max_relative = 1e-13);
    assert_relative_eq!(
        e.surface_greeks_with(Call, k, Spot)?.sticky_moneyness_gamma,
        gamma * (k / spot).powi(2),
        max_relative = 1e-13
    );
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
    check_sticky(mid, Put, k)?;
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
    let mut scaled = wire.clone();
    scaled["spot"] = json!(1e-200);
    let scaled = restore(scaled)?;
    let surface = restore(wire)?;
    let e = surface.expiry(0).unwrap();
    invalid(e.dual_greeks(Put, 0.));
    invalid(e.surface_greeks(Put, 0.));
    check_sticky(surface.interpolate_expiry(0.5)?, Put, 0.125)?;
    let g = check_dual(surface.interpolate_expiry(0.5)?, Put, 0.125, 1e-3)?;
    let x = f64::from_bits(1);
    // Scale before dividing the smallest positive strike by the join.
    let deep = scaled
        .expiry(0)
        .unwrap()
        .surface_greeks_with(Put, x, Spot)?;
    let put = 5e-7 * (x * 1e200 / 0.3) * (x.sqrt() / 0.3_f64.sqrt()).sqrt();
    check_relative(deep.sticky_moneyness_delta, -0.25 * put, 1e-12);
    check_relative(
        deep.sticky_moneyness_gamma,
        1.25 * 0.25 * put * 1e200,
        1e-12,
    );
    let tiny = e.dual_greeks(Put, x)?;
    let slope = (1.25 * 5e-7 / 0.3) * (x.sqrt() / 0.3_f64.sqrt()).sqrt();
    assert_relative_eq!(tiny.delta, slope, epsilon = 0., max_relative = 1e-13);
    assert!(tiny.gamma > g.gamma && tiny.gamma.is_finite(), "{tiny:?}");
    let join = e.dual_greeks(Put, 0.3)?;
    assert_abs_diff_eq!(join.delta, 0., epsilon = 1e-14);
    assert_abs_diff_eq!(join.gamma, 0., epsilon = 1e-13);
    let sticky = e.surface_greeks(Put, 0.3)?;
    assert_abs_diff_eq!(sticky.sticky_moneyness_delta, 5e-7, epsilon = 1e-14);
    assert_abs_diff_eq!(sticky.sticky_moneyness_gamma, 0., epsilon = 1e-13);

    // At half scale the contracted CDF is proportional to sqrt(x).
    let short = surface.interpolate_expiry(0.125)?;
    let k = 0.2;
    let g = check_dual(short, Put, k, 1e-3)?;
    check_sticky(short, Put, k)?;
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
    let sticky = e.surface_greeks(Call, 1e300)?;
    check_relative(sticky.sticky_moneyness_gamma, expected, 1e-14);
    check_relative(sticky.sticky_moneyness_delta, 2. * expected, 1e-14);
    check_sticky(slow.interpolate_expiry(0.5)?, Call, 1e300)?;

    // At lambda*x = 1, the two terms of delta each round to 1 ulp (sum 2)
    // while their combined (1 + lambda*x)*c form rounds to 3 ulps.
    let wing = exponential_wing(triangle_snapshot(1., 1., 1.), 1e-5, f64::from_bits(4))?;
    let same = repeated_smile(wing)?;
    for t in [0.5, 0.75] {
        let g = same.interpolate_expiry(t)?.surface_greeks(Call, 1e5)?;
        assert_eq!(g.sticky_moneyness_delta, f64::from_bits(3));
    }

    let fast = exponential_wing(triangle_snapshot(1., 1., 1.), 1e6, 1e-17)?;
    let e = fast.expiry(0).unwrap();
    let k = 1.75 + 710. / 1e6;
    assert_eq!(e.european_price(Call, k)?, 0.);
    let g = e.dual_greeks(Call, k)?;
    let log_c = 1e-17_f64.ln() - 1e6 * (k - 1.75);
    assert_relative_eq!(g.delta, -(log_c + 1e6_f64.ln()).exp(), epsilon = 0.);
    assert_relative_eq!(g.gamma, (log_c + 1e12_f64.ln()).exp(), epsilon = 0.);
    let sticky = e.surface_greeks(Call, k)?;
    let gamma = (log_c + 2. * (1e6 * k).ln()).exp();
    check_relative(sticky.sticky_moneyness_gamma, gamma, 1e-10);
    assert_eq!(e.surface_greeks(Call, f64::MAX)?.sticky_moneyness_delta, 0.);
    let join = e.dual_greeks(Call, 1.75)?;
    let sticky = e.surface_greeks(Call, 1.75)?;
    assert_abs_diff_eq!(sticky.sticky_moneyness_gamma, 0., epsilon = 1e-14);
    assert_abs_diff_eq!(join.gamma, 0., epsilon = 1e-14);
    assert_abs_diff_eq!(join.delta, 0., epsilon = 1e-14);
    Ok(())
}

// E[sqrt(Z)] for the symmetric triangle on [0.5, 1.5]. The slow wings
// used below contribute less than one ulp to this moment.
fn triangle_sqrt_mean() -> f64 {
    (16. / 15.) * (0.5_f64.powf(2.5) + 1.5_f64.powf(2.5) - 2.)
}

#[test]
fn contracted_exponential_density_survives_underflow_in_original_coordinates() -> TestResult {
    // At z near 1/lambda the original density rounds to zero. After
    // contraction x is of order sqrt(z), bringing gamma back into range.
    let surface = exponential_wing(triangle_snapshot(1., 1., 1.), 1e-180, 5e-9)?;
    let short = surface.interpolate_expiry(0.125)?;
    let k = 1e90;
    let g = check_dual(short, Call, k, 1e-3)?;
    check_sticky(short, Call, k)?;
    check_sticky(short, Call, 2e90 / triangle_sqrt_mean())?; // lambda*z = 4
    let far = short.surface_greeks(Put, f64::MAX)?;
    assert_eq!(
        (far.sticky_moneyness_delta, far.sticky_moneyness_gamma),
        (-1., 0.)
    );
    assert!(g.gamma.is_normal() && g.gamma > 0., "{g:?}");
    let d = short.distribution();
    assert_relative_eq!(d.density(k), g.gamma, epsilon = 0., max_relative = 1e-12);
    let log_pdf = d.log_returns().density(k.ln());
    assert_relative_eq!(log_pdf, k * g.gamma, epsilon = 0., max_relative = 1e-12);
    Ok(())
}

#[test]
fn contracted_call_delta_survives_zero_tail_mass_at_finite_strikes() -> TestResult {
    let (lambda, call) = (1e-305_f64, 1e-20);
    let surface = exponential_wing(triangle_snapshot(1., 1., 1.), lambda, call)?;
    let short = surface.interpolate_expiry(0.125)?;
    assert_eq!(lambda * call, 0.);
    // For s = 1/2 the upper gamma reduces to erfc. Multiply x into
    // lambda before the tiny wing premium to keep the reference in range.
    for z in [1e205_f64, 4. / lambda] {
        let u = lambda * z;
        let x = z.sqrt() / triangle_sqrt_mean();
        let tail = (x * lambda) * call * (-u).exp();
        let factor = 1. + 0.5 * (PI / u).sqrt() * u.exp() * libm::erfc(u.sqrt());
        let g = short.surface_greeks(Call, x)?;
        check_relative(g.sticky_moneyness_delta, tail * factor, 1e-12);
    }
    Ok(())
}

#[test]
fn contracted_call_delta_is_continuous_across_an_underflowing_wing_join() -> TestResult {
    for (lambda, call, s) in [(1e-305_f64, 1e-20, 0.5), (1e-320, 5e-7, 0.999)] {
        let surface = exponential_wing(triangle_snapshot(1., 1., 1.), lambda, call)?;
        let short = surface.interpolate_expiry(0.5 * s * s)?;
        assert_eq!(lambda * call, 0.);
        // The triangle sets the contracted scale. In the flat region only
        // the exponential tail contributes, with E[T^s] = Gamma(1+s).
        let mean = 4. * (0.5_f64.powf(2. + s) + 1.5_f64.powf(2. + s) - 2.) / ((1. + s) * (2. + s));
        let join = (1.75_f64.powf(s) / mean).to_bits();
        let expected = call * lambda.powf(1. - s) * libm::tgamma(1. + s) / mean;
        // Straddle rounding in the independent join estimate one ULP at a time.
        let mut previous = f64::INFINITY;
        for bits in join - 8..=join + 8 {
            let x = f64::from_bits(bits);
            let delta = short.surface_greeks(Call, x)?.sticky_moneyness_delta;
            check_relative(delta, expected, 1e-12);
            assert!(
                delta <= previous,
                "x={x}, delta={delta}, previous={previous}"
            );
            let put = short.surface_greeks(Put, x)?.sticky_moneyness_delta;
            check_relative(delta - put, 1., 1e-14);
            previous = delta;
        }
    }
    Ok(())
}

#[test]
fn contracted_put_delta_retains_the_power_moment_across_a_density_gap() -> TestResult {
    let (left, alpha, put) = (0.25_f64, 1.00001, 0.0125);
    let k = alpha - 1.;
    let weight = alpha * put / left;
    // Give the rest of the mass to a symmetric triangle centered so E[Z] = 1.
    let mass = 1. - weight;
    let center = (1. - k * put) / mass;
    let (a, b) = (center - 0.5, center + 0.5);
    let mut wire = triangle_snapshot(1., 1., 1.);
    let row = &mut wire["expiries"][0];
    row["left_tail_alpha"] = json!(alpha);
    row["left_tail_put"] = json!(put);
    row["breakpoints"] = json!([left, a, center, b, 1.75]);
    let c = 1. - left + put;
    let c1 = c - mass * (a - left) / 3.;
    let c2 = mass * (b - left) / 3.;
    row["controls"] = json!([c, c1, c2, 0., 0., 0., 0.]);
    let surface = restore(wire)?;
    let short = surface.interpolate_expiry(0.125)?;
    let power = weight * left.sqrt() * k / (k + 0.5);
    let triangle = (16. / 15.) * (a.powf(2.5) + b.powf(2.5) - 2. * center.powf(2.5));
    let mean = power + mass * triangle;
    let x = 0.4_f64.sqrt() / mean;
    let g = short.surface_greeks(Put, x)?;
    check_relative(g.sticky_moneyness_delta, -power / mean, 1e-9);
    Ok(())
}

#[test]
fn contracted_atm_put_retains_a_tiny_moment_in_a_density_gap() -> TestResult {
    // The power wing and the triangle each carry half the mass, but the
    // power wing contributes only about one ulp to the first moment.
    let mut wire = triangle_snapshot(1., 1., 1.);
    let row = &mut wire["expiries"][0];
    let k = f64::EPSILON;
    let h = 3. / 16.;
    row["left_tail_alpha"] = json!(1. + k);
    row["left_tail_put"] = json!(0.0625 / (1. + k));
    row["breakpoints"] = json!([0.125, 2. - h, 2., 2. + h, 3.]);
    row["controls"] = json!([0.9375, 0.65625, 0.34375, 0., 0., 0., 0.]);
    let surface = restore(wire)?;
    let short = surface.interpolate_expiry(0.125)?;
    let power = 0.125_f64.sqrt() * k / (k + 0.5);
    let triangle =
        4. / (15. * h * h) * ((2_f64 - h).powf(2.5) + (2_f64 + h).powf(2.5) - 2. * 2_f64.powf(2.5));
    let g = short.surface_greeks(Put, 1.)?;
    check_relative(g.sticky_moneyness_delta, -power / (power + triangle), 1e-12);
    Ok(())
}

#[test]
fn dominant_right_wing_preserves_tiny_put_deltas_above_the_forward() -> TestResult {
    let (left, right, lambda) = (0.125_f64, 1.5_f64, 1e-10_f64);
    let alpha = 1. + f64::EPSILON;
    let call = (1. - left + left / alpha) / (1. + lambda * (right - left + left / alpha));
    let put = (1. - lambda * call) * left / alpha;
    let mut wire = triangle_snapshot(1., 1., 1.);
    let row = &mut wire["expiries"][0];
    row["breakpoints"] = json!([left, 0.5, 1., 1.25, right]);
    row["left_tail_alpha"] = json!(alpha);
    row["left_tail_put"] = json!(put);
    row["right_tail_lambda"] = json!(lambda);
    // Distances from the right join to the Greville points, in units of 1/24.
    // A linear call between the wings has zero spline density.
    let controls = [33., 30., 23., 14., 6., 2., 0.].map(|i| call + lambda * call * i / 24.);
    row["controls"] = json!(controls);
    let surface = restore(wire)?;
    let short = surface.interpolate_expiry(0.405)?;
    let k = alpha - 1.;
    let power = (1. - lambda * call) * left.powf(0.9) * k / (k + 0.9);
    let mean = power + call * lambda.powf(0.1) * (lambda * right).exp() * libm::tgamma(1.9);
    let mut previous = 0.;
    for z in [right - 1e-12, right, right + 1e-12, 2., 2.3, 100.] {
        let x = z.powf(0.9) / mean;
        let delta = short.surface_greeks(Put, x)?.sticky_moneyness_delta;
        // On this interval exp(-lambda * (z - right)) differs from one by < 1e-8.
        let tail = call * lambda * lambda * (z.max(right).powf(1.9) - right.powf(1.9)) / 1.9;
        check_relative(delta, -(power + tail) / mean, 1e-8);
        assert!(
            delta < 0. && delta <= previous,
            "z={z}, delta={delta}, previous={previous}"
        );
        previous = delta;
    }
    Ok(())
}

#[test]
fn dominant_power_wing_preserves_tiny_call_deltas_at_the_join() -> TestResult {
    let left = 0.99_f64;
    // A triangular density about 1e-6 wide. Quantize its call increment
    // first so the rounded spline controls still match the wing density.
    let increment = (1e-12 / (3. * left * f64::EPSILON)).round() * f64::EPSILON;
    let b = left + (3. * left * increment).sqrt();
    let h = b - left;
    let put = left * left / (3. * b);
    let call = 1. - left + put - increment;
    let mut wire = triangle_snapshot(1., 1., 1.);
    let row = &mut wire["expiries"][0];
    row["breakpoints"] = json!([left, b, 1., 1.25, 1.5]);
    row["left_tail_alpha"] = json!(3.);
    row["left_tail_put"] = json!(put);
    row["right_tail_lambda"] = json!(1e-50);
    row["controls"] = json!([call + increment, call, call, call, call, call, call]);
    let surface = restore(wire)?;
    let short = surface.interpolate_expiry(0.125)?;
    let mass = 3. * increment / h;
    let weight = 3. * put / left;
    // Bracket the log join even when the nearest strike rounds up.
    let logs = short.distribution().log_returns();
    let log_end = logs.quantile(weight / (weight + mass)).unwrap();
    let end = log_end.exp();
    let bits = end.to_bits() - u64::from(end.ln() > log_end);
    // Integrate sqrt(Z / left) against the triangle, factoring out (u - 1)².
    let u = (b / left).sqrt();
    let upper = mass * (4. / 15.) * (((2. * u + 4.) * u + 6.) * u + 3.) / (u + 1.).powi(2);
    let expected = upper / (0.8 * weight + upper);
    let mut previous = f64::INFINITY;
    for i in bits - 1..=bits + 1 {
        let x = f64::from_bits(i);
        let delta = short.surface_greeks(Call, x)?.sticky_moneyness_delta;
        // The call loses five times the power share per unit of log strike
        // at the join. On the spline side the inverse strike also rounds.
        let slice = (1. - expected) * 5. * (log_end - x.ln());
        check_relative(
            delta,
            expected + slice,
            if i <= bits { 1e-12 } else { 1e-9 },
        );
        assert!(
            delta <= previous && delta > 0.,
            "x={x}, delta={delta}, previous={previous}"
        );
        previous = delta;
    }
    Ok(())
}

#[test]
fn contracted_right_wing_can_start_below_the_forward() -> TestResult {
    // A narrow symmetric triangle plus a small exponential tail. The tail
    // moves E[sqrt(Z)] past the square root of the right join.
    let h = 3. * 2_f64.powi(-26);
    let (right, call) = (1. + 2. * h, 16. * h);
    let mut wire = triangle_snapshot(1., 1., 1.);
    let row = &mut wire["expiries"][0];
    row["breakpoints"] = json!([1. - 2. * h, 1. - h, 1., 1. + h, right]);
    row["controls"] = json!([2. * h, 5. * h / 3., h, 0., 0., 0., 0.]);
    let surface = exponential_wing(wire, 1., call)?;
    let short = surface.interpolate_expiry(0.125)?;
    let moment = |z: f64| z.sqrt() + 0.5 * PI.sqrt() * z.exp() * libm::erfc(z.sqrt());
    // The triangle contributes 1 + O(h²) to the unnormalized moment.
    let mean = (1. + call * moment(right)) / (1. + call);
    let x = 1. - h;
    let z = (x * mean).powi(2);
    assert!(z > right && x < 1., "z={z}, right={right}, x={x}");
    let q = call * (right - z).exp() / (1. + call);
    let delta = q * moment(z) / mean;
    for (kind, expected) in [(Call, delta), (Put, delta - 1.)] {
        let g = short.surface_greeks(kind, x)?;
        check_relative(g.sticky_moneyness_delta, expected, 1e-12);
        check_relative(g.sticky_moneyness_gamma, 2. * x * z * q, 1e-12);
    }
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
    check_sticky(short, Put, x)?;
    check_sticky(short, Call, x)?;
    check_sticky(short, Call, 1.2)?;
    check_sticky(surface.interpolate_expiry(0.5 / 64.)?, Put, 0.97)?;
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
    let sticky = tiny.surface_greeks(Put, 1.)?;
    check_relative(-sticky.sticky_moneyness_delta, g.delta, 1e-13);
    assert_relative_eq!(sticky.sticky_moneyness_gamma, g.gamma, max_relative = 1e-13);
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
    let k = short.forward() * 1e155 / triangle_sqrt_mean();
    let g = short.dual_greeks(Call, k)?;
    let delta = -1e-127 / std::f64::consts::E;
    assert_relative_eq!(g.delta, delta, epsilon = 0., max_relative = 1e-10);
    assert_relative_eq!(g.gamma, -2. * delta / k, epsilon = 0., max_relative = 1e-10);
    // Include the conditional payoff even when the inverse strike overflows.
    let sticky = short.surface_greeks(Call, k)?;
    let tail = -k * delta;
    let factor = 1. + 0.5 * PI.sqrt() * std::f64::consts::E * libm::erfc(1.);
    check_relative(sticky.sticky_moneyness_delta, tail * factor, 1e-10);
    let gamma = 2. * tail / short.forward();
    check_relative(sticky.sticky_moneyness_gamma, gamma, 1e-10);

    let fast = exponential_wing(tiny_inverse(), 4., call)?;
    let e = fast.expiry(0).unwrap();
    let g = e.dual_greeks(Call, 201.75 * e.forward())?;
    // Split exp(-800) across two representable factors.
    let half = (-400_f64).exp();
    let delta = -4. * call * half * (half / e.forward());
    assert_relative_eq!(g.delta, delta, epsilon = 0., max_relative = 1e-12);
    assert_relative_eq!(g.gamma, -4. * delta / e.forward(), max_relative = 1e-12);
    let sticky = e.surface_greeks(Call, 201.75 * e.forward())?;
    let gamma = -4. * delta * 201.75_f64.powi(2);
    check_relative(sticky.sticky_moneyness_gamma, gamma, 1e-12);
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
    let sticky = short.surface_greeks(Put, 1e-223)?;
    let gamma = 18. * delta * (1e-223 / short.forward());
    check_relative(sticky.sticky_moneyness_gamma, gamma, 1e-12);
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

#[test]
fn flat_vol_recovers_black_sensitivities_with_negative_rates_and_yields() -> TestResult {
    let tick = 0.0001;
    let quotes = (60..=150)
        .map(f64::from)
        .flat_map(|k| {
            let c = reference_price(Call, 100., k, 0.5, 0.3, 1.);
            let p = c + k - 100.;
            [
                Quote::call(k, c - tick, c + tick),
                Quote::put(k, p - tick, p + tick),
            ]
        })
        .collect();
    let chain = OptionChain::new(
        ContractSpec::linear_spot(European),
        tick,
        vec![ExpiryQuotes::new(0.5, quotes)],
    );
    // Hold the fitted normalized smile fixed while changing only the carry.
    let mut wire = json!(unfold(&chain)?.surface.to_snapshot());
    wire["spot"] = json!(96.);
    let row = &mut wire["expiries"][0];
    row["forward"] = json!(100.);
    row["discount_factor"] = json!(1.02);
    row["prepaid_forward"] = json!(102.);
    let surface = restore(wire)?;
    let e = surface.expiry(0).unwrap();
    for (basis, m) in [(Forward, 1.), (DiscountedForward, 1.02), (Spot, 102. / 96.)] {
        for k in [90., 100., 110.] {
            let call = e.surface_greeks_with(Call, k, basis)?;
            let put = e.surface_greeks_with(Put, k, basis)?;
            let diff = call.sticky_moneyness_delta - put.sticky_moneyness_delta;
            assert_abs_diff_eq!(diff, m, epsilon = 1e-15);
            assert_eq!(call.sticky_moneyness_gamma, put.sticky_moneyness_gamma);
            let black = e.black_greeks_with(Call, k, basis)?.unwrap();
            assert_abs_diff_eq!(black.iv, 0.3, epsilon = 1e-4);
            assert_abs_diff_eq!(call.sticky_moneyness_delta, black.delta, epsilon = 5e-4);
            check_relative(call.sticky_moneyness_gamma, black.gamma, 0.02);
        }
    }
    Ok(())
}

#[test]
fn skew_correction_uses_the_strict_iv_slope_in_log_strike() -> TestResult {
    let surface = unfold(&load_fixture("ext_bimodal_event"))?.surface;
    let e = surface.expiry(0).unwrap();
    let spot = surface.carry().spot().unwrap();
    for p in [0.25, 0.75] {
        let k = e.distribution().quantile(p).unwrap();
        let h = 1e-5_f64;
        let up = e.iv(k * h.exp())?.unwrap();
        let down = e.iv(k * (-h).exp())?.unwrap();
        let slope = (up - down) * e.maturity().sqrt() / (2. * h);
        let s = e.iv(k)?.unwrap() * e.maturity().sqrt();
        let d1 = 0.5 * s - (k / e.forward()).ln() / s;
        let correction = (-0.5 * d1 * d1).exp() / std::f64::consts::TAU.sqrt() * slope;
        assert!(correction.abs() > 1e-3, "correction={correction}");
        for (basis, m) in [
            (Forward, 1.),
            (DiscountedForward, e.discount_factor().unwrap()),
            (Spot, e.prepaid_forward().unwrap() / spot),
        ] {
            for kind in [Call, Put] {
                let black = e.black_greeks_with(kind, k, basis)?.unwrap();
                let g = e.surface_greeks_with(kind, k, basis)?;
                let expected = black.delta - m * correction;
                assert_abs_diff_eq!(g.sticky_moneyness_delta, expected, epsilon = 1e-7);
                assert!(g.sticky_moneyness_gamma > 0., "{g:?}");
            }
        }
    }
    Ok(())
}

#[test]
fn positive_blend_cannot_hide_an_invalid_component_density() -> TestResult {
    // A deliberately loose fit leaves a negative density on the first expiry.
    let mut cfg = FitConfig::default();
    cfg.spline.solver_tol = 0.5;
    cfg.spline.density_smooth = 0.;
    let surface = unfold_with(&load_fixture("ext_ultra_low_vol"), &cfg)?.surface;
    let a = surface.expiry(0).unwrap();
    let b = surface.expiry(1).unwrap();
    let mid = surface.interpolate_expiry((a.maturity() + b.maturity()) / 2.)?;
    let x = 0.7;
    let low = a.distribution().normalized().density(x);
    let blended = mid.distribution().normalized().density(x);
    assert!(low < 0. && blended > 0., "{low} -> {blended}");
    b.surface_greeks(Call, x * b.forward())?;
    let err = mid.surface_greeks(Call, x * mid.forward()).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::SolverFailure);
    Ok(())
}

#[test]
fn spot_gamma_keeps_the_multiplier_and_underlying_separate() -> TestResult {
    // Both F/S and its reciprocal can have an unrepresentable square.
    for (f, d, spot) in [(1., 1e-200, 1e-200), (1., 1e307, 1e307), (1e307, 1., 1e307)] {
        let surface = triangle(f, d, spot)?;
        let e = surface.expiry(0).unwrap();
        let g = e.surface_greeks_with(Call, f, Spot)?;
        assert_relative_eq!(spot * g.sticky_moneyness_gamma, 2., max_relative = 1e-13);
        let g = e.surface_greeks(Call, f)?;
        assert_relative_eq!(f * g.sticky_moneyness_gamma, 2., max_relative = 1e-13);
    }

    // The normalized put underflows, but both spot sensitivities survive.
    let mut wire = triangle_snapshot(1., 1., 1e-200);
    wire["expiries"][0]["left_tail_put"] = json!(5e-8);
    let surface = restore(wire)?;
    let e = surface.expiry(0).unwrap();
    let k = 1e-200;
    assert_eq!(e.european_price(Put, k)?, 0.);
    let g = e.surface_greeks_with(Put, k, Spot)?;
    let magnitude = 5e-8 * 16.;
    check_relative(-g.sticky_moneyness_delta / k, magnitude, 1e-12);
    check_relative(g.sticky_moneyness_gamma, 2. * magnitude, 1e-12);
    Ok(())
}
