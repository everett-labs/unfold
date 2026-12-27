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

//! Fixed-IV Black Greeks for listed and interpolated European-equivalent prices.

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
    restore(json!({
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
    }))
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
            for basis in bases {
                for k in [0., -0., -1., f64::NAN, inf, -inf, tiny] {
                    invalid(e.black_greeks_with(Call, k, basis));
                    invalid(node.black_greeks_with(Call, k, basis));
                }
            }
            for kind in [Call, Put] {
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
fn futures_style_margin_ignores_discount_roundoff() -> TestResult {
    let surface = unfold(&load_fixture("syn_futures_style_margin"))?.surface;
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
    for kind in [Call, Put] {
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

    let tiny = triangle(2e-308, 2.5, 1.)?;
    let e = tiny.expiry(0).unwrap();
    invalid(e.black_greeks(Call, f64::MAX));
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
            }
        }
    }
    Ok(())
}
