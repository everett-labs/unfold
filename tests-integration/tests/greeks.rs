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

//! European-equivalent Black Greeks hold IV fixed, surface Greeks hold the
//! smile fixed in K/F, and dual Greeks differentiate native European premiums.

use std::f64::consts::TAU;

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
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::European;
use unfold_core::Expiry;
use unfold_core::ExpiryQuotes;
use unfold_core::InterpolatedExpiry;
use unfold_core::OptionChain;
use unfold_core::OptionKind;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::Quote;
use unfold_core::Surface;
use unfold_core::SurfaceSnapshot;
use unfold_core::unfold;

fn restore(wire: Value) -> TestResult<Surface> {
    let snapshot: SurfaceSnapshot = serde_json::from_value(wire)?;
    Ok(Surface::from_snapshot(snapshot)?)
}

fn triangle() -> Value {
    json!({
        "version": 1, "spot": 1., "default_min_tree_steps": 75, "solver_tol": 1e-8,
        "spec": {"exercise":"european", "premium_style":"upfront",
                 "settlement":"linear", "underlying":"spot"},
        "expiries": [{
            "maturity": 0.5, "quote_selection": "all", "forward": 1.,
            "prepaid_forward": 1., "discount_factor": 1., "dividend_pv_step": 0.,
            "carry_source": {"kind":"joint_fit", "parity_pairs": 3},
            "width": 0.2, "quoted_strike_range": [0.8, 1.2],
            "breakpoints": [0.25, 0.5, 1., 1.5, 1.75],
            "controls": [0.75, 2. / 3., 5. / 12., 0., 0., 0., 0.],
            "left_tail_alpha": 2., "right_tail_lambda": 4., "left_tail_put": 0.
        }]
    })
}

// Density min(x, 2-x) on [0, 2]. Its put is x³/6 below one.
fn power_triangle(join: f64) -> Value {
    let mut wire = triangle();
    let row = &mut wire["expiries"][0];
    let put = join.powi(3) / 6.;
    row["breakpoints"] = json!([join, 1., 1.25, 1.5, 2.]);
    row["controls"] = json!([
        1. - join + put,
        (2. - join).powi(2) / 6.,
        (2. - join) / 8.,
        1. / 16.,
        0.,
        0.,
        0.
    ]);
    row["left_tail_alpha"] = json!(3.);
    row["left_tail_put"] = json!(put);
    wire
}

const FIXTURES: [(&str, bool, bool); 5] = [
    ("ext_bimodal_event", true, true),
    ("syn_american_discrete_div", true, true),
    ("ext_limit_up_fut", true, false),
    ("syn_futures_style_margin", true, false),
    ("syn_crypto_inverse_pure", false, false),
];

fn invalid<T: std::fmt::Debug>(result: unfold_core::Result<T>) {
    assert_eq!(result.unwrap_err().kind(), ErrorKind::InvalidInput);
}

#[test]
fn contracts_validate_basis_before_iv_and_require_strictly_positive_ratios() -> TestResult {
    for (name, discounted, spot) in FIXTURES {
        let chain = load_fixture(name);
        assert!(chain.spot_ref.is_some());
        let surface = unfold(&chain)?.surface;
        for e in surface.expiries() {
            let listed = surface.interpolate_expiry(e.maturity())?;
            let f = e.forward();
            let far = f * 1e100;
            assert_eq!(e.iv(far)?, None);
            assert_eq!(e.black_greeks(Call, far)?, None);
            for k in [
                0.,
                -0.,
                -1.,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::from_bits(1),
            ] {
                invalid(e.black_greeks(Call, k));
                invalid(e.black_greeks_with(Put, k, Forward));
                invalid(e.surface_greeks(Call, k));
                invalid(e.surface_greeks_with(Put, k, Forward));
                invalid(e.dual_greeks(Call, k));
                invalid(listed.black_greeks(Call, k));
                invalid(listed.black_greeks_with(Put, k, Forward));
                invalid(listed.surface_greeks(Call, k));
                invalid(listed.surface_greeks_with(Put, k, Forward));
                invalid(listed.dual_greeks(Call, k));
            }
            for kind in [Call, Put] {
                for k in [f, far] {
                    assert_eq!(e.black_greeks(kind, k)?, listed.black_greeks(kind, k)?);
                    assert_eq!(e.surface_greeks(kind, k)?, listed.surface_greeks(kind, k)?);
                    let dual = e.dual_greeks(kind, k)?;
                    assert_eq!(dual, listed.dual_greeks(kind, k)?);
                    assert!(dual.delta.is_finite() && dual.gamma.is_finite() && dual.gamma >= 0.);
                    for (basis, supported) in [
                        (Forward, true),
                        (DiscountedForward, discounted),
                        (Spot, spot),
                    ] {
                        if !supported {
                            invalid(e.black_greeks_with(kind, k, basis));
                            invalid(e.surface_greeks_with(kind, k, basis));
                            invalid(listed.black_greeks_with(kind, k, basis));
                            invalid(listed.surface_greeks_with(kind, k, basis));
                            continue;
                        }
                        let black = e.black_greeks_with(kind, k, basis)?;
                        assert_eq!(black, listed.black_greeks_with(kind, k, basis)?);
                        assert_eq!(black.map(|g| g.iv), e.iv(k)?);
                        let sm = e.surface_greeks_with(kind, k, basis)?;
                        assert_eq!(sm, listed.surface_greeks_with(kind, k, basis)?);
                        assert_eq!(sm.basis, basis);
                        assert!(sm.sticky_moneyness_delta.is_finite());
                        assert!(
                            sm.sticky_moneyness_gamma.is_finite()
                                && sm.sticky_moneyness_gamma >= 0.
                        );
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
    let d = if basis == Forward {
        1.
    } else {
        e.discount_factor().unwrap_or(1.)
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
    assert_abs_diff_eq!(
        call.premium_adjusted_delta - put.premium_adjusted_delta,
        m * k / f,
        epsilon = 1e-15
    );
    assert_eq!(call.gamma, put.gamma);
    assert_eq!(call.vega, put.vega);
    assert_eq!(call.vanna, put.vanna);
    assert_eq!(call.volga, put.volga);
    assert_abs_diff_eq!(
        call.theta - put.theta,
        q * d * f - r * d * k,
        epsilon = 1e-13 * f
    );
    Ok(())
}

#[test]
fn fixed_iv_greeks_match_independent_black_and_bsm_price_differences() -> TestResult {
    let mut wire = triangle();
    wire["spot"] = json!(0.96);
    wire["expiries"][0]["discount_factor"] = json!(1.1);
    wire["expiries"][0]["prepaid_forward"] = json!(1.1);
    for surface in [
        restore(wire)?,
        unfold(&load_fixture("ext_bimodal_event"))?.surface,
    ] {
        for fitted in surface.expiries() {
            let e = surface.interpolate_expiry(fitted.maturity())?;
            for basis in [Forward, DiscountedForward, Spot] {
                check_black(e, basis, surface.carry().spot().unwrap())?;
            }
        }
    }
    Ok(())
}

// Differentiate native premiums with respect to K, comparing in normalized
// units so coin and quote-currency contracts have the same error budget.
fn check_dual(e: InterpolatedExpiry<'_>, x: f64, premium: f64) -> TestResult {
    let f = e.forward();
    let k = f * x;
    let h = 2e-5 * k;
    let call = e.dual_greeks(Call, k)?;
    let put = e.dual_greeks(Put, k)?;
    assert_abs_diff_eq!((call.delta - put.delta) * f / premium, -1., epsilon = 1e-14);
    assert_eq!(call.gamma, put.gamma);
    assert!(call.gamma >= 0.);
    for (kind, g) in [(Call, call), (Put, put)] {
        let [lo, mid, hi] = [k - h, k, k + h].map(|strike| e.european_price(kind, strike).unwrap());
        let delta = (hi - lo) / (2. * h);
        let gamma = (hi - 2. * mid + lo) / (h * h);
        assert_abs_diff_eq!(g.delta * f / premium, delta * f / premium, epsilon = 2e-6);
        assert_relative_eq!(
            g.gamma * f * f / premium,
            gamma * f * f / premium,
            epsilon = 2e-5,
            max_relative = 2e-5
        );
    }
    Ok(())
}

#[test]
fn native_strike_derivatives_follow_the_spline_and_both_wings() -> TestResult {
    for (name, ..) in FIXTURES {
        let surface = unfold(&load_fixture(name))?.surface;
        let wire = serde_json::to_value(surface.to_snapshot())?;
        let row = &wire["expiries"][0];
        let grid = row["breakpoints"].as_array().unwrap();
        let left = grid[0].as_f64().unwrap();
        let right = grid.last().unwrap().as_f64().unwrap();
        let fitted = surface.expiry(0).unwrap();
        let e = surface.interpolate_expiry(fitted.maturity())?;
        let premium = if surface.spec().is_inverse() {
            1.
        } else {
            e.prepaid_forward().unwrap_or(e.forward())
        };
        for x in [0.97 * left, 1.0137, 1.03 * right] {
            check_dual(e, x, premium)?;
            for kind in [Call, Put] {
                let k = e.forward() * x;
                assert_eq!(fitted.dual_greeks(kind, k)?, e.dual_greeks(kind, k)?);
            }
        }
    }
    Ok(())
}

#[test]
fn margin_uses_exact_stored_premium_scale_only_for_strike_derivatives() -> TestResult {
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
    let listed = restored.interpolate_expiry(e.maturity())?;
    check_dual(listed, 1.0137, d * k)?;
    let call = e.dual_greeks(Call, k)?;
    assert_eq!(listed.dual_greeks(Call, k)?, call);
    assert_abs_diff_eq!(
        call.delta - e.dual_greeks(Put, k)?.delta,
        -d,
        epsilon = 1e-15
    );
    let mut black = e.black_greeks(Call, k)?.unwrap();
    black.basis = DiscountedForward;
    assert_eq!(
        e.black_greeks_with(Call, k, DiscountedForward)?,
        Some(black)
    );
    let mut sm = e.surface_greeks(Call, k)?;
    sm.basis = DiscountedForward;
    assert_eq!(e.surface_greeks_with(Call, k, DiscountedForward)?, sm);
    Ok(())
}

#[test]
fn margin_blend_uses_the_delivery_forward_for_both_premium_and_hedge_units() -> TestResult {
    let mut expiries = Vec::new();
    for t in [0.25, 0.5] {
        let mut quotes = Vec::new();
        for k in (80..=120).step_by(5).map(f64::from) {
            let call = reference_price(Call, 100., k, t, 0.3, 1.);
            let put = call + k - 100.;
            quotes.push(Quote::call(k, call - 0.005, call + 0.005));
            quotes.push(Quote::put(k, put - 0.005, put + 0.005));
        }
        let mut row = ExpiryQuotes::new(t, quotes);
        row.delivery = Some("A".into());
        row.public_forward = Some(100.);
        expiries.push(row);
    }
    let chain = OptionChain::new(
        ContractSpec::linear_futures(European, FuturesStyle),
        0.01,
        expiries,
    );
    let surface = unfold(&chain)?.surface;
    let e = surface.interpolate_expiry(0.375)?;
    let f = e.forward();
    let k = 1.0137 * f;
    check_dual(e, k / f, f)?;
    let mut black = e.black_greeks(Call, k)?.unwrap();
    black.basis = DiscountedForward;
    assert_eq!(
        e.black_greeks_with(Call, k, DiscountedForward)?,
        Some(black)
    );
    let mut sm = e.surface_greeks(Call, k)?;
    sm.basis = DiscountedForward;
    assert_eq!(e.surface_greeks_with(Call, k, DiscountedForward)?, sm);
    let dual = e.dual_greeks(Call, k)?;
    assert_abs_diff_eq!(
        f * sm.sticky_moneyness_delta + k * dual.delta,
        e.european_price(Call, k)?,
        epsilon = 1e-12
    );
    assert_relative_eq!(
        sm.sticky_moneyness_gamma,
        (k / f).powi(2) * dual.gamma,
        max_relative = 1e-14
    );
    Ok(())
}

#[test]
fn dividend_policy_changes_target_carry_for_the_blended_smile() -> TestResult {
    let surface = unfold(&load_fixture("syn_american_discrete_div"))?.surface;
    let carry = surface.carry();
    let t = carry.dividends().unwrap()[0].estimated_time;
    assert_ne!(carry.forwards()[0], carry.forwards()[1]);
    let smooth = surface.interpolate_expiry(t)?;
    let discrete = surface.interpolate_expiry_with(
        t,
        CarryQuery {
            dividends: DividendPolicy::DiscreteAtEstimatedTime,
            ..Default::default()
        },
    )?;
    assert_ne!(smooth.prepaid_forward(), discrete.prepaid_forward());
    for e in [smooth, discrete] {
        let spot = carry.spot().unwrap();
        let a = e.prepaid_forward().unwrap();
        let f = e.forward();
        check_dual(e, 1.0137, a)?;
        for basis in [Forward, DiscountedForward, Spot] {
            check_black(e, basis, spot)?;
        }
        let sm = e.surface_greeks_with(Call, f, Spot)?;
        let dual = e.dual_greeks(Call, f)?;
        assert_abs_diff_eq!(
            sm.sticky_moneyness_delta * spot + f * dual.delta,
            e.european_price(Call, f)?,
            epsilon = 1e-12
        );
        assert_relative_eq!(
            sm.sticky_moneyness_gamma,
            dual.gamma * (f / spot).powi(2),
            max_relative = 1e-14
        );
    }
    Ok(())
}

#[test]
fn tight_flat_vol_quotes_recover_fixed_iv_delta_and_gamma() -> TestResult {
    let tick = 1e-4;
    let mut quotes = Vec::new();
    for k in (55..=195).map(f64::from) {
        let call = reference_price(Call, 100., k, 0.5, 0.25, 1.);
        let put = call + k - 100.;
        quotes.push(Quote::call(k, call - tick, call + tick));
        quotes.push(Quote::put(k, put - tick, put + tick));
    }
    let chain = OptionChain::new(
        ContractSpec::linear_spot(European),
        tick,
        vec![ExpiryQuotes::new(0.5, quotes)],
    );
    let surface = unfold(&chain)?.surface;
    let e = surface.expiry(0).unwrap();
    for k in [92., 100., 108.] {
        for kind in [Call, Put] {
            for basis in [Forward, DiscountedForward, Spot] {
                let sm = e.surface_greeks_with(kind, k, basis)?;
                let black = e.black_greeks_with(kind, k, basis)?.unwrap();
                assert_abs_diff_eq!(black.iv, 0.25, epsilon = 1e-5);
                assert_abs_diff_eq!(sm.sticky_moneyness_delta, black.delta, epsilon = 1e-4);
                assert_relative_eq!(sm.sticky_moneyness_gamma, black.gamma, max_relative = 0.005);
            }
        }
    }
    Ok(())
}

#[test]
fn skew_corrects_delta_and_preserves_parity_and_euler_homogeneity() -> TestResult {
    let surface = unfold(&load_fixture("ext_bimodal_event"))?.surface;
    let e = surface.expiry(0).unwrap();
    let f = e.forward();
    let a = e.prepaid_forward().unwrap();
    for x in [0.973_f64, 1.028] {
        let k = x * f;
        let h = 1e-5_f64;
        let slope = (e.iv(k * h.exp())?.unwrap() - e.iv(k * (-h).exp())?.unwrap())
            * e.maturity().sqrt()
            / (2. * h);
        assert!(slope.abs() > 1e-3);
        for (basis, m) in [
            (Forward, 1.),
            (DiscountedForward, e.discount_factor().unwrap()),
            (Spot, a / surface.carry().spot().unwrap()),
        ] {
            let call = e.surface_greeks_with(Call, k, basis)?;
            let put = e.surface_greeks_with(Put, k, basis)?;
            assert_abs_diff_eq!(
                call.sticky_moneyness_delta - put.sticky_moneyness_delta,
                m,
                epsilon = 1e-15
            );
            assert_eq!(call.sticky_moneyness_gamma, put.sticky_moneyness_gamma);
            assert!(call.sticky_moneyness_gamma >= 0.);
            for (kind, sm) in [(Call, call), (Put, put)] {
                let black = e.black_greeks_with(kind, k, basis)?.unwrap();
                let s = black.iv * e.maturity().sqrt();
                let d1 = (s * s / 2. - x.ln()) / s;
                let phi = (-d1 * d1 / 2.).exp() / TAU.sqrt();
                assert_abs_diff_eq!(
                    sm.sticky_moneyness_delta,
                    black.delta - m * phi * slope,
                    epsilon = 2e-7
                );
                if basis == DiscountedForward {
                    let dual = e.dual_greeks(kind, k)?;
                    assert_abs_diff_eq!(
                        e.european_price(kind, k)?,
                        f * sm.sticky_moneyness_delta + k * dual.delta,
                        epsilon = 1e-12
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn inverse_coin_hedges_distinguish_fixed_iv_from_sticky_moneyness() -> TestResult {
    let surface = unfold(&load_fixture("syn_crypto_inverse_pure"))?.surface;
    let e = surface.expiry(0).unwrap();
    let f = e.forward();
    let k = 1.035 * f;
    let dist = e.distribution();
    for (kind, slope) in [(Call, -dist.prob_above(k)), (Put, dist.cdf(k))] {
        let dual = e.dual_greeks(kind, k)?;
        assert_abs_diff_eq!(f * dual.delta, slope, epsilon = 2e-6);
        let black = e.black_greeks(kind, k)?.unwrap();
        let sm = e.surface_greeks(kind, k)?;
        let coin = e.european_price(kind, k)?;
        let fixed = |bump| reference_price(kind, bump, k, e.maturity(), black.iv, 1.) / bump;
        let sticky = |bump| e.european_price(kind, k * (f / bump)).unwrap();
        let h = f * 1e-6;
        let fixed_delta = f * (fixed(f + h) - fixed(f - h)) / (2. * h);
        let sticky_delta = f * (sticky(f + h) - sticky(f - h)) / (2. * h);
        assert_abs_diff_eq!(fixed_delta, black.premium_adjusted_delta, epsilon = 1e-8);
        assert_abs_diff_eq!(
            sticky_delta,
            sm.sticky_moneyness_delta - coin,
            epsilon = 1e-8
        );
        assert_abs_diff_eq!(
            sm.sticky_moneyness_delta - coin,
            -k * dual.delta,
            epsilon = 1e-14
        );
        assert!((fixed_delta - sticky_delta).abs() > 1e-4);
    }
    Ok(())
}

fn slow_exponential(rate: f64) -> TestResult<Surface> {
    let mut wire = triangle();
    let row = &mut wire["expiries"][0];
    row["right_tail_lambda"] = json!(rate);
    for control in row["controls"].as_array_mut().unwrap() {
        *control = json!(control.as_f64().unwrap() + 5e-9);
    }
    restore(wire)
}

#[test]
fn slow_exponential_decay_preserves_the_weighted_wing_density() -> TestResult {
    let surface = slow_exponential(1e-300)?;
    let e = surface.expiry(0).unwrap();
    let g = e.surface_greeks(Call, 1e300)?;
    let expected = 5e-9 / std::f64::consts::E;
    assert_relative_eq!(
        g.sticky_moneyness_gamma,
        expected,
        epsilon = 0.,
        max_relative = 1e-14
    );
    assert_relative_eq!(
        g.sticky_moneyness_delta,
        2. * expected,
        epsilon = 0.,
        max_relative = 1e-14
    );
    let dual = e.dual_greeks(Call, 1e300)?;
    assert_eq!(dual.gamma, 0.);
    assert_relative_eq!(
        dual.delta * 1e300,
        -expected,
        epsilon = 0.,
        max_relative = 1e-14
    );
    Ok(())
}

#[test]
fn contracted_exponential_wings_scale_density_before_rounding() -> TestResult {
    for (rate, s, x) in [(1e-300_f64, 0.99_f64, 1e297_f64), (1e-200, 0.1, 1e20)] {
        let surface = slow_exponential(rate)?;
        let e = surface.interpolate_expiry(0.5 * s * s)?;
        // Integrate z^s against the two linear spans and the exponential.
        // The shift by 1.75 in the exponential and its extra probability
        // mass affect the mean by less than 1e-200 at these rates.
        let mean = 4. * (1.5_f64.powf(s + 2.) - 2. + 0.5_f64.powf(s + 2.)) / ((s + 1.) * (s + 2.))
            + 5e-9 * rate.powf(1. - s) * libm::tgamma(1. + s);
        let u = rate * (x * mean).powf(1. / s);
        let log_return_density = u * (-u).exp() * 5e-9 * rate / s;
        let sticky = e.surface_greeks(Call, x)?.sticky_moneyness_gamma;
        let dual = e.dual_greeks(Call, x)?.gamma;
        assert!(sticky > 0.);
        assert_relative_eq!(sticky / (log_return_density * x), 1., max_relative = 2e-12);
        if s < 0.5 {
            assert_relative_eq!(dual / (log_return_density / x), 1., max_relative = 2e-12);
            assert_eq!(dual, e.distribution().density(x));
        }
    }
    Ok(())
}

// Match the left put value and slope by shifting a symmetric triangle
// carrying the remaining mass. Its density is zero at the left join.
fn fractional_power(left: f64, alpha: f64, put: f64, forward: f64) -> TestResult<Surface> {
    let mut wire = triangle();
    wire["spot"] = json!(forward);
    let row = &mut wire["expiries"][0];
    row["forward"] = json!(forward);
    row["prepaid_forward"] = json!(forward);
    row["left_tail_alpha"] = json!(alpha);
    row["left_tail_put"] = json!(put);
    let mass = 1. - alpha * put / left;
    let height = 1. - left + put;
    let center = left + height / mass;
    let h = (1. - left) * 2. / 3.;
    row["breakpoints"] = json!([left, center - h, center, center + h, center + 1.5 * h]);
    row["controls"] = json!([
        height,
        (2. * height + mass * h) / 3.,
        (height + mass * h) / 3.,
        0.,
        0.,
        0.,
        0.
    ]);
    restore(wire)
}

#[test]
fn fitted_fractional_power_slopes_keep_subnormal_strike_precision() -> TestResult {
    for (left, alpha, x) in [(0.7_f64, 1.5_f64, f64::from_bits(1)), (0.25, 1.0001, 0.125)] {
        let put = 1e-5;
        let surface = fractional_power(left, alpha, put, 1.)?;
        let e = surface.expiry(0).unwrap();
        let dual = e.dual_greeks(Put, x)?;
        let slope = alpha * put * x.powf(alpha - 1.) / left.powf(alpha);
        assert_relative_eq!(dual.delta / slope, 1., max_relative = 2e-13);
        assert_relative_eq!(
            dual.gamma * x / slope,
            alpha - 1.,
            epsilon = 0.,
            max_relative = 2e-13
        );
    }
    Ok(())
}

#[test]
fn contracted_power_density_keeps_a_small_mass_inside_the_exponential() -> TestResult {
    let alpha = 1.0001;
    let surface = fractional_power(0.25, alpha, 1e-5, 1e50)?;
    let e = surface.interpolate_expiry(0.125)?;
    let k = (alpha - 1.) / 0.5;
    let strike = 1e-260;
    let x = strike / e.forward();
    assert!(x.is_subnormal());
    // Integrate sqrt(z) against the shifted triangle and the left power
    // tail. The contracted CDF is weight * (x / end)^k.
    let weight = alpha * 1e-5 / 0.25;
    let center = 0.25 + (0.75 + 1e-5) / (1. - weight);
    let mean = (1. - weight)
        * 4.
        * ((center + 0.5).powf(2.5) - 2. * center.powf(2.5) + (center - 0.5).powf(2.5))
        / 3.75
        + weight * 0.5 * k / (1. + k);
    let expected = k * weight * (x * mean / 0.5).powf(k) / strike;
    let dual = e.dual_greeks(Put, strike)?;
    assert_relative_eq!(dual.gamma / expected, 1., max_relative = 2e-13);
    assert_relative_eq!(
        e.distribution().density(strike) / expected,
        1.,
        max_relative = 2e-13
    );
    Ok(())
}

#[test]
fn contracted_power_delta_retains_the_small_exponent_near_one() -> TestResult {
    let alpha = 1. + 1e-10;
    let surface = fractional_power(0.25, alpha, 1e-5, 1.)?;
    let e = surface.interpolate_expiry(0.125)?;
    let x = 0.2;
    let k = (alpha - 1.) / 0.5;
    let expected = -x * e.distribution().cdf(x) * k / (k + 1.);
    let put = e.surface_greeks(Put, x)?;
    assert_relative_eq!(
        put.sticky_moneyness_delta / expected,
        1.,
        max_relative = 1e-13
    );
    assert_eq!(
        e.surface_greeks(Call, x)?.sticky_moneyness_delta,
        1. + expected
    );
    Ok(())
}

#[test]
fn tiny_contraction_retains_subnormal_power_curvature() -> TestResult {
    let surface = restore(power_triangle(0.25))?;
    let s = 1e-17;
    let e = surface.interpolate_expiry(0.5 * s * s)?;
    let x = f64::from_bits(1_f64.to_bits() - 34);
    // For this triangle G(z) = z²/2 below one. At this scale the
    // recentering log E[Z^s] / s equals E[log Z] to machine precision.
    let mean_log = 2. * 2_f64.ln() - 1.5;
    let expected = (2. * (x.ln() / s + mean_log) - s.ln() - x.ln()).exp();
    let sticky = e.surface_greeks(Call, x)?.sticky_moneyness_gamma;
    let dual = e.dual_greeks(Call, x)?.gamma;
    assert!(sticky > 0. && sticky.is_subnormal());
    assert_relative_eq!(dual / expected, 1., max_relative = 1e-12);
    assert_relative_eq!(dual / sticky, 1., max_relative = 1e-12);
    assert_eq!(dual, e.distribution().density(x));
    Ok(())
}

fn scaled_triangle(f: f64, d: f64) -> TestResult<Surface> {
    let mut wire = triangle();
    let row = &mut wire["expiries"][0];
    row["forward"] = json!(f);
    row["discount_factor"] = json!(d);
    row["prepaid_forward"] = json!(d * f);
    restore(wire)
}

#[test]
fn subnormal_discounts_and_extreme_forwards_preserve_representable_greeks() -> TestResult {
    let f = 1e307;
    let d = f64::from_bits(1);
    let surface = scaled_triangle(f, d)?;
    let e = surface.expiry(0).unwrap();
    let a = d * f;
    let spot = e.black_greeks_with(Call, f, Spot)?.unwrap();
    let forward = e.black_greeks(Call, f)?.unwrap();
    assert_relative_eq!(spot.gamma / a, forward.gamma * f, max_relative = 1e-14);
    assert_relative_eq!(spot.vega / a, forward.vega / f, max_relative = 1e-14);
    assert!(spot.theta.is_finite());
    let sm = e.surface_greeks_with(Put, f, Spot)?;
    assert_relative_eq!(sm.sticky_moneyness_gamma / a, 2., max_relative = 1e-14);
    assert_eq!(e.dual_greeks(Call, f)?.gamma, 0.);
    let tiny = scaled_triangle(2e-308, 0.25)?;
    let e = tiny.expiry(0).unwrap();
    let k = e.forward();
    let dual = e.dual_greeks(Call, k)?;
    assert_relative_eq!(dual.gamma * k, 0.5, max_relative = 1e-14);
    invalid(e.black_greeks(Call, f64::MAX));
    invalid(e.black_greeks_with(Call, f64::MAX, Spot));
    invalid(e.surface_greeks(Call, f64::MAX));
    invalid(e.surface_greeks_with(Call, f64::MAX, Spot));
    invalid(e.dual_greeks(Call, f64::MAX));
    Ok(())
}

#[test]
fn unrepresentable_final_curvature_is_a_solver_failure() -> TestResult {
    // The physical density fits, but scaling by the discount overflows.
    let surface = scaled_triangle(2e-308, 2.5)?;
    let e = surface.expiry(0).unwrap();
    let f = e.forward();
    assert!(e.black_greeks(Call, f)?.unwrap().gamma.is_finite());
    assert!(
        e.surface_greeks(Call, f)?
            .sticky_moneyness_gamma
            .is_finite()
    );
    for error in [
        e.black_greeks_with(Call, f, DiscountedForward).unwrap_err(),
        e.surface_greeks_with(Put, f, DiscountedForward)
            .unwrap_err(),
        e.dual_greeks(Call, f).unwrap_err(),
    ] {
        assert_eq!(error.kind(), ErrorKind::SolverFailure);
    }
    Ok(())
}

#[test]
fn unequal_mass_blend_differentiates_prices_without_normalizing_slopes() -> TestResult {
    let mut wire = triangle();
    wire["expiries"][0]["left_tail_alpha"] = json!(1.0001);
    let mut second = wire["expiries"][0].clone();
    second["breakpoints"] = json!([0.25, 0.4, 1., 1.6, 1.75]);
    second["controls"] = json!([0.75, 0.7, 0.45, 0., 0., 0., 0.]);
    second["maturity"] = json!(1.);
    second["forward"] = json!(1.25);
    second["prepaid_forward"] = json!(1.25);
    second["left_tail_put"] = json!(8e-7);
    wire["expiries"].as_array_mut().unwrap().push(second);
    let surface = restore(wire)?;
    let e = surface.interpolate_expiry(0.75)?;
    let f = e.forward();
    check_dual(e, 0.85, f)?;
    let dual = e.dual_greeks(Call, f)?;
    assert_abs_diff_eq!(dual.delta, -0.5, epsilon = 1e-14);
    assert!((dual.delta + e.distribution().prob_above(f)).abs() > 1e-7);
    let sm = e.surface_greeks(Call, f)?;
    assert_abs_diff_eq!(
        sm.sticky_moneyness_delta,
        0.5 + (0.5 + 0.6) / 12.,
        epsilon = 1e-14
    );
    assert_abs_diff_eq!(
        f * sm.sticky_moneyness_gamma,
        (2. + 1. / 0.6) / 2.,
        epsilon = 1e-14
    );
    // The second component's left join has an analytic put value but a flat spline slope.
    let last = surface.expiry(1).unwrap();
    let join = 0.25 * last.forward();
    assert_abs_diff_eq!(last.dual_greeks(Put, join)?.delta, 0., epsilon = 1e-14);
    assert_abs_diff_eq!(
        last.surface_greeks(Put, join)?.sticky_moneyness_delta,
        8e-7,
        epsilon = 1e-14
    );
    Ok(())
}

#[test]
fn small_negative_knot_density_resolves_at_the_distribution_tolerance() -> TestResult {
    let mut wire = triangle();
    // Decrease the second slope on the flat left span.
    wire["expiries"][0]["controls"][2] = json!(5. / 12. - 1e-8);
    let surface = restore(wire)?;
    let e = surface.expiry(0).unwrap();
    assert_eq!(e.distribution().density(0.25), 0.);
    assert_eq!(e.dual_greeks(Call, 0.25)?.gamma, 0.);
    assert_eq!(e.surface_greeks(Put, 0.25)?.sticky_moneyness_gamma, 0.);
    Ok(())
}

#[test]
fn contracted_derivatives_follow_the_log_join_even_above_one() -> TestResult {
    for join in [0.25_f64, 31. / 32.] {
        let surface = restore(power_triangle(join))?;
        let t = surface.expiry(0).unwrap().maturity();
        let short = surface.interpolate_expiry(t / 4.)?;
        let mean = (4. * 2_f64.sqrt() - 2.) / 3.75;
        let end = join.sqrt() / mean;
        if join > 0.9 {
            assert!(end > 1.);
        }
        for x in [0.94, 1.07, (1. + end) / 2.] {
            check_dual(short, x, 1.)?;
            let sm = short.surface_greeks(Call, x)?;
            let dual = short.dual_greeks(Call, x)?;
            assert_abs_diff_eq!(
                sm.sticky_moneyness_delta + x * dual.delta,
                short.european_price(Call, x)?,
                epsilon = 1e-14
            );
            assert_relative_eq!(
                sm.sticky_moneyness_gamma,
                x * x * dual.gamma,
                max_relative = 1e-14
            );
            if x < end {
                assert_relative_eq!(
                    dual.gamma,
                    2. * mean.powi(4) * x.powi(3),
                    max_relative = 1e-12
                );
            }
        }
        let tiny = surface.interpolate_expiry(t * 1e-17 * 1e-17)?;
        let f = tiny.forward();
        for kind in [Call, Put] {
            let black = tiny.black_greeks(kind, f)?.unwrap();
            assert!(black.iv * tiny.maturity().sqrt() < 1e-8);
            assert!(black.gamma.is_finite() && black.gamma > 0.);
            let sm = tiny.surface_greeks(kind, f)?;
            let dual = tiny.dual_greeks(kind, f)?;
            assert_relative_eq!(sm.sticky_moneyness_gamma, dual.gamma, max_relative = 1e-13);
            assert!(dual.gamma.is_finite() && dual.gamma > 0.);
        }
    }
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
                let values = |e: Expiry<'_>| -> TestResult<_> {
                    Ok(serde_json::to_vec(&(
                        e.black_greeks(kind, k)?,
                        e.surface_greeks(kind, k)?,
                        e.dual_greeks(kind, k)?,
                    ))?)
                };
                assert_eq!(values(a)?, values(b)?);
            }
        }
    }
    Ok(())
}
