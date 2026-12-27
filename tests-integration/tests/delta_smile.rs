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

//! Signed delta queries must invert the strict European-equivalent smile,
//! preserve target carry, and distinguish missing IV from ambiguous strikes.

use std::f64::consts::SQRT_2;

use approx::assert_abs_diff_eq;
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
use unfold_core::DeltaPoint;
use unfold_core::DividendPolicy;
use unfold_core::ErrorKind;
use unfold_core::Expiry;
use unfold_core::InterpolatedExpiry;
use unfold_core::OptionKind;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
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

fn reference_delta(kind: OptionKind, x: f64, iv: f64, t: f64) -> f64 {
    let w = iv * iv * t;
    let d1 = (0.5 * w - x.ln()) / w.sqrt();
    let sign = if kind == Call { 1. } else { -1. };
    sign * 0.5 * libm::erfc(-sign * d1 / SQRT_2)
}

fn check_point(
    p: DeltaPoint,
    kind: OptionKind,
    target: f64,
    basis: DeltaBasis,
    m: f64,
    f: f64,
    t: f64,
) {
    assert_eq!(p.basis, basis);
    let expected = m * reference_delta(kind, p.strike / f, p.iv, t);
    assert_abs_diff_eq!(p.delta, expected, epsilon = 2e-15);
    assert_abs_diff_eq!(p.delta, target, epsilon = 1e-9);
}

fn check_invalid(e: Expiry<'_>, basis: DeltaBasis, m: f64) {
    for kind in [Call, Put] {
        for d in [
            0.,
            -0.,
            -0.1,
            m,
            1.01 * m,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let target = if kind == Call { d } else { -d };
            assert_eq!(
                e.smile_at_delta_with(kind, target, basis)
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidInput
            );
        }
    }
}

#[test]
fn contract_bases_validate_before_inversion_and_round_trip_signed_pillars() -> TestResult {
    for (name, discounted, spot) in [
        ("ext_bimodal_event", true, true),
        ("syn_american_discrete_div", true, true),
        ("ext_limit_up_fut", true, false),
        ("syn_futures_style_margin", true, false),
        ("syn_crypto_inverse_pure", false, false),
    ] {
        let chain = load_fixture(name);
        assert!(chain.spot_ref.is_some());
        let surface = unfold(&chain)?.surface;
        for e in surface.expiries() {
            let listed = surface.interpolate_expiry(e.maturity())?;
            for (basis, supported) in [
                (Forward, true),
                (DiscountedForward, discounted),
                (Spot, spot),
            ] {
                if !supported {
                    for d in [0.25, 1e-300] {
                        assert_eq!(
                            e.smile_at_delta_with(Call, d, basis).unwrap_err().kind(),
                            ErrorKind::InvalidInput
                        );
                        assert_eq!(
                            listed.iv_at_delta_with(Call, d, basis).unwrap_err().kind(),
                            ErrorKind::InvalidInput
                        );
                    }
                    continue;
                }
                let m = match basis {
                    Forward => 1.,
                    DiscountedForward if chain.spec.is_futures_style_margin() => 1.,
                    DiscountedForward => e.discount_factor().unwrap(),
                    Spot => e.prepaid_forward().unwrap() / surface.carry().spot().unwrap(),
                };
                check_invalid(e, basis, m);
                for kind in [Call, Put] {
                    let mut previous = f64::INFINITY;
                    for d in [0.10, 0.25, 0.50, 0.75, 0.90] {
                        let target = if kind == Call { d } else { d - 1. };
                        let p = e.smile_at_delta_with(kind, target, basis)?.unwrap();
                        check_point(p, kind, target, basis, m, e.forward(), e.maturity());
                        assert!(p.strike < previous, "{name} {p:?} after {previous}");
                        previous = p.strike;
                        assert_eq!(e.iv(p.strike)?, Some(p.iv));
                        assert_eq!(
                            e.strike_for_delta_with(kind, target, basis)?,
                            Some(p.strike)
                        );
                        assert_eq!(e.iv_at_delta_with(kind, target, basis)?, Some(p.iv));
                        assert_eq!(listed.smile_at_delta_with(kind, target, basis)?, Some(p));
                        if basis == Forward {
                            assert_eq!(e.smile_at_delta(kind, target)?, Some(p));
                            assert_eq!(e.strike_for_delta(kind, target)?, Some(p.strike));
                            assert_eq!(e.iv_at_delta(kind, target)?, Some(p.iv));
                            if chain.spec.is_futures_style_margin() {
                                assert_eq!(
                                    e.strike_for_delta_with(kind, target, DiscountedForward)?,
                                    Some(p.strike)
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn margin_discount_roundoff_does_not_change_the_analytic_multiplier() -> TestResult {
    let surface = unfold(&load_fixture("syn_futures_style_margin"))?.surface;
    let mut wire = serde_json::to_value(surface.to_snapshot())?;
    for row in wire["expiries"].as_array_mut().unwrap() {
        let discount = 1. + 1e-8;
        row["discount_factor"] = json!(discount);
        row["prepaid_forward"] = json!(discount * row["forward"].as_f64().unwrap());
    }
    let restored = restore(wire)?;
    let e = restored.expiry(0).unwrap();
    check_invalid(e, DiscountedForward, 1.);
    assert_eq!(
        e.strike_for_delta_with(Put, -0.25, DiscountedForward)?,
        e.strike_for_delta(Put, -0.25)?
    );
    Ok(())
}

#[test]
fn negative_rates_and_yields_allow_deltas_above_one_inside_their_own_bounds() -> TestResult {
    let mut wire = triangle();
    wire["spot"] = json!(0.96);
    wire["expiries"][0]["discount_factor"] = json!(1.1);
    wire["expiries"][0]["prepaid_forward"] = json!(1.1);
    let surface = restore(wire)?;
    let e = surface.expiry(0).unwrap();
    for (basis, m) in [(DiscountedForward, 1.1), (Spot, 1.1 / 0.96)] {
        check_invalid(e, basis, m);
        for (kind, d) in [(Call, 1.05), (Put, -1.05)] {
            let p = e.smile_at_delta_with(kind, d, basis)?.unwrap();
            check_point(p, kind, d, basis, m, e.forward(), e.maturity());
        }
    }
    assert_eq!(
        serde_json::to_value(DiscountedForward)?,
        json!("discounted_forward")
    );
    assert_eq!(serde_json::from_value::<DeltaBasis>(json!("spot"))?, Spot);
    assert_eq!(DeltaBasis::default(), Forward);
    Ok(())
}

#[test]
fn left_join_residual_reports_both_strikes_instead_of_selecting_one() -> TestResult {
    // The unequal-mass blend from #202. Only the second row has a left tail.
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
    let e = surface.expiry(1).unwrap();
    let target = -8.53990547e-6;
    // Independently solve against 8e-7 (4x)^1.0001 and (x-0.4)^3 / 2.16.
    for strike in [0.2788273339856389, 0.511941099129379] {
        let iv = e.iv(strike)?.unwrap();
        let delta = reference_delta(Put, strike / e.forward(), iv, e.maturity());
        assert_abs_diff_eq!(delta, target, epsilon = 1e-12);
    }
    let err = e.smile_at_delta(Put, target).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::SolverFailure);
    Ok(())
}

fn check_three_strikes(
    wire: Value,
    kind: OptionKind,
    target: f64,
    strikes: [f64; 3],
) -> TestResult {
    let surface = restore(wire)?;
    let e = surface.expiry(0).unwrap();
    for strike in strikes {
        let iv = e.iv(strike)?.unwrap();
        let delta = reference_delta(kind, strike / e.forward(), iv, e.maturity());
        assert_abs_diff_eq!(delta, target, epsilon = 1e-12);
    }
    assert_eq!(
        e.smile_at_delta(kind, target).unwrap_err().kind(),
        ErrorKind::SolverFailure
    );
    Ok(())
}

#[test]
fn positive_call_slope_exposes_two_spline_roots_and_a_right_tail_root() -> TestResult {
    let mut wire = triangle();
    let row = &mut wire["expiries"][0];
    // The last spline span ends with a slope of +9e-6.
    row["controls"] = json!([0.75, 2. / 3., 5. / 12., 7e-6, 2e-6, 4.25e-6, 5e-6]);
    row["right_tail_lambda"] = json!(0.1);
    check_three_strikes(
        wire,
        Call,
        1.32e-4,
        [1.495124056872, 1.667784013444, 1.818866054416],
    )
}

#[test]
fn negative_put_slope_exposes_two_spline_roots_and_a_left_tail_root() -> TestResult {
    let mut wire = triangle();
    let row = &mut wire["expiries"][0];
    // At the left join the put is continuous and its spline slope is -5e-6.
    row["controls"] = json!([0.7500006, 0.66666685, 0.41666785, 5e-6, 0., 0., 0.]);
    row["left_tail_alpha"] = json!(1.1);
    row["left_tail_put"] = json!(6e-7);
    check_three_strikes(
        wire,
        Put,
        -7.3e-6,
        [0.23856809762079, 0.26940308207707, 0.34180570543437],
    )
}

#[test]
fn coarse_contracted_strikes_cannot_substitute_for_a_matching_delta() -> TestResult {
    let surface = restore(power_triangle(0.25))?;
    let t = surface.expiry(0).unwrap().maturity();
    for (scale, target) in [
        (1e-17, -0.005),
        (1e-16, -0.15),
        (1e-17, -0.001),
        (1e-17, -0.01),
    ] {
        let tiny = surface.interpolate_expiry(t * scale * scale)?;
        assert_eq!(
            tiny.smile_at_delta(Put, target)?,
            None,
            "scale={scale}, target={target}"
        );
    }
    Ok(())
}

#[test]
fn delta_skipped_by_a_join_is_not_an_adjacent_strike_match() -> TestResult {
    let mut wire = triangle();
    let row = &mut wire["expiries"][0];
    row["left_tail_alpha"] = json!(1.0001);
    row["left_tail_put"] = json!(1e-8);
    for c in row["controls"].as_array_mut().unwrap() {
        *c = json!(c.as_f64().unwrap() + 1e-7);
    }
    let surface = restore(wire)?;
    let e = surface.expiry(0).unwrap();
    let join = 0.25_f64;
    let below = f64::from_bits(join.to_bits() - 1);
    let left = reference_delta(Put, below, e.iv(below)?.unwrap(), e.maturity());
    let right = reference_delta(Put, join, e.iv(join)?.unwrap(), e.maturity());
    assert!(left - right > 1e-7);
    let target = (left + right) * 0.5;
    assert_eq!(
        e.smile_at_delta(Put, target).unwrap_err().kind(),
        ErrorKind::SolverFailure
    );
    Ok(())
}

#[test]
fn missing_atm_iv_does_not_hide_resolvable_wings() -> TestResult {
    let mut wire = power_triangle(0.25);
    // Annualization puts the center below the strict threshold while
    // leaving the same positive, convex time values and a higher wing IV.
    wire["expiries"][0]["maturity"] = json!(25e6);
    let surface = restore(wire)?;
    let e = surface.expiry(0).unwrap();
    assert_eq!(e.atm_iv(), None);
    assert!(e.iv_smoothed(1.)?.is_finite());
    let iv = e.iv(0.1)?.unwrap();
    let d = reference_delta(Put, 0.1, iv, e.maturity());
    let p = e.smile_at_delta(Put, d)?.unwrap();
    assert_abs_diff_eq!(p.strike, 0.1, epsilon = 1e-10);
    assert_eq!(e.iv(p.strike)?, Some(p.iv));
    // The ATM call premium is 1/6, so the forward call delta is (1 + 1/6)/2.
    assert_eq!(e.smile_at_delta(Call, 7. / 12.)?, None);
    assert_eq!(e.smile_at_delta(Put, -5. / 12.)?, None);
    Ok(())
}

#[test]
fn strict_wing_inversion_never_substitutes_smoothed_iv() -> TestResult {
    let surface = restore(power_triangle(0.25))?;
    let e = surface.expiry(0).unwrap();
    // A positive power put x³/6 rounds away in the full call.
    let x = 1e-7;
    assert_eq!(e.iv(x)?, None);
    assert!(e.iv_smoothed(x)? > 0.);
    // High-precision Black inversion of x³/6 gives s = 1.8730700335283206.
    assert_eq!(e.smile_at_delta(Put, -7.024804392371855e-22)?, None);
    assert_eq!(e.smile_at_delta(Put, -f64::from_bits(1))?, None);
    assert_eq!(e.iv_at_delta(Put, -1e-300)?, None);
    Ok(())
}

fn check_interpolated(e: InterpolatedExpiry<'_>, basis: DeltaBasis, m: f64) -> TestResult {
    for (kind, d) in [(Put, -0.25), (Call, 0.5), (Call, 0.25)] {
        let p = e.smile_at_delta_with(kind, d, basis)?.unwrap();
        check_point(p, kind, d, basis, m, e.forward(), e.maturity());
        assert_eq!(e.iv(p.strike)?, Some(p.iv));
        assert_eq!(e.strike_for_delta_with(kind, d, basis)?, Some(p.strike));
        assert_eq!(e.iv_at_delta_with(kind, d, basis)?, Some(p.iv));
        if basis == Forward {
            assert_eq!(e.strike_for_delta(kind, d)?, Some(p.strike));
            assert_eq!(e.iv_at_delta(kind, d)?, Some(p.iv));
        }
    }
    Ok(())
}

#[test]
fn blended_smiles_use_target_forwards_and_dividend_policy() -> TestResult {
    let surface = unfold(&load_fixture("syn_american_discrete_div"))?.surface;
    let carry = surface.carry();
    let t = carry.dividends().unwrap()[0].estimated_time;
    assert_ne!(carry.forwards()[0], carry.forwards()[1]);
    let smooth = surface.interpolate_expiry(t)?;
    let stepped = surface.interpolate_expiry_with(
        t,
        CarryQuery {
            dividends: DividendPolicy::DiscreteAtEstimatedTime,
            ..Default::default()
        },
    )?;
    assert_ne!(smooth.prepaid_forward(), stepped.prepaid_forward());
    for e in [smooth, stepped] {
        check_interpolated(e, Forward, 1.)?;
        check_interpolated(
            e,
            Spot,
            e.prepaid_forward().unwrap() / carry.spot().unwrap(),
        )?;
        check_interpolated(e, DiscountedForward, e.discount_factor().unwrap())?;
        let p = e.smile_at_delta(Call, 0.25)?.unwrap();
        let expected = reference_call(p.strike / e.forward(), p.iv * p.iv * t);
        assert_abs_diff_eq!(
            e.european_price(Call, p.strike)? / e.prepaid_forward().unwrap(),
            expected,
            epsilon = 1e-11
        );
    }
    Ok(())
}

#[test]
fn contracted_smiles_resolve_power_wings_and_handle_rounded_joins() -> TestResult {
    for join in [0.25_f64, 31. / 32.] {
        let surface = restore(power_triangle(join))?;
        let t = surface.expiry(0).unwrap().maturity();
        let short = surface.interpolate_expiry(t / 4.)?;
        check_interpolated(short, Forward, 1.)?;
        if join > 0.9 {
            let mean = (4. * SQRT_2 - 2.) / 3.75;
            let end = join.sqrt() / mean;
            let strike = (1. + end) / 2.;
            assert!(1. < strike && strike < end);
            let d = reference_delta(Call, strike, short.iv(strike)?.unwrap(), short.maturity());
            assert_abs_diff_eq!(
                short.strike_for_delta(Call, d)?.unwrap(),
                strike,
                epsilon = 1e-11
            );
        }
        let tiny = surface.interpolate_expiry(t * 1e-17 * 1e-17)?;
        assert_eq!(tiny.smile_at_delta(Call, 0.25)?, None);
        assert_eq!(tiny.smile_at_delta(Put, -0.25)?, None);
    }
    Ok(())
}

#[test]
fn american_smile_is_independent_of_tree_resolution() -> TestResult {
    let surface = unfold(&load_fixture("syn_american_discrete_div"))?.surface;
    let mut wire = serde_json::to_value(surface.to_snapshot())?;
    wire["default_min_tree_steps"] = json!(300);
    let other = restore(wire)?;
    for (a, b) in surface.expiries().zip(other.expiries()) {
        for (kind, d) in [(Call, 0.25), (Put, -0.25)] {
            assert_eq!(a.smile_at_delta(kind, d)?, b.smile_at_delta(kind, d)?);
        }
    }
    Ok(())
}
