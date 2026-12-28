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

//! Listed and interpolated delta queries invert the strict European-equivalent smile.

use approx::assert_abs_diff_eq;
use serde_json::Value;
use serde_json::json;
use tests_integration::TestResult;
use tests_integration::assert_audit_passed;
use tests_integration::load_fixture;
use tests_integration::reference_call;
use unfold_core::CarryQuery;
use unfold_core::ContractSpec;
use unfold_core::DeltaBasis;
use unfold_core::DeltaBasis::DiscountedForward;
use unfold_core::DeltaBasis::Forward;
use unfold_core::DeltaBasis::Spot;
use unfold_core::DividendPolicy;
use unfold_core::ErrorKind::InvalidInput;
use unfold_core::ErrorKind::SolverFailure;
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
use unfold_core::unfold;

fn check_pillars(surface: &Surface, e: Expiry<'_>, basis: DeltaBasis, m: f64) -> TestResult {
    let listed = surface.interpolate_expiry(e.maturity())?;
    for (kind, sign) in [(Call, 1.), (Put, -1.)] {
        let query = |d| e.smile_at_delta_with(kind, d, basis);
        for d in [0., -0., -0.1, m, 2. * m, f64::NAN, f64::INFINITY] {
            assert_eq!(query(sign * d).unwrap_err().kind(), InvalidInput);
        }
        let mut previous = f64::INFINITY;
        for q in [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95] {
            let d = m * if kind == Call { q } else { q - 1. };
            let p = query(d)?.unwrap();
            assert_eq!(listed.smile_at_delta_with(kind, d, basis)?, Some(p));
            let w = p.iv * p.iv * e.maturity();
            let d1 = (0.5 * w - (p.strike / e.forward()).ln()) / w.sqrt();
            let expected = m * sign * 0.5 * libm::erfc(-sign * d1 / std::f64::consts::SQRT_2);
            assert_abs_diff_eq!(p.delta, expected, epsilon = 2e-15);
            assert_abs_diff_eq!(p.delta, d, epsilon = 1e-9);
            assert_eq!(p.basis, basis);
            assert!(p.strike < previous, "{kind:?} {p:?} after {previous}");
            previous = p.strike;
            assert_eq!(e.iv(p.strike)?, Some(p.iv));
            assert_eq!(e.strike_for_delta_with(kind, d, basis)?, Some(p.strike));
            assert_eq!(e.iv_at_delta_with(kind, d, basis)?, Some(p.iv));
            if basis == Forward {
                assert_eq!(e.smile_at_delta(kind, d)?, Some(p));
            }
            if m == 1. {
                assert_eq!(e.strike_for_delta(kind, d)?, Some(p.strike));
                assert_eq!(e.iv_at_delta(kind, d)?, Some(p.iv));
            }
        }
    }
    Ok(())
}

#[test]
fn contract_bases_validate_before_inversion_and_round_trip_pillars() -> TestResult {
    let bases = [Forward, DiscountedForward, Spot];
    let names = json!(["forward", "discounted_forward", "spot"]);
    assert_eq!(DeltaBasis::default(), Forward);
    assert_eq!(json!(bases), names);
    assert_eq!(serde_json::from_value::<[DeltaBasis; 3]>(names)?, bases);
    for (name, supported, discount) in [
        ("ext_bimodal_event", 3, None),
        ("ext_limit_up_fut", 2, None),
        ("syn_futures_style_margin", 2, None),
        ("syn_crypto_inverse_pure", 1, None),
        ("syn_futures_style_margin", 2, Some(1. + 1e-8)),
        ("ext_bimodal_event", 3, Some(1.1)),
    ] {
        let mut surface = unfold(&load_fixture(name))?.surface;
        if let Some(d) = discount {
            let mut wire = json!(surface.to_snapshot());
            for row in wire["expiries"].as_array_mut().unwrap() {
                row["discount_factor"] = json!(d);
                row["prepaid_forward"] = json!(d * row["forward"].as_f64().unwrap());
            }
            surface = Surface::from_snapshot(serde_json::from_value(wire)?)?;
        }
        for e in surface.expiries() {
            let listed = surface.interpolate_expiry(e.maturity())?;
            for &basis in &bases[supported..] {
                for d in [0.25, 1e-300] {
                    let err = e.smile_at_delta_with(Call, d, basis).unwrap_err();
                    assert_eq!(err.kind(), InvalidInput);
                    let err = listed.smile_at_delta_with(Call, d, basis).unwrap_err();
                    assert_eq!(err.kind(), InvalidInput);
                }
            }
            for &basis in &bases[..supported] {
                let m = match basis {
                    Forward => 1.,
                    DiscountedForward if surface.spec().is_futures_style_margin() => 1.,
                    DiscountedForward => e.discount_factor().unwrap(),
                    Spot => e.prepaid_forward().unwrap() / surface.carry().spot().unwrap(),
                };
                check_pillars(&surface, e, basis, m)?;
                assert!(discount != Some(1.1) || basis == Forward || 0.95 * m > 1.);
            }
        }
    }
    Ok(())
}

#[test]
fn american_smile_is_independent_of_tree_resolution() -> TestResult {
    let surface = unfold(&load_fixture("syn_american_discrete_div"))?.surface;
    let mut wire = json!(surface.to_snapshot());
    wire["default_min_tree_steps"] = json!(300);
    let other = Surface::from_snapshot(serde_json::from_value(wire)?)?;
    for (a, b) in surface.expiries().zip(other.expiries()) {
        for (kind, d) in [(Call, 0.25), (Put, -0.25)] {
            assert_eq!(a.smile_at_delta(kind, d)?, b.smile_at_delta(kind, d)?);
        }
    }
    Ok(())
}

fn join_surface(put: f64, lift: f64, t: f64) -> TestResult<Surface> {
    let surface = unfold(&load_fixture("ext_bimodal_event"))?.surface;
    let mut wire = json!(surface.to_snapshot());
    wire["expiries"].as_array_mut().unwrap().truncate(1);
    let row = &mut wire["expiries"][0];
    row["maturity"] = json!(t);
    row["forward"] = json!(1.);
    row["prepaid_forward"] = row["discount_factor"].clone();
    row["breakpoints"] = json!([0.25, 0.4, 1., 1.6, 1.75]);
    let controls = [0.75, 0.7, 0.45, 0., 0., 0., 0.];
    row["controls"] = json!(controls.map(|c| c + lift));
    row["left_tail_alpha"] = json!(1.0001);
    row["left_tail_put"] = json!(put);
    Ok(Surface::from_snapshot(serde_json::from_value(wire)?)?)
}

fn reference_delta(e: Expiry<'_>, kind: OptionKind, x: f64) -> TestResult<f64> {
    let s = e.iv(x * e.forward())?.unwrap() * e.maturity().sqrt();
    let sign = if kind == Call { 1. } else { -1. };
    Ok(sign * 0.5 * libm::erfc(-sign * (0.5 * s - x.ln() / s) / std::f64::consts::SQRT_2))
}

fn put_delta(e: Expiry<'_>, x: f64) -> TestResult<f64> {
    reference_delta(e, Put, x)
}

fn triangle() -> TestResult<Value> {
    let mut wire = json!(join_surface(0., 0., 0.5)?.to_snapshot());
    let row = &mut wire["expiries"][0];
    row["breakpoints"] = json!([0.25, 0.5, 1., 1.5, 1.75]);
    row["left_tail_alpha"] = json!(2.);
    row["right_tail_lambda"] = json!(4.);
    Ok(wire)
}

fn check_three_strikes(
    wire: Value,
    kind: OptionKind,
    target: f64,
    strikes: [f64; 3],
) -> TestResult {
    let surface = Surface::from_snapshot(serde_json::from_value(wire)?)?;
    let e = surface.expiry(0).unwrap();
    for strike in strikes {
        let delta = reference_delta(e, kind, strike / e.forward())?;
        assert_abs_diff_eq!(delta, target, epsilon = 1e-12);
    }
    assert_eq!(
        e.smile_at_delta(kind, target).unwrap_err().kind(),
        SolverFailure
    );
    Ok(())
}

#[test]
fn positive_call_slope_exposes_two_spline_roots_and_a_right_tail_root() -> TestResult {
    let mut wire = triangle()?;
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
    let mut wire = triangle()?;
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
fn positive_left_tail_call_slope_exposes_two_tail_roots_and_a_spline_root() -> TestResult {
    let mut wire = json!(join_surface(0., 0., 1.)?.to_snapshot());
    let row = &mut wire["expiries"][0];
    row["breakpoints"] = json!([0.5, 0.75, 1., 1.5, 2.]);
    row["controls"] = json!(vec![0.9999931269; 7]);
    row["left_tail_alpha"] = json!(1.00002175);
    row["left_tail_put"] = json!(0.4999931269);
    row["right_tail_lambda"] = json!(1e-7);
    check_three_strikes(
        wire,
        Put,
        -3.3976731247e-6,
        [0.23017362178096, 0.49543223393543, 0.61438865379281],
    )
}

#[test]
fn downward_join_exposes_both_strikes() -> TestResult {
    let surface = join_surface(8e-7, 0., 1.)?;
    let e = surface.expiry(0).unwrap();
    let d = -3e-6;
    // Independent roots of the power tail and spline from #202.
    for x in [0.1097869686516621, 0.4065352263478502] {
        assert_abs_diff_eq!(put_delta(e, x)?, d, epsilon = 1e-12);
    }
    assert_eq!(e.smile_at_delta(Put, d).unwrap_err().kind(), SolverFailure);
    Ok(())
}

#[test]
fn upward_join_skips_a_delta_between_strict_strikes() -> TestResult {
    let surface = join_surface(1e-8, 1e-7, 1.)?;
    let e = surface.expiry(0).unwrap();
    let left = put_delta(e, f64::from_bits(0.25_f64.to_bits() - 1))?;
    let right = put_delta(e, 0.25)?;
    assert!(left - right > 1e-7);
    let d = (left + right) * 0.5;
    assert_eq!(e.smile_at_delta(Put, d).unwrap_err().kind(), SolverFailure);
    let long = join_surface(1e-8, 1e-7, 25e6)?;
    let e = long.expiry(0).unwrap();
    assert_eq!(e.iv(0.25)?, None);
    assert_eq!(e.smile_at_delta(Put, d)?, None);
    Ok(())
}

fn power_triangle(j: f64, gap: f64, t: f64) -> TestResult<Surface> {
    let mut wire = json!(join_surface(0., 0., t)?.to_snapshot());
    let row = &mut wire["expiries"][0];
    let put = j.powi(3) / 6.;
    row["breakpoints"] = json!([j, 1., 1.25, 1.5, 2.]);
    let w = 2. - j;
    row["controls"] = json!([1. - j + put, w * w / 6., w / 8., 1. / 16., 0., 0., 0.]);
    row["left_tail_alpha"] = json!(3.);
    row["left_tail_put"] = json!(put - gap);
    Ok(Surface::from_snapshot(serde_json::from_value(wire)?)?)
}

#[test]
fn missing_atm_iv_does_not_hide_resolvable_wings() -> TestResult {
    let surface = power_triangle(0.25, 0., 25e6)?;
    let e = surface.expiry(0).unwrap();
    assert_eq!(e.iv(1e-7)?, None);
    assert!(e.iv_smoothed(1e-7)? > 0.);
    assert_eq!(e.smile_at_delta(Put, -f64::from_bits(1))?, None);
    assert_eq!(e.iv_at_delta(Put, -1e-300)?, None);
    assert_eq!(e.atm_iv(), None);
    assert!(e.iv_smoothed(1.)?.is_finite());
    let listed = surface.interpolate_expiry(e.maturity())?;
    assert_eq!(listed.atm_iv()?, None);
    assert_eq!(listed.atm_total_variance()?, None);
    assert_eq!(listed.total_variance(e.forward())?, None);
    let p = e.smile_at_delta(Put, put_delta(e, 0.1)?)?.unwrap();
    assert_abs_diff_eq!(p.strike, 0.1, epsilon = 1e-10);
    assert_eq!(e.iv(p.strike)?, Some(p.iv));
    assert_eq!(e.smile_at_delta(Call, 7. / 12.)?, None);
    assert_eq!(e.smile_at_delta(Put, -5. / 12.)?, None);
    Ok(())
}

#[test]
fn multi_ulp_join_recovers_the_strict_strike() -> TestResult {
    let surface = power_triangle(0.01, 1e-9, 25e6)?;
    let e = surface.expiry(0).unwrap();
    // Adjacent s values map to join + 2 and join - 8 ULPs. Both endpoint windows miss x.
    let x = f64::from_bits(0.01_f64.to_bits() - 1);
    let d = put_delta(e, x)?;
    let p = e.smile_at_delta(Put, d)?.unwrap();
    assert_eq!(p.strike, x);
    assert_abs_diff_eq!(p.delta, d, epsilon = 1e-18);
    Ok(())
}

#[test]
fn downward_join_keeps_strict_roots_on_either_side() -> TestResult {
    let tail = f64::from_bits(0.15_f64.to_bits() - 1);
    for (j, x) in [(0.01, 0.01), (0.15, tail)] {
        let surface = power_triangle(j, -1e-9, 25e6)?;
        let e = surface.expiry(0).unwrap();
        let err = e.smile_at_delta(Put, put_delta(e, x)?).unwrap_err();
        assert_eq!(err.kind(), SolverFailure);
    }
    for gap in [-1e-9, -1.000000049e-9] {
        let short = power_triangle(0.15, gap, 1.)?;
        let e = short.expiry(0).unwrap();
        let err = e.smile_at_delta(Put, put_delta(e, tail)?).unwrap_err();
        assert_eq!(err.kind(), SolverFailure);
        let long = power_triangle(0.15, gap, 5.77692521364e7)?;
        let e = long.expiry(0).unwrap();
        assert_eq!(e.iv(0.150000070548697)?, None);
        assert!(e.iv(tail)?.is_some());
        let p = e.smile_at_delta(Put, put_delta(e, tail)?)?.unwrap();
        assert_eq!(p.strike, tail);
    }
    Ok(())
}

#[test]
fn tiny_join_distinguishes_missing_iv_from_skipped_deltas() -> TestResult {
    let surface = join_surface(0., 1e-11, 1.)?;
    let e = surface.expiry(0).unwrap();
    for d in [-1e-300, -1e-100] {
        assert_eq!(e.smile_at_delta(Put, d)?, None);
    }
    let surface = join_surface(1e-12, 1e-11, 1.)?;
    let e = surface.expiry(0).unwrap();
    for (kind, d) in [(Put, -1e-10), (Call, 1. - 1e-10)] {
        assert_eq!(e.smile_at_delta(kind, d).unwrap_err().kind(), SolverFailure);
    }
    Ok(())
}

#[test]
fn rounded_power_tail_matches_or_is_unavailable() -> TestResult {
    let surface = power_triangle(0.25, 0., 1.)?;
    let e = surface.expiry(0).unwrap();
    let d = put_delta(e, 1.1e-5)?;
    let p = e.smile_at_delta(Put, d)?.unwrap();
    assert_abs_diff_eq!(p.delta / d, 1., epsilon = 1e-5);
    assert_eq!(e.smile_at_delta(Put, -7e-16)?, None);
    Ok(())
}

#[test]
fn extreme_calls_beyond_strict_iv_precision_are_unavailable() -> TestResult {
    let surface = unfold(&load_fixture("ext_bimodal_event"))?.surface;
    for e in surface.expiries() {
        assert_eq!(e.smile_at_delta(Call, 1e-300)?, None);
        assert_eq!(e.smile_at_delta(Call, 1e-298)?, None);
    }
    Ok(())
}

fn check_nested_delta_round_trips(
    e: InterpolatedExpiry<'_>,
    joins: [f64; 4],
    [left, right]: [f64; 2],
) -> unfold_core::Result<()> {
    let delta = |x: f64, iv: f64| {
        let sign = if x < 1. { -1. } else { 1. };
        let s = iv * e.maturity().sqrt();
        sign * 0.5 * libm::erfc(sign * (x.ln() / s - 0.5 * s) / std::f64::consts::SQRT_2)
    };
    let near_joins = joins
        .into_iter()
        .flat_map(|j| [j * (1. - 1e-8), j * (1. + 1e-8)]);
    for x in near_joins.chain([left, 0.95, 1.05, right]) {
        let kind = if x < 1. { Put } else { Call };
        let target = delta(x, e.iv(x * e.forward())?.unwrap());
        let k = e.strike_for_delta(kind, target)?.unwrap();
        let iv = e.iv_at_delta(kind, target)?.unwrap();
        assert_eq!(e.iv(k)?, Some(iv));
        assert_abs_diff_eq!(k / e.forward(), x, epsilon = 1e-10);
        assert_abs_diff_eq!(delta(k / e.forward(), iv), target, epsilon = 1e-12);
    }
    Ok(())
}

#[test]
fn blended_delta_round_trips_across_nested_snapshot_joins() -> TestResult {
    let mut wire = triangle()?;
    wire["spec"]["underlying"] = json!("futures");
    wire["spot"] = Value::Null;
    let early = &mut wire["expiries"][0];
    early["delivery"] = json!("A");
    early["dividend_pv_step"] = Value::Null;
    let mut late = early.clone();
    // Lift both triangular call curves so neither wing has zero time value.
    let narrow = [0.5, 5. / 12., 0.25, 0., 0., 0., 0.];
    early["breakpoints"] = json!([0.5, 0.75, 1., 1.25, 1.5]);
    early["controls"] = json!(narrow.map(|c| c + 1e-7));
    early["left_tail_put"] = json!(1e-7);
    early["left_tail_alpha"] = json!(4.);
    early["right_tail_lambda"] = json!(8.);
    // A small positive slope on the last span requires a search where
    // the early curve is already exponential and the late one is cubic.
    let wide = [0.75, 2. / 3., 5. / 12., 0., 0., 0., 1e-8];
    late["label"] = json!("later");
    late["maturity"] = json!(1.5);
    late["controls"] = json!(wide.map(|c| c + 1e-6));
    late["left_tail_put"] = json!(1e-6);
    wire["expiries"].as_array_mut().unwrap().push(late);
    let surface = Surface::from_snapshot(serde_json::from_value(wire)?)?;
    let e = surface.interpolate_expiry(1.)?;
    check_nested_delta_round_trips(e, [0.25, 0.5, 1.5, 1.75], [0.2, 2.1])?;
    Ok(())
}

#[test]
fn interpolated_delta_round_trips_across_nested_joins() -> unfold_core::Result<()> {
    let expiry = |t, strikes: std::ops::RangeInclusive<i32>| {
        let quotes = strikes
            .step_by(5)
            .map(|k| {
                let k = f64::from(k);
                let call = 100. * reference_call(k / 100., 0.3 * 0.3 * t);
                if k < 100. {
                    let put = call - (100. - k);
                    Quote::put(k, put - 0.001, put + 0.001)
                } else {
                    Quote::call(k, call - 0.001, call + 0.001)
                }
            })
            .collect();
        let mut row = ExpiryQuotes::new(t, quotes);
        row.public_forward = Some(100.);
        row.delivery = Some("A".into());
        row
    };
    let chain = OptionChain::new(
        ContractSpec::linear_futures(European, FuturesStyle),
        0.001,
        vec![expiry(0.25, 75..=125), expiry(1.5, 45..=200)],
    );
    let fit = unfold(&chain)?;
    assert_audit_passed(&fit);
    let snapshot = json!(fit.surface.to_snapshot());
    let rows = &snapshot["expiries"];
    let joins = |i: usize| {
        let knots = rows[i]["breakpoints"].as_array().unwrap();
        (
            knots[0].as_f64().unwrap(),
            knots.last().unwrap().as_f64().unwrap(),
        )
    };
    let (l, r) = joins(0);
    let (outer_l, outer_r) = joins(1);
    assert!(outer_l < l && r < outer_r, "{outer_l}, {l}, {r}, {outer_r}");
    for key in ["left_tail_alpha", "right_tail_lambda"] {
        assert!(
            rows[0][key].as_f64().unwrap() > rows[1][key].as_f64().unwrap(),
            "{key}: {rows}"
        );
    }

    let e = fit.surface.interpolate_expiry(0.875)?;
    check_nested_delta_round_trips(e, [outer_l, l, r, outer_r], [0.8 * outer_l, 1.2 * outer_r])
}

#[test]
fn blended_smile_finds_three_roots_with_different_interior_knots() -> TestResult {
    let mut wire = triangle()?;
    let lo = &mut wire["expiries"][0];
    lo["controls"] = json!([0.75, 2. / 3., 5. / 12., 7e-6, 2e-6, 4.25e-6, 5e-6]);
    lo["right_tail_lambda"] = json!(0.1);
    let mut hi = lo.clone();
    hi["label"] = json!("later");
    hi["maturity"] = json!(1.5);
    hi["breakpoints"] = json!([0.25, 0.5, 1., 1.5, 1.55, 1.75]);
    hi["controls"] = json!([0.75, 2. / 3., 5. / 12., 3e-5, 2e-6, 2e-6, 2e-6, 2e-6]);
    wire["expiries"].as_array_mut().unwrap().push(hi);
    let surface = Surface::from_snapshot(serde_json::from_value(wire)?)?;
    let e = surface.interpolate_expiry(1.)?;
    // The high curve is flat after 1.55. Two crossings lie in the final
    // common span and a third lies in the right wing.
    let d = 1.009e-4;
    for (x, above) in [(1.55_f64, true), (1.625, false), (1.75, true), (2., false)] {
        let s = e.iv(x * e.forward())?.unwrap() * e.maturity().sqrt();
        let delta = 0.5 * libm::erfc((x.ln() / s - 0.5 * s) / std::f64::consts::SQRT_2);
        assert_eq!(delta > d, above);
    }
    assert_eq!(e.smile_at_delta(Call, d).unwrap_err().kind(), SolverFailure);
    Ok(())
}

#[test]
fn nonlisted_expiries_reject_unsupported_bases_before_inversion() -> TestResult {
    let mut chain = load_fixture("syn_futures_style_margin");
    for row in &mut chain.expiries {
        row.delivery = Some("A".into());
    }
    let futures = unfold(&chain)?.surface;
    let t = futures.maturities();
    let blend = futures.interpolate_expiry((t[0] + t[1]) / 2.)?;
    let inverse = unfold(&load_fixture("syn_crypto_inverse_pure"))?.surface;
    let short = inverse.interpolate_expiry(inverse.maturities()[0] / 2.)?;
    for (e, basis) in [(blend, Spot), (short, Spot), (short, DiscountedForward)] {
        for d in [0.25, 1e-300] {
            let err = e.smile_at_delta_with(Call, d, basis).unwrap_err();
            assert_eq!(err.kind(), InvalidInput);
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
    let at = |dividends| {
        let query = CarryQuery {
            dividends,
            delivery: None,
        };
        surface.interpolate_expiry_with(t, query)
    };
    let smooth = at(DividendPolicy::Smooth)?;
    let stepped = at(DividendPolicy::DiscreteAtEstimatedTime)?;
    assert_ne!(smooth.forward(), stepped.forward());
    assert_ne!(smooth.prepaid_forward(), stepped.prepaid_forward());
    for e in [smooth, stepped] {
        let a = e.prepaid_forward().unwrap();
        for (basis, m) in [
            (Forward, 1.),
            (DiscountedForward, e.discount_factor().unwrap()),
            (Spot, a / carry.spot().unwrap()),
        ] {
            for (kind, d) in [(Put, -0.25), (Call, 0.25)] {
                let p = e.smile_at_delta_with(kind, d, basis)?.unwrap();
                let x = p.strike / e.forward();
                let w = p.iv * p.iv * t;
                let d1 = (0.5 * w - x.ln()) / w.sqrt();
                let sign = d.signum();
                let expected = m * sign * 0.5 * libm::erfc(-sign * d1 / std::f64::consts::SQRT_2);
                assert_eq!(p.basis, basis);
                assert_abs_diff_eq!(p.delta, expected, epsilon = 2e-15);
                assert_abs_diff_eq!(p.delta, d, epsilon = 1e-9);
                assert_eq!(e.iv(p.strike)?, Some(p.iv));
                assert_eq!(e.strike_for_delta_with(kind, d, basis)?, Some(p.strike));
                assert_eq!(e.iv_at_delta_with(kind, d, basis)?, Some(p.iv));
                let call = e.european_price(Call, p.strike)? / a;
                assert_abs_diff_eq!(call, reference_call(x, w), epsilon = 1e-11);
            }
        }
    }
    Ok(())
}

#[test]
fn contracted_smiles_resolve_power_wings_and_handle_rounded_joins() -> TestResult {
    let targets = [(Put, -0.005), (Put, -0.15), (Call, 0.25), (Put, -0.25)];
    for join in [0.25, 31. / 32.] {
        let surface = power_triangle(join, 0., 1.)?;
        let e = surface.interpolate_expiry(0.25)?;
        assert_eq!(e.smile_at_delta(Call, 1e-300)?, None);
        assert_eq!(e.smile_at_delta(Put, -1e-300)?, None);
        for (kind, d) in targets {
            let p = e.smile_at_delta(kind, d)?.unwrap();
            assert_abs_diff_eq!(p.delta, d, epsilon = 1e-9);
            assert_eq!(e.iv(p.strike)?, Some(p.iv));
            assert_eq!(e.iv_at_delta(kind, d)?, Some(p.iv));
        }
        if join > 0.9 {
            let mean = (4. * std::f64::consts::SQRT_2 - 2.) / 3.75;
            let end = join.sqrt() / mean;
            let x = (1. + end) / 2.;
            assert!(1. < x && x < end);
            let s = e.iv(x * e.forward())?.unwrap() * e.maturity().sqrt();
            let d = 0.5 * libm::erfc((x.ln() / s - 0.5 * s) / std::f64::consts::SQRT_2);
            let k = e.strike_for_delta(Call, d)?.unwrap();
            assert_abs_diff_eq!(k / e.forward(), x, epsilon = 1e-11);
        }
        for scale in [1e-17, 1e-16] {
            let tiny = surface.interpolate_expiry(scale * scale)?;
            assert_eq!(tiny.strike_for_delta(Call, 0.5)?, Some(tiny.forward()));
            for (kind, d) in targets {
                assert_eq!(tiny.smile_at_delta(kind, d)?, None);
            }
        }
    }
    Ok(())
}
