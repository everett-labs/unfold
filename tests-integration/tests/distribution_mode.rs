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

//! Fitted, contracted, and blended Distribution::mode() invariants.

use std::ops::Bound::Excluded;
use std::ops::Bound::Included;
use std::ops::Bound::Unbounded;

use approx::assert_abs_diff_eq;
use serde_json::Value;
use serde_json::json;
use tests_integration::snapshot::linear;
use tests_integration::snapshot::restore;
use tests_integration::snapshot::triangle;
use tests_integration::snapshot::triangle_pair;
use unfold_core::Distribution;
use unfold_core::OptionKind::Call;
use unfold_core::Surface;

fn normalized_at(surface: &Surface, t: f64) -> unfold_core::Result<Distribution<'_>> {
    Ok(surface.interpolate_expiry(t)?.distribution().normalized())
}

fn rows(value: &mut Value) -> &mut [Value] {
    value["expiries"].as_array_mut().unwrap()
}

#[test]
fn mode_distinguishes_tail_limits_from_join_values() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    for row in rows(&mut value) {
        row["left_tail_alpha"] = json!(4.);
        row["left_tail_put"] = json!(1e-9);
        row["right_tail_lambda"] = json!(16.);
    }
    value["expiries"][0]["controls"][6] = json!(1e-9);
    let surface = restore(&value)?;
    for time in [t, 1.5 * t] {
        let d = normalized_at(&surface, time)?;
        assert!(d.density(0.249) > d.density(0.25), "{time}");
        assert!(d.density(1.751) > d.density(1.75), "{time}");
        assert_eq!(d.condition(..=0.25)?.mode()?, None);
        assert_eq!(d.condition(..0.25)?.mode()?, None);
        assert_eq!(d.condition(..=0.249)?.mode()?, Some(0.249));
        let right = d.condition(1.75..)?;
        assert_eq!(right.mode()?, None);
        assert_eq!(right.log_returns().mode()?, None);
        assert_eq!(d.condition(1.751..)?.mode()?, Some(1.751));
    }
    // The last control p gives a spline height of 6p / width². Slower
    // decay leaves it above the wing, equality makes the join continuous.
    let join = 1.75_f64;
    for rate in [4., 6_f64.sqrt() / (join - 1.5)] {
        for row in rows(&mut value) {
            row["right_tail_lambda"] = json!(rate);
        }
        let surface = restore(&value)?;
        for time in [t, 1.5 * t] {
            let d = normalized_at(&surface, time)?;
            let right = d.condition(join..)?;
            assert_eq!(right.mode()?, Some(join));
            assert_eq!(right.log_returns().mode()?, Some(join.ln()));
            assert_eq!(d.condition((Excluded(join), Unbounded))?.mode()?, None);
        }
    }
    Ok(())
}

#[test]
fn displayed_join_rounding_follows_density_ownership() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    // Both joins round outward after conversion through price or log.
    let (left, right, forward) = (0.35_f64, 3.072_f64, 1.5);
    value["spot"] = json!(forward);
    for row in rows(&mut value) {
        linear(row, forward, 1.);
        row["breakpoints"] = json!([left, 0.5, 1., 1.5, right]);
        let c1 = 1. - (2. * left + 0.5) / 3.;
        let c2 = 1. - (left + 1.5) / 3.;
        row["controls"] = json!([1. - left + 1e-9, c1, c2, 2e-9, 1e-9, 0., 0.]);
    }
    let empty = restore(&value)?;
    // At unit forward and discount, strike gamma gives the raw spline
    // height at the exact join without a round trip through price units.
    let mut unit = value.clone();
    for row in rows(&mut unit) {
        linear(row, 1., 1.);
    }
    let height = restore(&unit)?
        .expiry(0)
        .unwrap()
        .dual_greeks(Call, left)?
        .gamma;
    // Match the rising power and falling exponential to the spline peaks.
    let p = 2_f64.powi(-42);
    let width = right - 1.5;
    let slope = (8. + 32. * width) * p;
    let c5 = p + width * 8. * p / 3.;
    let c4 = c5 + (right - 1.) * slope / 3.;
    for row in rows(&mut value) {
        row["left_tail_alpha"] = json!(3.);
        row["left_tail_put"] = json!(height * left * left / 6.);
        row["right_tail_lambda"] = json!(8.);
        row["controls"][3] = json!(c4 + (right - 0.5) * slope / 3.);
        row["controls"][4] = json!(c4);
        row["controls"][5] = json!(c5);
        row["controls"][6] = json!(p);
    }
    let continuous = restore(&value)?;
    for time in [t, 1.5 * t] {
        for (surface, matched) in [(&empty, false), (&continuous, true)] {
            let d = surface.interpolate_expiry(time)?.distribution();
            let low = d.condition(..0.4 * forward)?;
            let high = d.condition(1.6 * forward..)?;
            for (span, x) in [(low, left), (high, right)] {
                assert_eq!(span.normalized().mode()?, Some(x));
                assert_eq!(span.density(x * forward) > 0., matched, "{time} {x}");
                assert_eq!(span.mode()?, matched.then_some(x * forward), "{time} {x}");
                let log = span.log_returns();
                assert_eq!(log.mode()?, matched.then_some(x.ln()), "{time} {x}");
            }
        }
    }

    let mut value = triangle();
    let row = &mut value["expiries"][0];
    row["breakpoints"] = json!([0.25, 0.625, 1., 1.375, 1.75]);
    row["controls"] = json!([0.75, 0.625, 0.375, 0., 0., 0., 0.]);
    row["left_tail_alpha"] = json!(101.);
    row["left_tail_put"] = json!(1e-11);
    let surface = restore(&value)?;
    let left = normalized_at(&surface, t * 0.25)?.condition(..0.7)?;
    let join = left.mode()?.unwrap();
    assert!(left.density(join) > left.density(0.49), "{join}");
    assert_eq!(left.density(0.6), 0.);
    let rounded = normalized_at(&surface, t * 0.2501)?.condition(..0.7)?;
    assert_eq!(rounded.mode()?, None);

    // A contracted right peak can likewise land beyond the rising span.
    let tail = normalized_at(&empty, t * 0.25)?.condition(1.4..)?;
    assert_eq!(tail.condition(..=1.6)?.mode()?, Some(1.6));
    assert_eq!(tail.mode()?, None);
    Ok(())
}

#[test]
fn interior_peaks_rounding_across_joins_are_unattained() -> unfold_core::Result<()> {
    let mut value = triangle();
    let t = value["expiries"][0]["maturity"].as_f64().unwrap();
    // For density proportional to 2v - x, the log peak is v. Integrate
    // from zero call and slope at the right join, leaving the wing empty.
    let last = 57_f64;
    for v in [f64::from_bits(last.to_bits() - 1), last - 1.] {
        let width = last - 1.5;
        let r = (2. * v - last) / (2. * v - 1.5);
        let c4 = (last - 1.) * width * r / 6.;
        let c3 = c4 + (last - 0.5) * (last - 1. + width * r) / 6.;
        let scale = 2_f64.powi(-32);
        let row = &mut value["expiries"][0];
        row["breakpoints"][4] = json!(last);
        row["controls"][3] = json!(scale * c3);
        row["controls"][4] = json!(scale * c4);
        let surface = restore(&value)?;
        for time in [t, t * 0.25] {
            let d = normalized_at(&surface, time)?.condition(2.0..)?;
            check_peak(d.log_returns(), v == last - 1.)?;
        }
    }
    // An exponential's log peak sits at the reciprocal rate. At half
    // scale the linear peak sits at half that original strike.
    let join = 3.25_f64;
    let row = &mut value["expiries"][0];
    row["breakpoints"][4] = json!(join);
    row["controls"].as_array_mut().unwrap()[3..].fill(json!(1e-9));
    for peak in [f64::from_bits(join.to_bits() + 1), 3.5] {
        for (time, factor) in [(t, 1.), (t * 0.25, 1.), (t * 0.25, 0.5)] {
            value["expiries"][0]["right_tail_lambda"] = json!(factor / peak);
            let surface = restore(&value)?;
            let d = normalized_at(&surface, time)?.condition(1.5..)?;
            let view = if factor == 1. { d.log_returns() } else { d };
            check_peak(view, peak == 3.5)?;
        }
    }
    Ok(())
}

#[track_caller]
fn check_peak(view: Distribution<'_>, attained: bool) -> unfold_core::Result<()> {
    let mode = view.mode()?;
    let positive = mode.map(|x| view.density(x) > 0.);
    assert_eq!(positive, attained.then_some(true), "{view:?} {mode:?}");
    Ok(())
}

#[test]
fn open_left_plateau_precedes_a_tied_isolated_peak() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    let forward = 0.7;
    value["spot"] = json!(forward);
    // Knot densities [1, 1, 0, 0, 1, 0]. The power wing is just below
    // the plateau, so rounding the first knot outward opens its left end.
    let left = 3. / 8.;
    for row in rows(&mut value) {
        linear(row, forward, 1.);
        row["breakpoints"] = json!([left, 3. / 4., 9. / 8., 33. / 16., 37. / 16., 41. / 16.]);
        let (a, b, c) = (83. / 128., 35. / 64., 25. / 64.);
        row["controls"] = json!([a, b, c, 0.25, 23. / 192., 0., 0., 0.]);
        row["left_tail_alpha"] = json!(3.);
        row["left_tail_put"] = json!(3. / 128. - 1e-9);
    }
    let surface = restore(&value)?;
    for time in [t, 1.5 * t] {
        let d = surface.interpolate_expiry(time)?.distribution();
        assert_eq!(d.normalized().mode()?, Some(left));
        assert_eq!(d.condition(forward..)?.mode()?, Some(37. / 16. * forward));
        let open = d.condition((Excluded(left * forward), Unbounded))?;
        assert_eq!([d.mode()?, open.mode()?], [None, None]);
    }
    Ok(())
}

#[test]
fn monotone_spans_and_log_peaks_near_joins() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    let peak = 2.000001_f64;
    for row in rows(&mut value) {
        row["controls"][0] = json!(0.75 + 1e-8);
        row["left_tail_alpha"] = json!(1.99);
        row["left_tail_put"] = json!(4e-8);
        row["breakpoints"][4] = json!(2.);
        row["right_tail_lambda"] = json!(1. / peak);
        row["controls"].as_array_mut().unwrap()[4..].fill(json!(1e-9));
    }
    let surface = restore(&value)?;
    for time in [t, 1.5 * t] {
        let d = normalized_at(&surface, time)?;
        // Excluding the peak on a monotone span cannot promote the other end, even at a join.
        for (a, b) in [(0.24, 0.25), (0.3, 0.4), (2.1, 2.2)] {
            assert!(d.density(a) > d.density(b), "{time} {a} {b}");
            assert_eq!(d.condition(a..=b)?.mode()?, Some(a));
            assert_eq!(d.condition((Excluded(a), Included(b)))?.mode()?, None);
        }
        let closed = d.condition(2.0..=peak)?.log_returns();
        assert_eq!(closed.mode()?, Some(peak.ln()));
        assert_eq!(d.condition(2.0..peak)?.log_returns().mode()?, None);
    }
    // A very wide rising span must retain its direction even if its slope underflows.
    let c = 1e-120 / 6.;
    for row in rows(&mut value) {
        row["breakpoints"][4] = json!(1e70);
        row["controls"] = json!([0.75, 2. / 3., 5. / 12., 2. * c, c, 0., 0.]);
    }
    let surface = restore(&value)?;
    for time in [t, 1.5 * t] {
        let d = normalized_at(&surface, time)?;
        assert_eq!(d.condition(1.6..=1e70)?.mode()?, Some(1e70));
        assert_eq!(d.condition(1.6..1e70)?.mode()?, None);
    }
    Ok(())
}

#[test]
fn remote_tails_and_contraction_scaling() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    // The rate squared underflows, while multiplying the contracted peak
    // by the forward overflows. The normalized peak still fits.
    let forward = 1e150;
    value["spot"] = json!(forward);
    for row in rows(&mut value) {
        linear(row, forward, 1.);
        row["left_tail_alpha"] = json!(1.5);
        row["left_tail_put"] = json!(1e-12);
        row["right_tail_lambda"] = json!(1e-180);
        row["controls"].as_array_mut().unwrap()[4..].fill(json!(1e-9));
    }
    let surface = restore(&value)?;
    for time in [t, 1.5 * t] {
        let d = normalized_at(&surface, time)?;
        assert_eq!(d.mode()?, None);
        assert_eq!(d.condition(0.01..)?.mode()?, Some(1.));
        let tail = d.condition(3.0..)?;
        assert_eq!(tail.mode()?, Some(3.));
        assert_abs_diff_eq!(tail.log_returns().mode()?.unwrap(), 1e180_f64.ln());
    }
    let expiry = surface.interpolate_expiry(0.81 * t)?;
    let tail = expiry.distribution().condition(3. * forward..)?;
    let ratio = tail.normalized().mode()?.unwrap();
    assert!(ratio.is_finite() && ratio > f64::MAX / forward, "{ratio}");
    assert_eq!(tail.mode()?, None);
    // The ratio of the two peak locations cancels the recentering.
    let gap = ratio.ln() - tail.log_returns().mode()?.unwrap();
    assert_abs_diff_eq!(gap, 0.9 * 0.1_f64.ln(), epsilon = 1e-12);
    Ok(())
}

#[test]
fn blended_power_wings_preserve_limits_and_dominant_slope() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    let (a, b) = (0.1, 0.1 + 1e-13);
    for (early, late, peak) in [(1e-8, 1e-12, b), (1e-12, 1e-8, a)] {
        for (row, (alpha, put)) in rows(&mut value).iter_mut().zip([(3., early), (1.5, late)]) {
            row["left_tail_alpha"] = json!(alpha);
            row["left_tail_put"] = json!(put);
        }
        let surface = restore(&value)?;
        // Even a tiny contribution from the later wing diverges at zero.
        let near = normalized_at(&surface, t * (1. + 1e-6))?;
        assert_eq!(near.mode()?, None);
        assert_eq!(near.condition(0.01..)?.mode()?, Some(1.));
        let d = normalized_at(&surface, 1.5 * t)?;
        assert_eq!(d.condition(a..=b)?.mode()?, Some(peak), "{early} {late}");
        if peak == b {
            assert_eq!(d.condition(a..b)?.mode()?, None);
        } else {
            assert_eq!(d.condition((Excluded(a), Included(b)))?.mode()?, None);
        }
    }
    Ok(())
}

#[track_caller]
fn interior(view: Distribution<'_>, lo: f64, hi: f64) -> unfold_core::Result<f64> {
    let x = view.mode()?.unwrap();
    assert!(lo < x && x < hi, "{lo} {x} {hi}");
    for i in 0..=100 {
        let y = lo + (hi - lo) * f64::from(i) / 100.;
        assert!(view.density(x) >= view.density(y), "{x} {y}");
    }
    Ok(x)
}

#[test]
fn blended_mixed_wings_and_splines_peak_between_joins() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    // Lift the late first control to make a line falling to zero at 0.5.
    let pair = &mut value["expiries"];
    pair[0]["breakpoints"][0] = json!(0.375);
    pair[0]["controls"] = json!([0.625, 7. / 12., 0.375, 0., 0., 0., 0.]);
    pair[1]["breakpoints"][0] = json!(0.125);
    pair[1]["controls"] = json!([0.875 + 4.5e-9, 0.75, 11. / 24., 0., 0., 0., 0.]);
    // For the steep power, extend past the valley so the log density rises at both ends.
    for (alpha, put, hi) in [(2.5, 1e-8, 0.35), (51., 8.5e-13, 0.37)] {
        let early = &mut value["expiries"][0];
        early["left_tail_alpha"] = json!(alpha);
        early["left_tail_put"] = json!(put);
        let surface = restore(&value)?;
        let d = normalized_at(&surface, 1.5 * t)?.condition(0.15..=hi)?;
        if alpha == 2.5 {
            interior(d, 0.15, hi)?;
        } else {
            let peak = interior(d.log_returns(), 0.15_f64.ln(), hi.ln())?;
            assert_abs_diff_eq!(peak.exp(), 0.25, epsilon = 1e-8);
        }
    }

    // A rising line shifts the exponential's log peak beyond 1 / rate.
    let (surface, t) = wings(0.56, 0.56, 1e-13)?;
    let d = normalized_at(&surface, 1.5 * t)?.condition(1.76..=1.99)?;
    let peak = interior(d.log_returns(), 1.76_f64.ln(), 1.99_f64.ln())?;
    assert!(peak.exp() > 1. / 0.56, "{peak}");
    Ok(())
}

fn wings(fast: f64, slow: f64, premium: f64) -> unfold_core::Result<(Surface, f64)> {
    let (mut value, t) = triangle_pair();
    let pair = &mut value["expiries"];
    pair[0]["controls"][6] = json!(1e-9);
    pair[0]["right_tail_lambda"] = json!(fast);
    pair[1]["right_tail_lambda"] = json!(slow);
    pair[1]["controls"][6] = json!(premium);
    Ok((restore(&value)?, t))
}

#[test]
fn blended_exponential_wings_follow_nested_tails_and_valleys() -> unfold_core::Result<()> {
    let (surface, t) = wings(0.4, 0.04, 2e-8)?;
    let d = normalized_at(&surface, 1.5 * t)?;
    for start in [2.1_f64, 15.] {
        let tail = d.condition(start..)?.log_returns();
        let mode = interior(tail, start.ln(), 40_f64.ln())?;
        assert_eq!(mode.exp() < 15., start < 15., "{start} {mode}");
    }

    // Cancel the two log-density slopes at x. At the critical rate ratio
    // the two maxima coalesce. Away from it the left peak can win outright.
    let (base, _) = wings(0.4, 0.04, 0.)?;
    let early =
        normalized_at(&base, 1.5 * t)?.prob_above(3.) / normalized_at(&base, t)?.prob_above(3.);
    let balanced = |k: f64, h: f64, x: f64| {
        let raw = 1e-9 * early / (1. - early) * (k / h).powi(2) * (k * x - 1.) / (1. - h * x)
            * (h * (x - 2.) - k * (x - 1.75)).exp();
        // The last control p adds (3 / width + rate) * p to total mass.
        // Solve p / M_late(p) = raw / M_early for the normalized slopes.
        raw / (1. + (12. + k) * 1e-9 - (6. + h) * raw)
    };
    let k = 0.25;
    let h = k * (3. - 2. * 2_f64.sqrt());
    let x = (1. / k + 1. / h) / 2.;
    let (surface, _) = wings(k, h, balanced(k, h, x))?;
    let d = normalized_at(&surface, 1.5 * t)?;
    let tail = d.condition(2.1..)?.log_returns();
    assert_abs_diff_eq!(tail.mode()?.unwrap().exp(), x, epsilon = 0.01);

    let (surface, _) = wings(40., 0.04, 1e-9)?;
    let d = normalized_at(&surface, 1.5 * t)?;
    let right = d.condition(2.1..=25.)?.log_returns();
    assert!(2.1 * d.density(2.1) > 2.3 * d.density(2.3), "{right:?}");
    assert_eq!(right.mode()?, Some(25_f64.ln()));
    assert_eq!(d.condition(2.1..25.)?.log_returns().mode()?, None);
    // Place the balanced left peak just below 2.5 so platform libm rounding
    // cannot nudge it inside (2.5, 20.] while keeping the left endpoint dominant.
    let (surface, _) = wings(0.45, 0.04, balanced(0.45, 0.04, 2.49))?;
    let d = normalized_at(&surface, 1.5 * t)?;
    let tail = d.condition(2.5..=20.)?.log_returns();
    assert!(20. * d.density(20.) > 12. * d.density(12.), "{tail:?}");
    assert_eq!(tail.mode()?, Some(2.5_f64.ln()));
    let open = d.condition((Excluded(2.5), Included(20.)))?;
    assert_eq!(open.log_returns().mode()?, None);
    Ok(())
}

#[test]
fn blended_joins_and_excluded_log_vertices() -> unfold_core::Result<()> {
    let (mut value, t) = triangle_pair();
    let peak = 1000_f64;
    // Both splines are empty where the displayed log peak maps back.
    for row in rows(&mut value) {
        row["breakpoints"][4] = json!(f64::from_bits(peak.to_bits() - 1));
        row["right_tail_lambda"] = json!(peak.recip());
        row["controls"].as_array_mut().unwrap()[3..].fill(json!(1e-9));
    }
    let surface = restore(&value)?;
    let d = normalized_at(&surface, 1.5 * t)?.condition(999.0..=1001.0)?;
    let log = d.log_returns();
    assert!(d.density(peak) > 0., "{d:?}");
    assert_eq!(log.density(peak.ln()), 0.);
    assert_eq!(log.mode()?, None);
    let inside = d.condition(1000.5..)?.log_returns();
    assert_eq!(inside.mode()?, Some(1000.5_f64.ln()));

    // With mean one the falling line peaks in log units at end / 2.
    // The two shapes put the rounded vertex on opposite sides of the bound.
    let (mut value, t) = triangle_pair();
    for end in [1.715, 1.83] {
        let m = 2.5 - end;
        let peak = end / 2.;
        for row in rows(&mut value) {
            row["breakpoints"] = json!([0.25, 0.5, m, end, 2.]);
            row["controls"][2] = json!((end - 0.25) / 3.);
        }
        let surface = restore(&value)?;
        let d = normalized_at(&surface, 1.5 * t)?;
        let span = if end == 1.715 {
            d.condition((Excluded(peak), Included(end)))?
        } else {
            d.condition(m..peak)?
        };
        assert_eq!(span.log_returns().mode()?, None, "{end}");
        assert_abs_diff_eq!(d.log_returns().mode()?.unwrap(), peak.ln(), epsilon = 1e-12);
    }
    Ok(())
}
