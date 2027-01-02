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

use approx::assert_abs_diff_eq;
use unfold_math::norm_cdf;
use unfold_math::norm_cdf_inv;
use unfold_math::norm_pdf;
use unfold_pricing::black_forward_delta;
use unfold_pricing::black_otm_price_at_fixed_d1;
use unfold_pricing::implied_s_from_time_value;

use crate::OptionKind;
use crate::OptionKind::Call;
use crate::OptionKind::Put;
use crate::Result;
use crate::Surface;
use crate::ir::spline::CallSpline;
use crate::query::expiry::Mixture;
use crate::query::expiry::Source;
use crate::query::expiry::delta::Candidate;
use crate::query::expiry::delta::Query;
use crate::query::expiry::delta::fixed_d1;
use crate::query::expiry::delta::intervals;
use crate::query::expiry::delta::log_moneyness;
use crate::query::expiry::delta::probe_strikes;
use crate::query::expiry::delta::representable;
use crate::query::expiry::delta::spline_cuts;
use crate::query::expiry::delta::stationary_cuts;
use crate::query::expiry::delta::violates_slope_bounds;
use crate::query::expiry::interpolate_expiry;
use crate::query::expiry::listed_expiry;
use crate::support::testing::load_fixture;

fn test_surface(curve: CallSpline) -> Surface {
    let mut chain = load_fixture("ext_bimodal_event");
    chain.expiries.truncate(1);
    Surface::from_test_curves(&chain, vec![curve], 1e-8)
}

#[test]
fn blended_wing_keeps_the_strict_put_next_to_the_join() -> Result<()> {
    let curve = |put, lift| {
        let controls = [0.75, 2. / 3., 5. / 12., 0., 0., 0., 0.];
        CallSpline::from_controls(
            &[0.25, 0.5, 1., 1.5, 1.75],
            controls.map(|c| c + lift).to_vec(),
            put,
            2.,
            0.1,
        )
    };
    let chain = load_fixture("ext_bimodal_event");
    let curves = vec![curve(-1e-9, 0.), curve(1e-7, 1.2e-7)];
    let snapshot = Surface::from_test_curves(&chain, curves, 1e-8).to_snapshot();
    let surface = Surface::from_snapshot(snapshot)?;
    let t = surface.maturities();
    let e = interpolate_expiry(surface.view(), (t[0] + t[1]) / 2.)?;
    let source = e.source;
    let Source::Mixture(mix) = source else {
        unreachable!()
    };
    let k = f64::from_bits((0.25 * e.forward()).to_bits() - 1);
    let x = k / e.forward();
    assert!(x < 0.25);
    let vol = e.iv(k)?.unwrap();
    let d = black_forward_delta(Put.pricing(), x, vol * e.maturity().sqrt());
    let z = fixed_d1(Put, d, 1.)?.unwrap();
    let query = Query { source, z };
    // Both ratios round to the same intrinsic. Clamping first inflates the wing limit.
    assert_eq!(mix.wing_limit(0.25), query.price(x)?);
    assert!(query.candidates(0.)?.iter().any(|c| c.2 == Some(0.25)));
    assert_eq!(e.strike_for_delta(Put, d)?, Some(k));
    Ok(())
}

#[test]
fn candidate_search_finds_all_three_crossings_including_the_decreasing_one() -> Result<()> {
    let curve = CallSpline::from_controls(
        &[0.25, 0.5, 1., 1.5, 1.75],
        vec![0.75, 2. / 3., 5. / 12., 7e-6, 2e-6, 4.25e-6, 5e-6],
        0.,
        2.,
        0.1,
    );
    let surface = test_surface(curve);
    let e = listed_expiry(surface.view(), 0).unwrap();
    let z = norm_cdf_inv(1.32e-4);
    let source = Source::Mixture(Mixture::Fitted(e));
    let query = Query { source, z };
    let roots = query.candidates(e.atm_iv().unwrap_or_default() * e.maturity().sqrt())?;
    assert_eq!(roots.len(), 3);
    let expected = [1.495124056872, 1.667784013444, 1.818866054416];
    for (Candidate(s, _, _, _), expected) in roots.into_iter().zip(expected) {
        let x = log_moneyness(z, s).exp();
        assert!((x - expected).abs() < 1e-10);
        let iv = e.iv(x * e.forward())?.unwrap();
        let delta = black_forward_delta(Call.pricing(), x, iv * e.maturity().sqrt());
        assert!((delta - 1.32e-4).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn decreasing_crossing_at_a_continuous_right_join_is_kept() -> Result<()> {
    // The final span has slope +6e-6 at the join. Adjacent s values
    // skip x = 5, with a positive residual before and a negative one after.
    let curve = CallSpline::from_controls(
        &[0.25, 0.5, 1., 5. - 1. / 128., 5.],
        vec![0.75, 2. / 3., 5. / 12., 0.01, 0., 4.375e-9, 2e-8],
        0.,
        2.,
        1e-3,
    );
    let surface = test_surface(curve);
    let e = listed_expiry(surface.view(), 0).unwrap();
    let z = -4.957167309482986;
    let source = Source::Mixture(Mixture::Fitted(e));
    let query = Query { source, z };
    let roots = query.candidates(e.atm_iv().unwrap_or_default() * e.maturity().sqrt())?;
    let Candidate(lo, hi, _, jump) = roots.iter().find(|c| c.2 == Some(5.)).unwrap();
    let residual =
        |s| black_otm_price_at_fixed_d1(z, s) - query.price(log_moneyness(z, s).exp()).unwrap();
    assert!(!jump && residual(*lo) > 0. && residual(*hi) < 0.);
    Ok(())
}

#[test]
fn slope_check_includes_interior_extrema_of_both_signs() {
    // Both endpoint slopes are -0.5. The vertex is at u = 0.5.
    for sign in [-1., 1.] {
        let piece = [0., -0.5, 1.5 * sign, -sign];
        assert!(violates_slope_bounds(piece, 1.));
        assert!(!violates_slope_bounds(
            [0., -0.5, sign, -2. * sign / 3.],
            1.
        ));
    }
}

#[test]
fn stationary_cuts_isolate_three_turns_in_one_span() {
    // At z = 0 the span starts at q = 0. G' is negative at both ends
    // but positive in the middle, so finding all turns requires G''.
    let mut cuts = Vec::new();
    let piece = [0., 0.61, -0.9, 1.45 / 3.];
    stationary_cuts(piece, None, 1., 2., 0., |x, _| cuts.push(x));
    for root in [1.13273451332208, 1.33559499673896, 1.73898533149943] {
        assert!(cuts.iter().any(|x| (x - root).abs() < 1e-12));
    }
}

#[test]
fn tiny_span_preserves_the_zero_of_the_scaled_second_derivative() {
    let z = 27.;
    let a = log_moneyness(z, z).exp();
    // With width a, c''' = 0.6 / a² overflows while a * c''' is finite.
    let piece = [0., 0., 0., 0.1 * a];
    let mut cuts = Vec::new();
    stationary_cuts(piece, None, a, 2. * a, z, |x, positive_d2| {
        if !positive_d2 {
            cuts.push(x / a);
        }
    });
    assert!(cuts.iter().any(|y| (y - 1.583502896657097).abs() < 1e-12));
}

#[test]
fn wide_strike_search_follows_both_delta_directions() -> Result<()> {
    let lo = 1_f64.to_bits();
    for sign in [-1., 1.] {
        for missing in [None, Some(lo), Some(lo + 512)] {
            let mut probes = Vec::new();
            probe_strikes(&mut probes, lo, lo + 512, 0.5, |bits| {
                let d = 0.5 + sign * ((bits - lo) as f64 - 115.) / 1024.;
                Ok((Some(bits) != missing).then_some(d))
            })?;
            assert!(probes.contains(&(lo + 115)), "{sign} {missing:?}");
        }
    }
    Ok(())
}

#[test]
fn normalization_preserves_the_smaller_tail_before_division() -> Result<()> {
    let m = 1.3_f64;
    let d = f64::from_bits(m.to_bits() - 1);
    let z = -norm_cdf_inv((m - d) / m);
    assert_eq!(fixed_d1(Call, d, m)?, Some(z));
    assert_eq!(fixed_d1(OptionKind::Put, -d, m)?, Some(-z));
    assert_eq!(fixed_d1(Call, f64::from_bits(1), 3.)?, None);
    Ok(())
}

#[test]
fn feasible_intervals_exclude_unrepresentable_strikes_on_both_branches() {
    for (f, z, count) in [(1., -38., 1), (f64::MAX, 3., 1), (1e-300, 20., 2)] {
        let ranges = intervals(f, z);
        assert_eq!(ranges.len(), count);
        for (a, b) in ranges {
            let valid = |s| representable(f, f * log_moneyness(z, s).exp());
            assert!(a < b && valid(a) && valid(b));
            assert!(a == 0. || !valid(f64::from_bits(a.to_bits() - 1)));
            assert!(!valid(f64::from_bits(b.to_bits() + 1)));
        }
    }
}

fn equal_blend(surface: &Surface) -> Mixture<'_> {
    Mixture::Blended {
        lo: listed_expiry(surface.view(), 0).unwrap(),
        hi: listed_expiry(surface.view(), 1).unwrap(),
        weight: 0.5,
        forward: 1.,
    }
}

#[test]
fn mixed_spans_find_three_crossings_on_each_side_of_the_short_spline() -> Result<()> {
    let narrow = joined_curve(0.5, 1.5, 1e-7, -1e-8, 4., 5.);
    // Center each span at its fixed-d1 premium. The cubic perturbation
    // (u - 0.2)(u - 0.5)(u - 0.8) alternates across the three thirds.
    let span = |x: f64, z: f64| {
        let q = (z * z + 2. * x.ln()).sqrt();
        let level = 2. * black_otm_price_at_fixed_d1(z, (z.abs() - q).abs());
        let scale = 6. * level;
        let mut piece = [level - 0.08 * scale, 0.66 * scale, -1.5 * scale, scale];
        if x < 1. {
            piece[0] += 1. - (x - 0.01);
            piece[1] -= 0.02;
        }
        piece
    };
    let left = span(0.35, 4.);
    let right = span(1.65, -4.);
    let line = |a, b| [a, b - a, 0., 0.];
    let wide = CallSpline::from_pieces(
        vec![0.25, 0.34, 0.36, 1., 1.64, 1.66, 1.75],
        vec![
            line(0.75, left[0]),
            left,
            line(left.iter().sum(), 0.14),
            line(0.14, right[0]),
            right,
            line(right.iter().sum(), 1e-6),
        ],
        0.,
        1e-6,
        2.,
        1.,
    );
    let surface =
        Surface::from_test_curves(&load_fixture("ext_bimodal_event"), vec![narrow, wide], 1e-8);
    let source = Source::Mixture(equal_blend(&surface));
    for (kind, z, a, b) in [(Put, 4., 0.34, 0.36), (Call, -4., 1.64, 1.66)] {
        let query = Query { source, z };
        let mut roots = query
            .candidates(0.)?
            .into_iter()
            .map(|c| log_moneyness(z, c.0).exp())
            .filter(|&x| a < x && x < b)
            .collect::<Vec<_>>();
        roots.sort_unstable_by(f64::total_cmp);
        assert_eq!(roots.len(), 3, "{kind:?}: {roots:?}");
        for (i, x) in roots.into_iter().enumerate() {
            assert_eq!(
                (3. * (x - a) / (b - a)).floor() as usize,
                i,
                "{kind:?}: {x}"
            );
            let s = implied_s_from_time_value(x, query.price(x)?);
            let d = black_forward_delta(kind.pricing(), x, s);
            assert_abs_diff_eq!(d.abs(), norm_cdf(-4.), epsilon = 1e-12);
        }
    }
    Ok(())
}

fn joined_curve(l: f64, r: f64, put: f64, call: f64, alpha: f64, rate: f64) -> CallSpline {
    let start = 1. - l + put;
    CallSpline::from_pieces(
        vec![l, 1., r],
        vec![[start, 0.1 - start, 0., 0.], [0.1, call - 0.1, 0., 0.]],
        put,
        call,
        alpha,
        rate,
    )
}

#[test]
fn inner_wings_create_crossings_even_with_bounded_outer_slopes() -> Result<()> {
    let inner = joined_curve(0.8, 1.1, -1e-8, -1.88e-9, 2.5, 0.5);
    // The outer put rises from a flat tangent, the outer call is constant.
    // Each alternates above and below twice the Black premium minus the inner wing.
    let left = [0.9 + 32e-11, -0.7, 742e-11, 227e-11];
    let line = |a, b| [a, b - a, 0., 0.];
    let outer = CallSpline::from_pieces(
        vec![0.1, 0.8, 1., 1.1, 20.],
        vec![
            left,
            line(left.iter().sum(), 0.1),
            line(0.1, 2e-9),
            line(2e-9, 2e-9),
        ],
        32e-11,
        2e-9,
        2.,
        0.25,
    );
    let surface =
        Surface::from_test_curves(&load_fixture("ext_bimodal_event"), vec![inner, outer], 1e-8);
    let source = Source::Mixture(equal_blend(&surface));
    // G' and G'' have equal signs at both ends of each span. On the flat call
    // span even G''' has two hidden zeros, one on either side of the log-ratio minimum.
    for (kind, z, bounds) in [
        (Put, 5.9, [0.1, 0.25, 0.6, 0.8]),
        (Call, -5.5, [1.1, 1.5, 3., 6.]),
    ] {
        let query = Query { source, z };
        let roots = query.candidates(0.)?;
        let residual = |x: f64| {
            let q = (z * z + 2. * x.ln()).sqrt();
            let premium = (norm_cdf(-z.abs()) - x * norm_cdf(-q)).abs();
            premium - query.price(x).unwrap()
        };
        for pair in bounds.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            assert!(residual(a) * residual(b) < 0., "{z}: {pair:?}");
            let x = roots
                .iter()
                .map(|c| log_moneyness(z, c.0).exp())
                .find(|&x| a < x && x < b)
                .unwrap_or_else(|| panic!("missing crossing for {kind:?} in {pair:?}"));
            let s = implied_s_from_time_value(x, query.price(x)?);
            let delta = black_forward_delta(kind.pricing(), x, s);
            assert_abs_diff_eq!(delta.abs(), norm_cdf(-z.abs()), epsilon = 1e-12);
        }
    }
    Ok(())
}

#[test]
fn nested_wing_limits_recover_strikes_adjacent_to_all_four_joins() -> Result<()> {
    let curves = vec![
        joined_curve(0.5, 1.5, 0.01, 0.02, 4., 5.),
        joined_curve(0.25, 1.75, 0.02, 0.03, 2., 1.),
    ];
    let surface = Surface::from_test_curves(&load_fixture("ext_bimodal_event"), curves, 1e-8);
    let t = surface.maturities();
    let e = interpolate_expiry(surface.view(), t[0].midpoint(t[1]))?;
    let Source::Mixture(mix) = e.source else {
        unreachable!()
    };
    for j in [0.25_f64, 0.5, 1.5, 1.75] {
        let (kind, direction) = if j < 1. { (Put, -1) } else { (Call, 1) };
        let k = f64::from_bits(
            (j * e.forward())
                .to_bits()
                .checked_add_signed(direction)
                .unwrap(),
        );
        let x = k / e.forward();
        let tv = e.european_price(kind, k)? / e.prepaid_forward().unwrap();
        assert_abs_diff_eq!(mix.wing_limit(j), tv, epsilon = 1e-14);
        let s = e.iv(k)?.unwrap() * e.maturity().sqrt();
        let d = black_forward_delta(kind.pricing(), x, s);
        assert_abs_diff_eq!(
            e.strike_for_delta(kind, d)?.unwrap() / e.forward(),
            x,
            epsilon = 1e-13
        );
    }
    Ok(())
}

#[test]
fn common_wing_turns_use_both_slopes_even_with_opposite_residuals() {
    let chain = load_fixture("ext_bimodal_event");
    for (near, far, z, positive, a, b) in [
        (
            joined_curve(0.5, 1.5, 0.1, 0., 4., 5.),
            joined_curve(0.4, 1.75, 0.39, 0., 2., 1.),
            3.,
            false,
            0.25,
            0.399,
        ),
        (
            joined_curve(0.5, 1.5, -1e-8, 0., 20., 5.),
            joined_curve(0.49, 1.75, 1.5e-8, 0., 2., 1.),
            5.5,
            true,
            0.4,
            0.489,
        ),
        (
            joined_curve(0.5, 1.5, 0., -1e-8, 4., 20.),
            joined_curve(0.4, 1.51, 0., 2e-8, 2., 1.),
            -5.,
            false,
            1.511,
            1.8,
        ),
    ] {
        let surface = Surface::from_test_curves(&chain, vec![near, far], 1e-8);
        let mix = equal_blend(&surface);
        let residual = |x: f64| {
            let q = (z * z + 2. * x.ln()).sqrt();
            let d2 = if positive { q } else { -q };
            let slope = 0.5 * (surface.view().curve(0).slope(x) + surface.view().curve(1).slope(x));
            norm_pdf(d2) + d2 * (norm_cdf(d2) + slope)
        };
        assert!(
            residual(a) * residual(b) < 0.,
            "{z}: {} vs {}",
            residual(a),
            residual(b)
        );
        let mut cuts = Vec::new();
        spline_cuts(mix, z, |x, side| {
            if positive == side && a < x && x < b {
                cuts.push(x);
            }
        });
        assert!(
            cuts.iter().any(|&x| residual(x).abs() < 1e-14),
            "{z}: {cuts:?}"
        );
    }
}
