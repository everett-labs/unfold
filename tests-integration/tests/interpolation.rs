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

//! Expiry interpolation, carry curve columns and implied discrete dividends.

use approx::assert_abs_diff_eq;
use serde_json::json;
use tests_integration::load_fixture;
use tests_integration::reference_call;
use tests_integration::spot;
use unfold_core::CarryCurve;
use unfold_core::CarryPoint;
use unfold_core::CarryQuery;
use unfold_core::ContractSpec;
use unfold_core::DividendPolicy;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::European;
use unfold_core::Expiry;
use unfold_core::ExpiryQuotes;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::Quote;
use unfold_core::Result;
use unfold_core::Surface;
use unfold_core::unfold;

fn audited_surface(chain: &OptionChain) -> Result<Surface> {
    let fit = unfold(chain)?;
    assert!(fit.audit.as_ref().is_some_and(|a| a.passed));
    Ok(fit.surface)
}

fn dividend_expiry(t: f64, prepaid: f64, rate: f64, tick: f64, count: usize) -> ExpiryQuotes {
    let discount = (-rate * t).exp();
    let forward = prepaid / discount;
    let mut quotes = Vec::new();
    for &k in &[90.0, 95.0, 100.0, 105.0, 110.0][..count] {
        let call = prepaid * reference_call(k / forward, 0.2_f64.powi(2) * t);
        let put = call - discount * (forward - k);
        quotes.push(Quote::call(k, call - tick / 2.0, call + tick / 2.0));
        quotes.push(Quote::put(k, put - tick / 2.0, put + tick / 2.0));
    }
    ExpiryQuotes::new(t, quotes)
}

#[test]
fn interpolation_preserves_listed_carry_columns() -> Result<()> {
    let mut named = load_fixture("syn_futures_style_margin");
    for (j, expiry) in named.expiries.iter_mut().enumerate() {
        expiry.delivery = Some(format!("future-{j}"));
    }
    let mut without_spot = load_fixture("syn_crypto_inverse_pure");
    without_spot.spot_ref = None;
    for chain in [
        load_fixture("syn_american_discrete_div"),
        load_fixture("syn_crypto_inverse_pure"),
        without_spot,
        load_fixture("ext_limit_up_fut"),
        named,
    ] {
        let fit = unfold(&chain)?;
        let curve = fit.surface.carry();
        for (j, &maturity) in curve.maturities().iter().enumerate() {
            let expected = CarryPoint {
                maturity,
                forward: curve.forwards()[j],
                discount_factor: curve.discount_factors().map(|d| d[j]),
                prepaid_forward: curve.prepaid_forwards().map(|a| a[j]),
                zero_rate: curve.zero_rates().map(|r| r[j]),
                implied_yield: curve.implied_yields().map(|q| q[j]),
            };
            let listed = fit.surface.expiry(j).unwrap();
            let view = fit.surface.interpolate_expiry_with(
                maturity,
                CarryQuery {
                    delivery: listed.delivery(),
                    ..Default::default()
                },
            )?;
            assert_eq!(view.carry(), expected);
            assert_eq!(view.atm_iv()?, listed.atm_iv());
            assert_eq!(view.atm_total_variance()?, listed.atm_total_variance());
            let actual = view.distribution();
            let reference = listed.distribution();
            for k in [
                0.,
                0.7 * listed.forward(),
                listed.forward(),
                1.2 * listed.forward(),
            ] {
                for kind in [Call, Put] {
                    assert_eq!(
                        view.european_price(kind, k)?,
                        listed.european_price(kind, k)?
                    );
                }
                if k > 0. {
                    assert_eq!(view.iv(k)?, listed.iv(k)?);
                    assert_eq!(view.total_variance(k)?, listed.total_variance(k)?);
                }
                assert_eq!(actual.density(k), reference.density(k));
                assert_eq!(actual.cdf(k), reference.cdf(k));
            }
            assert_eq!(actual.quantile(0.8), reference.quantile(0.8));
            assert_eq!(actual.mean()?, reference.mean()?);
            assert_eq!(actual.moments()?, reference.moments()?);
            assert_eq!(actual.mode()?, reference.mode()?);
            assert_eq!(actual.quoted_mass(), reference.quoted_mass());
            for dividends in [
                DividendPolicy::Smooth,
                DividendPolicy::DiscreteAtEstimatedTime,
            ] {
                let query = CarryQuery {
                    delivery: curve.deliveries()[j].as_deref(),
                    dividends,
                };
                assert_eq!(curve.interpolate_with(maturity, query)?, expected);
            }
        }
    }
    Ok(())
}

#[test]
fn interpolated_variance_tracks_strict_iv_across_maturities() -> Result<()> {
    let surface = unfold(&load_fixture("syn_crypto_inverse_pure"))?.surface;
    let lo = surface.maturities()[0];
    let hi = surface.maturities()[1];
    let mut previous = 0.;
    for t in [lo / 2., lo, (lo + hi) / 2., hi] {
        let view = surface.interpolate_expiry(t)?;
        let f = view.forward();
        let atm = view.atm_iv()?.expect("ATM IV");
        assert_eq!(view.iv(f)?, Some(atm));
        let variance = view.atm_total_variance()?.expect("ATM variance");
        assert_eq!(variance, atm * atm * t);
        assert!(variance > previous, "T={t}, {variance} <= {previous}");
        previous = variance;

        let k = 1.02 * f;
        let iv = view.iv(k)?.expect("active strike IV");
        let w = view.total_variance(k)?.expect("active strike variance");
        assert_eq!(w, iv * iv * t);
        // Inverse premiums are already in normalized units.
        assert_abs_diff_eq!(
            reference_call(k / f, w),
            view.european_price(Call, k)?,
            epsilon = 1e-9
        );
    }
    Ok(())
}

#[test]
fn interpolated_variance_distinguishes_invalid_strikes_from_unavailable_iv() -> Result<()> {
    let surface = unfold(&load_fixture("syn_american_discrete_div"))?.surface;
    let listed = surface.expiry_by_label("2027-01-29").unwrap();
    let view = surface.interpolate_expiry(listed.maturity())?;
    let far = 1e6 * listed.forward();
    assert_eq!(listed.total_variance(far)?, None);
    assert_eq!(view.total_variance(far)?, listed.total_variance(far)?);
    // The smallest positive strike underflows when divided by this forward.
    for k in [0., -1., f64::NAN, f64::INFINITY, f64::from_bits(1)] {
        let expected = listed.total_variance(k).unwrap_err().kind();
        assert_eq!(expected, ErrorKind::InvalidInput);
        assert_eq!(
            view.total_variance(k).unwrap_err().kind(),
            expected,
            "strike={k}"
        );
    }
    Ok(())
}

fn triangular_surface(surface: &Surface) -> Result<Surface> {
    let mut snapshot = serde_json::to_value(surface.to_snapshot()).unwrap();
    snapshot["expiries"].as_array_mut().unwrap().truncate(1);
    let row = &mut snapshot["expiries"][0];
    // Density min(x, 2-x) on [0, 2]. The put x^3/6 joins the spline at 1/4
    // with mass 1/32 and matches the call (2-x)^3/6 at the forward.
    row["breakpoints"] = json!([0.25, 0.5, 1., 1.5, 2.]);
    row["controls"] = json!([289. / 384., 43. / 64., 7. / 16., 1. / 8., 0., 0., 0.]);
    row["left_tail_alpha"] = json!(3.);
    row["left_tail_put"] = json!(0.25_f64.powi(3) / 6.);
    row["right_tail_lambda"] = json!(4.);
    Surface::from_snapshot(serde_json::from_value(snapshot).unwrap())
}

#[test]
fn short_expiries_recenter_log_returns_at_tiny_maturities() -> Result<()> {
    let event = audited_surface(&load_fixture("ext_bimodal_event"))?;
    let triangle = triangular_surface(&event)?;
    let fitted = triangle.expiry(0).unwrap().distribution().normalized();
    assert_abs_diff_eq!(fitted.cdf(0.25), 1. / 32., epsilon = 1e-14);
    for surface in [triangle, event] {
        let first = surface.expiry(0).unwrap();
        let t0 = first.maturity();
        let variance = first.distribution().log_returns().moments()?.variance;
        for s in [1e-3, 1e-7, 1e-10, 1e-13, 1e-17] {
            let t = t0 * s * s;
            let short = surface.interpolate_expiry(t)?;
            let dist = short.distribution();
            let returns = dist.log_returns();
            let mean = returns.mean()? / s;
            let rate = returns.moments()?.variance / t;
            let cdf = dist.cdf(short.forward());
            // The linear term in log E[Z^s] cancels, leaving half the log variance at second order.
            assert_abs_diff_eq!(mean, -0.5 * s * variance, epsilon = s * s + 1e-12);
            assert_abs_diff_eq!(rate, variance / t0, epsilon = 1e-10);
            assert!(0.3 < cdf && cdf < 0.7, "s={s}, cdf={cdf}");
        }
    }
    Ok(())
}

#[test]
fn contracted_triangle_preserves_the_downside_across_the_wing_join() -> Result<()> {
    let surface = triangular_surface(&audited_surface(&load_fixture("ext_bimodal_event"))?)?;
    let first = surface.expiry(0).unwrap();
    let variance = first.distribution().log_returns().moments()?.variance;
    let s = 1e-17;
    let short = surface.interpolate_expiry(first.maturity() * s * s)?;
    let dist = short.distribution();
    let f = short.forward();
    let cdf = dist.cdf(f);
    // Below the forward the original CDF is x^2/2, including the entire
    // power wing. After contraction the conditional log CDF is exp(2y/s).
    let downside = dist.condition(..f)?.log_returns();
    assert_abs_diff_eq!(downside.mean()? / s, -0.5, epsilon = 1e-12);
    let p = 0.01_f64;
    assert_abs_diff_eq!(
        downside.quantile(p).unwrap() / s,
        p.ln() / 2.,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        dist.log_returns().quantile(p * cdf).unwrap() / s,
        p.ln() / 2.,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        dist.log_returns().density(0.) * s,
        2. * cdf,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        short.european_price(Put, f)? / short.prepaid_forward().unwrap() / s,
        cdf / (2. + s),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        dist.normalized().moments()?.variance / (s * s),
        variance,
        epsilon = 1e-12
    );
    Ok(())
}

#[test]
fn short_expiry_rejects_overflowing_wing_exponent() -> Result<()> {
    let surface = audited_surface(&load_fixture("ext_bimodal_event"))?;
    let mut snapshot = serde_json::to_value(surface.to_snapshot()).unwrap();
    snapshot["expiries"].as_array_mut().unwrap().truncate(1);
    let row = &mut snapshot["expiries"][0];
    // A steep, empty wing leaves the spline intact while allowing k / s to overflow.
    row["left_tail_alpha"] = 1e150.into();
    row["left_tail_put"] = 0.0.into();
    let surface = Surface::from_snapshot(serde_json::from_value(snapshot).unwrap())?;
    let tiny = surface.interpolate_expiry(1e-310)?;
    let cdf = tiny.distribution().cdf(tiny.forward());
    assert!(0.3 < cdf && cdf < 0.7, "cdf={cdf}");
    assert_eq!(
        surface
            .interpolate_expiry(f64::from_bits(1))
            .unwrap_err()
            .kind(),
        ErrorKind::SolverFailure
    );
    Ok(())
}

#[test]
fn single_inverse_expiry_contracts_only_with_supplied_spot() -> Result<()> {
    let mut chain = load_fixture("syn_crypto_inverse_pure");
    chain.expiries.truncate(1);
    let surface = unfold(&chain)?.surface;
    let t = surface.maturities()[0];
    surface.interpolate_expiry(t)?;
    surface.interpolate_expiry(t - 1e-13)?;
    let short = surface.interpolate_expiry(t / 2.)?;
    let f = short.forward();
    assert!(short.european_price(Call, f)? > 0.);
    assert_abs_diff_eq!(
        short.european_price(Call, 0.9 * f)? - short.european_price(Put, 0.9 * f)?,
        0.1,
        epsilon = 1e-14
    );
    assert_eq!(
        surface.interpolate_expiry(t + 1e-13).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    chain.spot_ref = None;
    let surface = unfold(&chain)?.surface;
    surface.interpolate_expiry(t)?;
    for maturity in [t - 1e-13, t / 2.] {
        assert_eq!(
            surface.interpolate_expiry(maturity).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    Ok(())
}

#[test]
fn inverse_blend_keeps_coin_premiums_at_fixed_moneyness() -> Result<()> {
    let mut chain = load_fixture("syn_crypto_inverse_pure");
    chain.expiries.truncate(2);
    let surface = unfold(&chain)?.surface;
    let lo = surface.expiry(0).unwrap();
    let hi = surface.expiry(1).unwrap();
    let mid = surface.interpolate_expiry((lo.maturity() + hi.maturity()) / 2.)?;
    for kind in [Call, Put] {
        let a = lo.european_price(kind, 0.97 * lo.forward())?;
        let b = hi.european_price(kind, 0.97 * hi.forward())?;
        assert_abs_diff_eq!(
            mid.european_price(kind, 0.97 * mid.forward())?,
            (a + b) / 2.,
            epsilon = 1e-12
        );
    }
    Ok(())
}

#[test]
fn inverse_interpolation_needs_spot_only_before_first_expiry() -> Result<()> {
    let mut chain = load_fixture("syn_crypto_inverse_pure");
    let fit = unfold(&chain)?;
    let curve = fit.surface.carry();
    let t = curve.maturities()[0];
    let first = curve.forwards()[0];
    let short = curve.interpolate(t / 2.0)?;
    assert_abs_diff_eq!(
        short.forward,
        (curve.spot().unwrap() * first).sqrt(),
        epsilon = 1e-9
    );
    chain.spot_ref = None;
    let fit = unfold(&chain)?;
    let curve = fit.surface.carry();
    assert_eq!(
        curve.interpolate(t / 2.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let mid = (t + curve.maturities()[1]) / 2.0;
    assert_abs_diff_eq!(
        curve.interpolate(mid)?.forward,
        (curve.forwards()[0] * curve.forwards()[1]).sqrt(),
        epsilon = 1e-9
    );
    Ok(())
}

#[test]
fn spot_interpolation_anchors_at_spot_and_steps_only_at_the_dividend_midpoint() -> Result<()> {
    let fit = unfold(&load_fixture("syn_american_discrete_div"))?;
    let curve = fit.surface.carry();
    let last = *curve.maturities().last().unwrap();
    for t in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -1.0,
        0.0,
        last + 0.01,
    ] {
        assert_eq!(
            fit.surface.interpolate_expiry(t).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            curve.interpolate(t).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    let named = CarryQuery {
        delivery: Some("A"),
        ..Default::default()
    };
    assert_eq!(
        curve.interpolate_with(last, named).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let spot = curve.spot().unwrap();
    let short = curve.interpolate(1e-18)?;
    assert_abs_diff_eq!(
        short.zero_rate.unwrap(),
        curve.zero_rates().unwrap()[0],
        epsilon = 1e-14
    );
    assert_abs_diff_eq!(
        short.implied_yield.unwrap(),
        curve.implied_yields().unwrap()[0],
        epsilon = 1e-14
    );
    assert_abs_diff_eq!(short.forward, spot, epsilon = 1e-7);
    assert_abs_diff_eq!(short.discount_factor.unwrap(), 1.0, epsilon = 1e-9);

    let event = curve.dividends().unwrap()[0];
    let mid = event.estimated_time;
    let a = curve.prepaid_forwards().unwrap();
    let d = curve.discount_factors().unwrap();
    let smooth = curve.interpolate(mid)?;
    let prepaid = (a[0] * a[1]).sqrt();
    let discount = (d[0] * d[1]).sqrt();
    assert_abs_diff_eq!(smooth.prepaid_forward.unwrap(), prepaid, epsilon = 1e-10);
    assert_abs_diff_eq!(smooth.forward, prepaid / discount, epsilon = 1e-10);
    assert_abs_diff_eq!(
        smooth.zero_rate.unwrap(),
        -discount.ln() / mid,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        smooth.implied_yield.unwrap(),
        -(prepaid / spot).ln() / mid,
        epsilon = 1e-12
    );

    let query = CarryQuery {
        dividends: DividendPolicy::DiscreteAtEstimatedTime,
        ..Default::default()
    };
    let discrete = |t| {
        curve
            .interpolate_with(t, query)
            .unwrap()
            .prepaid_forward
            .unwrap()
    };
    let stepped = fit.surface.interpolate_expiry_with(mid, query)?;
    assert_eq!(stepped.carry(), curve.interpolate_with(mid, query)?);
    assert_eq!(stepped.european_price(Call, 0.)?, discrete(mid));
    assert_ne!(
        stepped.forward(),
        fit.surface.interpolate_expiry(mid)?.forward()
    );
    let short = curve.maturities()[0] / 2.;
    assert_eq!(
        fit.surface.interpolate_expiry(short)?.carry(),
        curve.interpolate(short)?
    );
    let before = discrete(mid - 1e-12);
    let after = discrete(mid);
    assert!(after > 0.0);
    assert_abs_diff_eq!(before - after, event.present_value, epsilon = 1e-8);
    assert_abs_diff_eq!(before / a[0], a[1] / after, epsilon = 1e-10);
    assert_abs_diff_eq!(discrete(event.earliest + 1e-12), a[0], epsilon = 1e-8);
    assert_abs_diff_eq!(discrete(event.latest - 1e-12), a[1], epsilon = 1e-8);
    Ok(())
}

fn assert_expiry_matches_carry(
    expiry: Expiry<'_>,
    expected: &ExpiryQuotes,
    curve: &CarryCurve,
    j: usize,
) {
    assert_eq!(expiry.label(), expected.label.as_deref());
    assert_eq!(expiry.maturity(), expected.maturity);
    assert_eq!(expiry.forward(), curve.forwards()[j]);
    assert_eq!(
        expiry.discount_factor(),
        curve.discount_factors().map(|d| d[j])
    );
    assert_eq!(
        expiry.prepaid_forward(),
        curve.prepaid_forwards().map(|a| a[j])
    );
    assert_eq!(expiry.zero_rate(), curve.zero_rates().map(|r| r[j]));
    assert_eq!(expiry.implied_yield(), curve.implied_yields().map(|q| q[j]));
    assert_eq!(expiry.carry_source(), curve.sources()[j]);
    if let Some(d) = curve.discount_factors() {
        let a = curve.prepaid_forwards().unwrap()[j];
        assert_eq!(curve.forwards()[j], a / d[j]);
        assert_eq!(
            curve.zero_rates().unwrap()[j],
            -d[j].ln() / expected.maturity
        );
        if let Some(q) = curve.implied_yields() {
            let ratio = (-q[j] * expected.maturity).exp();
            assert_abs_diff_eq!(ratio, a / curve.spot().unwrap(), epsilon = 1e-14);
        }
    }
}

#[test]
fn carry_columns_follow_contract_and_maturity_order() {
    for (name, has_discount, has_yield, has_spot) in [
        ("ext_bimodal_event", true, true, true),
        ("ext_limit_up_fut", true, false, false),
        ("syn_futures_style_margin", false, false, false),
        ("syn_crypto_inverse_pure", false, false, true),
    ] {
        let mut chain = load_fixture(name);
        chain.expiries.reverse();
        let fit = unfold(&chain).unwrap();
        let curve = fit.surface.carry();
        let n = chain.expiries.len();
        assert_eq!(curve.maturities(), fit.surface.maturities());
        assert_eq!(fit.surface.expiries().len(), n);
        assert_eq!(curve.forwards().len(), n);
        assert_eq!(curve.sources().len(), n);
        assert_eq!(curve.spot().is_some(), has_spot);
        assert_eq!(curve.discount_factors().is_some(), has_discount);
        assert_eq!(curve.prepaid_forwards().is_some(), has_discount);
        assert_eq!(curve.zero_rates().is_some(), has_discount);
        assert_eq!(curve.implied_yields().is_some(), has_yield);
        assert_eq!(curve.dividends().is_some(), has_yield);
        for (j, e) in chain.expiries.iter().rev().enumerate() {
            assert_expiry_matches_carry(fit.surface.expiry(j).unwrap(), e, curve, j);
        }
    }
}

#[test]
fn implied_dividends_are_events_within_maturity_windows() {
    let fit = unfold(&load_fixture("syn_american_discrete_div")).unwrap();
    let carry = fit.surface.carry();
    assert_eq!(carry.maturities().len(), 5);
    let [event] = carry.dividends().unwrap() else {
        panic!("expected one discrete dividend");
    };
    assert_eq!(event.earliest, carry.maturities()[0]);
    assert_eq!(event.latest, carry.maturities()[1]);
    let midpoint = 0.5 * (event.earliest + event.latest);
    assert_abs_diff_eq!(event.estimated_time, midpoint, epsilon = 1e-12);
    let prepaid = carry.prepaid_forwards().unwrap();
    assert!(event.present_value > 0.0);
    assert!(event.present_value < prepaid[0]);
    let d = carry.discount_factors().unwrap();
    let midpoint_discount = (d[0] * d[1]).sqrt();
    assert_abs_diff_eq!(
        event.estimated_cash * midpoint_discount,
        event.present_value,
        epsilon = 1e-12
    );
}

#[test]
fn discrete_interpolation_tracks_first_and_separated_payments() -> Result<()> {
    // Exercise across strikes separates a front payment from continuous yield.
    let mut single = spot::spot_book(&[8, 100, 200], &[(4, 5.)], 0.);
    single.spot_ref = Some(100.);
    let tick = 0.01;
    let expiries = [(30., 100.), (37., 98.), (90., 98.), (97., 96.)]
        .map(|(days, prepaid)| dividend_expiry(days / 365., prepaid, 0.04, tick, 5));
    let separated = OptionChain::new(ContractSpec::linear_spot(European), tick, expiries.into());
    let query = CarryQuery {
        dividends: DividendPolicy::DiscreteAtEstimatedTime,
        ..Default::default()
    };
    let fit = unfold(&separated)?;
    let curve = fit.surface.carry();
    let gap = (curve.maturities()[1] + curve.maturities()[2]) / 2.;
    assert_eq!(curve.interpolate_with(gap, query)?, curve.interpolate(gap)?);

    let first = unfold(&single)?;
    for (curve, windows) in [(first.surface.carry(), &[0][..]), (curve, &[1, 3][..])] {
        let events = curve.dividends().unwrap();
        assert_eq!(events.len(), windows.len(), "{events:?}");
        let discrete = |t| {
            curve
                .interpolate_with(t, query)
                .unwrap()
                .prepaid_forward
                .unwrap()
        };
        let a = curve.prepaid_forwards().unwrap();
        for (event, &hi) in events.iter().zip(windows) {
            let start = event.earliest;
            let end = curve.maturities()[hi];
            assert_eq!(event.latest, end);
            let left = if hi == 0 {
                curve.spot().unwrap()
            } else {
                a[hi - 1]
            };
            let right = a[hi];
            let mid = event.estimated_time;
            let before = discrete(mid - 1e-12);
            let after = discrete(mid);
            assert_abs_diff_eq!(before - after, event.present_value, epsilon = 1e-8);
            assert_abs_diff_eq!(
                discrete((start + mid) / 2.),
                (left * before).sqrt(),
                epsilon = 1e-8
            );
            assert_abs_diff_eq!(
                discrete((mid + end) / 2.),
                (after * right).sqrt(),
                epsilon = 1e-8
            );
        }
    }
    Ok(())
}

#[test]
fn european_spot_parity_recovers_known_dividend_pv() -> Result<()> {
    let spot = 100.0;
    let rate = 0.04_f64;
    // Weekly expiries bracket the payment tightly enough to distinguish it from continuous yield.
    let (t0, t1) = (90.0 / 365.0, 97.0 / 365.0);
    let div_cash = 2.0;
    let div_pv = div_cash * (-rate * 0.5 * (t0 + t1)).exp();
    let tick = 0.01;
    // The same dividend must survive with only three pairs as well as five.
    for count in [3, 5] {
        let fit = |pv: f64| {
            let spec = ContractSpec::linear_spot(European);
            let slices = vec![
                dividend_expiry(t0, spot, rate, tick, count),
                dividend_expiry(t1, spot - pv, rate, tick, count),
            ];
            audited_surface(&OptionChain::new(spec, tick, slices))
        };
        let with_dividend = fit(div_pv)?;
        let [event] = with_dividend.carry().dividends().unwrap() else {
            panic!("expected one discrete dividend");
        };
        assert_eq!((event.earliest, event.latest), (t0, t1));
        assert_abs_diff_eq!(event.present_value, div_pv, epsilon = tick);
        assert!(fit(0.0)?.carry().dividends().unwrap().is_empty());
    }
    Ok(())
}

#[test]
fn empty_dividend_schedule_is_distinct_from_an_inapplicable_one() {
    let spot = unfold(&load_fixture("ext_bimodal_event")).unwrap();
    assert!(spot.surface.carry().dividends().unwrap().is_empty());
    for name in [
        "ext_limit_up_fut",
        "syn_futures_style_margin",
        "syn_crypto_inverse_pure",
    ] {
        assert!(
            unfold(&load_fixture(name))
                .unwrap()
                .surface
                .carry()
                .dividends()
                .is_none()
        );
    }
}
