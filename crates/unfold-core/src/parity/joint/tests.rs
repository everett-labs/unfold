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

use super::*;
use crate::ExerciseStyle::American;
use crate::ExerciseStyle::European;
use crate::ExpiryQuotes;
use crate::OptionChain;
use crate::PremiumStyle::Upfront;
use crate::Quote;
use crate::parity::ParitySolver;
use crate::parity::pairs;

#[test]
fn american_discount_is_continuous_when_a_pair_loses_support() -> crate::Result<()> {
    let fit_curve = |shift| {
        let books = [0.25, 0.5].map(|t| {
            let mut quotes = Vec::new();
            for k in [90., 95., 100., 105., 110.] {
                let bump = if t == 0.5 && k == 100. { shift } else { 0. };
                let call = 120. - (1. - 0.06 * t) * k + bump;
                quotes.push(Quote::call(k, call - 0.05, call + 0.05));
                quotes.push(Quote::put(k, 19.95, 20.05));
            }
            ExpiryQuotes::new(t, quotes)
        });
        let input = OptionChain::new(ContractSpec::linear_spot(American), 0.01, books.into());
        ParitySolver::new(&CarryConfig::default()).estimate(&input.prepare()?)
    };
    // Two parity intervals span 0.20 together. Support fades over two more ticks.
    let boundary = 0.20 + 2. * 0.01;
    let inside = fit_curve(boundary - 1e-7)?;
    let outside = fit_curve(boundary + 1e-7)?;
    for (curve, count) in [(&inside, 5), (&outside, 4)] {
        for (j, expected) in [5, count].into_iter().enumerate() {
            let crate::CarrySource::JointFit { parity_pairs, .. } = curve.sources()[j] else {
                panic!("expected a parity fit");
            };
            assert_eq!(parity_pairs, expected);
        }
    }
    let a = inside.discount_factors().unwrap();
    let b = outside.discount_factors().unwrap();
    assert_abs_diff_eq!(a[0], b[0], epsilon = 1e-7);
    assert_abs_diff_eq!(a[1], b[1], epsilon = 1e-7);
    assert!((fit_curve(0.)?.discount_factors().unwrap()[1] - b[1]).abs() > 1e-5);
    Ok(())
}

#[test]
fn spread_shortcut_matches_huber_through_dividend_reweighting() -> crate::Result<()> {
    use crate::OptionKind::Call;
    use crate::OptionKind::Put;
    let times = [0.25, 0.50, 0.75];
    let cfg = CarryConfig::default();
    for (style, shift) in [
        (European, 0.),
        (European, 0.05),
        (European, 0.50),
        (American, 0.),
        (American, 0.2),
        (American, -0.2),
        (American, 2.),
        (American, -2.),
    ] {
        let spec = ContractSpec::linear_spot(style);
        let expiries = times.map(|t| {
            let prepaid = if t < 0.50 { 100.0 } else { 98.0 };
            let mut quotes = Vec::new();
            for k in [95.0, 100.0, 105.0] {
                let center = t == 0.50 && k == 100.;
                let call = prepaid - k + 10.0 + if center { shift } else { 0. };
                if style == American && center {
                    quotes.extend(if shift < 0. {
                        [
                            Quote::ask_only(Call, k, call + 0.01),
                            Quote::bid_only(Put, k, 9.99),
                        ]
                    } else {
                        [
                            Quote::bid_only(Call, k, call - 0.01),
                            Quote::ask_only(Put, k, 10.01),
                        ]
                    });
                } else {
                    quotes.extend([
                        Quote::call(k, call - 0.01, call + 0.01),
                        Quote::put(k, 9.99, 10.01),
                    ]);
                }
            }
            ExpiryQuotes::new(t, quotes)
        });
        let mut input = OptionChain::new(spec, 0.01, expiries.into());
        for _ in 0..2 {
            let chain = input.prepare()?;
            let data = pairs::collect(&chain, &cfg)?;
            let problem = Problem::new(&data, &times, &chain, &cfg)?;
            let cols = problem.columns();
            let (huber, q) = problem.program(Form::Huber, None, PriceBounds::Full);
            let solution =
                fit_dividends(q, cols, spec, |cost| huber.solve("Huber reference", cost))?;
            let reference = cols.estimates(&solution, &data);
            let fitted = fit(&data, &times, &chain, &cfg)?;
            assert!(reference.dividend_steps[1] > 1.0);
            let value = reference.prepaid[1] - 100. * reference.discounts[1];
            // Distance to the executable edge, signed towards the violated side.
            let gap = if shift < 0. {
                value + 2. - shift
            } else {
                shift - 2. - value
            } - 0.02;
            // The two full spreads total 0.04. For the American half-line
            // the half-year exercise risk is 0.6, with less than 0.2 of
            // discount uncertainty over the two-point forward gap.
            match (style, shift.abs()) {
                (_, 0.) => assert!(gap <= 0.),
                (American, 0.2) => assert!(gap > 0. && gap < 0.6),
                (American, _) => assert!(gap > 0.6_f64.hypot(0.2)),
                (European, 0.05) => assert!(gap > 0. && gap < 0.04),
                (European, _) => assert!(gap > 0.04),
            }
            assert_abs_diff_eq!(fitted.spot, reference.spot, epsilon = 1e-3);
            for j in 0..times.len() {
                assert_abs_diff_eq!(fitted.prepaid[j], reference.prepaid[j], epsilon = 1e-3);
                assert_abs_diff_eq!(fitted.discounts[j], reference.discounts[j], epsilon = 1e-5);
                assert_abs_diff_eq!(
                    fitted.dividend_steps[j],
                    reference.dividend_steps[j],
                    epsilon = 1e-3
                );
            }
            for book in &mut input.expiries {
                book.quotes.reverse();
            }
        }
    }
    Ok(())
}

#[test]
fn shared_upfront_forward_is_stationary() -> crate::Result<()> {
    let expiry = |t, call| {
        let quotes = vec![Quote::call(100.0, call, call), Quote::put(100.0, 1.0, 1.0)];
        let mut e = ExpiryQuotes::new(t, quotes);
        e.delivery = Some("A".into());
        e
    };
    let spec = ContractSpec::linear_futures(European, Upfront);
    let input = OptionChain::new(spec, 0.01, vec![expiry(0.02, 1.0), expiry(0.04, 1.2)]);
    let chain = input.prepare()?;
    let cfg = CarryConfig::default();
    let data = pairs::collect(&chain, &cfg)?;
    let times = &[0.02, 0.04];
    let fitted = fit(&data, times, &chain, &cfg)?;

    // Solve once more with the equality linearized at the fitted F and D.
    let problem = Problem::new(&data, times, &chain, &cfg)?;
    let cols = problem.columns();
    let state = SharedForwardState {
        deliveries: vec![DeliveryForward {
            group: &chain.calendar.groups()[0],
            forward: fitted.prepaid[0] / fitted.discounts[0] / data.prepaid_scale(0),
        }],
        discounts: fitted.discounts,
    };
    let next = problem.solve_step(Some(&state))?;
    for (j, &discount) in state.discounts.iter().enumerate() {
        let new_d = next[cols.discount(j)];
        let new_f = next[cols.prepaid(j)] * data.prepaid_scale(j) / new_d;
        assert_abs_diff_eq!(new_f, fitted.prepaid[j] / discount, epsilon = 1e-8);
        assert_abs_diff_eq!(new_d, discount, epsilon = 1e-8);
    }
    Ok(())
}

#[test]
fn tight_single_strike_expiry_keeps_full_rate_prior_without_cancellation() -> crate::Result<()> {
    let spec = ContractSpec::linear_futures(European, Upfront);
    let rate = 0.055;
    let times = [0.25, 0.5, 0.75, 1.0];
    let expiries = times
        .into_iter()
        .map(|t| {
            // Single tight strike (1e-5 half-spread) at K = 100 on F = 100 carries zero slope
            // information for D(T); centered WLS must give info_d == 0 and no bogus basis vote.
            let mut e = ExpiryQuotes::new(
                t,
                vec![
                    Quote::call(100.0, 5.0 - 1e-5, 5.0 + 1e-5),
                    Quote::put(100.0, 5.0 - 1e-5, 5.0 + 1e-5),
                ],
            );
            e.delivery = Some("A".into());
            e
        })
        .collect();
    let mut input = OptionChain::new(spec, 1e-5, expiries);
    input.rate_curve = vec![crate::RatePoint::new(0.5, rate)];
    let chain = input.prepare()?;
    let cfg = CarryConfig::default();
    let data = pairs::collect(&chain, &cfg)?;
    let problem = Problem::new(&data, &times, &chain, &cfg)?;
    let prior = problem.rate_prior.as_ref().unwrap();
    assert!(prior.basis_ridge.is_none());
    assert_eq!(prior.expiries.len(), 4);
    for entry in &prior.expiries {
        assert_abs_diff_eq!(entry.weight, RatePrior::BASE_WEIGHT, epsilon = 1e-15);
    }
    let fitted = fit(&data, &times, &chain, &cfg)?;
    for (&d, &t) in fitted.discounts.iter().zip(&times) {
        let implied = -d.ln() / t;
        assert!(
            (implied - rate).abs() <= RATE_DEADBAND + 1e-4,
            "single-strike expiry rate {implied} drifted outside deadband around {rate}"
        );
    }
    Ok(())
}

#[test]
fn zero_dte_slice_does_not_inflate_rate_info_or_veto_shared_basis() -> crate::Result<()> {
    let spec = ContractSpec::linear_spot(European);
    let true_rate = 0.04;
    let shifted_curve_rate = 0.06;
    let t_zero_dte = 10.0 / (365.0 * 24.0 * 60.0);
    let times = [t_zero_dte, 0.25, 0.5, 1.0];
    let spot = 100.0;
    let strikes = [90.0, 100.0, 110.0];

    let make_expiry = |t: f64, implied_rate: f64, half_spread: f64| {
        let d = (-implied_rate * t).exp();
        let quotes = strikes
            .iter()
            .flat_map(|&k| {
                // C - P = S - D * K with monotone, strictly convex call/put prices.
                let parity = spot - d * k;
                let tv = if (k - spot).abs() < 1e-6 { 2.0 } else { 0.5 };
                let call = tv + parity.max(0.0);
                let put = call - parity;
                [
                    Quote::call(k, call - half_spread, call + half_spread),
                    Quote::put(k, put - half_spread, put + half_spread),
                ]
            })
            .collect();
        ExpiryQuotes::new(t, quotes)
    };

    // 0DTE midpoint implies 9% (> shifted 6% + 25bp) from a ~1.7e-5 price tilt;
    // with unclamped basis_coeff, its rate information stays << 1 so it neither
    // casts an opposing vote against the 3 longer expiries nor loses its prior weight.
    let expiries = vec![
        make_expiry(t_zero_dte, 0.09, 5e-6),
        make_expiry(0.25, true_rate, 0.002),
        make_expiry(0.5, true_rate, 0.002),
        make_expiry(1.0, true_rate, 0.002),
    ];
    let mut input = OptionChain::new(spec, 1e-6, expiries);
    input.rate_curve = vec![crate::RatePoint::new(0.5, shifted_curve_rate)];
    let chain = input.prepare()?;
    let cfg = CarryConfig::default();
    let data = pairs::collect(&chain, &cfg)?;
    let problem = Problem::new(&data, &times, &chain, &cfg)?;
    let prior = problem.rate_prior.as_ref().unwrap();

    assert!(
        prior.basis_ridge.is_some(),
        "0DTE slice must not cast a spurious opposing vote vetoing shared_basis"
    );
    let zero_dte_prior = prior.expiries.iter().find(|e| e.expiry == 0).unwrap();
    assert!(
        zero_dte_prior.weight > 0.5 * RatePrior::BASE_WEIGHT,
        "0DTE slice rate info should stay small, got weight {}",
        zero_dte_prior.weight
    );

    let fitted = fit(&data, &times, &chain, &cfg)?;
    for (&d, &t) in fitted.discounts[1..].iter().zip(&times[1..]) {
        let implied = -d.ln() / t;
        assert_abs_diff_eq!(implied, true_rate, epsilon = 1e-3);
    }
    Ok(())
}
