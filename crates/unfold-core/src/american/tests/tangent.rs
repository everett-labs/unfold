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

use std::iter;

use approx::abs_diff_eq;
use approx::assert_abs_diff_eq;
use serde_json::json;

use crate::CarryCurve;
use crate::ContractSpec;
use crate::ExerciseStyle::American;
use crate::ExpiryQuotes;
use crate::OptionChain;
use crate::OptionKind;
use crate::OptionKind::Call;
use crate::OptionKind::Put;
use crate::PremiumStyle;
use crate::PremiumStyle::FuturesStyle;
use crate::PremiumStyle::Upfront;
use crate::american::DeliverySchedule;
use crate::american::ExerciseTree;
use crate::american::TreeMarket;
use crate::american::grid::TerminalKnot;
use crate::american::tangent::ExerciseGradient;
use crate::american::tangent::Tangent;
use crate::american::tangent::TangentPrice;
use crate::american::tests::FAR;
use crate::american::tests::NEAR;
use crate::american::tests::VARIANCE;
use crate::american::tests::delivery_carry;
use crate::american::tests::fixed_delivery;
use crate::american::tests::futures_surface;
use crate::american::tests::quoted_pair;
use crate::american::validate_trace;
use crate::black::black_price;
use crate::spline_qp::ExpirySnapshot;
use crate::test_support::load_fixture;
use crate::unfold;

#[derive(Clone, Copy, Debug)]
struct Case {
    style: PremiumStyle,
    spot: Option<f64>,
    forward: f64,
    discount: f64,
    maturity: f64,
    sigma: f64,
    steps: usize,
    earlier_variance: f64,
    earlier_pv: f64,
    payment_pv: f64,
    dividend_ex_time: Option<f64>,
    next_maturity: Option<f64>,
}

const FUTURES: Case = Case {
    style: Upfront,
    spot: None,
    forward: 100.0,
    discount: 0.94,
    maturity: 1.0,
    sigma: 0.23,
    steps: 12,
    earlier_variance: 0.0,
    earlier_pv: 0.0,
    payment_pv: 0.0,
    dividend_ex_time: None,
    next_maturity: None,
};

const SPOT: Case = Case {
    spot: Some(100.0),
    forward: 102.0,
    earlier_variance: 0.016,
    ..FUTURES
};

pub(super) fn row(
    t: f64,
    f: f64,
    d: f64,
    payment_pv: Option<f64>,
    ex_time: Option<f64>,
) -> ExpirySnapshot {
    // Restore all dependent carry columns after each bump. Spline fields are unused.
    serde_json::from_value(json!({
        "maturity": t, "forward": f, "prepaid_forward": f * d, "discount_factor": d,
        "dividend_pv_step": payment_pv, "dividend_ex_time": ex_time,
        "quote_selection": "all", "carry_source": {"kind": "joint_fit", "parity_pairs": 1},
        "width": 0.2, "breakpoints": [], "controls": [],
        "left_tail_alpha": 2.0, "right_tail_lambda": 1.0, "left_tail_put": 0.0
    }))
    .unwrap()
}

fn build_tangent(
    carry: &CarryCurve,
    expiry: usize,
    clock: Option<(&[f64], &[f64])>,
    steps: usize,
) -> Tangent {
    let group = carry.calendar.group_of(expiry);
    let times: Vec<_> = iter::once(0.0)
        .chain(group.expiries().iter().map(|&j| carry.times[j]))
        .collect();
    let schedule = DeliverySchedule::new(carry, group, &times);
    let tree = ExerciseTree::from_carry(carry, expiry, &schedule, clock, steps);
    Tangent::from_carry(carry, expiry, &schedule, tree)
}

impl Case {
    fn build(self) -> Tangent {
        let spec = match self.spot {
            Some(_) => ContractSpec::linear_spot(American),
            None => ContractSpec::linear_futures(American, self.style),
        };
        let mut rows = Vec::new();
        if self.spot.is_some() && self.maturity > 0.25 {
            rows.push(row(0.25, 100.0, 0.98, Some(self.earlier_pv), None));
        }
        let expiry = rows.len();
        let payment_pv = self.spot.map(|_| self.payment_pv);
        rows.push(row(
            self.maturity,
            self.forward,
            self.discount,
            payment_pv,
            self.dividend_ex_time,
        ));
        if let Some(next) = self.next_maturity {
            // Keep the neighboring expiry fixed when bumping the target.
            rows.push(row(next, 102.0, 0.94, self.spot.map(|_| 0.0), None));
        }
        let carry = CarryCurve::from_snapshot(spec, self.spot, &rows).unwrap();
        let times = [0.0, 0.25, self.maturity];
        let variances = [0.0, self.earlier_variance, 0.04];
        let clock = (expiry > 0).then_some((&times[..], &variances[..]));
        build_tangent(&carry, expiry, clock, self.steps)
    }

    fn check(self, kind: OptionKind, strike: f64) -> ExerciseGradient {
        let tangent = self.build();
        let reference = tangent.tree().price(kind, strike, self.sigma).american;
        let black = black_price(
            kind,
            self.forward,
            strike,
            self.maturity,
            self.sigma,
            self.discount,
        );
        let price = |european| tangent.price(kind, strike, self.sigma, european).unwrap();
        let ordinary = price(black);
        assert!(
            abs_diff_eq!(ordinary.price, reference, epsilon = 1e-12),
            "{self:?} {kind:?} {strike}: {ordinary:?} vs scalar price {reference}"
        );

        // Hold the supplied European fixed above the exercise floor.
        let result = price(black + 1.0);
        assert!(
            !result.floor_active,
            "{self:?} {kind:?} {strike}: {result:?}"
        );
        assert!(
            abs_diff_eq!(result.price, reference + 1.0, epsilon = 1e-12),
            "{self:?} {kind:?} {strike}: {result:?} vs scalar price {reference} plus one"
        );

        let premium = |case: Case| {
            case.build()
                .tree()
                .price(kind, strike, case.sigma)
                .premium()
                .value()
        };
        let verify = |field: &str, actual: f64, h: f64, bump: &dyn Fn(f64) -> Case| {
            let fd = (premium(bump(h)) - premium(bump(-h))) / (2.0 * h);
            assert!(
                (actual - fd).abs() < 2e-7,
                "{self:?} {kind:?} {strike} {field}: {actual} vs finite difference {fd} (h={h})"
            );
        };
        let g = result.gradient;
        verify("forward", g.forward, 1e-5, &|h| Case {
            forward: self.forward + h,
            ..self
        });
        // Futures-style margin fixes the discount at one.
        if self.style == Upfront {
            verify("discount", g.discount, 1e-6, &|h| Case {
                discount: self.discount + h,
                ..self
            });
        }
        let dv = self.sigma.clamp(1e-5, 0.01) * 1e-4;
        verify("volatility", g.volatility, dv, &|h| Case {
            sigma: self.sigma + h,
            ..self
        });
        match self.spot {
            Some(spot) => verify("spot", g.spot, 1e-5, &|h| Case {
                spot: Some(spot + h),
                ..self
            }),
            None => assert_eq!(g.spot, 0.0, "{self:?} {kind:?} {strike}"),
        }
        if self.payment_pv > 0.0 {
            verify("payment_pv", g.payment_pv, 1e-5, &|h| Case {
                payment_pv: self.payment_pv + h,
                ..self
            });
        } else {
            assert_eq!(g.payment_pv, 0.0, "{self:?} {kind:?} {strike}");
        }
        g
    }

    fn check_strikes(self, strikes: &[f64]) {
        for kind in [Call, Put] {
            for &strike in strikes {
                self.check(kind, strike);
            }
        }
    }
}

#[test]
fn delivery_gradients_match_fixed_clock_repricing() {
    for (near_rate, increment, european, floor_active) in [
        (0.02, 0.08, 20.0, false),
        // Keep the discount bump away from the zero-rate exercise tie.
        (0.01, 0.0, 20.0, false),
        (-0.04, 0.08, 0.0, true),
    ] {
        let surface = futures_surface(near_rate, 0.05, increment);
        let carry = surface.carry();
        let market = TreeMarket::new(carry, &surface);
        let tangent = market.tangent_for_expiry(1, 75);
        for (kind, k) in [(Call, 92.0), (Put, 108.0)] {
            let sigma = 0.37;
            let result = tangent.price(kind, k, sigma, european).unwrap();
            let context = format!("{kind:?} K={k} rate={near_rate} increment={increment}");
            assert_eq!(result.floor_active, floor_active, "{context}");
            // Hold the spline price and ATM clock fixed. Move both forwards
            // together and each discount independently.
            let reprice = |f, discounts, vol| {
                let bumped = delivery_carry(f, [NEAR, FAR], discounts);
                let tree = TreeMarket::new(&bumped, &surface).for_expiry(1, 75);
                let premium = tree.price(kind, k, vol).premium().value();
                (european + premium).max(tree.floor.value(kind, k))
            };
            let price = |f, d, vol| reprice(f, [carry.d[0], d], vol);
            let f = carry.f[1];
            let d = carry.d[1];
            assert_abs_diff_eq!(result.price, price(f, d, sigma), epsilon = 1e-12);
            let g = result.gradient;
            let check = |field: &str, actual: f64, h: f64, bump: &dyn Fn(f64) -> f64| {
                let fd = (bump(h) - bump(-h)) / (2.0 * h);
                assert!(
                    abs_diff_eq!(actual, fd, epsilon = 2e-7),
                    "{context} {field} tangent={actual} difference={fd}"
                );
            };
            check("forward", g.forward, 1e-5, &|h| price(f + h, d, sigma));
            check("discount", g.discount, 1e-6, &|h| price(f, d + h, sigma));
            check(
                "earlier discount",
                result.earlier_discounts[0],
                1e-6,
                &|h| reprice(f, [carry.d[0] + h, d], sigma),
            );
            check("volatility", g.volatility, 1e-6, &|h| {
                price(f, d, sigma + h)
            });
        }
    }
    // The two-year discount peak exceeds the step bound. The best policy
    // exercises on that date and has no exposure to the final discount.
    let times = [NEAR, 2., 3.];
    let surface = fixed_delivery(times, [0., -0.04, 0.05], [VARIANCE; 3]);
    let carry = surface.carry();
    let tangent = TreeMarket::new(carry, &surface).tangent_for_expiry(2, 75);
    let sigma = (VARIANCE / times[2]).sqrt();
    let european = 20.;
    for kind in [Call, Put] {
        let result = tangent.price(kind, 100., sigma, european).unwrap();
        assert!(!result.floor_active, "{kind:?} {result:?}");
        assert_eq!(result.earlier_discounts.len(), 2, "{kind:?} {result:?}");
        let value = black_price(kind, 100., 100., times[2], sigma, 1.);
        assert_abs_diff_eq!(
            result.price,
            european + (carry.d[1] - carry.d[2]) * value,
            epsilon = 1e-6
        );
        assert_abs_diff_eq!(result.earlier_discounts[0], 0., epsilon = 1e-12);
        assert_abs_diff_eq!(result.earlier_discounts[1], value, epsilon = 1e-6);
        assert_abs_diff_eq!(result.gradient.discount, -value, epsilon = 1e-12);
    }
}

#[test]
fn futures_premiums_match_rebuilt_trees() {
    let margin = Case {
        style: FuturesStyle,
        discount: 1.0,
        ..FUTURES
    };
    let negative_rates = Case {
        discount: 1.06,
        ..FUTURES
    };
    let two_steps = Case {
        steps: 2,
        ..FUTURES
    };
    for case in [FUTURES, margin, negative_rates, two_steps] {
        case.check_strikes(&[90.0, 100.0, 110.0]);
    }
}

#[test]
fn exercise_floor_replaces_the_premium_gradient() {
    let tangent = FUTURES.build();

    for (kind, k, forward) in [(Call, 90.0, 1.0), (Put, 110.0, -1.0)] {
        for sigma in [0.0, FUTURES.sigma] {
            let result = tangent.price(kind, k, sigma, 0.0).unwrap();
            assert_eq!((result.floor_active, result.price), (true, 10.0));
            let g = result.gradient;
            assert_eq!(g.spot, 0.0);
            assert_eq!(g.payment_pv, 0.0);
            assert_eq!((g.forward, g.discount, g.volatility), (forward, 0.0, 0.0));
        }

        let sigma = FUTURES.sigma;
        let premium = tangent.tree().price(kind, k, sigma).premium().value();
        let tie = tangent.price(kind, k, sigma, 10.0 - premium).unwrap();
        assert_eq!((tie.floor_active, tie.price), (false, 10.0));
        assert_eq!(tie.gradient, FUTURES.check(kind, k));
    }
}

#[test]
fn tiny_maturity_keeps_the_intrinsic_minus_black_gradient() {
    for maturity in [1e-10, 1e-15] {
        Case {
            maturity,
            ..FUTURES
        }
        .check_strikes(&[90.0, 100.0, 110.0]);
    }
}

#[test]
fn clamped_lattice_volatility_leaves_the_black_reference_unclamped() {
    for sigma in [0.0005, 5.5] {
        Case { sigma, ..FUTURES }.check(Put, 100.03);
    }
}

#[test]
fn intrinsic_black_at_the_money_uses_symmetric_delta() {
    // Spot and forward kinks are distinct, with or without a lattice.
    for maturity in [1.0, 1e-15] {
        Case {
            maturity,
            sigma: 1e-9,
            ..SPOT
        }
        .check_strikes(&[100.0, 102.0]);
    }
    for kind in [Call, Put] {
        for sigma in [0.0, 1e-9] {
            let g = Case { sigma, ..FUTURES }.check(kind, 100.0);
            assert_eq!(g.volatility, 0.0);
        }
    }
}

#[test]
fn active_jump_floor_and_probability_clamp_match_bumps() {
    Case {
        sigma: 0.005,
        ..SPOT
    }
    .check(Put, 100.03);
    Case {
        maturity: 0.001,
        sigma: 0.005,
        ..FUTURES
    }
    .check_strikes(&[100.03]);
    Case {
        maturity: 16.0,
        sigma: 4.95,
        steps: 2,
        ..FUTURES
    }
    .check_strikes(&[100.0]);
}

#[test]
fn default_tree_matches_rebuilt_trees() {
    Case {
        steps: 75,
        ..FUTURES
    }
    .check_strikes(&[90.0, 100.0, 110.0]);
}

#[test]
fn exercise_taper_preserves_prices_and_gradients_across_price_units() -> crate::Result<()> {
    // A two-step tree exercises this call immediately. The premium is
    // distinguishable from roundoff only at the higher rate.
    for (discount, sigma) in [(1.0 - 1e-6, 0.011), (1.0 - 1e-13, 0.008)] {
        let price = |strike| -> crate::Result<_> {
            let forward = 1.05 * strike;
            let tangent = Case {
                forward,
                discount,
                steps: 2,
                ..FUTURES
            }
            .build();
            let european = black_price(Call, forward, strike, 1.0, sigma, discount);
            let scalar = tangent.tree().price(Call, strike, sigma).american;
            let result = tangent.price(Call, strike, sigma, european)?;
            assert_eq!(result.price, scalar, "strike={strike} discount={discount}");
            let g = result.gradient;
            let normalized = [
                scalar / strike,
                g.forward,
                g.discount / strike,
                g.volatility / strike,
            ];
            assert!(normalized.iter().all(|x| x.is_finite()), "{result:?}");
            Ok(normalized)
        };
        let base = price(1.0)?;
        for strike in [2_f64.powi(20), 2_f64.powi(-24)] {
            assert_eq!(price(strike)?, base, "strike={strike} discount={discount}");
        }
    }
    Ok(())
}

#[test]
fn flat_carry_call_keeps_the_continuation_gradient_across_price_units() {
    for factor in [1.0, 10.0, 0.01, 1.0 + 1e-15] {
        let spot = 100.0 * factor;
        let rows = [0.25, 0.5, 1.].map(|t| row(t, spot, 1., Some(0.), None));
        let spec = ContractSpec::linear_spot(American);
        let carry = CarryCurve::from_snapshot(spec, Some(spot), &rows).unwrap();
        for (j, r) in rows.iter().enumerate() {
            let tangent = build_tangent(&carry, j, None, 75);
            for strike in [90.0 * factor, 30.0 * factor, 0.0] {
                let european = black_price(Call, spot, strike, r.maturity, SPOT.sigma, 1.0);
                let result = tangent.price(Call, strike, SPOT.sigma, european).unwrap();
                let context = format!("scale={factor} K={strike} expiry={j}");
                assert!(!result.floor_active, "{context} {result:?}");
                assert_eq!(result.gradient, ExerciseGradient::default(), "{context}");
                for i in 0..j {
                    assert_eq!(earlier_slopes(&result, i), [0.; 3], "{context} i={i}");
                }
            }
        }
    }
}

#[test]
fn spot_premiums_match_rebuilt_trees() {
    let strikes = [90.0, 100.0, 102.0, 110.0];
    SPOT.check_strikes(&strikes);
    Case {
        maturity: 0.25,
        steps: 2,
        ..SPOT
    }
    .check_strikes(&strikes);

    // The last grid time rounds past maturity by one ulp.
    Case {
        maturity: 0.2,
        next_maturity: Some(0.2 + 2e-12),
        steps: 75,
        ..SPOT
    }
    .check(Put, 103.0);
}

#[test]
fn coincident_spot_and_forward_kinks_without_a_lattice() {
    for discount in [0.94, 1.0, 1.06] {
        Case {
            spot: Some(100.0),
            discount,
            maturity: 1e-15,
            sigma: 1e-9,
            ..FUTURES
        }
        .check_strikes(&[100.0]);
    }
}

#[test]
fn bounded_step_factors_match_rebuilt_trees() {
    // The final step caps discount at 1.05, floors growth at 0.5 or caps it at 2.0.
    for (kind, forward, discount) in [(Put, 115.0, 1.2), (Call, 35.0, 0.95), (Put, 310.0, 0.95)] {
        Case {
            forward,
            discount,
            earlier_variance: 0.036,
            ..SPOT
        }
        .check(kind, 101.0);
    }
}

fn earlier_slopes(result: &TangentPrice, i: usize) -> [f64; 3] {
    let slope = |column: &[f64]| if column.is_empty() { 0. } else { column[i] };
    [
        slope(&result.earlier_forwards),
        slope(&result.earlier_discounts),
        slope(&result.earlier_payments),
    ]
}

fn check_earlier(
    rows: &[ExpirySnapshot],
    expiry: usize,
    steps: usize,
    clock: Option<(&[f64], &[f64])>,
    kind: OptionKind,
    strike: f64,
    sigma: f64,
) -> TangentPrice {
    let spec = ContractSpec::linear_spot(American);
    let carry =
        |rows: &[ExpirySnapshot]| CarryCurve::from_snapshot(spec, Some(100.), rows).unwrap();
    let base = carry(rows);
    let tangent = build_tangent(&base, expiry, clock, steps);
    let tree = tangent.tree();
    let scalar = tree.price(kind, strike, sigma);
    let black = black_price(
        kind,
        tree.forward,
        strike,
        tree.maturity,
        sigma,
        tree.discount,
    );
    let result = tangent.price(kind, strike, sigma, black + 1.).unwrap();
    let context = format!("{kind:?} K={strike} sigma={sigma} steps={steps} expiry={expiry}");
    assert!(!result.floor_active, "{context} {result:?}");
    assert_abs_diff_eq!(result.price, scalar.american + 1., epsilon = 1e-12);

    // The target Black price and supplied European stay fixed. Rebuild the
    // scalar tree, including its dividends and exercise floor, after every bump.
    let times: Vec<_> = iter::once(0.).chain(base.times.iter().copied()).collect();
    for (i, r) in rows[..=expiry].iter().enumerate() {
        let pv = r.dividend_pv_step.unwrap();
        let reprice = |df: f64, dd: f64, dp: f64| {
            let mut bumped = rows.to_vec();
            bumped[i] = row(
                r.maturity,
                r.forward + df,
                r.discount_factor.unwrap() + dd,
                Some(pv + dp),
                r.dividend_ex_time,
            );
            let carry = carry(&bumped);
            let schedule = DeliverySchedule::Spot(carry.tree_schedule(&times));
            let tree = ExerciseTree::from_carry(&carry, expiry, &schedule, clock, steps);
            tree.price(kind, strike, sigma).american
        };
        let check = |name: &str, actual: f64, h: f64, bump: &dyn Fn(f64) -> f64| {
            let fd = (bump(h) - bump(-h)) / (2. * h);
            assert!(
                (actual - fd).abs() < 2e-7,
                "{context} {name}[{i}] tangent={actual} difference={fd} rows={rows:?}"
            );
        };
        let payment = if i < expiry {
            let [forward, discount, payment] = earlier_slopes(&result, i);
            check("forward", forward, 1e-5, &|h| reprice(h, 0., 0.));
            check("discount", discount, 1e-6, &|h| reprice(0., h, 0.));
            payment
        } else {
            result.gradient.payment_pv
        };
        if pv > 0. {
            check("payment", payment, 1e-5, &|h| reprice(0., 0., h));
        } else {
            assert_eq!(payment, 0., "{context} unpublished payment[{i}]");
        }
    }
    result
}

#[test]
fn prepaid_gradients_follow_the_same_relative_floor_across_price_units() -> crate::Result<()> {
    let normalized = |unit| -> crate::Result<_> {
        let forward = 1.25 * unit;
        let rows = [
            row(0.5, forward, 0.875, Some(0.), None),
            row(1.0, forward, 0.75, Some(0.), None),
        ];
        let spec = ContractSpec::linear_spot(American);
        let carry = CarryCurve::from_snapshot(spec, Some(forward), &rows)?;
        let tangent = build_tangent(&carry, 1, None, 12);
        let strike = 1.2 * unit;
        let sigma = 0.35;
        let black = black_price(Put, forward, strike, 1.0, sigma, 0.75);
        let scalar = tangent.tree().price(Put, strike, sigma).american;
        let result = tangent.price(Put, strike, sigma, black)?;
        assert_eq!(result.price, scalar, "unit={unit}");
        let g = result.gradient;
        let [earlier_forward, earlier_discount, _] = earlier_slopes(&result, 0);
        Ok([
            scalar / unit,
            g.forward,
            g.spot,
            g.volatility / unit,
            g.discount / unit,
            earlier_forward,
            earlier_discount / unit,
        ])
    };
    let base = normalized(1.0)?;
    assert!(base.iter().all(|&x| x.is_finite() && x != 0.), "{base:?}");
    for unit in [2_f64.powi(-50), 2_f64.powi(-40), 2_f64.powi(20)] {
        assert_eq!(normalized(unit)?, base, "unit={unit}");
    }
    Ok(())
}

#[test]
fn earlier_spot_carry_matches_rebuilt_trees() {
    // The current ex-date lies between nodes. Its cash conversion uses both
    // the previous and current discount factors.
    for payments in [[0., 0., 0.], [3., 0., 0.], [1., 2., 5.]] {
        let rows = [
            row(0.25, 101., 0.99, Some(payments[0]), None),
            row(0.5, 98., 0.97, Some(payments[1]), None),
            row(
                1.,
                100.,
                0.94,
                Some(payments[2]),
                (payments[2] > 0.).then_some(0.7),
            ),
        ];
        for kind in [Call, Put] {
            for strike in [90., 100., 110.] {
                check_earlier(&rows, 2, 12, None, kind, strike, 0.23);
            }
        }
    }
}

#[test]
fn earlier_payments_affect_prepaid_carry_on_both_sides_of_the_escrow_limit() {
    for second in [34., 36.] {
        let rows = [
            row(0.25, 101., 0.99, Some(45.), None),
            row(0.5, 98., 0.97, Some(second), None),
            row(1., 100., 0.94, Some(0.), None),
        ];
        let result = check_earlier(&rows, 2, 12, None, Call, 90., 0.23);
        for i in 0..2 {
            assert!(
                earlier_slopes(&result, i)[2].abs() > 1e-4,
                "i={i} {result:?}"
            );
        }
    }
}

#[test]
fn earlier_carry_sets_the_minimum_jump() {
    // The 101 to 98 move spans one step and dominates both halves of the recovery.
    let rows = [
        row(0.25, 101., 0.99, Some(0.), None),
        row(0.5, 98., 0.97, Some(0.), None),
        row(1., 100., 0.94, Some(0.), None),
    ];
    let result = check_earlier(&rows, 2, 4, None, Put, 97., 0.005);
    assert!(earlier_slopes(&result, 0)[0].abs() > 1e-4, "{result:?}");
}

#[test]
fn earlier_payment_reaches_the_rounded_grid_endpoint() {
    for next in [f64::from_bits(0.2_f64.to_bits() + 1), 0.2 + 2e-12] {
        let rows = [
            row(0.05, 101., 0.99, Some(1.), None),
            row(0.1, 98., 0.97, Some(2.), None),
            row(0.2, 100., 0.94, Some(0.), None),
            row(next, 102., 0.93, Some(0.), None),
        ];
        check_earlier(&rows, 2, 75, None, Put, 103., 0.23);
    }
}

#[test]
fn earlier_spot_floor_keeps_only_the_winning_expiry() {
    // The two-step lattice skips the low forward at the first expiry.
    let rows = [
        row(0.25, 90., 0.99, Some(1.), None),
        row(0.5, 101., 0.97, Some(2.), None),
        row(1., 104., 0.94, Some(0.), None),
    ];
    let embedded = check_earlier(&rows, 2, 2, None, Put, 110., 0.005);
    let spec = ContractSpec::linear_spot(American);
    let carry = CarryCurve::from_snapshot(spec, Some(100.), &rows).unwrap();
    let active = build_tangent(&carry, 2, None, 2)
        .price(Put, 110., 0.005, 0.)
        .unwrap();
    assert!(active.floor_active, "{active:?}");
    for result in [embedded, active] {
        assert_eq!(earlier_slopes(&result, 0), [-0.99, 20., 0.]);
        assert_eq!(earlier_slopes(&result, 1), [0.; 3]);
    }
}

#[test]
fn earlier_carry_drops_out_when_the_black_reference_wins() {
    let rows = [
        row(0.25, 110., 0.99, Some(1.), None),
        row(0.5, 118., 0.97, Some(0.), None),
        row(1., 130., 0.94, Some(0.), None),
    ];
    let result = check_earlier(&rows, 2, 12, None, Call, 90., 0.23);
    assert_eq!(result.gradient, ExerciseGradient::default());
    for i in 0..2 {
        assert_eq!(earlier_slopes(&result, i), [0.; 3]);
    }
}

#[test]
fn earlier_carry_respects_step_bounds() {
    // Both earlier maturities are grid dates. Only the last interval is bounded.
    for (kind, f, d) in [
        (Put, 105., 1.2),
        (Put, 100., 1e-7),
        (Call, 35., 0.95),
        (Put, 310., 0.95),
    ] {
        let rows = [
            row(1. / 3., 101., 0.99, Some(0.), None),
            row(2. / 3., 98., 0.97, Some(0.), None),
            row(1., f, d, Some(0.), None),
        ];
        let result = check_earlier(&rows, 2, 3, None, kind, 100., 0.23);
        assert!(earlier_slopes(&result, 1)[0].abs() > 1e-4, "{result:?}");
    }
}

#[test]
fn spot_exercise_floors_replace_the_premium_gradient() {
    let earlier = Case {
        spot: Some(98.0),
        forward: 94.0,
        sigma: 0.003,
        ..SPOT
    };
    let dividend = Case {
        payment_pv: 5.0,
        ..SPOT
    };
    for (case, kind, k, floor, spot, slopes) in [
        (SPOT, Call, 90.0, 10.0, 1.0, [0.; 3]),
        (dividend, Call, 90.0, 10.0, 1.0, [0.; 3]),
        (SPOT, Put, 110.0, 10.0, -1.0, [0.; 3]),
        (earlier, Call, 90.0, 0.98 * 10.0, 0.0, [0.98, 10., 0.]),
    ] {
        let tangent = case.build();
        let sigma = case.sigma;
        let active = tangent.price(kind, k, sigma, 0.0).unwrap();
        assert_eq!((active.floor_active, active.price), (true, floor));
        assert_eq!(earlier_slopes(&active, 0), slopes);
        let g = active.gradient;
        assert_eq!(g.spot, spot);
        assert_eq!(g.payment_pv, 0.0);
        assert_eq!((g.forward, g.discount, g.volatility), (0.0, 0.0, 0.0));
        let premium = tangent.tree().price(kind, k, sigma).premium().value();
        let tie = tangent.price(kind, k, sigma, floor - premium).unwrap();
        assert_eq!((tie.floor_active, tie.price), (false, floor));
        assert_eq!(tie.gradient, case.check(kind, k));
    }
    // The floor binds inside the premium even when the supplied European
    // leaves the total above the floor. Only the Black control is subtracted.
    let result = earlier.build().price(Call, 90., earlier.sigma, 5.).unwrap();
    assert!(!result.floor_active, "{result:?}");
    assert_eq!(earlier_slopes(&result, 0), [0.98, 10., 0.]);
    let g = result.gradient;
    assert_eq!(g.spot, 0.0);
    assert_abs_diff_eq!(g.forward, -0.94, epsilon = 1e-12);
    assert_abs_diff_eq!(g.discount, -4.0, epsilon = 1e-12);
    assert_abs_diff_eq!(g.volatility, 0.0, epsilon = 1e-12);
}

#[test]
fn tangent_uses_the_same_fitted_variance_clock_as_pricing() -> crate::Result<()> {
    let spec = ContractSpec::linear_spot(American);
    let spot = Some(100.0);
    let mut expiries = Vec::new();
    for (t, sigma) in [(0.25, 0.25), (0.5, 0.22), (1.5, 0.2)] {
        let d = (-0.04_f64 * t).exp();
        let carry =
            CarryCurve::from_snapshot(spec, spot, &[row(t, 100.0 / d, d, Some(0.0), None)])?;
        let times = [0.0, t];
        let schedule = carry.tree_schedule(&times);
        let tree =
            ExerciseTree::from_carry(&carry, 0, &DeliverySchedule::Spot(schedule), None, 120);
        let quotes = (80..=120)
            .step_by(5)
            .flat_map(|k| quoted_pair(&tree, f64::from(k), sigma, 0.01, 0.4, 0.5))
            .collect();
        expiries.push(ExpiryQuotes::new(t, quotes));
    }
    let mut chain = OptionChain::new(spec, 0.01, expiries);
    chain.spot_ref = spot;
    let surface = unfold(&chain)?.surface;
    assert!(surface.carry().dividends().unwrap().is_empty());
    let market = TreeMarket::new(surface.carry(), &surface);
    for j in 0..3 {
        let tree = market.for_expiry(j, 12);
        let tangent = market.tangent_for_expiry(j, 12);
        for (kind, k) in [(Call, 95.0), (Put, 110.0)] {
            let sigma = surface.expiry(j).unwrap().iv(k)?.unwrap();
            let black = black_price(kind, tree.forward, k, tree.maturity, sigma, tree.discount);
            let result = tangent.price(kind, k, sigma, black).unwrap();
            let ordinary = tree.price(kind, k, sigma);
            assert_abs_diff_eq!(result.price, ordinary.american, epsilon = 1e-12);
        }
    }
    let calendar = build_tangent(surface.carry(), 2, None, 12);
    let iv = surface.expiry(2).unwrap().iv(110.0)?.unwrap();
    let fitted = market.for_expiry(2, 12).price(Put, 110.0, iv);
    assert!((calendar.tree().price(Put, 110.0, iv).american - fitted.american).abs() > 1e-8);
    Ok(())
}

#[test]
fn scaling_the_entire_variance_clock_preserves_exercise_prices() {
    let times = [0., 0.25, 0.5, 1.];
    let vars = [0., 0.009, 0.019, 0.04];
    // At 12 steps the ninth node is just before 0.762. The later payment
    // must follow the last exercise date. Rejected escrow leaves a nontrivial
    // terminal correction, and at low volatility the drift sets the jump.
    for (payment, date, kind, strike, sigma, steps) in [
        (5., Some(0.762), Call, 95., 0.2, 12),
        (5., Some(0.99), Call, 95., 0.2, 12),
        (81., None, Put, 110., 0.23, 12),
        (0., None, Put, 97., 0.005, 4),
    ] {
        let rows = [
            row(0.25, 101., 0.99, Some(0.), None),
            row(0.5, 98., 0.97, Some(0.), None),
            row(1., 100., 0.94, Some(payment), date),
        ];
        let carry =
            CarryCurve::from_snapshot(ContractSpec::linear_spot(American), Some(100.), &rows)
                .unwrap();
        let schedule = DeliverySchedule::Spot(carry.tree_schedule(&times));
        let reprice = |w: &[f64]| {
            ExerciseTree::from_carry(&carry, 2, &schedule, Some((&times, w)), steps)
                .price(kind, strike, sigma)
                .american
        };
        assert_abs_diff_eq!(
            reprice(&vars),
            reprice(&vars.map(|w| 2. * w)),
            epsilon = 1e-12
        );
    }
}

#[test]
fn dividend_sensitivities_follow_the_effective_drop() {
    // Move the same payment between nodes, within snapping tolerance of a
    // node, and into the final interval priced analytically.
    for earlier_variance in [0.016, 0.02 + 1e-14, 0.036] {
        let case = Case {
            earlier_variance,
            earlier_pv: 1.0,
            payment_pv: 5.0,
            forward: 99.0,
            ..SPOT
        };
        for kind in [Call, Put] {
            assert!(case.check(kind, 101.0).payment_pv.abs() > 1e-4);
        }
    }
    // The rounded endpoint lands on the next knot or just inside its span.
    for next in [f64::from_bits(0.2_f64.to_bits() + 1), 0.5] {
        Case {
            maturity: 0.2,
            next_maturity: Some(next),
            steps: 75,
            payment_pv: 5.0,
            ..SPOT
        }
        .check(Put, 103.0);
    }
}

#[test]
fn only_the_current_expiry_payment_is_a_local_variable() {
    let first = Case {
        maturity: 0.25,
        payment_pv: 4.0,
        forward: 99.0,
        ..SPOT
    };
    let later = Case {
        earlier_pv: 4.0,
        ..SPOT
    };
    assert!(first.check(Call, 95.0).payment_pv.abs() > 1e-4);
    assert_eq!(later.check(Call, 95.0).payment_pv, 0.0);
}

#[test]
fn merged_drop_keeps_each_payment_sensitivity() {
    let rows = [
        row(0.25, 100.0, 0.98, Some(0.0), None),
        row(0.5, 99.0, 0.96, Some(1.0), None),
        row(1.0, 94.0, 0.94, Some(5.0), None),
    ];
    // Both payments arrive after the last exercise node at t = 0.2.
    let times = [0.0, 0.25, 0.5, 1.0];
    let variances = [0.0, 0.025, 0.03, 0.04];
    let clock = Some((&times[..], &variances[..]));
    let result = check_earlier(&rows, 2, 2, clock, Call, 90., 0.08);
    assert!(earlier_slopes(&result, 1)[2].abs() > 1e-4, "{result:?}");
    assert!(result.gradient.payment_pv.abs() > 1e-4, "{result:?}");
}

#[test]
fn payment_affects_the_prepaid_path_even_when_escrow_is_rejected() {
    // The prepaid forward still includes the payment above the 80% escrow limit.
    for payment_pv in [5.0, 75.0, 81.0] {
        let case = Case { payment_pv, ..SPOT };
        assert!(case.check(Put, 110.0).payment_pv.abs() > 1e-4);
    }
}

#[test]
fn midpoint_rounded_to_previous_expiry_still_belongs_to_current_payment() {
    let case = Case {
        maturity: f64::from_bits(0.25_f64.to_bits() + 1),
        earlier_variance: 0.039,
        payment_pv: 5.0,
        ..SPOT
    };
    assert!(case.check(Put, 110.0).payment_pv.abs() > 1e-4);
}

#[test]
fn fitted_dividend_surface_matches_scalar_pricing() -> crate::Result<()> {
    let chain = load_fixture("syn_american_discrete_div");
    let surface = unfold(&chain)?.surface;
    let maturity = surface.expiry(1).unwrap().maturity();
    let dividends = surface.carry().dividends().unwrap();
    assert!(dividends.iter().any(|event| event.latest == maturity));
    let market = TreeMarket::new(surface.carry(), &surface);
    for j in [1, 4] {
        let tree = market.for_expiry(j, 12);
        let tangent = market.tangent_for_expiry(j, 12);
        for kind in [Call, Put] {
            let k = if kind == Call { 95.0 } else { 110.0 };
            let sigma = surface.expiry(j).unwrap().iv(k)?.unwrap();
            let black = black_price(kind, tree.forward, k, tree.maturity, sigma, tree.discount);
            let result = tangent.price(kind, k, sigma, black).unwrap();
            let ordinary = tree.price(kind, k, sigma);
            assert_abs_diff_eq!(result.price, ordinary.american, epsilon = 1e-12);
        }
    }
    Ok(())
}

#[test]
fn off_midpoint_dividend_sensitivities_match_rebuilt_trees() {
    // Window 0 (0, 0.25): early, late, and final-step-clamped ex-dates.
    for (ex_time, steps) in [(0.05, 12), (0.22, 12), (0.22, 75), (0.248, 75)] {
        let case = Case {
            maturity: 0.25,
            forward: 99.0,
            discount: 0.99,
            payment_pv: 3.0,
            dividend_ex_time: Some(ex_time),
            steps,
            ..SPOT
        };
        for (kind, strike) in [(Call, 95.0), (Put, 105.0)] {
            assert!(case.check(kind, strike).payment_pv.abs() > 1e-4);
        }
    }
    // Window 1 (0.25, 0.50): early, late (both interior and clamped), and final-step-clamped.
    for (ex_time, steps) in [(0.28, 12), (0.47, 12), (0.47, 75), (0.495, 75)] {
        let case = Case {
            maturity: 0.50,
            forward: 99.0,
            discount: 0.96,
            earlier_variance: 0.018,
            earlier_pv: 0.5,
            payment_pv: 3.0,
            dividend_ex_time: Some(ex_time),
            steps,
            ..SPOT
        };
        for kind in [Call, Put] {
            assert!(case.check(kind, 101.0).payment_pv.abs() > 1e-4);
        }
    }
}

#[test]
fn tiny_futures_clocks_use_calendar_time_for_every_exercise_date() {
    // The 0.9 expiry falls inside the last calendar step. An almost exhausted
    // variance clock and a barely started one must both give that same date.
    let times = [0., 0.9, 1.];
    for rate in [-0.04_f64, 0.05] {
        let carry = delivery_carry(
            100.,
            [times[1], times[2]],
            [(-rate * times[1]).exp(), (-0.14_f64).exp()],
        );
        let build = |vars: &[f64]| build_tangent(&carry, 1, Some((&times, vars)), 4);
        let calendar = build(&times);
        let usable = build(&[0., 2e-13, 2e-12]);
        for kind in [Call, Put] {
            let price = |t: &Tangent| t.tree().price(kind, 100., 0.20).american;
            let expected = price(&calendar);
            for near in [1e-13, 9.9e-13] {
                let tiny = build(&[0., near, 1e-12]);
                let actual = price(&tiny);
                assert!(
                    abs_diff_eq!(actual, expected, epsilon = 1e-12),
                    "{kind:?} rate={rate} near={near} calendar={expected} actual={actual}"
                );
            }
            assert!(
                price(&usable) + 0.01 < expected,
                "{kind:?} rate={rate} calendar={expected} usable={}",
                price(&usable)
            );
        }
    }
}

#[test]
fn terminal_knot_slopes_follow_black_variance_cutoff() {
    let knot = TerminalKnot {
        time: 0.9,
        discount: 0.98,
        var_fraction: 0.6,
    };
    // Just in the money, a spurious Black tangent has substantial time value sensitivity.
    let spot = 100.;
    for (kind, sign) in [(Call, 1.), (Put, -1.)] {
        let strike = spot - sign * 2.5e-7;
        let value = |s| knot.value(kind, strike, spot, s);
        let (delta, vega) = knot.slopes(sign, strike, spot, 5e-9);
        assert_eq!(
            value(5e-9),
            knot.discount * kind.intrinsic(spot, strike),
            "{kind:?}"
        );
        assert_abs_diff_eq!(delta, sign * knot.discount, epsilon = 1e-14);
        assert_eq!(vega, 0., "{kind:?}");
        let s = 2e-8;
        let h = 1e-10;
        let (_, vega) = knot.slopes(sign, strike, spot, s);
        let fd = (value(s + h) - value(s - h)) / (2. * h);
        assert!(
            fd > 0. && abs_diff_eq!(vega, fd, epsilon = 1e-4),
            "{kind:?} vega={vega} difference={fd}"
        );
    }
}

#[test]
fn rejects_tree_sizes_with_unrepresentable_triangular_storage() {
    let rows = 1usize << (usize::BITS / 2);
    for steps in [rows / 2, rows, usize::MAX] {
        assert!(validate_trace(steps).is_err());
    }
}

#[test]
fn overflowing_tangent_lattice_returns_solver_failure() {
    let maturity = 5.0_f64;
    let discount = (-0.05 * maturity).exp();
    let carry = delivery_carry(100.0, [maturity], [discount]);
    let ok = build_tangent(&carry, 0, None, 200);
    let black = black_price(Put, 100.0, 100.0, maturity, 5.0, discount);
    let good = ok
        .price(Put, 100.0, 5.0, black)
        .expect("moderate steps stay finite");
    assert!(good.price.is_finite() && good.gradient.volatility.is_finite());

    let overflowing = build_tangent(&carry, 0, None, 4_096);
    let err = overflowing
        .price(Put, 100.0, 5.0, black)
        .expect_err("overflowing tangent spots must fail cleanly");
    assert_eq!(err.kind(), crate::ErrorKind::SolverFailure, "{err}");
}
