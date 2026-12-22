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

use serde_json::json;

use super::*;
use crate::CarryCurve;
use crate::OptionKind::*;
use crate::PremiumStyle;
use crate::PremiumStyle::FuturesStyle;
use crate::american::tangent::*;

fn build(style: PremiumStyle, steps: usize, t: f64, f: f64, d: f64) -> Tangent {
    let spec = ContractSpec::linear_futures(American, style);
    // Restore all dependent carry columns after each bump. Spline fields are unused.
    let row = serde_json::from_value(json!({
        "maturity": t, "forward": f, "prepaid_forward": f*d, "discount_factor": d,
        "quote_selection": "all", "carry_source": {"kind": "joint_fit", "parity_pairs": 1},
        "width": 0.2, "breakpoints": [], "controls": [],
        "left_tail_alpha": 2., "right_tail_lambda": 1., "left_tail_put": 0.
    }))
    .unwrap();
    let carry = CarryCurve::from_snapshot(spec, None, &[row]).unwrap();
    Tangent::for_futures(&carry, 0, steps)
}

type Market = (PremiumStyle, f64, usize);
const BASE: Market = (Upfront, 0.94, 12);

fn check(market: Market, t: f64, sigma: f64, kind: OptionKind, k: f64) -> ExerciseGradient {
    let (style, d, steps) = market;
    let f = 100.;
    let rebuild = |f, d| build(style, steps, t, f, d);
    let tangent = rebuild(f, d);
    let reference = tangent.tree().price(kind, k, sigma);
    let black = black_price(kind, f, k, t, sigma, d);
    let price = |e| tangent.price(kind, k, sigma, e);
    assert_abs_diff_eq!(price(black).price, reference.american, epsilon = 1e-12);

    // Hold the supplied European fixed above the exercise floor.
    let result = price(black + 1.);
    assert!(!result.floor_active);
    assert_abs_diff_eq!(result.price, reference.american + 1., epsilon = 1e-12);

    let premium = |f, d, v| rebuild(f, d).tree().price(kind, k, v).premium().value();
    let verify = |actual: f64, h: f64, bump: &dyn Fn(f64) -> f64| {
        let fd = (bump(h) - bump(-h)) / (2. * h);
        assert!((actual - fd).abs() < 2e-7, "{actual} vs {fd}");
    };
    let g = result.gradient;
    verify(g.forward, 1e-5, &|h| premium(f + h, d, sigma));
    // Futures-style margin fixes the discount at one.
    if style == Upfront {
        verify(g.discount, 1e-6, &|h| premium(f, d + h, sigma));
    }
    let dv = sigma.clamp(1e-5, 0.01) * 1e-4;
    verify(g.volatility, dv, &|h| premium(f, d, sigma + h));
    g
}

fn check_strikes(market: Market, t: f64) {
    for kind in [Call, Put] {
        for k in [90., 100., 110.] {
            check(market, t, 0.23, kind, k);
        }
    }
}

#[test]
fn futures_premiums_match_rebuilt_trees() {
    let margin = (FuturesStyle, 1., 12);
    let negative = (Upfront, 1.06, 12);
    for market in [BASE, margin, negative, (Upfront, 0.94, 2)] {
        check_strikes(market, 1.);
    }
}

#[test]
fn exercise_floor_replaces_the_premium_gradient() {
    let tangent = build(Upfront, 12, 1., 100., 0.94);
    for (kind, k, forward) in [(Call, 90., 1.), (Put, 110., -1.)] {
        for sigma in [0., 0.23] {
            let result = tangent.price(kind, k, sigma, 0.);
            assert_eq!((result.floor_active, result.price), (true, 10.));
            let g = result.gradient;
            assert_eq!((g.forward, g.discount, g.volatility), (forward, 0., 0.));
        }

        let premium = tangent.tree().price(kind, k, 0.23).premium().value();
        let tie = tangent.price(kind, k, 0.23, 10. - premium);
        assert_eq!((tie.floor_active, tie.price), (false, 10.));
        assert_eq!(tie.gradient, check(BASE, 1., 0.23, kind, k));
    }
}

#[test]
fn tiny_maturity_keeps_the_intrinsic_minus_black_gradient() {
    check_strikes(BASE, 1e-10);
    check_strikes(BASE, 1e-15);
}

#[test]
fn clamped_lattice_volatility_leaves_the_black_reference_unclamped() {
    for sigma in [0.0005, 5.5] {
        check(BASE, 1., sigma, Put, 100.03);
    }
}

#[test]
fn intrinsic_black_at_the_money_uses_symmetric_delta() {
    for kind in [Call, Put] {
        for sigma in [0., 1e-9] {
            assert_eq!(check(BASE, 1., sigma, kind, 100.).volatility, 0.);
        }
    }
}

#[test]
fn active_jump_floor_and_probability_clamp_match_bumps() {
    for kind in [Call, Put] {
        check(BASE, 0.001, 0.005, kind, 100.03);
        check((Upfront, 0.94, 2), 16., 4.95, kind, 100.);
    }
}

#[test]
fn default_tree_matches_rebuilt_trees() {
    check_strikes((Upfront, 0.94, 75), 1.);
}
