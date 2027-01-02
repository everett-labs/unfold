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

//! Unit tests for the locally refined binomial Black–Scholes rollback.

use approx::assert_abs_diff_eq;

use crate::OptionKind::Call;
use crate::OptionKind::Put;
use crate::american::CashDividend;
use crate::american::ExerciseTree;
use crate::american::Tangent;
use crate::american::TreePrices;
use crate::american::TreeSchedule;
use crate::american::lattice::FINE;
use crate::american::lattice::Taper;
use crate::american::lattice::exercise;
use crate::american::lattice::refine;
use crate::american::tree::DriftModel;
use crate::american::tree::TreeInputs;
use crate::black::black_price;

#[test]
fn triangular_smoothing_survives_gap_product_underflow() {
    for scale in [1.0, 1e-200] {
        for sign in [-1.0, 1.0] {
            let mut values = [0.0; 3];
            exercise(&mut values, &[-sign * scale, 0.0, sign * scale]);
            assert_eq!(values[1], scale / 12.0);
        }
        let mut values = [0.0; 3];
        exercise(&mut values, &[0.0, 0.0, scale]);
        assert_eq!(values[1], 0.0);
    }
}

#[test]
fn nonfinite_gaps_and_interpolation_cannot_select_a_finite_bound() {
    let mut values = [1.0; 3];
    exercise(&mut values, &[-1.0, f64::NAN, 1.0]);
    assert!(values[1].is_nan());

    let mut values = [0.0; 3];
    exercise(&mut values, &[f64::NEG_INFINITY, 0.0, 1.0]);
    assert_eq!(values[1], 0.0);

    let mut layer = [1.0; FINE + 1];
    layer[0] = f64::INFINITY;
    refine(&mut layer, 1.03);
    assert!(layer[1].is_nan());
}

#[test]
fn nonfinite_roots_invalidate_premium_and_correction() {
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        for (american, european) in [(bad, bad), (bad, 1.0), (1.0, bad)] {
            let prices = TreePrices { american, european };
            assert!(prices.premium().is_nan());
            assert!(prices.corrected(1.0, 0.5, 100.0).is_nan());
        }
    }
}

fn futures_inputs(forward: f64, maturity: f64, rate: f64, steps: usize) -> TreeInputs<'static> {
    TreeInputs {
        underlying: forward,
        forward,
        maturity,
        rate,
        yield_rate: rate,
        dividends: vec![],
        drift: DriftModel::Futures {
            discount_schedule: None,
        },
        variance_clock: None,
        min_steps: steps,
    }
}

#[test]
fn nonfinite_strikes_invalidate_prices_without_a_lattice() {
    let tree = futures_inputs(100.0, 1e-12, 0.05, 2).prepare();
    assert!(tree.lattice.is_none());
    for strike in [f64::NAN, f64::INFINITY] {
        for kind in [Call, Put] {
            assert!(tree.price(kind, strike, 0.2).american().is_nan());
            assert!(tree.exercise_premium(kind, strike, 0.2).is_nan());
        }
    }
}

#[test]
fn signed_zero_strikes_have_identical_prices_and_gradients() {
    let tree = futures_inputs(100.0, 1.0, 0.05, 75).prepare();
    let discount = tree.discount();
    let tangent = Tangent::futures(tree, None, discount);
    for kind in [Call, Put] {
        let black = black_price(kind, 100.0, 0.0, 1.0, 0.2, discount);
        let price = |strike| tangent.tree().price(kind, strike, 0.2).american();
        let result = |strike| tangent.price(kind, strike, 0.2, black).unwrap();
        assert_eq!(price(-0.0), price(0.0));
        assert_eq!(result(-0.0), result(0.0));
    }
}

#[test]
fn overflowing_terminal_spots_invalidate_uniform_and_refined_prices() {
    let inputs = || futures_inputs(100.0, 6.0, 0.05, 4096);
    for tree in [inputs().prepare(), inputs().prepare_refined()] {
        for kind in [Call, Put] {
            assert!(tree.price(kind, 90.0, 5.0).american().is_nan());
            assert!(tree.exercise_premium(kind, 90.0, 5.0).is_nan());
        }
    }
}

#[test]
fn scalar_and_tangent_share_both_taper_branches() {
    // The two-step tree exercises immediately. Only the higher rate gives
    // a premium above the roundoff threshold.
    for (rate, sigma, weighted) in [(1e-6, 0.011, true), (1e-13, 0.008, false)] {
        let tree = futures_inputs(1.05, 1.0, rate, 2).prepare();
        let intrinsic = Call.intrinsic(tree.forward(), 1.0);
        let root = tree.lattice.as_ref().unwrap().rollback(Call, 1.0, sigma);
        let taper = Taper::new(1.0, root.american(), root.european, intrinsic);
        assert!(matches!(
            (taper, weighted),
            (Taper::Weighted { .. }, true) | (Taper::Full, false)
        ));
        let black = black_price(
            Call,
            tree.forward(),
            1.0,
            tree.maturity(),
            sigma,
            tree.discount(),
        );
        let scalar = tree.price(Call, 1.0, sigma).american();
        assert!((intrinsic.max(black)..=tree.forward()).contains(&scalar));
        let discount = tree.discount();
        let tangent = Tangent::futures(tree, None, discount);
        let result = tangent.price(Call, 1.0, sigma, black).unwrap();
        assert_eq!(result.price, scalar);
        assert!(result.gradient.volatility.is_finite());
    }
    assert!(matches!(Taper::new(1.0, 1e-14, 0.0, 1e-14), Taper::Full));
}

#[test]
fn immediate_exercise_tapers_the_correction_relative_to_contract_value() {
    // At immediate exercise the correction vanishes unless the premium
    // is indistinguishable from roundoff. The Black price ties intrinsic.
    for unit in [1.0, 2_f64.powi(20)] {
        let gap = 64.0 * f64::EPSILON * unit;
        for (strike, intrinsic, correction) in [(1., 0.5, 0.), (2., 0.5, gap), (1., 2., gap)] {
            let intrinsic = intrinsic * unit;
            let prices = TreePrices {
                american: intrinsic,
                european: intrinsic - gap,
            };
            assert_eq!(
                prices.corrected(intrinsic, intrinsic, strike * unit),
                intrinsic + correction,
                "unit={unit} strike={strike} intrinsic={intrinsic}"
            );
        }
    }
}

#[test]
fn join_reproduces_affine_payoffs_at_every_fine_node() {
    let r = 1.03_f64;
    for slope in [-1.0, 0.0, 1.0] {
        let mut layer = [f64::NAN; FINE + 1];
        let value = |j: f64| 5.0 + slope * r.powf(j);
        for (i, v) in layer[..FINE / 2 + 3].iter_mut().enumerate() {
            *v = value(2.0 * i as f64 - 2.0);
        }
        refine(&mut layer, r);
        for (j, v) in layer.into_iter().enumerate() {
            assert_abs_diff_eq!(v, value(j as f64), epsilon = 1e-13);
        }
    }
}

#[test]
fn refined_root_keeps_both_american_children_and_the_european_control() {
    let inputs = |rate, steps| futures_inputs(100.0, 1.0, rate, steps);
    let margin = inputs(0.0, 75).prepare_refined();
    for k in [70.0, 95.0, 100.0, 105.0, 130.0] {
        for kind in [Call, Put] {
            assert_abs_diff_eq!(margin.price(kind, k, 0.2).premium(), 0.0, epsilon = 1e-10);
        }
    }
    let reference = inputs(0.05, 1000).prepare();
    // Exercise both sides of the FINE threshold (unrefined fallback at FINE - 1,
    // refined join at FINE, and default 75 steps).
    for (steps, tol) in [(FINE - 1, 0.04), (FINE, 0.02), (75, 0.01)] {
        let tree = inputs(0.05, steps).prepare_refined();
        for (kind, k) in [(Call, 90.0), (Put, 110.0)] {
            let price = tree.price(kind, k, 0.2);
            assert!(price.premium() > 0.0);
            assert_abs_diff_eq!(
                price.american(),
                reference.price(kind, k, 0.2).american(),
                epsilon = tol
            );
        }
    }
}

#[test]
fn refinement_threshold_uses_effective_steps() {
    // Only the refined grid includes the off-grid discount peak as an exercise date.
    let strike = 180.0;
    let prices = |maturity, min_steps| {
        let times = [0.0, 0.49, maturity];
        let schedule = TreeSchedule::zero_yield_for_test(&times, vec![0.0, 0.04, 0.0], 100.0);
        let inputs = || TreeInputs {
            drift: DriftModel::Spot(&schedule),
            ..futures_inputs(100.0, maturity, 0.0, min_steps)
        };
        let price = |tree: ExerciseTree| tree.price(Put, strike, 0.01).american();
        let peak = schedule.discount(times[1]) * strike - 100.0;
        (
            price(inputs().prepare()),
            price(inputs().prepare_refined()),
            peak,
        )
    };

    let (uniform, fallback, peak) = prices(1.0, FINE - 1);
    assert!(uniform < peak);
    assert_eq!(fallback, uniform);

    // Long spot maturities raise the effective budget even below the requested threshold.
    for (maturity, steps) in [(1.0, FINE), (2.0, FINE - 1)] {
        let (uniform, refined, peak) = prices(maturity, steps);
        assert!(uniform < peak);
        assert_abs_diff_eq!(refined, peak, epsilon = 1e-8);
    }
}

#[test]
fn cash_at_a_front_substep_or_join_is_paid_exactly_once() {
    let rate = 0.05_f64;
    let t_join = FINE as f64 / 300.0;
    let make = |time: f64| {
        let discount = (-rate * time).exp();
        let escrow = 100.0 - 10.0 * discount;
        (
            discount,
            escrow,
            TreeInputs {
                underlying: 100.0,
                forward: escrow * rate.exp(),
                maturity: 1.0,
                rate,
                yield_rate: 0.0,
                dividends: vec![CashDividend { time, amount: 10.0 }],
                drift: DriftModel::ContinuousSpot,
                variance_clock: None,
                min_steps: 75,
            }
            .prepare_refined(),
        )
    };
    for time in [1.0 / 300.0, t_join, t_join + 1e-6] {
        let (discount, escrow, tree) = make(time);
        assert_abs_diff_eq!(
            tree.price(Call, 60.0, 0.01).american(),
            100.0 - 60.0 * discount,
            epsilon = 1e-5
        );
        assert_abs_diff_eq!(
            tree.price(Put, 140.0, 0.01).american(),
            140.0 * discount - escrow,
            epsilon = 1e-5
        );
    }
    // Moving an ex-date from t_join onto the join interval's off-grid event
    // list must not notch inserted midpoints downward across the exercise boundary.
    let (_, _, at_join) = make(t_join);
    let (_, _, past_join) = make(t_join + 1e-6);
    for sigma in [0.15, 0.25, 0.35] {
        for k in [95.0, 105.0, 115.0, 125.0, 135.0] {
            for kind in [Call, Put] {
                let p_at = at_join.price(kind, k, sigma).american();
                let p_past = past_join.price(kind, k, sigma).american();
                assert_abs_diff_eq!(p_past, p_at, epsilon = 1e-3);
            }
        }
    }
}

#[test]
fn off_grid_carry_schedule_knot_preserves_exercise_value() {
    // A rate reversal makes exercise at the discount peak optimal for a deep ITM put.
    let times = [0.0, 0.5, 1.0];
    let log_discounts = vec![0.0, 0.10, -0.10];
    let schedule = TreeSchedule::zero_yield_for_test(&times, log_discounts, 100.0);
    let discount_end = schedule.discount(1.0);
    let strike = 180.0;
    let expected = schedule.discount(0.5) * strike - 100.0;
    // Move the peak from just before a coarse node to just after it.
    // Without a variance clock it lies halfway between nodes 37 and 38.
    for index in [None, Some(35.5), Some(36.), Some(36.5)] {
        let variances = index.map(|i| [0., 0.04 * i / 75., 0.04]);
        let inputs = || TreeInputs {
            underlying: 100.0,
            forward: 100.0 / discount_end,
            maturity: 1.0,
            rate: -discount_end.ln(),
            yield_rate: 0.0,
            dividends: vec![],
            drift: DriftModel::Spot(&schedule),
            variance_clock: variances.as_ref().map(|vars| (&times[..], &vars[..])),
            min_steps: 75,
        };
        let refined = inputs()
            .prepare_refined()
            .price(Put, strike, 0.01)
            .american();
        let coarse = inputs().prepare().price(Put, strike, 0.01).american();
        assert_abs_diff_eq!(refined, expected, epsilon = 1e-8);
        if index == Some(36.) {
            assert_abs_diff_eq!(coarse, expected, epsilon = 1e-8);
        } else {
            assert!(
                expected - coarse > 0.20,
                "peak at {index:?}, coarse={coarse:.6}, expected={expected:.6}"
            );
        }
    }
}

#[test]
fn negative_rates_reverse_early_exercise_and_stay_smooth() {
    let rate = -0.04_f64;
    let maturity = 1.0_f64;
    let forward = 100.0 * (rate * maturity).exp();
    let make = |steps: usize, refine: bool| {
        let inputs = TreeInputs {
            underlying: 100.0,
            forward,
            maturity,
            rate,
            yield_rate: 0.0,
            dividends: vec![],
            drift: DriftModel::ContinuousSpot,
            variance_clock: None,
            min_steps: steps,
        };
        if refine {
            inputs.prepare_refined()
        } else {
            inputs.prepare()
        }
    };
    let refined_odd = make(75, true);
    let refined_even = make(76, true);
    let coarse_odd = make(75, false);
    let coarse_even = make(76, false);
    let reference = make(1000, false);

    // With r < 0 and q = 0 (discount > 1), puts never exercise early while calls do.
    for k in [70.0, 90.0, 100.0, 110.0, 130.0] {
        assert_abs_diff_eq!(
            refined_odd.price(Put, k, 0.25).premium(),
            0.0,
            epsilon = 1e-10
        );
    }

    let n = 25usize;
    let (k_lo, k_hi) = (70.0, 115.0);
    let dk = (k_hi - k_lo) / n as f64;
    let eep = |tree: &ExerciseTree| -> Vec<f64> {
        (0..=n)
            .map(|i| tree.price(Call, k_lo + i as f64 * dk, 0.25).premium())
            .collect()
    };
    let ref_eep = eep(&reference);
    let odd = eep(&refined_odd);
    let even = eep(&refined_even);
    let coarse_o = eep(&coarse_odd);
    let coarse_e = eep(&coarse_even);

    let max_diff = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    };
    let slope_err = |s: &[f64]| {
        (1..n)
            .map(|i| ((s[i + 1] - s[i - 1]) - (ref_eep[i + 1] - ref_eep[i - 1])).abs() / (2.0 * dk))
            .fold(0.0_f64, f64::max)
    };
    assert!(ref_eep.iter().copied().fold(0.0, f64::max) > 0.5);
    assert!(max_diff(&odd, &ref_eep) <= 0.025);
    assert!(slope_err(&odd) <= 0.004 && slope_err(&odd) < slope_err(&coarse_o));
    assert!(
        max_diff(&odd, &even) <= 0.004 && max_diff(&odd, &even) < max_diff(&coarse_o, &coarse_e)
    );
}

#[test]
fn refined_tree_smooths_strike_slopes_and_step_parity_across_regimes() {
    let rate = 0.05_f64;
    // (kind, T, q, div, sigma, (k_lo, k_hi), (px_tol, slope_tol))
    let cases = [
        (Put, 1.0, 0.01, None, 0.25, (85.0, 130.0), (0.025, 0.004)),
        (Put, 0.05, 0.0, None, 0.30, (95.0, 115.0), (0.015, 0.005)),
        (Call, 1.0, 0.05, None, 0.25, (75.0, 115.0), (0.025, 0.004)),
        (
            Call,
            1.0,
            0.0,
            Some((0.4, 6.0)),
            0.25,
            (75.0, 110.0),
            (0.025, 0.007),
        ),
        (
            Call,
            1.0,
            0.0,
            Some((0.05, 6.0)),
            0.25,
            (75.0, 110.0),
            (0.025, 0.007),
        ),
    ];
    for (kind, t, q, div, sigma, (k_lo, k_hi), (px_tol, slope_tol)) in cases {
        let pv = div.map_or(0.0, |(td, amt)| amt * (-rate * td).exp());
        let forward = (100.0 - pv) * ((rate - q) * t).exp();
        let make = |steps: usize, refine: bool| {
            let dividends = div.map_or_else(Vec::new, |(time, amount)| {
                vec![CashDividend { time, amount }]
            });
            let inputs = TreeInputs {
                underlying: 100.0,
                forward,
                maturity: t,
                rate,
                yield_rate: q,
                dividends,
                drift: DriftModel::ContinuousSpot,
                variance_clock: None,
                min_steps: steps,
            };
            if refine {
                inputs.prepare_refined()
            } else {
                inputs.prepare()
            }
        };
        let n = 25usize;
        let dk = (k_hi - k_lo) / n as f64;
        let eep = |tree: &ExerciseTree| -> Vec<f64> {
            (0..=n)
                .map(|i| tree.price(kind, k_lo + i as f64 * dk, sigma).premium())
                .collect()
        };
        let ref_eep = eep(&make(1000, false));
        let odd = eep(&make(75, true));
        let even = eep(&make(76, true));
        let coarse_odd = eep(&make(75, false));
        let coarse_even = eep(&make(76, false));

        let max_diff = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max)
        };
        let slope_err = |s: &[f64]| {
            (1..n)
                .map(|i| {
                    ((s[i + 1] - s[i - 1]) - (ref_eep[i + 1] - ref_eep[i - 1])).abs() / (2.0 * dk)
                })
                .fold(0.0_f64, f64::max)
        };
        let max_px_err = max_diff(&odd, &ref_eep);
        let max_parity_gap = max_diff(&odd, &even);
        let coarse_parity_gap = max_diff(&coarse_odd, &coarse_even);
        let max_slope_err = slope_err(&odd);
        let coarse_slope_err = slope_err(&coarse_odd);

        assert!(ref_eep.iter().copied().fold(0.0, f64::max) > 0.02);
        assert!(
            max_px_err <= px_tol,
            "{kind:?} T={t}: max refined price error {max_px_err:.5} > {px_tol}"
        );
        assert!(
            max_slope_err <= slope_tol && max_slope_err < coarse_slope_err,
            "{kind:?} T={t} div={div:?}: refined slope error {max_slope_err:.5} vs coarse {coarse_slope_err:.5}"
        );
        match div {
            None => assert!(
                max_parity_gap <= 0.004 && max_parity_gap < coarse_parity_gap,
                "{kind:?} T={t}: refined 75/76 parity gap {max_parity_gap:.5} vs coarse {coarse_parity_gap:.5}"
            ),
            Some((t_div, _)) => {
                let gap_tol = if t_div < 0.1 * t { 0.006 } else { 0.02 };
                assert!(
                    max_parity_gap <= gap_tol,
                    "{kind:?} T={t} div={div:?}: refined 75/76 parity gap {max_parity_gap:.5} > {gap_tol}"
                );
            }
        }
    }
}
