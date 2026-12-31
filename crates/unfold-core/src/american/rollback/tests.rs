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

//! Unit tests for the locally refined binomial Black–Scholes rollback.

use approx::assert_abs_diff_eq;

use crate::american::DriftModel;
use crate::american::ExerciseTree;
use crate::american::TreeInputs;
use crate::american::grid::FINE;
use crate::american::rollback::TreePrices;
use crate::american::rollback::refine;
use crate::carry::CashDividend;
use crate::carry::TreeSchedule;
use crate::chain::OptionKind::Call;
use crate::chain::OptionKind::Put;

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
    let inputs = |rate: f64, steps: usize| TreeInputs {
        underlying: 100.0,
        forward: 100.0,
        maturity: 1.0,
        rate,
        yield_rate: rate,
        dividends: vec![],
        drift: DriftModel::Futures {
            discount_schedule: None,
        },
        variance_clock: None,
        steps,
    };
    let margin = inputs(0.0, 75).prepare_refined();
    for k in [70.0, 95.0, 100.0, 105.0, 130.0] {
        for kind in [Call, Put] {
            assert_abs_diff_eq!(
                margin.price(kind, k, 0.2).premium().value(),
                0.0,
                epsilon = 1e-10
            );
        }
    }
    let reference = inputs(0.05, 1000).prepare();
    // Exercise both sides of the FINE threshold (unrefined fallback at FINE - 1,
    // refined join at FINE, and default 75 steps).
    for (steps, tol) in [(FINE - 1, 0.04), (FINE, 0.02), (75, 0.01)] {
        let tree = inputs(0.05, steps).prepare_refined();
        for (kind, k) in [(Call, 90.0), (Put, 110.0)] {
            let price = tree.price(kind, k, 0.2);
            assert!(price.premium().value() > 0.0);
            assert_abs_diff_eq!(
                price.american,
                reference.price(kind, k, 0.2).american,
                epsilon = tol
            );
        }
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
                steps: 75,
            }
            .prepare_refined(),
        )
    };
    for time in [1.0 / 300.0, t_join, t_join + 1e-6] {
        let (discount, escrow, tree) = make(time);
        assert_abs_diff_eq!(
            tree.price(Call, 60.0, 0.01).american,
            100.0 - 60.0 * discount,
            epsilon = 1e-5
        );
        assert_abs_diff_eq!(
            tree.price(Put, 140.0, 0.01).american,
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
                let p_at = at_join.price(kind, k, sigma).american;
                let p_past = past_join.price(kind, k, sigma).american;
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
            steps: 75,
        };
        let refined = inputs().prepare_refined().price(Put, strike, 0.01).american;
        let coarse = inputs().prepare().price(Put, strike, 0.01).american;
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
            steps,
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
            refined_odd.price(Put, k, 0.25).premium().value(),
            0.0,
            epsilon = 1e-10
        );
    }

    let n = 25usize;
    let (k_lo, k_hi) = (70.0, 115.0);
    let dk = (k_hi - k_lo) / n as f64;
    let eep = |tree: &ExerciseTree| -> Vec<f64> {
        (0..=n)
            .map(|i| {
                tree.price(Call, k_lo + i as f64 * dk, 0.25)
                    .premium()
                    .value()
            })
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
                steps,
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
                .map(|i| {
                    tree.price(kind, k_lo + i as f64 * dk, sigma)
                        .premium()
                        .value()
                })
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

#[test]
fn scaled_rollback_matches_unscaled_for_coarse_and_refined_trees() {
    let cases = [
        (0.05_f64, 0.02_f64, Some((0.4_f64, 4.0_f64))),
        (-0.04, 0.0, None),
    ];
    for (rate, yield_rate, dividend) in cases {
        let pv = dividend.map_or(0.0, |(time, amount)| amount * (-rate * time).exp());
        let inputs = |steps| TreeInputs {
            underlying: 100.0,
            forward: (100.0 - pv) * (rate - yield_rate).exp(),
            maturity: 1.0,
            rate,
            yield_rate,
            dividends: dividend
                .into_iter()
                .map(|(time, amount)| CashDividend { time, amount })
                .collect(),
            drift: DriftModel::ContinuousSpot,
            variance_clock: None,
            steps,
        };
        for refined in [false, true] {
            let tree = if refined {
                inputs(75).prepare_refined()
            } else {
                inputs(75).prepare()
            };
            let lattice = tree.lattice.as_ref().expect("non-degenerate lattice");
            let sigma = 0.35;
            let jump = (sigma * lattice.variance_dt.sqrt()).max(lattice.min_log_jump);
            let up = jump.exp();
            let down = (-jump).exp();
            for kind in [Call, Put] {
                for strike in [0.0, 80.0, 100.0, 125.0] {
                    let unscaled = lattice.rollback(kind, strike, sigma);
                    let scaled = if refined {
                        lattice.refined_scaled(kind, strike, sigma, jump, up, down)
                    } else {
                        lattice.rollback_scaled(kind, strike, sigma, jump, up, down)
                    };
                    assert_abs_diff_eq!(scaled.american, unscaled.american, epsilon = 1e-12);
                    assert_abs_diff_eq!(scaled.european, unscaled.european, epsilon = 1e-12);
                }
            }
        }
    }
}

#[test]
fn scaled_rollback_handles_overflowing_steps_and_infinite_up_factor() {
    let make = |maturity: f64, steps: usize, refined: bool| {
        let rate = 0.05;
        let yield_rate = 0.03;
        let inputs = TreeInputs {
            underlying: 100.0,
            forward: 100.0 * ((rate - yield_rate) * maturity).exp(),
            maturity,
            rate,
            yield_rate,
            dividends: vec![],
            drift: DriftModel::ContinuousSpot,
            variance_clock: None,
            steps,
        };
        if refined {
            inputs.prepare_refined()
        } else {
            inputs.prepare()
        }
    };

    // At T = 5, sigma = 5, steps = 4096, exp(4095 * 5 * sqrt(5/4096)) overflows f64::MAX.
    for refined in [false, true] {
        let fine = make(5.0, 4_096, refined);
        let reference = make(5.0, 200, refined);
        for (kind, strike) in [(Put, 100.0), (Call, 100.0)] {
            let p_fine = fine.price(kind, strike, 5.0);
            let p_ref = reference.price(kind, strike, 5.0);
            assert!(
                p_fine.american.is_finite() && p_fine.european.is_finite(),
                "refined={refined} {kind:?} got non-finite prices"
            );
            assert!(
                p_fine.premium().value() > 0.5,
                "refined={refined} {kind:?} early-exercise premium collapsed: {}",
                p_fine.premium().value()
            );
            assert_abs_diff_eq!(p_fine.american, p_ref.american, epsilon = 0.25);
        }
    }

    // Intermediate large-jump regimes (jump in ~30..36 at T=4000..5000, steps=100)
    // must stay scaled across the join so fine-step MIN_PROB clamping and cubic
    // r^8 * v[j] never explode or overflow call/put prices.
    for (maturity, steps) in [(4_000.0, 100), (5_000.0, 100)] {
        let rate = 0.05;
        for refined in [false, true] {
            let inputs = TreeInputs {
                underlying: 100.0,
                forward: 100.0,
                maturity,
                rate,
                yield_rate: rate,
                dividends: vec![],
                drift: DriftModel::ContinuousSpot,
                variance_clock: None,
                steps,
            };
            let tree = if refined {
                inputs.prepare_refined()
            } else {
                inputs.prepare()
            };
            for (kind, strike) in [(Put, 100.0), (Call, 100.0)] {
                let price = tree.price(kind, strike, 5.0);
                assert!(
                    price.american.is_finite()
                        && price.european.is_finite()
                        && price.american >= price.european
                        && price.american <= 100.0 + 1e-9,
                    "T={maturity} steps={steps} refined={refined} {kind:?}: american={} european={}",
                    price.american,
                    price.european
                );
            }
        }
        // Also test non-zero drift (r != q) where forward stays finite (q = 0.0499).
        let inputs = TreeInputs {
            underlying: 100.0,
            forward: 100.0 * ((rate - 0.0499) * maturity).exp(),
            maturity,
            rate,
            yield_rate: 0.0499,
            dividends: vec![],
            drift: DriftModel::ContinuousSpot,
            variance_clock: None,
            steps,
        };
        let tree = inputs.prepare_refined();
        let price = tree.price(Call, 100.0, 5.0);
        assert!(
            price.american.is_finite() && price.american <= 100.0 + 1e-9,
            "drift T={maturity} steps={steps} Call: american={}",
            price.american
        );
    }

    // Even when a single step jump exceeds ln(f64::MAX) (up = +inf), scaled rollback stays finite.
    for refined in [false, true] {
        let maturity = 2e6;
        let rate = 1e-6;
        let inputs = TreeInputs {
            underlying: 100.0,
            forward: 100.0,
            maturity,
            rate,
            yield_rate: rate,
            dividends: vec![],
            drift: DriftModel::ContinuousSpot,
            variance_clock: None,
            steps: 75,
        };
        let extreme = if refined {
            inputs.prepare_refined()
        } else {
            inputs.prepare()
        };
        for (kind, strike) in [(Put, 100.0), (Call, 100.0)] {
            let price = extreme.price(kind, strike, 5.0);
            assert!(
                price.american.is_finite()
                    && price.european.is_finite()
                    && price.american >= price.european
                    && price.american <= 100.0 + 1e-9,
                "refined={refined} {kind:?} extreme maturity failed: american={} european={}",
                price.american,
                price.european
            );
        }
    }

    // Extreme strike (anchor >> s0) must not overflow unscaling or cubic refinement.
    let extreme_strike = make(1.0, 75, true);
    let huge_k = 1e306;
    let put = extreme_strike.price(Put, huge_k, 0.25);
    let call = extreme_strike.price(Call, huge_k, 0.25);
    assert!(put.american.is_finite() && put.american >= huge_k - 100.0);
    assert!(call.american.is_finite() && call.american >= 0.0 && call.american <= 100.0);
}
