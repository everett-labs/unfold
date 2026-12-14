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

//! Regression checks that depend on the exact fitted spline nodes and tail parameters.

use approx::assert_abs_diff_eq;

use super::SplineGrid;
use super::SplineSolution;
use super::TailParameters;
use super::golden::load_fixture;
use crate::ContractSpec;
use crate::Engine;
use crate::ExerciseStyle::American;
use crate::ExpiryQuotes;
use crate::FitConfig;
use crate::OptionChain;
use crate::OptionKind::Call;
use crate::OptionKind::Put;
use crate::PremiumStyle::FuturesStyle;
use crate::Quote;
use crate::QuoteSelection;
use crate::Surface;
use crate::american::TERMINAL_HITS;
use crate::american::TerminalPrices;
use crate::audit_surface;
use crate::black::black_price;
use crate::evaluate_quote_fit;
use crate::unfold;
use crate::unfold_with;

impl Surface {
    /// A uniform first expiry with zero tails, then a constant-density spline
    /// with the supplied endpoint calls. Only carry and prior need a real fit.
    pub(crate) fn two_knot_for_test(
        calls: [f64; 2],
        density: f64,
        alpha: f64,
        lambda: f64,
    ) -> Self {
        let fit = unfold(&load_fixture("ext_bimodal_event"))
            .expect("fit")
            .surface;
        let grid = SplineGrid {
            x: &[0.5, 1.5],
            h: &[1.0],
            n_expiries: 2,
            calendar_pairs: &[(0, 1)],
        };
        let solution = [0.5, 0.0, 1.0, 1.0, calls[0], calls[1], density, density];
        let mut c_nodes = vec![0.0; 4];
        let mut f_nodes = vec![0.0; 4];
        let raw_min_density = grid.unpack_nodes(&solution, &mut c_nodes, &mut f_nodes);
        // A malformed surface bypasses the solver's finite-value check. Clipping
        // with f64::max would otherwise erase the NaN used by the audit test.
        if density.is_nan() {
            f_nodes[2..].fill(density);
        }
        Self::new(
            SplineSolution {
                x_grid: grid.x.to_vec(),
                h: grid.h.to_vec(),
                c_nodes,
                f_nodes,
                raw_min_density,
                tails: TailParameters { alpha, lambda },
            },
            fit.carry,
            fit.prior,
            fit.spec,
            fit.quote_selection,
            fit.default_min_tree_steps,
        )
    }
}

#[test]
fn interleaved_calendar_checks_only_the_shared_interior() -> crate::Result<()> {
    let mut chain = load_fixture("syn_futures_style_margin");
    chain.expiries[0].delivery = Some("A".into());
    chain.expiries[2] = chain.expiries[0].clone();
    chain.expiries[2].maturity = 0.6;
    chain.expiries[2].label = None;
    let fit = unfold(&chain)?.surface;

    // The unrelated middle expiry would swamp the 1/32 interior crossing at x = 1.
    let surface = Surface::new(
        SplineSolution {
            x_grid: vec![0.5, 1.5],
            h: vec![1.0],
            c_nodes: vec![0.625, 0.125, 0.5, 0.0, 0.65625, 0.15625],
            f_nodes: vec![0.0, 0.0, 0.0, 0.0, 0.5, 0.5],
            raw_min_density: 0.0,
            tails: TailParameters {
                alpha: 3.0,
                lambda: 4.0,
            },
        },
        fit.carry,
        fit.prior,
        fit.spec,
        fit.quote_selection,
        fit.default_min_tree_steps,
    );
    let check = crate::audit_surface(&surface, None, 1e-6, 0.0)?.calendar;
    assert_eq!(check.and_then(|c| c.max_violation), Some(1.0 / 32.0));
    Ok(())
}

#[test]
fn raw_minimum_only_uses_density_columns_of_the_current_solve() {
    let grid = SplineGrid {
        x: &[0.8, 1.2],
        h: &[0.4],
        n_expiries: 2,
        calendar_pairs: &[(0, 1)],
    };
    let mut calls = [0.0; 4];
    let mut densities = [0.0; 4];
    // Two blocks of calls and densities, then a quote slack.
    let mut solution = [0.2, 0.0, -0.01, 0.4, 0.3, 0.1, 0.2, -1e-5, -0.5];
    assert_eq!(
        grid.unpack_nodes(&solution, &mut calls, &mut densities),
        -0.01
    );
    solution[2] = 0.1;
    assert_eq!(
        grid.unpack_nodes(&solution, &mut calls, &mut densities),
        -1e-5
    );
    assert_eq!(densities, [0.1, 0.4, 0.2, 0.0]);
    solution[7] = 0.3;
    assert_eq!(
        grid.unpack_nodes(&solution, &mut calls, &mut densities),
        0.1
    );
}

#[test]
fn distribution_matches_call_slopes_between_knots() {
    for name in [
        "ext_crash_250iv",
        "ext_bimodal_event",
        "ext_5min_0dte",
        "syn_crypto_inverse_pure",
    ] {
        let surface = unfold(&load_fixture(name)).expect("fit").surface;
        for expiry in surface.expiries() {
            let dist = expiry.distribution().normalized();
            let pricer = expiry.pricer().normalized();
            let mut prev = 0.0;
            for pair in surface.x_grid().windows(2) {
                // The central difference of a cubic at half and quarter widths
                // gives its exact midpoint slope by Richardson extrapolation.
                let x = 0.5 * (pair[0] + pair[1]);
                let call = |z| pricer.european_price(Call, z).expect("in-grid moneyness");
                let slope = |h| (call(x + h) - call(x - h)) / (2.0 * h);
                let h = (pair[1] - pair[0]) * 0.5;
                let derivative = (4.0 * slope(h * 0.5) - slope(h)) / 3.0;
                let cdf = dist.cdf(x);
                assert_abs_diff_eq!(derivative, -dist.prob_above(x), epsilon = 1e-7);
                assert_abs_diff_eq!(cdf + dist.prob_above(x), 1.0, epsilon = 1e-13);
                assert!(cdf >= prev && cdf <= 1.0);
                prev = cdf;
            }
        }
    }
}

#[test]
fn distribution_preserves_small_upper_tail_probabilities() {
    let surface = unfold(&load_fixture("ext_crash_250iv"))
        .expect("fit")
        .surface;
    let dist = surface
        .expiries()
        .next_back()
        .expect("listed expiry")
        .distribution()
        .normalized();
    let end = surface.x_grid()[surface.n_grid() - 1];
    let width = 1.0 / surface.right_tail_lambda();
    let lo = end + 45.0 * width;
    let hi = lo + width;
    assert_eq!(dist.cdf(lo), 1.0);
    assert!(dist.prob_above(lo) > 0.0);
    assert_abs_diff_eq!(
        dist.prob_between(lo, hi) / dist.prob_above(lo),
        1.0 - (-1.0_f64).exp(),
        epsilon = 1e-12
    );
}

fn assert_same_prices_and_densities(
    chain: &OptionChain,
    a: &Surface,
    b: &Surface,
) -> crate::Result<()> {
    assert_eq!(a.n_expiries(), chain.expiries.len());
    assert_eq!(a.maturities(), b.maturities());
    for (index, input) in chain.expiries.iter().enumerate() {
        let left = a.expiry(index).expect("left fitted expiry");
        let right = b.expiry(index).expect("right fitted expiry");
        assert_eq!(input.maturity, left.maturity());
        let (left_pricer, right_pricer) = (left.pricer(), right.pricer());
        let (left_dist, right_dist) = (left.distribution(), right.distribution());
        for quote in &input.quotes {
            let (kind, k) = (quote.kind, quote.strike);
            assert_eq!(
                left_pricer.price(kind, k)?,
                right_pricer.price(kind, k)?,
                "{quote:?}"
            );
            assert_eq!(left_dist.density(k), right_dist.density(k), "{quote:?}");
        }
    }
    Ok(())
}

#[test]
fn test_engine_matches_one_shot_fits() -> crate::Result<()> {
    let chain = load_fixture("EXT_BIMODAL_EVENT");
    let default = unfold(&chain)?;
    let mut cfg = FitConfig::default();
    let explicit = unfold_with(&chain, &cfg)?;
    assert_same_prices_and_densities(&chain, &default.surface, &explicit.surface)?;

    cfg.carry.max_rate = 0.005;
    cfg.run_audit = false;
    let custom = unfold_with(&chain, &cfg)?;
    let engine = Engine::new(cfg)?;
    assert_eq!(engine.config().carry.max_rate, 0.005);
    let reused = engine.fit(&chain)?;
    assert!(reused.audit.is_none());
    assert_ne!(
        custom.surface.carry().discount_factors(),
        default.surface.carry().discount_factors()
    );
    assert_eq!(
        reused.surface.carry().discount_factors(),
        custom.surface.carry().discount_factors()
    );
    assert_same_prices_and_densities(&chain, &reused.surface, &custom.surface)?;
    Ok(())
}

#[test]
fn test_engine_anchors_only_the_requested_fit() -> crate::Result<()> {
    let mut chain = load_fixture("EXT_BIMODAL_EVENT");
    let mut cfg = FitConfig::default();
    cfg.spline.anchor_weight = 1e4;
    let engine = Engine::new(cfg)?;
    let previous = engine.fit(&chain)?.surface;

    // Roll forward one day and lift call and put quotes equally around ATM.
    for expiry in &mut chain.expiries {
        expiry.maturity -= 1.0 / 365.0;
        for q in &mut expiry.quotes {
            let shift = 0.15 * (-((q.strike - 100.0) / 10.0).powi(2)).exp();
            q.bid = q.bid.map(|p| p + shift);
            q.ask = q.ask.map(|p| p + shift);
        }
    }
    let plain = engine.fit(&chain)?.surface;
    let anchored = engine.fit_anchored(&chain, &previous)?.surface;
    let again = engine.fit(&chain)?.surface;
    assert_same_prices_and_densities(&chain, &plain, &again)?;
    let atm_call = |surface: &Surface| {
        surface
            .expiries()
            .next()
            .expect("first fitted expiry")
            .pricer()
            .normalized()
            .european_price(Call, 1.0)
    };
    let target = atm_call(&previous)?;
    let fresh = atm_call(&plain)?;
    let adjusted = atm_call(&anchored)?;
    assert!((adjusted - target).abs() < (fresh - target).abs());
    println!(
        "ATM normalized call, previous={target:.10}, plain={fresh:.10}, anchored={adjusted:.10}"
    );
    Ok(())
}

#[test]
fn test_quote_selection_contract_default_resolves_per_chain() -> crate::Result<()> {
    let cfg = FitConfig::default();
    assert_eq!(cfg.quote_selection, QuoteSelection::ContractDefault);
    let engine = Engine::new(cfg)?;
    for (name, expected) in [
        ("EXT_BIMODAL_EVENT", QuoteSelection::All),
        ("SYN_FUTURES_STYLE_MARGIN", QuoteSelection::OtmOnly),
        ("SYN_AMERICAN_DISCRETE_DIV", QuoteSelection::All),
        ("EXT_LIMIT_UP_FUT", QuoteSelection::OtmOnly),
        ("SYN_CRYPTO_INVERSE_PURE", QuoteSelection::OtmOnly),
    ] {
        let chain = load_fixture(name);
        let base = engine.fit(&chain)?;
        assert_eq!(base.surface.quote_selection(), expected, "{name}");
        let config = FitConfig {
            quote_selection: expected,
            ..FitConfig::default()
        };
        let explicit = unfold_with(&chain, &config)?;
        assert_eq!(
            base.surface.carry().forwards(),
            explicit.surface.carry().forwards(),
            "{name}"
        );
        assert_eq!(
            base.surface.carry().discount_factors(),
            explicit.surface.carry().discount_factors(),
            "{name}"
        );
        assert_same_prices_and_densities(&chain, &base.surface, &explicit.surface)?;
        assert_eq!(
            base.diagnostics.quote_fit.n_evaluated_quotes,
            explicit.diagnostics.quote_fit.n_evaluated_quotes
        );
        println!("{name} ContractDefault -> {expected:?}, prices and densities match");
    }
    Ok(())
}

#[test]
fn anchor_interpolates_between_expiries_and_clamps_outside() -> crate::Result<()> {
    let expiry = |t| {
        let mut quotes = Vec::new();
        for k in [90.0, 95.0, 100.0, 105.0, 110.0] {
            let call = black_price(Call, 100.0, k, t, 0.2, 0.99);
            let put = black_price(Put, 100.0, k, t, 0.2, 0.99);
            quotes.push(Quote::call(k, call - 0.05, call + 0.05));
            quotes.push(Quote::put(k, put - 0.05, put + 0.05));
        }
        ExpiryQuotes::new(t, quotes)
    };
    let mut chain = OptionChain::new(
        ContractSpec::default(),
        0.01,
        vec![expiry(0.25), expiry(0.75)],
    );
    let surface = unfold(&chain)?.surface;
    let x = 1.05;
    let first = surface.normalized_call_at_expiry(0, x);
    let last = surface.normalized_call_at_expiry(1, x);
    let anchor = |t| surface.group_anchor(0, t).call(x);
    assert!(first < last);
    assert_eq!(anchor(0.1), first);
    assert_eq!(anchor(0.25), first);
    assert_eq!(anchor(0.75), last);
    assert_eq!(anchor(1.0), last);
    assert!(surface.anchor_clocks[0].get().is_none());
    // With two expiries the ATM variance clock is linear in maturity.
    assert_abs_diff_eq!(anchor(0.5), 0.5 * (first + last), epsilon = 1e-12);
    assert!(surface.anchor_clocks[0].get().is_some());

    chain.expiries.truncate(1);
    let single = unfold(&chain)?.surface;
    let only = single.normalized_call_at_expiry(0, x);
    for t in [0.1, 0.25, 1.0] {
        assert_eq!(single.group_anchor(0, t).call(x), only);
    }
    Ok(())
}
#[test]
fn atm_total_variance_ignores_interpolation_adjustments() -> crate::Result<()> {
    let fit = unfold(&load_fixture("ext_bimodal_event"))?.surface;
    assert_eq!(fit.n_expiries(), 2);

    // Simulate a near-flat calendar within solver tolerance. The later ATM
    // price is slightly lower, so the interpolation clock has to lift it.
    let m = fit.n_grid();
    let mut calls = fit.c_nodes[..m].repeat(2);
    for price in &mut calls[m..] {
        *price = (*price - 1e-12).max(0.0);
    }
    let surface = Surface::new(
        SplineSolution {
            x_grid: fit.x_grid,
            h: fit.h,
            c_nodes: calls,
            f_nodes: fit.f_nodes[..m].repeat(2),
            raw_min_density: fit.f_nodes[..m]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min),
            tails: TailParameters {
                alpha: fit.left_tail_alpha,
                lambda: fit.right_tail_lambda,
            },
        },
        fit.carry,
        fit.prior,
        fit.spec,
        fit.quote_selection,
        fit.default_min_tree_steps,
    );
    let first = surface.expiry(0).expect("first of two expiries");
    let last = surface.expiry(1).expect("second of two expiries");
    let iv = last.atm_iv().expect("ATM inversion");
    let w = last.atm_total_variance().expect("ATM variance");
    assert_eq!(w, iv * iv * last.maturity());
    assert!(w < first.atm_total_variance().expect("ATM variance"));
    assert!(surface.adjusted_atm_variances[1] > surface.adjusted_atm_variances[0]);
    Ok(())
}

#[test]
fn terminal_prices_match_standalone_audit_and_scoring() -> crate::Result<()> {
    let chain = load_fixture("syn_american_discrete_div");
    for (steps, expected_hits) in [(75, 4), (200, 0)] {
        let mut config = FitConfig::default();
        config.american.min_tree_steps = steps;
        TERMINAL_HITS.set(0);
        let fit = Engine::new(config)?.fit(&chain)?;
        // Only the last two expiries share a strike (77.2), with both calls and puts.
        assert_eq!(TERMINAL_HITS.get(), expected_hits);
        let audit = audit_surface(&fit.surface, Some(&chain), 1e-6, 1e-3)?;
        let metrics = evaluate_quote_fit(&fit.surface, &chain, 1e-4)?;
        assert_eq!(TERMINAL_HITS.get(), expected_hits);
        // Round-trippable float encodings distinguish even the sign of zero.
        assert_eq!(
            serde_json::to_string(&fit.audit.expect("audit")).unwrap(),
            serde_json::to_string(&audit).unwrap()
        );
        assert_eq!(
            serde_json::to_string(&fit.diagnostics.quote_fit).unwrap(),
            serde_json::to_string(&metrics).unwrap()
        );

        // An in-spread price can change without affecting the aggregate metrics.
        let mut cache = TerminalPrices::new(&fit.surface);
        for expiry in fit.surface.expiries().skip(3) {
            let coarse = expiry.pricer().with_min_tree_steps(75)?;
            let scoring = expiry.pricer();
            for kind in [Call, Put] {
                let cached = coarse.audit_price(kind, 77.2, Some(&mut cache))?;
                assert_eq!(cached.to_bits(), coarse.price(kind, 77.2)?.to_bits());
                let scored = scoring.scoring_price(kind, 77.2, Some(&cache))?;
                assert_eq!(scored.to_bits(), scoring.price(kind, 77.2)?.to_bits());
            }
        }
    }
    Ok(())
}

#[test]
fn changing_steps_after_pricing_discards_the_previous_tree() -> crate::Result<()> {
    let chain = load_fixture("syn_american_discrete_div");
    let cfg = FitConfig::default();
    let fit = unfold_with(&chain, &cfg)?;
    let expiry = fit
        .surface
        .expiry_by_label("2027-01-29")
        .expect("listed expiry");
    let fresh = expiry.price(Call, 95.0)?;
    let pricer = expiry.pricer().with_min_tree_steps(2)?;
    let first = pricer.price(Call, 95.0)?;
    assert_ne!(first, fresh);
    let changed = pricer
        .with_min_tree_steps(cfg.american.min_tree_steps)?
        .price(Call, 95.0)?;
    assert_eq!(changed, fresh);
    Ok(())
}

#[test]
fn premium_convergence_starts_on_the_second_additional_pass() -> crate::Result<()> {
    let dividend = load_fixture("syn_american_discrete_div");
    for (max, tolerance, expected) in [(3, f64::MAX, 2), (1, f64::MAX, 1)] {
        let mut cfg = FitConfig::default();
        cfg.american.max_iterations = max;
        cfg.american.premium_tolerance = tolerance;
        let fit = unfold_with(&dividend, &cfg)?;
        assert_eq!(
            fit.diagnostics.american_iterations, expected,
            "max={max}, tolerance={tolerance}"
        );
    }

    // Futures-style margin removes discounting. Near the forward, both branches
    // of a two-step tree retain time value, so no quote earns an exercise premium.
    let quotes = vec![
        Quote::call(95.0, 6.95, 7.05),
        Quote::put(95.0, 1.95, 2.05),
        Quote::call(100.0, 3.95, 4.05),
        Quote::put(100.0, 3.95, 4.05),
        Quote::call(105.0, 1.95, 2.05),
        Quote::put(105.0, 6.95, 7.05),
    ];
    let margined = OptionChain::new(
        ContractSpec::linear_futures(American, FuturesStyle),
        0.01,
        vec![ExpiryQuotes::new(0.25, quotes)],
    );
    for (tolerance, expected) in [(0.0, 3), (f64::MIN_POSITIVE, 2)] {
        let mut cfg = FitConfig::default();
        cfg.american.min_tree_steps = 2;
        cfg.american.max_iterations = 3;
        cfg.american.premium_tolerance = tolerance;
        let fit = unfold_with(&margined, &cfg)?;
        let pricer = fit.surface.expiry(0).unwrap().pricer();
        for quote in &margined.expiries[0].quotes {
            assert_eq!(
                pricer.early_exercise_premium(quote.kind, quote.strike)?,
                0.0
            );
        }
        assert_eq!(
            fit.diagnostics.american_iterations, expected,
            "tolerance={tolerance}"
        );
    }
    Ok(())
}
