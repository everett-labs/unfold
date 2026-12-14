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

//! Spline fitting, pricing, and distribution regressions.

use std::fs;
use std::path::Path;

use approx::assert_abs_diff_eq;
use approx::assert_abs_diff_ne;
use serde::Deserialize;

use super::SplineGrid;
use super::SplineSolution;
use super::TailParameters;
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
use crate::evaluate_quote_fit;
use crate::unfold;
use crate::unfold_with;

fn load_fixture(name: &str) -> OptionChain {
    #[derive(Deserialize)]
    struct Fixture {
        input: OptionChain,
    }

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(format!("{}.json", name.to_ascii_lowercase()));
    let data = fs::read(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    serde_json::from_slice::<Fixture>(&data)
        .unwrap_or_else(|e| panic!("parse {path:?}: {e}"))
        .input
}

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
        let mut solution = vec![0.0; grid.first_slack()];
        let slices = [([0.5, 0.0], 1.0), (calls, density)];
        for (expiry, (prices, f)) in slices.into_iter().enumerate() {
            for (knot, price) in prices.into_iter().enumerate() {
                solution[grid.call(expiry, knot)] = price;
                solution[grid.density(expiry, knot)] = f;
            }
        }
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

fn spot_expiry(t: f64, calls: [f64; 3], half_spread: f64) -> ExpiryQuotes {
    let mut quotes = Vec::new();
    for (k, call) in [95.0, 100.0, 105.0].into_iter().zip(calls) {
        let put = call - (100.0 - k);
        quotes.push(Quote::call(k, call - half_spread, call + half_spread));
        quotes.push(Quote::put(k, put - half_spread, put + half_spread));
    }
    ExpiryQuotes::new(t, quotes)
}

// Allow five ticks on a forward of 100 for the soft anchor penalty.
const ANCHOR_PRICE_TOL: f64 = 5e-4;

fn anchored_slice(anchor: &Surface, t: f64) -> crate::Result<Surface> {
    // Keep the spreads wide enough to accommodate either anchor expiry.
    let expiry = spot_expiry(t, [8.35, 5.64, 3.62], 3.0);
    let chain = OptionChain::new(ContractSpec::default(), 0.01, vec![expiry]);
    let mut cfg = FitConfig::default();
    cfg.spline.anchor_weight = 1e6;
    let fit = Engine::new(cfg)?.fit_anchored(&chain, anchor)?;
    assert!(fit.audit.expect("audit").passed);
    Ok(fit.surface)
}

fn normalized_call(surface: &Surface, index: usize, x: f64) -> crate::Result<f64> {
    let expiry = surface.expiry(index).expect("fitted expiry");
    let price = expiry.pricer().normalized().european_price(Call, x)?;
    assert!(price.is_finite());
    Ok(price)
}

#[test]
fn anchored_prices_interpolate_between_expiries_and_clamp_outside() -> crate::Result<()> {
    // Flat 20% volatility, forward 100 and zero rates.
    let mut chain = OptionChain::new(
        ContractSpec::default(),
        0.01,
        vec![
            spot_expiry(0.25, [6.89, 3.99, 2.06], 0.05),
            spot_expiry(0.75, [9.52, 6.90, 4.85], 0.05),
        ],
    );
    let anchor = unfold(&chain)?.surface;
    let x = 1.05;
    let first = normalized_call(&anchor, 0, x)?;
    let last = normalized_call(&anchor, 1, x)?;
    assert!(first < last);
    assert_abs_diff_ne!(first, last, epsilon = 1e-2);
    for (t, weight) in [
        (0.1, 0.0),
        (0.25, 0.0),
        (0.375, 0.25),
        (0.5, 0.5),
        (0.625, 0.75),
        (0.75, 1.0),
        (1.0, 1.0),
    ] {
        let fitted = anchored_slice(&anchor, t)?;
        let price = normalized_call(&fitted, 0, x)?;
        let expected = first + weight * (last - first);
        assert_abs_diff_eq!(price, expected, epsilon = ANCHOR_PRICE_TOL);
    }

    // Most of the ATM variance increase now occurs in the first interval.
    chain
        .expiries
        .insert(1, spot_expiry(0.5, [9.19, 6.55, 4.50], 0.01));
    let curved = unfold(&chain)?.surface;
    let [w0, w1, w2] = [0, 1, 2].map(|i| {
        curved
            .expiry(i)
            .expect("fitted expiry")
            .atm_total_variance()
            .expect("ATM variance")
    });
    let (a, b) = (w1 - w0, w2 - w1);
    assert!(a > b && b > 0.0);
    // For equal time intervals the PCHIP slopes in units of the first secant
    // are (3 - r)/2 and 2r/(1 + r). At the midpoint their Hermite weights are ±1/8.
    let r = b / a;
    let weight = 0.5 + ((3.0 - r) / 2.0 - 2.0 * r / (1.0 + r)) / 8.0;
    let left = normalized_call(&curved, 0, x)?;
    let right = normalized_call(&curved, 1, x)?;
    let fitted = anchored_slice(&curved, 0.375)?;
    let price = normalized_call(&fitted, 0, x)?;
    let expected = left + weight * (right - left);
    let linear = 0.5 * (left + right);
    assert!(expected.is_finite() && linear.is_finite());
    assert_abs_diff_eq!(price, expected, epsilon = ANCHOR_PRICE_TOL);
    assert_abs_diff_ne!(price, linear, epsilon = 2.0 * ANCHOR_PRICE_TOL);

    chain.expiries.truncate(1);
    let single = unfold(&chain)?.surface;
    let only = normalized_call(&single, 0, x)?;
    for t in [0.1, 0.25, 1.0] {
        let fitted = anchored_slice(&single, t)?;
        assert_abs_diff_eq!(
            normalized_call(&fitted, 0, x)?,
            only,
            epsilon = ANCHOR_PRICE_TOL
        );
    }
    Ok(())
}

fn slightly_inverted_anchor() -> crate::Result<Surface> {
    let chain = OptionChain::new(
        ContractSpec::default(),
        0.01,
        vec![
            spot_expiry(0.25, [6.89, 3.99, 2.06], 0.01),
            spot_expiry(0.75, [9.52, 6.90, 4.85], 0.01),
        ],
    );
    let fit = unfold(&chain)?.surface;

    // Copy the first slice and introduce a tiny inversion independent of solver accuracy.
    let m = fit.n_grid();
    let mut c_nodes = fit.c_nodes[..m].repeat(2);
    for call in &mut c_nodes[m..] {
        *call = (*call - 1e-12).max(0.0);
    }
    let f_nodes = fit.f_nodes[..m].repeat(2);
    Ok(Surface::new(
        SplineSolution {
            x_grid: fit.x_grid,
            h: fit.h,
            c_nodes,
            raw_min_density: f_nodes.iter().copied().fold(f64::INFINITY, f64::min),
            f_nodes,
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
    ))
}

#[test]
fn anchored_prices_handle_slightly_inverted_atm_variance() -> crate::Result<()> {
    let anchor = slightly_inverted_anchor()?;
    let near = normalized_call(&anchor, 0, 1.0)?;
    let first = anchor.expiry(0).expect("first expiry");
    let last = anchor.expiry(1).expect("last expiry");
    let iv = last.atm_iv().expect("ATM inversion");
    let w = last.atm_total_variance().expect("ATM variance");
    let first_w = first.atm_total_variance().expect("ATM variance");
    assert!(iv.is_finite() && w.is_finite() && first_w.is_finite());
    assert_abs_diff_eq!(w, iv * iv * last.maturity(), epsilon = 1e-14);
    assert!(w < first_w);

    let t = 0.5 * (first.maturity() + last.maturity());
    let fitted = anchored_slice(&anchor, t)?;
    let itm = normalized_call(&fitted, 0, 0.95)?;
    let atm = normalized_call(&fitted, 0, 1.0)?;
    let otm = normalized_call(&fitted, 0, 1.05)?;
    assert!(itm > atm && atm > otm && otm > 0.0);
    assert_abs_diff_eq!(atm, near, epsilon = ANCHOR_PRICE_TOL);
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
